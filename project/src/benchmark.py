from __future__ import annotations
import argparse, csv, json, os, random, time, platform, subprocess, hashlib
import numpy as np
import torch
import torchvision
from src.data import (build_split_mnist, build_synthetic_split_mnist, build_split_fashion_mnist,
                      build_permuted_mnist, build_split_cifar100, make_loader)
from src.models import build_model
from src.replay import ReservoirBuffer
from src.regularizers import EWC, LogitReplay
from src.metrics import evaluate, continual_metrics
from src.train import train_task, guarded_reallocate, reallocate_unchecked

METHODS = ["frozen", "finetune", "replay", "ewc", "moe", "moe_replay", "moe_guard", "moe_allocate", "derpp", "rewrite_moe"]


def atomic_torch_save(payload, path):
    temporary = path + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def seed_everything(seed, deterministic=True, cpu_threads=2):
    torch.set_num_threads(max(1, int(cpu_threads)))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    try: torch.use_deterministic_algorithms(deterministic, warn_only=True)
    except Exception: pass


def resolve_data_root(requested):
    """Return a writable dataset directory.

    Kaggle mounts /kaggle/input read-only, so a relative "data" path inside an
    unzipped input dataset cannot receive torchvision downloads. Prefer the
    requested path when it is writable; otherwise fall back to
    /kaggle/working/data on Kaggle, or ~/.cache/rewrite-moe/data elsewhere.
    """
    requested = os.path.abspath(os.path.expanduser(requested))
    def writable(path):
        probe = path
        while not os.path.exists(probe):
            parent = os.path.dirname(probe)
            if parent == probe:
                return False
            probe = parent
        return os.access(probe, os.W_OK)
    if writable(requested) and not requested.startswith("/kaggle/input"):
        os.makedirs(requested, exist_ok=True)
        return requested
    fallback = "/kaggle/working/data" if os.path.isdir("/kaggle/working") else os.path.expanduser("~/.cache/rewrite-moe/data")
    os.makedirs(fallback, exist_ok=True)
    print(f"Data root {requested} is not writable; using {fallback}", flush=True)
    return fallback


def load_tasks(dataset, data_root, cfg, seed):
    task_seed = int(cfg.get("task_order_seed", 17))
    if dataset == "synthetic": return build_synthetic_split_mnist(seed=task_seed)
    if dataset == "split_mnist": return build_split_mnist(data_root, seed=task_seed)
    if dataset == "split_fashion_mnist": return build_split_fashion_mnist(data_root, seed=task_seed)
    if dataset == "permuted_mnist": return build_permuted_mnist(data_root, seed=task_seed, num_tasks=cfg.get("num_tasks", 5))
    if dataset == "split_cifar100": return build_split_cifar100(data_root, seed=task_seed)
    raise ValueError(dataset)




@torch.no_grad()
def diagnose_task(model, loader, device, num_classes):
    """Capture task-local learning, prediction, class and routing diagnostics."""
    model.eval()
    correct = total = loss_sum = 0
    pred_counts = torch.zeros(num_classes, dtype=torch.long)
    target_counts = torch.zeros(num_classes, dtype=torch.long)
    class_correct = torch.zeros(num_classes, dtype=torch.long)
    route_counts = None
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        preds = logits.argmax(dim=1)
        loss_sum += torch.nn.functional.cross_entropy(logits, y, reduction="sum").item()
        correct += (preds == y).sum().item()
        total += y.numel()
        pred_counts += torch.bincount(preds.detach().cpu(), minlength=num_classes)
        target_counts += torch.bincount(y.detach().cpu(), minlength=num_classes)
        matches = preds.eq(y)
        for class_id in range(num_classes):
            class_correct[class_id] += (matches & y.eq(class_id)).sum().item()
        if hasattr(model, "route_counts"):
            batch_routes = model.route_counts(x)
            route_counts = batch_routes if route_counts is None else route_counts + batch_routes
    per_class = {}
    for class_id in range(num_classes):
        denom = int(target_counts[class_id])
        per_class[str(class_id)] = (
            float(class_correct[class_id]) / denom if denom else None
        )
    return {
        "accuracy": correct / max(total, 1),
        "loss": loss_sum / max(total, 1),
        "prediction_counts": pred_counts.tolist(),
        "target_counts": target_counts.tolist(),
        "per_class_accuracy": per_class,
        "route_counts": route_counts.tolist() if route_counts is not None else None,
    }


def fresh_process_error(model, ckpt, probe_x, out_dir, device):
    """Reload the checkpoint in a separate Python process and compare logits on CPU."""
    import sys
    probe_path = os.path.join(out_dir, "_restart_probe.pt")
    logits_path = os.path.join(out_dir, "_restart_logits.pt")
    torch.save(probe_x.cpu(), probe_path)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, "-m", "src.verify_restart", ckpt, probe_path, logits_path], check=True, cwd=root)
    reloaded = torch.load(logits_path, map_location="cpu")
    model.eval()
    with torch.no_grad():
        original = model(probe_x.to(device))[0].cpu()
    for path in (probe_path, logits_path):
        os.remove(path)
    return (original - reloaded).abs().max().item()


def run_one(method, seed, cfg, data_root, out_dir, device, dataset="split_mnist", resume=False):
    seed_everything(seed, cfg.get("deterministic", True), cfg.get("cpu_threads", 2))
    tasks, _ = load_tasks(dataset, data_root, cfg, seed)
    model_cfg = dict(cfg)
    if dataset == "split_cifar100":
        model_cfg.update({"input_channels": 3, "num_classes": 100})
    model = build_model(method, model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if method == "derpp":
        buffer = LogitReplay(cfg["replay_capacity"], seed=seed)
    else:
        buffer = ReservoirBuffer(cfg["replay_capacity"], seed=seed)
    ewc = EWC(model, strength=cfg.get("ewc_strength", 100.0), decay=cfg.get("ewc_decay", 1.0)) if method == "ewc" else None
    test_loaders = [make_loader(t.test, cfg["eval_batch_size"], False, seed+i, workers=cfg.get("eval_workers", 0)) for i,t in enumerate(tasks)]
    acc_matrix, rows, total_train_seconds = [], [], 0.0
    init_params = sum(p.numel() for p in model.parameters())
    start_task = 0
    progress_path = os.path.join(out_dir, f"progress_{method}_seed{seed}.pt")
    if resume and os.path.exists(progress_path):
        progress = torch.load(progress_path, map_location="cpu", weights_only=False)
        checkpoint_path = progress["checkpoint_path"]
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Resume checkpoint missing: {checkpoint_path}")
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"])
        buffer.load_state_dict(saved["buffer"])
        if ewc is not None and saved.get("ewc") is not None: ewc.load_state_dict(saved["ewc"], device=device)
        acc_matrix, rows = progress["acc_matrix"], progress["rows"]
        start_task = int(progress["next_task"])
        rng = saved.get("rng_state")
        if rng:
            random.setstate(rng["python"]); np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])
            if torch.cuda.is_available() and rng.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng["cuda"])
        total_train_seconds = sum(float(r.get("algorithm_seconds", 0.0)) for r in rows)
        print(f"Resuming {method} seed={seed} from task {start_task+1}", flush=True)
    for task_idx in range(start_task, len(tasks)):
        task = tasks[task_idx]
        loader = make_loader(task.train, cfg["batch_size"], True, seed + 100*task_idx, workers=cfg.get("workers", 2))
        start = time.time()
        probe_n = min(512, len(task.train))
        probe_items = [task.train[i] for i in range(probe_n)]
        task_probe = (torch.stack([it[0] for it in probe_items]), torch.as_tensor([int(it[1]) for it in probe_items]))
        if method != "frozen" or task_idx == 0:
            train_info = train_task(model, loader, optimizer, device, method, buffer, cfg, ewc=ewc, task_probe=task_probe)
        else:
            train_info = {"accepted_epochs":0,"rolled_back_epochs":0,"buffer_loss_before":None,"buffer_loss_after":None,"candidate_buffer_loss":None,"accepted_scales":[],"guard_reasons":[],"mean_train_loss":None}
        training_elapsed = time.time() - start
        # Snapshot task-local diagnostics immediately after optimization, before
        # replay-buffer insertion or expert-slot reallocation can affect behavior.
        diagnostic_classes = int(model_cfg.get("num_classes", 10))
        prebuffer_train_diag = diagnose_task(model, loader, device, diagnostic_classes)
        prebuffer_test_diag = diagnose_task(model, test_loaders[task_idx], device, diagnostic_classes)
        buffer_update_start = time.time()
        if ewc is not None:
            ewc.consolidate(model, loader, device, max_batches=cfg.get("fisher_batches", 100))
        if method in {"replay", "moe_replay", "moe_guard", "moe_allocate", "rewrite_moe", "derpp"}:
            model.eval()
            with torch.no_grad():
                for x, y in loader:
                    xdev = x.to(device)
                    logits = model(xdev)[0].detach().cpu()
                    if method == "derpp": buffer.add_batch(x, y, logits)
                    else: buffer.add_batch(x, y)
        buffer_update_seconds = time.time() - buffer_update_start
        allocation_start = time.time()
        allocation_info = {"allocation_moved":False,"allocation_accepted":False,"capacity_before":None,"capacity_after":None}
        if task_idx > 0 and method == "rewrite_moe":
            allocation_info = guarded_reallocate(model, loader, buffer, device, cfg)
        elif task_idx > 0 and method == "moe_allocate":
            allocation_info = reallocate_unchecked(model, loader, device)
        allocation_seconds = time.time() - allocation_start
        elapsed = training_elapsed + buffer_update_seconds + allocation_seconds
        total_train_seconds += elapsed
        task_acc = [evaluate(model, tl, device)["accuracy"] for tl in test_loaders[:task_idx+1]]
        acc_matrix.append(task_acc)
        metrics = continual_metrics(acc_matrix)
        expert_counts = [0] * cfg["num_experts"]
        if hasattr(model, "route_counts"):
            model.eval()
            for x, _ in test_loaders[task_idx]:
                counts = model.route_counts(x.to(device)).tolist()
                expert_counts = [a+b for a,b in zip(expert_counts, counts)]
        params = sum(p.numel() for p in model.parameters())
        model_bytes = sum(p.numel()*p.element_size() for p in model.parameters())
        buffer_bytes = sum(t.numel()*t.element_size() for t in getattr(buffer, "x", [])) + 8*len(getattr(buffer, "y", []))
        buffer_bytes += sum(t.numel()*t.element_size() for t in getattr(buffer, "logits", []))
        row = {"method":method,"dataset":dataset,"seed":seed,"task_index":task_idx,
               "task_classes":"-".join(map(str,task.classes)),"task_accuracy":task_acc[-1],
               "average_accuracy":metrics["average_accuracy"],"forgetting":metrics["forgetting"],
               "forgetting_nonnegative":metrics["forgetting_nonnegative"],
               "backward_transfer":metrics["backward_transfer"],
               "train_seconds":training_elapsed,"buffer_update_seconds":buffer_update_seconds,
               "allocation_seconds":allocation_seconds,"algorithm_seconds":elapsed,
               "cumulative_train_seconds":total_train_seconds,
               "buffer_size":len(buffer),"parameter_count":params,"initial_parameter_count":init_params,
               "parameter_count_constant":params == init_params,"model_parameter_bytes":model_bytes,
               "replay_buffer_bytes":buffer_bytes,"accepted_epochs":train_info["accepted_epochs"],
               "rolled_back_epochs":train_info["rolled_back_epochs"],"mean_train_loss":train_info.get("mean_train_loss"),
               "buffer_loss_before":train_info.get("buffer_loss_before"),"buffer_loss_after":train_info.get("buffer_loss_after"),
               "candidate_buffer_loss":train_info.get("candidate_buffer_loss"),
               "accepted_scales":json.dumps(train_info.get("accepted_scales", [])),
               "guard_reasons":json.dumps(train_info.get("guard_reasons", [])),
               "epoch_buffer_loss_before":json.dumps(train_info.get("epoch_buffer_loss_before", [])),
               "epoch_candidate_buffer_loss":json.dumps(train_info.get("epoch_candidate_buffer_loss", [])),
               "epoch_final_buffer_loss":json.dumps(train_info.get("epoch_final_buffer_loss", [])),
               "epoch_candidate_task_accuracy":json.dumps(train_info.get("epoch_candidate_task_accuracy", [])),
               "epoch_kept_task_accuracy":json.dumps(train_info.get("epoch_kept_task_accuracy", [])),
               "expert_route_counts":json.dumps(expert_counts),"expert_capacity":json.dumps(model.capacity() if hasattr(model,"capacity") else None),
               "prebuffer_train_accuracy":prebuffer_train_diag["accuracy"],
               "prebuffer_train_loss":prebuffer_train_diag["loss"],
               "prebuffer_test_accuracy":prebuffer_test_diag["accuracy"],
               "prebuffer_test_loss":prebuffer_test_diag["loss"],
               "prebuffer_test_prediction_counts":json.dumps(prebuffer_test_diag["prediction_counts"]),
               "prebuffer_test_target_counts":json.dumps(prebuffer_test_diag["target_counts"]),
               "prebuffer_test_per_class_accuracy":json.dumps(prebuffer_test_diag["per_class_accuracy"]),
               "prebuffer_test_route_counts":json.dumps(prebuffer_test_diag["route_counts"]),
               "prebuffer_train_prediction_counts":json.dumps(prebuffer_train_diag["prediction_counts"]),
               "prebuffer_train_per_class_accuracy":json.dumps(prebuffer_train_diag["per_class_accuracy"]),
               "per_task_accuracy":json.dumps(task_acc),"restart_max_logit_error":None}
        row.update(allocation_info)
        os.makedirs(out_dir, exist_ok=True)
        # Keep one rolling checkpoint per method/seed to control Kaggle disk usage.
        ckpt = os.path.join(out_dir, f"{method}_seed{seed}_latest.pt")
        rng_state = {"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state(),
                     "cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        checkpoint_payload = {"model":model.state_dict(),"optimizer":optimizer.state_dict(),"buffer":buffer.state_dict(),
                              "ewc":ewc.state_dict() if ewc is not None else None,
                              "method":method,"dataset":dataset,"seed":seed,"task_index":task_idx,
                              "config":model_cfg,"rng_state":rng_state,
                              "python":platform.python_version(),"torch":torch.__version__}
        atomic_torch_save(checkpoint_payload, ckpt)
        fresh = build_model(method, model_cfg).to(device)
        saved = torch.load(ckpt, map_location=device, weights_only=False)
        fresh.load_state_dict(saved["model"]); fresh.eval(); model.eval()
        probe_x, _ = next(iter(test_loaders[0]))
        with torch.no_grad():
            a = model(probe_x.to(device))[0]; b = fresh(probe_x.to(device))[0]
        row["restart_max_logit_error"] = (a-b).abs().max().item()
        if row["restart_max_logit_error"] > 1e-6:
            raise RuntimeError(f"Checkpoint persistence verification failed: {row['restart_max_logit_error']}")
        # Capture RNG after fresh-instance verification so resumed execution
        # continues at the same RNG point as an uninterrupted run.
        checkpoint_payload["rng_state"] = {"python":random.getstate(),"numpy":np.random.get_state(),
                                            "torch":torch.get_rng_state(),
                                            "cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        atomic_torch_save(checkpoint_payload, ckpt)
        row["checkpoint_bytes"] = os.path.getsize(ckpt)
        row["optimizer_state_bytes"] = sum(v.numel()*v.element_size() for st in optimizer.state.values() for v in st.values() if torch.is_tensor(v))
        row["fresh_process_max_logit_error"] = None
        if task_idx == len(tasks) - 1:
            row["fresh_process_max_logit_error"] = fresh_process_error(model, ckpt, probe_x, out_dir, device)
        rows.append(row)
        atomic_torch_save({"next_task":task_idx+1,"acc_matrix":acc_matrix,"rows":rows,"checkpoint_path":ckpt}, progress_path)
        print(f"task={task_idx+1}/{len(tasks)} acc={row['task_accuracy']:.4f} avg={row['average_accuracy']:.4f} forget={row['forgetting']:.4f} restart_err={row['restart_max_logit_error']:.2e}", flush=True)
    return rows


def main():
    p=argparse.ArgumentParser(description="Reproducible continual-learning benchmark")
    p.add_argument("--config",default="configs/split_mnist.json")
    p.add_argument("--methods",default="finetune,replay,ewc,moe,moe_replay,moe_guard,moe_allocate,derpp,rewrite_moe")
    p.add_argument("--seeds",default="17,23,41")
    p.add_argument("--data-root",default="/kaggle/working/data" if os.path.isdir("/kaggle/working") else "data")
    p.add_argument("--out-dir",default="results/run")
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dataset",choices=["split_mnist","split_fashion_mnist","permuted_mnist","split_cifar100","synthetic"],default="split_mnist")
    p.add_argument("--resume",action="store_true",help="Resume each method/seed from its latest completed task checkpoint")
    args=p.parse_args()
    args.data_root=resolve_data_root(args.data_root)
    with open(args.config) as f: cfg=json.load(f)
    methods=[m.strip() for m in args.methods.split(",") if m.strip()]
    seeds=[int(x) for x in args.seeds.split(",")]
    unknown=set(methods)-set(METHODS)
    if unknown: raise ValueError(f"Unknown methods: {sorted(unknown)}")
    all_rows=[]
    for method in methods:
        for seed in seeds:
            print(f"\n=== {method} | {args.dataset} | seed {seed} | {args.device} ===",flush=True)
            all_rows.extend(run_one(method,seed,cfg,args.data_root,args.out_dir,args.device,args.dataset,resume=args.resume))
    os.makedirs(args.out_dir,exist_ok=True)
    path=os.path.join(args.out_dir,"metrics.csv")
    if all_rows:
        fieldnames=list(dict.fromkeys(key for row in all_rows for key in row.keys()))
        with open(path,"w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fieldnames,extrasaction="raise"); writer.writeheader(); writer.writerows(all_rows)
    effective_cfg=dict(cfg)
    if args.dataset == "split_cifar100": effective_cfg.update({"input_channels":3,"num_classes":100})
    try: git_commit=subprocess.check_output(["git","rev-parse","HEAD"],stderr=subprocess.DEVNULL,text=True).strip()
    except Exception: git_commit=None
    config_bytes=json.dumps(effective_cfg,sort_keys=True).encode("utf-8")
    metadata={"dataset":args.dataset,"methods":methods,"seeds":seeds,"config":effective_cfg,
              "config_sha256":hashlib.sha256(config_bytes).hexdigest(),"device":args.device,
              "torch":torch.__version__,"torchvision":torchvision.__version__,"numpy":np.__version__,
              "python":platform.python_version(),"cuda":torch.version.cuda,
              "cuda_available":torch.cuda.is_available(),
              "gpu_name":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "platform":platform.platform(),"git_commit":git_commit,"resume":args.resume,
              "command":__import__("sys").argv}
    with open(os.path.join(args.out_dir,"run_metadata.json"),"w") as f: json.dump(metadata,f,indent=2)
    print(f"\nSaved {len(all_rows)} rows to {path}")

if __name__ == "__main__": main()
