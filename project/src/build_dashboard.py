"""Build the static Research Observatory from results.json (written by src.figures).

Usage: python -m src.build_dashboard results/figures/results.json --out dashboard/index.html
Verdicts are computed from the data with fixed rules; edit the rules, not the text.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def paired(summary, a, b, key="average_accuracy"):
    if a not in summary or b not in summary:
        return None
    sa, sb = summary[a][key]["seeds"], summary[b][key]["seeds"]
    common = sorted(set(sa) & set(sb))
    d = np.array([sa[s] - sb[s] for s in common])
    return {"mean": float(d.mean()), "sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
            "pos": int((d > 0).sum()), "n": len(d)}


def verdict(d, higher_is_better=True, unit="pp"):
    if d is None:
        return "no data", "plan", "not run"
    m = d["mean"] * 100 * (1 if higher_is_better else -1)
    wins = d["pos"] if higher_is_better else d["n"] - d["pos"]
    txt = f"{d['mean']*100:+.2f} {unit} (sd {d['sd']*100:.2f}), better on {wins}/{d['n']} seeds"
    if m > 0 and wins >= d["n"] - 1 and abs(d["mean"]) > d["sd"] / max(1, np.sqrt(d["n"])):
        return txt, "ok", "supported"
    if m < 0 and wins <= 1:
        return txt, "bad", "not supported"
    return txt, "warn", "inconclusive"


def build_verdicts(payload):
    S, rows = payload["summary"], payload["rows"]
    out = []
    rm = [r for r in rows if r["method"] == "rewrite_moe"]
    const = all(r.get("parameter_count") == rm[0].get("parameter_count") for r in rm) if rm else False
    slots = {sum(json.loads(r["expert_capacity"])) for r in rm if r.get("expert_capacity")}
    out.append(["H1 Bounded update capacity",
                f"parameter count constant across tasks: {const}; slot totals seen: {sorted(slots)}",
                "ok" if const and len(slots) == 1 else "bad", "supported" if const and len(slots) == 1 else "not supported"])
    t, c, s = verdict(paired(S, "rewrite_moe", "moe_guard"))
    out.append(["H2 Adaptive allocation", "rewrite_moe − moe_guard (allocation on vs off, guard on): " + t, c, s])
    t, c, s = verdict(paired(S, "rewrite_moe", "moe_replay", "forgetting_nonnegative"), higher_is_better=False)
    out.append(["H3 Retention vs matched baseline", "forgetting, rewrite_moe − moe_replay: " + t, c, s])
    t, c, s = verdict(paired(S, "moe_guard", "moe_replay", "forgetting_nonnegative"), higher_is_better=False)
    out.append(["H4 Update safety", "forgetting, moe_guard − moe_replay: " + t, c, s])
    fresh = [r["fresh_process_max_logit_error"] for r in rows if r.get("fresh_process_max_logit_error") is not None]
    ok = bool(fresh) and max(fresh) < 1e-4
    out.append(["H5 Persistence", f"{len(fresh)} fresh-process reloads, max |Δlogit| {max(fresh):.1e}" if fresh else "no fresh-process reloads",
                "ok" if ok else "bad", "supported" if ok else "not supported"])
    t, c, s = verdict(paired(S, "rewrite_moe", "moe_replay"))
    out.insert(0, ["Primary: final accuracy vs moe_replay", t, c, s])
    return out


ISSUES = [
    ["Dense compute.", "All four experts run on every input; routing is sparse but no compute is saved."],
    ["Guard scope.", "The guard protects the replay sample (≤1000 stored examples), not every past example or task."],
    ["Moved slots keep trained weights.", "Reallocation reassigns a trained A/B pair to a new expert, so a move changes that expert's function; it is guarded only by replay loss."],
    ["One dataset.", "Confirmatory runs cover Split-MNIST only; the protocol asks for a second real dataset."],
    ["Storage is not fixed.", "Trainable parameters are constant, but replay memory, optimizer state and checkpoints are separate costs (see Persistence)."],
    ["CPU timing.", "Times were measured on a 4-core CPU with two runs sharing it; compare methods to each other, not to other hardware."],
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results")
    p.add_argument("--out", default=os.path.join(ROOT, "dashboard", "index.html"))
    p.add_argument("--figure-base", default="../results/figures/")
    a = p.parse_args()
    payload = json.load(open(a.results))
    payload["verdicts"] = build_verdicts(payload)
    payload["issues"] = ISSUES
    payload["figure_base"] = a.figure_base
    payload["planned"] = [{"dataset": d, "methods": "moe_replay, rewrite_moe", "seeds": "17, 23, 41, 59, 71"}
                          for d in ("split_fashion_mnist", "permuted_mnist", "split_cifar100")]
    payload["reproduce"] = ("pip install -r requirements.txt\n"
                            "python -m pytest -q\n"
                            "python -m src.benchmark --methods moe_replay,rewrite_moe,moe_guard,moe_allocate \\\n"
                            "  --seeds 17,23,41,59,71 --config configs/split_mnist.json --out-dir results/split_mnist_v04/primary\n"
                            "python -m src.figures results/split_mnist_v04/*/metrics.csv --out results/figures\n"
                            "python -m src.build_dashboard results/figures/results.json")
    html = open(os.path.join(ROOT, "dashboard", "template.html")).read()
    html = html.replace("/*__RESULTS__*/null", json.dumps(payload).replace("</", "<\\/"))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write(html)
    for v in payload["verdicts"]:
        print(f"{v[3]:>14} | {v[0]} | {v[1]}")


if __name__ == "__main__":
    main()
