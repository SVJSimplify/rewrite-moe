from __future__ import annotations
import copy
import math
import torch
import torch.nn.functional as F


def _loss(model, x, y, aux_weight):
    logits, aux = model(x)
    return F.cross_entropy(logits, y) + aux_weight * aux


def buffer_loss(model, buffer, device, batch_size=256):
    if len(buffer) == 0:
        return None
    model.eval()
    losses = []
    with torch.no_grad():
        for start in range(0, len(buffer.x), batch_size):
            xs = torch.stack(buffer.x[start:start + batch_size]).to(device)
            ys = torch.tensor(buffer.y[start:start + batch_size], device=device)
            losses.append(F.cross_entropy(model(xs)[0], ys).item())
    return sum(losses) / len(losses)


def _state_is_finite(state):
    return all(not value.is_floating_point() or torch.isfinite(value).all().item()
               for value in state.values())


def _interpolate_state(before_state, candidate_state, scale):
    """Interpolate floating tensors; retain pre-update discrete buffers."""
    result = {}
    for key, before in before_state.items():
        candidate = candidate_state[key]
        if before.is_floating_point() or before.is_complex():
            result[key] = before + scale * (candidate - before)
        else:
            result[key] = before.clone()
    return result


def backtracking_guard(model, model_snapshot, optimizer, optimizer_snapshot, buffer,
                       device, tolerance, max_steps=8, min_scale=1.0 / 256.0):
    """Accept the full update or the largest tested interpolated update within replay budget.

    Returns diagnostics. If no positive tested scale satisfies the replay-loss budget,
    restores both model and optimizer exactly.
    """
    candidate_state = copy.deepcopy(model.state_dict())
    candidate_loss = buffer_loss(model, buffer, device)
    finite = _state_is_finite(candidate_state)
    if finite and math.isfinite(candidate_loss) and candidate_loss <= tolerance + buffer_loss_from_snapshot(
            model, model_snapshot, buffer, device):
        return {"accepted": True, "accepted_scale": 1.0,
                "candidate_buffer_loss": candidate_loss, "final_buffer_loss": candidate_loss,
                "guard_reason": "full_update_within_budget"}

    # Re-evaluate the exact baseline after restoring the snapshot. This also makes
    # the budget definition explicit: baseline replay loss + configured tolerance.
    model.load_state_dict(model_snapshot)
    baseline_loss = buffer_loss(model, buffer, device)
    budget = baseline_loss + tolerance
    for step in range(1, max_steps + 1):
        scale = 0.5 ** step
        if scale < min_scale:
            break
        interpolated = _interpolate_state(model_snapshot, candidate_state, scale)
        model.load_state_dict(interpolated)
        trial_loss = buffer_loss(model, buffer, device)
        if _state_is_finite(model.state_dict()) and math.isfinite(trial_loss) and trial_loss <= budget:
            # Keep the candidate optimizer moments: they encode the gradients that
            # produced this accepted direction. Only the parameter displacement is
            # shortened by the line search.
            return {"accepted": True, "accepted_scale": scale,
                    "candidate_buffer_loss": candidate_loss, "final_buffer_loss": trial_loss,
                    "guard_reason": "backtracked_update_within_budget"}

    model.load_state_dict(model_snapshot)
    optimizer.load_state_dict(optimizer_snapshot)
    final_loss = buffer_loss(model, buffer, device)
    return {"accepted": False, "accepted_scale": 0.0,
            "candidate_buffer_loss": candidate_loss, "final_buffer_loss": final_loss,
            "guard_reason": "no_positive_step_within_budget"}


def buffer_loss_from_snapshot(model, snapshot, buffer, device):
    """Measure baseline loss without leaving the model in a modified state."""
    current = copy.deepcopy(model.state_dict())
    model.load_state_dict(snapshot)
    value = buffer_loss(model, buffer, device)
    model.load_state_dict(current)
    return value


@torch.no_grad()
def probe_accuracy(model, probe, device):
    """Accuracy on a fixed probe (x, y) of the current task; None when no probe."""
    if probe is None:
        return None
    was_training = model.training
    model.eval()
    x, y = probe
    acc = (model(x.to(device))[0].argmax(1) == y.to(device)).float().mean().item()
    model.train(was_training)
    return acc


def train_task(model, loader, optimizer, device, method, buffer, cfg, ewc=None, task_probe=None):
    """Train one task; guarded methods use replay-budget backtracking per epoch.

    task_probe is an optional fixed (x, y) sample of the current task. When given,
    guarded epochs record current-task accuracy of the unguarded candidate and of
    the state the guard finally kept, which localizes guard-induced underfitting.
    """
    history = {"accepted_epochs": 0, "rolled_back_epochs": 0,
               "buffer_loss_before": None, "buffer_loss_after": None,
               "candidate_buffer_loss": None, "accepted_scales": [],
               "guard_reasons": [], "mean_train_loss": 0.0,
               "epoch_buffer_loss_before": [], "epoch_candidate_buffer_loss": [],
               "epoch_final_buffer_loss": [], "epoch_candidate_task_accuracy": [],
               "epoch_kept_task_accuracy": []}
    losses = []
    interval = cfg.get("guard_interval_steps")  # None: one transaction per epoch (v0.3 behaviour)
    guarded = method in {"rewrite_moe", "moe_guard"} and len(buffer) > 0
    state = {}

    def open_transaction():
        if guarded:
            state["before_loss"] = buffer_loss(model, buffer, device)
            state["model"] = copy.deepcopy(model.state_dict())
            state["optimizer"] = copy.deepcopy(optimizer.state_dict())
        model.train()

    def close_transaction():
        before_loss, model_snapshot, opt_snapshot = state["before_loss"], state["model"], state["optimizer"]
        candidate_task_accuracy = probe_accuracy(model, task_probe, device)
        result = backtracking_guard(
            model, model_snapshot, optimizer, opt_snapshot, buffer, device,
            tolerance=cfg["rewrite_tolerance"],
            max_steps=cfg.get("rewrite_backtracking_steps", 8),
            min_scale=cfg.get("rewrite_min_step_scale", 1.0 / 256.0),
        )
        history["buffer_loss_before"] = before_loss
        history["buffer_loss_after"] = result["final_buffer_loss"]
        history["candidate_buffer_loss"] = result["candidate_buffer_loss"]
        history["accepted_scales"].append(result["accepted_scale"])
        history["epoch_buffer_loss_before"].append(before_loss)
        history["epoch_candidate_buffer_loss"].append(result["candidate_buffer_loss"])
        history["epoch_final_buffer_loss"].append(result["final_buffer_loss"])
        history["epoch_candidate_task_accuracy"].append(candidate_task_accuracy)
        history["epoch_kept_task_accuracy"].append(probe_accuracy(model, task_probe, device))
        history["guard_reasons"].append(result["guard_reason"])
        if result["accepted"]:
            history["accepted_epochs"] += 1
        else:
            history["rolled_back_epochs"] += 1

    for _epoch in range(cfg["epochs"]):
        open_transaction()
        steps_in_transaction = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(model, x, y, cfg["aux_weight"])
            if method in {"replay", "moe_replay", "moe_guard", "moe_allocate", "rewrite_moe", "derpp"} and len(buffer):
                sampled = buffer.sample(cfg["replay_batch_size"], device)
                if method == "derpp":
                    bx, by, blogits = sampled
                    if bx is not None:
                        logits, _aux = model(bx)
                        loss = loss + cfg.get("derpp_alpha", 0.5) * F.cross_entropy(logits, by)
                        loss = loss + cfg.get("derpp_beta", 0.5) * F.mse_loss(logits, blogits)
                else:
                    bx, by = sampled
                    if bx is not None:
                        combined_x, combined_y = torch.cat([x, bx], dim=0), torch.cat([y, by], dim=0)
                        loss = _loss(model, combined_x, combined_y, cfg["aux_weight"])
            if method == "ewc" and ewc is not None:
                loss = loss + ewc.penalty(model)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss in {method}; refusing to update weights")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            losses.append(float(loss.detach().item()))
            steps_in_transaction += 1
            if guarded and interval and steps_in_transaction >= int(interval):
                close_transaction()
                open_transaction()
                steps_in_transaction = 0
        if guarded and steps_in_transaction > 0:
            close_transaction()
    history["mean_train_loss"] = sum(losses) / max(1, len(losses))
    return history


def estimate_capacity_scores(model, loader, device):
    """Combine expert routing demand and first-layer gradient signal for allocation."""
    if not hasattr(model, "capacity"):
        return None
    model.eval()
    route = torch.zeros(model.num_experts, device=device)
    grad_norm = torch.zeros(model.num_experts, device=device)
    batches = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        model.zero_grad(set_to_none=True)
        logits = model(x)[0]
        F.cross_entropy(logits, y).backward()
        route += model.route_counts(x).to(device).float()
        for i, expert in enumerate(model.experts):
            if expert.fc1.weight.grad is not None:
                grad_norm[i] += expert.fc1.weight.grad.norm()
        batches += 1
        if batches >= 8:
            break
    route = route / route.sum().clamp_min(1)
    grad_norm = grad_norm / max(1, batches)
    grad_norm = grad_norm / grad_norm.sum().clamp_min(1e-8)
    scores = 0.5 * route + 0.5 * grad_norm
    scores = torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    model.zero_grad(set_to_none=True)
    return scores


def guarded_reallocate(model, loader, buffer, device, cfg):
    """Attempt one fixed-pool rank-slot move; rollback if old-memory loss degrades."""
    if not hasattr(model, "reallocate_one") or len(buffer) == 0:
        return {"allocation_moved": False, "allocation_accepted": False, "capacity_before": None, "capacity_after": None}
    before = buffer_loss(model, buffer, device)
    state = copy.deepcopy(model.state_dict())
    scores = estimate_capacity_scores(model, loader, device)
    proposal = model.reallocate_one(scores)
    moved = bool(proposal.get("moved"))
    if not moved:
        return {"allocation_moved": False, "allocation_accepted": False,
                "capacity_before": json_capacity(model), "capacity_after": json_capacity(model),
                "allocation_reason": proposal.get("reason", "not_moved")}
    after = buffer_loss(model, buffer, device)
    accepted = after <= before + cfg["rewrite_tolerance"]
    if not accepted:
        model.load_state_dict(state)
    return {"allocation_moved": True, "allocation_accepted": accepted,
            "capacity_before": _capacity_from_state(state), "capacity_after": json_capacity(model),
            "allocation_donor": proposal["donor"], "allocation_receiver": proposal["receiver"],
            "allocation_guard_loss_before": before, "allocation_guard_loss_after": after}


def _capacity_from_state(state):
    owner = state.get("slot_owner")
    if owner is None:
        return None
    return torch.bincount(owner, minlength=int(owner.max().item()) + 1).tolist()


def json_capacity(model):
    return model.capacity() if hasattr(model, "capacity") else None


def reallocate_unchecked(model, loader, device):
    """Ablation: move one slot using the allocator without a replay-loss guard."""
    if not hasattr(model, "reallocate_one"):
        return {"allocation_moved": False, "allocation_accepted": False}
    scores = estimate_capacity_scores(model, loader, device)
    proposal = model.reallocate_one(scores)
    moved = bool(proposal.get("moved"))
    return {"allocation_moved": moved, "allocation_accepted": moved,
            "capacity_after": json_capacity(model),
            "allocation_donor": proposal.get("donor"),
            "allocation_receiver": proposal.get("receiver"),
            "allocation_reason": proposal.get("reason")}
