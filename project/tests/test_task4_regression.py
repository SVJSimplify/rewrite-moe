"""Regression tests for the v0.3 Split-MNIST Task 4 collapse.

Cause (seed 17, v0.3.1): one guard transaction spanned a whole epoch (~93 steps).
Learning new classes raised replay loss beyond the absolute 0.02 budget, so
backtracking kept only 1/8-1/16 of the update and Task 4 accuracy fell to ~0%
although the unguarded candidate reached ~99%. guard_interval_steps bounds the
transaction length with the same budget.
"""
import json
import os
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from src.models import build_model
from src.replay import ReservoirBuffer
from src.train import train_task

CFG = {"hidden": 32, "num_experts": 4, "top_k": 2, "rank_budget": 8, "min_rank_per_expert": 1,
       "epochs": 1, "replay_batch_size": 8, "lr": 1e-3, "weight_decay": 0.0, "grad_clip": 5.0,
       "aux_weight": 0.0, "rewrite_tolerance": 0.02, "rewrite_backtracking_steps": 8,
       "rewrite_min_step_scale": 1 / 256}


def _loader(classes, n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.tensor(classes).repeat_interleave(n // len(classes))
    x = torch.randn(len(y), 1, 28, 28, generator=g) * 0.1 + y.view(-1, 1, 1, 1).float()
    return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)


def _guarded_history(interval):
    torch.manual_seed(0)
    model = build_model("rewrite_moe", CFG)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"])
    buffer = ReservoirBuffer(32, seed=0)
    for x, y in _loader([0, 1]):
        buffer.add_batch(x, y)
    cfg = dict(CFG, guard_interval_steps=interval)
    loader = _loader([2, 3], seed=1)
    probe = next(iter(DataLoader(loader.dataset, batch_size=64)))
    return train_task(model, loader, opt, "cpu", "rewrite_moe", buffer, cfg, task_probe=probe)


def test_default_guard_is_one_transaction_per_epoch():
    hist = _guarded_history(None)
    assert len(hist["accepted_scales"]) == CFG["epochs"]


def test_guard_interval_splits_epoch_into_bounded_transactions():
    hist = _guarded_history(2)  # 8 steps per epoch -> 4 transactions
    assert len(hist["accepted_scales"]) == 4
    assert len(hist["epoch_kept_task_accuracy"]) == 4
    assert all(0.0 <= s <= 1.0 for s in hist["accepted_scales"])


def test_guard_records_candidate_and_kept_task_accuracy():
    hist = _guarded_history(None)
    assert hist["epoch_candidate_task_accuracy"][0] is not None
    assert hist["epoch_kept_task_accuracy"][0] is not None


MNIST = os.environ.get("REWRITE_MNIST_ROOT", os.path.expanduser("~/.cache/rewrite-moe/data"))


@pytest.mark.skipif(not os.path.isdir(os.path.join(MNIST, "MNIST")), reason="real MNIST not available")
def test_split_mnist_seed17_task4_is_learned_with_bounded_guard(tmp_path):
    """Slow (~1 min CPU): reproduces the original failure setting end-to-end."""
    from src.benchmark import run_one
    with open(os.path.join(os.path.dirname(__file__), "..", "configs", "split_mnist.json")) as f:
        cfg = json.load(f)
    assert cfg.get("guard_interval_steps"), "Split-MNIST config must bound guard transactions"
    rows = run_one("rewrite_moe", 17, cfg, MNIST, str(tmp_path), "cpu", "split_mnist")
    assert rows[3]["prebuffer_test_accuracy"] > 0.9
    assert rows[3]["guard_reasons"] != "[]"
