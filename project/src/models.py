from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ImageEncoder(nn.Module):
    """Small shared image encoder; identity/flatten for MNIST, compact CNN for RGB."""
    def __init__(self, input_channels=1, hidden=256):
        super().__init__()
        self.input_channels = int(input_channels)
        if self.input_channels == 1:
            self.network = nn.Flatten()
            self.output_dim = 28 * 28
        elif self.input_channels == 3:
            self.network = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
                nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(96 * 4 * 4, hidden), nn.ReLU(),
            )
            self.output_dim = hidden
        else:
            raise ValueError(f"Unsupported input_channels={input_channels}")

    def forward(self, x):
        return self.network(x)


class MLP(nn.Module):
    def __init__(self, hidden: int = 256, num_classes: int = 10, input_channels: int = 1):
        super().__init__()
        self.encoder = ImageEncoder(input_channels, hidden)
        self.net = nn.Sequential(nn.Linear(self.encoder.output_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, num_classes))

    def forward(self, x):
        return self.net(self.encoder(x)), x.new_zeros(())


class Expert(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 256, num_classes: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, num_classes)

    def forward(self, features, first_layer_delta=None):
        h = self.fc1(features)
        if first_layer_delta is not None:
            h = h + first_layer_delta
        h = F.gelu(h)
        h = F.gelu(self.fc2(h))
        return self.fc3(h)


class SparseMoE(nn.Module):
    """Top-k routed MoE. Routing is sparse; reference implementation evaluates all experts."""
    def __init__(self, num_experts=4, top_k=2, hidden=256, num_classes=10, input_channels=1):
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")
        self.num_experts, self.top_k, self.hidden = num_experts, top_k, hidden
        self.encoder = ImageEncoder(input_channels, hidden)
        self.input_dim = self.encoder.output_dim
        self.router = nn.Sequential(nn.Linear(self.input_dim, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, num_experts))
        self.experts = nn.ModuleList([Expert(self.input_dim, hidden, num_classes) for _ in range(num_experts)])

    def _features(self, x):
        return self.encoder(x)

    def _route(self, features):
        probs = torch.softmax(self.router(features), dim=-1)
        weights, indices = torch.topk(probs, self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return probs, weights, indices

    def forward(self, x):
        features = self._features(x)
        probs, weights, indices = self._route(features)
        outputs = torch.stack([expert(features) for expert in self.experts], dim=1)
        selected = outputs.gather(1, indices.unsqueeze(-1).expand(-1, -1, outputs.size(-1)))
        logits = (selected * weights.unsqueeze(-1)).sum(dim=1)
        importance = probs.mean(dim=0)
        load = F.one_hot(indices, num_classes=self.num_experts).float().mean(dim=(0, 1))
        aux = self.num_experts * torch.sum(importance * load)
        return logits, aux

    @torch.no_grad()
    def route_counts(self, x):
        features = self._features(x)
        _, _, indices = self._route(features)
        return torch.bincount(indices.reshape(-1), minlength=self.num_experts).cpu()


class RewriteMoE(SparseMoE):
    """MoE with a fixed pool of low-rank plasticity slots assigned to experts.

    The pool contains rank_budget A/B pairs in total. Reallocation changes the
    owner of a slot; it does not create parameters. Each slot contributes a
    low-rank residual to one expert's first layer.
    """
    def __init__(self, num_experts=4, top_k=2, hidden=256, num_classes=10, input_channels=1,
                 rank_budget=16, min_rank_per_expert=1):
        super().__init__(num_experts, top_k, hidden, num_classes, input_channels)
        if rank_budget < num_experts * min_rank_per_expert:
            raise ValueError("rank_budget must be >= num_experts * min_rank_per_expert")
        self.rank_budget = int(rank_budget)
        self.min_rank_per_expert = int(min_rank_per_expert)
        self.adapter_A = nn.Parameter(torch.empty(rank_budget, self.input_dim))
        self.adapter_B = nn.Parameter(torch.zeros(rank_budget, hidden))
        nn.init.kaiming_uniform_(self.adapter_A, a=5 ** 0.5)
        self.register_buffer("slot_owner", torch.arange(rank_budget) % num_experts)

    def forward(self, x):
        features = self._features(x)
        probs, weights, indices = self._route(features)
        coefficients = F.linear(features, self.adapter_A)
        outputs = []
        for expert_id, expert in enumerate(self.experts):
            slot_mask = self.slot_owner == expert_id
            delta = coefficients[:, slot_mask] @ self.adapter_B[slot_mask] if bool(slot_mask.any()) else None
            outputs.append(expert(features, delta))
        outputs = torch.stack(outputs, dim=1)
        selected = outputs.gather(1, indices.unsqueeze(-1).expand(-1, -1, outputs.size(-1)))
        logits = (selected * weights.unsqueeze(-1)).sum(dim=1)
        importance = probs.mean(dim=0)
        load = F.one_hot(indices, num_classes=self.num_experts).float().mean(dim=(0, 1))
        aux = self.num_experts * torch.sum(importance * load)
        return logits, aux

    @torch.no_grad()
    def capacity(self):
        return torch.bincount(self.slot_owner, minlength=self.num_experts).cpu().tolist()

    @torch.no_grad()
    def reallocate_one(self, scores):
        """Move one plasticity slot from lowest-scoring donor to highest-scoring receiver."""
        scores = torch.as_tensor(scores, device=self.slot_owner.device, dtype=torch.float32)
        counts = torch.bincount(self.slot_owner, minlength=self.num_experts)
        donors = [i for i in range(self.num_experts) if counts[i] > self.min_rank_per_expert]
        if not donors:
            return {"moved": False, "reason": "minimum_capacity_constraint", "capacity": self.capacity()}
        donor = min(donors, key=lambda i: float(scores[i]))
        receiver = int(torch.argmax(scores).item())
        if donor == receiver:
            return {"moved": False, "reason": "no_better_receiver", "capacity": self.capacity()}
        slot = int(torch.where(self.slot_owner == donor)[0][-1].item())
        self.slot_owner[slot] = receiver
        return {"moved": True, "donor": donor, "receiver": receiver, "slot": slot, "capacity": self.capacity()}


def build_model(name: str, cfg: dict):
    common = {"hidden": cfg["hidden"], "num_classes": cfg.get("num_classes", 10),
              "input_channels": cfg.get("input_channels", 1)}
    if name in {"finetune", "replay", "frozen", "ewc"}:
        return MLP(**common)
    if name in {"moe", "derpp"}:
        return SparseMoE(num_experts=cfg["num_experts"], top_k=cfg["top_k"], **common)
    if name in {"moe_replay", "moe_guard", "moe_allocate", "rewrite_moe"}:
        # Architecture-matched static-vs-adaptive comparison.
        return RewriteMoE(num_experts=cfg["num_experts"], top_k=cfg["top_k"],
                          rank_budget=cfg.get("rank_budget", 16),
                          min_rank_per_expert=cfg.get("min_rank_per_expert", 1), **common)
    raise ValueError(f"Unknown method: {name}")
