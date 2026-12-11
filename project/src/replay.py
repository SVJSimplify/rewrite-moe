from __future__ import annotations
import random
import torch


class ReservoirBuffer:
    """Class-agnostic reservoir memory with deterministic sampling state."""
    def __init__(self, capacity: int, seed: int = 17):
        self.capacity = int(capacity)
        self.rng = random.Random(seed)
        self.x, self.y, self.seen = [], [], 0

    def __len__(self):
        return len(self.x)

    def add_batch(self, x, y):
        if self.capacity <= 0:
            return
        for xi, yi in zip(x.detach().cpu(), y.detach().cpu()):
            self.seen += 1
            if len(self.x) < self.capacity:
                self.x.append(xi.clone()); self.y.append(int(yi))
            else:
                j = self.rng.randrange(self.seen)
                if j < self.capacity:
                    self.x[j] = xi.clone(); self.y[j] = int(yi)

    def sample(self, n: int, device):
        if not self.x:
            return None, None
        ids = self.rng.sample(range(len(self.x)), min(int(n), len(self.x)))
        return torch.stack([self.x[i] for i in ids]).to(device), torch.tensor([self.y[i] for i in ids], device=device)

    def state_dict(self):
        return {"capacity": self.capacity, "x": self.x, "y": self.y, "seen": self.seen, "rng": self.rng.getstate()}

    def load_state_dict(self, state):
        self.capacity, self.x, self.y, self.seen = state["capacity"], state["x"], state["y"], state["seen"]
        self.rng.setstate(state["rng"])
