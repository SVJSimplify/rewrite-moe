from __future__ import annotations
import torch
import torch.nn.functional as F


class EWC:
    """Diagonal online EWC penalty with task-boundary Fisher estimation."""
    def __init__(self, model, strength=100.0, decay=1.0):
        self.strength, self.decay = float(strength), float(decay)
        self.fisher = {}
        self.anchor = {}

    def state_dict(self):
        return {"strength": self.strength, "decay": self.decay, "fisher": self.fisher, "anchor": self.anchor}

    def load_state_dict(self, state, device=None):
        self.strength, self.decay = state["strength"], state["decay"]
        self.fisher, self.anchor = state["fisher"], state["anchor"]
        if device is not None:
            self.fisher = {k:v.to(device) for k,v in self.fisher.items()}
            self.anchor = {k:v.to(device) for k,v in self.anchor.items()}

    def penalty(self, model):
        if not self.anchor:
            return next(model.parameters()).new_zeros(())
        total = next(model.parameters()).new_zeros(())
        for name, p in model.named_parameters():
            if name in self.anchor:
                total = total + (self.fisher[name] * (p - self.anchor[name]).pow(2)).sum()
        return self.strength * total

    def consolidate(self, model, loader, device, max_batches=100):
        model.eval()
        estimates = {n: torch.zeros_like(p, device=device) for n, p in model.named_parameters() if p.requires_grad}
        count = 0
        for batch_idx, (x, y) in enumerate(loader):
            if batch_idx >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            model.zero_grad(set_to_none=True)
            logits = model(x)[0]
            loss = F.cross_entropy(logits, y)
            loss.backward()
            for n, p in model.named_parameters():
                if p.grad is not None and n in estimates:
                    estimates[n] += p.grad.detach().pow(2)
            count += 1
        if count:
            for n, p in model.named_parameters():
                if n in estimates:
                    new_f = estimates[n] / count
                    self.fisher[n] = self.decay * self.fisher.get(n, torch.zeros_like(new_f)) + new_f
                    self.anchor[n] = p.detach().clone()
        model.zero_grad(set_to_none=True)


class LogitReplay:
    """Small reservoir of examples and previously observed logits for DER++-style replay."""
    def __init__(self, capacity, seed=17):
        import random
        self.capacity = int(capacity); self.rng = random.Random(seed)
        self.x, self.y, self.logits, self.seen = [], [], [], 0

    def __len__(self): return len(self.x)

    @torch.no_grad()
    def add_batch(self, x, y, logits):
        if self.capacity <= 0: return
        for xi, yi, li in zip(x.detach().cpu(), y.detach().cpu(), logits.detach().cpu()):
            self.seen += 1
            item = (xi.clone(), int(yi), li.clone())
            if len(self.x) < self.capacity:
                self.x.append(item[0]); self.y.append(item[1]); self.logits.append(item[2])
            else:
                j = self.rng.randrange(self.seen)
                if j < self.capacity:
                    self.x[j], self.y[j], self.logits[j] = item

    def sample(self, n, device):
        if not self.x: return None, None, None
        ids = self.rng.sample(range(len(self.x)), min(int(n), len(self.x)))
        return (torch.stack([self.x[i] for i in ids]).to(device),
                torch.tensor([self.y[i] for i in ids], device=device),
                torch.stack([self.logits[i] for i in ids]).to(device))

    def state_dict(self):
        return {"capacity": self.capacity, "x": self.x, "y": self.y, "logits": self.logits, "seen": self.seen, "rng": self.rng.getstate()}

    def load_state_dict(self, state):
        self.capacity, self.x, self.y = state["capacity"], state["x"], state["y"]
        self.logits, self.seen = state["logits"], state["seen"]
        self.rng.setstate(state["rng"])
