"""Fresh-process persistence check: load a checkpoint in a new interpreter and emit logits.

Usage: python -m src.verify_restart CHECKPOINT PROBE_IN LOGITS_OUT
PROBE_IN holds a tensor of inputs; LOGITS_OUT receives the reloaded model's logits.
"""
import sys
import torch
from src.models import build_model


def main(checkpoint_path, probe_path, out_path):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(saved["method"], saved["config"])
    model.load_state_dict(saved["model"])
    model.eval()
    probe = torch.load(probe_path, map_location="cpu")
    with torch.no_grad():
        torch.save(model(probe)[0], out_path)


if __name__ == "__main__":
    main(*sys.argv[1:4])
