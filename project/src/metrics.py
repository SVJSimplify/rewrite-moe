from __future__ import annotations
import torch


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = loss_sum = 0.0
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        loss_sum += criterion(logits, y).item()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return {"accuracy": correct / max(total, 1), "loss": loss_sum / max(total, 1)}


def continual_metrics(acc_matrix):
    """Compute average accuracy, signed forgetting, nonnegative forgetting, and BWT.

    acc_matrix[t][j] is accuracy on task j after finishing task t. Signed forgetting
    retains the legacy definition and may be negative. Nonnegative forgetting clips
    per-task negative values to zero. Backward transfer (BWT) is final accuracy minus
    accuracy immediately after each task was first learned.
    """
    t = len(acc_matrix)
    if not t:
        return {"average_accuracy": 0.0, "forgetting": 0.0,
                "forgetting_nonnegative": 0.0, "backward_transfer": 0.0}
    final_values = list(acc_matrix[-1])
    avg = sum(final_values) / len(final_values)
    signed_forgetting = []
    clipped_forgetting = []
    backward_transfer = []
    for j in range(t - 1):
        best = max(acc_matrix[k][j] for k in range(j, t - 1))
        final = acc_matrix[-1][j]
        signed_forgetting.append(best - final)
        clipped_forgetting.append(max(0.0, best - final))
        backward_transfer.append(final - acc_matrix[j][j])
    denom = max(1, len(signed_forgetting))
    return {
        "average_accuracy": avg,
        "forgetting": sum(signed_forgetting) / denom,
        "forgetting_nonnegative": sum(clipped_forgetting) / denom,
        "backward_transfer": sum(backward_transfer) / denom,
    }
