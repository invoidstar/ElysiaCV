"""Shared helpers for scalar-regression counting models.

These follow the protocol of ``elysia_cv.models.counting.csnet`` so every
counting model (CSNet, TransCrowd, ...) sees the same batch layout:
``{"inputs": [B,3,H,W], "count": [B]}`` and reports ``pred_counts``.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

__all__ = [
    "collate_count_batch",
    "target_counts",
    "l1_counting_step",
    "counting_test_step",
]


def collate_count_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack fixed-size inputs and keep per-image target counts."""
    return {
        "inputs": torch.stack([sample["inputs"] for sample in batch], dim=0),
        "count": [int(sample.get("count", 0)) for sample in batch],
        "img_path": [sample.get("img_path", "") for sample in batch],
    }


def target_counts(batch: dict[str, Any], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Fetch ``batch["count"]`` as a ``[B]`` tensor on ``device``."""
    count = batch.get("count")
    if count is None:
        raise KeyError("counting model needs 'count' in the batch — use PackCountInputs.")
    if isinstance(count, torch.Tensor):
        return count.to(device=device, dtype=dtype).reshape(-1)
    return torch.as_tensor(list(count), device=device, dtype=dtype)


def l1_counting_step(
    model: nn.Module,
    batch: dict[str, Any],
    device: torch.device | None = None,
    loss_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """L1 counting loss with a configurable reduction (``sum`` matches the papers)."""
    if device is None:
        device = next(model.parameters()).device

    images = batch["inputs"].to(device)
    targets = target_counts(batch, device, images.dtype)
    preds = model(images).reshape(-1)

    reduction = getattr(model, "loss_reduction", "sum")
    weight = 1.0
    if loss_weights and "count" in loss_weights:
        weight = float(loss_weights["count"])
    loss = nn.functional.l1_loss(preds, targets, reduction=reduction) * weight

    with torch.no_grad():
        mae = (preds.detach() - targets).abs().mean()
    return {
        "loss": loss,
        "losses": {"count_l1": float(loss.detach())},
        "metrics": {"train_mae": float(mae)},
    }


@torch.no_grad()
def counting_test_step(
    model: nn.Module,
    batch: dict[str, Any],
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Predict one count per image (plus ground truth when available)."""
    if device is None:
        device = next(model.parameters()).device

    images = batch["inputs"].to(device)
    preds = model(images).reshape(-1)

    out: dict[str, Any] = {"pred_counts": preds.detach().cpu()}
    if batch.get("count") is not None:
        out["gt_counts"] = target_counts(batch, device, torch.float32).cpu()
    return out
