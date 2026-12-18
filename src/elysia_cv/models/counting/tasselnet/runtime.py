"""Runtime glue for TasselNetV2 — build / train-step / test-step / collate."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from elysia_cv.models.counting.tasselnet.model import TasselNetV2

__all__ = [
    "TasselNetV2",
    "build_model",
    "forward_train",
    "forward_test",
    "collate_local_count_batch",
]


def build_model(cfg: dict[str, Any] | None = None, **overrides: Any) -> TasselNetV2:
    """Build a TasselNetV2 from a ``{"model": {...}}`` config dict."""
    model_cfg: dict[str, Any] = {}
    if cfg is not None:
        model_cfg = dict(cfg.get("model", cfg))

    for key in ("num_classes", "loss_weights", "backbone", "neck", "head"):
        model_cfg.pop(key, None)

    kwargs: dict[str, Any] = {}
    for key in ("pretrained", "hidden_channels", "init_bias"):
        if key in model_cfg:
            kwargs[key] = model_cfg.pop(key)
    kwargs.update(model_cfg.pop("kwargs", {}) or {})
    kwargs.update({k: v for k, v in overrides.items() if v is not None})
    for key in ("loss_reduction", "arch", "type"):
        kwargs.pop(key, None)

    model = TasselNetV2(**kwargs)
    model._is_counting = True
    model._forward_test_fn = forward_test
    return model


def collate_local_count_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack images and their patch-count maps (all maps share one grid)."""
    return {
        "inputs": torch.stack([sample["inputs"] for sample in batch], dim=0),
        "gt_local_count": torch.stack([sample["gt_local_count"] for sample in batch], dim=0),
        "count": [int(sample.get("count", 0)) for sample in batch],
        "img_path": [sample.get("img_path", "") for sample in batch],
    }


def forward_train(
    model: nn.Module,
    batch: dict[str, Any],
    *,
    device: torch.device | None = None,
    loss_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """L1 between predicted and ground-truth *image* counts.

    The loss is taken on the sum of the patch-count map, not per patch.  A
    dense per-patch L1 is a trap here: at 512 input the map is 64x64 = 4,096
    cells for ~42 heads, so ~99% of cells have target 0 and the L1 optimum of
    those cells is exactly 0.  Their gradient (+1 each) swamps the handful of
    occupied cells, every pre-activation goes negative and the ReLU head
    flat-lines at zero for good -- that is what happened to the first run
    (MAE 41.77, predictions identically 0).  Summing first keeps every cell's
    gradient informative and matches the reference objective, where TasselNet
    regresses the image count with the patch map only as an intermediate.

    TasselNetV2 uses L1 rather than L2 because the count is a small integer and
    squared error over-weights the rare dense images.
    """
    if device is None:
        device = next(model.parameters()).device

    images = batch["inputs"].to(device)
    gt = batch["gt_local_count"].to(device, dtype=torch.float32)

    pred = model(images)
    if pred.shape[-2:] != gt.shape[-2:]:
        gt = F.interpolate(gt.unsqueeze(1), size=pred.shape[-2:], mode="area").squeeze(1)

    pred_counts = pred.flatten(1).sum(1)
    per_image = (pred_counts - gt.reshape(gt.shape[0], -1).sum(1)).abs()
    loss = per_image.mean()

    weight = 1.0
    if loss_weights and "count" in loss_weights:
        weight = float(loss_weights["count"])

    with torch.no_grad():
        gt_counts = torch.as_tensor(list(batch["count"]), device=device, dtype=torch.float32)
        mae = (pred_counts - gt_counts).abs().mean()

    return {
        "loss": loss * weight,
        "losses": {"image_count_l1": float(loss.detach())},
        "metrics": {"train_mae": float(mae)},
    }


@torch.no_grad()
def forward_test(
    model: nn.Module,
    batch: dict[str, Any],
    *,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Image count = sum of the patch-count map (threshold-free)."""
    if device is None:
        device = next(model.parameters()).device

    images = batch["inputs"].to(device)
    preds = model(images).flatten(1).sum(1)

    result: dict[str, Any] = {"pred_counts": preds.detach().cpu()}
    if batch.get("count") is not None:
        result["gt_counts"] = torch.as_tensor(
            list(batch["count"]), dtype=torch.float32,
        ).reshape(-1)
    return result
