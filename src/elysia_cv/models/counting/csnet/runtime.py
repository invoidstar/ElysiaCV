"""Runtime glue for CSNet — build / train-step / test-step.

The model consumes ``[B, 3, H, W]`` images and returns one count per image, so
the training step is a plain supervised L1 regression against the per-image
target count carried by the counting datasets (``batch["count"]``).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from elysia_cv.models.counting.csnet.model import CSNet

__all__ = ["build_model", "forward_train", "forward_test", "CSNet"]

# keys forwarded from ``cfg.model`` into the constructor
_MODEL_KEYS = (
    "hidden_size",
    "patch_sizes",
    "mixer_layers",
    "fusion_layers",
    "input_size",
    "head_hidden",
    "num_bins",
    "pretrained",
    "mixer_token_ratio",
    "mixer_channel_ratio",
    "fusion_token_ratio",
    "fusion_channel_ratio",
    "drop",
    "head_drop",
)


def build_model(cfg: dict[str, Any] | None = None, **overrides: Any) -> CSNet:
    """Build a CSNet from a ``{"model": {...}}`` config dict."""
    model_cfg: dict[str, Any] = {}
    if cfg is not None:
        model_cfg = dict(cfg.get("model", cfg))
    model_cfg.pop("type", None)
    model_cfg.pop("variant", None)
    model_cfg.pop("num_classes", None)   # single-channel counting head
    model_cfg.pop("loss_weights", None)
    model_cfg.pop("backbone", None)
    model_cfg.pop("neck", None)
    model_cfg.pop("head", None)

    kwargs = dict(model_cfg.pop("kwargs", {}) or {})
    for key in _MODEL_KEYS:
        if key in model_cfg:
            kwargs[key] = model_cfg.pop(key)
    kwargs.update({k: v for k, v in overrides.items() if v is not None})

    # training-time switches are not constructor arguments
    loss_reduction = str(kwargs.pop("loss_reduction", model_cfg.pop("loss_reduction", "sum")))

    for key in ("patch_sizes",):
        if key in kwargs and kwargs[key] is not None:
            kwargs[key] = tuple(int(v) for v in kwargs[key])

    model = CSNet(**kwargs)
    model._is_counting = True
    model.loss_reduction = loss_reduction
    return model


def collate_count_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack fixed-size counting inputs and keep per-image target counts."""
    return {
        "inputs": torch.stack([sample["inputs"] for sample in batch], dim=0),
        "count": [int(sample.get("count", 0)) for sample in batch],
        "img_path": [sample.get("img_path", "") for sample in batch],
    }


# ---------------------------------------------------------------------------
# train / eval steps
# ---------------------------------------------------------------------------


def _target_counts(batch: dict[str, Any], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    count = batch.get("count")
    if count is None:
        raise KeyError("CSNet needs 'count' in the batch — use PackCountInputs.")
    if isinstance(count, torch.Tensor):
        return count.to(device=device, dtype=dtype).reshape(-1)
    return torch.as_tensor(list(count), device=device, dtype=dtype)


def forward_train(
    model: nn.Module,
    batch: dict[str, Any],
    *,
    device: torch.device | None = None,
    loss_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """L1 counting loss (``reduction="sum"`` by default, as in the paper)."""
    if device is None:
        device = next(model.parameters()).device

    images = batch["inputs"].to(device)
    targets = _target_counts(batch, device, images.dtype)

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
def forward_test(
    model: nn.Module,
    batch: dict[str, Any],
    *,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Predict one count per image (plus ground truth when available)."""
    if device is None:
        device = next(model.parameters()).device

    images = batch["inputs"].to(device)
    preds = model(images).reshape(-1)

    out: dict[str, Any] = {"pred_counts": preds.detach().cpu()}
    if batch.get("count") is not None:
        out["gt_counts"] = _target_counts(batch, device, torch.float32).cpu()
    return out
