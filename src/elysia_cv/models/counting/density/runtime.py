"""Runtime glue for density-map counting models (MCNN / CSRNet)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from elysia_cv.models.counting.density.model import CSRNet, MCNN

__all__ = ["build_model", "forward_train", "forward_test", "collate_density_batch", "MCNN", "CSRNet"]

_MODEL_KEYS = ("kernel_sizes", "fuse", "pretrained", "backend_channels")

_ARCHS = {"mcnn": MCNN, "csrnet": CSRNet}


def build_model(cfg: dict[str, Any] | None = None, **overrides: Any) -> nn.Module:
    """Build MCNN/CSRNet from ``model.arch`` in the config."""
    model_cfg: dict[str, Any] = {}
    if cfg is not None:
        model_cfg = dict(cfg.get("model", cfg))

    for key in ("num_classes", "loss_weights", "backbone", "neck", "head"):
        model_cfg.pop(key, None)

    kwargs: dict[str, Any] = {}
    for key in _MODEL_KEYS:
        if key in model_cfg:
            kwargs[key] = model_cfg.pop(key)
    # model.kwargs wins over top-level keys (schema only keeps a fixed set)
    kwargs.update(model_cfg.pop("kwargs", {}) or {})
    kwargs.update({k: v for k, v in overrides.items() if v is not None})

    arch = str(kwargs.pop("arch", model_cfg.pop("arch", model_cfg.pop("type", ""))) ).lower()
    if arch not in _ARCHS:
        raise ValueError(f"density runtime needs model.kwargs.arch in {sorted(_ARCHS)}, got {arch!r}")

    loss_reduction = str(kwargs.pop("loss_reduction", model_cfg.pop("loss_reduction", "sum")))

    # drop keys the chosen architecture does not accept
    if arch == "mcnn":
        kwargs.pop("pretrained", None)
        kwargs.pop("backend_channels", None)
    else:
        kwargs.pop("kernel_sizes", None)
        kwargs.pop("fuse", None)

    model = _ARCHS[arch](**kwargs)
    model._is_counting = True
    model.loss_reduction = loss_reduction
    return model


def collate_density_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack images and density maps; keep per-image counts."""
    return {
        "inputs": torch.stack([sample["inputs"] for sample in batch], dim=0),
        "density": torch.stack([sample["density"] for sample in batch], dim=0),
        "count": [int(sample.get("count", 0)) for sample in batch],
        "img_path": [sample.get("img_path", "") for sample in batch],
    }


def _match_size(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if pred.shape[-2:] != target.shape[-2:]:
        pred = F.interpolate(pred, size=target.shape[-2:], mode="bilinear", align_corners=False)
    return pred


def forward_train(
    model: nn.Module,
    batch: dict[str, Any],
    *,
    device: torch.device | None = None,
    loss_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """MSE between the predicted density map and the Gaussian ground truth."""
    if device is None:
        device = next(model.parameters()).device

    images = batch["inputs"].to(device)
    density = batch["density"].to(device=device, dtype=images.dtype)
    if density.dim() == 3:
        density = density.unsqueeze(1)

    pred = model(images)
    pred = _match_size(pred, density)

    reduction = getattr(model, "loss_reduction", "sum")
    weight = 1.0
    if loss_weights and "density" in loss_weights:
        weight = float(loss_weights["density"])

    if reduction == "sum":
        # Sum over all pixels, averaged over the batch — the scale used by the
        # original CSRNet/MCNN implementations (they backprop the raw sum).
        loss = F.mse_loss(pred, density, reduction="sum") / max(1, pred.shape[0])
    else:
        loss = F.mse_loss(pred, density, reduction="mean")
    loss = loss * weight

    with torch.no_grad():
        pred_counts = pred.flatten(1).sum(1)
        gt_counts = density.flatten(1).sum(1).clamp(min=0)
        mae = (pred_counts - gt_counts).abs().mean()

    return {
        "loss": loss,
        "losses": {"density_mse": float(loss.detach())},
        "metrics": {"train_mae": float(mae)},
    }


@torch.no_grad()
def forward_test(
    model: nn.Module,
    batch: dict[str, Any],
    *,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Integrate the density map into a per-image count."""
    if device is None:
        device = next(model.parameters()).device

    images = batch["inputs"].to(device)
    density = model(images)
    preds = density.flatten(1).sum(1).clamp(min=0)

    out: dict[str, Any] = {"pred_counts": preds.detach().cpu()}
    if batch.get("count") is not None:
        out["gt_counts"] = torch.as_tensor(
            list(batch["count"]), dtype=torch.float32
        ).reshape(-1)
    return out
