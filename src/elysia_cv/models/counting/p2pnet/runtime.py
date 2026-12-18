"""Runtime glue for P2PNet — build / train-step / test-step / collate."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from elysia_cv.models.counting.p2pnet.model import P2PNet

__all__ = [
    "P2PNet",
    "build_model",
    "forward_train",
    "forward_test",
    "collate_point_batch",
]

_MODEL_KEYS = (
    "num_points",
    "pretrained",
    "hidden_channels",
    "dilations",
    "score_threshold",
)

# Weight of the coordinate term, expressed for *normalised* coordinates.
# The paper reports 5e-4 for L1 on pixel coordinates; 5e-4 * 512 = 0.256, so
# the two are equivalent at our input resolution.
_POINT_LOSS_WEIGHT = 0.256
# Positive class is heavily outnumbered (typically ~40 positives among 256
# proposals); 2x re-weighting keeps the score head from collapsing to bg.
_POS_WEIGHT = 2.0


def build_model(cfg: dict[str, Any] | None = None, **overrides: Any) -> P2PNet:
    """Build a P2PNet from a ``{"model": {...}}`` config dict."""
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
    kwargs.pop("loss_reduction", None)
    kwargs.pop("arch", None)
    kwargs.pop("type", None)

    model = P2PNet(**kwargs)
    model._is_counting = True
    model._forward_test_fn = forward_test
    return model


def collate_point_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack images; keep the point set as a list (variable length per image)."""
    return {
        "inputs": torch.stack([sample["inputs"] for sample in batch], dim=0),
        "points": [sample["gt_points"] for sample in batch],
        "count": [int(sample.get("count", 0)) for sample in batch],
        "img_path": [sample.get("img_path", "") for sample in batch],
    }


def _match_points(
    pred_logits: torch.Tensor,
    pred_points: torch.Tensor,
    gt_points: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hungarian one-to-one assignment for a single image.

    Returns:
        ``tgt_scores`` ``[M]`` — 1 for matched proposals, 0 otherwise.
        ``tgt_points`` ``[M, 2]`` — matched GT locations (zeros elsewhere).
    """
    from scipy.optimize import linear_sum_assignment

    num_points = pred_logits.shape[0]
    tgt_scores = torch.zeros(num_points, device=pred_logits.device)
    tgt_points = torch.zeros(num_points, 2, device=pred_logits.device)

    num_gt = gt_points.shape[0]
    if num_gt == 0:
        return tgt_scores, tgt_points

    # Cost = -foreground probability + weight * L1 distance.  Both terms are in
    # normalised coordinates, so images of any size share one scale.
    prob = torch.sigmoid(pred_logits)                                  # [M]
    l1 = torch.cdist(pred_points, gt_points, p=1)                      # [M, N]
    cost = (-prob[:, None] + _POINT_LOSS_WEIGHT * l1).detach().cpu().numpy()

    rows, cols = linear_sum_assignment(cost)
    rows_t = torch.as_tensor(rows, device=pred_logits.device, dtype=torch.long)
    cols_t = torch.as_tensor(cols, device=pred_logits.device, dtype=torch.long)

    tgt_scores[rows_t] = 1.0
    tgt_points[rows_t] = gt_points[cols_t]
    return tgt_scores, tgt_points


def forward_train(
    model: nn.Module,
    batch: dict[str, Any],
    *,
    device: torch.device | None = None,
    loss_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Classification (foreground/background) + coordinate regression loss."""
    if device is None:
        device = next(model.parameters()).device

    images = batch["inputs"].to(device)
    gt_list = [torch.as_tensor(points, dtype=torch.float32, device=device).reshape(-1, 2)
               for points in batch["points"]]

    out = model(images)
    pred_logits = out["pred_logits"]            # [B, M]
    pred_points = out["pred_points"]            # [B, M, 2]

    tgt_scores, tgt_points = [], []
    for b in range(pred_logits.shape[0]):
        s, p = _match_points(pred_logits[b], pred_points[b], gt_list[b])
        tgt_scores.append(s)
        tgt_points.append(p)
    tgt_scores = torch.stack(tgt_scores, dim=0)     # [B, M]
    tgt_points = torch.stack(tgt_points, dim=0)     # [B, M, 2]

    pos_weight = torch.tensor(_POS_WEIGHT, device=device, dtype=pred_logits.dtype)
    loss_cls = F.binary_cross_entropy_with_logits(
        pred_logits, tgt_scores, pos_weight=pos_weight,
    )

    matched = tgt_scores > 0.5
    if matched.any():
        point_l1 = (pred_points - tgt_points).abs().sum(-1)      # [B, M]
        loss_pt = (point_l1 * matched.to(point_l1.dtype)).sum() / matched.sum().clamp(min=1)
    else:
        loss_pt = pred_points.sum() * 0.0

    weight = _POINT_LOSS_WEIGHT
    if loss_weights and "point" in loss_weights:
        weight = float(loss_weights["point"])

    loss = loss_cls + weight * loss_pt

    with torch.no_grad():
        pred_counts = (torch.sigmoid(pred_logits) > model.score_threshold).sum(1).float()
        gt_counts = torch.as_tensor(
            [p.shape[0] for p in gt_list], device=device, dtype=torch.float32,
        )
        mae = (pred_counts - gt_counts).abs().mean()

    return {
        "loss": loss,
        "losses": {
            "point_cls_bce": float(loss_cls.detach()),
            "point_l1": float(loss_pt.detach()),
        },
        "metrics": {"train_mae": float(mae)},
    }


@torch.no_grad()
def forward_test(
    model: nn.Module,
    batch: dict[str, Any],
    *,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Count = number of proposals above the score threshold."""
    if device is None:
        device = next(model.parameters()).device

    images = batch["inputs"].to(device)
    out = model(images)
    preds = (torch.sigmoid(out["pred_logits"]) > model.score_threshold).sum(1).float()

    result: dict[str, Any] = {"pred_counts": preds.detach().cpu()}
    if batch.get("count") is not None:
        result["gt_counts"] = torch.as_tensor(
            list(batch["count"]), dtype=torch.float32,
        ).reshape(-1)
    return result
