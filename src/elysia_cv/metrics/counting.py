"""Counting metrics — MAE / RMSE / NAE / SRE / Bias.

Two ways to feed the metric:

1. From detector outputs (same signature the detection eval loop uses)::

       m.update(pred_boxes=b, pred_scores=s, pred_labels=l,
                gt_boxes=gb, gt_labels=gl)

   The predicted count of an image is the number of boxes with
   ``score >= score_thr``; the target count is ``len(gt_boxes)``.

2. From per-image counts directly (density-map / regression models)::

       m.update(pred_count=Pred[i], gt_count=Gt[i])

Definitions (standard in the counting literature, e.g. FSC-147):
    MAE  = mean(|p - g|)
    RMSE = sqrt(mean((p - g)^2))
    NAE  = mean(|p - g| / g)          over g > 0   (normalised absolute error)
    SRE  = sqrt(mean((|p - g| / g)^2)) over g > 0  (square root relative error)
    Bias = mean(p - g)                (>0 over-estimates)
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from elysia_cv.core.registry import METRICS


@METRICS.register_module()
class CountingMetrics(nn.Module):
    """MAE / RMSE / NAE / SRE / Bias for object counting.

    Args:
        score_thr: Confidence threshold used when counting detector boxes.
        num_classes: Unused, kept for config symmetry with other metrics.
        use_all_classes: If True, count boxes of every class; otherwise count
            only class 0 (single-class counting datasets).
    """

    def __init__(
        self,
        score_thr: float = 0.25,
        num_classes: int = 1,
        use_all_classes: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.score_thr = float(score_thr)
        self.num_classes = int(num_classes)
        self.use_all_classes = bool(use_all_classes)
        self.reset()

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self._pred: list[float] = []
        self._gt: list[float] = []

    def _as_list(self, x: Any) -> list[float]:
        if x is None:
            return []
        if isinstance(x, torch.Tensor):
            return x.detach().reshape(-1).cpu().tolist()
        if isinstance(x, (list, tuple)):
            out: list[float] = []
            for v in x:
                out.extend(self._as_list(v))
            return out
        return [float(x)]

    def update(
        self,
        pred_boxes: Any = None,
        pred_scores: Any = None,
        pred_labels: Any = None,
        gt_boxes: Any = None,
        gt_labels: Any = None,
        pred_count: Any = None,
        gt_count: Any = None,
    ) -> None:
        if pred_count is not None or gt_count is not None:
            self._pred.extend(self._as_list(pred_count))
            self._gt.extend(self._as_list(gt_count))
            return

        n_pred = 0
        if pred_scores is not None:
            scores = pred_scores
            if isinstance(scores, torch.Tensor):
                keep = scores.reshape(-1) >= self.score_thr
                if not self.use_all_classes and pred_labels is not None:
                    labels = pred_labels.reshape(-1)
                    keep = keep & (labels == 0)
                n_pred = int(keep.sum().item())
            else:
                n_pred = sum(1 for s in self._as_list(scores) if s >= self.score_thr)

        n_gt = len(gt_boxes) if gt_boxes is not None else 0
        self._pred.append(float(n_pred))
        self._gt.append(float(n_gt))

    # ------------------------------------------------------------------
    def compute(self) -> dict[str, float]:
        if not self._pred:
            return {"MAE": 0.0, "RMSE": 0.0, "NAE": 0.0, "SRE": 0.0, "Bias": 0.0, "R2": 0.0}

        n = min(len(self._pred), len(self._gt))
        p = self._pred[:n]
        g = self._gt[:n]

        diff = [pi - gi for pi, gi in zip(p, g)]
        mae = sum(abs(d) for d in diff) / n
        rmse = math.sqrt(sum(d * d for d in diff) / n)
        bias = sum(diff) / n

        rel = [abs(d) / gi for d, gi in zip(diff, g) if gi > 0]
        nae = sum(rel) / len(rel) if rel else 0.0
        sre = math.sqrt(sum(r * r for r in rel) / len(rel)) if rel else 0.0

        # Coefficient of determination (reported by agricultural counting papers)
        mean_g = sum(g) / n
        ss_tot = sum((gi - mean_g) ** 2 for gi in g)
        ss_res = sum(d * d for d in diff)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

        return {
            "MAE": mae,
            "RMSE": rmse,
            "NAE": nae,
            "SRE": sre,
            "Bias": bias,
            "R2": r2,
        }
