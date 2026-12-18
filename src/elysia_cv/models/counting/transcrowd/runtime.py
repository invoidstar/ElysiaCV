"""Runtime glue for TransCrowd — build / train-step / test-step."""

from __future__ import annotations

from typing import Any

from torch import nn

from elysia_cv.models.counting.common import (
    collate_count_batch,
    counting_test_step,
    l1_counting_step,
)
from elysia_cv.models.counting.transcrowd.model import TransCrowd

__all__ = [
    "build_model",
    "forward_train",
    "forward_test",
    "collate_count_batch",
    "TransCrowd",
]

_MODEL_KEYS = (
    "variant",
    "img_size",
    "patch_size",
    "embed_dim",
    "depth",
    "num_heads",
    "mlp_ratio",
    "pool_size",
    "drop",
    "pretrained",
)


def build_model(cfg: dict[str, Any] | None = None, **overrides: Any) -> TransCrowd:
    """Build a TransCrowd model from a ``{"model": {...}}`` config dict."""
    model_cfg: dict[str, Any] = {}
    if cfg is not None:
        model_cfg = dict(cfg.get("model", cfg))

    model_cfg.pop("type", None)
    model_cfg.pop("num_classes", None)
    model_cfg.pop("loss_weights", None)
    model_cfg.pop("backbone", None)
    model_cfg.pop("neck", None)
    model_cfg.pop("head", None)

    kwargs: dict[str, Any] = {}
    for key in _MODEL_KEYS:
        if key in model_cfg:
            kwargs[key] = model_cfg.pop(key)
    # model.kwargs wins over top-level keys (the config schema keeps a fixed set)
    kwargs.update(model_cfg.pop("kwargs", {}) or {})
    kwargs.update({k: v for k, v in overrides.items() if v is not None})

    loss_reduction = str(kwargs.pop("loss_reduction", model_cfg.pop("loss_reduction", "sum")))

    model = TransCrowd(**kwargs)
    model._is_counting = True
    model.loss_reduction = loss_reduction
    return model


def forward_train(
    model: nn.Module,
    batch: dict[str, Any],
    *,
    device: Any = None,
    loss_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """L1 counting loss (``reduction="sum"`` as in the official code)."""
    return l1_counting_step(model, batch, device, loss_weights)


def forward_test(
    model: nn.Module,
    batch: dict[str, Any],
    *,
    device: Any = None,
) -> dict[str, Any]:
    """Predict one count per image."""
    return counting_test_step(model, batch, device)
