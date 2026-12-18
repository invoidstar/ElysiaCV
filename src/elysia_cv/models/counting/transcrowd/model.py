"""TransCrowd: weakly-supervised crowd counting with transformers (2022).

Reference implementation: https://github.com/dk-liang/TransCrowd
(``Networks/models.py``) — a DeiT-B/16 backbone with two regression heads:

* ``token`` : the ``[CLS]`` token → ImageNet classifier head (768→1000) →
              ``ReLU → Dropout(0.5) → Linear(1000→1)``
* ``gap``   : the patch tokens → ``AdaptiveAvgPool1d(pool_size)`` → flatten →
              ``ReLU → Linear(pool*768→128) → ReLU → Dropout(0.5) → Linear(128→1)``

Both variants are trained with an L1 loss (``reduction="sum"`` in the official
code), so they are directly comparable with CSNet's count-supervised setting.
"""

from __future__ import annotations

import warnings
from functools import partial
from typing import Any

import torch
import torch.nn as nn

try:  # timm is a hard requirement for this model only
    from timm.models.vision_transformer import VisionTransformer

    try:  # timm >= 0.9
        from timm.layers import trunc_normal_
    except Exception:  # pragma: no cover - older timm
        from timm.models.layers import trunc_normal_

    _TIMM_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    VisionTransformer = object  # type: ignore[assignment,misc]
    trunc_normal_ = None  # type: ignore[assignment]
    _TIMM_AVAILABLE = False

__all__ = ["TransCrowd"]

# DeiT-B/16 distilled/finetuned at 384 — the checkpoint used by TransCrowd.
DEIT_B16_384_URL = "https://dl.fbaipublicfiles.com/deit/deit_base_patch16_384-8de9b5d1.pth"


class TransCrowd(VisionTransformer):  # type: ignore[misc]
    """DeiT-B/16 with the ``token`` or ``gap`` counting head.

    Args:
        variant: ``"gap"`` (default) or ``"token"``.
        img_size: square input resolution. The official code uses 384, which is
            the native resolution of the DeiT-B/16 pretrained weights.
        pool_size: length of the 1-D average pool in the ``gap`` head (48 in the
            reference code).
        pretrained: load the official DeiT-B/16@384 checkpoint.
    """

    def __init__(
        self,
        variant: str = "gap",
        img_size: int = 384,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        pool_size: int = 48,
        drop: float = 0.5,
        pretrained: bool = True,
        **kwargs: Any,
    ) -> None:
        if not _TIMM_AVAILABLE:
            raise ImportError("TransCrowd requires timm: pip install timm")

        variant = str(variant).lower()
        if variant not in ("gap", "token"):
            raise ValueError(f"variant must be 'gap' or 'token', got {variant!r}")

        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            num_classes=1000,
            **kwargs,
        )

        self.variant = variant
        self.pool_size = int(pool_size)
        self.num_features = embed_dim

        # Fixed positional embedding, exactly like the reference implementation.
        num_patches = self.patch_embed.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        trunc_normal_(self.pos_embed, std=0.02)

        # The ImageNet classifier head is reused as a feature projection.
        self.head = nn.Linear(embed_dim, 1000) if self.head is None else self.head

        if variant == "token":
            self.out_head = nn.Sequential(
                nn.ReLU(inplace=True),
                nn.Dropout(drop),
                nn.Linear(1000, 1),
            )
        else:
            pooled_dim = self.pool_size * embed_dim
            self.avgpool = nn.AdaptiveAvgPool1d(self.pool_size)
            self.out_head = nn.Sequential(
                nn.ReLU(inplace=True),
                nn.Linear(pooled_dim, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(drop),
                nn.Linear(128, 1),
            )

        self.apply(self._init_weights)
        # Keep the (randomly re-initialised) positional embedding.
        trunc_normal_(self.pos_embed, std=0.02)

        if pretrained:
            self._load_deit_weights(img_size, patch_size, embed_dim)

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def _load_deit_weights(self, img_size: int, patch_size: int, embed_dim: int) -> None:
        if (img_size, patch_size, embed_dim) != (384, 16, 768):
            warnings.warn(
                "TransCrowd: DeiT-B/16@384 weights only apply to "
                f"img_size=384/patch16/768, got {img_size}/{patch_size}/{embed_dim}; "
                "training from scratch.",
                stacklevel=2,
            )
            return
        try:
            state = torch.hub.load_state_dict_from_url(
                DEIT_B16_384_URL, map_location="cpu", check_hash=False
            )
            state = state.get("model", state)
            missing, unexpected = self.load_state_dict(state, strict=False)
            if missing:
                # pos_embed/head of this class is expected to differ; the rest
                # would indicate an architecture mismatch.
                critical = [k for k in missing if not k.startswith(("out_head", "avgpool"))]
                if critical:
                    warnings.warn(
                        f"TransCrowd: {len(critical)} backbone tensors not initialised "
                        f"(e.g. {critical[:3]})",
                        stacklevel=2,
                    )
        except Exception as exc:  # pragma: no cover - network dependent
            warnings.warn(
                f"TransCrowd: failed to load DeiT-B/16 pretrained weights ({exc}); "
                "continuing from scratch.",
                stacklevel=2,
            )

    # --------------------------------------------------------------- forward
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        if self.variant == "token":
            return self.out_head(self.head(x[:, 0]))
        # patch tokens → adaptive average pool → flatten
        x = x[:, 1:, :].transpose(1, 2)
        x = self.avgpool(x).flatten(1)
        return self.out_head(x)
