"""TasselNetV2: local-count regression for plant/organ counting.

Reference: Xiong et al., "TasselNetV2: in-field counting of wheat spikes with
context-aware local regression", Plant Methods 15:116, 2019 (and the V2+
variant).  Code: https://github.com/huaxiuyao/TasselNet

Paradigm difference from density-map counters (CSRNet / MCNN): TasselNet does
**not** regress a per-pixel density.  The image is partitioned into
non-overlapping local patches and the network regresses *one count per patch*;
the image count is the sum of the patch counts.  The paper argues this is more
robust for plants because (a) a patch count has a bounded range, (b) no
Gaussian kernel bandwidth has to be tuned, and (c) the label noise from
imprecise point annotations matters less.

Architecture (as used here)::

    image (3 x 512 x 512)
      └─ VGG16 conv1_1..conv4_3   (10 conv, 512 ch, stride 8 -> 64 x 64)
      └─ 3x3 conv 256 + ReLU
      └─ 1x1 conv -> 1 + softplus   (non-negative patch count)
      └─ sum over the 64 x 64 map = image count

The 512x512 input matches the density baselines so the comparison differs only
in the counting paradigm (local patch regression vs. a Gaussian density map),
not in resolution.  At stride 8 each cell covers 8x8 px, the reference cell
size.  The grid size follows the input, so this also works at 224 (28x28).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from elysia_cv.models.counting.csnet.model import VGG16Backbone10

__all__ = ["TasselNetV2"]


class TasselNetV2(nn.Module):
    """VGG16 + local counter; output is a non-negative patch-count map."""

    def __init__(
        self,
        pretrained: bool = True,
        hidden_channels: int = 256,
        init_bias: float = -4.7,
    ) -> None:
        super().__init__()
        self.backbone = VGG16Backbone10(pretrained=pretrained)
        channels = self.backbone.out_channels

        self.head = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, 1),
        )
        # A ReLU here is a trap: it is non-negative but its gradient is exactly
        # 0 once a unit is clipped, so the first time the count is driven to 0
        # the whole head locks there and no loss can revive it (measured: loss
        # pinned at the GT mean, MAE 41.77, predictions identically 0).  Softplus
        # keeps the same non-negativity with a gradient everywhere.  The bias is
        # initialised negative so the initial total lands near a real image
        # count instead of ~4,096x the per-cell value.
        nn.init.constant_(self.head[-1].bias, init_bias)

        self.loss_reduction = "sum"
        self._is_counting = True

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return the patch-count map ``[B, 1, h, w]`` (softplus, non-negative)."""
        features = self.head(self.backbone(images))
        return F.softplus(features)

    @torch.no_grad()
    def predict_count(self, images: torch.Tensor) -> torch.Tensor:
        return self.forward(images).flatten(1).sum(1)
