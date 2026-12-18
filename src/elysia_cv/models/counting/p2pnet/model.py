"""P2PNet: purely point-based joint counting and localization (ICCV 2021 Oral).

Reference: Song et al., "Rethinking Counting and Localization in Crowds: A
Purely Point-Based Framework", ICCV 2021 (Oral).
Code: https://github.com/TencentYoutuResearch/CrowdCounting-P2PNet

Unlike density-map counters, P2PNet does not regress any intermediate
representation (no Gaussian density, no pseudo-boxes).  It emits ``M`` point
proposals, each carrying a foreground score and a normalised ``(x, y)``
location, and is trained with a Hungarian one-to-one assignment against the
ground-truth point set.  The image count is simply the number of proposals
whose score clears a threshold.

Architecture (as in the paper)::

    image (3 x 512 x 512)
      └─ VGG16_bn conv1_1..conv4_3   (10 conv, 512 ch, stride 8 -> 64 x 64)
      └─ 3 x conv3x3, 256 ch, dilation 2
      ├─ score head  1x1 conv -> 1      (foreground logit per location)
      └─ point head  1x1 conv -> 2      (normalised x, y per location)
      └─ top-M scoring locations become the M proposals

``M`` is a fixed hyper-parameter because the number of proposals must not
depend on how many objects happen to be in the image.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from elysia_cv.models.counting.csnet.model import VGG16Backbone10

__all__ = ["P2PNet"]


class P2PNet(nn.Module):
    """Point-set counter: ``M`` proposals, each a score plus an ``(x, y)``.

    Args:
        num_points: number of proposals ``M``.  Must exceed the largest object
            count expected in an image, otherwise the model cannot represent
            the target set.  GWHD 2021 train split peaks at 179 heads.
        pretrained: load ImageNet weights into the VGG16 backbone.
        hidden_channels: width of the dilation refinement stack.
        dilations: dilation rate of each refinement conv.  The paper's
            ``(2, 2, 2)`` enlarges the receptive field without losing
            resolution, which matters for densely packed heads.
        score_threshold: inference-time foreground threshold; a proposal is
            counted only when ``sigmoid(score) > score_threshold``.
    """

    def __init__(
        self,
        num_points: int = 256,
        pretrained: bool = True,
        hidden_channels: int = 256,
        dilations: Sequence[int] = (2, 2, 2),
        score_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_points = int(num_points)
        self.score_threshold = float(score_threshold)

        self.backbone = VGG16Backbone10(pretrained=pretrained)
        channels = self.backbone.out_channels

        layers: list[nn.Module] = []
        for dilation in dilations:
            dilation = int(dilation)
            layers += [
                nn.Conv2d(channels, hidden_channels, 3, padding=dilation, dilation=dilation),
                nn.ReLU(inplace=True),
            ]
            channels = hidden_channels
        self.refine = nn.Sequential(*layers)

        self.score_head = nn.Conv2d(channels, 1, 1)
        self.point_head = nn.Conv2d(channels, 2, 1)

        # Start from "every location is background" (p ~ 0.018).  Without this
        # the initial foreground mass swamps the batch and the score head needs
        # thousands of steps just to calm down.
        #
        # Only the *bias* is overridden: zero-initialising the weights would
        # make d(loss)/d(features) = W^T * ... = 0 at step 0, so the backbone
        # and the dilation stack would receive no gradient until the head has
        # already drifted.
        nn.init.constant_(self.score_head.bias, -4.0)

        self.loss_reduction = "mean"
        self._is_counting = True

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return ``{"pred_logits": [B, M], "pred_points": [B, M, 2]}``.

        ``pred_points`` are normalised to ``[0, 1]`` so that the same
        predictions are valid for any input resolution; the loss converts them
        back to pixels before applying the coordinate weight.
        """
        features = self.refine(self.backbone(images))
        batch, _, height, width = features.shape

        logits = self.score_head(features).flatten(2)          # [B, 1, H*W]
        coords = self.point_head(features)                     # [B, 2, H, W]
        coords = coords.flatten(2).transpose(1, 2)             # [B, H*W, 2]

        num_locations = logits.shape[-1]
        num_points = min(self.num_points, num_locations)

        # Top-M scoring locations become the proposal set, so M is independent
        # of the number of objects actually present.
        top_scores, top_idx = logits.squeeze(1).topk(num_points, dim=1)   # [B, M]
        gather_idx = top_idx.unsqueeze(-1).expand(-1, -1, 2)              # [B, M, 2]
        top_coords = coords.gather(1, gather_idx)                         # [B, M, 2]

        # grid cell centres -> [0, 1]; the raw head output is a residual
        device = images.device
        rows = torch.div(top_idx, width, rounding_mode="floor").to(images.dtype)
        cols = (top_idx % width).to(images.dtype)
        cell_centre = torch.stack(
            [(cols + 0.5) / width, (rows + 0.5) / height], dim=-1,
        ).to(device)
        pred_points = (cell_centre + 0.1 * torch.tanh(top_coords)).clamp(0.0, 1.0)

        return {"pred_logits": top_scores, "pred_points": pred_points}

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict_count(self, images: torch.Tensor) -> torch.Tensor:
        """Per-image count = number of proposals above ``score_threshold``."""
        out = self.forward(images)
        return (torch.sigmoid(out["pred_logits"]) > self.score_threshold).sum(1).float()
