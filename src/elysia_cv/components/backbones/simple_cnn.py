"""SimpleCNN backbone — 5-stage plain CNN, no residuals.

Registered via BACKBONES registry. A lightweight baseline: Conv2d→BN→ReLU→MaxPool → GAP.
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from elysia_cv.core.registry import BACKBONES


@BACKBONES.register_module()
class SimpleCNN(nn.Module):
    """5-stage plain CNN backbone (VGG-style, no skip connections).

    Args:
        in_channels: Input channels (3 for RGB).
        base_channels: Channels in first stage; doubles each stage.
            Default 64 → [64, 128, 256, 512, 512].
        num_classes: Output feature dimension (misleading name kept for
            compatibility with existing configs).
        dropout: Dropout rate applied after the final GAP.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        num_classes: int = 512,
        dropout: float = 0.3,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self._out_dim = num_classes
        self.pool_last = True  # compat with cls head

        ch = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8, num_classes]

        layers: list[nn.Module] = []
        in_c = in_channels
        for i, out_c in enumerate(ch):
            layers.append(nn.Conv2d(in_c, out_c, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU(inplace=True))
            if i < 4:  # maxpool in first 4 stages
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_c = out_c

        # Stage 5: adaptive pooling instead of maxpool
        layers.append(nn.AdaptiveAvgPool2d(1))
        layers.append(nn.Flatten(1))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))

        self.features = nn.Sequential(*layers)

    @property
    def out_channels(self) -> list[int]:
        return [self._out_dim]

    def forward(self, x: Any) -> Any:
        return self.features(x)