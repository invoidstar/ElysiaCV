"""Density-map counting baselines: MCNN (2016) and CSRNet (2018).

Both models regress a per-pixel density map whose integral is the object count,
i.e. the classic *point-supervised* counting setting. They are trained with an
MSE loss against a Gaussian-kernel density map built from box centres (see
``elysia_cv.data.transforms.PackDensityInputs``).

References
----------
* MCNN   : Zhang et al., "Single-Image Crowd Counting via Multi-Column
           Convolutional Neural Network", CVPR 2016.
* CSRNet : Li et al., "CSRNet: Dilated Convolutional Neural Networks for
           Understanding the Highly Congested Scenes", CVPR 2018.
           Code: https://github.com/leeyeehoo/CSRNet-pytorch
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["MCNN", "CSRNet"]


# ---------------------------------------------------------------------------
# MCNN
# ---------------------------------------------------------------------------


class _MCNNColumn(nn.Module):
    """One column of MCNN: four conv layers with the column's kernel size."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        k = int(kernel_size)
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, k, padding=k // 2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 32, k, padding=k // 2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 16, k, padding=k // 2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 8, k, padding=k // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class MCNN(nn.Module):
    """Multi-column CNN with 9x9 / 7x7 / 5x5 receptive fields.

    The three density maps are concatenated and fused by a 1x1 convolution
    (the standard PyTorch re-implementation of the original MATLAB code).
    Output stride is 4.
    """

    output_stride = 4

    def __init__(self, kernel_sizes: Any = (9, 7, 5), fuse: str = "conv") -> None:
        super().__init__()
        self.columns = nn.ModuleList([_MCNNColumn(int(k)) for k in kernel_sizes])
        self.fuse = str(fuse).lower()
        if self.fuse == "conv":
            self.fuse_layer = nn.Conv2d(len(self.columns), 1, 1)
            # same reasoning as CSRNet: start from an all-zero density map
            nn.init.zeros_(self.fuse_layer.weight)
            nn.init.zeros_(self.fuse_layer.bias)
        elif self.fuse != "mean":
            raise ValueError(f"fuse must be 'conv' or 'mean', got {fuse!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        maps = [column(x) for column in self.columns]
        # columns may differ by 1 px when H/W are odd; align to the largest one
        h = max(m.shape[-2] for m in maps)
        w = max(m.shape[-1] for m in maps)
        maps = [
            m if m.shape[-2:] == (h, w) else F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
            for m in maps
        ]
        if self.fuse == "mean":
            return torch.stack(maps, dim=1).mean(dim=1)
        return self.fuse_layer(torch.cat(maps, dim=1))


# ---------------------------------------------------------------------------
# CSRNet
# ---------------------------------------------------------------------------


class CSRNet(nn.Module):
    """VGG16 front-end (10 conv layers, /8) + 6 dilated conv layers.

    Args:
        pretrained: use torchvision ImageNet weights for the VGG16 front-end.
        backend_channels: width of the dilated back-end (512 in the paper).
        output_stride: 8 (must match the density-map stride).
    """

    output_stride = 8

    def __init__(self, pretrained: bool = True, backend_channels: int = 512) -> None:
        super().__init__()
        import torchvision.models as tv_models

        weights = "DEFAULT" if pretrained else None
        vgg = tv_models.vgg16(weights=weights)
        # conv1_1 .. conv4_3 (+ReLU) — three max-pools => stride 8
        self.frontend = vgg.features[:23]
        for param in self.frontend.parameters():
            param.requires_grad = True

        c = int(backend_channels)
        self.backend = nn.Sequential(
            nn.Conv2d(512, c, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=4, dilation=4), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=4, dilation=4), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=4, dilation=4), nn.ReLU(inplace=True),
        )
        self.output_layer = nn.Conv2d(c, 1, 1)
        # Zero-init the density head: VGG16 features at stride 8 are large
        # (~1e2), so a randomly initialised 1x1 conv predicts ~1e5 per pixel and
        # the pixel-sum MSE blows up on the first steps.
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.frontend(x)
        x = self.backend(x)
        return self.output_layer(x)
