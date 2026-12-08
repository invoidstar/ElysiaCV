"""CSNet — counting-supervised wheat head counting (Plant Phenomics 2024).

Re-implementation of the reference architecture (GZU-SAMLab/CSNet), built from
the paper and the reference sources so that it lives natively in ElysiaCV::

    image (3 x 512 x 512)
      └─ VGG16 conv1_1..conv4_3      (10 conv, 512ch, stride 8  -> 64 x 64)
      └─ CBAM                        (channel + spatial attention)
      ├─ MLP-Mixer, patch 16         ->   16 tokens          (coarse)
      ├─ MLP-Mixer, patch  8         ->   64 tokens          (medium)
      └─ MLP-Mixer, patch  4         ->  256 tokens          (fine)
      └─ concat -> 336 tokens
      └─ 4 x MLP-Mixer layer (fuse scales, token + channel mixing)
      └─ counting head: flatten -> Linear(86016, 512) -> Linear(512, 10)
                        -> AvgPool1d(10) -> ReLU   =>  scalar count

Two implementation notes, both inherited from the reference code so that
training dynamics match the published recipe:

* mixer layers use ``token_dim = 4 * seq_len`` / ``channel_dim = 0.5 * hidden``
  while the fusion layers use ``0.5 * seq_len`` / ``4 * hidden``
  (the reference passes ``dc``/``ds`` positionally in swapped order);
* the loss is ``L1Loss(reduction="sum")`` trained with plain SGD.

Only the counting head is class-agnostic, so the model transfers to other
count targets (maize tassel, etc.) unchanged.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

__all__ = ["CSNet", "VGG16Backbone10", "CBAM"]


# ---------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------


class VGG16Backbone10(nn.Module):
    """VGG16 truncated after ``conv4_3`` — 10 conv layers, 512 ch, stride 8.

    Matches the reference ``Backbone_VGG16``; ImageNet weights can be loaded
    index-for-index from ``torchvision.models.vgg16().features[:23]``.
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(256, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.out_channels = 512
        if pretrained:
            self._load_imagenet_weights()

    def _load_imagenet_weights(self) -> None:
        """Copy ``vgg16.features[:23]`` (identical layer order) if available."""
        try:
            from torchvision.models import VGG16_Weights, vgg16

            try:
                ref = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:23]
            except Exception:  # offline / weights unavailable
                ref = vgg16(weights=None).features[:23]
            missing, unexpected = self.features.load_state_dict(ref.state_dict(), strict=False)
            if unexpected:  # pragma: no cover - defensive
                raise RuntimeError(f"backbone weight mismatch: {unexpected}")
        except Exception:  # pragma: no cover - optional initialisation
            pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


# ---------------------------------------------------------------------------
# CBAM
# ---------------------------------------------------------------------------


class _ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        avg = self.mlp(x.mean(dim=(2, 3)).view(b, c))
        mx = self.mlp(x.amax(dim=(2, 3)).view(b, c))
        w = torch.sigmoid(avg + mx).view(b, c, 1, 1)
        return x * w


class _SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        w = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * w


class CBAM(nn.Module):
    """Convolutional Block Attention Module (channel → spatial)."""

    def __init__(self, channels: int = 512, reduction: int = 16, kernel_size: int = 7) -> None:
        super().__init__()
        self.channel = _ChannelAttention(channels, reduction)
        self.spatial = _SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))


# ---------------------------------------------------------------------------
# MLP-Mixer building blocks
# ---------------------------------------------------------------------------


class _MLPBlock(nn.Module):
    def __init__(self, dim: int, mlp_dim: int, drop: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _MixerLayer(nn.Module):
    """One token-mixing + channel-mixing block over ``[B, tokens, channels]``.

    Args:
        seq_len: number of tokens.
        hidden: token embedding width.
        token_ratio: expansion of the token-mixing MLP (``dc`` in the paper).
        channel_ratio: expansion of the channel-mixing MLP (``ds``).
    """

    def __init__(
        self,
        seq_len: int,
        hidden: int,
        *,
        token_ratio: float,
        channel_ratio: float,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(hidden)
        self.token_mixing = _MLPBlock(seq_len, max(int(token_ratio * seq_len), 1), drop)
        self.channel_mixing = _MLPBlock(hidden, max(int(channel_ratio * hidden), 1), drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x + self.token_mixing(self.ln(x).transpose(1, 2)).transpose(1, 2)
        return y + self.channel_mixing(self.ln(y))


class _ScaleMixer(nn.Module):
    """Patch-embed one scale and run ``num_layers`` mixer blocks."""

    def __init__(
        self,
        in_channels: int,
        patch_size: int,
        hidden: int,
        num_layers: int,
        seq_len: int,
        token_ratio: float,
        channel_ratio: float,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, hidden, kernel_size=patch_size, stride=patch_size)
        self.layers = nn.ModuleList(
            [
                _MixerLayer(
                    seq_len=seq_len,
                    hidden=hidden,
                    token_ratio=token_ratio,
                    channel_ratio=channel_ratio,
                    drop=drop,
                )
                for _ in range(num_layers)
            ]
        )
        self.patch_size = patch_size
        self.seq_len = seq_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.proj(x).flatten(2).transpose(1, 2)  # [B, HW, C]
        for layer in self.layers:
            tokens = layer(tokens)
        return tokens


# ---------------------------------------------------------------------------
# Counting head
# ---------------------------------------------------------------------------


class _CountingHead(nn.Module):
    """Flatten → FC(→512) → FC(→num_bins) → average of bins → ReLU."""

    def __init__(self, in_features: int, hidden: int = 512, num_bins: int = 10, drop: float = 0.5) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.ReLU(inplace=True),
            nn.Linear(in_features, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(hidden, num_bins),
            nn.AvgPool1d(num_bins),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.head(x)          # [B, 1]
        return out.reshape(-1)      # [B]


# ---------------------------------------------------------------------------
# CSNet
# ---------------------------------------------------------------------------


class CSNet(nn.Module):
    """Counting-Supervised Network with multi-granularity MLP-Mixer.

    Args:
        hidden_size: token width of every MLP-Mixer (paper: 256).
        patch_sizes: patch sizes of the coarse/medium/fine branches (16/8/4).
        mixer_layers: number of mixer layers per branch (paper: 4).
        fusion_layers: number of cross-scale mixing layers (paper: 4).
        head_hidden: width of the counting head FC layer (paper: 512).
        num_bins: number of output bins averaged in the head (paper: 10).
        pretrained: load ImageNet VGG16 weights into the backbone.
        mixer_token_ratio / mixer_channel_ratio: expansion ratios of the
            per-scale mixer layers (reference: 4.0 / 0.5).
        fusion_token_ratio / fusion_channel_ratio: same for fusion layers
            (reference: 0.5 / 4.0).
        drop: dropout inside mixer MLPs.
    """

    def __init__(
        self,
        hidden_size: int = 256,
        patch_sizes: Sequence[int] = (16, 8, 4),
        mixer_layers: int = 4,
        fusion_layers: int = 4,
        input_size: int = 512,
        head_hidden: int = 512,
        num_bins: int = 10,
        pretrained: bool = True,
        mixer_token_ratio: float = 4.0,
        mixer_channel_ratio: float = 0.5,
        fusion_token_ratio: float = 0.5,
        fusion_channel_ratio: float = 4.0,
        drop: float = 0.0,
        head_drop: float = 0.5,
    ) -> None:
        super().__init__()
        self.backbone = VGG16Backbone10(pretrained=pretrained)
        self.cbam = CBAM(channels=self.backbone.out_channels, reduction=16, kernel_size=7)

        self.patch_sizes = tuple(int(p) for p in patch_sizes)
        self.input_size = int(input_size)
        feat_size = self.input_size // 8           # stride-8 backbone features
        self.mixers = nn.ModuleList()
        total_tokens = 0
        for patch in self.patch_sizes:
            seq_len = (feat_size // patch) ** 2
            if seq_len < 1:
                raise ValueError(
                    f"patch_size={patch} too large for input_size={self.input_size}"
                )
            total_tokens += seq_len
            self.mixers.append(
                _ScaleMixer(
                    in_channels=self.backbone.out_channels,
                    patch_size=patch,
                    hidden=hidden_size,
                    num_layers=mixer_layers,
                    seq_len=seq_len,
                    token_ratio=mixer_token_ratio,
                    channel_ratio=mixer_channel_ratio,
                    drop=drop,
                )
            )
        self.total_tokens = total_tokens  # 16 + 64 + 256 = 336 at 512 input

        self.fusion = nn.ModuleList(
            [
                _MixerLayer(
                    seq_len=total_tokens,
                    hidden=hidden_size,
                    token_ratio=fusion_token_ratio,
                    channel_ratio=fusion_channel_ratio,
                    drop=drop,
                )
                for _ in range(fusion_layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = _CountingHead(
            in_features=hidden_size * total_tokens,
            hidden=head_hidden,
            num_bins=num_bins,
            drop=head_drop,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cbam(self.backbone(x))                  # [B, 512, H/8, W/8]
        tokens = torch.cat([mixer(feat) for mixer in self.mixers], dim=1)
        for layer in self.fusion:
            tokens = layer(tokens)
        return self.head(self.norm(tokens))
