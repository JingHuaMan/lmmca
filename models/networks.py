from __future__ import annotations
from typing import Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

def _norm(channels: int, kind: str='instance', groups: int=8) -> nn.Module:
    kind = str(kind).lower()
    if kind == 'group':
        group_count = min(max(1, int(groups)), channels)
        while channels % group_count != 0 and group_count > 1:
            group_count -= 1
        return nn.GroupNorm(group_count, channels)
    if kind == 'none':
        return nn.Identity()
    return nn.InstanceNorm3d(channels, affine=True)

class LMMCAConvBlock(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, norm: str='instance', norm_groups: int=8):
        super().__init__()
        self.block = nn.Sequential(nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False), _norm(out_channels, norm, norm_groups), nn.SiLU(inplace=True), nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False), _norm(out_channels, norm, norm_groups), nn.SiLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class LMMCADown(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, norm: str='instance', norm_groups: int=8):
        super().__init__()
        self.down = nn.Conv3d(in_channels, out_channels, 3, stride=2, padding=1, bias=False)
        self.block = LMMCAConvBlock(out_channels, out_channels, norm, norm_groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(self.down(x))

class LMMCAUp(nn.Module):

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, norm: str='instance', norm_groups: int=8):
        super().__init__()
        self.reduce = nn.Conv3d(in_channels, out_channels, 1)
        self.block = LMMCAConvBlock(out_channels + skip_channels, out_channels, norm, norm_groups)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
        x = self.reduce(x)
        return self.block(torch.cat((x, skip), dim=1))

class LMMCADenseNet(nn.Module):

    def __init__(self, in_channels: int=3, channels: Sequence[int]=(16, 32, 64, 128), norm: str='instance', norm_groups: int=8):
        super().__init__()
        c = [int(v) for v in channels]
        if len(c) < 3:
            raise ValueError('dense channels must contain at least three stages')
        self._encoder_channels = tuple(c)
        self._bottleneck_channels = c[-1]
        self.stem = LMMCAConvBlock(in_channels, c[0], norm, norm_groups)
        self.downs = nn.ModuleList([LMMCADown(c[i], c[i + 1], norm, norm_groups) for i in range(len(c) - 1)])
        self.ups = nn.ModuleList([LMMCAUp(c[i], c[i - 1], c[i - 1], norm, norm_groups) for i in range(len(c) - 1, 0, -1)])
        self.head = nn.Conv3d(c[0], 3, 3, padding=1)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-05)
        nn.init.zeros_(self.head.bias)

    @property
    def encoder_channels(self) -> Tuple[int, ...]:
        return tuple((int(v) for v in self._encoder_channels))

    def encode(self, x: torch.Tensor) -> list[torch.Tensor]:
        skips = [self.stem(x)]
        y = skips[0]
        for down in self.downs:
            y = down(y)
            skips.append(y)
        return skips

    def decode(self, skips: Sequence[torch.Tensor]) -> torch.Tensor:
        y = skips[-1]
        for i, up in enumerate(self.ups):
            y = up(y, skips[-2 - i])
        return self.head(y)

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, list[torch.Tensor]]:
        skips = self.encode(x)
        return (self.decode(skips), skips)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        velocity, _ = self.forward_with_bottleneck(x)
        return velocity

class LMMCAMultiScaleCoreNet(nn.Module):

    def __init__(self, skip_channels: Sequence[int], max_rank: int, channels: Sequence[int]=(64, 128, 256, 512), norm: str='instance', norm_groups: int=8, final_linear_bias: bool=True):
        super().__init__()
        c = [int(v) for v in channels]
        if not c:
            raise ValueError('core channels must contain at least one stage')
        skip_c = [int(v) for v in skip_channels]
        if not skip_c:
            raise ValueError('skip channels must contain at least one stage')
        self.rank = int(max_rank)
        self.skip_projectors = nn.ModuleList([nn.Sequential(nn.Conv3d(in_ch, c[0], 1, bias=False), _norm(c[0], norm, norm_groups), nn.SiLU(inplace=True)) for in_ch in skip_c])
        self.fuse = LMMCAConvBlock(c[0] * len(skip_c), c[0], norm, norm_groups)
        self.downs = nn.ModuleList([LMMCADown(c[i], c[i + 1], norm, norm_groups) for i in range(len(c) - 1)])
        self.proxy_head = nn.Conv3d(c[-1], 3, 3, padding=1)
        self.attention_head = nn.Conv3d(c[-1], self.rank, 1)
        self.value_head = nn.Conv3d(c[-1], self.rank, 1)
        hidden = max(c[-1], self.rank)
        self.global_head = nn.Sequential(nn.Linear(c[-1], hidden), nn.SiLU(inplace=True), nn.Linear(hidden, self.rank, bias=bool(final_linear_bias)))
        nn.init.normal_(self.proxy_head.weight, mean=0.0, std=1e-05)
        nn.init.zeros_(self.proxy_head.bias)
        nn.init.zeros_(self.attention_head.weight)
        nn.init.zeros_(self.attention_head.bias)
        nn.init.normal_(self.value_head.weight, mean=0.0, std=0.0001)
        nn.init.zeros_(self.value_head.bias)
        nn.init.zeros_(self.global_head[-1].weight)
        if self.global_head[-1].bias is not None:
            nn.init.zeros_(self.global_head[-1].bias)

    def spatial_features(self, skips: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(skips) != len(self.skip_projectors):
            raise ValueError(f'expected {len(self.skip_projectors)} dense feature scales, got {len(skips)}')
        target_size = skips[-1].shape[2:]
        projected = []
        for feature, projector in zip(skips, self.skip_projectors):
            y = projector(feature)
            if y.shape[2:] != target_size:
                y = F.interpolate(y, size=target_size, mode='trilinear', align_corners=False)
            projected.append(y)
        y = self.fuse(torch.cat(projected, dim=1))
        for down in self.downs:
            y = down(y)
        return y

    def rank_context(self, features: torch.Tensor) -> torch.Tensor:
        attention = torch.softmax(self.attention_head(features).flatten(2), dim=-1)
        values = self.value_head(features).flatten(2)
        return (attention * values).sum(dim=-1)

    def features(self, skips: Sequence[torch.Tensor]) -> torch.Tensor:
        y = self.spatial_features(skips)
        pooled = F.adaptive_avg_pool3d(y, 1).flatten(1)
        return torch.cat((pooled, self.rank_context(y)), dim=1)

    def forward(self, skips: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y = self.spatial_features(skips)
        proxy_velocity = self.proxy_head(y)
        rank_residual = self.rank_context(y) + self.global_head(F.adaptive_avg_pool3d(y, 1).flatten(1))
        feature_vector = torch.cat((F.adaptive_avg_pool3d(y, 1).flatten(1), rank_residual), dim=1)
        return (proxy_velocity, rank_residual, feature_vector)
