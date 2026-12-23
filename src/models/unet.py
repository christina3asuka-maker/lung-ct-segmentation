"""U-Net 及其 2.5D 变体。

设计取舍
--------
- 上采样用"双线性插值 + 3×3 卷积"而不是转置卷积：参数量更少，棋盘伪影更轻，
  在 6 GB 显存下更省。
- 默认 base=32、depth=4，512×512 输入时 batch 8 约 5 GB，正好卡在 4050 的显存线上。
- `in_channels` 支持 1（2D）与 3（2.5D，相邻三层），两者共用同一套权重形状设计。
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["DoubleConv", "UNet"]


class DoubleConv(nn.Module):
    """(conv3x3 → BN → ReLU) × 2。"""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """标准 U-Net（Ronneberger et al., 2015），带可选的 2.5D 输入。

    Parameters
    ----------
    in_channels : 1 = 单层 2D；3 = 相邻三层（2.5D）
    out_channels : 本项目为 1（二分类，sigmoid 前）
    base : 首层通道数
    depth : 下采样次数（4 对应 5 个尺度）
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base: int = 32,
        depth: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        if depth < 2:
            raise ValueError("depth 至少为 2")
        self.depth = depth

        chs = [base * (2 ** i) for i in range(depth + 1)]  # 32,64,128,256,512
        self.inc = DoubleConv(in_channels, chs[0], dropout)
        self.downs = nn.ModuleList(
            [DoubleConv(chs[i], chs[i + 1], dropout) for i in range(depth)]
        )
        self.ups = nn.ModuleList(
            [DoubleConv(chs[i + 1] + chs[i], chs[i], dropout) for i in reversed(range(depth))]
        )
        self.outc = nn.Conv2d(chs[0], out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: List[torch.Tensor] = []
        x = self.inc(x)
        skips.append(x)
        for i, down in enumerate(self.downs):
            x = F.max_pool2d(x, 2)
            x = down(x)
            skips.append(x)

        x = skips.pop()  # 最深层
        for up in self.ups:
            skip = skips.pop()
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
            x = up(x)
        return self.outc(x)
