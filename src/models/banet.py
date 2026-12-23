"""BANet：边界感知的双头分割网络（本项目的创新点 A）。

动机
----
肺实质分割的主要误差不是"整块漏分"，而是**边界 1–2 像素的偏差**（见 docs/实验记录.md）。
Dice 对这种误差几乎不敏感，HD95 却很敏感。既然边界是主要矛盾，
就让网络显式地学一条边界：多一个轻量解码头输出边界概率图，
再用它**门控**主分割特征。

结构
----
    共享编码器/解码器（U-Net）
        ├─ 边界头：conv3x3 → conv1x1 → bnd_logits
        └─ 门控融合：feat' = feat * (1 + σ(conv1x1(bnd_feat)))
             └─ 分割头：conv1x1 → seg_logits

参数量只增加约 2%，显存几乎不变；代价是多一个监督信号。

边界真值
--------
由掩膜的形态学梯度生成：`dilate(mask) - erode(mask)`，即 1–3 像素宽的环。
不用距离变换图，是因为它需要离线预计算、且对在线几何增强不友好。
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet import UNet

__all__ = ["BANet", "boundary_target"]


class BANet(UNet):
    """带边界分支与门控融合的 U-Net。"""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base: int = 32,
        depth: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__(in_channels, out_channels, base, depth, dropout)
        ch = base
        self.bnd_conv = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
        )
        self.bnd_out = nn.Conv2d(ch, 1, 1)
        # 由边界特征生成逐位置的门控（0~1），再以 (1+gate) 放大分割特征
        self.gate = nn.Sequential(nn.Conv2d(1, ch, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # ---- 共享编码器 ----
        skips = []
        x = self.inc(x)
        skips.append(x)
        for down in self.downs:
            x = F.max_pool2d(x, 2)
            x = down(x)
            skips.append(x)

        # ---- 共享解码器（保留最后一层特征） ----
        x = skips.pop()
        for up in self.ups:
            skip = skips.pop()
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
            x = up(x)

        feat = x
        bnd_logits = self.bnd_out(self.bnd_conv(feat))
        gate = self.gate(torch.sigmoid(bnd_logits))
        seg_logits = self.outc(feat * (1.0 + gate))
        return seg_logits, bnd_logits


def boundary_target(mask: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    """形态学梯度作为边界真值：dilate - erode。"""
    k = kernel if kernel % 2 == 1 else kernel + 1
    pad = k // 2
    dil = F.max_pool2d(mask, k, stride=1, padding=pad)
    ero = -F.max_pool2d(-mask, k, stride=1, padding=pad)
    return (dil - ero).clamp(0.0, 1.0)
