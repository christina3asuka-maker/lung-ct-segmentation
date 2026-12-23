"""损失函数。

约定：模型输出 **logits**（未过 sigmoid），所有损失内部自行处理，
避免"外面 sigmoid 了、里面又 sigmoid"这类经典错误。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SoftDiceLoss", "DiceBCELoss", "BoundaryLoss", "build_loss"]


class SoftDiceLoss(nn.Module):
    """Soft Dice：直接在概率上算，对前景占比小的情况比 CE 稳。"""

    def __init__(self, eps: float = 1e-6, include_background: bool = False):
        super().__init__()
        self.eps = eps
        self.include_background = include_background

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        # 逐样本计算，再取平均：batch 内小目标样本不会被大目标稀释
        dims = tuple(range(1, prob.ndim))
        inter = (prob * target).sum(dim=dims)
        denom = prob.sum(dim=dims) + target.sum(dim=dims)
        dice = (2 * inter + self.eps) / (denom + self.eps)
        return 1.0 - dice.mean()


class DiceBCELoss(nn.Module):
    """Dice + BCE 的加权和（本项目主损失）。

    BCE 提供稳定的逐体素梯度，Dice 直接优化重叠度；
    两者按 1:1 加权在肺实质分割上通常比单用任一个更稳。
    """

    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0):
        super().__init__()
        self.dice = SoftDiceLoss()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dice = self.dice(logits, target)
        bce = F.binary_cross_entropy_with_logits(logits, target)
        return self.dice_weight * dice + self.bce_weight * bce


class BoundaryLoss(nn.Module):
    """边界加权项（创新点 A 用）：在真值边界带上加大 BCE 权重。

    实现上不引入距离变换图（那需要离线预计算，且对数据增强不友好），
    而是用形态学梯度得到边界带，作为 BCE 的权重图：
        w = 1 + alpha * boundary_band
    这样"边界处的错误"获得更高梯度，而实现只有几行、可解释。
    """

    def __init__(self, alpha: float = 4.0, kernel: int = 3):
        super().__init__()
        self.alpha = alpha
        self.kernel = kernel

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        k = self.kernel
        pad = k // 2
        t = target
        eroded = -F.max_pool2d(-t, k, stride=1, padding=pad)          # 腐蚀
        dilated = F.max_pool2d(t, k, stride=1, padding=pad)           # 膨胀
        band = (dilated - eroded).clamp(0, 1)
        weight = 1.0 + self.alpha * band
        loss = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
        return (loss * weight).mean()


class BANetLoss(nn.Module):
    """BANet 的联合损失：分割项 + λ·边界项。

    输入是模型的 ``(seg_logits, bnd_logits)`` 元组，这样训练循环不需要
    为不同模型写分支，统一 ``loss = criterion(model(x), target)``。
    边界只占约 5% 的像素，用 ``pos_weight`` 抵消类别不平衡。
    """

    def __init__(self, lam: float = 0.5, kernel: int = 3, pos_weight: float = 6.0):
        super().__init__()
        self.seg = DiceBCELoss()
        self.lam = lam
        self.kernel = kernel
        self.pos_weight = pos_weight

    def forward(self, out, target: torch.Tensor) -> torch.Tensor:
        if not (isinstance(out, (tuple, list)) and len(out) == 2):
            raise TypeError("BANetLoss 期望模型返回 (seg_logits, bnd_logits)")
        seg_logits, bnd_logits = out

        from ..models.banet import boundary_target

        band = boundary_target(target, self.kernel)
        seg_loss = self.seg(seg_logits, target)
        bnd_loss = F.binary_cross_entropy_with_logits(
            bnd_logits, band,
            pos_weight=torch.tensor(self.pos_weight, device=band.device),
        )
        return seg_loss + self.lam * bnd_loss


class ISCLoss(nn.Module):
    """创新点 B：层间一致性正则（Inter-Slice Consistency）。

    输入是同一位置的三组视图（中心分别在 z-1 / z / z+1）的预测，
    除逐视图的分割监督外，再要求相邻视图的预测互相一致：

        L = mean_v [Dice+BCE(p_v, y_v)] + λ · mean_v [1 - softDice(p_v, p_{v+1})]

    为什么这能抑制"锯齿"：2D 逐层预测在 z 方向上是独立的，
    相邻层的边界可能差一两个像素；一致性项让相邻层互相约束，
    相当于在没有 3D 卷积的前提下引入了 z 方向的平滑先验。
    """

    def __init__(self, lam: float = 0.1):
        super().__init__()
        self.base = DiceBCELoss()
        self.lam = lam

    def forward(self, out, target: torch.Tensor) -> torch.Tensor:
        if out.ndim != 5:
            raise TypeError("ISCLoss 期望输出形状 (B, V, 1, H, W)")
        seg = out.squeeze(2)  # (B, V, H, W)
        loss = self.base(seg, target)

        p = torch.sigmoid(seg)
        v = p.shape[1]
        cons = torch.zeros((), device=p.device)
        for i in range(v - 1):
            a, b = p[:, i], p[:, i + 1]
            dims = (1, 2)
            inter = (a * b).sum(dim=dims)
            denom = a.sum(dim=dims) + b.sum(dim=dims)
            cons = cons + (1 - (2 * inter + 1e-6) / (denom + 1e-6)).mean()
        return loss + self.lam * cons / max(1, v - 1)


class MulticlassDiceCELoss(nn.Module):
    """多类（背景/右肺/左肺）的 Dice + CrossEntropy 损失。

    logits: (B, C, H, W)；target: (B, H, W) 的 long 类别图（0..C-1）。
    Dice 按类逐样本计算后取平均（背景类也计入，避免类不平衡导致的偏向）。
    """

    def __init__(self, num_classes: int = 3, dice_weight: float = 1.0, ce_weight: float = 1.0):
        super().__init__()
        self.num_classes = int(num_classes)
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target)
        probs = torch.softmax(logits, dim=1)
        dice = logits.new_zeros(())
        for c in range(self.num_classes):
            t = (target == c).float()
            p = probs[:, c]
            inter = (p * t).sum(dim=(1, 2))
            denom = p.sum(dim=(1, 2)) + t.sum(dim=(1, 2))
            dice = dice + (1 - (2 * inter + 1e-6) / (denom + 1e-6)).mean()
        dice = dice / self.num_classes
        return self.ce_weight * ce + self.dice_weight * dice


def build_loss(name: str = "dice_bce", **kwargs) -> nn.Module:
    """按名字构造损失，方便用命令行切换做消融。"""
    name = name.lower()
    if name == "dice_bce":
        return DiceBCELoss(**kwargs)
    if name == "dice":
        return SoftDiceLoss(**kwargs)
    if name == "bce":
        return nn.BCEWithLogitsLoss(**kwargs)
    if name == "banet":
        return BANetLoss(**kwargs)
    if name == "isc":
        return ISCLoss(**kwargs)
    if name == "multiclass":
        return MulticlassDiceCELoss(**kwargs)
    raise ValueError(f"未知损失: {name}")
