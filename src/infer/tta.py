"""测试时增强（TTA）。

为什么值得做
------------
肺实质的左右肺近似对称，模型对水平翻转的响应应当一致。
把"原图"和"水平翻转图"的预测平均，可以压掉单次前向的随机边界抖动，
代价是推理时间翻倍。

只用水平翻转，不用 8 折 D4：本项目训练时的旋转增强只有 ±15°，
整幅 90° 旋转属于训练分布之外，单模型在这种输入上的预测质量会下降，
平均进来反而可能伤害结果。这一点在报告里应作为"设计取舍"说明。

接口
----
``predict_with_tta(model, x, transforms)`` 返回概率图（已含 sigmoid），
调用方不需要关心变换与逆变换的细节。
"""

from __future__ import annotations

from typing import Iterable, List, Sequence

import torch

__all__ = ["AVAILABLE", "predict_with_tta"]

# 支持的变换名 -> 说明
AVAILABLE = {
    "id": "原图",
    "hflip": "水平翻转（左右肺互换，解剖上成立）",
    "vflip": "垂直翻转（解剖上不成立，仅用于消融对比）",
    "rot90": "逆时针 90°",
}


def _apply(x: torch.Tensor, name: str) -> torch.Tensor:
    if name == "id":
        return x
    if name == "hflip":
        return torch.flip(x, dims=[-1])
    if name == "vflip":
        return torch.flip(x, dims=[-2])
    if name == "rot90":
        return torch.rot90(x, 1, dims=[-2, -1])
    raise ValueError(f"未知变换: {name}")


def _invert(y: torch.Tensor, name: str) -> torch.Tensor:
    if name == "id":
        return y
    if name == "hflip":
        return torch.flip(y, dims=[-1])
    if name == "vflip":
        return torch.flip(y, dims=[-2])
    if name == "rot90":
        return torch.rot90(y, -1, dims=[-2, -1])
    raise ValueError(f"未知变换: {name}")


def _resolve(transforms) -> List[str]:
    if transforms is None or transforms == "none":
        return ["id"]
    if isinstance(transforms, str):
        presets = {
            "flip": ["id", "hflip"],
            "d4": ["id", "hflip", "vflip", "rot90"],
        }
        if transforms in presets:
            return presets[transforms]
        # 逗号分隔的自定义组合
        return [t.strip() for t in transforms.split(",") if t.strip()]
    return list(transforms)


@torch.no_grad()
def predict_with_tta(
    model: torch.nn.Module,
    x: torch.Tensor,
    transforms: Iterable[str] | str | None = None,
    amp: bool = True,
    is_tuple_output: bool = False,
) -> torch.Tensor:
    """对 batch 做 TTA，返回平均后的概率图 (B, 1, H, W)。"""
    names = _resolve(transforms)
    acc: torch.Tensor | None = None

    for name in names:
        xt = _apply(x, name)
        with torch.autocast("cuda", dtype=torch.float16,
                            enabled=amp and x.device.type == "cuda"):
            out = model(xt)
        if isinstance(out, (tuple, list)):
            out = out[0]
        prob = torch.sigmoid(out.float())
        prob = _invert(prob, name)
        acc = prob if acc is None else acc + prob

    assert acc is not None
    return acc / len(names)
