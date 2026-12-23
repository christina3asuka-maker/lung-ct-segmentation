"""模型定义。"""

from .banet import BANet
from .unet import UNet

__all__ = ["UNet", "BANet", "build_model"]


def build_model(name: str = "unet", **kwargs):
    """按名字构造模型，供训练/评估脚本共用。"""
    name = name.lower()
    if name == "unet":
        return UNet(**kwargs)
    if name == "banet":
        return BANet(**kwargs)
    raise ValueError(f"未知模型: {name}")
