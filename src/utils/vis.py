"""可视化工具：中文字体、窗宽窗位、掩膜叠加与拼图。

报告里的图必须能直接放进 Word，所以这里统一处理三件事：
1. 中文字体（matplotlib 默认字体没有 CJK 字形，会显示成方框）；
2. 肺窗显示范围（归一化后的 [0,1] 不是给人看的，要截到 [-1000,-200] HU 一带）；
3. 多病例拼图（200 例的质控不可能逐张看，拼成一张图一眼扫完）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

# 归一化到 [0,1] 的肺窗，转到"接近 -1000~-200 HU"的显示范围
LUNG_WINDOW = (0.0, 0.42)

_CJK_CANDIDATES = (
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC",
    "PingFang SC", "WenQuanYi Zen Hei",
)


def setup_cjk_font() -> Optional[str]:
    """选择并设置一个可用的中文字体，返回字体名（找不到则返回 None）。"""
    import matplotlib
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in _CJK_CANDIDATES:
        if name in available:
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return name
    return None


def window(img: np.ndarray, lo: float = LUNG_WINDOW[0], hi: float = LUNG_WINDOW[1]) -> np.ndarray:
    """按肺窗截断，便于显示。"""
    return np.clip(np.asarray(img, dtype=np.float32), lo, hi)


def overlay_axial(
    ax,
    image_slice: np.ndarray,
    mask_slice: np.ndarray,
    title: str = "",
    color: str = "lime",
    window_range=LUNG_WINDOW,
) -> None:
    """在一个 Axes 上画 CT 切片 + 掩膜轮廓。"""
    ax.imshow(window(image_slice, *window_range), cmap="gray")
    m = np.asarray(mask_slice) > 0
    if m.any():
        ax.contour(m.astype(float), levels=[0.5], colors=color, linewidths=1.0)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def qc_figure(
    image: np.ndarray,
    mask: np.ndarray,
    case_id: str,
    out_path: str | Path,
    n_slices: int = 3,
    dpi: int = 130,
) -> Path:
    """生成单个病例的 3 层质控图（上/中/下）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    setup_cjk_font()
    z = image.shape[0]
    fractions = np.linspace(0.3, 0.7, n_slices)
    picks = [int(z * f) for f in fractions]
    picks = [min(max(p, 0), z - 1) for p in picks]

    fig, axes = plt.subplots(1, n_slices, figsize=(4.3 * n_slices, 4.4))
    if n_slices == 1:
        axes = [axes]
    for ax, zz in zip(axes, picks):
        overlay_axial(ax, image[zz], mask[zz], f"轴位 z={zz}/{z - 1}")
    fig.suptitle(f"{case_id}：预标注掩膜（绿线）与重采样后 CT", fontsize=10)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def contact_sheet(
    pairs: Iterable[tuple],
    out_path: str | Path,
    ncols: int = 6,
    dpi: int = 110,
) -> Path:
    """把多个病例的"中间层 + 掩膜"拼成一张总览图。

    pairs: 可迭代的 (case_id, image_volume, mask_volume)
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    setup_cjk_font()
    pairs = list(pairs)
    n = len(pairs)
    ncols = min(ncols, max(n, 1))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.4 * ncols, 2.7 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax in axes[n:]:
        ax.axis("off")
    for ax, (cid, img, msk) in zip(axes, pairs):
        zz = int(img.shape[0] * 0.5)
        overlay_axial(ax, img[zz], msk[zz], cid.replace("LIDC-IDRI-", ""), color="lime")
        # 缩略图上不要坐标，只留病例编号

    fig.suptitle("预标注掩膜总览（中间层）", fontsize=11)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path
