"""3D 解剖先验后处理。

网络是逐层（或 2.5D）预测的，输出必然带有 z 方向的不连续和零散假阳性。
后处理用三条解剖上成立的规则把它们收拾掉：

1. **只保留最大的 K 个连通域**（K=2，左右肺）。肺是人体里最大的低密度连通体，
   肠道气体、体外空气、床板伪影都是零碎小块。
2. **填内部空洞**。肺内血管/支气管在掩膜里可能被预测成背景，形成空腔；
   这些空腔不与外界连通，3D 填洞不会误填纵隔（纵隔与外界连通）。
3. **去除小连通域**（体积阈值）。

注意：这些规则**必须**量化其收益（Dice 与 HD95 前后对比），
否则等于"加了不知道有没有用的步骤"。
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

__all__ = [
    "keep_largest_k",
    "fill_holes_3d",
    "remove_small_objects",
    "postprocess",
    "describe",
]


def keep_largest_k(mask: np.ndarray, k: int = 2, connectivity: int = 1) -> np.ndarray:
    """保留体积最大的 k 个连通域。"""
    m = np.asarray(mask) > 0
    if not m.any() or k <= 0:
        return np.zeros_like(m, dtype=np.uint8)
    struct = ndi.generate_binary_structure(m.ndim, connectivity)
    labels, n = ndi.label(m, structure=struct)
    if n <= k:
        return m.astype(np.uint8)
    sizes = ndi.sum(m, labels, index=np.arange(1, n + 1))
    keep = np.argsort(sizes)[::-1][:k] + 1
    return np.isin(labels, keep).astype(np.uint8)


def fill_holes_3d(mask: np.ndarray) -> np.ndarray:
    """填内部空洞（3D 连通意义下）。

    必须在 3D 上做：逐层填洞会把纵隔当成"洞"填掉，因为单层切片里
    纵隔看起来是闭合的。
    """
    m = np.asarray(mask) > 0
    if not m.any():
        return np.zeros_like(m, dtype=np.uint8)
    return ndi.binary_fill_holes(m).astype(np.uint8)


def remove_small_objects(mask: np.ndarray, min_voxels: int = 500,
                         connectivity: int = 1) -> np.ndarray:
    """删除小于 min_voxels 的连通域。"""
    m = np.asarray(mask) > 0
    if not m.any():
        return np.zeros_like(m, dtype=np.uint8)
    struct = ndi.generate_binary_structure(m.ndim, connectivity)
    labels, n = ndi.label(m, structure=struct)
    if n == 0:
        return m.astype(np.uint8)
    sizes = ndi.sum(m, labels, index=np.arange(1, n + 1))
    keep = np.flatnonzero(sizes >= min_voxels) + 1
    return np.isin(labels, keep).astype(np.uint8)


def postprocess(
    prob_or_mask: np.ndarray,
    threshold: float = 0.5,
    keep_k: int = 2,
    min_voxels: int = 500,
    fill: bool = True,
) -> np.ndarray:
    """概率图或二值掩膜 -> 清理后的二值掩膜。"""
    m = (np.asarray(prob_or_mask) >= threshold).astype(np.uint8) \
        if prob_or_mask.dtype != bool else np.asarray(prob_or_mask).astype(np.uint8)
    if not m.any():
        return m
    m = remove_small_objects(m, min_voxels)
    m = keep_largest_k(m, keep_k)
    if fill:
        m = fill_holes_3d(m)
    return m


def postprocess_mc(pred: np.ndarray, min_voxels: int = 500) -> np.ndarray:
    """3 类（0 背景 / 1 右肺 / 2 左肺）的后处理：每类取最大连通域 + 3D 填洞。"""
    out = np.zeros_like(pred, dtype=np.uint8)
    for c in (1, 2):
        m = (pred == c).astype(np.uint8)
        if not m.any():
            continue
        m = remove_small_objects(m, min_voxels)
        m = keep_largest_k(m, 1)
        m = fill_holes_3d(m)
        out[m > 0] = c
    return out


def describe(mask: np.ndarray, spacing: Sequence[float] = (1.0, 1.0, 1.0)) -> Dict[str, float]:
    """统计连通域情况，用于对比后处理前后。"""
    m = np.asarray(mask) > 0
    struct = ndi.generate_binary_structure(m.ndim, 1)
    labels, n = ndi.label(m, structure=struct)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    if n:
        sizes = ndi.sum(m, labels, index=np.arange(1, n + 1)) * voxel_ml
        sizes = np.sort(sizes)[::-1]
    else:
        sizes = np.array([])
    return {
        "n_components": int(n),
        "largest_ml": float(sizes[0]) if sizes.size else 0.0,
        "second_ml": float(sizes[1]) if sizes.size > 1 else 0.0,
        "volume_ml": float(m.sum() * voxel_ml),
    }
