"""传统（非学习）肺实质分割基线：HU 阈值 + 形态学 + 连通域。

它在本项目里的作用不是"凑一个对比"，而是**回答一个必须回答的问题**：
既然肺是全身最"黑"的器官，一个简单的阈值法能做到多少？
如果深度学习只比它高几个点，那"引入深度学习"的必要性就要重新论证。

经典流程（与文献里 2000s 年代的做法一致）
----------------------------------------
1. HU 阈值：肺实质约 −950 ~ −700 HU，取 < −400 作为候选（同时会带进入体外空气）；
2. 体轮廓：> −500 HU 的区域填洞，得到"身体内部"；
   **必须逐层填洞**：3D 填洞会因为气管/口腔与外界连通而失效，
   导致整套流程在一半病例上直接输出空掩膜（实测 Dice=0）；
3. 与候选取交集 —— 去掉体外空气，保留肺与气管；
4. 去除小连通域，保留最大的 2 个（左右肺）；
5. 3D 填洞，去掉肺内血管造成的空腔。

已知缺陷（要写进报告）
----------------------
- 气管、主支气管与肺连通，会被一并保留；
- 大片实变/不张的肺（如 LIDC-IDRI-0016）密度接近软组织，阈值法会**整块漏掉**；
- 胸腔积液、胸膜增厚会侵蚀肺边界；
- 阈值对扫描协议（管电压、重建核）敏感。
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy import ndimage as ndi

__all__ = ["classical_lung_mask", "describe_steps"]


def _remove_small(mask: np.ndarray, min_voxels: int) -> np.ndarray:
    m = mask.astype(bool)
    struct = ndi.generate_binary_structure(m.ndim, 1)
    labels, n = ndi.label(m, structure=struct)
    if n <= 1:
        return m
    sizes = ndi.sum(m, labels, index=np.arange(1, n + 1))
    keep = np.flatnonzero(sizes >= min_voxels) + 1
    return np.isin(labels, keep)


def _keep_largest_k(mask: np.ndarray, k: int) -> np.ndarray:
    m = mask.astype(bool)
    if not m.any() or k <= 0:
        return np.zeros_like(m)
    struct = ndi.generate_binary_structure(m.ndim, 1)
    labels, n = ndi.label(m, structure=struct)
    if n <= k:
        return m
    sizes = ndi.sum(m, labels, index=np.arange(1, n + 1))
    keep = np.argsort(sizes)[::-1][:k] + 1
    return np.isin(labels, keep)


def classical_lung_mask(
    img_norm: np.ndarray,
    hu_window: tuple = (-1000.0, 400.0),
    lung_thresh: float = -400.0,
    body_thresh: float = -500.0,
    min_voxels: int = 2000,
    keep_k: int = 2,
) -> np.ndarray:
    """输入归一化到 [0,1] 的肺窗图像，输出二值肺掩膜。"""
    lo, hi = float(hu_window[0]), float(hu_window[1])
    hu = np.asarray(img_norm, dtype=np.float32) * (hi - lo) + lo

    air = hu < lung_thresh
    body = hu > body_thresh
    # 逐层填洞：3D 填洞会被气管与体外空气的连通"击穿"
    body_filled = np.stack([
        ndi.binary_fill_holes(body[z]) for z in range(body.shape[0])
    ]).astype(bool)
    mask = air & body_filled

    mask = _remove_small(mask, min_voxels)
    mask = _keep_largest_k(mask, keep_k)
    mask = ndi.binary_fill_holes(mask)
    return mask.astype(np.uint8)


def describe_steps(img_norm: np.ndarray, **kwargs) -> Dict[str, float]:
    """记录每一步之后的体素数，便于在报告里画流程图。"""
    lo, hi = -1000.0, 400.0
    hu = np.asarray(img_norm, dtype=np.float32) * (hi - lo) + lo
    air = hu < kwargs.get("lung_thresh", -400.0)
    body = np.stack([
        ndi.binary_fill_holes(hu[z] > kwargs.get("body_thresh", -500.0))
        for z in range(hu.shape[0])
    ]).astype(bool)
    step1 = air & body
    step2 = _remove_small(step1, kwargs.get("min_voxels", 2000))
    step3 = _keep_largest_k(step2, kwargs.get("keep_k", 2))
    step4 = ndi.binary_fill_holes(step3)
    return {
        "air_voxels": int(air.sum()),
        "after_body_intersect": int(step1.sum()),
        "after_remove_small": int(step2.sum()),
        "after_keep_largest2": int(step3.sum()),
        "final": int(step4.sum()),
    }
