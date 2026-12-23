"""评价指标（纯 numpy / scipy 实现，2D 与 3D 通用，支持各向异性体素）。

设计约定
--------
1. 所有函数接受任意维度的二值或概率数组；非 bool 输入按 ``threshold`` 二值化。
2. ``spacing`` 一律按**数组轴顺序**给出，即 3D 时为 ``(z, y, x)``，
   2D 时为 ``(y, x)``。距离类指标全部换算为物理单位（mm）。
3. 空掩膜语义：
   - 预测与真值均为空 -> Dice = 1.0（约定为完全正确），距离类返回 0；
   - 仅一方为空        -> Dice = 0.0，距离类返回 ``inf``（不能静默当成 0，
     否则"漏检"会在均值里被稀释）。
4. 面积/体积用 ``voxel_volume`` 单独计算，避免与 Dice 混用。

指标定义参考
------------
- Dice / IoU：重叠度。
- HD95：双向表面距离合并后的 95 分位数（挑战赛常用口径）。
- ASSD：双向表面距离均值。
- Boundary F1：容差 τ mm 内的边界点匹配 F1，对细结构比 Dice 敏感。
- RVD：相对体积差（%），临床关心肺容积测量误差。
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

__all__ = [
    "binarize",
    "dice",
    "iou",
    "dice_per_class",
    "sensitivity_specificity",
    "volume_ml",
    "relative_volume_difference",
    "surface",
    "surface_distances",
    "hd",
    "hd95",
    "assd",
    "boundary_metrics",
    "boundary_f1",
    "adjacent_slice_iou",
    "case_metrics",
    "aggregate",
]

EPS = 1e-8


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def binarize(x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """把概率图或标签图转成 bool 掩膜。"""
    arr = np.asarray(x)
    if arr.dtype == bool:
        return arr
    return arr > threshold


def _check_same_shape(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")


def _norm_spacing(spacing, ndim: int) -> Tuple[float, ...]:
    if spacing is None:
        return (1.0,) * ndim
    sp = tuple(float(s) for s in spacing)
    if len(sp) != ndim:
        raise ValueError(f"spacing {sp} 与数组维度 {ndim} 不匹配")
    return sp


# --------------------------------------------------------------------------- #
# 重叠类
# --------------------------------------------------------------------------- #
def dice(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5, empty_score: float = 1.0) -> float:
    """Dice 系数。两者皆空时返回 ``empty_score``。"""
    p, g = binarize(pred, threshold), binarize(gt, threshold)
    _check_same_shape(p, g)
    denom = int(p.sum()) + int(g.sum())
    if denom == 0:
        return float(empty_score)
    inter = int(np.count_nonzero(p & g))
    return 2.0 * inter / denom


def iou(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5, empty_score: float = 1.0) -> float:
    """Jaccard / IoU。两者皆空时返回 ``empty_score``。"""
    p, g = binarize(pred, threshold), binarize(gt, threshold)
    _check_same_shape(p, g)
    union = int(np.count_nonzero(p | g))
    if union == 0:
        return float(empty_score)
    return int(np.count_nonzero(p & g)) / union


def dice_per_class(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int,
    include_background: bool = False,
) -> Dict[int, float]:
    """多类别逐类 Dice，返回 ``{类别: dice}``。"""
    pred = np.asarray(pred)
    gt = np.asarray(gt)
    _check_same_shape(pred, gt)
    out: Dict[int, float] = {}
    start = 0 if include_background else 1
    for c in range(start, num_classes):
        out[c] = dice(pred == c, gt == c)
    return out


def sensitivity_specificity(
    pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5
) -> Tuple[float, float]:
    """(敏感度 / 召回率, 特异度)。两者皆空时返回 (1, 1)。"""
    p, g = binarize(pred, threshold), binarize(gt, threshold)
    _check_same_shape(p, g)
    tp = int(np.count_nonzero(p & g))
    fn = int(np.count_nonzero(~p & g))
    fp = int(np.count_nonzero(p & ~g))
    tn = int(np.count_nonzero(~p & ~g))
    sens = tp / (tp + fn) if (tp + fn) else 1.0
    spec = tn / (tn + fp) if (tn + fp) else 1.0
    return float(sens), float(spec)


def volume_ml(mask: np.ndarray, spacing: Optional[Sequence[float]] = None, threshold: float = 0.5) -> float:
    """体积（毫升）。"""
    m = binarize(mask, threshold)
    sp = _norm_spacing(spacing, m.ndim)
    voxel_mm3 = float(np.prod(sp))
    return float(m.sum()) * voxel_mm3 / 1000.0


def relative_volume_difference(
    pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5
) -> float:
    """相对体积差 RVD(%) = (V_pred - V_gt) / V_gt * 100。真值为空时返回 nan。"""
    vp = float(binarize(pred, threshold).sum())
    vg = float(binarize(gt, threshold).sum())
    if vg == 0:
        return float("nan")
    return (vp - vg) / vg * 100.0


# --------------------------------------------------------------------------- #
# 表面 / 距离类
# --------------------------------------------------------------------------- #
def surface(mask: np.ndarray, connectivity: int = 1, threshold: float = 0.5) -> np.ndarray:
    """提取掩膜的表面体素（与背景相邻的一层）。"""
    m = binarize(mask, threshold).astype(bool)
    if not m.any():
        return np.zeros_like(m, dtype=bool)
    struct = ndi.generate_binary_structure(m.ndim, connectivity)
    eroded = ndi.binary_erosion(m, structure=struct, border_value=0)
    return m & ~eroded


def _union_bbox(a: np.ndarray, b: np.ndarray) -> Tuple[slice, ...]:
    """两个掩膜并集的包围盒。

    距离变换只需在"含有表面的区域"上算：包围盒之外既没有表面体素，
    也不可能出现更近的表面，所以先裁剪是**数学等价**的，
    但能把 330×421×421 的体积缩到 ~250³，EDT 快 3–4 倍。
    """
    m = a | b
    slices = []
    for axis in range(m.ndim):
        others = tuple(i for i in range(m.ndim) if i != axis)
        idx = np.flatnonzero(np.any(m, axis=others)) if others else np.flatnonzero(m)
        if idx.size == 0:
            return tuple(slice(0, s) for s in m.shape)
        slices.append(slice(int(idx[0]), int(idx[-1]) + 1))
    return tuple(slices)


def surface_distances(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Optional[Sequence[float]] = None,
    connectivity: int = 1,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """双向表面距离（mm）：``(pred->gt, gt->pred)``。任一方为空时返回空数组。"""
    p = binarize(pred, threshold)
    g = binarize(gt, threshold)
    _check_same_shape(p, g)
    sp = _norm_spacing(spacing, p.ndim)

    if not p.any() or not g.any():
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    # 只在并集包围盒内算距离（等价且快得多）
    box = _union_bbox(p, g)
    p, g = p[box], g[box]

    sp_mask = surface(p, connectivity)
    sg_mask = surface(g, connectivity)
    if not sp_mask.any() or not sg_mask.any():
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    dt_to_gt = ndi.distance_transform_edt(~sg_mask, sampling=sp)
    dt_to_pred = ndi.distance_transform_edt(~sp_mask, sampling=sp)
    return dt_to_gt[sp_mask], dt_to_pred[sg_mask]


def distance_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Optional[Sequence[float]] = None,
    tolerance: float = 2.0,
    connectivity: int = 1,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """一次性导出全部距离/边界类指标（**只做一次距离变换**）。

    单独调用 hd95() + assd() + hd() + boundary_metrics() 会把同一份
    EDT 算 4 遍，在一个 330×421×421 的体上要多花十几秒。
    评估 30 例时这个开销非常可观，所以逐病例评估统一走这个入口。
    """
    p = binarize(pred, threshold)
    g = binarize(gt, threshold)
    _check_same_shape(p, g)
    sp = _norm_spacing(spacing, p.ndim)

    if not p.any() and not g.any():
        return {"hd": 0.0, "hd95": 0.0, "assd": 0.0,
                "boundary_precision": 1.0, "boundary_recall": 1.0,
                "boundary_f1": 1.0, "surface_dice": 1.0}
    if not p.any() or not g.any():
        return {"hd": float("inf"), "hd95": float("inf"), "assd": float("inf"),
                "boundary_precision": 0.0, "boundary_recall": 0.0,
                "boundary_f1": 0.0, "surface_dice": 0.0}

    d_pg, d_gp = surface_distances(p, g, sp, connectivity)
    if d_pg.size == 0 or d_gp.size == 0:
        return {"hd": float("inf"), "hd95": float("inf"), "assd": float("inf"),
                "boundary_precision": 0.0, "boundary_recall": 0.0,
                "boundary_f1": 0.0, "surface_dice": 0.0}

    all_d = np.concatenate([d_pg, d_gp])
    precision = float((d_pg <= tolerance).mean())
    recall = float((d_gp <= tolerance).mean())
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "hd": float(all_d.max()),
        "hd95": float(np.percentile(all_d, 95)),
        "assd": float(all_d.mean()),
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": float(f1),
        "surface_dice": 0.5 * (precision + recall),
    }


def hd95(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Optional[Sequence[float]] = None,
    connectivity: int = 1,
    threshold: float = 0.5,
) -> float:
    """95% 豪斯多夫距离（mm）。"""
    p, g = binarize(pred, threshold), binarize(gt, threshold)
    _check_same_shape(p, g)
    sp = _norm_spacing(spacing, p.ndim)  # 先校验，空掩膜也要暴露出维度错误
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        return float("inf")
    d_pg, d_gp = surface_distances(p, g, sp, connectivity)
    all_d = np.concatenate([d_pg, d_gp])
    return float(np.percentile(all_d, 95))


def hd(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Optional[Sequence[float]] = None,
    connectivity: int = 1,
    threshold: float = 0.5,
) -> float:
    """最大表面距离（mm），即严格 Hausdorff 距离。"""
    p, g = binarize(pred, threshold), binarize(gt, threshold)
    _check_same_shape(p, g)
    sp = _norm_spacing(spacing, p.ndim)
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        return float("inf")
    d_pg, d_gp = surface_distances(p, g, sp, connectivity)
    return float(max(d_pg.max(), d_gp.max()))


def assd(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Optional[Sequence[float]] = None,
    connectivity: int = 1,
    threshold: float = 0.5,
) -> float:
    """平均对称表面距离（mm）。"""
    p, g = binarize(pred, threshold), binarize(gt, threshold)
    _check_same_shape(p, g)
    sp = _norm_spacing(spacing, p.ndim)
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        return float("inf")
    d_pg, d_gp = surface_distances(p, g, sp, connectivity)
    return float(np.concatenate([d_pg, d_gp]).mean())


def boundary_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    tolerance: float = 2.0,
    spacing: Optional[Sequence[float]] = None,
    connectivity: int = 1,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """容差 ``tolerance``(mm) 下的边界精确率/召回率/F1 与 surface Dice。

    定义：预测边界点中，到真值边界距离 <= τ 的比例为精确率；
    真值边界点中，到预测边界距离 <= τ 的比例为召回率。
    surface Dice 为两者均值（不做调和），与 MSD / KiTS 的口径一致。
    """
    p, g = binarize(pred, threshold), binarize(gt, threshold)
    _check_same_shape(p, g)
    sp = _norm_spacing(spacing, p.ndim)

    if not p.any() and not g.any():
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "surface_dice": 1.0}
    if not p.any() or not g.any():
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "surface_dice": 0.0}

    sp_mask = surface(p, connectivity)
    sg_mask = surface(g, connectivity)
    d_to_gt = ndi.distance_transform_edt(~sg_mask, sampling=sp)
    d_to_pred = ndi.distance_transform_edt(~sp_mask, sampling=sp)

    precision = float((d_to_gt[sp_mask] <= tolerance).mean())
    recall = float((d_to_pred[sg_mask] <= tolerance).mean())
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": float(f1),
        "surface_dice": 0.5 * (precision + recall),
    }


def boundary_f1(
    pred: np.ndarray,
    gt: np.ndarray,
    tolerance: float = 2.0,
    spacing: Optional[Sequence[float]] = None,
    threshold: float = 0.5,
) -> float:
    """边界 F1（便捷封装）。"""
    return boundary_metrics(pred, gt, tolerance, spacing, threshold=threshold)["f1"]


# --------------------------------------------------------------------------- #
# 层间一致性（创新点 B 的专属指标）
# --------------------------------------------------------------------------- #
def adjacent_slice_iou(volume: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """统计相邻层 IoU 的均值与标准差，度量 z 方向的预测抖动（锯齿）。

    只在"相邻两层都有前景"的对上统计：全空层对会把方差稀释到 0；
    只有一侧为空的层对属于肺的上下端点（肺尖/肺底），
    把它算进来会混入"肺本来就没有"的正常情况，所以一并跳过。
    """
    vol = binarize(volume, threshold)
    if vol.ndim != 3:
        raise ValueError("adjacent_slice_iou 需要 3D 体数据")
    values: List[float] = []
    for z in range(vol.shape[0] - 1):
        a, b = vol[z], vol[z + 1]
        if not a.any() or not b.any():
            continue
        values.append(iou(a, b))
    if not values:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    arr = np.asarray(values)
    return {"mean": float(arr.mean()), "std": float(arr.std()), "n": int(arr.size)}


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def case_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Optional[Sequence[float]] = None,
    num_classes: Optional[int] = None,
    boundary_tolerance: float = 2.0,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """一次算完一个病例的全部指标，供实验表格直接使用。

    距离类指标全部来自同一次距离变换（``distance_metrics``），
    避免在体数据上重复做 4 次 EDT。
    """
    p, g = binarize(pred, threshold), binarize(gt, threshold)
    sens, spec = sensitivity_specificity(p, g)
    dm = distance_metrics(p, g, spacing, boundary_tolerance)
    out: Dict[str, float] = {
        "dice": dice(p, g),
        "iou": iou(p, g),
        "hd95": dm["hd95"],
        "assd": dm["assd"],
        "hd": dm["hd"],
        "sensitivity": sens,
        "specificity": spec,
        "rvd": relative_volume_difference(p, g),
        "boundary_f1": dm["boundary_f1"],
        "boundary_precision": dm["boundary_precision"],
        "boundary_recall": dm["boundary_recall"],
        "voxel_volume_ml": volume_ml(g, spacing),
    }
    if num_classes is not None and num_classes > 2:
        for c, v in dice_per_class(p, g, num_classes).items():
            out[f"dice_cls{c}"] = v
    return out


def aggregate(
    metric_dicts: Iterable[Dict[str, float]],
    keys: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """把逐病例指标聚合成 ``{指标: {mean, std, n, n_nan}}``，自动忽略 nan/inf。"""
    rows = [d for d in metric_dicts if d]
    if not rows:
        return {}
    keys = list(keys) if keys is not None else sorted({k for r in rows for k in r})
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        # 逐病例结果里可能混有 case_id 之类的字符串字段，直接跳过
        try:
            vals = np.asarray(
                [r.get(k, np.nan) for r in rows], dtype=np.float64
            )
        except (TypeError, ValueError):
            continue
        finite = np.isfinite(vals)
        if finite.any():
            fv = vals[finite]
            out[k] = {
                "mean": float(fv.mean()),
                "std": float(fv.std(ddof=1)) if fv.size > 1 else 0.0,
                "n": int(fv.size),
                "n_nan": int((~finite).sum()),
            }
        else:
            out[k] = {"mean": float("nan"), "std": float("nan"), "n": 0, "n_nan": int(vals.size)}
    return out
