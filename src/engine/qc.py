"""掩膜质控：体积学指标与异常告警。

放在库层而不是脚本里，是因为同一套判据要在
①预标注后（筛出需要人工复核的病例）、
②模型推理后（筛出分割失败的病例）、
③实验分析（按困难样本分层统计）
三处复用。
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

__all__ = ["mask_quality", "VOLUME_RANGE_ML", "ASYMMETRY_MAX", "BORDER_MAX"]

# 成年人双肺总体积的合理区间（mL）
VOLUME_RANGE_ML: Tuple[float, float] = (1500.0, 8000.0)
# 左右肺体积比的合理上限（|R-L|/(R+L)）
ASYMMETRY_MAX = 0.25
# 掩膜贴着体积边界的比例超过这个值，说明视野被截断
BORDER_MAX = 0.02


def mask_quality(
    mask: np.ndarray,
    spacing: Sequence[float],
) -> Dict[str, float]:
    """计算掩膜的体积学质控指标。

    Parameters
    ----------
    mask : 数组 (z, y, x)，取值 0=背景 / 1=右肺 / 2=左肺；也接受二值 0/1。
    spacing : (dz, dy, dx)，单位 mm。

    Returns
    -------
    包含 vol_right_ml / vol_left_ml / vol_total_ml / asymmetry /
    border_fraction / n_warnings / warnings 的字典。
    """
    m = np.asarray(mask)
    if m.ndim != 3:
        raise ValueError(f"mask_quality 需要 3D 掩膜，实际 {m.shape}")
    sp = tuple(float(s) for s in spacing)
    if len(sp) != 3:
        raise ValueError(f"spacing 需要 3 个分量，实际 {sp}")

    voxel_ml = float(np.prod(sp)) / 1000.0
    right = int((m == 1).sum())
    left = int((m == 2).sum())
    r_ml, l_ml = right * voxel_ml, left * voxel_ml
    total_ml = r_ml + l_ml
    asym = abs(r_ml - l_ml) / total_ml if total_ml > 0 else float("nan")

    border = np.concatenate([
        m[0].ravel(), m[-1].ravel(),
        m[:, 0, :].ravel(), m[:, -1, :].ravel(),
        m[:, :, 0].ravel(), m[:, :, -1].ravel(),
    ])
    border_frac = float((border > 0).mean())

    warnings: List[str] = []
    if total_ml == 0:
        warnings.append("空掩膜")
    elif not (VOLUME_RANGE_ML[0] <= total_ml <= VOLUME_RANGE_ML[1]):
        warnings.append(f"体积异常 {total_ml:.0f} mL")
    if total_ml > 0 and asym > ASYMMETRY_MAX:
        warnings.append(f"左右不对称 {asym:.2f}")
    if border_frac > BORDER_MAX:
        warnings.append(f"疑似视野截断（边界体素 {border_frac:.1%}）")

    return {
        "vol_right_ml": r_ml,
        "vol_left_ml": l_ml,
        "vol_total_ml": total_ml,
        "asymmetry": asym,
        "border_fraction": border_frac,
        "n_warnings": len(warnings),
        "warnings": " | ".join(warnings),
    }
