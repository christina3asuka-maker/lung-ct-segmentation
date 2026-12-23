"""掩膜质控（src/engine/qc.py）的单元测试。

用"球体"构造掩膜，体积可以解析计算：V = 4/3·π·r³，
这样断言就不是"抄实现"，而是在核对几何真值。
"""

import numpy as np
import pytest

from src.engine import qc


def _sphere_mask(shape, centers, radii, label_values=(1, 2)):
    """在 shape 体积内挖若干球，按 label_values 赋值。"""
    zz, yy, xx = np.ogrid[0:shape[0], 0:shape[1], 0:shape[2]]
    mask = np.zeros(shape, dtype=np.uint8)
    for center, r, lab in zip(centers, radii, label_values):
        cz, cy, cx = center
        inside = ((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2) <= r * r
        mask[inside] = lab
    return mask


# 注意单位：1 mm³ = 0.001 mL。为了让"体素数 ≈ 毫升数"，测试里用 10mm 体素
# （1 个体素 = 1 mL），否则半径 8 的球只有 2 mL，会被体积下界拦下来。
VOXEL_10MM = (10.0, 10.0, 10.0)


def test_symmetric_lungs_no_warning():
    mask = _sphere_mask((30, 40, 60), [(15, 20, 20), (15, 20, 40)], [8, 8])
    r = qc.mask_quality(mask, spacing=VOXEL_10MM)
    assert r["n_warnings"] == 0
    assert r["asymmetry"] < 0.01
    # 两个半径 8 的球：2 × 4/3π·512 ≈ 4289 mL，落在 1500–8000 的合理区间内
    assert 4100 < r["vol_total_ml"] < 4500
    assert r["vol_right_ml"] == pytest.approx(r["vol_left_ml"], rel=0.01)


def test_volume_matches_analytic_sphere():
    mask = _sphere_mask((40, 40, 40), [(20, 20, 20)], [10], label_values=(1,))
    r = qc.mask_quality(mask, spacing=VOXEL_10MM)
    analytic = 4 / 3 * np.pi * 10 ** 3  # 体素数，1 体素 = 1 mL
    assert r["vol_right_ml"] == pytest.approx(analytic, rel=0.05)


def test_spacing_scales_volume():
    mask = _sphere_mask((40, 40, 40), [(20, 20, 20)], [10], label_values=(1,))
    v1 = qc.mask_quality(mask, VOXEL_10MM)["vol_total_ml"]
    v2 = qc.mask_quality(mask, (20.0, 10.0, 10.0))["vol_total_ml"]
    assert v2 == pytest.approx(2 * v1, rel=1e-6)


def test_asymmetric_triggers_warning():
    mask = _sphere_mask((40, 40, 60), [(20, 20, 20), (20, 20, 45)], [10, 5])
    r = qc.mask_quality(mask, spacing=VOXEL_10MM)
    assert r["asymmetry"] > qc.ASYMMETRY_MAX
    assert "左右不对称" in r["warnings"]
    assert r["n_warnings"] >= 1


def test_empty_mask():
    r = qc.mask_quality(np.zeros((10, 10, 10), dtype=np.uint8), spacing=(1, 1, 1))
    assert r["vol_total_ml"] == 0.0
    assert r["n_warnings"] == 1
    assert "空掩膜" in r["warnings"]
    assert np.isnan(r["asymmetry"])


def test_border_touching_flags_truncation():
    mask = np.zeros((10, 10, 10), dtype=np.uint8)
    mask[:] = 1  # 整个视野都是"肺" -> 必然被截断
    r = qc.mask_quality(mask, spacing=(1, 1, 1))
    assert r["border_fraction"] == pytest.approx(1.0)
    assert "视野截断" in r["warnings"]


def test_rejects_2d_input():
    with pytest.raises(ValueError):
        qc.mask_quality(np.zeros((10, 10), dtype=np.uint8), spacing=(1, 1))


def test_rejects_bad_spacing():
    with pytest.raises(ValueError):
        qc.mask_quality(np.zeros((4, 4, 4), dtype=np.uint8), spacing=(1.0, 1.0))
