"""metrics 模块的单元测试。

原则：每个断言都对应一个可以手算或可解释的几何事实，
避免"测试只是把实现再抄一遍"。
"""

import numpy as np
import pytest

from src.engine import metrics as M


# --------------------------------------------------------------------------- #
# 基础重叠
# --------------------------------------------------------------------------- #
def test_dice_identical():
    a = np.zeros((8, 8), dtype=bool)
    a[2:6, 2:6] = True
    assert M.dice(a, a) == pytest.approx(1.0)
    assert M.iou(a, a) == pytest.approx(1.0)


def test_dice_disjoint():
    a = np.zeros((8, 8), dtype=bool)
    b = np.zeros((8, 8), dtype=bool)
    a[0:2, 0:2] = True
    b[6:8, 6:8] = True
    assert M.dice(a, b) == pytest.approx(0.0)
    assert M.iou(a, b) == pytest.approx(0.0)


def test_dice_hand_computed():
    gt = np.zeros((4, 4), dtype=bool)
    gt[:1, :] = True  # 4 个体素
    pred = np.zeros((4, 4), dtype=bool)
    pred[:1, :2] = True  # 2 个体素，且都在 gt 内
    # Dice = 2*2 / (2+4) = 2/3, IoU = 2/4 = 0.5
    assert M.dice(pred, gt) == pytest.approx(2 / 3)
    assert M.iou(pred, gt) == pytest.approx(0.5)


def test_empty_semantics():
    empty = np.zeros((5, 5), dtype=bool)
    filled = np.ones((5, 5), dtype=bool)

    # 双方都空 -> 视为完全正确
    assert M.dice(empty, empty) == pytest.approx(1.0)
    assert M.hd95(empty, empty) == pytest.approx(0.0)
    assert M.assd(empty, empty) == pytest.approx(0.0)

    # 单方为空 -> 漏检，距离类必须是 inf，不能被稀释成 0
    assert M.dice(empty, filled) == pytest.approx(0.0)
    assert np.isinf(M.hd95(empty, filled))
    assert np.isinf(M.assd(filled, empty))


def test_probability_input_threshold():
    pred = np.array([[0.9, 0.1], [0.1, 0.1]], dtype=np.float32)
    gt = np.array([[True, False], [False, False]])
    # 阈值 0.5：只保留 0.9 那个体素 -> 完全正确
    assert M.dice(pred, gt, threshold=0.5) == pytest.approx(1.0)
    # 阈值 0.95：四个体素全部被排除 -> 漏检，Dice = 0
    assert M.dice(pred, gt, threshold=0.95) == pytest.approx(0.0)
    # 阈值 0.05：4 个体素全保留 -> 2*1/(4+1) = 0.4
    assert M.dice(pred, gt, threshold=0.05) == pytest.approx(0.4)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        M.dice(np.zeros((4, 4)), np.zeros((4, 5)))
    with pytest.raises(ValueError):
        M.hd95(np.zeros((4, 4)), np.zeros((4, 4)), spacing=(1.0, 1.0, 1.0))


# --------------------------------------------------------------------------- #
# 表面 / 距离
# --------------------------------------------------------------------------- #
def test_surface_single_voxel_is_itself():
    m = np.zeros((5, 5, 5), dtype=bool)
    m[2, 2, 2] = True
    s = M.surface(m)
    assert s.sum() == 1 and s[2, 2, 2]


def test_surface_cube_count():
    # 5^3 实心立方体的表面体素数 = 125 - 27 = 98
    m = np.ones((5, 5, 5), dtype=bool)
    assert M.surface(m).sum() == 98


def test_hd95_single_voxel_shift_exact():
    p = np.zeros((11, 11, 11), dtype=bool)
    g = np.zeros((11, 11, 11), dtype=bool)
    p[5, 5, 5] = True
    g[5, 5, 8] = True  # 沿 x 轴偏 3 个体素
    # 单个体素的表面就是它自己，所以所有距离都恰为 3
    assert M.hd95(p, g, spacing=(1, 1, 1)) == pytest.approx(3.0)
    assert M.hd(p, g, spacing=(1, 1, 1)) == pytest.approx(3.0)
    assert M.assd(p, g, spacing=(1, 1, 1)) == pytest.approx(3.0)


def test_hd95_respects_anisotropic_spacing():
    p = np.zeros((11, 11, 11), dtype=bool)
    g = np.zeros((11, 11, 11), dtype=bool)
    p[5, 5, 5] = True
    g[5, 5, 8] = True
    # x 轴体素间距 2.5 mm -> 3 个体素 = 7.5 mm
    assert M.hd95(p, g, spacing=(1.0, 1.0, 2.5)) == pytest.approx(7.5)


def test_hd95_shifted_square():
    a = np.zeros((40, 40), dtype=bool)
    b = np.zeros((40, 40), dtype=bool)
    a[5:15, 5:15] = True
    b[10:20, 5:15] = True  # 沿 y 平移 5
    d = M.hd95(a, b, spacing=(1, 1))
    assert 4.0 <= d <= 5.5


def test_hd95_concentric_disks():
    yy, xx = np.ogrid[-20:21, -20:21]
    r = np.sqrt(yy**2 + xx**2)
    a = r <= 6
    b = r <= 9
    d = M.hd95(a, b, spacing=(1, 1))
    assert 2.0 <= d <= 4.0
    # 半径差 3 mm，ASSD 应接近 3
    assert 2.0 <= M.assd(a, b, spacing=(1, 1)) <= 4.0


def test_distance_monotonic_in_shift():
    p = np.zeros((21, 21), dtype=bool)
    p[10, 10] = True
    prev = -1.0
    for shift in range(0, 6):
        g = np.zeros_like(p)
        g[10, 10 + shift] = True
        d = M.hd95(p, g, spacing=(1, 1))
        assert d >= prev
        prev = d
    assert prev == pytest.approx(5.0)


# --------------------------------------------------------------------------- #
# 边界指标
# --------------------------------------------------------------------------- #
def test_boundary_f1_identical_and_disjoint():
    a = np.zeros((30, 30), dtype=bool)
    a[10:20, 10:20] = True
    assert M.boundary_f1(a, a, tolerance=2.0) == pytest.approx(1.0)

    b = np.zeros((30, 30), dtype=bool)
    b[10:20, 26:29] = True  # 远离 a
    assert M.boundary_f1(a, b, tolerance=2.0) == pytest.approx(0.0)


def test_boundary_f1_within_tolerance():
    a = np.zeros((30, 30), dtype=bool)
    a[10:20, 10:20] = True
    b = np.zeros((30, 30), dtype=bool)
    b[11:21, 10:20] = True  # 平移 1，容差 2 -> 完全匹配
    assert M.boundary_f1(a, b, tolerance=2.0) == pytest.approx(1.0)


def test_boundary_metrics_keys():
    a = np.ones((10, 10), dtype=bool)
    bm = M.boundary_metrics(a, a, tolerance=1.0)
    assert set(bm) == {"precision", "recall", "f1", "surface_dice"}
    assert all(abs(v - 1.0) < 1e-9 for v in bm.values())


# --------------------------------------------------------------------------- #
# 体积
# --------------------------------------------------------------------------- #
def test_volume_and_rvd():
    g = np.zeros((10, 10, 10), dtype=bool)
    g[:5, :5, :4] = True  # 100 体素
    p = np.zeros_like(g)
    p[:5, :5, :8] = True  # 200 体素
    assert M.volume_ml(g, spacing=(1, 1, 1)) == pytest.approx(0.1)  # 100 mm^3
    assert M.volume_ml(g, spacing=(2, 1, 1)) == pytest.approx(0.2)
    assert M.relative_volume_difference(p, g) == pytest.approx(100.0)
    assert np.isnan(M.relative_volume_difference(g, np.zeros_like(g)))


def test_sensitivity_specificity():
    gt = np.zeros((4, 4), dtype=bool)
    gt[0, :] = True  # 4 个正例
    pred = np.zeros((4, 4), dtype=bool)
    pred[0, :2] = True  # TP=2, FN=2
    pred[1, :2] = True  # FP=2, TN=10
    sens, spec = M.sensitivity_specificity(pred, gt)
    assert sens == pytest.approx(0.5)
    assert spec == pytest.approx(10 / 12)


# --------------------------------------------------------------------------- #
# 多类、层间一致性、聚合
# --------------------------------------------------------------------------- #
def test_dice_per_class():
    gt = np.zeros((6, 6), dtype=np.uint8)
    gt[0:2, :] = 1
    gt[2:4, :] = 2
    pred = gt.copy()
    pred[2:3, :] = 1  # 类 2 的误差：一行被预测成类 1

    d = M.dice_per_class(pred, gt, num_classes=3)
    assert set(d) == {1, 2}
    assert d[1] < 1.0 and d[2] < 1.0
    assert M.dice_per_class(pred, pred, num_classes=3) == pytest.approx({1: 1.0, 2: 1.0})


def test_adjacent_slice_iou_constant_volume():
    vol = np.ones((5, 8, 8), dtype=bool)
    r = M.adjacent_slice_iou(vol)
    assert r["mean"] == pytest.approx(1.0)
    assert r["std"] == pytest.approx(0.0)
    assert r["n"] == 4


def test_adjacent_slice_iou_skips_empty_pairs():
    vol = np.zeros((4, 8, 8), dtype=bool)
    vol[1] = True
    vol[2] = True
    r = M.adjacent_slice_iou(vol)
    assert r["n"] == 1  # 只有 (1,2) 这一对非空
    assert r["mean"] == pytest.approx(1.0)


def test_adjacent_slice_iou_detects_jitter():
    rng = np.random.default_rng(0)
    base = np.zeros((8, 8), dtype=bool)
    base[2:6, 2:6] = True
    vol = np.stack([base] * 6)
    smooth = M.adjacent_slice_iou(vol)["mean"]
    noisy = vol.copy()
    noisy[3] = rng.random((8, 8)) > 0.5
    jitter = M.adjacent_slice_iou(noisy)["mean"]
    assert jitter < smooth


def test_aggregate_ignores_nan_and_inf():
    rows = [{"dice": 1.0}, {"dice": float("nan")}, {"dice": float("inf")}, {"dice": 0.5}]
    agg = M.aggregate(rows)
    assert agg["dice"]["n"] == 2
    assert agg["dice"]["n_nan"] == 2
    assert agg["dice"]["mean"] == pytest.approx(0.75)
    assert agg["dice"]["std"] == pytest.approx(0.3535533905932738, rel=1e-6)


def test_case_metrics_keys():
    a = np.zeros((16, 16), dtype=bool)
    a[4:12, 4:12] = True
    m = M.case_metrics(a, a, spacing=(1, 1))
    for k in ["dice", "iou", "hd95", "assd", "hd", "sensitivity", "specificity",
              "rvd", "boundary_f1", "voxel_volume_ml"]:
        assert k in m
    assert m["dice"] == pytest.approx(1.0)
    assert m["hd95"] == pytest.approx(0.0)
    assert m["rvd"] == pytest.approx(0.0)
