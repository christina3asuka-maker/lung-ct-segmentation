"""后处理（连通域 / 填洞 / 小目标）的测试。"""

import numpy as np
import pytest

from src.engine import postprocess as pp


def _two_lungs(shape=(12, 40, 40)):
    m = np.zeros(shape, dtype=np.uint8)
    m[2:10, 8:18, 8:18] = 1
    m[2:10, 8:18, 22:32] = 1
    return m


def test_keep_largest_k_removes_noise():
    m = _two_lungs()
    m[0, 0, 0] = 1          # 孤立噪声
    m[11, 39, 39] = 1
    out = pp.keep_largest_k(m, k=2)
    assert out[0, 0, 0] == 0 and out[11, 39, 39] == 0
    assert out[5, 10, 10] == 1 and out[5, 10, 25] == 1


def test_keep_largest_k_keeps_all_when_fewer():
    m = _two_lungs()
    out = pp.keep_largest_k(m, k=5)
    assert out.sum() == m.sum()


def test_fill_holes_3d():
    m = np.zeros((10, 20, 20), dtype=np.uint8)
    m[2:8, 5:15, 5:15] = 1
    m[4:6, 8:12, 8:12] = 0   # 内部挖空
    assert m.sum() < 6 * 10 * 10
    filled = pp.fill_holes_3d(m)
    assert filled[5, 9, 9] == 1
    assert filled.sum() > m.sum()


def test_fill_holes_does_not_fill_open_boundary_gap():
    """与外界连通的缺口不应被填上（这是 3D 填洞相对逐层填洞的关键优势）。"""
    m = np.zeros((10, 20, 20), dtype=np.uint8)
    m[2:8, 5:15, 5:15] = 1
    m[2:8, 5:15, 5:7] = 0    # 向一侧开口
    filled = pp.fill_holes_3d(m)
    assert filled[4, 9, 5] == 0


def test_remove_small_objects():
    m = _two_lungs()
    m[0, 0:2, 0:2] = 1       # 8 体素的小块
    out = pp.remove_small_objects(m, min_voxels=100)
    assert out[0, 0, 0] == 0 and out[5, 10, 10] == 1


def test_postprocess_pipeline():
    m = _two_lungs().astype(np.float32) * 0.9
    m[0, 0, 0] = 0.9          # 噪声
    out = pp.postprocess(m, threshold=0.5, keep_k=2, min_voxels=50)
    assert out.dtype == np.uint8
    assert out[0, 0, 0] == 0
    assert out[5, 10, 10] == 1


def test_postprocess_empty_input():
    out = pp.postprocess(np.zeros((4, 8, 8), dtype=np.float32))
    assert out.sum() == 0


def test_describe_counts_components():
    m = _two_lungs()
    info = pp.describe(m, spacing=(1, 1, 1))
    assert info["n_components"] == 2
    assert info["largest_ml"] == pytest.approx(info["second_ml"])
    assert info["volume_ml"] > 0
