"""传统阈值法基线（E0）的测试。"""

import numpy as np

from src.engine import classical


def _phantom(n=20, size=64):
    """合成胸部：体外空气、体轮廓、双肺、一个实变灶、一块噪声。"""
    img = np.zeros((n, size, size), dtype=np.float32)  # 归一化 0 = -1000 HU（空气）
    yy, xx = np.mgrid[0:size, 0:size]
    body = ((yy - 32) ** 2 / 26**2 + (xx - 32) ** 2 / 30**2) <= 1.0
    lung_r = ((yy - 30) ** 2 / 10**2 + (xx - 20) ** 2 / 8**2) <= 1.0
    lung_l = ((yy - 30) ** 2 / 10**2 + (xx - 44) ** 2 / 8**2) <= 1.0

    # 归一化值：(HU + 1000) / 1400
    def v(hu):
        return (hu + 1000.0) / 1400.0

    for z in range(n):
        img[z][body] = v(40.0)      # 软组织
    # 肺只出现在中间层：必须被体轮廓**包住**，否则与体外空气连通，
    # 3D 填洞就填不上（真实 CT 里肺尖/肺底也是被胸廓包住的）
    for z in range(2, n - 2):
        img[z][lung_r | lung_l] = v(-850.0)
    # 右肺后部放一个实变灶（+30 HU），避开肺中心
    region = np.zeros((n, size, size), dtype=bool)
    region[:, (yy - 36 >= 0) & (yy - 36 < 4) & (xx - 16 >= 0) & (xx - 22 < 0)] = True
    img[region] = v(30.0)
    return img


def test_classical_finds_both_lungs_and_excludes_outside_air():
    img = _phantom()
    mask = classical.classical_lung_mask(img)
    assert mask.sum() > 0
    # 体外空气（角落）不应被选中
    assert mask[0, 0, 0] == 0 and mask[-1, -1, -1] == 0
    # 肺中心应被选中
    assert mask[10, 30, 20] == 1
    assert mask[10, 30, 44] == 1


def test_classical_keeps_only_two_largest_components():
    img = _phantom()
    # 加一个孤立的小"气泡"
    img[0, 2, 2] = (40.0 + 1000) / 1400
    img[0, 2:4, 2:4] = -0.6
    mask = classical.classical_lung_mask(img, min_voxels=500)
    from scipy import ndimage as ndi

    _, n = ndi.label(mask)
    assert n <= 2


def test_classical_misses_consolidation():
    """实变灶（+30 HU）在阈值法里必然被漏掉——这是基线的主要缺陷。"""
    img = _phantom()
    mask = classical.classical_lung_mask(img)
    # 实变区域位于右肺后部（行 36–40、列 16–22）
    assert mask[10, 38, 18] == 0


def test_describe_steps_is_monotone_in_removal():
    img = _phantom()
    steps = classical.describe_steps(img)
    assert steps["final"] <= steps["after_keep_largest2"] <= steps["after_remove_small"]
    assert steps["final"] > 0


def test_empty_input():
    mask = classical.classical_lung_mask(np.ones((4, 32, 32), dtype=np.float32))
    assert mask.sum() == 0
