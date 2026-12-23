"""模型、损失、数据集与数据增强的测试。"""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.dataset import LungSliceDataset, augment, build_slice_index
from src.engine.losses import BANetLoss, BoundaryLoss, DiceBCELoss, ISCLoss, SoftDiceLoss, build_loss
from src.models.banet import BANet, boundary_target
from src.models.unet import UNet


# --------------------------------------------------------------------------- #
# BANet（创新点 A）
# --------------------------------------------------------------------------- #
def test_banet_returns_two_heads():
    model = BANet(in_channels=3, base=8, depth=3)
    seg, bnd = model(torch.randn(2, 3, 64, 64))
    assert seg.shape == (2, 1, 64, 64)
    assert bnd.shape == (2, 1, 64, 64)


def test_banet_overhead_is_small():
    """边界分支应只增加很少的参数（<5%）。"""
    u = sum(p.numel() for p in UNet(base=32, depth=4).parameters())
    b = sum(p.numel() for p in BANet(base=32, depth=4).parameters())
    assert b > u
    assert (b - u) / u < 0.05, f"额外参数占比 {(b - u) / u:.1%} 偏大"


def test_boundary_target_is_a_ring():
    mask = torch.zeros(1, 1, 32, 32)
    mask[:, :, 8:24, 8:24] = 1.0
    band = boundary_target(mask, kernel=3)
    assert float(band.max()) == 1.0
    assert float(band[:, :, 16, 16]) == 0.0, "内部不应是边界"
    assert 0 < float(band.mean()) < 0.5, "边界只应占很小一部分"


def test_banet_loss_backward():
    model = BANet(in_channels=1, base=8, depth=3)
    crit = BANetLoss(lam=0.5)
    x = torch.randn(2, 1, 64, 64)
    target = torch.zeros(2, 1, 64, 64)
    target[:, :, 16:48, 16:48] = 1.0
    loss = crit(model(x), target)
    loss.backward()
    assert torch.isfinite(loss)


def test_banet_loss_rejects_wrong_output():
    crit = BANetLoss()
    with pytest.raises(TypeError):
        crit(torch.zeros(1, 1, 8, 8), torch.zeros(1, 1, 8, 8))


# --------------------------------------------------------------------------- #
# ISC（创新点 B）
# --------------------------------------------------------------------------- #
def test_isc_dataset_returns_views(workdir: Path):
    _write_case(workdir, "c1", n_slices=8, size=32, fg=(1, 8))
    ds = LungSliceDataset(["c1"], workdir, {"c1": [3]}, size=32, channels=3,
                          slices_per_case=1, train=False, seed=0, isc=True)
    imgs, msks = ds[0]
    assert imgs.shape == (3, 3, 32, 32), "三个视图，每个 2.5D 三通道"
    assert msks.shape == (3, 32, 32)


def test_isc_loss_shapes_and_backward():
    crit = ISCLoss(lam=0.1)
    out = torch.randn(2, 3, 1, 32, 32, requires_grad=True)
    target = (torch.rand(2, 3, 32, 32) > 0.5).float()
    loss = crit(out, target)
    loss.backward()
    assert torch.isfinite(loss)


def test_isc_loss_penalises_disagreement():
    """三个视图相同 vs 互相矛盾，后者的一致性项应更大。"""
    crit = ISCLoss(lam=1.0)
    target = torch.zeros(2, 3, 32, 32)
    target[:, :, 8:24, 8:24] = 1.0

    same = torch.full((2, 3, 1, 32, 32), 4.0)
    diff = same.clone()
    diff[:, 1] = -4.0  # 中间视图与两侧矛盾

    assert float(crit(diff, target)) > float(crit(same, target))


def test_isc_loss_rejects_wrong_ndim():
    crit = ISCLoss()
    with pytest.raises(TypeError):
        crit(torch.zeros(2, 1, 8, 8), torch.zeros(2, 8, 8))


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("channels", [1, 3])
def test_unet_output_shape(channels):
    model = UNet(in_channels=channels, base=8, depth=3)
    y = model(torch.randn(2, channels, 64, 64))
    assert y.shape == (2, 1, 64, 64)


def test_unet_handles_odd_input_size():
    """奇数边长不应因为下采样取整而崩掉（上采样按 skip 尺寸对齐）。"""
    model = UNet(in_channels=1, base=8, depth=3)
    assert model(torch.randn(1, 1, 100, 100)).shape == (1, 1, 100, 100)


def test_unet_depth_validation():
    with pytest.raises(ValueError):
        UNet(depth=1)


# --------------------------------------------------------------------------- #
# 损失
# --------------------------------------------------------------------------- #
def test_dice_loss_near_zero_for_perfect_prediction():
    logits = torch.full((2, 1, 16, 16), 8.0)  # sigmoid ≈ 1
    target = torch.ones(2, 1, 16, 16)
    assert float(SoftDiceLoss()(logits, target)) < 1e-3


def test_dice_loss_near_one_for_disjoint():
    logits = torch.full((1, 1, 16, 16), 8.0)
    target = torch.zeros(1, 1, 16, 16)
    assert float(SoftDiceLoss()(logits, target)) > 0.99


def test_dice_bce_is_differentiable():
    logits = torch.randn(2, 1, 16, 16, requires_grad=True)
    target = (torch.rand(2, 1, 16, 16) > 0.5).float()
    loss = DiceBCELoss()(logits, target)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(loss)


def test_boundary_loss_weights_edge_errors_higher():
    """同样数量的错分，发生在边界带上应比发生在内部产生更大损失。"""
    target = torch.zeros(1, 1, 32, 32)
    target[:, :, 8:24, 8:24] = 1.0
    crit = BoundaryLoss(alpha=6.0, kernel=3)

    # 情况 A：把方块的边缘一行判成背景（错在边界带上）
    pred_edge = target.clone()
    pred_edge[:, :, 8, 8:24] = 0.0
    # 情况 B：把内部一行判成背景（错在内部）
    pred_inner = target.clone()
    pred_inner[:, :, 16, 10:26] = 0.0

    def loss_for(pred):
        # 用 logit 表达"预测概率 ~ 0.05 / 0.95"
        logits = torch.where(pred > 0.5, torch.full_like(pred, 3.0),
                             torch.full_like(pred, -3.0))
        return float(crit(logits, target))

    assert loss_for(pred_edge) > loss_for(pred_inner)


def test_build_loss_dispatch():
    assert isinstance(build_loss("dice_bce"), DiceBCELoss)
    assert isinstance(build_loss("dice"), SoftDiceLoss)
    with pytest.raises(ValueError):
        build_loss("nope")


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def _write_case(root: Path, case: str, n_slices: int = 6, size: int = 64,
                fg: tuple = (1, 4)):
    img_dir, msk_dir = root / "imagesTr", root / "masksTr"
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    img = rng.random((n_slices, size, size)).astype(np.float16)
    msk = np.zeros((n_slices, size, size), dtype=np.uint8)
    msk[fg[0]:fg[1], 16:48, 16:48] = 1
    np.save(img_dir / f"{case}.npy", img)
    np.save(msk_dir / f"{case}.npy", msk)


def test_build_slice_index(workdir: Path):
    _write_case(workdir, "c1")
    idx = build_slice_index(workdir, cache=workdir / "idx.json")
    assert idx["c1"] == [1, 2, 3]
    assert (workdir / "idx.json").exists()
    assert build_slice_index(workdir, cache=workdir / "idx.json") == idx


def test_dataset_batch_shapes(workdir: Path):
    _write_case(workdir, "c1")
    ds = LungSliceDataset(["c1"], workdir, {"c1": [1, 2, 3]}, size=32, channels=3,
                          slices_per_case=2, train=False, seed=0)
    assert len(ds) == 2
    img, msk = ds[0]
    assert img.shape == (3, 32, 32) and img.dtype == torch.float32
    assert msk.shape == (1, 32, 32)
    assert float(msk.max()) == 1.0


def test_25d_channels_are_padded_at_volume_boundary(workdir: Path):
    """z=0 时前两层应相同（复制边界层），而不是补 0。"""
    _write_case(workdir, "c1")
    ds = LungSliceDataset(["c1"], workdir, {"c1": [0]}, size=32, channels=3,
                          slices_per_case=1, train=False, seed=0)
    img, _ = ds[0]
    assert torch.allclose(img[0], img[1])
    assert float(img[0].abs().sum()) > 0


def test_sampling_is_per_case_not_per_slice(workdir: Path):
    """层数差 10 倍的两例，每 epoch 被采样的切片数应当相同。"""
    _write_case(workdir, "big", n_slices=40, size=32, fg=(1, 40))
    _write_case(workdir, "small", n_slices=4, size=32, fg=(1, 4))
    idx = build_slice_index(workdir, cache=workdir / "idx.json")
    ds = LungSliceDataset(["big", "small"], workdir, idx, size=32, channels=1,
                          slices_per_case=3, train=True, seed=0)
    counts = Counter(c for c, _ in ds.pairs)
    assert counts["big"] == 3 and counts["small"] == 3


def test_dataset_resamples_each_epoch(workdir: Path):
    _write_case(workdir, "c1", n_slices=20, size=32, fg=(1, 20))
    ds = LungSliceDataset(["c1"], workdir, {"c1": list(range(1, 20))}, size=32,
                          channels=1, slices_per_case=4, train=True, seed=0)
    first = list(ds.pairs)
    ds.set_epoch(1)
    assert first != list(ds.pairs), "每 epoch 应重新抽样"


def test_augment_noop_when_eval():
    img = np.random.default_rng(0).random((3, 32, 32)).astype(np.float32)
    msk = np.zeros((32, 32), dtype=np.uint8)
    out_img, out_msk = augment(img, msk, np.random.default_rng(0), train=False)
    assert np.array_equal(out_img, img) and np.array_equal(out_msk, msk)


def test_augment_preserves_shape_and_range():
    rng = np.random.default_rng(0)
    img = rng.random((3, 64, 64)).astype(np.float32)
    msk = np.zeros((64, 64), dtype=np.uint8)
    msk[16:48, 16:48] = 1
    for _ in range(5):
        i2, m2 = augment(img, msk, np.random.default_rng(1), train=True)
        assert i2.shape == img.shape and m2.shape == msk.shape
        assert 0.0 <= float(i2.min()) and float(i2.max()) <= 1.0
        assert set(np.unique(m2)).issubset({0, 1})
