"""TTA 的测试：变换与逆变换必须严格互逆。"""

import numpy as np
import pytest
import torch

from src.infer import tta


def test_apply_invert_are_inverse():
    x = torch.arange(2 * 1 * 8 * 8, dtype=torch.float32).reshape(2, 1, 8, 8)
    for name in ("id", "hflip", "vflip", "rot90"):
        y = tta._apply(x, name)
        back = tta._invert(y, name)
        assert torch.equal(back, x), f"{name} 的逆变换不正确"


def test_apply_rot90_shape_preserved():
    x = torch.zeros(1, 3, 16, 16)
    assert tta._apply(x, "rot90").shape == x.shape


def test_predict_with_tta_returns_probabilities():
    class Dummy(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(x.shape[0], 1, *x.shape[-2:])

    model = Dummy()
    x = torch.randn(2, 1, 16, 16)
    p = tta.predict_with_tta(model, x, transforms="flip")
    assert p.shape == (2, 1, 16, 16)
    # sigmoid(0) = 0.5
    assert torch.allclose(p, torch.full_like(p, 0.5), atol=1e-6)


def test_predict_with_tta_handles_tuple_output():
    class Dummy(torch.nn.Module):
        def forward(self, x):
            z = torch.zeros(x.shape[0], 1, *x.shape[-2:])
            return z, z  # 模拟 BANet

    x = torch.randn(1, 1, 16, 16)
    p = tta.predict_with_tta(Dummy(), x, transforms="flip", is_tuple_output=True)
    assert p.shape == (1, 1, 16, 16)


def test_resolve_presets():
    assert tta._resolve(None) == ["id"]
    assert tta._resolve("flip") == ["id", "hflip"]
    assert tta._resolve("d4") == ["id", "hflip", "vflip", "rot90"]
    assert tta._resolve("id,hflip") == ["id", "hflip"]


def test_unknown_transform_raises():
    with pytest.raises(ValueError):
        tta._apply(torch.zeros(1, 1, 4, 4), "nope")
