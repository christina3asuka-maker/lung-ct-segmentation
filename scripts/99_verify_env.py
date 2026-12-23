"""环境自检：版本、GPU、显存、一个小规模的卷积吞吐测试。

用法：
    python scripts/99_verify_env.py
"""
from __future__ import annotations

import importlib
import platform
import sys
import time

CORE_MODULES = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("monai", "monai"),
    ("SimpleITK", "SimpleITK"),
    ("pydicom", "pydicom"),
    ("nibabel", "nibabel"),
    ("cv2", "opencv-python"),
    ("skimage", "scikit-image"),
    ("sklearn", "scikit-learn"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("tensorboard", "tensorboard"),
    ("gradio", "gradio"),
    ("tqdm", "tqdm"),
    ("yaml", "pyyaml"),
]

OPTIONAL_MODULES = [
    ("lungmask", "lungmask"),
    ("timm", "timm"),
    ("einops", "einops"),
]


def _ver(mod) -> str:
    return getattr(mod, "__version__", "unknown")


def main() -> int:
    print("=" * 68)
    print("Lung-CT segmentation :: environment check")
    print("=" * 68)
    print(f"python      : {sys.version.split()[0]}  ({sys.executable})")
    print(f"platform    : {platform.platform()}")

    missing = []
    for mod_name, pkg_name in CORE_MODULES + OPTIONAL_MODULES:
        optional = any(mod_name == m for m, _ in OPTIONAL_MODULES)
        try:
            mod = importlib.import_module(mod_name)
            print(f"{pkg_name:<18}: {_ver(mod)}")
        except Exception as exc:  # noqa: BLE001
            tag = "OPTIONAL-MISSING" if optional else "MISSING"
            print(f"{pkg_name:<18}: {tag} ({type(exc).__name__})")
            if not optional:
                missing.append(pkg_name)

    print("-" * 68)
    try:
        import torch
    except Exception:
        print("torch 无法导入，跳过 GPU 检查。")
        return 1

    print(f"cuda available : {torch.cuda.is_available()}")
    print(f"cuda version   : {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("!! 未检测到可用 CUDA，训练将回退到 CPU。")
        return 2

    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    print(f"device         : {props.name}  (capability {props.major}.{props.minor})")
    print(f"total memory   : {props.total_memory / 1024 ** 3:.2f} GiB")

    # 一个小基准：3 层 512x512 输入过 4 个 3x3 卷积，测吞吐与峰值显存
    dev = torch.device("cuda")
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 32, 3, padding=1),
        torch.nn.ReLU(inplace=True),
        torch.nn.Conv2d(32, 32, 3, padding=1),
        torch.nn.ReLU(inplace=True),
        torch.nn.Conv2d(32, 64, 3, padding=1),
        torch.nn.ReLU(inplace=True),
        torch.nn.Conv2d(64, 2, 1),
    ).to(dev)

    batch = 8
    x = torch.randn(batch, 3, 512, 512, device=dev)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    with torch.autocast("cuda", dtype=torch.float16):
        for _ in range(3):  # warmup
            model(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_iter = 10
        for _ in range(n_iter):
            model(x)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / n_iter

    peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    print(f"benchmark      : {batch}x3x512x512 forward  {dt * 1000:.1f} ms/iter, "
          f"peak {peak:.2f} GiB")

    if missing:
        print("-" * 68)
        print("缺失的必需包：" + ", ".join(missing))
        return 1

    print("-" * 68)
    print("OK: 环境检查通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
