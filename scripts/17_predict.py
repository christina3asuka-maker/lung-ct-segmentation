#!/usr/bin/env python
"""17_predict.py —— 对一份新的 CT 做肺实质分割（3 类：背景 / 右肺 / 左肺）。

输入：一个 DICOM 序列目录，或一个 .nii / .nii.gz 文件（CT，HU 值）
输出：<out>/mask.nii.gz（uint8，0=背景 1=右肺 2=左肺，1mm 体素）
      <out>/summary.json（体积、形状、耗时等）
      <out>/preview.png（可选，三层叠加预览）

流程：读入（DICOM/NIfTI）→ 重采样 1mm → 肺窗归一化 → U-Net 3 类推理
      → 逐类后处理（最大连通域 + 填洞）→ 保存掩膜 + 体积统计

用法：
    python scripts/17_predict.py --src "D:\ct\case001" --out predictions/case001
    python scripts/17_predict.py --src D:\lidc_refine\in\LIDC-IDRI-0007\image.nii.gz
    python scripts/17_predict.py --src "D:\ct\case001" --no-postprocess

说明：
    · 模型默认是 3 类的 U-Net（experiments/unet3c_v2/best.pth），可用 --ckpt 换；
    · 输出掩膜是 1mm 等体素网格（与训练/评估一致）；体积单位按 1mm³ = 0.001 mL 换算；
    · 只做推理，不计算 Dice（没有金标准）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_CKPT = ROOT / "experiments" / "unet3c_v2" / "best.pth"
HU_LO, HU_HI = -1000.0, 400.0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="新 CT 的肺实质分割推理（3 类）",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("--src", required=True, help="DICOM 序列目录，或 .nii/.nii.gz 文件")
    ap.add_argument("--out", default=None, help="输出目录（默认 predictions/<名字>）")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--no-postprocess", action="store_true")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--show-preview", action="store_true",
                    help="生成预览图后自动用系统默认看图程序打开")
    return ap


def load_volume(src: Path):
    """返回 (HU volume float32 (z,y,x), spacing_zyx, meta)。"""
    from src.data.preprocess import read_image_volume

    if src.is_dir():
        from src.data.dicom_io import read_dicom_series

        return read_dicom_series(src)
    return read_image_volume(src)


def predict_volume(vol_norm: np.ndarray, cfg: dict, model, device, batch_size: int = 8) -> np.ndarray:
    """vol_norm: [0,1] float (z,y,x) → 类别图 uint8 (z,y,x)。"""
    import cv2
    import torch

    z_dim, h, w = vol_norm.shape
    size = int(cfg["size"])
    ch = int(cfg["channels"])
    pred = np.zeros((z_dim, h, w), dtype=np.uint8)

    with torch.no_grad():
        for start in range(0, z_dim, batch_size):
            zs = list(range(start, min(start + batch_size, z_dim)))
            batch = []
            for z in zs:
                if ch == 1:
                    img = np.asarray(vol_norm[z], dtype=np.float32)[None]
                else:
                    zz = [min(max(z + d, 0), z_dim - 1) for d in (-1, 0, 1)]
                    img = np.stack([np.asarray(vol_norm[k], dtype=np.float32) for k in zz], axis=0)
                if img.shape[-1] != size:
                    img = np.stack(
                        [cv2.resize(c, (size, size), interpolation=cv2.INTER_LINEAR) for c in img],
                        axis=0)
                batch.append(img)

            x = torch.from_numpy(np.stack(batch)).float().to(device)
            with torch.autocast("cuda", dtype=torch.float16,
                                enabled=device.type == "cuda"):
                out = model(x)
            if isinstance(out, (tuple, list)):
                out = out[0]
            lab = torch.softmax(out.float(), dim=1).argmax(dim=1).cpu().numpy().astype(np.uint8)
            for k, z in enumerate(zs):
                p = lab[k]
                if p.shape != (h, w):
                    p = cv2.resize(p, (w, h), interpolation=cv2.INTER_NEAREST)
                pred[z] = p
    return pred


def save_mask(mask: np.ndarray, path: Path) -> None:
    """mask (z,y,x) → NIfTI (x,y,z)，affine=单位阵（1mm 等体素）。"""
    import nibabel as nib

    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(np.ascontiguousarray(mask.transpose(2, 1, 0)).astype(np.uint8), np.eye(4))
    nib.save(img, str(path))


def save_preview(vol_norm: np.ndarray, mask: np.ndarray, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.utils.vis import setup_cjk_font, window

    setup_cjk_font()
    z_dim = vol_norm.shape[0]
    picks = [int(z_dim * f) for f in (0.35, 0.5, 0.65)]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4))
    for ax, z in zip(axes, picks):
        ax.imshow(window(vol_norm[z], 0, 0.42), cmap="gray")
        ax.contour(mask[z] == 1, [0.5], colors="red", linewidths=1.0)
        ax.contour(mask[z] == 2, [0.5], colors="deepskyblue", linewidths=1.0)
        ax.set_title(f"z={z}/{z_dim-1}", fontsize=9)
        ax.axis("off")
    fig.suptitle("3 类分割预览：红=右肺，蓝=左肺", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = build_parser().parse_args()
    import torch

    from src.data.resample import normalize_hu, resample_array
    from src.engine.postprocess import postprocess_mc
    from src.models import build_model

    src = Path(args.src)
    if not src.exists():
        print(f"[错误] 输入不存在: {src}")
        return 2
    out_dir = Path(args.out) if args.out else ROOT / "predictions" / (src.name if src.is_dir() else src.stem.replace(".nii", ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"读取 {src} ...")
    volume, spacing, meta = load_volume(src)
    if volume.ndim != 3:
        print(f"[错误] 期望 3D 体积，实际 shape={volume.shape}")
        return 2
    print(f"  原始: shape={tuple(volume.shape)} spacing={tuple(round(float(s),3) for s in spacing)}")

    # ---- 与训练一致的预处理：1mm 重采样 → 肺窗归一化 ----
    vol_rs, spacing_rs = resample_array(volume, spacing, (1.0, 1.0, 1.0), is_mask=False)
    vol_norm = normalize_hu(vol_rs, HU_LO, HU_HI, dtype=np.float32)
    print(f"  预处理后: shape={vol_norm.shape} spacing={tuple(round(float(s),2) for s in spacing_rs)}")

    # ---- 模型 ----
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        print(f"[错误] 找不到权重 {ckpt_path}")
        return 2
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.get("model", "unet"), in_channels=cfg["channels"], out_channels=3,
                        base=cfg.get("base", 32), depth=cfg.get("depth", 4)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"模型: {cfg.get('model','unet')} 3类 | 输入通道 {cfg['channels']} | 设备 {device}")

    # ---- 推理 ----
    pred = predict_volume(vol_norm, cfg, model, device, args.batch_size)
    if not args.no_postprocess:
        pred = postprocess_mc(pred)
    print(f"  推理完成，用时 {time.perf_counter()-t0:.1f}s")

    # ---- 保存 ----
    mask_path = out_dir / "mask.nii.gz"
    save_mask(pred, mask_path)
    preview_path = out_dir / "preview.png"
    if not args.no_preview:
        try:
            save_preview(vol_norm, pred, preview_path)
        except Exception as exc:  # noqa: BLE001
            preview_path = None
            print(f"  [提示] 预览图生成失败: {exc}")

    r_vox = int((pred == 1).sum()); l_vox = int((pred == 2).sum())
    summary = {
        "src": str(src),
        "model_ckpt": str(ckpt_path),
        "input_shape": list(volume.shape),
        "output_shape": list(pred.shape),
        "spacing_mm": list(spacing_rs),
        "postprocess": not args.no_postprocess,
        "volume_right_ml": r_vox / 1000.0,
        "volume_left_ml": l_vox / 1000.0,
        "volume_total_ml": (r_vox + l_vox) / 1000.0,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("-" * 60)
    print(f"右肺体积 {r_vox/1000:.0f} mL | 左肺体积 {l_vox/1000:.0f} mL | 合计 {(r_vox+l_vox)/1000:.0f} mL")
    print(f"掩膜: {mask_path}")
    if preview_path is not None:
        print(f"预览: {preview_path}")
    print(f"摘要: {out_dir / 'summary.json'}")
    if args.show_preview and preview_path is not None and preview_path.exists():
        try:
            import os

            os.startfile(str(preview_path))  # Windows：用默认看图工具打开
        except Exception as exc:  # noqa: BLE001
            print(f"  [提示] 无法自动打开预览: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
