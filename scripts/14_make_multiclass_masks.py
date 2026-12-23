#!/usr/bin/env python
"""14_make_multiclass_masks.py —— 从 lungmask 原生的 3 类掩膜重建 1mm 多类掩膜。

背景
----
`01_preprocess.py` 的 `--mask-root` 路径会把掩膜二值化（0/1），用于二分类训练。
但任务要求"自动分割出左右肺实质区域"——需要保留 lungmask 的原始标签：
    0 = 背景 / 胸腔（含纵隔、胸壁、气管、体外空气）
    1 = 右肺
    2 = 左肺（lungmask 的约定）

本脚本把 data/raw/lidc_masks/<case>.nii.gz（原生几何，标签 0/1/2）
重采样到与 imagesTr 相同的 1mm 网格（最近邻，**不二值化**），存到
data/processed/masks_mcTr/<case>.npy。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def resample_labels(volume: np.ndarray, spacing_zyx, target=(1.0, 1.0, 1.0)) -> np.ndarray:
    """最近邻重采样并**保留标签值**（不二值化）。"""
    import SimpleITK as sitk

    arr = np.ascontiguousarray(np.asarray(volume, dtype=np.uint8))
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(tuple(float(s) for s in reversed(tuple(spacing_zyx))))
    new_size = [int(round(sz * sp / tg)) for sz, sp, tg in
                zip(img.GetSize(), img.GetSpacing(), reversed(tuple(target)))]
    rs = sitk.ResampleImageFilter()
    rs.SetSize(new_size)
    rs.SetOutputSpacing(tuple(float(t) for t in reversed(tuple(target))))
    rs.SetOutputOrigin(img.GetOrigin())
    rs.SetOutputDirection(img.GetDirection())
    rs.SetTransform(sitk.Transform())
    rs.SetDefaultPixelValue(0)
    rs.SetInterpolator(sitk.sitkNearestNeighbor)
    out = sitk.GetArrayFromImage(rs.Execute(img))
    return out.astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser(description="重建多类（0/1/2）掩膜")
    ap.add_argument("--data-root", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--raw-mask-root", default=str(ROOT / "data" / "raw" / "lidc_masks"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    import nibabel as nib

    data_root = Path(args.data_root)
    out_dir = data_root / "masks_mcTr"
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = sorted(p.stem for p in (data_root / "imagesTr").glob("*.npy"))
    print(f"共 {len(cases)} 例")

    rows = []
    for i, case in enumerate(cases, 1):
        out = out_dir / f"{case}.npy"
        if out.exists() and not args.overwrite:
            continue
        raw_path = Path(args.raw_mask_root) / f"{case}.nii.gz"
        if not raw_path.exists():
            print(f"[跳过] {case}: 没有原始掩膜")
            continue

        img = nib.as_closest_canonical(nib.load(str(raw_path)))
        arr = np.asarray(img.dataobj, dtype=np.uint8)  # (x, y, z)
        zooms = img.header.get_zooms()[:3]
        vol = np.ascontiguousarray(arr.transpose(2, 1, 0))  # (z, y, x)
        spacing_zyx = (float(zooms[2]), float(zooms[1]), float(zooms[0]))

        mc = resample_labels(vol, spacing_zyx, target=(1.0, 1.0, 1.0))
        expect_shape = np.load(data_root / "imagesTr" / f"{case}.npy", mmap_mode="r").shape
        if mc.shape != expect_shape:
            print(f"[警告] {case} 形状不符 {mc.shape} vs {expect_shape}")
            continue

        np.save(out, mc)
        binary = (mc > 0)
        old = np.load(data_root / "masksTr" / f"{case}.npy") > 0
        mismatch = int(np.count_nonzero(binary != old))
        rows.append({
            "case_id": case, "shape": "x".join(map(str, mc.shape)),
            "n_right": int((mc == 1).sum()), "n_left": int((mc == 2).sum()),
            "mismatch_vs_binary": mismatch,
        })
        if i % 20 == 0 or i == len(cases):
            print(f"[{i}/{len(cases)}] {case} classes={np.unique(mc).tolist()} mismatch={mismatch}")

    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(data_root / "masks_mc_stats.csv", index=False, encoding="utf-8-sig")
        print("mismatch total:", int(df["mismatch_vs_binary"].sum()),
              "| cases with mismatch:", int((df["mismatch_vs_binary"] > 0).sum()))
        print(f"右肺体素 {df['n_right'].sum():,} | 左肺体素 {df['n_left'].sum():,}")
    print("done ->", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
