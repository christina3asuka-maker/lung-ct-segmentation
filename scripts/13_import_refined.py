#!/usr/bin/env python
"""13_import_refined.py —— 回收人工精修的掩膜，并计算"标签噪声"。

做什么
------
1. 扫描 data/refine/out/*.nii.gz（ITK-SNAP 保存的修正掩膜）；
2. 校验形状与自动掩膜一致，二值化，转回 (z,y,x) 的 uint8 存到
   data/processed/masks_refinedTr/<case>.npy；
3. 用 13 的指标算 **自动掩膜 vs 人工金标准** 的一致度 ——
   这就是创新点 C 需要的"标签噪声水平"的实测数字；
4. 写出 data/refine/refined_stats.csv 供报告引用。

用法:
    python scripts/13_import_refined.py
    python scripts/13_import_refined.py --refine-root data/refine
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="回收精修掩膜",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data-root", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--refine-root", default=str(ROOT / "data" / "refine"))
    return ap


def main() -> int:
    args = build_parser().parse_args()
    import nibabel as nib

    from src.engine.metrics import (case_metrics, dice, hd95,
                                     relative_volume_difference)

    data_root = Path(args.data_root)
    refine_root = Path(args.refine_root)
    out_dir = refine_root / "out"
    if not out_dir.exists():
        print(f"[错误] 还没有 {out_dir}，先按 docs/精修操作手册.md 完成精修并保存")
        return 2

    files = sorted(out_dir.glob("*.nii.gz"))
    if not files:
        print(f"[错误] {out_dir} 里没有 .nii.gz")
        return 2

    refined_dir = data_root / "masks_refinedTr"
    refined_dir.mkdir(parents=True, exist_ok=True)

    rows: List[dict] = []
    for f in files:
        case = f.name.replace(".nii.gz", "")
        auto_path = data_root / "masksTr" / f"{case}.npy"
        if not auto_path.exists():
            print(f"[跳过] {case}: 找不到对应的自动掩膜")
            continue

        img = nib.load(str(f))
        arr = np.asarray(img.dataobj)
        arr_zyx = arr.transpose(2, 1, 0)
        auto = np.load(auto_path)
        if arr_zyx.shape != auto.shape:
            print(f"[跳过] {case}: 形状不符 {arr_zyx.shape} vs 自动掩膜 {auto.shape}")
            continue

        m = (arr_zyx > 0).astype(np.uint8)
        np.save(refined_dir / f"{case}.npy", m)

        d = float(dice(m, auto))
        hd = float(hd95(m, auto, spacing=(1.0, 1.0, 1.0)))
        rvd = float(relative_volume_difference(m, auto))
        changed = int(np.count_nonzero(m != auto))
        rows.append({
            "case_id": case, "dice_auto_vs_refined": d, "hd95_auto_vs_refined": hd,
            "rvd_%": rvd, "changed_voxels": changed,
            "changed_fraction": changed / max(1, int((auto > 0).sum())),
            "refined_voxels": int(m.sum()), "auto_voxels": int(auto.sum()),
        })
        print(f"{case}: 自动 vs 精修 Dice={d:.4f}  HD95={hd:.2f} mm  改动 {changed} 体素")
        del arr, arr_zyx, m, auto

    if not rows:
        print("没有任何有效的精修掩膜被回收。")
        return 1

    df = pd.DataFrame(rows)
    out_csv = refine_root / "refined_stats.csv"
    try:
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    except PermissionError:
        # refine_root 在项目外（D:\lidc_refine）时，受限模式写不进去 → 回退到工作区
        out_csv = ROOT / "data" / "refined_stats.csv"
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 66)
    print(f"已回收 {len(df)} 例 -> {refined_dir}")
    print(f"标签噪声水平（自动 vs 人工）：Dice {df['dice_auto_vs_refined'].mean():.4f} "
          f"(min {df['dice_auto_vs_refined'].min():.4f})  "
          f"HD95 {df['hd95_auto_vs_refined'].mean():.2f} mm")
    print(f"统计表: {out_csv}")
    print("\n下一步：用精修金标准重算模型精度（把 --masks 指向 masks_refinedTr）:")
    print("  python scripts\\07_eval.py --ckpt experiments\\banet2d\\best.pth --split test "
          "--masks data\\processed\\masks_refinedTr")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
