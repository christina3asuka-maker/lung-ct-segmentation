#!/usr/bin/env python
"""12_export_refine.py —— 导出人工精修用的 NIfTI 数据包（图像 + 自动掩膜）。

产物（默认 --split test）:
    data/refine/in/<case>/image.nii.gz       HU 值 int16，1mm 各向同性
    data/refine/in/<case>/auto_mask.nii.gz   lungmask 自动掩膜，uint8 0/1
    data/refine/refine_manifest.csv          精修清单与优先级
    data/refine/README.txt                   本次精修的约定

为什么用 test 划分
------------------
test 的 30 例是唯一的"留出集"。如果精修的是 train 病例，那精修后的金标准
不能用来评估模型（模型见过它们）。所以精修 30 例 test 是最直接、最省的路径：
精修完成即可得到**真实测试精度**，同时拿到"自动标签 vs 人工金标准"的噪声水平。

用法:
    python scripts/12_export_refine.py                      # test 30 例
    python scripts/12_export_refine.py --split val          # 若还有时间，再精修 val
    python scripts/12_export_refine.py --cases LIDC-IDRI-0016 LIDC-IDRI-0020
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HU_LO, HU_HI = -1000.0, 400.0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="导出人工精修包",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data-root", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--out", default=str(ROOT / "data" / "refine"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--cases", nargs="*", default=None, help="显式指定病例（覆盖 --split）")
    return ap


def _nii(arr_zyx: np.ndarray, dtype):
    """(z,y,x) -> NIfTI 所需的 (x,y,z)，affine=单位阵（1mm 各向同性）。"""
    import nibabel as nib

    img = nib.Nifti1Image(np.ascontiguousarray(arr_zyx.transpose(2, 1, 0)).astype(dtype),
                          np.eye(4))
    return img


def main() -> int:
    args = build_parser().parse_args()
    import nibabel as nib

    data_root = Path(args.data_root)
    out_root = Path(args.out)
    in_root = out_root / "in"

    with open(data_root / "splits.json", encoding="utf-8") as fh:
        splits = json.load(fh)
    cases: List[str] = list(splits[args.split]) if not args.cases else list(args.cases)

    # 质控信息（不对称度 / 告警）
    mask_qc = pd.read_csv(ROOT / "data" / "raw" / "lidc_masks" / "qc_masks.csv", encoding="utf-8-sig")
    mask_qc = mask_qc.set_index("case_id")
    qc = pd.read_csv(data_root / "qc_report.csv", encoding="utf-8-sig")
    qc["thickness"] = qc["spacing_original"].str.split("x").str[0].astype(float)
    qc = qc.set_index("case_id")

    rows = []
    for c in cases:
        th = float(qc.loc[c, "thickness"]) if c in qc.index else float("nan")
        asym = float(mask_qc.loc[c, "asymmetry"]) if c in mask_qc.index else float("nan")
        warn = str(mask_qc.loc[c, "warnings"]) if c in mask_qc.index else ""
        flagged = bool(warn and warn not in ("nan", "None"))
        rows.append({"case_id": c, "thickness": th,
                     "group": "thin(<2mm)" if th < 2 else "thick(>=2mm)",
                     "asymmetry": asym, "flagged": flagged, "warnings": warn})
    df = pd.DataFrame(rows)

    # 优先级：告警病例（可能是真实病理）最优先，然后薄层/厚层交替
    flagged = df[df["flagged"]].sort_values("asymmetry", ascending=False)
    rest = df[~df["flagged"]]
    thin = rest[rest["group"].str.startswith("thin")].sort_values("case_id")
    thick = rest[rest["group"].str.startswith("thick")].sort_values("case_id")
    order = []
    for i in range(max(len(thin), len(thick))):
        if i < len(thick):
            order.append(thick.iloc[i])
        if i < len(thin):
            order.append(thin.iloc[i])
    ordered = pd.concat([flagged] + ([pd.DataFrame(order)] if order else []), ignore_index=True)
    ordered = ordered.drop_duplicates("case_id").reset_index(drop=True)
    ordered.insert(0, "order", range(1, len(ordered) + 1))
    ordered["image"] = [str(in_root / c / "image.nii.gz") for c in ordered["case_id"]]
    ordered["auto_mask"] = [str(in_root / c / "auto_mask.nii.gz") for c in ordered["case_id"]]
    ordered["save_mask_to"] = [str(out_root / "out" / f"{c}.nii.gz") for c in ordered["case_id"]]

    # ------------------------------------------------------------ 导出
    for i, c in enumerate(ordered["case_id"], 1):
        case_dir = in_root / c
        case_dir.mkdir(parents=True, exist_ok=True)
        if (case_dir / "image.nii.gz").exists() and (case_dir / "auto_mask.nii.gz").exists():
            print(f"[{i}/{len(ordered)}] {c} 已存在，跳过")
            continue

        img = np.load(data_root / "imagesTr" / f"{c}.npy")
        msk = np.load(data_root / "masksTr" / f"{c}.npy")
        hu = np.rint(img.astype(np.float32) * (HU_HI - HU_LO) + HU_LO).astype(np.int16)
        nib.save(_nii(hu, np.int16), case_dir / "image.nii.gz")
        nib.save(_nii((msk > 0).astype(np.uint8), np.uint8), case_dir / "auto_mask.nii.gz")
        print(f"[{i}/{len(ordered)}] {c}  shape={hu.shape}  HU=[{hu.min()},{hu.max()}]")

    out_dir = out_root / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_root / "refine_manifest.csv"
    ordered.to_csv(manifest, index=False, encoding="utf-8-sig")

    readme = [
        "人工精修包（LIDC-IDRI，1mm 各向同性）",
        "",
        "每个病例目录：image.nii.gz（CT，HU 值）+ auto_mask.nii.gz（lungmask 自动掩膜，0/1）",
        "用 ITK-SNAP 打开 image 作为主图像，再把 auto_mask 作为 segmentation 打开并修改。",
        "改完保存为 data/refine/out/<case>.nii.gz（不要覆盖 in/ 里的自动掩膜）。",
        "",
        "标注约定（肺野 = 胸膜以内的整个肺区域）：",
        "  · 包含肺实质、肺内血管/支气管、叶间裂",
        "  · 排除气管与主支气管（以隆突为界，隆突以上的气管不算肺）",
        "  · 实变、不张、磨玻璃：只要还在肺的解剖边界内，就应算入（这是'肺野'定义）",
        "  · 胸腔积液、气胸、胸壁组织不算",
        "",
        "精修完成后运行：python scripts/13_import_refined.py",
    ]
    (out_root / "README.txt").write_text("\n".join(readme), encoding="utf-8")

    print(f"\n共导出 {len(ordered)} 例 -> {in_root}")
    print(f"清单: {manifest}")
    print(ordered[["order", "case_id", "group", "asymmetry", "flagged"]].head(12).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
