#!/usr/bin/env python
"""01_preprocess.py —— 批量把 DICOM / NIfTI 转成训练用的 npy 缓存。

用法示例
--------
# 单个 DICOM 序列目录
python scripts/01_preprocess.py --src "D:\\ct\\case001"

# 单个 NIfTI + 对应掩膜（COVID-19-CT-Seg 的组织形式）
python scripts/01_preprocess.py --src data/raw/covid19/ct/coronacases_001.nii.gz \
    --mask data/raw/covid19/lung/coronacases_001.nii.gz --case-id coronacases_001

# 整个根目录（每个一级子目录 = 一个病例）
python scripts/01_preprocess.py --src data/raw/lidc --limit 5 --overwrite

# 只列出将要处理的病例，不真正执行
python scripts/01_preprocess.py --src data/raw/lidc --dry-run
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocess import (  # noqa: E402
    PreprocessError,
    discover_cases,
    preprocess_case,
)

MASK_CANDIDATES = (".nii.gz", ".nii", ".mhd", ".nrrd")


def _find_mask(mask_root: Path, case_id: str) -> Optional[Path]:
    for ext in MASK_CANDIDATES:
        p = mask_root / f"{case_id}{ext}"
        if p.exists():
            return p
    # 少数数据集把掩膜放在子目录里
    for p in mask_root.rglob(f"{case_id}*"):
        if p.is_file() and any(str(p).lower().endswith(e) for e in MASK_CANDIDATES):
            return p
    return None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="DICOM/NIfTI -> 归一化 npy 缓存（含质控报告）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--src", required=True, help="DICOM 目录 / NIfTI 文件 / 病例根目录")
    ap.add_argument("--dst", default=str(ROOT / "data" / "processed"), help="输出根目录")
    ap.add_argument("--case-id", default=None, help="单病例模式下的病例 ID")
    ap.add_argument("--mask", default=None, help="单病例模式下的掩膜文件")
    ap.add_argument("--mask-root", default=None, help="批量模式下的掩膜根目录")
    ap.add_argument(
        "--spacing", nargs=3, type=float, default=(1.0, 1.0, 1.0),
        metavar=("DZ", "DY", "DX"), help="目标体素间距（mm）",
    )
    ap.add_argument("--hu-min", type=float, default=-1000.0)
    ap.add_argument("--hu-max", type=float, default=400.0)
    ap.add_argument("--overwrite", action="store_true", help="覆盖已有缓存")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个病例（0 = 全部）")
    ap.add_argument("--dry-run", action="store_true", help="只列出病例，不执行")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    src = Path(args.src)
    dst = Path(args.dst)
    if not src.exists():
        print(f"[错误] 输入不存在：{src}")
        return 2

    cases = discover_cases(src)
    if args.case_id:
        cases = [(args.case_id, src)]
    if args.limit:
        cases = cases[: args.limit]

    if not cases:
        print(f"[错误] 在 {src} 下没有发现可处理的病例")
        return 2

    print(f"发现 {len(cases)} 个病例，输出到 {dst}")
    if args.dry_run:
        for cid, path in cases:
            print(f"  - {cid:<28} {path}")
        return 0

    dst.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []
    t_start = time.perf_counter()

    for i, (cid, path) in enumerate(cases, 1):
        mask_path = None
        if args.mask:
            mask_path = Path(args.mask)
        elif args.mask_root:
            mask_path = _find_mask(Path(args.mask_root), cid)

        t0 = time.perf_counter()
        try:
            res = preprocess_case(
                src=path,
                dst_root=dst,
                case_id=cid,
                mask_src=mask_path,
                target_spacing=tuple(args.spacing),
                hu_min=args.hu_min,
                hu_max=args.hu_max,
                overwrite=args.overwrite,
            )
            row = dict(res.qc)
            row["ok"] = res.ok
            row["elapsed_s"] = round(time.perf_counter() - t0, 2)
            status = res.message
        except (PreprocessError, FileNotFoundError, ValueError, KeyError) as exc:
            row = {"case_id": cid, "ok": False, "error": str(exc),
                   "elapsed_s": round(time.perf_counter() - t0, 2)}
            status = f"失败: {exc}"
        except Exception as exc:  # noqa: BLE001
            row = {"case_id": cid, "ok": False, "error": repr(exc),
                   "elapsed_s": round(time.perf_counter() - t0, 2)}
            status = f"异常: {exc}"
            traceback.print_exc()
        rows.append(row)
        print(f"[{i}/{len(cases)}] {cid:<28} {status}  ({row.get('elapsed_s')}s)")

    # ------------------------------------------------------------ 质控报告
    import pandas as pd

    df = pd.DataFrame(rows)
    if "ok" in df.columns:
        cols = ["case_id", "ok"] + [c for c in df.columns if c not in ("case_id", "ok")]
        df = df[cols]
    report = dst / "qc_report.csv"
    df.to_csv(report, index=False, encoding="utf-8-sig")

    n_ok = int(df["ok"].sum()) if "ok" in df else 0
    n_fail = len(df) - n_ok
    print("-" * 70)
    print(f"完成：成功 {n_ok} / 失败 {n_fail}，总耗时 {time.perf_counter() - t_start:.1f}s")
    print(f"质控报告：{report}")
    if "n_warnings" in df:
        flagged = df[df["n_warnings"].fillna(0) > 0]
        if len(flagged):
            print(f"有几何/像素告警的病例 {len(flagged)} 例，详见 qc_report.csv 的 warnings 列")
    if n_fail:
        print("失败病例：")
        for _, r in df[df["ok"] == False].iterrows():  # noqa: E712
            print(f"  - {r['case_id']}: {r.get('error', '')}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
