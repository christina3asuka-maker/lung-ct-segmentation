#!/usr/bin/env python
"""10_classical.py —— 传统阈值法基线（E0）在指定划分上的评估。

输出格式与 07_eval.py 完全一致，因此 08_compare.py 能直接把它并进对比表。

用法：
    python scripts/10_classical.py --split test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.engine.classical import classical_lung_mask  # noqa: E402
from src.engine.metrics import aggregate, case_metrics  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="传统阈值法基线评估",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data-root", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--out-dir", default=str(ROOT / "experiments" / "classical"))
    ap.add_argument("--limit", type=int, default=0)
    return ap


def main() -> int:
    args = build_parser().parse_args()
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(data_root / "splits.json", encoding="utf-8") as fh:
        splits = json.load(fh)
    cases: List[str] = list(splits[args.split])
    if args.limit:
        cases = cases[: args.limit]
    print(f"阈值法基线 | {args.split} 划分 {len(cases)} 例")

    rows: List[Dict] = []
    t0 = time.perf_counter()
    for i, case in enumerate(cases, 1):
        img = np.load(data_root / "imagesTr" / f"{case}.npy", mmap_mode="r")
        gt = np.load(data_root / "masksTr" / f"{case}.npy", mmap_mode="r")
        pred = classical_lung_mask(np.asarray(img))
        m = case_metrics(pred, np.asarray(gt), spacing=(1.0, 1.0, 1.0))
        m["case_id"] = case
        rows.append(m)
        if i % 5 == 0 or i == len(cases):
            print(f"  [{i}/{len(cases)}] {case}  Dice {m['dice']:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"eval_{args.split}.csv", index=False, encoding="utf-8-sig")

    # 与 07_eval 保持一致的分层结构
    qc_path = data_root / "qc_report.csv"
    thickness = {}
    if qc_path.exists():
        qc = pd.read_csv(qc_path, encoding="utf-8-sig")
        for _, r in qc.iterrows():
            try:
                thickness[r["case_id"]] = float(str(r["spacing_original"]).split("x")[0])
            except (ValueError, IndexError):
                continue
    df["slice_thickness"] = df["case_id"].map(thickness)
    df["group"] = np.where(df["slice_thickness"] >= 2.0, "thick(>=2mm)", "thin(<2mm)")

    summary = {
        "split": args.split,
        "n_cases": len(df),
        "overall": aggregate(rows),
        "by_thickness": {},
    }
    for g, sub in df.groupby("group"):
        summary["by_thickness"][g] = {
            "n_cases": int(len(sub)),
            **aggregate(sub.drop(columns=["case_id", "group"]).to_dict("records")),
        }
    with open(out_dir / f"eval_{args.split}.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=float)

    print("-" * 60)
    for k in ("dice", "iou", "hd95", "assd", "boundary_f1", "rvd"):
        s = summary["overall"][k]
        print(f"{k:<14}{s['mean']:>10.4f} ± {s['std']:.4f}")
    print(f"耗时 {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
