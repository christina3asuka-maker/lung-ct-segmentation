#!/usr/bin/env python
"""08_compare.py —— 汇总 experiments/ 下所有评估结果，生成对比表。

用法：
    python scripts/08_compare.py
    python scripts/08_compare.py --split test

输出：
    控制台 Markdown 表格（可直接贴进报告）
    experiments/comparison_<split>.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

METRICS = ["dice", "iou", "hd95", "assd", "boundary_f1", "rvd"]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="汇总实验对比",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--experiments", default=str(ROOT / "experiments"))
    ap.add_argument("--split", default="test")
    return ap


def collect(exp_root: Path, split: str) -> List[Dict]:
    rows: List[Dict] = []
    for d in sorted(p for p in exp_root.iterdir() if p.is_dir()):
        for suffix, tag in (("", "baseline"), ("_pp", "+postproc")):
            js = d / f"eval_{split}{suffix}.json"
            if not js.exists():
                continue
            with open(js, encoding="utf-8") as fh:
                data = json.load(fh)
            cfg_path = d / "config.json"
            cfg = {}
            if cfg_path.exists():
                with open(cfg_path, encoding="utf-8") as fh:
                    cfg = json.load(fh)
            row = {
                "run": d.name + ("" if not suffix else " (pp)"),
                "variant": tag,
                "model": cfg.get("model", "unet"),
                "channels": cfg.get("channels", 1),
                "isc": bool(cfg.get("isc", False)),
                "n_cases": data.get("n_cases", 0),
            }
            for m in METRICS:
                stats = data.get("overall", {}).get(m, {})
                row[m] = stats.get("mean")
                row[m + "_std"] = stats.get("std")
            rows.append(row)
    return rows


def main() -> int:
    args = build_parser().parse_args()
    rows = collect(Path(args.experiments), args.split)
    if not rows:
        print("没有找到任何 eval_*.json，先跑 07_eval.py")
        return 2

    # ---------------------------------------------------------- 控制台表格
    header = f"{'实验':<16}{'输入':<8}" + "".join(f"{m:>12}" for m in METRICS)
    print(f"\n分割结果对比（{args.split}，单位：Dice/IoU/边界F1 无量纲，HD95/ASSD 为 mm，RVD 为 %）")
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for r in rows:
        ch = "2.5D" if r["channels"] == 3 else "2D"
        name = r["run"][:15]
        cells = ""
        for m in METRICS:
            v = r.get(m)
            cells += f"{v:>12.4f}" if isinstance(v, (int, float)) else f"{'-':>12}"
        print(f"{name:<16}{ch:<8}{cells}")
    print("-" * len(header))

    # ------------------------------------------------------------- CSV
    import csv as _csv

    out = Path(args.experiments) / f"comparison_{args.split}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = _csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n已保存 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
