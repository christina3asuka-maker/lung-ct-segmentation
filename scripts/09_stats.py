#!/usr/bin/env python
"""09_stats.py —— 模型间的配对显著性检验。

为什么必须做
------------
test 只有 30 例，Dice 的差异常在 0.001 量级，而单例标准差约 0.002。
不做配对检验就无法区分"真实提升"和"运行噪声"。
同一批病例上比较两个模型属于**配对设计**，用 Wilcoxon 符号秩检验
（不假设正态分布，适合 Dice/HD95 这类偏态指标）。

用法：
    python scripts/09_stats.py --a unet2d --b banet2d
    python scripts/09_stats.py --all      # 跑预设的全部对比
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

METRICS = ["dice", "hd95", "assd", "boundary_f1", "rvd"]

PAIRS = [
    ("unet2d", "unet25d"),
    ("unet2d", "banet2d"),
    ("unet25d", "banet2d"),
    ("banet2d", "banet25d"),
    ("unet25d", "banet25d"),
]


def load_metrics(exp_root: Path, run: str, split: str = "test",
                 postproc: bool = False) -> Optional[pd.DataFrame]:
    suffix = "_pp" if postproc else ""
    path = exp_root / run / f"eval_{split}{suffix}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, encoding="utf-8-sig")
    return df.set_index("case_id")


def compare(a: pd.DataFrame, b: pd.DataFrame, metric: str) -> Dict[str, float]:
    """配对比较：返回均值差、95% CI 与 Wilcoxon p 值。"""
    from scipy.stats import wilcoxon

    common = a.index.intersection(b.index)
    if len(common) < 5:
        return {"n": len(common), "delta": np.nan, "p": np.nan}
    x = a.loc[common, metric].astype(float).to_numpy()
    y = b.loc[common, metric].astype(float).to_numpy()
    diff = y - x
    diff = diff[np.isfinite(diff)]
    if diff.size < 5:
        return {"n": len(common), "delta": np.nan, "p": np.nan}

    try:
        stat = wilcoxon(diff, zero_method="wilcox")
        p = float(stat.pvalue)
    except ValueError:  # 全部相等
        p = 1.0
    se = diff.std(ddof=1) / np.sqrt(diff.size)
    return {
        "n": int(diff.size),
        "delta": float(diff.mean()),
        "ci_low": float(diff.mean() - 1.96 * se),
        "ci_high": float(diff.mean() + 1.96 * se),
        "p": p,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="模型配对显著性检验",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--experiments", default=str(ROOT / "experiments"))
    ap.add_argument("--a", default=None)
    ap.add_argument("--b", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--postproc", action="store_true", help="用带后处理的结果")
    args = ap.parse_args()

    exp_root = Path(args.experiments)
    pairs: List[Tuple[str, str]]
    if args.all:
        pairs = [(a, b) for a, b in PAIRS
                 if load_metrics(exp_root, a, postproc=args.postproc) is not None
                 and load_metrics(exp_root, b, postproc=args.postproc) is not None]
    elif args.a and args.b:
        pairs = [(args.a, args.b)]
    else:
        print("请指定 --a/--b 或 --all")
        return 2

    for run_a, run_b in pairs:
        da = load_metrics(exp_root, run_a, postproc=args.postproc)
        db = load_metrics(exp_root, run_b, postproc=args.postproc)
        if da is None or db is None:
            print(f"[跳过] {run_a} 或 {run_b} 缺少评估结果")
            continue
        print(f"\n=== {run_a}  vs  {run_b}   (Δ = 后者 − 前者) ===")
        print(f"{'指标':<14}{'Δ均值':>10}{'95%CI':>22}{'p值':>10}{'显著':>6}")
        for m in METRICS:
            if m not in da.columns or m not in db.columns:
                continue
            r = compare(da, db, m)
            ci = f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
            sig = "是" if r["p"] < 0.05 else "否"
            print(f"{m:<14}{r['delta']:>+10.4f}{ci:>22}{r['p']:>10.4f}{sig:>6}")
    print("\n注：Dice/边界F1 越大越好；HD95/ASSD 越小越好；Δ 为负表示后者更小。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
