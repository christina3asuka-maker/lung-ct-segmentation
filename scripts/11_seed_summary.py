#!/usr/bin/env python
"""11_seed_summary.py —— 汇总同配置下多个随机种子的结果，输出 mean±std。

为什么需要
----------
test 只有 30 例，单次运行的 Dice 标准差约 0.002，而配置之间的差异常在 0.001 量级。
只报一次运行的数字无法区分"方法差异"和"训练随机性"，所以主表必须给 seed 均值±标准差。

用法：
    python scripts/11_seed_summary.py
    python scripts/11_seed_summary.py --split val
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# 配置名 -> 各 seed 对应的实验目录（seed=42 是第一轮，命名无后缀）
DEFAULT_CONFIGS: Dict[str, List[str]] = {
    "U-Net 2D": ["unet2d", "unet2d_s1", "unet2d_s2"],
    "U-Net 2.5D": ["unet25d", "unet25d_s1", "unet25d_s2"],
    "BANet 2D": ["banet2d", "banet2d_s1", "banet2d_s2"],
}
METRICS = ["dice", "hd95", "assd", "boundary_f1", "rvd"]


def main() -> int:
    ap = argparse.ArgumentParser(description="多种子结果汇总",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--experiments", default=str(ROOT / "experiments"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None, help="输出 CSV（默认 experiments/seed_summary_<split>.csv）")
    args = ap.parse_args()

    root = Path(args.experiments)
    out = Path(args.out) if args.out else root / f"seed_summary_{args.split}.csv"

    rows = []
    print(f"{'配置':<12}{'n':>3}" + "".join(f"{m:>20}" for m in METRICS))
    print("-" * 113)
    for name, runs in DEFAULT_CONFIGS.items():
        frames = []
        for r in runs:
            p = root / r / f"eval_{args.split}.csv"
            if p.exists():
                frames.append((r, pd.read_csv(p, encoding="utf-8-sig")))
        if not frames:
            continue
        line = f"{name:<12}{len(frames):>3}"
        record = {"config": name, "n_seeds": len(frames)}
        for m in METRICS:
            vals = [float(df[m].mean()) for _, df in frames]
            mean, std = float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            line += f"{mean:>11.4f}±{std:.4f}"[:20].rjust(20)
            record[f"{m}_mean"], record[f"{m}_std"] = mean, std
        print(line)
        rows.append(record)
        for r, df in frames:
            print(f"    {r:<18} dice={df['dice'].mean():.4f}  "
                  f"hd95={df['hd95'].mean():.2f}  assd={df['assd'].mean():.3f}")

    if rows:
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
        print(f"\n已保存 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
