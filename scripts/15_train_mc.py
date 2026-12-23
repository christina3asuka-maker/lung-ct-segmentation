#!/usr/bin/env python
"""15_train_mc.py —— 训练 3 类（背景 / 右肺 / 左肺）肺实质分割模型。

用法：
    python scripts/15_train_mc.py --name unet3c --channels 1 --epochs 15
    python scripts/15_train_mc.py --name unet3c_s1 --channels 1 --epochs 15 --seed 1

输出 experiments/<name>/: config.json, log.csv, best.pth, last.pth, summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.engine.trainer_mc import train_mc  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="训练 3 类肺实质分割模型",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--name", default="unet3c")
    ap.add_argument("--data-root", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--out-root", default=str(ROOT / "experiments"))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--channels", type=int, default=1, choices=[1, 3])
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--slices-per-case", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--val-cases", type=int, default=6)
    ap.add_argument("--early-stop", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    cfg = {
        "name": args.name, "model": "unet",
        "data_root": args.data_root,
        "out_dir": str(Path(args.out_root) / args.name),
        "size": args.size, "channels": args.channels, "base": args.base, "depth": args.depth,
        "batch_size": args.batch_size, "lr": args.lr, "weight_decay": args.weight_decay,
        "epochs": args.epochs, "warmup_epochs": args.warmup_epochs,
        "slices_per_case": args.slices_per_case, "num_workers": args.num_workers,
        "val_cases_per_epoch": args.val_cases, "early_stop_patience": args.early_stop,
        "seed": args.seed, "amp": not args.no_amp, "num_classes": 3,
    }
    if args.limit_train:
        cfg["limit_train"] = args.limit_train
        cfg["limit_val"] = max(args.val_cases, 2)
    out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.json", "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2)
    train_mc(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
