#!/usr/bin/env python
"""06_train.py —— 训练肺实质分割模型。

用法
----
    # 2D U-Net 基线
    python scripts/06_train.py --name unet2d --epochs 40

    # 2.5D（相邻三层）
    python scripts/06_train.py --name unet25d --channels 3 --epochs 40

    # 冒烟测试：2 个 epoch
    python scripts/06_train.py --name smoke --epochs 2 --limit-train 8 --val-cases 2

产物（experiments/<name>/）
    config.json / log.csv / best.pth / last.pth / summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import build_slice_index  # noqa: E402
from src.engine.trainer import train  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="训练肺实质分割模型",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--name", default="unet2d", help="实验名（决定输出目录）")
    ap.add_argument("--data-root", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--out-root", default=str(ROOT / "experiments"))
    ap.add_argument("--size", type=int, default=512, help="输入边长")
    ap.add_argument("--model", default="unet", choices=["unet", "banet"],
                    help="banet = 边界感知双头（创新点 A）")
    ap.add_argument("--lambda-bnd", type=float, default=0.5, help="BANet 边界项权重")
    ap.add_argument("--isc", action="store_true", help="启用层间一致性正则（创新点 B）")
    ap.add_argument("--lambda-isc", type=float, default=0.1, help="ISC 一致性项权重")
    ap.add_argument("--channels", type=int, default=1, choices=[1, 3], help="1=2D, 3=2.5D")
    ap.add_argument("--base", type=int, default=32, help="首层通道数")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--slices-per-case", type=int, default=8,
                    help="每例每 epoch 采样切片数（解耦层厚差异）")
    ap.add_argument("--num-workers", type=int, default=0, help="Windows 下建议 0")
    ap.add_argument("--val-cases", type=int, default=8, help="每 epoch 验证的病例数")
    ap.add_argument("--early-stop", type=int, default=15)
    ap.add_argument("--loss", default="dice_bce", choices=["dice_bce", "dice", "bce"])
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit-train", type=int, default=0, help="只用前 N 例训练（冒烟测试）")
    ap.add_argument("--no-amp", action="store_true")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    data_root = Path(args.data_root)

    # 首次运行会扫描 195 例掩膜生成切片索引（约 1–2 分钟），之后走缓存
    build_slice_index(data_root)

    cfg = {
        "name": args.name,
        "model": args.model,
        "lambda_bnd": args.lambda_bnd,
        "isc": bool(args.isc),
        "lambda_isc": args.lambda_isc,
        "data_root": str(data_root),
        "out_dir": str(Path(args.out_root) / args.name),
        "size": args.size,
        "channels": args.channels,
        "base": args.base,
        "depth": args.depth,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "epochs": args.epochs,
        "warmup_epochs": args.warmup_epochs,
        "slices_per_case": args.slices_per_case,
        "num_workers": args.num_workers,
        "val_cases_per_epoch": args.val_cases,
        "early_stop_patience": args.early_stop,
        "loss": "isc" if args.isc else ("banet" if args.model == "banet" else args.loss),
        "dropout": args.dropout,
        "seed": args.seed,
        "amp": not args.no_amp,
        "threshold": 0.5,
    }

    if args.limit_train:
        cfg["limit_train"] = args.limit_train
        cfg["limit_val"] = max(args.val_cases, 2)
        print(f"[冒烟模式] 只用前 {args.limit_train} 例训练、{cfg['limit_val']} 例验证")

    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.json", "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2)

    train(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
