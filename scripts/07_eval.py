#!/usr/bin/env python
"""07_eval.py —— 用训练好的权重在指定划分上做完整评估。

输出
----
experiments/<run>/eval_<split>.csv     逐病例指标
experiments/<run>/eval_<split>.json    汇总（总体 + 按层厚分层）

分层统计很重要：本项目 63% 的病例层厚 ≥2.5 mm，
把"厚层重采样出来的插值层"和"薄层原始层"混在一起报一个平均 Dice，
会掩盖真实差异。

用法
----
    python scripts/07_eval.py --ckpt experiments/unet2d/best.pth --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.engine.metrics import aggregate  # noqa: E402
from src.engine.postprocess import postprocess  # noqa: E402
from src.engine.trainer import evaluate  # noqa: E402
from src.models import build_model  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="评估分割模型",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="best.pth 路径")
    ap.add_argument("--data-root", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--out-dir", default=None, help="默认写到 ckpt 所在目录")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--postprocess", action="store_true",
                    help="启用 3D 解剖先验后处理（连通域 + 填洞）")
    ap.add_argument("--tta", default="none", choices=["none", "flip", "d4"],
                    help="测试时增强：flip=原图+水平翻转")
    ap.add_argument("--suffix", default="", help="输出文件名后缀（用于区分不同推理配置）")
    ap.add_argument("--masks", default=None,
                    help="金标准掩膜目录（默认 data/processed/masksTr；精修后指向 masks_refinedTr）")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.parent
    data_root = Path(args.data_root)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.get("model", "unet"),
                        in_channels=cfg["channels"], out_channels=1,
                        base=cfg.get("base", 32), depth=cfg.get("depth", 4)).to(device)
    model.load_state_dict(ckpt["model"])

    with open(data_root / "splits.json", encoding="utf-8") as fh:
        splits = json.load(fh)
    cases: List[str] = list(splits[args.split])
    print(f"评估 {args.split} 划分：{len(cases)} 例 | 权重 epoch={ckpt.get('epoch')}")

    metrics = evaluate(
        model, cases, data_root, cfg["size"], cfg["channels"], device,
        batch_size=args.batch_size, threshold=args.threshold, full_metrics=True,
        postproc=(lambda m: postprocess(m, threshold=0.5)) if args.postprocess else None,
        tta=None if args.tta == "none" else args.tta,
        mask_dir=args.masks,
    )
    df = pd.DataFrame(metrics)
    suffix = ("_pp" if args.postprocess else "") + \
             (f"_tta{args.tta}" if args.tta != "none" else "") + \
             ("_refined" if args.masks else "") + args.suffix
    df.to_csv(out_dir / f"eval_{args.split}{suffix}.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------ 按层厚分层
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

    summary: Dict = {
        "split": args.split,
        "n_cases": len(df),
        "overall": aggregate(metrics),
        "by_thickness": {},
    }
    for g, sub in df.groupby("group"):
        summary["by_thickness"][g] = {
            "n_cases": int(len(sub)),
            **aggregate(sub.drop(columns=["case_id", "group"]).to_dict("records")),
        }

    with open(out_dir / f"eval_{args.split}{suffix}.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=float)

    # ---------------------------------------------------------------- 打印
    print("-" * 66)
    print(f"{'指标':<16}{'mean':>10}{'std':>10}{'n':>6}")
    for k in ("dice", "iou", "hd95", "assd", "boundary_f1", "rvd"):
        if k in summary["overall"]:
            s = summary["overall"][k]
            print(f"{k:<16}{s['mean']:>10.4f}{s['std']:>10.4f}{s['n']:>6}")
    print("-" * 66)
    for g, s in summary["by_thickness"].items():
        if "dice" in s:
            print(f"{g:<14} n={s['n_cases']:<4} Dice {s['dice']['mean']:.4f} "
                  f"HD95 {s.get('hd95', {}).get('mean', float('nan')):.2f}")
    print(f"已保存 {out_dir / f'eval_{args.split}{suffix}.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
