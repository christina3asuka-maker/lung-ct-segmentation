#!/usr/bin/env python
"""16_eval_mc.py —— 在 test 上评估 3 类（背景/右肺/左肺）分割模型。

输出 experiments/<name>/eval_test_mc.csv 与 eval_test_mc.json（总体 mean±std）。

用法：
    python scripts/16_eval_mc.py --ckpt experiments/unet3c/best.pth --split test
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

from src.engine.trainer_mc import evaluate_mc  # noqa: E402
from src.models import build_model  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="评估 3 类分割模型",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--postprocess", action="store_true")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.parent
    data_root = Path(args.data_root)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.get("model", "unet"), in_channels=cfg["channels"], out_channels=3,
                        base=cfg.get("base", 32), depth=cfg.get("depth", 4)).to(device)
    model.load_state_dict(ckpt["model"])

    with open(data_root / "splits.json", encoding="utf-8") as fh:
        splits = json.load(fh)
    cases: List[str] = list(splits[args.split])
    print(f"评估 {args.split}：{len(cases)} 例 | 权重 epoch={ckpt.get('epoch')}")

    from src.engine.postprocess import postprocess_mc

    rows = evaluate_mc(model, cases, data_root, cfg["size"], cfg["channels"], device,
                       args.batch_size, full_metrics=True,
                       postproc=(lambda m: postprocess_mc(m)) if args.postprocess else None)
    df = pd.DataFrame(rows)
    suffix = "_pp" if args.postprocess else ""
    df.to_csv(out_dir / f"eval_{args.split}_mc{suffix}.csv", index=False, encoding="utf-8-sig")

    keys = [k for k in df.columns if k != "case_id"]
    summary: Dict = {"split": args.split, "n_cases": len(df), "overall": {}}
    for k in keys:
        v = df[k].astype(float).to_numpy()
        finite = np.isfinite(v)
        if finite.any():
            summary["overall"][k] = {"mean": float(v[finite].mean()),
                                     "std": float(v[finite].std(ddof=1)) if finite.sum() > 1 else 0.0,
                                     "n": int(finite.sum()),
                                     "n_nan": int((~finite).sum())}
    with open(out_dir / f"eval_{args.split}_mc{suffix}.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("-" * 70)
    for k in ("dice_mean_fg", "dice_right", "dice_left", "dice_binary", "pixel_acc",
              "hd95_right", "hd95_left", "assd_right", "assd_left"):
        if k in summary["overall"]:
            s = summary["overall"][k]
            print(f"{k:<18}{s['mean']:>10.4f} ± {s['std']:.4f}")
    print(f"已保存 {out_dir / f'eval_{args.split}_mc{suffix}.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
