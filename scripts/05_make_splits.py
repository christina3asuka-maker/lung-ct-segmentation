#!/usr/bin/env python
"""05_make_splits.py —— 按**病例**划分训练/验证/测试集（严禁按切片随机划分）。

为什么必须按病例划分
--------------------
同一病例的相邻层高度相关（层厚 1.25 mm 时相邻层 Dice 常在 0.95 以上）。
若按切片随机划分，验证集会混入训练病例的"近邻层"，Dice 会被系统性高估
3–5 个百分点。这是医学图像分割里最常见、也最难被发现的评估错误之一。

用法
----
    # 7:1.5:1.5 的固定划分
    python scripts/05_make_splits.py --seed 42

    # 3 折交叉验证（每折再从中留出 test）
    python scripts/05_make_splits.py --mode kfold --folds 3

输出
----
data/processed/splits.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="按病例划分数据集", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument("--data", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--mode", default="holdout", choices=["holdout", "kfold"])
    ap.add_argument("--folds", type=int, default=3, help="kfold 模式下的折数")
    ap.add_argument("--ratios", nargs=3, type=float, default=(0.7, 0.15, 0.15),
                    metavar=("TRAIN", "VAL", "TEST"), help="holdout 模式的划分比例")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--require-mask", action="store_true", default=True,
                    help="只保留图像与掩膜都存在的病例")
    ap.add_argument("--keep-all", action="store_true",
                    help="保留几何异常病例（默认按 qc_report.csv 自动排除层间距不均匀的病例）")
    ap.add_argument("--out", default=None)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    data = Path(args.data)
    img_dir, msk_dir = data / "imagesTr", data / "masksTr"
    if not img_dir.exists():
        print(f"[错误] 找不到 {img_dir}")
        return 2

    cases = sorted(p.stem for p in img_dir.glob("*.npy"))
    if args.require_mask:
        cases = [c for c in cases if (msk_dir / f"{c}.npy").exists()]

    # 按预处理质控结果剔除几何异常的病例（例如层间距不均匀、有重复层）
    excluded: List[str] = []
    qc_path = data / "qc_report.csv"
    if qc_path.exists() and not args.keep_all:
        import pandas as pd

        q = pd.read_csv(qc_path, encoding="utf-8-sig")
        if "warnings" in q.columns:
            bad = q[q["warnings"].fillna("").str.contains("层间距不均匀")]
            excluded = sorted(bad["case_id"].astype(str).tolist())
            cases = [c for c in cases if c not in set(excluded)]
        if excluded:
            print(f"按质控剔除 {len(excluded)} 例几何异常：{', '.join(excluded)}")

    if len(cases) < 3:
        print(f"[错误] 可用病例太少（{len(cases)}），无法划分")
        return 2

    rng = np.random.default_rng(args.seed)
    cases_arr = np.array(cases)
    rng.shuffle(cases_arr)
    cases_arr = cases_arr.tolist()

    out = Path(args.out) if args.out else data / "splits.json"
    payload: Dict = {
        "mode": args.mode,
        "seed": args.seed,
        "n_cases": len(cases_arr),
        "excluded_by_qc": excluded,
    }

    if args.mode == "holdout":
        tr, va, te = args.ratios
        if abs((tr + va + te) - 1.0) > 1e-6:
            print("[错误] 三个比例之和必须为 1")
            return 2
        n = len(cases_arr)
        n_train = int(round(n * tr))
        n_val = int(round(n * va))
        n_train = min(n_train, n - 2)
        n_val = min(n_val, n - n_train - 1)
        payload.update({
            "ratios": list(args.ratios),
            "train": cases_arr[:n_train],
            "val": cases_arr[n_train: n_train + n_val],
            "test": cases_arr[n_train + n_val:],
        })
        print(f"train {len(payload['train'])} / val {len(payload['val'])} / test {len(payload['test'])}")
    else:
        if args.folds < 2:
            print("[错误] folds 至少为 2")
            return 2
        # 每折先切出 10% 作为固定 test，其余做 k 折
        n = len(cases_arr)
        n_test = max(1, int(round(n * 0.1)))
        test = cases_arr[:n_test]
        rest = cases_arr[n_test:]
        folds: List[Dict[str, List[str]]] = []
        idx = np.arange(len(rest))
        np.random.default_rng(args.seed).shuffle(idx)
        chunks = np.array_split(idx, args.folds)
        for k, val_idx in enumerate(chunks):
            val = [rest[i] for i in val_idx]
            train = [rest[i] for i in idx if i not in set(val_idx.tolist())]
            folds.append({"fold": k, "train": train, "val": val})
        payload.update({"folds": folds, "test": test})
        print(f"kfold={args.folds}，test {len(test)} 例；"
              f"每折 val ≈ {len(folds[0]['val'])} 例")

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
