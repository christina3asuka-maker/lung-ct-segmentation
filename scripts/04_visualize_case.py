#!/usr/bin/env python
"""04_visualize_case.py —— 生成预处理结果的质控图（单例详图 / 多例总览）。

用法：
    python scripts/04_visualize_case.py --case LIDC-IDRI-0001
    python scripts/04_visualize_case.py --all --out docs/figures/overview_20.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.vis import contact_sheet, qc_figure  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="预处理结果可视化", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "processed"), help="预处理输出目录")
    ap.add_argument("--case", default=None, help="单个病例 ID（生成详图）")
    ap.add_argument("--all", action="store_true", help="所有病例拼成总览图")
    ap.add_argument("--sample", type=int, default=0, help="从有掩膜的病例中随机抽 N 例拼图")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="--all 时只取前 N 例")
    ap.add_argument("--out", default=None, help="输出图片路径")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    data = Path(args.data)
    img_dir, msk_dir = data / "imagesTr", data / "masksTr"

    if not img_dir.exists():
        print(f"[错误] 找不到 {img_dir}，请先运行 01_preprocess.py")
        return 2

    cases = sorted(p.stem for p in img_dir.glob("*.npy"))
    if args.case:
        cases = [c for c in cases if c == args.case]
        if not cases:
            print(f"[错误] 没有病例 {args.case}")
            return 2
    if not cases:
        print("没有可用的病例。")
        return 2
    if args.limit:
        cases = cases[: args.limit]

    with_mask = [c for c in cases if (msk_dir / f"{c}.npy").exists()]
    print(f"找到 {len(cases)} 例，其中 {len(with_mask)} 例带掩膜")

    if args.case or len(cases) == 1:
        cid = cases[0]
        img = np.load(img_dir / f"{cid}.npy").astype(np.float32)
        msk_path = msk_dir / f"{cid}.npy"
        mask = np.load(msk_path) if msk_path.exists() else np.zeros_like(img, dtype=np.uint8)
        out = Path(args.out) if args.out else ROOT / "docs" / "figures" / f"qc_{cid}.png"
        print("已保存:", qc_figure(img, mask, cid, out))
        return 0

    pairs = []
    if args.sample:
        import numpy as _np

        rng = _np.random.default_rng(args.seed)
        pick = rng.choice(len(with_mask), size=min(args.sample, len(with_mask)), replace=False)
        with_mask = sorted(with_mask[i] for i in pick)
    for cid in with_mask:
        pairs.append((cid, np.load(img_dir / f"{cid}.npy").astype(np.float32),
                      np.load(msk_dir / f"{cid}.npy")))
    if not pairs:
        print("没有带掩膜的病例，无法拼图。")
        return 2
    out = Path(args.out) if args.out else ROOT / "docs" / "figures" / "overview.png"
    print("已保存:", contact_sheet(pairs, out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
