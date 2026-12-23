#!/usr/bin/env python
"""02_download_lidc.py —— 从 NCI Imaging Data Commons (IDC) 下载 LIDC-IDRI。

为什么走 IDC 而不是 TCIA 官网
------------------------------
LIDC-IDRI 的官方来源是 TCIA（https://www.cancerimagingarchive.net/collection/lidc-idri/），
常用下载方式是 NBIA Data Retriever + `.tcia` 清单。但：
  1. TCIA 站点在国内经常 TLS 握手超时，NBIA 客户端同样连不上；
  2. TCIA 全量 1018 例约 124 GB，Data Retriever 不支持按病例子集精细挑选。
IDC 是 NCI 的官方镜像，同一份 DICOM 存放在公开对象存储上（AWS S3 / Google Cloud），
可以按 SeriesInstanceUID 精确挑病例、断点续传、多线程直链下载。
本项目实测（2026-11）本机走 GCS 约 21 MB/s。

许可与引用
----------
LIDC-IDRI 采用 CC BY 3.0，使用时必须引用：
Armato III S G, et al. The Lung Image Database Consortium (LIDC) and Image Database
Resource Initiative (IDRI): a completed reference database of lung nodules on CT scans.
Medical Physics, 2011, 38(2): 915-931. DOI: 10.7937/K9/TCIA.2015.LO9QL9SX

用法
----
    # 先看看会选哪些病例、大概多大
    python scripts/02_download_lidc.py --n 5 --list-only

    # 下载 200 例（约 24 GB），可重复执行，已下载的自动跳过
    python scripts/02_download_lidc.py --n 200 --out data/raw/lidc

    # 指定病例
    python scripts/02_download_lidc.py --patients LIDC-IDRI-0001 LIDC-IDRI-0004
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# idc_index 内部用默认编码读取 sql 文件，中文 Windows 的 GBK 会直接报
# UnicodeDecodeError。UTF-8 模式必须在解释器启动时生效，所以这里 re-exec 自己。
if os.name == "nt" and not sys.flags.utf8_mode and os.environ.get("PYTHONUTF8") != "1":
    os.environ["PYTHONUTF8"] = "1"
    os.execv(sys.executable, [sys.executable, *sys.argv])

import pandas as pd  # noqa: E402

COLLECTION = "lidc_idri"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="从 IDC 下载 LIDC-IDRI（按病例子集、可断点续传）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--n", type=int, default=200, help="下载的病例数（按 PatientID 排序取前 N）")
    ap.add_argument("--seed", type=int, default=0, help="随机抽样的种子（--random 时生效）")
    ap.add_argument("--random", action="store_true", help="随机抽样而不是按 ID 顺序取前 N")
    ap.add_argument("--patients", nargs="*", default=None, help="显式指定 PatientID 列表")
    ap.add_argument("--out", default=str(ROOT / "data" / "raw" / "lidc"), help="输出目录")
    ap.add_argument("--bucket", default="gcs", choices=["gcs", "aws"],
                    help="对象存储位置；国内网络通常 gcs 可用、aws 不通")
    ap.add_argument("--list-only", action="store_true", help="只列出选择结果，不下载")
    ap.add_argument("--manifest", default=None, help="清单 CSV 路径（默认 <out>/../lidc_manifest.csv）")
    return ap


def select_series(client, args) -> pd.DataFrame:
    """挑出 CT 序列（LIDC 每例 1 个 CT；另有 DX/CR/SEG/SR 不需要）。"""
    idx = client.index
    ct = idx[(idx["collection_id"] == COLLECTION) & (idx["Modality"] == "CT")].copy()
    if ct.empty:
        raise SystemExit("IDC 索引里没有找到 lidc_idri 的 CT 序列，可能是索引版本变化")

    if args.patients:
        missing = sorted(set(args.patients) - set(ct["PatientID"]))
        if missing:
            print(f"[警告] 以下病例不在 IDC 索引中，已忽略: {missing}")
        ct = ct[ct["PatientID"].isin(args.patients)]
    elif args.random:
        import numpy as np

        rng = np.random.default_rng(args.seed)
        patients = np.array(sorted(ct["PatientID"].unique()))
        pick = rng.choice(patients, size=min(args.n, len(patients)), replace=False)
        ct = ct[ct["PatientID"].isin(set(pick.tolist()))]
    else:
        ct = ct.sort_values("PatientID").head(args.n)

    return ct[["PatientID", "StudyInstanceUID", "SeriesInstanceUID"]].reset_index(drop=True)


def estimate_size(client, series_uids: List[str], sample: int = 20) -> float:
    """抽样估计总大小（MB）；逐例查询太慢，20 例足够。"""
    step = max(1, len(series_uids) // sample)
    picks = series_uids[::step][:sample]
    sizes = [float(client.get_series_size(u)) for u in picks]
    return sum(sizes) / len(sizes) * len(series_uids)


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out)
    manifest = Path(args.manifest) if args.manifest else out_dir.parent / "lidc_manifest.csv"

    from idc_index import IDCClient

    print("加载 IDC 索引（首次会从云端拉取，之后走本地缓存）...")
    client = IDCClient()
    sel = select_series(client, args)
    if sel.empty:
        print("没有选中任何病例。")
        return 2

    total_mb = estimate_size(client, list(sel["SeriesInstanceUID"]))
    print(f"选中 {len(sel)} 例 CT，估计 {total_mb / 1024:.1f} GB")

    if args.list_only:
        print(sel.head(20).to_string(index=False))
        if len(sel) > 20:
            print(f"... 其余 {len(sel) - 20} 例省略")
        return 0

    # ------------------------------------------------------------ 断点续传
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.name for p in out_dir.rglob("*") if p.is_dir()}
    todo = [u for u in sel["SeriesInstanceUID"]
            if not any(u in name for name in existing)]
    print(f"已存在 {len(sel) - len(todo)} 例，本次需下载 {len(todo)} 例")

    manifest.parent.mkdir(parents=True, exist_ok=True)
    sel.to_csv(manifest, index=False, encoding="utf-8-sig")
    print(f"清单已写入 {manifest}")

    if not todo:
        print("全部已下载，无需操作。")
        return 0

    # dirTemplate 去掉 collection 前缀，直接得到 <output>/<PatientID>/... 结构，
    # 正好匹配 src/data/preprocess.py 的 discover_cases（一级子目录 = 一个病例）
    client.download_from_selection(
        downloadDir=str(out_dir),
        seriesInstanceUID=todo,
        source_bucket_location=args.bucket,
        dirTemplate="%PatientID/%StudyInstanceUID/%Modality_%SeriesInstanceUID",
        show_progress_bar=True,
    )
    print(f"完成。下一步：\n  python scripts/01_preprocess.py --src {out_dir} --dst data/processed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
