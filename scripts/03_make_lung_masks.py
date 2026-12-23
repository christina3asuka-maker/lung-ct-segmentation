#!/usr/bin/env python
"""03_make_lung_masks.py —— 用 lungmask 给 LIDC-DICOM 批量生成肺实质掩膜（预标注）。

定位
----
LIDC-IDRI 只有结节标注，没有肺实质掩膜。本脚本用 Hofmanninger 等（2020）公开的
R231 U-Net 权重生成"弱标签"，随后人工精修其中 40 例作为金标准子集。
这样既省掉 200 例的纯手工标注，又能在报告里给出**实测的标签噪声水平**
（自动掩膜 vs 人工精修后的 Dice），是创新点 C 的数据基础。

输出
----
data/raw/lidc_masks/{PatientID}.nii.gz    uint8, 0=背景 1=右肺 2=左肺（原生几何）
data/raw/lidc_masks/qc_masks.csv          体积/不对称度/告警

用法
----
    python scripts/03_make_lung_masks.py --src data/raw/lidc --limit 3
    python scripts/03_make_lung_masks.py --src data/raw/lidc --device cuda
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dicom_io import read_dicom_series  # noqa: E402
from src.data.preprocess import discover_cases  # noqa: E402
from src.data.resample import array_to_sitk  # noqa: E402
from src.engine.qc import mask_quality  # noqa: E402

WEIGHT_URLS = {
    "R231": "https://github.com/JoHof/lungmask/releases/download/v0.0/unet_r231-d5d2fc3d.pth",
    "LTRCLOBES": "https://github.com/JoHof/lungmask/releases/download/v0.0/unet_ltrclobes-3a07043d.pth",
}
WEIGHT_FILES = {
    "R231": "unet_r231-d5d2fc3d.pth",
    "LTRCLOBES": "unet_ltrclobes-3a07043d.pth",
}


def download_progress(url: str, dst: Path) -> None:
    """带进度与断点续传的下载（写 .part 再改名，避免半截文件）。"""
    tmp = dst.with_suffix(dst.suffix + ".part")
    start = tmp.stat().st_size if tmp.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    if start:
        req.add_header("Range", f"bytes={start}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length", 0)) + start
        mode = "ab" if start else "wb"
        with open(tmp, mode) as fh:
            done = start
            last = time.time()
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if time.time() - last > 1.0:
                    pct = done / total * 100 if total else 0
                    print(f"\r  下载中 {done/1e6:.1f}/{total/1e6:.1f} MB ({pct:.0f}%)", end="")
                    last = time.time()
    print()
    tmp.replace(dst)


def ensure_weights(model: str, cache_dir: Path) -> Path:
    """确保模型权重在本地；不存在则下载（约 124 MB）。"""
    if model not in WEIGHT_URLS:
        raise ValueError(f"未知模型 {model}，可选 {list(WEIGHT_URLS)}")
    path = cache_dir / WEIGHT_FILES[model]
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"下载 {model} 权重（约 124 MB，只需一次）...")
    download_progress(WEIGHT_URLS[model], path)
    return path


def mask_quality(mask: np.ndarray, spacing: Tuple[float, float, float]) -> Dict[str, float]:
    """兼容旧调用：实现已移到 src/engine/qc.py，供训练/推理阶段复用。"""
    from src.engine.qc import mask_quality as _mq

    return _mq(mask, spacing)


def save_mask_nifti(mask: np.ndarray, path: Path, spacing_zyx) -> None:
    import nibabel as nib

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = mask.transpose(2, 1, 0)  # (z,y,x) -> (x,y,z)
    affine = np.diag([float(spacing_zyx[2]), float(spacing_zyx[1]),
                      float(spacing_zyx[0]), 1.0])
    nib.save(nib.Nifti1Image(arr.astype(np.uint8), affine), str(path))


def load_mask_nifti(path: Path):
    """读回已保存的掩膜（跳过时用于重算质控，保证报告覆盖全部病例）。"""
    import nibabel as nib

    img = nib.load(str(path))
    arr = np.asarray(img.dataobj, dtype=np.uint8)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    return arr.transpose(2, 1, 0), (zooms[2], zooms[1], zooms[0])


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="lungmask 批量预标注肺实质",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--src", default=str(ROOT / "data" / "raw" / "lidc"), help="DICOM 病例根目录")
    ap.add_argument("--dst", default=str(ROOT / "data" / "raw" / "lidc_masks"), help="掩膜输出目录")
    ap.add_argument("--weights", default=str(ROOT / "data" / "weights"), help="权重缓存目录")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--batch-size", type=int, default=8, help="显存紧张时调小")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 例（0=全部）")
    ap.add_argument("--overwrite", action="store_true")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    import torch
    from lungmask import LMInferer

    use_cuda = args.device == "cuda" and torch.cuda.is_available()
    if args.device == "cuda" and not use_cuda:
        print("[警告] 未检测到可用 CUDA，回退到 CPU")

    weights = ensure_weights("R231", Path(args.weights))
    inferer = LMInferer(
        modelname="R231",
        modelpath=str(weights),
        force_cpu=not use_cuda,
        batch_size=args.batch_size,
        volume_postprocessing=True,
    )

    cases = discover_cases(args.src)
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        print(f"[错误] {args.src} 下没有找到病例")
        return 2

    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []
    t_all = time.perf_counter()

    for i, (cid, path) in enumerate(cases, 1):
        out = dst / f"{cid}.nii.gz"
        if out.exists() and not args.overwrite:
            # 断点续跑时也要把这一例写进质控表，否则报告会缺病例
            try:
                mask, spacing = load_mask_nifti(out)
                qc = mask_quality(mask, spacing)
                rows.append({"case_id": cid, "ok": True, **qc,
                             "n_slices": int(mask.shape[0]),
                             "spacing": "x".join(f"{s:.2f}" for s in spacing),
                             "elapsed_s": 0.0, "note": "已存在，重算质控"})
                print(f"[{i}/{len(cases)}] {cid:<18} 已存在，重算质控")
            except Exception as exc:  # noqa: BLE001
                rows.append({"case_id": cid, "ok": True, "elapsed_s": 0.0,
                             "note": f"已存在但无法读取: {exc}"})
                print(f"[{i}/{len(cases)}] {cid:<18} 已存在，无法读取质控")
            continue

        t0 = time.perf_counter()
        try:
            volume, spacing, _ = read_dicom_series(path)
            image = array_to_sitk(volume, spacing)  # 内存中构造，避开 ITK 读中文路径
            mask = inferer.apply(image)
            mask = np.asarray(mask, dtype=np.uint8)
            if mask.shape != volume.shape:
                raise RuntimeError(f"掩膜形状 {mask.shape} 与图像 {volume.shape} 不一致")

            save_mask_nifti(mask, out, spacing)
            qc = mask_quality(mask, spacing)
            row = {"case_id": cid, "ok": True, **qc,
                   "n_slices": int(volume.shape[0]),
                   "spacing": "x".join(f"{s:.2f}" for s in spacing),
                   "elapsed_s": round(time.perf_counter() - t0, 1)}
            print(f"[{i}/{len(cases)}] {cid:<18} 肺体积 {qc['vol_total_ml']:7.0f} mL  "
                  f"不对称 {qc['asymmetry']:.2f}  {row['elapsed_s']}s"
                  + (f"  ⚠ {qc['warnings']}" if qc["n_warnings"] else ""))
        except Exception as exc:  # noqa: BLE001
            row = {"case_id": cid, "ok": False, "error": f"{type(exc).__name__}: {exc}",
                   "elapsed_s": round(time.perf_counter() - t0, 1)}
            print(f"[{i}/{len(cases)}] {cid:<18} 失败: {exc}")
        rows.append(row)

    if rows:
        keys: List[str] = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        report = dst / "qc_masks.csv"
        with open(report, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        ok = sum(1 for r in rows if r.get("ok"))
        print("-" * 70)
        print(f"完成 {ok}/{len(rows)}，总耗时 {time.perf_counter() - t_all:.1f}s")
        print(f"质控表：{report}")
        flagged = [r for r in rows if r.get("n_warnings")]
        if flagged:
            print(f"需要人工复核：{len(flagged)} 例")
        return 0 if ok == len(rows) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
