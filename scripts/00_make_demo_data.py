#!/usr/bin/env python
"""00_make_demo_data.py —— 生成一个合成的"胸部 CT 体模"，用于在真实数据到手前
跑通整条流水线（也用于演示与回归测试）。

生成内容：
    data/demo/dicom/case_demo/*.dcm     12 层 96×96 的合成 CT（HU 已是物理值）
    data/demo/mask/case_demo.nii.gz     对应的双肺掩膜

用法：
    python scripts/00_make_demo_data.py
    python scripts/01_preprocess.py --src data/demo/dicom --mask-root data/demo/mask
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_phantom(n_slices: int = 12, size: int = 96, dz: float = 5.0):
    """返回 (HU 体数据 (Z,Y,X), 双肺掩膜 (Z,Y,X)) 与体素间距。"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cy = cx = size / 2.0

    hu = np.full((n_slices, size, size), -1000.0, dtype=np.float32)  # 空气
    lung = np.zeros((n_slices, size, size), dtype=np.uint8)

    for z in range(n_slices):
        # 胸腔：沿 z 方向逐渐变粗的椭圆
        t = z / max(n_slices - 1, 1)
        body_rx = 32 + 6 * np.sin(np.pi * t)
        body_ry = 26 + 5 * np.sin(np.pi * t)
        body = (((xx - cx) / body_rx) ** 2 + ((yy - cy) / body_ry) ** 2) <= 1.0
        hu[z][body] = 40.0  # 软组织

        # 双肺
        for sign in (-1, 1):
            r = 12 + 3 * np.sin(np.pi * t)
            lung_mask = (
                ((xx - (cx + sign * 13.0)) / r) ** 2
                + ((yy - cy) / (r * 1.15)) ** 2
            ) <= 1.0
            lung_mask &= body
            hu[z][lung_mask] = -850.0
            lung[z][lung_mask] = 1

        # 左肺里放一个"实变灶"，用来检验病灶是否被误判为背景
        if 4 <= z <= 7:
            lesion = (
                ((xx - (cx - 13.0)) / 4.0) ** 2 + ((yy - (cy + 3.0)) / 3.5) ** 2
            ) <= 1.0
            lesion &= lung[z].astype(bool)
            hu[z][lesion] = 30.0

    return hu, lung, (dz, 1.0, 1.0)


def write_dicom(hu: np.ndarray, out_dir: Path, dz: float = 5.0) -> None:
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

    out_dir.mkdir(parents=True, exist_ok=True)
    series_uid, study_uid = generate_uid(), generate_uid()
    intercept = -1024.0

    for z in range(hu.shape[0]):
        pixels = np.round(hu[z] - intercept).astype(np.int16)
        fm = FileMetaDataset()
        fm.MediaStorageSOPClassUID = CTImageStorage
        fm.MediaStorageSOPInstanceUID = generate_uid()
        fm.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = FileDataset(None, {}, file_meta=fm, preamble=b"\0" * 128)
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.Modality = "CT"
        ds.SeriesDescription = "SYNTHETIC PHANTOM"
        ds.Manufacturer = "demo"
        ds.KVP = 120.0
        ds.Rows, ds.Columns = hu.shape[1], hu.shape[2]
        ds.PixelSpacing = [1.0, 1.0]
        ds.SliceThickness = dz
        ds.ImagePositionPatient = [0.0, 0.0, float(z) * dz]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.SliceLocation = float(z) * dz
        ds.InstanceNumber = z + 1
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleSlope = 1.0
        ds.RescaleIntercept = intercept
        ds.PixelData = pixels.tobytes()
        ds.save_as(str(out_dir / f"IM{z:04d}.dcm"))


def write_mask(mask: np.ndarray, path: Path, spacing_zyx=(5.0, 1.0, 1.0)) -> None:
    import nibabel as nib

    path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.diag([spacing_zyx[2], spacing_zyx[1], spacing_zyx[0], 1.0])
    nib.save(nib.Nifti1Image(mask.transpose(2, 1, 0).astype(np.uint8), affine), str(path))


def main() -> int:
    hu, lung, spacing = build_phantom()
    dicom_dir = ROOT / "data" / "demo" / "dicom" / "case_demo"
    mask_path = ROOT / "data" / "demo" / "mask" / "case_demo.nii.gz"

    write_dicom(hu, dicom_dir, dz=spacing[0])
    write_mask(lung, mask_path, spacing)

    print(f"体数据 shape={hu.shape}  间距={spacing}")
    print(f"HU 范围: {hu.min():.0f} ~ {hu.max():.0f}，肺占比 {lung.mean():.1%}")
    print(f"DICOM : {dicom_dir}")
    print(f"掩膜  : {mask_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
