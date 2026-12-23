"""DICOM 读取与预处理流水线的测试（用合成数据，不依赖真实影像）。"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pydicom = pytest.importorskip("pydicom")
sitk = pytest.importorskip("SimpleITK")

from src.data import dicom_io, preprocess, resample  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# 合成数据工具
# --------------------------------------------------------------------------- #
def write_dicom_series(
    out_dir: Path,
    hu_slices,
    dz: float = 2.5,
    pixel_spacing=(0.5, 0.5),
    slope: float = 1.0,
    intercept: float = -1024.0,
    order=None,
    prefix: str = "IM",
) -> list:
    """把 ``hu_slices``（list of 2D HU 数组）写成 DICOM 序列。

    ``order`` 可以用来打乱落盘顺序，验证程序是按几何而非文件名排序的。
    """
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

    out_dir.mkdir(parents=True, exist_ok=True)
    series_uid = generate_uid()
    study_uid = generate_uid()
    order = order or list(range(len(hu_slices)))
    paths = []

    for k, idx in enumerate(order):
        hu = np.asarray(hu_slices[idx], dtype=np.float32)
        pixels = np.round((hu - intercept) / slope).astype(np.int16)

        fm = FileMetaDataset()
        fm.MediaStorageSOPClassUID = CTImageStorage
        fm.MediaStorageSOPInstanceUID = generate_uid()
        fm.TransferSyntaxUID = ExplicitVRLittleEndian

        path = out_dir / f"{prefix}{k:04d}.dcm"
        ds = FileDataset(str(path), {}, file_meta=fm, preamble=b"\0" * 128)
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.Modality = "CT"
        ds.SeriesDescription = "TEST SERIES"
        ds.Manufacturer = "pytest"
        ds.KVP = 120.0

        ds.Rows, ds.Columns = hu.shape
        ds.PixelSpacing = [float(pixel_spacing[0]), float(pixel_spacing[1])]
        ds.SliceThickness = float(dz)
        ds.ImagePositionPatient = [0.0, 0.0, float(idx) * dz]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.SliceLocation = float(idx) * dz
        ds.InstanceNumber = idx + 1

        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleSlope = slope
        ds.RescaleIntercept = intercept
        ds.PixelData = pixels.tobytes()

        ds.save_as(str(path))
        paths.append(path)

    return paths


def save_nifti(path: Path, vol_zyx, spacing_zyx) -> Path:
    """把 (z,y,x) 数组按给定体素间距写成 NIfTI。

    NIfTI 的数据轴顺序是 (x, y, z)，所以这里转置一次；affine 只对角线上
    放体素间距，方向保持 RAS（与读取端的 as_closest_canonical 对应）。
    """
    import nibabel as nib

    arr = np.asarray(vol_zyx).transpose(2, 1, 0)
    affine = np.diag([float(spacing_zyx[2]), float(spacing_zyx[1]),
                      float(spacing_zyx[0]), 1.0])
    nib.save(nib.Nifti1Image(arr, affine), str(path))
    return path


@pytest.fixture()
def series_dir(workdir: Path) -> Path:
    # 三层：-1000（空气）、-800（肺）、0（软组织）
    h, w = 8, 8
    slices = [
        np.full((h, w), -1000.0, dtype=np.float32),
        np.full((h, w), -800.0, dtype=np.float32),
        np.full((h, w), 0.0, dtype=np.float32),
    ]
    d = workdir / "case001"
    write_dicom_series(d, slices)
    return d


# --------------------------------------------------------------------------- #
# DICOM 读取
# --------------------------------------------------------------------------- #
def test_read_dicom_series_geometry_and_hu(series_dir: Path):
    volume, spacing, meta = dicom_io.read_dicom_series(series_dir)

    assert volume.shape == (3, 8, 8)
    assert volume.dtype == np.float32
    assert spacing == pytest.approx((2.5, 0.5, 0.5))

    # HU 换算：pixel*slope + intercept
    assert volume[0].mean() == pytest.approx(-1000.0)
    assert volume[1].mean() == pytest.approx(-800.0)
    assert volume[2].mean() == pytest.approx(0.0)

    assert meta["num_slices"] == 3
    assert meta["modality"] == "CT"
    assert meta["warnings"] == []


def test_read_dicom_series_sorts_by_geometry_not_filename(workdir: Path):
    """打乱落盘顺序后，z 方向仍应按 ImagePositionPatient 单调递增。"""
    slices = [np.full((6, 6), float(v), dtype=np.float32) for v in (-1000, -500, 0, 500)]
    d = workdir / "shuffled"
    write_dicom_series(d, slices, order=[2, 0, 3, 1])

    volume, _, _ = dicom_io.read_dicom_series(d)
    means = volume.reshape(4, -1).mean(axis=1)
    assert np.all(np.diff(means) > 0), f"层序未按 z 排序: {means}"


def test_read_dicom_series_rescale_slope(workdir: Path):
    d = workdir / "slope2"
    write_dicom_series(d, [np.full((4, 4), -1000.0), np.full((4, 4), 0.0)],
                       slope=2.0, intercept=-1000.0)
    volume, _, meta = dicom_io.read_dicom_series(d)
    assert volume[0].mean() == pytest.approx(-1000.0)
    assert volume[1].mean() == pytest.approx(2 * 500 - 1000.0)  # pixel=500 -> HU=0
    assert meta["rescale_slope"] == [2.0]


def test_duplicate_series_picks_largest(workdir: Path):
    """两个序列共存时取层数最多的一个（模拟平扫 + 定位像）。"""
    d = workdir / "two_series"
    from pydicom.uid import generate_uid

    write_dicom_series(d, [np.zeros((4, 4), np.float32)] * 3)
    # 第二个序列：2 层，文件名前缀不同，避免覆盖
    write_dicom_series(d, [np.ones((4, 4), np.float32)] * 2, prefix="LOC")

    volume, _, meta = dicom_io.read_dicom_series(d)
    assert volume.shape[0] == 3
    assert meta["num_series_found"] == 2


def test_list_dicom_files_ignores_non_dicom(workdir: Path):
    d = workdir / "mixed"
    write_dicom_series(d, [np.zeros((4, 4), np.float32)])
    (d / "notes.txt").write_text("hello", encoding="utf-8")
    files = dicom_io.list_dicom_files(d)
    assert len(files) == 1
    assert files[0].suffix == ".dcm"


# --------------------------------------------------------------------------- #
# 重采样 / 归一化
# --------------------------------------------------------------------------- #
def test_normalize_hu_clipping():
    vol = np.array([[[-2000.0, -1000.0], [0.0, 400.0], [1000.0, 700.0]]], dtype=np.float32)
    out = resample.normalize_hu(vol, -1000.0, 400.0)
    assert out.dtype == np.float16
    assert float(out[0, 0, 0]) == 0.0            # 低于下界
    assert float(out[0, 0, 1]) == 0.0
    assert float(out[0, 1, 0]) == pytest.approx(1000 / 1400, abs=1e-3)
    assert float(out[0, 1, 1]) == 1.0
    assert float(out[0, 2, 0]) == 1.0            # 高于上界
    assert float(out[0, 2, 1]) == 1.0


def test_normalize_hu_rejects_bad_window():
    with pytest.raises(ValueError):
        resample.normalize_hu(np.zeros((2, 2)), 400.0, -1000.0)


def test_resample_identity_is_noop():
    vol = np.random.default_rng(0).random((4, 6, 6)).astype(np.float32)
    out, sp = resample.resample_array(vol, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0))
    assert out.shape == vol.shape
    assert sp == pytest.approx((1.0, 1.0, 1.0))
    assert np.allclose(out, vol)


def test_resample_changes_shape():
    vol = np.zeros((4, 8, 8), dtype=np.float32)
    out, sp = resample.resample_array(vol, (2.0, 1.0, 1.0), (1.0, 1.0, 1.0))
    assert sp == pytest.approx((1.0, 1.0, 1.0))
    assert out.shape == (8, 8, 8)


def test_resample_mask_is_nearest_neighbour():
    vol = np.zeros((4, 8, 8), dtype=np.float32)
    vol[:, :4, :] = 1.0
    out, _ = resample.resample_array(vol, (2.0, 1.0, 1.0), (1.0, 1.0, 1.0), is_mask=True)
    assert out.dtype == np.uint8
    assert set(np.unique(out)).issubset({0, 1}), "最近邻插值不应产生中间值"


# --------------------------------------------------------------------------- #
# 端到端预处理
# --------------------------------------------------------------------------- #
def test_preprocess_case_writes_cache(series_dir: Path, workdir: Path):
    dst = workdir / "processed"
    res = preprocess.preprocess_case(
        series_dir, dst, case_id="case001", target_spacing=(2.5, 0.5, 0.5)
    )
    assert res.ok

    img = np.load(dst / "imagesTr" / "case001.npy")
    assert img.dtype == np.float16
    assert img.shape == (3, 8, 8)
    assert img.min() >= 0.0 and img.max() <= 1.0
    # -800 HU -> (200/1400)
    assert float(img[1].mean()) == pytest.approx(200 / 1400, abs=1e-3)

    meta = json.loads((dst / "meta" / "case001.json").read_text(encoding="utf-8"))
    assert meta["shape_resampled"] == [3, 8, 8]
    assert meta["spacing_resampled"] == pytest.approx([2.5, 0.5, 0.5])
    assert meta["hu_window"] == [-1000.0, 400.0]
    assert res.qc["n_slices_original"] == 3


def test_preprocess_case_skip_existing(series_dir: Path, workdir: Path):
    dst = workdir / "processed"
    preprocess.preprocess_case(series_dir, dst, case_id="c1")
    res = preprocess.preprocess_case(series_dir, dst, case_id="c1")
    assert res.qc.get("skipped") is True


def test_preprocess_case_with_mask(series_dir: Path, workdir: Path):
    dst = workdir / "processed"
    mask = np.zeros((3, 8, 8), dtype=np.uint8)
    mask[:, 2:6, 2:6] = 1
    mask_path = workdir / "mask.nii.gz"
    save_nifti(mask_path, mask, spacing_zyx=(2.5, 0.5, 0.5))

    res = preprocess.preprocess_case(
        series_dir, dst, case_id="withmask",
        mask_src=mask_path, target_spacing=(2.5, 0.5, 0.5),
    )
    assert res.ok
    m = np.load(dst / "masksTr" / "withmask.npy")
    assert m.dtype == np.uint8
    assert m.shape == (3, 8, 8)
    assert m.sum() == 3 * 16
    assert res.qc["mask_fraction"] == pytest.approx(16 / 64)


def test_preprocess_case_rejects_mismatched_mask(series_dir: Path, workdir: Path):
    """掩膜视野比图像小一半，重采样后形状必然不同 -> 必须报错而不是静默错配。"""
    dst = workdir / "processed"
    mask = np.ones((3, 4, 8), dtype=np.uint8)
    mask_path = workdir / "bad_mask.nii.gz"
    save_nifti(mask_path, mask, spacing_zyx=(2.5, 0.5, 0.5))

    with pytest.raises(preprocess.PreprocessError):
        preprocess.preprocess_case(
            series_dir, dst, case_id="bad", mask_src=mask_path,
            target_spacing=(2.5, 0.5, 0.5),
        )


def test_nifti_input_path(workdir: Path):
    vol = np.full((5, 6, 6), -500.0, dtype=np.float32)
    p = workdir / "scan.nii.gz"
    save_nifti(p, vol, spacing_zyx=(1.5, 0.8, 0.8))

    volume, spacing, meta = preprocess.read_image_volume(p)
    assert volume.shape == (5, 6, 6)
    assert spacing == pytest.approx((1.5, 0.8, 0.8))
    assert meta["warnings"] == []


def test_discover_cases_single_and_batch(workdir: Path):
    single = workdir / "single"
    write_dicom_series(single, [np.zeros((4, 4), np.float32)] * 2)
    cases = preprocess.discover_cases(single)
    assert len(cases) == 1 and cases[0][1] == single

    batch_root = workdir / "batch"
    for i in range(3):
        write_dicom_series(batch_root / f"case{i}", [np.zeros((4, 4), np.float32)] * 2)
    cases = preprocess.discover_cases(batch_root)
    assert len(cases) == 3
    assert [c[0] for c in cases] == ["case0", "case1", "case2"]


# --------------------------------------------------------------------------- #
# CLI 冒烟测试
# --------------------------------------------------------------------------- #
def _load_cli():
    spec = importlib.util.spec_from_file_location(
        "cli_preprocess", ROOT / "scripts" / "01_preprocess.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_dry_run(series_dir: Path, capsys):
    cli = _load_cli()
    code = cli.main(["--src", str(series_dir), "--dry-run"])
    assert code == 0
    out = capsys.readouterr().out
    assert "case001" in out


def test_cli_end_to_end(series_dir: Path, workdir: Path):
    cli = _load_cli()
    dst = workdir / "cli_out"
    code = cli.main([
        "--src", str(series_dir), "--dst", str(dst),
        "--spacing", "2.5", "0.5", "0.5", "--limit", "5",
    ])
    assert code == 0
    assert (dst / "imagesTr" / "case001.npy").exists()
    assert (dst / "qc_report.csv").exists()
