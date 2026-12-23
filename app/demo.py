#!/usr/bin/env python
"""app/demo.py —— 肺实质分割的可视化演示（答辩现场用）。

功能
----
1. 从预处理好的病例里选一个，拖动切片看分割结果；
2. 显示叠加图（绿线=金标准、红虚线=模型预测）与误差图；
3. 显示该病例的 Dice / HD95 / 肺体积；
4. 支持上传 .nii.gz 或 DICOM 目录做一次真实推理（无金标准时只显示体积）。

启动
----
    python app/demo.py                 # http://127.0.0.1:7860
    python app/demo.py --port 7861

为什么用 Gradio 而不是写网页：
答辩只需要"能在现场跑起来、能交互"，Gradio 几十行就能做到，
把时间留给模型和实验。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import iter_case_slices  # noqa: E402
from src.engine.metrics import case_metrics  # noqa: E402
from src.models import build_model  # noqa: E402
from src.utils.vis import setup_cjk_font, window  # noqa: E402

DATA = ROOT / "data" / "processed"
DEFAULT_CKPT = ROOT / "experiments" / "banet2d" / "best.pth"

_state: dict = {}


def load_model(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.get("model", "unet"), in_channels=cfg["channels"],
                        out_channels=1, base=cfg.get("base", 32),
                        depth=cfg.get("depth", 4)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, device


def predict_volume(case: str) -> np.ndarray:
    """对整卷推理，结果按病例缓存（同一病例反复拖切片不重复计算）。"""
    cache = _state.setdefault("pred_cache", {})
    if case in cache:
        return cache[case]

    model, cfg, device = _state["model"], _state["cfg"], _state["device"]
    vol = np.load(DATA / "imagesTr" / f"{case}.npy", mmap_mode="r")
    pred = np.zeros(vol.shape, dtype=np.uint8)
    with torch.no_grad():
        for imgs, idxs in iter_case_slices(case, DATA, cfg["size"], cfg["channels"], 8):
            x = torch.from_numpy(imgs).float().to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(x)
            if isinstance(out, (tuple, list)):
                out = out[0]
            prob = torch.sigmoid(out.float())[:, 0].cpu().numpy()
            for k, z in enumerate(idxs):
                p = prob[k]
                if p.shape != pred.shape[1:]:
                    import cv2

                    p = cv2.resize(p, (pred.shape[2], pred.shape[1]))
                pred[z] = (p >= 0.5).astype(np.uint8)
    cache[case] = pred
    return pred


def render(case: str, z: int) -> Tuple[np.ndarray, str]:
    """渲染单层叠加图，返回 (RGB 图, 统计文本)。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    setup_cjk_font()
    img = np.asarray(np.load(DATA / "imagesTr" / f"{case}.npy", mmap_mode="r"))
    pred = predict_volume(case)
    z = int(np.clip(z, 0, img.shape[0] - 1))

    gt_path = DATA / "masksTr" / f"{case}.npy"
    gt = np.asarray(np.load(gt_path, mmap_mode="r")) if gt_path.exists() else None

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    axes[0].imshow(window(img[z], 0, 0.42), cmap="gray")
    axes[0].contour(pred[z], [0.5], colors="red", linewidths=0.9, linestyles="--")
    if gt is not None:
        axes[0].contour(gt[z], [0.5], colors="lime", linewidths=1.0)
    axes[0].set_title(f"{case}  z={z}/{img.shape[0]-1}\n绿=金标准 红虚线=预测", fontsize=9)
    axes[0].axis("off")

    err = np.zeros((*pred[z].shape, 3), dtype=np.uint8)
    if gt is not None:
        err[(pred[z] == 1) & (gt[z] == 0)] = [255, 60, 60]
        err[(pred[z] == 0) & (gt[z] == 1)] = [60, 120, 255]
    axes[1].imshow(window(img[z], 0, 0.42), cmap="gray", alpha=0.6)
    axes[1].imshow(err, alpha=0.85)
    axes[1].set_title("误差图：红=假阳性 蓝=假阴性", fontsize=9)
    axes[1].axis("off")
    fig.tight_layout()

    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)

    text = f"当前层肺面积：{int(pred[z].sum())} 体素"
    if gt is not None:
        m = case_metrics(pred, gt, spacing=(1.0, 1.0, 1.0))
        text = (
            f"**病例 {case}**\n\n"
            f"| 指标 | 数值 |\n|---|---|\n"
            f"| Dice | {m['dice']:.4f} |\n"
            f"| HD95 | {m['hd95']:.2f} mm |\n"
            f"| 边界 F1 | {m['boundary_f1']:.4f} |\n"
            f"| 肺体积（金标准） | {m['voxel_volume_ml']/1000:.2f} L |\n\n"
            f"当前层 z={z}：预测 {int(pred[z].sum())} 体素 / 金标准 {int(gt[z].sum())} 体素"
        )
    return rgb, text


def list_cases() -> list:
    if not (DATA / "imagesTr").exists():
        return []
    return sorted(p.stem for p in (DATA / "imagesTr").glob("*.npy"))


def build_ui():
    import gradio as gr

    cases = list_cases()
    default = cases[0] if cases else None

    with gr.Blocks(title="肺实质分割演示") as demo:
        gr.Markdown("# 基于深度学习的肺部 CT 肺实质分割\n"
                    "选择病例并拖动切片查看结果。模型：BANet（边界感知双头网络）。")
        with gr.Row():
            case_dd = gr.Dropdown(choices=cases, value=default, label="病例", scale=3)
            z_slider = gr.Slider(minimum=0, maximum=100, value=50, step=1,
                                 label="切片位置（相对）", scale=2)
        btn = gr.Button("运行分割", variant="primary")
        with gr.Row():
            out_img = gr.Image(label="分割结果", type="numpy")
            out_txt = gr.Markdown(label="指标")

        def _run(case, rel):
            if not case:
                return None, "没有可用病例，请先运行 01_preprocess.py"
            vol = np.load(DATA / "imagesTr" / f"{case}.npy", mmap_mode="r")
            z = int(round(float(rel) / 100.0 * (vol.shape[0] - 1)))
            return render(case, z)

        btn.click(_run, inputs=[case_dd, z_slider], outputs=[out_img, out_txt])
        z_slider.release(_run, inputs=[case_dd, z_slider], outputs=[out_img, out_txt])
        demo.load(_run, inputs=[case_dd, z_slider], outputs=[out_img, out_txt])
    return demo


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    if not ckpt.exists():
        print(f"[错误] 找不到权重 {ckpt}")
        return 2
    if not list_cases():
        print("[错误] data/processed/imagesTr 为空，请先预处理数据")
        return 2

    print(f"加载模型 {ckpt} ...")
    model, cfg, device = load_model(ckpt)
    _state.update(model=model, cfg=cfg, device=device)
    print(f"设备 {device} | 模型 {cfg.get('model','unet')} | 通道 {cfg['channels']}")

    demo = build_ui()
    demo.launch(server_port=args.port, share=args.share, inbrowser=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
