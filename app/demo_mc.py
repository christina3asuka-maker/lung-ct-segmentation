#!/usr/bin/env python
"""app/demo_mc.py —— 3 类（背景 / 右肺 / 左肺）肺实质分割演示。

与 app/demo.py（二分类版）的区别：
  · 模型输出 3 个类别，分别给出左肺、右肺；
  · 画面用不同颜色区分右肺（红）与左肺（蓝），并显示逐类 Dice；
  · 面板里额外显示"前景平均 Dice"和像素准确率。

启动：
    python app/demo_mc.py --port 7861
    python app/demo_mc.py --ckpt experiments/unet3c/best.pth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import iter_case_slices  # noqa: E402
from src.engine.metrics import dice  # noqa: E402
from src.models import build_model  # noqa: E402
from src.utils.vis import setup_cjk_font, window  # noqa: E402

DATA = ROOT / "data" / "processed"
DEFAULT_CKPT = ROOT / "experiments" / "unet3c_v2" / "best.pth"

_state: dict = {}


def load_model(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.get("model", "unet"), in_channels=cfg["channels"], out_channels=3,
                        base=cfg.get("base", 32), depth=cfg.get("depth", 4)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, device


def list_cases() -> list:
    if not (DATA / "imagesTr").exists():
        return []
    return sorted(p.stem for p in (DATA / "imagesTr").glob("*.npy"))


def predict_volume(case: str) -> np.ndarray:
    cache = _state.setdefault("pred_cache", {})
    if case in cache:
        return cache[case]
    model, cfg, device = _state["model"], _state["cfg"], _state["device"]
    gt_shape = np.load(DATA / "masks_mcTr" / f"{case}.npy", mmap_mode="r").shape
    pred = np.zeros(gt_shape, dtype=np.uint8)
    with torch.no_grad():
        for imgs, idxs in iter_case_slices(case, DATA, cfg["size"], cfg["channels"], 8):
            x = torch.from_numpy(imgs).float().to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(x)
            lab = torch.softmax(out.float(), dim=1).argmax(dim=1).cpu().numpy().astype(np.uint8)
            for k, z in enumerate(idxs):
                p = lab[k]
                if p.shape != gt_shape[1:]:
                    import cv2

                    p = cv2.resize(p, (gt_shape[2], gt_shape[1]), interpolation=cv2.INTER_NEAREST)
                pred[z] = p
    cache[case] = pred
    return pred


def render(case: str, z: int) -> Tuple[np.ndarray, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    setup_cjk_font()
    img = np.asarray(np.load(DATA / "imagesTr" / f"{case}.npy", mmap_mode="r"))
    pred = predict_volume(case)
    gt = np.asarray(np.load(DATA / "masks_mcTr" / f"{case}.npy", mmap_mode="r"))
    z = int(np.clip(z, 0, img.shape[0] - 1))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].imshow(window(img[z], 0, 0.42), cmap="gray")
    axes[0].contour(pred[z] == 1, [0.5], colors="red", linewidths=1.0)
    axes[0].contour(pred[z] == 2, [0.5], colors="deepskyblue", linewidths=1.0)
    axes[0].set_title(f"{case}  z={z}/{img.shape[0]-1}\n红=右肺  蓝=左肺（模型输出）", fontsize=9)
    axes[0].axis("off")

    # 彩色叠加：右肺红、左肺蓝
    rgb = window(img[z], 0, 0.42)
    rgb = np.stack([rgb, rgb, rgb], -1)
    overlay = rgb.copy()
    overlay[pred[z] == 1] = [1.0, 0.25, 0.25]
    overlay[pred[z] == 2] = [0.25, 0.55, 1.0]
    axes[1].imshow(0.55 * rgb + 0.45 * overlay)
    axes[1].set_title("分割结果（右肺红 / 左肺蓝）", fontsize=9)
    axes[1].axis("off")
    fig.tight_layout()
    fig.canvas.draw()
    out_rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)

    d_r = dice(pred == 1, gt == 1)
    d_l = dice(pred == 2, gt == 2)
    acc = float((pred == gt).mean())
    text = (
        f"**{case}**（3 类：背景 / 右肺 / 左肺）\n\n"
        f"| 指标 | 数值 |\n|---|---|\n"
        f"| 右肺 Dice | {d_r:.4f} |\n"
        f"| 左肺 Dice | {d_l:.4f} |\n"
        f"| 前景平均 Dice | {(d_r + d_l) / 2:.4f} |\n"
        f"| 像素准确率 | {acc:.4f} |\n"
        f"| 右肺体积 | {(pred == 1).sum() / 1000:.0f} mL |\n"
        f"| 左肺体积 | {(pred == 2).sum() / 1000:.0f} mL |"
    )
    return out_rgb, text


def build_ui():
    import gradio as gr

    cases = list_cases()
    default = cases[0] if cases else None
    with gr.Blocks(title="肺实质分割演示（3 类）") as demo:
        gr.Markdown("# 基于深度学习的肺部 CT 肺实质区域分割\n"
                    "输出 3 类：背景 / 右肺 / 左肺。模型：3 类 U-Net。")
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
                return None, "没有可用病例，请先运行预处理"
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
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    ckpt = Path(args.ckpt)
    if not ckpt.exists():
        print(f"[错误] 找不到权重 {ckpt}"); return 2
    print(f"加载模型 {ckpt} ...")
    model, cfg, device = load_model(ckpt)
    _state.update(model=model, cfg=cfg, device=device)
    print(f"设备 {device} | 通道 {cfg['channels']}")
    build_ui().launch(server_port=args.port, share=args.share, inbrowser=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
