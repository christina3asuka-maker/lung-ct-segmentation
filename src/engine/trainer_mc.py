"""3 类（背景/右肺/左肺）分割的训练与评估。

与二分类 trainer 的关系
-----------------------
- 数据：``LungSliceDatasetMC``（掩膜 0/1/2，long 类型）；
- 模型：同一个 U-Net，只是 ``out_channels=3``；
- 损失：``MulticlassDiceCELoss``（CE + 多类 soft Dice）；
- 评估：逐类 Dice，并给出前景平均 Dice 与二值化后的 Dice。

其余（AMP、warmup+cosine、早停、每 epoch 验证子集、最佳权重保存）与二分类保持一致。
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.dataset import iter_case_slices
from ..data.dataset_mc import LungSliceDatasetMC
from ..engine.losses import MulticlassDiceCELoss
from ..engine.metrics import (dice, distance_metrics, iou, relative_volume_difference)
from ..models import build_model


def _seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


@torch.no_grad()
def predict_case_mc(model, case, root, size, channels, device, batch_size=8, amp=True) -> np.ndarray:
    """整卷 3 类推理，返回 (Z,H,W) uint8 的类别图（0/1/2）。"""
    model.eval()
    root = Path(root)
    gt_shape = np.load(root / "masks_mcTr" / f"{case}.npy", mmap_mode="r").shape
    h, w = gt_shape[1], gt_shape[2]
    pred = np.zeros(gt_shape, dtype=np.uint8)

    for imgs, idxs in iter_case_slices(case, root, size=size, channels=channels, batch_size=batch_size):
        x = torch.from_numpy(imgs).float().to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            out = model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        lab = torch.softmax(out.float(), dim=1).argmax(dim=1).cpu().numpy().astype(np.uint8)
        for k, z in enumerate(idxs):
            p = lab[k]
            if p.shape != (h, w):
                p = cv2.resize(p, (w, h), interpolation=cv2.INTER_NEAREST)
            pred[z] = p
    return pred


@torch.no_grad()
def evaluate_mc(
    model,
    cases: Sequence[str],
    root: str | Path,
    size: int = 512,
    channels: int = 1,
    device: Optional[torch.device] = None,
    batch_size: int = 8,
    full_metrics: bool = False,
    postproc=None,
) -> List[Dict[str, float]]:
    """逐病例评估 3 类分割。full_metrics=True 时额外算 HD95/ASSD/边界F1/体积。"""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(root)
    rows: List[Dict] = []
    for case in cases:
        gt = np.asarray(np.load(root / "masks_mcTr" / f"{case}.npy", mmap_mode="r"))
        pred = predict_case_mc(model, case, root, size, channels, device, batch_size)
        if postproc is not None:
            pred = postproc(pred)

        row: Dict = {"case_id": case}
        row["pixel_acc"] = float((pred == gt).mean())
        row["dice_binary"] = float(dice(pred > 0, gt > 0))
        for c, name in ((1, "right"), (2, "left")):
            row[f"dice_{name}"] = float(dice(pred == c, gt == c))
            if full_metrics:
                row[f"iou_{name}"] = float(iou(pred == c, gt == c))
                row[f"rvd_{name}"] = float(relative_volume_difference(pred == c, gt == c))
                dm = distance_metrics(pred == c, gt == c, spacing=(1.0, 1.0, 1.0), tolerance=2.0)
                row[f"hd95_{name}"] = dm["hd95"]
                row[f"assd_{name}"] = dm["assd"]
                row[f"boundary_f1_{name}"] = dm["boundary_f1"]
        row["dice_mean_fg"] = 0.5 * (row["dice_right"] + row["dice_left"])
        rows.append(row)
    return rows


def _mean(rows: List[Dict], key: str) -> float:
    return float(np.nanmean([r[key] for r in rows]))


def train_mc(cfg: Dict) -> Dict:
    _seed_everything(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(cfg["data_root"])
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(root / "splits.json", encoding="utf-8") as fh:
        splits = json.load(fh)
    with open(root / "slices_index.json", encoding="utf-8") as fh:
        slice_index = json.load(fh)
    train_cases = [c for c in splits["train"] if c in slice_index]
    val_cases = [c for c in splits["val"] if c in slice_index]
    if cfg.get("limit_train"):
        train_cases = train_cases[: int(cfg["limit_train"])]
    if cfg.get("limit_val"):
        val_cases = val_cases[: int(cfg["limit_val"])]

    train_ds = LungSliceDatasetMC(
        train_cases, root, slice_index,
        size=cfg["size"], channels=cfg["channels"],
        slices_per_case=cfg["slices_per_case"], train=True, seed=cfg.get("seed", 42),
    )
    loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                        num_workers=cfg.get("num_workers", 0), pin_memory=True)

    model = build_model(cfg.get("model", "unet"), in_channels=cfg["channels"], out_channels=3,
                        base=cfg.get("base", 32), depth=cfg.get("depth", 4),
                        dropout=cfg.get("dropout", 0.0)).to(device)
    criterion = MulticlassDiceCELoss(num_classes=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg.get("weight_decay", 1e-4))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.get("amp", True) and device.type == "cuda")
    warm = cfg.get("warmup_epochs", 2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg["epochs"] - warm), eta_min=cfg["lr"] * 0.05)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"设备 {device} | 参数量 {n_params/1e6:.2f} M | 训练病例 {len(train_cases)} | "
          f"验证病例 {len(val_cases)} | 每 epoch 切片 {len(train_ds)}")

    log_path = out_dir / "log.csv"
    with open(log_path, "w", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerow(["epoch", "lr", "train_loss", "val_dice_fg",
                                 "val_dice_right", "val_dice_left", "seconds"])

    best = -1.0
    bad = 0
    val_subset = val_cases[: cfg.get("val_cases_per_epoch", 6)]

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.perf_counter()
        train_ds.set_epoch(epoch - 1)
        if epoch <= warm:
            lr = cfg["lr"] * epoch / warm
            for g in optimizer.param_groups:
                g["lr"] = lr
        else:
            lr = optimizer.param_groups[0]["lr"]

        model.train()
        total, n = 0.0, 0
        for img, mask in loader:
            img = img.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16,
                                enabled=cfg.get("amp", True) and device.type == "cuda"):
                logits = model(img)
                loss = criterion(logits, mask)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach()); n += 1

        if epoch > warm:
            scheduler.step()

        rows = evaluate_mc(model, val_subset, root, cfg["size"], cfg["channels"], device,
                           cfg["batch_size"], full_metrics=False)
        d_fg = _mean(rows, "dice_mean_fg"); d_r = _mean(rows, "dice_right"); d_l = _mean(rows, "dice_left")
        dt = time.perf_counter() - t0
        print(f"epoch {epoch:3d}/{cfg['epochs']} | lr {lr:.2e} | loss {total/max(n,1):.4f} | "
              f"val dice fg {d_fg:.4f} (R {d_r:.4f} / L {d_l:.4f}) | {dt:.0f}s")
        with open(log_path, "a", newline="", encoding="utf-8-sig") as fh:
            csv.writer(fh).writerow([epoch, f"{lr:.6e}", f"{total/max(n,1):.4f}",
                                     f"{d_fg:.4f}", f"{d_r:.4f}", f"{d_l:.4f}", f"{dt:.1f}"])

        if d_fg > best:
            best = d_fg; bad = 0
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch,
                        "val_dice_fg": d_fg}, out_dir / "best.pth")
        else:
            bad += 1
            if bad >= cfg.get("early_stop_patience", 15):
                print(f"早停：连续 {bad} epoch 未提升")
                break

    torch.save({"model": model.state_dict(), "cfg": cfg}, out_dir / "last.pth")
    ckpt = torch.load(out_dir / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    full = evaluate_mc(model, val_cases, root, cfg["size"], cfg["channels"], device,
                       cfg["batch_size"], full_metrics=False)
    summary = {
        "best_epoch": ckpt["epoch"],
        "n_val_cases": len(full),
        "val_full": {
            "dice_mean_fg": _mean(full, "dice_mean_fg"),
            "dice_right": _mean(full, "dice_right"),
            "dice_left": _mean(full, "dice_left"),
            "dice_binary": _mean(full, "dice_binary"),
            "pixel_acc": _mean(full, "pixel_acc"),
        },
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"最佳 epoch {ckpt['epoch']} | 完整 val 前景平均 Dice {summary['val_full']['dice_mean_fg']:.4f}")
    return summary
