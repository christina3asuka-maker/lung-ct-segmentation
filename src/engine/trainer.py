"""训练与验证循环。

验证必须回到**原生几何**下算指标：训练时图像被缩放到 512×512，
若直接在这个分辨率上算 HD95，距离单位就不是毫米了。
所以推理后把每层概率图缩回原始尺寸、阈值化，再用 metrics 模块按 1 mm 体素计算。
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.dataset import LungSliceDataset, iter_case_slices
from ..engine.losses import build_loss
from ..engine.metrics import case_metrics, dice, iou, relative_volume_difference
from ..models import build_model

__all__ = ["evaluate", "train_one_epoch", "train"]


def _seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True  # 输入尺寸固定，benchmark 更快


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    cases: Sequence[str],
    root: str | Path,
    size: int,
    channels: int,
    device: torch.device,
    batch_size: int = 8,
    threshold: float = 0.5,
    amp: bool = True,
    full_metrics: bool = True,
    postproc: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    tta: Optional[str] = None,
    mask_dir: Optional[str] = None,
) -> List[Dict[str, float]]:
    """逐病例整卷推理并计算指标。

    ``full_metrics=False`` 时只算 Dice/IoU/RVD（廉价），用于每 epoch 的验证；
    距离类指标（HD95/ASSD/边界 F1）开销大，只在最终评估时算。
    ``postproc`` 传入一个 (mask -> mask) 的函数，用于对比后处理前后的效果。
    """
    model.eval()
    root = Path(root)
    gt_dir = Path(mask_dir) if mask_dir else root / "masksTr"
    results: List[Dict[str, float]] = []

    for case in cases:
        gt = np.load(gt_dir / f"{case}.npy", mmap_mode="r")
        h, w = gt.shape[1], gt.shape[2]
        pred_vol = np.zeros(gt.shape, dtype=np.uint8)

        for imgs, idxs in iter_case_slices(case, root, size=size, channels=channels,
                                           batch_size=batch_size):
            x = torch.from_numpy(imgs).float().to(device, non_blocking=True)
            if tta and tta != "none":
                from ..infer.tta import predict_with_tta

                prob = predict_with_tta(model, x, transforms=tta, amp=amp)[:, 0].cpu().numpy()
            else:
                with torch.autocast("cuda", dtype=torch.float16,
                                    enabled=amp and device.type == "cuda"):
                    logits = model(x)
                if isinstance(logits, (tuple, list)):  # BANet 返回 (seg, bnd)
                    logits = logits[0]
                prob = torch.sigmoid(logits.float())[:, 0].cpu().numpy()

            for k, z in enumerate(idxs):
                p = prob[k]
                if p.shape != (h, w):
                    p = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
                pred_vol[z] = (p >= threshold).astype(np.uint8)

        gt_arr = np.asarray(gt)
        if postproc is not None:
            pred_vol = postproc(pred_vol)
        if full_metrics:
            m = case_metrics(pred_vol, gt_arr, spacing=(1.0, 1.0, 1.0))
        else:
            m = {
                "dice": dice(pred_vol, gt_arr),
                "iou": iou(pred_vol, gt_arr),
                "rvd": relative_volume_difference(pred_vol, gt_arr),
            }
        m["case_id"] = case  # type: ignore[assignment]
        results.append(m)
    return results


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp: bool = True,
    grad_clip: float = 1.0,
    isc: bool = False,
) -> float:
    model.train()
    total, n = 0.0, 0
    for img, mask in loader:
        img = img.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            if isc:
                # (B, V, C, H, W) -> (B*V, C, H, W) 复用同一套骨干
                b, v, c, h, w = img.shape
                logits = model(img.reshape(b * v, c, h, w)).reshape(b, v, 1, h, w)
            else:
                logits = model(img)
            loss = criterion(logits, mask)

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        total += float(loss.detach())
        n += 1
    return total / max(n, 1)


def train(cfg: Dict) -> Dict:
    """按配置跑一次完整训练，返回 summary。"""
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

    train_ds = LungSliceDataset(
        train_cases, root, slice_index,
        size=cfg["size"], channels=cfg["channels"],
        slices_per_case=cfg["slices_per_case"], train=True, seed=cfg.get("seed", 42),
        isc=cfg.get("isc", False),
    )
    loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg.get("num_workers", 0),
        pin_memory=True,
        drop_last=len(train_ds) % cfg["batch_size"] == 1,  # BatchNorm 不能吃 batch=1
    )

    model = build_model(
        cfg.get("model", "unet"),
        in_channels=cfg["channels"], out_channels=1,
        base=cfg.get("base", 32), depth=cfg.get("depth", 4),
        dropout=cfg.get("dropout", 0.0),
    ).to(device)
    loss_name = cfg.get("loss", "dice_bce")
    if loss_name == "banet":
        criterion = build_loss("banet", lam=cfg.get("lambda_bnd", 0.5)).to(device)
    elif loss_name == "isc":
        criterion = build_loss("isc", lam=cfg.get("lambda_isc", 0.1)).to(device)
    else:
        criterion = build_loss(loss_name).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-4)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.get("amp", True) and device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg["epochs"] - cfg.get("warmup_epochs", 2)), eta_min=cfg["lr"] * 0.05
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"设备 {device} | 参数量 {n_params/1e6:.2f} M | "
          f"训练病例 {len(train_cases)} | 验证病例 {len(val_cases)} | "
          f"每 epoch 切片 {len(train_ds)}")

    log_path = out_dir / "log.csv"
    with open(log_path, "w", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerow(
            ["epoch", "lr", "train_loss", "val_dice", "val_iou", "seconds"]
        )

    best = -1.0
    bad_epochs = 0
    history: List[Dict] = []
    val_subset = val_cases[: cfg.get("val_cases_per_epoch", 8)]

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.perf_counter()
        train_ds.set_epoch(epoch - 1)

        # 线性 warmup
        warm = cfg.get("warmup_epochs", 2)
        if epoch <= warm:
            lr = cfg["lr"] * epoch / warm
            for g in optimizer.param_groups:
                g["lr"] = lr
        else:
            lr = optimizer.param_groups[0]["lr"]

        loss = train_one_epoch(model, loader, optimizer, criterion, scaler, device,
                               amp=cfg.get("amp", True), isc=cfg.get("isc", False))

        if epoch > warm:
            scheduler.step()

        metrics = evaluate(
            model, val_subset, root, cfg["size"], cfg["channels"], device,
            batch_size=cfg["batch_size"], threshold=cfg.get("threshold", 0.5),
            full_metrics=False,
        )
        dice_v = float(np.nanmean([m["dice"] for m in metrics]))
        iou_v = float(np.nanmean([m["iou"] for m in metrics]))
        dt = time.perf_counter() - t0

        print(f"epoch {epoch:3d}/{cfg['epochs']} | lr {lr:.2e} | loss {loss:.4f} | "
              f"val dice {dice_v:.4f} | iou {iou_v:.4f} | {dt:.0f}s")

        with open(log_path, "a", newline="", encoding="utf-8-sig") as fh:
            csv.writer(fh).writerow([epoch, f"{lr:.6e}", f"{loss:.4f}",
                                     f"{dice_v:.4f}", f"{iou_v:.4f}", f"{dt:.1f}"])
        history.append({"epoch": epoch, "loss": loss, "dice": dice_v, "iou": iou_v})

        if dice_v > best:
            best = dice_v
            bad_epochs = 0
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch,
                        "val_dice": dice_v}, out_dir / "best.pth")
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.get("early_stop_patience", 15):
                print(f"早停：验证集连续 {bad_epochs} 个 epoch 未提升")
                break

    torch.save({"model": model.state_dict(), "cfg": cfg}, out_dir / "last.pth")

    # 用最佳权重在完整验证集上评估
    ckpt = torch.load(out_dir / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    full = evaluate(model, val_cases, root, cfg["size"], cfg["channels"], device,
                    batch_size=cfg["batch_size"], threshold=cfg.get("threshold", 0.5))
    summary = {
        "best_epoch": ckpt["epoch"],
        "best_val_dice_subset": best,
        "val_full": {k: float(np.nanmean([m[k] for m in full]))
                     for k in ("dice", "iou", "hd95", "assd", "boundary_f1", "rvd")},
        "n_val_cases": len(full),
        "history": history,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"最佳 epoch {ckpt['epoch']} | 完整验证集 Dice {summary['val_full']['dice']:.4f} | "
          f"HD95 {summary['val_full']['hd95']:.2f} mm")
    return summary
