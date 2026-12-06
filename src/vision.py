"""Vision branch: ResNet-18 fine-tuned on NEU-DET."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from .config import (
    BATCH_SIZE,
    CLASSES,
    IMG_SIZE,
    MODELS,
    NUM_CLASSES,
    NUM_WORKERS,
    SEED,
    VISION_CKPT,
    VISION_EPOCHS,
    VISION_HISTORY,
    VISION_LR,
    VISION_WD,
)
from .data import build_transforms
from .utils import count_parameters, get_device, json_dump, seed_everything


def build_vision_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    try:
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = resnet18(weights=weights)
    except Exception as exc:  # pragma: no cover - offline fallback
        print(f"WARNING: could not load pretrained weights ({exc}); training from scratch")
        model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    grad_clip: float = 1.0,
) -> Tuple[float, np.ndarray, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    losses = []
    all_probs = []
    all_labels = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
        losses.append(float(loss.detach().cpu()))
        all_probs.append(torch.softmax(logits.detach(), dim=1).cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())
    probs = np.concatenate(all_probs, axis=0)
    y = np.concatenate(all_labels, axis=0)
    return float(np.mean(losses)), probs, y


@torch.no_grad()
def predict_proba(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    for batch in loader:
        images = batch["image"].to(device)
        logits = model(images)
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        labels.append(batch["label"].numpy())
    return np.concatenate(probs), np.concatenate(labels)


def train_vision(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    epochs: int = VISION_EPOCHS,
    lr: float = VISION_LR,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    img_size: int = IMG_SIZE,
    seed: int = SEED,
    checkpoint: Path = VISION_CKPT,
    history_path: Path = VISION_HISTORY,
    verbose: bool = True,
) -> Dict:
    seed_everything(seed)
    device = get_device()
    if verbose:
        print(f"device={device}  train={len(train_df)}  val={len(val_df)}")

    train_loader = DataLoader(
        _vision_dataset(train_df, True, img_size),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        _vision_dataset(val_df, False, img_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = build_vision_model().to(device)
    if verbose:
        print(f"trainable parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=VISION_WD)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1 = -1.0
    best_epoch = -1
    patience = 6
    stale = 0
    history = {"epochs": [], "config": {
        "model": "resnet18", "img_size": img_size, "epochs": epochs,
        "lr": lr, "batch_size": batch_size, "seed": seed,
    }}

    for epoch in range(1, epochs + 1):
        train_loss, train_probs, train_y = _run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_probs, val_y = _run_epoch(model, val_loader, criterion, device)
        scheduler.step()

        train_pred = train_probs.argmax(1)
        val_pred = val_probs.argmax(1)
        train_acc = accuracy_score(train_y, train_pred)
        val_acc = accuracy_score(val_y, val_pred)
        train_f1 = f1_score(train_y, train_pred, average="macro")
        val_f1 = f1_score(val_y, val_pred, average="macro")

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc": round(float(train_acc), 5),
            "train_macro_f1": round(float(train_f1), 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(float(val_acc), 5),
            "val_macro_f1": round(float(val_f1), 5),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
        }
        history["epochs"].append(row)
        if verbose:
            print(
                f"epoch {epoch:02d}/{epochs} | train loss {train_loss:.3f} acc {train_acc:.3f} f1 {train_f1:.3f}"
                f" | val loss {val_loss:.3f} acc {val_acc:.3f} f1 {val_f1:.3f}",
                flush=True,
            )

        if val_f1 > best_f1 + 1e-6:
            best_f1 = float(val_f1)
            best_epoch = epoch
            stale = 0
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "classes": CLASSES,
                    "img_size": img_size,
                    "val_macro_f1": best_f1,
                    "epoch": epoch,
                    "config": history["config"],
                },
                checkpoint,
            )
        else:
            stale += 1
            if stale >= patience:
                if verbose:
                    print(f"early stopping at epoch {epoch} (best epoch {best_epoch})")
                break

    history["best_epoch"] = best_epoch
    history["best_val_macro_f1"] = best_f1
    history["checkpoint"] = str(checkpoint)
    json_dump(history, history_path)
    if verbose:
        print(f"saved best checkpoint (epoch {best_epoch}, val macro-F1 {best_f1:.4f}) -> {checkpoint}")
    return history


def _vision_dataset(df: pd.DataFrame, train: bool, img_size: int):
    from .data import PairedImageDataset

    return PairedImageDataset(df, transform=build_transforms(train, img_size))


def load_vision_model(checkpoint: Path = VISION_CKPT, device: Optional[torch.device] = None) -> nn.Module:
    device = device or get_device()
    ckpt = torch.load(checkpoint, map_location=device)
    model = build_vision_model(pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model


def load_vision_meta(checkpoint: Path = VISION_CKPT) -> Dict:
    ckpt = torch.load(checkpoint, map_location="cpu")
    return {k: ckpt[k] for k in ("classes", "img_size", "val_macro_f1", "epoch", "config") if k in ckpt}
