"""Early and late fusion architectures.

Early fusion (feature level)
    image -> ResNet-18 -> 512-d embedding
    note  -> TF-IDF (word+char) -> 256-d dense projection
    concat(512, 256) -> MLP -> 6 class logits
    The whole network is fine-tuned jointly.

Late fusion (decision level)
    p_vision (6) and p_text (6) are calibrated with temperature scaling,
    then combined as a weighted average. A confidence-gated variant
    down-weights the note when the text model is unsure.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
    EARLY_CKPT,
    EARLY_HISTORY,
    IMG_SIZE,
    LATE_CONFIG,
    NUM_CLASSES,
    NUM_WORKERS,
    SEED,
)
from .data import FusionDataset, build_transforms
from .text import text_matrix
from .utils import count_parameters, get_device, json_dump, seed_everything


# ==========================================================================
# Early fusion
# ==========================================================================
class EarlyFusionNet(nn.Module):
    def __init__(self, text_dim: int, num_classes: int = NUM_CLASSES, dropout: float = 0.35):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        vision_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.text_branch = nn.Sequential(
            nn.Linear(text_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(vision_dim + 256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, image: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        v = self.backbone(image)
        t = self.text_branch(text)
        return self.head(torch.cat([v, t], dim=1))


def _fusion_loader(df: pd.DataFrame, vec, train: bool, batch_size: int, num_workers: int):
    X = text_matrix(vec, df["note_text"], dense=True)
    ds = FusionDataset(df, X, transform=build_transforms(train))
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        drop_last=False,
    )


def _run_fusion_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses, probs, labels = [], [], []
    for batch in loader:
        image = batch["image"].to(device)
        text = batch["text"].to(device)
        y = batch["label"].to(device)
        with torch.set_grad_enabled(training):
            logits = model(image, text)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        losses.append(float(loss.detach().cpu()))
        probs.append(torch.softmax(logits.detach(), dim=1).cpu().numpy())
        labels.append(y.detach().cpu().numpy())
    return float(np.mean(losses)), np.concatenate(probs), np.concatenate(labels)


def train_early_fusion(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    vectorizer,
    epochs: int = 16,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    img_size: int = IMG_SIZE,
    seed: int = SEED,
    checkpoint: Path = EARLY_CKPT,
    history_path: Path = EARLY_HISTORY,
    verbose: bool = True,
) -> Dict:
    seed_everything(seed)
    device = get_device()
    train_loader = _fusion_loader(train_df, vectorizer, True, batch_size, num_workers)
    val_loader = _fusion_loader(val_df, vectorizer, False, batch_size, num_workers)
    text_dim = int(train_loader.dataset.text_matrix.shape[1])

    model = EarlyFusionNet(text_dim=text_dim).to(device)
    if verbose:
        print(f"early fusion: text_dim={text_dim}, trainable params={count_parameters(model):,}, device={device}")

    # Lower LR for the pretrained CNN, higher for the randomly initialised
    # text/head branches.
    head_params = list(model.text_branch.parameters()) + list(model.head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 1e-4},
            {"params": head_params, "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_f1, best_epoch, stale = -1.0, -1, 0
    history = {"epochs": [], "config": {
        "model": "resnet18+tfidf_mlp", "text_dim": text_dim, "epochs": epochs,
        "batch_size": batch_size, "seed": seed, "img_size": img_size,
    }}
    for epoch in range(1, epochs + 1):
        tr_loss, tr_prob, tr_y = _run_fusion_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_prob, va_y = _run_fusion_epoch(model, val_loader, criterion, device)
        scheduler.step()
        tr_f1 = f1_score(tr_y, tr_prob.argmax(1), average="macro")
        va_f1 = f1_score(va_y, va_prob.argmax(1), average="macro")
        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "train_acc": round(float(accuracy_score(tr_y, tr_prob.argmax(1))), 5),
            "train_macro_f1": round(float(tr_f1), 5),
            "val_loss": round(va_loss, 5),
            "val_acc": round(float(accuracy_score(va_y, va_prob.argmax(1))), 5),
            "val_macro_f1": round(float(va_f1), 5),
        }
        history["epochs"].append(row)
        if verbose:
            print(
                f"epoch {epoch:02d}/{epochs} | train loss {tr_loss:.3f} f1 {tr_f1:.3f}"
                f" | val loss {va_loss:.3f} acc {row['val_acc']:.3f} f1 {va_f1:.3f}",
                flush=True,
            )
        if va_f1 > best_f1 + 1e-6:
            best_f1, best_epoch, stale = float(va_f1), epoch, 0
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "classes": CLASSES,
                    "text_dim": text_dim,
                    "img_size": img_size,
                    "val_macro_f1": best_f1,
                    "epoch": epoch,
                    "config": history["config"],
                },
                checkpoint,
            )
        else:
            stale += 1
            if stale >= 5:
                break
    history["best_epoch"] = best_epoch
    history["best_val_macro_f1"] = best_f1
    json_dump(history, history_path)
    if verbose:
        print(f"early fusion best epoch {best_epoch}, val macro-F1 {best_f1:.4f} -> {checkpoint}")
    return history


def load_early_fusion(checkpoint: Path = EARLY_CKPT, device: Optional[torch.device] = None):
    device = device or get_device()
    ckpt = torch.load(checkpoint, map_location=device)
    model = EarlyFusionNet(text_dim=ckpt["text_dim"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_early_fusion(model, df: pd.DataFrame, vectorizer, batch_size: int = 64, num_workers: int = 0):
    device = next(model.parameters()).device
    loader = _fusion_loader(df, vectorizer, False, batch_size, num_workers)
    probs, labels = [], []
    for batch in loader:
        logits = model(batch["image"].to(device), batch["text"].to(device))
        probs.append(torch.softmax(logits, 1).cpu().numpy())
        labels.append(batch["label"].numpy())
    return np.concatenate(probs), np.concatenate(labels)


# ==========================================================================
# Late fusion
# ==========================================================================
def _calibrate_temperature(probs: np.ndarray, y: np.ndarray, grid: np.ndarray | None = None) -> Tuple[float, np.ndarray]:
    """Temperature scaling on log-probabilities (equiv. logits)."""
    grid = grid if grid is not None else np.arange(0.50, 3.01, 0.05)
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    best_t, best_nll = 1.0, np.inf
    for t in grid:
        scaled = logp / t
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        p = np.exp(scaled)
        p /= p.sum(axis=1, keepdims=True)
        nll = -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)))
        if nll < best_nll:
            best_t, best_nll = float(t), float(nll)
    return best_t, _apply_temperature(probs, best_t)


def _apply_temperature(probs: np.ndarray, t: float) -> np.ndarray:
    logp = np.log(np.clip(probs, 1e-12, 1.0)) / t
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=1, keepdims=True)


def _weighted(v: np.ndarray, t: np.ndarray, w: float) -> np.ndarray:
    return w * v + (1.0 - w) * t


def _gated(v: np.ndarray, t: np.ndarray, w: float, gamma: float) -> np.ndarray:
    """Weight the text branch by its own confidence."""
    conf = t.max(axis=1, keepdims=True)
    w_text = w * np.power(conf, gamma)
    return (1.0 - w_text) * v + w_text * t


def _score(p: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    pred = p.argmax(1)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "nll": float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)))),
    }


def _multi_objective(p_list, y_list):
    """Mean macro-F1 (primary) and mean NLL (tie-break) across several sets."""
    metrics = [_score(p, y) for p, y in zip(p_list, y_list)]
    key = (
        round(float(np.mean([m["macro_f1"] for m in metrics])), 6),
        -round(float(np.mean([m["nll"] for m in metrics])), 6),
    )
    return key, metrics


def fit_late_fusion(
    val_vision_probs: np.ndarray,
    val_text_probs: np.ndarray,
    y_val: np.ndarray,
    extra_sets: Optional[List[Dict]] = None,
    clean_tolerance: float = 0.01,
    save: bool = True,
    verbose: bool = True,
) -> Dict:
    """Tune the decision-level blend.

    ``extra_sets`` lets us tune on clean *and* degraded validation data. This
    matters: on clean data alone the vision branch is perfect on the official
    validation split, so the optimum is exactly ``w_vision = 1.0`` and the text
    branch is switched off. Including degraded validation images forces the
    weight search to balance both regimes, which is the regime the fusion
    component is actually meant to serve.

    Selection rule (documented, no test data involved):
      1. Find the best clean-validation macro-F1 achievable by any weight.
      2. Keep only weights within ``clean_tolerance`` of that clean optimum.
      3. Among those, maximise mean macro-F1 across clean + degraded sets,
         breaking ties with mean NLL and then with a larger vision weight.

    Step 2 is a "do no harm on clean data" constraint. Without it the degraded
    sets outvote the clean set (there are more of them) and clean accuracy drops
    even though the vision branch is perfect there.

    Each extra set is ``{"name": str, "vision_probs": (n, 6),
    "text_probs": (n, 6), "y": (n,)}``.
    """
    extra_sets = extra_sets or []
    t_v, v_cal = _calibrate_temperature(val_vision_probs, y_val)
    t_t, t_cal = _calibrate_temperature(val_text_probs, y_val)

    # Calibrate every extra set with the *same* temperatures so all sets stay
    # on a common probability scale.
    cal_sets = [
        {
            "name": s.get("name", f"set{i}"),
            "vision": _apply_temperature(s["vision_probs"], t_v),
            "text": _apply_temperature(s["text_probs"], t_t),
            "y": np.asarray(s["y"]),
        }
        for i, s in enumerate(extra_sets)
    ]
    all_vision = [v_cal] + [s["vision"] for s in cal_sets]
    all_text = [t_cal] + [s["text"] for s in cal_sets]
    all_y = [np.asarray(y_val)] + [s["y"] for s in cal_sets]
    set_names = ["clean-val"] + [s["name"] for s in cal_sets]

    weight_candidates = []
    curve = []
    for w in np.arange(0.0, 1.001, 0.01):
        preds = [_weighted(v, t, float(w)) for v, t in zip(all_vision, all_text)]
        key, metrics = _multi_objective(preds, all_y)
        clean_f1 = float(metrics[0]["macro_f1"])
        weight_candidates.append((float(w), key, metrics, clean_f1))
        curve.append(
            {
                "weight_vision": round(float(w), 3),
                "mean_macro_f1": round(float(np.mean([m["macro_f1"] for m in metrics])), 5),
                "mean_nll": round(float(np.mean([m["nll"] for m in metrics])), 5),
                "clean_macro_f1": round(clean_f1, 5),
                "clean_nll": round(metrics[0]["nll"], 5),
            }
        )

    clean_best = max(c[3] for c in weight_candidates)
    eligible = [c for c in weight_candidates if c[3] >= clean_best - clean_tolerance]
    best = max(eligible, key=lambda c: (c[1], c[0]))

    gated_candidates = []
    for w in np.arange(0.30, 1.001, 0.02):
        for gamma in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
            preds = [_gated(v, t, float(w), float(gamma)) for v, t in zip(all_vision, all_text)]
            key, metrics = _multi_objective(preds, all_y)
            gated_candidates.append(
                (float(w), float(gamma), key, metrics, float(metrics[0]["macro_f1"]))
            )
    gated_eligible = [c for c in gated_candidates if c[4] >= clean_best - clean_tolerance]
    best_gated = max(gated_eligible, key=lambda c: (c[2], c[0]))

    cfg = {
        "temperature_vision": t_v,
        "temperature_text": t_t,
        "weight_vision": best[0],
        "weight_text": 1.0 - best[0],
        "selection_rule": "clean macro-F1 within tolerance of clean optimum, then mean macro-F1 over clean+degraded val",
        "clean_tolerance": clean_tolerance,
        "tuning_sets": set_names,
        "val_metrics_weighted": best[2][0],
        "val_metrics_per_set": {
            name: m for name, m in zip(set_names, best[2])
        },
        "gated": {
            "weight_vision": best_gated[0],
            "gamma": best_gated[1],
            "val_metrics": best_gated[3][0],
            "val_metrics_per_set": {
                name: m for name, m in zip(set_names, best_gated[3])
            },
        },
        "weight_curve": curve,
        "classes": CLASSES,
    }
    if save:
        json_dump(cfg, LATE_CONFIG)
    if verbose:
        print(
            f"late fusion: T_v={t_v:.2f} T_t={t_t:.2f} w_vision={best[0]:.2f} "
            f"(tuned on {', '.join(set_names)})"
        )
        for name, m in zip(set_names, best[2]):
            print(f"  {name:16s} acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f} nll={m['nll']:.4f}")
        print(
            f"  gated: w_v={best_gated[0]:.2f} gamma={best_gated[1]:.1f} "
            f"clean f1={best_gated[3][0]['macro_f1']:.4f}"
        )
    return cfg


def apply_late_fusion(
    vision_probs: np.ndarray,
    text_probs: np.ndarray,
    cfg: Dict,
    gated: bool = False,
) -> np.ndarray:
    v = _apply_temperature(vision_probs, cfg["temperature_vision"])
    t = _apply_temperature(text_probs, cfg["temperature_text"])
    if gated:
        return _gated(v, t, cfg["gated"]["weight_vision"], cfg["gated"]["gamma"])
    return _weighted(v, t, cfg["weight_vision"])


def load_late_config(path: Path = LATE_CONFIG) -> Dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
