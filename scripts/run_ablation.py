"""Low-data ablation: does the note still help when image labels are scarce?

Motivation
----------
The clean-image results are saturated, so a reviewer can reasonably ask "is the
text branch doing anything, or is ResNet-18 just very good?". The degradation
challenge answers that for *image quality*. This script answers the same
question for *label scarcity*: retrain vision-only, text-only, early fusion and
late fusion using only 10% / 25% / 100% of the training images and compare them
on the clean and harsh test sets.

Only the ablation checkpoints are written to ``models/ablation``; the final
PBL-I models are never overwritten.

Run:
    python -m scripts.run_ablation
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.challenge import build_challenge_set
from src.config import (
    BATCH_SIZE,
    FIGURES,
    MODELS,
    NUM_WORKERS,
    PRETTY,
    REPORTS,
    ROOT,
    SEED,
    TEST_CSV,
    TRAIN_CSV,
    VAL_CSV,
)
from src.data import make_loader
from src.fusion import (
    apply_late_fusion,
    fit_late_fusion,
    load_early_fusion,
    predict_early_fusion,
    train_early_fusion,
)
from src.text import fit_text_model, predict_proba as text_proba
from src.utils import get_device, json_dump, seed_everything
from src.vision import load_vision_model, train_vision
from src.vision import predict_proba as vision_proba

ABLATION_DIR = MODELS / "ablation"


def stratified_subset(df: pd.DataFrame, fraction: float, seed: int = SEED) -> pd.DataFrame:
    if fraction >= 1.0:
        return df.copy()
    parts = [
        sub.sample(n=max(6, int(round(len(sub) * fraction))), random_state=seed)
        for _, sub in df.groupby("label", sort=True)
    ]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def metrics(probs: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score

    pred = probs.argmax(1)
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 5),
        "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 5),
    }


def run_fraction(
    fraction: float,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    clean_test: pd.DataFrame,
    harsh_test: pd.DataFrame,
    val_harsh: pd.DataFrame,
    epochs: int,
    seed: int,
) -> List[Dict]:
    subset = stratified_subset(train_df, fraction, seed)
    tag = f"frac{int(round(fraction * 100)):03d}"
    ckpt = ABLATION_DIR / f"{tag}_vision.pt"
    hist = ABLATION_DIR / f"{tag}_vision_history.json"
    early_ckpt = ABLATION_DIR / f"{tag}_early.pt"
    early_hist = ABLATION_DIR / f"{tag}_early_history.json"
    print(f"\n=== fraction {fraction:.2f} ({len(subset)} train images) ===")

    # ------------------------------------------------------------------ vision
    train_vision(
        subset,
        val_df,
        epochs=epochs,
        seed=seed,
        checkpoint=ckpt,
        history_path=hist,
        verbose=False,
    )
    from src.vision import build_vision_model  # local import keeps startup light

    import torch

    device = get_device()
    payload = torch.load(ckpt, map_location=device)
    vision = build_vision_model(pretrained=False)
    vision.load_state_dict(payload["state_dict"])
    vision.to(device).eval()

    def vision_probs(df):
        loader = make_loader(df, train=False, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, shuffle=False)
        return vision_proba(vision, loader, device)[0]

    v_test = vision_probs(clean_test)
    v_harsh = vision_probs(harsh_test)
    v_val = vision_probs(val_df)
    v_val_harsh = vision_probs(val_harsh)

    # -------------------------------------------------------------------- text
    vectorizer, text_clf, text_meta = fit_text_model(subset, val_df, save=False, verbose=False)
    t_test = text_proba(vectorizer, text_clf, clean_test["note_text"])
    t_val = text_proba(vectorizer, text_clf, val_df["note_text"])

    # ------------------------------------------------------------ early fusion
    train_early_fusion(
        subset,
        val_df,
        vectorizer,
        epochs=epochs,
        seed=seed,
        checkpoint=early_ckpt,
        history_path=early_hist,
        verbose=False,
    )
    early, _ = load_early_fusion(early_ckpt, device=device)
    e_test, y_test = predict_early_fusion(early, clean_test, vectorizer)
    e_harsh, _ = predict_early_fusion(early, harsh_test, vectorizer)

    # ------------------------------------------------------------- late fusion
    cfg = fit_late_fusion(
        v_val,
        t_val,
        val_df["label"].to_numpy(),
        extra_sets=[
            {
                "name": "harsh-val",
                "vision_probs": v_val_harsh,
                "text_probs": t_val,
                "y": val_df["label"].to_numpy(),
            }
        ],
        save=False,
        verbose=False,
    )
    l_test = apply_late_fusion(v_test, t_test, cfg)
    l_harsh = apply_late_fusion(v_harsh, t_test, cfg)

    rows = []
    for name, clean_p, harsh_p in [
        ("vision", v_test, v_harsh),
        ("text", t_test, t_test),
        ("early_fusion", e_test, e_harsh),
        ("late_fusion", l_test, l_harsh),
    ]:
        mc = metrics(clean_p, y_test)
        mh = metrics(harsh_p, harsh_test["label"].to_numpy())
        rows.append(
            {
                "fraction": fraction,
                "n_train_images": int(len(subset)),
                "model": name,
                "clean_accuracy": mc["accuracy"],
                "clean_macro_f1": mc["macro_f1"],
                "harsh_accuracy": mh["accuracy"],
                "harsh_macro_f1": mh["macro_f1"],
                "late_weight_vision": round(float(cfg["weight_vision"]), 3),
                "text_best_C": text_meta.get("best_C"),
            }
        )
        print(
            f"  {name:14s} clean acc={mc['accuracy']:.4f} f1={mc['macro_f1']:.4f} "
            f"| harsh acc={mh['accuracy']:.4f} f1={mh['macro_f1']:.4f}"
        )
    return rows


def plot_ablation(df: pd.DataFrame) -> str:
    models = ["vision", "text", "early_fusion", "late_fusion"]
    colors = {
        "vision": "#4C72B0",
        "text": "#DD8452",
        "early_fusion": "#55A868",
        "late_fusion": "#C44E52",
    }
    labels = {
        "vision": "Vision only",
        "text": "Text only",
        "early_fusion": "Early fusion",
        "late_fusion": "Late fusion",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    for ax, metric in zip(axes, ["clean_accuracy", "harsh_accuracy"]):
        for model in models:
            sub = df[df["model"] == model].sort_values("fraction")
            ax.plot(
                sub["fraction"] * 100,
                sub[metric],
                marker="o",
                label=labels[model],
                color=colors[model],
            )
            for x, y in zip(sub["fraction"] * 100, sub[metric]):
                ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 7), fontsize=7, ha="center")
        ax.set_xlabel("Share of training images used (%)")
        ax.set_xticks([10, 25, 100])
        ax.set_title("Clean test" if metric == "clean_accuracy" else "Harsh degradation test")
        ax.grid(alpha=0.25)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(fontsize=8)
    fig.suptitle("Low-data ablation: value of the inspection note under label scarcity", fontsize=12)
    fig.tight_layout()
    path = FIGURES / "ablation_lowdata.png"
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return str(path.relative_to(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.10, 0.25])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    ABLATION_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)
    harsh = build_challenge_set(test_df, kinds=["harsh"], verbose=False)["harsh"]
    val_harsh = build_challenge_set(val_df, kinds=["harsh"], verbose=False)["harsh"]

    rows: List[Dict] = []
    for frac in args.fractions:
        rows.extend(
            run_fraction(
                frac, train_df, val_df, test_df, harsh, val_harsh, args.epochs, args.seed
            )
        )

    # 100% reference: reuse the final trained models and published metrics.
    metrics_path = REPORTS / "metrics.json"
    if metrics_path.exists():
        published = json.loads(metrics_path.read_text())
        for name in ["vision", "text", "early_fusion", "late_fusion"]:
            m_clean = published["clean"][name]
            m_harsh = published["challenge"]["harsh"][name]
            rows.append(
                {
                    "fraction": 1.0,
                    "n_train_images": int(len(train_df)),
                    "model": name,
                    "clean_accuracy": round(m_clean["accuracy"], 5),
                    "clean_macro_f1": round(m_clean["macro_f1"], 5),
                    "harsh_accuracy": round(m_harsh["accuracy"], 5),
                    "harsh_macro_f1": round(m_harsh["macro_f1"], 5),
                    "late_weight_vision": published["late_fusion_config"]["weight_vision"],
                    "text_best_C": None,
                }
            )

    df = pd.DataFrame(rows).sort_values(["fraction", "model"]).reset_index(drop=True)
    out_csv = REPORTS / "tables" / "ablation_lowdata.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    fig = plot_ablation(df)
    json_dump(
        {
            "note": "100% row reuses the final trained models; 10%/25% rows are separately retrained.",
            "epochs": args.epochs,
            "seed": args.seed,
            "table": str(out_csv.relative_to(ROOT)),
            "figure": fig,
        },
        REPORTS / "ablation.json",
    )
    print(f"\nwrote {out_csv}")
    print(f"wrote {fig}")


if __name__ == "__main__":
    main()
