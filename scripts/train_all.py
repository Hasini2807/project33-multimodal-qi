"""Train all PBL-I models end to end.

Usage:
    python -m scripts.train_all            # reuse existing checkpoints when possible
    python -m scripts.train_all --force    # retrain everything

Outputs:
    models/vision_resnet18.pt
    models/text_vectorizer.joblib, models/text_logreg.joblib
    models/early_fusion.pt
    models/late_fusion.json
    models/training_summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.config import (
    BATCH_SIZE,
    EARLY_CKPT,
    LATE_CONFIG,
    MODELS,
    NUM_WORKERS,
    SEED,
    TEXT_MODEL,
    TEXT_VECTORIZER,
    TRAIN_CSV,
    VAL_CSV,
    VISION_CKPT,
)
from src.challenge import TUNING_KINDS, build_challenge_set
from src.data import make_loader
from src.fusion import (
    apply_late_fusion,
    fit_late_fusion,
    load_early_fusion,
    predict_early_fusion,
    train_early_fusion,
)
from src.text import fit_text_model, load_text_model, predict_proba, text_matrix
from src.utils import get_device, json_dump, seed_everything
from src.vision import load_vision_model, predict_proba as vision_proba, train_vision


def _metrics(p, y):
    pred = p.argmax(1)
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 5),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 5),
        "nll": round(float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)))), 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="retrain even if checkpoints exist")
    parser.add_argument("--skip-early", action="store_true")
    parser.add_argument("--vision-epochs", type=int, default=None)
    parser.add_argument("--early-epochs", type=int, default=None)
    parser.add_argument(
        "--no-robust-late",
        action="store_true",
        help="tune late fusion on clean validation only (the degenerate protocol)",
    )
    args = parser.parse_args()

    seed_everything(SEED)
    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    print(f"train={len(train_df)} val={len(val_df)}")

    summary = {}

    # ---------------------------------------------------------------- vision
    if VISION_CKPT.exists() and not args.force:
        print(f"loading existing vision checkpoint {VISION_CKPT}")
        vision_model = load_vision_model()
        vision_hist = json.loads((MODELS / "vision_history.json").read_text())
    else:
        kwargs = {"epochs": args.vision_epochs} if args.vision_epochs else {}
        vision_hist = train_vision(train_df, val_df, **kwargs)
        vision_model = load_vision_model()
    val_loader = make_loader(val_df, train=False, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, shuffle=False)
    v_val, y_val = vision_proba(vision_model, val_loader, get_device())
    summary["vision"] = {
        **_metrics(v_val, y_val),
        "best_epoch": vision_hist.get("best_epoch"),
        "best_val_macro_f1": vision_hist.get("best_val_macro_f1"),
    }

    # ------------------------------------------------------------------ text
    if TEXT_MODEL.exists() and TEXT_VECTORIZER.exists() and not args.force:
        print("loading existing text model")
        vectorizer, text_clf = load_text_model()
        text_meta = json.loads((MODELS / "text_meta.json").read_text())
    else:
        print("fitting text model ...")
        vectorizer, text_clf, text_meta = fit_text_model(train_df, val_df)
    t_val = predict_proba(vectorizer, text_clf, val_df["note_text"])
    summary["text"] = {**_metrics(t_val, y_val), "best_C": text_meta.get("best_C")}

    # ---------------------------------------------------------- early fusion
    if EARLY_CKPT.exists() and not args.force:
        print(f"loading existing early-fusion checkpoint {EARLY_CKPT}")
        early_model, _ = load_early_fusion()
    elif args.skip_early:
        early_model = None
    else:
        print("training early fusion ...")
        kwargs = {"epochs": args.early_epochs} if args.early_epochs else {}
        train_early_fusion(train_df, val_df, vectorizer, **kwargs)
        early_model, _ = load_early_fusion()
    if early_model is not None:
        e_val, _ = predict_early_fusion(early_model, val_df, vectorizer)
        summary["early_fusion"] = _metrics(e_val, y_val)

    # ----------------------------------------------------------- late fusion
    robust_sets = []
    if not args.no_robust_late:
        print("building degraded validation set for robustness-aware late fusion ...")
        val_challenges = build_challenge_set(val_df, kinds=TUNING_KINDS, verbose=True)
        for kind, cdf in val_challenges.items():
            vc, yc = vision_proba(
                vision_model,
                make_loader(cdf, train=False, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, shuffle=False),
                get_device(),
            )
            tc = predict_proba(vectorizer, text_clf, cdf["note_text"])
            if not np.array_equal(yc, y_val):
                raise RuntimeError(f"challenge labels for {kind} do not match validation order")
            robust_sets.append(
                {"name": f"{kind}-val", "vision_probs": vc, "text_probs": tc, "y": yc}
            )

    print("fitting late fusion on validation split ...")
    late_cfg = fit_late_fusion(v_val, t_val, y_val, extra_sets=robust_sets)
    l_val = apply_late_fusion(v_val, t_val, late_cfg)
    lg_val = apply_late_fusion(v_val, t_val, late_cfg, gated=True)
    summary["late_fusion"] = _metrics(l_val, y_val)
    summary["late_fusion_gated"] = _metrics(lg_val, y_val)
    summary["late_fusion_config"] = late_cfg

    summary["val_class_distribution"] = val_df["label"].value_counts().sort_index().to_dict()
    json_dump(summary, MODELS / "training_summary.json")

    print("\n=== validation summary ===")
    for k in ("vision", "text", "early_fusion", "late_fusion", "late_fusion_gated"):
        if k in summary:
            m = summary[k]
            print(f"{k:20s} acc={m['accuracy']:.4f}  macro-F1={m['macro_f1']:.4f}  nll={m['nll']:.4f}")


if __name__ == "__main__":
    main()
