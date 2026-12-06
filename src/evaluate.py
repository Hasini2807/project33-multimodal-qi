"""Evaluation, error analysis and figures for all five PBL-I systems.

Run:
    python -m src.evaluate

Outputs
-------
reports/metrics.json                     machine-readable results
reports/metrics.md                       human-readable results summary
reports/tables/clean_metrics.csv         clean test metrics + bootstrap CIs
reports/tables/challenge_metrics.csv     degradation x model
reports/tables/per_class_f1.csv          per-class F1 on clean test
reports/tables/evidence_breakdown.csv    accuracy by note evidence level
reports/tables/disagreements.csv         vision-vs-fusion disagreement audit
reports/figures/*.png                    comparison, confusion, robustness,
                                         evidence, calibration, fusion weight
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
)

from .challenge import DEGRADATIONS, build_challenge_set
from .config import (
    BATCH_SIZE,
    CLASSES,
    DATA_PROCESSED,
    FIGURES,
    ID_TO_CLASS,
    IMG_SIZE,
    LATE_CONFIG,
    METRICS_JSON,
    MODELS,
    NUM_WORKERS,
    PRETTY,
    REPORTS,
    ROOT,
    TEST_CSV,
    VAL_CSV,
)
from .data import make_loader
from .fusion import (
    apply_late_fusion,
    load_early_fusion,
    load_late_config,
    predict_early_fusion,
)
from .text import load_text_model, predict_proba as text_proba
from .utils import get_device, json_dump
from .vision import load_vision_model
from .vision import predict_proba as vision_proba

MODEL_ORDER = ["vision", "text", "early_fusion", "late_fusion", "late_fusion_gated"]
MODEL_LABELS = {
    "vision": "Vision only (ResNet-18)",
    "text": "Text only (TF-IDF + LR)",
    "early_fusion": "Early fusion (feature concat)",
    "late_fusion": "Late fusion (weighted)",
    "late_fusion_gated": "Late fusion (confidence-gated)",
}
MODEL_COLORS = {
    "vision": "#4C72B0",
    "text": "#DD8452",
    "early_fusion": "#55A868",
    "late_fusion": "#C44E52",
    "late_fusion_gated": "#8172B3",
}
TABLES = REPORTS / "tables"


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        acc = float((pred[mask] == y[mask]).mean())
        ece += float(mask.mean()) * abs(acc - float(conf[mask].mean()))
    return ece


def classification_metrics(probs: np.ndarray, y: np.ndarray) -> Dict:
    pred = probs.argmax(axis=1)
    n = len(y)
    per_class = f1_score(y, pred, labels=list(range(len(CLASSES))), average=None, zero_division=0)
    onehot = np.zeros_like(probs)
    onehot[np.arange(n), y] = 1.0
    return {
        "n": int(n),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "nll": float(-np.mean(np.log(np.clip(probs[np.arange(n), y], 1e-12, 1.0)))),
        "brier": float(np.mean(np.sum((probs - onehot) ** 2, axis=1))),
        "ece": float(expected_calibration_error(probs, y)),
        "mean_confidence": float(probs.max(axis=1).mean()),
        "per_class_f1": {c: float(v) for c, v in zip(CLASSES, per_class)},
        "confusion": confusion_matrix(y, pred, labels=list(range(len(CLASSES)))).tolist(),
    }


def bootstrap_ci(
    probs: np.ndarray,
    y: np.ndarray,
    reference: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 2026,
) -> Dict:
    """Percentile bootstrap for accuracy / macro-F1 and, if ``reference`` is
    given, for the paired improvement over the reference model."""
    rng = np.random.default_rng(seed)
    n = len(y)
    accs, f1s = [], []
    d_accs, d_f1s = [], []
    ref_pred = reference.argmax(axis=1) if reference is not None else None
    pred = probs.argmax(axis=1)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        accs.append(accuracy_score(y[idx], pred[idx]))
        f1s.append(f1_score(y[idx], pred[idx], average="macro", zero_division=0))
        if ref_pred is not None:
            d_accs.append(accs[-1] - accuracy_score(y[idx], ref_pred[idx]))
            d_f1s.append(f1s[-1] - f1_score(y[idx], ref_pred[idx], average="macro", zero_division=0))
    out = {
        "accuracy_ci95": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
        "macro_f1_ci95": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
    }
    if reference is not None:
        out["delta_accuracy_ci95"] = [
            float(np.percentile(d_accs, 2.5)),
            float(np.percentile(d_accs, 97.5)),
        ]
        out["delta_macro_f1_ci95"] = [
            float(np.percentile(d_f1s, 2.5)),
            float(np.percentile(d_f1s, 97.5)),
        ]
    return out


# --------------------------------------------------------------------------
# Model loading and inference
# --------------------------------------------------------------------------
class Bundle:
    def __init__(self) -> None:
        self.device = get_device()
        print(f"device: {self.device}")
        self.vision = load_vision_model()
        self.vectorizer, self.text_clf = load_text_model()
        self.early, self._ = load_early_fusion()
        self.late_cfg = load_late_config()

    def predict(self, df: pd.DataFrame, with_text: bool = True) -> Dict[str, np.ndarray]:
        v_loader = make_loader(
            df, train=False, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, shuffle=False
        )
        v, y = vision_proba(self.vision, v_loader, self.device)
        e, _ = predict_early_fusion(self.early, df, self.vectorizer, batch_size=BATCH_SIZE)
        late = apply_late_fusion(v, self._text(df), self.late_cfg)
        gated = apply_late_fusion(v, self._text(df), self.late_cfg, gated=True)
        out = {
            "vision": v,
            "text": self._text(df),
            "early_fusion": e,
            "late_fusion": late,
            "late_fusion_gated": gated,
        }
        out["_y"] = y
        return out

    def _text(self, df: pd.DataFrame) -> np.ndarray:
        return text_proba(self.vectorizer, self.text_clf, df["note_text"])


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _save(fig, name: str) -> str:
    path = FIGURES / name
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return str(path.relative_to(ROOT))


def plot_model_comparison(clean: Dict[str, Dict]) -> str:
    names = MODEL_ORDER
    x = np.arange(len(names))
    acc = [clean[n]["accuracy"] for n in names]
    f1 = [clean[n]["macro_f1"] for n in names]
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    w = 0.36
    b1 = ax.bar(x - w / 2, acc, w, label="Accuracy", color="#4C72B0", alpha=0.9)
    b2 = ax.bar(x + w / 2, f1, w, label="Macro-F1", color="#DD8452", alpha=0.9)
    for bars in (b1, b2):
        for bar in bars:
            ax.annotate(
                f"{bar.get_height():.3f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[n].replace(" (", "\n(") for n in names], fontsize=9)
    ax.set_ylim(0.75, 1.03)
    ax.set_ylabel("Score")
    ax.set_title("Clean NEU-DET test split (n=180)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    return _save(fig, "model_comparison_clean.png")


def plot_confusion(clean_probs: Dict[str, np.ndarray], y: np.ndarray) -> str:
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.0))
    axes = axes.ravel()
    for ax in axes[len(MODEL_ORDER):]:
        ax.axis("off")
    for ax, name in zip(axes, MODEL_ORDER):
        cm = confusion_matrix(y, clean_probs[name].argmax(1), labels=list(range(len(CLASSES))))
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
        ax.set_title(MODEL_LABELS[name], fontsize=10, fontweight="bold")
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels([PRETTY[c] for c in CLASSES], rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels([PRETTY[c] for c in CLASSES], fontsize=7)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(
                    j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else "#222222",
                )
        ax.set_ylabel("True class", fontsize=8)
        ax.set_xlabel("Predicted class", fontsize=8)
    fig.colorbar(im, ax=axes[:5].tolist(), shrink=0.6, label="Count")
    fig.suptitle("Confusion matrices — clean test split", fontsize=13)
    return _save(fig, "confusion_matrices.png")


def plot_robustness(challenge: Dict[str, Dict[str, Dict]]) -> str:
    kinds = ["clean"] + list(DEGRADATIONS)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    x = np.arange(len(kinds))
    width = 0.15
    for i, name in enumerate(MODEL_ORDER):
        vals = [challenge["clean"][name]["accuracy"]] + [
            challenge[k][name]["accuracy"] for k in DEGRADATIONS
        ]
        ax.bar(x + (i - 2) * width, vals, width, label=MODEL_LABELS[name], color=MODEL_COLORS[name])
    ax.set_xticks(x)
    ax.set_xticklabels(
        ["clean"] + [DEGRADATIONS[k]["label"] for k in DEGRADATIONS], rotation=22, ha="right", fontsize=8.5
    )
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Robustness to image-quality degradation (text notes unchanged)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.5, ncol=3, loc="lower left")
    return _save(fig, "challenge_robustness.png")


def plot_evidence(evidence: pd.DataFrame) -> str:
    order = ["explicit", "vague", "ambiguous", "misleading", "none"]
    evidence = evidence[evidence["evidence_level"].isin(order)]
    models = ["text", "early_fusion", "late_fusion"]
    x = np.arange(len(order))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    for i, m in enumerate(models):
        sub = evidence[evidence["model"] == m].set_index("evidence_level").reindex(order)
        ax.bar(x + (i - 1) * width, sub["accuracy"], width, label=MODEL_LABELS[m], color=MODEL_COLORS[m])
        for xi, v in zip(x + (i - 1) * width, sub["accuracy"]):
            if not np.isnan(v):
                ax.annotate(f"{v:.2f}", (xi, v), ha="center", va="bottom", fontsize=7)
    counts = evidence[evidence["model"] == models[0]].set_index("evidence_level").reindex(order)["n"]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{e}\n(n={int(c)})" for e, c in zip(order, counts)], fontsize=9)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Accuracy by inspection-note evidence level (clean test)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    return _save(fig, "evidence_breakdown.png")


def plot_calibration(clean_probs: Dict[str, np.ndarray], y: np.ndarray) -> str:
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], "--", color="#999999", label="Perfect")
    for name in ["vision", "text", "early_fusion", "late_fusion"]:
        probs = clean_probs[name]
        conf = probs.max(1)
        pred = probs.argmax(1)
        bins = np.linspace(0, 1, 11)
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (conf > lo) & (conf <= hi)
            if mask.sum() > 0:
                xs.append(float(conf[mask].mean()))
                ys.append(float((pred[mask] == y[mask]).mean()))
        ax.plot(xs, ys, marker="o", ms=4, label=f"{MODEL_LABELS[name]} (ECE={expected_calibration_error(probs, y):.3f})", color=MODEL_COLORS[name])
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Reliability diagram — clean test")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25)
    return _save(fig, "calibration.png")


def plot_weight_curve(cfg: Dict) -> str:
    curve = pd.DataFrame(cfg.get("weight_curve", []))
    if curve.empty:
        return ""
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.plot(curve["weight_vision"], curve["clean_macro_f1"], label="Clean val macro-F1", color="#4C72B0")
    ax.plot(curve["weight_vision"], curve["mean_macro_f1"], label="Mean over clean + degraded val", color="#C44E52")
    chosen = cfg["weight_vision"]
    ax.axvline(chosen, ls="--", color="#333333", lw=1)
    ax.annotate(f"chosen w={chosen:.2f}", (chosen, 0.965), rotation=90, fontsize=8, ha="right", va="top")
    ax.set_xlabel("w_vision  (w_text = 1 - w_vision)")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Late-fusion weight selection (no test data used)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    return _save(fig, "late_fusion_weight.png")


# --------------------------------------------------------------------------
# Analyses
# --------------------------------------------------------------------------
def evidence_breakdown(
    test_df: pd.DataFrame, probs: Dict[str, np.ndarray], y: np.ndarray
) -> pd.DataFrame:
    rows = []
    for level in ["explicit", "vague", "ambiguous", "misleading", "none"]:
        mask = (test_df["evidence_level"] == level).to_numpy()
        if mask.sum() == 0:
            continue
        for name in MODEL_ORDER:
            pred = probs[name].argmax(1)
            rows.append(
                {
                    "evidence_level": level,
                    "model": name,
                    "n": int(mask.sum()),
                    "accuracy": float((pred[mask] == y[mask]).mean()),
                    "macro_f1": float(
                        f1_score(y[mask], pred[mask], average="macro", zero_division=0)
                    ),
                }
            )
    return pd.DataFrame(rows)


def disagreement_analysis(
    test_df: pd.DataFrame,
    probs: Dict[str, np.ndarray],
    y: np.ndarray,
    top: int = 60,
) -> Tuple[pd.DataFrame, Dict]:
    v_pred = probs["vision"].argmax(1)
    l_pred = probs["late_fusion"].argmax(1)
    g_pred = probs["late_fusion_gated"].argmax(1)
    vision_wrong = v_pred != y
    late_right = l_pred == y
    late_wrong = l_pred != y
    vision_right = v_pred == y

    categories = {
        "vision_wrong_fusion_right": int((vision_wrong & late_right).sum()),
        "vision_right_fusion_wrong": int((vision_right & late_wrong).sum()),
        "both_wrong": int((vision_wrong & late_wrong).sum()),
        "both_right": int((vision_right & late_right).sum()),
        "gated_recovers_over_weighted": int(((l_pred != y) & (g_pred == y)).sum()),
    }
    mask = vision_wrong | late_wrong
    sub = test_df[mask].copy()
    sub["true_class"] = [ID_TO_CLASS[int(i)] for i in y[mask]]
    sub["vision_pred"] = [ID_TO_CLASS[int(i)] for i in v_pred[mask]]
    sub["late_pred"] = [ID_TO_CLASS[int(i)] for i in l_pred[mask]]
    sub["gated_pred"] = [ID_TO_CLASS[int(i)] for i in g_pred[mask]]
    sub["vision_conf"] = probs["vision"][mask].max(1)
    sub["text_conf"] = probs["text"][mask].max(1)
    sub["late_conf"] = probs["late_fusion"][mask].max(1)
    sub["vision_correct"] = (v_pred[mask] == y[mask])
    sub["late_correct"] = (l_pred[mask] == y[mask])
    sub["category"] = np.where(
        vision_wrong[mask] & late_right[mask],
        "vision_wrong_fusion_right",
        np.where(vision_right[mask] & late_wrong[mask], "vision_right_fusion_wrong", "both_wrong"),
    )
    cols = [
        "sample_id", "degradation", "evidence_level", "true_class", "vision_pred", "late_pred",
        "gated_pred", "vision_conf", "text_conf", "late_conf", "category", "note_text",
    ]
    available = [c for c in cols if c in sub.columns]
    sub = sub[available].sort_values(["category", "late_conf"]).head(top)
    return sub, categories


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    test_df = pd.read_csv(TEST_CSV)
    val_df = pd.read_csv(VAL_CSV)
    y = test_df["label"].to_numpy()
    print(f"test n={len(test_df)}  val n={len(val_df)}")

    bundle = Bundle()
    clean = bundle.predict(test_df)
    clean.pop("_y")

    clean_metrics = {name: classification_metrics(clean[name], y) for name in MODEL_ORDER}
    for name in MODEL_ORDER:
        ref = clean["vision"] if name != "vision" else None
        clean_metrics[name]["bootstrap"] = bootstrap_ci(clean[name], y, reference=ref)
    clean_metrics["vision"]["bootstrap"]["delta_accuracy_ci95"] = [0.0, 0.0]
    clean_metrics["vision"]["bootstrap"]["delta_macro_f1_ci95"] = [0.0, 0.0]

    print("building test challenge set ...")
    challenge_sets = build_challenge_set(test_df, verbose=True)

    challenge: Dict[str, Dict[str, Dict]] = {"clean": clean_metrics}
    for kind, df in challenge_sets.items():
        probs = bundle.predict(df)
        y_k = probs.pop("_y")
        challenge[kind] = {
            name: classification_metrics(probs[name], y_k) for name in MODEL_ORDER
        }
        print(
            f"  {kind:14s} vision {challenge[kind]['vision']['accuracy']:.3f} "
            f"| text {challenge[kind]['text']['accuracy']:.3f} "
            f"| early {challenge[kind]['early_fusion']['accuracy']:.3f} "
            f"| late {challenge[kind]['late_fusion']['accuracy']:.3f} "
            f"| gated {challenge[kind]['late_fusion_gated']['accuracy']:.3f}"
        )

    # ---------------------------------------------------------------- tables
    rows = []
    for name in MODEL_ORDER:
        m = clean_metrics[name]
        b = m["bootstrap"]
        rows.append(
            {
                "model": name,
                "label": MODEL_LABELS[name],
                "accuracy": round(m["accuracy"], 5),
                "acc_ci_low": round(b["accuracy_ci95"][0], 5),
                "acc_ci_high": round(b["accuracy_ci95"][1], 5),
                "macro_f1": round(m["macro_f1"], 5),
                "f1_ci_low": round(b["macro_f1_ci95"][0], 5),
                "f1_ci_high": round(b["macro_f1_ci95"][1], 5),
                "delta_acc_vs_vision": round(m["accuracy"] - clean_metrics["vision"]["accuracy"], 5),
                "delta_acc_ci_low": round(b.get("delta_accuracy_ci95", [0, 0])[0], 5),
                "delta_acc_ci_high": round(b.get("delta_accuracy_ci95", [0, 0])[1], 5),
                "nll": round(m["nll"], 5),
                "brier": round(m["brier"], 5),
                "ece": round(m["ece"], 5),
                "mean_confidence": round(m["mean_confidence"], 5),
            }
        )
    clean_df = pd.DataFrame(rows)
    clean_df.to_csv(TABLES / "clean_metrics.csv", index=False)

    per_class_rows = []
    for name in MODEL_ORDER:
        row = {"model": name}
        row.update({PRETTY[c]: round(v, 4) for c, v in clean_metrics[name]["per_class_f1"].items()})
        per_class_rows.append(row)
    per_class = pd.DataFrame(per_class_rows)
    per_class.to_csv(TABLES / "per_class_f1.csv", index=False)

    chal_rows = []
    for kind, metrics in challenge.items():
        for name in MODEL_ORDER:
            m = metrics[name]
            chal_rows.append(
                {
                    "degradation": kind,
                    "model": name,
                    "accuracy": round(m["accuracy"], 5),
                    "macro_f1": round(m["macro_f1"], 5),
                    "nll": round(m["nll"], 5),
                    "delta_acc_vs_vision": round(m["accuracy"] - metrics["vision"]["accuracy"], 5),
                }
            )
    chal_df = pd.DataFrame(chal_rows)
    chal_df.to_csv(TABLES / "challenge_metrics.csv", index=False)

    ev_df = evidence_breakdown(test_df, clean, y)
    ev_df.to_csv(TABLES / "evidence_breakdown.csv", index=False)

    dis_df, dis_summary = disagreement_analysis(test_df, clean, y)
    dis_df.to_csv(TABLES / "disagreements.csv", index=False)

    # --------------------------------------------------------------- figures
    figures = {
        "model_comparison": plot_model_comparison(clean_metrics),
        "confusion_matrices": plot_confusion(clean, y),
        "challenge_robustness": plot_robustness(challenge),
        "evidence_breakdown": plot_evidence(ev_df),
        "calibration": plot_calibration(clean, y),
        "late_fusion_weight": plot_weight_curve(bundle.late_cfg),
    }

    # -------------------------------------------------------------- summary
    late_cfg = bundle.late_cfg
    summary = {
        "n_test": int(len(test_df)),
        "n_val": int(len(val_df)),
        "classes": CLASSES,
        "late_fusion_config": {
            k: late_cfg[k] for k in ("temperature_vision", "temperature_text", "weight_vision",
                                     "weight_text", "selection_rule", "tuning_sets")
            if k in late_cfg
        },
        "clean": {name: clean_metrics[name] for name in MODEL_ORDER},
        "challenge": {
            kind: {name: m for name, m in metrics.items()} for kind, metrics in challenge.items()
        },
        "challenge_gain_late_vs_vision": {
            kind: round(challenge[kind]["late_fusion"]["accuracy"] - challenge[kind]["vision"]["accuracy"], 5)
            for kind in challenge
        },
        "evidence": ev_df.to_dict(orient="records"),
        "disagreement_summary": dis_summary,
        "figures": figures,
        "tables": {
            "clean": str((TABLES / "clean_metrics.csv").relative_to(ROOT)),
            "challenge": str((TABLES / "challenge_metrics.csv").relative_to(ROOT)),
            "per_class": str((TABLES / "per_class_f1.csv").relative_to(ROOT)),
            "evidence": str((TABLES / "evidence_breakdown.csv").relative_to(ROOT)),
            "disagreements": str((TABLES / "disagreements.csv").relative_to(ROOT)),
        },
    }
    json_dump(summary, METRICS_JSON)

    # human-readable markdown
    lines = []
    lines.append("# PBL-I Evaluation Results\n")
    lines.append(f"Test split: **{len(test_df)} images**, 30 per class. Bootstrap CIs: 1,000 resamples.\n")
    lines.append("## Clean test split\n")
    lines.append("| Model | Accuracy | 95% CI | Macro-F1 | Delta acc vs vision | NLL | ECE |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in clean_df.iterrows():
        lines.append(
            f"| {r['label']} | {r['accuracy']:.4f} | [{r['acc_ci_low']:.3f}, {r['acc_ci_high']:.3f}] | "
            f"{r['macro_f1']:.4f} | {r['delta_acc_vs_vision']:+.4f} | {r['nll']:.4f} | {r['ece']:.4f} |"
        )
    lines.append("\n## Degradation challenge set\n")
    lines.append("| Condition | Vision | Text | Early fusion | Late fusion | Gated late |")
    lines.append("|---|---|---|---|---|---|")
    for kind in challenge:
        row = [DEGRADATIONS[kind]["label"] if kind in DEGRADATIONS else kind]
        for name in ["vision", "text", "early_fusion", "late_fusion", "late_fusion_gated"]:
            row.append(f"{challenge[kind][name]['accuracy']:.3f}")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("\n## Per-class F1 (clean)\n")
    lines.append(per_class.to_markdown(index=False))
    lines.append("\n## Accuracy by note evidence level (clean)\n")
    ev_wide = ev_df.pivot(index="evidence_level", columns="model", values="accuracy")[MODEL_ORDER]
    ev_wide = ev_wide.round(4)
    ev_wide.insert(0, "n", ev_df.groupby("evidence_level")["n"].first())
    lines.append(ev_wide.reset_index().to_markdown(index=False))
    lines.append("\n## Disagreement audit (clean)\n")
    for k, v in dis_summary.items():
        lines.append(f"- `{k}`: {v}")
    lines.append("\n## Late fusion selection\n")
    lines.append(
        f"- w_vision = **{late_cfg['weight_vision']:.2f}**, w_text = **{late_cfg['weight_text']:.2f}**\n"
        f"- Temperature (vision) = {late_cfg['temperature_vision']:.2f}, "
        f"temperature (text) = {late_cfg['temperature_text']:.2f}\n"
        f"- Tuned on: {', '.join(late_cfg.get('tuning_sets', ['clean-val']))}\n"
        f"- Rule: {late_cfg.get('selection_rule', 'clean validation macro-F1 only')}\n"
    )
    (REPORTS / "metrics.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n=== clean test ===")
    print(clean_df[["model", "accuracy", "macro_f1", "nll", "ece"]].to_string(index=False))
    print("\n=== late fusion gain vs vision (accuracy) ===")
    for kind, gain in summary["challenge_gain_late_vs_vision"].items():
        print(f"  {kind:14s} {gain:+.4f}")
    print(f"\nwrote {METRICS_JSON}")
    print(f"wrote {REPORTS / 'metrics.md'}")


if __name__ == "__main__":
    main()
