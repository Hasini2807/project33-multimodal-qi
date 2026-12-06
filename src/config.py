"""Project-wide configuration for Project 33 — Multi-Modal Quality Inspection.

Everything that a reviewer might want to audit (paths, class order, seeds,
disposition policy) lives here so that the dataset builder, models, evaluation
and demo all agree on one source of truth.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "neu_det"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
DOCS = ROOT / "docs"
REVIEW = ROOT / "review"

for _p in (DATA_INTERIM, DATA_PROCESSED, MODELS, REPORTS, FIGURES, REVIEW):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Dataset / label space
# --------------------------------------------------------------------------
# Alphabetical order is deliberate: it is stable across CSV / model files and
# easy to defend in the viva ("class id 0 is always crazing").
CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled_in_scale",
    "scratches",
]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
ID_TO_CLASS = {i: c for c, i in CLASS_TO_ID.items()}
NUM_CLASSES = len(CLASSES)

PRETTY = {
    "crazing": "Crazing",
    "inclusion": "Inclusion",
    "patches": "Patches",
    "pitted_surface": "Pitted surface",
    "rolled_in_scale": "Rolled-in scale",
    "scratches": "Scratches",
    "pass": "Pass (no defect)",
}

# Illustrative disposition policy. NEU-DET only contains defective strip, so
# "accept" is never a valid output for this dataset; the decision is which
# defect family is present and what the plant should do next. The policy is
# documented in docs/03_dataset_datasheet.md and is *not* ground truth from the
# source dataset.
DISPOSITION = {
    "crazing": "scrap",
    "inclusion": "scrap",
    "patches": "rework",
    "pitted_surface": "scrap",
    "rolled_in_scale": "rework",
    "scratches": "hold_for_review",
    "pass": "accept",
}

# Dataset splits exactly as published by the NEU-DET-corrected mirror. We do
# not resplit: keeping the public split makes our numbers comparable with
# future work on the same mirror.
SPLITS = ("train", "val", "test")

# --------------------------------------------------------------------------
# Reproducibility / training
# --------------------------------------------------------------------------
SEED = 2026
IMG_SIZE = 160          # native images are 200x200; 160 is a good CPU/MPS trade-off
BATCH_SIZE = 32
NUM_WORKERS = 0         # macOS + MPS: keep 0 to avoid fork issues
VISION_EPOCHS = 18
VISION_LR = 3e-4
VISION_WD = 1e-4
TEXT_MAX_FEATURES_WORD = 3000
TEXT_MAX_FEATURES_CHAR = 3000
TEXT_C_GRID = (0.1, 0.3, 1.0, 3.0, 10.0)

# Dataset artefact names
PAIRED_CSV = DATA_PROCESSED / "paired_dataset.csv"
TRAIN_CSV = DATA_PROCESSED / "train.csv"
VAL_CSV = DATA_PROCESSED / "val.csv"
TEST_CSV = DATA_PROCESSED / "test.csv"
DATASET_STATS = DATA_PROCESSED / "dataset_stats.json"

# Model artefacts
VISION_CKPT = MODELS / "vision_resnet18.pt"
VISION_HISTORY = MODELS / "vision_history.json"
TEXT_VECTORIZER = MODELS / "text_vectorizer.joblib"
TEXT_MODEL = MODELS / "text_logreg.joblib"
TEXT_META = MODELS / "text_meta.json"
EARLY_CKPT = MODELS / "early_fusion.pt"
EARLY_HISTORY = MODELS / "early_fusion_history.json"
LATE_CONFIG = MODELS / "late_fusion.json"
METRICS_JSON = REPORTS / "metrics.json"
