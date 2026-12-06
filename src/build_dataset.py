"""Build the paired image + inspection-note dataset for Project 33.

Run:
    python -m src.build_dataset

Outputs
-------
data/processed/paired_dataset.csv      one row per image, with synthetic note
data/processed/{train,val,test}.csv    split files
data/processed/dataset_stats.json      auditable statistics
data/processed/dataset_manifest.json   provenance + hashes
reports/figures/dataset_gallery.png    visual sanity check
review/review_sheet.csv                stratified note-review sheet
"""
from __future__ import annotations

import hashlib
import json
import random
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .config import (
    CLASS_TO_ID,
    CLASSES,
    DATA_PROCESSED,
    DATASET_STATS,
    DISPOSITION,
    FIGURES,
    PAIRED_CSV,
    PRETTY,
    REVIEW,
    ROOT,
    SEED,
    SPLITS,
    TEST_CSV,
    TRAIN_CSV,
    VAL_CSV,
)
from .neu_det import class_from_id, image_path, read_boxes, read_split, union_box
from .notes import GENERATOR_VERSION, generate_note
from .utils import json_dump, seed_everything


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_rows() -> pd.DataFrame:
    rows = []
    for split in SPLITS:
        ids = read_split(split)
        for sid in ids:
            cls = class_from_id(sid)
            if cls not in CLASS_TO_ID:
                raise ValueError(f"unknown class {cls!r} for {sid}")
            img = image_path(sid, split)
            if not img.exists():
                raise FileNotFoundError(img)
            boxes = read_boxes(sid)
            bbox = union_box(boxes)
            spec = generate_note(
                sample_id=sid,
                defect_class=cls,
                bbox=bbox,
                seed=SEED,
            )
            rows.append(
                {
                    "sample_id": sid,
                    "image_path": str(img.relative_to(ROOT)),
                    "source_id": sid,
                    "split": split,
                    "label": CLASS_TO_ID[cls],
                    "defect_class": cls,
                    "disposition": DISPOSITION[cls],
                    "note_text": spec.text,
                    "evidence_level": spec.evidence_level,
                    "note_style": spec.style,
                    "has_typo": int(spec.has_typo),
                    "n_words": spec.n_words,
                    "bbox_json": json.dumps(bbox),
                    "generator": GENERATOR_VERSION,
                    "human_reviewed": 0,
                    "review_status": "pending",
                }
            )
    df = pd.DataFrame(rows)
    # Stable order: split, class, sample id. Makes diffs/readability easier.
    df["_split_order"] = df["split"].map({s: i for i, s in enumerate(SPLITS)})
    df = df.sort_values(["_split_order", "label", "sample_id"]).drop(columns=["_split_order"])
    return df.reset_index(drop=True)


def validate(df: pd.DataFrame) -> dict:
    report = {}
    # Split leakage: a source image must appear in exactly one split.
    per_source = df.groupby("source_id")["split"].nunique()
    report["sources_in_multiple_splits"] = int((per_source > 1).sum())

    # Every image readable, 200x200, RGB/greyscale.
    bad = []
    sizes = Counter()
    for p in df["image_path"]:
        try:
            with Image.open(ROOT / p) as im:
                sizes[im.size] += 1
                if im.size != (200, 200):
                    bad.append(p)
        except Exception as exc:  # pragma: no cover - defensive
            bad.append(f"{p}: {exc}")
    report["unreadable_or_wrong_size"] = bad
    report["image_sizes"] = {str(k): v for k, v in sizes.items()}

    # Duplicate images by md5 (the mirror already removed known duplicates,
    # this is our independent check).
    hashes = defaultdict(list)
    for p in df["image_path"]:
        hashes[_md5(ROOT / p)].append(p)
    dupes = {h: ps for h, ps in hashes.items() if len(ps) > 1}
    report["exact_duplicate_groups"] = len(dupes)

    # Notes present / unique enough.
    report["empty_notes"] = int((df["note_text"].str.strip() == "").sum())
    report["duplicate_notes"] = int(df["note_text"].duplicated().sum())
    report["missing_values"] = int(df.isna().sum().sum())
    return report


def compute_stats(df: pd.DataFrame) -> dict:
    stats = {
        "n_samples": int(len(df)),
        "classes": CLASSES,
        "splits": {},
        "evidence_levels": {},
        "note_length_words": {},
        "typo_rate": float(df["has_typo"].mean()),
        "duplicate_note_rate": float(df["note_text"].duplicated().mean()),
        "generator": GENERATOR_VERSION,
    }
    for split in SPLITS:
        sub = df[df["split"] == split]
        stats["splits"][split] = {
            "n": int(len(sub)),
            "class_counts": {c: int((sub["defect_class"] == c).sum()) for c in CLASSES},
            "evidence_counts": sub["evidence_level"].value_counts().to_dict(),
        }
    stats["classes_overall"] = {c: int((df["defect_class"] == c).sum()) for c in CLASSES}
    stats["evidence_levels"] = df["evidence_level"].value_counts().to_dict()
    stats["note_length_words"] = {
        "mean": round(float(df["n_words"].mean()), 2),
        "median": float(df["n_words"].median()),
        "min": int(df["n_words"].min()),
        "max": int(df["n_words"].max()),
    }
    stats["dispositions"] = df["disposition"].value_counts().to_dict()
    return stats


def make_gallery(df: pd.DataFrame, path: Path, per_class: int = 2) -> None:
    rng = random.Random(SEED)
    chosen = []
    for cls in CLASSES:
        sub = df[(df["defect_class"] == cls) & (df["split"] == "train")]
        chosen.extend(sub.sample(n=min(per_class, len(sub)), random_state=rng.randint(0, 10**6)).to_dict("records"))
    n = len(chosen)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4.6 * rows))
    axes = axes.ravel()
    for ax in axes:
        ax.axis("off")
    for ax, rec in zip(axes, chosen):
        im = Image.open(ROOT / rec["image_path"]).convert("RGB")
        ax.imshow(im, cmap="gray")
        ax.axis("off")
        title = f"{PRETTY[rec['defect_class']]}  |  {rec['evidence_level']} evidence"
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
        note = "\n".join(
            textwrap.wrap(rec["note_text"], width=62)
        )
        ax.text(
            0.0,
            -0.03,
            note,
            transform=ax.transAxes,
            fontsize=8.2,
            va="top",
            ha="left",
            family="monospace",
            color="#333333",
        )
    fig.suptitle("Paired dataset: NEU-DET image + synthesised inspection note", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_review_sheet(df: pd.DataFrame, path: Path, n: int = 80) -> None:
    """Stratified review sheet: 80 notes across class x evidence."""
    rng = random.Random(SEED + 1)
    picks = []
    for cls in CLASSES:
        for ev in ["explicit", "vague", "ambiguous", "misleading", "none"]:
            sub = df[(df["defect_class"] == cls) & (df["evidence_level"] == ev)]
            if len(sub) == 0:
                continue
            picks.append(sub.sample(n=min(2, len(sub)), random_state=rng.randint(0, 10**6)))
    sheet = pd.concat(picks).drop_duplicates("sample_id").head(n).copy()
    sheet["review_status"] = "pending"
    sheet["reviewer_comment"] = ""
    sheet = sheet[
        [
            "sample_id",
            "image_path",
            "defect_class",
            "evidence_level",
            "note_text",
            "review_status",
            "reviewer_comment",
        ]
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(path, index=False)


def main() -> None:
    seed_everything(SEED)
    print("building paired dataset ...")
    df = build_rows()
    validation = validate(df)

    # Keep split files small and self-describing.
    df.to_csv(PAIRED_CSV, index=False)
    for split, path in zip(SPLITS, (TRAIN_CSV, VAL_CSV, TEST_CSV)):
        df[df["split"] == split].to_csv(path, index=False)

    stats = compute_stats(df)
    stats["validation"] = validation
    json_dump(stats, DATASET_STATS)

    manifest = {
        "dataset": "NEU-DET (Hot-Rolled Steel Strip Surface Defects)",
        "upstream": "https://huggingface.co/datasets/KeenForgeAI/NEU-DET-corrected",
        "original": "Northeastern University, Song & Yan (2013)",
        "n_images": int(len(df)),
        "splits": {s: int((df["split"] == s).sum()) for s in SPLITS},
        "note_generator": GENERATOR_VERSION,
        "seed": SEED,
        "csv_md5": _md5(PAIRED_CSV),
        "columns": list(df.columns),
    }
    json_dump(manifest, DATA_PROCESSED / "dataset_manifest.json")

    make_gallery(df, FIGURES / "dataset_gallery.png")
    make_review_sheet(df, REVIEW / "review_sheet.csv")

    print(json.dumps(stats, indent=2)[:2500])
    print(f"\nwrote {PAIRED_CSV} ({len(df)} rows)")
    print(f"validation: {json.dumps(validation, indent=2)}")


if __name__ == "__main__":
    main()
