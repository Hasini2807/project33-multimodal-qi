"""Dataset contract tests: schema, leakage, class balance, note integrity."""
from __future__ import annotations

import json

import pandas as pd

from src.config import CLASSES, DATASET_STATS, PAIRED_CSV, ROOT


def test_paired_dataset_schema_and_size():
    df = pd.read_csv(PAIRED_CSV)
    assert len(df) == 1797
    required = {
        "sample_id",
        "image_path",
        "split",
        "label",
        "defect_class",
        "disposition",
        "note_text",
        "evidence_level",
        "note_style",
        "has_typo",
        "n_words",
        "bbox_json",
        "generator",
        "human_reviewed",
        "review_status",
    }
    assert required.issubset(df.columns)
    assert df.isna().sum().sum() == 0


def test_no_split_leakage_and_unique_ids():
    df = pd.read_csv(PAIRED_CSV)
    assert df["sample_id"].is_unique
    per_source = df.groupby("source_id")["split"].nunique()
    assert int((per_source > 1).sum()) == 0
    assert set(df["split"]) == {"train", "val", "test"}


def test_class_balance_and_official_split_sizes():
    df = pd.read_csv(PAIRED_CSV)
    assert list(df["defect_class"].drop_duplicates().sort_values()) == sorted(CLASSES)
    counts = df.groupby("split").size().to_dict()
    assert counts == {"train": 1437, "val": 180, "test": 180}
    per_class = df[df["split"] == "test"].groupby("defect_class").size()
    assert set(per_class.values) == {30}


def test_notes_are_non_empty_unique_and_labelled():
    df = pd.read_csv(PAIRED_CSV)
    assert (df["note_text"].str.strip() != "").all()
    assert int(df["note_text"].duplicated().sum()) == 0
    assert set(df["evidence_level"]) <= {"explicit", "vague", "ambiguous", "misleading", "none"}
    assert set(df["note_style"]) <= {"terse", "logbook", "verbose", "chatty"}
    assert df["n_words"].between(1, 60).all()


def test_images_exist_on_disk():
    df = pd.read_csv(PAIRED_CSV)
    missing = [p for p in df["image_path"] if not (ROOT / p).exists()]
    assert missing == []


def test_recorded_validation_is_clean():
    stats = json.loads(DATASET_STATS.read_text())
    validation = stats["validation"]
    assert validation["sources_in_multiple_splits"] == 0
    assert validation["unreadable_or_wrong_size"] == []
    assert validation["exact_duplicate_groups"] == 0
    assert validation["missing_values"] == 0
    assert validation["duplicate_notes"] == 0
    assert stats["n_samples"] == 1797
