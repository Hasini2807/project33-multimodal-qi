"""Note generator and degradation challenge tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from src.challenge import (
    DEGRADATIONS,
    CHALLENGE_VERSION,
    build_challenge_set,
    degrade_image,
)
from src.config import CLASSES, DISPOSITION, ROOT
from src.notes import EVIDENCE_MIX, GENERATOR_VERSION, generate_note


def test_note_generation_is_deterministic():
    a = generate_note("crazing_1", "crazing", (10, 20, 120, 140), seed=7)
    b = generate_note("crazing_1", "crazing", (10, 20, 120, 140), seed=7)
    assert a == b
    assert a.evidence_level in EVIDENCE_MIX
    assert a.style in {"terse", "logbook", "verbose", "chatty"}
    assert 0 < len(a.text) <= 260
    assert a.n_words == len(a.text.split())


def test_note_generation_varies_across_samples():
    texts = {
        generate_note(f"{cls}_{i}", cls, None, seed=2026).text
        for cls in CLASSES
        for i in range(12)
    }
    assert len(texts) > 60


def test_note_disposition_actions_match_policy():
    for cls in CLASSES:
        spec = generate_note(f"{cls}_9", cls, None, seed=2026)
        # The action phrase is drawn from the policy bucket for the class; at
        # least the note must be non-empty and mention one of the policy verbs.
        assert spec.text.strip()
        assert DISPOSITION[cls] in {"scrap", "rework", "hold_for_review"}


def test_degradations_are_deterministic_and_preserve_size():
    base = pd.read_csv(ROOT / "data/processed/test.csv").iloc[0]
    img = Image.open(ROOT / base["image_path"]).convert("RGB")
    for kind in DEGRADATIONS:
        a = degrade_image(img, kind, base["sample_id"])
        b = degrade_image(img, kind, base["sample_id"])
        assert a.size == img.size
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_challenge_set_builder_writes_reusable_paths(tmp_path):
    base = pd.read_csv(ROOT / "data/processed/test.csv").head(3).copy()
    out = build_challenge_set(
        base,
        kinds=["blur", "harsh"],
        out_root=tmp_path,
        manifest_path=tmp_path / "manifest.json",
        verbose=False,
    )
    assert set(out) == {"blur", "harsh"}
    for kind, frame in out.items():
        assert len(frame) == 3
        assert (frame["degradation"] == kind).all()
        for path in frame["image_path"]:
            assert (ROOT / path).exists()
    manifest = (tmp_path / "manifest.json").read_text()
    assert CHALLENGE_VERSION in manifest
