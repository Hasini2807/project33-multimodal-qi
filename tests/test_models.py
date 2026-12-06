"""Model artefact and fusion-math tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import CLASSES, ROOT, TEST_CSV
from src.data import make_loader
from src.explain import GradCAM, overlay_cam, text_contributions
from src.fusion import (
    _apply_temperature,
    apply_late_fusion,
    load_early_fusion,
    load_late_config,
    predict_early_fusion,
)
from src.text import load_text_model, predict_proba as text_proba
from src.utils import get_device
from src.vision import build_vision_model, load_vision_model
from src.vision import predict_proba as vision_proba


ROOT_IMAGE = ROOT / pd.read_csv(TEST_CSV).iloc[0]["image_path"]


@pytest.fixture(scope="module")
def test_frame():
    return pd.read_csv(TEST_CSV).head(8)


@pytest.fixture(scope="module")
def artifacts():
    return {
        "vision": load_vision_model(),
        "vectorizer": load_text_model()[0],
        "text_clf": load_text_model()[1],
        "early": load_early_fusion()[0],
        "late": load_late_config(),
        "device": get_device(),
    }


def test_vision_checkpoint_predicts_valid_distribution(test_frame, artifacts):
    loader = make_loader(test_frame, train=False, batch_size=8, num_workers=0, shuffle=False)
    probs, y = vision_proba(artifacts["vision"], loader, artifacts["device"])
    assert probs.shape == (len(test_frame), len(CLASSES))
    np.testing.assert_allclose(probs.sum(1), 1.0, atol=1e-5)
    assert set(y) <= set(range(len(CLASSES)))


def test_text_model_predicts_valid_distribution(test_frame, artifacts):
    probs = text_proba(
        artifacts["vectorizer"], artifacts["text_clf"], test_frame["note_text"]
    )
    assert probs.shape == (len(test_frame), len(CLASSES))
    np.testing.assert_allclose(probs.sum(1), 1.0, atol=1e-6)


def test_early_fusion_predicts_valid_distribution(test_frame, artifacts):
    probs, y = predict_early_fusion(
        artifacts["early"], test_frame, artifacts["vectorizer"], batch_size=4
    )
    assert probs.shape == (len(test_frame), len(CLASSES))
    np.testing.assert_allclose(probs.sum(1), 1.0, atol=1e-5)


def test_late_fusion_config_and_combination(artifacts):
    cfg = artifacts["late"]
    assert 0.0 <= cfg["weight_vision"] <= 1.0
    assert abs(cfg["weight_vision"] + cfg["weight_text"] - 1.0) < 1e-9
    assert cfg["temperature_vision"] > 0 and cfg["temperature_text"] > 0
    v = np.array([[0.8, 0.2, 0, 0, 0, 0]], dtype=np.float64)
    t = np.array([[0.3, 0.7, 0, 0, 0, 0]], dtype=np.float64)
    fused = apply_late_fusion(v, t, cfg)
    gated = apply_late_fusion(v, t, cfg, gated=True)
    assert fused.shape == (1, len(CLASSES))
    assert gated.shape == (1, len(CLASSES))
    np.testing.assert_allclose(fused.sum(1), 1.0, atol=1e-9)
    np.testing.assert_allclose(gated.sum(1), 1.0, atol=1e-9)


def test_temperature_scaling_preserves_argmax():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(20, len(CLASSES)))
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    scaled = _apply_temperature(probs, 1.7)
    np.testing.assert_array_equal(probs.argmax(1), scaled.argmax(1))
    np.testing.assert_allclose(scaled.sum(1), 1.0, atol=1e-9)


def test_gradcam_shape_and_range():
    model = build_vision_model(pretrained=False)
    model.eval()
    cam = GradCAM(model)
    tensor = torch.randn(3, 160, 160)
    heat, idx = cam.generate(tensor)
    cam.close()
    assert heat.shape == (160, 160)
    assert 0.0 <= float(heat.min()) and float(heat.max()) <= 1.0
    assert 0 <= idx < len(CLASSES)


def test_gradcam_overlay_and_text_contributions(test_frame, artifacts):
    from PIL import Image

    img = Image.open(ROOT_IMAGE).convert("RGB")
    heat = np.random.default_rng(0).random((200, 200)).astype(np.float32)
    overlay = overlay_cam(img, heat)
    assert overlay.size == img.size

    contrib = text_contributions(
        artifacts["vectorizer"], artifacts["text_clf"], test_frame.iloc[0]["note_text"], 0
    )
    assert isinstance(contrib, list)
    for item in contrib:
        assert "feature" in item and "contribution" in item
        assert not item["feature"].startswith(("word__", "char__"))

