"""Demo API tests: prediction contract, feedback persistence, dashboard."""
from __future__ import annotations

import io

import pandas as pd
from PIL import Image

from src.config import CLASSES, TEST_CSV


def _prediction_payload(client, **extra):
    sid = pd.read_csv(TEST_CSV).iloc[0]["sample_id"]
    data = {"sample_id": sid, **extra}
    response = client.post("/api/predict", data=data)
    return response


def test_health_and_index(client):
    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.get_json()["ok"] is True
    index = client.get("/")
    assert index.status_code == 200
    assert b"Coil Inspector" in index.data


def test_predict_contract(client, demo_module, monkeypatch, tmp_path):
    monkeypatch.setattr(demo_module.store, "DB_PATH", tmp_path / "feedback.db")
    response = _prediction_payload(client, note="")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["predicted"]["key"] in CLASSES
    assert payload["predicted"]["disposition"] in {"scrap", "rework", "hold_for_review"}
    assert len(payload["probabilities"]) == len(CLASSES)
    assert abs(sum(p["probability"] for p in payload["probabilities"]) - 1.0) < 1e-3
    assert payload["image_data_uri"].startswith("data:image/png;base64,")
    assert payload["gradcam_data_uri"].startswith("data:image/png;base64,")
    assert payload["ground_truth"]["key"] in CLASSES
    assert abs(payload["fusion"]["weight_vision"] + payload["fusion"]["weight_text"] - 1.0) < 1e-9
    assert payload["prediction_id"]


def test_prediction_with_degradation(client, demo_module, monkeypatch, tmp_path):
    monkeypatch.setattr(demo_module.store, "DB_PATH", tmp_path / "feedback.db")
    response = _prediction_payload(
        client, degradation="harsh", note="dense hairline crack network centre of the strip"
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["degradation"] == "harsh"
    assert payload["note_text"]


def test_image_upload(client, demo_module, monkeypatch, tmp_path):
    monkeypatch.setattr(demo_module.store, "DB_PATH", tmp_path / "feedback.db")
    buf = io.BytesIO()
    Image.new("RGB", (200, 200), color=(90, 90, 90)).save(buf, format="PNG")
    buf.seek(0)
    response = client.post(
        "/api/predict",
        data={"image": (buf, "coil.png"), "note": "dark elongated inclusion centre of the strip"},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["source"] == "upload"
    assert payload["ground_truth"] is None


def test_empty_note_falls_back_to_vision(client, demo_module, monkeypatch, tmp_path):
    """With no note, the text branch is a prior; it must get zero weight."""
    monkeypatch.setattr(demo_module.store, "DB_PATH", tmp_path / "feedback.db")
    buf = io.BytesIO()
    Image.new("RGB", (200, 200), color=(120, 120, 120)).save(buf, format="PNG")
    buf.seek(0)
    response = client.post(
        "/api/predict",
        data={"image": (buf, "blank.png"), "note": "   "},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["fusion"]["weight_vision"] == 1.0
    assert payload["fusion"]["weight_text"] == 0.0
    assert payload["fusion"]["used_text"] is False
    fused = {p["key"]: p["probability"] for p in payload["probabilities"]}
    vision = {p["key"]: p["probability"] for p in payload["vision"]["probabilities"]}
    for cls in CLASSES:
        assert abs(fused[cls] - vision[cls]) < 1e-6
    assert payload["caveat"]

    # The same rule must hold for a dataset sample whose note was cleared:
    # the paired note is a UI starting point, not hidden evidence.
    sample_id = pd.read_csv(TEST_CSV).iloc[0]["sample_id"]
    response = client.post("/api/predict", data={"sample_id": sample_id, "note": ""})
    assert response.status_code == 200
    sample_payload = response.get_json()
    assert sample_payload["note_text"] == ""
    assert sample_payload["fusion"]["used_text"] is False
    assert sample_payload["fusion"]["weight_vision"] == 1.0
    assert sample_payload["caveat"]


def test_feedback_roundtrip_and_dashboard(client, demo_module, monkeypatch, tmp_path):
    monkeypatch.setattr(demo_module.store, "DB_PATH", tmp_path / "feedback.db")
    payload = _prediction_payload(client).get_json()
    response = client.post(
        "/api/feedback",
        json={
            "prediction_id": payload["prediction_id"],
            "actual_class": payload["ground_truth"]["key"],
            "helpful": "1",
            "comment": "agrees with the inspector",
        },
    )
    assert response.status_code == 200
    stats = response.get_json()["stats"]
    assert stats["n_feedback"] >= 1
    assert stats["helpful_yes"] >= 1
    assert stats["accuracy_on_feedback"] == 1.0

    dashboard = client.get("/dashboard")
    assert dashboard.status_code == 200
    assert b"Reviewer feedback" in dashboard.data


def test_feedback_validation(client, demo_module, monkeypatch, tmp_path):
    monkeypatch.setattr(demo_module.store, "DB_PATH", tmp_path / "feedback.db")
    payload = _prediction_payload(client).get_json()
    bad_class = client.post(
        "/api/feedback",
        json={"prediction_id": payload["prediction_id"], "actual_class": "not_a_class"},
    )
    assert bad_class.status_code == 400
    unknown = client.post(
        "/api/feedback", json={"prediction_id": "does-not-exist", "actual_class": "crazing"}
    )
    assert unknown.status_code == 404
    missing = client.post("/api/predict", data={"sample_id": "missing_sample"})
    assert missing.status_code == 404
