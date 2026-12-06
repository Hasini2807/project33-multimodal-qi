"""Flask demo for Project 33 — Multi-Modal Quality Inspection.

Run from the project root:
    ./.venv/bin/python app/app.py
    # open http://127.0.0.1:5001

The demo loads the trained artefacts once, fuses an image with an inspection
note, explains both branches (Grad-CAM for the image, TF-IDF contributions for
the note) and records reviewer feedback in SQLite.
"""
from __future__ import annotations

import base64
import io
import json
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
for _p in (str(ROOT), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import torch
from flask import Flask, abort, jsonify, render_template, request, send_file, url_for
from PIL import Image

from src.config import (
    CLASSES,
    CLASS_TO_ID,
    DISPOSITION,
    ID_TO_CLASS,
    LATE_CONFIG,
    PRETTY,
    REPORTS,
    TEST_CSV,
)
from src.challenge import DEGRADATIONS, degrade_image
from src.data import build_transforms
from src.explain import GradCAM, overlay_cam, text_contributions
from src.fusion import apply_late_fusion, load_early_fusion, load_late_config
from src.text import load_text_model, predict_proba as text_proba
from src.utils import get_device, json_load
from src.vision import load_vision_model

import store

MODEL_VERSION = "pbl1-fusion-v1.0"
DISPLAY_CLASSES = [{"key": c, "label": PRETTY[c]} for c in CLASSES]
DISPOSITION_LABELS = {"scrap": "Scrap", "rework": "Rework", "hold_for_review": "Hold for review"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
app.config["SECRET_KEY"] = "pbl1-demo-not-for-production"

_lock = threading.Lock()
_bundle: Optional["Bundle"] = None
_test_df: Optional[pd.DataFrame] = None


# --------------------------------------------------------------------------
# Model bundle
# --------------------------------------------------------------------------
class Bundle:
    def __init__(self) -> None:
        self.device = get_device()
        self.vision = load_vision_model()
        self.gradcam = GradCAM(self.vision)
        self.vectorizer, self.text_clf = load_text_model()
        self.late_cfg = load_late_config()
        self.early, _ = load_early_fusion()
        self.transform = build_transforms(train=False)
        print(f"[demo] models loaded on {self.device} | w_vision={self.late_cfg['weight_vision']:.2f}")


def get_bundle() -> Bundle:
    global _bundle
    if _bundle is None:
        _bundle = Bundle()
    return _bundle


def test_frame() -> pd.DataFrame:
    global _test_df
    if _test_df is None:
        _test_df = pd.read_csv(TEST_CSV)
    return _test_df


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def png_data_uri(img: Image.Image, max_side: int = 420) -> str:
    img = img.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def prob_payload(probs: np.ndarray) -> List[Dict]:
    order = np.argsort(probs)[::-1]
    return [
        {
            "key": ID_TO_CLASS[int(i)],
            "label": PRETTY[ID_TO_CLASS[int(i)]],
            "probability": round(float(probs[i]), 4),
            "percent": round(float(probs[i]) * 100, 1),
        }
        for i in order
    ]


def sample_dict(sample_id: str) -> Optional[Dict]:
    df = test_frame()
    row = df[df["sample_id"] == sample_id]
    if row.empty:
        return None
    rec = row.iloc[0]
    return {
        "sample_id": rec["sample_id"],
        "image_path": rec["image_path"],
        "image_url": url_for("sample_image", sample_id=rec["sample_id"]),
        "note": rec["note_text"],
        "evidence_level": rec["evidence_level"],
        "defect_class": rec["defect_class"],
        "defect_label": PRETTY[rec["defect_class"]],
        "disposition": DISPOSITION[rec["defect_class"]],
    }


def pick_showcase_samples(per_class: int = 2) -> List[Dict]:
    """Two test samples per class, spread across evidence levels."""
    df = test_frame()
    picks = []
    for i, cls in enumerate(CLASSES):
        sub = df[df["defect_class"] == cls]
        preferred = sub[sub["evidence_level"].isin(["explicit", "vague", "ambiguous"])]
        sub = preferred if len(preferred) >= per_class else sub
        for _, rec in sub.sample(n=per_class, random_state=2026 + i).iterrows():
            picks.append(sample_dict(rec["sample_id"]))
    return [p for p in picks if p]


def load_metrics_snapshot() -> List[Dict]:
    path = REPORTS / "metrics.json"
    if not path.exists():
        return []
    metrics = json_load(path)
    labels = {
        "vision": "Vision only",
        "text": "Text only",
        "early_fusion": "Early fusion",
        "late_fusion": "Late fusion",
        "late_fusion_gated": "Gated late fusion",
    }
    return [
        {
            "key": key,
            "label": labels[key],
            "accuracy": round(metrics["clean"][key]["accuracy"] * 100, 1),
            "macro_f1": round(metrics["clean"][key]["macro_f1"] * 100, 1),
        }
        for key in labels
        if key in metrics.get("clean", {})
    ]


def predict_payload(
    image: Image.Image,
    note: str,
    source: str,
    sample: Optional[Dict] = None,
    degradation: Optional[str] = None,
) -> Dict:
    bundle = get_bundle()
    start = time.perf_counter()
    tensor = bundle.transform(image.convert("RGB"))
    with _lock:
        with torch.no_grad():
            logits = bundle.vision(tensor.unsqueeze(0).to(bundle.device))
            v = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        t = text_proba(bundle.vectorizer, bundle.text_clf, [note])[0]
        has_note = bool(note.strip())
        if has_note:
            fused = apply_late_fusion(v[None, :], t[None, :], bundle.late_cfg)[0]
            gated = apply_late_fusion(v[None, :], t[None, :], bundle.late_cfg, gated=True)[0]
        else:
            # No text evidence at all: the calibrated vision branch is the
            # whole decision. The text model still runs for display, but its
            # output is a prior, not evidence, so it gets zero weight.
            fused = v
            gated = v
        pred_idx = int(fused.argmax())
        cam, _ = bundle.gradcam.generate(tensor.to(bundle.device), pred_idx)
    display = image.convert("RGB")
    if max(display.size) > 480:
        display.thumbnail((480, 480), Image.LANCZOS)
    overlay = overlay_cam(display, cam)
    latency_ms = (time.perf_counter() - start) * 1000.0

    pred_class = ID_TO_CLASS[pred_idx]
    v_idx = int(v.argmax())
    t_idx = int(t.argmax())
    payload = {
        "prediction_id": str(uuid.uuid4()),
        "model_version": MODEL_VERSION,
        "source": source,
        "sample_id": sample["sample_id"] if sample else None,
        "degradation": degradation,
        "evidence_level": sample["evidence_level"] if sample else None,
        "note_text": note,
        "predicted": {
            "key": pred_class,
            "label": PRETTY[pred_class],
            "disposition": DISPOSITION[pred_class],
            "disposition_label": DISPOSITION_LABELS[DISPOSITION[pred_class]],
            "confidence": round(float(fused[pred_idx]), 4),
        },
        "gated_prediction": {
            "key": ID_TO_CLASS[int(gated.argmax())],
            "label": PRETTY[ID_TO_CLASS[int(gated.argmax())]],
            "confidence": round(float(gated.max()), 4),
        },
        "probabilities": prob_payload(fused),
        "vision": {
            "key": ID_TO_CLASS[v_idx],
            "label": PRETTY[ID_TO_CLASS[v_idx]],
            "confidence": round(float(v[v_idx]), 4),
            "probabilities": prob_payload(v),
        },
        "text": {
            "key": ID_TO_CLASS[t_idx],
            "label": PRETTY[ID_TO_CLASS[t_idx]],
            "confidence": round(float(t[t_idx]), 4),
            "probabilities": prob_payload(t),
            "contributions": text_contributions(bundle.vectorizer, bundle.text_clf, note, pred_idx),
        },
        "agreement": bool(v_idx == t_idx),
        "image_data_uri": png_data_uri(display),
        "gradcam_data_uri": png_data_uri(overlay),
        "ground_truth": (
            {
                "key": sample["defect_class"],
                "label": sample["defect_label"],
                "disposition": sample["disposition"],
            }
            if sample
            else None
        ),
        "fusion": {
            "weight_vision": (
                1.0 if not has_note else round(float(bundle.late_cfg["weight_vision"]), 3)
            ),
            "weight_text": (
                0.0 if not has_note else round(float(bundle.late_cfg["weight_text"]), 3)
            ),
            "temperature_vision": bundle.late_cfg["temperature_vision"],
            "temperature_text": bundle.late_cfg["temperature_text"],
            "used_text": has_note,
        },
        "latency_ms": round(latency_ms, 1),
        "caveat": (
            "" if note.strip() else "No inspection note supplied: the fusion falls back to the calibrated vision branch."
        ),
    }
    store.save_prediction(
        {
            "id": payload["prediction_id"],
            "source": source,
            "sample_id": payload["sample_id"],
            "degradation": degradation,
            "evidence_level": payload["evidence_level"],
            "note_text": note,
            "predicted_class": pred_class,
            "predicted_disposition": DISPOSITION[pred_class],
            "confidence": float(fused[pred_idx]),
            "vision_class": ID_TO_CLASS[v_idx],
            "vision_conf": float(v[v_idx]),
            "text_class": ID_TO_CLASS[t_idx],
            "text_conf": float(t[t_idx]),
            "model_version": MODEL_VERSION,
            "latency_ms": latency_ms,
        }
    )
    return payload


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def index():
    sample_id = request.args.get("sample")
    preselected = sample_dict(sample_id) if sample_id else None
    samples = pick_showcase_samples()
    return render_template(
        "index.html",
        samples=samples,
        samples_json={s["sample_id"]: s for s in samples},
        preselected=preselected,
        classes=DISPLAY_CLASSES,
        metrics=load_metrics_snapshot(),
        fusion=get_bundle().late_cfg,
        degradations=[{"key": k, **v} for k, v in DEGRADATIONS.items()],
        model_version=MODEL_VERSION,
    )


@app.route("/sample-image/<sample_id>")
def sample_image(sample_id: str):
    sample = sample_dict(sample_id)
    if sample is None:
        abort(404)
    path = ROOT / sample["image_path"]
    if not path.exists():
        abort(404)
    return send_file(path, mimetype="image/jpeg")


@app.route("/api/sample/<sample_id>")
def api_sample(sample_id: str):
    sample = sample_dict(sample_id)
    if sample is None:
        return jsonify({"error": "unknown sample"}), 404
    return jsonify(sample)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        sample = None
        source = "upload"
        degradation = request.form.get("degradation") or None
        sample_id = request.form.get("sample_id") or ""
        note = request.form.get("note", "")
        upload = request.files.get("image")

        if sample_id:
            sample = sample_dict(sample_id)
            if sample is None:
                return jsonify({"error": f"unknown sample {sample_id!r}"}), 404

        if upload is not None and upload.filename:
            try:
                image = Image.open(upload.stream).convert("RGB")
                image.load()
            except Exception:
                return jsonify({"error": "could not read the uploaded image"}), 400
            source = "upload"
            sample = None
        elif sample is not None:
            image = Image.open(ROOT / sample["image_path"]).convert("RGB")
            source = "sample"
        else:
            return jsonify({"error": "provide an image upload or a sample_id"}), 400

        if image.size[0] < 32 or image.size[1] < 32:
            return jsonify({"error": "image is too small (minimum 32x32)"}), 400

        if degradation and degradation != "clean":
            if degradation not in DEGRADATIONS:
                return jsonify({"error": f"unknown degradation {degradation!r}"}), 400
            image = degrade_image(image, degradation, sample_id or "upload")
        else:
            degradation = None

        # An empty note box means "no note supplied", even for a dataset sample.
        # The sample's paired note is only a starting point in the UI; silently
        # restoring it here would make the documented vision-only fallback
        # unreachable and the caveat untrue.

        payload = predict_payload(image, note, source, sample=sample, degradation=degradation)
        return jsonify(payload)
    except Exception as exc:  # pragma: no cover - defensive for the demo
        app.logger.exception("prediction failed")
        return jsonify({"error": f"prediction failed: {exc}"}), 500


@app.route("/api/feedback", methods=["POST"])
def api_feedback():
    data = request.get_json(silent=True) or request.form
    prediction_id = (data.get("prediction_id") or "").strip()
    actual = (data.get("actual_class") or "").strip() or None
    comment = data.get("comment") or ""
    helpful_raw = data.get("helpful")
    if isinstance(helpful_raw, str):
        helpful = None if helpful_raw == "" else helpful_raw.lower() in {"1", "true", "yes", "helpful"}
    elif helpful_raw is None:
        helpful = None
    else:
        helpful = bool(helpful_raw)

    if not prediction_id:
        return jsonify({"error": "prediction_id is required"}), 400
    if actual is not None and actual not in CLASS_TO_ID:
        return jsonify({"error": f"actual_class must be one of {CLASSES}"}), 400
    try:
        summary = store.save_feedback(prediction_id, actual, helpful, comment)
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404
    return jsonify({"ok": True, "stats": summary})


@app.route("/dashboard")
def dashboard():
    summary = store.stats()
    return render_template(
        "dashboard.html",
        stats=summary,
        classes=DISPLAY_CLASSES,
        pretty=PRETTY,
        disposition=DISPOSITION_LABELS,
        model_version=MODEL_VERSION,
        fusion=get_bundle().late_cfg,
    )


@app.route("/api/stats")
def api_stats():
    return jsonify(store.stats())


@app.route("/healthz")
def healthz():
    return jsonify(
        {
            "ok": True,
            "model_version": MODEL_VERSION,
            "device": str(get_bundle().device),
            "weights": {
                "vision": get_bundle().late_cfg["weight_vision"],
                "text": get_bundle().late_cfg["weight_text"],
            },
        }
    )


@app.template_filter("pretty_class")
def pretty_class(value: str) -> str:
    return PRETTY.get(value, value)


if __name__ == "__main__":
    store.init_db()
    get_bundle()
    print("[demo] http://127.0.0.1:5001")
    app.run(host="127.0.0.1", port=5001, debug=False)
