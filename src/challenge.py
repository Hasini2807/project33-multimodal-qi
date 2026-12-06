"""Deterministic image-quality challenge set.

Why this exists
---------------
On clean NEU-DET images the vision branch is almost saturated (98-100% test
accuracy), so a fusion model has nothing to gain and late fusion simply
collapses to ``w_vision = 1``. That is a *finding*, not a failure, but it makes
it impossible to demonstrate the value of the inspection note.

We therefore build a reproducible "shop-floor camera" challenge set: the same
test images pushed through degradations that a real line camera suffers from
(vibration blur, sensor noise, bad lighting, aggressive JPEG, low-resolution
inspection cameras). Crucially the *notes stay unchanged* -- exactly the
realistic case where the operator's text is still informative while the image
has degraded.

All degradations are deterministic: the random seed for a sample is derived
from ``(sample_id, kind, CHALLENGE_VERSION)`` so the challenge set can be
rebuilt byte-identically by a reviewer.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

from .config import DATA_PROCESSED, ROOT
from .utils import json_dump

CHALLENGE_VERSION = "degrade-v1.0"
CHALLENGE_ROOT = ROOT / "data" / "challenge"
CHALLENGE_MANIFEST = DATA_PROCESSED / "challenge_manifest.json"

# kind -> human readable description + severity
DEGRADATIONS: Dict[str, Dict[str, str]] = {
    "blur": {
        "label": "Motion / vibration blur",
        "description": "Gaussian blur radius 2.0 px (camera vibration).",
        "severity": "moderate",
    },
    "noise": {
        "label": "Sensor noise",
        "description": "Additive Gaussian noise, sigma = 26/255.",
        "severity": "moderate",
    },
    "low_contrast": {
        "label": "Low contrast",
        "description": "Contrast scaled to 45% (hazy optics / poor lighting).",
        "severity": "moderate",
    },
    "underexposed": {
        "label": "Underexposed",
        "description": "Brightness scaled to 55% (failed illumination).",
        "severity": "moderate",
    },
    "jpeg": {
        "label": "JPEG artefacts",
        "description": "JPEG round-trip at quality 22 (over-compressed stream).",
        "severity": "severe",
    },
    "downscale": {
        "label": "Low-resolution camera",
        "description": "Downsample to 80x80 then upsample to 200x200.",
        "severity": "severe",
    },
    "harsh": {
        "label": "Harsh combination",
        "description": "Blur + noise + low contrast + JPEG + downscale, stacked.",
        "severity": "severe",
    },
}

# A cheaper subset used when tuning late fusion, so validation does not take
# longer than training.
TUNING_KINDS = ("blur", "noise", "low_contrast", "downscale", "harsh")


def _seed_for(sample_id: str, kind: str) -> int:
    key = f"{CHALLENGE_VERSION}:{sample_id}:{kind}".encode("utf-8")
    return int(hashlib.md5(key).hexdigest()[:8], 16)


def _path_for_csv(path: Path) -> str:
    """Prefer paths relative to the project root; keep absolute for temp dirs."""
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(Path(path))


def _blur(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=2.0))


def _noise(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    arr = arr + rng.normal(0.0, 26.0, size=arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _low_contrast(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    return ImageEnhance.Contrast(img).enhance(0.45)


def _underexposed(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    return ImageEnhance.Brightness(img).enhance(0.55)


def _jpeg(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=22, subsampling=2)
    buf.seek(0)
    with Image.open(buf) as out:
        return out.convert("RGB")


def _downscale(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    w, h = img.size
    small = img.resize((max(32, w // 2), max(32, h // 2)), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


def _harsh(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    out = img.filter(ImageFilter.GaussianBlur(radius=1.4))
    out = _noise(out, rng)
    out = ImageEnhance.Contrast(out).enhance(0.55)
    out = _underexposed(out, rng)
    out = _jpeg(out, rng)
    return _downscale(out, rng)


_APPLY = {
    "blur": _blur,
    "noise": _noise,
    "low_contrast": _low_contrast,
    "underexposed": _underexposed,
    "jpeg": _jpeg,
    "downscale": _downscale,
    "harsh": _harsh,
}


def degrade_image(img: Image.Image, kind: str, sample_id: str = "sample") -> Image.Image:
    """Apply one named degradation. Deterministic for a given sample id."""
    if kind not in _APPLY:
        raise KeyError(f"unknown degradation {kind!r}; choose from {sorted(_APPLY)}")
    rng = np.random.default_rng(_seed_for(sample_id, kind))
    return _APPLY[kind](img.convert("RGB"), rng)


def build_challenge_set(
    df: pd.DataFrame,
    kinds: Iterable[str] = tuple(DEGRADATIONS),
    out_root: Path = CHALLENGE_ROOT,
    manifest_path: Optional[Path] = CHALLENGE_MANIFEST,
    verbose: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Write degraded copies of every image and return one dataframe per kind.

    The returned frames are copies of ``df`` whose ``image_path`` points at the
    degraded PNG, so they can be fed straight into the existing data loaders.
    """
    kinds = tuple(kinds)
    unknown = [k for k in kinds if k not in DEGRADATIONS]
    if unknown:
        raise KeyError(f"unknown degradations: {unknown}")

    result: Dict[str, pd.DataFrame] = {}
    manifest = {
        "version": CHALLENGE_VERSION,
        "n_source_images": int(len(df)),
        "kinds": {k: DEGRADATIONS[k] for k in kinds},
        "samples": {},
    }
    out_root = Path(out_root)
    for kind in kinds:
        out_dir = out_root / kind
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for rec in df.itertuples(index=False):
            src = ROOT / rec.image_path
            target = out_dir / f"{rec.sample_id}.png"
            with Image.open(src) as im:
                deg = degrade_image(im, kind, sample_id=rec.sample_id)
                deg.save(target, format="PNG")
            row = rec._asdict()
            row["image_path"] = _path_for_csv(target)
            row["degradation"] = kind
            row["clean_image_path"] = rec.image_path
            rows.append(row)
        result[kind] = pd.DataFrame(rows)
        manifest["samples"][kind] = {
            "n": int(len(rows)),
            "example": _path_for_csv(out_dir / f"{df.iloc[0]['sample_id']}.png"),
        }
        if verbose:
            print(f"  challenge[{kind}] -> {len(rows)} images in {out_dir}")

    if manifest_path is not None:
        json_dump(manifest, manifest_path)
    if verbose:
        print(f"challenge manifest -> {manifest_path}")
    return result


def load_challenge_frame(kind: str, split: str = "test") -> pd.DataFrame:
    """Load a previously generated challenge frame (rebuilds paths only)."""
    from .config import DATA_PROCESSED

    base = pd.read_csv(DATA_PROCESSED / f"{split}.csv")
    base["clean_image_path"] = base["image_path"]
    base["image_path"] = base["image_path"].map(
        lambda p: str((CHALLENGE_ROOT / kind / f"{Path(p).stem}.png").relative_to(ROOT))
    )
    base["degradation"] = kind
    return base
