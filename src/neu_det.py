"""NEU-DET parsing helpers."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

from .config import DATA_RAW

BBox = Tuple[float, float, float, float]


def annotation_path(sample_id: str) -> Path:
    return DATA_RAW / "annotations" / f"{sample_id}.xml"


def image_path(sample_id: str, split: str) -> Path:
    return DATA_RAW / "images" / split / f"{sample_id}.jpg"


def read_boxes(sample_id: str) -> List[BBox]:
    root = ET.parse(annotation_path(sample_id)).getroot()
    boxes: List[BBox] = []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        if b is None:
            continue
        boxes.append(
            (
                float(b.findtext("xmin", "0")),
                float(b.findtext("ymin", "0")),
                float(b.findtext("xmax", "0")),
                float(b.findtext("ymax", "0")),
            )
        )
    return boxes


def union_box(boxes: List[BBox]) -> BBox | None:
    if not boxes:
        return None
    xs1 = [b[0] for b in boxes]
    ys1 = [b[1] for b in boxes]
    xs2 = [b[2] for b in boxes]
    ys2 = [b[3] for b in boxes]
    return (min(xs1), min(ys1), max(xs2), max(ys2))


def read_split(split: str) -> List[str]:
    path = DATA_RAW / "ImageSets" / f"{split}.txt"
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def class_from_id(sample_id: str) -> str:
    # NEU-DET filenames are "<class>_<n>.jpg"; rolled-in_scale uses a hyphen
    # in the original release but the mirror normalises it to an underscore.
    return sample_id.rsplit("_", 1)[0].replace("-", "_")
