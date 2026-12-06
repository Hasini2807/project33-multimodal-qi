"""Fetch and verify the public NEU-DET dataset used by this project.

The raw images are git-ignored (``data/raw/neu_det``), so a fresh checkout must
re-download them before ``scripts/train_all.py`` or the demo can run. This
script makes that step reproducible and auditable instead of relying on a
manually unpacked ZIP.

Two public sources are supported and they contain the same pixels:

    # Hugging Face mirror (default): cleaned, 1,797 images, official split
    python -m scripts.download_neu_det

    # Kaggle mirror: original 1,800-image release, re-materialised to the
    # same 1,797-image canonical set and split
    python -m scripts.download_neu_det --source kaggle

    # verify only
    python -m scripts.download_neu_det --check

    # prove the Kaggle copy matches an existing copy, byte for byte
    python -m scripts.download_neu_det --source kaggle --dest /tmp/neu_kaggle \
        --compare-to data/raw/neu_det

Sources
-------
* Hugging Face: ``KeenForgeAI/NEU-DET-corrected`` (DOI 10.57967/hf/10536).
  Removes 1 exact + 2 near-duplicate images and 3 duplicate boxes, then adds a
  seeded 1,437 / 180 / 180 split. Modifications CC BY 4.0; upstream image
  licence unstated.
* Kaggle: ``kaustubhdikshit/neu-surface-defect-database`` (28.2 MB, licence
  listed as "Unknown"). The original NEU-DET release: 1,800 images and VOC
  boxes in a 240/60-per-class train/validation layout. This project keeps only
  the 1,797 canonical stems and re-applies its own split.

The verification numbers are the ones the PBL-I results were produced from:
1,797 images (1,437 / 180 / 180), 1,797 Pascal-VOC annotations, 6 classes.
See ``docs/11_public_datasets.md``.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from src.config import CLASSES, DATA_RAW, PAIRED_CSV

HF_REPO_ID = "KeenForgeAI/NEU-DET-corrected"
HF_DOI = "10.57967/hf/10536"

KAGGLE_SLUG = "kaustubhdikshit/neu-surface-defect-database"

# The three images the corrected mirror removes: one exact duplicate
# (patches_105 == patches_101), one 90-degree rotated duplicate
# (scratches_247 == scratches_232), one 2-px-shifted duplicate
# (pitted_surface_292 == pitted_surface_171).
KAGGLE_DROP = {"patches_105", "scratches_247", "pitted_surface_292"}

EXPECTED = {
    "train": 1437,
    "val": 180,
    "test": 180,
}
EXPECTED_TOTAL = sum(EXPECTED.values())
EXPECTED_ANNOTATIONS = EXPECTED_TOTAL


# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------
def download_hf(dest: Path) -> None:
    """Download the cleaned mirror snapshot into ``dest``."""
    from huggingface_hub import snapshot_download

    print(f"Downloading {HF_REPO_ID} (DOI {HF_DOI}) -> {dest}")
    snapshot_download(repo_id=HF_REPO_ID, repo_type="dataset", local_dir=str(dest))


def download_kaggle() -> Path:
    """Download the Kaggle mirror and return the directory holding NEU-DET."""
    import kagglehub

    print(f"Downloading kaggle:{KAGGLE_SLUG}")
    root = Path(kagglehub.dataset_download(KAGGLE_SLUG))
    for candidate in [root, *root.rglob("NEU-DET")]:
        if (candidate / "train" / "images").is_dir():
            return candidate
    raise FileNotFoundError(f"could not find train/images under {root}")


# --------------------------------------------------------------------------
# Canonical split from the committed paired dataset
# --------------------------------------------------------------------------
def canonical_split() -> dict[str, str]:
    """sample_id -> split, read from the committed paired dataset."""
    import pandas as pd

    if not PAIRED_CSV.is_file():
        raise FileNotFoundError(
            f"{PAIRED_CSV} is required: it defines the canonical 1,797-image split"
        )
    df = pd.read_csv(PAIRED_CSV, usecols=["sample_id", "split"])
    return dict(zip(df["sample_id"], df["split"]))


def _dedupe_boxes(src: Path, dst: Path) -> None:
    """Copy a VOC annotation, dropping verbatim duplicate <object> entries."""
    tree = ET.parse(src)
    root = tree.getroot()
    seen: set[str] = set()
    for obj in list(root.findall("object")):
        key = ET.tostring(obj, encoding="unicode")
        if key in seen:
            root.remove(obj)
        else:
            seen.add(key)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst, encoding="utf-8", xml_declaration=True)


def materialise_kaggle(src: Path, dest: Path) -> None:
    """Re-layout the original 1,800-image Kaggle release as the canonical set."""
    split_of = canonical_split()

    images: dict[str, Path] = {}
    annotations: dict[str, Path] = {}
    for p in src.rglob("*.jpg"):
        images[p.stem] = p
    for p in src.rglob("*.xml"):
        annotations[p.stem] = p

    missing = sorted(set(split_of) - set(images))
    if missing:
        raise FileNotFoundError(f"{len(missing)} canonical images missing from Kaggle copy: {missing[:5]}")
    missing_xml = sorted(set(split_of) - set(annotations))
    if missing_xml:
        raise FileNotFoundError(f"{len(missing_xml)} annotations missing: {missing_xml[:5]}")

    for sub in ("images/train", "images/val", "images/test", "annotations", "ImageSets"):
        (dest / sub).mkdir(parents=True, exist_ok=True)

    for sample_id, split in split_of.items():
        if sample_id in KAGGLE_DROP:
            continue
        shutil.copyfile(images[sample_id], dest / "images" / split / f"{sample_id}.jpg")
        _dedupe_boxes(annotations[sample_id], dest / "annotations" / f"{sample_id}.xml")

    for split in EXPECTED:
        ids = sorted(sid for sid, s in split_of.items() if s == split)
        (dest / "ImageSets" / f"{split}.txt").write_text("\n".join(ids) + "\n")

    (dest / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    (dest / "SOURCE.md").write_text(
        "# NEU-DET source\n\n"
        "Re-materialised from the public Kaggle mirror:\n\n"
        f"* <https://www.kaggle.com/datasets/{KAGGLE_SLUG}>\n"
        "* Original release: 1,800 images, 240 / 60 per-class train / validation layout.\n"
        "* Canonical 1,797-image set and 1,437 / 180 / 180 split applied by this project\n"
        "  (split membership read from `data/processed/paired_dataset.csv`).\n"
        "* Dropped duplicates: `patches_105` (exact), `scratches_247` (rotated),\n"
        "  `pitted_surface_292` (shifted); duplicate boxes removed verbatim.\n"
        "* Kaggle licence field: **Unknown**. Research use only; cite Song & Yan (2013)\n"
        "  and He et al. (2020). See `docs/11_public_datasets.md`.\n"
    )
    print(f"Materialised {len(split_of)} canonical images into {dest}")


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------
def count_images(root: Path, split: str) -> int:
    folder = root / "images" / split
    return len(list(folder.glob("*.jpg"))) if folder.is_dir() else 0


def verify(root: Path = DATA_RAW) -> bool:
    """Check that a copy matches the counts used in the report."""
    ok = True
    print(f"Verifying {root}")

    for split, expected in EXPECTED.items():
        found = count_images(root, split)
        status = "ok" if found == expected else "MISMATCH"
        if found != expected:
            ok = False
        print(f"  images/{split:<5} {found:>5} / {expected:<5} {status}")

    annotations = len(list((root / "annotations").glob("*.xml")))
    status = "ok" if annotations == EXPECTED_ANNOTATIONS else "MISMATCH"
    if annotations != EXPECTED_ANNOTATIONS:
        ok = False
    print(f"  annotations  {annotations:>5} / {EXPECTED_ANNOTATIONS:<5} {status}")

    for split, expected in EXPECTED.items():
        path = root / "ImageSets" / f"{split}.txt"
        found = len([ln for ln in path.read_text().splitlines() if ln.strip()]) if path.is_file() else 0
        status = "ok" if found == expected else "MISMATCH"
        if found != expected:
            ok = False
        print(f"  ImageSets/{split:<3} {found:>4} / {expected:<4} {status}")

    stems = {
        p.stem.rsplit("_", 1)[0].replace("-", "_")
        for split in EXPECTED
        for p in (root / "images" / split).glob("*.jpg")
    }
    unknown = sorted(stems - set(CLASSES))
    status = "ok" if not unknown else f"unknown classes: {unknown}"
    if unknown:
        ok = False
    print(f"  class stems  {len(stems)} / {len(CLASSES)}      {status}")

    total = sum(count_images(root, s) for s in EXPECTED)
    status = "ok" if total == EXPECTED_TOTAL else "MISMATCH"
    if total != EXPECTED_TOTAL:
        ok = False
    print(f"  total        {total:>5} / {EXPECTED_TOTAL:<5} {status}")

    print("\nVERIFIED" if ok else "\nVERIFICATION FAILED")
    return ok


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compare(a: Path, b: Path) -> bool:
    """Prove two copies hold byte-identical images and equivalent boxes."""
    import xml.etree.ElementTree as ET

    def index(root: Path) -> dict[str, Path]:
        return {p.stem: p for p in (root / "images").rglob("*.jpg")}

    ia, ib = index(a), index(b)
    if set(ia) != set(ib):
        print(f"  image sets differ: only-a={sorted(set(ia) - set(ib))[:5]} only-b={sorted(set(ib) - set(ia))[:5]}")
        return False
    mismatched = [s for s in ia if _sha256(ia[s]) != _sha256(ib[s])]
    print(f"  images compared  {len(ia)}  hash mismatches: {len(mismatched)}")

    def boxes(path: Path) -> list[tuple]:
        root = ET.parse(path).getroot()
        out = []
        for obj in root.findall("object"):
            b = obj.find("bndbox")
            out.append((
                obj.findtext("name"),
                float(b.findtext("xmin")), float(b.findtext("ymin")),
                float(b.findtext("xmax")), float(b.findtext("ymax")),
            ))
        return sorted(set(out))

    bad_boxes = [
        s for s in ia
        if boxes(a / "annotations" / f"{s}.xml") != boxes(b / "annotations" / f"{s}.xml")
    ]
    print(f"  annotations      {len(ia)}  box-set mismatches: {len(bad_boxes)}")

    ok = not mismatched and not bad_boxes
    print("\nIDENTICAL" if ok else "\nDIFFERENT")
    return ok


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["hf", "kaggle"], default="hf", help="public mirror to use")
    parser.add_argument("--dest", type=Path, default=DATA_RAW, help="where to put the canonical layout")
    parser.add_argument("--check", action="store_true", help="only verify an existing copy; do not download")
    parser.add_argument("--compare-to", type=Path, help="compare the result against another copy")
    args = parser.parse_args(argv)

    if not args.check:
        if args.source == "hf":
            download_hf(args.dest)
        else:
            materialise_kaggle(download_kaggle(), args.dest)

    if not verify(args.dest):
        return 1
    if args.compare_to and not compare(args.dest, args.compare_to):
        return 1
    print(f"\nDataset ready at {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
