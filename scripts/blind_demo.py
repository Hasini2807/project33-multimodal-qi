"""Blind held-out demo: draw previously unselected test images and score them live.

Why this exists
---------------
PBL-III requires a demo on *previously unseen / held-out* data. The Flask app
already serves the 180-image test split, which was never used for training or
fusion tuning. This script makes that claim checkable: it draws a random subset
at scoring time, hides the labels until the examiner has called the prediction,
then prints a per-item score sheet and the branch-wise accuracy.

It exercises the **production inference path** (`app.predict_payload`), including
the calibrated late fusion and Grad-CAM, but skips the SQLite write so the demo
database stays clean.

Run:
    # 20 random held-out images, labels revealed after each prediction
    python -m scripts.blind_demo --n 20

    # reproducible draw, no label reveal (project onto a screen), then score
    python -m scripts.blind_demo --n 20 --seed 7 --hide-labels

    # rotate beyond the ±12° training augmentation (a genuine OOD check)
    python -m scripts.blind_demo --n 15 --rotate 25

Outputs a CSV under ``reports/tables/`` named with the draw seed, so the exact
items can be replayed.
"""
from __future__ import annotations

import argparse
import csv
import random
from datetime import datetime
from pathlib import Path

import pandas as pd
from PIL import Image

from app import app as demo
from src.config import PRETTY, REPORTS, ROOT, TEST_CSV


def load_samples() -> pd.DataFrame:
    df = pd.read_csv(TEST_CSV)
    required = {"sample_id", "image_path", "note_text", "defect_class"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{TEST_CSV} missing columns: {sorted(missing)}")
    return df


def sample_record(rec: pd.Series) -> dict:
    path = Path(rec["image_path"])
    if not path.is_absolute():
        path = ROOT / path
    return {
        "sample_id": rec["sample_id"],
        "image": Image.open(path),
        "note": rec["note_text"],
        "defect_class": rec["defect_class"],
        "evidence_level": rec["evidence_level"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=20, help="number of held-out items to draw")
    parser.add_argument("--seed", type=int, default=None, help="draw seed (omit for a fresh draw)")
    parser.add_argument("--degradation", default=None, help="apply a challenge degradation by key")
    parser.add_argument("--rotate", type=float, default=0.0, help="rotate each image by this many degrees (25° is outside the ±12° training augmentation)")
    parser.add_argument("--hide-labels", action="store_true", help="do not print the truth until the end")
    parser.add_argument("--out", type=Path, default=None, help="CSV output path")
    args = parser.parse_args(argv)

    df = load_samples()
    if args.n > len(df):
        parser.error(f"--n {args.n} exceeds the {len(df)} held-out images")

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(1_000_000)
    rows = df.sample(n=args.n, random_state=seed).reset_index(drop=True)

    # Keep the audit trail out of the demo feedback DB.
    demo.store.save_prediction = lambda *a, **k: None

    label = args.degradation or "clean"
    if args.rotate:
        label = f"{label}+rot{args.rotate:g}"
    print(f"Blind draw: {args.n} of {len(df)} held-out test images | seed={seed} | "
          f"condition={label}")
    print("The vision branch, text branch and fusion run exactly as in the app.\n")

    results = []
    for i, rec in rows.iterrows():
        item = sample_record(rec)
        if args.rotate:
            item["image"] = item["image"].rotate(
                args.rotate, resample=Image.BILINEAR, fillcolor=0
            )
        payload = demo.predict_payload(
            item["image"],
            item["note"],
            source="blind-demo",
            sample=None if args.hide_labels else {
                "sample_id": item["sample_id"],
                "defect_class": item["defect_class"],
                "defect_label": PRETTY[item["defect_class"]],
                "disposition": "-",
                "evidence_level": item["evidence_level"],
            },
            degradation=label,
        )
        truth = item["defect_class"]
        fused = payload["predicted"]["key"]
        vision = payload["vision"]["key"]
        text = payload["text"]["key"]
        row = {
            "index": i + 1,
            "sample_id": item["sample_id"],
            "truth": truth,
            "vision": vision,
            "text": text,
            "fused": fused,
            "vision_ok": vision == truth,
            "text_ok": text == truth,
            "fused_ok": fused == truth,
            "confidence": payload["predicted"]["confidence"],
            "evidence_level": item["evidence_level"],
            "latency_ms": payload["latency_ms"],
        }
        results.append(row)

        if args.hide_labels:
            print(f"{i+1:>2}. {item['sample_id']:<22} -> {PRETTY[fused]:<16} "
                  f"({row['confidence']:.1%})")
        else:
            mark = "ok" if row["fused_ok"] else "MISS"
            print(f"{i+1:>2}. {item['sample_id']:<22} truth={PRETTY[truth]:<16} "
                  f"vision={PRETTY[vision]:<16} text={PRETTY[text]:<16} "
                  f"fused={PRETTY[fused]:<16} {mark} ({row['confidence']:.1%})")

    n = len(results)
    acc = {k: sum(r[k] for r in results) / n for k in ("vision_ok", "text_ok", "fused_ok")}

    if args.hide_labels:
        print("\n--- reveal ---")
        for r in results:
            print(f"{r['index']:>2}. {r['sample_id']:<22} truth={PRETTY[r['truth']]:<16} "
                  f"fused={PRETTY[r['fused']]:<16} {'ok' if r['fused_ok'] else 'MISS'}")

    print(f"\nHeld-out accuracy on this draw (n={n}, seed={seed}):")
    print(f"  vision  {acc['vision_ok']:.3f}")
    print(f"  text    {acc['text_ok']:.3f}")
    print(f"  fused   {acc['fused_ok']:.3f}")

    out = args.out
    if out is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out = REPORTS / "tables" / f"blind_demo_{stamp}_seed{seed}.csv"
        if args.rotate:
            out = out.with_name(out.stem + f"_rot{args.rotate:g}" + out.suffix)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nscore sheet: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
