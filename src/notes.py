"""Synthetic inspection-note generator (template-based, documented v1.0).

Why template-based instead of an LLM?
-------------------------------------
The paired dataset needs *controlled* evidence strength so that early/late
fusion can be studied. A template generator gives us exact control over:
  * how explicit the textual evidence is (explicit / vague / ambiguous /
    misleading / absent),
  * how noisy the surface form is (typos, abbreviations, truncation),
  * perfect alignment with the image label (no hallucinated labels).

The generator is deliberately not a language model: every note can be traced
back to a template + slots, which is exactly the "documented synthesis
methodology" the worklet asks for. An LLM-assisted paraphrase layer is left as
an optional extension (see scripts/paraphrase_notes.py, planned for PBL-II).

Evidence levels
---------------
explicit    : names the defect family unambiguously
vague       : hints at a surface problem without naming the family
ambiguous   : phrase that overlaps two visually similar families
misleading  : names a *different* defect family (human error / camera mix-up)
none        : routine log line with no defect information

The mix is configurable via EVIDENCE_MIX and is reported in the datasheet.
"""
from __future__ import annotations

import random
import textwrap
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .config import DISPOSITION

GENERATOR_VERSION = "template-v1.0"

# Probability of each evidence level. Tuned in the logbook: v0.1 was almost
# all explicit (text-only accuracy 98%, fusion had nothing to learn); v0.2 was
# too noisy (text-only 48%). This mix targets a realistically imperfect
# inspector while keeping the signal usable.
EVIDENCE_MIX = {
    "explicit": 0.62,
    "vague": 0.18,
    "ambiguous": 0.10,
    "misleading": 0.06,
    "none": 0.04,
}

EXPLICIT: Dict[str, List[str]] = {
    "crazing": [
        "fine network of hairline cracks",
        "craze pattern across the surface",
        "web-like micro-cracking",
        "heat-check crazing",
        "dense hairline crack network",
    ],
    "inclusion": [
        "dark elongated inclusion",
        "embedded non-metallic particle",
        "slag inclusion streak",
        "black inclusion in the strip",
        "foreign particle rolled into the surface",
    ],
    "patches": [
        "irregular oxide patch",
        "patchy scale discolouration",
        "uneven grey surface patch",
        "localised patch of scale",
        "blotchy oxide patch",
    ],
    "pitted_surface": [
        "cluster of small pits",
        "pitted surface",
        "pinpoint depressions",
        "rough pitted area",
        "shallow pit cluster",
    ],
    "rolled_in_scale": [
        "rolled-in scale",
        "scale pressed into the strip",
        "laminated scale band",
        "dark rolled-in scale",
        "scale embedded during rolling",
    ],
    "scratches": [
        "linear scratch",
        "abrasion and scoring",
        "gouge along the strip",
        "fine parallel scratches",
        "mechanical scratch mark",
    ],
    "pass": [
        "no visible defect",
        "surface within specification",
        "clean strip surface",
        "no abnormality observed",
        "surface finish acceptable",
    ],
}

VAGUE: Dict[str, List[str]] = {
    "crazing": ["fine texture irregularity", "hairline surface marking", "localised surface cracking tendency"],
    "inclusion": ["dark speck in the surface", "small embedded contamination", "isolated dark inclusion-like mark"],
    "patches": ["surface discolouration", "uneven grey appearance", "localised oxide marking"],
    "pitted_surface": ["rough surface texture", "small surface depressions", "uneven surface finish"],
    "rolled_in_scale": ["surface contamination", "dark surface band", "scale-like residue"],
    "scratches": ["shallow surface marks", "linear surface irregularity", "cosmetic surface marking"],
    "pass": ["surface looks acceptable", "no obvious issue", "finish appears normal", "minor reflection only"],
}

AMBIGUOUS: Dict[str, List[str]] = {
    "crazing": ["fine linear marks, aetiology unclear", "possible hairline scratches or cracking"],
    "inclusion": ["dark spot, ?inclusion vs pit", "small dark mark, nature unclear"],
    "patches": ["surface discolouration, ?scale vs oxide patch", "grey patch, classify offline"],
    "pitted_surface": ["small depressions, ?pits vs inclusions", "rough spots, cause uncertain"],
    "rolled_in_scale": ["surface contamination, ?scale vs oil residue", "dark band, ?rolled scale"],
    "scratches": ["surface marks, ?scratch vs crazing", "linear marks, depth not confirmed"],
    "pass": ["slight reflection, possible cosmetic mark — not confirmed", "minor mark, likely lighting artefact"],
}

MISLEADING_PREFIX = ["possible ", "cannot rule out ", "looks like ", "? ", "suspected "]

SEVERITY = [
    "mild",
    "moderate",
    "pronounced",
    "intermittent",
    "localised",
]

LOC_X = [
    (0.34, "operator-side third"),
    (0.67, "centre"),
    (1.01, "drive-side third"),
]
LOC_Y = [
    (0.34, "entry end"),
    (0.67, "mid-strip"),
    (1.01, "exit end"),
]

HEADERS = [
    "Visual check:",
    "Inspection remark:",
    "Note:",
    "Surface inspection —",
    "Post-roll check:",
    "Shift note:",
    "QC observation:",
    "Line 2 inspection:",
]

ACTIONS = {
    "scrap": ["segregated for scrap", "raised to shift supervisor", "marked for offline confirmation"],
    "rework": ["flagged for rework", "sent to surface conditioning", "raised for rework"],
    "hold_for_review": ["held for manual review", "kept aside for re-inspection", "referred to QA"],
    "accept": ["released to packing", "continued to dispatch", "no action required"],
}

INSPECTORS = [
    "R. Kumar",
    "A. Singh",
    "M. Fernandes",
    "S. Iyer",
    "P. Das",
    "J. Mathew",
    "N. Rao",
]
SHIFTS = ["A", "B", "C"]


@dataclass
class NoteSpec:
    text: str
    evidence_level: str
    style: str
    has_typo: bool
    n_words: int


def _location(bbox: Optional[Tuple[float, float, float, float]]) -> str:
    """Turn a VOC bbox into a human location phrase."""
    if not bbox:
        return "location not recorded"
    x1, y1, x2, y2 = bbox
    cx = ((x1 + x2) / 2.0) / 200.0
    cy = ((y1 + y2) / 2.0) / 200.0
    xlab = next(lab for thr, lab in LOC_X if cx < thr)
    ylab = next(lab for thr, lab in LOC_Y if cy < thr)
    if xlab == "centre" and ylab == "mid-strip":
        return "centre of the strip"
    return f"{xlab}, {ylab}"


def _typo(word: str, rng: random.Random) -> str:
    if len(word) < 5:
        return word
    chars = list(word)
    op = rng.choice(["swap", "drop", "double"])
    i = rng.randrange(1, len(chars) - 2)
    if op == "swap":
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    elif op == "drop":
        del chars[i]
    else:
        chars.insert(i, chars[i])
    return "".join(chars)


def _apply_style_noise(
    text: str,
    rng: random.Random,
    defect_class: str,
    protect: List[str],
) -> Tuple[str, bool]:
    """Surface-form noise. Class cue words are usually protected so that the
    text model can still learn, but occasionally we let a typo hit them."""
    has_typo = False
    lower = rng.random() < 0.12
    abbrev = rng.random() < 0.12
    typo = rng.random() < 0.14

    if abbrev:
        replacements = {
            "surface": "surf",
            "inspection": "insp",
            "approximately": "~",
            "observation": "obs",
            "specification": "spec",
            "localised": "local.",
            "operator-side": "OS",
            "drive-side": "DS",
        }
        for a, b in replacements.items():
            text = text.replace(a, b)

    if typo:
        words = text.split(" ")
        candidates = [
            i
            for i, w in enumerate(words)
            if len(w) >= 5 and not any(p.lower() in w.lower() for p in protect)
        ]
        if candidates:
            i = rng.choice(candidates)
            words[i] = _typo(words[i], rng)
            has_typo = True
            text = " ".join(words)

    if lower:
        text = text.lower()

    if rng.random() < 0.05 and len(text) > 30:
        cut = rng.randint(18, min(35, len(text) - 5))
        text = text[:-cut].rstrip(" ,;.") + "…"

    if rng.random() < 0.08:
        text = text + " " + rng.choice(["...", "—", "(see photo)", "[illegible]"])

    return text, has_typo


def generate_note(
    sample_id: str,
    defect_class: str,
    bbox: Optional[Tuple[float, float, float, float]],
    seed: int = 2026,
    evidence_mix: Optional[Dict[str, float]] = None,
) -> NoteSpec:
    """Generate one note. Deterministic given (sample_id, seed)."""
    rng = random.Random(f"{seed}:{sample_id}:{GENERATOR_VERSION}")
    mix = evidence_mix or EVIDENCE_MIX
    levels, weights = zip(*mix.items())
    evidence = rng.choices(levels, weights=weights, k=1)[0]

    loc = _location(bbox)
    style = rng.choices(
        ["terse", "logbook", "verbose", "chatty"],
        weights=[0.34, 0.36, 0.2, 0.1],
        k=1,
    )[0]

    protect: List[str] = []
    if evidence == "explicit":
        obs = rng.choice(EXPLICIT[defect_class])
        protect = obs.split(" ")[:2]
        if defect_class != "pass" and rng.random() < 0.55:
            obs = f"{rng.choice(SEVERITY)} {obs}"
    elif evidence == "vague":
        obs = rng.choice(VAGUE[defect_class])
    elif evidence == "ambiguous":
        obs = rng.choice(AMBIGUOUS[defect_class])
    elif evidence == "misleading":
        wrong = rng.choice([c for c in EXPLICIT if c not in (defect_class, "pass")])
        obs = rng.choice(MISLEADING_PREFIX) + rng.choice(EXPLICIT[wrong])
        protect = ["possible", "cannot", "looks", "suspected"]
    else:
        obs = rng.choice(
            [
                "no remarks",
                "routine check completed",
                "shift log only",
                "no abnormality recorded",
                "nothing flagged at this station",
            ]
        )

    action = rng.choice(ACTIONS[DISPOSITION.get(defect_class, "hold_for_review")])
    coil = f"C-{rng.randint(1000, 9999)}"
    meta_bits = [
        f"Coil {coil}",
        f"Shift {rng.choice(SHIFTS)}",
        f"Line {rng.randint(1, 3)}",
        f"Inspector {rng.choice(INSPECTORS)}",
        f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}",
    ]
    rng.shuffle(meta_bits)
    meta = ", ".join(meta_bits[: rng.randint(2, 4)])

    header = rng.choice(HEADERS)
    templates = {
        "terse": [
            "{obs_cap}; {loc}. {action}. {meta}.",
            "{obs_cap} {loc}. {meta}.",
            "{obs_cap}. {loc_cap}. {meta}.",
        ],
        "logbook": [
            "{meta}. {obs_cap} {loc}. {action}.",
            "{header} {obs} {loc}; {action}. {meta}.",
            "{meta} — {obs} {loc}. {action}.",
        ],
        "verbose": [
            "{header} {obs_cap} {loc}. The condition {severity_note}. {action}. {meta}.",
            "{header} {obs_cap}, {loc}. {action} after visual confirmation. {meta}.",
        ],
        "chatty": [
            "{header} {obs_cap} {loc}, {action}; {meta}.",
            "{obs_cap} near {loc} — {action}. {meta}.",
        ],
    }
    severity_note = rng.choice(
        ["is visible at normal viewing distance", "is confined to a small area", "warrants a second look"]
    )
    if evidence == "none":
        # A routine log line has no defect observation and therefore no
        # location phrase — otherwise the note reads as nonsense.
        text = rng.choice(
            [
                "{meta}. No remarks.",
                "Routine check completed. {meta}.",
                "{meta} — nothing flagged at this station.",
                "Shift log only; {meta}.",
                "{header} No remarks. {meta}.",
            ]
        ).format(meta=meta, header=header)
    else:
        text = rng.choice(templates[style]).format(
            obs=obs,
            obs_cap=obs[0].upper() + obs[1:],
            loc=loc,
            loc_cap=loc[0].upper() + loc[1:],
            action=action,
            meta=meta,
            header=header,
            severity_note=severity_note,
        )

    # Tidy duplicated punctuation / spaces.
    text = text.replace("..", ".").replace("  ", " ").strip()
    text = textwrap.shorten(text, width=260, placeholder="…")

    text, has_typo = _apply_style_noise(text, rng, defect_class, protect)
    return NoteSpec(
        text=text,
        evidence_level=evidence,
        style=style,
        has_typo=has_typo,
        n_words=len(text.split()),
    )
