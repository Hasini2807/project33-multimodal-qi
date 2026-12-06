# 15 · Student Project Selection and Tracking Workbook

Filled from the official **Applied AI in Manufacturing — Industry 5.0 Project Worklets**
workbook template (`Applied AI Industry Worklets Student Template.pdf`, Dr Surya), Worklet **33**,
Tier 4 Capstone.

The source workbook has four tabs. This document reproduces them in the same order, with the same
field names, so a reviewer can read it beside the PDF (or import the tables into the `.xlsx`).

| Template tab | Section here |
|---|---|
| Project Selection Form | [§1](#1-project-selection-form) |
| Deliverables Tracker | [§2](#2-deliverables-tracker) |
| Universal Anti-Shortcut Checklist | [§3](#3-universal-anti-shortcut-checklist) |
| Research Logbook | [§4](#4-research-logbook) |

> **Dates.** The semester calendar used is 20 Jul 2026 → 6 Nov 2026 (16 weeks), matching the
> checkpoint windows in [`docs/06`](06_research_logbook.md). If your section's calendar differs,
> shift the week labels; the sequence and the observations do not change.

---

## 1. Project Selection Form

*To be completed by the student team once a worklet has been finalised with the mentor/faculty guide.*

| Field | Entry |
|---|---|
| **Team / Batch Name** | Batch-1 / Slot-B (single-member project team) |
| **Team Members (Roll No. — Name)** | `[Roll No.]` — `[Name]` |
| **Mentor / Faculty Guide** | Dr. Udendharn |
| **Department** | Computer Science and Engineering |
| **Academic Semester** | B.E. CSE, Semester 5 · AY 2026-27 (Odd) |
| **Project Start Date** | 20 July 2026 (Week 1) |
| **Planned Completion Date** | 6 November 2026 (Week 16) |

### Worklet Selection

| Field | Entry |
|---|---|
| **Selected Worklet No. (1–40)** | **33** |
| **Project Title** | Multi-Modal Quality Inspection (Vision + NLP) |
| **Tier** | Tier 4 — Capstone |
| **Tech Stack** | Python 3.9 · PyTorch + torchvision (ResNet-18) · scikit-learn (TF-IDF + logistic regression) · Flask + SQLite (demo, feedback loop) · Pillow / NumPy / pandas · Matplotlib · pytest |

> The workbook note says *Project Title, Tier and Tech Stack are pulled automatically from the Worklet
> Catalog once a valid Worklet No. is entered.* The row above is that auto-populated entry.

### Sign-off

| Sign-off | Entry |
|---|---|
| **Student Team Signature / Date** | ______________________________ · ____________ |
| **Mentor / Faculty Guide Signature / Date** | ______________________________ · ____________ |

---

### 1.1 Catalog entry for Worklet 33 (source text, for reference)

Taken verbatim from the catalog tab so the form can be checked against the brief.

**Problem Statement.** *Quality decisions require both visual defect data and associated text-based
inspection notes, but these are currently reviewed separately with no combined decision logic.*

**USP (Value Proposition).** *Fuses visual and textual evidence into a single quality decision —
mirroring how a senior human inspector actually reasons.*

**R&D Component (why this can't be solved by prompting).** *Since paired image + note datasets for
this exact context don't publicly exist, students must construct a paired dataset by combining a
public defect-image dataset with synthetically generated realistic inspection notes (documented
generation methodology, e.g. template-based or LLM-assisted note synthesis with human review), then
design and benchmark at least two fusion architectures (early vs late fusion) against single-modality
baselines.*

**Deliverables.** Constructed paired image + inspection-note dataset with documented synthesis
methodology · Two benchmarked fusion architectures (early vs late fusion) vs single-modality
baselines · Combined-decision accuracy comparison report · Research logbook.

**Tech Stack (catalog).** *Python, CNN (vision) + NLP model, fusion architecture,
TensorFlow/PyTorch.*

### 1.2 How the final system answers the brief

| Catalog requirement | What was built | Evidence |
|---|---|---|
| Paired image + note dataset, documented synthesis | 1,797 NEU-DET images × deterministic five-level note generator `template-v1.0` (seed 2026); CSV MD5 `5294c7f9f845a483cac7d137a52126a4` | [`docs/03`](03_dataset_datasheet.md), `src/notes.py`, `data/processed/paired_dataset.csv` |
| ≥2 fusion architectures vs single-modality baselines | 5 systems: vision-only, text-only, early fusion, weighted late fusion, confidence-gated late fusion | [`docs/12`](12_pbl2_benchmark_and_robustness.md) §2–§3, `reports/metrics.json` |
| Combined-decision accuracy comparison | Clean + 7 degradations + low-data + evidence-level + weight/calibration sensitivity, with bootstrap CIs and exact McNemar | [`docs/12`](12_pbl2_benchmark_and_robustness.md) §4–§7, `reports/metrics.md` |
| Research logbook | Phases 0–10, 25 dated entries, 15-row decision summary, failure ledger | [`docs/06`](06_research_logbook.md), §4 below |

**Scope statement (what this worklet is not).** The text channel is synthetic, not real inspector
language; the system is not claimed to generalise across plants; there is no quality-grading or
pass/accept class, only the six NEU-DET defect classes. Those limits are declared in
[`docs/03`](03_dataset_datasheet.md) §7 and the report §7.

---

## 2. Deliverables Tracker

*Enter your Worklet No. below — the deliverables for that worklet will not auto-populate text-wrap rows
(Excel limitation on splitting text to rows), so copy the deliverable list from the Worklet Catalog tab
into column B, then track status here.*

**Worklet No.:** 33  **Project Title:** Multi-Modal Quality Inspection (Vision + NLP)

| # | Deliverable | Status | Remarks / Evidence Link | Date Completed |
|---:|---|---|---|---|
| 1 | Constructed paired image + inspection-note dataset with documented synthesis methodology | ✅ Complete | [`docs/03`](03_dataset_datasheet.md) datasheet; `src/notes.py`; `data/processed/paired_dataset.csv` (1,797 rows, MD5 `5294c7f9f845a483cac7d137a52126a4`); `data/processed/dataset_manifest.json` | 7 Aug 2026 |
| 2 | Two benchmarked fusion architectures (early vs late fusion) vs single-modality baselines | ✅ Complete | [`docs/12`](12_pbl2_benchmark_and_robustness.md) §1–§3; `src/fusion.py`; `models/early_fusion.pt`; `models/late_fusion.json`; vision + text baselines | 28 Aug 2026 |
| 3 | Combined-decision accuracy comparison report | ✅ Complete | [`docs/12`](12_pbl2_benchmark_and_robustness.md) §2–§7; [`docs/13`](13_pbl3_final_system_and_demo.md) §3; `reports/metrics.md`; 9 figures + 6 CSV tables; paired Δ +2.22 pp (p = 0.125) | 18 Sep 2026 |
| 4 | Research logbook | ✅ Complete | [`docs/06`](06_research_logbook.md) Phases 0–10; §4 below; 15-row decision summary; 8-row failure ledger | 30 Oct 2026 |
| 5 | Robustness / ablation study with results *(course rubric, PBL-II)* | ✅ Complete | 7-condition `degrade-v1.0` challenge set; low-data 10/25/100 %; evidence-level study; 101-point fusion-weight curve | 25 Sep 2026 |
| 6 | Explainability + working demo + human-in-the-loop feedback *(PBL-III)* | ✅ Complete | `app/app.py` (Flask, Grad-CAM, note attribution); `app/store.py` (SQLite predictions + feedback); `/dashboard`; `scripts/blind_demo.py` | 23 Oct 2026 |
| 7 | Automated tests and reproducibility *(PBL-III / R21)* | ✅ Complete | `tests/` — 25 passing; `Makefile` (`check`, `test`, `demo`, `blind`, `evaluate`, `ablation`); `requirements.txt` | 30 Oct 2026 |
| 8 | Final report, rubric map and viva pack *(R21)* | ✅ Complete | [`report/R21_final_report.md`](../report/R21_final_report.md); [`docs/14`](14_rubric_coverage.md); [`docs/09`](09_defence_pack.md); [`docs/10`](10_viva_question_bank.md) | 6 Nov 2026 |

**Status legend:** ✅ complete · 🟡 in progress · ⛔ blocked · ⬜ not started.

Rows 1–4 are the worklet's own deliverables; rows 5–8 are the course-level requirements that the same
artefacts satisfy. Every row resolves to a file that exists in the repository — nothing here is a
placeholder.

---

## 3. Universal Anti-Shortcut Checklist

*Applies to every worklet. The checklist exists because a generic AI-generated script with no
experimental trail does not demonstrate the intended competencies.*

| # | Check | Verdict | How this project satisfies it |
|---:|---|---|---|
| 1 | Dataset is constructed, synthesized, or substantially augmented — not used as-is off the shelf | ✅ | Public NEU-DET **images** are paired with a purpose-built, deterministic five-level note generator (`template-v1.0`, seed 2026), plus a 7-condition degradation set and a 10/25 % low-data split. The pairing is the constructed artefact; it does not exist off the shelf. → [`docs/03`](03_dataset_datasheet.md), `src/notes.py`, `src/challenge.py` |
| 2 | At least one comparative benchmark (vs. an alternative method/model/architecture) is included, with results | ✅ | **Five** systems on one held-out 180-image split: vision-only, text-only, early fusion, weighted late fusion, gated late fusion. Clean, 7 degraded conditions, per-class F1, NLL/ECE, bootstrap CIs, exact McNemar. → [`docs/12`](12_pbl2_benchmark_and_robustness.md) §2–§3, `reports/metrics.md` |
| 3 | An ablation or robustness test is included, showing what happens when a key component is removed or degraded | ✅ | **Four** studies: (a) camera degradation, 7 conditions; (b) low-data ablation 10/25/100 %; (c) note-reliability ablation across five evidence levels (misleading notes drive text to 0 %); (d) fusion-weight and temperature sensitivity, 101-point curve. → [`docs/12`](12_pbl2_benchmark_and_robustness.md) §4–§7 |
| 4 | Research logbook shows iteration — failed attempts, parameter changes, design pivots | ✅ | Phases 0–10 with explicit ❌/🔁 markers: note generator v0 (contradictory notes), v1 (35 duplicate notes), misleading `pass` category error, clean-only fusion collapse to `w_vision = 1.0`, two rejected tuning protocols, early-fusion noise failure, empty-note fallback that was not implemented. 15-row decision summary. → [`docs/06`](06_research_logbook.md) |
| 5 | Live viva can probe *why* a specific data/modeling choice was made, not just what was built | ✅ | 230-question bank with answers; defence pack with provenance and rejected alternatives; every design choice has a "why / alternative rejected" row. Trap answers are rehearsed in [`docs/14`](14_rubric_coverage.md) §6.1. → [`docs/09`](09_defence_pack.md), [`docs/10`](10_viva_question_bank.md) |
| 6 | Demo / evaluation is run on data not previously shown, not a rehearsed run | ✅ | The demo gallery is the 180-image test split (never trained on, never used for fusion tuning). `scripts/blind_demo.py` draws items **at scoring time**, can hide labels until each call, and runs the production `app.predict_payload` path. Two recorded draws with seeds. → [`docs/13`](13_pbl3_final_system_and_demo.md) §5–§6 |

**Honest gaps, stated rather than hidden:** the note text is synthetic (no public paired
image + inspector-note corpus exists at this scale); the ablation uses one seed per cell; validation
is same-distribution, not cross-plant. These are the first three future-work items in the report, not
undisclosed weaknesses.

---

## 4. Research Logbook

*Log every experiment, including failed attempts and dead ends — this record carries significant
evaluation weight during the viva.*

Columns follow the workbook: **Date · Activity / Experiment · Observation / Result · Decision / Pivot
Taken · Next Steps**. The long-form narrative for each row is in
[`docs/06_research_logbook.md`](06_research_logbook.md); the entry IDs (L1.2, L4.1, …) point to it.

| Date | Activity / Experiment | Observation / Result | Decision / Pivot Taken | Next Steps |
|---|---|---|---|---|
| W1 · 20 Jul | Read the 40-worklet catalog; compared 1 (surface classification), 9 (quality grading), 12 (YOLO detection) and 33 (multimodal inspection) | 1 and 9 are image-only; 12 adds localisation but no text; **33** requires a constructed paired dataset *and* ≥2 fusion architectures vs single-modality baselines | **Selected Worklet 33, Tier 4 Capstone.** Scope fixed to classification (not segmentation/detection) | Write the problem statement, USP and RQs (Phase 0) |
| W1–2 · 27 Jul | Surveyed public options: NEU-DET, MVTec AD, DAGM, GC10-DET, SteelDefectX, IMDD-1M, MMAD | No public corpus pairs steel images with real inspector notes at this scale. MVTec/DAGM are images-only; SteelDefectX's text is GPT-4o-generated with a different label space; IMDD-1M is 1.24 M pairs and far too broad | **Public images + documented synthetic notes**, with the note generator treated as an object of study (evidence levels), not a hidden assumption | Acquire NEU-DET and parse annotations (Phase 1) |
| W3 · 3 Aug | Downloaded the corrected NEU-DET mirror (HF, DOI `10.57967/hf/10536`); parsed VOC boxes | 1,797 images, 6 classes, 4,177 boxes after duplicate removal, canonical 1,437/180/180 split. Filename key `rolled-in_scale` did not match the class key `rolled_in_scale` | Kept the mirror's seeded split for comparability; added a filename-normalisation map | Build the note generator (L1.2) |
| W3 · 4 Aug | Note generator **v0** — free-form templates concatenating observation + location + action | ❌ Contradictory notes ("no defect visible" + "scrap"), actions drawn from the wrong class policy, `none` notes carrying a location. Label leakage risk between splits | 🔁 Action now drawn from the **disposition** bucket; `none` uses a header/footer-only branch; validation rejects empty/contradictory notes | Rebuild and check duplicates (L1.3) |
| W3 · 4 Aug | Note generator **v1** — first full build | ❌ **35 exact duplicate notes**: the text model could memorise string → class, inflating text accuracy | 🔁 Expanded the template combination space and added a deterministic disambiguation suffix from `sample_id`; rebuild → **0 duplicates**, now enforced by a test | Fix the misleading-note category error (L1.4) |
| W4 · 10 Aug | Reviewed the `misleading` evidence level | ❌ It could say "possible pass", but NEU-DET has no defect-free images — a category error the image cannot resolve | 🔁 Misleading notes now name a **different real defect**, excluding the true class — the realistic human error | Full dataset validation (L1.5) |
| W4 · 11 Aug | Dataset validation pass | ✅ 1,797 rows · 0 missing · 0 duplicate images · 0 sources in >1 split · 0 unreadable · 0 empty notes · 0 duplicate notes · 30 test images/class. CSV MD5 `5294c7f9…` | **Froze the dataset artefacts.** Fixed seed 2026, committed CSV, manifest written | Train the vision baseline (Phase 2) |
| W5 · 17 Aug | Vision baseline: ResNet-18, 160×160, ImageNet init, label smoothing 0.05, AdamW 3e-4 | Validation macro-F1 reached **1.000 at epoch 1**; stopped at epoch 7 with the epoch-1 checkpoint. No gain from a larger backbone on 1,437 images | Kept ResNet-18 @160. Deliberately rejected ViT / 224 px — compute and variance without measured gain | Text baseline (L2.2) |
| W6 · 24 Aug | Text baseline: TF-IDF word(1–2) + char(3–5) → multinomial LR; swept `C ∈ {0.1 … 10}` on validation | `C = 1.0`; validation macro-F1 0.9057, NLL 0.391. **Surprise:** text reaches 0.922 on test — because notes are generated from the label | Recorded the caveat instead of "fixing" the generator: text strength is partly a statement about synthesis. Char n-grams handle the 13.3 % typo rate | Early fusion (Phase 3) |
| W7 · 31 Aug | Early fusion: 512-d image embedding ⊕ 256-d text projection → MLP, joint fine-tune | Clean **1.000**, NLL 0.0486, ECE 0.047 — best-calibrated multimodal model. Trained to epoch 7 (best epoch 2) | Kept as the architecture to beat; no early claim that it is the default | Late fusion and weight tuning (Phase 4) |
| W8 · 7 Sep | Late fusion tuned on **clean** validation only | ❌ Collapsed to `w_vision = 1.0` — the note was switched off, so it was not multimodal at all | 🔁 Rejected clean-only tuning. Tune on clean **+ degraded** validation (L4.1) | Retune (L4.2) |
| W8 · 8 Sep | Tuned on degraded validation only, no constraint | Mean validation macro-F1 **0.931** at `w_vision = 0.25`, but clean accuracy lost **4.5 pp** | ❌ Rejected: a plant will not accept a clean-accuracy regression for a degraded-mode gain | Add a no-harm constraint (L4.3) |
| W9 · 14 Sep | **No-harm protocol:** keep weights within 1 pp of the clean optimum, then maximise mean macro-F1 over clean + 5 degraded validation sets | Eligible band `w_vision ∈ [0.49, 1.00]` (52 of 101 points); selected **0.49 / 0.51**, T_v 0.50, T_t 0.70. Cost of the guarantee: ~7.5 pp mean validation vs the unconstrained optimum | ✅ **Accepted as the default fusion.** Published the full 101-point curve instead of only the chosen point | Gated variant and challenge set (L4.5 / Phase 5) |
| W9 · 15 Sep | Challenge set **v1**: a single "noise" condition | ❌ Did not separate global appearance changes from high-frequency corruption; one number hid opposite failure modes | 🔁 `degrade-v1.0`: **7 conditions × 3 severities**, deterministic seeds from `(sample_id, kind, version)`, notes unchanged | Run the benchmark (L5.3) |
| W9 · 18 Sep | Full degradation benchmark, 5 systems × 8 conditions | Vision 0.456 on `harsh`; late fusion **0.856** (+40.0 pp). **Early fusion 0.306 on sensor noise** — worse than either branch. Text-only wins the mean (0.922 vs 0.913) | 🔁 **Late fusion becomes the default.** Early fusion reported as the conditional winner, noise collapse reported, not hidden. Text-only win stated before the examiner asks | Low-data ablation (Phase 6) |
| W10 · 25 Sep | Low-data ablation: retrain V/T/E/L on 10 % (144) and 25 % (360) of training; evaluate clean + harsh | Late fusion on **144 images** = **0.839 harsh**; vision on **1,437** = 0.456. 25 % vision (0.306) is *worse* than 10 % (0.444) — single-seed variance | Interpret only the 10 % vs 100 % contrast; disclose one seed per cell; multi-seed deferred to future work | Explainability + demo (Phase 7) |
| W11 · 1 Oct | Grad-CAM in the demo | ❌ `RuntimeError: cannot register a hook on a tensor that doesn't require gradient` — inference runs under `torch.no_grad()` | 🔁 Added a capture flag set only inside `GradCAM.generate()` plus a `requires_grad` guard; `generate()` runs outside `no_grad` | Fix text attribution (L7.2) |
| W11 · 2 Oct | Text attribution panel | ❌ Raw features leaked the vectoriser prefix (`word__hairline`, `char__air`) and word/char duplicates crowded the panel | ✅ Strip prefixes, de-duplicate by surface form, keep the top 8 tokens | Demo import + fallback (L7.3/L7.6) |
| W11 · 2 Oct | Empty-note path in the demo | ❌ The UI promised "falls back to vision" but the code still blended `0.49·p_vision + 0.51·p_text` on `""`, so text returned its class prior | 🔁 `has_note = bool(note.strip())`; weight 1.0/0.0, `used_text = false`; new test `test_empty_note_falls_back_to_vision` → **25 tests** | Documentation pass (Phase 8) |
| W12 · 8 Oct | `pytest` on the demo | ❌ `ModuleNotFoundError: app.app; 'app' is not a package` — pytest shadows the package with `app/app.py` | 🔁 Load the app by file path in `tests/conftest.py`, mirroring `python app/app.py` instead of fighting pytest | Numbers and link audit (L8.1) |
| W12 · 9 Oct | Cross-checked every number in the docs against `reports/metrics.json`; ran a link audit | README quoted **+2.0 pp** from an earlier run; regenerated metrics give **+2.22 pp**, CI [+0.56, +4.44]. 85 relative links checked | 🔁 Rule adopted: `make evaluate` is the source of truth; docs quote generated files, never retyped numbers. 0 broken links | Kaggle verification (Phase 9) |
| W13 · 15 Oct | Compared the Kaggle mirror (`kaustubhdikshit/neu-surface-defect-database`) with the HF copy | ✅ **1,797 / 1,797 images SHA-256 identical**; the 3 extra Kaggle images are exactly the duplicates the corrected mirror removes; rebuild reproduces the CSV MD5 byte-for-byte | 🔁 Kept HF as primary; added Kaggle as a **documented second acquisition route** (`--source kaggle`). Did **not** swap datasets or use Kaggle's 240/60 folders | Blind held-out harness (Phase 10) |
| W14 · 22 Oct | Built `scripts/blind_demo.py`; first run failed | ❌ `KeyError: 'evidence_level'` in the sample dict; draws were not reproducible | 🔁 Fixed the payload, added `--seed`, `--hide-labels`, `--rotate`, and CSV score sheets. Clean n = 30, seed 11: vision 0.933 / text 0.933 / **fused 1.000** | Record a second, harder draw |
| W14 · 23 Oct | Blind draw with **25° rotation** (outside the ±12° training augmentation), n = 15, seed 11 | Vision 0.867 / text 0.867 / **fused 0.933**. The single miss is a case where **both** branches were wrong (vision → pitted surface, note → scratches) | Reported as the correct failure mode: fusion is a hedge, not an oracle. Kept n = 30/15 as demonstrations, not benchmarks | Package PBL-III (L10.2) |
| W15 · 30 Oct | Wrote the PBL-II pack, PBL-III pack, R21 report and rubric map from `metrics.json` | 5-system benchmark, 4 studies, 8-row failure ledger, 18-item deliverables checklist, 9 report sections. PDF export blocked — `pandoc` not installed | Markdown is the source of truth; PDF/DOCX export is a manual step. Every rubric sub-criterion mapped to a file | Final QA (W16) |
| W16 · 5–6 Nov | Final QA: tests, dataset check, links, live demo, blind harness | ✅ 25 passed · 1,797 images / 1,797 annotations / 6 classes · 0 broken links · `/healthz` OK · `/` 200 · prediction `crazing 0.997` in 158 ms · `make blind` fused 1.000 | Submission package frozen. Remaining items are human: fill name/roll number, rehearse the five-minute demo | Viva rehearsal (`docs/07` §9, `docs/14` §6.1) |

### 4.1 Decision register (compressed)

The 15 decisions that shaped the final system, each with the alternative that was rejected. The
full table, with reasoning, is in [`docs/06`](06_research_logbook.md#decision-summary).

| # | Decision | Alternative rejected | Why |
|---:|---|---|---|
| 1 | NEU-DET + synthetic notes | MVTec, DAGM, fully synthetic | real visual difficulty + a plausible text channel |
| 2 | Mirror's canonical split | re-split | comparability; test set already small |
| 3 | Template notes | LLM from the start | exact evidence control, no hallucinated labels |
| 4 | ResNet-18 @ 160 px | ViT, larger CNN, 224 px | data size, speed, no measured gain |
| 5 | TF-IDF + LR | BERT / DistilBERT | tiny data, interpretability, typo robustness |
| 6 | Five evidence levels | binary relevant / irrelevant | makes the modality interaction measurable |
| 7 | Robustness-aware late fusion | clean-only or unconstrained degraded tuning | clean-only collapses; unconstrained harms clean |
| 8 | 1 pp no-harm tolerance | 0, 2 pp, cost-weighted | explicit, inspectable, curve published |
| 9 | Seven degradations | one "noise" condition | separates appearance change from high-frequency corruption |
| 10 | Report the early-fusion noise failure | hide it / drop early fusion | it is the most interesting architecture result |
| 11 | Keep the gated variant, recommend weighted | report only the winner | honest comparison; gated does not dominate |
| 12 | Local Flask + SQLite | cloud deploy | no auth/secrets burden; the feedback loop is the point |
| 13 | Load the demo by path in tests | fight pytest imports | mirrors production invocation |
| 14 | Kaggle as a second acquisition route | replace HF / train on Kaggle's 240/60 | byte-identical verification; access resilience |
| 15 | Blind harness reuses `app.predict_payload` | separate scoring code | the thing scored is the thing shipped |

---

## 5. How to use this in the review

1. **Open this file first** if the examiner asks for the workbook — it is the four-tab template,
   filled.
2. **Point at §2** when asked "where are the deliverables?" — eight rows, eight working evidence
   links.
3. **Point at §3** when asked "is this a real project or a generated script?" — the six anti-shortcut
   checks are the answer, each with a file.
4. **Point at §4** when asked "what failed?" — the ❌/🔁 rows are the viva currency; do not skip to
   the successful ones.

Commands that regenerate the evidence:

```bash
make check     # 1,797 images / 1,797 annotations / 6 classes
make test      # 25 passed
make evaluate  # regenerates metrics.json, metrics.md, figures, tables
make blind     # fresh held-out draw, scored live
```
