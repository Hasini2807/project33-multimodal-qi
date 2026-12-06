# 14 · Rubric Coverage Matrix

Maps every sub-criterion in the official **21CSE732P** mark distribution (100 marks) to the artefact
that satisfies it and the sentence to say when asked. Use this as the checklist before each
checkpoint; if a row's evidence cannot be opened in under 30 seconds, fix that before the review.

Source: `Mark Split 21CSE732P rubrics.pdf` — FP-I 10, FP-II 10, PBL-I 15, PBL-II 20, PBL-III 20,
R21 25.

---

## 1. FP-I — Weeks 1–3 (10 marks)

| Sub-criterion | Marks | Evidence | 30-second demo |
|---|---:|---|---|
| Understanding of the worklet's problem statement, USP & R&D component | 4 | [`docs/01_problem_framing.md`](01_problem_framing.md) §1–§3: context, stakeholders, five RQs, scope boundaries, success criteria | "The problem is not clean accuracy — it is when the note adds information the image lacks. The USP is controlled note reliability plus a no-harm fusion protocol." |
| Literature / public-dataset survey relevant to the worklet | 3 | [`docs/01`](01_problem_framing.md) §2; [`docs/11_public_datasets.md`](11_public_datasets.md); [report §2](../report/R21_final_report.md#2-literature-and-related-work) | Open `docs/11` §4: NEU-DET, SteelDefectX, IMDD-1M, MMAD, MVTec, GC10-DET compared on modality, size, licence, fit |
| Clarity of proposed approach & team work-plan | 3 | [`docs/04_methodology.md`](04_methodology.md); logbook checkpoint timeline; §1.3 system diagram | "Five systems, one held-out split, four studies, a demo, and a logbook that records the pivots." |

**Risk:** the rubric expects a *survey*, not one citation. `docs/11` compares seven datasets and
states why each rejected one fails the RQ.

---

## 2. FP-II — Weeks 4–6 (10 marks)

| Sub-criterion | Marks | Evidence | 30-second demo |
|---|---:|---|---|
| Dataset acquisition/construction plan (curated, augmented, synthesised) | 4 | [`docs/03_dataset_datasheet.md`](03_dataset_datasheet.md); `src/build_dataset.py`; `src/notes.py`; `scripts/download_neu_det.py`; [report §3](../report/R21_final_report.md#3-dataset) | "Public NEU-DET images plus a documented five-level note generator; deterministic, leakage-checked, reproducible from HF or Kaggle." |
| Tooling / tech-stack setup matching the catalog's specified stack | 3 | [`docs/02_data_and_tooling.md`](02_data_and_tooling.md); `requirements.txt`; `Makefile`; `src/config.py` | Show `make help`, `requirements.txt`, and the MPS device line on demo start-up |
| Research Logbook — first entries (including failed attempts) | 3 | [`docs/06_research_logbook.md`](06_research_logbook.md) Phases 0–2: note generator v0 duplicate failure (L1.2), v1 duplicate notes (L1.3), misleading "possible pass" (L1.4) | "The first two note generators failed; the logbook keeps both and says why they were replaced." |

**Risk:** a dataset plan that hides the synthetic notes. Lead with it: "images public, notes synthetic
and documented" is stronger than letting the examiner discover it.

---

## 3. PBL-I — Weeks 7–9 (15 marks)

| Sub-criterion | Marks | Evidence | 30-second demo |
|---|---:|---|---|
| Dataset finalised and documented (construction/augmentation methodology) | 5 | `data/processed/paired_dataset.csv` (1,797 rows, MD5 `5294c7f9…`); [`docs/03`](03_dataset_datasheet.md); `data/processed/dataset_manifest.json`; dataset gallery | Open the CSV, show 1,797 rows, then the manifest and the datasheet table |
| Working baseline model with initial results | 5 | [`docs/05_pbl1_results.md`](05_pbl1_results.md) §1–§2; `models/vision.pt`; `reports/metrics.json` | "ResNet-18 baseline: 0.978 clean, 0.978 macro-F1, 0.038 ECE; the text baseline is 0.922." |
| Research Logbook depth (iteration, pivots so far) | 5 | [`docs/06`](06_research_logbook.md) Phases 2–5: early fusion, late-fusion collapse (L4.1), two failed tuning attempts (L4.2–L4.3), challenge-set design (L5) | "The fusion collapsed to vision-only on clean validation; the logbook shows the two failed fixes before the no-harm constraint." |

**Risk:** "working baseline" means a *run*, not a plan. Keep `reports/metrics.json` open and be ready
to rerun `src.evaluate` live.

---

## 4. PBL-II — Weeks 10–12 (20 marks)

| Sub-criterion | Marks | Evidence | 30-second demo |
|---|---:|---|---|
| Comparative benchmark: ≥2 models/methods with results | 7 | [`docs/12_pbl2_benchmark_and_robustness.md`](12_pbl2_benchmark_and_robustness.md) §2–§3; five systems; [report §5](../report/R21_final_report.md#5-results) | "Five systems on one 180-image held-out set: vision 0.978, text 0.922, early/late/gated 1.000 clean; late beats vision by 16–40 pp under degradation." |
| Ablation or robustness test with results | 7 | [`docs/12`](12_pbl2_benchmark_and_robustness.md) §4–§7: degradation, low-data (10/25/100%), evidence-level, weight/temperature sensitivity | "Four studies, not one: 7 corruptions, 10% data reaches 83.9% harsh, misleading notes drive text to 0%, the full 101-point weight curve is published." |
| Research Logbook (failures/pivots) & progress vs plan | 6 | [`docs/06`](06_research_logbook.md) §"Checkpoint timeline and status", Phases 3–9, §"Decision summary" | "Eight documented pivots; each one reduced a claim. The timeline shows what slipped and what is ahead." |

**Risk:** the rubric says "ablation **or** robustness". We have four studies; do not let the
examiner think they are one experiment. Count them explicitly.

---

## 5. PBL-III — Weeks 13–15 (20 marks)

| Sub-criterion | Marks | Evidence | 30-second demo |
|---|---:|---|---|
| Final quantitative results (accuracy/precision/RMSE/mAP as applicable) | 8 | [`docs/13`](13_pbl3_final_system_and_demo.md) §3; `reports/metrics.json`; `reports/metrics.md`; 9 figures + 6 tables | Open `metrics.md`: clean, challenge, per-class, evidence, calibration, ablation in one page |
| Demo run live on previously unseen / held-out data | 7 | `app/app.py` (Flask); [`docs/13`](13_pbl3_final_system_and_demo.md) §5–§6; `scripts/blind_demo.py`; recorded runs seed 11 | "The demo gallery is the held-out test split; the blind harness draws at scoring time — 30-image draw: fusion 100%, each branch 93.3%." |
| Completeness against the worklet's full deliverables list | 5 | [`docs/13`](13_pbl3_final_system_and_demo.md) §7: 18-item checklist | Walk the checklist; every ✅ row has a path |

**Risk:** "previously unseen" must be defined. Say: train 1,437 / val 180 / test 180; test never used
for training or fusion tuning; the blind harness draws at scoring time. Do **not** claim cross-plant
generalisation.

---

## 6. R21 — Report and Viva (25 marks)

| Sub-criterion | Marks | Evidence | 30-second demo |
|---|---:|---|---|
| Final report — technical accuracy, completeness, structure | 10 | [`report/R21_final_report.md`](../report/R21_final_report.md): abstract, 9 sections, references, 3 appendices | Open the contents page, then §5 results and §7 limitations |
| Live viva — justify data/modelling decisions on the spot | 10 | [`docs/09_defence_pack.md`](09_defence_pack.md) (fact sheet, provenance, architecture, limitations, checklist); [`docs/10_viva_question_bank.md`](10_viva_question_bank.md) (230 Q&A incl. traps) | Answer the three trap questions below without notes |
| Research Logbook — semester-long trail of experiments & decisions | 5 | [`docs/06`](06_research_logbook.md): Phases 0–9, checkpoint timeline, decision summary, "what I would do differently" | "Every phase has a worked/failed/changed-direction marker; the decision table lists 13 choices and the rejected alternative." |

### 6.1 The three trap questions

| Trap | Correct answer |
|---|---|
| "Text-only beats your fusion on average. Why should I believe the fusion claim?" | "It does, 0.922 vs 0.913, because the notes are synthetic and never degraded. Fusion is a hedge against *both* channels failing: text is 0% on misleading notes and 22% on `none`; fusion is 100% on both. The claim is fusion vs vision, not fusion vs an oracle note." |
| "Your clean 100% is only 180 images. Is it real?" | "It is 4 discordant pairs, +2.2 pp, exact McNemar p = 0.125 — directional, not significant. I claim no harm and four fixed cases, not superiority. The robustness result is the one with a large, consistent effect." |
| "Isn't the note channel fake?" | "The note text is synthetic and documented; the images are public. No public paired steel image-and-note corpus exists at this scale — SteelDefectX's text is GPT-4o-generated and its label space differs. The synthetic channel is the object of study, not a hidden assumption, and replacing it is the first future-work item." |

### 6.2 Anti-shortcut checklist (the rubric's own framing)

The rubric warns that a generic AI-generated script with no experimental trail will not score. The
course's official **Universal Anti-Shortcut Checklist** is reproduced with per-item evidence in
[`docs/15_worklet_workbook.md`](15_worklet_workbook.md) §3. The expanded version:

| Signal | Where |
|---|---|
| A dataset was *built*, not just loaded | `src/build_dataset.py`, `src/notes.py`, datasheet, MD5 |
| Failures are preserved | logbook L1.2, L1.3, L1.4, L4.1–L4.3, L5.4, L7.6 |
| Alternatives were benchmarked, not assumed | 5 systems, 4 studies, full weight curve |
| Negative results are reported | early-fusion noise failure, text-only average win, ECE regression |
| Numbers are generated, not typed | `src.evaluate` → `metrics.json` → docs |
| Claims are bounded | McNemar p = 0.125, "no SOTA", "research prototype" |
| Public data is reproducible | HF + Kaggle routes, byte-identical verification |
| The demo is tested | 25 tests, including the empty-note fallback |

---

## 7. Self-assessment against the rubric

Conservative estimate, assuming the documents are read and the demo runs:

| Component | Marks available | Expected | Why not full |
|---|---:|---:|---|
| FP-I | 10 | 9 | Literature is solid but narrow to the steel/multimodal niche |
| FP-II | 10 | 9 | Tooling and logbook strong; no external dataset yet |
| PBL-I | 15 | 14 | Baseline and dataset complete; logbook very detailed |
| PBL-II | 20 | 18 | 5 systems + 4 studies; single-seed ablation costs a little |
| PBL-III | 20 | 18 | Demo works; "unseen" is same-distribution, not cross-plant |
| R21 | 25 | 22 | Report complete; viva depends on rehearsal; real-notes gap is the main deduction |
| **Total** | **100** | **~90** | |

The two deliberate deductions are the ones an honest examiner will find anyway: **synthetic notes**
and **single-seed ablation**. Naming them first is worth more than defending them.

---

## 8. Checkpoint-day checklist

| # | Check | Command / file |
|---:|---|---|
| 1 | Tests pass | `./.venv/bin/python -m pytest tests -q` → 25 passed |
| 2 | Demo starts and answers | `./.venv/bin/python app/app.py`; open `/healthz` |
| 3 | Metrics regenerate | `./.venv/bin/python -m src.evaluate` |
| 4 | Dataset fingerprint | 1,797 rows; MD5 `5294c7f9f845a483cac7d137a52126a4` |
| 5 | Blind harness runs | `./.venv/bin/python -m scripts.blind_demo --n 10 --seed 11` |
| 6 | No broken doc links | link check over `README.md` + `docs/*.md` |
| 7 | Report opens | `report/R21_final_report.md` |
| 8 | Logbook current | `docs/06` timeline row for this checkpoint says ✅ |
| 9 | Numbers agree | `metrics.md` vs report vs slides |
| 10 | One-sentence claim ready | "Fusion does not hurt clean accuracy and is 16–40 pp more robust; the note is a hedge, not an oracle." |
