# Multi-Modal Quality Inspection — Vision + NLP

### Fusing camera images with inspector notes for hot-rolled steel strip

[![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-25%20passing-brightgreen)](tests/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Release](https://img.shields.io/github/v/release/Hasini2807/project33-multimodal-qi?color=6f42c1)](https://github.com/Hasini2807/project33-multimodal-qi/releases/tag/v1.0)
[![Worklet](https://img.shields.io/badge/worklet-33%20%C2%B7%20Tier%204-6f42c1)](docs/15_worklet_workbook.md)

A hot-rolled steel coil is inspected by a camera *and* by a human who writes a short shift note.
Today those two signals are reviewed separately. This project asks a narrow, testable question:

> **When does the inspector's note add information the image does not have — and when does it mislead?**

![Live demo: clean camera, harsh camera, and note cleared](docs/media/demo_states.gif)

*The same held-out coil in three states. Clean: both branches agree. Harsh: vision collapses to
28.5%, the note rescues the call at 60.1%. Note cleared: the documented vision-only fallback runs,
and the UI says so.*

| Setting | Vision only | Text only | Early fusion | Late fusion |
|---|---|---|---|---|
| Clean NEU-DET test (n = 180) | 97.8% | 92.2% | **100%** | **100%** |
| **Pooled over 8 camera conditions** | 77.0% | 92.2% | 86.3% | **91.3%** |
| Harsh camera degradation | 45.6% | 92.2% | 74.4% | **85.6%** |
| Only 10% of training images, harsh camera | 44.4% | 87.8% | 45.6% | **83.9%** |
| Worst single condition | 45.6% | 92.2% | **30.6%** | **77.2%** |

![Robustness under camera degradation](reports/figures/challenge_robustness.png)

**The honest headline.** Clean accuracy is saturated — three systems tie at 100% — so the claim is
*not* state of the art. Under seven camera degradations late fusion is **+14.3 points** over vision
on the pooled mean, has **no catastrophic failure mode**, and reaches **83.9%** under harsh
degradation when trained on only 144 images (vision with all 1,437 images: 45.6%). The paired clean
gain is +2.2 pp with exact McNemar **p = 0.125**: "no harm and four fixed cases", not superiority.
Early fusion wins on mild corruptions but **collapses to 30.6% on sensor noise** — the most
interesting architecture result in the project.

```bash
make check && make test && make demo     # → http://127.0.0.1:5001
```

> New to the topic? Read [`docs/07_viva_study_guide.md`](docs/07_viva_study_guide.md). It teaches
> every concept from scratch, with a 7-day plan and 30 viva questions.

---

## 0. Why this repository is worth reading

| Signal | Where |
|---|---|
| **A dataset was built, not just loaded** — 1,797 public images paired with a deterministic five-level note generator and a 7-condition degradation set | [`docs/03`](docs/03_dataset_datasheet.md), `src/notes.py`, `src/challenge.py` |
| **Five systems, one held-out split** — vision, text, early, late, gated; bootstrap CIs and exact McNemar | [`docs/12`](docs/12_pbl2_benchmark_and_robustness.md) |
| **Four independent studies** — degradation, low data, note reliability, fusion sensitivity (101-point curve) | [`docs/12`](docs/12_pbl2_benchmark_and_robustness.md) §4–§7 |
| **Negative results kept** — early-fusion noise collapse, text-only average win, late-fusion ECE regression | [`docs/06`](docs/06_research_logbook.md) |
| **Explainable live demo** — Grad-CAM, note-token attribution, branch votes, empty-note fallback, SQLite feedback | `app/` |
| **Reproducible public data** — Hugging Face and Kaggle routes verified byte-identical; CSV MD5 pinned | [`docs/11`](docs/11_public_datasets.md) |
| **Tested** — 25 invariants, including the empty-note fallback that the UI promises | `tests/` |

---

## 1. What is in the package

| Deliverable | Where |
|---|---|
| Finalised paired dataset (1,797 image + note rows, documented generator) | `data/processed/paired_dataset.csv`, `docs/03_dataset_datasheet.md` |
| Public dataset source, DOI, licence and re-download | `docs/11_public_datasets.md`, `scripts/download_neu_det.py` |
| Four working systems + a gated variant | `src/vision.py`, `src/text.py`, `src/fusion.py` |
| Initial + full results, figures, error audit | `reports/metrics.md`, `reports/metrics.json`, `reports/figures/` |
| Degradation challenge set (7 camera conditions) | `src/challenge.py`, `data/challenge/` |
| Low-data ablation (10% / 25% / 100%) | `scripts/run_ablation.py`, `reports/tables/ablation_lowdata.csv` |
| Demo with Grad-CAM + feedback database | `app/` (Flask + SQLite) |
| Blind held-out demo harness (draws test items at scoring time) | `scripts/blind_demo.py`, `reports/tables/blind_demo_*.csv` |
| Deep research logbook | `docs/06_research_logbook.md` |
| Problem framing, tooling, methodology, results | `docs/01`–`docs/05` |
| PBL-II pack (5-system benchmark, 4 studies, failure ledger) | `docs/12_pbl2_benchmark_and_robustness.md` |
| PBL-III pack (final results, blind demo, deliverables checklist) | `docs/13_pbl3_final_system_and_demo.md` |
| Formal R21 report | `report/R21_final_report.md` |
| Rubric-to-evidence matrix (all 100 marks) | `docs/14_rubric_coverage.md` |
| Official student workbook (selection form, tracker, anti-shortcut checklist, logbook) | `docs/15_worklet_workbook.md` |
| Defence pack (all facts, provenance, architecture, checklist) | `docs/09_defence_pack.md` |
| 230-question viva bank with answers | `docs/10_viva_question_bank.md` |
| Tests (25) and reproducibility commands | `tests/`, `Makefile` |

```
project33_multimodal_qi/
├── app/                     Flask demo (Grad-CAM, branch probabilities, feedback DB)
│   ├── app.py               routes + inference pipeline
│   ├── store.py             SQLite predictions/feedback
│   ├── templates/           index + dashboard
│   └── static/app.css
├── data/
│   ├── raw/neu_det/         NEU-DET images, annotations, canonical splits
│   ├── challenge/           deterministic degraded copies (regenerated on demand)
│   └── processed/           paired dataset, splits, stats, manifest
├── docs/                    framing → datasheet → method → results → logbook → study guide
├── models/                  checkpoints, vectorizer, text model, fusion config
├── report/                  formal R21 report (Markdown source)
├── reports/
│   ├── metrics.md/.json     headline results
│   ├── figures/             comparison, confusion, robustness, calibration, ablation
│   └── tables/              CSV tables for the report appendix + blind demo runs
├── review/review_sheet.csv  60-note human-review sheet (stratified)
├── scripts/                 train_all.py, run_ablation.py, download_neu_det.py, blind_demo.py
├── src/                     config, data, models, fusion, challenge, evaluation, explainability
└── tests/                   dataset, notes, model, fusion and demo tests
```

---

## 2. Quickstart

Tested on macOS (Apple MPS), Python 3.9, PyTorch 2.2.2.

```bash
cd project33_multimodal_qi

# 1. environment
python3.9 -m venv .venv
./.venv/bin/pip install -r requirements.txt

# 2. dataset (download + verify, then build pairs)
./.venv/bin/python -m scripts.download_neu_det              # Hugging Face
# ./.venv/bin/python -m scripts.download_neu_det --source kaggle   # or Kaggle
./.venv/bin/python -m src.build_dataset

# 3. train all models (~30-40 min on MPS at 160x160)
./.venv/bin/python -m scripts.train_all --force

# 4. full evaluation + figures + challenge set
./.venv/bin/python -m src.evaluate

# 5. low-data ablation (optional, ~8 min)
./.venv/bin/python -m scripts.run_ablation

# 6. demo  →  http://127.0.0.1:5001
./.venv/bin/python app/app.py

# 7. blind held-out demo (labels hidden until after each call)
./.venv/bin/python -m scripts.blind_demo --n 20 --hide-labels

# 8. tests
./.venv/bin/python -m pytest tests -q
```

`make help` lists the same commands. If checkpoints already exist, `train_all` reuses them and only
refits late fusion, so step 3 takes seconds on a second run.

> The raw NEU-DET images come from `KeenForgeAI/NEU-DET-corrected` (1,797 images, canonical
> 1437/180/180 split, seeded by the corrected mirror). `scripts/download_neu_det.py` fetches and verifies them, and skips the
> download if a complete copy already exists. The same script supports the Kaggle mirror with
> `--source kaggle`, which restores this split instead of Kaggle's 240/60 folders. Details:
> [`docs/11_public_datasets.md`](docs/11_public_datasets.md).

---

## 3. The data: one row = one inspection

Each row pairs a real NEU-DET image with a **synthetic but documented** inspector note:

| Field | Example |
|---|---|
| `sample_id` | `crazing_101` |
| `image_path` | `data/raw/neu_det/images/test/crazing_101.jpg` |
| `defect_class` / `label` | `crazing` / `0` |
| `note_text` | `Visual check: Pronounced dense hairline crack network centre of the strip. The condition is visible at normal viewing distance. marked for offline confirmation. Line 1, Coil C-3160, 22:04.` |
| `evidence_level` | `explicit` |
| `disposition` | `scrap` (illustrative policy, not source ground truth) |

Six defect classes: crazing, inclusion, patches, pitted surface, rolled-in scale, scratches.
The note generator controls evidence strength so fusion can be studied instead of guessed at:

| Evidence level | Share | What the note does |
|---|---|---|
| `explicit` | 61.3% | names the defect family |
| `vague` | 18.9% | hints at a surface problem |
| `ambiguous` | 9.4% | overlaps two visually similar families |
| `misleading` | 6.0% | names a *different* family (human error) |
| `none` | 4.5% | routine log line, no defect information |

Notes also carry realistic surface noise: shorthand, typos (13.3%), truncation, header/metadata
variation. They are deterministic per sample (`seed=2026`), so the dataset is rebuildable.

Full details: [`docs/03_dataset_datasheet.md`](docs/03_dataset_datasheet.md).

The **images are a public benchmark**: NEU-DET, distributed via the
`KeenForgeAI/NEU-DET-corrected` mirror (DOI `10.57967/hf/10536`). Re-download and verify the exact
1,797 / 1,437-180-180 state with `python -m scripts.download_neu_det` (or `--check` to verify only).
The original 1,800-image Kaggle mirror is also supported and verified byte-identical:
`python -m scripts.download_neu_det --source kaggle`. The note text is synthetic and documented;
source, licence, citations and alternatives are in
[`docs/11_public_datasets.md`](docs/11_public_datasets.md).

---

## 4. Models

```
image ──► ResNet-18 (160×160, ImageNet init) ──► 512-d ─┐
                                                       ├─ early fusion: concat → MLP → 6 logits
note ──► TF-IDF word(1,2)+char(3,5) ──► 6-d probs ──────┘   (joint fine-tune)

note ──► TF-IDF + logistic regression ──► p_text ─┐
                                                  ├─ temperature scaling → weighted average → decision
image ─► ResNet-18 ─────────────────────► p_vision ┘   (w tuned on clean + degraded validation)

gated variant: w_text_effective = w · confidence_text^γ
```

| Component | Choice | Why |
|---|---|---|
| Vision | ResNet-18, ImageNet weights, 160×160 | strong on 1.8k images, fast on MPS/CPU |
| Text | TF-IDF word + character n-grams → multinomial LR | fast, interpretable, robust to typos |
| Early fusion | 512-d image embedding + 256-d text projection → MLP | lets the network learn interactions |
| Late fusion | per-branch temperature scaling + weighted average | modular, debuggable, works when one branch fails |
| Explainability | Grad-CAM + TF-IDF contributions | shows *where* and *which words* |

Late-fusion weights are **not** tuned on clean validation alone. On clean data the vision branch is
perfect (val macro-F1 = 1.000), so the naive optimum is `w_vision = 1.0` and the note is switched
off. The protocol instead uses a **no-harm constraint**: keep every weight whose clean-validation
macro-F1 is within 1 point of the clean optimum, then maximise mean macro-F1 across clean + five
degraded validation sets. This selects `w_vision = 0.49`, `w_text = 0.51`, and is documented in
[`docs/04_methodology.md`](docs/04_methodology.md).

---

## 5. Results (initial baseline, test split)

Full tables, confidence intervals, confusion matrices and calibration curves:
[`reports/metrics.md`](reports/metrics.md) · [`docs/05_pbl1_results.md`](docs/05_pbl1_results.md).

**Clean test**

| Model | Accuracy | 95% CI | Macro-F1 | ECE |
|---|---|---|---|---|
| Vision only | 0.9778 | [0.956, 0.994] | 0.9777 | 0.038 |
| Text only | 0.9222 | [0.878, 0.961] | 0.9218 | 0.129 |
| Early fusion | **1.0000** | [1.000, 1.000] | **1.0000** | 0.047 |
| Late fusion | **1.0000** | [1.000, 1.000] | **1.0000** | 0.076 |
| Gated late fusion | **1.0000** | [1.000, 1.000] | **1.0000** | 0.064 |

Paired bootstrap: fusion − vision = +2.2 pp, 95% CI [+0.6, +4.4] pp.

**Degradation challenge** (notes unchanged)

| Condition | Vision | Text | Early | Late | Gated |
|---|---|---|---|---|---|
| Blur | 0.611 | 0.922 | 0.861 | 0.772 | 0.783 |
| Sensor noise | 0.583 | 0.922 | 0.306 | **0.906** | 0.894 |
| Low contrast | 0.833 | 0.922 | **0.994** | 0.906 | 0.917 |
| Underexposed | 0.967 | 0.922 | **1.000** | **1.000** | **1.000** |
| JPEG q=22 | 0.978 | 0.922 | **1.000** | 0.994 | 0.994 |
| Low resolution | 0.756 | 0.922 | **0.994** | 0.867 | 0.883 |
| Harsh (stacked) | 0.456 | 0.922 | 0.744 | **0.856** | 0.833 |

**Findings**

1. On clean data, both fusion architectures beat vision-only by 2.2 pp; the note fixes all four
   vision errors in the test split.
2. Under harsh degradation, late fusion gains **+40 pp** over vision-only and still beats early
   fusion by 11 pp. Text-only is surprisingly strong because the notes are clean.
3. **Early fusion is brittle to sensor noise** (30.6%): the MLP over-trusts corrupted image
   features. Late fusion degrades gracefully (90.6%) because the text branch is untouched.
4. Confidence gating helps for blur but hurts for harsh stacks; the simple weighted late fusion is
   the most consistent choice.
5. With only 10% of training images, late fusion reaches 83.9% under harsh degradation — far above
   a 100%-data vision-only model (45.6%).

---

## 6. Demo: from model to feedback

```bash
./.venv/bin/python app/app.py   # http://127.0.0.1:5001
```

The demo lets a reviewer:

* pick one of 12 labelled test samples or upload a surface image;
* edit the inspection note;
* simulate a camera condition (blur, noise, low contrast, JPEG, low resolution, harsh);
* see the fused decision, its **disposition** (scrap / rework / hold for review), per-branch
  probabilities, a **Grad-CAM** overlay and the TF-IDF tokens that influenced the note branch;
* submit **ground-truth correction + usefulness + comment**, stored in `app/demo_feedback.db`;
* open `/dashboard` for feedback coverage, helpfulness, correction rate and recent reviews.

The feedback loop is intentionally simple but real: predictions are logged server-side, feedback
references a prediction id (not client-supplied model output), and the dashboard is the evidence
trail for the PBL report. Screens and a 5-minute demo script are in
[`docs/07_viva_study_guide.md`](docs/07_viva_study_guide.md#9-five-minute-demo-script).

---

## 7. Tests

```bash
./.venv/bin/python -m pytest tests -q     # 25 passed
```

Coverage: dataset schema/leakage/class balance, note determinism + evidence mix, degradation
determinism, checkpoint loading, probability simplexes, temperature monotonicity, Grad-CAM range,
prediction API contract, upload path, empty-note vision fallback, feedback persistence and validation.

---

## 8. Honest limitations

* **Test set is small (180 images).** Confidence intervals are wide; the 100% scores should not be
  read as "solved". The degradation and low-data studies are the informative part.
* **Notes are synthetic.** They are controlled and documented, not real inspector language. The
  text branch therefore learns the generator's vocabulary; PBL-II should replace it with a
  transformer trained on real (or LLM-paraphrased) notes.
* **No defect-free class.** NEU-DET contains only defective strip, so "accept" is never predicted.
  The disposition mapping is an illustrative policy, not ground truth.
* **Clean-image saturation** means the clean fusion gain is small; the project's claim is about
  robustness and label efficiency, not about clean accuracy.
* **Text-only is an unrealistically strong degraded baseline.** Because the synthetic notes are
  label-aligned and never degraded, text-only (0.922) edges late fusion (0.913) averaged over the
  eight conditions and beats it on five. Fusion is a hedge that survives *note* failure (0.000 on
  misleading notes for text-only) and preserves clean accuracy; if notes were guaranteed correct,
  text-only would be the rational degraded-mode choice. This is stated in `docs/05` §3.
* The demo is localhost-only and has no authentication; do not expose it publicly as-is.

---

## 9. Documentation map

| Document | Question it answers |
|---|---|
| [`docs/01_problem_framing.md`](docs/01_problem_framing.md) | Why this problem, research questions, scope, success criteria |
| [`docs/02_data_and_tooling.md`](docs/02_data_and_tooling.md) | What tools/hardware, how to reproduce, what broke |
| [`docs/03_dataset_datasheet.md`](docs/03_dataset_datasheet.md) | What exactly is in the paired dataset and how was it made |
| [`docs/04_methodology.md`](docs/04_methodology.md) | Models, fusion math, tuning protocol, evaluation design |
| [`docs/05_pbl1_results.md`](docs/05_pbl1_results.md) | Numbers, error analysis, what they mean, threats to validity |
| [`docs/06_research_logbook.md`](docs/06_research_logbook.md) | Chronological decisions, dead ends, measurements |
| [`docs/07_viva_study_guide.md`](docs/07_viva_study_guide.md) | Learn it from zero: concepts, plan, viva Q&A, demo script |
| [`docs/08_future_work.md`](docs/08_future_work.md) | PBL-II roadmap and deployment risks |
| [`docs/09_defence_pack.md`](docs/09_defence_pack.md) | Master briefing: fact sheet, provenance, architecture, limitations, checklist |
| [`docs/10_viva_question_bank.md`](docs/10_viva_question_bank.md) | 230 viva questions with answers, including the trap questions |
| [`docs/11_public_datasets.md`](docs/11_public_datasets.md) | Public dataset source, DOI, licence, citations, alternatives, SteelDefectX add-on |
| [`docs/12_pbl2_benchmark_and_robustness.md`](docs/12_pbl2_benchmark_and_robustness.md) | PBL-II pack: 5-system benchmark, 4 studies, failure ledger, progress vs plan |
| [`docs/13_pbl3_final_system_and_demo.md`](docs/13_pbl3_final_system_and_demo.md) | PBL-III pack: final results, held-out demo protocol, 18-item deliverables checklist |
| [`docs/14_rubric_coverage.md`](docs/14_rubric_coverage.md) | Every rubric sub-criterion mapped to evidence, with the three trap questions |
| [`docs/15_worklet_workbook.md`](docs/15_worklet_workbook.md) | Official student workbook, filled: Project Selection Form, Deliverables Tracker, Anti-Shortcut Checklist, dated Research Logbook |
| [`report/R21_final_report.md`](report/R21_final_report.md) | Formal R21 report: abstract, 9 sections, references, 3 appendices |

---

## 10. Credits

* Dataset: NEU-DET, Song & Yan (2013), Northeastern University; corrected mirror
  `KeenForgeAI/NEU-DET-corrected` on Hugging Face (DOI `10.57967/hf/10536`).
  Public source, licence and citation details: [`docs/11_public_datasets.md`](docs/11_public_datasets.md).
* Code, synthetic notes, challenge set, demo and documentation: built for this PBL-I.
* Pretrained weights: torchvision ResNet-18 (ImageNet).
