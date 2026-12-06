# 09 · Defence Pack — Everything About the Project

This is the master briefing. It is the document to read the night before, and the one to keep
open during the viva. It covers:

1. The project in 30 seconds, 2 minutes and 5 minutes
2. The complete fact sheet (every number you may be asked)
3. Every file and what it does
4. Provenance: where every resource came from, and what is yours
5. How the project was actually built, in order
6. The architecture, in detail
7. The fusion-tuning protocol, explained five ways
8. The evaluation maths
9. The challenge set and the ablation
10. The demo and database
11. Limitations and threats to validity
12. Pre-viva checklist

The question bank (230 questions with answers) is in
[`10_viva_question_bank.md`](10_viva_question_bank.md). The teaching version is
[`07_viva_study_guide.md`](07_viva_study_guide.md). The formal write-up is
[`05_pbl1_results.md`](05_pbl1_results.md).

---

## 1. The project in three lengths

### 1.1 Thirty seconds

> I paired 1,797 real hot-rolled steel images with synthetic but documented inspector notes, then
> compared image-only, note-only, early fusion and late fusion. On clean images the CNN is already at
> 97.8%, so fusion only adds 2.2 points. Under harsh camera degradation, image-only collapses to
> 45.6% while late fusion holds 85.6% — a 40-point gain — because the note is unchanged. With only
> 10% of the image labels, late fusion still reaches 83.9% under the same degradation, versus 45.6%
> for an image-only model trained on all the labels. There is a demo with Grad-CAM and a feedback
> database, and the main limitation is that the notes are synthetic.

### 1.2 Two minutes

> **Problem.** On a steel line, a camera photographs the strip and an inspector writes a short note.
> The two signals are usually used separately. The project asks: does fusing them beat either alone,
> and *when*?
>
> **Data.** NEU-DET: 1,797 real images, six defect families, canonical 1,437/180/180 split. No public
> steel dataset ships inspector notes, so I generated them with a documented template generator at
> five controlled evidence levels — explicit, vague, ambiguous, misleading and absent — plus typos and
> shorthand. Every note is deterministic from its sample id, and the dataset is validated for
> leakage, duplicates and missing values.
>
> **Models.** ResNet-18 vision baseline; TF-IDF word + character n-grams with logistic regression as
> the text baseline; early fusion that concatenates a 512-d CNN embedding with a 256-d text
> projection and trains jointly; late fusion that temperature-scales both branches and takes a
> weighted average; and a confidence-gated variant.
>
> **The methodological problem.** Tuning the late-fusion weight on clean validation gives
> `w_vision = 1.0`, because vision is perfect there and any text weight can only add noise. That is
> a protocol bug, not a model result. I fixed it with a no-harm constraint — keep weights whose clean
> validation macro-F1 is within one point of the clean optimum — then maximise mean macro-F1 over
> clean plus five degraded validation sets. That selects 0.49 vision / 0.51 text.
>
> **Results.** Clean: vision 97.8%, text 92.2%, both fusion models 100%, paired bootstrap delta
> +2.2 pp, 95% CI [+0.6, +4.4]. Harsh degradation: vision 45.6%, text 92.2%, early 74.4%, late 85.6%.
> Sensor noise: early fusion collapses to 30.6% while late fusion holds 90.6%. Low-data: 144 images
> plus notes reach 83.9% under harsh degradation.
>
> **Honest negatives.** Fusion is less calibrated than vision (ECE 0.076 vs 0.038); early fusion is
> better on average but brittle; the ablation uses one seed; the notes are synthetic, so the text
> branch is easier than reality and the *size* of the gain is optimistic even though the direction is
> defensible.

### 1.3 Five minutes

Use §1.2 and add the demo: run one clean sample, show the two branch votes, the Grad-CAM heatmap and
the note-word contributions; switch to harsh degradation to show vision collapsing while the note
holds; submit feedback and show the dashboard. Then close with the limitation and the PBL-II plan in
[`08_future_work.md`](08_future_work.md).

---

## 2. Fact sheet — every number you may be asked

### 2.1 Dataset

| Fact | Value |
|---|---|
| Name | NEU-DET (Northeastern University hot-rolled steel strip surface defects) |
| Original paper | Song & Yan (2013), *Applied Surface Science* |
| Mirror used | `KeenForgeAI/NEU-DET-corrected` (Hugging Face, DOI `10.57967/hf/10536`) |
| Images | 1,797 JPEG, 200×200, 3-channel (originally grayscale) |
| Classes | 6, balanced |
| Split | canonical 1,437 / 180 / 180 |
| Annotations | Pascal VOC XML bounding boxes (not used as model input) |
| Paired CSV | `data/processed/paired_dataset.csv`, 1,797 rows |
| CSV MD5 | `5294c7f9f845a483cac7d137a52126a4` |
| Seed | 2026 |
| Generator version | `template-v1.0` |
| Challenge version | `degrade-v1.0` |
| Missing values | 0 |
| Split leakage | 0 sources in more than one split |
| Duplicate images (MD5) | 0 groups |
| Duplicate notes | 0 |
| Unreadable / wrong-size images | 0 |

Per-class totals: crazing 300, inclusion 300, patches 299, pitted surface 299, rolled-in scale 300,
scratches 299. Train/val/test ≈ 240/30/30 per class.

### 2.2 Notes

| Fact | Value |
|---|---|
| Mean length | 18.06 words (median 18, min 4, max 33) |
| Styles | terse, logbook, verbose, chatty |
| Typo rate | 13.3% of notes contain at least one injected typo |
| Evidence mix | explicit 61.3%, vague 18.9%, ambiguous 9.3%, misleading 6.0%, none 4.5% |
| Counts | explicit 1,102 / vague 339 / ambiguous 168 / misleading 108 / none 80 |
| Test evidence mix | explicit 102, vague 48, ambiguous 14, misleading 7, none 9 |
| Dispositions | scrap 899, rework 599, hold_for_review 299 |
| Review sheet | 60 stratified notes, `review/review_sheet.csv`, not yet human-reviewed |

### 2.3 Models and hyperparameters

| Item | Vision | Text | Early fusion | Late fusion |
|---|---|---|---|---|
| Architecture | ResNet-18 (ImageNet) | TF-IDF + LogisticRegression | ResNet-18 + TF-IDF → MLP | calibrated weighted average |
| Input | 160×160 RGB | note text | image + note | probabilities |
| Features | 512-d penultimate | 6,000 (3k word + 3k char) | 512 + 256 | 6 + 6 |
| Loss | CE + label smoothing 0.05 | multinomial CE | CE + smoothing 0.05 | NLL for temperatures |
| Optimiser | AdamW, lr 3e-4, wd 1e-4 | lbfgs, C=1.0 | backbone 1e-4, head 1e-3 | grid search |
| Schedule | cosine, 18 epochs max | — | cosine, 16 epochs max | — |
| Early stopping | patience 6 on val macro-F1 | — | patience 6 | — |
| Batch | 32 | — | 32 | — |
| Actual run | stopped epoch 7, best epoch 1 | — | stopped epoch 7, best epoch 2 | — |
| Val result | macro-F1 1.000 | macro-F1 0.9057, NLL 0.391 | macro-F1 1.000 | macro-F1 0.9944 |
| Params | 11,179,590 | ~6k × 6 weights | ~11.4M | 4 scalars |

Other constants: seed 2026; `NUM_WORKERS=0` (macOS/MPS); image resized from 200 to 160; temperature
grid 0.50–3.00 step 0.05; weight grid 0.00–1.00 step 0.01; gate grid w 0.30–1.00 step 0.02 and
γ ∈ {0, 0.5, 1, 1.5, 2, 3}; clean tolerance 0.01; bootstrap 1,000 resamples; ECE 15 bins.

### 2.4 Results — clean test (n = 180, 30/class)

| Model | Acc | 95% CI | Macro-F1 | Δ acc vs vision | NLL | Brier | ECE |
|---|---|---|---|---|---|---|---|
| Vision | 0.9778 | [0.9556, 0.9944] | 0.9777 | — | 0.0908 | 0.0295 | **0.0377** |
| Text | 0.9222 | [0.8778, 0.9611] | 0.9218 | −5.56 pp | 0.3540 | 0.1315 | 0.1290 |
| Early fusion | **1.0000** | [1, 1] | **1.0000** | +2.22 pp | **0.0486** | **0.0041** | 0.0468 |
| Late fusion | **1.0000** | [1, 1] | **1.0000** | +2.22 pp | 0.0936 | 0.0370 | 0.0761 |
| Gated late | **1.0000** | [1, 1] | **1.0000** | +2.22 pp | 0.0745 | 0.0262 | 0.0636 |

Paired bootstrap delta (fusion − vision): **+2.22 pp**, 95% CI **[+0.56, +4.44] pp**; macro-F1 delta
CI [+0.49, +4.76] pp. One test image = **0.556 pp**.

Disagreement audit: both right 176; vision wrong / fusion right **4**; vision right / fusion wrong
**0**; both wrong 0. The four rescued samples: `inclusion_7`, `inclusion_9`,
`pitted_surface_297`, `pitted_surface_126` — all explicit notes.

### 2.5 Results — degradation challenge (accuracy, notes unchanged)

| Condition | Vision | Text | Early | Late | Gated | Late − vision |
|---|---:|---:|---:|---:|---:|---:|
| clean | 0.978 | 0.922 | **1.000** | **1.000** | **1.000** | +2.2 pp |
| blur | 0.611 | 0.922 | **0.861** | 0.772 | 0.783 | +16.1 pp |
| noise | 0.583 | 0.922 | 0.306 | **0.906** | 0.894 | **+32.2 pp** |
| low contrast | 0.833 | 0.922 | **0.994** | 0.906 | 0.917 | +7.2 pp |
| underexposed | 0.967 | 0.922 | **1.000** | **1.000** | **1.000** | +3.3 pp |
| JPEG q=22 | 0.978 | 0.922 | **1.000** | 0.994 | 0.994 | +1.7 pp |
| low resolution | 0.756 | 0.922 | **0.994** | 0.867 | 0.883 | +11.1 pp |
| harsh (stacked) | 0.456 | 0.922 | 0.744 | **0.856** | 0.833 | **+40.0 pp** |

Mean across the eight conditions — **text 0.922, late 0.913, gated 0.913, early 0.863, vision 0.770**.
Text-only is the strongest *average* model because its input is never degraded; see the counter-result
in [`05_pbl1_results.md`](05_pbl1_results.md) §3 and the trap question in
[`10_viva_question_bank.md`](10_viva_question_bank.md) ("text alone beats your fusion").

### 2.6 Results — low-data ablation

| Train images | Model | Clean acc | Harsh acc | Harsh macro-F1 | Late w_vision | Text C |
|---:|---|---:|---:|---:|---:|---:|
| 144 (10%) | vision | 0.978 | 0.444 | 0.410 | — | — |
| 144 (10%) | text | 0.878 | 0.878 | 0.876 | — | 0.1 |
| 144 (10%) | early | **0.989** | 0.456 | 0.409 | — | 0.1 |
| 144 (10%) | late | 0.978 | **0.839** | **0.843** | **0.11** | 0.1 |
| 360 (25%) | vision | 0.989 | 0.306 | 0.264 | — | — |
| 360 (25%) | text | 0.922 | 0.922 | 0.922 | — | 3.0 |
| 360 (25%) | early | **1.000** | 0.833 | 0.795 | — | 3.0 |
| 360 (25%) | late | 0.994 | 0.833 | **0.837** | 0.49 | 3.0 |
| 1,437 (100%) | vision | 0.978 | 0.456 | 0.405 | — | — |
| 1,437 (100%) | text | 0.922 | 0.922 | 0.922 | — | 1.0 |
| 1,437 (100%) | early | **1.000** | 0.744 | 0.712 | — | — |
| 1,437 (100%) | late | **1.000** | **0.856** | **0.855** | 0.49 | — |

### 2.7 Results — evidence level (clean test accuracy)

| Evidence | n | Vision | Text | Early | Late |
|---|---:|---:|---:|---:|---:|
| explicit | 102 | 0.961 | **1.000** | 1.000 | 1.000 |
| vague | 48 | 1.000 | 1.000 | 1.000 | 1.000 |
| ambiguous | 14 | 1.000 | 1.000 | 1.000 | 1.000 |
| misleading | 7 | 1.000 | **0.000** | 1.000 | 1.000 |
| none | 9 | 1.000 | **0.222** | 1.000 | 1.000 |

### 2.8 Fusion configuration (`models/late_fusion.json`)

| Item | Value |
|---|---|
| `T_v` | 0.50 |
| `T_t` | 0.70 |
| `w_vision` | 0.49 |
| `w_text` | 0.51 |
| Clean tolerance | 0.01 |
| Eligible weight band | [0.49, 1.00] (52 grid points) |
| Chosen point | smallest eligible weight (highest mean macro-F1 in band) |
| Clean val macro-F1 at chosen | 0.9944 |
| Mean val macro-F1 at chosen | 0.8554 |
| Unconstrained robust optimum | w_vision = 0.25 (clean val 0.9552, mean 0.9309) |
| Gate | w_vision = 0.52, γ = 0.5 |
| Tuning sets | clean, blur, noise, low_contrast, downscale, harsh (validation only) |

### 2.9 Artefacts and verification

| Artefact | Path |
|---|---|
| Metrics | `reports/metrics.json`, `reports/metrics.md` |
| Tables | `reports/tables/*.csv` (6 files) |
| Figures | `reports/figures/*.png` (9 files) |
| Training log | `reports/train_log.txt` |
| Model files | `models/vision_resnet18.pt`, `text_vectorizer.joblib`, `text_logreg.joblib`, `early_fusion.pt`, `late_fusion.json` |
| Tests | 25 passing |
| Demo | Flask on `http://127.0.0.1:5001`, SQLite `app/demo_feedback.db` |

---

## 3. Every file, and what it does

### 3.1 Root

| File | Purpose |
|---|---|
| `README.md` | Overview, quickstart, headline results, doc map |
| `requirements.txt` | Pinned dependencies (PyTorch 2.2.2, torchvision 0.17.2, sklearn 1.6.1, Flask 3.1.3, …) |
| `Makefile` | `setup`, `dataset`, `train`, `evaluate`, `ablation`, `demo`, `test`, `all`, `clean-feedback` |
| `.gitignore` | Excludes raw images, challenge images, checkpoints, DB, venv |

### 3.2 `src/` — the library (4,235 lines total across the project)

| File | Lines | Responsibility | Key functions |
|---|---:|---|---|
| `config.py` | 104 | single source of truth | `CLASSES`, `DISPOSITION`, `SEED`, paths, hyperparameters |
| `neu_det.py` | 57 | parsing the source dataset | `read_boxes`, `union_box`, `read_split`, `class_from_id` |
| `notes.py` | 380 | synthetic note generator | `generate_note`, `_typo`, `_apply_style_noise`, `_location` |
| `build_dataset.py` | 277 | joins and validates the paired dataset | `build_rows`, `validate`, `compute_stats`, `make_gallery`, `make_review_sheet`, `main` |
| `data.py` | 106 | PyTorch datasets and transforms | `build_transforms`, `FusionDataset`, `make_loader` |
| `vision.py` | 222 | ResNet-18 baseline | `build_vision_model`, `train_vision`, `predict_proba`, `load_vision_model` |
| `text.py` | 142 | TF-IDF + LR baseline | `build_vectorizer`, `fit_text_model`, `predict_proba`, `text_matrix`, `text_contributions` |
| `fusion.py` | 411 | both fusion architectures | `EarlyFusionNet`, `train_early_fusion`, `fit_late_fusion`, `apply_late_fusion`, `_calibrate_temperature` |
| `challenge.py` | 221 | deterministic degradations | `DEGRADATIONS`, `degrade_image`, `build_challenge_set`, `load_challenge_frame` |
| `evaluate.py` | 608 | metrics, figures, tables | `classification_metrics`, `expected_calibration_error`, `bootstrap_ci`, `evidence_breakdown`, `disagreement_analysis`, `main` |
| `explain.py` | 130 | Grad-CAM | `GradCAM`, `overlay_cam` |
| `utils.py` | 54 | plumbing | `seed_everything`, `get_device`, `json_dump`, `count_parameters` |

### 3.3 `scripts/`

| File | Purpose |
|---|---|
| `train_all.py` | Runs vision → text → early fusion → degraded validation sets → late fusion, writes `models/training_summary.json` |
| `run_ablation.py` | 10% / 25% / 100% stratified subsets, retrains V/T/E/L, refits fusion, writes `reports/tables/ablation_lowdata.csv` and the figure |

### 3.4 `app/`

| File | Purpose |
|---|---|
| `app.py` | Flask monolith: model bundle, `predict_payload`, routes (`/`, `/api/predict`, `/api/feedback`, `/dashboard`, `/api/stats`, `/healthz`, `/sample-image/<id>`, `/api/sample/<id>`) |
| `store.py` | SQLite schema and queries: `predictions`, `feedback`, `stats`, `recent_feedback` |
| `templates/` | `base.html`, `index.html`, `dashboard.html` |
| `static/app.css` | Styling |

### 3.5 `tests/` (25 tests)

| File | Tests |
|---|---|
| `test_dataset.py` | schema/size, no split leakage, class balance and split sizes, notes non-empty/unique/labelled, images exist, recorded validation clean |
| `test_notes_and_challenge.py` | note determinism, variation, disposition-action consistency, degradation determinism/size, challenge builders |
| `test_models.py` | each model returns a valid simplex, late-fusion config, temperature preserves argmax, Grad-CAM shape/range, overlay and text contributions |
| `test_app.py` | health/index, predict contract, degradation path, upload path, feedback round-trip + dashboard, feedback validation |

### 3.6 `docs/`

| File | Content |
|---|---|
| `01_problem_framing.md` | context, RQs, hypotheses, scope |
| `02_data_and_tooling.md` | environment, runtimes, artefact inventory |
| `03_dataset_datasheet.md` | formal datasheet, schema, evidence mix, biases |
| `04_methodology.md` | design, models, tuning protocol, metrics, leakage rules |
| `05_pbl1_results.md` | all results, RQ answers, threats to validity |
| `06_research_logbook.md` | chronological record including failures |
| `07_viva_study_guide.md` | from-zero teaching, 7-day plan, 30 Q&A, demo script |
| `08_future_work.md` | PBL-II roadmap and reading list |
| `09_defence_pack.md` | this document |
| `10_viva_question_bank.md` | 230 questions with answers |

---

## 4. Provenance — where every resource came from

This is the section to internalise if the question is "how did you do this and where did you get it".

### 4.1 Data

| Resource | Origin | Status |
|---|---|---|
| 1,797 images, bounding boxes, canonical split | NEU-DET, Song & Yan (2013); downloaded from `KeenForgeAI/NEU-DET-corrected` on Hugging Face (DOI `10.57967/hf/10536`) | **External, unmodified** |
| Inspector notes | Generated by this project, `src/notes.py`, `template-v1.0` | **Original** |
| Image–note–label pairing | `src/build_dataset.py` | **Original** |
| Evidence-level taxonomy | Original design, informed by the idea of noisy human annotation | **Original** |
| Degraded challenge images | `src/challenge.py`, `degrade-v1.0` | **Original** |
| `scrap`/`rework`/`hold_for_review` policy | `src/config.py`, illustrative only | **Original, not ground truth** |
| 60-note review sheet | `src/build_dataset.py`, stratified sample | **Original instrument** |

Why synthetic notes: no public steel-defect dataset ships the inspector's text. Fabricating "real"
notes would be dishonest; a template generator gives exact control over evidence strength, is
deterministic, and is fully documented. The cost — the text branch learns the generator's vocabulary
— is stated in the datasheet, results and logbook.

### 4.2 Software

| Library | Version | Role |
|---|---|---|
| PyTorch | 2.2.2 | training, inference, autograd for Grad-CAM |
| torchvision | 0.17.2 | ResNet-18 + ImageNet weights, transforms |
| scikit-learn | 1.6.1 | TF-IDF, FeatureUnion, LogisticRegression, metrics |
| Flask | 3.1.3 | demo server |
| sqlite3 (stdlib) | — | predictions and feedback |
| pandas / numpy | 2.3.3 / 1.26.4 | data frames, numerics |
| Pillow | 11.3.0 | image degradation and overlays |
| matplotlib | 3.9.4 | figures |
| joblib | 1.5.3 | vectorizer/model persistence |
| pytest | 8.4.2 | tests |

### 4.3 Ideas and citations

| Method | Source |
|---|---|
| ResNet / skip connections | He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016 |
| Transfer learning | standard practice; ImageNet weights via torchvision |
| TF-IDF / n-grams | classical IR; scikit-learn implementation |
| Logistic regression | classical statistics/ML |
| Temperature scaling | Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017 |
| Grad-CAM | Selvaraju et al., ICCV 2017 |
| Bootstrap CIs | Efron & Tibshirani, *An Introduction to the Bootstrap*, 1993 |
| Datasheets | Gebru et al., *Datasheets for Datasets*, CACM 2021 |
| Early vs late fusion taxonomy | Baltrušaitis et al., *Multimodal Machine Learning: A Survey and Taxonomy*, TPAMI 2019 |
| NEU-DET | Song & Yan, *Applied Surface Science*, 2013 |
| Early stopping / label smoothing / AdamW | standard deep-learning practice |

### 4.4 What is genuinely yours

Be precise when asked. You did **not** invent the dataset, ResNet, TF-IDF, logistic regression,
temperature scaling, Grad-CAM or the bootstrap. You **did**:

1. Design and build the paired dataset and its validation suite.
2. Write the controlled-evidence note generator (5 levels × 4 styles × typo injection).
3. Implement all four systems and the gated variant end to end.
4. Discover and fix the late-fusion collapse with a **no-harm, degraded-validation tuning protocol**.
5. Build the deterministic 7-condition degradation challenge.
6. Design and run the low-data ablation.
7. Build the evaluation suite: paired bootstrap, calibration, evidence breakdown, disagreement audit.
8. Build the Flask demo, Grad-CAM/text explanations and the SQLite feedback loop.
9. Write the datasheet, methodology, results, logbook and this defence pack.

---

## 5. How the project was built, in order

```bash
# 0. environment
python3.9 -m venv .venv
./.venv/bin/pip install -r requirements.txt

# 1. data
./.venv/bin/python -m src.build_dataset      # download + parse + generate notes + validate

# 2. baselines and fusion
./.venv/bin/python -m scripts.train_all      # vision, text, early fusion, late fusion

# 3. evaluation (also builds the challenge set)
./.venv/bin/python -m src.evaluate           # metrics, tables, figures

# 4. ablation
./.venv/bin/python -m scripts.run_ablation

# 5. verification
./.venv/bin/python -m pytest tests -q
```

Chronology of the work, including dead ends: [`06_research_logbook.md`](06_research_logbook.md).
The short version:

1. Chose NEU-DET over MVTec/DAGM because it has real visual difficulty and a plausible text channel.
2. Built note generator v0 → found contradictory notes → fixed by keying actions to disposition.
3. Found 35 duplicate notes → expanded template space + deterministic suffix → 0 duplicates.
4. Removed the "possible pass" misleading notes → restricted to the six real classes.
5. Trained vision baseline → 97.8% test, validation saturated at epoch 1.
6. Trained text baseline → 92.2%; discovered the project should be about *when* fusion matters.
7. Built early fusion → 100% clean.
8. Built late fusion → clean-only tuning collapsed to `w_vision = 1.0`.
9. Fixed by tuning on degraded validation → `w = 0.25`, but it hurt clean; added the no-harm
   constraint → `w = 0.49`.
10. Built the deterministic challenge set → found the +40 pp harsh result and the early-fusion noise
    collapse.
11. Ran the low-data ablation → 144 images + notes ≈ 83.9% harsh.
12. Built Grad-CAM/demo → fixed the `no_grad` hook crash and unreadable text features.
13. Wrote tests, datasheet, reports and the study guide; regenerated every number from
    `reports/metrics.json`.

---

## 6. Architecture, in detail

### 6.1 System

```
                    ┌───────────────────────┐
 image 200×200 ───► │ resize 160, normalise │ ───► ResNet-18 ───► softmax ───► p_vision (6)
                    └───────────────────────┘                              │
                                                                          │  temperature T_v=0.50
                    ┌───────────────────────┐                              │
 note text ───────► │ TF-IDF word+char 6000 │ ───► LogisticRegression ──► p_text (6)
                    └───────────────────────┘                              │  temperature T_t=0.70
                                                                          ▼
                                              p = 0.49·p_vision + 0.51·p_text
                                                          │
                                                          ▼
                                               argmax → defect class
                                                          │
                                                          ▼
                                        disposition policy → scrap/rework/hold
```

### 6.2 Vision branch

- ResNet-18, ImageNet-1k weights, final FC `Linear(512, 6)`.
- Train transforms: `RandomResizedCrop(160, scale=(0.72, 1.0), ratio=(0.85, 1.18))`, horizontal and
  vertical flip, rotation ±12°, colour jitter 0.25, ImageNet normalisation.
- Eval: `Resize(160)` + normalise.
- Cross-entropy with label smoothing 0.05; AdamW 3e-4 / 1e-4; cosine over 18 epochs; patience 6.
- 11.18M parameters.

### 6.3 Text branch

- `FeatureUnion` of:
  - word TF-IDF, 1–2 grams, 3,000 features, `sublinear_tf=True`, token pattern allowing hyphens and
    apostrophes;
  - char_wb TF-IDF, 3–5 grams, 3,000 features, `sublinear_tf=True`.
- Multinomial logistic regression, lbfgs, `max_iter=4000`, `C` chosen from
  {0.1, 0.3, 1.0, 3.0, 10.0} on validation by macro-F1 (NLL tie-break) → **C = 1.0**.
- 6,000 features; a weight per feature per class, used for the demo's word-contribution panel.

### 6.4 Early fusion

```
image ─► ResNet-18 backbone (fc = Identity) ─► 512 ─┐
                                                     ├─ concat 768 ─► Linear(768,256) ─► ReLU
note  ─► TF-IDF 6000 ─► Linear(6000,256) ─► BN ─► ReLU ─► Dropout(0.35) ─┘        ─► Dropout
                                                                                  ─► Linear(256,6)
```

Backbone lr 1e-4, new layers lr 1e-3, 16 epochs max, same loss/optimiser/schedule.

### 6.5 Late fusion

```
p_v' = softmax(log p_v / T_v)
p_t' = softmax(log p_t / T_t)
p    = w · p_v' + (1 − w) · p_t'
```

Temperatures fitted on clean validation by NLL over a 0.50–3.00 grid. Weights selected by the
protocol in §7.

### 6.6 Gated variant

```
conf_t     = max(p_t')
w_text_eff = (1 − w_vision) · conf_t^γ
p          = (1 − w_text_eff) · p_v' + w_text_eff · p_t'
```

Fitted `w_vision = 0.52`, `γ = 0.5`. Helps on blur and low contrast, hurts on harsh and noise; not
the default.

---

## 7. The tuning protocol, explained five ways

This is the part examiners probe hardest. Know all five explanations.

### 7.1 The problem

On clean validation the vision branch has macro-F1 = 1.000. Therefore any weight with text > 0 can
only add errors, and a clean-only search returns `w_vision = 1.0, w_text = 0.0`. "Fusion" becomes
vision-only. Reporting "fusion doesn't help" would be wrong: the objective never asked about the
regime where the note matters.

### 7.2 The naive fix and why it fails

Maximise mean macro-F1 over clean + five degraded validation sets with no constraint → `w = 0.25`.
That is robust, but it drops clean validation from 1.000 to 0.955. A quality system should not give
away clean accuracy it already has.

### 7.3 The final rule

1. Fit temperatures on clean validation by NLL.
2. Apply them to all six validation sets (clean + blur + noise + low contrast + downscale + harsh).
3. Sweep `w_vision` from 0 to 1 in steps of 0.01.
4. Compute clean-validation macro-F1 for each `w`; find `clean_best`.
5. Keep only weights with `clean_F1 ≥ clean_best − 0.01` (**no-harm constraint**).
6. Among those, maximise mean macro-F1 over all six validation sets; tie-break by NLL, then larger
   `w_vision`.

Result: eligible band **[0.49, 1.00]**; the mean is maximised at the lower edge, **0.49**. Clean
validation at 0.49 is 0.9944 (one error), within the 1 pp tolerance.

### 7.4 The one-sentence version

> "Tune on clean data and the note is switched off; tune only on degraded data and clean accuracy is
> sacrificed. So I constrain the search to weights that do not hurt clean validation by more than one
> point, then choose the weight that is best on average across clean and degraded validation."

### 7.5 The criticism you should pre-empt

The 1 pp tolerance is a judgement call. The full weight curve is published in
`models/late_fusion.json` and `reports/figures/late_fusion_weight.png`, so a reviewer can pick a
different trade-off without retraining: a 5 pp tolerance lands nearer 0.25–0.3; a zero tolerance
forces `w = 1.0`. Say this before you are asked.

---

## 8. Evaluation maths

- **Accuracy** = correct / n.
- **Precision** = TP/(TP+FP); **Recall** = TP/(TP+FN); **F1** = 2PR/(P+R).
- **Macro-F1** = unweighted mean of per-class F1; primary metric.
- **Weighted-F1** = support-weighted mean.
- **NLL** = −(1/n) Σ log p(true).
- **Brier** (multiclass) = (1/n) Σ ||p − onehot||².
- **ECE** (15 bins) = Σ_b (n_b/n) · |acc(b) − conf(b)|.
- **Bootstrap**: 1,000 resamples with replacement, seed 2026, percentile 2.5/97.5.
- **Paired bootstrap**: both models evaluated on the same resample, difference computed per resample.
- **Temperature scaling**: `p = softmax(logits / T)`; monotonic per sample, so argmax unchanged.
- **Gate**: `w_text_eff = w_text · conf_t^γ`.

---

## 9. Challenge set

Seven deterministic conditions applied to test images; notes unchanged; seed =
`md5("degrade-v1.0:<sample_id>:<kind>")`.

| Key | Operation | Severity | Models |
|---|---|---|---|
| blur | Gaussian blur radius 2.0 px | moderate | vibration |
| noise | additive Gaussian σ = 26/255 | moderate | sensor gain |
| low_contrast | contrast × 0.45 | moderate | hazy optics/lighting |
| underexposed | brightness × 0.55 | moderate | failed illumination |
| jpeg | JPEG round-trip q=22, 4:2:0 | severe | compression |
| downscale | 200→80→200 bilinear | severe | cheap camera |
| harsh | blur + noise + contrast + exposure + JPEG + downscale | severe | stacked failure |

Tuning uses five of these (blur, noise, low_contrast, downscale, harsh) to keep runtime down; all
seven are used for evaluation. Both sets are validation/test only, never training.

---

## 10. Low-data ablation

- Fractions 10% / 25% / 100% of the training split, stratified by class, seed 2026.
- 10% = 144 images (24/class), 25% = 360 (60/class).
- V, T, E, L retrained from scratch for 10 epochs; checkpoints in `models/ablation/`; finals untouched.
- Late fusion refitted per fraction with the same protocol, using clean + harsh validation.
- 100% row reuses the published models for consistency with `metrics.json`.

What it shows: the note compensates for scarce image labels under degradation.
What it does not show: a clean-accuracy gain (clean is saturated even at 10%).
Caveat: one seed per cell; ignore small non-monotonicities (10% vision 0.444 vs 25% 0.306).

---

## 11. Demo and database

Routes:

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | sample picker, upload, note editor, degradation selector |
| `/sample-image/<sample_id>` | GET | serve a dataset image |
| `/api/sample/<sample_id>` | GET | sample metadata and note |
| `/api/predict` | POST | run inference, return fused + branch probabilities, Grad-CAM, contributions |
| `/api/feedback` | POST | store reviewer feedback against a prediction id |
| `/dashboard` | GET | aggregate stats and recent reviews |
| `/api/stats` | GET | JSON stats |
| `/healthz` | GET | liveness + model version |

Inference pipeline in `predict_payload`: transform image (and optional degradation) → vision softmax
→ text probabilities → temperature-scaled weighted fusion → gated fusion → Grad-CAM for the fused
class → text contributions for the fused class → log prediction to SQLite → return payload.

Database:

- `predictions(id TEXT PK, created_at, source, sample_id, degradation, evidence_level, note_text,
  predicted_class, predicted_disposition, confidence, vision_class, vision_conf, text_class,
  text_conf, model_version, latency_ms)`
- `feedback(id INTEGER PK, prediction_id UNIQUE FK, created_at, actual_class, helpful, comment)`
- `stats()` computes inspections, feedback coverage, helpfulness, correction rate, per-class counts,
  recent reviews.

Security posture: localhost only, no auth, no personal data, DB git-ignored. Not a deployment.

---

## 12. Limitations and threats to validity

| Threat | Effect | Mitigation / honest statement |
|---|---|---|
| Synthetic notes | text branch learns generator vocabulary; text accuracy and gain size are optimistic | documented generator; evidence-level stress test; real notes = PBL-II WP1 |
| Small test set (180) | wide CIs; 100% is fragile | bootstrap CIs; degradation/ablation add evidence; no SOTA claim |
| Test evidence mix differs from train (more vague) | text evaluated on slightly harder distribution | disclosed; conservative direction |
| One seed per ablation cell | non-monotonic 10→25% vision | only endpoints compared; multi-seed = future work |
| Clean vision saturation | fusion weight under-determined on clean | no-harm + degraded validation; full curve published |
| Hand-designed degradations | may not match a real camera | 7 conditions, 3 severities, deterministic; real logs = future work |
| Disposition policy invented | not ground truth | labelled illustrative, isolated in config, never evaluated |
| No defect-free class | cannot say "accept" | stated; needs a pass-class dataset |
| Single material/plant | no generalisation claim | stated |
| Fusion ECE worse than vision | confidence less trustworthy | reported; gated variant slightly better; demo shows branch votes |
| Feedback sample is a convenience sample | dashboard stats are not a user study | instrument for PBL-II, not evidence of field performance |
| Note generator conditions on the label | text is a deliberately informative channel | that is what a note is; misleading/none levels test failure; magnitude caveat |
| **Text-only beats late fusion on 5 of 8 conditions** (mean 0.922 vs 0.913) | the "fusion is more robust" claim needs care | notes are synthetic, label-aligned and never degraded, so text-only is unrealistically strong; it scores 0.000 on misleading notes; fusion is a hedge, not an oracle-beater — stated in `docs/05` §3 |
| Repeated test inspection | narrative could overfit test errors | no hyperparameter tuned on test; test used once for reporting |

Two extra weaknesses worth naming before the examiner does:

1. **McNemar on the clean gain is not significant.** With 4 discordant pairs (4 vs 0), the exact
   two-sided McNemar p-value is 0.125. The bootstrap CI excludes zero but the exact test does not
   reach 0.05. Say: "I report the CI, and I do not claim the clean gain is statistically significant.
   That is why the headline is robustness, where the effect is 72 samples."
2. **The ablation's text branch is trained on the same small subset.** It measures joint scarcity,
   not "abundant notes + scarce images". The stronger experiment is in PBL-II.

---

## 13. Pre-viva checklist

Run these the morning of the viva:

```bash
cd "/Users/hasini/Documents/Default Project/project33_multimodal_qi"
./.venv/bin/python -m pytest tests -q          # expect: 25 passed
./.venv/bin/python -m src.evaluate 2>&1 | tail # confirm metrics regenerate
./.venv/bin/python -m scripts.blind_demo --n 10 --seed 11  # held-out draw
./.venv/bin/python app/app.py                  # http://127.0.0.1:5001
```

Have these open in tabs/editors:

1. `docs/09_defence_pack.md` (this file) — facts.
2. `docs/10_viva_question_bank.md` — Q&A.
3. `reports/metrics.md` — every table.
4. `models/late_fusion.json` — weights, temperatures, curve.
5. `src/fusion.py` — `fit_late_fusion`.
6. `docs/06_research_logbook.md` — failures and fixes.
7. `docs/12` / `docs/13` — PBL-II and PBL-III packs, if the review is checkpoint-specific.
8. `report/R21_final_report.md` and `docs/14_rubric_coverage.md` — R21 evidence.
9. `docs/11_public_datasets.md` — dataset source, licence, Kaggle equivalence.
10. The demo at `http://127.0.0.1:5001`.

Numbers you must have on the tip of your tongue:

```
1,797 images · 6 classes · 1437/180/180 · 180 test · 1 image = 0.556 pp
clean: 97.8 / 92.2 / 100 / 100 / 100
harsh: 45.6 / 92.2 / 74.4 / 85.6 / 83.3
noise: 58.3 / 92.2 / 30.6 / 90.6 / 89.4
10% data harsh: 44.4 (vision) vs 83.9 (late)
weights 0.49/0.51 · T_v 0.50 · T_t 0.70 · gate 0.52, γ 0.5
delta +2.22 pp, CI [+0.56, +4.44] pp
4 rescued, 0 harmed · ECE 0.038 (vision) vs 0.076 (late)
```

If you remember nothing else: **clean is saturated; the claim is robustness and label efficiency;
the main limitation is synthetic notes; the main methodological contribution is the no-harm tuning
protocol.**
