# 04 · Methodology

This document explains **what was built, why, and how it was tuned** — enough that a reviewer can
reproduce the numbers and defend every design choice.

Contents

1. Experimental design and research questions
2. Data pipeline
3. Models (vision, text, early fusion, late fusion, gated variant)
4. Late-fusion tuning protocol (the important part)
5. Degradation challenge design
6. Low-data ablation design
7. Evaluation metrics
8. Hyperparameters
9. Leakage and fairness rules
10. Reproducibility

---

## 1. Experimental design

Five systems are compared on the same test data:

| ID | System | Image | Note | Fusion |
|---|---|---|---|---|
| V | Vision only | ResNet-18 | — | — |
| T | Text only | — | TF-IDF + LR | — |
| E | Early fusion | ResNet-18 embedding | TF-IDF → MLP | feature concatenation, joint training |
| L | Late fusion | ResNet-18 probs | TF-IDF + LR probs | calibrated weighted average |
| G | Gated late fusion | same | same | text weight scaled by text confidence |

Two extra studies stress the systems:

* **Degradation challenge** — 7 deterministic image corruptions applied to the test images, notes
  unchanged. Answers: *does the note rescue the decision when the camera degrades?*
* **Low-data ablation** — retrain V, T, E, L on 10% and 25% of the training images. Answers: *does
  the note compensate for scarce image labels?*

Research questions and where they are answered:

| RQ | Question | Evidence |
|---|---|---|
| RQ1 | Can fusion match or beat vision on clean data without harming it? | clean test table, paired bootstrap |
| RQ2 | Does fusion help when the image degrades but the note does not? | 7-condition challenge table |
| RQ3 | Which fusion architecture is more robust, early or late? | challenge table + degradation-specific failures |
| RQ4 | Does the note compensate for scarce image labels? | 10% / 25% / 100% ablation |
| RQ5 | Is the system calibrated and explainable enough for human-in-the-loop use? | ECE/NLL/Brier, reliability diagram, Grad-CAM, feedback dashboard |

---

## 2. Data pipeline

```
NEU-DET images (1,797)
        │
        ├── canonical split (1437/180/180)
        │
        └── template-v1.0 note generator (seed = sample_id)
                    │
             paired_dataset.csv
             ├── train.csv  1,437
             ├── val.csv      180   ← model selection + fusion tuning
             └── test.csv     180   ← touched once, for reporting
```

**Text preprocessing** is inside the model, not the CSV: lowercase, strip accents, word
1–2-grams and character 3–5-grams. No stop-word removal (negations and short words carry signal in
these notes) and no stemming (character n-grams already absorb morphology and typos).

**Image preprocessing**:

* train: `RandomResizedCrop(160, scale=(0.72,1.0), ratio=(0.85,1.18))`, horizontal + vertical flip,
  rotation ±12°, colour jitter (brightness/contrast 0.25), ImageNet normalisation;
* eval: `Resize(160)`, ImageNet normalisation.

Vertical flip is safe because surface defects are not gravity-oriented; rotation is kept small to
avoid inventing defect geometry.

---

## 3. Models

### 3.1 Vision branch (V)

ResNet-18, ImageNet-1k pretrained, final FC replaced with `Linear(512, 6)`.

| Item | Value |
|---|---|
| Input | 160×160×3 |
| Loss | cross-entropy with label smoothing 0.05 |
| Optimiser | AdamW, lr 3e-4, weight decay 1e-4 |
| Schedule | cosine annealing over 18 epochs |
| Early stopping | patience 6 on validation macro-F1 |
| Batch size | 32 |
| Seed | 2026 |
| Actual run | stopped at epoch 7; best checkpoint at epoch 1 (val macro-F1 = 1.000) |

Label smoothing is used because the dataset is small and the model saturates quickly; it keeps the
softmax from becoming overconfident without changing the argmax.

### 3.2 Text branch (T)

```
note ──► FeatureUnion[
            TfidfVectorizer(word, 1–2 grams, max 3,000, sublinear tf),
            TfidfVectorizer(char_wb, 3–5 grams, max 3,000, sublinear tf)
         ] ──► LogisticRegression(multinomial, lbfgs, max_iter=4000)
```

`C` is chosen on the validation split from `{0.1, 0.3, 1.0, 3.0, 10.0}` by macro-F1, with NLL as
tie-break. Selected `C = 1.0` (validation macro-F1 = 0.9057, NLL = 0.391). Total features: 6,000.

Why this model:

* strong on short domain text with tiny training sets;
* character n-grams handle the 13.3% typo rate without a spell checker;
* coefficients are directly interpretable (used in the demo's "which words mattered" panel);
* outputs probabilities, which late fusion needs;
* the interface (`predict_proba(texts) -> (n, 6)`) lets a transformer replace it in PBL-II without
  touching the fusion code.

### 3.3 Early fusion (E)

```
image ──► ResNet-18 backbone (fc → Identity) ──► 512-d embedding ─┐
                                                                  ├─ concat(768) ─► Linear(768,256)
note  ──► TF-IDF (6,000-d) ─► Linear(6000,256) ─► BN ─► ReLU ─► Dropout(0.35) ─┘                │
                                                                                    ReLU ─► Dropout
                                                                                         │
                                                                                    Linear(256,6)
```

The CNN and the text projection are **trained jointly**. The backbone uses lr 1e-4 and the
randomly-initialised text/head branches use lr 1e-3 (a 10× higher rate), because pretrained features
need less movement than new layers. Same loss, optimiser, schedule, batch size and patience as V;
16 epochs max. Actual run stopped at epoch 7, best checkpoint epoch 2 (val macro-F1 = 1.000).

This is "early" in the fusion taxonomy sense: modalities are combined **before** the decision layer,
so the network can learn cross-modal interactions. The cost is that a corrupted image embedding can
dominate the shared representation, and the text path cannot independently veto it.

### 3.4 Late fusion (L)

Each branch produces a probability vector. Both are **temperature-scaled**, then averaged:

```
p_v = softmax(log p_vision / T_v)
p_t = softmax(log p_text   / T_t)
p_fused = w · p_v + (1 − w) · p_t
```

Temperature scaling (Guo et al., 2017) is a single scalar per branch, fitted on validation data by
minimising NLL. It cannot change the argmax of a branch, only its confidence — which matters because
the weighted average is confidence-sensitive.

The fitted values are `T_v = 0.50`, `T_t = 0.70`. Both are below 1, i.e. the raw models were
*under*-confident on validation (a consequence of label smoothing and a saturated validation set).
The final weights are `w = 0.49` for vision and `0.51` for text.

Why late fusion:

* **modular** — each branch can be trained, debugged and explained separately;
* **graceful degradation** — if one branch is corrupted, the other still contributes;
* **auditable** — the demo can show both branch probabilities and the exact weights;
* **cheap to re-tune** — no retraining when a branch changes.

The cost is that it cannot learn fine-grained cross-modal interactions (e.g. "if the note says
*centre* and the saliency map is at the edge, distrust the note"). That is left for PBL-II.

### 3.5 Confidence-gated late fusion (G)

```
conf_t = max(p_t)
w_text_eff = w_text · conf_t^γ
p_fused = (1 − w_text_eff) · p_v + w_text_eff · p_t
```

The idea: when the text model is unsure (e.g. a `none`-evidence note), its vote should count less.
`γ` controls how aggressively. `γ = 0` reduces to plain weighted fusion. `w` and `γ` are tuned by
the same protocol as L, over `w ∈ {0.30, 0.32, …, 1.00}` and `γ ∈ {0, 0.5, 1, 1.5, 2, 3}`.

The fitted gate uses `w_vision = 0.52` and `γ = 0.5` (from `models/late_fusion.json`). In
practice it behaves like a mildly text-leaning blend that backs the note off as its confidence
falls. It helps on blur (+1.1 pp) and low contrast (+1.1 pp) but hurts the stacked `harsh` condition
(−2.2 pp), so plain L is the recommended default.

---

## 4. Late-fusion tuning protocol

This is the most important methodological decision in the project, because the naive protocol gives
a misleading answer.

### 4.1 The failure of the naive protocol

On the clean validation split the vision branch has **macro-F1 = 1.000**. Any positive text weight
can only add noise, so a clean-only search returns:

```
w_vision = 1.00, w_text = 0.00
```

i.e. "fusion" degenerates to vision-only. Reporting that as "fusion doesn't help" would be wrong:
the tuning objective simply never asked about the regime where fusion matters.

### 4.2 The protocol actually used

All tuning uses **validation data only** (clean + degraded validation copies). No test image, and no
test degradation, is ever seen during tuning.

1. Fit `T_v` and `T_t` on clean validation by NLL.
2. Apply those temperatures to every validation set (clean, blur, noise, low-contrast, downscale,
   harsh) so all sets share one probability scale.
3. Sweep `w ∈ {0.00, 0.01, …, 1.00}`.
4. Compute **clean-validation macro-F1** for each `w` and find `clean_best = max_w clean_F1(w)`.
5. Keep only weights with `clean_F1(w) ≥ clean_best − 0.01` — the **no-harm constraint** (at most
   1 percentage point of clean loss).
6. Among eligible weights, maximise the **mean macro-F1 across all six validation sets**; break ties
   by mean NLL, then by larger `w_vision`.

Step 5 is what stops the five degraded sets from outvoting the single clean set. Step 6 is what
makes the chosen weight useful outside the clean regime. The selected point is `w_vision = 0.49`.

```
clean-optimum region  ─────────────┐
                                   │  eligible (within 1 pp)
w: 0.0 ............................ 0.49 .............. 1.0
                                   ↑
                    best mean macro-F1 over clean+degraded
```

The full sweep is stored in `models/late_fusion.json` under `weight_curve`, and plotted in
`reports/figures/late_fusion_weight.png`. Because the rule is written down and data-driven, it can be
criticised and re-run rather than hand-waved.

**Honest caveat:** the 1 pp tolerance is a design choice. The results should be read as "under a
no-harm-on-clean constraint, the robust optimum is an even split". A different tolerance would give
a different `w`; the sensitivity is visible in the stored curve.

### 4.3 Why tune on degraded validation at all?

Because the operational claim is about degraded cameras. Tuning only on clean data answers a question
nobody is asking ("how should we fuse when everything is perfect?"). Tuning on clean + degraded data
answers the real question while the no-harm constraint protects the clean case. This is a form of
**robust optimisation** over a small, documented set of deployment conditions.

---

## 5. Degradation challenge set

`src/challenge.py`, version `degrade-v1.0`. Seven conditions, applied to the same test images; the
notes are **not** changed.

| Key | Label | Operation | Severity |
|---|---|---|---|
| `blur` | Motion / vibration blur | Gaussian blur, radius 2.0 px | moderate |
| `noise` | Sensor noise | additive Gaussian, σ = 26/255 | moderate |
| `low_contrast` | Low contrast | contrast × 0.45 | moderate |
| `underexposed` | Underexposed | brightness × 0.55 | moderate |
| `jpeg` | JPEG artefacts | JPEG round-trip at quality 22, 4:2:0 | severe |
| `downscale` | Low-resolution camera | halve resolution, then bilinear upsample | severe |
| `harsh` | Harsh combination | blur + noise + low contrast + underexposure + JPEG + downscale | severe |

**Determinism.** Each corrupted image uses a seed derived from
`md5("degrade-v1.0:<sample_id>:<kind>")`, so a reviewer can rebuild byte-identical images. The
manifest (`data/processed/challenge_manifest.json`) records the version, operation and counts.

**Why these conditions.** They map to real line-camera failure modes: vibration, sensor gain,
lighting, compression and low-cost cameras. `harsh` is deliberately beyond a realistic single fault;
it tests graceful degradation, not a deployment condition.

**What it does not model.** Occlusion, dirt on the lens, motion of the strip, or a mis-aimed camera.
Those would change the image content, not just its quality, and are left for PBL-II.

---

## 6. Low-data ablation

`scripts/run_ablation.py`.

* Fractions: 10%, 25%, 100% of the **training** split.
* Sampling is stratified by class with seed 2026, so every class is represented
  (10% → 144 images, 24 per class).
* For each fraction, retrain V, T, E and L from scratch (10 epochs), then evaluate on the clean test
  split and the `harsh` test split.
* The 100% row reuses the published final models rather than retraining, to keep the reference
  consistent with `reports/metrics.json`.
* Ablation checkpoints are written to `models/ablation/` and never overwrite the final models.
* Late fusion is refitted per fraction with the same robustness-aware protocol, using clean +
  `harsh` validation sets.

**What it isolates.** The text model is trained on the notes of the *same* subset, so this is not a
"free text" ablation — it measures whether a *jointly scarce* image+note dataset still supports
fusion. The text branch needs far fewer examples to reach its ceiling, which is exactly why it can
carry the system when images are scarce.

---

## 7. Evaluation metrics

All metrics are computed by `src/evaluate.py` and written to `reports/metrics.json`.

| Metric | Why |
|---|---|
| Accuracy | intuitive headline |
| Macro-F1 | equal weight per class; the classes are balanced, but macro-F1 is still the safer primary metric |
| Weighted-F1 | sensitivity to class frequency |
| NLL | proper scoring rule; punishes confident errors |
| Brier (multiclass) | calibration + discrimination |
| ECE (15 bins) | how far confidence is from accuracy |
| Per-class F1 | which classes are confused |
| Confusion matrix | structure of errors |
| Bootstrap 95% CI (1,000 resamples) | uncertainty from a 180-image test set |
| Paired bootstrap delta vs vision | is the fusion gain bigger than resampling noise? |

**Bootstrap procedure.** Resample the 180 test rows with replacement 1,000 times (seed 2026).
For each resample compute accuracy and macro-F1 for every model. Report the 2.5th/97.5th
percentiles. For the delta, compute the *paired* difference on the same resample (same rows for both
models), which is the correct interval for "model A vs model B on the same test set".

**Calibration.** Temperature scaling is fitted on validation, never on test. ECE is reported after
fusion because a weighted average of two calibrated distributions is not guaranteed to be
calibrated; the late-fusion ECE (0.076) is in fact worse than vision-only (0.038), which is reported
honestly.

---

## 8. Hyperparameters (single source of truth: `src/config.py`)

| Parameter | Value |
|---|---|
| Seed | 2026 |
| Image size | 160 |
| Batch size | 32 |
| DataLoader workers | 0 (macOS/MPS safety) |
| Vision epochs / lr / wd | 18 / 3e-4 / 1e-4 |
| Vision early-stopping patience | 6 |
| Label smoothing | 0.05 |
| Text word features / char features | 3,000 / 3,000 |
| Text `C` grid | 0.1, 0.3, 1.0, 3.0, 10.0 |
| Early-fusion epochs | 16 |
| Early-fusion backbone lr / head lr | 1e-4 / 1e-3 |
| Early-fusion text projection | 256-d, dropout 0.35 |
| Late-fusion weight grid | 0.00–1.00 step 0.01 |
| Gate grid | w 0.30–1.00 step 0.02; γ ∈ {0, 0.5, 1, 1.5, 2, 3} |
| Temperature grid | 0.50–3.00 step 0.05 |
| Clean tolerance | 0.01 macro-F1 |
| Bootstrap resamples | 1,000 |

No hyperparameter was tuned on the test split. The only test-set contact is the final reporting run.

---

## 9. Leakage and fairness rules

1. **Split leakage** — checked by `source_id`; 0 sources appear in more than one split.
2. **Note leakage** — a note is generated only from its own sample's class, bbox and id; it never
   sees the image features or another sample's label.
3. **Tuning leakage** — temperatures, weights, gate parameters and text `C` are chosen on
   validation. Test is reporting-only.
4. **Challenge leakage** — the challenge is built from the test split *after* all tuning. The tuning
   uses degraded **validation** images, never degraded test images.
5. **Ablation leakage** — subsets are drawn only from the training split; validation and test stay
   fixed.
6. **Duplicate images / notes** — 0 exact duplicate images; 0 duplicate notes (duplicate notes would
   make the text task artificially easy).
7. **No label in the text features** — the text model sees only `note_text`. The demo does not pass
   the ground-truth class into the model.

One subtle point: on clean data the vision model is perfect on validation, so any fusion weight
tuned there is under-determined. That is why the protocol uses degraded validation sets and a
no-harm constraint, and why the result is reported with the full weight curve rather than a single
number.

---

## 10. Reproducibility

```bash
./.venv/bin/python -m src.build_dataset      # data
./.venv/bin/python -m scripts.train_all      # models + late fusion
./.venv/bin/python -m src.evaluate           # metrics + figures + challenge
./.venv/bin/python -m scripts.run_ablation   # low-data study
./.venv/bin/python -m pytest tests -q        # 25 checks
```

Everything is seeded, and the challenge set and notes are pure functions of their inputs. The only
non-determinism is GPU/MPS kernel scheduling; on CPU the runs are bit-reproducible in practice, on
MPS they are reproducible up to floating-point noise. See `docs/02_data_and_tooling.md` for runtimes
and the full artefact inventory.

---

## 11. Design decisions a reviewer may challenge

| Decision | Defence | What would change it |
|---|---|---|
| Template notes, not an LLM | exact control of evidence strength; no hallucinated labels; fully documented | real notes, or LLM paraphrases validated by a human |
| ResNet-18, not a transformer | 1.8k images; pretrained CNN is the right capacity | more data, or a ViT with strong augmentation |
| TF-IDF + LR, not BERT | fast, interpretable, robust to typos, tiny data | real notes with richer semantics |
| Weighted late fusion, not learned stacking | modular, auditable, small validation set | a larger calibration set, or a learned gate with regularisation |
| 1 pp clean tolerance | explicit, inspectable trade-off | cost model that says clean errors are more/less expensive |
| Seven hand-designed degradations | reproducible and interpretable | real camera logs / domain-randomised corruption |
| No pass class | NEU-DET has none; inventing one would be fabrication | a dataset with defect-free strip |
