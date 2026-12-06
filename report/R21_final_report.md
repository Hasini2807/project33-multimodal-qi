# Multi-Modal Quality Inspection for Hot-Rolled Steel Strip

### Fusing Camera Images and Inspector Notes with Calibrated Late Fusion

**Course:** 21CSE732P — Applied AI in Manufacturing (Industry 5.0)
**Programme:** B.E. Computer Science and Engineering, Semester 5
**Batch / Slot:** Batch-1 / Slot-B · AY 2026-27 (Odd)
**Faculty guide:** Dr. Udendharn
**Student:** [Name] · [Roll number]
**Project:** 33 — Multi-Modal Quality Inspection (Vision + NLP)
**Date:** 6 November 2026

---

## Abstract

Hot-rolled steel strip is inspected by a camera and by a human who writes a short shift note. Most
defect classifiers use only the image; most note-processing tools use only the text. This project
asks whether the two channels can be fused so that the system is more robust than either alone, and
under what conditions that claim is actually true.

The visual modality is the public NEU-DET benchmark: 1,797 images, six defect classes, a held-out
180-image test split. The textual modality is a documented synthetic generator that produces
inspector-style notes at five controlled evidence levels (explicit, vague, ambiguous, misleading,
none), because no public corpus of paired steel images and real inspector notes exists at this scale.
Five systems are benchmarked: vision-only ResNet-18, text-only TF-IDF + logistic regression, early
feature fusion, calibrated weighted late fusion, and a confidence-gated late-fusion variant.

On clean data three systems tie at 100% accuracy, so the honest clean claim is “fusion does not hurt
and fixes four visually similar cases” (paired Δ = +2.2 pp, exact McNemar p = 0.125). The real result
is robustness: under seven deterministic camera degradations late fusion beats vision by 16–40 pp and
never falls below 77%, while early fusion is better on average but collapses to 31% on sensor noise.
A low-data ablation shows late fusion trained on 144 images reaching 83.9% under harsh degradation,
versus 45.6% for vision trained on all 1,437. A blind held-out harness, an explainable local demo, 25
automated tests, and a verified public-data reproduction path complete the submission.

**Keywords:** multimodal learning, late fusion, steel surface defects, NEU-DET, calibration,
robustness, explainability, human-in-the-loop inspection.

---

## Contents

1. [Introduction](#1-introduction)
2. [Literature and related work](#2-literature-and-related-work)
3. [Dataset](#3-dataset)
4. [Methodology](#4-methodology)
5. [Results](#5-results)
6. [Discussion](#6-discussion)
7. [Limitations and threats to validity](#7-limitations-and-threats-to-validity)
8. [Ethics, licence and reproducibility](#8-ethics-licence-and-reproducibility)
9. [Conclusion and future work](#9-conclusion-and-future-work)
10. [References](#10-references)
11. [Appendix A — Reproduction commands](#appendix-a--reproduction-commands)
12. [Appendix B — Glossary](#appendix-b--glossary)
13. [Appendix C — Evidence index](#appendix-c--evidence-index)

---

## 1. Introduction

### 1.1 Context

A hot-rolled steel coil leaves the mill with a surface that may carry crazing, inclusions, patches,
pitted surface, rolled-in scale, or scratches. A line camera images the strip; a human inspector looks
at the same strip, decides what to do with it (scrap, rework, or hold for review), and writes a short
note such as:

> *“Line 2, Shift A — dark elongated inclusion centre of the strip; segregated for scrap.”*

The two channels fail differently. The camera is fast and consistent but degrades with vibration,
sensor noise, poor lighting, compression, and low-resolution optics. The inspector is slower and
inconsistent but can recognise a defect from a few words and can flag ambiguity. A system that uses
only one channel inherits that channel's failure mode. A system that fuses them can, in principle,
hedge.

### 1.2 Problem statement

Given an image \(x\) of a steel surface and a short note \(n\), predict the defect class
\(y \in \{\text{crazing, inclusion, patches, pitted surface, rolled-in scale, scratches}\}\) and an
illustrative disposition. The research problem is not “build the most accurate classifier on clean
data” — that is already saturated. It is:

> **When does the note add information that the image does not have, and when does it mislead?**

That question determines the architecture, the evaluation design, and the honest claims.

### 1.3 Research questions

| ID | Question | Where answered |
|---|---|---|
| **RQ1** | Can fusion match or beat vision on clean data without hurting it? | §5.1 |
| **RQ2** | Does fusion help when the image degrades but the note does not? | §5.2 |
| **RQ3** | Which fusion architecture is more robust — early or late? | §5.2, §6.2 |
| **RQ4** | Does the note compensate for scarce image labels? | §5.3 |
| **RQ5** | Is the fused model calibrated and explainable enough for human-in-the-loop use? | §5.5, §5.6 |

### 1.4 Contributions

1. A **documented paired dataset**: public NEU-DET images plus a reproducible note generator with
   controlled evidence strength, published as a CSV with a fixed MD5.
2. A **five-system benchmark** on one held-out test set, with bootstrap CIs and an exact paired test
   rather than two independent accuracies.
3. A **robustness-aware tuning protocol** for late fusion: a 1 pp no-harm constraint on clean
   validation, followed by maximisation of mean macro-F1 across clean and degraded validation.
4. A **negative result reported honestly**: early fusion is better on average but catastrophically
   brittle on sensor noise; text-only wins the degradation average because the notes are synthetic
   and never degraded.
5. A **reproducible public-data path**: the same 1,797 images and identical annotations are
   obtainable from Hugging Face or Kaggle; the Kaggle rebuild reproduces the published CSV
   byte-for-byte.
6. A **working, explainable demo** with Grad-CAM, note-token attribution, a no-note fallback, and a
   human feedback loop, plus 25 automated tests.

---

## 2. Literature and related work

### 2.1 Steel surface defect benchmarks

NEU-DET is the standard public benchmark for hot-rolled strip: 1,800 grayscale images across six
classes, released with bounding boxes by Song and Yan (2013) and used in the end-to-end detection work
of He et al. (2020). The images are visually difficult for the reasons the authors state: large
intra-class variation (scratches can be horizontal, vertical, or slanted) and strong inter-class
similarity (rolled-in scale, crazing, and pitted surface overlap). The corrected mirror used here
removes one exact duplicate, two near-duplicates (a rotation and a 2-px shift), and three duplicated
boxes, leaving 1,797 images with pixels unchanged (KeenForgeAI, 2026).

Other public options were surveyed and rejected for this scope: MVTec AD and DAGM are images-only
and would force a synthetic text channel with no grounded role; GC10-DET duplicates NEU-DET's ground
without a text channel. The newer multimodal sets are discussed in §2.6.

### 2.2 Vision models for defect classification

ResNet-18 (He et al., 2016) is a deliberate choice over a larger backbone or a vision transformer.
With 1,437 training images, a pretrained ResNet-18 saturates validation within one epoch; a larger
model adds compute and variance without adding signal. The same reasoning motivates 160×160 input:
the source is 200×200 and the defects are textural, so aggressive resizing loses detail while 224×224
mostly adds cost.

### 2.3 Short-text representation

Inspector notes are short (mean 18 words in this dataset), domain-specific, and noisy (13.3% contain
a typo). TF-IDF with word (1–2) and character (3–5) n-grams plus multinomial logistic regression is a
strong baseline in this regime: character n-grams absorb typos without a spell checker, the model
needs very little data, it outputs calibrated-enough probabilities for fusion, and its coefficients
are directly interpretable. A transformer is the obvious upgrade, but it is not justified at 1,437
short notes; the interface (`predict_proba`) is kept compatible so it can be swapped later.

### 2.4 Multimodal fusion

Baltrušaitis et al. (2019) distinguish early (feature-level), late (decision-level), and hybrid
fusion. Early fusion can learn cross-modal interactions but couples the modalities: a corrupted
image embedding propagates through the shared representation. Late fusion keeps the branches
independent and combines their probability vectors; it cannot learn interactions, but it degrades
gracefully when one branch fails. This project tests both rather than assuming the answer.

A third option, confidence gating, weights the text branch by its own confidence. It is included as
a variant because it is a cheap way to approximate “trust the note when it is sure” — but it is not
assumed to dominate.

### 2.5 Calibration and explainability

Guo et al. (2017) show that modern networks are often miscalibrated and that a single temperature
scalar per model is a strong, cheap fix. Because late fusion averages probabilities, branch
confidence matters; each branch is therefore temperature-scaled on validation before blending.
Grad-CAM (Selvaraju et al., 2017) provides spatial evidence for the vision branch, and TF-IDF
coefficients provide lexical evidence for the text branch. Neither is a causal explanation, but both
make disagreements inspectable — which is the requirement for a human-in-the-loop tool.

### 2.6 The gap this project fills

Public multimodal industrial datasets now exist, but none fits this question without a caveat.
SteelDefectX (Zhao et al., 2026) provides 7,778 steel images with masks and four text forms, but its
free-form text is GPT-4o-generated and its 25 categories do not map one-to-one to NEU-DET's six.
IMDD-1M offers 1.24 M image-text pairs across 63 domains — far beyond laptop scale and far broader
than strip steel. MMAD is a multiple-choice VQA benchmark, not free-form notes.

The defensible design for a semester project is therefore: **public images + a documented synthetic
note channel + explicit validity caveats**, with a clear path to external validation. That is what
this report does, and the synthetic channel is treated as an object of study (evidence levels), not
as a hidden assumption.

---

## 3. Dataset

### 3.1 Images

| Property | Value |
|---|---|
| Source | NEU-DET, Northeastern University (Song & Yan, 2013) |
| Distribution | `KeenForgeAI/NEU-DET-corrected` (DOI 10.57967/hf/10536); Kaggle mirror verified equivalent |
| Images | 1,797 grayscale, 200×200, stored as 3-channel JPEG |
| Annotation | Pascal-VOC boxes, 4,177 after duplicate removal |
| Classes | 6 (crazing, inclusion, patches, pitted surface, rolled-in scale, scratches) |
| Split | 1,437 train / 180 val / 180 test |

Class distribution is stratified: 240/30/30 per class except patches, pitted surface, and scratches,
which have 239/30/30 after de-duplication. Test images are exactly 30 per class, so one image is
0.556 pp — a fact that governs how every result is interpreted.

### 3.2 Notes: why synthetic, and how

No public dataset pairs these images with real inspector notes. Rather than pretend otherwise, the
project generates notes with a template engine (`template-v1.0`, seed 2026) and controls the variable
that matters for fusion: **how much the note tells you**.

| Evidence level | Share | Example style | Purpose |
|---|---:|---|---|
| `explicit` | 61.3% | “dark elongated inclusion centre of strip; segregated for scrap” | the note is a reliable second label |
| `vague` | 18.9% | “surface problem on the centreline, monitor” | the note hints but does not name |
| `ambiguous` | 9.4% | words that overlap two visually similar families | tests confusion, not absence |
| `misleading` | 6.0% | names a *different* defect (human error) | tests whether the image can veto |
| `none` | 4.5% | “Shift log only — no relevant observations” | tests the true no-information case |

Notes also carry realistic surface noise: shorthand, typos (13.3%), truncation, and header/metadata
variation. Generation is deterministic per `sample_id`, so the dataset is rebuildable and the CSV MD5
is a stable audit artefact.

**What this buys:** the evidence-level study (§5.4) is only possible because the generator controls
strength. **What it costs:** the text branch learns generator vocabulary, and text-only performance
is optimistic. Both statements appear wherever the text result is reported.

### 3.3 Splits and leakage

The split is fixed, class-stratified, and checked:

| Check | Result |
|---|---|
| Source images in more than one split | 0 |
| Exact duplicate images | 0 |
| Empty notes | 0 |
| Duplicate notes | 0 |
| Missing values | 0 |
| Unreadable or wrong-size images | 0 |

Leakage matters because notes are generated from the label: if the same source image appeared in
train and test, the note would leak the answer. The zero-overlap check is enforced in
`tests/test_dataset.py`, not just asserted in prose.

### 3.4 Label space and disposition

The six classes are the dataset's own. The disposition (`scrap`, `rework`, `hold_for_review`) is an
**illustrative policy**, not ground truth:

| Class | Disposition | Rationale |
|---|---|---|
| crazing | scrap | network of fine cracks; not economically reworkable |
| pitted surface | rework | surface conditioning can remove shallow pits |
| patches | rework | localised; grind/patch |
| rolled-in scale | rework | surface conditioning |
| inclusion | hold for review | depth unknown; engineering call |
| scratches | hold for review | depth/length dependent |

There is **no pass/accept class**: NEU-DET contains only defective strip. The system therefore cannot
say “accept”. This is a dataset limitation, stated in the datasheet and in the demo.

### 3.5 Public source, licence and verification

The images are public and were obtained from the corrected Hugging Face mirror; the Kaggle mirror
(`kaustubhdikshit/neu-surface-defect-database`) is also supported. The two were compared directly:

* 1,797 images in common, **0 SHA-256 mismatches**;
* the three extra Kaggle images are exactly the duplicates the corrected mirror removes
  (`patches_105` exact, `scratches_247` rotated, `pitted_surface_292` shifted);
* the three XML differences are one duplicated box each; parsed box sets are identical after dedupe;
* rebuilding `paired_dataset.csv` from the Kaggle copy yields the **same MD5**
  (`5294c7f9f845a483cac7d137a52126a4`).

Licence position: the mirror's modifications are CC BY 4.0; the underlying images have an unstated
upstream licence and the Kaggle copy says “Unknown”. Use is therefore **research/coursework only**,
the repository does not redistribute the images, and the original papers are cited. Full details:
`docs/11_public_datasets.md`.

---

## 4. Methodology

### 4.1 Overview

```
image ──► ResNet-18 (160×160) ──► logits ──► temperature T_v ──► p_v ─┐
                                                                     ├─ w·p_v + (1−w)·p_t ──► decision
note  ──► TF-IDF (word+char) ──► logistic regression ──► T_t ──► p_t ┘
```

The default system is weighted late fusion. Four alternatives are trained for the benchmark:
vision-only, text-only, early fusion, and confidence-gated late fusion.

### 4.2 Vision branch

| Item | Value |
|---|---|
| Backbone | ResNet-18, ImageNet-1k pretrained, FC → `Linear(512, 6)` |
| Input | 160×160×3 |
| Augmentation (train) | RandomResizedCrop(0.72–1.0), horizontal + vertical flip, rotation ±12°, colour jitter 0.25 |
| Loss | cross-entropy, label smoothing 0.05 |
| Optimiser | AdamW, lr 3e-4, weight decay 1e-4 |
| Schedule | cosine, 18 epochs max, early stop patience 6 on validation macro-F1 |
| Batch / seed | 32 / 2026 |
| Actual run | stopped at epoch 7; best checkpoint epoch 1 |

Vertical flip is enabled because surface texture has no canonical orientation; rotation ±12° models
camera misalignment. Label smoothing prevents overconfident softmax on a small, quickly saturated
dataset.

### 4.3 Text branch

```
FeatureUnion[
  TfidfVectorizer(word, ngram 1–2, max_features 3000, sublinear_tf),
  TfidfVectorizer(char_wb, ngram 3–5, max_features 3000, sublinear_tf)
] → LogisticRegression(multinomial, lbfgs, max_iter 4000)
```

`C` is selected on validation from {0.1, 0.3, 1.0, 3.0, 10.0} by macro-F1 with NLL as tie-break;
selected `C = 1.0`. Character n-grams are the typo-robustness mechanism.

### 4.4 Early fusion

Image embedding (512-d, `fc → Identity`) is concatenated with a 256-d text projection
(`Linear(6000,256) → BatchNorm → ReLU → Dropout 0.35`), then `Linear(768,256) → ReLU → Dropout →
Linear(256,6)`. The backbone is trained at lr 1e-4 and the new head at 1e-3. Same loss, optimiser,
schedule, and patience as vision; 16 epochs max, stopped at epoch 7 (best epoch 2).

### 4.5 Late fusion and the no-harm protocol

Each branch is temperature-scaled on validation:

\[
p_v = \operatorname{softmax}(\log p_{\text{vision}} / T_v), \qquad
p_t = \operatorname{softmax}(\log p_{\text{text}} / T_t), \qquad
p_{\text{fused}} = w\,p_v + (1-w)\,p_t .
\]

Temperature scaling cannot change a branch's argmax, only its confidence — which matters because the
blend is confidence-sensitive. Fitted values: **T_v = 0.50, T_t = 0.70**.

The weight is **not** tuned on clean validation alone. On clean data the vision branch is perfect, so
the naive optimum is \(w = 1\) and the note is switched off. The protocol is:

1. Find the clean-validation optimum (\(w = 0.50\), macro-F1 = 1.000).
2. Keep every weight whose clean macro-F1 is within **1 pp** of it → eligible band
   \(w \in [0.49, 1.00]\).
3. Among the band, maximise mean macro-F1 over clean + five degraded validation sets
   (blur, noise, low contrast, downscale, harsh).
4. Selected **w = 0.49**, text weight 0.51.

This is a *no-harm* guarantee on clean validation, bought at a cost: the unconstrained robustness
optimum is \(w = 0.25\) (mean validation macro-F1 0.931 vs 0.855), but it gives up 4.5 pp clean
accuracy. The trade-off is explicit and published as a 101-point curve.

### 4.6 Confidence-gated variant

\[
w_{\text{text,eff}} = w_{\text{text}} \cdot c_t^{\gamma}, \qquad c_t = \max(p_t),
\]

with \(w_{\text{vision}} = 0.52\), \(\gamma = 0.5\). It down-weights the note when the text branch is
unsure. It is a variant, not the default, because it does not dominate (§5.2).

### 4.7 Degradation challenge set

`degrade-v1.0` applies seven deterministic corruptions to the test images, with notes unchanged:

| Key | Transformation | Severity |
|---|---|---|
| blur | Gaussian blur, radius 2.0 px | moderate |
| noise | additive Gaussian, σ = 26/255 | moderate |
| low_contrast | contrast × 0.45 | moderate |
| underexposed | brightness × 0.55 | moderate |
| jpeg | JPEG round-trip, quality 22 | severe |
| downscale | 200 → 80 → 200 px | severe |
| harsh | blur + noise + low contrast + JPEG + downscale | severe |

Seeds are derived from `(sample_id, kind, version)`, so the set rebuilds byte-identically. The notes
are deliberately **not** degraded: the experiment isolates image failure, which is the realistic
asymmetric case.

### 4.8 Metrics and statistics

* Accuracy, macro-F1, weighted-F1, NLL, Brier score, ECE.
* 95% bootstrap CIs (1,000 resamples) for clean metrics.
* Paired comparison fusion vs vision with an **exact McNemar test** on discordant pairs.
* Per-class F1, confusion matrices, and an evidence-level breakdown.
* Low-data ablation at 10% / 25% / 100% of training images.

### 4.9 Explainability

Grad-CAM on the predicted class produces a spatial heat map; TF-IDF coefficients for the predicted
class produce the note tokens with the largest positive contribution. The demo displays both branch
probabilities, the disagreement flag, the weights actually used, and a caveat when the note is empty.

---

## 5. Results

Full tables: `reports/metrics.md`; machine-readable: `reports/metrics.json`. Test n = 180 (30 per
class). All CIs are 95% bootstrap.

### 5.1 Clean test split (RQ1)

| System | Accuracy | 95% CI | Macro-F1 | NLL ↓ | ECE ↓ |
|---|---:|---|---:|---:|---:|
| Vision only | 0.978 | [0.956, 0.994] | 0.978 | 0.091 | 0.038 |
| Text only | 0.922 | [0.878, 0.961] | 0.922 | 0.354 | 0.129 |
| Early fusion | **1.000** | [1.000, 1.000] | **1.000** | **0.049** | 0.047 |
| Late fusion | **1.000** | [1.000, 1.000] | **1.000** | 0.094 | 0.076 |
| Gated late | **1.000** | [1.000, 1.000] | **1.000** | 0.074 | 0.064 |

Paired Δ (fusion − vision) = **+2.2 pp**, 95% CI [+0.56, +4.44]. Discordant pairs: 4 fusion-right,
0 fusion-wrong. Exact McNemar **p = 0.125**.

**Answer to RQ1:** fusion matches vision on clean data and fixes four visually similar cases, without
a single regression. The gain is directionally positive but **not statistically significant** at
α = 0.05 on 180 images. Clean accuracy is saturated; it is not the basis for a superiority claim.

### 5.2 Robustness (RQ2, RQ3)

| Condition | Vision | Text | Early | Late | Gated |
|---|---:|---:|---:|---:|---:|
| clean | 0.978 | 0.922 | 1.000 | 1.000 | 1.000 |
| blur | 0.611 | 0.922 | 0.861 | 0.772 | 0.783 |
| noise | 0.583 | 0.922 | **0.306** | 0.906 | 0.894 |
| low contrast | 0.833 | 0.922 | 0.994 | 0.906 | 0.917 |
| underexposed | 0.967 | 0.922 | 1.000 | 1.000 | 1.000 |
| JPEG q=22 | 0.978 | 0.922 | 1.000 | 0.994 | 0.994 |
| low resolution | 0.756 | 0.922 | 0.994 | 0.867 | 0.883 |
| harsh | 0.456 | 0.922 | 0.744 | **0.856** | 0.833 |
| **mean** | 0.770 | **0.922** | 0.863 | 0.913 | 0.913 |

Late fusion beats vision by +16.1 pp (blur), +32.2 pp (noise), +11.1 pp (low resolution), and
+40.0 pp (harsh), and never falls below 0.772.

**Answer to RQ2:** yes. When the image degrades and the note does not, the note is a genuine second
channel, not a decoration.

**Answer to RQ3:** late fusion is the safer default. Early fusion wins five of seven corruptions and
is the best-calibrated multimodal model, but it falls to **0.306 on sensor noise** — below either
branch. Its shared MLP has no mechanism to say “ignore this image”; late fusion gets that immunity
from its architecture. If deployment conditions are known and mild, early fusion is better; if they
are unknown, late fusion is the defensible choice.

**The counter-result:** text-only has the highest mean (0.922 vs 0.913). It is stated prominently
because it is true and because it bounds the claim. The notes are synthetic, label-aligned, and never
degraded; text-only also scores **0.000 on misleading notes** and **0.222 on `none` notes** (§5.4).
Fusion is a hedge that survives note failure, not an oracle-beater.

### 5.3 Low-data ablation (RQ4)

| Train images | Vision harsh | Text harsh | Early harsh | Late harsh |
|---:|---:|---:|---:|---:|
| 144 (10%) | 0.444 | 0.878 | 0.456 | **0.839** |
| 360 (25%) | 0.306 | 0.922 | 0.833 | 0.833 |
| 1,437 (100%) | 0.456 | 0.922 | 0.744 | **0.856** |

Late fusion trained on **144 images** reaches **83.9%** under harsh degradation; vision trained on
**all 1,437** reaches **45.6%**. The note is worth roughly 10× the image labels in this regime.

**Answer to RQ4:** yes, for robustness. Clean accuracy is already 0.978 at 10%, so the gain is not a
clean-accuracy effect. Caveat: one seed per cell; the 25% vision anomaly (0.306) is variance, not a
trend, so only the 10% vs 100% contrast is interpreted.

### 5.4 Note reliability (evidence-level ablation)

| Evidence | n | Vision | Text | Early | Late |
|---|---:|---:|---:|---:|---:|
| explicit | 102 | 0.961 | **1.000** | 1.000 | 1.000 |
| vague | 48 | 1.000 | 1.000 | 1.000 | 1.000 |
| ambiguous | 14 | 1.000 | 1.000 | 1.000 | 1.000 |
| **misleading** | 7 | 1.000 | **0.000** | 1.000 | 1.000 |
| **none** | 9 | 1.000 | **0.222** | 1.000 | 1.000 |

This is the clearest evidence that fusion does real work. On misleading notes the text model follows
the wrong class with confidence; the image vetoes it. On `none` notes the text model is near chance;
vision supplies all the signal. The `vague`/`ambiguous` rows are saturated and should not be
over-read (n = 48 and 14).

### 5.5 Calibration and weight sensitivity (RQ5)

ECE: vision 0.038, early 0.047, gated 0.064, late 0.076. Late fusion is **under-confident** (mean
confidence 0.924 at 100% accuracy), which is the safe direction for human review. It is still worse
calibrated than vision alone — a reported negative, not hidden.

The weight curve shows no knife-edge: clean macro-F1 stays 1.000 from \(w = 0.50\) to 1.00, while the
degraded mean falls smoothly. The selected \(w = 0.49\) is the conservative edge of a stable region.
The no-harm constraint costs ~7.5 pp mean validation macro-F1 relative to the unconstrained robust
optimum — a deliberate trade, not a free lunch.

### 5.6 Disagreement audit

| Outcome | Count |
|---|---:|
| Both right | 176 |
| Vision wrong, fusion right | 4 |
| Vision right, fusion wrong | 0 |
| Both wrong | 0 |

Four recoveries, zero regressions. Small, directional, mechanistically explained (visually similar
pairs disambiguated by the note), and not significant at α = 0.05.

### 5.7 Blind held-out demo

`scripts/blind_demo.py` draws test items at scoring time and runs the production inference path.

| Draw | Vision | Text | Fused |
|---|---:|---:|---:|
| Clean, n = 30, seed 11 | 0.933 | 0.933 | **1.000** |
| 25° rotation, n = 15, seed 11 | 0.867 | 0.867 | **0.933** |

These are demonstrations, not benchmarks (one image is 3.3 pp / 6.7 pp). They are consistent with
the full test-set results and are reported with the seed so they can be replayed.

---

## 6. Discussion

### 6.1 What the evidence supports

| Claim | Supported? | Basis |
|---|---|---|
| Fusion is more robust than vision under image degradation | **Yes, strongly** | +16 to +40 pp across seven conditions |
| Fusion is more accurate than vision on clean data | **Weakly** | +2.2 pp, p = 0.125, 4 discordant pairs |
| Early fusion is the best multimodal architecture | **Conditionally** | Best on 5/7 conditions, catastrophic on noise |
| The note substitutes for image labels | **Yes, for robustness** | 144-image late fusion beats 1,437-image vision by 38 pp on harsh |
| The system is calibrated | **Partly** | Vision ECE 0.038; late fusion 0.076 and under-confident |
| The system would work on real inspector notes | **Not established** | Notes are synthetic; this is the main validity gap |

### 6.2 Why text-only wins the average, and why that is not a contradiction

Text-only is evaluated on notes that are generated from the true label and never degraded. That is an
unrealistically favourable regime: real notes are late, incomplete, handwritten, and sometimes about
the previous coil. The fusion claim is **against vision**, not against a perfect oracle note. Under
note failure the ranking reverses completely: text-only is 0% on misleading notes and 22% on `none`,
while fusion is 100% on both. The correct engineering statement is:

> Use late fusion when either channel can fail; use text-only only if notes are guaranteed correct
> and always available — which they are not.

### 6.3 When to deploy which system

| Deployment condition | Recommendation |
|---|---|
| Clean, controlled lighting; notes reliable | Early fusion (best accuracy and NLL) or vision-only if notes are unavailable |
| Unknown or variable camera quality | **Late fusion** (no catastrophic failure mode) |
| Notes frequently missing or wrong | Late fusion with confidence gate, or vision-only + human review |
| Very few labelled images | Late fusion (note carries the decision) |
| Regulated audit trail | Late fusion + branch display + feedback DB (every decision is inspectable) |

### 6.4 Cost

Vision inference is ~50–150 ms per image on Apple MPS; the text branch is sub-millisecond; Grad-CAM
adds one backward pass. The demo's first request is ~3 s because it loads checkpoints. Training is
~7 epochs for vision and ~7 for early fusion at ~18 s/epoch on MPS. The system is laptop-deployable;
it is not a real-time line controller.

---

## 7. Limitations and threats to validity

| Threat | Effect | Mitigation / honest statement |
|---|---|---|
| **Synthetic notes** | Text branch learns generator vocabulary; text metrics optimistic | Generator documented; evidence-level stress test; limitation repeated in every summary; SteelDefectX proposed for external validation |
| **Small test set (n = 180)** | Wide CIs; 100% is fragile | Bootstrap CIs, paired test, degradation and ablation evidence; no SOTA claim |
| **Clean saturation** | Fusion weight under-determined on clean data | No-harm + degraded validation; full 101-point curve published |
| **One seed for ablation** | 10/25% comparisons noisy | Only endpoints interpreted; multi-seed deferred |
| **Hand-designed corruptions** | May not match a real camera | 7 conditions × 3 severities, deterministic, versioned |
| **No pass class** | Cannot say “accept” | Stated in datasheet and demo; needs a defect-free dataset |
| **Disposition policy invented** | `scrap`/`rework`/`hold` is not ground truth | Isolated in config; no accuracy claim |
| **Single material / plant** | No cross-plant generalisation | Stated; external validation is future work |
| **Late fusion ECE worse than vision** | Confidence less trustworthy | Reported; gated variant slightly better; demo shows branch votes |
| **Feedback DB is a convenience sample** | Dashboard stats are not a user study | Presented as an instrument, not field evidence |
| **Test split has more `vague` notes than train** | Text evaluated on a slightly harder distribution | Disclosed; conservative direction |

The single biggest gap is real notes. Everything else is a bounded, disclosed limitation; that one
changes what the text results mean.

---

## 8. Ethics, licence and reproducibility

### 8.1 Data ethics

* Public benchmark images; no personal data; no human subjects.
* Notes are synthetic, so no inspector is represented or judged.
* The disposition policy is illustrative and must not be used to make real scrap decisions.
* The demo has no authentication and binds to localhost; it must not be exposed as a production
  service without access control, audit, and a validated disposition policy.

### 8.2 Licence

* NEU-DET images: public, upstream licence unstated; mirror modifications CC BY 4.0; research use.
* Kaggle mirror: licence field “Unknown”; convenience, not a stronger grant.
* Code, notes, challenge set, demo and documentation: original work for this project.
* Pretrained ResNet-18 weights: torchvision, ImageNet, under their own licence.
* The repository does not redistribute images; they regenerate from the download script.

### 8.3 Reproducibility

| Guarantee | Mechanism |
|---|---|
| Same dataset | `scripts/download_neu_det.py` (HF or Kaggle) + committed CSV MD5 |
| Same split | Committed `paired_dataset.csv`; leakage test |
| Same notes | Deterministic generator, seed 2026 |
| Same challenge set | Seed derived from `(sample_id, kind, version)` |
| Same models | Fixed seed, checkpoints committed, config in `src/config.py` |
| Same numbers | `src.evaluate` regenerates `metrics.json` / `metrics.md` |
| Same demo | 25 tests exercise the API contract, fallback, and feedback |

Verified on this machine: 25 tests pass; the Kaggle rebuild reproduces the CSV MD5; the blind harness
replays with a seed.

---

## 9. Conclusion and future work

### 9.1 Conclusion

The project asked a narrow question — when does an inspector's note add information the image does
not have? — and answered it with a controlled benchmark rather than a single accuracy number.

The defensible claims are:

1. **Fusion does not hurt clean accuracy** and fixes four visually similar cases (p = 0.125, so
   “no harm”, not “superiority”).
2. **Late fusion is substantially more robust** than vision under image degradation (+16 to +40 pp),
   and has no catastrophic failure mode.
3. **Early fusion is conditionally better** but fails badly on sensor noise (0.306), which is the most
   interesting architecture result.
4. **The note substitutes for image labels in the robust regime** (144 images vs 1,437).
5. **The note can be wrong**, and fusion is what keeps that from becoming a wrong decision.

The honest caveat is equally important: the notes are synthetic and never degraded, so text-only wins
the degradation average. That is a statement about the generator, not about human inspectors, and it
is the first thing that must change.

### 9.2 Future work

1. **Real or inspector-validated notes** — even 100 hand-written notes in a different style would
   expose the generator dependence.
2. **External validation on SteelDefectX** — test vision transfer and show that fusion weights do
   *not* transfer without re-tuning.
3. **Multi-seed ablation** — replace the single-seed 10/25/100% comparison with mean ± sd.
4. **Transformer text branch** — replace TF-IDF when real notes justify it; the interface is ready.
5. **Defect localisation** — use the boxes for detection/segmentation; the current system says
   *what*, Grad-CAM only approximates *where*.
6. **Pass/accept class** — collect defect-free strip so the system can say “accept”.
7. **Deployment hardening** — authentication, audit, drift monitoring, and a validated disposition
   policy before any real line use.

---

## 10. References

1. Baltrušaitis, T., Ahuja, C., & Morency, L.-P. (2019). Multimodal machine learning: A survey and
   taxonomy. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 41(2), 423–443.
2. Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification
   learning algorithms. *Neural Computation*, 10(7), 1895–1923.
3. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural
   networks. *ICML*.
4. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition.
   *CVPR*.
5. He, Y., Song, K., Meng, Q., & Yan, Y. (2020). An end-to-end steel surface defect detection
   approach via fusing multiple hierarchical features. *IEEE Transactions on Instrumentation and
   Measurement*, 69(4), 1493–1504. <https://doi.org/10.1109/TIM.2019.2915404>
6. KeenForgeAI. (2026). *NEU-DET-corrected: cleaned NEU Surface Defect Database*. Hugging Face
   Datasets. <https://doi.org/10.57967/hf/10536>
7. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM:
   Visual explanations from deep networks via gradient-based localization. *ICCV*.
8. Song, K., & Yan, Y. (2013). A noise robust method based on completed local binary patterns for
   hot-rolled steel strip surface defects. *Applied Surface Science*, 285, 858–864.
   <https://doi.org/10.1016/j.apsusc.2013.08.123>
9. Zhao, S., Gui, J., Yu, B., & Tao, D. (2026). *SteelDefectX: A multi-form vision-language dataset
   and benchmark for steel surface defect analysis*. arXiv:2603.21824.
10. IMDD-1M. *Towards open-vocabulary industrial defect understanding*.
    <https://github.com/NinaNeon/IMDD-1M-Towards-Open-Vocabulary-Industrial-Defect->
11. MMAD: Multi-modal industrial anomaly detection benchmark.
    <https://huggingface.co/datasets/jiang-cc/MMAD>

---

## Appendix A — Reproduction commands

```bash
cd project33_multimodal_qi
python -m venv .venv && ./.venv/bin/pip install -r requirements.txt

# data (choose one)
python -m scripts.download_neu_det
python -m scripts.download_neu_det --source kaggle

# rebuild + verify
python -m src.build_dataset
python -m src.evaluate

# demo
./.venv/bin/python app/app.py            # http://127.0.0.1:5001
./.venv/bin/python -m scripts.blind_demo --n 30 --seed 11

# tests
./.venv/bin/python -m pytest tests -q    # 25 passed
```

Expected dataset fingerprint: 1,797 rows, MD5 `5294c7f9f845a483cac7d137a52126a4`.

---

## Appendix B — Glossary

| Term | Meaning |
|---|---|
| **Early fusion** | Combine modalities before the decision layer (here: concat embeddings → MLP) |
| **Late fusion** | Combine per-branch probability vectors at the decision layer |
| **Temperature scaling** | Divide logits by a scalar fitted on validation to calibrate confidence |
| **ECE** | Expected calibration error: gap between confidence and accuracy |
| **NLL** | Negative log-likelihood; a proper scoring rule |
| **No-harm constraint** | Keep only fusion weights whose clean validation score is within 1 pp of the optimum |
| **Evidence level** | The generator's control on how informative a note is |
| **Held-out set** | Data never used for training or tuning; here the 180-image test split |
| **McNemar test** | Paired test on discordant binary outcomes |
| **Grad-CAM** | Gradient-weighted class activation map for spatial explanation |

---

## Appendix C — Evidence index

| Claim | File |
|---|---|
| All headline numbers | `reports/metrics.json`, `reports/metrics.md` |
| Clean / degraded tables | `reports/tables/clean_metrics.csv`, `challenge_metrics.csv` |
| Per-class and evidence tables | `reports/tables/per_class_f1.csv`, `evidence_breakdown.csv` |
| Ablation | `reports/tables/ablation_lowdata.csv` |
| Disagreements | `reports/tables/disagreements.csv` |
| Blind demo runs | `reports/tables/blind_demo_*_seed*.csv` |
| Fusion weights / curve | `models/late_fusion.json` |
| Dataset provenance | `docs/03_dataset_datasheet.md`, `docs/11_public_datasets.md` |
| Method detail | `docs/04_methodology.md` |
| PBL-II pack | `docs/12_pbl2_benchmark_and_robustness.md` |
| PBL-III pack | `docs/13_pbl3_final_system_and_demo.md` |
| Logbook | `docs/06_research_logbook.md` |
| Viva preparation | `docs/09_defence_pack.md`, `docs/10_viva_question_bank.md` |
| Rubric mapping | `docs/14_rubric_coverage.md` |
