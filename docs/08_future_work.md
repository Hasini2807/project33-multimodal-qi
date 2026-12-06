# 08 · Future Work (PBL-II Roadmap)

PBL-I built the foundation: a documented paired dataset, four working systems, a robustness-aware
fusion protocol, a degradation study, a low-data ablation, a demo and a feedback loop. PBL-II should
attack the things PBL-I could not defend, in this order.

The guiding principle: **fix validity before adding capability.** A bigger model on synthetic notes
is less valuable than a smaller model on real notes.

---

## 1. Priority 0 — Validity gaps (do these first)

### 1.1 Real or human-validated notes

**Problem.** The text branch learns `template-v1.0`'s vocabulary. 92.2% text accuracy and the size
of the fusion gain are optimistic relative to real inspector language.

**Plan.**

1. Collect 150–300 real notes (anonymised) from a partner plant, or write them by hand in a
   different register (longer, inconsistent, plant-specific shorthand, irrelevant remarks).
2. Build a **style-shift test set**: real/hand-written notes paired with the same test images. Report
   text-only and fusion accuracy on it. This is the single most informative PBL-II experiment.
3. Optionally generate paraphrases with an LLM, but have a human validate label consistency and
   realism. Keep the original template set as a controlled reference.
4. Report accuracy by note source (template vs real vs LLM-paraphrased) to quantify the gap.

**Success criterion.** A documented drop (expected) with the direction of the fusion effect intact.
If the fusion gain disappears on real notes, that is an important negative result and must be
reported, not hidden.

**Risks.** Privacy/consent, unreadable handwriting, inconsistent labels. Mitigation: anonymise,
transcribe with a second reviewer, store only text.

### 1.2 Multi-seed everything

**Problem.** One seed per ablation cell; the 10% → 25% vision result is non-monotonic and
uninterpretable.

**Plan.** 3–5 seeds for each ablation cell (10/25/100%, each model). Report mean ± sd and use a paired
test across seeds. Freeze the final reported models to one seed for reproducibility, but report the
distribution.

**Cost.** ~3–5× the ablation runtime (~25–40 min). Acceptable.

### 1.3 A proper pass/accept class

**Problem.** NEU-DET has no defect-free strip, so the system can never say "accept" and the
disposition is illustrative.

**Plan.** Options:

* combine NEU-DET with a defect-free surface dataset (e.g. a clean-strip sample from a partner);
* collect 200–400 defect-free images from the same line;
* treat "no predicted defect above a calibrated threshold" as accept, and evaluate the
  false-accept / false-reject trade-off explicitly.

Then define a **cost matrix** (cost of scrap vs rework vs missed defect) and choose thresholds that
minimise expected cost, not just maximise accuracy. Report a cost curve.

**Success criterion.** A calibrated accept/reject operating point with a stated false-accept rate.

---

## 2. Priority 1 — Modelling

### 2.1 Transformer text encoder

Replace TF-IDF + LR with DistilBERT (or a domain-pretrained model) fine-tuned on the notes.

**Why.** Better semantics, negation handling, and robustness to paraphrase — exactly what the
template notes do not test.

**How.** Keep the `predict_proba(texts) -> (n, 6)` interface. Add a `src/text_transformer.py` and a
config switch. Compare on clean, challenge and style-shift sets. Report latency and parameter count.

**Expected outcome.** Small clean gain, larger gain on real/paraphrased notes, worse interpretability
(use attention or integrated gradients instead of TF-IDF coefficients).

### 2.2 Learned fusion with regularisation

Current late fusion has two global scalars (`w`, per-branch `T`). A learned gate could use:

* branch confidence;
* branch entropy;
* agreement/disagreement;
* image-quality estimate;
* note evidence level (predicted, not given);
* class-specific reliability.

```
w_text(x) = σ(MLP([conf_v, conf_t, entropy_v, entropy_t, agreement]))
p = (1 − w_text) p_v + w_text p_t
```

**Risk.** With 180 validation samples, a learned gate will overfit. Mitigate with a tiny MLP, strong
weight decay, cross-validation, and comparison against the two-scalar baseline. If it does not beat
the baseline out-of-sample, keep the baseline and report that.

### 2.3 Calibration-aware fusion

PBL-I found late fusion is *less* calibrated than vision (ECE 0.076 vs 0.038). Options:

* fit a post-hoc calibrator on the fused output (temperature or isotonic, validation only);
* class-wise temperature scaling;
* Dirichlet calibration;
* report reliability diagrams per condition, not just clean.

**Success criterion.** Fused ECE ≤ vision ECE without losing accuracy.

### 2.4 Image-quality estimation as an explicit gate

Instead of tuning weights for an average of conditions, predict the current condition (clean, blur,
noise, …) or a continuous quality score, then select weights per condition. This turns the challenge
set from an evaluation into a deployment mechanism.

**Risk.** Condition classification is easy on synthetic corruptions and may not transfer to real
cameras. Validate on real logs before claiming anything.

### 2.5 Segmentation / localisation

Use the NEU-DET bounding boxes (already in `bbox_json`) to add a detection or segmentation head.
This answers *where* the defect is, which the current classifier cannot. Compare Grad-CAM against
ground-truth boxes as a sanity check on the explanations.

---

## 3. Priority 2 — Data and evaluation

### 3.1 Real camera degradations

Replace or augment the hand-designed corruptions with real captures:

* defocus at several apertures;
* motion blur at several exposure times;
* gain/noise at several ISO settings;
* compression at several bitrates;
* low-resolution sensors;
* dirty lens / partial occlusion (currently not modelled).

Build a small calibration rig and record the same physical samples under each condition. This makes
the robustness claim credible to a plant engineer.

### 3.2 A larger, harder test set

180 images is the binding constraint on every CI. Options:

* collect more labelled strip images;
* use cross-validation on the full 1,797 and report mean ± sd across folds (does not replace a true
  held-out set, but uses the data better);
* report per-class CIs, not just overall.

### 3.3 Human evaluation of the demo

The feedback database is an instrument, not a study. PBL-II should run a small structured evaluation:

* 5–10 inspectors or domain-adjacent users;
* a scripted set of 20 cases (clean, degraded, misleading notes, ambiguous notes);
* measure task accuracy, time, trust rating, and whether they notice branch disagreement;
* compare "fused only" vs "fused + branch votes + Grad-CAM" to test whether explanations help or
  induce automation bias.

**Ethics.** Consent, anonymised logs, no performance pressure on participants, right to withdraw.

### 3.4 Error taxonomy

Hand-label every test error into categories:

* visually ambiguous defect;
* annotation/label noise;
* note misleading;
* image degraded beyond recovery;
* model failure.

Report the distribution. This turns "4 errors" into an interpretable failure analysis and guides the
next data collection.

---

## 4. Priority 3 — Engineering and deployment

### 4.1 Production hardening

The current demo is localhost-only with no auth. Before any real deployment:

| Concern | Work |
|---|---|
| Auth / access control | SSO or plant role-based access |
| Secrets | environment variables / secret manager |
| Model serving | separate inference service, versioned artefacts |
| Latency | batch/async, model warm-up, GPU if needed |
| Monitoring | input drift, confidence distribution, correction rate |
| Logging | structured logs, PII policy, retention |
| Failure modes | fallback to vision-only, explicit "model unavailable" state |
| Storage | managed DB with backups, not a local SQLite file |
| Testing | integration + load tests, not just unit tests |
| Regulatory | traceability, model card, change control |

### 4.2 Model card and datasheet maintenance

Add a formal model card (intended use, factors, metrics, ethical considerations, caveats) and keep
the datasheet versioned with the dataset MD5. Any change to the generator or split must bump a
version and be recorded.

### 4.3 Active learning from feedback

The feedback DB already stores corrections. Close the loop:

1. Weekly job pulls corrections where `actual_class != predicted_class`.
2. Human confirms the label (avoid learning from mistakes).
3. Add confirmed hard cases to a priority pool.
4. Retrain with a hard-case-weighted sampler or a small fine-tuning run.
5. Evaluate on a frozen test set before promoting.

**Risk.** Feedback is biased towards cases users choose to review, and can drift. Keep a frozen
evaluation set and never train on it.

### 4.4 Reproducibility and CI

* Add a GitHub Actions (or equivalent) job: install, run tests, run a tiny smoke evaluation.
* Pin the environment with a lockfile, not just `requirements.txt`.
* Store dataset and challenge hashes in CI artefacts.
* Add a `make reproduce` target that rebuilds data, models, metrics and compares to a stored golden
  JSON within tolerance.

---

## 5. Suggested PBL-II work packages

| WP | Title | Depends on | Deliverable | Effort |
|---|---|---|---|---|
| WP1 | Real/hand-written note set + style-shift evaluation | — | new note set, comparison table | 2–3 weeks |
| WP2 | Multi-seed ablation | — | mean ± sd table, updated figures | 1 week |
| WP3 | Pass class + cost-sensitive thresholds | WP1 (labels) | accept/reject curve, cost analysis | 2–3 weeks |
| WP4 | Transformer text branch | WP1 | comparison vs TF-IDF, latency | 2 weeks |
| WP5 | Learned / quality-gated fusion | WP1, WP4 | fusion comparison, calibration | 2 weeks |
| WP6 | Calibration of fused output | WP5 | ECE improvement, reliability diagrams | 1 week |
| WP7 | Real camera degradation rig | — | new challenge set, robustness table | 2–3 weeks |
| WP8 | Human evaluation of the demo | WP1 | usability + trust results | 2 weeks |
| WP9 | Production hardening | WP8 | auth, serving, monitoring, model card | 3–4 weeks |
| WP10 | Segmentation head | WP3 | localisation metrics, Grad-CAM sanity check | 3 weeks |

A realistic PBL-II scope is **WP1 + WP2 + WP3 + WP6 + WP7**, with WP4/WP5 as stretch. WP9 belongs to
a deployment phase, not a course project, unless the brief explicitly asks for it.

---

## 6. What would change the conclusions

Be explicit about falsifiability:

| Finding | What would overturn it |
|---|---|
| Text compensates for degraded images | real notes that are uninformative or wrong more often than the template notes; a style-shift test where text accuracy collapses |
| Late fusion is more robust than early | a real-camera degradation set where early fusion does not collapse; a regularised early-fusion model trained with corruption augmentation |
| The note is worth ~10× the image labels | multi-seed runs showing the 10% result is a lucky seed; real notes needing more data to saturate |
| Fusion is calibrated enough for a demo | a user study showing inspectors over-trust the fused confidence; ECE remains worse than vision after post-hoc calibration |
| The clean gain is real but small | a larger test set where the 4 rescued samples are within noise |

A good PBL-II reports these tests even if they weaken the PBL-I story. That is what makes the work
research rather than a demo.

---

## 7. Reusable assets from PBL-I

| Asset | Reuse |
|---|---|
| `src/config.py` | single source of truth; extend with new model/condition switches |
| `src/notes.py` | template generator; keep as a controlled baseline when real notes arrive |
| `src/challenge.py` | deterministic corruptions; add real-camera conditions alongside |
| `src/fusion.py` | calibrated weighted/gated fusion; extend with learned gate |
| `src/evaluate.py` | metrics, bootstrap, figures, tables; add style-shift and cost curves |
| `scripts/run_ablation.py` | multi-seed wrapper |
| `app/` | demo; add auth, model versioning, export |
| `tests/` | invariants; extend to new data and models |
| `docs/03` datasheet | update with any new note source |
| `docs/06` logbook | continue chronologically; do not rewrite history |

---

## 8. Reading list

**Datasets and domain**

* Song, K. & Yan, Y. (2013). A noise robust method based on completed local binary patterns for hot-rolled
  steel strip surface defects. *Applied Surface Science.* (NEU-DET)
* NEU-DET corrected mirror: <https://huggingface.co/datasets/KeenForgeAI/NEU-DET-corrected>
* Bergmann, P. et al. (2019). MVTec AD — A comprehensive real-world dataset for unsupervised anomaly
  detection. *CVPR.*

**Fusion**

* Baltrušaitis, T., Ahuja, C. & Morency, L.-P. (2019). Multimodal machine learning: A survey and
  taxonomy. *IEEE TPAMI.*
* Atrey, P. K. et al. (2010). Multimodal fusion for multimedia analysis: a survey. *Multimedia Systems.*

**Calibration and evaluation**

* Guo, C. et al. (2017). On calibration of modern neural networks. *ICML.*
* Efron, B. & Tibshirani, R. (1993). *An Introduction to the Bootstrap.*
* Gebru, T. et al. (2021). Datasheets for datasets. *CACM.*

**Explainability**

* Selvaraju, R. R. et al. (2017). Grad-CAM: Visual explanations from deep networks via
  gradient-based localization. *ICCV.*

**Text**

* Joulin, A. et al. (2016). Bag of tricks for efficient text classification. *EACL.*
* Devlin, J. et al. (2019). BERT: Pre-training of deep bidirectional transformers for language
  understanding. *NAACL.*

**Human-in-the-loop**

* Amershi, S. et al. (2014). Power to the people: The role of humans in interactive machine learning.
  *AI Magazine.*
* Parasuraman, R. & Riley, V. (1997). Humans and automation: Use, misuse, disuse, abuse.
  *Human Factors.* (automation bias)

---

## 9. One-paragraph PBL-II proposal

> PBL-I showed that fusing an image with an inspector's note barely helps on clean data but recovers
> up to 40 points under image degradation and compensates for scarce image labels. Its main weakness
> is that the notes are synthetic, so the text branch is easier than reality. PBL-II will replace the
> template notes with a human-validated set of real/hand-written notes and a style-shift test, run
> the ablation across multiple seeds, add a defect-free class with cost-sensitive thresholds, and
> compare TF-IDF against a transformer text encoder under a learned, calibration-aware fusion gate.
> The deliverables are a documented real-note dataset, a fair early-vs-late comparison under
> multi-seed uncertainty, a cost-based accept/reject operating point, and a small human evaluation of
> the demo. Success is not a higher clean accuracy; it is a credible, falsifiable statement about
> when multi-modal fusion is worth deploying on a steel line.
