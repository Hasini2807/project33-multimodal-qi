# 07 · Viva & Study Guide

**You can learn this.** This guide assumes you know some Python and a little ML, and teaches the
rest from zero. It is organised so you can read it once for the story, then use the 7-day plan, then
drill the 30 viva questions.

If you only have 30 minutes: read §1, §2, §5, §8 (Q1–Q10) and §9.

---

## 1. The 60-second story

> A steel coil is inspected by a camera and by a human who writes a short note. Usually they are used
> separately. I paired 1,797 real NEU-DET images with synthetic but documented inspector notes, then
> compared four systems: image-only, note-only, early fusion (combine features, train jointly) and
> late fusion (combine calibrated decisions).
>
> On clean images the CNN is already at 97.8%, so fusion only adds 2.2 points — the CNN was
> confusing visually similar defects and the note fixed all four errors. The interesting result is
> robustness: when I degraded the images but left the notes unchanged, image-only collapsed to 45.6%
> under harsh corruption while late fusion held 85.6% — a 40-point gain. Early fusion was better on
> average but crashed to 30.6% on sensor noise, because a corrupted image embedding poisons the
> shared representation. With only 10% of the image labels, late fusion still reached 83.9% under
> harsh degradation, versus 45.6% for an image-only model with all the labels.
>
> I also built a demo that shows both branch votes, a Grad-CAM heatmap and the note words that
> mattered, and collects reviewer feedback in SQLite. The honest limitation is that the notes are
> synthetic, so the text branch is easier than real life; replacing them is the first PBL-II task.

That is the whole project. Everything below is detail you can defend.

---

## 2. Vocabulary you must own

| Term | One-line meaning |
|---|---|
| **Modality** | A type of input: here, an image and a piece of text. |
| **Multi-modal** | A system that uses more than one modality. |
| **Fusion** | Combining modalities. *Early* = combine features before the decision. *Late* = combine decisions/probabilities. |
| **Baseline** | The simplest credible system you must beat to justify complexity. Here: image-only and text-only. |
| **Ablation** | Remove or change one component to see its effect. Here: reduce training data, add degradations, remove a branch. |
| **Robustness** | Performance when inputs shift away from the training distribution. |
| **Calibration** | Whether predicted confidence matches observed accuracy. |
| **Class imbalance** | Unequal class counts. Not a big issue here (roughly balanced), but macro-F1 still protects against it. |
| **Leakage** | Information from test/target sneaking into training or tuning. |
| **Grad-CAM** | A heatmap showing which image regions pushed a CNN towards a class. |

---

## 3. Concept primers (from zero)

### 3.1 What a CNN does

A convolutional neural network stacks filters over an image. Early layers detect edges and colours;
later layers detect textures and shapes; the final layer turns a feature vector into class scores.

* **Convolution:** slide a small filter over the image, compute a dot product at each position. It
  detects a local pattern and is *translation-equivariant* (a scratch is still a scratch if it moves).
* **Pooling / stride:** shrink the spatial map so later layers see a larger area.
* **ReLU:** `max(0, x)`, a cheap non-linearity.
* **Softmax:** turn scores (logits) into probabilities that sum to 1.

**ResNet** adds *skip connections*: `y = F(x) + x`. This lets gradients flow through deep networks
and made 18+ layer CNNs trainable. ResNet-18 is the small version: 18 weight layers, ~11M parameters.

**Transfer learning:** start from weights trained on ImageNet (1.2M images, 1,000 classes). The early
layers already know edges/textures, so on 1,437 steel images you fine-tune rather than train from
scratch. This is why the model saturates in one epoch.

**Why 160×160?** The source is 200×200. Resizing to 160 cuts compute ~1.5× with no measured accuracy
loss; 224 is ~2× slower on this hardware for no gain.

### 3.2 Loss and optimisation

* **Cross-entropy loss:** `−log p(true class)`. If the model gives the true class probability 0.9,
  loss is 0.105; if it gives 0.01, loss is 4.6.
* **Label smoothing (0.05):** instead of target 1.0, use 0.95 for the true class and spread 0.05 over
  the rest. It discourages extreme confidence and usually improves calibration.
* **AdamW:** gradient descent with per-parameter adaptive step sizes plus decoupled weight decay.
* **Learning rate schedule:** cosine annealing decays the LR smoothly to near zero.
* **Early stopping:** stop when validation macro-F1 has not improved for 6 epochs; keep the best
  checkpoint.
* **Batch size 32:** how many examples per gradient step.

### 3.3 Text: TF-IDF and logistic regression

**Bag of words** ignores word order and counts words.

**TF-IDF** weights a term by:

* **TF** — how often it appears in this note;
* **IDF** — how rare it is across all notes: `log(N / df)`, where `df` is the number of notes
  containing it.

So "the" gets a low weight (appears everywhere) and "inclusion" a high weight (rare, discriminative).
`sublinear_tf=True` uses `1 + log(tf)` so a word repeated 10× does not dominate.

**N-grams** capture short sequences:

* word 1–2-grams: `"hairline"`, `"hairline crack"`;
* character 3–5-grams: `"hai"`, `"airl"`, `"rline"`.

Character n-grams are why typos like `viual` or `centtre` still match `visual` / `centre`. This is a
deliberate design choice for noisy notes, not an accident.

**FeatureUnion** concatenates the word and character matrices: 3,000 + 3,000 = 6,000 dimensions.

**Logistic regression** learns one weight vector per class and outputs
`softmax(Wx + b)`. It is linear, fast, interpretable (a weight per feature per class) and strong on
small text datasets. `C` is the inverse regularisation strength: small `C` = stronger regularisation.

### 3.4 Early vs late fusion

```
EARLY (feature-level)
image ─► CNN ─► 512-d ─┐
                       ├─ concat ─► MLP ─► class
note  ─► TF-IDF ─► 256-d ┘

LATE (decision-level)
image ─► CNN ─► p_v ─┐
                     ├─ weighted average ─► class
note  ─► LR  ─► p_t ─┘
```

| | Early | Late |
|---|---|---|
| Learns interactions | ✅ | ❌ |
| Robust to one bad modality | ❌ shared representation | ✅ other branch survives |
| Modular / debuggable | ❌ | ✅ |
| Needs joint training | ✅ | ❌ |
| Explainable per branch | harder | easy |

**Intuition:** early fusion is like two experts writing a shared report — if one is confused, the
report is confused. Late fusion is like two experts voting — if one is confused, the other can
outvote them.

### 3.5 Classification metrics

For one class, with predictions vs truth:

| | Predicted positive | Predicted negative |
|---|---|---|
| **Actually positive** | TP | FN |
| **Actually negative** | FP | TN |

* **Precision** = TP / (TP + FP) — when it says this class, how often is it right?
* **Recall** = TP / (TP + FN) — of the true instances, how many did it find?
* **F1** = harmonic mean of precision and recall = `2PR / (P+R)`.
* **Macro-F1** = average F1 over classes, **equal weight per class**. Use it when every class matters.
* **Weighted-F1** = average weighted by class support. Use it when frequent classes matter more.
* **Accuracy** = fraction correct. Misleading when classes are imbalanced.

Here classes are balanced (30 each in test), so accuracy and macro-F1 agree closely. Macro-F1 is still
the primary metric because it is the safer habit and it is what the fusion tuner optimises.

**Confusion matrix:** rows = true class, columns = predicted. Off-diagonal cells show *which* classes
are confused. This is how we found that vision confuses `inclusion` with `scratches` and
`pitted_surface` with `rolled_in_scale`.

### 3.6 Calibration

A model is **calibrated** if, among predictions where it says 80%, about 80% are correct.

* **NLL (negative log-likelihood):** `−mean(log p_true)`. Punishes confident wrong answers hardest.
* **Brier score:** `mean(||p − onehot||²)`. Squared error of the probability vector.
* **ECE (expected calibration error):** bin predictions by confidence, compare average confidence to
  average accuracy in each bin, weight by bin size.

```
ECE = Σ_b (n_b / n) · |accuracy(b) − confidence(b)|
```

**Temperature scaling:** divide the logits by a scalar `T` before softmax.

```
p = softmax(logits / T)
```

`T > 1` softens (less confident), `T < 1` sharpens. It **cannot change which class wins** — it only
changes confidence. Fitted on validation by minimising NLL.

Here `T_v = 0.50`, `T_t = 0.70` (both sharpen: the raw models were under-confident on validation).
Late fusion's ECE (0.076) ended up worse than vision's (0.038) — an honest negative result.

### 3.7 Why late fusion needs calibration

The weighted average `w·p_v + (1−w)·p_t` treats probabilities as comparable quantities. If one branch
is systematically over- or under-confident, it gets more or less influence than intended. Temperature
scaling puts both on a common scale before averaging. Without it, the blend is arbitrary.

### 3.8 The weighted fusion formula

```
p_fused = w · p_vision + (1 − w) · p_text
```

with `w = 0.49`. Because each `p` sums to 1 and `w + (1−w) = 1`, `p_fused` also sums to 1.

**Gated variant:**

```
conf_t = max(p_text)
w_text_eff = w_text · conf_t^γ
p_fused = (1 − w_text_eff) · p_vision + w_text_eff · p_text
```

If `γ = 0`, it reduces to plain weighted fusion. If `γ > 0`, an unsure text model gets less weight.
Here it helps blur but hurts the harsh stack, so it is not the default.

### 3.9 Statistical uncertainty

The test set has 180 images. One image = 0.56 percentage points. A single number like "100%" hides
that.

**Bootstrap:** resample the test rows with replacement 1,000 times, compute the metric each time, and
take the 2.5th and 97.5th percentiles. That gives a 95% confidence interval without assuming a
distribution.

**Paired bootstrap:** for a *difference* between two models, resample rows once and compute both
models on the same resample. This removes the variance shared by the two models and gives a tighter,
correct interval for the delta.

Result here: fusion − vision = **+2.22 pp, 95% CI [+0.56, +4.44]**. The interval excludes zero, but
barely; the honest conclusion is "small but consistent", not "huge".

### 3.10 Robustness testing

**Distribution shift** is when test inputs differ from training inputs. Here it is simulated with
seven deterministic corruptions:

* blur (vibration), Gaussian noise (sensor gain), low contrast (lighting), underexposure,
  JPEG q=22 (compression), downscale (cheap camera), and a stacked "harsh" condition.

The key design choice: **degrade the image, keep the note**. That isolates the question "can text
compensate for a degraded image?" If both were degraded, a drop could be blamed on either modality.

Determinism matters: the seed is `md5(version:sample_id:kind)`, so the same corrupted image is
regenerated every run. Otherwise model differences could be corruption differences.

### 3.11 Ablation

An ablation removes or changes one thing to attribute an effect:

* remove a modality (vision-only, text-only);
* reduce training data (10% / 25% / 100%);
* change the fusion architecture (early vs late);
* add a corruption.

Here the low-data ablation shows the note is worth roughly 10× the image labels under harsh
degradation. **Caveat:** one seed per cell, so small non-monotonicities are noise.

### 3.12 Grad-CAM

Grad-CAM answers "where did the CNN look?" for a chosen class:

1. Run a forward pass; keep the activations `A` of the last conv layer.
2. Backpropagate the score of the chosen class; keep the gradients `dA`.
3. Average gradients over space to get a weight per channel: `α_k = mean(dA_k)`.
4. Weighted sum of activations, ReLU, upsample to image size:
   `cam = ReLU(Σ_k α_k A_k)`.
5. Normalise to [0,1] and overlay.

Limitation: it is a *coarse* localisation and can be unstable. It is an explanation aid, not proof of
causality.

### 3.13 Why the disposition is not a label

NEU-DET labels the *defect family*. It does not label what the plant should do. The
`scrap` / `rework` / `hold_for_review` mapping is an explicit design choice in `src/config.py`,
shown in the demo to make the output actionable. It is never used as ground truth and never
evaluated for accuracy.

---

## 4. The pipeline end to end

```
1. Download NEU-DET                     scripts/download_neu_det.py
2. Parse XML boxes, canonical splits     src/neu_det.py
3. Generate one note per image          src/notes.py        template-v1.0
4. Validate + write CSV/stats/manifest  src/build_dataset.py
5. Vision baseline                      src/vision.py       ResNet-18
6. Text baseline                        src/text.py         TF-IDF + LR
7. Early fusion                         src/fusion.py       EarlyFusionNet
8. Late fusion (+ gate)                 src/fusion.py       weighted, temperature-scaled
9. Challenge set                        src/challenge.py    7 deterministic degradations
10. Evaluate + figures + tables         src/evaluate.py     bootstrap, ECE, audit
11. Low-data ablation                   scripts/run_ablation.py
12. Demo + feedback                     app/                Flask + SQLite
13. Tests                               tests/              25 checks
```

Reproduce:

```bash
./.venv/bin/python -m src.build_dataset
./.venv/bin/python -m scripts.train_all
./.venv/bin/python -m src.evaluate
./.venv/bin/python -m scripts.run_ablation
./.venv/bin/python -m pytest tests -q
./.venv/bin/python app/app.py        # http://127.0.0.1:5001
```

---

## 5. The five decisions you must be able to defend

### 5.1 Why synthetic notes?

Because no public steel-defect dataset ships inspector notes, and fabricating "real" notes would be
dishonest. A template generator gives **exact control of evidence strength** — explicit, vague,
ambiguous, misleading, absent — which is precisely the variable the fusion study needs. Every note is
traceable and reproducible. The cost is that the text branch learns the generator's vocabulary, which
is stated as the main limitation.

### 5.2 Why not just use BERT?

Because there are ~1,437 short notes, and TF-IDF + logistic regression is strong, fast, interpretable
and robust to typos via character n-grams. A transformer would add cost and overfitting risk without
a clear win at this scale. The interface is `predict_proba(texts)`, so swapping one in later is a
one-file change.

### 5.3 Why late fusion if early fusion scores higher?

Because robustness is the deployment requirement. Early fusion wins 5 of 7 conditions and is the best
clean model, but it collapses to **30.6% on sensor noise** — below either branch — because the
corrupted image embedding poisons the shared MLP. Late fusion's worst single condition is 77.2%, and
it reaches 90.6% on noise. A quality system must survive the failure it did not anticipate. If the
deployment conditions are known and mild, early fusion is a defensible choice; that is the
conditional recommendation.

### 5.4 Why these fusion weights (0.49 / 0.51)?

Because tuning on clean validation alone gives `w_vision = 1.0` — vision is perfect there, so the
"fusion" switches the note off. The protocol therefore uses a **no-harm constraint** (clean
validation macro-F1 within 1 pp of the clean optimum) and then maximises mean macro-F1 across clean
plus five degraded validation sets. That selects an even split. The full weight curve is published so
the trade-off can be inspected or changed.

### 5.5 Why should I believe the +40 pp result?

Because it is measured on 180 real test images under a deterministic, documented corruption, with
notes unchanged, and it is consistent with the mechanism (text stays at 92.2% while vision drops to
45.6%). But: the notes are synthetic and easier than real ones, so the *size* of the gain is
optimistic. The *direction* (text compensates for image degradation) is robust and is the defensible
claim.

---

## 6. Seven-day learning plan

Assume 2–3 hours/day.

### Day 1 — Data and problem

* Read `docs/01` and `docs/03`.
* Open `data/processed/paired_dataset.csv` in a spreadsheet or pandas. Look at 5 rows per evidence
  level.
* Run:
  ```python
  import pandas as pd
  df = pd.read_csv("data/processed/paired_dataset.csv")
  df.groupby(["split", "evidence_level"]).size().unstack(fill_value=0)
  df["n_words"].describe()
  ```
* **Check yourself:** why is there no `pass` class? Why are notes synthetic? What would leak if the
  note contained the image filename?

### Day 2 — CNN and vision baseline

* Read §3.1–3.2 of this guide.
* Open `src/vision.py`. Trace `train_vision` line by line: dataset → loader → model → loss →
  optimiser → epoch loop → checkpoint.
* Run `python -m src.evaluate` and open `confusion_matrices.png`.
* **Check yourself:** what does label smoothing do? Why early-stop on macro-F1 rather than loss? Why
  is the best checkpoint from epoch 1?

### Day 3 — Text and metrics

* Read §3.3 and §3.5.
* Open `src/text.py`. Find the `C` grid and the `FeatureUnion`.
* Run:
  ```python
  from src.text import load_text_model, predict_proba
  v, clf = load_text_model()
  print(predict_proba(v, clf, ["dark elongated inclusion centre of strip"]))
  ```
* Compute precision/recall by hand for one class from a confusion matrix.
* **Check yourself:** why character n-grams? What does `sublinear_tf` change? Macro vs weighted F1?

### Day 4 — Fusion and tuning

* Read §3.4, §3.7, §3.8 and §5.3–5.4.
* Open `src/fusion.py`. Read `fit_late_fusion` and `apply_late_fusion`.
* Open `models/late_fusion.json`. Plot `weight_curve` yourself.
* **Check yourself:** why does clean-only tuning collapse? What does the 1 pp tolerance do? Why
  temperature-scale before averaging?

### Day 5 — Robustness and ablation

* Read §3.10–3.11 and `docs/05` §3 and §6.
* Open `src/challenge.py`. Read one degradation function.
* Open `reports/tables/ablation_lowdata.csv`.
* **Check yourself:** why keep notes unchanged during degradation? Why did early fusion fail on
  noise? What does the 10%-data result actually show, and what does it not show?

### Day 6 — Demo and explanation

* Read §3.12 and `docs/05` §7.
* Run `python app/app.py`, open the demo, run one clean and one harsh inspection.
* Open `src/explain.py`. Trace Grad-CAM.
* Submit feedback, open `/dashboard`.
* **Check yourself:** what does the Grad-CAM heatmap prove and not prove? Why show both branch
  votes? Where is feedback stored and why does the client only send a prediction id?

### Day 7 — Viva rehearsal

* Read §8 aloud, cover the answers, and answer each question in 30–60 seconds.
* Do the 5-minute demo (§9) twice, once without notes.
* Write the 60-second story (§1) from memory.
* **Check yourself:** can you draw the early vs late fusion diagram and the tuning rule on a
  whiteboard?

---

## 7. Whiteboard diagrams to memorise

### 7.1 The system

```
                 ┌──────────────┐
 image ────────► │  ResNet-18   │──► p_vision ─┐
                 └──────────────┘              │  temperature
                                               ├─► weighted ─► class ─► disposition
                 ┌──────────────┐              │   average
 note  ────────► │ TF-IDF + LR  │──► p_text  ──┘
                 └──────────────┘
```

### 7.2 Early fusion

```
image ─► CNN ─► 512 ─┐
                     ├─ concat ─► MLP ─► class
note  ─► TFIDF ─► 256┘
```

### 7.3 Weight selection

```
macro-F1
  │        clean optimum
  │  ──────●────────────────────  clean curve
  │        │  tolerance ±1 pp
  │        │
  │  ──────┼────●───────────────  mean over clean+degraded
  │        │    ↑ chosen w = 0.49
  └────────┴────┴──────────────► w_vision
        0.0       1.0
```

### 7.4 Where the gain comes from

```
clean:     vision 97.8  text 92.2  → fusion 100   (+2.2)
harsh:     vision 45.6  text 92.2  → fusion 85.6  (+40.0)
```

---

## 8. Thirty viva questions and answers

**Q1. What is multi-modal learning?**
Using more than one type of input — here an image and text — and combining them so the system is
better than either alone. The project tests *when* that is true, not just whether.

**Q2. What problem does this project solve?**
Surface-defect classification for hot-rolled steel: given an image and an inspector note, predict one
of six defect families and a disposition, and determine whether fusing the two beats either alone.

**Q3. Why NEU-DET?**
It is real, public, has six visually similar classes (so the task is non-trivial) and a plausible
real-world text channel. MVTec and DAGM are images-only, so any text would be invented with no role.

**Q4. Why are the notes synthetic?**
No public steel dataset ships inspector notes. Synthetic notes let us control evidence strength
(explicit/vague/ambiguous/misleading/none) and guarantee alignment with the image label. The
limitation is that the text branch learns the generator's vocabulary.

**Q5. How were notes generated?**
Template-v1.0: header + observation phrase + location + action + footer, with evidence level
controlling the observation phrase. Seeded by `sample_id`, so deterministic. Typos and shorthand are
injected; character n-grams absorb them.

**Q6. What is the difference between early and late fusion?**
Early fusion combines features before the decision layer (concatenate CNN embedding with text
projection, train jointly). Late fusion combines the calibrated per-branch probabilities. Early can
learn interactions; late is modular and robust when one branch fails.

**Q7. Why both? Isn't one enough?**
They fail differently. Early fusion wins 5 of 7 degradations and is best on clean data, but collapses
on sensor noise. Late fusion is worse on average but far more robust. Comparing them is the research
question (RQ3), not decoration.

**Q8. Why did late fusion initially pick w_vision = 1.0?**
Because vision is perfect on clean validation (macro-F1 1.000), so any text weight can only add
noise. The tuning objective never saw the regime where the note matters. We fixed the protocol, not
the model.

**Q9. How did you fix the tuning?**
No-harm constraint: keep weights whose clean validation macro-F1 is within 1 pp of the clean
optimum, then maximise mean macro-F1 across clean + five degraded validation sets. That gives
`w_vision = 0.49`, `w_text = 0.51`. Test data is never used.

**Q10. Why temperature scaling?**
The weighted average treats probabilities as comparable. If one branch is systematically
over/under-confident, it gets the wrong influence. Temperature scaling (`softmax(logits/T)`) fits
one scalar per branch on validation by NLL and cannot change a branch's argmax.

**Q11. What are the clean results?**
Vision 97.8%, text 92.2%, early fusion 100%, late fusion 100%, gated 100%. Paired bootstrap delta
fusion − vision = +2.2 pp, 95% CI [+0.6, +4.4].

**Q12. 100% sounds too good. Is the problem solved?**
No. The test set is 180 images (30/class). One image = 0.56 pp. Vision makes 4 errors and the note
fixes all 4, which is a real but small effect. The degradation and low-data studies are the
informative part; 100% on a clean, saturated split is not a population claim.

**Q13. Why is text-only so strong at 92.2%?**
The generator's vocabulary is class-specific ("hairline crack network" → crazing, "foreign particle"
→ inclusion), and the notes are semantically clean even when the surface form is noisy. That is a
documented limitation, and it is why PBL-II needs real notes.

**Q14. What happens under image degradation?**
Vision drops to 61.1% (blur), 58.3% (noise), 45.6% (harsh). Text is unchanged at 92.2% because notes
are untouched. Late fusion reaches 77.2%, 90.6%, 85.6% respectively — up to +40 pp over vision.

**Q15. Why keep the notes unchanged during degradation?**
To isolate the question "can text compensate for a degraded image?" If both modalities were
degraded, a drop could be attributed to either, and the experiment would not identify the mechanism.

**Q16. Why did early fusion fail on sensor noise?**
The shared MLP learned to trust image features. Gaussian noise is off-manifold for those features,
and because the combination happens before the decision layer, the text path cannot veto the
corrupted image. Low contrast/JPEG/downscale are global changes it can partly normalise; noise is not.

**Q17. Which fusion would you deploy?**
Late fusion, as the safe default: its worst condition is 77.2% versus early fusion's 30.6%, and it is
modular, explainable and cheap to re-tune. If the camera conditions are known and mild, early fusion
is defensible because it is more accurate on average.

**Q18. What does the low-data ablation show?**
With 10% of training images (144), late fusion reaches 83.9% under harsh degradation; a vision-only
model with all 1,437 images reaches 45.6%. The note is worth roughly 10× the image labels in that
regime. It does **not** show a clean-accuracy gain — clean is saturated even at 10%.

**Q19. What is the main threat to validity?**
Synthetic notes. They make the text branch easier and more separable than real inspector language, so
the absolute text accuracy and the size of the fusion gain are optimistic. The direction of the
effect is still defensible; the magnitude is not.

**Q20. How do you know there is no leakage?**
Sources are checked across splits (0 overlap), notes are generated only from their own sample, all
tuning (temperatures, weights, gate, text C) uses validation only, and the challenge/ablation are
built from train/val or applied only at test time. Tests enforce the dataset invariants.

**Q21. What is ECE and what did you find?**
Expected calibration error: bin by confidence, compare confidence to accuracy. Vision ECE = 0.038,
late fusion = 0.076, early fusion = 0.047. Fusion is *less* calibrated than vision even at 100%
accuracy — averaging two distributions does not preserve calibration. Reported honestly.

**Q22. Why macro-F1 rather than accuracy?**
Equal weight per class, so a rare class cannot be ignored. The classes are balanced here (30 each in
test), so the two agree closely, but macro-F1 is the safer primary metric and is what the fusion
tuner optimises.

**Q23. What is the confusion structure?**
Vision confuses `inclusion` with `scratches`/`pitted_surface` and `pitted_surface` with
`rolled-in_scale` — visually similar textures. Text is weakest on `crazing` (0.862) and
`rolled-in_scale` (0.871). The weaknesses are complementary, which is the mechanism behind fusion.

**Q24. What is Grad-CAM and what are its limits?**
Gradient-weighted class activation mapping: weight the last conv activations by the gradients of the
chosen class, ReLU, upsample. It shows coarse regions that influenced the class. It is not causal
proof, can be unstable, and says nothing about the text branch.

**Q25. How does the demo handle feedback?**
Predictions are logged server-side in SQLite; the feedback form sends a `prediction_id`, the true
class (optional), a helpful vote and a comment. The dashboard reports coverage, helpfulness,
correction rate and per-class counts. The client never sends model output, so feedback cannot spoof a
correct record.

**Q26. What is the disposition policy and is it ground truth?**
A mapping from defect to `scrap`/`rework`/`hold_for_review`, defined in config to make the demo
actionable. It is **not** from NEU-DET and is never evaluated as a label. NEU-DET has no defect-free
images, so "accept" is never predicted.

**Q27. Why is there no pass/accept class?**
NEU-DET contains only defective strip. Inventing a pass class would require images the dataset does
not have, or synthetic images that would not represent real defect-free surfaces. Deferred to
PBL-II with a dataset that has both.

**Q28. What would you do with more time?**
Real or LLM-paraphrased notes validated by an inspector; a pass class and cost-sensitive thresholds;
multi-seed ablations; a transformer text encoder; a learned regularised fusion gate; real camera-log
degradations; segmentation; a small user study.

**Q29. What was the hardest bug?**
Two candidates: the late-fusion collapse (`w_vision = 1.0`), because it was a protocol bug that
looked like a model result; and the Grad-CAM hook crash under `torch.no_grad()`, because the error
was in a hook firing far from the call site. Both are in the logbook with the fix.

**Q30. Summarise the project in one sentence.**
Real steel images plus documented synthetic notes, four baselines plus a gated variant, a
robustness-aware late-fusion protocol, a seven-condition degradation study and a low-data ablation,
showing that fusion barely helps on clean data but gains up to 40 points when the camera degrades —
with a demo and feedback loop to make it inspectable.

---

## 9. Five-minute demo script

**Before you start:** `./.venv/bin/python app/app.py`, open `http://127.0.0.1:5001`, run one
inspection once to warm the model cache (~3 s).

### 0:00 — Frame it (30 s)

> This is a coil inspector. The camera sees the surface; the inspector writes a note. Usually they
> are used separately. This demo fuses them and shows both votes, so you can see when the note is
> carrying the decision.

### 0:30 — Clean sample (60 s)

* Click a **crazing** sample. Point at the note and the evidence badge (`explicit`).
* Press **Run inspection**.
* Point at the verdict: class, disposition, fused confidence.
* Open **Per-branch detail**: vision and text both say crazing, with confidences.
* Point at **Grad-CAM**: "the red region is where the CNN looked."
* Point at the **note features**: "hairline, network, dense — these are the words that moved the text
  branch."

### 1:30 — The disagreement case (60 s)

* Pick an **inclusion** or **pitted surface** sample (the four where vision was wrong).
* Run it.
* Say: "vision says X, the note says the true class, and the fusion follows the note. This is one of
  the four errors the note fixes on the clean test set."

### 2:30 — Degrade the camera (90 s)

* Set **Camera condition** to **Harsh combination**.
* Run again. Vision collapses; the note still says the right thing; fusion holds.
* Say: "On the test set this is 45.6% for vision, 92.2% for text, 85.6% for late fusion — a 40-point
  gain. That's the main result."

### 4:00 — Feedback loop (45 s)

* Fill the feedback form: true class, "useful", a short comment. Submit.
* Open **Feedback dashboard**. Show inspections, coverage, helpfulness, recent reviews.
* Say: "Predictions are logged server-side and feedback references a prediction id, so the review is
  auditable. The dashboard is the evidence trail for the report."

### 4:45 — Close (15 s)

> Clean data is saturated, so the honest claim is robustness and label efficiency, not clean
> accuracy. The limitation is synthetic notes; replacing them is the first PBL-II task.

### If asked to go deeper

* `models/late_fusion.json` → the full weight curve and selection rule.
* `reports/metrics.md` → all tables.
* `docs/06_research_logbook.md` → failures and fixes.
* `tests/` → the invariants that keep it honest.

---

## 10. Exercises (with answers)

**E1.** A model has predictions `[A, A, B, C]` and truth `[A, B, B, C]`. Compute accuracy and
macro-F1 over the three classes.

> Accuracy = 3/4 = 0.75.
> Class A: TP=1, FP=0, FN=0 → F1=1.
> Class B: TP=1, FP=1 (predicted for the second sample), FN=1 (the truth B predicted A) → P=0.5,
> R=0.5, F1=0.5.
> Class C: TP=1 → F1=1.
> Macro-F1 = (1 + 0.5 + 1)/3 = 0.833.

**E2.** Why does temperature scaling not change accuracy?

> It divides every logit by the same positive scalar `T`. Monotonic transform, so the ordering of
> logits within a sample is unchanged; `argmax` is unchanged. It only changes the softmax
> probabilities.

**E3.** Vision has 95% accuracy and text 70%. Late fusion gets 96%. Is that surprising? What would
you check?

> Not necessarily: the errors may be complementary. Check the disagreement matrix (how often vision is
> wrong and text right), per-class F1, and whether the gain survives a bootstrap CI. If fusion were
> below 95%, calibration or a bad weight would be the first suspicion.

**E4.** In the low-data table, vision at 25% (0.306 harsh) is worse than at 10% (0.444). Does that
mean less data is better?

> No. It is single-seed variance with 10 epochs. The robust comparison is 10% vs 100% (0.444 vs
> 0.456 for vision; 0.839 vs 0.856 for late fusion). Multi-seed runs would be needed to claim a
> trend.

**E5.** Why is the clean fusion gain (+2.2 pp) less convincing than the harsh gain (+40 pp)?

> Only 4 test samples separate them on clean data, and the CI is [+0.6, +4.4] pp. The harsh gain is
> 72 samples, is consistent across conditions and has a clear mechanism (text unchanged while vision
> collapses). Effect size and mechanism both matter.

**E6.** If you replaced TF-IDF with BERT and accuracy went up, would that prove the fusion design is
better?

> No. You would have changed the text branch, not the fusion architecture. You would need to hold the
> branch fixed and compare early vs late fusion, and report the cost (latency, data, interpretability)
> alongside accuracy.

**E7.** Your demo says 99% confidence on a wrong prediction. What do you show the inspector?

> The per-branch votes and their agreement, the calibrated confidence (not raw), and a correction
> form. The demo already shows a "branches disagree" flag. High confidence is not evidence of
> correctness, which is why ECE is reported.

**E8.** Design a test for "does the note help when the image is fine but labels are scarce?"

> Train the image branch on a small subset and the text branch on all notes (or a small subset), and
> compare against both trained on the same subset. The current ablation trains both on the same
> subset, so it measures joint scarcity, not text abundance. That is a good PBL-II extension.

---

## 11. Glossary

| Term | Definition |
|---|---|
| **AdamW** | Adam optimiser with decoupled weight decay. |
| **Ablation** | Removing/changing one component to measure its effect. |
| **Bootstrap CI** | Confidence interval from resampling the test set with replacement. |
| **Calibration** | Agreement between predicted confidence and empirical accuracy. |
| **Checkpoint** | Saved model weights + metadata. |
| **Class activation map** | Spatial map of which regions influenced a CNN class score. |
| **Cross-entropy** | `−log p(true class)`; the classification loss. |
| **Decision-level fusion** | Combining model outputs (late fusion). |
| **Disposition** | Action recommended for a defect: scrap / rework / hold. |
| **Distribution shift** | Test inputs differ from training inputs. |
| **Early stopping** | Stop training when validation stops improving. |
| **ECE** | Expected calibration error. |
| **Evidence level** | How explicit a note is: explicit/vague/ambiguous/misleading/none. |
| **Feature-level fusion** | Combining representations before the classifier (early fusion). |
| **F1** | Harmonic mean of precision and recall. |
| **Grad-CAM** | Gradient-weighted class activation mapping. |
| **Label smoothing** | Soft targets that discourage overconfidence. |
| **Late fusion** | Combining calibrated per-branch probabilities. |
| **Leakage** | Test/target information contaminating training or tuning. |
| **Logit** | Pre-softmax class score. |
| **Macro-F1** | Mean F1 over classes, equal class weight. |
| **Modality** | A type of input (image, text, audio, …). |
| **NLL** | Negative log-likelihood; a proper scoring rule. |
| **N-gram** | Contiguous sequence of n words or characters. |
| **No-harm constraint** | Only accept a tuning point within a tolerance of the clean optimum. |
| **Precision** | TP / (TP + FP). |
| **Recall** | TP / (TP + FN). |
| **ResNet** | CNN with skip connections. |
| **Robustness** | Performance under input shift. |
| **Softmax** | Turns logits into a probability distribution. |
| **Sublinear TF** | `1 + log(tf)`, dampens repeated terms. |
| **Temperature scaling** | Divide logits by `T` to recalibrate confidence. |
| **TF-IDF** | Term frequency × inverse document frequency. |
| **Transfer learning** | Fine-tuning a model pretrained on another dataset. |
| **Weighted-F1** | Mean F1 weighted by class support. |

---

## 12. Common mistakes to avoid in the viva

1. **Saying "100% accuracy, so it's solved."** Say: 100% on 180 images, four errors fixed, small CI,
   saturated clean data. The evidence is the degradation and ablation studies.
2. **Claiming fusion always helps.** It barely helps on clean data; it helps when one modality is
   degraded or labels are scarce. That nuance *is* the contribution.
3. **Saying early fusion is worse.** It is better on average, but fragile on sensor noise. State the
   conditional recommendation.
4. **Calling the disposition ground truth.** It is an illustrative policy, not a dataset label.
5. **Saying the notes are real.** They are synthetic and documented; say so before you are asked.
6. **Forgetting the tuning protocol.** The interesting methodological story is the clean-only
   collapse and the no-harm fix.
7. **Over-claiming calibration.** Fusion is less calibrated than vision; say it.
8. **Hand-waving the ablation.** One seed, joint scarcity, clean accuracy saturated. State the
   caveats before the examiner does.
9. **Confusing accuracy and macro-F1.** With balanced classes they agree, but macro-F1 is the
   primary metric and the reason should be explicit.
10. **Not knowing where the numbers come from.** Every number is regenerated by
    `python -m src.evaluate`; say that.

---

## 13. One-page cheat sheet

```
DATA      1,797 NEU-DET images, 6 classes, canonical 1437/180/180
          notes: template-v1.0, 18.06 words mean, 13.3% typos
          evidence: explicit 61.3 / vague 18.9 / ambiguous 9.3 / misleading 6.0 / none 4.5 %
          dispositions: 899 scrap / 599 rework / 299 hold

VISION    ResNet-18, 160x160, ImageNet init, AdamW 3e-4, label smoothing 0.05
TEXT      TF-IDF word(1,2)+char(3,5), 3k+3k, LR C=1.0
EARLY     512-d CNN + 256-d text -> MLP(768->256->6), two LRs
LATE      temperature scaling (T_v=0.50, T_t=0.70) + weighted avg (w=0.49)
GATED     w_text_eff = w_text * conf_text^gamma

CLEAN     vision .978 | text .922 | early 1.000 | late 1.000 | gated 1.000
          delta fusion-vision +2.2 pp, 95% CI [+0.6, +4.4]
HARSH     vision .456 | text .922 | early .744 | late .856 | gated .833
NOISE     vision .583 | text .922 | early .306 | late .906
10% DATA  vision harsh .444 | late harsh .839
100% DATA vision harsh .456 | late harsh .856

TUNING    clean-only -> w_vision=1.0 (collapse)
          no-harm 1 pp + mean over clean+5 degraded -> w_vision=0.49
METRICS   accuracy, macro-F1, NLL, Brier, ECE, bootstrap CI, per-class F1, confusion
DEMO      Flask 5001, Grad-CAM, branch votes, TF-IDF contributions, SQLite feedback
TESTS     25 passed
LIMITS    synthetic notes, 180-image test, one seed ablation, no pass class,
          fusion ECE worse than vision, single material
```
