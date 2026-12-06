# 10 · Viva Question Bank — 230 Questions With Answers

Companion to [`09_defence_pack.md`](09_defence_pack.md). The facts are there; this is the drilling.

**How to use it**

1. Read the question, answer aloud, *then* read the answer. Do not read answers passively.
2. Mark every question you hesitate on; re-drill only those.
3. The numbers are the same as `reports/metrics.json`. If a number here ever disagrees with a
   regenerated report, the report wins — say so.
4. Section L is the one that decides the grade. Those are the questions designed to knock you off
   balance. Each answer concedes what is true, then reframes to what you can defend.

**If you memorise only ten answers:** Q1, Q7, Q17, Q40, Q75, Q95, Q96, Q97, Q128, Q170.

---

## A. Framing and basics

**Q1. What is the project about?**
Surface-defect classification for hot-rolled steel using two modalities: a camera image and a short
inspector note. I pair 1,797 real NEU-DET images with documented synthetic notes, build image-only,
note-only, early-fusion and late-fusion systems, and ask *when* fusion beats either branch. The
headline is that fusion barely helps on clean data but recovers up to 40 points when the camera
degrades.

**Q2. What is multimodal learning?**
Using more than one type of input — here image and text — and combining them so the system is better
than either alone. The interesting part is not just concatenating; it is understanding *when* each
modality is trustworthy.

**Q3. What is your research question?**
Five, actually: (RQ1) can fusion match or beat vision on clean data without harming it; (RQ2) does it
help when the image degrades but the note does not; (RQ3) which fusion architecture is more robust;
(RQ4) does the note compensate for scarce image labels; (RQ5) is the system calibrated and explainable
enough for human-in-the-loop use.

**Q4. Why does this problem matter?**
On a real line the camera and the inspector's note already exist; they are just used separately. If the
note can carry the decision when the camera degrades, the plant gets robustness without buying a new
camera. That is a cheaper, more realistic intervention than another sensor.

**Q5. What are the five systems?**
V = ResNet-18 vision only. T = TF-IDF + logistic regression text only. E = early fusion (concatenate
features, train jointly). L = late fusion (temperature-scaled weighted average). G = confidence-gated
late fusion. All evaluated on the same test split.

**Q6. What were your hypotheses?**
H1: fusion ≥ vision on clean. H2: fusion ≫ vision under image degradation. H3: late fusion is more
robust than early fusion. H4: the note substitutes for image labels when data is scarce. H5: the
system is calibrated and explainable enough for a demo. Results: H1 supported but small; H2 strongly
supported; H3 **partially** supported (early is better on average, late has a much better worst case);
H4 supported; H5 explainable yes, calibrated only partly.

**Q7. What is the single most important result?**
Harsh degradation, same test images, notes unchanged: vision 45.6%, late fusion 85.6% — **+40 pp**.
Text is 92.2% and constant, which is the mechanism: the branch that still has clean evidence carries
the decision.

**Q8. What is your main contribution?**
Two things. First, a documented paired dataset protocol with *controlled evidence strength* — explicit,
vague, ambiguous, misleading, absent — so the modality interaction is measurable rather than anecdotal.
Second, a robustness-aware late-fusion tuning protocol: clean-only tuning collapses to vision-only,
so I constrain the search to weights that do not hurt clean validation by more than 1 pp, then
maximise mean macro-F1 across clean and degraded validation.

**Q9. What is novel compared with existing NEU-DET work?**
NEU-DET papers are almost all detection/segmentation on images only. There is no text modality. The
novelty is not a new CNN; it is the paired image+note protocol, the evidence-level stress test, the
early-vs-late robustness comparison, and the tuning protocol. I do not claim state-of-the-art
detection.

**Q10. What is out of scope?**
Detection/segmentation, defect-free classification, real inspector notes, real camera logs,
cost-sensitive accept/reject thresholds, multi-seed ablations and production hardening. All are in the
PBL-II roadmap.

**Q11. What would success look like?**
A defensible answer to "when is the note worth using?", reproducible numbers, a working demo with a
feedback loop, and a documented list of what the study cannot support. Not a leaderboard score.

**Q12. Why classification rather than detection, given NEU-DET ships bounding boxes?**
The research question is about fusing two modalities at the decision level, not localisation.
Detection would multiply annotation and compute cost without answering RQ1–RQ5. Boxes are retained
in `bbox_json` for PBL-II and used only to phrase the note's location.

---

## B. Data and provenance

**Q13. Where did the images come from?**
NEU-DET — the Northeastern University hot-rolled steel strip surface defect database, published by
Song & Yan (2013). I used the `KeenForgeAI/NEU-DET-corrected` mirror on Hugging Face (DOI
`10.57967/hf/10536`), which supplies 1,797 images, Pascal VOC XML boxes and the canonical split.

**Q14. How big is the dataset?**
1,797 images, six classes, canonical split 1,437 train / 180 validation / 180 test. Roughly 300 per
class in total (299–300), 30 per class in test.

**Q15. Why NEU-DET rather than MVTec or DAGM?**
MVTec and DAGM are images only, so any text would be invented with no genuine role. NEU-DET gives real
visual difficulty — six visually similar defect textures — and a plausible real text channel: the
shift note. It is also small enough to train and evaluate honestly in a PBL.

**Q16. Why not re-split the data?**
The published split keeps my numbers comparable with other work on the same mirror, and 1,797 images
re-split would make the test set even smaller and less stable. I state the 180-image test limitation
rather than hide it behind a re-split.

**Q17. Are the notes real?**
No. They are synthetic, generated by `template-v1.0` in `src/notes.py`, and this is stated in the
README, datasheet, results, logbook and demo. No public steel-defect dataset ships inspector notes;
pretending otherwise would be dishonest.

**Q18. Why synthetic notes rather than collecting real ones?**
Access. Real notes need a partner plant, consent, anonymisation and transcription. Synthetic notes let
me control the variable the study is about — evidence strength — and guarantee alignment with the
image label. The cost is that the text branch learns the generator's vocabulary, which makes 92.2%
optimistic. Replacing them is the first PBL-II task.

**Q19. Why a template generator instead of an LLM?**
Three reasons: exact control of evidence level, determinism (same seed → same note), and no
hallucinated labels. An LLM adds sampling variance and would need human validation of realism and
label consistency before it could be used as a measurement instrument. I mention LLM paraphrasing as
an optional PBL-II layer with human validation.

**Q20. How is a note generated?**
`header (optional) + observation phrase + location + action + footer (optional)`. The observation
phrase is drawn from a class- and evidence-specific pool; location comes from the bounding box;
action is keyed to the **disposition policy**, not the class name, so the note never recommends the
wrong action. Surface noise — abbreviations, truncation, missing spaces, typos — is injected on top.
The random generator is seeded from `sample_id`, so the note is a pure function of the row.

**Q21. What are the five evidence levels?**
`explicit` (names the defect family), `vague` (hints at a surface problem), `ambiguous` (phrase
overlaps two families), `misleading` (names a *different* family), `none` (routine log line, no defect
information).

**Q22. Why that mix — 61% explicit, 19% vague, 9% ambiguous, 6% misleading, 5% none?**
It targets a realistically imperfect inspector while keeping the signal usable. The logbook records
the calibration: an earlier version was almost all explicit (text accuracy 98%, nothing to learn); a
noisier version dropped text to 48%. The mix is a design choice and is reported per level so a reader
can reweight it.

**Q23. How do you generate a misleading note?**
The observation phrase is drawn from one of the other five classes, never `pass`. For example a true
`crazing` image gets "cannot rule out fine parallel scratches". That is a realistic human mix-up
between visually similar families. It is a stress test, not a model of how often humans err.

**Q24. How do you generate a `none` note?**
A separate branch with header and footer only — "Shift log only; 21:39, Line 1, Inspector P. Das,
Coil C-4542." No observation phrase and no location. That tests what happens when the text branch has
no evidence.

**Q25. How are typos injected?**
Per note, with a fixed probability, applied to words: character swaps, dropped letters, abbreviations
(`viual`, `centtre`, `striip`), occasional truncation and missing spaces. 13.3% of notes contain at
least one typo. Character n-grams are what make the text model survive them.

**Q26. How do you guarantee the notes are reproducible?**
The generator is a pure function of `(sample_id, class, bbox, seed)`. Rebuilding the dataset produces
byte-identical notes; a test asserts determinism. The CSV MD5 is recorded in the datasheet so a
reviewer can detect drift.

**Q27. What validation did you run on the dataset?**
1,797 rows; 0 missing values; 0 unreadable or wrong-size images; 0 sources appearing in more than one
split; 0 exact duplicate images by MD5; 0 empty notes; 0 duplicate notes; 30 per class in test; note
length 4–33 words. These are recorded in `dataset_stats.json` and enforced by `tests/test_dataset.py`.

**Q28. How do you check for leakage?**
By `source_id`: no source image appears in more than one split. Notes are generated only from their
own row. All tuning — temperatures, weights, gate, text `C` — uses validation only. The challenge set
is built from test images only after tuning. The ablation subsets come only from train. Tests enforce
the dataset invariants.

**Q29. What about duplicates?**
Initially 35 notes were exact duplicates, which would let the text model memorise a string→class
mapping. I expanded the template combination space and added a deterministic disambiguation suffix
derived from the sample hash. Final: 0 duplicate notes, 0 duplicate images by MD5. It is tested.

**Q30. What was the contradictory-note bug?**
Version 0 drew the observation, location and action independently, so a note could say "no defect" and
recommend "scrap", or use a `patches` action on a `scratches` note. I keyed the action to the
**disposition** bucket instead of the class, used a separate template branch for `none`, and added a
validation pass that rejects contradictory or empty notes.

**Q31. Why did you remove "possible pass" from misleading notes?**
Because NEU-DET has no defect-free images. A note saying "possible pass" is not a misleading note; it
is a category error the image cannot resolve. Restricting misleading notes to the six real classes
makes them a genuine human error.

**Q32. Do the notes leak the label?**
They are *conditioned* on it — the generator uses the true class to choose an observation phrase.
That is exactly what an explicit note does: an inspector writes "hairline crack network" because they
saw crazing. The failure modes are built in: vague, ambiguous, misleading and none. The honest caveat
is that the alignment is cleaner than reality, so the magnitude of the text result is optimistic; the
direction of the degradation effect does not depend on it.

**Q33. Are the bounding boxes used as model input?**
No. They are parsed, unioned, stored in `bbox_json`, and used only to phrase the note's location
(centre / operator side / drive side). Using them as input would turn the task into detection; that is
PBL-II.

**Q34. Is the dataset licensed and can you redistribute it?**
The mirror ships a LICENSE file at `data/raw/neu_det/LICENSE`; the original terms are in the NEU-DET
paper/mirror. I do **not** redistribute raw or challenge images — they are git-ignored and regenerate
from the download script. My code and synthetic notes are original.

**Q35. What personal data is in the dataset?**
None. Inspector names, coil ids and timestamps in notes are synthetic. No human subjects, no
annotation of people, no account identifiers in the feedback database.

**Q36. What is `review/review_sheet.csv`?**
A 60-row stratified sample of notes with `review_status` and `reviewer_comment` columns — the
instrument for a human review. It is **not** filled in yet, and the datasheet says so. It exists so the
review can be done without re-sampling, and so the project does not pretend a review happened.

---

## C. Note design and evidence levels

**Q37. Why five evidence levels rather than binary relevant/irrelevant?**
Binary would collapse all failure modes into "bad note". Five levels let me measure *how* the text
fails: the model is perfect on explicit/vague/ambiguous in this generator, 0% on misleading and 22% on
none. That is the result that shows why the image is needed.

**Q38. Why is text perfect on vague and ambiguous notes if they are supposed to be hard?**
Because the generator's "vague" phrases are still class-specific enough for a 6,000-feature TF-IDF
model to separate. It is an honest weakness of the synthetic design: the levels are graded by
*intent*, not by measured model difficulty. The only levels that actually break the text model are
misleading and none — and I report that rather than claiming a clean gradient.

**Q39. How long are the notes?**
Mean 18.06 words, median 18, min 4 (essentially a log line), max 33. That range is deliberate: real
shift notes vary from a fragment to a sentence.

**Q40. What is the biggest data limitation?**
The notes are synthetic. The text branch learns a vocabulary that a real plant would not use, and the
alignment with the label is cleaner than reality. Everything about text accuracy and the *size* of the
fusion gain is therefore optimistic. The *direction* — text compensates when images degrade — is
robust because the degradation experiment changes only the image.

**Q41. Would real notes be longer or shorter?**
Probably longer and messier: plant-specific shorthand, references to the previous coil, irrelevant
remarks, and inconsistent structure. That is why PBL-II needs a style-shift test, not just a bigger
template.

**Q42. Could you detect the evidence level instead of being given it?**
Yes, and it is in PBL-II: a classifier or the text model's entropy could estimate note reliability and
feed the gate. Currently the level is metadata used only for analysis, never passed to the model.

**Q43. Does the demo show the evidence level?**
For dataset samples, yes, as a badge, because it is practice mode and helps the viewer understand the
case. It is not passed into the model. For uploads there is no evidence level.

**Q44. What does the disposition policy have to do with notes?**
It makes the demo actionable and it keys the note's recommended action, so a note never says "scrap"
for a class whose policy is "rework". The policy itself is illustrative, defined in `src/config.py`,
and never evaluated as a label.

**Q45. Why `scrap` for pitted surface but `rework` for patches?**
An invented but plausible shop-floor policy: pitting and crazing are not economically reworkable,
patches and rolled-in scale can be dressed, scratches are held for review because severity varies.
The point is that the mapping is explicit and isolated, not that it is correct for any real plant.

**Q46. If the policy is invented, why include it at all?**
Because a defect label alone is not an action, and the demo is meant to show human-in-the-loop use. It
is clearly labelled illustrative and never used as ground truth or evaluated for accuracy.

**Q47. Could the note generator be gamed by the model?**
The model can learn template phrases, which is the point and the limitation. The misleading level is
the safeguard against "note always wins" conclusions, and the image-only branch is the control.

**Q48. What would you do with 300 real notes?**
Build a style-shift test: same test images, real notes instead of templates. Report text-only and
fusion accuracy on that set, and compare with the template set. If the fusion gain vanishes, that is
an important negative result and I would report it.

---

## D. Vision branch

**Q49. Describe the vision model.**
ResNet-18 pretrained on ImageNet, final FC replaced with `Linear(512, 6)`, input 160×160, cross-entropy
with label smoothing 0.05, AdamW at 3e-4 with weight decay 1e-4, cosine schedule over at most 18
epochs, early stopping with patience 6 on validation macro-F1, batch 32, seed 2026.

**Q50. Why ResNet-18?**
1,437 training images. A pretrained 11M-parameter CNN is the right capacity: enough to learn defect
textures, small enough to train in minutes and to run in a demo. A larger model would not add
information the data does not contain.

**Q51. Why pretrained weights?**
Transfer learning. ImageNet already provides edge and texture detectors; fine-tuning on 1,437 images
is far more sample-efficient than training from scratch. It is also why the model saturates at epoch 1.

**Q52. Why 160×160 rather than the native 200×200 or 224?**
I timed 224 and it was about 2.4× slower on MPS for no measurable accuracy gain. 160 keeps the defect
texture and the runtime. The source is 200×200, so 160 is a mild downscale.

**Q53. What augmentations and why?**
`RandomResizedCrop(160, scale 0.72–1.0, ratio 0.85–1.18)`, horizontal and vertical flips, rotation
±12°, colour jitter 0.25, ImageNet normalisation. They teach scale, position and lighting invariance
without inventing defect geometry.

**Q54. Why is vertical flip safe?**
Surface defects are not gravity-oriented; a scratch flipped vertically is still a scratch. Rotation is
kept small for the same reason — large rotations would create implausible defect orientations.

**Q55. The images are grayscale — why 3 channels and colour jitter?**
They are stored as 3-channel JPEGs, so the pipeline uses RGB. Because the content is effectively
grayscale, colour jitter acts mostly as brightness/contrast jitter, which is still useful. It is not
harmful, just less meaningful than on natural images.

**Q56. What is label smoothing and why 0.05?**
Instead of a one-hot target, the true class gets 0.95 and the remaining 0.05 is spread over the other
classes. It discourages extreme confidence, which improves calibration and is appropriate for a small,
saturated dataset. It does not change the argmax at training time; it changes the confidence the model
learns.

**Q57. Why AdamW?**
Adaptive per-parameter steps plus decoupled weight decay; robust for fine-tuning with a small learning
rate. Standard, not exotic.

**Q58. Why a cosine schedule?**
Smooth decay to near zero over the epoch budget, which stabilises fine-tuning. Early stopping means
the schedule rarely completes; the best checkpoint is what matters.

**Q59. Why early-stop on macro-F1 rather than loss?**
Macro-F1 is the reported primary metric and weights every class equally. Loss can keep improving while
the decision boundary does not, especially with label smoothing.

**Q60. Why was the best checkpoint epoch 1?**
Because validation macro-F1 was already 1.000 at epoch 1. Training continued to epoch 7 with no
improvement, so early stopping restored epoch 1. The model is trained — one epoch is 45 batches over
1,437 images — and the 97.8% test result confirms it generalises. What it shows is that the task is
easy for a pretrained CNN, not that training failed.

**Q61. What are the vision results?**
Clean test: 97.8% accuracy, 97.77% macro-F1, 95% CI [95.6, 99.4]. NLL 0.091, Brier 0.030, ECE 0.038.
Four errors out of 180.

**Q62. Where does vision fail?**
It confuses visually similar textures: `inclusion` with `scratches` and `pitted_surface`, and
`pitted_surface` with `rolled_in_scale`. Per-class F1: inclusion 0.966, pitted 0.949, rolled-in scale
0.968, scratches 0.984; the other classes 1.000. Under degradation it fails much more broadly.

**Q63. How many parameters?**
11,179,590 trainable parameters (ResNet-18 plus the 6-way head).

**Q64. Why not a Vision Transformer?**
Data size and cost. A ViT from scratch on 1,437 images would underperform; a pretrained ViT is larger,
slower and offers no clear gain on 200×200 texture images. It is a reasonable PBL-II comparison, not a
PBL-I necessity.

**Q65. What is a skip connection?**
`y = F(x) + x`. The identity path lets gradients flow through deep stacks and lets layers learn
residual corrections. It is what made 18+ layer CNNs reliably trainable.

**Q66. Is the vision model overfitting?**
No evidence on test: 97.8% with 4 errors, and validation was 100%. But the validation set is small and
saturated, so it cannot detect subtle overfitting. The honest statement is "no observed overfitting;
the validation set is too easy to be informative".

---

## E. Text branch

**Q67. Describe the text model.**
A `FeatureUnion` of word TF-IDF (1–2 grams, 3,000 features) and character `char_wb` TF-IDF (3–5 grams,
3,000 features), both with sublinear term frequency, feeding a multinomial logistic regression trained
with lbfgs. `C` is chosen on validation from {0.1, 0.3, 1.0, 3.0, 10.0} → 1.0.

**Q68. What is TF-IDF?**
Term frequency × inverse document frequency. TF counts how often a term appears in the note; IDF is
`log(N/df)`, so terms that appear in every note get little weight and rare, discriminative terms get
more. It is a bag-of-words representation: word order is mostly ignored except through n-grams.

**Q69. Why character n-grams as well as word n-grams?**
13.3% of notes contain typos, abbreviations and truncation. Character 3–5-grams let `viual` still
overlap `visual` and `centtre` overlap `centre`, without a spell checker. Word n-grams capture phrases
like "hairline crack".

**Q70. What does `sublinear_tf` do?**
Uses `1 + log(tf)` instead of raw counts, so a term repeated ten times does not dominate a term that
appears once. Important for short notes where repetition is accidental.

**Q71. Why logistic regression?**
Strong on small, sparse text; fast; gives probabilities for late fusion; and its coefficients are
directly interpretable, which powers the demo's "which words mattered" panel. At 1,437 notes a
transformer would add cost and overfitting risk without a clear win.

**Q72. What is `C`?**
The inverse regularisation strength. Small `C` means stronger regularisation; large `C` fits the
training data more closely. Chosen on validation by macro-F1 with NLL as tie-break.

**Q73. Why `C = 1.0`?**
Validation macro-F1 was 0.906 at `C=1.0`, versus 0.882 at 0.1, 0.894 at 0.3, 0.905 at 3.0 and 0.899 at
10.0. NLL was best at 1.0 (0.391). The selection is stored in `models/text_meta.json` with the full
trial table.

**Q74. Why not BERT or DistilBERT?**
Three reasons: data (1,437 short notes), cost (CPU-friendly demo), and interpretability. TF-IDF + LR is
a strong baseline and the interface is `predict_proba(texts)`, so a transformer is a one-file swap in
PBL-II. A transformer would probably help on real paraphrased notes; it is not needed to answer the
fusion question.

**Q75. What are the text results?**
Clean test: 92.2% accuracy / 92.18% macro-F1, 95% CI [87.8, 96.1]. NLL 0.354, Brier 0.132, ECE 0.129.
Worst classes: crazing 0.862, rolled-in scale 0.871.

**Q76. Where does the text model fail?**
On misleading notes it scores **0.000** — it confidently follows the wrong class — and on `none` notes
0.222, because it guesses from headers and coil ids. That is exactly the failure the image can veto.

**Q77. Why is text constant at 92.2% across every image degradation?**
Because its input never changes. The notes are identical in every condition; the model is
deterministic. This is a control, not a robustness claim: it isolates the effect of image quality.

**Q78. Is 92.2% suspiciously high for 18-word notes?**
Yes, in the sense that it reflects a synthetic generator with class-specific vocabulary and clean
label alignment. It is not evidence that a real note classifier would reach 92%. I state this as the
main validity threat.

**Q79. How many features?**
6,000 total: 3,000 word n-grams and 3,000 character n-grams, concatenated.

**Q80. How would you swap in a transformer?**
Implement a class with the same `predict_proba(texts) -> (n, 6)` interface, change one import in the
bundle, and keep the fusion code untouched. That interface boundary is deliberate.

**Q81. What are the demo's text contributions?**
For the predicted class, the top TF-IDF features by coefficient × value, with `word__`/`char__`
prefixes stripped and duplicates removed by surface form. The panel shows the words that pushed the
text branch towards the chosen class — an explanation of the branch, not a causal claim.

**Q82. Could a keyword rule beat this model?**
On explicit notes, possibly. But not on vague/ambiguous phrasing, typos or the calibration needed for
fusion. A rule baseline is a fair PBL-II addition; I did not run one, and I would report it honestly if
it won.

---

## F. Fusion architectures

**Q83. What is the difference between early and late fusion?**
Early fusion combines *representations* before the decision layer — here a 512-d CNN embedding and a
256-d text projection are concatenated and an MLP classifies. Late fusion combines *decisions* —
calibrated per-branch probability vectors are averaged. Early can learn cross-modal interactions; late
is modular and survives one branch failing.

**Q84. Draw early fusion.**
```
image → ResNet-18 (fc removed) → 512 ─┐
                                       ├─ concat 768 → Linear(768,256) → ReLU → Dropout → Linear(256,6)
note  → TF-IDF 6000 → Linear(6000,256) → BN → ReLU → Dropout(0.35) ─┘
```

**Q85. Draw late fusion.**
```
image → CNN → p_v → softmax(log p_v / T_v) ─┐
                                            ├─ 0.49·p_v' + 0.51·p_t' → argmax
note  → LR  → p_t → softmax(log p_t / T_t) ─┘
```

**Q86. Why two learning rates in early fusion?**
The ResNet backbone is pretrained and needs gentle movement (1e-4); the text projection and MLP are
randomly initialised and need a faster rate (1e-3). Training both at the same rate either damages the
pretrained features or trains the new layers too slowly.

**Q87. What is temperature scaling?**
`p = softmax(logits / T)`, fitted per branch on validation by minimising NLL. `T > 1` softens, `T < 1`
sharpens. It is a single scalar per branch.

**Q88. Why are your temperatures below 1?**
Both branches were *under*-confident on validation (label smoothing and a saturated validation set do
that), so sharpening improved NLL: `T_v = 0.50`, `T_t = 0.70`.

**Q89. Does temperature scaling change accuracy?**
No. Dividing every logit by the same positive scalar is monotonic, so the argmax within a sample is
unchanged. It only changes the probabilities — which is exactly why it matters for a weighted average.

**Q90. Why calibrate before averaging?**
A weighted average treats probabilities as comparable. If one branch is systematically overconfident,
it gets more influence than its weight says. Temperature scaling puts both on a common scale.

**Q91. What do the weights 0.49 and 0.51 mean?**
The fused probability vector is 49% vision, 51% text. They are not feature proportions or sample
proportions. They sum to 1, so the fused vector is a valid distribution.

**Q92. Describe the gated variant.**
`w_text_eff = w_text · conf_t^γ`, then `p = (1 − w_text_eff)·p_v' + w_text_eff·p_t'`. When the text
branch is unsure, its effective weight shrinks. Fitted `w_vision = 0.52`, `γ = 0.5`.

**Q93. Does the gate help?**
It helps on blur (+1.1 pp) and low contrast (+1.1 pp), and hurts on harsh (−2.2 pp) and noise (−1.1
pp). It does not dominate, so plain weighted fusion is the recommended default. I keep it as an
analysed variant rather than hiding it.

**Q94. Which fusion is better?**
It depends on the criterion. Early fusion is better on average and on 5 of 7 degradations, and is the
best clean model (NLL 0.049, ECE 0.047). Late fusion has a far better worst case: 90.6% on noise where
early collapses to 30.6%. For an unanticipated failure mode, late is the safer default; if conditions
are known and mild, early is defensible.

**Q95. Why does early fusion collapse on sensor noise?**
The shared MLP learns to trust image features. Additive Gaussian noise pushes those features
off-manifold, and because fusion happens before the decision layer, the text path cannot veto the
corrupted image. The text branch is still at 92.2% in that condition, but early fusion outputs
near-random predictions (30.6%). Late fusion cannot route a corrupted image through the text branch;
it simply weights the good branch more.

**Q96. Why does early fusion win on low contrast, JPEG and downscale?**
Those are global appearance changes the shared representation can partly normalise — the network
learns to map "washed out" or "blocky" versions to the same features. Noise is not a global change;
it injects high-frequency structure that looks like texture.

**Q97. Why not a learned stacking model?**
With 180 validation samples, a learned meta-classifier would overfit. Two scalars plus calibrated
probabilities are auditable and cheap to re-tune. A small regularised gate is PBL-II, and only if it
beats this baseline out of sample.

**Q98. Why not attention or co-attention fusion?**
That is a research-grade architecture needing more data and a larger validation set to tune. It would
also reduce explainability, which is part of RQ5. The early-vs-late comparison is already a genuine
architectural question.

**Q99. What is mid fusion?**
Combining at an intermediate level — e.g. a text-conditioned image feature or an attention map over
image regions guided by the note. It sits between early and late and is a reasonable PBL-II extension.

**Q100. What happens if the note is empty?**
The demo now falls back to the calibrated vision branch: `weight_vision = 1.0`, `weight_text = 0.0`,
`used_text = false`. This was a real bug I found: the UI claimed a fallback but the code still
averaged 51% of an empty-note text prior. I fixed it and added a test that asserts the fused
distribution equals the vision distribution.

**Q101. What if the image is missing?**
The demo requires either an upload or a sample id, and rejects images smaller than 32×32. A production
system would need an explicit "no image" state and a text-only fallback; that is not implemented.

**Q102. What if the two branches disagree?**
The demo shows both votes, a confidence for each, and an agreement flag. The fused decision follows
the weights; the human sees the disagreement rather than a single number. On the clean test set there
are four disagreements and fusion is right in all four.

**Q103. What is the fused model's calibration?**
Late fusion ECE 0.076 — worse than vision (0.038) and early fusion (0.047). It is under-confident:
mean confidence 0.924 at 100% accuracy, because averaging two distributions lowers the peak
probability. That is an honest negative result.

**Q104. Is a weighted average of probabilities principled?**
It is a valid *opinion pool* and it is transparent, but it is not Bayes-optimal and it does not learn
interactions. It is the right complexity for a small validation set. The thesis does not claim it is
optimal, only that it is robust and auditable.

---

## G. Tuning protocol

**Q105. How did you tune the late-fusion weight?**
Sweep `w` from 0 to 1 in steps of 0.01 on validation. Fit temperatures on clean validation. Apply them
to six validation sets (clean, blur, noise, low contrast, downscale, harsh). Keep weights whose clean
macro-F1 is within 1 pp of the clean optimum; among those, maximise mean macro-F1 across all six,
tie-break by NLL then larger `w_vision`. Result 0.49 / 0.51, clean val 0.9944.

**Q106. Why did clean-only tuning collapse?**
Vision is perfect on clean validation (macro-F1 1.000), so any text weight can only add errors. The
search returns `w_vision = 1.0`, and "fusion" becomes vision-only. That is a protocol failure, not a
model failure: the objective never asked about the regime where the note matters.

**Q107. Why did unconstrained degraded tuning fail?**
Maximising the mean over six sets picks `w_vision = 0.25`, which improves degraded performance but
drops clean validation from 1.000 to 0.955. Five degraded sets outvote one clean set. A quality system
should not trade away clean accuracy it already has.

**Q108. What is the no-harm constraint?**
Only accept weights whose clean-validation macro-F1 is at least `clean_best − 0.01`. It protects the
case the system already handles while allowing degraded conditions to choose among safe weights.

**Q109. Why 1 percentage point?**
It is one or two validation samples — small enough to be a genuine constraint, large enough to leave a
usable search space. It is a judgement call, and the full weight curve is published so a reviewer can
choose differently. A zero tolerance forces `w = 1.0`; a 5 pp tolerance lands nearer 0.25–0.3.

**Q110. What was the eligible band?**
[0.49, 1.00] — 52 of the 101 grid points. Within that band, mean macro-F1 decreases as vision weight
increases, so the optimum is the lower edge, 0.49.

**Q111. What if you changed the tolerance?**
The weight moves along the published curve. That is the point of publishing the curve: the trade-off
is inspectable without retraining. I would justify a different tolerance with a cost model for clean
vs degraded errors.

**Q112. Did you tune anything on test?**
No. Temperatures, weights, gate parameters, text `C` and early-fusion settings were chosen on
validation. Test is used once for final reporting and error analysis. The challenge set is built from
test images after tuning.

**Q113. How were the gate parameters tuned?**
Same protocol, over `w ∈ {0.30, 0.32, …, 1.00}` and `γ ∈ {0, 0.5, 1, 1.5, 2, 3}`; selected
`w_vision = 0.52`, `γ = 0.5`.

**Q114. How was the text `C` tuned?**
Five values on validation, macro-F1 primary with NLL tie-break; selected 1.0. Full trial table in
`models/text_meta.json`.

**Q115. How were the early-fusion hyperparameters chosen?**
Standard values for a small fine-tuning task — backbone 1e-4, new layers 1e-3, dropout 0.35, 16 epochs,
patience 6 — not an exhaustive search. I say so plainly: there was no large hyperparameter sweep, which
limits the "best achievable" claim but reduces overfitting to a 180-image validation set.

**Q116. Is this robust optimisation?**
Yes, in a small, documented sense: optimise expected performance over a defined set of deployment
conditions, subject to a constraint on the nominal condition. It is not a formal distributionally
robust method; the condition set is hand-designed and finite.

**Q117. What is the weakest part of the method?**
The synthetic notes, followed by the single-seed ablation and the 180-image test set. The tuning
protocol is a judgement call but it is at least explicit and published. I would rather defend an
explicit heuristic than an unexplained weight.

**Q118. Why tune on degraded validation at all?**
Because the operational claim is about degraded cameras. Tuning only on clean data answers "how should
we fuse when everything is perfect?" — a question nobody is asking. The no-harm constraint protects the
clean case while degraded sets choose the robust point.

---

## H. Evaluation and statistics

**Q119. What metrics did you report?**
Accuracy, macro-F1, weighted-F1, per-class F1, confusion matrices, NLL, Brier, ECE, mean confidence,
bootstrap 95% CIs, paired bootstrap deltas, evidence-level breakdown and a disagreement audit.

**Q120. Why macro-F1 as the primary metric?**
It weights every class equally, so a rare or hard class cannot be ignored. Classes are balanced here
(30 per class in test), so accuracy and macro-F1 agree closely, but macro-F1 is the safer habit and it
is what the fusion tuner optimises.

**Q121. What did the confusion matrices show?**
Vision confuses inclusion with scratches/pitted surface, and pitted surface with rolled-in scale —
texture similarity. Text is weakest on crazing (0.862) and rolled-in scale (0.871). The weaknesses are
complementary, which is the mechanism behind the fusion gain.

**Q122. What is NLL?**
Negative log-likelihood: `−mean(log p_true)`. A proper scoring rule that punishes confident wrong
answers hardest. Vision 0.091, text 0.354, early 0.049, late 0.094.

**Q123. What is the Brier score?**
Mean squared error between the probability vector and the one-hot truth. Also proper; decomposes into
calibration and refinement. Vision 0.030, text 0.132, early 0.004, late 0.037.

**Q124. What is ECE?**
Expected calibration error: bin predictions by confidence (15 bins), compare mean confidence to
accuracy in each bin, weight by bin size. `ECE = Σ (n_b/n)|acc_b − conf_b|`.

**Q125. What does calibration mean?**
Among predictions made with 80% confidence, about 80% should be correct. A model can be accurate and
miscalibrated, or inaccurate and calibrated.

**Q126. Why is late fusion less calibrated than vision?**
Averaging two distributions lowers the peak probability, so the fused model becomes under-confident:
mean confidence 0.924 at 100% accuracy. The text branch is also poorly calibrated (ECE 0.129, NLL
0.354), and the fused output is not re-calibrated after averaging. Early fusion avoids this because it
is trained end-to-end and its probabilities are sharper.

**Q127. What is bootstrap and why use it?**
Resample the 180 test rows with replacement 1,000 times, recompute the metric, and take the 2.5th and
97.5th percentiles. It gives a confidence interval without assuming normality, which matters for
accuracy and F1 on a small test set.

**Q128. What is a paired bootstrap?**
For a model *difference*, use the same resampled rows for both models and compute the difference on
each resample. It removes the variance shared by the two models and gives the correct interval for
"model A vs model B on this test set".

**Q129. What is the fusion−vision delta and its interval?**
+2.22 pp accuracy, 95% CI [+0.56, +4.44] pp; macro-F1 delta CI [+0.49, +4.76] pp. The interval excludes
zero, but it is small in absolute terms.

**Q130. Is the clean gain statistically significant?**
Careful. The bootstrap CI excludes zero, but an exact McNemar test on the only discordant pairs — 4
cases where fusion is right and vision wrong, 0 the other way — gives a two-sided p = 0.125. So I do
**not** claim significance at 0.05. I report the CI and say the clean gain is "small and consistent,
based on four rescued samples". The headline is robustness, where the effect is 72 samples.

**Q131. Why is the fusion CI [1.0, 1.0]?**
Because all 180 test images are correct in every bootstrap resample. It is a true statement about this
test set, not a claim that the model is perfect in the population.

**Q132. Why not k-fold cross-validation?**
The canonical split keeps comparability and avoids re-splitting a small dataset. Cross-validation on
the full 1,797 would use data better and is a valid PBL-II addition; it would not replace a true
held-out set, but it would give a mean ± sd across folds.

**Q133. Why 1,000 bootstrap resamples?**
Standard, stable for percentile intervals at this n, and fast. More resamples change the interval
negligibly; fewer make the tails noisy.

**Q134. Percentile or BCa bootstrap?**
Percentile, for simplicity and transparency. BCa corrects bias and skew and would be better for
heavily skewed statistics; accuracy on 180 balanced samples is not severely skewed. It is a defensible
upgrade, not a necessity.

**Q135. What is the per-class result?**
Vision: crazing 1.000, inclusion 0.966, patches 1.000, pitted 0.949, rolled 0.968, scratches 0.984.
Text: 0.862, 0.968, 0.912, 0.966, 0.871, 0.952. Both fusion models 1.000 on all classes.

**Q136. What is the evidence-level breakdown?**
Vision 0.961 on explicit, 1.000 elsewhere. Text 1.000 on explicit/vague/ambiguous, **0.000** on
misleading (n=7), 0.222 on none (n=9). Fusion 1.000 everywhere. That is the clearest evidence that
fusion does real work: the image vetoes a bad note.

**Q137. What is the disagreement audit?**
On clean test: both right 176, vision wrong/fusion right 4, vision right/fusion wrong 0, both wrong 0.
Every disagreement favours fusion; the four rescued cases all have explicit notes and are cases where
the CNN confused two similar textures.

**Q138. Which four samples were rescued?**
`inclusion_7`, `inclusion_9`, `pitted_surface_297`, `pitted_surface_126`. Late-fusion confidences on
those were only 0.497–0.644, i.e. it is a tie-break, not a confident override. That is the correct
behaviour and it is why the demo shows branch votes.

**Q139. Is 100% believable?**
As a statement about this 180-image split, yes: 180/180, with a disagreement audit and a mechanism.
As a population estimate, no: one image is 0.556 pp, the CI is degenerate because there are zero
errors, and the exact McNemar test on the clean gain is not significant. I never present 100% as
"solved".

**Q140. Did you correct for multiple comparisons?**
No. The primary comparisons were pre-specified (fusion vs vision on clean and on the challenge set),
and the challenge result is enormous. But the per-condition and per-evidence tables are exploratory; I
treat them as descriptive, not as a family of hypothesis tests. That is a limitation to state.

**Q141. What would a larger test set change?**
Narrower CIs, and probably a clean accuracy between 97% and 100% rather than exactly 100%. It would
also let me test whether the four rescued samples are a real pattern or luck. It is the single best
upgrade to the evaluation.

**Q142. What figures and tables are generated?**
Nine figures: model comparison, confusion matrices, robustness, calibration, evidence breakdown,
low-data ablation, fusion weight curve, dataset gallery, sample grid. Six CSV tables: clean metrics,
challenge metrics, per-class F1, evidence breakdown, disagreements, ablation. All regenerate from
`python -m src.evaluate` and `scripts/run_ablation.py`.

---

## I. Robustness and ablation

**Q143. Why build a degradation challenge set?**
Because clean accuracy is saturated. Without a stress test the conclusion would be "fusion adds 2
points", which is true and useless. The challenge set makes the research question measurable.

**Q144. What degradations did you use?**
Blur (Gaussian, radius 2), noise (Gaussian σ=26/255), low contrast (×0.45), underexposure (×0.55), JPEG
quality 22, downscale 200→80→200, and a stacked harsh condition combining them.

**Q145. Why keep the notes unchanged?**
To isolate one variable: can text compensate for a degraded image? If both were degraded, a drop could
be blamed on either modality and the experiment would not identify the mechanism. It also mirrors
reality: the inspector's note is still there when the camera fogs up.

**Q146. How is the challenge set deterministic?**
Each corrupted image uses a seed derived from `md5("degrade-v1.0:<sample_id>:<kind>")`. Same inputs →
byte-identical images. The manifest records version, operation and counts.

**Q147. Why is harsh harsher than a real camera?**
Deliberately. It stacks six failures to test graceful degradation, not to model a deployment
condition. Real failures are usually one or two at a time; the stacked condition is a stress test.

**Q148. What happens to vision under degradation?**
611 blur, 583 noise, 833 low contrast, 967 underexposed, 978 JPEG, 756 low resolution, 456 harsh. It
is surprisingly robust to JPEG and underexposure, which preserve texture, and collapses under blur,
noise and the stack.

**Q149. What happens to late fusion?**
772 blur, 906 noise, 906 low contrast, 1000 underexposed, 994 JPEG, 867 low resolution, 856 harsh. It
never drops below 0.772, and it beats vision by +16 to +40 pp on the hard conditions.

**Q150. What happens to early fusion?**
Best on 5 of 7 conditions — 861 blur, 994 low contrast, 1000 underexposed, 1000 JPEG, 994 low
resolution — but 306 on noise, below both single branches, and 744 on harsh. Its average is good; its
worst case is unacceptable.

**Q151. What is the mechanism?**
Text accuracy is constant at 92.2% because the note is untouched. Vision falls when the image is
corrupted. Late fusion tracks the better branch: when vision fails, the 51% text weight carries the
decision; when vision is fine, the blend stays near 1.0.

**Q152. Since text is constant at 92.2%, isn't fusion just text under degradation?**
Partly, and I state it: text-only (0.922) actually edges late fusion (0.913) averaged over the eight
conditions, and beats it on five of them. But that is because the synthetic note is a perfect, always
available oracle. Text-only scores 0.000 on misleading notes and 0.222 on none, cannot see a defect the
note omits, and is unrealistically strong here. Fusion is a hedge that keeps clean performance and
caps damage when either modality fails. If notes were guaranteed correct, text-only would be the
rational degraded-mode choice — that is a conditional finding, not a contradiction.

**Q153. How was the ablation designed?**
10% / 25% / 100% of the training split, stratified by class, seed 2026. 10% = 144 images (24/class),
25% = 360 (60/class). V, T, E and L retrained for 10 epochs; late fusion refitted per fraction with the
same protocol; the 100% row reuses the published models. Checkpoints go to `models/ablation/`.

**Q154. What did the ablation show?**
At 10% of images, late fusion reaches 83.9% under harsh degradation, versus 44.4% for vision at the
same budget and 45.6% for vision with all 1,437 images. The note is worth roughly 10× the image labels
in that regime. At 25% the fusion result is 83.3%.

**Q155. What does the ablation *not* show?**
That fusion improves clean accuracy with little data — clean is saturated even at 10% (0.978). It also
does not separate "scarce images" from "scarce notes": the text branch is trained on the same subset,
so it measures joint scarcity, not abundant notes plus scarce images.

**Q156. Why 10 epochs for ablation models?**
Compute. The full models used early stopping at 7 epochs, so 10 is enough to reach the same regime. The
100% row reuses the published checkpoints, trained with the full schedule, for consistency.

**Q157. How were the subsets sampled?**
Stratified by class with seed 2026, so every class is represented in proportion. 10% of 1,437 is 143.7,
rounded to 144 (24 per class).

**Q158. Why does the fusion weight move to 0.11 at 10% data?**
Because the vision branch is weak with 144 images, so the tuner correctly leans on text. At 25% and
100% it returns to 0.49. That is a sanity check on the protocol: it responds to branch reliability.

**Q159. Why is vision at 25% (0.306 harsh) worse than at 10% (0.444)?**
Single-seed variance with 10 epochs. It is not a trend and I do not interpret it. The robust comparison
is 10% vs 100%: 0.444 vs 0.456 for vision, 0.839 vs 0.856 for late fusion. Multi-seed runs are the fix.

**Q160. Why not run multiple seeds now?**
Runtime: each ablation cell retrains four models, and three seeds would triple it. I chose to document
the limitation rather than produce a misleading single-seed trend. It is the first item in the PBL-II
plan.

**Q161. Can you really say a note is worth 10× the image labels?**
As a rough, single-seed, degradation-specific comparison: 144 images + notes reach 83.9% harsh, while
1,437 images alone reach 45.6%. The ratio is rhetorical; the defensible claim is "the note substitutes
for a large amount of image data *under degradation*". I say it with the caveat attached.

**Q162. Are your synthetic degradations a valid model of a real camera?**
They are a reproducible, mechanism-aligned stress test — blur for vibration, noise for gain, contrast
for lighting, JPEG for compression, downscale for cheap optics. They are not calibrated to a specific
camera, and they exclude occlusion, dirt and misalignment. Real camera logs are PBL-II.

---

## J. Demo and engineering

**Q163. What does the demo do?**
A Flask app where you pick a dataset sample or upload an image, edit the note, optionally simulate a
camera condition, and run inference. It shows the fused class and disposition, both branch votes,
per-class probabilities, a Grad-CAM heatmap, the note words that mattered, and a feedback form. A
dashboard aggregates predictions and reviews.

**Q164. What are the routes?**
`/` (inspector UI), `/sample-image/<id>`, `/api/sample/<id>`, `/api/predict` (POST), `/api/feedback`
(POST), `/dashboard`, `/api/stats`, `/healthz`.

**Q165. How does feedback work?**
Every prediction is logged server-side with a UUID. The feedback form submits that `prediction_id`, an
optional actual class, a helpful vote and a comment. The server validates that the id exists and
stores one feedback row per prediction (unique constraint).

**Q166. Why SQLite?**
Zero configuration, file-based, adequate for a single-user demo, and easy to inspect. It is not a
production choice; a real deployment needs a managed database, backups and access control.

**Q167. Can feedback be spoofed?**
The client never sends model output, only a prediction id and the reviewer's judgement. The server
looks up the prediction. You could still submit a false *human opinion*, but you cannot rewrite the
model's recorded prediction. There is no authentication, so the demo is localhost-only.

**Q168. What is in the predictions table?**
Id, timestamp, source (sample/upload), sample id, degradation, evidence level, note text, predicted
class and disposition, confidence, both branch classes and confidences, model version, latency.

**Q169. What does the dashboard show?**
Number of inspections, feedback coverage, helpfulness rate, correction rate, per-class prediction
counts and recent reviews. It is an evidence trail, not a user study.

**Q170. What is the latency?**
The payload reports per-request latency. The first request pays model loading (about 3 seconds); after
warm-up, a 160×160 ResNet-18 forward pass plus TF-IDF and Grad-CAM is sub-second on MPS. I do not
claim a production SLA.

**Q171. Is the demo secure?**
No. It binds to 127.0.0.1, has no authentication, no CSRF protection and stores data in a local file.
It is a research prototype; the README and docs say not to expose it. Production hardening is listed
in PBL-II.

**Q172. How is it tested?**
Seven app tests: health/index, predict contract, degradation path, upload path, empty-note fallback,
feedback round-trip and dashboard, feedback validation. Plus dataset, notes/challenge and model tests —
25 in total, about 3 seconds once models are cached.

**Q173. What was the Grad-CAM bug?**
`RuntimeError: cannot register a hook on a tensor that doesn't require gradient`. The forward hook
always registered a gradient hook, but inference runs under `torch.no_grad()`, so the activation had
`requires_grad=False`. Fixed with a capture flag set only inside `generate()` and a guard in the hook.

**Q174. What was the text-feature bug?**
The demo displayed raw `word__hairline` and `char__air` features. Fixed by stripping the vectorizer
prefixes, de-duplicating by surface form and keeping the top 8. The panel now reads "hairline, network,
dense".

**Q175. What was the pytest import bug?**
`from app.app import app` failed because pytest put the `app/` directory on `sys.path`, shadowing the
package. Fixed by loading the demo by file path in `tests/conftest.py`, which mirrors how it actually
runs (`python app/app.py`).

**Q176. What was the empty-note bug?**
See Q100. The caveat promised a vision-only fallback but the code still averaged the text prior from an
empty string. Fixed and tested.

**Q177. How would you deploy it?**
Containerise, separate the inference service from the UI, pin model artefacts with versions, add auth
and TLS, move SQLite to a managed database, add structured logging and drift monitoring, and provide a
vision-only fallback when the model or text service is unavailable. That is PBL-II WP9.

**Q178. What would you monitor in production?**
Input drift (image statistics, note length/vocabulary), confidence distribution, correction rate,
agreement rate, latency, and the rate of "no note" cases. A rising correction rate or a shift in
confidence is the early warning.

**Q179. What is the model version?**
`pbl1-fusion-v1.0`, stored with every prediction. Any retrain must bump it so feedback can be traced to
the model that produced it.

---

## K. Limitations, ethics and future work

**Q180. What is the main limitation?**
Synthetic notes. The text branch learns the generator's vocabulary, so 92.2% text accuracy and the
size of the fusion gain are optimistic. The direction of the effect is defensible; the magnitude is
not.

**Q181. Is the gain an artefact of the synthetic setup?**
The *size* is. The *direction* is not: the degradation experiment changes only the image and holds the
note fixed, so the text branch's advantage is structural. Real notes would reduce text accuracy and
probably reduce the gain, but they would not make a degraded image more informative.

**Q182. What if real notes are wrong more often?**
Then text accuracy drops and fusion relies more on vision. The misleading level is a stress test for
exactly that: text 0%, fusion 100% because the image vetoes. A system with a high misleading rate would
need the gate or a note-reliability classifier, which is PBL-II.

**Q183. What about automation bias?**
Showing a confident prediction can make a human stop checking. The demo deliberately shows both branch
votes, calibrated confidence, a disagreement flag and a correction form, rather than a single verdict.
Whether that helps is an empirical question for a user study, not an assumption.

**Q184. Any privacy issues?**
No personal data: notes are generated, inspector names are synthetic, the feedback DB stores no
account identifiers. In a real deployment, notes could contain names or coil ids, so anonymisation and
retention rules would be required.

**Q185. Would you use this in a safety-critical setting?**
No. It is a research prototype with a 180-image test set, synthetic notes, no pass class and no
certification. It could be a decision-support tool only with much more validation, cost analysis and
human factors work.

**Q186. What would you do differently?**
(1) Run multi-seed ablations from the start. (2) Build the challenge set before tuning fusion, to avoid
the clean-only → unconstrained → no-harm cycle. (3) Write the datasheet while building the data.
(4) Check per-branch calibration before fusion. (5) Collect even 100 real-style notes to test the
biggest validity gap.

**Q187. What is the PBL-II plan?**
Priority 0: real/hand-written notes and a style-shift test; multi-seed ablations; a pass class with
cost-sensitive thresholds. Then a transformer text branch, a learned/quality-gated fusion, fused-output
calibration, real camera degradations, segmentation and a small human study.

**Q188. What would falsify your claim?**
A real-note style-shift test where text accuracy collapses; a real-camera degradation set where early
fusion does not collapse; multi-seed runs showing the 10% result was a lucky seed; a user study showing
inspectors over-trust the fused confidence. I list these in `docs/08` and would report them if they
occurred.

**Q189. Why is there no pass/accept class?**
NEU-DET contains only defective strip. Inventing a pass class would require images the dataset does not
have. A real system needs defect-free samples and a calibrated reject threshold; that is PBL-II WP3.

**Q190. Why not cost-sensitive decisions?**
Because the dataset has no costs and no pass class, any cost matrix would be fabricated. I keep the
disposition illustrative and defer the cost curve to PBL-II, where a partner plant can supply relative
costs of scrap, rework and missed defect.

**Q191. What is the environmental/compute cost?**
Small: ResNet-18 at 160×160 on 1,437 images, minutes on a laptop MPS GPU; the full pipeline including
ablation is under an hour. That was a design goal — a PBL project should be reproducible on a laptop.

**Q192. What did you learn?**
That a negative or null result on clean data can hide a large effect under distribution shift; that
tuning objectives encode assumptions and can silently delete a modality; and that documenting failures
is what makes a result defensible.

**Q193. Why should this get marks?**
Because it delivers all three PBL-I requirements — a finalised documented dataset, working baselines
with results, and a deep logbook — plus a deployed demo, 25 tests, honest negative results, and a
reproducible evaluation pipeline. The claim is narrow and defended rather than broad and inflated.

**Q194. Did you need ethics approval?**
No human subjects, no personal data, no animal or clinical data. The demo's feedback form is a local
convenience instrument; a real user study would need consent, anonymisation and a withdrawal process.

**Q195. Is the code yours?**
All 4,235 lines of project Python are mine. The dataset and the libraries are external and cited. The
methods — ResNet, TF-IDF, logistic regression, temperature scaling, Grad-CAM, bootstrap — are published
techniques; the pairing, generator, fusion protocol, challenge set, ablation and demo are original
work.

---

## L. Trap questions (the ones that decide the grade)

**Q196. "Isn't this just two models and an average?"**
Yes — and that is a deliberate design choice, not a limitation I am hiding. The contribution is not
architectural novelty; it is the evidence protocol, the paired dataset, the robustness comparison and
the tuning rule. A simple, auditable fusion is more defensible on 180 validation samples than a learned
stack that overfits. Early fusion is the more complex alternative, and it is the one that fails
catastrophically on noise.

**Q197. "Your notes are generated from the labels. That's cheating."**
The note is conditioned on the class because an explicit note *is* a class observation — an inspector
writes "hairline crack network" because they saw crazing. What would be cheating is evaluating on the
same template distribution and claiming real-world text performance. I do not: I state the limitation,
test misleading and absent notes, and hold the note fixed while degrading the image. The internal
comparison is valid; the external magnitude is optimistic.

**Q198. "100% means you overfit the test set."**
No hyperparameter was tuned on test; the test split is the canonical held-out one and was used once for final
reporting. The 100% is 180/180 with a disagreement audit: 4 rescued, 0 harmed. But I do not treat it as
a population estimate — one image is 0.556 pp, the CI is degenerate, and McNemar on the clean gain is
p = 0.125. The robustness result is the one I defend.

**Q199. "Why didn't you use BERT? It would be better."**
Possibly better on real paraphrased notes, but at 1,437 synthetic short notes it adds cost and
overfitting risk without a clear win, and it loses the coefficient-level interpretability used in the
demo. The interface is deliberately `predict_proba(texts)`, so swapping it in is a one-file change; it
is a PBL-II experiment, not a PBL-I prerequisite.

**Q200. "Early fusion is better on average, so why recommend late fusion?"**
Because deployment cares about the worst case, not the average. Early fusion scores 30.6% on sensor
noise — below either single branch — while late fusion holds 90.6%. A system that fails when the camera
gains noise is not deployable. If the conditions are known and mild, early fusion is the better choice;
that is a conditional recommendation, and I say both.

**Q201. "Text alone beats your fusion on harsh (92.2 vs 85.6). So fusion is pointless."**
On that condition, with these notes, yes — and I report it. The notes are synthetic, perfectly aligned
and never degraded, which is an oracle-like text channel. Text alone scores 0.000 on misleading notes
and 0.222 on absent notes, and cannot see a defect the note omits. Fusion is the only system that is
perfect on clean data, never below 0.772 on any condition, and survives both image and note failure.
If notes were guaranteed correct, I would agree: text-only would be the rational degraded-mode choice.

**Q202. "Your ablation is one seed, so it's meaningless."**
The single-seed caveat means I cannot interpret small differences — for example 25% vision (0.306)
versus 10% (0.444). It does not invalidate the large endpoint comparison: 144 images + notes reach
83.9% harsh versus 45.6% for vision with 1,437 images. I report the caveat and put multi-seed first in
the PBL-II plan rather than pretending the trend is clean.

**Q203. "Your text model is constant, so fusion is just text."**
Constant because its input is unchanged, not because it dominates. On clean data fusion is 100% while
text is 92.2%; on misleading notes text is 0% while fusion is 100%. Fusion is a weighted compromise,
and I publish the weights and the branch votes so the claim is inspectable.

**Q204. "On clean data fusion is pointless — you said so yourself."**
On clean data it adds 2.2 pp and fixes four CNN errors, so not pointless, but close to saturated. The
value proposition is explicitly not clean accuracy; it is robustness and label efficiency. I would
rather state that than pretend a 2-point gain is transformative.

**Q205. "Your fused model is worse calibrated than vision. Isn't that a failure?"**
It is a real negative result, and I report it: ECE 0.076 vs 0.038. Averaging lowers the peak
probability, so the fused model is under-confident at 100% accuracy. It is fixable with post-hoc
calibration of the fused output (PBL-II WP6), but I did not add it because the validation set is small
and it would complicate the weight-tuning objective. The demo shows branch-level confidence rather than
a single certainty number.

**Q206. "Your challenge set is artificial. Real cameras don't fail like that."**
Correct — it is a reproducible, mechanism-aligned stress test, not a camera calibration. It separates
global appearance changes (contrast, JPEG, downscale) from high-frequency corruption (noise), which is
what produced the early-fusion finding. Real camera logs are the next step and are listed in PBL-II.

**Q207. "The disposition is made up."**
Yes, explicitly. It is an illustrative policy in `src/config.py`, used only to make the demo actionable.
It is never treated as ground truth and never evaluated for accuracy. NEU-DET has no disposition
labels and no defect-free class.

**Q208. "How is this different from just reading the note?"**
A note-only system scores 92.2% clean but 0% on misleading notes and 22% on absent notes, and it cannot
detect a defect the inspector missed. The image is the veto and the fallback. The evidence-level table
is the direct demonstration.

**Q209. "Your CI is [1.0, 1.0] — that's not a real interval."**
It is a real percentile interval for a model with zero errors on this test set: every resample is still
180/180. It tells you the estimate is 100% *on this sample*, not that the population accuracy is
exactly 100%. That is why I pair it with the small test-set caveat and the McNemar result.

**Q210. "Why 0.49/0.51 and not a clean 0.5/0.5?"**
The grid is 0.01, and 0.49 maximised the constrained objective; 0.50 gives essentially identical
results. The tie-break prefers more vision weight, so a coarser grid would land at 0.50. I would not
defend 0.49 as meaningful to two decimal places — the curve is flat near the optimum.

**Q211. "You tuned on validation, so the test isn't independent."**
The test set was never used for tuning. The validation set is separate and the challenge tuning uses
degraded **validation** images, not degraded test images. The test set is touched once for reporting.
The one honest caveat is that I inspected test errors for the narrative, which is analysis, not model
selection.

**Q212. "Your vision model stopped at epoch 1. It's undertrained."**
It early-stopped because validation macro-F1 was already 1.000 at epoch 1 and did not improve for six
epochs. One epoch is 45 batches over 1,437 images with pretrained features. The 97.8% test result
confirms it generalises. It is evidence that the task is easy for a pretrained CNN, not that training
failed.

**Q213. "Why didn't you use the bounding boxes? You're throwing away supervision."**
Because the task is classification, and boxes would require a detection head, more compute and a
different research question. I keep them for provenance, use them to phrase the note's location, and
list segmentation as PBL-II. Using them as input would also make the vision branch stronger and muddy
the fusion comparison.

**Q214. "What if the notes are in another language or handwriting?"**
The current text branch is English, typed templates. A multilingual transformer or OCR front-end would
be needed; neither is in scope. Real handwriting also needs transcription, which is a data problem
before it is a model problem.

**Q215. "What if the camera is fine but the note arrives late?"**
Then the system should run vision-only and update when the note arrives. The demo supports an empty
note (vision fallback), but not asynchronous updates or a timestamp-aware policy. That is a production
design question, not a modelling one.

**Q216. "Can it handle multiple defects in one image?"**
No. It predicts one of six classes. NEU-DET images can contain multiple boxes of the same class, which
I union for location, but multi-label or detection output is out of scope. The dataset's per-image
label is single-class.

**Q217. "Does it run in real time?"**
After warm-up, a 160×160 ResNet-18 forward pass plus TF-IDF and Grad-CAM is sub-second on a laptop MPS
GPU. The demo is synchronous and single-request; a line-speed system would need batching, a GPU and an
async pipeline. I do not claim a production latency.

**Q218. "What happens if you feed it a blank image?"**
It will still output a class, because there is no out-of-distribution detector and no pass class. That
is a real limitation: a production system needs an OOD/confidence threshold and defect-free training
data. The demo shows confidence, but confidence alone is not a sufficient reject rule.

**Q219. "Did you invent the problem to fit the data?"**
No: the problem — camera plus inspector note — is a real inspection workflow. The dataset forced a
compromise (synthetic notes) because no public steel dataset has text. I state that compromise up
front rather than pretending the data is something it is not.

**Q220. "What is the one thing you would fix if you had another week?"**
Replace the template notes with 150–300 hand-written notes in a different register and rerun the text
and fusion evaluation as a style-shift test. That is the single biggest threat to validity, and one
week of writing would expose how much of the 92.2% is the generator.

---

## M. What-if and design questions

**Q221. Design a cost-sensitive accept/reject policy.**
Collect defect-free images, add a `pass` class, calibrate the model, then choose a threshold on
`P(defect)` that minimises expected cost: `cost = C_false_accept·P(miss) + C_false_reject·P(false
alarm)`. Report the cost curve and the operating point, not just accuracy. The disposition policy would
then be derived from the same cost matrix rather than invented.

**Q222. How would you test real notes fairly?**
Keep the same test images and labels; swap only the notes. Report text-only and fusion accuracy on
template vs real notes, per evidence level, with CIs. If the fusion gain shrinks, report that — it is
the informative result, not a failure.

**Q223. How would you do a multi-seed ablation?**
Five seeds per cell, same stratified subsets per seed, report mean ± sd and a paired test across seeds.
Freeze one seed for the published checkpoint, but report the distribution. Expected cost: 3–5× the
current ablation runtime.

**Q224. How would you learn the fusion gate?**
A tiny MLP over `[conf_v, conf_t, entropy_v, entropy_t, agreement]` producing `w_text(x)`, trained on
validation with strong weight decay and cross-validation, compared against the two-scalar baseline. If
it does not beat the baseline out of sample, keep the baseline and report that.

**Q225. How would you add segmentation?**
Add a decoder or a detection head trained on the existing boxes, evaluate mAP/IoU, and use Grad-CAM vs
ground-truth boxes as a sanity check. It would also let the system say *where* the defect is, which is
currently only a heatmap.

**Q226. How would you handle a missing modality at test time?**
Train with modality dropout so the model sees missing branches, and at inference fall back to the
available branch with a calibrated prior. The demo already handles an empty note; a production system
needs an explicit "text unavailable" state and a vision-only threshold.

**Q227. How would you detect distribution shift?**
Monitor image statistics (blur, contrast, noise), note length and vocabulary, confidence distribution
and correction rate. A drift detector on features or a simple OOD score would flag when the model is
outside its training distribution.

**Q228. How would you use the feedback for active learning?**
Pull corrections where the predicted class differs from the reviewed class, have a human confirm the
label, add confirmed hard cases to a priority pool, retrain with hard-case weighting, and evaluate on a
frozen test set before promoting. Never train on the frozen set.

**Q229. How would you explain this to a plant manager in one minute?**
"The camera is good when the line is clean; it degrades when there is vibration, dust or bad lighting.
The inspector's note is still there. We combine them, so when the camera struggles the note carries the
decision, and when the note is wrong or missing the camera does. In our tests that took a badly
degraded camera from 46% to 86% correct, using only 10% of the labelled images. It is a prototype: the
notes are simulated, so the next step is a trial with your real notes."

**Q230. What would PBL-III be?**
A deployed pilot: real notes, real camera conditions, a cost-based accept/reject policy, a human study
of trust and automation bias, and monitoring with active learning. The research question shifts from
"does fusion help?" to "does fusion help *in this plant, with these inspectors, at what cost?*".
