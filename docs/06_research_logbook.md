# 06 · Research Logbook

A chronological record of what was tried, what failed, what was measured, and why the next decision
was made. The point is not to look tidy — it is to make the reasoning auditable and to preserve the
dead ends so they are not repeated.

**Legend:** ✅ worked · ⚠️ worked with a caveat · ❌ failed / rejected · 🔁 changed direction

---

## Checkpoint timeline and status

The rubric scores six checkpoints. This is the one-page answer to "where are you against the
plan?"; it is updated as each checkpoint closes.

| Checkpoint | Window | Marks | Status | Evidence in this repository |
|---|---|---:|---|---|
| **FP-I** | Weeks 1–3 | 10 | ✅ complete | `docs/01` problem framing + RQs; `docs/02` tooling; literature and public-dataset survey in `docs/11` |
| **FP-II** | Weeks 4–6 | 10 | ✅ complete | `docs/03` datasheet; `src/build_dataset.py`; logbook Phases 0–2 (including two failed note generators) |
| **PBL-I** | Weeks 7–9 | 15 | ✅ complete | `docs/04` method; `docs/05` results; `models/`; `reports/metrics.json`; logbook Phases 2–5 |
| **PBL-II** | Weeks 10–12 | 20 | ✅ complete | 5 systems benchmarked (`docs/05` §2–3); 4 studies — degradation, low-data, evidence-level, weight/calibration sensitivity; logbook Phases 3–6, 9; submission pack [`docs/12`](12_pbl2_benchmark_and_robustness.md) |
| **PBL-III** | Weeks 13–15 | 20 | ✅ complete | final metrics + 9 figures + 6 tables; live Flask demo; blind demo harness; 25 tests; submission pack [`docs/13`](13_pbl3_final_system_and_demo.md) |
| **R21** | End of semester | 25 | ✅ material complete | [`docs/09`](09_defence_pack.md) defence pack; [`docs/10`](10_viva_question_bank.md) 230-question bank; formal report [`report/R21_final_report.md`](../report/R21_final_report.md); rubric map [`docs/14`](14_rubric_coverage.md) |

### Completion status

| Task | Output | Status |
|---|---|---|
| PBL-II submission pack | `docs/12_pbl2_benchmark_and_robustness.md` | ✅ written |
| PBL-III submission pack + blind-demo protocol | `docs/13_pbl3_final_system_and_demo.md` | ✅ written |
| Formal report | `report/R21_final_report.md` | ✅ written (Markdown source) |
| Rubric coverage matrix | `docs/14_rubric_coverage.md` | ✅ written |
| Official student workbook (4 tabs, filled) | `docs/15_worklet_workbook.md` | ✅ written |
| Logbook Phase 9–10 + checkpoint index | this file | ✅ written |
| Final QA (pytest, links, numbers) | commands in `docs/09` §8 | ✅ 25 passed, 0 broken links |
| Rehearse the five-minute demo | `docs/07` §9 | ⏳ student task |
| Export report to PDF/DOCX | — | ⏳ needs `pandoc` (not installed) |

### Progress vs plan — honest note

The technical work is ahead of the paperwork. Every number in the report already exists in
`reports/metrics.json`, and every claimed result is reproducible from a script. What is missing is
the *narrative packaging* a marker reads at each checkpoint: a PBL-II document, a PBL-III document,
a consolidated R21 report, and a rubric-to-evidence map. That is writing, not new experiments, so it
does not put any existing result at risk.

The one genuinely open experimental gap is **real inspector notes** (see `docs/08`). It is disclosed
as a limitation and is the first item of PBL-II follow-on work, not something that can be fixed by
writing.

---

## Phase 0 — Framing

### L0.1 Choosing the problem

The brief is "multi-modal quality inspection (vision + NLP)" for a manufacturing setting. Options
considered:

| Option | Why rejected / chosen |
|---|---|
| MVTec AD (anomaly detection) | images only; no natural text modality. Would force a synthetic text bolted on with no real role. |
| DAGM texture defects | images only, and largely saturated by CNNs. |
| NEU-DET + inspector notes | real images, six visually similar classes, and a plausible real-world text channel (the shift note). **Chosen.** |
| A fully synthetic image+text dataset | no real visual difficulty; results would be meaningless. |

**Decision:** NEU-DET images, synthetic-but-documented inspector notes. The synthetic part is
disclosed everywhere; the alternative (pretending real notes exist) would be worse.

### L0.2 Classification, not segmentation

NEU-DET ships bounding boxes. Tempting to do detection/segmentation. Rejected for PBL-I because:

* the research question is about **fusion of two modalities at the decision level**, not
  localisation;
* segmentation would multiply the annotation and compute cost without answering RQ1–RQ5;
* boxes are retained in `bbox_json` for PBL-II.

⚠️ Consequence: the model can say *what* defect but not *where*, except via Grad-CAM. Stated as a
limitation.

---

## Phase 1 — Dataset

### L1.1 Mirror and split

✅ `KeenForgeAI/NEU-DET-corrected` (Hugging Face) supplies 1,797 images, XML annotations and the
canonical 1437/180/180 split (seeded by the mirror). Used as-is.

⚠️ Filenames use `rolled-in_scale` while the class key is `rolled_in_scale`. First parse crashed on
a `KeyError`. Fixed by normalising hyphens to underscores in `src/neu_det.py` before lookup.

**Decision:** do not re-split. Re-splitting 1,797 images would make the test set even smaller and
break comparability. The published split is the defensible choice.

### L1.1b Kaggle fallback (added after the first review)

🔁 A reviewer asked whether the data could be taken from Kaggle instead. Checked
`kaustubhdikshit/neu-surface-defect-database` (anonymous API download, no credentials):
1,800 images + 1,800 XML files, folder-per-class, **240 train / 60 validation per class, no test
split**, licence field "Unknown".

⚠️ Training on that split would change the test set and invalidate every number in `docs/05`. The
image pixels, however, are the same: all 1,797 benchmark files hash-match the Hugging Face copy.

**Decision:** add `--source kaggle` to `scripts/download_neu_det.py`. It downloads Kaggle, keeps the
report's 1,437/180/180 split from `data/processed/paired_dataset.csv`, copies the 1,797 matching
images, writes `ImageSets/`, and skips the three source images outside the benchmark
(`patches_105`, `pitted_surface_292`, `scratches_247`). Verified: identical images, identical split,
identical union boxes. Kaggle becomes an access route, not a new experiment.

### L1.2 Note generator v0 — free-form templates

❌ **First version** concatenated a random observation, location and action from per-class lists with
no constraints on combinations. Problems found on inspection:

* notes could say "no defect visible" while recommending "scrap";
* a `patches` note could recommend an action from the `scratches` policy;
* the `none` level sometimes included a location ("centre of the strip") with no observation, which
  is not how a routine log line reads.

🔁 **Fix:** action is drawn from the **disposition policy bucket**, not the class-name bucket; the
`none` level uses a separate template branch with header/footer only; a validation pass rejects
empty or contradictory notes. This is why `src/notes.py` has an explicit `_action_for()` keyed by
disposition.

### L1.3 Note generator v1 — duplicate notes

❌ After the first full build, **35 notes were exact duplicates**. With 1,797 samples and a modest
template pool, collisions are expected. Duplicate notes make the text task artificially easy (the
model can memorise a string → class mapping) and inflate text accuracy.

🔁 **Fix:** expanded the style × observation × location × header/footer combination space and added
a deterministic disambiguation suffix derived from `sample_id` (e.g. a coil id or timestamp drawn
from the sample hash). Rebuild → **0 duplicates**. The invariant is now enforced by
`tests/test_dataset.py::test_notes_are_non_empty_unique_and_labelled`.

### L1.4 Misleading notes said "possible pass"

❌ The `misleading` level originally drew from all classes including a `pass` concept. NEU-DET has no
defect-free images, so a note saying "possible pass" is not a *misleading* note — it is a category
error that cannot be resolved by the image either.

🔁 **Fix:** the misleading pool is restricted to the six real classes, excluding the true class.
A misleading note now names a *different defect*, which is a realistic human error.

### L1.5 Validation

✅ Final dataset checks (`data/processed/dataset_stats.json`):

| Check | Result |
|---|---|
| rows | 1,797 |
| missing values | 0 |
| duplicate images (MD5) | 0 |
| sources in >1 split | 0 |
| unreadable / wrong size | 0 |
| empty notes | 0 |
| duplicate notes | 0 |
| test class balance | 30 / class |
| note length | mean 18.06, range 4–33 |

The checks were written *after* the failures above, which is the right order: the tests encode the
bugs that actually happened.

---

## Phase 2 — Baselines

### L2.1 Vision baseline

✅ ResNet-18, ImageNet weights, 160×160, AdamW 3e-4, label smoothing 0.05, cosine schedule.

First run: validation macro-F1 hit **1.000 at epoch 1** and never improved. Early stopping fired at
epoch 7. Clean test: **0.9778 acc / 0.9777 macro-F1**.

⚠️ Two reactions:

1. "Great, the CNN works." — true but uninformative.
2. "The validation set is too easy to select on." — this turned out to be the more important
   observation, and it directly caused the late-fusion problem in Phase 4.

**Decision:** keep ResNet-18. A larger model would not help on 1,437 images and would make the demo
slow. 160×160 was chosen after timing 224×224 (~2.4× slower on MPS for no measurable gain).

### L2.2 Text baseline

✅ TF-IDF word (1–2) + char_wb (3–5), 3,000 features each, multinomial logistic regression.

`C` tuned on validation over `{0.1, 0.3, 1.0, 3.0, 10.0}`:

| C | Val acc | Val macro-F1 | Val NLL |
|---:|---:|---:|---:|
| 0.1 | 0.883 | 0.882 | 0.44 |
| 0.3 | 0.894 | 0.894 | 0.41 |
| **1.0** | **0.906** | **0.906** | **0.391** |
| 3.0 | 0.906 | 0.905 | 0.42 |
| 10.0 | 0.900 | 0.899 | 0.47 |

Chose `C = 1.0` (macro-F1 primary, NLL tie-break). Clean test: **0.9222**.

⚠️ Word-only TF-IDF was tried informally and was clearly worse on the typo-heavy notes; character
n-grams are doing real work. This is why both are kept in a `FeatureUnion`.

### L2.3 First surprise: text is strong

Text-only 0.922 on a 6-class problem with ~18-word notes is high. Two explanations:

* the generator's vocabulary is class-specific and learnable;
* the notes are synthetically clean at the semantic level even when the surface form is noisy.

Both are true, and both are limitations. It also means the **clean** fusion gain will be small:
there is little headroom above 0.978 vision and 0.922 text.

🔁 This is the moment the project pivots from "can fusion improve accuracy?" to "**when** does fusion
matter?". That pivot produces the degradation and low-data studies.

---

## Phase 3 — Early fusion

✅ `EarlyFusionNet`: ResNet-18 backbone (fc → Identity, 512-d) + TF-IDF → Linear(6000,256) → BN →
ReLU → Dropout, concat → MLP(768→256→6). Two learning rates: 1e-4 backbone, 1e-3 head.

Result: **1.000 clean test**, NLL 0.049, ECE 0.047 — the best clean model.

⚠️ Trained 7 epochs, best checkpoint epoch 2. With 1,437 images and a pretrained backbone, the
joint model saturates almost immediately. The text branch is effectively a strong prior that fixes
the CNN's four confusion errors.

❌ **A suspicion that did not pan out:** I expected early fusion to overfit the text branch (6,000
dense features into a 256-d layer). It did not: validation and test both stayed at 1.000, and the
dropout + weight decay were sufficient. The real early-fusion failure appears later, under sensor
noise — not under overfitting.

---

## Phase 4 — Late fusion and the collapse

### L4.1 The collapse

❌ First implementation tuned `w` on **clean validation only**:

```
best w_vision = 1.00, w_text = 0.00
clean val macro-F1 = 1.000
```

The "fusion" model was literally vision-only. The weight curve was flat at 1.0 across the whole
eligible region because vision was perfect and any text weight could only introduce errors.

**Diagnosis:** the tuning objective never asked about the regime where fusion matters. On clean
validation the text branch has nothing to add. This is not a bug in the fusion code; it is a bug in
the *protocol*.

### L4.2 Attempt 2 — tune on degraded validation, no constraint

🔁 Added five degraded validation sets (blur, noise, low contrast, downscale, harsh) and maximised
the **mean** macro-F1 across all six sets.

Result: `w_vision = 0.25`.

⚠️ Better for robustness, but it **hurt clean validation** (0.994 vs 1.000) because five degraded
sets outvote one clean set. Unacceptable: a quality system should not trade away clean accuracy it
already has.

### L4.3 Attempt 3 — no-harm constraint

✅ Final protocol:

1. Find `clean_best = max_w clean_F1(w)`.
2. Keep `w` with `clean_F1(w) ≥ clean_best − 0.01`.
3. Among those, maximise mean macro-F1 over clean + degraded validation; tie-break NLL, then larger
   `w_vision`.

Result: **`w_vision = 0.49`, `w_text = 0.51`**, clean validation 0.994, and the degraded sets
improve substantially.

The 1 pp tolerance is a judgement call. Its effect is visible in `late_fusion_weight.png` and the
full `weight_curve` in `models/late_fusion.json`, so a reviewer can choose a different trade-off
without re-running any model.

### L4.4 Temperature scaling

Both branches were temperature-scaled on validation by NLL: `T_v = 0.50`, `T_t = 0.70`.

⚠️ Both below 1 means the raw probabilities were *under*-confident on validation. Label smoothing
and a saturated validation set both push in that direction. Temperature scaling does not change
either branch's argmax, only the confidence that the weighted average sees — which is exactly why
it matters for late fusion.

### L4.5 Gated variant

✅ Implemented `w_text_eff = w_text · conf_text^γ` with `γ ∈ {0, 0.5, 1, 1.5, 2, 3}`.

Result: helps blur (+1.1 pp) and low contrast (+1.1 pp), hurts harsh (−2.2 pp) and noise
(−1.1 pp). **Decision:** keep it as an analysed variant, recommend plain weighted fusion. Reporting
a variant that does not dominate is more honest than hiding it.

---

## Phase 5 — Challenge set

### L5.1 Why degrade at all

Clean accuracy is saturated. Without a stress test, the project's conclusion would be "fusion gives
+2 pp, the end", which is technically true and practically useless. The challenge set is the
instrument that makes the research question answerable.

### L5.2 Design iterations

❌ **v0:** random corruption parameters per image. Rejected immediately — not reproducible, and
severity varied across samples, so differences between models could be noise.

✅ **v1 (`degrade-v1.0`):** fixed parameters per condition, seed derived from
`md5(version:sample_id:kind)`. Every image gets the same *kind* of corruption at the same severity,
and the set is byte-reproducible.

Seven conditions: blur, noise, low contrast, underexposed, JPEG q=22, downscale, harsh stack.

⚠️ First tuning pass used all seven on validation, which was slow (7 × 180 forward passes per
weight search). Reduced the tuning set to five (`blur, noise, low_contrast, downscale, harsh`) while
keeping all seven for evaluation. Tuning and evaluation sets are allowed to differ; the tuning set is
still validation-only.

### L5.3 The result that justified the whole phase

| Condition | Vision | Late fusion |
|---|---:|---:|
| clean | 0.978 | 1.000 |
| blur | 0.611 | 0.772 |
| noise | 0.583 | 0.906 |
| harsh | 0.456 | 0.856 |

+40 pp on harsh. That is the finding the project is built around.

### L5.4 The early-fusion surprise

❌ Early fusion scored **0.306** on sensor noise — below both single branches. Investigated:

* text probs unchanged (notes untouched) → 0.922;
* vision probs 0.583;
* the joint MLP outputs near-random, high-NLL predictions.

**Explanation:** the shared representation learned to trust image features. Additive Gaussian noise
is off-manifold for those features, and the text path cannot veto the corrupted image because the
combination happens before the decision layer. Low contrast, JPEG and downscale are *global* changes
the network can partially normalise; noise is not.

✅ **Decision:** report it as a genuine architecture finding (H3 partially supported), not as a bug.
Late fusion is the recommended default because its worst case is far better, even though early
fusion wins more conditions on average.

---

## Phase 6 — Ablation

✅ 10% / 25% / 100% of training images, stratified by class, seed 2026, 10 epochs per model.

| Fraction | Vision harsh | Late harsh |
|---:|---:|---:|
| 10% | 0.444 | **0.839** |
| 25% | 0.306 | 0.833 |
| 100% | 0.456 | **0.856** |

Headline: 144 images + notes ≈ 83.9% harsh accuracy, vs 45.6% for vision with 1,437 images.

⚠️ **Non-monotonicity:** vision at 25% (0.306) is worse than at 10% (0.444). With one seed and 10
epochs, this is variance, not a trend. I did **not** average over seeds because that would have
tripled the runtime for PBL-I. The logbook records the limitation rather than hiding it; multi-seed
is in PBL-II.

⚠️ **Late-fusion weight shifts with data:** 0.11 at 10%, 0.49 at 25% and 100%. The tuner correctly
leans on text when the vision branch is starved. That is a nice sanity check on the protocol.

---

## Phase 7 — Explainability and demo

### L7.1 Grad-CAM crash

❌ First demo request raised:

```
RuntimeError: cannot register a hook on a tensor that doesn't require gradient
```

**Cause:** the Grad-CAM forward hook always tried to register a gradient hook, but the demo wraps
inference in `torch.no_grad()`. The activation tensor therefore had `requires_grad=False`.

🔁 **Fix:** a capture flag, set only inside `GradCAM.generate()`, and a guard
`if not self._capture or not output.requires_grad: return`. The hook now does nothing during normal
inference. Note that `generate()` itself must run outside `no_grad` — the demo calls it after the
softmax block.

### L7.2 Text contributions were unreadable

❌ The demo showed features like `word__hairline` and `char__air`. Two problems: the vectorizer
prefix leaked into the UI, and word/char duplicates crowded the panel.

✅ **Fix:** strip `word__` / `char__` prefixes, de-duplicate by surface form, keep the top 8. The
panel now reads "hairline, network, dense, hairline crack, crack network".

### L7.3 pytest could not import the demo

❌ `from app.app import app` → `ModuleNotFoundError: app.app; 'app' is not a package`, because
pytest puts the `app/` directory itself on `sys.path`, shadowing the package with `app/app.py`.

🔁 **Fix:** load the demo by file path in `tests/conftest.py` using
`importlib.util.spec_from_file_location`. This mirrors how it actually runs
(`python app/app.py`) and avoids fighting pytest's import machinery. An `app/__init__.py` is kept
for completeness.

### L7.4 Feedback storage

✅ SQLite with two tables: `predictions` (audit trail) and `feedback` (one per prediction, unique
key). The client only sends a `prediction_id`, never model output, so feedback cannot be spoofed
into a false "correct" record. `DB_PATH` is resolved at call time, which lets tests monkeypatch it to
a temp file.

⚠️ The database is local and unauthenticated. Documented as a demo, not a deployment.

### L7.5 Demo UX decisions

* 12 labelled test samples (2 per class, spread across evidence levels) — enough to show variety
  without a browser full of thumbnails.
* Degradation dropdown reuses the challenge functions, so the demo shows the same corruptions the
  evaluation measures.
* The verdict panel shows **both branch votes** and a branch-agreement flag. Showing only the fused
  class would hide exactly the information a sceptical inspector needs.
* Ground truth is shown for samples (practice mode) but never passed to the model.

### L7.6 The empty note did not actually fall back

❌ The demo displayed the caveat "No inspection note supplied: the fusion falls back to the
calibrated vision branch", but `predict_payload` still computed `0.49·p_vision + 0.51·p_text` with the
text model run on `""`. An empty string produces an all-zero TF-IDF vector, so the text branch returns
its class prior — not "no opinion". The UI therefore promised a behaviour the code did not implement.

🔁 **Fix:** `has_note = bool(note.strip())`; when it is false the fused and gated probabilities are
the vision probabilities, and the payload reports `weight_vision = 1.0`, `weight_text = 0.0`,
`used_text = false`. A new test (`test_empty_note_falls_back_to_vision`) asserts that an empty note
produces exactly the vision distribution. Test count: 25.

🔁 **Follow-up (same phase):** the route still re-filled the empty box from the selected sample's
paired note, so the fallback was reachable on an upload but not on the demo path the script uses.
The route now respects an explicitly empty box for samples too; the same test covers both paths, and
the verdict card shows the caveat beside the decision instead of two cards further down.

**Lesson:** a caveat string is a specification. If the UI claims a fallback, a test must assert it.

---

## Phase 8 — Documentation and verification

### L8.1 Generated vs written numbers

Every number in `docs/05` comes from `reports/metrics.json` / the CSV tables. The first draft of the
README quoted a `+2.0 pp` delta from an earlier run; regenerating the metrics gave `+2.22 pp`
(CI +0.56 to +4.44). The docs were corrected from the generated files, not the other way round. This
is the rule: `make evaluate` is the source of truth.

### L8.2 Test suite

✅ 25 tests, ~3 s once models are loaded. They encode the real failure modes:

* dataset schema, 1,797 rows, no split leakage, unique ids, class balance;
* note determinism, evidence levels, non-empty/unique notes;
* degradation determinism and size preservation;
* checkpoint loading and probability simplexes for all branches;
* temperature scaling preserves argmax;
* Grad-CAM shape/range and overlay;
* prediction API contract, upload path, degradation path;
* feedback persistence, validation, unknown prediction id.

### L8.3 Final verification run

```
$ ./.venv/bin/python -m pytest tests -q
25 passed in 2.84s

$ ./.venv/bin/python -m src.evaluate
test n=180  val n=180
...
wrote reports/metrics.json
wrote reports/metrics.md
```

### L8.4 Known loose ends

| Loose end | Status |
|---|---|
| `review/review_sheet.csv` not filled by a human | open — instrument exists, review pending |
| Ablation uses one seed | open — documented limitation |
| Feedback dashboard has only demo entries | open — needs real reviewers |
| `sample_grid.png` is an early artefact, not regenerated by `evaluate` | cosmetic; `dataset_gallery.png` is the maintained one |
| No pass/accept class | open — dataset limitation |
| Demo has no authentication | by design, localhost only |

---

## Phase 9 — PBL-II preparation and source verification

### L9.1 Does the Kaggle mirror contain the same data? ✅

Review question: "can we take the dataset from Kaggle?" Downloaded
`kaustubhdikshit/neu-surface-defect-database` (28.2 MB) anonymously with `kagglehub` and compared
it with the Hugging Face copy used for every result.

| Check | Result |
|---|---|
| Images on Kaggle | 1,800 (240 train / 60 validation per class), licence field **Unknown** |
| Images in common with the 1,797 benchmark | 1,797 |
| SHA-256 mismatches over those 1,797 | **0** |
| Extra Kaggle images | `patches_105` (byte-identical to `patches_101`), `scratches_247` (90° rotation of `scratches_232`), `pitted_surface_292` (2-px shift of `pitted_surface_171`) |
| Annotation differences | 3 files (`crazing_120`, `inclusion_62`, `patches_198`) each contain one duplicated `<object>`; parsed box sets are identical after verbatim dedupe |
| Rebuild `paired_dataset.csv` from the Kaggle copy | MD5 `5294c7f9f845a483cac7d137a52126a4` — **identical** to the published CSV |

**Decision:** Kaggle is a supported *acquisition* route (`--source kaggle`), not a new split. The
script restores the canonical 1,437 / 180 / 180 membership from the committed CSV and skips the
three duplicates. Training on Kaggle's `240 / 60` folders directly would change the test set and
invalidate every reported number; that is stated in `docs/11` and in the script docstring.

**What this buys:** if a reviewer cannot reach Hugging Face, the project still reproduces exactly.
It also proves the "1,797" is a de-duplication of the public 1,800, not a private subset.

### L9.2 Public image+text alternatives surveyed ⚠️

Checked whether a public dataset could replace the synthetic notes outright.

| Dataset | Why it was not swapped in |
|---|---|
| SteelDefectX | Best public steel image+text set (7,778 images, CC BY 4.0), but text is GPT-4o/template generated and its 25 categories do not map 1:1 to the six NEU-DET classes |
| IMDD-1M | 1.24 M image-text pairs, CC BY 4.0, but far too large for this hardware and much broader than steel strip |
| MMAD | Multiple-choice VQA, CC BY-NC-SA 4.0 — not free-form inspector notes |

**Decision:** keep NEU-DET + documented synthetic notes for comparability; add SteelDefectX only as
an *external validation* experiment in PBL-III/future work, never as a silent replacement. Swapping
datasets mid-project would invalidate PBL-I and make the "same test set" comparisons meaningless.

---

## Phase 10 — PBL-III demo and final packaging

### L10.1 A blind harness, because "held-out" needs a definition ✅

The demo gallery already serves the 180-image test split, but "unseen" is a claim an examiner can
push on. Built `scripts/blind_demo.py`, which draws a random subset **at scoring time**, hides the
labels until each prediction is made (`--hide-labels`), and runs the same `app.predict_payload` path
the browser uses. It skips the SQLite write so the feedback DB stays clean.

Two recorded draws (seed 11):

| Draw | Vision | Text | Fused |
|---|---:|---:|---:|
| clean, n = 30 | 0.933 | 0.933 | **1.000** |
| 25° rotation, n = 15 | 0.867 | 0.867 | **0.933** |

The clean draw is mutual correction: fusion fixed two vision errors and two text errors. The rotation
draw is outside the ±12° training augmentation; its one miss is a case where **both** branches were
wrong, which is the correct failure mode to show. ⚠️ n = 30 / 15 are demonstrations, not benchmarks:
one image is 3.3 / 6.7 pp, so the full test split remains the only quotable accuracy.

**Rejected design:** a separate inference implementation just for the demo. It would drift from the
app. Reusing `predict_payload` means the thing being scored is the thing being shipped.

### L10.2 Packaging the checkpoints ✅

Wrote the three documents that were missing, all from `metrics.json` rather than retyped numbers:

* `docs/12` — PBL-II: five-system benchmark, four studies, eight-row failure ledger, progress vs plan.
* `docs/13` — PBL-III: final results, held-out protocol, blind runs, 18-item deliverables checklist.
* `report/R21_final_report.md` — 9 sections, references, three appendices.
* `docs/14` — every rubric sub-criterion mapped to a file, plus the three trap questions.

⚠️ The report is Markdown because `pandoc`, `wkhtmltopdf`, `python-docx` and `markdown` are not
installed on this machine. Markdown is the source of truth; PDF/DOCX export is a manual step.

### L10.3 Final QA ✅

```
pytest tests -q                 25 passed
scripts.download_neu_det --check  1,797 images / 1,797 annotations / 6 classes
Kaggle rebuild                  paired_dataset.csv MD5 identical
link check (README + docs)      0 broken relative links
blind demo                      runs; score sheet written
```

The remaining gaps are the same three that have been open since PBL-I: real notes, multi-seed
ablation, and cross-plant validation. They are limitations, not unfinished packaging — and they are
the first three items of PBL-III/future work.

---

## Decision summary

| # | Decision | Alternatives rejected | Why |
|---|---|---|---|
| 1 | NEU-DET + synthetic notes | MVTec, DAGM, fully synthetic | real visual difficulty + a plausible text channel |
| 2 | Canonical split | re-split | comparability, test size already small |
| 3 | Template notes | LLM from the start | exact evidence control, no hallucinated labels, fully documented |
| 4 | ResNet-18 @160 | ViT, larger CNN, 224px | data size, speed, no measured gain |
| 5 | TF-IDF + LR | BERT/DistilBERT | tiny data, interpretability, typo robustness; transformer deferred |
| 6 | Five evidence levels | binary relevant/irrelevant | makes the modality interaction measurable |
| 7 | Robustness-aware late fusion | clean-only tuning, unconstrained degraded tuning | clean-only collapses; unconstrained harms clean |
| 8 | 1 pp no-harm tolerance | 0, 2 pp, cost-weighted | explicit, inspectable; sensitivity curve published |
| 9 | Seven degradations | one "noise" condition | separates global appearance changes from high-frequency corruption |
| 10 | Report early-fusion noise failure | hide it / drop early fusion | it is the most interesting architecture result |
| 11 | Keep gated variant, recommend weighted | report only the winner | honest comparison; gated does not dominate |
| 12 | Local Flask + SQLite | cloud deploy | no auth/secrets burden; feedback loop is the point |
| 13 | Load demo by path in tests | fight pytest imports | mirrors production invocation |
| 14 | Kaggle as a second acquisition route | replace HF / train on Kaggle’s 240/60 split | byte-identical verification; access resilience without changing the test set |
| 15 | Blind harness reuses `app.predict_payload` | separate scoring code | the thing scored is the thing shipped |

---

## What I would do differently

1. **Run the ablation with 3 seeds from the start.** One seed makes the 10% / 25% comparison
   uninterpretable beyond the endpoints.
2. **Build the challenge set before tuning late fusion.** I built it after, which forced a
   re-tuning cycle (clean-only → unconstrained → no-harm). The right order is: define deployment
   conditions, then tune.
3. **Write the datasheet while building the dataset.** Several facts (exact evidence mix per split,
   typo rate) had to be recomputed later from the CSV.
4. **Add a calibration check per branch before fusion.** The fused ECE being worse than vision was
   predictable from the text branch's NLL (0.354) and should have been anticipated.
5. **Use a held-out "real-ish" note set.** Even 100 hand-written notes in a different style would
   have exposed how much the text branch depends on the generator's vocabulary. That is the single
   biggest validity gap and the first task for PBL-II.
