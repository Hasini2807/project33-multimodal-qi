# 03 · Dataset Datasheet

**Dataset name:** NEU-DET paired with synthetic inspection notes
**Version:** `template-v1.0` (notes), NEU-DET corrected mirror (images)
**File:** `data/processed/paired_dataset.csv`
**Rows:** 1,797 (one row = one image + one note + one label)
**MD5 of CSV:** `5294c7f9f845a483cac7d137a52126a4`
**Built by:** `python -m src.build_dataset`
**Seed:** 2026

This datasheet follows the spirit of *Datasheets for Datasets* (Gebru et al., 2021): it states what
the data is, how it was created, what it can and cannot support, and where the labels come from.

---

## 1. Motivation

The project studies whether an image and a short human note are **complementary** signals for
surface-defect classification. Public datasets provide images, but almost none provide the
inspector's free-text note. Rather than pretend real notes exist, this project keeps the images real
and **synthesises notes under controlled conditions**, then documents the generator completely.

The questions the dataset must support:

1. Does fusing note + image beat either alone?
2. What happens when the image degrades but the note does not?
3. What happens when the note is vague, ambiguous, misleading, or absent?
4. Does the note help when only a fraction of the images are labelled?

Those questions require **controlled evidence strength**, which is why a template generator was
chosen over an LLM. Every note is traceable to a template and slots; there are no hallucinated
labels.

---

## 2. Composition

### 2.1 Images

| Property | Value |
|---|---|
| Source | NEU-DET (Northeastern University Hot-Rolled Steel Strip Surface Defects) |
| Mirror used | `KeenForgeAI/NEU-DET-corrected` on Hugging Face (DOI `10.57967/hf/10536`) |
| Original paper | Song & Yan (2013); see also He et al. (2020) |
| How to re-download | `python -m scripts.download_neu_det` (`--check` to verify only) |
| Public-source details | [`docs/11_public_datasets.md`](11_public_datasets.md) |
| Images | 1,797 JPEG, 200×200, 3-channel (originally grayscale) |
| Classes | 6 defect families |
| Annotation | VOC-style XML with defect bounding boxes |
| Split | canonical 1,437 / 180 / 180 |

| Class | Train | Val | Test | Total |
|---|---:|---:|---:|---:|
| Crazing | 240 | 30 | 30 | 300 |
| Inclusion | 240 | 30 | 30 | 300 |
| Patches | 239 | 30 | 30 | 299 |
| Pitted surface | 239 | 30 | 30 | 299 |
| Rolled-in scale | 240 | 30 | 30 | 300 |
| Scratches | 239 | 30 | 30 | 299 |
| **Total** | **1,437** | **180** | **180** | **1,797** |

The corrected mirror adds this seeded, class-stratified split; the original NEU-DET release does not
ship a train/val/test split. We keep the mirror's split unchanged so the numbers are comparable with
other work on the same mirror, and because the test split is small enough that any re-split would be
unstable.

### 2.2 Notes

Each note is generated from the row's `sample_id`, defect class and bounding box, with a fixed
evidence level. Length and surface form vary deliberately.

| Property | Value |
|---|---|
| Generator | `template-v1.0` (`src/notes.py`) |
| Determinism | pure function of `(sample_id, class, bbox, seed)` |
| Mean length | 18.06 words (median 18, min 4, max 33) |
| Styles | `terse`, `logbook`, `verbose`, `chatty` |
| Typo rate | 13.3% of notes contain at least one injected typo |
| Duplicate notes | 0 |
| Empty notes | 0 |

#### Evidence levels

| Level | Count | Share | What it does | Example |
|---|---:|---:|---|---|
| `explicit` | 1,102 | 61.3% | names the defect family unambiguously | "Irregular oxide patch centre of the strip. flagged for rework." |
| `vague` | 339 | 18.9% | hints at a surface problem without naming the family | "Surface discolouration near centre of the strip — flagged for rework." |
| `ambiguous` | 168 | 9.3% | phrase overlaps two visually similar families | "Dark spot, ?inclusion vs pit centre of the strip." |
| `misleading` | 108 | 6.0% | names a *different* family (human error) | "cannot rule out fine parallel scratches centre of the strip" (true class: crazing) |
| `none` | 80 | 4.5% | routine log line, no defect information | "Shift log only; 21:39, Line 1, Inspector P. Das, Coil C-4542." |

The mix is **not uniform by split** because it is assigned deterministically per sample, and the
splits are the corrected mirror's seeded splits:

| Split | explicit | vague | ambiguous | misleading | none |
|---|---:|---:|---:|---:|---:|
| train (1,437) | 883 | 267 | 140 | 89 | 58 |
| val (180) | 117 | 24 | 14 | 12 | 13 |
| test (180) | 102 | 48 | 14 | 7 | 9 |

This is a deliberate, disclosed imbalance. It means the test split has relatively more `vague`
notes (48/180 = 26.7%) than training (18.6%), which makes the test set slightly *harder* for the
text branch than training. That is a conservative bias, but it is a bias and should be reported.

#### How a note is built

```
header (optional)  +  observation phrase  +  location  +  action  +  footer (optional)
```

* **Observation phrase** is drawn from a class-specific pool at the assigned evidence level.
  - `explicit`: "dense hairline crack network", "foreign particle rolled into the surface", …
  - `vague`: "surface discolouration", "surface contamination", "small embedded contamination", …
  - `ambiguous`: "dark spot, ?inclusion vs pit", "?scale vs oxide patch", "?scratch vs crazing", …
  - `misleading`: observation phrase from a *different* class (never `pass`, which NEU-DET lacks).
  - `none`: no observation phrase at all; only a log header/footer.
* **Location** is drawn from `centre of the strip`, `operator-side third`, `drive-side third`, with
  entry/mid/exit variants.
* **Action** is keyed by the **disposition policy**, not the class name, so a `patches` note always
  says "rework" and a `scratches` note says "kept aside for re-inspection". This prevents the
  contradiction bug where a note named a class but recommended the wrong action.
* **Surface noise** is injected on top: abbreviations (`viual`, `centtre`, `striip`), truncation
  (`Line…`), header/footer variation, and occasional missing spaces. Character n-grams in the text
  model are what make these survivable.

#### Disposition (illustrative policy, *not* source ground truth)

| Defect | Disposition | Count |
|---|---|---:|
| Crazing | `scrap` | 300 |
| Inclusion | `scrap` | 300 |
| Pitted surface | `scrap` | 299 |
| Patches | `rework` | 299 |
| Rolled-in scale | `rework` | 300 |
| Scratches | `hold_for_review` | 299 |
| **Total** | | **1,797** |

The mapping lives in `src/config.py` and is used only to make the demo actionable. NEU-DET contains
**only defective strip**, so there is no `pass`/`accept` class in the data. The classifier never
predicts "accept"; the disposition is a downstream policy on top of a defect prediction.

---

## 3. Schema

| Column | Type | Meaning |
|---|---|---|
| `sample_id` | string | stable id, e.g. `crazing_101` |
| `image_path` | string | path relative to project root |
| `source_id` | string | original NEU-DET file stem (used for leakage checks) |
| `split` | `train`/`val`/`test` | canonical split |
| `label` | int 0–5 | class id (alphabetical) |
| `defect_class` | string | class name |
| `disposition` | string | `scrap` / `rework` / `hold_for_review` |
| `note_text` | string | synthetic inspector note |
| `evidence_level` | string | `explicit`/`vague`/`ambiguous`/`misleading`/`none` |
| `note_style` | string | `terse`/`logbook`/`verbose`/`chatty` |
| `has_typo` | 0/1 | whether a typo was injected |
| `n_words` | int | whitespace token count |
| `bbox_json` | JSON string | `[x_min, y_min, x_max, y_max]` union of boxes |
| `generator` | string | `template-v1.0` |
| `human_reviewed` | 0/1 | whether a human has reviewed the note |
| `review_status` | string | `pending` / `accepted` / `edited` |

`human_reviewed` is 0 for all rows in PBL-I. A 60-note stratified review sheet exists at
`review/review_sheet.csv`; it is the instrument for the human-review step, not a completed review.

---

## 4. Collection and construction process

1. **Download** NEU-DET via `scripts/download_neu_det.py` (cached in `data/raw/neu_det`; Kaggle
   mirror supported with `--source kaggle`).
2. **Parse** `ImageSets/{train,val,test}.txt`; normalise `rolled-in_scale` → `rolled_in_scale`.
3. **Union bounding boxes** from the XML annotations (some images have several defects of the same
   class).
4. **Generate one note per image** with the template generator, seeded by `sample_id`.
5. **Validate** the result (below) and write `paired_dataset.csv`, split CSVs, stats and manifest.
6. **Render** a gallery (`reports/figures/dataset_gallery.png`) and the review sheet.

Nothing is scraped at runtime, no personal data is collected, and no image is modified in the
paired dataset. The degradation challenge set is generated separately and is not part of the paired
dataset.

---

## 5. Validation performed

Recorded in `data/processed/dataset_stats.json`:

| Check | Result |
|---|---|
| Images readable and 200×200 | 1,797 / 1,797 |
| Unreadable or wrong size | 0 |
| Sources appearing in more than one split | 0 |
| Exact duplicate images (MD5) | 0 groups |
| Missing values (any column) | 0 |
| Empty notes | 0 |
| Duplicate notes | 0 |
| Class balance within test | 30 per class |
| Note word count in range | 4–33 |

These checks are also enforced by `tests/test_dataset.py`, so a future regeneration cannot silently
break them.

---

## 6. Uses

**Intended**

* Benchmarking early vs late fusion for image + short text.
* Studying robustness to image degradation with unchanged text.
* Studying label efficiency (10% / 25% / 100% of images).
* Teaching multi-modal ML, calibration, explainability and human-in-the-loop evaluation.
* A local demo with human feedback.

**Not intended**

* Claiming state-of-the-art NEU-DET accuracy (the test split is 180 images).
* Production quality control. The notes are synthetic and the disposition policy is illustrative.
* Clinical, safety-critical or financial decisions.
* Inferring anything about individual inspectors (notes are generated, not real).

---

## 7. Distribution and licensing

* **Images:** NEU-DET, redistributed via the `KeenForgeAI/NEU-DET-corrected` mirror. The mirror's
  modifications are CC BY 4.0; the licence of the underlying images is unstated upstream, so this
  project uses them for research only. Full licence position, DOI and citations:
  [`docs/11_public_datasets.md`](11_public_datasets.md).
* **Notes:** synthetic, generated by this project; the generator and this datasheet are the
  documentation.
* **Code:** project code is original; pretrained ResNet-18 weights come from torchvision
  (ImageNet), under their own licence.
* **Raw images and challenge images are git-ignored** and regenerate from the download script, so
  the repository does not redistribute the source dataset.

---

## 8. Limitations and biases

1. **Synthetic language.** The text branch learns the generator's vocabulary and template
   structure. Real inspector notes will be longer, messier, and use plant-specific shorthand.
   PBL-II must replace this with real or LLM-paraphrased notes.
2. **One material, one plant.** NEU-DET is hot-rolled steel from one source. Nothing here supports
   generalisation to other materials or cameras.
3. **No defect-free class.** The model cannot say "accept"; every image is defective by
   construction. A real inspection system needs a pass class and cost-sensitive thresholds.
4. **Evidence mix is not uniform across splits.** The test split is slightly harder for the text
   branch (more `vague`). This is disclosed and conservative, but it is a distribution difference.
5. **Misleading notes are generated by swapping the class.** Real human errors are subtler (e.g.
   confusing two visually similar classes because of lighting), so the `misleading` set is a
   stress test, not a model of human error.
6. **Small test split.** 180 images, 30 per class. Confidence intervals are wide; the 100% clean
   scores are not evidence of a solved problem.
7. **Bounding boxes are not used as model input.** They are retained for provenance and future
   segmentation work only.

---

## 9. Ethical considerations

* **No personal data.** Notes are generated; inspector names in notes are synthetic.
* **No human subjects.** No review or annotation was performed on people.
* **Automation bias.** The demo deliberately shows per-branch disagreement, calibrated confidence
  and a correction form so a human is not asked to trust a single number.
* **Feedback database.** `app/demo_feedback.db` is local, git-ignored, and contains no account
  identifiers. Do not expose the demo publicly as-is.

---

## 10. Maintenance

| Task | Command |
|---|---|
| Rebuild the paired dataset | `python -m src.build_dataset` |
| Regenerate challenge images | `python -m src.evaluate` (or `src.challenge.build_challenge_set`) |
| Verify dataset contract | `python -m pytest tests/test_dataset.py -q` |
| Review 60 notes | open `review/review_sheet.csv`, fill `human_reviewed` / `review_status` |

If the generator changes, bump `GENERATOR_VERSION` in `src/notes.py`, rebuild, and update the MD5 in
this datasheet.
