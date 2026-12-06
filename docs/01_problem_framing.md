# 01 · Problem Framing (FP-I)

## 1. Domain context

Hot-rolled steel strip is inspected for surface defects before it is shipped or processed further.
Two signals are available at the inspection station:

1. **A camera image** of the strip surface (NEU-DET: 200×200 grayscale, six defect families).
2. **A short free-text note** written by the inspector: what they saw, where, how severe, and what
   they did about it.

In practice these signals are used separately. The camera feeds an automatic defect classifier; the
note goes into a logbook and is read by a human later, if at all. That wastes information: the note
often says *"dark elongated inclusion, centre of strip"* while the camera is blurred, and the image
often shows *scratches* while the note says *"possible crazing"*.

## 2. Problem statement

> Given a surface image **x** and an inspection note **t**, predict the defect family
> **y ∈ {crazing, inclusion, patches, pitted surface, rolled-in scale, scratches}** and a
> disposition, and determine whether fusing **x** and **t** is better than using either alone.

The interesting part is not "can a CNN classify NEU-DET" — that is close to solved on clean images.
The interesting parts are:

* **Complementarity:** when does the note carry information the image does not?
* **Robustness:** what happens when the camera degrades but the note stays intact?
* **Label efficiency:** can the note compensate when few labelled images are available?
* **Trust:** can a human see *why* the fused model decided, and correct it?

## 3. Research questions

| ID | Question | Where it is answered |
|---|---|---|
| **RQ1** | Can a late-fusion model combine a CNN and a text model without hurting clean accuracy? | `docs/05`, clean test table |
| **RQ2** | Does fusion help when the image degrades but the note is unchanged? | `docs/05`, challenge table |
| **RQ3** | Which fusion architecture (early feature concat vs late decision blend) is more robust? | `docs/05`, degradation results |
| **RQ4** | Does the note compensate for scarce image labels? | `docs/05`, low-data ablation |
| **RQ5** | Is the fused model calibrated and explainable enough for a human-in-the-loop demo? | `docs/05` calibration + `app/` |

## 4. Hypotheses

| ID | Hypothesis | Outcome in PBL-I |
|---|---|---|
| **H1** | On clean data, fusion ≥ vision-only, but the gain is small because vision is near-saturated. | **Supported.** +2.2 pp (97.8 → 100), paired 95% CI [+0.6, +4.4] pp. |
| **H2** | Under image degradation, late fusion beats vision-only by a large margin. | **Supported.** +40 pp under harsh degradation (45.6 → 85.6). |
| **H3** | Early fusion is less robust than late fusion when one modality is corrupted. | **Supported for sensor noise** (early 30.6 vs late 90.6). Not universal: early wins on low contrast, JPEG and low resolution. |
| **H4** | With few labelled images, the note closes part of the gap. | **Supported.** At 10% of training images, late fusion reaches 83.9% under harsh degradation vs 44.4% for vision-only. |

Hypothesis **H3** is deliberately written as a comparison, not a preference. The data forced a
nuanced answer, which is a better result than a tidy one.

## 5. Scope

**In scope (PBL-I)**

* Public NEU-DET images with the canonical 1437/180/180 split.
* A documented synthetic-note generator with controlled evidence levels.
* Four systems: vision-only, text-only, early fusion, late fusion (+ a gated variant).
* Clean test evaluation, a seven-condition degradation challenge, and a 10%/25%/100% low-data
  ablation.
* A local Flask demo with Grad-CAM, per-branch probabilities and a feedback database.
* Tests, reproducibility scripts, datasheet, methodology, results and logbook.

**Out of scope (deferred to PBL-II)**

* Real inspector notes (privacy, availability) and LLM-paraphrased notes.
* Defect-free "pass" class and full accept/reject economics.
* Pixel-level segmentation or bounding-box prediction.
* Production deployment, authentication, multi-tenant storage.
* Transformer text encoders (planned, see `docs/08_future_work.md`).
* Online learning from feedback (the database is the foundation, not the loop).

## 6. Success criteria

| Level | Criterion | Status |
|---|---|---|
| Minimum | Paired dataset built, validated, documented | Done (1,797 rows, 0 leakage, 0 duplicates) |
| Minimum | At least two working baselines with test numbers | Done (4 systems + gated) |
| Minimum | Reproducible commands + tests | Done (`Makefile`, 25 tests) |
| Target | Demonstrate a regime where fusion clearly wins | Done (harsh degradation, low data) |
| Target | Explainability + user feedback | Done (Grad-CAM, TF-IDF contributions, SQLite feedback) |
| Stretch | Calibrated probabilities and uncertainty reporting | Partly (temperature scaling, ECE, confidence) |

## 7. Stakeholders and decision policy

| Stakeholder | What they need | How the project serves it |
|---|---|---|
| Line inspector | A second opinion, not a replacement | Fused prediction + per-branch view + correction form |
| Quality engineer | Consistent disposition | Explicit policy mapping (scrap / rework / hold) |
| Data scientist | Auditable pipeline | Seed-controlled data, config, tests, logbook |
| Course assessor | Evidence of research process | Logbook, framing, methodology, results, viva guide |

**Disposition policy (illustrative, not source ground truth):**

| Defect | Disposition | Rationale |
|---|---|---|
| Crazing | scrap | surface cracking network, not repairable by rework |
| Inclusion | scrap | embedded foreign material |
| Patches | rework | oxide/scale discolouration can be conditioned |
| Pitted surface | scrap | material removed, cannot be restored |
| Rolled-in scale | rework | surface conditioning can remove it |
| Scratches | hold for review | severity-dependent; human decides |

This mapping is a *design choice* used to make the demo actionable. It is documented, isolated in
`src/config.py`, and never presented as labelled ground truth.

## 8. Risks, ethics and mitigations

| Risk | Why it matters | Mitigation in PBL-I |
|---|---|---|
| Automation bias | Inspector over-trusts a confident model | Show per-branch disagreement and calibrated confidence; require human disposition |
| False confidence | Softmax confidence ≠ correctness | Temperature scaling + ECE reporting; demo shows confidence, not certainty |
| Synthetic notes | Model learns generator quirks | Documented generator, evidence-level breakdown, PBL-II plan for real notes |
| Small test set | 100% may be luck | Bootstrap CIs, degradation study, low-data study, error audit |
| Dataset bias | One plant, one material | Datasheet limitations, no claim of generalisation |
| Feedback privacy | Comments may contain names | Demo is localhost-only; no personal data requested; DB git-ignored |

## 9. Why this is a multi-modal project, not "CNN + a keyword feature"

A trivial version would append a one-hot encoding of the note's class keyword. That would not test
fusion; it would leak the label. This project instead:

* generates notes with **five evidence levels**, including misleading and absent evidence;
* keeps the note **independent of the image model** (no label leakage into features);
* evaluates **where the modalities disagree** (the disagreement audit);
* studies **degradation and label scarcity**, the regimes where modality complementarity matters;
* exposes **both branches separately** so a human can audit the fusion.

That design is what makes the negative results (clean-data saturation, early-fusion brittleness)
meaningful rather than embarrassing.
