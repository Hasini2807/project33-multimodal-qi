# 02 · Data and Tooling (FP-II)

This document is the "how was it built" record: environment, acquisition, commands, runtimes,
artefacts and the engineering problems that had to be solved.

## 1. Environment

| Item | Value |
|---|---|
| Machine | Apple Silicon macOS (MPS backend) |
| Python | 3.9.13 |
| PyTorch / torchvision | 2.2.2 / 0.17.2 |
| scikit-learn | 1.6.1 |
| pandas / NumPy | 2.3.3 / 1.26.4 |
| Flask | 3.1.3 |
| Image size used by models | 160×160 (source 200×200) |
| Batch size | 32, `num_workers=0` |
| Seed | 2026 everywhere (`src/config.py`) |

`requirements.txt` pins the exact versions used. The code also runs on CPU; MPS is a convenience,
not a requirement.

### Why `num_workers=0`?

The macOS MPS backend and forked DataLoader workers can deadlock or duplicate memory. With 1,437
images the loading cost is negligible, so single-process loading is the safer choice. On Linux/CUDA
you can raise it in `src/config.py`.

## 2. Dataset acquisition

NEU-DET (Northeastern University Hot-Rolled Steel Strip Surface Defects) is downloaded from the
corrected Hugging Face mirror:

<https://huggingface.co/datasets/KeenForgeAI/NEU-DET-corrected>

The mirror supplies:

* 1,797 JPEG images, 200×200, six classes;
* 1,797 VOC-style XML annotations with defect bounding boxes;
* the canonical `train.txt` / `val.txt` / `test.txt` splits (1437 / 180 / 180).

`scripts/download_neu_det.py` handles download and verification (Hugging Face by default,
`--source kaggle` for the Kaggle mirror); `src/neu_det.py` handles split parsing, class-name
mapping (`rolled-in_scale` → `rolled_in_scale`) and bounding-box union. The splits are **not**
re-shuffled: using the public split keeps the numbers comparable with other work on the same
mirror.

Checks performed after download (`data/processed/dataset_stats.json`):

| Check | Result |
|---|---|
| Images found and readable | 1,797 / 1,797 |
| Wrong size | 0 |
| Exact duplicate images (MD5) | 0 groups |
| Sources in more than one split | 0 |
| Missing values in paired CSV | 0 |
| Empty notes | 0 |
| Duplicate notes | 0 |

## 3. Commands and measured runtimes

All commands run from `project33_multimodal_qi/`.

| Command | What it does | Measured time |
|---|---|---|
| `python -m src.build_dataset` | parse NEU-DET, generate notes, validate, write CSVs/figures/review sheet | ~35 s |
| `python -m scripts.train_all --force` | train ResNet-18, text model, early fusion, tune late fusion | ~8 min |
| `python -m scripts.train_all` | reuse checkpoints, refit late fusion on clean + degraded val | ~60 s |
| `python -m src.evaluate` | clean + 7 challenge conditions, bootstrap, figures, tables | ~3 min |
| `python -m scripts.run_ablation` | two extra trainings at 10% / 25% + evaluation | ~8 min |
| `python -m pytest tests -q` | 25 tests | ~3 s (models cached) |
| `python app/app.py` | demo server | first request ~3 s model load |

Training is faster than expected because the dataset is small and 160×160 is cheap: ResNet-18 runs
at ~18 s/epoch on MPS and early-stops after 7 epochs (best validation epoch = 1).

## 4. Artefact inventory

| Artefact | Produced by | Notes |
|---|---|---|
| `data/processed/paired_dataset.csv` | `src/build_dataset.py` | 1,797 rows, 16 columns |
| `data/processed/{train,val,test}.csv` | same | canonical split, with notes |
| `data/processed/dataset_stats.json` | same | auditable counts + validation |
| `data/processed/dataset_manifest.json` | same | provenance + MD5 of CSV |
| `reports/figures/dataset_gallery.png` | same | image + note sanity check |
| `review/review_sheet.csv` | same | 60 stratified notes for human review |
| `models/vision_resnet18.pt` | `scripts/train_all.py` | 44.8 MB |
| `models/text_vectorizer.joblib`, `text_logreg.joblib` | same | word + char TF-IDF, LR |
| `models/early_fusion.pt` | same | ResNet-18 + text MLP |
| `models/late_fusion.json` | same | temperatures, weights, tuning curve |
| `models/*_history.json` | same | per-epoch loss/accuracy/F1 |
| `data/challenge/{kind}/*.png` | `src/challenge.py` | deterministic degraded copies |
| `reports/metrics.json` / `metrics.md` | `src/evaluate.py` | all headline numbers |
| `reports/tables/*.csv` | same | report appendix tables |
| `reports/tables/ablation_lowdata.csv` | `scripts/run_ablation.py` | 10/25/100% study |
| `app/demo_feedback.db` | `app/app.py` | predictions + reviewer feedback |

## 5. Reproducibility rules

1. **One seed** (`2026`) is threaded through dataset generation, training, bootstrap resampling and
   the ablation. Changing it changes the numbers, which is expected.
2. **Notes are a pure function** of `(sample_id, seed, generator version)`. Re-running
   `build_dataset` reproduces the CSV; `dataset_manifest.json` stores its MD5.
3. **Degradations are a pure function** of `(sample_id, kind, challenge version)`, so reviewers can
   rebuild the exact challenge images.
4. **The test split is never used for tuning.** Late-fusion weights and temperatures use validation
   data only. The challenge and ablation studies are evaluation-only.
5. **All hyperparameters and paths** live in `src/config.py`; no magic numbers inside scripts.
6. **Every reported number** can be regenerated with `make evaluate`; `reports/metrics.md` is
   generated, not typed.

## 6. Engineering problems and how they were solved

| Problem | Symptom | Fix |
|---|---|---|
| NEU-DET mirror filenames use `rolled-in_scale` | class lookup failed | normalise to `rolled_in_scale` in `src/neu_det.py` |
| Duplicate generated notes | 35 duplicates after v1.0 templates | expanded template/style combinations; validation now asserts 0 |
| Nonsense `none`-evidence notes ("No remarks … centre of strip") | note mentioned a location with no observation | separate template branch for absent evidence |
| Misleading notes could say "possible pass" | contradictory label | exclude `pass` from the misleading pool |
| Class-action mismatch in notes | patches note said "scrap" | actions keyed by the disposition policy, not by class name |
| Vision model saturated on clean validation | late fusion picked `w_vision = 1.0` | robustness-aware tuning on clean + degraded validation (see methodology) |
| Early fusion collapsed on sensor noise | 30.6% test accuracy | reported as a finding; late fusion is the robust default |
| Grad-CAM crashed in the demo | `cannot register a hook on a tensor that doesn't require grad` | enable capture only during `generate()` and only if `output.requires_grad` |
| `pytest` imported `app/app.py` as the `app` module | `ModuleNotFoundError: app.app` | load the demo by file path in `tests/conftest.py`; add `app/__init__.py` |
| sklearn `multi_class` deprecation | noisy training logs | removed; multinomial is the default in 1.6 |
| Matplotlib font cache on first run | slow first figure | one-off cost, documented |

## 7. Configuration surface

Everything a reviewer might tune is in `src/config.py`:

* paths (`DATA_RAW`, `MODELS`, `REPORTS`, …);
* class order and pretty names;
* disposition policy;
* seed, image size, batch size, epochs, learning rates;
* TF-IDF feature caps and the `C` grid;
* artefact filenames.

Generator-specific knobs (evidence mix, templates, vocabulary) are in `src/notes.py`; degradation
definitions are in `src/challenge.py`. Fusion hyperparameters are learned, not hard-coded, and
written to `models/late_fusion.json`.

## 8. Cost and resource notes

* The whole PBL-I fits in well under 1 GB of model artefacts (vision 45 MB, early fusion 52 MB,
  text models < 1 MB).
* Training is CPU/MPS-friendly; no GPU cluster is needed.
* Evaluation regenerates ~1,260 challenge images; they are regenerable and git-ignored.
* The demo loads all models into memory once and is single-process; a production version would
  serve models from a dedicated inference service.

## 9. What a reviewer should run first

```bash
make test          # fastest confidence check
make evaluate      # regenerates every headline number
make demo          # inspect, degrade an image, leave feedback
```

If you only have five minutes, open `reports/metrics.md` and the three figures
`challenge_robustness.png`, `late_fusion_weight.png`, `ablation_lowdata.png`.
