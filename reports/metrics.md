# PBL-I Evaluation Results

Test split: **180 images**, 30 per class. Bootstrap CIs: 1,000 resamples.

## Clean test split

| Model | Accuracy | 95% CI | Macro-F1 | Delta acc vs vision | NLL | ECE |
|---|---|---|---|---|---|---|
| Vision only (ResNet-18) | 0.9778 | [0.956, 0.994] | 0.9777 | +0.0000 | 0.0908 | 0.0377 |
| Text only (TF-IDF + LR) | 0.9222 | [0.878, 0.961] | 0.9218 | -0.0556 | 0.3540 | 0.1290 |
| Early fusion (feature concat) | 1.0000 | [1.000, 1.000] | 1.0000 | +0.0222 | 0.0486 | 0.0468 |
| Late fusion (weighted) | 1.0000 | [1.000, 1.000] | 1.0000 | +0.0222 | 0.0935 | 0.0761 |
| Late fusion (confidence-gated) | 1.0000 | [1.000, 1.000] | 1.0000 | +0.0222 | 0.0745 | 0.0636 |

## Degradation challenge set

| Condition | Vision | Text | Early fusion | Late fusion | Gated late |
|---|---|---|---|---|---|
| clean | 0.978 | 0.922 | 1.000 | 1.000 | 1.000 |
| Motion / vibration blur | 0.611 | 0.922 | 0.861 | 0.772 | 0.783 |
| Sensor noise | 0.583 | 0.922 | 0.306 | 0.906 | 0.894 |
| Low contrast | 0.833 | 0.922 | 0.994 | 0.906 | 0.917 |
| Underexposed | 0.967 | 0.922 | 1.000 | 1.000 | 1.000 |
| JPEG artefacts | 0.978 | 0.922 | 1.000 | 0.994 | 0.994 |
| Low-resolution camera | 0.756 | 0.922 | 0.994 | 0.867 | 0.883 |
| Harsh combination | 0.456 | 0.922 | 0.744 | 0.856 | 0.833 |

## Per-class F1 (clean)

| model             |   Crazing |   Inclusion |   Patches |   Pitted surface |   Rolled-in scale |   Scratches |
|:------------------|----------:|------------:|----------:|-----------------:|------------------:|------------:|
| vision            |    1      |      0.9655 |    1      |           0.9492 |            0.9677 |      0.9836 |
| text              |    0.8621 |      0.9677 |    0.9123 |           0.9655 |            0.871  |      0.9524 |
| early_fusion      |    1      |      1      |    1      |           1      |            1      |      1      |
| late_fusion       |    1      |      1      |    1      |           1      |            1      |      1      |
| late_fusion_gated |    1      |      1      |    1      |           1      |            1      |      1      |

## Accuracy by note evidence level (clean)

| evidence_level   |   n |   vision |   text |   early_fusion |   late_fusion |   late_fusion_gated |
|:-----------------|----:|---------:|-------:|---------------:|--------------:|--------------------:|
| ambiguous        |  14 |   1      | 1      |              1 |             1 |                   1 |
| explicit         | 102 |   0.9608 | 1      |              1 |             1 |                   1 |
| misleading       |   7 |   1      | 0      |              1 |             1 |                   1 |
| none             |   9 |   1      | 0.2222 |              1 |             1 |                   1 |
| vague            |  48 |   1      | 1      |              1 |             1 |                   1 |

## Disagreement audit (clean)

- `vision_wrong_fusion_right`: 4
- `vision_right_fusion_wrong`: 0
- `both_wrong`: 0
- `both_right`: 176
- `gated_recovers_over_weighted`: 0

## Late fusion selection

- w_vision = **0.49**, w_text = **0.51**
- Temperature (vision) = 0.50, temperature (text) = 0.70
- Tuned on: clean-val, blur-val, noise-val, low_contrast-val, downscale-val, harsh-val
- Rule: clean macro-F1 within tolerance of clean optimum, then mean macro-F1 over clean+degraded val
