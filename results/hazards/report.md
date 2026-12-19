# Hazard detector: YOLO11n fine-tuned on 6 mobility hazards

ROD sidewalk dataset (MIT licence). Train 1,500 photos, validation 300, test 400, ROD's own split.

## Training

* 40 epochs run (limit 40, early stopping patience 10). Best epoch by validation mAP50-95: **39**, kept as `models/hazards.pt`.
* training loss 6.870 → 3.516; validation loss 13.995 → 5.079 (lowest at epoch 40).
* validation at the best epoch: mAP50 0.573, mAP50-95 0.381. I used it to choose, so I don't report it.

![](losses.png)

## Threshold, chosen on validation

Rule: highest F2 (recall counts double). Chosen: **conf 0.15** (validation P 0.514, R 0.631).

## Test set, run once

| | all 400 test photos | without the near-duplicates of training photos |
|---|---|---|
| photos | 400 | 353 |
| precision | **0.480** (95 % CI 0.427-0.533) | 0.449 |
| recall | **0.627** (95 % CI 0.576-0.672) | 0.596 |
| F1 | 0.544 | 0.512 |
| mAP50 (my code) | 0.548 | 0.529 |
| mAP50 / mAP50-95 (Ultralytics validator) | 0.564 / 0.375 | |

| class | test boxes | AP50 | precision | recall |
|---|---|---|---|---|
| stairs | 150 | 0.756 | 0.475 | 0.813 |
| pole | 20 | 0.504 | 0.500 | 0.500 |
| manhole | 133 | 0.172 | 0.241 | 0.383 |
| guard rail | 40 | 0.265 | 0.476 | 0.250 |
| crosswalk | 96 | 0.662 | 0.829 | 0.656 |
| traffic cone | 57 | 0.931 | 0.887 | 0.965 |

![](per_class.png)

![](samples.jpg)

CPU time: 0.037 s per photo at 512 px.

## Overfitting, on purpose

Same model, 100 training photos, no augmentation, 60 epochs, no early stopping.

* training loss 10.397 → 1.127
* validation loss lowest at epoch 50 (11.048), 11.158 at the end
* best validation mAP50 0.087 (epoch 44), against 0.592 for the full run

![](overfit_demo.png)
