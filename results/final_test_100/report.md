# Evaluation report: 100 COCO val2017 images

YOLO `yolo11s.pt` (conf 0.4), depth `depth-anything-v2-small` (compared with `dpt-hybrid-midas`), language `template`, CPU.

## Detection vs COCO ground truth (IoU >= 0.5)

| conf | precision | recall | F1 |
|---|---|---|---|
| 0.1 | 0.534 | 0.685 | 0.600 |
| 0.2 | 0.658 | 0.623 | 0.640 |
| 0.25 | 0.707 | 0.604 | 0.651 |
| 0.3 | 0.739 | 0.576 | 0.647 |
| 0.35 | 0.790 | 0.543 | 0.643 |
| 0.4 **(used)** | 0.819 | 0.519 | 0.636 |
| 0.5 | 0.861 | 0.472 | 0.610 |
| 0.6 | 0.899 | 0.420 | 0.572 |
| 0.7 | 0.927 | 0.352 | 0.510 |

Approximate mAP@0.5 over all classes: **0.647** (934 ground-truth objects).

Recall on objects covering at least 1% of the image (what a listener cares about): **0.6923**. My recall over all objects comes out lower because COCO also labels tiny background objects.

Best / worst classes (AP50, classes with >= 5 instances): tie 0.99, tv 0.97, cat 0.95, bird 0.88, keyboard 0.88 ... kite 0.32, spoon 0.32, book 0.31, bicycle 0.27, handbag 0.16

## Position

Clock-sector agreement with the ground-truth box: **0.9711** over 485 matched objects.

## Depth (no ground truth in COCO, so agreement and sanity checks)

* Spearman rank correlation of object nearness, depth-anything-v2-small vs dpt-hybrid-midas: mean **0.8479** (n=91 images)
* Pairwise near/far order agreement between the two models: **0.8942**
* Spearman(nearness, box bottom y) = 0.5511 (positive = objects lower in the frame are predicted nearer, the ground-plane cue)
* Distance bands assigned: {'very close': 93, 'close': 142, 'middle distance': 145, 'far': 176}

## Description grounding

| metric | grounded pipeline | free-form VLM |
|---|---|---|
| CHAIR-i vs detections | 0.0 | - |
| CHAIR-i vs COCO ground truth | 0.045 | None |
| CHAIR-s vs COCO ground truth | 0.12 | None |
| Coverage of detected objects | 0.887 | None |
| Rate of numeric distances | 0.0 | None |
| Words per description | 25.09 | None |
| Guardrail rewrites | 0.0 | - |

Description errors (fell back to rules): 0

Images with at least one 'possible obstacle': 43%

## Latency per stage (seconds, after warm-up)

| stage | mean | p50 | p95 |
|---|---|---|---|
| detection | 0.531 | 0.511 | 0.809 |
| depth | 1.242 | 1.197 | 1.874 |
| fusion | 0.001 | 0.001 | 0.001 |
| ocr | 0.461 | 0.420 | 0.697 |
| llm | 0.000 | 0.000 | 0.000 |
| total | 2.235 | 2.186 | 2.997 |
