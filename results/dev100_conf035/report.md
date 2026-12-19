# Evaluation report: 100 COCO val2017 images

YOLO `yolo11s.pt` (conf 0.35), depth `depth-anything-v2-small` (compared with `dpt-hybrid-midas`), language `template`, CPU.

## Detection vs COCO ground truth (IoU >= 0.5)

| conf | precision | recall | F1 |
|---|---|---|---|
| 0.1 | 0.541 | 0.657 | 0.594 |
| 0.2 | 0.671 | 0.598 | 0.632 |
| 0.25 | 0.716 | 0.578 | 0.640 |
| 0.3 | 0.763 | 0.556 | 0.643 |
| 0.35 **(used)** | 0.803 | 0.527 | 0.636 |
| 0.4 | 0.823 | 0.507 | 0.627 |
| 0.5 | 0.845 | 0.439 | 0.578 |
| 0.6 | 0.888 | 0.374 | 0.526 |
| 0.7 | 0.933 | 0.313 | 0.469 |

Approximate mAP@0.5 over all classes: **0.585** (1064 ground-truth objects).

Recall on objects covering at least 1% of the image (what a listener cares about): **0.7231**. Overall recall is lower because COCO also labels tiny background objects.

Best / worst classes (AP50, classes with >= 5 instances): microwave 1.00, donut 1.00, horse 1.00, hot dog 1.00, cat 1.00 ... traffic light 0.23, bench 0.20, broccoli 0.18, cake 0.17, spoon 0.06

## Position

Clock-sector agreement with the ground-truth box: **0.9679** over 561 matched objects.

## Depth (no ground truth in COCO, so agreement and sanity checks)

* Spearman rank correlation of object nearness, depth-anything-v2-small vs dpt-hybrid-midas: mean **0.822** (n=94 images)
* Pairwise near/far order agreement between the two models: **0.8831**
* Spearman(nearness, box bottom y) = 0.5894 (positive = objects lower in the frame are predicted nearer, the ground-plane cue)
* Distance bands assigned: {'very close': 142, 'close': 171, 'middle distance': 154, 'far': 217}

## Description grounding

| metric | grounded pipeline | free-form VLM |
|---|---|---|
| CHAIR-i vs detections | 0.0 | - |
| CHAIR-i vs COCO ground truth | 0.0558 | None |
| CHAIR-s vs COCO ground truth | 0.13 | None |
| Coverage of detected objects | 0.8383 | None |
| Rate of numeric distances | 0.0 | None |
| Words per description | 26.58 | None |
| Guardrail rewrites | 0.0 | - |

Description errors (fell back to rules): 0

Images with at least one 'possible obstacle': 45%

## Latency per stage (seconds, after warm-up)

| stage | mean | p50 | p95 |
|---|---|---|---|
| detection | 0.138 | 0.134 | 0.184 |
| depth | 0.566 | 0.420 | 0.892 |
| fusion | 0.001 | 0.001 | 0.001 |
| ocr | 0.161 | 0.146 | 0.254 |
| llm | 0.000 | 0.000 | 0.000 |
| total | 0.866 | 0.741 | 1.249 |
