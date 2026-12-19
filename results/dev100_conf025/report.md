# Evaluation report: 100 COCO val2017 images

YOLO `yolo11s.pt` (conf 0.25), depth `depth-anything-v2-small` (compared with `dpt-hybrid-midas`), language `template`, CPU.

## Detection vs COCO ground truth (IoU >= 0.5)

| conf | precision | recall | F1 |
|---|---|---|---|
| 0.1 | 0.559 | 0.650 | 0.601 |
| 0.2 | 0.677 | 0.594 | 0.633 |
| 0.25 **(used)** | 0.722 | 0.575 | 0.640 |
| 0.3 | 0.767 | 0.553 | 0.642 |
| 0.35 | 0.805 | 0.524 | 0.635 |
| 0.4 | 0.823 | 0.503 | 0.624 |
| 0.5 | 0.845 | 0.436 | 0.575 |
| 0.6 | 0.890 | 0.372 | 0.525 |
| 0.7 | 0.932 | 0.311 | 0.467 |

Approximate mAP@0.5 over all classes: **0.578** (1064 ground-truth objects).

Recall on objects covering at least 1% of the image (what a listener cares about): **0.7541**. My recall over all objects comes out lower because COCO also labels tiny background objects.

Best / worst classes (AP50, classes with >= 5 instances): microwave 1.00, donut 1.00, horse 1.00, hot dog 1.00, cat 1.00 ... traffic light 0.25, broccoli 0.22, bench 0.18, cake 0.17, spoon 0.06

## Position

Clock-sector agreement with the ground-truth box: **0.969** over 612 matched objects.

## Depth (no ground truth in COCO, so agreement and sanity checks)

* Spearman rank correlation of object nearness, depth-anything-v2-small vs dpt-hybrid-midas: mean **0.838** (n=97 images)
* Pairwise near/far order agreement between the two models: **0.8882**
* Spearman(nearness, box bottom y) = 0.6065 (positive = objects lower in the frame are predicted nearer, the ground-plane cue)
* Distance bands assigned: {'very close': 157, 'close': 195, 'middle distance': 169, 'far': 284}

## Description grounding

| metric | grounded pipeline | free-form VLM |
|---|---|---|
| CHAIR-i vs detections | 0.0 | - |
| CHAIR-i vs COCO ground truth | 0.1067 | None |
| CHAIR-s vs COCO ground truth | 0.27 | None |
| Coverage of detected objects | 0.7866 | None |
| Rate of numeric distances | 0.0 | None |
| Words per description | 28.08 | None |
| Guardrail rewrites | 0.0 | - |

Description errors (fell back to rules): 0

Images with at least one 'possible obstacle': 46%

## Latency per stage (seconds, after warm-up)

| stage | mean | p50 | p95 |
|---|---|---|---|
| detection | 0.554 | 0.527 | 0.907 |
| depth | 1.311 | 1.233 | 1.971 |
| fusion | 0.001 | 0.001 | 0.002 |
| ocr | 0.480 | 0.448 | 0.827 |
| llm | 0.001 | 0.000 | 0.004 |
| total | 2.345 | 2.331 | 3.118 |
