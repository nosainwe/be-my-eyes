# Evaluation report: 50 COCO val2017 images

YOLO `yolo11s.pt` (conf 0.35), depth `depth-anything-v2-small` (compared with ``), language `groq`, CPU.

## Detection vs COCO ground truth (IoU >= 0.5)

| conf | precision | recall | F1 |
|---|---|---|---|
| 0.1 | 0.529 | 0.647 | 0.582 |
| 0.2 | 0.654 | 0.580 | 0.614 |
| 0.25 | 0.707 | 0.565 | 0.628 |
| 0.3 | 0.753 | 0.547 | 0.633 |
| 0.35 **(used)** | 0.786 | 0.517 | 0.624 |
| 0.4 | 0.806 | 0.503 | 0.619 |
| 0.5 | 0.822 | 0.439 | 0.572 |
| 0.6 | 0.875 | 0.382 | 0.532 |
| 0.7 | 0.923 | 0.329 | 0.485 |

Approximate mAP@0.5 over all classes: **0.551** (547 ground-truth objects).

Recall on objects covering at least 1% of the image (what a listener cares about): **0.7539**. My recall over all objects comes out lower because COCO also labels tiny background objects.

Best / worst classes (AP50, classes with >= 5 instances): donut 1.00, horse 1.00, teddy bear 0.95, orange 0.94, refrigerator 0.91 ... broccoli 0.24, handbag 0.23, bench 0.21, cell phone 0.14, traffic light 0.11

## Position

Clock-sector agreement with the ground-truth box: **0.9682** over 283 matched objects.

## Depth (no ground truth in COCO, so agreement and sanity checks)

* Spearman(nearness, box bottom y) = 0.6266 (positive = objects lower in the frame are predicted nearer, the ground-plane cue)
* Distance bands assigned: {'very close': 67, 'close': 83, 'middle distance': 79, 'far': 118}

## Description grounding

| metric | grounded pipeline | free-form VLM |
|---|---|---|
| CHAIR-i vs detections | 0.0 | - |
| CHAIR-i vs COCO ground truth | 0.0483 | 0.1237 |
| CHAIR-s vs COCO ground truth | 0.14 | 0.34 |
| Coverage of detected objects | 0.8962 | 0.6521 |
| Rate of numeric distances | 0.0 | 0.0 |
| Words per description | 35.6 | 34.44 |
| Guardrail rewrites | 0.0 | - |

Description errors (fell back to rules): 0

Images with at least one 'possible obstacle': 48%

## Latency per stage (seconds, after warm-up)

| stage | mean | p50 | p95 |
|---|---|---|---|
| detection | 0.087 | 0.083 | 0.117 |
| depth | 0.435 | 0.328 | 0.812 |
| fusion | 0.001 | 0.001 | 0.001 |
| llm | 0.589 | 0.563 | 0.919 |
| vlm | 1.000 | 0.976 | 1.364 |
| total | 1.112 | 1.068 | 1.514 |
