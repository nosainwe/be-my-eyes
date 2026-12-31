# Threshold chosen on a tuning set, reported on a held-out test set

Tuning: 200 COCO val2017 photos. Final test: 100 different COCO val2017 photos, 934 boxes. Development: 100 other photos. No photo is in two sets.

Rule: highest recall among settings with tuning precision >= 0.8.

## What the tuning set chose

* best F1 on tuning: 0.629 at conf 0.2, NMS IoU 0.5
* the best-F1 rule would pick conf 0.25, IoU 0.4 (tuning P 0.735); it doubles spoken false objects on the development set
* chosen: **conf 0.4, NMS IoU 0.5** (tuning P 0.811, R 0.465, F1 0.591)

## The number I report (test set, looked at once)

| metric | value | 95 % CI (bootstrap over photos) |
|---|---|---|
| precision | **0.819** | 0.776 to 0.86 |
| recall | 0.519 | 0.467 to 0.582 |
| F1 | 0.636 | 0.592 to 0.686 |
| recall, objects ≥ 1 % of the photo | 0.692 | 0.646 to 0.742 |
| mAP@0.5 | 0.662 | 0.626 to 0.745 |

Same setting on my development set (optimistic, I debugged on it): P 0.823, R 0.507, F1 0.627.

## Is it guessing?

Random boxes with realistic classes and sizes, same count per photo: precision 0.002, recall 0.001. My detector: precision 0.819.

## What tuning on the test set would have shown (I don't report this)

* best F1 on the test set: 0.651 at conf 0.25
* honest F1 on the test set at the tuning choice: 0.636
* optimism I avoid by keeping the sets apart: 0.016 F1
* 0.35 (picked on the development set), on the test set: P 0.790, R 0.543, F1 0.643

![](f1_vs_conf.png)

![](pr_tune_vs_test.png)
