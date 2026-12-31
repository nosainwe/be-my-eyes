# My results

**Nosa Peter Inwe** · AI and Innovation Workshop, UPEC

## Which data each number comes from

Every set of photos has one job. I make choices on tuning or validation data, and the numbers I report come from a
test set that played no part in any choice. For COCO, all my sets are drawn from val2017 (YOLO trained on
train2017), and `eval/download_coco.py` asserts that no photo is in two of them.

| set | photos | job |
|---|---|---|
| development (`data/coco_val_subset`) | 100 | I built and debugged the app on these and studied every failure. Optimistic. |
| tuning (`data/coco_tune`) | 200 | I choose the confidence threshold and NMS IoU here, nothing else. |
| final test (`data/coco_test_final`) | 100, 934 boxes | Run once, with everything frozen. **These are the numbers I report.** |
| large test (the rest of COCO val2017) | 4,600, 32,640 boxes | YOLO11s against YOLO26s, every setting frozen beforehand. |
| NYU Depth v2 test | 50 | Depth against measured metres. Nothing tuned on it. |
| ROD hazards: train / val / test | 1,500 / 300 / 400 | My fine-tuned hazard detector (see the end). |

Choosing a threshold on the photos I then report on would leak the test set into the choice. The reasoning, and the
comparison of two tuning rules, is in `docs/QA_PREP.md` section 1; the code is `eval/tune_and_test.py`.

## Headline: the final test set (run once)

Setting chosen on the tuning set by the rule *precision ≥ 0.80, then the highest recall*: **conf 0.40, NMS IoU 0.5**.

| metric | value | 95 % CI (bootstrap over photos, 1,000 resamples) |
|---|---|---|
| precision | **0.819** | 0.776 to 0.860 |
| recall | 0.519 | 0.467 to 0.582 |
| F1 | 0.636 | 0.592 to 0.686 |
| recall, objects ≥ 1 % of the photo | 0.692 | 0.646 to 0.742 |
| mAP@0.5 (curve down to conf 0.01) | 0.662 | 0.626 to 0.745 |
| random boxes, same count, realistic classes and sizes | precision 0.002 | |
| clock-sector agreement with the true box | 0.971 (485 objects) | |
| DA-V2 vs DPT/MiDaS, object order agreement | 0.894 (Spearman 0.848, 91 photos) | |
| CHAIR-i against the detections | 0.000 | |
| CHAIR-i / CHAIR-s against COCO ground truth | 0.045 / 0.12 | |
| coverage of detected object types | 0.887 | |
| descriptions giving metres | 0 % | |

(The gallery report in `results/final_test_100/` gives mAP 0.647 because it stops the curve at conf 0.05.)

What the split protects against, measured on the same final test photos:

* tuned on the test set itself, the best F1 would have been 0.651 (conf 0.25). The honest F1 is 0.636. The gap is
  small here because one threshold on a flat curve can't overfit much; with many settings it grows;
* 0.35, chosen on the development set, only reaches precision 0.790 on fresh photos, under the 0.80 requirement;
* a best-F1 rule would pick 0.25. On the development set that doubles the spoken false objects
  (CHAIR-i against COCO 0.056 → 0.107; CHAIR-s 0.13 → 0.27, in `results/dev100_conf025/`). Detection F1 was the
  wrong target for a listener.

Latency on the final test run is inflated, because my hazard training shared the 4 CPU cores. The clean timings are
the ones further down (about 0.87 s of perception per photo).

## The large test: YOLO11s against YOLO26s on 4,600 photos

100 photos leave a wide interval. COCO val2017 has 5,000 photos and my other sets use 400, so I ran the detector on
the 4,600 that are left. I ran YOLO26s, the newer model of the same size, on the same photos.

A confidence of 0.40 doesn't mean the same thing in two models, so YOLO26s got its own settings from the same 200
tuning photos and the same rule: conf 0.40 and NMS IoU 0.7. The confidence came out equal to YOLO11s by itself.
YOLO26 also has a second head that needs no NMS. I tested it too, at its own threshold (0.40 again).

| | YOLO11s (my app) | YOLO26s | YOLO26s, NMS-free head |
|---|---|---|---|
| precision | **0.831** (0.824 to 0.838) | 0.828 (0.821 to 0.834) | 0.842 (0.836 to 0.848) |
| recall | **0.513** (0.503 to 0.523) | 0.528 (0.518 to 0.537) | 0.499 (0.489 to 0.508) |
| recall, objects ≥ 1 % of the photo | 0.744 | 0.757 | 0.727 |
| mAP@0.5 | 0.613 (0.606 to 0.627) | 0.625 (0.617 to 0.638) | 0.621 (0.612 to 0.633) |
| mAP50-95, COCO evaluator | 0.452 | 0.475 | 0.474 |
| median time per photo, 4 CPU threads | 0.060 s | 0.059 s | 0.060 s |

**YOLO26s is better, by a little.** On the same photos its recall is 0.015 higher (95 % CI 0.011 to 0.019), and its
precision can't be told apart (CI of the difference −0.009 to +0.002). Out of 100 labelled objects it finds 1 or 2
more, at the same speed. The NMS-free head trades recall for precision and doesn't beat YOLO11s for my rule.

**What the large test says about the small one.** Precision and recall both land inside the intervals I gave from 100
photos (0.776 to 0.860, and 0.467 to 0.582), so that test was honest about its own uncertainty. The precision interval
is now about 6 times narrower. mAP@0.5 is the exception: 0.662 on 100 photos was too high, and 0.613 is the figure to
quote. mAP averages over classes, and with 100 photos many classes have only a handful of boxes.

**Checks.** With Ultralytics' default NMS IoU of 0.7, the official COCO evaluator gives mAP50-95 0.457 for YOLO11s and
0.475 for YOLO26s. Ultralytics publish 0.470 and 0.486 on all 5,000 photos. Both of mine sit about 1 point lower, so
the gap between the models agrees with theirs. Full tables, with a per-class breakdown, are in
`results/detector_comparison/report.md`; the code is `eval/compare_detectors.py`.

![Precision against recall for the detectors](../results/detector_comparison/precision_recall.png)

---

# Development set (100 COCO photos)

Everything below was measured on my development set at conf 0.35. The failure analysis and the LLM-vs-VLM
comparison come from it, but these numbers are optimistic: I looked at these photos while building the app.

I picked 100 images from COCO 2017 **validation**, which YOLO never saw in training, using `eval/download_coco.py`.
The selection is reproducible (seed 0): each image has 3 to 15 objects covering at least 1 % of the frame and at
least 2 categories, and I took them round-robin across object groups (vehicles, animals, kitchen, furniture, food,
electronics and so on) so I wouldn't end up with 100 photos of people. That gives 1,064 ground-truth boxes.

I ran everything on a 4-core CPU with no GPU: YOLO11s at conf 0.35, Depth Anything V2 Small, DPT-hybrid (MiDaS v3) as
the second depth model, OCR on. The full output sits in `results/dev100_conf035/`.

## Detection (YOLO11s against COCO boxes, IoU ≥ 0.5)

| conf | precision | recall | F1 |
|---|---|---|---|
| 0.10 | 0.541 | 0.657 | 0.594 |
| 0.20 | 0.671 | 0.598 | 0.632 |
| 0.25 | 0.716 | 0.578 | 0.640 |
| 0.30 | 0.763 | 0.556 | 0.643 |
| 0.35 | 0.803 | 0.527 | 0.636 |
| 0.40 | 0.823 | 0.507 | 0.627 |
| 0.50 | 0.845 | 0.439 | 0.578 |
| 0.70 | 0.933 | 0.313 | 0.469 |

F1 is flat between 0.25 and 0.40. I don't pick the threshold from this table, because I studied these photos while building the app;
it comes from the tuning set (above).

Recall looks poor at 0.53. That's because COCO labels everything, down to tiny background objects. On objects
covering at least 1 % of the image, the ones a listener cares about, my recall is **0.72**.

My approximate mAP@0.5 on this subset is **0.585**. Ultralytics quote 0.47 for YOLO11s, but that's mAP50-95 on all
5,000 images, a stricter metric, so the two numbers aren't comparable.

Per class it's lopsided. Big, distinctive things score perfectly (cat, horse, microwave and donut all hit AP50 = 1.0,
person 0.76). Small or ambiguous ones don't: spoon 0.06, cake 0.17, broccoli 0.18, bench 0.20, traffic light 0.23.

## Position

**96.8 %** of correctly detected objects land in the same clock sector as their ground-truth box (561 objects). The
other 3 % straddle a sector edge. Position isn't my weak link.

## Depth (COCO has no depth ground truth)

| check | value | what it tells me |
|---|---|---|
| Spearman rank correlation, Depth Anything V2 vs DPT/MiDaS | **0.82** (94 images) | two independent models mostly agree on near-to-far order |
| pairwise order agreement between them | **0.88** | 88 % of object pairs get the same order from both |
| Spearman(nearness, box bottom y) | **0.59** | objects lower in the frame come out nearer: the model uses the ground-plane cue |
| distance bands used | very close 142 · close 171 · middle 154 · far 217 | all 4 bands get used, no single band dominates |

Agreement isn't accuracy, since both models could share a bias. Where they disagree, though, the scene really is hard
(see my failures below). For proper accuracy I'd need NYU Depth v2 and AbsRel or δ1 (guide, section 7.3).

## Depth against measured 3D data (NYU Depth v2, 50 photos)

COCO can't tell me if my depth is *right*, only if two models agree. So I added 50 photos from the official NYU Depth
v2 test split, recorded with a Kinect, where every pixel has a measured distance in metres (`eval/download_nyu.py`
streams them from the Hugging Face copy). Metrics are the standard ones from Eigen et al. (2014) inside the usual NYU
crop. A relative model gets a least-squares scale and shift per photo first (the MiDaS protocol), because it can't
know the scale on its own.

| model | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ | s per photo (CPU) |
|---|---|---|---|---|
| **Depth Anything V2 Small (mine), aligned** | **0.060** | **0.29** | **0.959** | 2.6 |
| DPT-hybrid / MiDaS v3, aligned | 0.093 | 0.42 | 0.920 | 4.3 |
| Depth Anything V2 Metric Indoor Small, raw metres, no alignment | 0.251 | 0.73 | 0.622 | 2.7 |

(The CPU was shared with another job during this run, so these timings are slower than the COCO ones.)

The Small model lands near the roughly 0.053 its paper reports on the full NYU test set. The metric model is the
interesting one: with no calibration it puts things about 19 % too far (median truth / prediction = 0.84). That's
the measurement behind my rule of never saying metres from one photo.

What my app actually speaks is a band and an order per object, so I checked those too, on the 181 YOLO objects in
these photos:

| my band | objects | median measured distance |
|---|---|---|
| very close | 10 | 1.48 m |
| close | 34 | 1.83 m |
| middle distance | 66 | 2.21 m |
| far | 71 | 3.27 m |

The bands climb with real distance, and my near-to-far order matches the Kinect order for **91 %** of object pairs
(Spearman 0.86 per photo). The ranges overlap between photos, because the bands are relative to each photo.

I also show the stereo calculation, Z = f·B/d, in the notebook (section 5.3) with OpenCV's SGBM on a right view I
synthesise from the measured depth. It recovers the depth with AbsRel 0.008, which tests the geometry, not real-world
stereo matching.

## Description grounding (rules mode)

| metric | value |
|---|---|
| CHAIR-i against the detections (did the text stick to its input?) | 0.00 |
| CHAIR-i against COCO ground truth (is the sentence true?) | 0.056 |
| CHAIR-s against COCO ground truth (descriptions with at least 1 false object) | 0.13 |
| coverage of detected object types | 0.84 |
| descriptions giving metres | 0 % |
| words per description | 26.6 |
| images with a "possible obstacle" | 45 % |

The hallucinations left against the ground truth all come from the **detector**: a yellow truck called a bus, a dish
COCO labels as a bowl that YOLO calls a cup. That's the key point. My guardrail stops the
*language model* from inventing. It can't fix the *detector*.

## Grounded LLM against a free-form VLM (50 photos, free local models)

I ran both sides of the comparison on my CPU with no API key (`--provider local`): Qwen2.5-1.5B-Instruct reads only
my scene JSON, and SmolVLM-500M-Instruct looks at the photo directly. Both are scored with CHAIR against the COCO
ground truth, so a detector mistake counts against the grounded side too.

| metric | rules mode (100) | grounded LLM, Qwen 1.5B (50) | free-form VLM, SmolVLM (50) |
|---|---|---|---|
| CHAIR-i vs ground truth ↓ | 0.056 | 0.071 | 0.108 |
| CHAIR-s vs ground truth ↓ | 0.13 | 0.18 | 0.20 |
| coverage of detected object types ↑ | 0.84 | 0.89 | 0.47 |
| coverage of the true object types ↑ | | | 0.42 |
| descriptions giving metres | 0 % | 0 % | 0 % |
| words per description | 26.6 | 32.1 | 17.8 |
| guardrail rewrites | 0 % | 6 % | no guardrail |
| seconds per description (CPU) | 0 | 22.6 (p50 16.2) | 21.3 (p50 17.4) |

After the rewrite, 1.7 % of the grounded mentions were still missing from the detections. The grounded side invents
less and says more of what's really there. The tiny VLM is terse ("Appliances.") and sometimes invents (a cat in a
truck window). The 1.5B model also bends my rules in ways object-level CHAIR can't see: it says "behind you" or
"to your left" instead of clock directions.

### The same 50 photos with bigger models on Groq (31 December 2026)

Here GPT-OSS 120B reads my scene JSON and Qwen 3.8 27B looks at the photo. I kept conf 0.35 so only the models change
against the table above. All 100 calls succeeded, and one model wrote every row on each side.

| metric | grounded LLM, GPT-OSS 120B | free-form VLM, Qwen 3.8 27B |
|---|---|---|
| CHAIR-i vs ground truth ↓ | 0.048 | 0.124 |
| CHAIR-s vs ground truth ↓ | 0.14 | 0.34 |
| coverage of the true object types ↑ | 0.66 | 0.53 |
| coverage of detected object types ↑ | 0.90 | 0.65 |
| descriptions giving metres | 0 % | 0 % |
| words per description | 35.6 | 34.4 |
| seconds per description | 0.59 | 1.00 |
| paid price per 1,000 descriptions | ≈ $0.38 | ≈ $1.62 |

The CHAIR-i gap is 0.075, with a 95 % interval of 0.017 to 0.134 (`eval/llm_comparison.py`). On paper, the grounded
side wins. **The photos say otherwise.** CHAIR marked 17 VLM descriptions as inventing something, and a check by eye
found that 12 of them describe something really in the photo. The scorer reads a desk as a "dining table", a "stuffed
bear" as a wild bear, a scooter as a motorcycle, and a "ball boy" as a ball. COCO also leaves real things unlabelled,
such as a desk phone. The clear VLM mistakes are 4: a truck called a bus, a camera called a phone, a parking meter
called a fire hydrant, and restaurant tables that aren't visible. One more, a fruit bowl, is too hard to call. The
grounded side has 7 marked descriptions. Of those, 4 are clearly wrong and all come from the detector (a truck called
a bus, sliced bread called a sandwich, and a keyboard and a bench that aren't there). So I can't claim that my
pipeline invents less than a strong VLM. The metric also favours my side: the grounded LLM is handed COCO's own words,
and the VLM has to hit them by chance.

The 120B model has its own fault, and CHAIR can't see it. It said "Caution" in all 24 photos where my rules flagged an
obstacle, which is right, but also in 15 of the 26 photos where they flagged nothing: a keyboard, a hot dog, a tie and
a computer mouse, for example. The 1.5B model had the opposite fault and warned in only 7 of the 24. False warnings
teach a blind user to ignore the real ones. "Behind you" and "next to you" are gone, and 36 of the 50 descriptions use
clock directions, against 0 before.

What my pipeline still offers is a stated direction and relative distance for each object, a JSON I can inspect, and
photos that never leave the machine.

```bash
DET_CONF=0.35 GROQ_FALLBACKS= LLM_WAIT_429=1 python -m eval.run_eval --provider groq --vlm --sleep 2 --limit 50 --depth-compare "" --out coco50_groq
python -m eval.llm_comparison results/coco50_groq results/coco50_local
```

The free tier allows 100 requests a day per model, so 50 photos is what fits in one day with room for rewrites.

### Fixing the false warnings

My first prompt had one general rule: if an object is flagged, start with "Caution". My code already knows whether
anything is flagged, so now it tells the model which case the photo is in and lists the obstacles by name. The
guardrail checks the warning too, and sends the text back once if it's false or missing. I reran the same 50 photos
with the same scene data:

| metric | before | after |
|---|---|---|
| false warning, 26 photos with nothing flagged ↓ | 15 | 0 |
| nearest obstacle named with a warning, 24 photos ↑ | 24 | 24 |
| descriptions using clock directions ↑ | 36 | 43 |
| coverage of detected object types ↑ | 0.90 | 0.95 |
| CHAIR-i vs ground truth ↓ | 0.048 | 0.061 |
| seconds per description | 0.59 | 0.72 |

CHAIR-i went up by 0.012 (95 % interval -0.002 to 0.030). The new text names more of the detected objects, so it
repeats more of the detector's mistakes, and it isn't proof that the model invents more. Some sentences came out
choppier ("dining table close ahead"), and in 2 of the 17 photos where the nearest obstacle is very close, the warning
says only "close". These are also the photos where I found the fault, so I still need to confirm the fix on photos it
hasn't seen. The warning is only as good as my hazard rule: a detector miss still means silence.

```bash
DET_CONF=0.35 GROQ_FALLBACKS= LLM_WAIT_429=1 python -m eval.run_eval --provider groq --sleep 2 --limit 50 --depth-compare "" --out coco50_groq_caution
python -m eval.llm_comparison results/coco50_groq results/coco50_groq_caution
```

## Latency (CPU, seconds per photo, after a warm-up photo)

| stage | mean | p50 | p95 |
|---|---|---|---|
| detection (YOLO11s) | 0.14 | 0.13 | 0.18 |
| depth (DA-V2 Small) | 0.57 | 0.42 | 0.89 |
| fusion | 0.001 | 0.001 | 0.001 |
| OCR | 0.16 | 0.15 | 0.25 |
| **perception total** | **≈ 0.87** | | **≈ 1.3** |

Depth eats about 65 % of the time. An LLM call adds roughly 0.6 to 0.7 s on Groq, or 2 to 10 s with a local 3B model on
a CPU. On a GPU the perception side would drop under 0.1 s.

## What went wrong (from `gallery.html`)

1. **Relative depth squashes everything else.** In image 21 a parking meter fills the bottom of the frame. It takes the
   "very close" end of the scale, and the cars a few metres behind it become "far". A dog on a bed does the same: the
   bedding in front makes the dog "far". The cause is per-image normalisation of relative depth. A metric model would
   fix it, or I could describe order only.
2. **Classes get confused.** Image 1 is taken from inside a yellow truck's cab, and YOLO calls it a bus. It misses the
   dog in the cab and barely sees the person behind the windscreen. Glass and reflections fool both models.
3. **Things outside the vocabulary vanish.** A giant baseball-bat sculpture in image 21 goes undetected. The COCO
   detector can't see stairs, doors, kerbs or poles, because COCO has no such classes. This is the biggest real-world
   risk, and the reason for the hazard detector below.
4. **Small objects.** Spoons, phones and traffic lights sit below 0.3 AP50, so cluttered tables and street scenes get
   under-described.
5. **Container boxes.** A dining table's box holds everything on the table, so its centre-median depth is just the
   table top. Objects on a table are never flagged as "hidden by" it, but depth for tables, beds and benches
   stays coarse. Segmentation masks would fix that.
6. **OCR words fooled my own metric.** A sign reading "Toilets" can make the guardrail think I've claimed a
   toilet, so the check skips words that come from OCR text. A small reminder that a metric needs checking too.

---

# Hazard detector (my YOLO11n fine-tune)

COCO has no stairs, poles or kerbs, so I fine-tuned YOLO11n (COCO-pretrained) on six mobility hazards from the ROD
sidewalk dataset (MIT licence): stairs, pole, manhole, guard rail, crosswalk, traffic cone. ROD's own split, sampled
to fit my CPU: 1,500 training photos, 300 validation, 400 test. Full report: `results/hazards/report.md`.

**Training.** 40 epochs, batch 16, 512 px, AdamW, lr 0.001 with cosine decay, 3 warm-up epochs, standard
augmentation with mosaic off for the last 10. About 3.5 minutes an epoch on 4 CPU cores. Validation mAP50 rose from
0.10 to 0.57 and validation loss was still at its lowest in the final epoch, so early stopping (patience 10) never
fired. Best epoch by validation mAP50-95: 39.

**Threshold, on validation:** the highest F2 (recall counts double), which gives 0.15. For stairs a miss is worse than
a false alarm, the opposite of my rule for COCO objects.

**Test set, run once:**

| | all 400 photos | without 47 near-duplicates of training photos |
|---|---|---|
| precision | 0.480 (CI 0.427 to 0.533) | 0.449 |
| recall | 0.627 (CI 0.576 to 0.672) | 0.596 |
| mAP50, my code | 0.548 | 0.529 |
| mAP50 / mAP50-95, Ultralytics validator | 0.564 / 0.375 | |

| class | test boxes | AP50 | precision | recall |
|---|---|---|---|---|
| traffic cone | 57 | 0.931 | 0.887 | 0.965 |
| stairs | 150 | 0.756 | 0.475 | 0.813 |
| crosswalk | 96 | 0.662 | 0.829 | 0.656 |
| pole | 20 | 0.504 | 0.500 | 0.500 |
| guard rail | 40 | 0.265 | 0.476 | 0.250 |
| manhole | 133 | 0.172 | 0.241 | 0.383 |

Cones are bright and distinctive, and stairs have a strong repeating edge pattern. Manholes and guard rails are flat,
low-contrast and easy to confuse with road texture. At 0.15 about half of the hazard calls are false alarms: the price
of favouring recall, and only a study with blind users could tell me whether that trade is right. CPU time: about
0.25 s per photo on its own, about 0.1 to 0.3 s inside the app.

**Overfitting, on purpose.** The same model trained on only 100 of the training photos, every augmentation off, 60
epochs, no early stopping. Training loss fell from 10.4 to 1.1; validation loss went from 11.3 to 11.2, with wild
swings in between (lowest 11.0 at epoch 50). Best validation mAP50: 0.087, against 0.592 for the real run. That gap is
what overfitting looks like, and why I use more data, augmentation and early stopping (`results/hazards/overfit_demo.png`).
