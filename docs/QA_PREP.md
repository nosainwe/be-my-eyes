# Questions on method, answered for my project

**Nosa Peter Inwe** · AI and Innovation Workshop, UPEC

These are the method questions any detection project has to answer: how many epochs and why, what overfitting
looks like in the losses, what precision and recall trade off, whether 62 % means the model is guessing, which IoU
is reported (train, validation or test), and what separates a test from inference. I answer each one with my own
numbers. They come from `results/`; nothing here is rounded up.

Sections 1 and 2 matter most. If I only have time to rehearse one page, it's those.

---

## 1. "Which number did you report: train, validation or test? Why?"

**My answer.** Test, and only test.

I use four sets of data for the detector, and each has one job:

| set | photos | its only job |
|---|---|---|
| COCO train2017 | 118k | Ultralytics trained YOLO11 on it. I never touch it. |
| development set | 100 (COCO val2017) | I built and debugged the whole app on these and studied every failure. |
| tuning set | 200 (COCO val2017) | I choose the confidence threshold and the NMS IoU here. Nothing else. |
| final test set | 100 (COCO val2017) | I ran it once, at the end, with every setting frozen. |

No photo appears in two sets; `eval/download_coco.py` checks this with an assert.

**Why not the validation (tuning) number?** Because I used it to choose. I tried 64 settings (16 thresholds ×
4 NMS values) on the tuning set and kept the best one by my rule. The score of the winner on the same photos is
partly real skill and partly luck: out of 64 tries, one will look good on those particular photos. Report it and
you report your luck. The validation set has a relationship with the metric, because I searched it for the best
value. The test set has none.

**Why not the training number?** The model has seen those images. It's the obviously wrong answer.

**Why the development set isn't the test set either.** I looked at every failure on those 100 photos while I built
the app, so they've shaped my decisions. A threshold picked there and reported there gives precision 0.80; the same
threshold (0.35) on fresh photos gives 0.790. Small gap, but it lands on the wrong side of my requirement.

**The rule, and why it isn't F1.** A blind user hears precision: a false object is spoken as fact. So the rule is a
product requirement: *at least 80 % of the kept objects must be real, and within that, the highest recall*. On the
tuning set it picks **conf 0.40, NMS IoU 0.5**. The best-F1 rule would pick conf 0.25 instead. I ran the whole app
at both values on the development set:

| rule | conf | CHAIR-i vs COCO | descriptions with a false object |
|---|---|---|---|
| best F1 | 0.25 | 0.107 | 0.27 |
| precision ≥ 0.80, then max recall | 0.40 | 0.056 | 0.13 |

F1 doubles the spoken false objects for a little more recall. That's the wrong trade for this user.

**The number I report** (`results/split_protocol/report.md`, final test set, 934 boxes):

| metric | value | 95 % CI |
|---|---|---|
| precision | **0.819** | 0.776 to 0.860 |
| recall | 0.519 | 0.467 to 0.582 |
| F1 | 0.636 | 0.592 to 0.686 |
| recall on objects ≥ 1 % of the photo | 0.692 | 0.646 to 0.742 |
| mAP@0.5 | 0.662 | 0.626 to 0.745 |

The intervals come from a bootstrap (Efron, 1979): I resample the 100 test photos with replacement 1,000 times and
recompute. I resample photos, not boxes, because objects in one photo aren't independent.

**How much would cheating have bought me?** If I'd picked the threshold on the final test set itself, its best F1
is 0.651 (at 0.25). My honest F1 is 0.636. The gap, 0.016, is small here because a confidence threshold is one
number with a flat curve. With many hyperparameters, or a small test set, the gap grows.

**For the hazard fine-tune** (section 3) the split is the classic one: 1,500 training photos, 300 validation photos
(early stopping, choosing the best epoch), 400 test photos run once at the end.

## 2. "What's the difference between inference and test?"

**Labels.** A test is inference on data whose correct answers I hold, so I can compute a metric. Inference in the
live app has no labels: a user photographs their kitchen and nobody has drawn boxes on it. I can't score it.

That's why my app logs latency per stage but no accuracy. If I wanted accuracy in deployment, I'd need users or
annotators to label a sample of real photos afterwards, which is how production teams monitor drift.

There's a second, smaller difference: in my test runs I set the confidence floor to 0.01 to draw the full
precision-recall curve, while inference uses the frozen 0.40. Same model, same weights, different purpose.

## 3. "Why that many epochs? Would more epochs give a better model?"

My main detector isn't trained by me: I use YOLO11s pretrained on COCO, because COCO already has the 80 classes
I describe and training from scratch would need 118k photos and GPU days. But I wanted to show training properly,
and the biggest hole in my project is the vocabulary (no stairs, no poles). So I fine-tuned YOLO11n on six mobility
hazards COCO lacks, from the ROD sidewalk dataset (Amirkabir University, MIT licence, built for blind and
distracted pedestrians): stairs, pole, manhole, guard rail, crosswalk, traffic cone.

**Settings** (`eval/train_hazards.sh`, results in `results/hazards/`):

| setting | value | why |
|---|---|---|
| start weights | `yolo11n.pt` (COCO-pretrained) | transfer learning: edges, textures and shapes are already learnt; I only adapt the later layers and the head to 6 new classes |
| epochs | 40, `patience=10` | the CPU budget (about 3 to 5 minutes an epoch). Early stopping ends it sooner if validation stops improving |
| image size | 512 | 640 is the default; 512 has about a third fewer pixels, so each epoch is quicker on a CPU, and the hazards are mostly large in the frame |
| batch | 16 | fits in 16 GB of RAM; 94 steps per epoch on 1,500 photos |
| optimiser | AdamW, lr0 0.001, cosine decay to 1 % | small learning rate because I'm fine-tuning, not learning from nothing; a big one would wreck the pretrained features |
| warm-up | 3 epochs | the new head starts random; warm-up stops its first big gradients from damaging the backbone |
| augmentation | mosaic, flips, HSV, scale ±50 %, mosaic off for the last 10 epochs | more variety from the same photos; mosaic off at the end so the model finishes on realistic single images |
| seed | 0, deterministic | so the run can be repeated |

**More epochs isn't automatically better.** My own curves (`results/hazards/losses.png`) show what
more epochs bought. Validation mAP50 went from 0.10 after epoch 1 to 0.57 at epoch 39: fast for the first 15 epochs,
slowly after 20. Validation loss was still at its lowest in the last epoch, so early stopping never fired. That tells
me 40 epochs stopped *before* overfitting; 60 or 100 (the Ultralytics default) would probably add a little more. I
stopped at 40 for one honest reason: each epoch costs about 3.5 minutes on my CPU. More epochs help only while the
validation score keeps improving. Once it's flat, they cost time and start to risk overfitting.

**"What happens with 1,000 epochs?"** Two things. With early stopping, nothing: training stops once validation
mAP hasn't improved for 10 epochs, and I keep the best epoch, not the last. Without it, the model starts to
memorise the 1,500 training photos: training loss keeps falling while validation loss turns and rises. That's
overfitting.

**"Which loss is higher when it overfits?"** Validation loss. The model gets better at the photos it sees and
worse at photos it doesn't. I show it on purpose in `results/hazards/overfit_demo.png`: the same model trained on
only 100 photos with all augmentation off, for 60 epochs. Training loss fell from 10.4 to 1.1, nine times lower. Validation loss
started at 11.3, jumped about wildly for 20 epochs, and finished at 11.2: it never really improved. The best
validation mAP50 was 0.09, against 0.59 for the real run with 1,500 augmented photos. The model learnt its 100 photos
by heart and almost nothing that carries over to new ones. A training loss that keeps falling while validation stays
flat or rises: that's overfitting, and it's what 1,000 epochs without early stopping would drift towards.

**The hazard numbers I report** (test set, 400 photos, run once; `results/hazards/report.md`). Threshold 0.15,
chosen on validation by F2, because for stairs a miss is worse than a false alarm:

| | all test photos | without the 47 near-duplicates of training photos |
|---|---|---|
| precision | 0.480 (95 % CI 0.427 to 0.533) | 0.449 |
| recall | 0.627 (95 % CI 0.576 to 0.672) | 0.596 |
| mAP50 (Ultralytics validator: 0.564; mAP50-95 0.375) | 0.548 (my code) | 0.529 |

Per class (AP50): traffic cone 0.93, stairs 0.76, crosswalk 0.66, pole 0.50, guard rail 0.27, manhole 0.17. The
near-duplicate column matters: ROD merges 26 Roboflow collections that contain augmented copies of the same photo,
and 47 of my 400 test photos nearly duplicate a training photo. Without them every score drops a little, which is
the leak showing. Validation mAP50 at the best epoch was 0.573; test mAP50 is 0.564. Close, as it should be when
the validation set wasn't over-used.

## 4. "What do the layers learn?"

Same answer as for any CNN detector, and I can point at YOLO11's three parts:

* **Backbone, early layers**: edges, corners, colour blobs, simple textures. These transfer between tasks, which is
  why fine-tuning works.
* **Backbone, later layers**: parts and shapes (a wheel, a step edge, the stripes of a crosswalk), with a larger
  receptive field.
* **Neck** (feature pyramid): mixes coarse "what" features with fine "where" features at strides 8, 16 and 32, so
  small and large objects both get a chance.
* **Head**: at every grid cell, a box (distance to its four sides, learnt as a distribution: that's the DFL loss)
  and one score per class.

The three training losses map onto the head: **box loss** (CIoU between predicted and true box), **cls loss**
(binary cross-entropy on class scores), **DFL** (distribution focal loss, sharpens box edges). Ultralytics weights
them 7.5, 0.5 and 1.5.

## 5. "Explain precision, recall and the curve. What happens if you lower the threshold?"

* A prediction is a **true positive** if it has the right class and IoU ≥ 0.5 with a true box nobody has claimed.
  Otherwise it's a false positive. A true box nobody matched is a false negative.
* **Precision** = TP / (TP + FP): of what I *said*, how much was real.
* **Recall** = TP / (TP + FN): of what was *there*, how much I found.
* Lower the confidence threshold and the model keeps more boxes: recall rises, precision falls. Raise it and the
  reverse. On my final test set, at conf 0.25 recall is 0.60 and precision 0.71; at 0.40 recall drops to 0.52 and
  precision climbs to 0.82; at 0.70 it's 0.35 and 0.93 (`results/split_protocol/f1_vs_conf.png`).
* **AP** is the area under the precision-recall curve as the threshold sweeps; **mAP50** averages AP over classes at
  IoU 0.5. **mAP50-95** also averages over IoU thresholds 0.50, 0.55 … 0.95, so it rewards tight boxes.
* For my user the trade-off isn't symmetric. A false object is spoken out loud as fact. A missed cup is silent. So
  precision is my constraint and recall is what I push within it.

I compute IoU, matching, AP and the bootstrap with my own functions in `eval/metrics.py` and
`eval/tune_and_test.py`, so I can explain each line, rather than trusting `model.val()`.

## 6. "Two different IoU thresholds. Don't mix them up."

* **NMS IoU = 0.5** is post-processing inside the detector: if two boxes of the same class overlap by more than
  half, I keep the more confident one and delete the other as a duplicate.
* **Matching IoU = 0.5** is part of the metric: a prediction counts as correct only if it overlaps a true box by at
  least half.

Same number, different jobs. I tuned the first (0.4 to 0.7 made almost no difference on the tuning set); the second
is the PASCAL VOC convention and I don't touch it.

## 7. The trick question: "Isn't a recall of 52 % too low? Doesn't it mean your model is guessing?"

No, and I can prove it rather than argue it.

1. **It isn't a yes/no task.** For a binary classifier, 50 % is a coin flip. A detector has to name one of 80
   classes *and* put a box overlapping the right object by at least half. Chance is near zero.
2. **I measured chance.** `chance_baseline` in `eval/tune_and_test.py` throws random boxes with realistic classes
   and sizes, as many per photo as my detector keeps: precision **0.002**. Mine is **0.819**. That's not guessing.
3. **Recall of 0.52 looks low because COCO labels everything**, down to a spoon at the back of a table. On objects
   covering at least 1 % of the photo, the ones a listener cares about, recall is 0.69.
4. **The IoU rule punishes borders.** A box that's right but 10 pixels off on a small object can fall under 0.5. And
   annotators don't agree on borders either. Per class, big distinctive objects (cat, horse, microwave) score AP50
   of 1.0; spoons and traffic lights score under 0.3.
5. **For reference**, Ultralytics report mAP50-95 0.47 for YOLO11s on all 5,000 val2017 photos. My mAP50 is 0.66
   on my subset; the two aren't the same metric, but they're consistent.

### "Why YOLO11s, when YOLO26 exists?"

I measured it. On 4,600 COCO photos I'd never used, each model with settings from the same tuning photos and the same
rule, YOLO26s has recall 0.528 against 0.513, the same precision within the error, and the same speed. That's 1 or 2
more objects found out of every 100. All my other results (descriptions, depth order, the final test) were measured
with YOLO11s, so changing the detector means measuring them again. In the app the change is
`YOLO_WEIGHTS=yolo26s.pt` with NMS IoU 0.7, but my hazard detector shares the `DET_IOU` setting, so I'd split it first.

### "Why did you test on so few photos?"

The final test had 100 because the whole app runs on it, with depth and descriptions, on a CPU. The detector alone is
cheap, so I also ran it on the other 4,600 val2017 photos. Precision went from 0.819 (0.776 to 0.860) to 0.831 (0.824
to 0.838). The small test gave the right answer with a wide interval; the large one narrows it. mAP@0.5 did move, from
0.662 to 0.613, because it averages over classes and 100 photos hold too few boxes of the rare ones.

## 8. "You called them iterations. Are they?"

No. The right words:

* **iteration (step)**: one batch, one weight update. 94 per epoch in my fine-tune (1,500 photos ÷ 16).
* **epoch**: one full pass over the training set.
* **experiment (run)**: one complete training or evaluation with one configuration. My hazard fine-tune is one
  experiment; the overfitting demo is another; each threshold setting on the tuning set is a trial inside one
  sweep.

## 9. "Why that threshold?" (for every number)

The full table is in `docs/TEACHING_GUIDE.md` section 10. The ones I tuned on data, and where:

| threshold | value | chosen on |
|---|---|---|
| YOLO confidence | 0.40 | 200 tuning photos, rule: precision ≥ 0.80, then max recall |
| NMS IoU | 0.5 | same sweep; 0.4 to 0.7 differed by under 0.003 F1 |
| hazard model confidence | 0.15 | the hazard validation set, highest F2 (recall counts double) |

The others are design choices, not fitted numbers, and I say so: distance bands at quartiles (0.25, 0.5, 0.75),
clock sectors every 20 % of the width, hazard nearness 0.6, occlusion overlap 30 %, LLM temperature 0.2. I didn't
tune them on NYU or COCO, so they can't be overfitted to either. With a user study I'd tune the bands on what blind
users find useful.

## 10. Questions about depth

* **"How do you know the depth is right?"** NYU Depth v2, 50 test photos with Kinect depth in metres. After the
  standard scale-and-shift alignment, Depth Anything V2 Small has AbsRel 0.060 and δ1 0.959 (Eigen et al., 2014).
  The near-to-far order of my detected objects matches the Kinect order for 91 % of pairs. I tuned nothing on NYU.
* **"Is the alignment cheating?"** It uses the ground truth, yes, and that's exactly why my app never says metres:
  in the app there's no ground truth to align with. The metric model without alignment is 19 % too far on median
  (AbsRel 0.251), which is the measurement behind that rule.

## 11. The video

The video covers how the code works, how data flows (flowchart), how it's deployed, each decision, and the metrics.
My script (`docs/VIDEO_SCRIPT.md`) covers them in that order, in under 20 minutes, with both slides
(`docs/slides/`) and the code open.

---

## Papers I cite in these answers

* Efron, 1979: the bootstrap behind my confidence intervals.
* Cawley and Talbot, JMLR 2010: why a score on the data you chose with is biased upwards.
* Prechelt, 1998: early stopping.
* Yosinski et al., NeurIPS 2014: early layers learn general features, later layers specific ones.
* Everingham et al., IJCV 2010 (PASCAL VOC) and Lin et al., ECCV 2014 (COCO): IoU matching, AP, mAP.
* Zheng et al., AAAI 2020 (CIoU) and Li et al., NeurIPS 2020 (DFL): YOLO's box losses.
* van Rijsbergen, 1979: F-beta, which gives me F2 for the hazard threshold.
* Rohrbach et al., EMNLP 2018: CHAIR. Eigen et al., NeurIPS 2014: AbsRel and δ1.
