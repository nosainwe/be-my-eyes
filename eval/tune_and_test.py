# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""I choose my detector settings on one set of photos and report them on another.

  python -m eval.download_coco --n 200 --out data/coco_tune --exclude data/coco_val_subset/annotations.json
  python -m eval.download_coco --n 100 --out data/coco_test_final --seed 1 \
      --exclude data/coco_val_subset/annotations.json,data/coco_tune/annotations.json
  python -m eval.tune_and_test

Why this script exists. In my first version I swept the confidence threshold on my 100 test photos and then
reported precision and recall on the same 100 photos. That's the mistake Prof. Navidi pointed out in class: if
I tune on a set, the number I get on that set is the best I happened to find, so it flatters me. It has seen
my choices. The number I publish has to come from photos that played no part in any decision.

My four roles for data, since I don't train the COCO detector myself:
  * training data:  COCO train2017. Ultralytics trained YOLO11 on it. I never touch it.
  * development set: my first 100 COCO val2017 photos (data/coco_val_subset). I built and debugged the whole
                     app on them and looked at every failure, so any number on them is optimistic.
  * tuning set:     200 other val2017 photos (data/coco_tune). I pick conf and NMS IoU here, nothing else.
  * final test set: 100 more val2017 photos (data/coco_test_final). I look at them once, at the end.
No photo is in two sets (download_coco asserts it).

How the rule changed, honestly. My first rule was "best F1, then the most precise setting within 0.01 of it".
It picked conf 0.25. When I ran the whole app at 0.25 on my development set, the share of spoken objects that
weren't in the photo (CHAIR-i against COCO) went from 0.056 to 0.107. Detection F1 was the wrong target: what a
blind user hears is precision. So I wrote the rule down as a product requirement, "at least 80 % of the objects
I keep must be real, and within that, find as many as possible", and drew a fresh final test set, because the
development set had now influenced the rule.

Outputs: results/split_protocol/{report.md, metrics.json, f1_vs_conf.png, pr_tune_vs_test.png}
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from app import pipeline as P
from eval import metrics as M

CONFS = [round(x, 2) for x in np.arange(0.05, 0.81, 0.05)]
IOUS = [0.4, 0.5, 0.6, 0.7]
# My rule: precision on the tuning set must reach P_FLOOR; among the settings that reach it, the highest recall.
# A false object spoken to a blind user costs more than a missed cup, so precision is the constraint and
# recall is what I push. The old F1 rule is still computed, for comparison only.
P_FLOOR = 0.80
F1_SLACK = 0.01
N_BOOT = 1000


def load_set(folder: Path):
    recs = json.loads((folder / "annotations.json").read_text())
    out = []
    for r in recs:
        rgb = P.load_image((folder / "images" / r["file"]).read_bytes())
        s = rgb.shape[1] / r["width"]
        gts = [(o["label"], [v * s for v in o["box"]]) for o in r["objects"]]
        big = [o["area"] >= 0.01 * r["width"] * r["height"] for o in r["objects"]]
        out.append({"rgb": rgb, "gts": gts, "big": big, "file": r["file"]})
    return out


def predict_all(det, data, iou):
    """Raw predictions at a very low confidence, so I can apply any threshold afterwards without re-running."""
    preds = []
    for d in data:
        res = det.model.predict(d["rgb"][..., ::-1], conf=0.01, iou=iou, verbose=False)[0]
        preds.append([(det.names[int(k)], float(c), tuple(map(float, b)))
                      for b, c, k in zip(res.boxes.xyxy.numpy(), res.boxes.conf.numpy(), res.boxes.cls.numpy())])
    return preds


def per_image_counts(preds, data, conf):
    """tp, fp, fn per image at one threshold. Keeping them per image lets me bootstrap later."""
    rows = []
    for p, d in zip(preds, data):
        keep = [x for x in p if x[1] >= conf]
        m = M.match(keep, d["gts"])
        tp = sum(1 for _, g, _ in m if g is not None)
        matched = {g for _, g, _ in m if g is not None}
        big_tp = sum(1 for g in matched if d["big"][g])
        rows.append((tp, len(keep) - tp, len(d["gts"]) - tp, big_tp, sum(d["big"])))
    return np.array(rows, float)


def prf_from(rows):
    tp, fp, fn = rows[:, 0].sum(), rows[:, 1].sum(), rows[:, 2].sum()
    p, r, f = M.prf(tp, fp, fn)
    rb = rows[:, 3].sum() / max(rows[:, 4].sum(), 1)
    return p, r, f, rb


def map50(preds, data, idx=None):
    idx = range(len(data)) if idx is None else idx
    scores, ngt = defaultdict(list), Counter()
    for i in idx:
        p, d = preds[i], data[i]
        for pi, gi, _ in M.match(p, d["gts"]):
            scores[p[pi][0]].append((p[pi][1], gi is not None))
        for gl, _ in d["gts"]:
            ngt[gl] += 1
    aps = [M.average_precision(scores[c], ngt[c]) for c in ngt]
    return float(np.nanmean(aps))


def bootstrap(rows, preds, data, seed=0):
    """95 % confidence intervals by resampling whole photos with replacement (Efron 1979). Objects in one photo
    aren't independent, so I resample photos, not objects."""
    rng = np.random.default_rng(seed)
    n = len(rows)
    out = defaultdict(list)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        p, r, f, rb = prf_from(rows[idx])
        out["precision"].append(p)
        out["recall"].append(r)
        out["f1"].append(f)
        out["recall_big"].append(rb)
    for _ in range(200):  # mAP is slower, 200 resamples is enough for an interval
        idx = rng.integers(0, n, n)
        out["map50"].append(map50(preds, data, idx))
    return {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] for k, v in out.items()}


def chance_baseline(test, tune, n_per_image, seed=0):
    """What does guessing look like? For each test photo I throw down as many boxes as my detector kept, with a
    class drawn from how often each class appears in the tuning set and a box size drawn from real tuning boxes,
    placed at random. If my precision were near this, my model would be guessing."""
    rng = np.random.default_rng(seed)
    labels = [g[0] for d in tune for g in d["gts"]]
    sizes = [((g[1][2] - g[1][0]) / d["rgb"].shape[1], (g[1][3] - g[1][1]) / d["rgb"].shape[0])
             for d in tune for g in d["gts"]]
    tp = fp = fn = 0
    for d, k in zip(test, n_per_image):
        H, W = d["rgb"].shape[:2]
        preds = []
        for _ in range(int(k)):
            w, h = sizes[rng.integers(len(sizes))]
            cx, cy = rng.uniform(w / 2, 1 - w / 2), rng.uniform(h / 2, 1 - h / 2)
            preds.append((labels[rng.integers(len(labels))], 1.0,
                          ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)))
        m = M.match(preds, d["gts"])
        t = sum(1 for _, g, _ in m if g is not None)
        tp += t
        fp += len(preds) - t
        fn += len(d["gts"]) - t
    return M.prf(tp, fp, fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", default="data/coco_tune")
    ap.add_argument("--test", default="data/coco_test_final")
    ap.add_argument("--dev", default="data/coco_val_subset")
    ap.add_argument("--out", default="results/split_protocol")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    det = P.get_detector()
    tune, test, dev = load_set(Path(a.tune)), load_set(Path(a.test)), load_set(Path(a.dev))
    print(f"tuning photos {len(tune)}, test photos {len(test)}, development photos {len(dev)}")

    # ---------------- 1. tuning: every (conf, iou) pair, on the tuning set only
    grid = []
    tune_preds = {}
    for iou in IOUS:
        tune_preds[iou] = predict_all(det, tune, iou)
        for c in CONFS:
            p, r, f, rb = prf_from(per_image_counts(tune_preds[iou], tune, c))
            grid.append({"iou": iou, "conf": c, "precision": p, "recall": r, "f1": f, "recall_big": rb})
    best_f1 = max(g["f1"] for g in grid)
    near = [g for g in grid if g["f1"] >= best_f1 - F1_SLACK]
    f1_rule = max(near, key=lambda g: (g["precision"], -g["conf"]))
    f1_peak = max(grid, key=lambda g: g["f1"])
    ok = [g for g in grid if g["precision"] >= P_FLOOR]
    chosen = max(ok, key=lambda g: (g["recall"], g["precision"]))
    print("chosen on tuning set:", chosen)

    # ---------------- 2. test: once, at the chosen setting
    test_preds = predict_all(det, test, chosen["iou"])
    rows = per_image_counts(test_preds, test, chosen["conf"])
    tp_, tr_, tf_, trb_ = prf_from(rows)
    test_map = map50(test_preds, test)
    ci = bootstrap(rows, test_preds, test)
    n_kept = rows[:, 0] + rows[:, 1]
    chance = chance_baseline(test, tune, n_kept)

    # ---------------- 3. what I'd have reported had I cheated (tuned on test), for the lesson only
    test_curve = []
    for c in CONFS:
        p, r, f, rb = prf_from(per_image_counts(test_preds, test, c))
        test_curve.append({"conf": c, "precision": p, "recall": r, "f1": f})
    cheat = max(test_curve, key=lambda g: g["f1"])
    old = next(g for g in test_curve if abs(g["conf"] - 0.35) < 1e-6)
    tune_curve = [g for g in grid if g["iou"] == chosen["iou"]]
    dev_preds = predict_all(det, dev, chosen["iou"])
    dp, dr, df, drb = prf_from(per_image_counts(dev_preds, dev, chosen["conf"]))

    res = {
        "n_tune": len(tune), "n_test": len(test),
        "n_test_boxes": int(sum(len(d["gts"]) for d in test)),
        "rule": f"highest recall among settings with tuning precision >= {P_FLOOR}",
        "chosen": chosen, "tune_f1_peak": f1_peak, "old_f1_rule_choice": f1_rule,
        "dev_at_chosen": {"precision": dp, "recall": dr, "f1": df, "recall_big": drb},
        "test_at_chosen": {"precision": tp_, "recall": tr_, "f1": tf_, "recall_big": trb_, "map50": test_map},
        "test_ci95": ci,
        "chance_baseline_test": dict(zip(["precision", "recall", "f1"], chance)),
        "test_best_f1_if_tuned_on_test": cheat, "test_at_old_0.35": old,
        "tune_curve": tune_curve, "test_curve": test_curve, "grid": grid,
    }
    (out / "metrics.json").write_text(json.dumps(res, indent=1))

    # ---------------- 4. plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([g["conf"] for g in tune_curve], [g["f1"] for g in tune_curve], "o-", label="tuning set (200 photos)")
    ax.plot([g["conf"] for g in test_curve], [g["f1"] for g in test_curve], "s--", label="final test set (100 photos)")
    ax.axvline(chosen["conf"], color="k", lw=1, ls=":")
    ax.text(chosen["conf"] + 0.01, ax.get_ylim()[0] + 0.02, f"chosen on tuning: {chosen['conf']}")
    ax.set_xlabel("confidence threshold")
    ax.set_ylabel("F1 (IoU ≥ 0.5)")
    ax.legend()
    ax.grid(alpha=.3)
    ax.set_title(f"F1 against threshold, NMS IoU {chosen['iou']}")
    fig.tight_layout()
    fig.savefig(out / "f1_vs_conf.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([g["recall"] for g in tune_curve], [g["precision"] for g in tune_curve], "o-", label="tuning")
    ax.plot([g["recall"] for g in test_curve], [g["precision"] for g in test_curve], "s--", label="test")
    ax.scatter([tr_], [tp_], s=120, c="red", zorder=5, label="my operating point (test)")
    ax.scatter([chance[1]], [chance[0]], s=80, marker="x", c="grey", label="random guessing")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "pr_tune_vs_test.png", dpi=130)
    plt.close(fig)

    # ---------------- 5. report
    def f(x):
        return f"{x:.3f}"
    L = [
        "# Threshold chosen on a tuning set, reported on a held-out test set", "",
        f"Tuning: {len(tune)} COCO val2017 photos. Final test: {len(test)} different COCO val2017 photos, "
        f"{res['n_test_boxes']} boxes. Development: my original {len(dev)} photos. No photo is in two sets.", "",
        f"Rule: {res['rule']}.", "",
        "## What the tuning set chose", "",
        f"* best F1 on tuning: {f(f1_peak['f1'])} at conf {f1_peak['conf']}, NMS IoU {f1_peak['iou']}",
        f"* my old F1 rule would pick conf {f1_rule['conf']}, IoU {f1_rule['iou']} "
        f"(tuning P {f(f1_rule['precision'])}); it raised spoken false objects, so I dropped it",
        f"* chosen: **conf {chosen['conf']}, NMS IoU {chosen['iou']}** (tuning P {f(chosen['precision'])}, "
        f"R {f(chosen['recall'])}, F1 {f(chosen['f1'])})", "",
        "## The number I report (test set, looked at once)", "",
        "| metric | value | 95 % CI (bootstrap over photos) |", "|---|---|---|",
        f"| precision | **{f(tp_)}** | {ci['precision'][0]} to {ci['precision'][1]} |",
        f"| recall | {f(tr_)} | {ci['recall'][0]} to {ci['recall'][1]} |",
        f"| F1 | {f(tf_)} | {ci['f1'][0]} to {ci['f1'][1]} |",
        f"| recall, objects ≥ 1 % of the photo | {f(trb_)} | {ci['recall_big'][0]} to {ci['recall_big'][1]} |",
        f"| mAP@0.5 | {f(test_map)} | {ci['map50'][0]} to {ci['map50'][1]} |", "",
        f"Same setting on my development set (optimistic, I debugged on it): P {f(dp)}, R {f(dr)}, F1 {f(df)}.", "",
        "## Is it guessing?", "",
        f"Random boxes with realistic classes and sizes, same count per photo: precision {f(chance[0])}, "
        f"recall {f(chance[1])}. My detector: precision {f(tp_)}.", "",
        "## What tuning on the test set would have shown (I don't report this)", "",
        f"* best F1 on the test set: {f(cheat['f1'])} at conf {cheat['conf']}",
        f"* honest F1 on the test set at the tuning choice: {f(tf_)}",
        f"* optimism I avoid by keeping the sets apart: {f(cheat['f1'] - tf_)} F1",
        f"* my old choice, 0.35, on the test set: P {f(old['precision'])}, R {f(old['recall'])}, F1 {f(old['f1'])}", "",
        "![](f1_vs_conf.png)", "", "![](pr_tune_vs_test.png)", "",
    ]
    (out / "report.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
