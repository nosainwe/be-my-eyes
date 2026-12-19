# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""I analyse my hazard fine-tune: loss curves, the overfitting demo, the threshold choice on validation, and one
final run on the test set.

  python -m eval.hazard_report        (after eval/train_hazards.sh)

What each split does here:
  * train (1,500 photos): the weights learn from it.
  * validation (300): Ultralytics scores it after every epoch; early stopping and "best.pt" use it. I also pick the
    confidence threshold on it. So validation numbers are biased upwards, and I don't report them as my result.
  * test (400): run once, at the end, with the weights and threshold frozen. That's the number I report.

Threshold rule for hazards, fixed before looking at the test set: the highest F2 on validation. F2 weights recall
twice as much as precision. For COCO objects I protect precision (a false cup is a spoken lie), but for a staircase
the cost flips: missing real stairs is worse than a false "possible stairs ahead".

Outputs: results/hazards/{report.md, metrics.json, losses.png, overfit_demo.png, per_class.png}, models/hazards.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from eval import metrics as M

NAMES = ["stairs", "pole", "manhole", "guard rail", "crosswalk", "traffic cone"]
CONFS = [round(x, 2) for x in np.arange(0.05, 0.81, 0.05)]


def read_csv(p: Path):
    rows = list(csv.DictReader(open(p)))
    return [{k.strip(): float(v) for k, v in r.items()} for r in rows]


def load_split(root: Path, split: str):
    data = []
    for ip in sorted((root / "images" / split).glob("*.jpg")):
        w, h = Image.open(ip).size
        gts = []
        for line in (root / "labels" / split / (ip.stem + ".txt")).read_text().split("\n"):
            p = line.split()
            if len(p) >= 5:
                c, x, y, bw, bh = int(p[0]), *map(float, p[1:5])
                gts.append((NAMES[c], [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]))
        data.append({"path": ip, "gts": gts})
    return data


def predict(model, data, imgsz):
    out = []
    for d in data:
        r = model.predict(str(d["path"]), conf=0.01, iou=0.5, imgsz=imgsz, verbose=False)[0]
        out.append([(NAMES[int(k)], float(c), tuple(map(float, b)))
                    for b, c, k in zip(r.boxes.xyxy.numpy(), r.boxes.conf.numpy(), r.boxes.cls.numpy())])
    return out


def counts(preds, data, conf, idx=None):
    idx = range(len(data)) if idx is None else idx
    tp = fp = fn = 0
    per = Counter()
    for i in idx:
        keep = [p for p in preds[i] if p[1] >= conf]
        m = M.match(keep, data[i]["gts"])
        t = sum(1 for _, g, _ in m if g is not None)
        tp += t
        fp += len(keep) - t
        fn += len(data[i]["gts"]) - t
        for pi, gi, _ in m:
            per[(keep[pi][0], "tp" if gi is not None else "fp")] += 1
        for gl, _ in data[i]["gts"]:
            per[(gl, "gt")] += 1
    return tp, fp, fn, per


def fbeta(p, r, b):
    return (1 + b * b) * p * r / (b * b * p + r) if p + r else 0.0


def ap_per_class(preds, data, idx=None):
    idx = range(len(data)) if idx is None else idx
    scores, ngt = defaultdict(list), Counter()
    for i in idx:
        for pi, gi, _ in M.match(preds[i], data[i]["gts"]):
            scores[preds[i][pi][0]].append((preds[i][pi][1], gi is not None))
        for gl, _ in data[i]["gts"]:
            ngt[gl] += 1
    return {c: M.average_precision(scores[c], ngt[c]) for c in NAMES if ngt[c]}, ngt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/hazards")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/hazards")
    ap.add_argument("--imgsz", type=int, default=512)
    a = ap.parse_args()
    root, runs, out = Path(a.data), Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ultralytics import YOLO

    # ---------------- 1. the training curves
    hist = read_csv(runs / "hazard_main" / "results.csv")
    ep = [int(r["epoch"]) for r in hist]
    tl = [r["train/box_loss"] + r["train/cls_loss"] + r["train/dfl_loss"] for r in hist]
    vl = [r["val/box_loss"] + r["val/cls_loss"] + r["val/dfl_loss"] for r in hist]
    m50 = [r["metrics/mAP50(B)"] for r in hist]
    m5095 = [r["metrics/mAP50-95(B)"] for r in hist]
    best_i = int(np.argmax(m5095))  # Ultralytics' fitness in this version is mAP50-95 alone
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].plot(ep, tl, "o-", ms=3, label="training loss (box + cls + dfl)")
    ax[0].plot(ep, vl, "s-", ms=3, label="validation loss")
    ax[0].axvline(ep[best_i], color="k", ls=":", lw=1)
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("loss")
    ax[0].legend()
    ax[0].grid(alpha=.3)
    ax[0].set_title("Hazard fine-tune: losses")
    ax[1].plot(ep, m50, "o-", ms=3, label="val mAP50")
    ax[1].plot(ep, m5095, "s-", ms=3, label="val mAP50-95")
    ax[1].axvline(ep[best_i], color="k", ls=":", lw=1)
    ax[1].text(ep[best_i] + 0.3, 0.02, f"best epoch {ep[best_i]}")
    ax[1].set_xlabel("epoch")
    ax[1].legend()
    ax[1].grid(alpha=.3)
    ax[1].set_title("Validation metrics (used to choose, not reported)")
    fig.tight_layout()
    fig.savefig(out / "losses.png", dpi=130)
    plt.close(fig)

    # ---------------- 2. the overfitting demo
    ov = None
    ovp = runs / "overfit_tiny" / "results.csv"
    if ovp.exists():
        h2 = read_csv(ovp)
        e2 = [int(r["epoch"]) for r in h2]
        t2 = [r["train/box_loss"] + r["train/cls_loss"] + r["train/dfl_loss"] for r in h2]
        v2 = [r["val/box_loss"] + r["val/cls_loss"] + r["val/dfl_loss"] for r in h2]
        mm2 = [r["metrics/mAP50(B)"] for r in h2]
        vmin = int(np.argmin(v2))
        ov = {"epochs": len(e2), "train_loss_first": t2[0], "train_loss_last": t2[-1],
              "val_loss_min": v2[vmin], "val_loss_min_epoch": e2[vmin], "val_loss_last": v2[-1],
              "val_map50_best": max(mm2), "val_map50_best_epoch": e2[int(np.argmax(mm2))], "val_map50_last": mm2[-1],
              "full_run_val_map50_best": max(m50)}
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
        ax[0].plot(e2, t2, "o-", ms=3, label="training loss (100 photos, no augmentation)")
        ax[0].plot(e2, v2, "s-", ms=3, label="validation loss (300 unseen photos)")
        ax[0].axvline(e2[vmin], color="k", ls=":", lw=1)
        ax[0].text(e2[vmin] - 0.8, v2[vmin] + 2.5, f"val loss lowest at epoch {e2[vmin]}", ha="right")
        ax[0].set_xlabel("epoch")
        ax[0].set_ylabel("loss")
        ax[0].legend(loc="upper right")
        ax[0].grid(alpha=.3)
        ax[0].set_title("Overfitting on purpose")
        ax[1].plot(e2, mm2, "o-", ms=3, label="val mAP50, 100 photos, no augmentation")
        ax[1].plot(ep, m50, "s-", ms=3, label="val mAP50, 1,500 photos, augmented")
        ax[1].set_xlabel("epoch")
        ax[1].legend()
        ax[1].grid(alpha=.3)
        ax[1].set_title("More data and augmentation generalise better")
        fig.tight_layout()
        fig.savefig(out / "overfit_demo.png", dpi=130)
        plt.close(fig)

    # ---------------- 3. weights frozen: copy best.pt into the app
    best = runs / "hazard_main" / "weights" / "best.pt"
    Path("models").mkdir(exist_ok=True)
    shutil.copy(best, "models/hazards.pt")
    from ultralytics.utils.torch_utils import strip_optimizer

    strip_optimizer("models/hazards.pt")  # drop the optimiser state: about 26 MB down to about 5 MB
    model = YOLO(str(best))

    # ---------------- 4. threshold on VALIDATION (F2)
    val, test = load_split(root, "val"), load_split(root, "test")
    vp = predict(model, val, a.imgsz)
    vcurve = []
    for c in CONFS:
        tp, fp, fn, _ = counts(vp, val, c)
        p, r, f1 = M.prf(tp, fp, fn)
        vcurve.append({"conf": c, "precision": p, "recall": r, "f1": f1, "f2": fbeta(p, r, 2)})
    chosen = max(vcurve, key=lambda g: g["f2"])

    # ---------------- 5. TEST, once
    tp_ = predict(model, test, a.imgsz)
    dups = set(json.loads((root / "near_duplicates.json").read_text()).get("test", [])) if (root / "near_duplicates.json").exists() else set()
    clean = [i for i, d in enumerate(test) if d["path"].name not in dups]

    def summary(idx=None):
        tp, fp, fn, per = counts(tp_, test, chosen["conf"], idx)
        p, r, f1 = M.prf(tp, fp, fn)
        aps, ngt = ap_per_class(tp_, test, idx)
        pc = {}
        for c in NAMES:
            if ngt[c]:
                ptp, pfp = per[(c, "tp")], per[(c, "fp")]
                pc[c] = {"n_gt": ngt[c], "ap50": aps[c], "precision": ptp / (ptp + pfp) if ptp + pfp else 0.0,
                         "recall": ptp / ngt[c]}
        return {"precision": p, "recall": r, "f1": f1, "f2": fbeta(p, r, 2), "map50": float(np.mean(list(aps.values()))),
                "per_class": pc, "n_images": len(test) if idx is None else len(idx)}

    full, cl = summary(), summary(clean)
    rng = np.random.default_rng(0)
    boot = defaultdict(list)
    for _ in range(1000):
        idx = rng.integers(0, len(test), len(test))
        t, f, n, _ = counts(tp_, test, chosen["conf"], idx)
        p, r, _ = M.prf(t, f, n)
        boot["precision"].append(p)
        boot["recall"].append(r)
    ci = {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] for k, v in boot.items()}
    # cross-check with Ultralytics' own validator on the test split (mAP50-95 is the official COCO-style metric)
    uv = model.val(data=str(root / "data.yaml"), split="test", imgsz=a.imgsz, batch=16, device="cpu", verbose=False, plots=False)
    ultra = {"map50": float(uv.box.map50), "map50_95": float(uv.box.map)}
    # speed on CPU
    import time
    t0 = time.perf_counter()
    for d in test[:30]:
        model.predict(str(d["path"]), conf=chosen["conf"], imgsz=a.imgsz, verbose=False)
    speed = (time.perf_counter() - t0) / 30

    fig, ax = plt.subplots(figsize=(7, 3.8))
    cs = [c for c in NAMES if c in full["per_class"]]
    ax.bar(cs, [full["per_class"][c]["ap50"] for c in cs], color="#4f46e5")
    for i, c in enumerate(cs):
        ax.text(i, full["per_class"][c]["ap50"] + 0.02, f"n={full['per_class'][c]['n_gt']}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("AP50 on the test set")
    ax.set_title("Hazard detector, per class (test, run once)")
    fig.tight_layout()
    fig.savefig(out / "per_class.png", dpi=130)
    plt.close(fig)

    # a few test photos with my predictions (solid) and the true boxes (dashed), one per class where possible
    picks, seen = [], set()
    for i, d in enumerate(test):
        labs = {g[0] for g in d["gts"]}
        new = labs - seen
        if new and d["path"].name not in dups:
            picks.append(i)
            seen |= labs
        if len(picks) == 6:
            break
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, i in zip(axs.flat, picks):
        d = test[i]
        ax.imshow(Image.open(d["path"]).convert("RGB"))
        ax.axis("off")
        for gl, b in d["gts"]:
            ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="white", lw=1.5, ls="--"))
        for lab, c, b in tp_[i]:
            if c >= chosen["conf"]:
                ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="#e11d48", lw=2.5))
                ax.text(b[0], b[1] - 4, f"{lab} {c:.2f}", color="white", fontsize=9, bbox=dict(fc="#e11d48", ec="none", pad=1))
        ax.set_title("true: " + ", ".join(sorted({g[0] for g in d["gts"]})), fontsize=10)
    fig.suptitle("Hazard detector on test photos: red = my prediction, white dashed = true box", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "samples.jpg", dpi=90)
    plt.close(fig)

    res = {"epochs_run": len(ep), "best_epoch": ep[best_i], "val_at_best": {"map50": m50[best_i], "map50_95": m5095[best_i]},
           "train_loss_first_last": [tl[0], tl[-1]], "val_loss_first_last": [vl[0], vl[-1]],
           "val_loss_min_epoch": ep[int(np.argmin(vl))],
           "threshold_rule": "max F2 on validation", "chosen": chosen, "val_curve": vcurve,
           "test": full, "test_ci95": ci, "test_without_near_duplicates": cl, "n_near_duplicates": len(dups),
           "ultralytics_test": ultra, "cpu_s_per_photo": speed, "overfit_demo": ov}
    (out / "metrics.json").write_text(json.dumps(res, indent=1))

    def f(x):
        return f"{x:.3f}"
    L = ["# Hazard detector: YOLO11n fine-tuned on 6 mobility hazards", "",
         "ROD sidewalk dataset (MIT licence). Train 1,500 photos, validation 300, test 400, ROD's own split.", "",
         "## Training", "",
         f"* {len(ep)} epochs run (limit 40, early stopping patience 10). Best epoch by validation mAP50-95: **{ep[best_i]}**, "
         f"kept as `models/hazards.pt`.",
         f"* training loss {f(tl[0])} → {f(tl[-1])}; validation loss {f(vl[0])} → {f(vl[-1])} (lowest at epoch {ep[int(np.argmin(vl))]}).",
         f"* validation at the best epoch: mAP50 {f(m50[best_i])}, mAP50-95 {f(m5095[best_i])}. I used it to choose, so I don't report it.", "",
         "![](losses.png)", "",
         "## Threshold, chosen on validation", "",
         f"Rule: highest F2 (recall counts double). Chosen: **conf {chosen['conf']}** "
         f"(validation P {f(chosen['precision'])}, R {f(chosen['recall'])}).", "",
         "## Test set, run once", "",
         "| | all 400 test photos | without the near-duplicates of training photos |", "|---|---|---|",
         f"| photos | {full['n_images']} | {cl['n_images']} |",
         f"| precision | **{f(full['precision'])}** (95 % CI {ci['precision'][0]}-{ci['precision'][1]}) | {f(cl['precision'])} |",
         f"| recall | **{f(full['recall'])}** (95 % CI {ci['recall'][0]}-{ci['recall'][1]}) | {f(cl['recall'])} |",
         f"| F1 | {f(full['f1'])} | {f(cl['f1'])} |",
         f"| mAP50 (my code) | {f(full['map50'])} | {f(cl['map50'])} |",
         f"| mAP50 / mAP50-95 (Ultralytics validator) | {f(ultra['map50'])} / {f(ultra['map50_95'])} | |", "",
         "| class | test boxes | AP50 | precision | recall |", "|---|---|---|---|---|"]
    for c in cs:
        pc = full["per_class"][c]
        L.append(f"| {c} | {pc['n_gt']} | {f(pc['ap50'])} | {f(pc['precision'])} | {f(pc['recall'])} |")
    L += ["", "![](per_class.png)", "", "![](samples.jpg)", "", f"CPU time: {speed:.3f} s per photo at {a.imgsz} px.", ""]
    if ov:
        L += ["## Overfitting, on purpose", "",
              f"Same model, 100 training photos, no augmentation, {ov['epochs']} epochs, no early stopping.", "",
              f"* training loss {f(ov['train_loss_first'])} → {f(ov['train_loss_last'])}",
              f"* validation loss lowest at epoch {ov['val_loss_min_epoch']} ({f(ov['val_loss_min'])}), {f(ov['val_loss_last'])} at the end",
              f"* best validation mAP50 {f(ov['val_map50_best'])} (epoch {ov['val_map50_best_epoch']}), against "
              f"{f(ov['full_run_val_map50_best'])} for the full run", "", "![](overfit_demo.png)", ""]
    (out / "report.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
