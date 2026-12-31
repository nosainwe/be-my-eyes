# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC.
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""I compare YOLO11s with YOLO26s on every COCO val2017 photo that played no part in my earlier choices.

  python -m eval.compare_detectors tune    --images <val2017 folder> --ann <instances_val2017.json>
  python -m eval.compare_detectors predict --images ... --ann ...
  python -m eval.compare_detectors speed   --images ... --ann ...     (run it with nothing else on the CPU)
  python -m eval.compare_detectors report  --images ... --ann ...

val2017 has 5,000 photos. My development, tuning and test sets use 400, so 4,600 are left.

A confidence of 0.40 doesn't mean the same thing in two different models, so one shared threshold is not a fair
test. I give YOLO26s its own confidence and NMS IoU with the same rule, the same grid and the same 200 tuning photos
as YOLO11s got: precision >= 0.80, then the highest recall. Only after that do I score the 4,600 photos. The report also
has numbers that don't depend on a threshold: mAP, and the recall each model reaches at precision 0.80.

YOLO26 has two heads. The ordinary one gives several boxes per object and needs NMS, like YOLO11, and it is what
Ultralytics (I used 8.4.268) runs by default. The other gives one box per object and skips NMS (nms=False). I test both.

It needs one extra package, pycocotools, for the official COCO score.

Outputs: results/detector_comparison/{tuning.json, speed.json, metrics.json, report.md, precision_recall.png}
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from eval import metrics as M

# name -> (weights, Ultralytics nms argument). None is the default head followed by NMS, False is the NMS-free head.
VARIANTS = {"yolo11s": ("yolo11s.pt", None), "yolo26s": ("yolo26s.pt", None), "yolo26s_nmsfree": ("yolo26s.pt", False)}
MODELS = list(VARIANTS)
TITLES = {"yolo11s": "YOLO11s", "yolo26s": "YOLO26s", "yolo26s_nmsfree": "YOLO26s, NMS-free head"}
SETS = ["coco_val_subset", "coco_tune", "coco_test_final"]
CONFS = [round(x, 2) for x in np.arange(0.05, 0.81, 0.05)]  # the same grid as tune_and_test.py
IOUS = [0.4, 0.5, 0.6, 0.7]
FROZEN_11 = {"conf": 0.40, "iou": 0.5}  # what my app uses
P_FLOOR = 0.80
OUT = Path("results/detector_comparison")
CACHE = Path("data/cache/detector_comparison")


def load_gt(ann):
    """Ground truth per photo id, with the photos I already used kept apart."""
    c = json.loads(Path(ann).read_text())
    names = {k["id"]: k["name"] for k in c["categories"]}
    gt = {i["id"]: {"file": i["file_name"], "wh": i["width"] * i["height"], "gts": [], "crowd": []}
          for i in c["images"]}
    for a in c["annotations"]:
        x, y, w, h = a["bbox"]
        d = gt[a["image_id"]]
        d["gts"].append((names[a["category_id"]], (x, y, x + w, y + h)))
        d["crowd"].append(bool(a["iscrowd"]))
        d.setdefault("big", []).append(a["area"] >= 0.01 * d["wh"])
    used = {s: [r["image_id"] for r in json.loads(Path(f"data/{s}/annotations.json").read_text())] for s in SETS}
    banned = {i for v in used.values() for i in v}
    fresh = sorted(set(gt) - banned)
    assert len(banned) == 400 and len(fresh) == 4600 and not banned & set(fresh)
    return c, gt, used, fresh


def _worker(job):
    import torch
    from ultralytics import YOLO

    from app.pipeline import load_image
    (weights, nms), folder, items, conf, iou = job
    model, out = YOLO(weights), {}
    model.predict(np.zeros((640, 640, 3), np.uint8), nms=nms, verbose=False)
    torch.set_num_threads(1)  # after the first predict, because Ultralytics sets its own thread count when it loads
    for i, f in items:
        # one photo at a time through load_image, exactly like my app
        rgb = load_image((Path(folder) / f).read_bytes())
        b = model.predict(rgb[..., ::-1], conf=conf, iou=iou, nms=nms, verbose=False)[0].boxes
        out[i] = [(model.names[int(k)], float(c), tuple(map(float, x)))
                  for x, c, k in zip(b.xyxy.numpy(), b.conf.numpy(), b.cls.numpy())]
    return out


def predict(name, folder, gt, ids, iou, workers=4, conf=0.001):
    jobs = [(VARIANTS[name], folder, [(i, gt[i]["file"]) for i in ids[w::workers]], conf, iou) for w in range(workers)]
    out = {}
    with ProcessPoolExecutor(workers) as ex:
        for part in ex.map(_worker, jobs):
            out.update(part)
    assert set(out) == set(ids)
    return out


def match_all(preds, gt, ids, skip_crowd=False):
    """One matching per photo. Greedy matching goes from the highest confidence down, so a threshold can be applied
    afterwards without changing any match. Returns arrays: photo index, class, conf, tp, matched a big object."""
    rows, classes = [], {}
    for n, i in enumerate(ids):
        g = gt[i]
        idx = [k for k in range(len(g["gts"])) if not (skip_crowd and g["crowd"][k])]
        gts = [g["gts"][k] for k in idx]
        p = [x for x in preds[i] if x[1] >= 0.01]
        for pi, gi, _ in M.match(p, gts):
            lab, c, b = p[pi]
            if gi is None and skip_crowd and in_crowd(lab, b, g):
                continue  # COCO's rule: a box inside a "crowd" region counts neither for nor against
            rows.append((n, classes.setdefault(lab, len(classes)), c, gi is not None,
                         gi is not None and g["big"][idx[gi]]))
    a = np.array(rows, float)
    ngt = np.array([sum(not (skip_crowd and c) for c in gt[i]["crowd"]) for i in ids], float)
    nbig = np.array([sum(b and not (skip_crowd and c) for b, c in zip(gt[i].get("big", []), gt[i]["crowd"]))
                     for i in ids], float)
    return {"n": a[:, 0].astype(int), "cls": a[:, 1].astype(int), "conf": a[:, 2], "tp": a[:, 3] > 0,
            "big": a[:, 4] > 0, "ngt": ngt, "nbig": nbig, "classes": classes}


def in_crowd(lab, b, g):
    area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
    for (gl, gb), c in zip(g["gts"], g["crowd"]):
        if c and gl == lab:
            ix = max(0, min(b[2], gb[2]) - max(b[0], gb[0]))
            iy = max(0, min(b[3], gb[3]) - max(b[1], gb[1]))
            if ix * iy / area >= 0.5:
                return True
    return False


def counts(m, conf):
    k, N = m["conf"] >= conf, len(m["ngt"])
    tp = np.bincount(m["n"][k & m["tp"]], minlength=N)
    kept = np.bincount(m["n"][k], minlength=N)
    big = np.bincount(m["n"][k & m["big"]], minlength=N)
    return np.stack([tp, kept - tp, m["ngt"] - tp, big, m["nbig"]], 1).astype(float)


def prf(rows, w=None):
    s = rows.sum(0) if w is None else w @ rows
    p, r, f = M.prf(*s[:3])
    return {"precision": float(p), "recall": float(r), "f1": float(f), "recall_big": float(s[3] / max(s[4], 1))}


def recall_at_precision(m, w=None, floor=P_FLOOR):
    """The highest recall a model reaches while precision stays at or above the floor, over every threshold."""
    o = np.argsort(-m["conf"], kind="stable")
    ww = np.ones(len(m["ngt"])) if w is None else w
    v = ww[m["n"][o]]
    tp, n = np.cumsum(v * m["tp"][o]), np.cumsum(v)
    ok = np.flatnonzero((tp / np.maximum(n, 1e-9) >= floor) & (n > 0))
    if not len(ok):
        return 0.0, 1.0
    return float(tp[ok[-1]] / (ww @ m["ngt"])), float(m["conf"][o][ok[-1]])


def ap50(m, gtc, w=None):
    """mAP@0.5 with 101-point interpolation. w holds how often each photo was drawn in a bootstrap resample."""
    ww = np.ones(len(m["ngt"])) if w is None else w
    aps = []
    for lab, per in gtc.items():
        total = ww @ per
        if total == 0:
            continue
        k = m["cls"] == m["classes"].get(lab, -1)
        o = np.argsort(-m["conf"][k], kind="stable")
        v, t = ww[m["n"][k][o]], m["tp"][k][o]
        tp, n = np.cumsum(v * t), np.cumsum(v)
        if not len(tp):
            aps.append(0.0)
            continue
        prec = np.maximum.accumulate((tp / np.maximum(n, 1e-9))[::-1])[::-1]
        idx = np.searchsorted(tp / total, np.linspace(0, 1, 101), side="left")
        aps.append(float(np.append(prec, 0.0)[np.minimum(idx, len(prec))].sum() / 101))
    return float(np.mean(aps))


def class_counts(gt, ids):
    out = defaultdict(lambda: np.zeros(len(ids)))
    for n, i in enumerate(ids):
        for lab, _ in gt[i]["gts"]:
            out[lab][n] += 1
    return dict(out)


def coco_map(coco, preds, ids):
    """The official COCO evaluator (mAP50-95), so I can check myself against the published figures."""
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    cid = {k["name"]: k["id"] for k in coco["categories"]}
    dt = [{"image_id": i, "category_id": cid[lab], "score": c, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]}
          for i in ids for lab, c, b in preds[i]]
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO()
        g.dataset = coco
        g.createIndex()
        e = COCOeval(g, g.loadRes(dt), "bbox")
        e.params.imgIds = list(ids)
        e.evaluate()
        e.accumulate()
        e.summarize()
    return {"map50_95": float(e.stats[0]), "map50": float(e.stats[1]), "small": float(e.stats[3]),
            "medium": float(e.stats[4]), "large": float(e.stats[5])}


def cmd_tune(a, gt, used):
    ids, res = used["coco_tune"], {}
    for name in MODELS:
        grid = []
        for iou in ([None] if name == "yolo26s_nmsfree" else IOUS):  # without NMS there is no NMS IoU to choose
            m = match_all(predict(name, a.images, gt, ids, iou or 0.5), gt, ids)
            grid += [{"iou": iou, "conf": c, **prf(counts(m, c))} for c in CONFS]
        pick = max((g for g in grid if g["precision"] >= P_FLOOR), key=lambda g: (g["recall"], g["precision"]))
        res[name] = {"chosen": pick, "grid": grid}
        print(name, pick, flush=True)
    assert {k: res["yolo11s"]["chosen"][k] for k in FROZEN_11} == FROZEN_11, "YOLO11s no longer gives my frozen setting"
    (OUT / "tuning.json").write_text(json.dumps(res, indent=1))


def cached(name, iou):
    return CACHE / f"{name}_{iou}.pkl"


def cmd_predict(a, gt, fresh):
    CACHE.mkdir(parents=True, exist_ok=True)
    tuning = json.loads((OUT / "tuning.json").read_text())
    # The extra YOLO11s run at 0.7 uses Ultralytics' validation default. I need it only to check their published mAP.
    for name, iou in [(k, tuning[k]["chosen"]["iou"]) for k in MODELS] + [("yolo11s", 0.7), ("yolo26s", 0.7)]:
        if cached(name, iou).exists():
            continue
        t = time.time()
        p = predict(name, a.images, gt, fresh, iou or 0.5)
        cached(name, iou).write_bytes(pickle.dumps(p))
        print(name, iou, len(p), "photos", round(time.time() - t), "s", flush=True)


def cmd_speed(a, gt, fresh, n=100):
    """Seconds per photo on my CPU. The models take turns on each photo, so background noise hits all of them."""
    import torch
    from ultralytics import YOLO

    from app.pipeline import load_image
    models = {k: YOLO(VARIANTS[k][0]) for k in MODELS}
    ids = [int(i) for i in np.random.default_rng(0).choice(fresh, n + 5, replace=False)]
    t = {k: [] for k in MODELS}
    for j, i in enumerate(ids):
        rgb = load_image((Path(a.images) / gt[i]["file"]).read_bytes())
        for k in (MODELS if j % 2 else MODELS[::-1]):
            s = time.perf_counter()
            models[k].predict(rgb[..., ::-1], conf=0.4, iou=0.5, nms=VARIANTS[k][1], verbose=False)
            if j >= 5:  # the first 5 photos are warm-up
                t[k].append(time.perf_counter() - s)
    res = {"threads": torch.get_num_threads(), "photos": n, **{k: M.summarise(v) for k, v in t.items()},
           "median_ratio_to_11": {k: float(np.median(np.array(t[k]) / np.array(t["yolo11s"]))) for k in MODELS[1:]}}
    (OUT / "speed.json").write_text(json.dumps(res, indent=1))
    print(res)


def cmd_report(a, coco, gt, fresh, n_boot=1000):
    tuning = json.loads((OUT / "tuning.json").read_text())
    thr = {k: tuning[k]["chosen"]["conf"] for k in MODELS}
    preds = {k: pickle.loads(cached(k, tuning[k]["chosen"]["iou"]).read_bytes()) for k in MODELS}
    ms = {k: match_all(preds[k], gt, fresh) for k in MODELS}
    mc = {k: match_all(preds[k], gt, fresh, skip_crowd=True) for k in MODELS}
    gtc = class_counts(gt, fresh)
    rows = {k: counts(ms[k], thr[k]) for k in MODELS}
    res = {"photos": len(fresh), "boxes": int(ms["yolo11s"]["ngt"].sum()), "thresholds": thr, "models": {}}
    for k in MODELS:
        rp, rc = recall_at_precision(ms[k])
        res["models"][k] = {
            "at_own_threshold": prf(rows[k]), "at_0.40": prf(counts(ms[k], 0.40)),
            "at_own_threshold_crowd_ignored": prf(counts(mc[k], thr[k])),
            "recall_at_p80": rp, "conf_at_p80": rc, "map50_my_code": ap50(ms[k], gtc),
            "coco_app_nms": coco_map(coco, preds[k], fresh),
            "curve": [{"conf": c, **prf(counts(ms[k], c))} for c in CONFS]}
    for k in MODELS[:2]:
        res["models"][k]["coco_nms_0.7"] = coco_map(coco, pickle.loads(cached(k, 0.7).read_bytes()), fresh)

    # Paired bootstrap: each resample draws whole photos, the same ones for every model. The photos' difficulty then
    # cancels out, and the interval is about the difference between the models.
    rng, N = np.random.default_rng(0), len(fresh)
    one, diff = [{k: defaultdict(list) for k in MODELS} for _ in range(2)]
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, N, N), minlength=N).astype(float)
        s = {}
        for k in MODELS:
            s[k] = {**prf(rows[k], w), "recall_at_p80": recall_at_precision(ms[k], w)[0]}
            if b < 200:  # mAP is slower, 200 resamples is enough for an interval
                s[k]["map50"] = ap50(ms[k], gtc, w)
            for q, v in s[k].items():
                one[k][q].append(v)
        for k in MODELS[1:]:
            for q in s[k]:
                diff[k][q].append(s[k][q] - s["yolo11s"][q])

    def ci(v):
        return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    for k in MODELS:
        res["models"][k]["ci95"] = {q: ci(v) for q, v in one[k].items()}
    res["difference_to_11_ci95"] = {k: {q: ci(v) for q, v in diff[k].items()} for k in MODELS[1:]}

    # per class, at each model's own threshold
    per = {}
    for lab, g in gtc.items():
        e = {"boxes": int(g.sum())}
        for k in MODELS:
            q = (ms[k]["cls"] == ms[k]["classes"].get(lab, -1)) & (ms[k]["conf"] >= thr[k])
            tp = int((q & ms[k]["tp"]).sum())
            e[k] = {"precision": tp / max(int(q.sum()), 1), "recall": tp / g.sum()}
        per[lab] = e
    res["per_class"] = per
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))
    plot(ms, rows)
    write_report(res, tuning, json.loads((OUT / "speed.json").read_text()))


def write_report(res, tuning, speed):
    m, d = res["models"], res["difference_to_11_ci95"]

    def row(title, f):
        return f"| {title} | " + " | ".join(f(k) for k in MODELS) + " |"

    def val(q, src=None):
        def f(k):
            v = m[k][q] if src is None else m[k][src][q]
            lo, hi = m[k]["ci95"][{"map50_my_code": "map50"}.get(q, q)]
            return f"{v:.3f} ({lo:.3f} to {hi:.3f})"
        return f

    def delta(q, src=None):
        def f(k):
            if k == "yolo11s":
                return "0"
            a, b = [(m[x][q] if src is None else m[x][src][q]) for x in (k, "yolo11s")]
            lo, hi = d[k][{"map50_my_code": "map50"}.get(q, q)]
            return f"{a - b:+.3f} ({lo:+.3f} to {hi:+.3f})"
        return f
    head, line = "| | " + " | ".join(TITLES[k] for k in MODELS) + " |", "|---|" + "---|" * len(MODELS)
    own = "at_own_threshold"
    L = ["# YOLO11s against YOLO26s", "",
         f"{res['photos']:,} COCO val2017 photos with {res['boxes']:,} boxes. None of them is in my development, tuning "
         "or first test set. Brackets hold 95 % intervals, from a bootstrap over whole photos.", "",
         "## Settings, chosen on my 200 tuning photos", "",
         f"Rule for every model: precision >= {P_FLOOR}, then the highest recall.", "", head, line,
         row("confidence", lambda k: str(tuning[k]["chosen"]["conf"])),
         row("NMS IoU", lambda k: str(tuning[k]["chosen"]["iou"] or "not used")),
         row("tuning precision", lambda k: f"{tuning[k]['chosen']['precision']:.3f}"),
         row("tuning recall", lambda k: f"{tuning[k]['chosen']['recall']:.3f}"), "",
         "## Scores on the large test", "", head, line,
         row("precision", val("precision", own)), row("recall", val("recall", own)), row("F1", val("f1", own)),
         row("recall, objects >= 1 % of the photo", val("recall_big", own)),
         row(f"best recall at precision {P_FLOOR}", val("recall_at_p80")), row("mAP@0.5, my code", val("map50_my_code")),
         row("mAP50-95, COCO evaluator", lambda k: f"{m[k]['coco_app_nms']['map50_95']:.3f}"),
         row("mAP50-95, small / medium / large objects",
             lambda k: " / ".join(f"{m[k]['coco_app_nms'][q]:.3f}" for q in ("small", "medium", "large"))),
         row("precision / recall with COCO's crowd regions ignored", lambda k: " / ".join(
             f"{m[k]['at_own_threshold_crowd_ignored'][q]:.3f}" for q in ("precision", "recall"))),
         row("median seconds per photo", lambda k: f"{speed[k]['p50']:.3f}"), "",
         f"Speed: {speed['photos']} photos, {speed['threads']} CPU threads, the models taking turns.", "",
         "## Difference to YOLO11s on the same photos", "", head, line,
         row("precision", delta("precision", own)), row("recall", delta("recall", own)), row("F1", delta("f1", own)),
         row(f"best recall at precision {P_FLOOR}", delta("recall_at_p80")), row("mAP@0.5", delta("map50_my_code")), "",
         "An interval that contains 0 means I can't tell the two apart on that metric.", "",
         "## Check against the published figures", "",
         f"With Ultralytics' default NMS IoU of 0.7 I get mAP50-95 {m['yolo11s']['coco_nms_0.7']['map50_95']:.3f} for "
         f"YOLO11s and {m['yolo26s']['coco_nms_0.7']['map50_95']:.3f} for YOLO26s. They publish 0.470 and 0.486 on all "
         "5,000 photos.", "", "![](precision_recall.png)", "",
         "## Per class, at the chosen settings (classes with 100 boxes or more)", "",
         "| class | boxes | YOLO11s P | YOLO11s R | YOLO26s P | YOLO26s R |", "|---|---|---|---|---|---|"]
    for lab, e in sorted(res["per_class"].items(), key=lambda x: -x[1]["boxes"]):
        if e["boxes"] >= 100:
            L.append(f"| {lab} | {e['boxes']} | " + " | ".join(
                f"{e[k][q]:.2f}" for k in MODELS[:2] for q in ("precision", "recall")) + " |")
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:48]))


def plot(ms, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    for k, col in zip(MODELS, ["#2563eb", "#d97706", "#6b7280"]):
        m = ms[k]
        o = np.argsort(-m["conf"], kind="stable")
        tp = np.cumsum(m["tp"][o])
        r, p = tp / m["ngt"].sum(), tp / np.arange(1, len(o) + 1)
        ax.plot(r[200:], p[200:], color=col, label=TITLES[k])
        q = prf(rows[k])
        ax.scatter([q["recall"]], [q["precision"]], color=col, s=60, zorder=5)
    ax.axhline(P_FLOOR, color="grey", ls=":", lw=1)
    ax.set(xlabel="recall", ylabel="precision", xlim=(0, 0.9), ylim=(0.3, 1),
           title="4,600 COCO photos, dots = my chosen settings")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "precision_recall.png", dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["tune", "predict", "speed", "report"])
    ap.add_argument("--images", required=True)
    ap.add_argument("--ann", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    coco, gt, used, fresh = load_gt(a.ann)
    if a.step == "tune":
        cmd_tune(a, gt, used)
    elif a.step == "predict":
        cmd_predict(a, gt, fresh)
    elif a.step == "speed":
        cmd_speed(a, gt, fresh)
    else:
        cmd_report(a, coco, gt, fresh)


if __name__ == "__main__":
    main()
