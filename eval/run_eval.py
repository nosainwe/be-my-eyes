# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC.
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""I evaluate the whole pipeline on my COCO subset and write a metrics report.

  python -m eval.run_eval --data data/coco_val_subset                       # perception + rules, offline
  python -m eval.run_eval --data data/coco_val_subset --provider groq --vlm # + grounded LLM vs free-form VLM

Outputs (results/<name>/): metrics.json, per_image.jsonl, report.md, gallery.html, vis/*.jpg
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from app import describe as D
from app import grounding
from app.config import SETTINGS
from app.depth import normalise
from app.fusion import fuse, object_depth, scene_payload, _sector
from app import pipeline as P
from eval import metrics as M

from eval.download_coco import NAMES as _COCO_NAMES
COCO_VOCAB = set(_COCO_NAMES)  # CHAIR against COCO can only judge COCO classes
SWEEP = [0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7]  # for the curve only; I choose the threshold in tune_and_test.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/coco_val_subset")
    ap.add_argument("--provider", default="template")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--detail", default="brief")
    ap.add_argument("--depth", default=SETTINGS.depth_backend)
    ap.add_argument("--depth-compare", default="dpt-hybrid-midas", help="second depth model for agreement ('' to skip)")
    ap.add_argument("--vlm", action="store_true", help="also run the free-form VLM baseline")
    ap.add_argument("--ocr", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=0.0, help="pause between API calls (free-tier rate limits)")
    ap.add_argument("--out", default="")
    ap.add_argument("--gallery", type=int, default=24)
    a = ap.parse_args()

    data = Path(a.data)
    recs = json.loads((data / "annotations.json").read_text())
    if a.limit:
        recs = recs[: a.limit]
    name = a.out or f"{a.provider}_{a.depth}"
    out = Path("results") / name
    (out / "vis").mkdir(parents=True, exist_ok=True)

    det = P.get_detector()
    dm = P.get_depth(a.depth)
    dc = P.get_depth(a.depth_compare) if a.depth_compare else None
    # warm-up, so I don't count model loading as latency
    _w = P.load_image((data / "images" / recs[0]["file"]).read_bytes())
    det(_w)
    dm(_w)

    sweep = {t: Counter() for t in SWEEP}
    ap_scores, ap_ngt = defaultdict(list), Counter()
    pos_agree, pos_tot = 0, 0
    lat = defaultdict(list)
    depth_sp, depth_pair, persp_sp = [], [], []
    bands = Counter()
    desc_rows, vlm_rows = [], []
    hazard_imgs = 0
    big_found = big_total = 0
    per_image = []

    for k, r in enumerate(recs):
        rgb = P.load_image((data / "images" / r["file"]).read_bytes())
        scale = rgb.shape[1] / r["width"]  # load_image may shrink the photo; the GT boxes have to follow
        gts = [(o["label"], [v * scale for v in o["box"]]) for o in r["objects"]]

        t = time.perf_counter()
        dets_low = det(rgb, conf=0.05)
        lat["detection_s"].append(time.perf_counter() - t)

        # --- detection metrics at several confidence thresholds + AP50
        for thr in SWEEP:
            preds = [(d.label, d.conf, d.box) for d in dets_low if d.conf >= thr]
            m = M.match(preds, gts)
            tp = sum(1 for _, g, _ in m if g is not None)
            sweep[thr].update(tp=tp, fp=len(preds) - tp, fn=len(gts) - tp)
        preds_all = [(d.label, d.conf, d.box) for d in dets_low]
        for pi, gi, _ in M.match(preds_all, gts):
            ap_scores[preds_all[pi][0]].append((preds_all[pi][1], gi is not None))
        for gl, _ in gts:
            ap_ngt[gl] += 1

        dets = [d for d in dets_low if d.conf >= SETTINGS.det_conf]
        # recall on objects big enough to matter to someone listening (>= 1% of the image)
        big = [(g[0], g[1]) for g, o in zip(gts, r["objects"]) if o["area"] >= 0.01 * r["width"] * r["height"]]
        mb = M.match([(d.label, d.conf, d.box) for d in dets], big)
        big_found += sum(1 for _, g, _ in mb if g is not None)
        big_total += len(big)
        # --- position agreement: do I put the object in the same clock sector as its ground-truth box?
        preds = [(d.label, d.conf, d.box) for d in dets]
        for pi, gi, _ in M.match(preds, gts):
            if gi is None:
                continue
            pb, gb = preds[pi][2], gts[gi][1]
            pos_tot += 1
            pos_agree += _sector((pb[0] + pb[2]) / 2 / rgb.shape[1]) == _sector((gb[0] + gb[2]) / 2 / rgb.shape[1])

        # --- depth
        t = time.perf_counter()
        raw, metres = dm(rgb)
        near = normalise(raw)
        lat["depth_s"].append(time.perf_counter() - t)
        t = time.perf_counter()
        objs = fuse(dets, near, metres)
        lat["fusion_s"].append(time.perf_counter() - t)
        for o in objs:
            bands[o.distance_band] += 1
        if len(objs) >= 3:
            nm = [o.nearness for o in objs]
            persp_sp.append(M.spearman(nm, [o.box[3] for o in objs]))  # lower in frame -> nearer?
            if dc is not None:
                n2 = normalise(dc(rgb)[0])
                nc = [object_depth(n2, o.box, SETTINGS.depth_center_frac) for o in objs]
                depth_sp.append(M.spearman(nm, nc))
                depth_pair.append(M.pairwise_order_agreement(nm, nc))

        texts = []
        if a.ocr:
            t = time.perf_counter()
            texts = P.get_ocr()(rgb)
            lat["ocr_s"].append(time.perf_counter() - t)
        scene = scene_payload(objs, (rgb.shape[1], rgb.shape[0]), texts, metric=dm.is_metric)
        hazard_imgs += any(o.hazard for o in objs)

        # --- description
        t = time.perf_counter()
        try:
            d = D.describe(scene, a.provider, a.lang, a.detail)
            err = None
        except Exception as e:
            d, err = D.describe(scene, "template", a.lang, a.detail), f"{type(e).__name__}: {str(e)[:150]}"
        lat["llm_s"].append(time.perf_counter() - t if err else d["meta"]["latency_s"])
        gt_labels = {g[0] for g in gts}
        det_labels = {o.label for o in objs}
        g_det = d["grounding"]
        g_gt = grounding.check(d["text"], gt_labels, ocr_lines=texts, only=COCO_VOCAB)
        desc_rows.append({"chair_i_det": g_det["chair_i"], "chair_s_det": g_det["chair_s"], "coverage": g_det["coverage"],
                          "chair_i_gt": g_gt["chair_i"], "chair_s_gt": g_gt["chair_s"], "metres": g_det["invented_distance"],
                          "words": len(d["text"].split()), "repaired": d.get("repaired", False), "error": err,
                          "tokens": d["meta"].get("prompt_tokens"),
                          "false_caution": g_det.get("false_caution"), "missed_caution": g_det.get("missed_caution"), "latency": d["meta"].get("latency_s")})
        v = None
        if a.vlm:
            time.sleep(a.sleep)
            t = time.perf_counter()
            try:
                v = D.vlm_describe(base64.b64decode(P.to_jpeg_b64(rgb, 80)), a.provider, a.lang, a.detail)
                gv_gt = grounding.check(v["text"], gt_labels, only=COCO_VOCAB)
                gv_det = grounding.check(v["text"], det_labels)
                vlm_rows.append({"chair_i_gt": gv_gt["chair_i"], "chair_s_gt": gv_gt["chair_s"],
                                 "metres": gv_gt["invented_distance"], "words": len(v["text"].split()),
                                 "coverage_gt": gv_gt["coverage"], "coverage": gv_det["coverage"],
                                 "latency": v["meta"].get("latency_s")})
                lat["vlm_s"].append(v["meta"]["latency_s"])  # leaves out my rate-limit pauses
            except Exception as e:
                v = {"text": None, "error": f"{type(e).__name__}: {str(e)[:150]}"}
        lat["total_s"].append(sum(lat[s][-1] for s in ("detection_s", "depth_s", "fusion_s", "llm_s")) + (lat["ocr_s"][-1] if a.ocr else 0))

        if k < a.gallery:
            P.cv2.imwrite(str(out / "vis" / f"{k:03d}_boxes.jpg"), P.draw(rgb, objs)[..., ::-1])
            P.cv2.imwrite(str(out / "vis" / f"{k:03d}_depth.jpg"), P.depth_vis(near)[..., ::-1])
        per_image.append({"k": k, "file": r["file"], "gt": sorted(Counter(g[0] for g in gts).items()),
                          "objects": [(o.label, o.clock, o.distance_band, o.nearness, o.hazard) for o in objs],
                          "description": d["text"], "grounding_det": g_det, "grounding_gt": g_gt, "error": err,
                          "llm": d["meta"], "repaired": d.get("repaired", False), "vlm": v})
        print(f"\r{k + 1}/{len(recs)}", end="", flush=True)
        time.sleep(a.sleep)
    print()

    # ------------------------------------------------------------------ aggregate
    sweep_out = []
    for thr in SWEEP:
        c = sweep[thr]
        p, rr, f = M.prf(c["tp"], c["fp"], c["fn"])
        sweep_out.append({"conf": thr, "precision": round(p, 4), "recall": round(rr, 4), "f1": round(f, 4), **dict(c)})
    per_class = {c: M.average_precision(ap_scores[c], ap_ngt[c]) for c in ap_ngt if ap_ngt[c] >= 5}
    m_ap50 = float(np.nanmean([M.average_precision(ap_scores[c], ap_ngt[c]) for c in ap_ngt]))
    at = next(s for s in sweep_out if abs(s["conf"] - SETTINGS.det_conf) < 1e-9)

    def agg(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    # When the LLM fails, that row holds my rules-mode text. Averaging it in would credit the LLM with the rules'
    # score, so I leave those rows out here and report how many there were.
    llm_rows = [r for r in desc_rows if not r["error"]]
    res = {
        "config": {"images": len(recs), "yolo": SETTINGS.yolo_weights, "det_conf": SETTINGS.det_conf, "depth": a.depth,
                   "depth_compare": a.depth_compare, "provider": a.provider, "lang": a.lang, "detail": a.detail,
                   "hardware": "CPU" if dm.device == "cpu" else "GPU"},
        "detection": {"at_threshold": at, "sweep": sweep_out, "mAP50_approx": round(m_ap50, 4),
                      "recall_objects_over_1pct_area": round(big_found / big_total, 4) if big_total else None,
                      "AP50_per_class": {c: round(v, 3) for c, v in sorted(per_class.items(), key=lambda x: -x[1])},
                      "gt_objects": sum(ap_ngt.values())},
        "position": {"clock_sector_agreement": round(pos_agree / pos_tot, 4) if pos_tot else None, "matched_objects": pos_tot},
        "depth": {"spearman_vs_compare": M.summarise(depth_sp), "pairwise_order_agreement_vs_compare": M.summarise(depth_pair),
                  "spearman_nearness_vs_box_bottom": M.summarise(persp_sp), "distance_bands": dict(bands)},
        "description": {k: agg(llm_rows, k) for k in ("chair_i_det", "chair_s_det", "coverage", "chair_i_gt", "chair_s_gt",
                                                       "metres", "words", "repaired", "tokens", "false_caution", "missed_caution", "latency")},
        "description_errors": sum(1 for r in desc_rows if r["error"]),
        "vlm": {k: agg(vlm_rows, k) for k in ("chair_i_gt", "chair_s_gt", "coverage_gt", "coverage", "metres", "words", "latency")} if vlm_rows else None,
        "vlm_errors": (len(recs) - len(vlm_rows)) if a.vlm else None,
        "hazard_image_rate": round(hazard_imgs / len(recs), 4),
        "latency": {k: M.summarise(v) for k, v in lat.items()},
    }
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    with open(out / "per_image.jsonl", "w") as f:
        for row in per_image:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "report.md").write_text(report(res))
    (out / "gallery.html").write_text(gallery(per_image[: a.gallery]))
    print(report(res))
    print(f"Saved to {out}/")


def report(r):
    c, d = r["config"], r["detection"]
    L = [f"# Evaluation report: {c['images']} COCO val2017 images", "",
         f"YOLO `{c['yolo']}` (conf {c['det_conf']}), depth `{c['depth']}` (compared with `{c['depth_compare']}`), "
         f"language `{c['provider']}`, {c['hardware']}.", "",
         "## Detection vs COCO ground truth (IoU >= 0.5)", "",
         "| conf | precision | recall | F1 |", "|---|---|---|---|"]
    for s in d["sweep"]:
        mark = " **(used)**" if abs(s["conf"] - c["det_conf"]) < 1e-9 else ""
        L.append(f"| {s['conf']}{mark} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} |")
    L += ["", f"Approximate mAP@0.5 over all classes: **{d['mAP50_approx']:.3f}** ({d['gt_objects']} ground-truth objects).", "",
          f"Recall on objects covering at least 1% of the image (what a listener cares about): "
          f"**{d['recall_objects_over_1pct_area']}**. My recall over all objects comes out lower because COCO also labels tiny background objects.", "",
          "Best / worst classes (AP50, classes with >= 5 instances): " +
          ", ".join(f"{k} {v:.2f}" for k, v in list(d["AP50_per_class"].items())[:5]) + " ... " +
          ", ".join(f"{k} {v:.2f}" for k, v in list(d["AP50_per_class"].items())[-5:]), "",
          "## Position", "", f"Clock-sector agreement with the ground-truth box: **{r['position']['clock_sector_agreement']}** "
          f"over {r['position']['matched_objects']} matched objects.", "",
          "## Depth (no ground truth in COCO, so agreement and sanity checks)", ""]
    dd = r["depth"]
    if dd["spearman_vs_compare"]:
        L.append(f"* Spearman rank correlation of object nearness, {c['depth']} vs {c['depth_compare']}: "
                 f"mean **{dd['spearman_vs_compare']['mean']}** (n={dd['spearman_vs_compare']['n']} images)")
        L.append(f"* Pairwise near/far order agreement between the two models: **{dd['pairwise_order_agreement_vs_compare']['mean']}**")
    if dd["spearman_nearness_vs_box_bottom"]:
        L.append(f"* Spearman(nearness, box bottom y) = {dd['spearman_nearness_vs_box_bottom']['mean']} "
                 "(positive = objects lower in the frame are predicted nearer, the ground-plane cue)")
    L.append(f"* Distance bands assigned: {dd['distance_bands']}")
    L += ["", "## Description grounding", "", "| metric | grounded pipeline | free-form VLM |", "|---|---|---|"]
    ds, v = r["description"], r["vlm"] or {}
    rows = [("CHAIR-i vs detections", "chair_i_det", None), ("CHAIR-i vs COCO ground truth", "chair_i_gt", "chair_i_gt"),
            ("CHAIR-s vs COCO ground truth", "chair_s_gt", "chair_s_gt"), ("Coverage of detected objects", "coverage", "coverage"),
            ("Rate of numeric distances", "metres", "metres"), ("Words per description", "words", "words"),
            ("Guardrail rewrites", "repaired", None)]
    for name, k1, k2 in rows:
        L.append(f"| {name} | {ds.get(k1)} | {v.get(k2) if k2 else '-'} |")
    L += ["", f"Description errors (fell back to rules): {r['description_errors']}", "",
          f"Images with at least one 'possible obstacle': {r['hazard_image_rate']:.0%}", "",
          "## Latency per stage (seconds, after warm-up)", "", "| stage | mean | p50 | p95 |", "|---|---|---|---|"]
    for k, s in r["latency"].items():
        if s:
            L.append(f"| {k.replace('_s', '')} | {s['mean']:.3f} | {s['p50']:.3f} | {s['p95']:.3f} |")
    return "\n".join(L) + "\n"


def gallery(rows):
    cards = []
    for r in rows:
        k = r["k"]
        g = r["grounding_gt"]
        vl = r.get("vlm") or {}
        cards.append(f"""<div class=c><div class=g><img src="vis/{k:03d}_boxes.jpg"><img src="vis/{k:03d}_depth.jpg"></div>
<p><b>Grounded:</b> {html.escape(r['description'])}</p>
<p class=m>GT: {html.escape(', '.join(f'{n}x{l}' for l, n in r['gt']))} | hallucinated vs GT: {html.escape(', '.join(g['hallucinated']) or 'none')}</p>
{f"<p><b>VLM:</b> {html.escape(vl.get('text') or vl.get('error') or '')}</p>" if vl else ''}</div>""")
    return ("<!doctype html><meta charset=utf-8><title>Be My Eyes gallery</title><style>body{font:15px system-ui;margin:16px;background:#111;color:#eee}"
            ".c{border:1px solid #333;border-radius:10px;padding:10px;margin:10px 0}.g{display:grid;grid-template-columns:1fr 1fr;gap:6px}"
            "img{width:100%;border-radius:6px}.m{color:#aaa;font-size:13px}</style>" + "".join(cards))


if __name__ == "__main__":
    main()
