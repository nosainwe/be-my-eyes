# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""I check my depth models against MEASURED depth (NYU Depth v2, Kinect, metres).

Four things get tested on each photo:
1. Depth Anything V2 Small (relative, my default), aligned with least-squares scale and shift, then AbsRel/RMSE/δ1.
2. DPT-hybrid / MiDaS v3 (relative), same alignment. The same model family the course notebook used in session 3.
3. Depth Anything V2 Metric Indoor (metres straight out of the model, NO alignment): could I ever say "2 metres"?
4. My actual output: for each YOLO object I compare my near-to-far ORDER with the order from the Kinect depth.

    python -m eval.download_nyu --n 50 && python -m eval.depth_nyu
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
from PIL import Image

from app.config import SETTINGS
from app.depth import DepthEstimator, normalise
from app.detector import Detector
from app.fusion import _band, object_depth
from eval.metrics import align_scale_shift, depth_errors, pairwise_order_agreement, spearman

# Eigen crop: the Kinect depth has no data near the image border, so everyone evaluates inside this box.
CROP = (slice(45, 471), slice(41, 601))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/nyu_val_subset")
    ap.add_argument("--out", default="results/nyu50_depth")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.data}/*.jpg"))[: a.limit or None]
    os.makedirs(a.out, exist_ok=True)
    models = {k: DepthEstimator(k) for k in ("depth-anything-v2-small", "dpt-hybrid-midas", "depth-anything-v2-metric-indoor")}
    det = Detector()
    rows, obj_rows = [], []
    for i, f in enumerate(files):
        rgb = np.asarray(Image.open(f).convert("RGB"))
        gt = np.load(f.replace(".jpg", "_depth.npy"))
        mask = np.zeros_like(gt, bool)
        mask[CROP] = True
        mask &= (gt > 1e-3) & (gt < 10)
        row = {"image": os.path.basename(f)}
        preds = {}
        for name, m in models.items():
            t = time.perf_counter()
            near, metres = m(rgb)
            row[f"{name}_s"] = round(time.perf_counter() - t, 3)
            if metres is not None:
                pred_m = metres
            else:  # relative inverse depth: align in disparity space, then invert to metres
                disp = align_scale_shift(near, 1.0 / np.where(gt > 0, gt, 1), mask)
                pred_m = 1.0 / np.clip(disp, 1 / 10, None)
            preds[name] = (near, pred_m)
            if metres is not None:  # is the metric model off by a constant factor? median of truth / prediction
                row[f"{name}_scale_ratio"] = round(float(np.median(gt[mask] / np.clip(pred_m[mask], 1e-3, None))), 3)
            for k, v in depth_errors(np.clip(pred_m, 1e-3, 10), gt, mask).items():
                row[f"{name}_{k}"] = round(v, 4)
        # my real output: objects, their nearness from DA-V2 (normalised like in the app) and the Kinect truth
        near01 = normalise(preds["depth-anything-v2-small"][0], SETTINGS.depth_p_low, SETTINGS.depth_p_high)
        dets = det(rgb)
        mine, truth = [], []
        for d in dets:
            n = object_depth(near01, d.box, SETTINGS.depth_center_frac)
            g_box = object_depth(np.where(mask, gt, np.nan), d.box, SETTINGS.depth_center_frac)
            if not np.isfinite(g_box):
                x1, y1, x2, y2 = map(int, d.box)
                sub = gt[y1:y2, x1:x2]
                sub = sub[sub > 0]
                if not sub.size:
                    continue
                g_box = float(np.median(sub))
            mine.append(n)
            truth.append(g_box)
            obj_rows.append({"image": row["image"], "label": d.label, "nearness": round(n, 3), "band": _band(n),
                             "gt_m": round(g_box, 2)})
        row["n_objects"] = len(mine)
        if len(mine) >= 2:
            # nearness is "bigger = closer", depth is "bigger = farther", so I compare nearness with -depth
            row["obj_spearman"] = spearman(mine, [-t for t in truth])
            row["obj_pairwise"] = pairwise_order_agreement(mine, [-t for t in truth])
        rows.append(row)
        print(f"{i + 1}/{len(files)} {row['image']} DA-V2 AbsRel {row['depth-anything-v2-small_abs_rel']:.3f} "
              f"metric AbsRel {row['depth-anything-v2-metric-indoor_abs_rel']:.3f} objects {len(mine)}", flush=True)
        if i < 6:  # a few pictures for the notebook and the report
            np.savez_compressed(f"{a.out}/sample_{i}.npz", rgb=rgb, gt=gt, da=preds["depth-anything-v2-small"][1],
                                metric=preds["depth-anything-v2-metric-indoor"][1])

    def mean(k):
        v = [r[k] for r in rows if k in r and r[k] == r[k]]
        return round(float(np.mean(v)), 4) if v else None

    summary = {"n_images": len(rows), "n_objects": len(obj_rows)}
    for name in models:
        for k in ("abs_rel", "rmse", "delta1", "delta2", "s", "scale_ratio"):
            summary[f"{name}_{k}"] = mean(f"{name}_{k}")
    summary["obj_spearman_mean"] = mean("obj_spearman")
    summary["obj_pairwise_mean"] = mean("obj_pairwise")
    # Do my distance bands line up with real metres? Median measured distance per band.
    for b in ("very close", "close", "middle distance", "far"):
        v = [o["gt_m"] for o in obj_rows if o["band"] == b]
        summary[f"band_{b.replace(' ', '_')}_median_m"] = round(float(np.median(v)), 2) if v else None
        summary[f"band_{b.replace(' ', '_')}_n"] = len(v)
    json.dump(summary, open(f"{a.out}/metrics.json", "w"), indent=2)
    with open(f"{a.out}/per_image.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    with open(f"{a.out}/objects.jsonl", "w") as fh:
        for r in obj_rows:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
