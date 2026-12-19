# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""My metric helpers. Each docstring says what the function measures and which paper defines it."""
from __future__ import annotations

import numpy as np


def iou(a, b) -> float:
    """Intersection over Union of two xyxy boxes (Everingham et al., PASCAL VOC, IJCV 2010)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match(preds, gts, thr=0.5):
    """Greedy one-to-one matching, highest confidence first, same class, IoU >= thr (the COCO/VOC rule).

    preds: [(label, conf, box)], gts: [(label, box)]. Returns list of (pred_idx, gt_idx or None, iou)."""
    used, out = set(), []
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i][1]):
        lab, _, pb = preds[pi]
        best, bi = thr, None
        for gi, (gl, gb) in enumerate(gts):
            if gi in used or gl != lab:
                continue
            v = iou(pb, gb)
            if v >= best:
                best, bi = v, gi
        if bi is not None:
            used.add(bi)
        out.append((pi, bi, best if bi is not None else 0.0))
    return out


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def average_precision(scores_tp: list[tuple[float, bool]], n_gt: int) -> float:
    """Area under the precision-recall curve with 101-point interpolation (COCO style, Lin et al. ECCV 2014)."""
    if n_gt == 0:
        return float("nan")
    s = sorted(scores_tp, key=lambda x: -x[0])
    tps = np.cumsum([t for _, t in s])
    fps = np.cumsum([not t for _, t in s])
    rec = tps / n_gt
    prec = tps / np.maximum(tps + fps, 1e-9)
    # make precision monotonically decreasing
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        idx = np.searchsorted(rec, r, side="left")
        ap += prec[idx] if idx < len(prec) else 0.0
    return ap / 101


def spearman(a, b) -> float:
    """Spearman rank correlation: Pearson correlation of the ranks. 1 = same order, 0 = unrelated."""
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def pairwise_order_agreement(a, b) -> float:
    """Fraction of object pairs whose near/far order is the same in a and b (ordinal depth accuracy,
    as in Zoran et al. ICCV 2015 / Chen et al. 'Depth in the Wild', NeurIPS 2016)."""
    n, agree, tot = len(a), 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            if abs(a[i] - a[j]) < 1e-6 or abs(b[i] - b[j]) < 1e-6:
                continue
            tot += 1
            agree += (a[i] > a[j]) == (b[i] > b[j])
    return agree / tot if tot else float("nan")


def summarise(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not xs:
        return None
    a = np.asarray(xs, float)
    return {"mean": round(float(a.mean()), 4), "p50": round(float(np.median(a)), 4),
            "p95": round(float(np.percentile(a, 95)), 4), "n": len(xs)}


# ---------------------------------------------------------------- depth against measured ground truth
def align_scale_shift(pred, gt_disp, mask):
    """Least-squares s, t so that s*pred + t ≈ gt_disp on valid pixels (Ranftl et al., MiDaS, TPAMI 2022).
    A relative model is only right up to an unknown scale and shift, so before I can measure an error in
    metres I have to find the best s and t for each photo. This step uses the ground truth, which is why
    a relative model can never give metres on its own in my app."""
    p, g = pred[mask].astype(np.float64), gt_disp[mask].astype(np.float64)
    A = np.stack([p, np.ones_like(p)], 1)
    s, t = np.linalg.lstsq(A, g, rcond=None)[0]
    return s * pred + t


def depth_errors(pred_m, gt_m, mask):
    """The standard monocular depth metrics (Eigen et al., NeurIPS 2014), all on valid pixels, in metres.
    AbsRel = mean(|pred - gt| / gt)          lower is better, 0.1 means 10 % off on average
    RMSE   = sqrt(mean((pred - gt)^2))        in metres, punishes big misses
    δ1     = share of pixels with max(pred/gt, gt/pred) < 1.25   higher is better
    """
    p, g = pred_m[mask], gt_m[mask]
    ratio = np.maximum(p / g, g / p)
    return {"abs_rel": float(np.mean(np.abs(p - g) / g)), "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
            "delta1": float(np.mean(ratio < 1.25)), "delta2": float(np.mean(ratio < 1.25 ** 2))}
