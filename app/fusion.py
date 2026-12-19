# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""Fusion: I turn boxes plus a depth map into a structured scene the LLM can read.

This is the part I designed myself. The detector and the depth model never talk to each other; I join them
here by laying each box on the depth map, because both live in the same pixel coordinates.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .config import SETTINGS
from .detector import Detection


@dataclass
class SceneObject:
    id: int
    label: str
    confidence: float
    box: list[float]
    clock: str  # "12 o'clock" = straight ahead
    side: str  # far left / left / centre / right / far right
    vertical: str  # top / middle / bottom of the view
    nearness: float  # 0..1, relative to this photo only
    distance_band: str  # very close / close / middle distance / far (relative!)
    depth_rank: int  # 1 = nearest object
    area_frac: float  # box area / image area
    occluded_by: list[int]  # ids of nearer objects overlapping this one
    hazard: bool
    metres: float | None = None  # only with a metric depth model, and only shown with a caveat

    def to_dict(self):
        return asdict(self)


def object_depth(nearness: np.ndarray, box, frac: float) -> float:
    """One depth value per object: the median over the central `frac` of its box.

    I don't take the mean of the whole box. A box around a person also holds the wall behind them; the
    centre is mostly person, and the median shrugs off the background pixels that are left.
    """
    h, w = nearness.shape
    x1, y1, x2, y2 = box
    cx, cy, bw, bh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * frac, (y2 - y1) * frac
    xa, xb = int(max(0, cx - bw / 2)), int(min(w, max(cx + bw / 2, cx - bw / 2 + 1)))
    ya, yb = int(max(0, cy - bh / 2)), int(min(h, max(cy + bh / 2, cy - bh / 2 + 1)))
    patch = nearness[ya:yb, xa:xb]
    if patch.size == 0:
        return float(nearness[int(min(h - 1, cy)), int(min(w - 1, cx))])
    return float(np.median(patch))


def _band(n: float) -> str:
    s = SETTINGS
    if n >= s.band_very_close:
        return "very close"
    if n >= s.band_close:
        return "close"
    if n >= s.band_middle:
        return "middle distance"
    return "far"


def _sector(cx_frac: float) -> int:
    return int(np.searchsorted(SETTINGS.clock_edges, cx_frac, side="right"))


def _overlap(a, b) -> float:
    """Intersection area divided by the area of box a."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    return ix * iy / area


def fuse(dets: list[Detection], nearness01: np.ndarray, metres: np.ndarray | None = None) -> list[SceneObject]:
    s = SETTINGS
    h, w = nearness01.shape
    objs: list[SceneObject] = []
    for i, d in enumerate(dets[: s.max_objects]):
        x1, y1, x2, y2 = d.box
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        sec = _sector(cx)
        n = object_depth(nearness01, d.box, s.depth_center_frac)
        m = object_depth(metres, d.box, s.depth_center_frac) if metres is not None else None
        vert = "top" if cy < 1 / 3 else ("middle" if cy < 2 / 3 else "bottom")
        objs.append(SceneObject(
            id=i + 1, label=d.label, confidence=round(d.conf, 3), box=[round(v, 1) for v in d.box],
            clock=s.clock_names[sec], side=s.side_names[sec], vertical=vert,
            nearness=round(n, 3), distance_band=_band(n), depth_rank=0,
            area_frac=round((x2 - x1) * (y2 - y1) / (w * h), 4), occluded_by=[],
            hazard=bool((d.label in s.hazard_classes or d.label in s.hazard_extra_classes) and n >= s.hazard_min_nearness and 1 <= sec <= 3),
            metres=round(m, 1) if m is not None else None,
        ))
    # Near-to-far ranking. With a relative model, the ORDER is the output I trust most.
    for rank, o in enumerate(sorted(objs, key=lambda o: -o.nearness), start=1):
        o.depth_rank = rank
    # Occlusion hint: when two boxes overlap a lot, the nearer one probably hides part of the other.
    for a in objs:
        for b in objs:
            if a is b or b.nearness <= a.nearness + 0.05 or _overlap(a.box, b.box) <= 0.3:
                continue
            # A box sitting inside a much bigger one is usually "on" it (a cup on a table), not hidden by it.
            if _overlap(a.box, b.box) > 0.9 and b.area_frac > 3 * a.area_frac:
                continue
            a.occluded_by.append(b.id)
    return sorted(objs, key=lambda o: o.depth_rank)


def scene_payload(objs: list[SceneObject], image_size, ocr_text: list[str] | None = None, metric: bool = False,
                  setting: str | None = None) -> dict:
    """The exact JSON I send to the LLM. I keep it small on purpose: fewer tokens, less room to improvise."""
    out = {
        "image_size": {"width": image_size[0], "height": image_size[1]},
        "depth_is_metric": metric,
        "objects_near_to_far": [
            {k: v for k, v in {
                "id": o.id, "label": o.label, "confidence": o.confidence, "direction": o.clock,
                "side": o.side, "height_in_view": o.vertical, "distance": o.distance_band,
                "approx_metres": o.metres if metric else None, "partly_hidden_by": o.occluded_by or None,
                "possible_obstacle": o.hazard or None,
            }.items() if v is not None}
            for o in objs
        ],
        "visible_text": ocr_text or [],
    }
    if setting:  # CLIP's guess at the kind of place, only when it was confident (see scene.py)
        out["setting"] = setting
    return out
