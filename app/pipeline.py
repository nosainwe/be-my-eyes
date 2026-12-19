# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""I run the whole pipeline here and time every stage.

image -> YOLO11 boxes ─┐
      -> depth map ────┼─> fusion (position, distance band, order, hazards) -> scene JSON -> LLM -> text -> TTS
      -> OCR (opt.) ───┤
      -> CLIP setting ─┘
"""
from __future__ import annotations

import base64
import io
import time
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageOps

from .config import SETTINGS
from .depth import DepthEstimator, normalise
from .detector import Detector
from .fusion import fuse, scene_payload
from . import describe as D


@lru_cache(maxsize=1)
def get_detector() -> Detector:
    return Detector()


@lru_cache(maxsize=1)
def get_hazard_detector() -> Detector | None:
    """My fine-tuned hazard model (stairs, poles, manholes, guard rails, crosswalks, cones), if its weights exist."""
    from pathlib import Path

    if not Path(SETTINGS.hazard_weights).exists():
        return None
    return Detector(SETTINGS.hazard_weights)


@lru_cache(maxsize=4)
def get_depth(backend: str) -> DepthEstimator:
    return DepthEstimator(backend)


@lru_cache(maxsize=1)
def get_scene():
    from .scene import SceneClassifier

    return SceneClassifier()


@lru_cache(maxsize=1)
def get_ocr():
    from .ocr import OCR

    return OCR()


def load_image(data: bytes) -> np.ndarray:
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")  # phone photos arrive rotated; EXIF fixes it
    if max(img.size) > SETTINGS.max_side:
        img.thumbnail((SETTINGS.max_side, SETTINGS.max_side))
    return np.asarray(img)


def to_jpeg_b64(rgb: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode()


def draw(rgb: np.ndarray, objs) -> np.ndarray:
    im = rgb[..., ::-1].copy()
    t = max(2, int(round(max(im.shape[:2]) / 400)))
    for o in objs:
        x1, y1, x2, y2 = map(int, o.box)
        col = (0, 0, 255) if o.hazard else (0, 200, 255) if o.distance_band in ("very close", "close") else (255, 170, 0)
        cv2.rectangle(im, (x1, y1), (x2, y2), col, t)
        lab = f"#{o.depth_rank} {o.label} {o.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t / 2, max(1, t // 2))
        cv2.rectangle(im, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), col, -1)
        cv2.putText(im, lab, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t / 2, (0, 0, 0), max(1, t // 2), cv2.LINE_AA)
    w = im.shape[1]
    for e in SETTINGS.clock_edges:  # I draw the 5 clock sectors so the class can see them
        cv2.line(im, (int(e * w), 0), (int(e * w), im.shape[0]), (255, 255, 255), 1, cv2.LINE_AA)
    return im[..., ::-1]


def depth_vis(near01: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap((near01 * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]


def analyse(rgb: np.ndarray, depth_backend: str | None = None, use_ocr: bool | None = None, conf: float | None = None):
    """Perception only, no LLM. I return the objects, the scene JSON, the depth map and stage timings."""
    timings = {}
    t = time.perf_counter()
    dets = get_detector()(rgb, conf=conf)
    timings["detection_s"] = time.perf_counter() - t

    hz = get_hazard_detector()
    if hz is not None:
        # Two detectors, one list: both give boxes in the same photo pixels, so fusion treats them the same way.
        # I offset the class ids so a hazard id never collides with a COCO id.
        t = time.perf_counter()
        extra = hz(rgb, conf=SETTINGS.hazard_det_conf)
        for d in extra:
            d.cls_id += 1000
        dets = sorted(dets + extra, key=lambda d: d.conf, reverse=True)
        timings["hazards_s"] = time.perf_counter() - t

    t = time.perf_counter()
    de = get_depth(depth_backend or SETTINGS.depth_backend)
    raw, metres = de(rgb)
    near01 = normalise(raw, SETTINGS.depth_p_low, SETTINGS.depth_p_high)
    timings["depth_s"] = time.perf_counter() - t

    t = time.perf_counter()
    objs = fuse(dets, near01, metres)
    timings["fusion_s"] = time.perf_counter() - t

    text_lines = []
    if SETTINGS.ocr_enabled if use_ocr is None else use_ocr:
        t = time.perf_counter()
        try:
            text_lines = get_ocr()(rgb)
        except Exception as e:  # OCR is a bonus; I never let it break the description
            text_lines = []
            timings["ocr_error"] = str(e)
        timings["ocr_s"] = time.perf_counter() - t

    setting, setting_top = None, []
    if SETTINGS.scene_enabled:
        t = time.perf_counter()
        try:
            setting_top = get_scene()(rgb)
            if setting_top[0][1] >= SETTINGS.scene_min_prob:
                setting = setting_top[0][0]
        except Exception as e:  # same as OCR: a bonus, never a blocker
            timings["scene_error"] = str(e)
        timings["scene_s"] = time.perf_counter() - t

    scene = scene_payload(objs, (rgb.shape[1], rgb.shape[0]), text_lines, metric=de.is_metric, setting=setting)
    return {"dets": dets, "objects": objs, "scene": scene, "near01": near01, "timings": timings,
            "setting_top": setting_top}


def run(image_bytes: bytes, provider: str, lang="en", detail="brief", depth_backend=None, use_ocr=None,
        compare_vlm=False, visuals=True) -> dict:
    t_all = time.perf_counter()
    rgb = load_image(image_bytes)
    a = analyse(rgb, depth_backend, use_ocr)
    timings = a["timings"]

    t = time.perf_counter()
    try:
        desc = D.describe(a["scene"], provider, lang, detail)
    except Exception as e:  # API down, no key or rate limit: I still want the user to hear something
        desc = D.describe(a["scene"], "template", lang, detail)
        desc["meta"]["fallback_reason"] = f"{provider}: {type(e).__name__}: {str(e)[:200]}"
    timings["llm_s"] = time.perf_counter() - t

    out = {
        "description": desc["text"],
        "llm": desc["meta"],
        "grounding": desc["grounding"],
        "repaired": desc.get("repaired", False),
        "scene": a["scene"],
        "objects": [o.to_dict() for o in a["objects"]],
        "hazards": [f"{o.label} {o.distance_band} at {o.clock}" for o in a["objects"] if o.hazard],
        "depth_backend": depth_backend or SETTINGS.depth_backend,
        "setting_guesses": [[n, round(p, 3)] for n, p in a.get("setting_top", [])],
    }
    if compare_vlm:
        t = time.perf_counter()
        try:
            v = D.vlm_describe(base64.b64decode(to_jpeg_b64(rgb, 80)), provider if provider != "template" else "groq", lang, detail)
            from . import grounding

            v["grounding"] = grounding.check(v["text"], {o.label for o in a["objects"]})
        except Exception as e:
            v = {"text": None, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        timings["vlm_s"] = time.perf_counter() - t
        out["vlm"] = v
    if visuals:
        out["image_boxes"] = to_jpeg_b64(draw(rgb, a["objects"]))
        out["image_depth"] = to_jpeg_b64(depth_vis(a["near01"]))
    timings["total_s"] = time.perf_counter() - t_all
    out["timings"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in timings.items()}
    return out
