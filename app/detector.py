# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""Object detection. I use a pretrained Ultralytics YOLO11 model, which knows the 80 COCO classes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SETTINGS


@dataclass
class Detection:
    label: str
    conf: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in ORIGINAL image pixels
    cls_id: int


class Detector:
    def __init__(self, weights: str | None = None):
        from ultralytics import YOLO

        self.weights = weights or SETTINGS.yolo_weights
        self.model = YOLO(self.weights)
        self.names = self.model.names

    def __call__(self, image_rgb: np.ndarray, conf: float | None = None) -> list[Detection]:
        # Ultralytics letterboxes my photo to 640x640 inside predict() and maps the boxes back to the
        # original size. My depth map is also resized back to the original size, so boxes and depth
        # line up pixel for pixel. Ultralytics wants BGR, hence the channel flip.
        res = self.model.predict(
            image_rgb[..., ::-1],
            conf=SETTINGS.det_conf if conf is None else conf,
            iou=SETTINGS.det_iou,
            verbose=False,
        )[0]
        out: list[Detection] = []
        for xyxy, c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy()):
            out.append(Detection(self.names[int(k)], float(c), tuple(float(v) for v in xyxy), int(k)))
        out.sort(key=lambda d: d.conf, reverse=True)
        return out
