# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""Optional OCR for signs, labels and screens. "What does this say?" is one of the commonest questions blind users ask.

RapidOCR is PaddleOCR's text detection and recognition networks exported to ONNX. The models ship inside the
pip wheel, so it runs offline in my container, on CPU, in roughly 0.15-0.3 s per image.
"""
from __future__ import annotations

import numpy as np

from .config import SETTINGS


class OCR:
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR

        self.engine = RapidOCR()

    def __call__(self, image_rgb: np.ndarray) -> list[str]:
        result, _ = self.engine(image_rgb[..., ::-1])
        if not result:
            return []
        lines = []
        for _box, text, score in result:
            text = text.strip()
            # 0.6 confidence and at least 3 characters: in my tests short, unsure strings were mostly texture noise
            if float(score) >= SETTINGS.ocr_min_conf and len(text) >= 3:
                lines.append(text)
        return lines[:6]
