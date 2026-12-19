# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""Monocular depth: a depth map from one ordinary photo.

Every backend I support returns the same thing: a float32 map the size of the photo that I call NEARNESS,
where a bigger value means closer to the camera. I had to do this because the models disagree on conventions:

* MiDaS / DPT and Depth Anything V2 (relative) give relative inverse depth (disparity). It's only right
  up to an unknown scale and shift. Bigger = closer. No metres, ever.
* Depth Anything V2 Metric (indoor/outdoor) gives depth in metres, where bigger = farther. I invert it for
  the nearness map and keep the metres for a cautious "roughly N metres".
"""
from __future__ import annotations

import numpy as np

BACKENDS = {
    "depth-anything-v2-small": ("hf", "depth-anything/Depth-Anything-V2-Small-hf", "relative"),
    "depth-anything-v2-base": ("hf", "depth-anything/Depth-Anything-V2-Base-hf", "relative"),
    "depth-anything-v2-metric-indoor": ("hf", "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", "metric"),
    "depth-anything-v2-metric-outdoor": ("hf", "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf", "metric"),
    "dpt-hybrid-midas": ("hf", "Intel/dpt-hybrid-midas", "relative"),  # MiDaS v3.0 (DPT), the brief's baseline
    "dpt-large": ("hf", "Intel/dpt-large", "relative"),
}


class DepthEstimator:
    def __init__(self, backend: str = "depth-anything-v2-small"):
        import torch

        if backend not in BACKENDS:
            raise ValueError(f"Unknown depth backend {backend}. Options: {list(BACKENDS)}")
        self.backend = backend
        self.kind, self.model_id, self.convention = BACKENDS[backend]
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(max(1, torch.get_num_threads()))
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(self.model_id).to(self.device).eval()

    @property
    def is_metric(self) -> bool:
        return self.convention == "metric"

    def __call__(self, image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Returns (nearness_raw, metres_or_None), both HxW float32 aligned with the input image."""
        torch = self.torch
        h, w = image_rgb.shape[:2]
        with torch.inference_mode():
            from PIL import Image

            inputs = self.processor(images=Image.fromarray(image_rgb), return_tensors="pt").to(self.device)
            pred = self.model(**inputs).predicted_depth  # (1, h', w') at the network's resolution
            # Coordinate alignment: the network saw a resized image (518 px for Depth Anything V2, 384 for DPT).
            # I upsample its output back to the photo's exact size, so each depth value sits under the
            # right YOLO box. Skip this and you read the depth from the wrong place.
            pred = torch.nn.functional.interpolate(pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False)
            raw = pred.squeeze().float().cpu().numpy()
        if self.is_metric:
            metres = np.clip(raw, 0.05, None)
            return (1.0 / metres).astype(np.float32), metres.astype(np.float32)
        return raw.astype(np.float32), None


def normalise(nearness: np.ndarray, p_low: float = 2, p_high: float = 98) -> np.ndarray:
    """Per-image scaling to [0, 1] using the 2nd/98th percentiles. 1 = the closest region of THIS photo only."""
    lo, hi = np.percentile(nearness, [p_low, p_high])
    return np.clip((nearness - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
