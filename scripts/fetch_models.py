# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""I download every model while the Docker image builds, so my class demo runs with no internet."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.config import SETTINGS  # noqa: E402
from app.depth import BACKENDS  # noqa: E402

from ultralytics import YOLO  # noqa: E402

YOLO(SETTINGS.yolo_weights)
from transformers import AutoImageProcessor, AutoModelForDepthEstimation  # noqa: E402

for name in os.environ.get("PRELOAD_DEPTH", "depth-anything-v2-small,dpt-hybrid-midas").split(","):
    mid = BACKENDS[name][1]
    AutoImageProcessor.from_pretrained(mid)
    AutoModelForDepthEstimation.from_pretrained(mid)
from rapidocr_onnxruntime import RapidOCR  # noqa: E402

RapidOCR()

from transformers import CLIPModel, CLIPProcessor  # noqa: E402

CLIPProcessor.from_pretrained(SETTINGS.scene_model)
CLIPModel.from_pretrained(SETTINGS.scene_model)

# Piper voices (VITS, about 63 MB each) for offline speech in English and French
import shutil  # noqa: E402

from huggingface_hub import hf_hub_download  # noqa: E402

os.makedirs("voices", exist_ok=True)
for v in os.environ.get("PIPER_VOICES", "en/en_US/lessac/medium/en_US-lessac-medium,fr/fr_FR/siwis/medium/fr_FR-siwis-medium").split(","):
    for ext in (".onnx", ".onnx.json"):
        shutil.copy(hf_hub_download("rhasspy/piper-voices", v + ext), os.path.join("voices", v.split("/")[-1] + ext))
print("models ready")
