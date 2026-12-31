# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC.
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""All my settings in one place.

I keep every threshold here so I can point at one file when someone asks "why 0.40?". Each value has the
reason I chose it next to it. Any of them can be overridden with an environment variable (see .env.example).

Author: Nosa Peter Inwe, AI and Innovation Workshop, UPEC.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _envf(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


# --- LLM providers. They all speak the OpenAI "chat completions" format, so I only needed one client.
PROVIDERS: dict[str, dict[str, str]] = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        # Groq shut down Llama 3.3 70B, Llama 4 Scout, Qwen3 32B and Llama 3.1 8B for free accounts in July and
        # August 2026, so I moved to the models it still serves. qwen3.8-27b is the one that takes images on a free account.
        "text_model": _env("GROQ_TEXT_MODEL", "openai/gpt-oss-120b"),
        "vision_model": _env("GROQ_VISION_MODEL", "qwen/qwen3.8-27b"),
        # Free-tier limits are per model, so when one model answers 429 (rate limit) I move to the next one
        # in this list instead of failing. Comma-separated, tried left to right after text_model.
        "fallbacks": _env("GROQ_FALLBACKS", "openai/gpt-oss-20b,qwen/qwen3.8-27b"),
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_env": "GEMINI_API_KEY",
        "text_model": _env("GEMINI_TEXT_MODEL", "gemini-2.5-flash"),
        "vision_model": _env("GEMINI_VISION_MODEL", "gemini-2.5-flash"),
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
        "text_model": _env("OPENROUTER_TEXT_MODEL", "meta-llama/llama-3.3-70b-instruct:free"),
        "vision_model": _env("OPENROUTER_VISION_MODEL", "qwen/qwen2.5-vl-72b-instruct:free"),
    },
    "local": {  # runs inside this Python process with Hugging Face transformers: no key, no server, no internet after download
        "base_url": "",
        "key_env": "",
        "text_model": _env("LOCAL_TEXT_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
        "vision_model": _env("LOCAL_VISION_MODEL", "HuggingFaceTB/SmolVLM-500M-Instruct"),
    },
    "ollama": {  # fully local, no key. Inside Docker the host machine is host.docker.internal
        "base_url": _env("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "key_env": "",
        "text_model": _env("OLLAMA_TEXT_MODEL", "llama3.2:3b"),
        "vision_model": _env("OLLAMA_VISION_MODEL", "qwen2.5vl:3b"),
    },
}


@dataclass
class Settings:
    # ---------- Detection (YOLO11) ----------
    yolo_weights: str = _env("YOLO_WEIGHTS", "yolo11s.pt")  # n/s/m/l/x: I trade speed for accuracy here
    # conf 0.40 and NMS IoU 0.5 come from eval/tune_and_test.py, chosen on 200 COCO *tuning* photos that are in
    # neither of my test sets. The rule is a product requirement: at least 80 % of the objects I keep must be real
    # (a phantom object becomes a spoken lie), and within that, find as many as possible. On the untouched final
    # test set this gives precision 0.82 (95 % CI 0.78-0.86). 0.35, picked on my development photos, only
    # reaches 0.79 precision on fresh photos.
    det_conf: float = _envf("DET_CONF", 0.40)
    # NMS IoU 0.5: a box overlapping a better box of the same class by more than half gets deleted as a duplicate.
    # It merges duplicates on one object but keeps two people standing side by side. 0.4-0.7 barely differed.
    det_iou: float = _envf("DET_IOU", 0.5)
    max_objects: int = int(_envf("MAX_OBJECTS", 15))  # nobody can take in 40 objects by ear
    max_side: int = int(_envf("MAX_SIDE", 1280))  # I shrink big phone photos; YOLO works at 640 anyway

    # ---------- Depth ----------
    depth_backend: str = _env("DEPTH_BACKEND", "depth-anything-v2-small")
    # Per-image normalisation: nearness = (d - p_low) / (p_high - p_low). I use the 2nd and 98th percentiles
    # instead of min and max, so a handful of noisy pixels (sky, reflections) can't stretch the scale.
    depth_p_low: float = 2.0
    depth_p_high: float = 98.0
    # Depth of an object = median over the middle of its box. 0.5 keeps the inner half of the width and
    # height, which throws away most of the background that leaks in at the edges of a box.
    depth_center_frac: float = _envf("DEPTH_CENTER_FRAC", 0.5)
    # Distance bands on normalised nearness (1 = closest thing in this photo). Quartiles: easy to explain,
    # and I can check them against the near-to-far order.
    band_very_close: float = 0.75
    band_close: float = 0.50
    band_middle: float = 0.25

    # ---------- Position ----------
    # I give horizontal position as a clock face (12 o'clock = straight ahead). Orientation and mobility
    # instructors teach blind travellers this convention, so it beats a vague "left" or "right".
    # Edges of the 5 sectors, as fractions of the image width:
    clock_edges: tuple = (0.2, 0.4, 0.6, 0.8)
    clock_names: tuple = ("10 o'clock", "11 o'clock", "12 o'clock", "1 o'clock", "2 o'clock")
    side_names: tuple = ("far left", "left", "centre", "right", "far right")

    # ---------- Hazards ----------
    hazard_classes: frozenset = field(default_factory=lambda: frozenset({
        "person", "bicycle", "car", "motorcycle", "bus", "truck", "train", "dog", "horse",
        "chair", "bench", "couch", "dining table", "potted plant", "fire hydrant", "suitcase",
        "skateboard", "toilet", "bed", "cow", "elephant", "bear",
    }))
    # Second detector for mobility hazards COCO doesn't have. I fine-tuned YOLO11n on the ROD sidewalk dataset
    # (eval/train_hazards.sh). If the weights file is missing, the app simply runs without it.
    hazard_weights: str = _env("HAZARD_WEIGHTS", "models/hazards.pt")
    # 0.15 was chosen on the hazard VALIDATION set by F2 (recall counts double): missing real stairs is worse than
    # a false "possible stairs". The price, measured on the test set: about half of the hazard calls are false.
    hazard_det_conf: float = _envf("HAZARD_CONF", 0.15)
    hazard_extra_classes: frozenset = field(default_factory=lambda: frozenset({
        "stairs", "pole", "manhole", "guard rail", "traffic cone",  # "crosswalk" is information, not an obstacle
    }))
    # I only announce an object as a possible obstacle if it's close AND roughly in front (11 to 1 o'clock).
    # I never say "the path is clear": the detector seeing nothing doesn't prove nothing is there.
    hazard_min_nearness: float = 0.6

    # ---------- LLM ----------
    llm_provider: str = _env("LLM_PROVIDER", "groq")
    llm_temperature: float = _envf("LLM_TEMPERATURE", 0.2)  # low randomness means fewer made-up details
    llm_max_tokens: int = int(_envf("LLM_MAX_TOKENS", 350))
    llm_timeout: float = _envf("LLM_TIMEOUT", 30)
    # The free tier allows 8,000 tokens a minute per model. In the app I switch model on a 429, because someone is
    # waiting. In an evaluation I wait and ask the same model again (LLM_WAIT_429=1), so one model writes every row.
    llm_wait_429: bool = _env("LLM_WAIT_429", "0") == "1"

    # ---------- Scene type (CLIP zero-shot) ----------
    scene_enabled: bool = _env("SCENE_ENABLED", "1") == "1"
    scene_model: str = _env("SCENE_MODEL", "openai/clip-vit-base-patch32")  # small enough for a CPU
    # 0.4 over 20 settings: chance is 0.05, so 0.4 means CLIP clearly prefers one caption. Lower and it guesses.
    scene_min_prob: float = _envf("SCENE_MIN_PROB", 0.4)

    # ---------- OCR ----------
    ocr_enabled: bool = _env("OCR_ENABLED", "1") == "1"
    ocr_min_conf: float = _envf("OCR_MIN_CONF", 0.6)

    # ---------- Credits shown in the UI ----------
    author: str = "Nosa Peter Inwe"
    course: str = _env("COURSE_TITLE", "AI and Innovation Workshop, UPEC")


SETTINGS = Settings()
