# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC.
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""The language side of my pipeline: the grounded LLM description, a rules-only fallback, follow-up
questions, and a free-form VLM baseline I compare against."""
from __future__ import annotations

import base64
import json
import os
import re
import time

import httpx

from .config import PROVIDERS, SETTINGS
from . import grounding

LANG_NAMES = {"en": "English", "fr": "French"}

SYSTEM_PROMPT = """You describe photos for a blind or low-vision person, using ONLY the structured scene data you are given.
The data comes from an object detector and a monocular depth model; you cannot see the image.

Hard rules:
1. Mention only objects listed in the data. Never add objects, colours, actions, emotions, weather or places that are not in it.
2. Directions use the clock face: 12 o'clock is straight ahead, 9 o'clock is left, 3 o'clock is right.
3. Distances are RELATIVE ("very close", "close", "middle distance", "far"). Never give metres, feet or steps,
   unless "depth_is_metric" is true; then say "roughly N metres" and nothing more precise.
4. My own code decides what is an obstacle, not you. Follow the obstacle instruction given with the scene data.
5. Never claim that a path is clear or safe. The detector can miss things.
6. Group repeated objects ("three people") instead of listing each one.
7. If "visible_text" is not empty, read it out briefly, saying it is text that was read in the image.
8. Write plain spoken sentences for text-to-speech: no lists, no markdown, no emojis, no ids or confidence numbers.
9. If "setting" is given, you may open with it once, as a guess ("This looks like a kitchen."). Never build on it.
10. If the data contains no objects, say that nothing recognisable was detected, and that this does not mean nothing is there.
"""

DETAIL = {
    "brief": "Use at most 2 short sentences, about 35 words. Most important or nearest things first.",
    "detailed": "Use 3 to 5 sentences, about 90 words. Go from near to far and describe the layout.",
}


def _client_cfg(provider: str, vision: bool = False):
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider}")
    p = PROVIDERS[provider]
    key = os.environ.get(p["key_env"], "") if p["key_env"] else "ollama"
    if not key:
        raise RuntimeError(f"{p['key_env']} is not set")
    return p["base_url"].rstrip("/"), key, p["vision_model" if vision else "text_model"]


_LOCAL: dict = {}


def _local_chat(messages: list[dict], vision: bool, max_tokens: int) -> tuple[str, dict]:
    """I run small open models in-process with transformers, so the comparison needs no key and no server.
    Qwen2.5-1.5B-Instruct for text, SmolVLM-500M-Instruct for images. Slow on a CPU, but free and private."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    name = PROVIDERS["local"]["vision_model" if vision else "text_model"]
    if name not in _LOCAL:
        if vision:
            _LOCAL[name] = (AutoProcessor.from_pretrained(name),
                            AutoModelForImageTextToText.from_pretrained(name, dtype=torch.float32).eval())
        else:
            _LOCAL[name] = (AutoTokenizer.from_pretrained(name),
                            AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval())
    proc, model = _LOCAL[name]
    t0 = time.perf_counter()
    with torch.inference_mode():
        if vision:
            import io
            from PIL import Image

            parts, images = [], []
            for c in messages[-1]["content"]:
                if c["type"] == "text":
                    parts.append({"type": "text", "text": c["text"]})
                else:
                    b64 = c["image_url"]["url"].split(",", 1)[1]
                    images.append(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))
                    parts.insert(0, {"type": "image"})
            prompt = proc.apply_chat_template([{"role": "user", "content": parts}], add_generation_prompt=True)
            inputs = proc(text=prompt, images=images, return_tensors="pt")
        else:
            prompt = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = proc(prompt, return_tensors="pt")
        n_in = inputs["input_ids"].shape[1]
        out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    tok = proc.tokenizer if vision else proc
    text = tok.decode(out[0, n_in:], skip_special_tokens=True).strip()
    return text, {"provider": "local", "model": name, "latency_s": round(time.perf_counter() - t0, 3),
                  "prompt_tokens": int(n_in), "completion_tokens": int(out.shape[1] - n_in)}


def _reasoning(base: str, model: str) -> tuple[dict, int]:
    """Extra request fields and extra tokens for models that think before they answer. I keep the thinking as
    short as Groq allows: my task is rewriting data, and a blind user is waiting. gpt-oss can't switch it off,
    and one crowded photo cost 782 tokens, so I add 1,200 tokens of room. Without it the thinking could eat the budget
    and leave an empty answer."""
    if "groq.com" not in base:
        return {}, 0
    if "gpt-oss" in model:
        return {"reasoning_effort": "low"}, 1200
    if "qwen3" in model:
        return {"reasoning_effort": "none"}, 0
    return {}, 0


def _post(base: str, key: str, model: str, messages: list[dict], max_tokens: int | None) -> httpx.Response:
    extra, room = _reasoning(base, model)
    return httpx.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": model, "messages": messages, "temperature": SETTINGS.llm_temperature,
              "max_tokens": (max_tokens or SETTINGS.llm_max_tokens) + room, **extra},
        timeout=SETTINGS.llm_timeout,
    )


def _retired(r: httpx.Response) -> bool:
    """Groq answers 404 or 400 when a model has been shut down. All my first Groq models went that way."""
    return r.status_code in (400, 404) and any(c in r.text for c in ("model_decommissioned", "model_not_found"))


def chat(messages: list[dict], provider: str, vision: bool = False, max_tokens: int | None = None) -> tuple[str, dict]:
    if provider == "local":
        return _local_chat(messages, vision, max_tokens or 160)
    base, key, model = _client_cfg(provider, vision)
    # My model chain: the main model first, then the fallbacks. I only move on for 429 (rate limit), a 5xx
    # (model overloaded) or a retired model. A 401 means my key is wrong, and no other model will fix that.
    chain = [model]
    if not vision:
        chain += [m.strip() for m in PROVIDERS[provider].get("fallbacks", "").split(",") if m.strip()]
    t0 = time.perf_counter()
    tried = []
    for m in chain:
        r = _post(base, key, m, messages, max_tokens)
        waits = 0
        while SETTINGS.llm_wait_429 and r.status_code == 429 and waits < 6:
            pause = float(r.headers.get("retry-after") or 20)
            if pause > 120:  # that's the daily limit, not the per-minute one, so waiting won't help
                break
            time.sleep(pause + 1)
            waits += 1
            t0 = time.perf_counter()  # the pause isn't the model's speed, so I don't count it as latency
            r = _post(base, key, m, messages, max_tokens)
        if r.status_code == 429 or r.status_code >= 500 or _retired(r):
            tried.append(f"{m}:{r.status_code}")
            continue
        r.raise_for_status()
        data = r.json()
        usage = data.get("usage") or {}
        text = data["choices"][0]["message"]["content"] or ""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # Qwen3 can print its reasoning first
        if not text:  # an empty answer must not pass as a clean one: silence invents nothing and would score perfectly
            raise RuntimeError(f"{m} returned an empty answer")
        return text, {
            "provider": provider, "model": m, "latency_s": round(time.perf_counter() - t0, 3),
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "skipped_models": tried or None,
        }
    raise RuntimeError(f"every model in my chain is rate-limited or down: {tried}")


# ---------------------------------------------------------------- rules mode (no LLM, offline, same output every time)
_PLURAL = {"person": "people", "bus": "buses", "couch": "couches", "knife": "knives", "skis": "pairs of skis",
           "sheep": "sheep", "scissors": "pairs of scissors", "glass": "glasses", "wine glass": "wine glasses",
           "bench": "benches", "sandwich": "sandwiches", "hot dog": "hot dogs", "toothbrush": "toothbrushes",
           "stairs": "flights of stairs"}
_SINGULAR = {"stairs": "a flight of stairs"}  # "a stairs is close" sounded wrong when I first heard it
_NUM = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def _plural(label, n):
    if n == 1:
        if label in _SINGULAR:
            return _SINGULAR[label]
        return f"a {label}" if label[0] not in "aeiou" else f"an {label}"
    word = _PLURAL.get(label, label + "s")
    return f"{_NUM[n] if n < len(_NUM) else n} {word}"


def _article(place: str) -> str:
    if place == "countryside":
        return "the countryside"
    return f"an {place}" if place[0] in "aeiou" else f"a {place}"


def template_description(scene: dict, detail: str = "brief") -> str:
    objs = scene["objects_near_to_far"]
    if not objs:
        return "I could not recognise any objects in this picture. That does not mean nothing is there."
    parts = []
    if scene.get("setting"):
        st = scene["setting"]
        parts.append("You seem to be inside a vehicle." if st == "inside a vehicle" else f"This looks like {_article(st)}.")
    hazards = [o for o in objs if o.get("possible_obstacle")]
    seen = set()
    for o in hazards:
        if o["label"] in seen or len(seen) == 2:
            continue
        seen.add(o["label"])
        same = [h for h in hazards if h["label"] == o["label"]]
        if len(same) == 1:
            parts.append(f"Caution: {_plural(o['label'], 1)} is {o['distance']}, at {o['direction']}.")
        else:
            # I list the directions left to right (10, 11, 12, 1, 2), the way the clock face runs
            order = list(SETTINGS.clock_names)
            dirs = [d.replace(" o'clock", "") for d in sorted({h["direction"] for h in same}, key=order.index)]
            where = dirs[0] if len(dirs) == 1 else ", ".join(dirs[:-1]) + " and " + dirs[-1]
            parts.append(f"Caution: {_plural(o['label'], len(same))} close in front, at {where} o'clock.")
    # I group by label and keep the position of the nearest one
    groups: dict[str, list[dict]] = {}
    for o in objs:
        groups.setdefault(o["label"], []).append(o)
    limit = 3 if detail == "brief" else 8
    announced = seen
    for label, items in list(groups.items())[:limit]:
        o = items[0]
        if label in announced and len(items) == 1:
            continue  # I've already said it in the caution
        if len(items) == 1:
            parts.append(f"{_plural(label, 1).capitalize()} is {o['distance']}, at {o['direction']}.")
        else:
            parts.append(f"{_plural(label, len(items)).capitalize()}, the nearest {o['distance']} at {o['direction']}.")
    if scene.get("visible_text"):
        parts.append("Text in the image reads: " + "; ".join(scene["visible_text"][:3]) + ".")
    return " ".join(parts)


# ---------------------------------------------------------------- grounded description
def _not_claims(scene: dict) -> list[str]:
    """Words the guardrail must not count as object claims: OCR text, and CLIP's setting ("inside a vehicle"
    is a place, not a claim that a car was detected)."""
    return (scene.get("visible_text") or []) + ([scene["setting"]] if scene.get("setting") else [])


def _obstacle_rule(scene: dict) -> str:
    """The obstacle instruction for this one photo. A general rule ("if an object is flagged, say Caution") made the
    120B model warn about whatever was nearest, in 15 of 26 photos with no obstacle. My code already knows the
    answer, so I tell the model which case it is in."""
    flagged = [f"{o['label']} ({o['distance']}, {o['direction']})" for o in scene["objects_near_to_far"] if o.get("possible_obstacle")]
    if flagged:
        return ("Obstacle instruction: start with \"Caution:\" (\"Attention :\" in French) and warn about these flagged "
                f"obstacles first, in a natural spoken sentence with distance and direction, grouping repeats: "
                f"{', '.join(flagged)}. Use that word only for them.")
    return ("Obstacle instruction: nothing is flagged in this photo. Don't use the word Caution, don't warn, and don't call "
            "anything an obstacle. Just describe. Don't say the way is clear either.")


_WARN = re.compile(r"\b(caution|attention|warning|careful|obstacles?|prudence)\b", re.IGNORECASE)


def check_caution(text: str, scene: dict) -> dict:
    """Does the warning match my hazard rule? CHAIR only looks at object names, so it never sees a false alarm."""
    flagged = [o["label"] for o in scene["objects_near_to_far"] if o.get("possible_obstacle")]
    warned = bool(_WARN.search(text)) and not _WARN.search(" ".join(scene.get("visible_text") or []))
    nearest_named = not flagged or flagged[0] in grounding.mentioned_classes(text, strict=True)
    return {"false_caution": warned and not flagged,
            "missed_caution": bool(flagged) and not (_WARN.search(text) and nearest_named)}


def describe(scene: dict, provider: str, lang: str = "en", detail: str = "brief") -> dict:
    labels = {o["label"] for o in scene["objects_near_to_far"]}
    if provider == "template":
        text = template_description(scene, detail)
        return {"text": text, "meta": {"provider": "template", "model": "rules", "latency_s": 0.0},
                "grounding": grounding.check(text, labels, ocr_lines=_not_claims(scene)), "repaired": False}
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Answer in {LANG_NAMES.get(lang, 'English')}. {DETAIL.get(detail, DETAIL['brief'])}\n"
                                    f"{_obstacle_rule(scene)}\n"
                                    f"Scene data:\n{json.dumps(scene, ensure_ascii=False)}"},
    ]
    text, meta = chat(msgs, provider)
    g = grounding.check(text, labels, scene.get("depth_is_metric", False), _not_claims(scene)) | check_caution(text, scene)
    repaired = False
    # Self-correction: if my guardrail catches an invented object, a distance in metres or a wrong warning, I tell the
    # model exactly what it got wrong and ask once more. Only once, because every retry adds latency.
    if g["hallucinated"] or g["invented_distance"] or g["false_caution"] or g["missed_caution"]:
        problems = []
        if g["hallucinated"]:
            problems.append(f"you mentioned {', '.join(g['hallucinated'])}, which are NOT in the data")
        if g["invented_distance"]:
            problems.append("you gave a numeric distance, which is not allowed")
        if g["false_caution"]:
            problems.append("you warned about an obstacle, but nothing is flagged as one")
        if g["missed_caution"]:
            problems.append("you didn't warn about the flagged obstacle by name")
        msgs += [{"role": "assistant", "content": text},
                 {"role": "user", "content": "Rewrite it: " + " and ".join(problems) + ". Follow the rules strictly."}]
        text2, meta2 = chat(msgs, provider)
        g2 = (grounding.check(text2, labels, scene.get("depth_is_metric", False), _not_claims(scene))
              | check_caution(text2, scene))
        meta["latency_s"] = round(meta["latency_s"] + meta2["latency_s"], 3)
        meta["first_draft"] = text
        meta["first_grounding"] = g
        text, g, repaired = text2, g2, True
    return {"text": text, "meta": meta, "grounding": g, "repaired": repaired}


# ---------------------------------------------------------------- follow-up questions
# Rules mode: words in a question -> COCO classes that could answer it
_INTENTS = {
    "sit": ["chair", "couch", "bench", "bed"], "assis": ["chair", "couch", "bench", "bed"],
    "eat": ["dining table", "pizza", "sandwich", "cake", "bowl"], "drink": ["cup", "bottle", "wine glass"],
    "wash": ["sink"], "toilet": ["toilet"], "phone": ["cell phone"], "cross": ["car", "bus", "truck", "traffic light"],
    "people": ["person"], "someone": ["person"], "anyone": ["person"], "quelqu": ["person"],
}
QA_PROMPT = """You answer a blind user's question about a photo, using ONLY the structured scene data below
(from an object detector and a relative depth model). Same rules: clock-face directions, relative distances only,
never invent objects, never promise that something is safe. If the data cannot answer the question, say so plainly
and suggest what they could do (for example, take another photo closer or from another angle). Answer in 1 to 3 short
spoken sentences."""


def answer(scene: dict, question: str, provider: str, lang: str = "en", history: list | None = None) -> dict:
    if provider == "template":
        q = question.lower()
        wanted = {lab for word, labs in _INTENTS.items() if word in q for lab in labs}
        hits = [o for o in scene["objects_near_to_far"]
                if o["label"] in q or o["label"] in wanted
                or any(re.search(rf"\b{re.escape(w)}\b", q) for w in grounding.SYNONYMS.get(o["label"], []))]
        if hits:
            o = hits[0]
            text = f"The nearest {o['label']} is {o['distance']}, at {o['direction']}."
            if len(hits) > 1:
                text += f" I see {len(hits)} in total."
        else:
            text = "Without the language model I can only answer where a detected object is. Try asking 'where is the chair?'"
        return {"text": text, "meta": {"provider": "template"}}
    msgs = [{"role": "system", "content": QA_PROMPT + f"\nAnswer in {LANG_NAMES.get(lang, 'English')}."},
            {"role": "user", "content": f"Scene data:\n{json.dumps(scene, ensure_ascii=False)}"}]
    for turn in (history or [])[-6:]:
        msgs.append({"role": turn["role"], "content": turn["content"]})
    msgs.append({"role": "user", "content": question})
    text, meta = chat(msgs, provider, max_tokens=200)
    return {"text": text, "meta": meta}


# ---------------------------------------------------------------- free-form VLM baseline
VLM_PROMPT = ("Describe this photo for a blind person in {lang}. {detail} Say where the main things are "
              "(left, centre, right) and which are nearer or farther. Plain spoken sentences.")


def vlm_describe(jpeg_bytes: bytes, provider: str, lang: str = "en", detail: str = "brief") -> dict:
    """The end-to-end alternative I compare against: a vision-language model looks at the pixels itself.
    It reads well, but nothing ties it to what's really in the photo."""
    b64 = base64.b64encode(jpeg_bytes).decode()
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": VLM_PROMPT.format(lang=LANG_NAMES.get(lang, "English"), detail=DETAIL.get(detail, ""))},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ]}]
    text, meta = chat(msgs, provider, vision=True)
    return {"text": text, "meta": meta}
