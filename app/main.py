# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""My FastAPI server: a small JSON API plus one accessible HTML page."""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import describe as D
from . import pipeline, tts
from .config import PROVIDERS, SETTINGS
from .depth import BACKENDS

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="Be My Eyes - grounded scene describer", version="1.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _providers():
    out = [{"id": "template", "label": "No LLM (rules, offline)", "ready": True}]
    for pid, p in PROVIDERS.items():
        ready = pid == "ollama" or bool(os.environ.get(p["key_env"]))
        out.append({"id": pid, "label": f"{pid} ({p['text_model']})", "ready": ready})
    return out


@app.on_event("startup")
def warmup():
    # I load the models at startup so the first photo in class isn't slow.
    if os.environ.get("WARMUP", "1") == "1":
        pipeline.get_detector()
        pipeline.get_depth(SETTINGS.depth_backend)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/config")
def config():
    default = SETTINGS.llm_provider if any(p["id"] == SETTINGS.llm_provider and p["ready"] for p in _providers()) else "template"
    return {"providers": _providers(), "default_provider": default, "depth_backends": list(BACKENDS),
            "default_depth": SETTINGS.depth_backend, "tts": tts.available(), "yolo": SETTINGS.yolo_weights,
            "thresholds": {"det_conf": SETTINGS.det_conf, "hazard_min_nearness": SETTINGS.hazard_min_nearness}}


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/describe")
async def describe_ep(
    image: UploadFile = File(...),
    provider: str = Form("template"),
    lang: str = Form("en"),
    detail: str = Form("brief"),
    depth_backend: str = Form(None),
    ocr: bool = Form(True),
    compare_vlm: bool = Form(False),
):
    data = await image.read()
    if not data:
        raise HTTPException(400, "empty image")
    try:
        return await run_in_threadpool(pipeline.run, data, provider, lang, detail, depth_backend, ocr, compare_vlm)
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}")


class AskBody(BaseModel):
    scene: dict
    question: str
    provider: str = "template"
    lang: str = "en"
    history: list[dict] = []


@app.post("/api/ask")
async def ask_ep(body: AskBody):
    try:
        return await run_in_threadpool(D.answer, body.scene, body.question, body.provider, body.lang, body.history)
    except Exception as e:
        out = D.answer(body.scene, body.question, "template", body.lang)
        out["meta"]["fallback_reason"] = f"{type(e).__name__}: {str(e)[:200]}"
        return out


class TTSBody(BaseModel):
    text: str
    engine: str = "edge"
    lang: str = "en"


@app.post("/api/tts")
async def tts_ep(body: TTSBody):
    try:
        audio, mime, secs = await tts.synth(body.text, body.engine, body.lang)
    except Exception as e:
        raise HTTPException(400, f"{type(e).__name__}: {e}")
    return Response(audio, media_type=mime, headers={"X-TTS-Seconds": f"{secs:.3f}"})
