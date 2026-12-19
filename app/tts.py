# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""Server-side text-to-speech options.

My default in the web page is the browser's own Web Speech API: free, offline, starts instantly and uses
the voices of the user's operating system. I added these server engines to compare against it:

* piper   - local neural TTS (VITS), CPU real-time, offline. pip install piper-tts + a voice .onnx
* edge    - Microsoft Edge online neural voices via the free `edge-tts` package (no key, needs internet)
* gtts    - Google Translate voice via `gTTS` (no key, needs internet, robotic)
"""
from __future__ import annotations

import io
import os
import time
import wave

VOICES = {
    "edge": {"en": "en-US-AriaNeural", "fr": "fr-FR-DeniseNeural"},
    "piper": {"en": os.environ.get("PIPER_VOICE_EN", "voices/en_US-lessac-medium.onnx"),
              "fr": os.environ.get("PIPER_VOICE_FR", "voices/fr_FR-siwis-medium.onnx")},
}


def available() -> list[str]:
    out = ["browser"]
    try:
        import piper  # noqa: F401
        if os.path.exists(VOICES["piper"]["en"]):
            out.append("piper")
    except ImportError:
        pass
    for mod, name in (("edge_tts", "edge"), ("gtts", "gtts")):
        try:
            __import__(mod)
            out.append(name)
        except ImportError:
            pass
    return out


async def synth(text: str, engine: str, lang: str = "en") -> tuple[bytes, str, float]:
    """Returns (audio bytes, mime type, seconds taken)."""
    t0 = time.perf_counter()
    if engine == "edge":
        import edge_tts

        buf = io.BytesIO()
        async for chunk in edge_tts.Communicate(text, VOICES["edge"].get(lang, VOICES["edge"]["en"])).stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        return buf.getvalue(), "audio/mpeg", time.perf_counter() - t0
    if engine == "gtts":
        from gtts import gTTS

        buf = io.BytesIO()
        gTTS(text, lang=lang).write_to_fp(buf)
        return buf.getvalue(), "audio/mpeg", time.perf_counter() - t0
    if engine == "piper":
        from piper import PiperVoice

        voice = PiperVoice.load(VOICES["piper"].get(lang, VOICES["piper"]["en"]))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            voice.synthesize_wav(text, wf)
        return buf.getvalue(), "audio/wav", time.perf_counter() - t0
    raise ValueError(f"TTS engine {engine} not available")
