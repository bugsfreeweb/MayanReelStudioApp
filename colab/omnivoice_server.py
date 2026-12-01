"""A local Bengali-capable voice server for Mayan Reel Studio — port 8093.

Why this exists: the film's Bengali dialogue had no honest local voice. F5-TTS's base checkpoint is English/Chinese and
returns noise for Bangla; its IndicF5 fine-tune speaks Bengali but sits behind a **gated** Hugging Face repo, so a
download can fail with a 401 that reads like a network error. OmniVoice removes both problems: zero-shot cloning with
**`bn` in its language table**, no gate, Apache-2.0 *code*.

    uv pip install "torch" "torchaudio" soundfile fastapi uvicorn
    python omnivoice_server.py                 ->  http://127.0.0.1:8093
    PORT=8093 OMNIVOICE_THREADS=2 python omnivoice_server.py

Licence, in full, because it decides whether this may ship:

- The **code** (k2-fsa/OmniVoice) is Apache-2.0.
- The **audio tokenizer** shipped with the weights is under the **Boson "Higgs Audio 2" Community Licence**. It permits
  commercial use *until the product passes 100,000 annual active users*, after which Boson must grant an expanded
  licence. That is a condition, not a prohibition — unlike the non-commercial models we refuse to bundle — so the
  server may be used, but the licence text must travel with the app and this paragraph must stay true.
- The weights are ~3.1 GB (`model.safetensors` 2.3 GB + `audio_tokenizer` 768 MB). Nothing here downloads them for you
  beyond what `from_pretrained` does; show the size to a human before starting.

Same contract as `f5tts_server.py` — `/health`, `/voices`, `/tts` — so the app speaks to one shape of server and the
engine underneath can change again later without touching the client.

Reference clips live in `~/f5tts/refs` by default (`OMNIVOICE_REFS` overrides), shared with the F5-TTS server on
purpose: `<name>.wav` plus `<name>.txt` holding exactly what the clip says. OmniVoice can auto-transcribe a reference,
but a transcript in the file is still better than a guess, and it keeps both servers interchangeable.

CPU only in this configuration: `OMNIVOICE_THREADS` (default 2) is applied through `torch.set_num_threads` and the
process is expected to be started pinned (`taskset -c 0,1 …`) so a render elsewhere keeps its cores.
"""

from __future__ import annotations

import base64
import io
import os
import struct
import wave
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

MODEL_ID = os.environ.get("OMNIVOICE_MODEL", "k2-fsa/OmniVoice")
REFS_DIR = Path(os.environ.get("OMNIVOICE_REFS", str(Path.home() / "f5tts" / "refs")))
SAMPLE_RATE = 24_000
ENGINE = "omnivoice"

app = FastAPI(title="Mayan Reel Studio — OmniVoice", version="1.0")
# The renderer calls this directly (as it does for 8091/8092): loopback only, no credentials.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ── language routing ────────────────────────────────────────────────────────────────────────────────────────────────
# A script tells us almost everything, and the model takes a language id. Where two languages share a script
# (Devanagari: Hindi/Marathi/Nepali; Arabic script: Arabic/Urdu/Persian) the caller's `language` wins, then the
# default of the guessed family, then English.
# Code points, not escaped strings: "\\u0980-\\u09FF" is already two characters by the time it is compared, which
# is a bug that only shows up the first time a Bengali line arrives.
_SCRIPT_LANGUAGES: list[tuple[int, int, str, str]] = [
    (0x0980, 0x09FF, "bn", "Bengali"),
    (0x0B80, 0x0BFF, "ta", "Tamil"),
    (0x0C00, 0x0C7F, "te", "Telugu"),
    (0x0C80, 0x0CFF, "kn", "Kannada"),
    (0x0D00, 0x0D7F, "ml", "Malayalam"),
    (0x0A80, 0x0AFF, "gu", "Gujarati"),
    (0x0A00, 0x0A7F, "pa", "Punjabi"),
    (0x0900, 0x097F, "hi", "Hindi"),
    (0x0600, 0x06FF, "ar", "Arabic"),
]



def guess_language(text: str) -> tuple[str, str]:
    """(language_id, human name) from the text's own script. English is the fallback, declared as such."""
    for start, end, code, name in _SCRIPT_LANGUAGES:
        for ch in text:
            if start <= ord(ch) <= end:
                return code, name
    return "en", "English"


class TtsRequest(BaseModel):
    text: str
    # A reference clip name in REFS_DIR; omit it to use OmniVoice's no-reference mode.
    voice: Optional[str] = None
    # "bn", "en", … — sent when the caller knows better than the script.
    language: Optional[str] = None
    speed: Optional[float] = None
    # Voice design instead of cloning: "female, british accent".
    instruct: Optional[str] = None


# ── model ──────────────────────────────────────────────────────────────────────────────────────────────────────────
_model: Any = None


def _threads() -> int:
    raw = os.environ.get("OMNIVOICE_THREADS", "2")
    try:
        return max(1, int(raw))
    except ValueError:
        return 2


def load_model() -> Any:
    """Load once. Importing torch here keeps `/health` answering before the model exists."""
    global _model
    if _model is not None:
        return _model
    try:
        import torch
        from omnivoice import OmniVoice
    except Exception as error:  # noqa: BLE001 — the sentence is the product here
        raise HTTPException(
            status_code=503,
            detail=(
                "OmniVoice is not installed in this environment. "
                f"Install it with `uv pip install omnivoice` (import error: {error})."
            ),
        ) from error
    threads = _threads()
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # already initialised by something else in the process
    device = os.environ.get("OMNIVOICE_DEVICE", "cpu")
    dtype = None
    if device.startswith("cuda"):
        dtype = torch.float16
    _model = OmniVoice.from_pretrained(MODEL_ID, device_map=device, dtype=dtype)
    return _model


def reference_paths(voice: str) -> tuple[Path, Optional[str]]:
    wav = REFS_DIR / f"{voice}.wav"
    if not wav.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No reference clip named '{voice}' in {REFS_DIR}. Add <name>.wav (and <name>.txt for its transcript).",
        )
    txt = REFS_DIR / f"{voice}.txt"
    transcript = txt.read_text(encoding="utf-8").strip() if txt.exists() else None
    return wav, transcript


def to_wav_b64(samples: Any) -> tuple[str, float]:
    """Float samples → 16-bit mono WAV, base64, plus the duration the client checks against the word count."""
    import numpy as np

    array = np.asarray(samples, dtype=np.float32).reshape(-1)
    clipped = np.clip(array, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm)
    duration = len(clipped) / float(SAMPLE_RATE)
    return base64.b64encode(buffer.getvalue()).decode("ascii"), duration


# ── routes ────────────────────────────────────────────────────────────────────────────────────────────────────────
@app.get("/health")
def health() -> dict[str, Any]:
    """Answers before the model is loaded, so the app can grey the button instead of hanging on a 3 GB load."""
    voices = sorted(p.stem for p in REFS_DIR.glob("*.wav")) if REFS_DIR.exists() else []
    return {
        "ok": True,
        "engine": ENGINE,
        "model": MODEL_ID,
        "loaded": _model is not None,
        "sample_rate": SAMPLE_RATE,
        "threads": _threads(),
        "refs_dir": str(REFS_DIR),
        "has_reference": bool(voices),
        "voices": voices,
        # What the app should offer, and the one thing it must not offer: nothing here claims timings.
        "languages": ["en", "bn", "hi", "ta", "te", "kn", "ml", "gu", "pa", "ar"],
        "word_timings": False,
    }


@app.get("/voices")
def voices() -> dict[str, Any]:
    return {"voices": sorted(p.stem for p in REFS_DIR.glob("*.wav")) if REFS_DIR.exists() else []}


@app.post("/tts")
def tts(request: TtsRequest) -> dict[str, Any]:
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Nothing to say: the line is empty.")
    language, language_name = guess_language(text)
    if request.language:
        language = request.language.strip().lower()
        language_name = language

    kwargs: dict[str, Any] = {"text": text, "language_id": language}
    if request.voice:
        wav, transcript = reference_paths(request.voice)
        kwargs["ref_audio"] = str(wav)
        if transcript:
            kwargs["ref_text"] = transcript
    elif request.instruct:
        kwargs["instruct"] = request.instruct
    # Neither a reference nor an instruction is fine: the model has a default voice, and saying so is better than
    # refusing a line the user typed by hand.
    if request.speed and request.speed > 0:
        kwargs["speed"] = float(request.speed)

    model = load_model()
    try:
        audio = model.generate(**kwargs)
    except TypeError as error:
        # A different OmniVoice build may not accept language_id. Try once without it rather than losing the line.
        if "language_id" not in str(error):
            raise HTTPException(status_code=500, detail=f"OmniVoice refused the line: {error}") from error
        kwargs.pop("language_id", None)
        audio = model.generate(**kwargs)
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"OmniVoice failed on this line: {error}") from error

    first = audio[0] if isinstance(audio, (list, tuple)) else audio
    wav_b64, duration = to_wav_b64(first)
    return {
        "wav_b64": wav_b64,
        "sample_rate": SAMPLE_RATE,
        "duration_seconds": duration,
        "voice": request.voice,
        "engine": ENGINE,
        "model": MODEL_ID,
        "language": language,
        "language_name": language_name,
    }


if __name__ == "__main__":
    import uvicorn

    # Loopback by default, as above: the server trusts its caller. HOST=0.0.0.0 only behind a proxy that does not.
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8093")), log_level="info")
