"""A local speech-to-text server for Mayan Reel Studio, built on Shruti — port 8095.

Why this exists: Bengali captions had two bad options. Whisper `large-v3` is 2.9 GB, needs a Python environment and takes
real time per minute of audio, with character error ~1.68. Shruti is a family of small offline models — one per Indian
language, each with English — and the Bengali one is **29.7 MB**.

Measured on this machine, two threads, before any of this was wired into the app: a 6.5 s audio slice from a Flow take
transcribed in **0.54 s** (≈12× faster than real time), and the text came back as
`দাবা খেলায় সবচেয়ে বিপজত চাল কোনটা জানো` against the script's `দাবা খেলায় সবচেয়ে বিপজ্ঞনক চাল কোনটা, জানো?` — one
word mangled, everything else right. That is good enough to place a caption and to *find* the line; it is not good enough
to spell Bengali for a film without a human reading it, which is why the app still prefers a script over a recognition.

    pip install shruti-onnx soundfile fastapi uvicorn
    python shruti-server.py                       ->  http://127.0.0.1:8095
    SHRUTI_LANG=bn SHRUTI_THREADS=2 python shruti-server.py

Licence: Shruti is Apache-2.0 (weights and repository), a modified Cactus Whistle (Apache-2.0). Its NOTICE must travel with
any copy of the weights; see docs/free-gpu/THIRD-PARTY-NOTICES.md. Nothing here uploads audio anywhere.

Contract, deliberately the same shape as the other sidecars so the app has one client per kind of work:

    GET  /health    -> { ok, engine: "shruti", language, languages: [...], loaded, sample_rate: 16000 }
    POST /transcribe { path }            -> { text, language, model, seconds, elapsed }
    POST /transcribe (multipart file)    -> the same

A `path` is read by this process, which is what the app uses: the renderer already knows where the clip is on disk.
"""

from __future__ import annotations

import os
import subprocess
import time
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:  # the model is optional at import time, so /health answers before the first load
    from shruti_onnx import Shruti, LANGUAGES as SHRUTI_LANGUAGES
except Exception:  # noqa: BLE001
    Shruti = None  # type: ignore[assignment]
    SHRUTI_LANGUAGES = []

LANGUAGE = os.environ.get("SHRUTI_LANG", "bn")
SAMPLE_RATE = 16_000
ENGINE = "shruti"

app = FastAPI(title="Mayan Reel Studio — Shruti", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_model: Any = None
_loaded_language: Optional[str] = None


def threads() -> int:
    try:
        return max(1, int(os.environ.get("SHRUTI_THREADS", "2")))
    except ValueError:
        return 2


def load(language: str) -> Any:
    """Loads one language, and only one: two of these resident on a 4 GB machine is how a laptop starts swapping."""
    global _model, _loaded_language
    if _model is not None and _loaded_language == language:
        return _model
    if Shruti is None:
        raise HTTPException(status_code=503, detail="Shruti is not installed here. `pip install shruti-onnx` and restart the server.")
    for variable in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT"):
        os.environ[variable] = str(threads())
    _model = Shruti.load(language)
    _loaded_language = language
    return _model


def read_wav(path: Path) -> tuple[np.ndarray, float]:
    """16 kHz mono float32 in [-1, 1]; anything else is converted with ffmpeg first.

    Shruti documents 16 kHz mono. Feeding it 48 kHz stereo does not raise — it silently transcribes at the wrong speed,
    the same class of failure that made an earlier F5-TTS run judge a reference by its sample count.
    """
    with wave.open(str(path), "rb") as handle:
        rate, channels, width = handle.getframerate(), handle.getnchannels(), handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if (rate, channels, width) != (SAMPLE_RATE, 1, 2):
        raise ValueError(f"expected 16 kHz mono 16-bit, got {rate} Hz / {channels} ch / {width * 8} bit")
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return samples, len(samples) / SAMPLE_RATE


def convert(source: str) -> Path:
    """ffmpeg to a temporary 16 kHz mono wav. Video files are fine — the clip in the app is usually one."""
    target = Path(os.environ.get("TEMP", "/tmp")) / f"shruti-{os.getpid()}-{int(time.time() * 1000)}.wav"
    ffmpeg = os.environ.get("FFMPEG_PATH", "ffmpeg")
    result = subprocess.run(
        [ffmpeg, "-v", "error", "-y", "-i", source, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
         "-c:a", "pcm_s16le", str(target)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise HTTPException(status_code=422, detail=f"ffmpeg could not read that file: {result.stderr.strip()[-300:]}")
    return target


class TranscribeRequest(BaseModel):
    path: Optional[str] = None
    language: Optional[str] = None


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "engine": ENGINE,
        "language": _loaded_language or LANGUAGE,
        "languages": list(SHRUTI_LANGUAGES) if SHRUTI_LANGUAGES else ["bn"],
        "loaded": _model is not None,
        "installed": Shruti is not None,
        "sample_rate": SAMPLE_RATE,
        "threads": threads(),
        "word_timings": False,
    }


@app.post("/transcribe")
def transcribe_path(request: TranscribeRequest) -> dict[str, Any]:
    """The app's route: it already knows where the clip is on disk, so nothing is copied through HTTP."""
    if not request.path:
        raise HTTPException(status_code=400, detail="Send a `path` to transcribe.")
    source = Path(request.path)
    if not source.exists():
        raise HTTPException(status_code=404, detail=f"No file at {source}.")
    return _run(source, request.language)


@app.post("/transcribe-file")
def transcribe_upload(file: UploadFile = File(...), language: Optional[str] = None) -> dict[str, Any]:
    """For anything that cannot read the disk (a browser tab, a test). FastAPI cannot mix a JSON body and a file in one
    route — the file wins and the JSON is silently dropped, which is exactly the bug this split fixes."""
    temporary = Path(os.environ.get("TEMP", "/tmp")) / f"shruti-up-{os.getpid()}-{int(time.time() * 1000)}"
    temporary.write_bytes(file.file.read())
    try:
        return _run(temporary, language)
    finally:
        temporary.unlink(missing_ok=True)


def _run(source: Path, language: Optional[str]) -> dict[str, Any]:
    chosen = (language or LANGUAGE).strip()
    if SHRUTI_LANGUAGES and chosen not in SHRUTI_LANGUAGES:
        raise HTTPException(status_code=400, detail=f"Shruti has no '{chosen}' model. Known: {', '.join(SHRUTI_LANGUAGES)}.")
    wav = convert(str(source))
    try:
        samples, seconds = read_wav(wav)
    finally:
        wav.unlink(missing_ok=True)
    model = load(chosen)
    started = time.time()
    result = model.transcribe(samples)
    elapsed = time.time() - started
    return {
        "text": (result or {}).get("text", "").strip(),
        "language": (result or {}).get("language", chosen),
        "model": f"shruti-{chosen}",
        "seconds": round(seconds, 3),
        "elapsed": round(elapsed, 3),
        # Word timings are not something this model reports; the caption stage aligns by itself.
        "words": [],
    }


if __name__ == "__main__":
    import uvicorn

    # Loopback by default: this server has no authentication and is meant for the machine it runs on. Set HOST=0.0.0.0
    # only where something in front of it does the guarding — a Colab session proxy, for instance.
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8095")), log_level="info")
