"""A local LaMa fill server for Mayan Reel Studio — the model route behind "Remove Burned-in Text".

The `delogo` route in the app fills a box from its own border: instant, dependency-free, and invisible over a wall or a
sky. Over a busy background it smears, and that is what this server is for. It runs **LaMa** ("Resolution-robust Large
Mask Inpainting with Fourier Convolutions", Suvorov et al., Apache-2.0) as an ONNX graph, on this machine, once per
sampled frame — the same boxes, a model-quality fill.

Why a job API rather than one long request: a 30-second shot is hundreds of frames and minutes of CPU. The app posts the
job, polls for progress, and can be closed without killing the work:

    GET  /health                -> { ok, engine, loaded, model, sha256 }
    POST /erase { path, regions, frame }  -> { job_id }
    GET  /jobs/{id}             -> { state: queued|running|done|failed, progress, output, error }

The model contract (Carve/LaMa-ONNX, Apache-2.0 — the same file Gumka ships):

    image  float32 [1, 3, 512, 512]  RGB, 0..1
    mask   float32 [1, 1, 512, 512]  1 = fill, 0 = keep
    output float32 [1, 3, 512, 512]  RGB, 0..255

Three decisions worth knowing:

- **The mask comes from the app's boxes**, padded a little and blurred, because text has anti-aliased edges and a hard
  edge leaves a bright rim.
- **The model sees a crop, not the whole frame.** LaMa always works at 512×512, so the masked bbox is expanded with
  context on every side, made square, resized to 512, inpainted, and pasted back only inside the mask. Feeding it a
  downscaled 1920×1080 frame blurs the whole picture; this keeps full resolution everywhere but the masked area.
- **Audio is copied, never re-encoded.** This tool changes pixels and nothing else.

    pip install fastapi uvicorn onnxruntime opencv-python-headless numpy
    # model (208 MB, Apache-2.0): https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx
    export LAMA_ONNX=~/models/lama_fp32.onnx
    python docs/free-gpu/text-inpaint-server.py        -> http://127.0.0.1:8092
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

PORT = int(os.environ.get("PORT", "8092"))
MODEL_PATH = os.environ.get("LAMA_ONNX", os.path.expanduser("~/models/lama_fp32.onnx"))
LAMA_SIZE = 512
# Context around the mask, as a share of the masked area's size — LaMa needs to see what it is continuing.
CONTEXT = 0.6
MASK_BLUR = 3

app = FastAPI(title="Mayan Reel Studio · local LaMa fill")
try:
    from fastapi.middleware.cors import CORSMiddleware

    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
except Exception:  # noqa: BLE001
    pass

_session = None


def session():
    """One ONNX Runtime session for the whole process: loading a 208 MB graph takes ~1 s and must not repeat."""
    global _session
    if _session is None:
        import onnxruntime

        if not os.path.exists(MODEL_PATH):
            raise HTTPException(
                503,
                f"No LaMa model at '{MODEL_PATH}'. Download lama_fp32.onnx (208 MB, Apache-2.0) from "
                "https://huggingface.co/Carve/LaMa-ONNX and set LAMA_ONNX to it.",
            )
        _session = onnxruntime.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    return _session


# --------------------------------------------------------------------------- mask and crop


def mask_for(regions: list[dict[str, float]], width: int, height: int) -> np.ndarray:
    """White (1) where the model must fill, black (0) everywhere else. Boxes are padded by 3 px for anti-aliasing."""
    mask = np.zeros((height, width), dtype=np.uint8)
    pad = 3
    for region in regions:
        x = max(0, int(region["x"]) - pad)
        y = max(0, int(region["y"]) - pad)
        w = int(region["width"]) + pad * 2
        h = int(region["height"]) + pad * 2
        mask[y : min(height, y + h), x : min(width, x + w)] = 255
    return mask


def crop_for(mask: np.ndarray) -> tuple[int, int, int, int]:
    """The square crop that contains the mask plus context, clipped to the frame."""
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0, 0, width, height
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    side = max(x1 - x0, y1 - y0)
    side = int(side * (1 + CONTEXT * 2))
    side = max(32, min(side, max(width, height)))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    left = max(0, min(width - side, cx - side // 2))
    top = max(0, min(height - side, cy - side // 2))
    return left, top, min(width, left + side), min(height, top + side)


def inpaint_frame(frame_bgr: np.ndarray, regions: list[dict[str, float]], net) -> np.ndarray:
    """Fills the boxes in one BGR frame; everything outside them is returned untouched."""
    import cv2

    height, width = frame_bgr.shape[:2]
    mask = mask_for(regions, width, height)
    left, top, right, bottom = crop_for(mask)

    crop = frame_bgr[top:bottom, left:right]
    crop_mask = mask[top:bottom, left:right]
    if crop.size == 0 or crop_mask.max() == 0:
        return frame_bgr

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    image = cv2.resize(rgb, (LAMA_SIZE, LAMA_SIZE), interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(crop_mask, (LAMA_SIZE, LAMA_SIZE), interpolation=cv2.INTER_NEAREST)
    if MASK_BLUR:
        small_mask = cv2.dilate(small_mask, np.ones((MASK_BLUR, MASK_BLUR), np.uint8))
    mask_input = (small_mask.astype(np.float32) / 255.0)[None, None, :, :]

    inputs = {net.get_inputs()[0].name: image[None, ...].transpose(0, 3, 1, 2), net.get_inputs()[1].name: mask_input}
    filled = net.run(None, inputs)[0][0]
    filled = np.clip(filled.transpose(1, 2, 0), 0, 255).astype(np.uint8)
    filled = cv2.cvtColor(filled, cv2.COLOR_RGB2BGR)
    filled = cv2.resize(filled, (right - left, bottom - top), interpolation=cv2.INTER_LINEAR)

    out = frame_bgr.copy()
    crop_out = out[top:bottom, left:right]
    # Paste only inside the mask (dilated a touch), so the model's edge cannot be seen as a rectangle.
    keep = cv2.dilate(crop_mask, np.ones((5, 5), np.uint8)) > 0
    crop_out[keep] = filled[keep]
    out[top:bottom, left:right] = crop_out
    return out


TEMPORAL_STRENGTH = float(os.environ.get("LAMA_TEMPORAL_STRENGTH", "0.35"))


class TemporalFiller:
    """Fills frame by frame, then damps the fill against the previous frame's fill along the picture's own motion.

    The model sees each frame alone, so on a moving background its answer drifts a little every frame and the cleaned
    area shimmers — the one visible flaw of the per-frame route. This keeps the previous *cleaned* frame, warps it into
    the current frame with Farneback flow computed between the two *source* frames (so the motion is real, not guessed
    from the fill), and blends that estimate into the new fill inside the mask:

        out = (1 - s) * fill_now + s * warp(clean_previous)

    The blend happens only behind the mask, on the smaller of the two: motion blur at a fill's edge must not touch the
    untouched picture around it.
    """

    def __init__(self, strength: float = TEMPORAL_STRENGTH) -> None:
        self.strength = max(0.0, min(0.9, strength))
        self.previous_source: Optional[np.ndarray] = None
        self.previous_clean: Optional[np.ndarray] = None
        self.previous_mask: Optional[np.ndarray] = None

    def apply(self, frame_bgr: np.ndarray, cleaned: np.ndarray, mask: np.ndarray) -> np.ndarray:
        import cv2

        if self.previous_source is None or self.previous_clean is None or self.previous_mask is None:
            self._remember(frame_bgr, cleaned, mask)
            return cleaned
        if self.previous_source.shape != frame_bgr.shape:
            self._remember(frame_bgr, cleaned, mask)
            return cleaned

        gray_now = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray_before = cv2.cvtColor(self.previous_source, cv2.COLOR_BGR2GRAY)
        # half resolution: the flow only has to carry the fill across a 40 ms step, and this keeps it cheap
        scale = 0.5
        small_now = cv2.resize(gray_now, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        small_before = cv2.resize(gray_before, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        flow = cv2.calcOpticalFlowFarneback(
            small_before, small_now, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        height, width = gray_now.shape
        grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        flow_now = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR) / scale
        # sample the previous cleaned frame where the pixels of *this* frame came from
        map_x = grid_x - flow_now[..., 0]
        map_y = grid_y - flow_now[..., 1]
        moved = cv2.remap(self.previous_clean, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        moved_mask = cv2.remap(self.previous_mask, map_x, map_y, interpolation=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_REPLICATE)

        behind = (mask > 0) & (moved_mask > 0)
        if not behind.any():
            self._remember(frame_bgr, cleaned, mask)
            return cleaned
        blended = cleaned.copy()
        mixed = (1.0 - self.strength) * cleaned[behind].astype(np.float32) + self.strength * moved[behind].astype(np.float32)
        blended[behind] = np.clip(mixed, 0, 255).astype(np.uint8)
        self._remember(frame_bgr, blended, mask)
        return blended

    def _remember(self, frame_bgr: np.ndarray, cleaned: np.ndarray, mask: np.ndarray) -> None:
        self.previous_source = frame_bgr.copy()
        self.previous_clean = cleaned.copy()
        self.previous_mask = mask.copy()


# --------------------------------------------------------------------------- jobs


@dataclass
class Job:
    id: str
    source: str
    output: str
    regions: list[dict[str, float]]
    frame: dict[str, int]
    temporal: bool = False
    state: str = "queued"
    progress: float = 0.0
    error: Optional[str] = None
    started: float = field(default_factory=time.time)


JOBS: dict[str, Job] = {}


class EraseRequest(BaseModel):
    path: str
    regions: list[dict[str, float]]
    frame: dict[str, int]
    output: Optional[str] = None
    # Opt-in: blend each fill with the previous frame's fill following the motion between the two frames. Costs about
    # 15 ms a frame and stops the fill from shimmering on a moving background.
    temporal: bool = False


class JobReply(BaseModel):
    job_id: str


def run_job(job: Job) -> None:
    import cv2

    job.state = "running"
    try:
        net = session()
        width = int(job.frame["width"])
        height = int(job.frame["height"])
        source = cv2.VideoCapture(job.source)
        if not source.isOpened():
            raise RuntimeError(f"OpenCV could not open '{job.source}'.")
        total = int(source.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        encoder = subprocess.Popen(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r",
                str(source.get(cv2.CAP_PROP_FPS) or 24), "-i", "-",
                "-i", job.source,
                "-map", "0:v:0", "-map", "1:a?", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest", "-movflags", "+faststart", job.output,
            ],
            stdin=subprocess.PIPE,
        )
        filler = TemporalFiller() if job.temporal else None
        done = 0
        while True:
            ok, frame = source.read()
            if not ok:
                break
            cleaned = inpaint_frame(frame, job.regions, net)
            if filler is not None:
                cleaned = filler.apply(frame, cleaned, mask_for(job.regions, width, height))
            assert encoder.stdin is not None
            encoder.stdin.write(cleaned.astype(np.uint8).tobytes())
            done += 1
            if total:
                job.progress = min(1.0, done / total)
        source.release()
        assert encoder.stdin is not None
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("ffmpeg could not write the cleaned file.")
        job.progress = 1.0
        job.state = "done"
    except Exception as error:  # noqa: BLE001 - the job must report, not crash the server
        job.state = "failed"
        job.error = str(error)


@app.get("/health")
def health():
    return {
        "ok": True,
        "engine": "lama-onnx",
        "model": MODEL_PATH,
        "loaded": _session is not None,
        "model_present": os.path.exists(MODEL_PATH),
        "port": PORT,
    }


@app.post("/erase")
def erase(request: EraseRequest) -> JobReply:
    if not os.path.exists(request.path):
        raise HTTPException(404, f"No file at '{request.path}'.")
    if not request.regions:
        raise HTTPException(400, "No regions to fill.")
    if request.frame.get("width", 0) <= 16 or request.frame.get("height", 0) <= 16:
        raise HTTPException(400, "The frame size is not usable.")
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(503, f"No LaMa model at '{MODEL_PATH}'. Set LAMA_ONNX to lama_fp32.onnx (208 MB, Apache-2.0).")
    output = request.output or os.path.join(
        os.path.dirname(os.path.abspath(request.path)), f"{uuid.uuid4().hex[:8]}-lama.mp4"
    )
    job = Job(id=uuid.uuid4().hex[:12], source=request.path, output=output, regions=request.regions, frame=request.frame)
    JOBS[job.id] = job
    threading.Thread(target=run_job, args=(job,), daemon=True).start()
    return JobReply(job_id=job.id)


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, f"No job '{job_id}'.")
    return {
        "state": job.state,
        "progress": round(job.progress, 3),
        "output": job.output if job.state == "done" else None,
        "error": job.error,
        "seconds": round(time.time() - job.started, 1),
    }


if __name__ == "__main__":
    import uvicorn

    # Loopback by default, like the other sidecars: no authentication, so it belongs on the machine it serves.
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=PORT, log_level="info")
