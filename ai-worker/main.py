"""FastAPI service for mask-conditioned Diffusers inpainting and multimedia AI worker."""

from __future__ import annotations

import base64
import io
import os
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("COQUI_TOS_AGREED", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

from abort_manager import abort_manager
from gan_tools import gan_tools
from image_utils import decode_image, encode_png_data_url
from pipeline_manager import pipeline_manager
from routes_blend import router as blend_router
from routes_music_sfx import router as music_sfx_router
from acestep_pipeline import acestep_pipeline  # noqa: F401 — registers with vram_manager on import
from routes_video import router as video_router
from routes_voice import router as voice_router
from video_pipeline import video_pipeline
from voice_pipeline import voice_pipeline
from vram_manager import vram_manager


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Pre-warm CPU YourTTS in background (unless MOCK_INPAINT=1) and unload VRAM on shutdown."""
    if not pipeline_manager.mock_mode:
        def _worker() -> None:
            try:
                voice_pipeline.preload()
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()
    try:
        yield
    finally:
        vram_manager.unload_all()


app = FastAPI(title="Generative Studio AI Worker", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class DecodeImageRequest(BaseModel):
    image_b64: str
    filename: Optional[str] = None


@app.post("/decode-image")
def decode_image_endpoint(req: DecodeImageRequest) -> dict:
    """Decode any image format (HEIC, HEIF, AVIF, TIFF, BMP, WEBP, PNG, JPG) to browser-safe PNG."""
    try:
        img = decode_image(req.image_b64)
        out_mode = "RGBA" if "A" in img.getbands() else "RGB"
        converted = img.convert(out_mode)
        return {
            "data_url": encode_png_data_url(converted),
            "width": converted.width,
            "height": converted.height,
            "format": img.format or "UNKNOWN",
        }
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported or corrupt image ({req.filename or 'upload'}): {exc}",
        ) from exc


class AbortRequest(BaseModel):
    request_id: Optional[str] = None


@app.post("/abort")
def abort_inference(req: AbortRequest) -> dict:
    """Abort an active GPU inference by request_id, or abort all active requests."""
    if req.request_id:
        found = abort_manager.abort(req.request_id)
        return {"aborted": found, "request_id": req.request_id}
    count = abort_manager.abort_all()
    return {"aborted": count > 0, "aborted_count": count}


class AnalyzeMediaRequest(BaseModel):
    filename: str
    mime_type: Optional[str] = None
    data_b64: str


@app.post("/analyze-media")
def analyze_media(req: AnalyzeMediaRequest) -> dict:
    """Extract text, metadata, and previews from uploaded PDF, text, image, audio, or video files."""
    fname = req.filename
    lower = fname.lower()
    payload = req.data_b64.split(",", 1)[1] if "," in req.data_b64 else req.data_b64
    try:
        raw = base64.b64decode(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 payload: {exc}") from exc

    # 1. PDF
    if lower.endswith(".pdf") or (req.mime_type and "pdf" in req.mime_type.lower()):
        try:
            import pypdf

            reader = pypdf.PdfReader(io.BytesIO(raw))
            pages_text = [p.extract_text() or "" for p in reader.pages[:25]]
            full_text = "\n".join(pages_text).strip()
            return {
                "kind": "pdf",
                "filename": fname,
                "pages": len(reader.pages),
                "extracted_text": full_text[:8000],
                "summary": f"PDF document ({len(reader.pages)} pages, {len(full_text)} chars extracted).",
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse PDF '{fname}': {exc}") from exc

    # 2. Text / Markdown / JSON / CSV
    if (
        any(lower.endswith(ext) for ext in (".txt", ".md", ".csv", ".json", ".srt"))
        or (req.mime_type and req.mime_type.startswith("text/"))
    ):
        text = raw.decode("utf-8", errors="replace").strip()
        return {
            "kind": "text",
            "filename": fname,
            "extracted_text": text[:8000],
            "summary": f"Text file ({len(text)} chars).",
        }

    # 3. Image (including HEIC/HEIF/TIFF/BMP/WEBP/PNG/JPG)
    if (
        any(lower.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif", ".bmp", ".tif", ".tiff"))
        or (req.mime_type and req.mime_type.startswith("image/"))
    ):
        try:
            img = decode_image(req.data_b64).convert("RGB")
            w, h = img.size
            arr = np.asarray(img.resize((32, 32)))
            r_m, g_m, b_m = arr.mean(axis=(0, 1)).astype(int).tolist()
            preview_url = encode_png_data_url(img)
            return {
                "kind": "image",
                "filename": fname,
                "width": w,
                "height": h,
                "preview_b64": preview_url,
                "summary": f"Image {w}x{h}px (avg RGB {r_m},{g_m},{b_m}).",
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode image '{fname}': {exc}") from exc

    # 4. Audio
    if (
        any(lower.endswith(ext) for ext in (".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".webm"))
        or (req.mime_type and req.mime_type.startswith("audio/"))
    ):
        ext = Path(fname).suffix if "." in fname else ".wav"
        fd, tmp_path = tempfile.mkstemp(suffix=ext)
        os.close(fd)
        try:
            with open(tmp_path, "wb") as f:
                f.write(raw)
            import librosa
            import soundfile as sf

            audio, sr = librosa.load(tmp_path, sr=22050, mono=True)
            dur = round(len(audio) / float(sr), 2)
            wav_buf = io.BytesIO()
            sf.write(wav_buf, audio.astype(np.float32), sr, format="WAV")
            wav_b64 = "data:audio/wav;base64," + base64.b64encode(wav_buf.getvalue()).decode("ascii")
            return {
                "kind": "audio",
                "filename": fname,
                "duration_sec": dur,
                "audio_b64": wav_b64,
                "summary": f"Audio track ({dur}s, {sr}Hz).",
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse audio '{fname}': {exc}") from exc
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    # 5. Video
    if (
        any(lower.endswith(ext) for ext in (".mp4", ".mov", ".webm", ".mkv", ".avi"))
        or (req.mime_type and req.mime_type.startswith("video/"))
    ):
        ext = Path(fname).suffix if "." in fname else ".mp4"
        fd, tmp_path = tempfile.mkstemp(suffix=ext)
        os.close(fd)
        try:
            with open(tmp_path, "wb") as f:
                f.write(raw)
            try:
                from moviepy import VideoFileClip
            except ImportError:
                import moviepy.editor as mpe

                VideoFileClip = mpe.VideoFileClip
            clip = VideoFileClip(tmp_path)
            dur = round(float(clip.duration or 0), 2)
            w, h = clip.size
            frame0 = Image.fromarray(clip.get_frame(min(0.2, dur / 2.0))).convert("RGB")
            clip.close()
            return {
                "kind": "video",
                "filename": fname,
                "duration_sec": dur,
                "width": w,
                "height": h,
                "preview_b64": encode_png_data_url(frame0),
                "summary": f"Video clip {w}x{h}px, {dur}s.",
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse video '{fname}': {exc}") from exc
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    raise HTTPException(status_code=400, detail=f"Unsupported file type: {fname}")


@app.get("/health")
def health() -> dict:
    status = pipeline_manager.get_status()
    status["active_requests"] = abort_manager.active_count
    status["gan_tools"] = gan_tools.get_status()
    status["video_pipeline"] = video_pipeline.get_status()
    status["voice_pipeline"] = voice_pipeline.get_status()
    status["vram"] = vram_manager.get_status()
    return status


app.include_router(blend_router)
app.include_router(voice_router)
app.include_router(video_router)
app.include_router(music_sfx_router)
