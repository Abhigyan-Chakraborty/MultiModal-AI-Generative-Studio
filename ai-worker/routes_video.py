"""FastAPI router for AnimateDiff video generation, progressive preview, and scene concatenation."""

from __future__ import annotations

import base64
import os
import tempfile
import time
from typing import Literal, Optional
import uuid

from fastapi import APIRouter, HTTPException
from PIL import Image
from pydantic import BaseModel, Field, model_validator

from abort_manager import abort_manager
from image_utils import decode_image
from pipeline_manager import pipeline_manager
from video_pipeline import video_pipeline

router = APIRouter(tags=["video"])


class GenerateVideoRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    negative_prompt: str = Field(
        default="blurry, low quality, artifacts, deformed, cartoon, anime, 3d render, sketch, watermark, flicker, flat lighting"
    )
    num_frames: Optional[int] = Field(default=None, ge=8)
    duration_sec: float = Field(default=2.0, ge=1.0)
    width: int = Field(default=640, ge=256, le=896)
    height: int = Field(default=384, ge=256, le=768)
    steps: int = Field(default=26, ge=10, le=50)
    guidance_scale: float = Field(default=7.5, ge=1.0, le=15.0)
    fps: float = Field(default=8.0, ge=4.0, le=30.0)
    seed: int = Field(default=-1)
    reference_image_b64: Optional[str] = None
    request_id: Optional[str] = None
    fantasize: float = Field(default=0.35, ge=0.0, le=1.0)
    motion_intensity: float = Field(default=0.6, ge=0.0, le=1.0)
    style_preset: str = Field(default="cinematic")


@router.post("/generate-video")
def generate_video(req: GenerateVideoRequest) -> dict:
    t0 = time.perf_counter()
    ref_img = None
    if req.reference_image_b64:
        try:
            ref_img = decode_image(req.reference_image_b64).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid reference image: {exc}") from exc

    req_id = req.request_id or str(uuid.uuid4())
    abort_evt = abort_manager.create_token(req_id)
    target_frames = (
        req.num_frames
        if req.num_frames is not None
        else max(8, int(round(req.duration_sec * req.fps)))
    )
    video_pipeline.init_preview(req_id)

    try:
        if pipeline_manager.mock_mode:
            cache_hit, compiled_backend = video_pipeline.consume_mock_cache_state()
            used_seed = req.seed if req.seed >= 0 else 42
            frames = [
                Image.new("RGB", (req.width, req.height), (40 + i * 8, 25, 80 + i * 5))
                for i in range(target_frames)
            ]
            used_model = "mock-animatediff"
            first_frame_b64 = video_pipeline.publish_first_frame(req_id, frames[0], progress=0.8)
            video_pipeline.update_preview(req_id, status="done", progress=1.0, first_frame_b64=first_frame_b64)
        else:
            frames, used_seed, used_model = video_pipeline.generate_clip(
                prompt=req.prompt,
                negative_prompt=req.negative_prompt,
                num_frames=target_frames,
                width=req.width,
                height=req.height,
                num_inference_steps=req.steps,
                guidance_scale=req.guidance_scale,
                seed=req.seed,
                reference_image=ref_img,
                abort_event=abort_evt,
                fps=req.fps,
                fantasize=req.fantasize,
                motion_intensity=req.motion_intensity,
                style_preset=req.style_preset,
                preview_request_id=req_id,
            )
            meta = video_pipeline.get_last_generation_meta()
            compiled_backend = meta.get("compiled_backend", "eager")
            cache_hit = bool(meta.get("cache_hit", False))
            first_frame_b64 = (
                video_pipeline.publish_first_frame(req_id, frames[0], progress=1.0)
                if frames
                else None
            )
            video_pipeline.update_preview(req_id, status="done", progress=1.0, first_frame_b64=first_frame_b64)

        out_fps = (
            min(req.fps, len(frames) / max(1.0, req.duration_sec))
            if "animatediff" in used_model
            else req.fps
        )
        effective_fps = max(6.0, out_fps)
        mp4_path = video_pipeline.frames_to_mp4(frames, fps=effective_fps)
        try:
            with open(mp4_path, "rb") as f:
                mp4_b64 = base64.b64encode(f.read()).decode("ascii")
        finally:
            if os.path.exists(mp4_path):
                os.unlink(mp4_path)

    except RuntimeError as exc:
        video_pipeline.update_preview(req_id, status="error", progress=0.0)
        if "aborted" in str(exc).lower():
            raise HTTPException(status_code=499, detail="Video generation aborted by user") from exc
        raise HTTPException(status_code=500, detail=f"Video generation failed: {exc}") from exc
    except Exception as exc:
        video_pipeline.update_preview(req_id, status="error", progress=0.0)
        raise HTTPException(status_code=500, detail=f"Video generation failed: {exc}") from exc
    finally:
        abort_manager.remove_token(req_id)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    actual_duration_sec = round(len(frames) / max(1.0, effective_fps), 3)
    return {
        "video_b64": f"data:video/mp4;base64,{mp4_b64}",
        "first_frame_b64": first_frame_b64,
        "num_frames": len(frames),
        "fps": req.fps,
        "duration_sec": actual_duration_sec,
        "seed": used_seed,
        "model_id": used_model,
        "compiled_backend": compiled_backend,
        "cache_hit": cache_hit,
        "elapsed_ms": elapsed_ms,
        "request_id": req_id,
    }


@router.get("/video-preview/{request_id}")
def get_video_preview(request_id: str) -> dict:
    return video_pipeline.get_preview(request_id)


class CharacterLineInput(BaseModel):
    character_name: str = Field(default="Speaker")
    profile_id: str = Field(default="en-US-AvaMultilingualNeural")
    text: str = Field(default="")
    audio_b64: Optional[str] = None
    gap_after_sec: float = Field(default=0.35, ge=0.0, le=5.0)
    volume: float = Field(default=1.0, ge=0.0, le=2.0)
    include_in_composite: bool = Field(default=True)


class SfxLayerInput(BaseModel):
    sfx_id: str = Field(..., min_length=1)
    volume: float = Field(default=0.5, ge=0.0, le=2.0)


class SceneConcatItem(BaseModel):
    video_b64: str
    audio_b64: Optional[str] = None
    character_lines: list[CharacterLineInput] = Field(default_factory=list)
    sfx_layers: list[SfxLayerInput] = Field(default_factory=list)
    transition: Literal["cut", "crossfade", "fade"] = Field(default="cut")


class ConcatenateVideosRequest(BaseModel):
    scenes: Optional[list[SceneConcatItem]] = None
    scene_videos_b64: Optional[list[str]] = None
    audio_b64: Optional[str] = None
    music_b64: Optional[str] = None
    music_volume: float = Field(default=0.35, ge=0.0, le=2.0)
    transition_sec: float = Field(default=0.5, ge=0.0, le=3.0)

    @model_validator(mode="after")
    def _ensure_non_empty_scenes(self) -> "ConcatenateVideosRequest":
        has_scenes = bool(self.scenes and len(self.scenes) > 0)
        has_legacy = bool(self.scene_videos_b64 and len(self.scene_videos_b64) > 0)
        if not has_scenes and not has_legacy:
            raise ValueError("Either 'scenes' or 'scene_videos_b64' must be non-empty.")
        return self


@router.post("/concatenate-videos")
def concatenate_videos(req: ConcatenateVideosRequest) -> dict:
    t0 = time.perf_counter()
    temp_files: list[str] = []
    audio_path: Optional[str] = None

    try:
        scene_videos: list[str]
        scene_specs: Optional[list[dict]] = None
        if req.scenes and len(req.scenes) > 0:
            scene_videos = [s.video_b64 for s in req.scenes]
            scene_specs = [s.model_dump() for s in req.scenes]
        else:
            scene_videos = list(req.scene_videos_b64 or [])

        for v_b64 in scene_videos:
            payload = v_b64.split(",", 1)[1] if "," in v_b64 else v_b64
            raw = base64.b64decode(payload)
            fd, p = tempfile.mkstemp(suffix=".mp4")
            os.close(fd)
            with open(p, "wb") as f:
                f.write(raw)
            temp_files.append(p)

        if req.audio_b64:
            a_payload = req.audio_b64.split(",", 1)[1] if "," in req.audio_b64 else req.audio_b64
            a_raw = base64.b64decode(a_payload)
            fd, audio_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            with open(audio_path, "wb") as f:
                f.write(a_raw)

        out_path = video_pipeline.concatenate_scene_videos(
            temp_files,
            audio_path=audio_path,
            scene_specs=scene_specs,
            music_b64=req.music_b64,
            music_volume=req.music_volume,
            transition_sec=req.transition_sec,
        )
        temp_files.append(out_path)
        with open(out_path, "rb") as f:
            final_b64 = base64.b64encode(f.read()).decode("ascii")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video concatenation failed: {exc}") from exc
    finally:
        for p in temp_files:
            if os.path.exists(p):
                os.unlink(p)
        if audio_path and os.path.exists(audio_path):
            os.unlink(audio_path)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "video_b64": f"data:video/mp4;base64,{final_b64}",
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }


class SynthesizeSceneAudioRequest(BaseModel):
    character_lines: list[CharacterLineInput] = Field(default_factory=list)
    sfx_layers: list[SfxLayerInput] = Field(default_factory=list)
    generated_sfx_b64: Optional[str] = None
    sfx_enabled: bool = Field(default=True)
    target_duration_sec: Optional[float] = Field(default=None, ge=0.5, le=300.0)


@router.post("/synthesize-scene-audio")
def synthesize_scene_audio(req: SynthesizeSceneAudioRequest) -> dict:
    """Synthesize per-character dialogue segments for a single scene and amalgamate into a verifiable composite track."""
    import io
    import numpy as np
    import soundfile as sf
    from sfx_generator import get_sfx_b64

    sr = 24000
    segments_out: list[dict] = []
    composite_parts: list[np.ndarray] = []

    try:
        for idx, line in enumerate(req.character_lines):
            text = (line.text or "").strip()
            seg_b64 = line.audio_b64
            if not seg_b64:
                if not text:
                    continue
                raw_arr, seg_sr = video_pipeline._synthesize_character_line(line.profile_id, text)
                arr = np.asarray(raw_arr, dtype=np.float32)
                if arr.ndim > 1:
                    arr = arr.mean(axis=1)
                if seg_sr != sr and len(arr) > 0:
                    import librosa
                    arr = librosa.resample(arr, orig_sr=seg_sr, target_sr=sr).astype(np.float32)
                seg_buf = io.BytesIO()
                sf.write(seg_buf, arr, sr, format="WAV")
                seg_b64 = "data:audio/wav;base64," + base64.b64encode(seg_buf.getvalue()).decode("ascii")
            else:
                arr = video_pipeline._decode_audio_b64_to_array(seg_b64, target_sr=sr)
            seg_dur = round(len(arr) / float(sr), 2)
            segments_out.append({
                "index": idx,
                "character_name": line.character_name,
                "text": text,
                "audio_b64": seg_b64,
                "duration_sec": seg_dur,
            })

            if line.include_in_composite and len(arr) > 0:
                composite_parts.append(arr * float(line.volume))
                gap_samples = int(max(0.0, float(line.gap_after_sec)) * sr)
                if gap_samples > 0:
                    composite_parts.append(np.zeros(gap_samples, dtype=np.float32))

        if composite_parts:
            mix = np.concatenate(composite_parts).astype(np.float32)
        else:
            dur = float(req.target_duration_sec or 2.0)
            mix = np.zeros(int(dur * sr), dtype=np.float32)

        if req.target_duration_sec:
            target_len = int(float(req.target_duration_sec) * sr)
            if len(mix) < target_len:
                mix = np.pad(mix, (0, target_len - len(mix)))

        if req.sfx_enabled:
            for sfx in req.sfx_layers:
                try:
                    sfx_data = get_sfx_b64(sfx.sfx_id)
                    s_arr = video_pipeline._decode_audio_b64_to_array(sfx_data["audio_b64"], target_sr=sr)
                    if len(s_arr) > 0:
                        if len(s_arr) < len(mix):
                            reps = int(np.ceil(len(mix) / len(s_arr)))
                            s_arr = np.tile(s_arr, reps)
                        mix = mix + s_arr[: len(mix)] * float(sfx.volume) * 0.45
                except Exception:
                    pass

            if req.generated_sfx_b64:
                try:
                    g_arr = video_pipeline._decode_audio_b64_to_array(req.generated_sfx_b64, target_sr=sr)
                    if len(g_arr) > 0:
                        if len(g_arr) < len(mix):
                            reps = int(np.ceil(len(mix) / len(g_arr)))
                            g_arr = np.tile(g_arr, reps)
                        mix = mix + g_arr[: len(mix)] * 0.35
                except Exception:
                    pass

        peak = float(np.max(np.abs(mix))) if len(mix) > 0 else 0.0
        if peak > 1e-6:
            mix = mix / max(1.0, peak / 0.89125)

        buf = io.BytesIO()
        sf.write(buf, mix.astype(np.float32), sr, format="WAV")
        scene_audio_b64 = "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        return {
            "scene_audio_b64": scene_audio_b64,
            "duration_sec": round(len(mix) / float(sr), 2),
            "sample_rate": sr,
            "segments": segments_out,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Scene audio synthesis failed: {exc}") from exc
