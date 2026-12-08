"""Video generation pipeline for 6 GB VRAM (AnimateDiff when cached, SD 1.5 Cinematic Motion otherwise)."""

from __future__ import annotations

import base64
from collections import OrderedDict
import gc
import importlib.util
import io
import logging
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
import threading
from typing import Any
import zlib

import numpy as np
from PIL import Image

from image_utils import encode_png_data_url
from vram_manager import vram_manager

logger = logging.getLogger(__name__)

LIGHTNING_ADAPTER_DIR = Path(__file__).resolve().parent / "weights" / "animatediff-lightning"
SFX_CACHE_DIR = Path(__file__).resolve().parent / "sfx_cache"
MIX_SAMPLE_RATE = 24000
MASTER_PEAK_TARGET = 0.90  # -0.915 dBFS headroom so AAC encoding stays <= 0 dBFS


class VideoPipelineManager:
    """Manages video clip generation on 6 GB VRAM with instant local SD 1.5 fallback."""

    def __init__(self) -> None:
        self.base_model_id = os.getenv(
            "VIDEO_BASE_MODEL_ID", "SG161222/Realistic_Vision_V5.1_noVAE"
        )
        self.motion_adapter_id = os.getenv(
            "MOTION_ADAPTER_ID", "guoyww/animatediff-motion-adapter-v1-5-3"
        )
        self._pipeline: Any = None
        self._t2i_pipeline: Any = None
        self._i2i_pipeline: Any = None
        self._loaded = False
        self._loading = False
        self._mode: str = "unloaded"
        self._is_lightning: bool = False
        self._lock = threading.Lock()

        # M4 F9: Compilation, pipeline cache tracking, keyframe batching & progressive preview
        self._compiled_backend: str = "unloaded"
        self._last_compiled_backend: str = "unloaded"
        self._cache_hits: int = 0
        self._last_cache_hit: bool = False
        self._last_batched_keyframes: bool = False
        self._mock_cache_warm: bool = False

        self._preview_lock = threading.Lock()
        self._previews: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._max_previews = 64

    def _free_other_pipelines(self) -> None:
        """Free other GPU subsystems before loading video pipeline."""
        vram_manager.free_other_pipelines(keep="video_pipeline")

    # ── Progressive First-Frame Preview Registry ─────────────────────

    def init_preview(self, request_id: str) -> None:
        with self._preview_lock:
            self._previews[request_id] = {
                "request_id": request_id,
                "status": "generating",
                "first_frame_b64": None,
                "progress": 0.05,
            }
            self._previews.move_to_end(request_id)
            while len(self._previews) > self._max_previews:
                self._previews.popitem(last=False)

    def publish_first_frame(
        self,
        request_id: str,
        image: Image.Image,
        progress: float = 0.25,
    ) -> str:
        frame_b64 = encode_png_data_url(image.convert("RGB"))
        clamped = float(max(0.0, min(1.0, progress)))
        with self._preview_lock:
            entry = self._previews.get(request_id)
            if entry is None:
                entry = {
                    "request_id": request_id,
                    "status": "generating",
                    "first_frame_b64": frame_b64,
                    "progress": clamped,
                }
                self._previews[request_id] = entry
            else:
                entry["first_frame_b64"] = frame_b64
                entry["progress"] = max(float(entry.get("progress", 0.0)), clamped)
            self._previews.move_to_end(request_id)
            while len(self._previews) > self._max_previews:
                self._previews.popitem(last=False)
        return frame_b64

    def update_preview(
        self,
        request_id: str,
        status: str | None = None,
        progress: float | None = None,
        first_frame_b64: str | None = None,
    ) -> None:
        with self._preview_lock:
            entry = self._previews.get(request_id)
            if entry is None:
                entry = {
                    "request_id": request_id,
                    "status": status or "pending",
                    "first_frame_b64": first_frame_b64,
                    "progress": float(max(0.0, min(1.0, progress))) if progress is not None else 0.0,
                }
                self._previews[request_id] = entry
            else:
                if status is not None:
                    entry["status"] = status
                if progress is not None:
                    entry["progress"] = float(max(0.0, min(1.0, progress)))
                if first_frame_b64 is not None:
                    entry["first_frame_b64"] = first_frame_b64
            self._previews.move_to_end(request_id)
            while len(self._previews) > self._max_previews:
                self._previews.popitem(last=False)

    def get_preview(self, request_id: str) -> dict[str, Any]:
        with self._preview_lock:
            entry = self._previews.get(request_id)
            if entry is None:
                return {
                    "request_id": request_id,
                    "status": "pending",
                    "first_frame_b64": None,
                    "progress": 0.0,
                }
            return dict(entry)

    # ── Safe torch.compile & Cache Helpers ───────────────────────────

    def _compile_unet_safe(self, pipe: Any) -> str:
        """
        Safely compile pipe.unet via torch.compile with Windows/Triton fallback.
        Skips inductor when triton is absent (prevents lazy forward crashes on Windows).
        """
        if pipe is None or not hasattr(pipe, "unet") or pipe.unet is None:
            return "eager"

        backend_pref = os.getenv("VIDEO_COMPILE_BACKEND", "auto").strip().lower()
        if backend_pref in ("none", "off", "disabled", "eager"):
            setattr(pipe, "_compiled_backend", "eager")
            return "eager"

        try:
            import torch
        except ImportError:
            setattr(pipe, "_compiled_backend", "eager")
            return "eager"

        if not hasattr(torch, "compile"):
            setattr(pipe, "_compiled_backend", "eager")
            return "eager"

        has_triton = importlib.util.find_spec("triton") is not None
        if backend_pref != "auto":
            if backend_pref == "inductor" and not has_triton:
                candidates = ["aot_eager"]
            else:
                candidates = [backend_pref]
        elif torch.cuda.is_available() and has_triton:
            candidates = ["inductor", "aot_eager"]
        else:
            candidates = ["aot_eager"]

        orig_unet = getattr(pipe.unet, "_orig_mod", pipe.unet)
        for cand in candidates:
            try:
                compiled_unet = torch.compile(orig_unet, backend=cand, mode="default")
                pipe.unet = compiled_unet
                setattr(pipe, "_compiled_backend", cand)
                setattr(pipe, "_orig_unet_ref", orig_unet)
                return cand
            except Exception as exc:
                logger.warning("torch.compile(pipe.unet, backend=%s) failed: %s", cand, exc)

        pipe.unet = orig_unet
        setattr(pipe, "_compiled_backend", "eager")
        return "eager"

    def _unwrap_compiled_unet(self, pipe: Any) -> None:
        """Restore uncompiled UNet on lazy torch.compile runtime failure."""
        if pipe is not None and hasattr(pipe, "unet"):
            orig = getattr(pipe, "_orig_unet_ref", None) or getattr(pipe.unet, "_orig_mod", None)
            if orig is not None:
                pipe.unet = orig
            setattr(pipe, "_compiled_backend", "eager")
        self._compiled_backend = "eager"
        self._last_compiled_backend = "eager"

    def consume_mock_cache_state(self) -> tuple[bool, str]:
        """Track cache_hit state cleanly across mock-mode /generate-video calls."""
        with self._lock:
            hit = self._mock_cache_warm
            if hit:
                self._cache_hits += 1
            else:
                self._mock_cache_warm = True
            self._last_cache_hit = hit
            self._compiled_backend = "mock-eager"
            self._last_compiled_backend = "mock-eager"
            return hit, "mock-eager"

    def get_last_generation_meta(self) -> dict[str, Any]:
        return {
            "compiled_backend": self._last_compiled_backend,
            "cache_hit": self._last_cache_hit,
            "cache_hits": self._cache_hits,
            "batched_keyframes": self._last_batched_keyframes,
        }

    @staticmethod
    def compute_keyframe_batch_size(vram_free_mb: int, remaining_keyframes: int) -> int:
        """Choose safe keyframe batch size based on free 6GB VRAM headroom."""
        if remaining_keyframes <= 1 or vram_free_mb < 2000:
            return 1
        if vram_free_mb < 3500:
            return min(remaining_keyframes, 2)
        return min(remaining_keyframes, 4)

    # ── Pipeline Loaders ─────────────────────────────────────────────

    def _load_animatediff_if_cached(self) -> Any | None:
        if self._pipeline is not None:
            self._cache_hits += 1
            self._last_cache_hit = True
            self._last_compiled_backend = getattr(
                self._pipeline, "_compiled_backend", self._compiled_backend
            )
            return self._pipeline

        import torch
        from diffusers import AnimateDiffPipeline, EulerDiscreteScheduler, MotionAdapter

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        adapter = None
        is_lightning = False
        if (LIGHTNING_ADAPTER_DIR / "diffusion_pytorch_model.safetensors").exists():
            try:
                adapter = MotionAdapter.from_pretrained(
                    str(LIGHTNING_ADAPTER_DIR), torch_dtype=dtype, local_files_only=True
                )
                is_lightning = True
            except Exception:
                adapter = None

        if adapter is None:
            try:
                adapter = MotionAdapter.from_pretrained(
                    self.motion_adapter_id, torch_dtype=dtype, local_files_only=True
                )
            except Exception:
                return None

        self._loading = True
        self._free_other_pipelines()
        try:
            pipe = AnimateDiffPipeline.from_pretrained(
                self.base_model_id,
                motion_adapter=adapter,
                torch_dtype=dtype,
                safety_checker=None,
                local_files_only=True,
            )
            if is_lightning:
                pipe.scheduler = EulerDiscreteScheduler.from_config(
                    pipe.scheduler.config,
                    timestep_spacing="trailing",
                    beta_schedule="linear",
                )
            else:
                from diffusers import DDIMScheduler
                pipe.scheduler = DDIMScheduler.from_config(
                    pipe.scheduler.config,
                    clip_sample=False,
                    timestep_spacing="linspace",
                    beta_schedule="linear",
                    steps_offset=1,
                )
            pipe = pipe.to(device)
            pipe.enable_attention_slicing()
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            if hasattr(pipe, "enable_vae_tiling"):
                pipe.enable_vae_tiling()

            backend = self._compile_unet_safe(pipe)
            self._pipeline = pipe
            self._is_lightning = is_lightning
            self._loaded = True
            self._mode = "animatediff-lightning" if is_lightning else "animatediff"
            self._compiled_backend = backend
            self._last_compiled_backend = backend
            self._last_cache_hit = False
            return self._pipeline
        finally:
            self._loading = False

    def _load_keyframe_pipeline(self, has_reference: bool) -> Any:
        if has_reference and self._i2i_pipeline is not None:
            self._cache_hits += 1
            self._last_cache_hit = True
            self._last_compiled_backend = getattr(
                self._i2i_pipeline, "_compiled_backend", self._compiled_backend
            )
            return self._i2i_pipeline
        if not has_reference and self._t2i_pipeline is not None:
            self._cache_hits += 1
            self._last_cache_hit = True
            self._last_compiled_backend = getattr(
                self._t2i_pipeline, "_compiled_backend", self._compiled_backend
            )
            return self._t2i_pipeline

        import torch
        from diffusers import (
            AutoPipelineForImage2Image,
            AutoPipelineForText2Image,
            DPMSolverMultistepScheduler,
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        self._loading = True
        self._free_other_pipelines()
        try:
            cls = AutoPipelineForImage2Image if has_reference else AutoPipelineForText2Image
            try:
                pipe = cls.from_pretrained(
                    self.base_model_id,
                    torch_dtype=dtype,
                    safety_checker=None,
                    local_files_only=True,
                )
            except Exception:
                pipe = cls.from_pretrained(
                    self.base_model_id,
                    torch_dtype=dtype,
                    safety_checker=None,
                )

            try:
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                    pipe.scheduler.config,
                    use_karras_sigmas=True,
                    algorithm_type="dpmsolver++",
                )
            except Exception:
                pass

            pipe = pipe.to(device)
            pipe.enable_attention_slicing()
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            if hasattr(pipe, "enable_vae_tiling"):
                pipe.enable_vae_tiling()

            backend = self._compile_unet_safe(pipe)
            if has_reference:
                self._i2i_pipeline = pipe
            else:
                self._t2i_pipeline = pipe
            self._loaded = True
            self._mode = "sd15-cinematic-motion"
            self._compiled_backend = backend
            self._last_compiled_backend = backend
            self._last_cache_hit = False
            return pipe
        finally:
            self._loading = False

    def _render_cinematic_sequence(
        self,
        keyframes: list[Image.Image],
        prompt: str,
        num_frames: int,
        width: int,
        height: int,
        motion_intensity: float = 0.6,
    ) -> list[Image.Image]:
        """
        Render crisp, zero-ghosting cinematic camera motion across keyframes.
        Uses clean sub-pixel Lanczos crops with short cut dissolves only at shot boundaries
        so frames never suffer from continuous double-exposure blur.
        """
        pad_scale = 1.12 + 0.14 * max(0.0, min(1.0, motion_intensity))
        big_w = int(round(width * pad_scale))
        big_h = int(round(height * pad_scale))
        big_keys = [k.convert("RGB").resize((big_w, big_h), Image.Resampling.LANCZOS) for k in keyframes]

        m = max(0.0, min(1.0, motion_intensity))
        p = prompt.lower()
        if "static" in p:
            x0, x1, y0, y1, s0, s1 = 0.04, 0.04, 0.04, 0.04, 1.02, 1.02 + 0.03 * m
        elif "pan left" in p:
            x0, x1, y0, y1, s0, s1 = 0.02 + 0.10 * m, 0.02, 0.05, 0.05, 1.04 + 0.04 * m, 1.04 + 0.04 * m
        elif "pan right" in p or "tracking" in p:
            x0, x1, y0, y1, s0, s1 = 0.02, 0.02 + 0.10 * m, 0.05, 0.05, 1.04 + 0.04 * m, 1.04 + 0.04 * m
        elif "pull back" in p or "zoom out" in p:
            x0, x1, y0, y1, s0, s1 = 0.05, 0.05, 0.05, 0.05, 1.04 + 0.12 * m, 1.02
        else:
            x0, x1, y0, y1, s0, s1 = 0.05, 0.05, 0.05, 0.05, 1.02, 1.04 + 0.12 * m

        frames: list[Image.Image] = []
        n_keys = len(big_keys)
        total = max(1, num_frames)
        seg_len = total / n_keys

        for i in range(total):
            t = i / max(1, total - 1)
            ease = t * t * (3.0 - 2.0 * t)
            cx = (x0 + (x1 - x0) * ease) * big_w
            cy = (y0 + (y1 - y0) * ease) * big_h
            scale = s0 + (s1 - s0) * ease
            crop_w = big_w / scale
            crop_h = big_h / scale
            left = max(0.0, min(big_w - crop_w, cx))
            top = max(0.0, min(big_h - crop_h, cy))

            key_idx = min(n_keys - 1, int(i / seg_len))
            frame = big_keys[key_idx].crop((left, top, left + crop_w, top + crop_h)).resize(
                (width, height), Image.Resampling.LANCZOS
            )

            if n_keys > 1 and key_idx < n_keys - 1:
                dist_to_cut = (key_idx + 1) * seg_len - i
                if dist_to_cut <= 4:
                    alpha = (4.0 - dist_to_cut) / 4.0
                    next_f = big_keys[key_idx + 1].crop((left, top, left + crop_w, top + crop_h)).resize(
                        (width, height), Image.Resampling.LANCZOS
                    )
                    frame = Image.blend(frame, next_f, max(0.0, min(1.0, alpha)))

            frames.append(frame)

        return frames

    def _run_pipe_with_compile_fallback(self, pipe: Any, call_fn: Any) -> Any:
        """Execute a diffusion pipeline call, unwrapping torch.compile on lazy runtime failure."""
        try:
            return call_fn()
        except Exception as exc:
            msg = str(exc).lower()
            oom_cls = None
            try:
                import torch
                oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
            except ImportError:
                pass
            if "aborted" in msg or "out of memory" in msg or (oom_cls is not None and isinstance(exc, oom_cls)):
                raise
            if getattr(pipe, "_compiled_backend", "eager") != "eager":
                logger.warning("Compiled UNet runtime failed (%s); falling back to eager.", exc)
                self._unwrap_compiled_unet(pipe)
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                return call_fn()
            raise

    def generate_clip(
        self,
        prompt: str,
        negative_prompt: str = "blurry, low quality, artifacts, deformed, cartoon, anime, 3d render, watermark",
        num_frames: int = 16,
        width: int = 640,
        height: int = 384,
        num_inference_steps: int = 26,
        guidance_scale: float = 7.5,
        seed: int = -1,
        reference_image: Image.Image | None = None,
        abort_event: threading.Event | None = None,
        fps: float = 8.0,
        fantasize: float = 0.35,
        motion_intensity: float = 0.6,
        style_preset: str = "cinematic",
        preview_request_id: str | None = None,
    ) -> tuple[list[Image.Image], int, str]:
        """
        Generate a cinematic video clip as a list of PIL frames (default 16 frames / 2s @ 8fps).
        Uses AnimateDiff if cached locally; otherwise generates evolving multi-keyframe
        SD 1.5 shots with VRAM-gated batching + smooth camera motion.
        """
        import torch

        if preview_request_id:
            self.init_preview(preview_request_id)

        used_seed = seed if seed >= 0 else random.randint(0, 2**31 - 1)
        style_tags = {
            "cinematic": "35mm cinema lens, shallow depth of field, volumetric lighting, film grain, 8k uhd",
            "documentary": "YouTube documentary style, natural daylight, crisp DSLR focus, realistic textures",
            "fantasy": "ethereal volumetric glow, surreal imaginative atmosphere, epic cinematic lighting, intricate details",
            "cyberpunk": "neon reflections, rainy night atmosphere, moody teal and magenta lighting, anamorphic bokeh",
            "noir": "dramatic chiaroscuro lighting, high contrast shadows, moody 35mm film aesthetic",
            "anime": "vibrant cinematic anime key visual, makoto shinkai lighting, detailed backgrounds",
        }
        chosen_style = style_tags.get(style_preset.lower(), style_tags["cinematic"])
        fantasy_tag = (
            ", surreal imaginative dreamlike elements, heightened drama"
            if fantasize >= 0.7
            else ", subtle cinematic atmosphere"
            if fantasize >= 0.35
            else ", grounded photorealistic realism"
        )
        cinematic_prompt = f"{prompt.strip()}, {chosen_style}{fantasy_tag}"
        rich_negative = (
            f"{negative_prompt}, deformed iris, deformed pupils, semi-realistic, "
            "sketch, mutated hands, ugly, flat lighting, oversaturated"
        )

        with vram_manager.gpu_lock, self._lock:
            self._last_batched_keyframes = False
            device = "cuda" if torch.cuda.is_available() else "cpu"
            generator = torch.Generator(device=device).manual_seed(used_seed)

            ad_pipe = None if reference_image is not None else self._load_animatediff_if_cached()
            if ad_pipe is not None:
                is_lightning = getattr(self, "_is_lightning", False)
                ad_steps = 4 if is_lightning else num_inference_steps
                ad_cfg = 1.2 if is_lightning else guidance_scale
                # Keep AnimateDiff within 6GB VRAM budget (zero system RAM spill) then upscale cleanly
                ad_w = min(width, 512)
                ad_h = min(height, 320)
                ad_w = (ad_w // 8) * 8
                ad_h = (ad_h // 8) * 8
                duration_sec = max(1.0, num_frames / max(1.0, fps))
                num_chunks = max(1, int(round(duration_sec / 2.0)))
                all_frames: list[Image.Image] = []
                published_preview = False

                for c_idx in range(num_chunks):
                    if abort_event and abort_event.is_set():
                        raise RuntimeError("Video generation aborted by user")
                    c_gen = torch.Generator(device=device).manual_seed(used_seed + c_idx)

                    def _ad_step_callback(pipe_obj, step, timestep, callback_kwargs):
                        nonlocal published_preview
                        if abort_event and abort_event.is_set():
                            raise RuntimeError("Video generation aborted by user")
                        if (
                            preview_request_id
                            and not published_preview
                            and c_idx == 0
                            and step == 0
                            and isinstance(callback_kwargs, dict)
                            and "latents" in callback_kwargs
                            and hasattr(pipe_obj, "vae")
                        ):
                            try:
                                lat = callback_kwargs["latents"]
                                lat0 = lat[:1, :, 0:1, :, :].squeeze(2)
                                scale = getattr(pipe_obj.vae.config, "scaling_factor", 0.18215)
                                dec = pipe_obj.vae.decode(lat0 / scale, return_dict=False)[0]
                                img_np = (
                                    ((dec[0].float().clamp(-1, 1) + 1.0) * 0.5 * 255.0)
                                    .permute(1, 2, 0)
                                    .detach()
                                    .cpu()
                                    .numpy()
                                    .astype(np.uint8)
                                )
                                preview_img = Image.fromarray(img_np, mode="RGB").resize(
                                    (width, height), Image.Resampling.LANCZOS
                                )
                                self.publish_first_frame(
                                    preview_request_id,
                                    preview_img,
                                    progress=0.15,
                                )
                                published_preview = True
                            except Exception:
                                pass
                        return callback_kwargs

                    def _run_ad_chunk():
                        with torch.inference_mode(), torch.backends.cudnn.flags(enabled=False):
                            return ad_pipe(
                                prompt=cinematic_prompt,
                                negative_prompt=rich_negative,
                                num_frames=16,
                                width=ad_w,
                                height=ad_h,
                                num_inference_steps=ad_steps,
                                guidance_scale=ad_cfg,
                                generator=c_gen,
                                callback_on_step_end=_ad_step_callback,
                            )

                    output = self._run_pipe_with_compile_fallback(ad_pipe, _run_ad_chunk)
                    chunk_frames = [
                        f.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                        for f in output.frames[0]
                    ]
                    if preview_request_id and c_idx == 0 and chunk_frames:
                        self.publish_first_frame(
                            preview_request_id,
                            chunk_frames[0],
                            progress=min(0.95, (c_idx + 1) / (num_chunks + 1)),
                        )
                        published_preview = True

                    all_frames.extend(chunk_frames)
                    del output
                    if device == "cuda":
                        gc.collect()
                        torch.cuda.empty_cache()

                if len(all_frames) > num_frames and num_chunks == 1:
                    all_frames = all_frames[:num_frames]

                return (
                    all_frames,
                    used_seed,
                    f"{self.base_model_id}+{'animatediff-lightning' if is_lightning else 'animatediff'}",
                )

            # Multi-keyframe evolving cinematic shots (SD 1.5 fallback with VRAM-gated batching)
            def _step_callback(pipe_obj, step, timestep, callback_kwargs):
                if abort_event and abort_event.is_set():
                    raise RuntimeError("Video generation aborted by user")
                return callback_kwargs

            duration_sec = max(1.0, num_frames / max(1.0, fps))
            num_keyframes = min(8, max(2, int(round(duration_sec / 2.2))))
            keyframes: list[Image.Image] = []
            primary_cache_hit = False

            if reference_image is not None:
                primary_cache_hit = self._i2i_pipeline is not None
                i2i_pipe = self._load_keyframe_pipeline(has_reference=True)
                prev_img = reference_image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                out0 = self._run_pipe_with_compile_fallback(
                    i2i_pipe,
                    lambda: _invoke_with_inference(
                        torch,
                        i2i_pipe,
                        prompt=cinematic_prompt,
                        negative_prompt=rich_negative,
                        image=prev_img,
                        strength=0.62,
                        num_inference_steps=num_inference_steps,
                        guidance_scale=guidance_scale,
                        generator=torch.Generator(device=device).manual_seed(used_seed),
                        callback_on_step_end=_step_callback,
                    ),
                )
                prev_img = out0.images[0]
                keyframes.append(prev_img)
            else:
                primary_cache_hit = self._t2i_pipeline is not None
                t2i_pipe = self._load_keyframe_pipeline(has_reference=False)
                out0 = self._run_pipe_with_compile_fallback(
                    t2i_pipe,
                    lambda: _invoke_with_inference(
                        torch,
                        t2i_pipe,
                        prompt=cinematic_prompt,
                        negative_prompt=rich_negative,
                        width=width,
                        height=height,
                        num_inference_steps=num_inference_steps,
                        guidance_scale=guidance_scale,
                        generator=generator,
                        callback_on_step_end=_step_callback,
                    ),
                )
                prev_img = out0.images[0]
                keyframes.append(prev_img)
                if num_keyframes > 1:
                    i2i_pipe = self._load_keyframe_pipeline(has_reference=True)

            # Publish keyframe 0 immediately for progressive preview
            if preview_request_id and keyframes:
                self.publish_first_frame(
                    preview_request_id,
                    keyframes[0],
                    progress=1.0 / max(2, num_keyframes + 1),
                )

            if num_keyframes > 1:
                evo_strength = min(0.72, max(0.24, 0.25 + 0.30 * fantasize + 0.20 * motion_intensity))
                evo_steps = max(18, num_inference_steps - 4)
                k = 1
                while k < num_keyframes:
                    if abort_event and abort_event.is_set():
                        raise RuntimeError("Video generation aborted by user")

                    vram_free_mb = 0
                    if device == "cuda":
                        try:
                            free_b, _ = torch.cuda.mem_get_info(0)
                            vram_free_mb = int(free_b // (1024 * 1024))
                        except Exception:
                            vram_free_mb = 0

                    bs = self.compute_keyframe_batch_size(vram_free_mb, num_keyframes - k)
                    if bs > 1:
                        batch_imgs: list[Image.Image] = []
                        batch_gens: list[Any] = []
                        for b_idx in range(bs):
                            zoom = 1.04 + 0.015 * b_idx
                            w_pad = int(width * zoom)
                            h_pad = int(height * zoom)
                            drifted = prev_img.resize((w_pad, h_pad), Image.Resampling.LANCZOS).crop(
                                (
                                    int((w_pad - width) * 0.5),
                                    int((h_pad - height) * 0.5),
                                    int((w_pad + width) * 0.5),
                                    int((h_pad + height) * 0.5),
                                )
                            )
                            batch_imgs.append(drifted)
                            batch_gens.append(torch.Generator(device=device).manual_seed(used_seed + k + b_idx))
                        try:
                            out_batch = self._run_pipe_with_compile_fallback(
                                i2i_pipe,
                                lambda: _invoke_with_inference(
                                    torch,
                                    i2i_pipe,
                                    prompt=[cinematic_prompt] * bs,
                                    negative_prompt=[rich_negative] * bs,
                                    image=batch_imgs,
                                    strength=evo_strength,
                                    num_inference_steps=evo_steps,
                                    guidance_scale=guidance_scale,
                                    generator=batch_gens,
                                    callback_on_step_end=_step_callback,
                                ),
                            )
                            keyframes.extend(out_batch.images)
                            prev_img = out_batch.images[-1]
                            self._last_batched_keyframes = True
                            k += bs
                            continue
                        except RuntimeError as oom_exc:
                            oom_msg = str(oom_exc).lower()
                            oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
                            if "aborted" in oom_msg:
                                raise
                            if "out of memory" in oom_msg or (oom_cls is not None and isinstance(oom_exc, oom_cls)):
                                logger.warning("Batched keyframe OOM (bs=%d); falling back to sequential.", bs)
                                if device == "cuda":
                                    gc.collect()
                                    torch.cuda.empty_cache()
                            else:
                                raise

                    # Sequential single-keyframe fallback
                    w_pad = int(width * 1.04)
                    h_pad = int(height * 1.04)
                    drifted = prev_img.resize((w_pad, h_pad), Image.Resampling.LANCZOS).crop(
                        (
                            int((w_pad - width) * 0.5),
                            int((h_pad - height) * 0.5),
                            int((w_pad + width) * 0.5),
                            int((h_pad + height) * 0.5),
                        )
                    )
                    k_gen = torch.Generator(device=device).manual_seed(used_seed + k)
                    out_k = self._run_pipe_with_compile_fallback(
                        i2i_pipe,
                        lambda: _invoke_with_inference(
                            torch,
                            i2i_pipe,
                            prompt=cinematic_prompt,
                            negative_prompt=rich_negative,
                            image=drifted,
                            strength=0.42 if reference_image is not None else evo_strength,
                            num_inference_steps=num_inference_steps if reference_image is not None else evo_steps,
                            guidance_scale=guidance_scale,
                            generator=k_gen,
                            callback_on_step_end=_step_callback,
                        ),
                    )
                    prev_img = out_k.images[0]
                    keyframes.append(prev_img)
                    k += 1

            self._last_cache_hit = primary_cache_hit
            if device == "cuda":
                torch.cuda.empty_cache()

        frames = self._render_cinematic_sequence(
            keyframes=keyframes,
            prompt=prompt,
            num_frames=num_frames,
            width=width,
            height=height,
            motion_intensity=motion_intensity,
        )
        return frames, used_seed, f"{self.base_model_id}-cinematic"

    def frames_to_mp4(
        self,
        frames: list[Image.Image],
        fps: float = 8.0,
        output_path: str | None = None,
    ) -> str:
        """Encode frames to MP4 using moviepy. Returns the output file path."""
        try:
            from moviepy import ImageClip, concatenate_videoclips
        except ImportError:
            import moviepy.editor as mpe
            ImageClip = mpe.ImageClip
            concatenate_videoclips = mpe.concatenate_videoclips

        if output_path is None:
            output_path = tempfile.mktemp(suffix=".mp4")

        clips = []
        for frame in frames:
            arr = np.array(frame.convert("RGB"))
            clip = ImageClip(arr)
            clip = clip.with_duration(1.0 / fps) if hasattr(clip, "with_duration") else clip.set_duration(1.0 / fps)
            clips.append(clip)

        video = concatenate_videoclips(clips, method="compose")
        video.write_videofile(
            output_path,
            fps=fps,
            codec="libx264",
            audio=False,
            ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p"],
            logger=None,
        )
        video.close()
        for c in clips:
            c.close()

        return output_path

    # ── Audio Synthesis, SFX Loading, Mixing & Normalization ─────────

    @staticmethod
    def _resample_audio(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        if orig_sr == target_sr or samples.size == 0:
            return samples.astype(np.float32)
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(orig_sr) // g
        return resample_poly(samples.astype(np.float32), up, down).astype(np.float32)

    @staticmethod
    def _apply_fades(samples: np.ndarray, sr: int, fade_in_sec: float = 0.015, fade_out_sec: float = 0.015) -> np.ndarray:
        if samples.size < 4:
            return samples
        out = samples.copy()
        n_in = min(out.size // 2, int(round(sr * fade_in_sec)))
        n_out = min(out.size // 2, int(round(sr * fade_out_sec)))
        if n_in > 1:
            out[:n_in] *= np.linspace(0.0, 1.0, n_in, dtype=np.float32)
        if n_out > 1:
            out[-n_out:] *= np.linspace(1.0, 0.0, n_out, dtype=np.float32)
        return out

    def _decode_audio_bytes_to_array(self, raw_bytes: bytes, target_sr: int = MIX_SAMPLE_RATE) -> np.ndarray:
        import soundfile as sf

        try:
            data, sr = sf.read(io.BytesIO(raw_bytes))
            arr = np.asarray(data, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            return self._resample_audio(arr, int(sr), target_sr)
        except Exception:
            import librosa

            tmp_src = tempfile.mktemp(suffix=".audio")
            try:
                Path(tmp_src).write_bytes(raw_bytes)
                arr, sr = librosa.load(tmp_src, sr=target_sr, mono=True)
                arr_f = np.asarray(arr, dtype=np.float32)
                return np.nan_to_num(arr_f, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            finally:
                if os.path.exists(tmp_src):
                    os.unlink(tmp_src)

    def _decode_audio_b64_to_array(self, audio_b64: str, target_sr: int = MIX_SAMPLE_RATE) -> np.ndarray:
        payload = audio_b64.split(",", 1)[1] if "," in audio_b64 else audio_b64
        raw = base64.b64decode(payload)
        return self._decode_audio_bytes_to_array(raw, target_sr=target_sr)

    def _synthesize_character_line(self, profile_id: str, text: str) -> tuple[np.ndarray, int]:
        """
        Synthesize one character dialogue line sequentially via voice_pipeline.
        Uses monkeypatch-aware mock fallback when MOCK_INPAINT=1 and voice_pipeline is unpatched.
        """
        from pipeline_manager import pipeline_manager
        from voice_pipeline import VOICE_PROFILES_DIR, voice_pipeline

        is_patched = (
            "generate_speech" in getattr(voice_pipeline, "__dict__", {})
            or getattr(voice_pipeline.generate_speech, "__func__", None)
            is not getattr(type(voice_pipeline), "generate_speech", None)
        )

        if not pipeline_manager.mock_mode or is_patched:
            pid_str = str(profile_id or "").strip()
            has_traversal = (
                not pid_str
                or "/" in pid_str
                or "\\" in pid_str
                or ".." in pid_str
                or "\x00" in pid_str
                or Path(pid_str).name != pid_str
            )
            candidate: Path | None = None
            if not has_traversal:
                try:
                    base_dir = VOICE_PROFILES_DIR.resolve()
                    cand = (VOICE_PROFILES_DIR / f"{pid_str}.wav").resolve()
                    if cand.is_relative_to(base_dir):
                        candidate = cand
                except Exception:
                    candidate = None

            if candidate is not None and candidate.exists():
                wav_bytes, sr = voice_pipeline.generate_speech(
                    text=text,
                    speaker_wav_path=str(candidate),
                    profile_id=pid_str,
                )
            else:
                alias_map = {
                    "generic-female": "female-en-5",
                    "generic-male": "male-en-2",
                }
                if has_traversal:
                    logger.warning(
                        "Rejected unsafe profile_id=%r for voice profile lookup; falling back to default neural voice.",
                        profile_id,
                    )
                    spk = "en-US-AvaMultilingualNeural"
                else:
                    spk = alias_map.get(pid_str, pid_str)
                wav_bytes, sr = voice_pipeline.generate_speech(
                    text=text,
                    speaker_wav_path=None,
                    speaker_id=spk,
                )
            arr = self._decode_audio_bytes_to_array(wav_bytes, target_sr=MIX_SAMPLE_RATE)
            return arr, MIX_SAMPLE_RATE

        # Deterministic offline mock tone keyed by profile_id so distinct characters stay distinct
        crc = zlib.crc32((profile_id or "speaker").encode("utf-8"))
        freq = 220.0 + float(crc % 420)
        dur_sec = max(0.35, min(1.5, 0.25 + 0.03 * len(text.strip())))
        n_samples = int(round(MIX_SAMPLE_RATE * dur_sec))
        t = np.linspace(0.0, dur_sec, n_samples, endpoint=False, dtype=np.float32)
        wave_arr = (0.35 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        return self._apply_fades(wave_arr, MIX_SAMPLE_RATE, 0.015, 0.015), MIX_SAMPLE_RATE

    def _load_sfx_audio(self, sfx_id: str, target_sr: int = MIX_SAMPLE_RATE) -> np.ndarray | None:
        """Load cached SFX WAV from ai-worker/sfx_cache/{sfx_id}.wav with graceful fallback."""
        import soundfile as sf

        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", Path(sfx_id).name)
        if not safe_id:
            return None

        wav_path = SFX_CACHE_DIR / f"{safe_id}.wav"
        if not wav_path.exists():
            # Optional M5 generator integration if present
            try:
                import sfx_generator  # type: ignore

                gen_fn = getattr(sfx_generator, "ensure_sfx_cached", None) or getattr(
                    sfx_generator, "generate_sfx", None
                )
                if callable(gen_fn):
                    gen_fn(safe_id)
            except Exception:
                pass

        if not wav_path.exists():
            logger.warning("SFX cache file missing for sfx_id=%s (%s); skipping layer.", safe_id, wav_path)
            return None

        try:
            data, sr = sf.read(str(wav_path))
            arr = np.asarray(data, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            return self._resample_audio(arr, int(sr), target_sr)
        except Exception as exc:
            logger.warning("Failed to load SFX %s: %s", wav_path, exc)
            return None

    @staticmethod
    def _tile_or_slice(arr: np.ndarray, target_len: int) -> np.ndarray:
        if target_len <= 0 or arr.size == 0:
            return np.zeros(max(0, target_len), dtype=np.float32)
        if arr.size >= target_len:
            return arr[:target_len].astype(np.float32)
        reps = int(np.ceil(target_len / arr.size))
        return np.tile(arr, reps)[:target_len].astype(np.float32)

    def concatenate_scene_videos(
        self,
        scene_paths: list[str],
        output_path: str | None = None,
        audio_path: str | None = None,
        scene_specs: list[dict[str, Any]] | None = None,
        music_b64: str | None = None,
        music_volume: float = 0.35,
        transition_sec: float = 0.5,
    ) -> str:
        """
        Concatenate multiple scene MP4s with transitions (cut/crossfade/fade),
        per-character dialogue synthesis, procedural SFX layers, music, and
        peak-normalized AAC muxing (peak <= 0 dBFS).
        """
        import imageio_ffmpeg
        import soundfile as sf

        try:
            from moviepy import CompositeVideoClip, VideoFileClip, vfx
            is_moviepy_v2 = True
        except ImportError:
            import moviepy.editor as mpe
            CompositeVideoClip = mpe.CompositeVideoClip
            VideoFileClip = mpe.VideoFileClip
            vfx = mpe.vfx
            is_moviepy_v2 = False

        if not scene_paths:
            raise ValueError("scene_paths must not be empty")

        if output_path is None:
            output_path = tempfile.mktemp(suffix=".mp4")

        # 1. Synthesize missing character_lines sequentially before video assembly / VRAM eviction
        prepared_scene_dialogues: list[np.ndarray | None] = []
        gap_samples = np.zeros(int(round(0.18 * MIX_SAMPLE_RATE)), dtype=np.float32)

        for idx in range(len(scene_paths)):
            spec = scene_specs[idx] if scene_specs and idx < len(scene_specs) else {}
            line_arrays: list[np.ndarray] = []

            for line in spec.get("character_lines") or []:
                line_b64 = line.get("audio_b64")
                text = (line.get("text") or "").strip()
                profile_id = line.get("profile_id") or "en-US-AvaMultilingualNeural"
                if line_b64:
                    arr = self._decode_audio_b64_to_array(line_b64, target_sr=MIX_SAMPLE_RATE)
                    if arr.size > 0:
                        line_arrays.append(arr)
                elif text:
                    arr, _ = self._synthesize_character_line(profile_id=profile_id, text=text)
                    if arr.size > 0:
                        line_arrays.append(arr)

            scene_audio_b64 = spec.get("audio_b64")
            if scene_audio_b64:
                arr = self._decode_audio_b64_to_array(scene_audio_b64, target_sr=MIX_SAMPLE_RATE)
                if arr.size > 0:
                    line_arrays.append(arr)

            if line_arrays:
                joined: list[np.ndarray] = []
                for li, arr in enumerate(line_arrays):
                    if li > 0:
                        joined.append(gap_samples)
                    joined.append(arr)
                prepared_scene_dialogues.append(np.concatenate(joined).astype(np.float32))
            else:
                prepared_scene_dialogues.append(None)

        # 2. Load video clips, apply transitions via CompositeVideoClip, render video-only MP4
        raw_clips: list[Any] = []
        resized_clips: list[Any] = []
        placed_clips: list[Any] = []
        scene_starts: list[float] = []
        scene_durations: list[float] = []
        tmp_vid = tempfile.mktemp(suffix=".mp4")
        mixed_wav = tempfile.mktemp(suffix=".wav")
        comp = None

        try:
            for p in scene_paths:
                c = VideoFileClip(p)
                raw_clips.append(c)

            w0, h0 = raw_clips[0].size
            fps_out = float(getattr(raw_clips[0], "fps", None) or 8.0)

            normalized_clips: list[Any] = []
            for c in raw_clips:
                if tuple(c.size) != (w0, h0):
                    c_res = c.resized((w0, h0)) if hasattr(c, "resized") else c.resize((w0, h0))
                    resized_clips.append(c_res)
                    normalized_clips.append(c_res)
                else:
                    normalized_clips.append(c)

            cursor = 0.0
            for idx, clip in enumerate(normalized_clips):
                dur_i = max(0.1, float(getattr(clip, "duration", 0.0) or 0.1))
                scene_durations.append(dur_i)

                if idx == 0:
                    c_placed = clip.with_start(0.0) if hasattr(clip, "with_start") else clip.set_start(0.0)
                    placed_clips.append(c_placed)
                    scene_starts.append(0.0)
                    cursor = dur_i
                    continue

                trans = "cut"
                if scene_specs and idx < len(scene_specs):
                    trans = (scene_specs[idx].get("transition") or "cut").lower()
                    if idx == 1 and trans == "cut":
                        prev_trans = (scene_specs[0].get("transition") or "cut").lower()
                        if prev_trans != "cut":
                            trans = prev_trans

                dur_prev = scene_durations[idx - 1]
                t = min(float(transition_sec), dur_prev * 0.4, dur_i * 0.4)

                if trans == "crossfade" and t > 0.02:
                    start_i = max(0.0, cursor - t)
                    if is_moviepy_v2 and hasattr(vfx, "CrossFadeIn"):
                        clip_fx = clip.with_effects([vfx.CrossFadeIn(t)])
                    elif hasattr(clip, "crossfadein"):
                        clip_fx = clip.crossfadein(t)
                    else:
                        clip_fx = clip
                    c_placed = clip_fx.with_start(start_i) if hasattr(clip_fx, "with_start") else clip_fx.set_start(start_i)
                    placed_clips.append(c_placed)
                    scene_starts.append(start_i)
                    cursor = max(cursor, start_i + dur_i)
                elif trans == "fade" and t > 0.02:
                    prev_clip = placed_clips[idx - 1]
                    if is_moviepy_v2 and hasattr(vfx, "FadeOut") and hasattr(vfx, "FadeIn"):
                        placed_clips[idx - 1] = prev_clip.with_effects([vfx.FadeOut(t)])
                        clip_fx = clip.with_effects([vfx.FadeIn(t)])
                    else:
                        clip_fx = clip
                    start_i = cursor
                    c_placed = clip_fx.with_start(start_i) if hasattr(clip_fx, "with_start") else clip_fx.set_start(start_i)
                    placed_clips.append(c_placed)
                    scene_starts.append(start_i)
                    cursor = start_i + dur_i
                else:
                    start_i = cursor
                    c_placed = clip.with_start(start_i) if hasattr(clip, "with_start") else clip.set_start(start_i)
                    placed_clips.append(c_placed)
                    scene_starts.append(start_i)
                    cursor = start_i + dur_i

            total_dur = max(0.1, cursor)
            comp = CompositeVideoClip(placed_clips, size=(w0, h0))
            comp = comp.with_duration(total_dur) if hasattr(comp, "with_duration") else comp.set_duration(total_dur)
            comp.write_videofile(
                tmp_vid,
                fps=fps_out,
                codec="libx264",
                audio=False,
                ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p"],
                logger=None,
            )
        finally:
            if comp is not None:
                try:
                    comp.close()
                except Exception:
                    pass
            for c in placed_clips:
                try:
                    c.close()
                except Exception:
                    pass
            for c in resized_clips:
                try:
                    c.close()
                except Exception:
                    pass
            for c in raw_clips:
                try:
                    c.close()
                except Exception:
                    pass

        # 3. Mix dialogue + SFX + music in numpy/scipy and peak-normalize to <= 0 dBFS
        try:
            total_samples = max(1, int(round(total_dur * MIX_SAMPLE_RATE)))
            dialogue_bus = np.zeros(total_samples, dtype=np.float32)
            sfx_bus = np.zeros(total_samples, dtype=np.float32)
            music_bus = np.zeros(total_samples, dtype=np.float32)
            has_any_audio = False

            if audio_path and os.path.exists(audio_path):
                data, sr = sf.read(audio_path)
                arr = np.asarray(data, dtype=np.float32)
                if arr.ndim > 1:
                    arr = arr.mean(axis=1)
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                arr = self._resample_audio(arr, int(sr), MIX_SAMPLE_RATE)
                if arr.size > 0:
                    copy_len = min(total_samples, arr.size)
                    seg = self._apply_fades(arr[:copy_len], MIX_SAMPLE_RATE, 0.005, 0.015)
                    dialogue_bus[:copy_len] += seg
                    has_any_audio = True

            dialogue_cursor = 0
            for idx, dlg in enumerate(prepared_scene_dialogues):
                if dlg is None or dlg.size == 0:
                    continue
                start_sample = max(int(round(scene_starts[idx] * MIX_SAMPLE_RATE)), dialogue_cursor)
                if start_sample >= total_samples:
                    break
                avail = total_samples - start_sample
                copy_len = min(avail, dlg.size)
                seg = self._apply_fades(dlg[:copy_len], MIX_SAMPLE_RATE, 0.005, 0.015)
                dialogue_bus[start_sample : start_sample + copy_len] += seg
                dialogue_cursor = start_sample + copy_len
                has_any_audio = True

            if scene_specs:
                for idx, spec in enumerate(scene_specs):
                    if idx >= len(scene_starts):
                        break
                    s_start = max(0, min(total_samples - 1, int(round(scene_starts[idx] * MIX_SAMPLE_RATE))))
                    s_len = max(1, int(round(scene_durations[idx] * MIX_SAMPLE_RATE)))
                    copy_len = min(s_len, total_samples - s_start)
                    if copy_len <= 0:
                        continue
                    for layer in spec.get("sfx_layers") or []:
                        sfx_id = str(layer.get("sfx_id") or "").strip()
                        vol = float(layer.get("volume", 0.5))
                        if not sfx_id or vol <= 0.0:
                            continue
                        sfx_arr = self._load_sfx_audio(sfx_id, target_sr=MIX_SAMPLE_RATE)
                        if sfx_arr is None or sfx_arr.size == 0:
                            continue
                        shaped = self._tile_or_slice(sfx_arr, copy_len)
                        shaped = self._apply_fades(shaped, MIX_SAMPLE_RATE, 0.025, 0.025)
                        sfx_bus[s_start : s_start + copy_len] += shaped * vol
                        has_any_audio = True

            if music_b64 and float(music_volume) > 0.0:
                m_arr = self._decode_audio_b64_to_array(music_b64, target_sr=MIX_SAMPLE_RATE)
                if m_arr.size > 0:
                    shaped_m = self._tile_or_slice(m_arr, total_samples)
                    shaped_m = self._apply_fades(shaped_m, MIX_SAMPLE_RATE, 0.02, 0.05)
                    music_bus += shaped_m * float(music_volume)
                    has_any_audio = True

            if has_any_audio:
                mixed = np.nan_to_num(
                    dialogue_bus + sfx_bus + music_bus,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                ).astype(np.float32)
                peak = float(np.max(np.abs(mixed)))
                if peak > MASTER_PEAK_TARGET and peak > 1e-6:
                    mixed = (mixed / peak) * MASTER_PEAK_TARGET
                mixed = np.clip(mixed, -MASTER_PEAK_TARGET, MASTER_PEAK_TARGET).astype(np.float32)

                sf.write(mixed_wav, mixed, MIX_SAMPLE_RATE, format="WAV", subtype="PCM_16")
                ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
                subprocess.run(
                    [
                        ffmpeg_exe,
                        "-y",
                        "-i",
                        tmp_vid,
                        "-i",
                        mixed_wav,
                        "-c:v",
                        "copy",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                        "-shortest",
                        output_path,
                    ],
                    check=True,
                    capture_output=True,
                )
            else:
                shutil.move(tmp_vid, output_path)
        finally:
            for p in (tmp_vid, mixed_wav):
                if os.path.exists(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass

        return output_path

    def unload(self) -> None:
        """Free video pipelines from VRAM."""
        with self._lock:
            for attr in ("_pipeline", "_t2i_pipeline", "_i2i_pipeline"):
                p = getattr(self, attr, None)
                if p is not None:
                    del p
                    setattr(self, attr, None)
            self._loaded = False
            self._mode = "unloaded"
            self._compiled_backend = "unloaded"
            self._last_compiled_backend = "unloaded"
            self._last_cache_hit = False
            self._last_batched_keyframes = False
            self._mock_cache_warm = False
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def get_status(self) -> dict:
        return {
            "loaded": self._loaded,
            "loading": self._loading,
            "mode": self._mode,
            "base_model": self.base_model_id,
            "motion_adapter": self.motion_adapter_id,
            "compiled_backend": self._compiled_backend,
            "cache_hits": self._cache_hits,
        }


def _invoke_with_inference(torch_mod: Any, pipe: Any, **kwargs: Any) -> Any:
    with torch_mod.inference_mode():
        return pipe(**kwargs)


# Module-level singleton
video_pipeline = VideoPipelineManager()
vram_manager.register_manager("video_pipeline", video_pipeline.unload)
