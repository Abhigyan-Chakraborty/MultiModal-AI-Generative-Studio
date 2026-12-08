"""Diffusers GPU pipeline manager tuned for 6GB VRAM inpainting."""

from __future__ import annotations

import gc
import os
import random
import threading
from typing import Any

from PIL import Image, ImageDraw, ImageFilter
import numpy as np

from vram_manager import vram_manager


class InpaintPipelineManager:
    """Loads and executes Stable Diffusion inpainting with 6GB VRAM safeguards."""

    def __init__(self) -> None:
        self.model_id = os.getenv(
            "INPAINT_MODEL_ID", "Uminosachi/realisticVisionV51_v51VAE-inpainting"
        )
        self.fallback_model_id = os.getenv(
            "INPAINT_FALLBACK_MODEL_ID", "runwayml/stable-diffusion-inpainting"
        )
        self.img2img_model_id = os.getenv(
            "IMG2IMG_MODEL_ID", "SG161222/Realistic_Vision_V5.1_noVAE"
        )
        self.img2img_fallback_id = os.getenv(
            "IMG2IMG_FALLBACK_MODEL_ID", "runwayml/stable-diffusion-v1-5"
        )
        self.mock_mode = os.getenv("MOCK_INPAINT", "0") == "1"
        self._pipeline: Any = None
        self._img2img_pipeline: Any = None
        self._loaded_model_id: str | None = None
        self._loaded_img2img_id: str | None = None
        self._loading_model_id: str | None = None
        self._lock = threading.Lock()

    def get_status(self) -> dict[str, Any]:
        """Return device, VRAM, and pipeline readiness details."""
        if self.mock_mode:
            return {
                "status": "ready",
                "mode": "mock",
                "cuda_available": False,
                "device": "mock",
                "gpu_name": "Mock Inpaint Engine",
                "vram_total_mb": 0,
                "vram_free_mb": 0,
                "configured_model": self.model_id,
                "loaded_model": self._loaded_model_id or "mock",
            }

        try:
            import torch

            cuda_ok = torch.cuda.is_available()
            gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
            vram_total_mb = 0
            vram_free_mb = 0
            if cuda_ok:
                free_b, total_b = torch.cuda.mem_get_info(0)
                vram_free_mb = int(free_b / (1024 * 1024))
                vram_total_mb = int(total_b / (1024 * 1024))

            return {
                "status": "ready" if cuda_ok else "degraded",
                "mode": "cuda" if cuda_ok else "cpu",
                "cuda_available": cuda_ok,
                "device": "cuda" if cuda_ok else "cpu",
                "gpu_name": gpu_name,
                "vram_total_mb": vram_total_mb,
                "vram_free_mb": vram_free_mb,
                "configured_model": self.model_id,
                "loaded_model": self._loaded_model_id,
                "loading_model": self._loading_model_id,
            }
        except Exception as exc:
            return {
                "status": "error",
                "mode": "unavailable",
                "cuda_available": False,
                "error": str(exc),
                "configured_model": self.model_id,
                "loaded_model": self._loaded_model_id,
                "loading_model": self._loading_model_id,
            }

    def _load_pipeline(self, requested_model: str | None = None) -> Any:
        target_model = (requested_model or self.model_id).strip()
        if self._pipeline is not None and self._loaded_model_id == target_model:
            return self._pipeline

        import torch
        from diffusers import AutoPipelineForInpainting, DPMSolverMultistepScheduler

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        # Release previous pipeline(s) and other GPU subsystems before loading on 6GB VRAM
        vram_manager.free_other_pipelines(keep="pipeline_manager")
        if self._img2img_pipeline is not None:
            del self._img2img_pipeline
            self._img2img_pipeline = None
            self._loaded_img2img_id = None
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

        if self._pipeline is not None:
            del self._pipeline
            self._pipeline = None
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

        candidates = [target_model]
        is_explicit_custom = bool(requested_model and target_model not in (self.model_id, self.fallback_model_id))
        if not is_explicit_custom and self.fallback_model_id and self.fallback_model_id not in candidates:
            candidates.append(self.fallback_model_id)

        last_err: Exception | None = None
        pipe = None
        loaded_name = None
        self._loading_model_id = target_model

        try:
            for candidate in candidates:
                try:
                    load_kwargs: dict[str, Any] = {
                        "torch_dtype": dtype,
                        "safety_checker": None,
                    }
                    if dtype == torch.float16:
                        try:
                            pipe = AutoPipelineForInpainting.from_pretrained(
                                candidate, variant="fp16", **load_kwargs
                            )
                        except Exception:
                            pipe = AutoPipelineForInpainting.from_pretrained(candidate, **load_kwargs)
                    else:
                        pipe = AutoPipelineForInpainting.from_pretrained(candidate, **load_kwargs)
                    loaded_name = candidate
                    break
                except Exception as exc:
                    last_err = exc
        finally:
            self._loading_model_id = None

        if pipe is None:
            if is_explicit_custom:
                raise ValueError(f"Invalid or unavailable inpainting model_id '{target_model}': {last_err}")
            raise RuntimeError(f"Failed to load inpainting model ({candidates}): {last_err}")

        try:
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config,
                use_karras_sigmas=True,
                algorithm_type="dpmsolver++",
                final_sigmas_type="sigma_min",
            )
        except Exception:
            pass
        pipe = pipe.to(device)
        pipe.enable_attention_slicing()
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()

        self._pipeline = pipe
        self._loaded_model_id = loaded_name
        return self._pipeline

    def _run_mock_inpaint(
        self,
        image_crop: Image.Image,
        mask_crop: Image.Image,
        prompt: str,
        seed: int,
    ) -> Image.Image:
        """Deterministic visual mock for automated testing without GPU weights."""
        rng = np.random.default_rng(seed)
        arr = np.asarray(image_crop.convert("RGB"), dtype=np.float32)
        mask_arr = np.asarray(mask_crop.convert("L"), dtype=np.float32) / 255.0

        # Subtle stylized tint + grain only inside masked area so tests verify region isolation
        tint = np.array(
            [
                120 + (hash(prompt) % 80),
                110 + ((hash(prompt) >> 4) % 80),
                130 + ((hash(prompt) >> 8) % 80),
            ],
            dtype=np.float32,
        )
        noise = rng.normal(0.0, 10.0, size=arr.shape).astype(np.float32)
        edited = np.clip(arr * 0.45 + tint * 0.55 + noise, 0, 255)
        blended = arr * (1.0 - mask_arr[..., None]) + edited * mask_arr[..., None]
        out = Image.fromarray(blended.clip(0, 255).astype(np.uint8), mode="RGB")
        return out.filter(ImageFilter.SMOOTH_MORE)

    def run_inpaint(
        self,
        image_crop: Image.Image,
        mask_crop: Image.Image,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        strength: float = 0.85,
        guidance_scale: float = 7.5,
        steps: int = 28,
        seed: int = -1,
        model_id: str | None = None,
        step_callback: Any = None,
    ) -> tuple[Image.Image, int, str]:
        """Run inpainting on a context-padded crop and return (image, used_seed, model_id)."""
        used_seed = seed if seed >= 0 else random.randint(0, 2**31 - 1)

        resized_img = image_crop.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        resized_mask = mask_crop.convert("L").resize((width, height), Image.Resampling.NEAREST)

        if self.mock_mode:
            out = self._run_mock_inpaint(resized_img, resized_mask, prompt, used_seed)
            return out, used_seed, "mock-inpaint"

        import torch

        with vram_manager.gpu_lock, self._lock:
            pipe = self._load_pipeline(model_id)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            generator = torch.Generator(device=device).manual_seed(used_seed)

            # Keep subject FIRST so Realistic Vision never dilutes the requested object into background
            photoreal_prompt = prompt if "photorealistic" in prompt.lower() else (
                f"{prompt}, photorealistic, sharp focus, natural lighting, detailed texture, 8k uhd"
            )
            rich_neg = (
                f"{negative_prompt}, deformed iris, deformed pupils, semi-realistic, cgi, 3d, render, "
                "sketch, cartoon, drawing, anime, mutated hands, deformed, ugly, oversaturated, plastic texture"
            )
            # For high-strength object creation in InpaintPipeline, 1.0 ensures full denoising from noise
            effective_strength = 1.0 if strength >= 0.92 else strength

            call_kwargs: dict[str, Any] = {
                "prompt": photoreal_prompt,
                "negative_prompt": rich_neg,
                "image": resized_img,
                "mask_image": resized_mask,
                "width": width,
                "height": height,
                "strength": effective_strength,
                "guidance_scale": guidance_scale,
                "num_inference_steps": steps,
                "generator": generator,
            }
            if step_callback is not None:
                call_kwargs["callback_on_step_end"] = step_callback

            with torch.inference_mode():
                result = pipe(**call_kwargs)
            out_img = result.images[0]
            if device == "cuda":
                torch.cuda.empty_cache()

            return out_img, used_seed, (self._loaded_model_id or self.model_id)

    def _load_img2img_pipeline(self) -> Any:
        if self._img2img_pipeline is not None:
            return self._img2img_pipeline

        import torch
        from diffusers import AutoPipelineForImage2Image, DPMSolverMultistepScheduler

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        # Free inpaint pipeline and other GPU subsystems so 6GB VRAM stays safe
        vram_manager.free_other_pipelines(keep="pipeline_manager")
        if self._pipeline is not None:
            del self._pipeline
            self._pipeline = None
            self._loaded_model_id = None
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

        candidates = [self.img2img_model_id]
        if self.img2img_fallback_id and self.img2img_fallback_id not in candidates:
            candidates.append(self.img2img_fallback_id)

        last_err: Exception | None = None
        pipe = None
        loaded_name = None
        self._loading_model_id = self.img2img_model_id

        try:
            for candidate in candidates:
                try:
                    kwargs: dict[str, Any] = {"torch_dtype": dtype, "safety_checker": None}
                    if dtype == torch.float16:
                        try:
                            pipe = AutoPipelineForImage2Image.from_pretrained(
                                candidate, variant="fp16", **kwargs
                            )
                        except Exception:
                            pipe = AutoPipelineForImage2Image.from_pretrained(candidate, **kwargs)
                    else:
                        pipe = AutoPipelineForImage2Image.from_pretrained(candidate, **kwargs)
                    loaded_name = candidate
                    break
                except Exception as exc:
                    last_err = exc
        finally:
            self._loading_model_id = None

        if pipe is None:
            raise RuntimeError(f"Failed to load Img2Img pipeline ({candidates}): {last_err}")

        try:
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config,
                use_karras_sigmas=True,
                algorithm_type="dpmsolver++",
                final_sigmas_type="sigma_min",
            )
        except Exception:
            pass
        pipe = pipe.to(device)
        pipe.enable_attention_slicing()
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()

        self._img2img_pipeline = pipe
        self._loaded_img2img_id = loaded_name
        return self._img2img_pipeline

    def run_img2img_polish(
        self,
        blended_crop: Image.Image,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        strength: float = 0.24,
        guidance_scale: float = 6.5,
        steps: int = 24,
        seed: int = -1,
        step_callback: Any = None,
    ) -> tuple[Image.Image, int, str]:
        """
        Run 4-channel Img2Img diffusion on an already multi-band-blended crop.
        Unlike InpaintPipeline, Img2Img preserves the pasted source geometry/identity.
        """
        used_seed = seed if seed >= 0 else random.randint(0, 2**31 - 1)
        resized = blended_crop.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)

        if self.mock_mode:
            return resized, used_seed, "mock-img2img"

        import torch

        with vram_manager.gpu_lock, self._lock:
            pipe = self._load_img2img_pipeline()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            generator = torch.Generator(device=device).manual_seed(used_seed)

            photoreal_prompt = prompt if "raw photo" in prompt.lower() else (
                f"RAW photo, {prompt}, dslr, natural lighting, sharp focus, realistic skin and surface texture, 8k uhd"
            )
            rich_neg = (
                f"{negative_prompt}, deformed iris, deformed pupils, semi-realistic, cgi, 3d, render, "
                "sketch, cartoon, drawing, anime, mutated hands, ugly, oversaturated, plastic texture"
            )

            call_kwargs: dict[str, Any] = {
                "prompt": photoreal_prompt,
                "negative_prompt": rich_neg,
                "image": resized,
                "strength": strength,
                "guidance_scale": guidance_scale,
                "num_inference_steps": steps,
                "generator": generator,
            }
            if step_callback is not None:
                call_kwargs["callback_on_step_end"] = step_callback

            with torch.inference_mode():
                result = pipe(**call_kwargs)
            out_img = result.images[0]
            if device == "cuda":
                torch.cuda.empty_cache()
            return out_img, used_seed, (self._loaded_img2img_id or self.img2img_model_id)

    def unload(self) -> None:
        """Free inpaint and img2img Diffusers pipelines from VRAM."""
        with self._lock:
            if self._pipeline is not None:
                del self._pipeline
                self._pipeline = None
                self._loaded_model_id = None
            if self._img2img_pipeline is not None:
                del self._img2img_pipeline
                self._img2img_pipeline = None
                self._loaded_img2img_id = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass


# Module-level singleton
pipeline_manager = InpaintPipelineManager()
vram_manager.register_manager("pipeline_manager", pipeline_manager.unload)
