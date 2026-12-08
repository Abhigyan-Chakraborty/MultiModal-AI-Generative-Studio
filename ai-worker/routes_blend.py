"""FastAPI router for image inpainting, stamp synthesis blending, and GAN tools."""

from __future__ import annotations

import time
import uuid
from typing import Optional

from fastapi import APIRouter, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

from abort_manager import abort_manager
from compositor import (
    composite_patch,
    compute_context_crop_box,
    compute_inference_size,
    prepare_mask,
    prepare_stamp_composite,
)
from gan_tools import gan_tools
from image_utils import decode_image, encode_png_data_url
from pipeline_manager import pipeline_manager

router = APIRouter(tags=["blend"])


class InpaintRequest(BaseModel):
    image_b64: str = Field(..., description="Base64 PNG/JPEG data URL or raw base64 string")
    mask_b64: Optional[str] = Field(
        default=None, description="Optional grayscale/RGBA mask (omit or set whole_image=True for full-image edit)"
    )
    whole_image: bool = Field(default=False)
    prompt: str = Field(..., min_length=1)
    negative_prompt: str = Field(
        default="blurry, low quality, artifacts, deformed, cartoon, illustration, seam, mismatched lighting"
    )
    strength: float = Field(default=0.85, ge=0.1, le=1.0)
    guidance_scale: float = Field(default=7.5, ge=1.0, le=20.0)
    steps: int = Field(default=28, ge=8, le=60)
    seed: int = Field(default=-1)
    feather_px: int = Field(default=12, ge=0, le=64)
    expand_px: int = Field(default=0, ge=-20, le=40)
    padding_ratio: float = Field(default=0.35, ge=0.1, le=1.0)
    model_id: Optional[str] = None
    request_id: Optional[str] = None


class StampPlacement(BaseModel):
    x: float
    y: float
    width: float = Field(..., gt=0)
    height: float = Field(..., gt=0)
    rotation_deg: float = Field(default=0.0, ge=-180.0, le=180.0)


class SynthesizeBlendRequest(BaseModel):
    target_image_b64: str
    source_stamp_b64: str
    target_mask_b64: Optional[str] = None
    placement: StampPlacement
    prompt: str = Field(..., min_length=1)
    negative_prompt: str = Field(
        default="cutout sticker, hard edges, mismatched lighting, floating object, artificial seam, blurry, artifacts"
    )
    strength: float = Field(default=0.0, ge=0.0, le=0.85)
    guidance_scale: float = Field(default=6.5, ge=1.0, le=20.0)
    steps: int = Field(default=24, ge=8, le=60)
    seed: int = Field(default=-1)
    feather_px: int = Field(default=16, ge=0, le=64)
    padding_ratio: float = Field(default=0.35, ge=0.1, le=1.0)
    clip_to_target_mask: bool = True
    color_match_strength: float = Field(default=0.55, ge=0.0, le=1.0)
    shadow_expand_px: int = Field(default=6, ge=0, le=40)
    model_id: Optional[str] = None
    request_id: Optional[str] = None


def _run_regional_pipeline(
    diffusion_input_img: Image.Image,
    preservation_base_img: Image.Image,
    mask_l: Image.Image,
    prompt: str,
    negative_prompt: str,
    strength: float,
    guidance_scale: float,
    steps: int,
    seed: int,
    feather_px: int,
    padding_ratio: float,
    model_id: Optional[str],
    t0: float,
    request_id: Optional[str] = None,
) -> dict:
    try:
        crop_box = compute_context_crop_box(mask_l, padding_ratio=padding_ratio)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    crop_w = crop_box[2] - crop_box[0]
    crop_h = crop_box[3] - crop_box[1]
    inf_w, inf_h = compute_inference_size(crop_w, crop_h)

    image_crop = diffusion_input_img.crop(crop_box)
    mask_crop = mask_l.crop(crop_box)

    req_id = request_id or str(uuid.uuid4())
    abort_manager.create_token(req_id)
    cb = abort_manager.make_diffusion_callback(req_id)
    try:
        generated_crop, used_seed, used_model = pipeline_manager.run_inpaint(
            image_crop=image_crop,
            mask_crop=mask_crop,
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=inf_w,
            height=inf_h,
            strength=strength,
            guidance_scale=guidance_scale,
            steps=steps,
            seed=seed,
            model_id=model_id,
            step_callback=cb,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        if "aborted" in str(exc).lower():
            raise HTTPException(status_code=499, detail="Inference aborted by user") from exc
        raise HTTPException(status_code=500, detail=f"Inpainting inference failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inpainting inference failed: {exc}") from exc
    finally:
        abort_manager.remove_token(req_id)

    composite_img = composite_patch(
        original=preservation_base_img,
        generated_crop=generated_crop,
        mask=mask_l,
        crop_box=crop_box,
        feather_px=feather_px,
    )

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "result_b64": encode_png_data_url(composite_img),
        "seed": used_seed,
        "model_id": used_model,
        "crop_box": list(crop_box),
        "inference_size": [inf_w, inf_h],
        "elapsed_ms": elapsed_ms,
    }


@router.post("/inpaint")
def inpaint(req: InpaintRequest) -> dict:
    t0 = time.perf_counter()
    try:
        orig_img = decode_image(req.image_b64).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc

    # Whole-image prompt-driven edit without requiring a mask or stamp
    if req.whole_image or not req.mask_b64:
        orig_w, orig_h = orig_img.size
        inf_w, inf_h = compute_inference_size(orig_w, orig_h, target_max=640, base_min=512)
        req_id = req.request_id or str(uuid.uuid4())
        abort_manager.create_token(req_id)
        cb = abort_manager.make_diffusion_callback(req_id)
        try:
            edited_small, used_seed, used_model = pipeline_manager.run_img2img_polish(
                blended_crop=orig_img,
                prompt=req.prompt,
                negative_prompt=req.negative_prompt,
                width=inf_w,
                height=inf_h,
                strength=min(0.96, max(0.15, req.strength)),
                guidance_scale=req.guidance_scale,
                steps=req.steps,
                seed=req.seed,
                step_callback=cb,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            if "aborted" in str(exc).lower():
                raise HTTPException(status_code=499, detail="Inference aborted by user") from exc
            raise HTTPException(status_code=500, detail=f"Whole-image generation failed: {exc}") from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Whole-image generation failed: {exc}") from exc
        finally:
            abort_manager.remove_token(req_id)

        edited_full = edited_small.convert("RGB").resize((orig_w, orig_h), Image.Resampling.LANCZOS)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "result_b64": encode_png_data_url(edited_full),
            "seed": used_seed,
            "model_id": used_model,
            "crop_box": [0, 0, orig_w, orig_h],
            "inference_size": [inf_w, inf_h],
            "elapsed_ms": elapsed_ms,
        }

    try:
        raw_mask = decode_image(req.mask_b64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid mask payload: {exc}") from exc

    if raw_mask.size != orig_img.size:
        raw_mask = raw_mask.resize(orig_img.size, Image.Resampling.BILINEAR)

    mask_l = prepare_mask(raw_mask, expand_px=req.expand_px)
    if mask_l.getbbox() is None:
        raise HTTPException(status_code=400, detail="Selection mask is empty; paint a region or use whole-image mode.")

    return _run_regional_pipeline(
        diffusion_input_img=orig_img,
        preservation_base_img=orig_img,
        mask_l=mask_l,
        prompt=req.prompt,
        negative_prompt=req.negative_prompt,
        strength=req.strength,
        guidance_scale=req.guidance_scale,
        steps=req.steps,
        seed=req.seed,
        feather_px=req.feather_px,
        padding_ratio=req.padding_ratio,
        model_id=req.model_id,
        t0=t0,
        request_id=req.request_id,
    )


@router.post("/synthesize-blend")
def synthesize_blend(req: SynthesizeBlendRequest) -> dict:
    t0 = time.perf_counter()
    try:
        target_img = decode_image(req.target_image_b64).convert("RGB")
        stamp_rgba = decode_image(req.source_stamp_b64).convert("RGBA")
        target_mask = decode_image(req.target_mask_b64) if req.target_mask_b64 else None
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image or stamp payload: {exc}") from exc

    try:
        pre_composited, synthesis_mask = prepare_stamp_composite(
            target_img=target_img,
            stamp_rgba=stamp_rgba,
            x=req.placement.x,
            y=req.placement.y,
            width=req.placement.width,
            height=req.placement.height,
            rotation_deg=req.placement.rotation_deg,
            target_mask=target_mask,
            clip_to_target_mask=req.clip_to_target_mask,
            color_match_strength=req.color_match_strength,
            feather_px=req.feather_px,
            shadow_expand_px=req.shadow_expand_px,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    crop_box = compute_context_crop_box(synthesis_mask, padding_ratio=req.padding_ratio)
    crop_w = crop_box[2] - crop_box[0]
    crop_h = crop_box[3] - crop_box[1]
    inf_w, inf_h = compute_inference_size(crop_w, crop_h)

    # Pure Exact Seamless Blend (LAB + Multi-Band Laplacian Pyramid) when strength <= 0.05
    if req.strength <= 0.05:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "result_b64": encode_png_data_url(pre_composited),
            "seed": req.seed if req.seed >= 0 else 0,
            "model_id": "lab-laplacian-exact-blend",
            "crop_box": list(crop_box),
            "inference_size": [inf_w, inf_h],
            "elapsed_ms": elapsed_ms,
        }

    # Optional 4-channel Img2Img realism polish (preserves pasted structure without erasing!)
    image_crop = pre_composited.crop(crop_box)
    req_id = req.request_id or str(uuid.uuid4())
    abort_manager.create_token(req_id)
    cb = abort_manager.make_diffusion_callback(req_id)
    try:
        polished_crop, used_seed, used_model = pipeline_manager.run_img2img_polish(
            blended_crop=image_crop,
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            width=inf_w,
            height=inf_h,
            strength=req.strength,
            guidance_scale=req.guidance_scale,
            steps=req.steps,
            seed=req.seed,
            step_callback=cb,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        if "aborted" in str(exc).lower():
            raise HTTPException(status_code=499, detail="Inference aborted by user") from exc
        raise HTTPException(status_code=500, detail=f"Blend Img2Img polish failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Blend Img2Img polish failed: {exc}") from exc
    finally:
        abort_manager.remove_token(req_id)

    composite_img = composite_patch(
        original=target_img,
        generated_crop=polished_crop,
        mask=synthesis_mask,
        crop_box=crop_box,
        feather_px=req.feather_px,
    )
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "result_b64": encode_png_data_url(composite_img),
        "seed": used_seed,
        "model_id": used_model,
        "crop_box": list(crop_box),
        "inference_size": [inf_w, inf_h],
        "elapsed_ms": elapsed_ms,
    }


# ── GAN Tools (LaMa Magic Eraser, Real-ESRGAN 4x, GFPGAN Face) ───────


class LamaEraseRequest(BaseModel):
    image_b64: str
    mask_b64: str
    expand_px: int = Field(default=4, ge=0, le=32)


@router.post("/lama-erase")
def lama_erase(req: LamaEraseRequest) -> dict:
    t0 = time.perf_counter()
    try:
        img = decode_image(req.image_b64).convert("RGB")
        raw_mask = decode_image(req.mask_b64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image or mask payload: {exc}") from exc

    if raw_mask.size != img.size:
        raw_mask = raw_mask.resize(img.size, Image.Resampling.BILINEAR)
    mask_l = prepare_mask(raw_mask, expand_px=req.expand_px)
    if mask_l.getbbox() is None:
        raise HTTPException(status_code=400, detail="Selection mask is empty.")

    try:
        erased = gan_tools.run_lama_erase(img, mask_l)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LaMa erase failed: {exc}") from exc

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "result_b64": encode_png_data_url(erased),
        "model_id": "lama-gan",
        "elapsed_ms": elapsed_ms,
    }


class EsrganUpscaleRequest(BaseModel):
    image_b64: str
    outscale: float = Field(default=2.0, ge=1.0, le=4.0)


@router.post("/esrgan-upscale")
def esrgan_upscale(req: EsrganUpscaleRequest) -> dict:
    t0 = time.perf_counter()
    try:
        img = decode_image(req.image_b64).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc

    try:
        upscaled = gan_tools.run_esrgan_upscale(img, outscale=req.outscale)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Real-ESRGAN upscale failed: {exc}") from exc

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "result_b64": encode_png_data_url(upscaled),
        "width": upscaled.width,
        "height": upscaled.height,
        "model_id": "realesrgan-x4plus",
        "elapsed_ms": elapsed_ms,
    }


class GfpganFaceRequest(BaseModel):
    image_b64: str


@router.post("/gfpgan-face")
def gfpgan_face(req: GfpganFaceRequest) -> dict:
    t0 = time.perf_counter()
    try:
        img = decode_image(req.image_b64).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc

    try:
        restored = gan_tools.run_gfpgan_face(img)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"GFPGAN face restoration failed: {exc}") from exc

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "result_b64": encode_png_data_url(restored),
        "model_id": "gfpgan-v1.4",
        "elapsed_ms": elapsed_ms,
    }


class GanRefineBlendRequest(BaseModel):
    target_image_b64: str
    blended_image_b64: str
    mask_b64: str
    feather_px: int = Field(default=12, ge=0, le=64)
    run_gfpgan: bool = Field(default=True)
    run_lama_edge: bool = Field(default=True)
    edge_band_px: int = Field(default=8, ge=2, le=32)
    color_match_strength: float = Field(default=0.35, ge=0.0, le=1.0)


@router.post("/gan-refine-blend")
def gan_refine_blend(req: GanRefineBlendRequest) -> dict:
    t0 = time.perf_counter()
    try:
        target_img = decode_image(req.target_image_b64).convert("RGB")
        blended_img = decode_image(req.blended_image_b64).convert("RGB")
        raw_mask = decode_image(req.mask_b64)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid image or mask payload: {exc}"
        ) from exc

    if blended_img.size != target_img.size:
        blended_img = blended_img.resize(target_img.size, Image.Resampling.LANCZOS)
    if raw_mask.size != target_img.size:
        raw_mask = raw_mask.resize(target_img.size, Image.Resampling.BILINEAR)

    mask_l = raw_mask.convert("L")

    try:
        refined_img, meta = gan_tools.refine_stamp_blend(
            target_img=target_img,
            blended_img=blended_img,
            mask_l=mask_l,
            feather_px=req.feather_px,
            run_gfpgan=req.run_gfpgan,
            run_lama_edge=req.run_lama_edge,
            edge_band_px=req.edge_band_px,
            color_match_strength=req.color_match_strength,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"GAN refine blend failed: {exc}"
        ) from exc

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "result_b64": encode_png_data_url(refined_img),
        "faces_detected": int(meta["faces_detected"]),
        "gfpgan_applied": bool(meta["gfpgan_applied"]),
        "lama_applied": bool(meta["lama_applied"]),
        "elapsed_ms": elapsed_ms,
    }
