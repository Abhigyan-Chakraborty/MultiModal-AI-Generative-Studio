"""GAN-based image tools: LaMa eraser, Real-ESRGAN upscaler, GFPGAN face detailer."""

from __future__ import annotations

import gc
import os
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vram_manager import vram_manager
import compositor

AI_WORKER_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = AI_WORKER_DIR / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
ESRGAN_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
GFPGAN_URL = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"


def _is_mock_mode() -> bool:
    return os.getenv("MOCK_INPAINT", "0") == "1"


def _ensure_torchvision_compat() -> None:
    """Shim torchvision.transforms.functional_tensor removed in torchvision>=0.17 for basicsr."""
    if "torchvision.transforms.functional_tensor" not in sys.modules:
        try:
            import torchvision.transforms.functional as _tv_func
            sys.modules["torchvision.transforms.functional_tensor"] = _tv_func
        except ImportError:
            pass


class GANToolManager:
    """Manages lightweight GAN models that co-load alongside Diffusers pipelines."""

    def __init__(self) -> None:
        self._lama_model: Any = None
        self._esrgan_model: Any = None
        self._gfpgan_model: Any = None
        self._lock = threading.Lock()

    # ── LaMa Magic Eraser ──────────────────────────────────────────────

    def run_lama_erase(
        self,
        image: Image.Image,
        mask: Image.Image,
    ) -> Image.Image:
        """
        Feed-forward GAN inpainting: erases the masked region into clean
        background texture without any text prompt.  ~100 ms on GPU.
        """
        image_rgb = image.convert("RGB")
        mask_l = mask.convert("L")
        if mask_l.size != image_rgb.size:
            mask_l = mask_l.resize(image_rgb.size, Image.Resampling.BILINEAR)

        with vram_manager.gpu_lock:
            with self._lock:
                vram_manager.free_other_pipelines(keep="gan_tools")
                if _is_mock_mode():
                    import cv2

                    img_bgr = np.asarray(image_rgb, dtype=np.uint8)[:, :, ::-1]
                    mask_bin = (np.asarray(mask_l, dtype=np.uint8) > 127).astype(np.uint8) * 255
                    erased_bgr = cv2.inpaint(
                        img_bgr, mask_bin, inpaintRadius=4, flags=cv2.INPAINT_TELEA
                    )
                    return Image.fromarray(erased_bgr[:, :, ::-1], mode="RGB")

                if self._lama_model is None:
                    from simple_lama_inpainting import SimpleLama

                    self._lama_model = SimpleLama()
                lama = self._lama_model

            # simple_lama_inpainting pads to mod 8 without cropping back
            result = lama(image_rgb, mask_l)
            if result.size != image_rgb.size:
                result = result.crop((0, 0, image_rgb.width, image_rgb.height))
        return result.convert("RGB")

    # ── Real-ESRGAN 4× Upscaler ───────────────────────────────────────

    def _load_esrgan(self) -> Any:
        if self._esrgan_model is not None:
            return self._esrgan_model

        vram_manager.free_other_pipelines(keep="gan_tools")
        _ensure_torchvision_compat()
        import torch
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)

        esrgan_path = WEIGHTS_DIR / "RealESRGAN_x4plus.pth"
        self._esrgan_model = RealESRGANer(
            scale=4,
            model_path=str(esrgan_path) if esrgan_path.exists() else ESRGAN_URL,
            model=model,
            tile=512,
            tile_pad=10,
            pre_pad=0,
            half=device == "cuda",
            device=device,
        )
        return self._esrgan_model

    def run_esrgan_upscale(
        self,
        image: Image.Image,
        outscale: float = 4.0,
    ) -> Image.Image:
        """
        4× GAN super-resolution.  Tiles internally so any input size works.
        ~200 ms on GPU for a 512×512 patch.
        """
        img_np = np.array(image.convert("RGB"))[:, :, ::-1]  # RGB→BGR for cv2
        with vram_manager.gpu_lock:
            with self._lock:
                upsampler = self._load_esrgan()
            output, _ = upsampler.enhance(img_np, outscale=outscale)
        return Image.fromarray(output[:, :, ::-1])  # BGR→RGB

    # ── GFPGAN Face Detailer ──────────────────────────────────────────

    def _load_gfpgan(self) -> Any:
        if self._gfpgan_model is not None:
            return self._gfpgan_model

        vram_manager.free_other_pipelines(keep="gan_tools")
        _ensure_torchvision_compat()
        from gfpgan import GFPGANer
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        gfpgan_path = WEIGHTS_DIR / "GFPGANv1.4.pth"
        prev_cwd = os.getcwd()
        try:
            # GFPGANer passes relative 'gfpgan/weights' to FaceRestoreHelper
            os.chdir(str(AI_WORKER_DIR))
            self._gfpgan_model = GFPGANer(
                model_path=str(gfpgan_path) if gfpgan_path.exists() else GFPGAN_URL,
                upscale=1,
                arch="clean",
                channel_multiplier=2,
                device=device,
            )
        finally:
            os.chdir(prev_cwd)
        return self._gfpgan_model

    def _get_haar_cascade(self) -> Any:
        import cv2

        cascade_path = os.path.join(
            cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
        )
        return cv2.CascadeClassifier(cascade_path)

    def detect_faces_in_mask(
        self,
        image_rgb: Image.Image,
        mask_l: Image.Image,
    ) -> list[tuple[int, int, int, int]]:
        """
        Detect faces that overlap `mask_l > 0` (>=30% box area inside mask).
        Background faces outside the mask are strictly ignored.
        """
        import cv2

        img_rgb = image_rgb.convert("RGB")
        mask_norm = mask_l.convert("L")
        if mask_norm.size != img_rgb.size:
            mask_norm = mask_norm.resize(img_rgb.size, Image.Resampling.BILINEAR)

        bbox = mask_norm.getbbox()
        if bbox is None:
            return []

        w, h = img_rgb.size
        pad = 24
        cx0 = max(0, bbox[0] - pad)
        cy0 = max(0, bbox[1] - pad)
        cx1 = min(w, bbox[2] + pad)
        cy1 = min(h, bbox[3] + pad)

        crop_rgb = img_rgb.crop((cx0, cy0, cx1, cy1))
        crop_bgr = np.asarray(crop_rgb, dtype=np.uint8)[:, :, ::-1]
        mask_arr = np.asarray(mask_norm, dtype=np.uint8) > 0

        raw_boxes: list[tuple[int, int, int, int]] = []
        if _is_mock_mode():
            gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
            cascade = self._get_haar_cascade()
            if not cascade.empty():
                dets = cascade.detectMultiScale(
                    gray, scaleFactor=1.05, minNeighbors=3, minSize=(24, 24)
                )
                for fx, fy, fw, fh in dets:
                    raw_boxes.append(
                        (cx0 + int(fx), cy0 + int(fy), cx0 + int(fx + fw), cy0 + int(fy + fh))
                    )
        else:
            gfpgan = self._load_gfpgan()
            face_helper = getattr(gfpgan, "face_helper", None)
            if face_helper is not None:
                face_helper.clean_all()
                face_helper.read_image(crop_bgr)
                face_helper.get_face_landmarks_5(
                    only_center_face=False, eye_dist_threshold=5
                )
                det_faces = getattr(face_helper, "det_faces", None)
                if det_faces is not None:
                    for det in det_faces:
                        x1, y1, x2, y2 = (
                            int(round(float(det[0]))),
                            int(round(float(det[1]))),
                            int(round(float(det[2]))),
                            int(round(float(det[3]))),
                        )
                        raw_boxes.append((cx0 + x1, cy0 + y1, cx0 + x2, cy0 + y2))

        filtered: list[tuple[int, int, int, int]] = []
        for x1, y1, x2, y2 in raw_boxes:
            bx1 = max(0, min(w, x1))
            by1 = max(0, min(h, y1))
            bx2 = max(0, min(w, x2))
            by2 = max(0, min(h, y2))
            if bx2 <= bx1 or by2 <= by1:
                continue
            box_area = float((bx2 - bx1) * (by2 - by1))
            overlap_area = float(np.sum(mask_arr[by1:by2, bx1:bx2]))
            if overlap_area / max(1.0, box_area) >= 0.30:
                filtered.append((bx1, by1, bx2, by2))
        return filtered

    def build_face_blend_mask(
        self,
        size: tuple[int, int],
        face_boxes: list[tuple[int, int, int, int]],
        allowed_mask_l: Image.Image,
    ) -> Image.Image:
        """
        Build a soft inward-feathered elliptical mask covering detected face ovals,
        strictly clipped to `allowed_mask_l > 0` so hair/clothing/background stay untouched.
        """
        w, h = size
        if not face_boxes:
            return Image.new("L", (w, h), 0)

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        canvas = np.zeros((h, w), dtype=np.float32)
        for x1, y1, x2, y2 in face_boxes:
            bw = max(1.0, float(x2 - x1))
            bh = max(1.0, float(y2 - y1))
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            rx = max(2.0, bw * 0.44)
            ry = max(2.0, bh * 0.44)
            r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
            t = np.clip((1.0 - r) / 0.25, 0.0, 1.0)
            weight = t * t * (3.0 - 2.0 * t)
            canvas = np.maximum(canvas, weight)

        allowed_norm = allowed_mask_l.convert("L")
        if allowed_norm.size != (w, h):
            allowed_norm = allowed_norm.resize((w, h), Image.Resampling.BILINEAR)
        allowed_arr = np.asarray(allowed_norm, dtype=np.uint8) > 0
        canvas = np.where(allowed_arr, canvas, 0.0)
        return Image.fromarray(np.clip(canvas * 255.0, 0.0, 255.0).astype(np.uint8), mode="L")

    def run_gfpgan_face(
        self,
        image: Image.Image,
    ) -> Image.Image:
        """
        Face-specific GAN restoration.  Auto-detects faces and restores
        skin pores, eyes, teeth detail.  ~150 ms on GPU.
        """
        import cv2

        image_rgb = image.convert("RGB")
        with vram_manager.gpu_lock:
            with self._lock:
                vram_manager.free_other_pipelines(keep="gan_tools")
                if _is_mock_mode():
                    full_mask = Image.new("L", image_rgb.size, 255)
                    boxes = self.detect_faces_in_mask(image_rgb, full_mask)
                    if not boxes:
                        return image_rgb
                    face_mask_l = self.build_face_blend_mask(image_rgb.size, boxes, full_mask)
                    img_bgr = np.asarray(image_rgb, dtype=np.uint8)[:, :, ::-1]
                    smooth = cv2.bilateralFilter(img_bgr, d=5, sigmaColor=28, sigmaSpace=28)
                    blur = cv2.GaussianBlur(smooth, (0, 0), sigmaX=1.2)
                    detail = cv2.addWeighted(smooth, 1.35, blur, -0.35, 0)
                    fa = (np.asarray(face_mask_l, dtype=np.float32) / 255.0)[..., None]
                    orig_arr = np.asarray(image_rgb, dtype=np.float32)
                    rest_arr = detail[:, :, ::-1].astype(np.float32)
                    out = np.where(fa > 0.0, orig_arr * (1.0 - fa) + rest_arr * fa, orig_arr)
                    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

                gfpgan = self._load_gfpgan()

            img_np = np.array(image_rgb)[:, :, ::-1]  # RGB→BGR
            _, _, output = gfpgan.enhance(
                img_np, has_aligned=False, only_center_face=False, paste_back=True
            )
            if output is None:
                return image_rgb
        return Image.fromarray(output[:, :, ::-1])  # BGR→RGB

    def refine_stamp_blend(
        self,
        target_img: Image.Image,
        blended_img: Image.Image,
        mask_l: Image.Image,
        feather_px: int = 12,
        run_gfpgan: bool = True,
        run_lama_edge: bool = True,
        edge_band_px: int = 8,
        color_match_strength: float = 0.35,
    ) -> tuple[Image.Image, dict[str, Any]]:
        """
        Commercial-grade stamp-blend post-refinement pipeline:
          1. Frequency-separated LAB lighting & color-temperature harmonization
          2. Strictly face-masked GFPGAN face restoration (zero change if no face in mask)
          3. Strictly edge-band LaMa seam cleanup (never overwrites interior or exterior)
          4. Inward perimeter feathering + bit-for-bit exterior preservation
        """
        import cv2

        tgt_rgb = target_img.convert("RGB")
        bld_rgb = blended_img.convert("RGB")
        if bld_rgb.size != tgt_rgb.size:
            bld_rgb = bld_rgb.resize(tgt_rgb.size, Image.Resampling.LANCZOS)

        mask_norm = mask_l.convert("L")
        if mask_norm.size != tgt_rgb.size:
            mask_norm = mask_norm.resize(tgt_rgb.size, Image.Resampling.BILINEAR)

        bbox = mask_norm.getbbox()
        if bbox is None:
            return tgt_rgb, {
                "faces_detected": 0,
                "gfpgan_applied": False,
                "lama_applied": False,
            }

        w, h = tgt_rgb.size
        faces_detected = 0
        gfpgan_applied = False
        lama_applied = False

        with vram_manager.gpu_lock:
            with self._lock:
                vram_manager.free_other_pipelines(keep="gan_tools")

                # Step 1: Frequency-separated LAB lighting & color harmonization
                if color_match_strength > 0.0:
                    work_img = compositor.harmonize_blended_lighting_and_color(
                        tgt_rgb, bld_rgb, mask_norm, strength=color_match_strength
                    )
                else:
                    work_img = compositor.enforce_mask_preservation(tgt_rgb, bld_rgb, mask_norm)

                pad = 32
                crop_box = (
                    max(0, bbox[0] - pad),
                    max(0, bbox[1] - pad),
                    min(w, bbox[2] + pad),
                    min(h, bbox[3] + pad),
                )

                # Step 2: Strictly face-masked GFPGAN
                if run_gfpgan:
                    work_crop = work_img.crop(crop_box)
                    mask_crop = mask_norm.crop(crop_box)
                    face_boxes = self.detect_faces_in_mask(work_crop, mask_crop)
                    faces_detected = len(face_boxes)
                    if faces_detected > 0:
                        face_mask_l = self.build_face_blend_mask(
                            work_crop.size, face_boxes, mask_crop
                        )
                        if face_mask_l.getbbox() is not None:
                            crop_bgr = np.asarray(work_crop, dtype=np.uint8)[:, :, ::-1]
                            restored_rgb: np.ndarray | None = None
                            if _is_mock_mode():
                                smooth_bgr = cv2.bilateralFilter(
                                    crop_bgr, d=5, sigmaColor=28, sigmaSpace=28
                                )
                                blur_bgr = cv2.GaussianBlur(smooth_bgr, (0, 0), sigmaX=1.2)
                                detail_bgr = cv2.addWeighted(
                                    smooth_bgr, 1.35, blur_bgr, -0.35, 0
                                )
                                restored_rgb = detail_bgr[:, :, ::-1].astype(np.float32)
                            else:
                                gfpgan = self._load_gfpgan()
                                _, _, out_bgr = gfpgan.enhance(
                                    crop_bgr,
                                    has_aligned=False,
                                    only_center_face=False,
                                    paste_back=True,
                                    weight=0.5,
                                )
                                if out_bgr is not None:
                                    restored_rgb = out_bgr[:, :, ::-1].astype(np.float32)

                            if restored_rgb is not None:
                                fa = (np.asarray(face_mask_l, dtype=np.float32) / 255.0)[..., None]
                                orig_crop_arr = np.asarray(work_crop, dtype=np.float32)
                                comp_arr = np.where(
                                    fa > 0.0,
                                    orig_crop_arr * (1.0 - fa) + restored_rgb * fa,
                                    orig_crop_arr,
                                )
                                comp_crop = Image.fromarray(
                                    np.clip(comp_arr, 0, 255).astype(np.uint8), mode="RGB"
                                )
                                work_img = work_img.copy()
                                work_img.paste(comp_crop, (crop_box[0], crop_box[1]))
                                gfpgan_applied = True

                # Detect actual pasted-subject boundary if stamp covers a strict subset of mask_norm
                from scipy.ndimage import binary_fill_holes

                tgt_np_chk = np.asarray(tgt_rgb, dtype=np.int16)
                bld_np_chk = np.asarray(bld_rgb, dtype=np.int16)
                mask_bool_chk = np.asarray(mask_norm, dtype=np.uint8) > 0
                diff_bool_chk = (np.max(np.abs(bld_np_chk - tgt_np_chk), axis=2) > 4) & mask_bool_chk
                diff_bool_chk = binary_fill_holes(diff_bool_chk) & mask_bool_chk
                m_area = int(np.sum(mask_bool_chk))
                d_area = int(np.sum(diff_bool_chk))
                if m_area > 0 and 0.15 * m_area <= d_area < 0.95 * m_area:
                    seam_mask_norm = Image.fromarray((diff_bool_chk.astype(np.uint8) * 255), mode="L")
                else:
                    seam_mask_norm = mask_norm

                # Step 3: Strictly edge-band LaMa seam cleanup
                if run_lama_edge:
                    work_crop = work_img.crop(crop_box)
                    mask_crop = seam_mask_norm.crop(crop_box)
                    edge_band_mask_l, edge_band_alpha_l = compositor.build_edge_band_mask(
                        mask_crop, edge_band_px=edge_band_px
                    )
                    if edge_band_mask_l.getbbox() is not None:
                        if _is_mock_mode():
                            crop_bgr = np.asarray(work_crop, dtype=np.uint8)[:, :, ::-1]
                            band_np = (
                                np.asarray(edge_band_mask_l, dtype=np.uint8) > 0
                            ).astype(np.uint8) * 255
                            inpainted_bgr = cv2.inpaint(
                                crop_bgr,
                                band_np,
                                inpaintRadius=max(3, int(edge_band_px) // 2),
                                flags=cv2.INPAINT_TELEA,
                            )
                            inpainted_arr = inpainted_bgr[:, :, ::-1].astype(np.float32)
                        else:
                            if self._lama_model is None:
                                from simple_lama_inpainting import SimpleLama

                                self._lama_model = SimpleLama()
                            lama_res = self._lama_model(work_crop, edge_band_mask_l)
                            if lama_res.size != work_crop.size:
                                lama_res = lama_res.crop(
                                    (0, 0, work_crop.width, work_crop.height)
                                )
                            inpainted_arr = np.asarray(
                                lama_res.convert("RGB"), dtype=np.float32
                            )

                        ba = (
                            (np.asarray(edge_band_alpha_l, dtype=np.float32) / 255.0) * 0.75
                        )[..., None]
                        orig_crop_arr = np.asarray(work_crop, dtype=np.float32)
                        blended_arr = np.where(
                            ba > 0.0,
                            orig_crop_arr * (1.0 - ba) + inpainted_arr * ba,
                            orig_crop_arr,
                        )
                        # Soften high-frequency seam gradients strictly inside the edge band
                        band_active = np.asarray(edge_band_mask_l, dtype=np.uint8) > 0
                        smoothed_arr = cv2.GaussianBlur(blended_arr, (0, 0), sigmaX=2.0)
                        smooth_w = np.where(
                            band_active[..., None],
                            np.maximum(ba * 1.0, 0.55),
                            0.0,
                        )
                        smooth_w = np.clip(smooth_w, 0.0, 0.75)
                        blended_arr = np.where(
                            band_active[..., None],
                            blended_arr * (1.0 - smooth_w) + smoothed_arr * smooth_w,
                            blended_arr,
                        )
                        comp_crop = Image.fromarray(
                            np.clip(blended_arr, 0, 255).astype(np.uint8), mode="RGB"
                        )
                        work_img = work_img.copy()
                        work_img.paste(comp_crop, (crop_box[0], crop_box[1]))
                        lama_applied = True

                # Step 4: Final inward perimeter feathering + bit-for-bit exterior preservation
                if feather_px > 0:
                    pad_f = 16
                    f_box = (
                        max(0, bbox[0] - pad_f),
                        max(0, bbox[1] - pad_f),
                        min(w, bbox[2] + pad_f),
                        min(h, bbox[3] + pad_f),
                    )
                    alpha_crop = compositor.feather_alpha(
                        mask_norm.crop(f_box), feather_px=feather_px
                    )
                    a = (np.asarray(alpha_crop, dtype=np.float32) / 255.0)[..., None]
                    work_crop_arr = np.asarray(work_img.crop(f_box), dtype=np.float32)
                    tgt_crop_arr = np.asarray(tgt_rgb.crop(f_box), dtype=np.float32)
                    feathered_arr = np.where(
                        a >= 0.999,
                        work_crop_arr,
                        np.where(
                            a <= 0.0,
                            tgt_crop_arr,
                            work_crop_arr * a + tgt_crop_arr * (1.0 - a),
                        ),
                    )
                    feathered_crop = Image.fromarray(
                        np.clip(feathered_arr, 0, 255).astype(np.uint8), mode="RGB"
                    )
                    work_img = work_img.copy()
                    work_img.paste(feathered_crop, (f_box[0], f_box[1]))

                final_img = compositor.enforce_mask_preservation(tgt_rgb, work_img, mask_norm)

        return final_img, {
            "faces_detected": faces_detected,
            "gfpgan_applied": gfpgan_applied,
            "lama_applied": lama_applied,
        }

    # ── Cleanup ───────────────────────────────────────────────────────

    def unload_all(self) -> None:
        """Free all GAN models from VRAM/RAM."""
        with self._lock:
            for attr in ("_lama_model", "_esrgan_model", "_gfpgan_model"):
                model = getattr(self, attr, None)
                if model is not None:
                    del model
                    setattr(self, attr, None)
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def get_status(self) -> dict:
        return {
            "lama_loaded": self._lama_model is not None,
            "esrgan_loaded": self._esrgan_model is not None,
            "gfpgan_loaded": self._gfpgan_model is not None,
        }


# Module-level singleton
gan_tools = GANToolManager()
vram_manager.register_manager("gan_tools", gan_tools.unload_all)
