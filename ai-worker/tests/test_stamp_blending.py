"""Test Suite 1: Commercial-grade Masked Stamp Blending + GAN Refinement (F4, F5, F13 / R1)."""

from __future__ import annotations

import base64
import io
import os
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from skimage.metrics import structural_similarity as ssim

os.environ["MOCK_INPAINT"] = "1"
AI_WORKER_DIR = Path(__file__).resolve().parents[1]
if str(AI_WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(AI_WORKER_DIR))

from compositor import (  # noqa: E402
    _rgb_to_lab,
    feather_alpha,
    prepare_stamp_composite,
)
from gan_tools import gan_tools  # noqa: E402
from main import app  # noqa: E402
from vram_manager import vram_manager  # noqa: E402


def _to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _from_b64(data_url: str) -> Image.Image:
    raw = data_url.split(",", 1)[1] if "," in data_url else data_url
    return Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")


def _make_textured_bg(w: int, h: int, base_rgb: tuple[int, int, int], seed: int = 7) -> Image.Image:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad_x = (xx / max(1, w - 1) - 0.5) * 28.0
    grad_y = (yy / max(1, h - 1) - 0.5) * 20.0
    texture = np.sin(xx * 0.14) * 6.0 + np.cos(yy * 0.11) * 6.0 + rng.normal(0.0, 4.0, (h, w))
    arr = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        arr[..., c] = base_rgb[c] + grad_x + grad_y + texture
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _draw_synthetic_face(
    canvas: Image.Image,
    cx: int,
    cy: int,
    face_w: int = 128,
    face_h: int = 156,
    skin_rgb: tuple[int, int, int] = (215, 175, 145),
) -> tuple[int, int, int, int]:
    """Draw a multi-feature shaded portrait face reliably detected by OpenCV Haar cascade."""
    d = ImageDraw.Draw(canvas)
    x0, y0 = cx - face_w // 2, cy - face_h // 2
    x1, y1 = cx + face_w // 2, cy + face_h // 2
    d.ellipse([x0, y0, x1, y1], fill=skin_rgb)

    eye_y = cy - int(face_h * 0.14)
    eye_dx = int(face_w * 0.22)
    ew = max(10, int(face_w * 0.09))
    eh = max(7, int(face_h * 0.06))
    for ex in (cx - eye_dx, cx + eye_dx):
        d.ellipse([ex - ew, eye_y - eh, ex + ew, eye_y + eh], fill=(245, 245, 245))
        d.ellipse([ex - ew // 2, eye_y - eh // 2, ex + ew // 2, eye_y + eh // 2], fill=(32, 28, 28))
        d.rectangle(
            [ex - ew - 2, eye_y - eh - 9, ex + ew + 2, eye_y - eh - 3],
            fill=(50, 40, 35),
        )

    nw = max(7, int(face_w * 0.06))
    d.polygon(
        [(cx, eye_y + 8), (cx - nw, cy + int(face_h * 0.10)), (cx + nw, cy + int(face_h * 0.10))],
        fill=(max(0, skin_rgb[0] - 30), max(0, skin_rgb[1] - 35), max(0, skin_rgb[2] - 30)),
    )
    mw = int(face_w * 0.18)
    my0 = cy + int(face_h * 0.15)
    my1 = cy + int(face_h * 0.30)
    d.arc([cx - mw, my0, cx + mw, my1], start=10, end=170, fill=(140, 65, 65), width=4)
    return (x0, y0, x1, y1)


def _make_portrait_and_clothing_stamp(w: int = 180, h: int = 240) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Create an RGBA portrait stamp with face at top and patterned clothing at bottom."""
    rgb = Image.new("RGB", (w, h), (195, 165, 145))
    face_box = _draw_synthetic_face(rgb, cx=w // 2, cy=88, face_w=120, face_h=140)
    # Add fine skin/clothing texture in lower jacket region
    arr = np.asarray(rgb, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    jacket_y = 172
    weave = (np.sin(xx * 0.8) * np.cos(yy * 0.8)) * 18.0
    arr[jacket_y:, :, 0] = np.clip(55 + weave[jacket_y:, :], 0, 255)
    arr[jacket_y:, :, 1] = np.clip(95 + weave[jacket_y:, :], 0, 255)
    arr[jacket_y:, :, 2] = np.clip(165 + weave[jacket_y:, :], 0, 255)
    rgb = Image.fromarray(arr.astype(np.uint8), mode="RGB")

    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    d.ellipse([18, 12, w - 18, 178], fill=255)
    d.rectangle([24, 155, w - 24, h - 8], fill=255)
    rgba = rgb.convert("RGBA")
    rgba.putalpha(mask)
    return rgba, face_box


def _make_textured_object_stamp(w: int = 140, h: int = 140) -> Image.Image:
    """Create a non-face textured object stamp (no facial features)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    arr = np.zeros((h, w, 3), dtype=np.float32)
    stripe = np.sin(xx * 0.45) * 24.0 + np.cos(yy * 0.45) * 24.0
    arr[..., 0] = np.clip(195 + stripe, 0, 255)
    arr[..., 1] = np.clip(125 + stripe * 0.6, 0, 255)
    arr[..., 2] = np.clip(70 - stripe * 0.3, 0, 255)
    rgb = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).ellipse([10, 10, w - 10, h - 10], fill=255)
    rgba = rgb.convert("RGBA")
    rgba.putalpha(mask)
    return rgba


def _laplacian_detail_corr(a_rgb: np.ndarray, b_rgb: np.ndarray, region: np.ndarray) -> float:
    ga = cv2.cvtColor(a_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ha = ga - cv2.GaussianBlur(ga, (0, 0), sigmaX=4.0)
    hb = gb - cv2.GaussianBlur(gb, (0, 0), sigmaX=4.0)
    va = ha[region]
    vb = hb[region]
    if va.std() < 1e-5 or vb.std() < 1e-5:
        return 1.0
    return float(np.corrcoef(va, vb)[0, 1])


def _edge_band_gradient_energy(img_rgb: np.ndarray, mask_bool: np.ndarray, band_px: int = 8) -> float:
    dist_in = distance_transform_edt(mask_bool)
    dist_out = distance_transform_edt(~mask_bool)
    seam_ring = ((dist_in > 0) & (dist_in <= band_px)) | ((dist_out > 0) & (dist_out <= 2))
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    return float(grad[seam_ring].mean())


def test_gan_refine_blend_preserves_target_outside_mask_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOCK_INPAINT", "1")
    client = TestClient(app)

    target = _make_textured_bg(320, 260, (55, 85, 130), seed=11)
    # Deliberately corrupt blended_img EVERYWHERE (even outside the mask!)
    rng = np.random.default_rng(99)
    corrupted_arr = rng.integers(0, 255, size=(260, 320, 3), dtype=np.uint8)
    blended = Image.fromarray(corrupted_arr, mode="RGB")

    mask = Image.new("L", (320, 260), 0)
    ImageDraw.Draw(mask).ellipse([80, 50, 240, 210], fill=255)

    resp = client.post(
        "/gan-refine-blend",
        json={
            "target_image_b64": _to_b64(target),
            "blended_image_b64": _to_b64(blended),
            "mask_b64": _to_b64(mask),
            "feather_px": 14,
            "run_gfpgan": True,
            "run_lama_edge": True,
            "edge_band_px": 8,
            "color_match_strength": 0.45,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    res_img = _from_b64(body["result_b64"])

    tgt_arr = np.asarray(target, dtype=np.uint8)
    res_arr = np.asarray(res_img, dtype=np.uint8)
    mask_arr = np.asarray(mask, dtype=np.uint8)

    outside = mask_arr == 0
    assert np.array_equal(res_arr[outside], tgt_arr[outside])
    assert int(np.max(np.abs(res_arr[outside].astype(np.int16) - tgt_arr[outside].astype(np.int16)))) == 0


def test_foreground_identity_and_texture_preservation_ssim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOCK_INPAINT", "1")
    client = TestClient(app)

    # Cool/warm contrasting target background
    target = _make_textured_bg(360, 340, (215, 165, 105), seed=21)
    stamp, _ = _make_portrait_and_clothing_stamp(180, 240)
    px, py = 90, 50

    pre_comp, syn_mask = prepare_stamp_composite(
        target_img=target,
        stamp_rgba=stamp,
        x=px,
        y=py,
        width=180,
        height=240,
        color_match_strength=0.45,
        feather_px=14,
        shadow_expand_px=6,
    )

    resp = client.post(
        "/gan-refine-blend",
        json={
            "target_image_b64": _to_b64(target),
            "blended_image_b64": _to_b64(pre_comp),
            "mask_b64": _to_b64(syn_mask),
            "feather_px": 14,
            "run_gfpgan": True,
            "run_lama_edge": True,
            "edge_band_px": 8,
            "color_match_strength": 0.45,
        },
    )
    assert resp.status_code == 200
    refined = _from_b64(resp.json()["result_b64"])

    # Compare interior core against raw placed foreground
    raw_placed = target.copy()
    raw_placed.paste(stamp.convert("RGB"), (px, py), stamp.getchannel("A"))

    mask_bool = np.asarray(syn_mask, dtype=np.uint8) > 0
    dist = distance_transform_edt(mask_bool)
    core = dist > 18  # strictly inside edge_band_px + feather_px
    ys, xs = np.where(core)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    raw_arr = np.asarray(raw_placed, dtype=np.uint8)
    ref_arr = np.asarray(refined, dtype=np.uint8)
    tgt_arr = np.asarray(target, dtype=np.uint8)

    # 1) Exterior bit-for-bit preserved
    assert np.array_equal(ref_arr[~mask_bool], tgt_arr[~mask_bool])

    # 2) Structural similarity & high-frequency texture correlation in interior core
    raw_crop = raw_arr[y0:y1, x0:x1]
    ref_crop = ref_arr[y0:y1, x0:x1]
    rgb_ssim = float(ssim(raw_crop, ref_crop, channel_axis=2, data_range=255))
    assert rgb_ssim >= 0.85, f"Expected interior RGB SSIM >= 0.85, got {rgb_ssim:.4f}"

    hf_corr = _laplacian_detail_corr(raw_arr, ref_arr, core)
    assert hf_corr >= 0.90, f"Expected high-freq detail correlation >= 0.90, got {hf_corr:.4f}"

    # 3) Color temperature shifts toward target ring
    ring = (distance_transform_edt(~mask_bool) > 2) & (distance_transform_edt(~mask_bool) <= 24)
    raw_lab = _rgb_to_lab(raw_arr.astype(np.float32))
    ref_lab = _rgb_to_lab(ref_arr.astype(np.float32))
    tgt_lab = _rgb_to_lab(tgt_arr.astype(np.float32))
    ring_ab = tgt_lab[ring, 1:].mean(axis=0)
    dist_before = float(np.linalg.norm(raw_lab[core, 1:].mean(axis=0) - ring_ab))
    dist_after = float(np.linalg.norm(ref_lab[core, 1:].mean(axis=0) - ring_ab))
    assert dist_after < dist_before, f"Expected LAB chroma shift toward target ring: {dist_after} < {dist_before}"


def test_edge_band_discontinuity_and_halo_elimination(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOCK_INPAINT", "1")
    client = TestClient(app)

    # Cool dark target + bright warm stamp -> sharp step edge if pasted naively
    target = _make_textured_bg(320, 320, (35, 55, 85), seed=33)
    stamp = _make_textured_object_stamp(140, 140)
    px, py = 90, 90

    naive_paste = target.copy()
    naive_paste.paste(stamp.convert("RGB"), (px, py), stamp.getchannel("A"))
    naive_mask = Image.new("L", (320, 320), 0)
    naive_mask.paste(stamp.getchannel("A"), (px, py))

    pre_comp, syn_mask = prepare_stamp_composite(
        target_img=target,
        stamp_rgba=stamp,
        x=px,
        y=py,
        width=140,
        height=140,
        color_match_strength=0.55,
        feather_px=16,
        shadow_expand_px=6,
    )

    resp = client.post(
        "/gan-refine-blend",
        json={
            "target_image_b64": _to_b64(target),
            "blended_image_b64": _to_b64(pre_comp),
            "mask_b64": _to_b64(syn_mask),
            "feather_px": 16,
            "run_gfpgan": True,
            "run_lama_edge": True,
            "edge_band_px": 8,
            "color_match_strength": 0.45,
        },
    )
    assert resp.status_code == 200
    refined = _from_b64(resp.json()["result_b64"])

    mask_bool = np.asarray(naive_mask, dtype=np.uint8) > 0
    naive_energy = _edge_band_gradient_energy(np.asarray(naive_paste), mask_bool, band_px=8)
    refined_energy = _edge_band_gradient_energy(np.asarray(refined), mask_bool, band_px=8)
    reduction = (naive_energy - refined_energy) / max(1e-5, naive_energy)
    assert reduction >= 0.40, (
        f"Expected >= 40% edge-band discontinuity reduction, got {reduction*100:.1f}% "
        f"(naive={naive_energy:.2f}, refined={refined_energy:.2f})"
    )

    # Zero halo overshoot outside synthesis mask
    syn_bool = np.asarray(syn_mask, dtype=np.uint8) > 0
    assert np.array_equal(np.asarray(refined)[~syn_bool], np.asarray(target)[~syn_bool])


def test_lama_edge_band_never_overwrites_interior_or_exterior(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOCK_INPAINT", "1")
    client = TestClient(app)

    target = _make_textured_bg(280, 280, (40, 60, 90), seed=41)
    blended = target.copy()
    # Hard contrasting bright patch inside circular mask
    ImageDraw.Draw(blended).ellipse([60, 60, 220, 220], fill=(220, 180, 140))

    mask = Image.new("L", (280, 280), 0)
    ImageDraw.Draw(mask).ellipse([60, 60, 220, 220], fill=255)

    resp = client.post(
        "/gan-refine-blend",
        json={
            "target_image_b64": _to_b64(target),
            "blended_image_b64": _to_b64(blended),
            "mask_b64": _to_b64(mask),
            "feather_px": 0,
            "run_gfpgan": False,
            "run_lama_edge": True,
            "edge_band_px": 8,
            "color_match_strength": 0.0,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["lama_applied"] is True
    assert body["gfpgan_applied"] is False

    res_arr = np.asarray(_from_b64(body["result_b64"]), dtype=np.uint8)
    tgt_arr = np.asarray(target, dtype=np.uint8)
    bld_arr = np.asarray(blended, dtype=np.uint8)
    mask_bool = np.asarray(mask, dtype=np.uint8) > 0
    dist = distance_transform_edt(mask_bool)

    # Exterior == target bit-for-bit
    assert np.array_equal(res_arr[~mask_bool], tgt_arr[~mask_bool])
    # Interior core (dist > 8) == blended bit-for-bit (LaMa never overwrites foreground interior!)
    interior = dist > 8.0
    assert np.any(interior)
    assert np.array_equal(res_arr[interior], bld_arr[interior])
    # Edge band (0 < dist <= 8) actually bridged/modified
    edge_band = (dist > 0.0) & (dist <= 8.0)
    assert not np.array_equal(res_arr[edge_band], bld_arr[edge_band])


def test_gfpgan_face_detected_vs_no_face_and_background_face_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOCK_INPAINT", "1")
    client = TestClient(app)

    # (a) Masked portrait with face + lower clothing: only face ellipse changes when LaMa/color/feather disabled
    target = _make_textured_bg(320, 320, (70, 90, 115), seed=51)
    stamp, _ = _make_portrait_and_clothing_stamp(180, 240)
    px, py = 70, 40
    blended = target.copy()
    blended.paste(stamp.convert("RGB"), (px, py), stamp.getchannel("A"))
    mask = Image.new("L", (320, 320), 0)
    mask.paste(stamp.getchannel("A"), (px, py))

    resp_face = client.post(
        "/gan-refine-blend",
        json={
            "target_image_b64": _to_b64(target),
            "blended_image_b64": _to_b64(blended),
            "mask_b64": _to_b64(mask),
            "feather_px": 0,
            "run_gfpgan": True,
            "run_lama_edge": False,
            "edge_band_px": 8,
            "color_match_strength": 0.0,
        },
    )
    assert resp_face.status_code == 200
    body_face = resp_face.json()
    assert body_face["faces_detected"] >= 1
    assert body_face["gfpgan_applied"] is True
    assert body_face["lama_applied"] is False

    res_face_arr = np.asarray(_from_b64(body_face["result_b64"]), dtype=np.uint8)
    bld_arr = np.asarray(blended, dtype=np.uint8)
    # Face region changed
    assert not np.array_equal(res_face_arr[60:170, 100:220], bld_arr[60:170, 100:220])
    # Lower clothing region (outside face ellipse) has diff == 0!
    assert np.array_equal(res_face_arr[235:270, 105:215], bld_arr[235:270, 105:215])

    # (b) Non-face object inside mask -> faces_detected == 0, gfpgan_applied is False, diff == 0
    obj_stamp = _make_textured_object_stamp(120, 120)
    blended_obj = target.copy()
    blended_obj.paste(obj_stamp.convert("RGB"), (100, 100), obj_stamp.getchannel("A"))
    mask_obj = Image.new("L", (320, 320), 0)
    mask_obj.paste(obj_stamp.getchannel("A"), (100, 100))

    resp_noface = client.post(
        "/gan-refine-blend",
        json={
            "target_image_b64": _to_b64(target),
            "blended_image_b64": _to_b64(blended_obj),
            "mask_b64": _to_b64(mask_obj),
            "feather_px": 0,
            "run_gfpgan": True,
            "run_lama_edge": False,
            "edge_band_px": 8,
            "color_match_strength": 0.0,
        },
    )
    assert resp_noface.status_code == 200
    body_noface = resp_noface.json()
    assert body_noface["faces_detected"] == 0
    assert body_noface["gfpgan_applied"] is False
    assert np.array_equal(
        np.asarray(_from_b64(body_noface["result_b64"]), dtype=np.uint8),
        np.asarray(blended_obj, dtype=np.uint8),
    )

    # (c) Background face OUTSIDE mask + non-face object INSIDE mask -> background face untouched & ignored
    bg_with_face = target.copy()
    _draw_synthetic_face(bg_with_face, cx=75, cy=85, face_w=110, face_h=130)
    blended_bg_face = bg_with_face.copy()
    blended_bg_face.paste(obj_stamp.convert("RGB"), (185, 185), obj_stamp.getchannel("A"))
    mask_corner = Image.new("L", (320, 320), 0)
    mask_corner.paste(obj_stamp.getchannel("A"), (185, 185))

    resp_bgface = client.post(
        "/gan-refine-blend",
        json={
            "target_image_b64": _to_b64(bg_with_face),
            "blended_image_b64": _to_b64(blended_bg_face),
            "mask_b64": _to_b64(mask_corner),
            "feather_px": 0,
            "run_gfpgan": True,
            "run_lama_edge": False,
            "edge_band_px": 8,
            "color_match_strength": 0.0,
        },
    )
    assert resp_bgface.status_code == 200
    body_bgface = resp_bgface.json()
    assert body_bgface["faces_detected"] == 0
    assert body_bgface["gfpgan_applied"] is False
    res_bgface_arr = np.asarray(_from_b64(body_bgface["result_b64"]), dtype=np.uint8)
    assert np.array_equal(res_bgface_arr[15:155, 15:140], np.asarray(bg_with_face)[15:155, 15:140])


def test_vram_manager_arbitration_and_real_model_adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOCK_INPAINT", "1")
    client = TestClient(app)

    keep_calls: list[str | None] = []
    orig_free = vram_manager.free_other_pipelines

    def spy_free(keep: str | None = None) -> list[str]:
        keep_calls.append(keep)
        return orig_free(keep=keep)

    monkeypatch.setattr(vram_manager, "free_other_pipelines", spy_free)

    target = _make_textured_bg(192, 192, (60, 80, 110), seed=61)
    blended = target.copy()
    ImageDraw.Draw(blended).ellipse([40, 40, 150, 150], fill=(200, 130, 90))
    mask = Image.new("L", (192, 192), 0)
    ImageDraw.Draw(mask).ellipse([40, 40, 150, 150], fill=255)

    resp = client.post(
        "/gan-refine-blend",
        json={
            "target_image_b64": _to_b64(target),
            "blended_image_b64": _to_b64(blended),
            "mask_b64": _to_b64(mask),
        },
    )
    assert resp.status_code == 200
    assert "gan_tools" in keep_calls
    assert vram_manager.get_status()["active_subsystem"] == "gan_tools"

    # Now test real-mode adapters (MOCK_INPAINT=0) without loading real weights
    monkeypatch.setenv("MOCK_INPAINT", "0")
    keep_calls.clear()

    class FakeSimpleLama:
        def __call__(self, image_rgb: Image.Image, mask_l: Image.Image) -> Image.Image:
            # Simulate SimpleLama mod-8 padding bug (returns +5px wider/taller image)
            w, h = image_rgb.size
            pad_w = ((w + 7) // 8) * 8 + (0 if w % 8 else 8)
            pad_h = ((h + 7) // 8) * 8 + (0 if h % 8 else 8)
            padded = Image.new("RGB", (pad_w, pad_h), (120, 140, 160))
            padded.paste(image_rgb, (0, 0))
            return padded

    class FakeFaceHelper:
        def __init__(self) -> None:
            self.det_faces: list[list[float]] = []

        def clean_all(self) -> None:
            self.det_faces = []

        def read_image(self, _bgr: np.ndarray) -> None:
            pass

        def get_face_landmarks_5(self, **_kwargs) -> None:
            # Return a face box inside the padded crop
            self.det_faces = [[50.0, 45.0, 130.0, 135.0, 0.99]]

    class FakeGFPGANer:
        def __init__(self) -> None:
            self.face_helper = FakeFaceHelper()

        def enhance(self, img_bgr: np.ndarray, **_kwargs):
            out = np.clip(img_bgr.astype(np.int16) + 18, 0, 255).astype(np.uint8)
            return ([], [], out)

    fake_lama_mod = types.ModuleType("simple_lama_inpainting")
    setattr(fake_lama_mod, "SimpleLama", FakeSimpleLama)
    monkeypatch.setitem(sys.modules, "simple_lama_inpainting", fake_lama_mod)

    orig_lama = gan_tools._lama_model
    orig_gfpgan = gan_tools._gfpgan_model
    try:
        gan_tools._lama_model = None
        gan_tools._gfpgan_model = FakeGFPGANer()

        odd_img = _make_textured_bg(131, 117, (80, 100, 120), seed=62)
        odd_mask = Image.new("L", (131, 117), 0)
        ImageDraw.Draw(odd_mask).ellipse([20, 15, 110, 105], fill=255)

        erased = gan_tools.run_lama_erase(odd_img, odd_mask)
        assert erased.size == (131, 117)
        assert "gan_tools" in keep_calls

        refined_real, meta_real = gan_tools.refine_stamp_blend(
            target_img=odd_img,
            blended_img=odd_img,
            mask_l=odd_mask,
            feather_px=8,
            run_gfpgan=True,
            run_lama_edge=True,
            edge_band_px=6,
            color_match_strength=0.25,
        )
        assert refined_real.size == (131, 117)
        assert meta_real["faces_detected"] >= 1
        assert meta_real["gfpgan_applied"] is True
        assert meta_real["lama_applied"] is True
        assert np.array_equal(
            np.asarray(refined_real)[np.asarray(odd_mask) == 0],
            np.asarray(odd_img)[np.asarray(odd_mask) == 0],
        )
    finally:
        gan_tools._lama_model = orig_lama
        gan_tools._gfpgan_model = orig_gfpgan


def test_agent_as_judge_editorial_quality_rubric(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Independent quantitative editorial rubric across 3 distinct scenarios:
      1. Portrait-in-Warm-Sunset
      2. Portrait-in-Cool-Shade
      3. Textured-Object-on-Surface
    """
    monkeypatch.setenv("MOCK_INPAINT", "1")
    client = TestClient(app)

    scenarios = [
        ("Portrait-in-Warm-Sunset", (225, 155, 85), True),
        ("Portrait-in-Cool-Shade", (65, 95, 145), True),
        ("Textured-Object-on-Surface", (95, 130, 105), False),
    ]

    for name, bg_rgb, expect_face in scenarios:
        target = _make_textured_bg(360, 340, bg_rgb, seed=71)
        if expect_face:
            stamp, _ = _make_portrait_and_clothing_stamp(180, 240)
            px, py, sw, sh = 90, 50, 180, 240
        else:
            stamp = _make_textured_object_stamp(140, 140)
            px, py, sw, sh = 110, 100, 140, 140

        naive = target.copy()
        naive.paste(stamp.convert("RGB"), (px, py), stamp.getchannel("A"))
        naive_mask = Image.new("L", (360, 340), 0)
        naive_mask.paste(stamp.getchannel("A"), (px, py))

        pre_comp, syn_mask = prepare_stamp_composite(
            target_img=target,
            stamp_rgba=stamp,
            x=px,
            y=py,
            width=sw,
            height=sh,
            color_match_strength=0.50,
            feather_px=14,
            shadow_expand_px=6,
        )

        resp = client.post(
            "/gan-refine-blend",
            json={
                "target_image_b64": _to_b64(target),
                "blended_image_b64": _to_b64(pre_comp),
                "mask_b64": _to_b64(syn_mask),
                "feather_px": 14,
                "run_gfpgan": True,
                "run_lama_edge": True,
                "edge_band_px": 8,
                "color_match_strength": 0.45,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        refined = _from_b64(body["result_b64"])

        tgt_arr = np.asarray(target, dtype=np.uint8)
        ref_arr = np.asarray(refined, dtype=np.uint8)
        naive_arr = np.asarray(naive, dtype=np.uint8)
        syn_bool = np.asarray(syn_mask, dtype=np.uint8) > 0
        fg_bool = np.asarray(naive_mask, dtype=np.uint8) > 0
        core = distance_transform_edt(fg_bool) > 16

        # Dim 1: Exterior preservation (hard invariant + score 1.0)
        exterior_exact = np.array_equal(ref_arr[~syn_bool], tgt_arr[~syn_bool])
        assert exterior_exact, f"{name}: non-zero diff outside mask"
        s_exterior = 1.0

        # Dim 2: Foreground structural fidelity
        ys, xs = np.where(core)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        fg_ssim = float(ssim(naive_arr[y0:y1, x0:x1], ref_arr[y0:y1, x0:x1], channel_axis=2, data_range=255))
        hf_corr = _laplacian_detail_corr(naive_arr, ref_arr, core)
        assert fg_ssim >= 0.85, f"{name}: SSIM {fg_ssim:.3f} < 0.85"
        s_fidelity = min(1.0, 0.5 * (fg_ssim / 0.90) + 0.5 * max(0.0, hf_corr))

        # Dim 3: Color-temperature & lighting harmonization
        ring = (distance_transform_edt(~syn_bool) > 2) & (distance_transform_edt(~syn_bool) <= 24)
        ring_ab = _rgb_to_lab(tgt_arr.astype(np.float32))[ring, 1:].mean(axis=0)
        de_before = float(np.linalg.norm(_rgb_to_lab(naive_arr.astype(np.float32))[core, 1:].mean(axis=0) - ring_ab))
        de_after = float(np.linalg.norm(_rgb_to_lab(ref_arr.astype(np.float32))[core, 1:].mean(axis=0) - ring_ab))
        s_color = 1.0 if de_before < 1.0 else min(1.0, max(0.0, 0.7 + 0.3 * (de_before - de_after) / de_before))

        # Dim 4: Edge-band seam continuity
        e_naive = _edge_band_gradient_energy(naive_arr, fg_bool, band_px=8)
        e_ref = _edge_band_gradient_energy(ref_arr, fg_bool, band_px=8)
        reduction = (e_naive - e_ref) / max(1e-5, e_naive)
        assert reduction >= 0.40, f"{name}: edge discontinuity reduction {reduction:.2f} < 0.40"
        s_seam = min(1.0, reduction / 0.55)

        # Dim 5: Selective GAN gating
        gfpgan_ok = body["gfpgan_applied"] is expect_face
        lama_ok = body["lama_applied"] is True
        assert gfpgan_ok and lama_ok, f"{name}: gating mismatch {body}"
        s_gating = 1.0

        total = 0.25 * s_exterior + 0.25 * s_fidelity + 0.15 * s_color + 0.20 * s_seam + 0.15 * s_gating
        assert total >= 0.85, f"{name}: rubric score {total:.3f} < 0.85"


def test_feather_alpha_preserves_thin_strokes() -> None:
    mask = Image.new("L", (64, 64), 0)
    ImageDraw.Draw(mask).line([(10, 32), (54, 32)], fill=255, width=2)
    alpha = feather_alpha(mask, feather_px=14)
    mask_arr = np.asarray(mask, dtype=np.uint8)
    alpha_arr = np.asarray(alpha, dtype=np.uint8)
    assert np.all(alpha_arr[mask_arr == 0] == 0)
    assert int(alpha_arr[mask_arr > 0].min()) >= 180


def test_prepare_stamp_composite_clip_false_preserves_stamp_outside_disjoint_target_mask() -> None:
    target = _make_textured_bg(200, 200, (35, 55, 85), seed=81)
    stamp = _make_textured_object_stamp(100, 100)
    disjoint_mask = Image.new("L", (200, 200), 0)
    ImageDraw.Draw(disjoint_mask).rectangle([10, 10, 40, 40], fill=255)

    comp, syn_mask = prepare_stamp_composite(
        target_img=target,
        stamp_rgba=stamp,
        x=50,
        y=50,
        width=100,
        height=100,
        target_mask=disjoint_mask,
        clip_to_target_mask=False,
        color_match_strength=0.45,
        feather_px=12,
        shadow_expand_px=6,
    )

    tgt_arr = np.asarray(target, dtype=np.uint8)
    comp_arr = np.asarray(comp, dtype=np.uint8)
    syn_arr = np.asarray(syn_mask, dtype=np.uint8)

    # Stamp center (at [75..125, 75..125]) is outside disjoint_mask [10..40, 10..40] and MUST be preserved
    center_diff = int(
        np.max(np.abs(comp_arr[75:125, 75:125].astype(np.int16) - tgt_arr[75:125, 75:125].astype(np.int16)))
    )
    assert center_diff > 10, f"Expected stamp center to be preserved outside disjoint target_mask, got diff={center_diff}"
    # Synthesis mask is the union of expanded stamp and disjoint target_mask
    assert int(syn_arr[25, 25]) == 255
    assert int(syn_arr[100, 100]) == 255
    # Exterior outside union synthesis_mask remains bit-for-bit identical
    assert np.array_equal(comp_arr[syn_arr == 0], tgt_arr[syn_arr == 0])


def test_two_step_dark_cool_portrait_avoids_double_harmonization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOCK_INPAINT", "1")
    client = TestClient(app)

    target = _make_textured_bg(360, 340, (15, 25, 65), seed=21)
    stamp, _ = _make_portrait_and_clothing_stamp(180, 240)
    px, py = 90, 50

    pre_comp, syn_mask = prepare_stamp_composite(
        target_img=target,
        stamp_rgba=stamp,
        x=px,
        y=py,
        width=180,
        height=240,
        color_match_strength=0.68,
        feather_px=16,
        shadow_expand_px=6,
    )

    # Mirrors frontend App.tsx Step 3: exact_blend (usedStrength <= 0.05) passes 0.0 to avoid double harmonization
    resp = client.post(
        "/gan-refine-blend",
        json={
            "target_image_b64": _to_b64(target),
            "blended_image_b64": _to_b64(pre_comp),
            "mask_b64": _to_b64(syn_mask),
            "feather_px": 16,
            "run_gfpgan": True,
            "run_lama_edge": True,
            "edge_band_px": 6,
            "color_match_strength": 0.0,
        },
    )
    assert resp.status_code == 200
    refined = _from_b64(resp.json()["result_b64"])

    raw_placed = target.copy()
    raw_placed.paste(stamp.convert("RGB"), (px, py), stamp.getchannel("A"))
    stamp_mask = Image.new("L", (360, 340), 0)
    stamp_mask.paste(stamp.getchannel("A"), (px, py))

    stamp_bool = np.asarray(stamp_mask, dtype=np.uint8) > 0
    core = distance_transform_edt(stamp_bool) > 18
    ys, xs = np.where(core)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1

    raw_arr = np.asarray(raw_placed, dtype=np.uint8)
    ref_arr = np.asarray(refined, dtype=np.uint8)
    syn_bool = np.asarray(syn_mask, dtype=np.uint8) > 0
    assert np.array_equal(ref_arr[~syn_bool], np.asarray(target, dtype=np.uint8)[~syn_bool])

    rgb_ssim = float(ssim(raw_arr[y0:y1, x0:x1], ref_arr[y0:y1, x0:x1], channel_axis=2, data_range=255))
    hf_corr = _laplacian_detail_corr(raw_arr, ref_arr, core)
    assert rgb_ssim >= 0.85, f"Expected dark-cool 2-step SSIM >= 0.85, got {rgb_ssim:.4f}"
    assert hf_corr >= 0.90, f"Expected dark-cool 2-step hf_corr >= 0.90, got {hf_corr:.4f}"


def test_gfpgan_enhance_returning_none_graceful_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOCK_INPAINT", "0")
    client = TestClient(app)

    class FakeFaceHelper:
        def __init__(self) -> None:
            self.det_faces: list[list[float]] = []

        def clean_all(self) -> None:
            self.det_faces = []

        def read_image(self, _bgr: np.ndarray) -> None:
            pass

        def get_face_landmarks_5(self, **_kwargs) -> None:
            self.det_faces = [[30.0, 30.0, 110.0, 110.0, 0.99]]

    class NoneReturningGFPGANer:
        def __init__(self) -> None:
            self.face_helper = FakeFaceHelper()

        def enhance(self, _img_bgr: np.ndarray, **_kwargs):
            return ([], [], None)

    class PassThroughLama:
        def __call__(self, image_rgb: Image.Image, _mask_l: Image.Image) -> Image.Image:
            return image_rgb

    fake_lama_mod = types.ModuleType("simple_lama_inpainting")
    setattr(fake_lama_mod, "SimpleLama", PassThroughLama)
    monkeypatch.setitem(sys.modules, "simple_lama_inpainting", fake_lama_mod)

    orig_lama = gan_tools._lama_model
    orig_gfpgan = gan_tools._gfpgan_model
    try:
        gan_tools._lama_model = None
        gan_tools._gfpgan_model = NoneReturningGFPGANer()

        target = _make_textured_bg(160, 160, (60, 80, 100), seed=91)
        blended = target.copy()
        ImageDraw.Draw(blended).ellipse([20, 20, 140, 140], fill=(180, 140, 120))
        mask = Image.new("L", (160, 160), 0)
        ImageDraw.Draw(mask).ellipse([20, 20, 140, 140], fill=255)

        resp = client.post(
            "/gan-refine-blend",
            json={
                "target_image_b64": _to_b64(target),
                "blended_image_b64": _to_b64(blended),
                "mask_b64": _to_b64(mask),
                "run_gfpgan": True,
                "run_lama_edge": True,
                "color_match_strength": 0.0,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["faces_detected"] >= 1
        assert body["gfpgan_applied"] is False

        res_img = _from_b64(body["result_b64"])
        mask_arr = np.asarray(mask, dtype=np.uint8)
        assert np.array_equal(
            np.asarray(res_img)[mask_arr == 0],
            np.asarray(target)[mask_arr == 0],
        )

        # Also verify run_gfpgan_face returns original image cleanly when enhance returns None
        direct_out = gan_tools.run_gfpgan_face(blended)
        assert np.array_equal(np.asarray(direct_out), np.asarray(blended))
    finally:
        gan_tools._lama_model = orig_lama
        gan_tools._gfpgan_model = orig_gfpgan
