"""Unit and API tests for compositor and FastAPI inpaint endpoint."""

from __future__ import annotations

import base64
import io
import os
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

os.environ["MOCK_INPAINT"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compositor import (  # noqa: E402
    composite_patch,
    compute_context_crop_box,
    compute_inference_size,
    feather_alpha,
    prepare_stamp_composite,
)
from main import app  # noqa: E402


def _to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_context_crop_box_clamped_and_aligned() -> None:
    mask = Image.new("L", (1024, 768), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle([100, 120, 220, 240], fill=255)

    left, top, right, bottom = compute_context_crop_box(mask, padding_ratio=0.35)
    assert 0 <= left < right <= 1024
    assert 0 <= top < bottom <= 768
    assert (right - left) % 8 == 0
    assert (bottom - top) % 8 == 0
    assert left <= 100 and right >= 220
    assert top <= 120 and bottom >= 240


def test_inference_size_stays_within_6gb_budget() -> None:
    w, h = compute_inference_size(1200, 900)
    assert max(w, h) <= 768
    assert w % 8 == 0 and h % 8 == 0


def test_composite_preserves_unmasked_pixels_exactly() -> None:
    rng = np.random.default_rng(42)
    orig_arr = rng.integers(0, 255, size=(320, 400, 3), dtype=np.uint8)
    orig = Image.fromarray(orig_arr, mode="RGB")

    mask = Image.new("L", (400, 320), 0)
    ImageDraw.Draw(mask).rectangle([120, 80, 240, 200], fill=255)
    mask_arr = np.asarray(mask, dtype=np.uint8)

    crop_box = (80, 40, 280, 240)
    generated_crop = Image.new("RGB", (200, 200), (255, 10, 200))

    result = composite_patch(orig, generated_crop, mask, crop_box, feather_px=12)
    res_arr = np.asarray(result, dtype=np.uint8)

    unmasked = mask_arr == 0
    assert np.array_equal(res_arr[unmasked], orig_arr[unmasked])
    # Center of mask should have changed
    assert not np.array_equal(res_arr[140, 180], orig_arr[140, 180])


def test_feather_alpha_zero_outside_mask() -> None:
    mask = Image.new("L", (128, 128), 0)
    ImageDraw.Draw(mask).ellipse([32, 32, 96, 96], fill=255)
    alpha = feather_alpha(mask, feather_px=14)
    orig_arr = np.asarray(mask)
    alpha_arr = np.asarray(alpha)
    assert np.all(alpha_arr[orig_arr == 0] == 0)
    assert alpha_arr[64, 64] == 255


def test_fastapi_health_and_mock_inpaint() -> None:
    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["mode"] == "mock"

    orig = Image.new("RGB", (320, 240), (40, 90, 140))
    mask = Image.new("L", (320, 240), 0)
    ImageDraw.Draw(mask).rectangle([90, 70, 170, 150], fill=255)

    resp = client.post(
        "/inpaint",
        json={
            "image_b64": _to_b64(orig),
            "mask_b64": _to_b64(mask),
            "prompt": "realistic red leather texture",
            "feather_px": 10,
            "seed": 123,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["seed"] == 123
    assert body["result_b64"].startswith("data:image/png;base64,")
    assert body["inference_size"][0] % 8 == 0
    assert body["inference_size"][1] % 8 == 0


def test_prepare_stamp_composite_clips_to_target_mask() -> None:
    target = Image.new("RGB", (400, 300), (30, 50, 80))
    stamp = Image.new("RGBA", (100, 100), (220, 40, 40, 255))
    target_mask = Image.new("L", (400, 300), 0)
    ImageDraw.Draw(target_mask).rectangle([120, 100, 180, 160], fill=255)

    pre_comp, syn_mask = prepare_stamp_composite(
        target_img=target,
        stamp_rgba=stamp,
        x=100,
        y=80,
        width=120,
        height=120,
        target_mask=target_mask,
        clip_to_target_mask=True,
        color_match_strength=0.0,
    )
    pre_arr = np.asarray(pre_comp)
    mask_arr = np.asarray(syn_mask)
    orig_arr = np.asarray(target)

    # Pixels outside target_mask remain unchanged even where stamp overlapped
    assert np.array_equal(pre_arr[mask_arr == 0], orig_arr[mask_arr == 0])
    assert pre_arr[130, 150, 0] > 180


def test_fastapi_synthesize_blend_mock() -> None:
    client = TestClient(app)
    target = Image.new("RGB", (320, 240), (40, 60, 90))
    stamp = Image.new("RGBA", (80, 80), (200, 140, 50, 255))
    target_mask = Image.new("L", (320, 240), 0)
    ImageDraw.Draw(target_mask).ellipse([100, 70, 200, 170], fill=255)

    resp = client.post(
        "/synthesize-blend",
        json={
            "target_image_b64": _to_b64(target),
            "source_stamp_b64": _to_b64(stamp),
            "target_mask_b64": _to_b64(target_mask),
            "placement": {"x": 110, "y": 80, "width": 80, "height": 80, "rotation_deg": 0},
            "prompt": "blend gold trophy naturally onto desk with matching shadow",
            "seed": 99,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["seed"] == 99
    assert body["result_b64"].startswith("data:image/png;base64,")


def test_decode_image_endpoint_supports_heif_and_tiff() -> None:
    client = TestClient(app)
    img = Image.new("RGB", (64, 48), (120, 180, 210))
    buf = io.BytesIO()
    img.save(buf, format="TIFF")
    tiff_b64 = "data:image/tiff;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    resp = client.post("/decode-image", json={"image_b64": tiff_b64, "filename": "sample.tiff"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["width"] == 64
    assert body["height"] == 48
    assert body["data_url"].startswith("data:image/png;base64,")

    # Also verify pillow-heif opener registered cleanly if installed
    import pillow_heif
    heif_buf = io.BytesIO()
    pillow_heif.register_heif_opener()
    img.save(heif_buf, format="HEIF")
    heic_b64 = "data:application/octet-stream;base64," + base64.b64encode(heif_buf.getvalue()).decode("ascii")
    resp_heic = client.post("/decode-image", json={"image_b64": heic_b64, "filename": "photo.HEIC"})
    assert resp_heic.status_code == 200
    assert resp_heic.json()["width"] == 64
    assert resp_heic.json()["height"] == 48


def test_fastapi_whole_image_edit_without_mask() -> None:
    client = TestClient(app)
    orig = Image.new("RGB", (320, 240), (60, 90, 120))
    resp = client.post(
        "/inpaint",
        json={
            "image_b64": _to_b64(orig),
            "whole_image": True,
            "prompt": "warm golden hour sunset lighting across the entire scene",
            "strength": 0.55,
            "seed": 321,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["seed"] == 321
    assert body["crop_box"] == [0, 0, 320, 240]
    assert body["result_b64"].startswith("data:image/png;base64,")


def test_abort_manager_and_endpoint() -> None:
    from abort_manager import abort_manager

    evt = abort_manager.create_token("req-test-1")
    assert not evt.is_set()
    client = TestClient(app)
    resp = client.post("/abort", json={"request_id": "req-test-1"})
    assert resp.status_code == 200
    assert resp.json()["aborted"] is True
    assert abort_manager.is_aborted("req-test-1")

    cb = abort_manager.make_diffusion_callback("req-test-1")
    try:
        cb(None, 0, 0, {})
        raise AssertionError("Expected RuntimeError on aborted callback")
    except RuntimeError as exc:
        assert "aborted" in str(exc).lower()
    finally:
        abort_manager.remove_token("req-test-1")


def test_mock_video_generation_and_voice_pipeline() -> None:
    import struct
    import wave

    client = TestClient(app)
    vid_resp = client.post(
        "/generate-video",
        json={"prompt": "calm sunset over ocean waves", "num_frames": 8, "width": 256, "height": 256, "seed": 42},
    )
    assert vid_resp.status_code == 200
    vid_body = vid_resp.json()
    assert vid_body["video_b64"].startswith("data:video/mp4;base64,")
    assert vid_body["num_frames"] == 8

    # Create a tiny valid WAV for voice profile CRUD + mock TTS + librosa modulation
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(struct.pack("<" + "h" * 4410, *([100] * 4410)))
    wav_b64 = "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    create_resp = client.post("/voice-profiles", json={"name": "Test Voice", "audio_b64": wav_b64})
    assert create_resp.status_code == 200
    pid = create_resp.json()["profile"]["id"]

    try:
        list_resp = client.get("/voice-profiles")
        assert list_resp.status_code == 200
        assert any(p["id"] == pid for p in list_resp.json()["profiles"])

        tts_resp = client.post(
            "/tts-generate",
            json={
                "text": "Hello from Nay's Imaginations",
                "speaker_profile_id": pid,
                "pitch_shift_semitones": 2.0,
                "speed_factor": 1.1,
                "reverb": 0.2,
            },
        )
        assert tts_resp.status_code == 200
        assert tts_resp.json()["audio_b64"].startswith("data:audio/wav;base64,")
    finally:
        del_resp = client.delete(f"/voice-profiles/{pid}")
        assert del_resp.status_code == 200
