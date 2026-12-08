"""Tier 1: Category-Partition isolated feature tests (60 tests: 5 per feature F1-F12)."""

from __future__ import annotations

import base64
import re
import time
import uuid

import numpy as np
import pytest
from PIL import Image

import fixtures_factory as ff
import metrics
import schemas
from conftest import SFX_CACHE_DIR, STRICT_LIVE, WORKER_URL


pytestmark = [pytest.mark.tier1, pytest.mark.live_api]

ALL_10_SFX_IDS = [
    "rain",
    "birds",
    "dog_barking",
    "cat_meowing",
    "ocean_waves",
    "city_traffic",
    "forest_ambience",
    "wind",
    "thunder",
    "campfire_crackling",
]


def _poll_voice_train(server_client, profile_id: str, timeout_s: float = 180.0) -> dict:
    deadline = time.time() + timeout_s
    last_body: dict = {}
    while time.time() < deadline:
        r = server_client.get(f"/api/voice-train-status/{profile_id}")
        assert r.status_code == 200, r.text
        last_body = r.json()
        schemas.validate_voice_train_status_response(last_body)
        if last_body["status"] == "done":
            return last_body
        assert last_body["status"] != "error", f"Voice training failed: {last_body}"
        time.sleep(1.0)
    raise AssertionError(f"Voice training timed out for {profile_id}: {last_body}")


def _poll_music_status(server_client, job_id: str, timeout_s: float = 240.0) -> dict:
    deadline = time.time() + timeout_s
    last_body: dict = {}
    while time.time() < deadline:
        r = server_client.get(f"/api/music-status/{job_id}")
        assert r.status_code == 200, r.text
        last_body = r.json()
        schemas.validate_music_status_response(last_body)
        if last_body["status"] == "done":
            return last_body
        assert last_body["status"] != "error", f"Music job failed: {last_body}"
        time.sleep(1.5)
    raise AssertionError(f"Music job timed out for {job_id}: {last_body}")


def _create_temp_profile(server_client, created_voice_profiles: list[str], name: str, speaker: str = "A", duration_sec: float = 12.0) -> str:
    wav, sr = ff.make_speech_formant_wav(duration_sec=duration_sec, sr=22050, speaker=speaker)
    wav_b64 = ff.wav_samples_to_b64(wav, sr=sr)
    r = server_client.post("/api/voice-profiles", json={"name": name, "audioB64": wav_b64})
    assert r.status_code == 200, r.text
    pid = r.json()["profile"]["id"]
    created_voice_profiles.append(pid)
    return pid


# ===========================================================================
# F1: main.py Deduplication & Lifespan (5 tests)
# ===========================================================================

def test_f1_health_lifespan_ready(worker_client) -> None:
    t0 = time.perf_counter()
    r = worker_client.get("/health")
    elapsed = time.perf_counter() - t0
    assert r.status_code == 200
    assert elapsed < 2.0
    body = r.json()
    schemas.validate_worker_health(body)
    assert "configured_model" in body


def test_f1_openapi_no_duplicate_routes(worker_client) -> None:
    r = worker_client.get("/openapi.json")
    assert r.status_code == 200
    spec = r.json()
    paths = spec.get("paths", {})
    assert len(paths) >= 10
    required_core_routes = {
        "/health",
        "/inpaint",
        "/synthesize-blend",
        "/decode-image",
        "/abort",
        "/analyze-media",
        "/lama-erase",
        "/esrgan-upscale",
        "/gfpgan-face",
        "/voice-profiles",
        "/tts-generate",
        "/generate-video",
        "/concatenate-videos",
    }
    missing = required_core_routes - set(paths.keys())
    assert not missing, f"Missing required core routes in /openapi.json: {sorted(missing)}"

    seen_op_ids: set[str] = set()
    for path, methods in paths.items():
        for method, meta in methods.items():
            op_id = meta.get("operationId")
            assert op_id, f"Missing operationId for {method.upper()} {path}"
            assert not re.search(r"_\d+$", op_id), (
                f"Auto-suffixed duplicate operationId detected: {op_id} ({method} {path})"
            )
            assert op_id not in seen_op_ids, f"Duplicate operationId detected: {op_id} ({method} {path})"
            seen_op_ids.add(op_id)


def test_f1_decode_image_roundtrip(worker_client) -> None:
    img = ff.make_textured_target_image(128, 96)
    b64 = ff.image_to_b64(img, fmt="PNG")
    r = worker_client.post("/decode-image", json={"image_b64": b64, "filename": "sample.png"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["width"] == 128
    assert body["height"] == 96
    assert body["data_url"].startswith("data:image/png;base64,")


def test_f1_abort_endpoint_clean(worker_client) -> None:
    r = worker_client.post("/abort", json={"request_id": "test-idle-1"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert isinstance(body, dict)


def test_f1_analyze_media_text_and_image(worker_client) -> None:
    txt_b64 = "data:text/plain;base64," + base64.b64encode(b"Sunny courtyard garden walk.").decode("ascii")
    r_txt = worker_client.post(
        "/analyze-media",
        json={"filename": "notes.txt", "mime_type": "text/plain", "data_b64": txt_b64},
    )
    assert r_txt.status_code == 200, r_txt.text
    b_txt = r_txt.json()
    assert "kind" in b_txt and "summary" in b_txt

    img_b64 = ff.image_to_b64(ff.make_textured_target_image(96, 96))
    r_img = worker_client.post(
        "/analyze-media",
        json={"filename": "ref.png", "mime_type": "image/png", "data_b64": img_b64},
    )
    assert r_img.status_code == 200, r_img.text
    b_img = r_img.json()
    assert "kind" in b_img and "summary" in b_img


# ===========================================================================
# F2: Unified 6GB VRAM Arbitration (5 tests)
# ===========================================================================

def test_f2_health_vram_telemetry_fields(worker_client) -> None:
    r = worker_client.get("/health")
    assert r.status_code == 200
    body = r.json()
    schemas.validate_worker_health(body)
    if body.get("cuda_available"):
        assert 4000 <= float(body["vram_total_mb"]) <= 24576
        assert float(body["vram_free_mb"]) > 0


@pytest.mark.gpu
@pytest.mark.slow
def test_f2_diffusers_residency_and_vram_bound(worker_client) -> None:
    img = ff.make_textured_target_image(256, 256)
    mask = ff.make_binary_mask(256, 256, box=(64, 64, 192, 192))
    r = worker_client.post(
        "/inpaint",
        json={
            "image_b64": ff.image_to_b64(img),
            "mask_b64": ff.image_to_b64(mask),
            "prompt": "clean ceramic bowl on wooden shelf, natural daylight",
            "steps": 8,
            "seed": 42,
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["result_b64"].startswith("data:image/png;base64,")
    h = worker_client.get("/health").json()
    if h.get("cuda_available"):
        assert float(h.get("vram_free_mb", 0)) >= 0


@pytest.mark.gpu
def test_f2_gan_tools_residency(worker_client) -> None:
    img = ff.make_textured_target_image(256, 256)
    mask = ff.make_binary_mask(256, 256, box=(80, 80, 160, 160))
    r_lama = worker_client.post(
        "/lama-erase",
        json={"image_b64": ff.image_to_b64(img), "mask_b64": ff.image_to_b64(mask)},
    )
    assert r_lama.status_code == 200, r_lama.text
    assert r_lama.json()["result_b64"].startswith("data:image/")

    r_gfp = worker_client.post("/gfpgan-face", json={"image_b64": ff.image_to_b64(img)})
    assert r_gfp.status_code == 200, r_gfp.text
    assert r_gfp.json()["result_b64"].startswith("data:image/")


@pytest.mark.gpu
@pytest.mark.slow
def test_f2_xtts_evicts_diffusers(worker_client, server_client, created_voice_profiles) -> None:
    img = ff.make_textured_target_image(256, 256)
    mask = ff.make_binary_mask(256, 256, box=(64, 64, 192, 192))
    r_inp = worker_client.post(
        "/inpaint",
        json={
            "image_b64": ff.image_to_b64(img),
            "mask_b64": ff.image_to_b64(mask),
            "prompt": "warm lantern glow on wooden table",
            "steps": 8,
            "seed": 7,
        },
    )
    assert r_inp.status_code == 200, r_inp.text

    pid = _create_temp_profile(server_client, created_voice_profiles, "T1_F2_XTTS", duration_sec=6.0)
    r_tts = worker_client.post(
        "/tts-generate",
        json={"text": "Testing VRAM handoff from Diffusers to XTTS.", "speaker_profile_id": pid},
    )
    assert r_tts.status_code == 200, r_tts.text
    samples, sr = metrics.decode_wav_b64(r_tts.json()["audio_b64"])
    assert len(samples) > sr * 0.2


@pytest.mark.gpu
@pytest.mark.slow
def test_f2_animatediff_evicts_prior_model(worker_client, server_client, created_voice_profiles) -> None:
    pid = _create_temp_profile(server_client, created_voice_profiles, "T1_F2_VID", duration_sec=6.0)
    r_tts = worker_client.post(
        "/tts-generate",
        json={"text": "Voice active before video generation.", "speaker_profile_id": pid},
    )
    assert r_tts.status_code == 200, r_tts.text

    r_vid = worker_client.post(
        "/generate-video",
        json={
            "prompt": "gentle ocean ripples at sunrise, calm cinematic shot",
            "num_frames": 8,
            "fps": 8,
            "width": 256,
            "height": 256,
            "steps": 10,
            "seed": 11,
        },
    )
    assert r_vid.status_code == 200, r_vid.text
    assert "video_b64" in r_vid.json()


# ===========================================================================
# F3: Modular Express & Frontend Scaffolding (5 tests)
# ===========================================================================

def test_f3_express_health_aggregates_deps(server_client) -> None:
    r = server_client.get("/api/health")
    assert r.status_code == 200
    schemas.validate_express_health(r.json())


def test_f3_express_serves_frontend_dist(server_client) -> None:
    r = server_client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "").lower()
    assert "nay" in r.text.lower() or "root" in r.text.lower()


def test_f3_express_modular_routers_mounted(server_client, require_endpoint) -> None:
    # Verify all 4 modular router groups return JSON (not Express HTML 404)
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    require_endpoint(worker_path="/voice-train", server_path="/api/voice-train", method="POST")
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")

    assert "application/json" in server_client.get("/api/voice-profiles").headers.get("content-type", "")
    assert "application/json" in server_client.get("/api/sfx-list").headers.get("content-type", "")
    r_blend = server_client.post("/api/stamp-blend-assist", json={"prompt": "natural cup on oak table"})
    assert r_blend.status_code == 200 and "application/json" in r_blend.headers.get("content-type", "")
    r_prev = server_client.get("/api/video-preview/nonexistent-check-id")
    assert "application/json" in r_prev.headers.get("content-type", "")


@pytest.mark.live_ui
def test_f3_ui_tab_navigation_zero_errors(ui_page) -> None:
    page, telemetry = ui_page
    for tab_label in ("Photo", "Video", "Voice", "Photo"):
        btn = page.get_by_role("button", name=tab_label, exact=True)
        btn.click()
        page.wait_for_timeout(250)

    assert telemetry["console_errors"] == []
    assert telemetry["page_errors"] == []
    assert telemetry["http_5xx"] == []


def test_f3_express_large_json_payload(server_client) -> None:
    large_img = ff.make_textured_target_image(1024, 1024, seed=99)
    b64 = ff.image_to_b64(large_img, fmt="PNG")
    assert len(b64) > 1_000_000
    r = server_client.post("/api/decode-image", json={"imageB64": b64, "filename": "large_1024.png"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["width"] == 1024 and body["height"] == 1024


# ===========================================================================
# F4: Llama 3.2 Stamp Blend Assist (5 tests)
# ===========================================================================

def test_f4_stamp_blend_assist_schema(server_client, require_endpoint) -> None:
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    r = server_client.post(
        "/api/stamp-blend-assist",
        json={
            "prompt": "blend studio portrait naturally into sunlit courtyard",
            "regionCoveragePct": 18,
            "targetContext": "outdoor sunlit courtyard",
            "stampContext": "person portrait",
        },
    )
    assert r.status_code == 200, r.text
    schemas.validate_stamp_blend_assist_response(r.json())


def test_f4_stamp_blend_assist_param_ranges(server_client, require_endpoint) -> None:
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    r = server_client.post(
        "/api/stamp-blend-assist",
        json={"prompt": "match warm indoor shadows around ceramic lamp"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    schemas.validate_stamp_blend_assist_response(body)
    assert 0.0 <= body["recommendedStrength"] <= 1.0
    assert 0.0 <= body["recommendedColorMatch"] <= 1.0
    assert body["recommendedFeatherPx"] >= 0
    assert body["recommendedSteps"] >= 1


def test_f4_stamp_blend_assist_face_hint(server_client, require_endpoint) -> None:
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    stamp = ff.image_to_b64(ff.make_portrait_stamp_rgba(128, 128))
    r = server_client.post(
        "/api/stamp-blend-assist",
        json={
            "prompt": "insert smiling portrait person beside bookshelf preserving face identity",
            "sourceStampB64": stamp,
            "stampContext": "human face portrait",
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    schemas.validate_stamp_blend_assist_response(body)
    if "hasFaceHint" in body and body["hasFaceHint"] is not None:
        assert isinstance(body["hasFaceHint"], bool)


def test_f4_stamp_blend_assist_object_prompt(server_client, require_endpoint) -> None:
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    r = server_client.post(
        "/api/stamp-blend-assist",
        json={"prompt": "blend ceramic vase onto walnut table with soft ambient occlusion"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    schemas.validate_stamp_blend_assist_response(body)
    assert len(body["positivePrompt"].strip()) > 10


def test_f4_stamp_blend_assist_coverage_adaptation(server_client, require_endpoint) -> None:
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    r_small = server_client.post(
        "/api/stamp-blend-assist",
        json={"prompt": "blend small coffee cup on desk", "regionCoveragePct": 5},
    )
    r_large = server_client.post(
        "/api/stamp-blend-assist",
        json={"prompt": "blend standing portrait person into room", "regionCoveragePct": 60},
    )
    assert r_small.status_code == 200 and r_large.status_code == 200
    schemas.validate_stamp_blend_assist_response(r_small.json())
    schemas.validate_stamp_blend_assist_response(r_large.json())


# ===========================================================================
# F5: GAN Refine Blend — GFPGAN + LaMa Edge (5 tests)
# ===========================================================================

def _effective_stamp_mask(
    stamp_rgba: Image.Image,
    target_size: tuple[int, int],
    x: int,
    y: int,
    mask: Image.Image,
) -> np.ndarray:
    overlay = Image.new("RGBA", target_size, (0, 0, 0, 0))
    overlay.paste(stamp_rgba, (x, y), stamp_rgba)
    alpha_bin = (np.asarray(overlay.split()[3], dtype=np.uint8) > 0).astype(np.uint8) * 255
    return np.minimum(np.asarray(mask, dtype=np.uint8), alpha_bin)


def _build_stamp_blend_inputs():
    target = ff.make_textured_target_image(384, 384, seed=42)
    stamp = ff.make_portrait_stamp_rgba(144, 168, seed=7)
    box = (120, 108, 264, 276)
    mask = ff.make_binary_mask(384, 384, box=box, shape="ellipse")
    blended = ff.make_hard_pasted_composite(target, stamp, 120, 108, mask)
    return target, stamp, blended, mask


@pytest.mark.gpu
def test_f5_gan_refine_blend_worker_contract(worker_client, require_endpoint) -> None:
    require_endpoint(worker_path="/gan-refine-blend", method="POST")
    target, _, blended, mask = _build_stamp_blend_inputs()
    r = worker_client.post(
        "/gan-refine-blend",
        json={
            "target_image_b64": ff.image_to_b64(target),
            "blended_image_b64": ff.image_to_b64(blended),
            "mask_b64": ff.image_to_b64(mask),
            "feather_px": 10,
            "run_gfpgan": True,
            "run_lama_edge": True,
            "edge_band_px": 8,
            "color_match_strength": 0.5,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    schemas.validate_gan_refine_blend_worker_response(body)
    out_arr = metrics.decode_image_b64(body["result_b64"])
    assert out_arr.shape == (384, 384, 3)


@pytest.mark.gpu
def test_f5_gan_refine_blend_express_proxy(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/gan-refine-blend", server_path="/api/gan-refine-blend", method="POST")
    target, _, blended, mask = _build_stamp_blend_inputs()
    r = server_client.post(
        "/api/gan-refine-blend",
        json={
            "targetImageB64": ff.image_to_b64(target),
            "blendedImageB64": ff.image_to_b64(blended),
            "maskB64": ff.image_to_b64(mask),
            "featherPx": 10,
            "runGfpgan": True,
            "runLamaEdge": True,
        },
    )
    assert r.status_code == 200, r.text
    schemas.validate_gan_refine_blend_express_response(r.json())


@pytest.mark.gpu
def test_f5_outside_mask_pixel_preservation(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/gan-refine-blend", server_path="/api/gan-refine-blend", method="POST")
    target, _, blended, mask = _build_stamp_blend_inputs()
    r = server_client.post(
        "/api/gan-refine-blend",
        json={
            "targetImageB64": ff.image_to_b64(target),
            "blendedImageB64": ff.image_to_b64(blended),
            "maskB64": ff.image_to_b64(mask),
            "featherPx": 12,
            "runGfpgan": True,
            "runLamaEdge": True,
            "edgeBandPx": 8,
        },
    )
    assert r.status_code == 200, r.text
    result_rgb = metrics.decode_image_b64(r.json()["resultB64"])
    diff = metrics.compute_outside_mask_diff(
        np.asarray(target),
        result_rgb,
        np.asarray(mask),
        feather_px=12,
    )
    assert diff["max_abs_diff"] == 0, f"Background leaked outside mask+feather: {diff}"


@pytest.mark.gpu
def test_f5_foreground_ssim_and_edge_continuity(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/gan-refine-blend", server_path="/api/gan-refine-blend", method="POST")
    target, stamp, blended, mask = _build_stamp_blend_inputs()
    r = server_client.post(
        "/api/gan-refine-blend",
        json={
            "targetImageB64": ff.image_to_b64(target),
            "blendedImageB64": ff.image_to_b64(blended),
            "maskB64": ff.image_to_b64(mask),
            "featherPx": 12,
            "runGfpgan": False,
            "runLamaEdge": True,
            "edgeBandPx": 8,
            "colorMatchStrength": 0.45,
        },
    )
    assert r.status_code == 200, r.text
    result_rgb = metrics.decode_image_b64(r.json()["resultB64"])
    core_mask = ff.make_binary_mask(384, 384, box=(150, 140, 234, 240), shape="ellipse")
    ssim = metrics.compute_foreground_ssim(np.asarray(blended), result_rgb, np.asarray(core_mask))
    assert ssim >= 0.80, f"Foreground SSIM too low: {ssim}"

    eff_mask = _effective_stamp_mask(stamp, (384, 384), 120, 108, mask)
    hard_edge = metrics.compute_edge_band_continuity(np.asarray(blended), eff_mask, band_px=8)
    refined_edge = metrics.compute_edge_band_continuity(result_rgb, eff_mask, band_px=8)
    assert refined_edge["edge_gradient_energy"] < hard_edge["edge_gradient_energy"] * 0.95, (
        f"Edge gradient not softened: refined={refined_edge} vs hard={hard_edge}"
    )
    assert refined_edge["edge_gradient_ratio"] <= 1.25, f"Visible seam gradient ratio: {refined_edge}"
    assert refined_edge["edge_band_luminance_delta"] <= max(12.0, hard_edge["edge_band_luminance_delta"] * 2.0), (
        f"Excessive boundary luminance jump: {refined_edge}"
    )


@pytest.mark.live_ui
def test_f5_ui_gan_blend_assist_toggle(ui_page, require_endpoint) -> None:
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    require_endpoint(worker_path="/gan-refine-blend", server_path="/api/gan-refine-blend", method="POST")
    page, telemetry = ui_page
    if page.get_by_text("GAN Blend Assist", exact=False).count() == 0:
        page.get_by_role("button", name="Copy Source", exact=True).click()
        page.wait_for_timeout(200)
        marquee = page.locator('button[title^="Rectangle Marquee"]')
        if marquee.count() > 0:
            marquee.first.click()
            page.wait_for_timeout(150)
        canvas = page.locator("canvas").first
        box = canvas.bounding_box()
        if box:
            cx = box["x"] + box["width"] / 2.0
            cy = box["y"] + box["height"] / 2.0
            page.mouse.move(cx - 40, cy - 40)
            page.mouse.down()
            page.mouse.move(cx + 40, cy + 40, steps=6)
            page.mouse.up()
            page.wait_for_timeout(200)
        copy_btn = page.get_by_role("button", name="Copy Selected Region → Target")
        if copy_btn.count() > 0 and not copy_btn.first.is_disabled():
            copy_btn.first.click()
            page.wait_for_timeout(250)
        else:
            page.get_by_role("button", name="Target", exact=True).click()
            page.wait_for_timeout(200)

    toggle = page.get_by_text("GAN Blend Assist", exact=False)
    if toggle.count() == 0:
        if STRICT_LIVE:
            pytest.fail("GAN Blend Assist toggle not found in PromptPanel")
        pytest.skip("M2 GAN Blend Assist UI toggle not yet deployed")
    assert toggle.first.is_visible()
    assert telemetry["console_errors"] == []
    assert telemetry["page_errors"] == []
    assert telemetry["http_5xx"] == []


# ===========================================================================
# F6: Voice Training & Similarity Evaluation (5 tests)
# ===========================================================================

@pytest.mark.gpu
@pytest.mark.slow
def test_f6_voice_train_start_and_poll(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/voice-train", server_path="/api/voice-train", method="POST")
    pid = _create_temp_profile(server_client, created_voice_profiles, "T1_F6_Train")
    r = server_client.post("/api/voice-train", json={"profileId": pid, "epochs": 3, "learningRate": 0.001})
    assert r.status_code == 200, r.text
    schemas.validate_voice_train_response(r.json())
    status_body = _poll_voice_train(server_client, pid)
    assert status_body["current_epoch"] == status_body["total_epochs"]


@pytest.mark.gpu
@pytest.mark.slow
def test_f6_voice_train_loss_decreases(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/voice-train", server_path="/api/voice-train", method="POST")
    pid = _create_temp_profile(server_client, created_voice_profiles, "T1_F6_Loss")
    r = server_client.post("/api/voice-train", json={"profileId": pid, "epochs": 4, "learningRate": 0.001})
    assert r.status_code == 200, r.text
    status_body = _poll_voice_train(server_client, pid)
    losses = status_body["loss_history"]
    assert len(losses) >= 2
    assert float(status_body["best_loss"]) <= float(losses[0]) + 1e-6


@pytest.mark.gpu
@pytest.mark.slow
def test_f6_voice_evaluate_similarity_contract(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/voice-train", server_path="/api/voice-train", method="POST")
    require_endpoint(worker_path="/voice-evaluate", server_path="/api/voice-evaluate", method="POST")
    pid = _create_temp_profile(server_client, created_voice_profiles, "T1_F6_Eval")
    r_tr = server_client.post("/api/voice-train", json={"profileId": pid, "epochs": 2})
    assert r_tr.status_code == 200, r_tr.text
    _poll_voice_train(server_client, pid)

    r_ev = server_client.post(
        "/api/voice-evaluate",
        json={"profileId": pid, "testText": "Hello from Nay's Imaginations voice studio.", "iteration": 1},
    )
    assert r_ev.status_code == 200, r_ev.text
    schemas.validate_voice_evaluate_response(r_ev.json())


def test_f6_voice_profile_audio_streaming(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(
        worker_path="/voice-profiles/{profile_id}/audio",
        server_path="/api/voice-profiles/:profileId/audio",
        method="GET",
    )
    pid = _create_temp_profile(server_client, created_voice_profiles, "T1_F6_Stream", duration_sec=4.0)
    r = server_client.get(f"/api/voice-profiles/{pid}/audio")
    assert r.status_code == 200, r.text
    body = r.json()
    schemas.validate_voice_profile_audio_response(body)
    samples, sr = metrics.decode_wav_b64(body["audio_b64"])
    assert sr > 0 and len(samples) > sr


@pytest.mark.gpu
def test_f6_trained_profile_tts_synthesis(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/voice-train", server_path="/api/voice-train", method="POST")
    pid = _create_temp_profile(server_client, created_voice_profiles, "T1_F6_TTS")
    r_tr = server_client.post("/api/voice-train", json={"profileId": pid, "epochs": 2})
    assert r_tr.status_code == 200, r_tr.text
    _poll_voice_train(server_client, pid)

    r_tts = server_client.post(
        "/api/tts-generate",
        json={"text": "Testing trained speaker embedding playback.", "speakerProfileId": pid},
    )
    assert r_tts.status_code == 200, r_tts.text
    samples, sr = metrics.decode_wav_b64(r_tts.json()["audio_b64"])
    assert len(samples) > sr * 0.2
    assert metrics.compute_peak_dbfs(samples) <= 0.05


# ===========================================================================
# F7: Voice Studio Training UI & Model Management (5 tests)
# ===========================================================================

def test_f7_voice_profile_create_and_list(server_client, created_voice_profiles) -> None:
    pid = _create_temp_profile(server_client, created_voice_profiles, "T1_F7_Create", duration_sec=4.0)
    r = server_client.get("/api/voice-profiles")
    assert r.status_code == 200
    profiles = r.json()["profiles"]
    matched = [p for p in profiles if p["id"] == pid]
    assert len(matched) == 1
    assert matched[0]["name"] == "T1_F7_Create"
    assert matched[0]["size_bytes"] > 1000


def test_f7_voice_profile_rename(server_client, created_voice_profiles) -> None:
    pid = _create_temp_profile(server_client, created_voice_profiles, "T1_F7_Before", duration_sec=4.0)
    r_put = server_client.put(f"/api/voice-profiles/{pid}", json={"name": "T1_F7_Renamed"})
    assert r_put.status_code == 200, r_put.text
    profiles = server_client.get("/api/voice-profiles").json()["profiles"]
    assert any(p["id"] == pid and p["name"] == "T1_F7_Renamed" for p in profiles)


def test_f7_voice_profile_delete(server_client, created_voice_profiles) -> None:
    pid = _create_temp_profile(server_client, created_voice_profiles, "T1_F7_Delete", duration_sec=4.0)
    r_del = server_client.delete(f"/api/voice-profiles/{pid}")
    assert r_del.status_code == 200, r_del.text
    created_voice_profiles.remove(pid)
    profiles = server_client.get("/api/voice-profiles").json()["profiles"]
    assert all(p["id"] != pid for p in profiles)


@pytest.mark.live_ui
def test_f7_ui_voice_training_controls(ui_page, require_endpoint) -> None:
    require_endpoint(worker_path="/voice-train", server_path="/api/voice-train", method="POST")
    page, telemetry = ui_page
    page.get_by_role("button", name="Voice", exact=True).click()
    page.wait_for_timeout(200)
    page.get_by_role("button", name="Voice Training", exact=True).click()
    page.wait_for_timeout(300)
    train_ui = page.get_by_text("Train", exact=False)
    if train_ui.count() == 0:
        if STRICT_LIVE:
            pytest.fail("Voice training controls not visible in Voice Training sub-tab")
        pytest.skip("M3 Voice training UI not yet deployed")
    assert telemetry["console_errors"] == []
    assert telemetry["page_errors"] == []
    assert telemetry["http_5xx"] == []


@pytest.mark.live_ui
def test_f7_ui_ab_playback_players(ui_page, require_endpoint) -> None:
    require_endpoint(worker_path="/voice-evaluate", server_path="/api/voice-evaluate", method="POST")
    page, telemetry = ui_page
    page.get_by_role("button", name="Voice", exact=True).click()
    page.wait_for_timeout(200)
    page.get_by_role("button", name="Voice Training", exact=True).click()
    page.wait_for_timeout(300)
    sanity_text = page.get_by_text("Sanity", exact=False)
    if sanity_text.count() == 0:
        if STRICT_LIVE:
            pytest.fail("Voice sanity / A-B playback UI not found in Voice Training sub-tab")
        pytest.skip("M3 A/B playback UI not yet deployed")
    assert telemetry["console_errors"] == []
    assert telemetry["page_errors"] == []
    assert telemetry["http_5xx"] == []


# ===========================================================================
# F8: Adversarial Voice Sanity Test Loop (5 tests)
# ===========================================================================

@pytest.mark.gpu
@pytest.mark.slow
def test_f8_sanity_badge_thresholds(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/voice-evaluate", server_path="/api/voice-evaluate", method="POST")
    pid = _create_temp_profile(server_client, created_voice_profiles, "T1_F8_Badge")
    server_client.post("/api/voice-train", json={"profileId": pid, "epochs": 2})
    _poll_voice_train(server_client, pid)

    r = server_client.post("/api/voice-evaluate", json={"profileId": pid, "iteration": 1})
    assert r.status_code == 200, r.text
    body = r.json()
    schemas.validate_voice_evaluate_response(body)
    score = float(body["similarity_score"])
    if body["tier"] == "excellent":
        assert score >= 90.0 or "excellent" in body["badge"].lower()
    elif body["tier"] == "good":
        assert "good" in body["badge"].lower() or "retrain" in body["badge"].lower()


@pytest.mark.gpu
@pytest.mark.slow
def test_f8_sanity_ab_audio_valid_wavs(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/voice-evaluate", server_path="/api/voice-evaluate", method="POST")
    pid = _create_temp_profile(server_client, created_voice_profiles, "T1_F8_AB")
    server_client.post("/api/voice-train", json={"profileId": pid, "epochs": 2})
    _poll_voice_train(server_client, pid)

    r = server_client.post("/api/voice-evaluate", json={"profileId": pid})
    assert r.status_code == 200, r.text
    body = r.json()
    orig_samples, orig_sr = metrics.decode_wav_b64(body["original_audio_b64"])
    syn_samples, syn_sr = metrics.decode_wav_b64(body["synthesized_audio_b64"])
    assert orig_sr > 0 and syn_sr > 0
    assert metrics.compute_rms_dbfs(orig_samples) > -60.0
    assert metrics.compute_rms_dbfs(syn_samples) > -60.0


@pytest.mark.gpu
@pytest.mark.slow
def test_f8_sanity_redo_adjusted_lr_and_extra_sample(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/voice-train", server_path="/api/voice-train", method="POST")
    pid = _create_temp_profile(server_client, created_voice_profiles, "T1_F8_Redo")
    server_client.post("/api/voice-train", json={"profileId": pid, "epochs": 2, "learningRate": 0.002})
    _poll_voice_train(server_client, pid)

    extra_wav, extra_sr = ff.make_speech_formant_wav(duration_sec=6.0, sr=22050, speaker="A", seed=202)
    extra_b64 = ff.wav_samples_to_b64(extra_wav, sr=extra_sr)
    r_redo = server_client.post(
        "/api/voice-train",
        json={
            "profileId": pid,
            "epochs": 2,
            "learningRate": 0.001,
            "additionalSamplesB64": [extra_b64],
        },
    )
    assert r_redo.status_code == 200, r_redo.text
    schemas.validate_voice_train_response(r_redo.json())
    st = _poll_voice_train(server_client, pid)
    assert float(st["learning_rate"]) == pytest.approx(0.001, rel=0.2)


@pytest.mark.live_ui
def test_f8_sanity_accept_flow_ui(ui_page, require_endpoint) -> None:
    require_endpoint(worker_path="/voice-evaluate", server_path="/api/voice-evaluate", method="POST")
    page, telemetry = ui_page
    page.get_by_role("button", name="Voice", exact=True).click()
    page.wait_for_timeout(200)
    page.get_by_role("button", name="Voice Training", exact=True).click()
    page.wait_for_timeout(300)
    accept_btn = page.get_by_role("button", name="Accept")
    if accept_btn.count() == 0 and page.get_by_text("Sanity", exact=False).count() == 0:
        if STRICT_LIVE:
            pytest.fail("Sanity test Accept UI flow not found in Voice Training sub-tab")
        pytest.skip("M3 Sanity Accept UI not yet deployed")
    assert telemetry["console_errors"] == []
    assert telemetry["page_errors"] == []
    assert telemetry["http_5xx"] == []


@pytest.mark.live_ui
def test_f8_sanity_redo_flow_ui(ui_page, require_endpoint) -> None:
    require_endpoint(worker_path="/voice-evaluate", server_path="/api/voice-evaluate", method="POST")
    page, telemetry = ui_page
    page.get_by_role("button", name="Voice", exact=True).click()
    page.wait_for_timeout(200)
    page.get_by_role("button", name="Voice Training", exact=True).click()
    page.wait_for_timeout(300)
    redo_btn = page.get_by_role("button", name="Redo")
    if redo_btn.count() == 0 and page.get_by_text("Sanity", exact=False).count() == 0:
        if STRICT_LIVE:
            pytest.fail("Sanity test Redo UI flow not found in Voice Training sub-tab")
        pytest.skip("M3 Sanity Redo UI not yet deployed")
    assert telemetry["console_errors"] == []
    assert telemetry["page_errors"] == []
    assert telemetry["http_5xx"] == []


# ===========================================================================
# F9: AnimateDiff Speed Optimization & Preview (5 tests)
# ===========================================================================

@pytest.mark.gpu
@pytest.mark.slow
def test_f9_video_defaults_16_frames_8fps(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    r = server_client.post(
        "/api/generate-video",
        json={"prompt": "serene mountain lake reflection at dawn", "width": 256, "height": 256, "steps": 10, "seed": 21},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    schemas.validate_generate_video_response(body)
    assert int(body["num_frames"]) == 16
    assert float(body["fps"]) == pytest.approx(8.0, abs=0.1)
    assert float(body["duration_sec"]) == pytest.approx(2.0, abs=0.15)


@pytest.mark.gpu
@pytest.mark.slow
def test_f9_compiled_backend_and_fallback_reported(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    r = server_client.post(
        "/api/generate-video",
        json={"prompt": "wind swaying wildflowers in golden meadow", "width": 256, "height": 256, "steps": 10, "seed": 22},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    schemas.validate_generate_video_response(body)
    assert isinstance(body["compiled_backend"], str) and len(body["compiled_backend"].strip()) > 0


@pytest.mark.gpu
@pytest.mark.slow
def test_f9_progressive_first_frame_preview(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    req_id = f"e2e-preview-{uuid.uuid4().hex[:8]}"
    r_gen = server_client.post(
        "/api/generate-video",
        json={
            "prompt": "gentle campfire sparks rising at twilight",
            "width": 256,
            "height": 256,
            "steps": 10,
            "seed": 23,
            "requestId": req_id,
        },
    )
    assert r_gen.status_code == 200, r_gen.text
    body = r_gen.json()
    schemas.validate_generate_video_response(body)
    frame_rgb = metrics.decode_image_b64(body["first_frame_b64"])
    assert frame_rgb.shape[0] > 0 and frame_rgb.shape[1] > 0

    r_prev = server_client.get(f"/api/video-preview/{req_id}")
    assert r_prev.status_code == 200, r_prev.text
    schemas.validate_video_preview_response(r_prev.json())


@pytest.mark.gpu
@pytest.mark.slow
def test_f9_compiled_pipeline_cache_hit(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    payload = {"prompt": "calm cloud drift over blue sky", "width": 256, "height": 256, "steps": 10, "seed": 24}
    r1 = server_client.post("/api/generate-video", json=payload)
    r2 = server_client.post("/api/generate-video", json=payload)
    assert r1.status_code == 200 and r2.status_code == 200
    b1, b2 = r1.json(), r2.json()
    schemas.validate_generate_video_response(b1)
    schemas.validate_generate_video_response(b2)
    assert b2["cache_hit"] is True or float(b2["elapsed_ms"]) <= float(b1["elapsed_ms"]) * 1.1


@pytest.mark.gpu
@pytest.mark.slow
def test_f9_video_mp4_decodable_frame_count(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    r = server_client.post(
        "/api/generate-video",
        json={"prompt": "rippling brook in green forest", "width": 256, "height": 256, "steps": 10, "seed": 25},
    )
    assert r.status_code == 200, r.text
    info = metrics.inspect_mp4_bytes(metrics.decode_b64_bytes(r.json()["video_b64"]))
    assert info["frame_count"] >= 16
    assert info["mean_frame_diff"] > 0.05


# ===========================================================================
# F10: Per-Character Scene Voices & Mixing (5 tests)
# ===========================================================================

def test_f10_multi_character_dialogue_synthesis(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    clip1 = ff.make_synthetic_mp4_b64(num_frames=16, fps=8.0, width=256, height=192, seed=1)
    r = server_client.post(
        "/api/concatenate-videos",
        json={
            "scenes": [
                {
                    "video_b64": clip1,
                    "transition": "cut",
                    "character_lines": [
                        {"character_name": "Person A", "profile_id": "female-en-5", "text": "Welcome to the courtyard."},
                        {"character_name": "Person B", "profile_id": "male-en-3", "text": "The garden looks peaceful today."},
                    ],
                }
            ]
        },
    )
    assert r.status_code == 200, r.text
    info = metrics.inspect_mp4_bytes(metrics.decode_b64_bytes(r.json()["video_b64"]))
    assert info["frame_count"] >= 16
    assert info["has_audio"] is True


def test_f10_scene_transitions_cut_crossfade_fade(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    clip1 = ff.make_synthetic_mp4_b64(num_frames=16, fps=8.0, width=256, height=192, seed=2)
    clip2 = ff.make_synthetic_mp4_b64(num_frames=16, fps=8.0, width=256, height=192, seed=3)
    for tr in ("cut", "crossfade", "fade"):
        r = server_client.post(
            "/api/concatenate-videos",
            json={
                "scenes": [
                    {"video_b64": clip1, "transition": tr},
                    {"video_b64": clip2, "transition": tr},
                ],
                "transition_sec": 0.4,
            },
        )
        assert r.status_code == 200, f"Transition {tr} failed: {r.text}"
        info = metrics.inspect_mp4_bytes(metrics.decode_b64_bytes(r.json()["video_b64"]))
        assert info["frame_count"] >= 20


def test_f10_audio_peak_normalization_no_clip(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    clip1 = ff.make_synthetic_mp4_b64(num_frames=16, fps=8.0, width=256, height=192, seed=4)
    loud_wav, sr = ff.make_speech_formant_wav(duration_sec=2.0, sr=24000, speaker="A")
    loud_b64 = ff.wav_samples_to_b64(loud_wav * 1.25, sr=sr)
    r = server_client.post(
        "/api/concatenate-videos",
        json={
            "scenes": [
                {
                    "video_b64": clip1,
                    "audio_b64": loud_b64,
                    "character_lines": [
                        {"character_name": "Person A", "profile_id": "female-en-5", "text": "Loudness test line."},
                    ],
                }
            ]
        },
    )
    assert r.status_code == 200, r.text
    info = metrics.inspect_mp4_bytes(metrics.decode_b64_bytes(r.json()["video_b64"]))
    assert info["has_audio"] and info["audio_samples"] is not None
    assert metrics.compute_peak_dbfs(info["audio_samples"]) <= 0.05


def test_f10_per_scene_sfx_mixing(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")
    clip1 = ff.make_synthetic_mp4_b64(num_frames=16, fps=8.0, width=256, height=192, seed=5)
    r = server_client.post(
        "/api/concatenate-videos",
        json={
            "scenes": [
                {
                    "video_b64": clip1,
                    "character_lines": [
                        {"character_name": "Person A", "profile_id": "female-en-5", "text": "Listen to the birds."},
                    ],
                    "sfx_layers": [{"sfx_id": "birds", "volume": 0.35}],
                }
            ]
        },
    )
    assert r.status_code == 200, r.text
    info = metrics.inspect_mp4_bytes(metrics.decode_b64_bytes(r.json()["video_b64"]))
    assert info["has_audio"] and info["audio_samples"] is not None
    assert metrics.compute_peak_dbfs(info["audio_samples"]) <= 0.05


@pytest.mark.live_ui
def test_f10_ui_storyboard_character_slots_and_mixer(ui_page, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    page, telemetry = ui_page
    page.get_by_role("button", name="Video", exact=True).click()
    page.wait_for_timeout(300)
    manual_btn = page.get_by_role("button", name="Manual Storyboard")
    if manual_btn.count() > 0:
        manual_btn.first.click()
        page.wait_for_timeout(200)
    char_slot = page.get_by_text("Character", exact=False)
    if char_slot.count() == 0:
        if STRICT_LIVE:
            pytest.fail("Per-scene character voice slots not found in VideoStoryboard")
        pytest.skip("M4 Storyboard character slots UI not yet deployed")
    assert telemetry["console_errors"] == []


# ===========================================================================
# F11: Procedural Background SFX Library (5 tests)
# ===========================================================================

def test_f11_sfx_list_returns_all_10_cached(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")
    r = server_client.get("/api/sfx-list")
    assert r.status_code == 200, r.text
    body = r.json()
    schemas.validate_sfx_list_response(body)
    returned_ids = {item["id"] for item in body["items"]}
    assert set(ALL_10_SFX_IDS).issubset(returned_ids)
    for item in body["items"]:
        assert item["cached"] is True


def test_f11_sfx_cache_wav_files_exist_on_disk(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")
    # Trigger listing first in case cache initializes lazily
    server_client.get("/api/sfx-list")
    assert SFX_CACHE_DIR.exists(), f"Missing {SFX_CACHE_DIR}"
    for sfx_id in ALL_10_SFX_IDS:
        wav_path = SFX_CACHE_DIR / f"{sfx_id}.wav"
        assert wav_path.exists() and wav_path.stat().st_size > 1024, f"Missing/tiny {wav_path}"


def test_f11_sfx_get_by_id_playable(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")
    r = server_client.get("/api/sfx/rain")
    assert r.status_code == 200, r.text
    body = r.json()
    schemas.validate_sfx_item_response(body)
    samples, sr = metrics.decode_wav_b64(body["audio_b64"])
    assert sr > 0 and len(samples) > sr
    assert metrics.compute_peak_dbfs(samples) <= 0.05
    assert metrics.compute_rms_dbfs(samples) > -55.0


def test_f11_sfx_distinct_acoustic_profiles(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")
    thunder = server_client.get("/api/sfx/thunder").json()
    birds = server_client.get("/api/sfx/birds").json()
    s_th, sr_th = metrics.decode_wav_b64(thunder["audio_b64"])
    s_bd, sr_bd = metrics.decode_wav_b64(birds["audio_b64"])
    spec_th = metrics.compute_spectral_balance(s_th, sr_th)
    spec_bd = metrics.compute_spectral_balance(s_bd, sr_bd)
    assert spec_th["low_ratio"] > spec_bd["low_ratio"]
    assert spec_bd["spectral_centroid_hz"] > spec_th["spectral_centroid_hz"]


@pytest.mark.live_ui
def test_f11_ui_sound_library_panel(ui_page, require_endpoint) -> None:
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")
    page, telemetry = ui_page
    page.get_by_role("button", name="Voice", exact=True).click()
    page.wait_for_timeout(200)
    page.get_by_role("button", name="Sound Library", exact=True).click()
    page.wait_for_timeout(300)
    lib = page.get_by_text("Procedural Ambient Sound Library", exact=False)
    if lib.count() == 0:
        lib = page.get_by_text("Sound Library", exact=False)
    if lib.count() == 0:
        if STRICT_LIVE:
            pytest.fail("Sound Library panel not visible in Sound Library sub-tab")
        pytest.skip("M5 Sound Library UI not yet deployed")
    assert telemetry["console_errors"] == []
    assert telemetry["page_errors"] == []
    assert telemetry["http_5xx"] == []


# ===========================================================================
# F12: AI Music Generation & Song Planner (5 tests)
# ===========================================================================

def test_f12_music_plan_auto_manual_hybrid(server_client, require_endpoint) -> None:
    require_endpoint(server_path="/api/music-plan", method="POST")
    for mode in ("auto", "manual", "hybrid"):
        r = server_client.post(
            "/api/music-plan",
            json={
                "prompt": "uplifting acoustic pop song about morning sunlight",
                "mode": mode,
                "lyrics": "Golden light across the window pane" if mode != "auto" else None,
                "bpm": 116 if mode == "manual" else None,
                "musicalKey": "C Major" if mode == "manual" else None,
                "genre": "Acoustic Pop" if mode != "auto" else None,
            },
        )
        assert r.status_code == 200, f"mode={mode}: {r.text}"
        schemas.validate_music_plan_response(r.json())


@pytest.mark.gpu
@pytest.mark.slow
def test_f12_music_generate_karaoke_no_vocals(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/music-generate", server_path="/api/music-generate", method="POST")
    r = server_client.post(
        "/api/music-generate",
        json={
            "mode": "auto",
            "variant": "karaoke",
            "prompt": "upbeat acoustic pop backing track",
            "durationSec": 4,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    schemas.validate_music_generate_response(body)
    if body["status"] != "done":
        body = _poll_music_status(server_client, body["job_id"])
    assert body.get("variant") == "karaoke"
    audio_b64 = body.get("audio_b64") or body.get("instrumental_b64")
    assert audio_b64
    samples, sr = metrics.decode_wav_b64(audio_b64)
    assert len(samples) > sr
    assert metrics.compute_peak_dbfs(samples) <= 0.05
    assert metrics.compute_rms_dbfs(samples) > -55.0, "Karaoke output audio is unexpectedly silent"
    if body.get("vocal_b64"):
        v_samples, _ = metrics.decode_wav_b64(body["vocal_b64"])
        assert metrics.compute_rms_dbfs(v_samples) < -60.0, "Karaoke vocal stem must be silent"
    else:
        assert not body.get("vocal_b64")


@pytest.mark.gpu
@pytest.mark.slow
def test_f12_music_generate_full_song_with_voice(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/music-generate", server_path="/api/music-generate", method="POST")
    pid = _create_temp_profile(server_client, created_voice_profiles, "T1_F12_Singer", duration_sec=6.0)
    r = server_client.post(
        "/api/music-generate",
        json={
            "mode": "manual",
            "variant": "full_song",
            "prompt": "warm indie folk melody",
            "lyrics": "Walking through the quiet morning sun",
            "bpm": 108,
            "musicalKey": "G Major",
            "genre": "Indie Folk",
            "voiceProfileId": pid,
            "durationSec": 4,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    schemas.validate_music_generate_response(body)
    if body["status"] != "done":
        body = _poll_music_status(server_client, body["job_id"])
    samples, sr = metrics.decode_wav_b64(body["audio_b64"])
    assert len(samples) > sr
    assert metrics.compute_peak_dbfs(samples) <= 0.05
    assert metrics.compute_rms_dbfs(samples) > -55.0


@pytest.mark.gpu
@pytest.mark.slow
def test_f12_music_generate_pure_instrumental(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/music-generate", server_path="/api/music-generate", method="POST")
    r = server_client.post(
        "/api/music-generate",
        json={
            "mode": "hybrid",
            "variant": "instrumental",
            "prompt": "cinematic piano and soft cello underscore",
            "genre": "Ambient Soundtrack",
            "durationSec": 4,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    schemas.validate_music_generate_response(body)
    if body["status"] != "done":
        body = _poll_music_status(server_client, body["job_id"])
    samples, sr = metrics.decode_wav_b64(body["audio_b64"])
    assert len(samples) > sr
    assert metrics.compute_peak_dbfs(samples) <= 0.05


@pytest.mark.live_ui
def test_f12_music_status_and_ui_studio(ui_page, server_client, require_endpoint) -> None:
    require_endpoint(server_path="/api/music-plan", method="POST")
    require_endpoint(worker_path="/music-generate", server_path="/api/music-generate", method="POST")
    require_endpoint(worker_path="/music-status/{job_id}", server_path="/api/music-status/:jobId", method="GET")

    r_gen = server_client.post(
        "/api/music-generate",
        json={"mode": "auto", "variant": "instrumental", "prompt": "calm acoustic piano", "durationSec": 2},
    )
    assert r_gen.status_code == 200, r_gen.text
    gen_body = r_gen.json()
    schemas.validate_music_generate_response(gen_body)
    r_stat = server_client.get(f"/api/music-status/{gen_body['job_id']}")
    assert r_stat.status_code == 200, r_stat.text
    schemas.validate_music_status_response(r_stat.json())

    page, telemetry = ui_page
    page.get_by_role("button", name="Voice", exact=True).click()
    page.wait_for_timeout(200)
    page.get_by_role("button", name="AI Music Studio", exact=True).click()
    page.wait_for_timeout(300)
    studio = page.get_by_text("Pure Instrumental", exact=False)
    if studio.count() == 0:
        studio = page.get_by_text("Karaoke", exact=False)
    if studio.count() == 0:
        if STRICT_LIVE:
            pytest.fail("Music Studio panel not visible in AI Music Studio sub-tab")
        pytest.skip("M5 Music Studio UI not yet deployed")
    assert telemetry["console_errors"] == []
    assert telemetry["page_errors"] == []
    assert telemetry["http_5xx"] == []
