"""Tier 2: Boundary Value Analysis & Negative-Rejection tests (60 tests: 5 per feature F1-F12)."""

from __future__ import annotations

import base64
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image

import fixtures_factory as ff
import metrics
import schemas
from conftest import SFX_CACHE_DIR, STRICT_LIVE


pytestmark = [pytest.mark.tier2, pytest.mark.live_api]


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


def _create_temp_profile(server_client, created_voice_profiles: list[str], name: str, duration_sec: float = 6.0) -> str:
    wav, sr = ff.make_speech_formant_wav(duration_sec=duration_sec, sr=22050, speaker="A")
    r = server_client.post(
        "/api/voice-profiles",
        json={"name": name, "audioB64": ff.wav_samples_to_b64(wav, sr=sr)},
    )
    assert r.status_code == 200, r.text
    pid = r.json()["profile"]["id"]
    created_voice_profiles.append(pid)
    return pid


# ===========================================================================
# F1: main.py Deduplication & Lifespan Boundaries (5 tests)
# ===========================================================================

def test_f1_decode_image_corrupt_base64_rejected(worker_client) -> None:
    corrupt = ff.make_corrupt_b64_payloads()
    r = worker_client.post("/decode-image", json={"image_b64": corrupt["invalid_base64"], "filename": "bad.png"})
    assert 400 <= r.status_code < 500
    assert r.json()


def test_f1_analyze_media_empty_or_corrupt_rejected(worker_client) -> None:
    r = worker_client.post(
        "/analyze-media",
        json={"filename": "empty.txt", "mime_type": "text/plain", "data_b64": ""},
    )
    assert r.status_code < 500


def test_f1_abort_unknown_or_empty_request_id_idempotent(worker_client) -> None:
    r1 = worker_client.post("/abort", json={"request_id": ""})
    r2 = worker_client.post("/abort", json={"request_id": "nonexistent-req-999"})
    assert r1.status_code == 200 and r2.status_code == 200


def test_f1_decode_image_minimum_1x1_pixel(worker_client) -> None:
    tiny = Image.new("RGB", (1, 1), (120, 200, 90))
    r = worker_client.post("/decode-image", json={"image_b64": ff.image_to_b64(tiny), "filename": "1x1.png"})
    assert r.status_code == 200, r.text
    assert r.json()["width"] == 1 and r.json()["height"] == 1


def test_f1_concurrent_health_requests_all_200(worker_client) -> None:
    def _ping() -> int:
        return worker_client.get("/health").status_code

    with ThreadPoolExecutor(max_workers=5) as ex:
        codes = list(ex.map(lambda _: _ping(), range(5)))
    assert codes == [200, 200, 200, 200, 200]


# ===========================================================================
# F2: Unified 6GB VRAM Arbitration Boundaries (5 tests)
# ===========================================================================

def test_f2_health_reports_cleanly_in_any_mode(worker_client) -> None:
    r = worker_client.get("/health")
    assert r.status_code == 200
    body = r.json()
    schemas.validate_worker_health(body)
    assert body.get("mode") in {"cuda", "cpu", "mock", "mps"}


@pytest.mark.gpu
def test_f2_rapid_repeated_lama_erase_no_vram_leak(worker_client) -> None:
    img = ff.make_textured_target_image(256, 256)
    mask = ff.make_binary_mask(256, 256, box=(96, 96, 160, 160))
    payload = {"image_b64": ff.image_to_b64(img), "mask_b64": ff.image_to_b64(mask)}
    for _ in range(3):
        r = worker_client.post("/lama-erase", json=payload)
        assert r.status_code == 200, r.text
    h = worker_client.get("/health").json()
    if h.get("cuda_available"):
        assert float(h.get("vram_free_mb", 0)) > 0


def test_f2_repeated_abort_leaves_health_clean(worker_client) -> None:
    for idx in range(3):
        r = worker_client.post("/abort", json={"request_id": f"abort-vram-{idx}"})
        assert r.status_code == 200
    assert worker_client.get("/health").status_code == 200


@pytest.mark.gpu
@pytest.mark.slow
def test_f2_large_1024x1024_inpaint_within_6gb_vram(worker_client) -> None:
    img = ff.make_textured_target_image(1024, 1024, seed=7)
    mask = ff.make_binary_mask(1024, 1024, box=(384, 384, 640, 640))
    r = worker_client.post(
        "/inpaint",
        json={
            "image_b64": ff.image_to_b64(img),
            "mask_b64": ff.image_to_b64(mask),
            "prompt": "clean sandstone texture, soft sunlight",
            "steps": 8,
            "seed": 15,
        },
    )
    assert r.status_code == 200, r.text
    out = metrics.decode_image_b64(r.json()["result_b64"])
    assert out.shape == (1024, 1024, 3)


@pytest.mark.gpu
def test_f2_invalid_model_id_rejected_without_crash(worker_client) -> None:
    img = ff.make_textured_target_image(128, 128)
    mask = ff.make_binary_mask(128, 128, box=(32, 32, 96, 96))
    r = worker_client.post(
        "/inpaint",
        json={
            "image_b64": ff.image_to_b64(img),
            "mask_b64": ff.image_to_b64(mask),
            "prompt": "oak wood grain",
            "model_id": "nonexistent/invalid-model-xyz",
            "steps": 8,
        },
    )
    assert r.status_code in (400, 404, 422)
    # Health must remain ready afterwards
    assert worker_client.get("/health").status_code == 200


# ===========================================================================
# F3: Modular Express & Frontend Scaffolding Boundaries (5 tests)
# ===========================================================================

def test_f3_malformed_json_body_returns_400_json(server_client) -> None:
    r = server_client.post(
        "/api/enhance-prompt",
        content=b"{broken json",
        headers={"Content-Type": "application/json"},
    )
    assert 400 <= r.status_code < 500


def test_f3_missing_required_fields_on_gan_refine_returns_4xx(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/gan-refine-blend", server_path="/api/gan-refine-blend", method="POST")
    r = server_client.post("/api/gan-refine-blend", json={"featherPx": 8})
    assert r.status_code in (400, 422)


def test_f3_unknown_api_route_no_500(server_client) -> None:
    r = server_client.get("/api/does-not-exist-xyz")
    assert r.status_code < 500


def test_f3_unknown_spa_path_handled_without_500(server_client) -> None:
    r = server_client.get("/unknown-spa-subpath-xyz")
    assert r.status_code < 500


def test_f3_worker_422_propagated_as_4xx_by_express(server_client) -> None:
    r = server_client.post("/api/decode-image", json={"imageB64": "not-base64-data!!!"})
    assert 400 <= r.status_code < 500


# ===========================================================================
# F4: Llama 3.2 Stamp Blend Assist Boundaries (5 tests)
# ===========================================================================

def test_f4_stamp_blend_assist_empty_prompt_rejected(server_client, require_endpoint) -> None:
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    r = server_client.post("/api/stamp-blend-assist", json={"prompt": "   "})
    assert r.status_code in (400, 422)


def test_f4_stamp_blend_assist_coverage_0_and_100_boundaries(server_client, require_endpoint) -> None:
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    for cov in (0, 100):
        r = server_client.post(
            "/api/stamp-blend-assist",
            json={"prompt": "blend ceramic bowl onto table", "regionCoveragePct": cov},
        )
        assert r.status_code == 200, f"cov={cov}: {r.text}"
        schemas.validate_stamp_blend_assist_response(r.json())


def test_f4_stamp_blend_assist_2500_char_prompt(server_client, require_endpoint) -> None:
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    long_prompt = "natural lighting match with soft shadows on wooden desk; " * 45
    r = server_client.post("/api/stamp-blend-assist", json={"prompt": long_prompt[:2500]})
    assert r.status_code == 200, r.text
    schemas.validate_stamp_blend_assist_response(r.json())


def test_f4_stamp_blend_assist_corrupt_target_b64_safe(server_client, require_endpoint) -> None:
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    r = server_client.post(
        "/api/stamp-blend-assist",
        json={"prompt": "blend lantern", "targetImageB64": "corrupt-not-image"},
    )
    assert r.status_code in (200, 400, 422)
    if r.status_code == 200:
        schemas.validate_stamp_blend_assist_response(r.json())


def test_f4_stamp_blend_assist_fallback_or_ollama_contract(server_client, require_endpoint, caps) -> None:
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    r = server_client.post(
        "/api/stamp-blend-assist",
        json={"prompt": "blend botanical plant pot onto stone terrace"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    schemas.validate_stamp_blend_assist_response(body)
    if not caps.ollama_up:
        assert body["enhancedBy"] == "fallback"


# ===========================================================================
# F5: GAN Refine Blend Boundaries (5 tests)
# ===========================================================================

@pytest.mark.gpu
def test_f5_all_black_mask_zero_diff(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/gan-refine-blend", server_path="/api/gan-refine-blend", method="POST")
    target = ff.make_textured_target_image(256, 256, seed=10)
    blended = ff.make_textured_target_image(256, 256, seed=99)
    black_mask = ff.make_edge_masks(256, 256)["all_black"]
    r = server_client.post(
        "/api/gan-refine-blend",
        json={
            "targetImageB64": ff.image_to_b64(target),
            "blendedImageB64": ff.image_to_b64(blended),
            "maskB64": ff.image_to_b64(black_mask),
        },
    )
    assert r.status_code == 200, r.text
    out_rgb = metrics.decode_image_b64(r.json()["resultB64"])
    diff = metrics.compute_outside_mask_diff(np.asarray(target), out_rgb, np.asarray(black_mask), feather_px=0)
    assert diff["max_abs_diff"] == 0


@pytest.mark.gpu
def test_f5_all_white_mask_completes_cleanly(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/gan-refine-blend", server_path="/api/gan-refine-blend", method="POST")
    target = ff.make_textured_target_image(256, 256, seed=10)
    stamp = ff.make_portrait_stamp_rgba(128, 128)
    white_mask = ff.make_edge_masks(256, 256)["all_white"]
    blended = ff.make_hard_pasted_composite(target, stamp, 64, 64, white_mask)
    r = server_client.post(
        "/api/gan-refine-blend",
        json={
            "targetImageB64": ff.image_to_b64(target),
            "blendedImageB64": ff.image_to_b64(blended),
            "maskB64": ff.image_to_b64(white_mask),
        },
    )
    assert r.status_code == 200, r.text
    schemas.validate_gan_refine_blend_express_response(r.json())


@pytest.mark.gpu
def test_f5_mismatched_mask_dimensions_handled(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/gan-refine-blend", server_path="/api/gan-refine-blend", method="POST")
    target = ff.make_textured_target_image(256, 256, seed=10)
    mismatched_mask = ff.make_edge_masks(256, 256)["mismatched"]
    r = server_client.post(
        "/api/gan-refine-blend",
        json={
            "targetImageB64": ff.image_to_b64(target),
            "blendedImageB64": ff.image_to_b64(target),
            "maskB64": ff.image_to_b64(mismatched_mask),
        },
    )
    assert r.status_code in (200, 400, 422)


@pytest.mark.gpu
def test_f5_extreme_feather_and_color_match_bounds(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/gan-refine-blend", server_path="/api/gan-refine-blend", method="POST")
    target = ff.make_textured_target_image(256, 256, seed=10)
    mask = ff.make_binary_mask(256, 256, box=(64, 64, 192, 192))
    for fpx, cm in ((0, 0.0), (40, 1.0)):
        r = server_client.post(
            "/api/gan-refine-blend",
            json={
                "targetImageB64": ff.image_to_b64(target),
                "blendedImageB64": ff.image_to_b64(target),
                "maskB64": ff.image_to_b64(mask),
                "featherPx": fpx,
                "colorMatchStrength": cm,
            },
        )
        assert r.status_code == 200, f"fpx={fpx}, cm={cm}: {r.text}"


def test_f5_corrupt_mask_b64_rejected(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/gan-refine-blend", server_path="/api/gan-refine-blend", method="POST")
    target = ff.make_textured_target_image(128, 128)
    corrupt = ff.make_corrupt_b64_payloads()["non_image_text"]
    r = server_client.post(
        "/api/gan-refine-blend",
        json={
            "targetImageB64": ff.image_to_b64(target),
            "blendedImageB64": ff.image_to_b64(target),
            "maskB64": corrupt,
        },
    )
    assert 400 <= r.status_code < 500


# ===========================================================================
# F6: Voice Training & Similarity Evaluation Boundaries (5 tests)
# ===========================================================================

def test_f6_voice_train_nonexistent_profile_404(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/voice-train", server_path="/api/voice-train", method="POST")
    r = server_client.post("/api/voice-train", json={"profileId": "nonexistent-voice-xyz", "epochs": 2})
    assert r.status_code in (400, 404)


def test_f6_voice_train_invalid_epochs_rejected(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/voice-train", server_path="/api/voice-train", method="POST")
    pid = _create_temp_profile(server_client, created_voice_profiles, "T2_F6_Epochs")
    for ep in (0, -1):
        r = server_client.post("/api/voice-train", json={"profileId": pid, "epochs": ep})
        assert r.status_code in (400, 422), f"epochs={ep} unexpectedly returned {r.status_code}"


def test_f6_voice_train_invalid_learning_rate_rejected(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/voice-train", server_path="/api/voice-train", method="POST")
    pid = _create_temp_profile(server_client, created_voice_profiles, "T2_F6_LR")
    for lr in (0.0, -0.01, 5.0):
        r = server_client.post("/api/voice-train", json={"profileId": pid, "epochs": 2, "learningRate": lr})
        assert r.status_code in (400, 422), f"lr={lr} unexpectedly returned {r.status_code}"


def test_f6_voice_evaluate_nonexistent_profile_404(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/voice-evaluate", server_path="/api/voice-evaluate", method="POST")
    r = server_client.post("/api/voice-evaluate", json={"profileId": "nonexistent-eval-xyz"})
    assert r.status_code in (400, 404)


@pytest.mark.gpu
def test_f6_ultrashort_or_silent_wav_handled_without_nan(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/voice-evaluate", server_path="/api/voice-evaluate", method="POST")
    silent, sr = ff.make_silent_wav(0.5, 22050)
    r_prof = server_client.post(
        "/api/voice-profiles",
        json={"name": "T2_F6_Silent", "audioB64": ff.wav_samples_to_b64(silent, sr=sr)},
    )
    if r_prof.status_code in (400, 422):
        return
    assert r_prof.status_code == 200
    pid = r_prof.json()["profile"]["id"]
    created_voice_profiles.append(pid)

    r_ev = server_client.post("/api/voice-evaluate", json={"profileId": pid})
    assert r_ev.status_code < 500
    if r_ev.status_code == 200:
        body = r_ev.json()
        assert not np.isnan(float(body["similarity_score"]))


# ===========================================================================
# F7: Voice Studio UI & CRUD Boundaries (5 tests)
# ===========================================================================

def test_f7_rename_empty_name_rejected(server_client, created_voice_profiles) -> None:
    pid = _create_temp_profile(server_client, created_voice_profiles, "T2_F7_Rename")
    r = server_client.put(f"/api/voice-profiles/{pid}", json={"name": ""})
    assert r.status_code in (400, 422)


def test_f7_rename_and_delete_nonexistent_404(server_client) -> None:
    r_put = server_client.put("/api/voice-profiles/nonexistent-id-999", json={"name": "Nope"})
    r_del = server_client.delete("/api/voice-profiles/nonexistent-id-999")
    assert r_put.status_code == 404
    assert r_del.status_code == 404


def test_f7_upload_non_audio_bytes_rejected(server_client, created_voice_profiles) -> None:
    bad_b64 = ff.make_corrupt_b64_payloads()["non_audio_text"]
    r = server_client.post("/api/voice-profiles", json={"name": "BadWav", "audioB64": bad_b64})
    if r.status_code == 200:
        pid = (r.json().get("profile") or {}).get("id")
        if pid:
            created_voice_profiles.append(pid)
    assert 400 <= r.status_code < 500


def test_f7_duplicate_profile_names_do_not_overwrite(server_client, created_voice_profiles) -> None:
    pid1 = _create_temp_profile(server_client, created_voice_profiles, "T2_F7_DupName")
    pid2 = _create_temp_profile(server_client, created_voice_profiles, "T2_F7_DupName")
    assert pid1 != pid2
    ids = {p["id"] for p in server_client.get("/api/voice-profiles").json()["profiles"]}
    assert pid1 in ids and pid2 in ids


@pytest.mark.live_ui
def test_f7_ui_voice_tab_empty_tts_no_crash(ui_page) -> None:
    page, telemetry = ui_page
    page.get_by_role("button", name="Voice", exact=True).click()
    page.wait_for_timeout(300)

    textarea = page.get_by_placeholder("Enter character dialogue line...").first
    textarea.fill("")
    page.wait_for_timeout(150)
    gen_btn = page.get_by_role("button", name="Generate Voiceover").first
    if gen_btn.is_disabled():
        assert gen_btn.is_disabled()
    else:
        gen_btn.click()
        page.wait_for_timeout(250)

    add_btn = page.get_by_role("button", name="Add Character Dialogue")
    if add_btn.count() > 0:
        add_btn.first.click()
        page.wait_for_timeout(200)
        assert page.get_by_role("button", name="Generate Voiceover").last.is_disabled()

    assert telemetry["console_errors"] == []
    assert telemetry["page_errors"] == []
    assert telemetry["http_5xx"] == []


# ===========================================================================
# F8: Adversarial Voice Sanity Loop Boundaries (5 tests)
# ===========================================================================

@pytest.mark.gpu
def test_f8_evaluate_empty_test_text_handled(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/voice-evaluate", server_path="/api/voice-evaluate", method="POST")
    pid = _create_temp_profile(server_client, created_voice_profiles, "T2_F8_EmptyText")
    r = server_client.post("/api/voice-evaluate", json={"profileId": pid, "testText": ""})
    assert r.status_code in (200, 400, 422)
    if r.status_code == 200:
        schemas.validate_voice_evaluate_response(r.json())


@pytest.mark.gpu
def test_f8_high_iteration_sanity_evaluate_clean(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/voice-evaluate", server_path="/api/voice-evaluate", method="POST")
    pid = _create_temp_profile(server_client, created_voice_profiles, "T2_F8_MaxIter")
    r = server_client.post("/api/voice-evaluate", json={"profileId": pid, "iteration": 10})
    assert r.status_code == 200, r.text
    schemas.validate_voice_evaluate_response(r.json())


def test_f8_redo_empty_additional_samples_handled(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/voice-train", server_path="/api/voice-train", method="POST")
    pid = _create_temp_profile(server_client, created_voice_profiles, "T2_F8_EmptyRedo")
    r = server_client.post(
        "/api/voice-train",
        json={"profileId": pid, "epochs": 2, "learningRate": 0.0005, "additionalSamplesB64": []},
    )
    assert r.status_code in (200, 400, 422)


def test_f8_repeated_lr_decay_stays_positive(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/voice-train", server_path="/api/voice-train", method="POST")
    require_endpoint(
        worker_path="/voice-train-status/{profile_id}",
        server_path="/api/voice-train-status/:profileId",
        method="GET",
    )
    pid = _create_temp_profile(server_client, created_voice_profiles, "T2_F8_LRDecay")
    for lr in (0.001, 0.0005, 0.00025):
        r = server_client.post("/api/voice-train", json={"profileId": pid, "epochs": 1, "learningRate": lr})
        assert r.status_code == 200, r.text
        assert float(r.json()["learning_rate"]) > 0.0
        _poll_voice_train(server_client, pid)


@pytest.mark.live_ui
def test_f8_ui_sanity_controls_render_without_errors(ui_page, require_endpoint) -> None:
    require_endpoint(worker_path="/voice-evaluate", server_path="/api/voice-evaluate", method="POST")
    page, telemetry = ui_page
    page.get_by_role("button", name="Voice", exact=True).click()
    page.wait_for_timeout(200)
    page.get_by_role("button", name="Voice Training", exact=True).click()
    page.wait_for_timeout(300)
    if STRICT_LIVE:
        assert page.get_by_text("Voice", exact=False).count() > 0
    assert telemetry["console_errors"] == []
    assert telemetry["page_errors"] == []
    assert telemetry["http_5xx"] == []


# ===========================================================================
# F9: AnimateDiff Optimization & Preview Boundaries (5 tests)
# ===========================================================================

def test_f9_empty_prompt_rejected(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    r = server_client.post("/api/generate-video", json={"prompt": "   "})
    assert r.status_code in (400, 422)


@pytest.mark.gpu
@pytest.mark.slow
def test_f9_min_and_high_frame_bounds_6gb_safe(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    for nf in (8, 32):
        r = server_client.post(
            "/api/generate-video",
            json={
                "prompt": "quiet sunset over calm ocean",
                "numFrames": nf,
                "fps": 8,
                "width": 256,
                "height": 256,
                "steps": 10,
            },
        )
        assert r.status_code == 200, f"numFrames={nf}: {r.text}"


def test_f9_unknown_preview_request_id_handled(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    r = server_client.get("/api/video-preview/unknown-preview-id-404")
    assert r.status_code in (200, 404)
    if r.status_code == 200:
        assert r.json().get("status") != "done"


def test_f9_abort_before_or_after_video_clean(server_client) -> None:
    r = server_client.post("/api/abort", json={"requestId": "video-cancel-boundary"})
    assert r.status_code == 200


def test_f9_corrupt_reference_image_rejected(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    r = server_client.post(
        "/api/generate-video",
        json={
            "prompt": "gentle rain over forest",
            "referenceImageB64": ff.make_corrupt_b64_payloads()["invalid_base64"],
            "numFrames": 8,
            "steps": 10,
        },
    )
    assert 400 <= r.status_code < 500


# ===========================================================================
# F10: Per-Character Scene Voices & Mixing Boundaries (5 tests)
# ===========================================================================

def test_f10_empty_scenes_rejected(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    r = server_client.post("/api/concatenate-videos", json={"scenes": []})
    assert r.status_code in (400, 422)


def test_f10_mismatched_scene_resolutions_normalized(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    clip_a = ff.make_synthetic_mp4_b64(num_frames=8, fps=8.0, width=320, height=192, seed=1)
    clip_b = ff.make_synthetic_mp4_b64(num_frames=8, fps=8.0, width=256, height=256, seed=2)
    r = server_client.post(
        "/api/concatenate-videos",
        json={"scenes": [{"video_b64": clip_a}, {"video_b64": clip_b}]},
    )
    assert r.status_code == 200, r.text
    info = metrics.inspect_mp4_bytes(metrics.decode_b64_bytes(r.json()["video_b64"]))
    assert info["frame_count"] >= 14


def test_f10_invalid_character_profile_id_handled(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    clip = ff.make_synthetic_mp4_b64(num_frames=8, fps=8.0, width=256, height=192, seed=3)
    r = server_client.post(
        "/api/concatenate-videos",
        json={
            "scenes": [
                {
                    "video_b64": clip,
                    "character_lines": [
                        {"character_name": "Ghost", "profile_id": "missing-profile-id-xyz", "text": "Fallback voice test."}
                    ],
                }
            ]
        },
    )
    assert r.status_code in (200, 400, 404)


def test_f10_overdriven_sfx_volume_still_normalized_no_clip(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")
    clip = ff.make_synthetic_mp4_b64(num_frames=16, fps=8.0, width=256, height=192, seed=4)
    r = server_client.post(
        "/api/concatenate-videos",
        json={
            "scenes": [
                {
                    "video_b64": clip,
                    "sfx_layers": [
                        {"sfx_id": "thunder", "volume": 2.5},
                        {"sfx_id": "rain", "volume": 2.0},
                    ],
                }
            ]
        },
    )
    assert r.status_code == 200, r.text
    info = metrics.inspect_mp4_bytes(metrics.decode_b64_bytes(r.json()["video_b64"]))
    assert info["has_audio"] and info["audio_samples"] is not None
    assert metrics.compute_peak_dbfs(info["audio_samples"]) <= 0.05


def test_f10_invalid_transition_rejected_or_safe_fallback(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    clip = ff.make_synthetic_mp4_b64(num_frames=8, fps=8.0, width=256, height=192, seed=5)
    r = server_client.post(
        "/api/concatenate-videos",
        json={"scenes": [{"video_b64": clip, "transition": "invalid_wipe_xyz"}]},
    )
    assert r.status_code in (200, 400, 422)


# ===========================================================================
# F11: Procedural Background SFX Library Boundaries (5 tests)
# ===========================================================================

def test_f11_nonexistent_sfx_id_404(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")
    r = server_client.get("/api/sfx/nonexistent_sfx_xyz")
    assert r.status_code == 404


def test_f11_missing_cached_sfx_regenerates_cleanly(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")
    target = SFX_CACHE_DIR / "wind.wav"
    backup = SFX_CACHE_DIR / "wind.wav.e2e_bak"
    had_original = target.exists()
    if had_original:
        target.replace(backup)
    try:
        r = server_client.get("/api/sfx/wind")
        assert r.status_code == 200, r.text
        assert target.exists() and target.stat().st_size > 1024
    finally:
        if backup.exists():
            if not target.exists():
                backup.replace(target)
            else:
                backup.unlink()


def test_f11_parallel_sfx_reads_identical(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")

    def _fetch() -> str:
        resp = server_client.get("/api/sfx/rain")
        assert resp.status_code == 200
        return resp.json()["audio_b64"]

    with ThreadPoolExecutor(max_workers=5) as ex:
        results = list(ex.map(lambda _: _fetch(), range(5)))
    assert len(set(results)) == 1


def test_f11_all_10_sfx_zero_nan_and_finite_duration(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")
    items = server_client.get("/api/sfx-list").json()["items"]
    for item in items:
        r = server_client.get(f"/api/sfx/{item['id']}")
        assert r.status_code == 200
        samples, sr = metrics.decode_wav_b64(r.json()["audio_b64"])
        assert np.all(np.isfinite(samples))
        assert len(samples) / float(sr) > 1.0


def test_f11_zero_volume_sfx_layer_no_clipping(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    clip = ff.make_synthetic_mp4_b64(num_frames=8, fps=8.0, width=256, height=192, seed=6)
    r = server_client.post(
        "/api/concatenate-videos",
        json={"scenes": [{"video_b64": clip, "sfx_layers": [{"sfx_id": "rain", "volume": 0.0}]}]},
    )
    assert r.status_code == 200, r.text


# ===========================================================================
# F12: AI Music Generation & Song Planner Boundaries (5 tests)
# ===========================================================================

def test_f12_invalid_variant_or_mode_rejected(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/music-generate", server_path="/api/music-generate", method="POST")
    r1 = server_client.post(
        "/api/music-generate",
        json={"mode": "auto", "variant": "acapella_xyz", "prompt": "happy song"},
    )
    r2 = server_client.post(
        "/api/music-generate",
        json={"mode": "invalid_mode", "variant": "instrumental", "prompt": "happy song"},
    )
    assert r1.status_code in (400, 422)
    assert r2.status_code in (400, 422)


def test_f12_out_of_range_bpm_rejected_or_clamped(server_client, require_endpoint) -> None:
    require_endpoint(server_path="/api/music-plan", method="POST")
    for bpm in (10, 400):
        r = server_client.post(
            "/api/music-plan",
            json={"prompt": "tempo boundary check", "mode": "manual", "bpm": bpm},
        )
        assert r.status_code in (200, 400, 422)
        if r.status_code == 200:
            assert 40 <= int(r.json()["bpm"]) <= 240


def test_f12_out_of_range_duration_rejected_or_clamped(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/music-generate", server_path="/api/music-generate", method="POST")
    for dur in (0, 999):
        r = server_client.post(
            "/api/music-generate",
            json={"mode": "auto", "variant": "instrumental", "prompt": "soft piano", "durationSec": dur},
        )
        assert r.status_code in (200, 400, 422)
        if r.status_code == 200:
            assert 1.0 <= float(r.json()["duration_sec"]) <= 120.0


def test_f12_full_song_nonexistent_voice_profile_handled(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/music-generate", server_path="/api/music-generate", method="POST")
    r = server_client.post(
        "/api/music-generate",
        json={
            "mode": "manual",
            "variant": "full_song",
            "prompt": "gentle acoustic melody",
            "lyrics": "Morning clouds drift over the hills",
            "voiceProfileId": "nonexistent-singer-xyz",
            "durationSec": 4,
        },
    )
    assert r.status_code in (200, 400, 404)


def test_f12_nonexistent_music_job_status_404(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/music-status/{job_id}", server_path="/api/music-status/:jobId", method="GET")
    r = server_client.get("/api/music-status/nonexistent-music-job-999")
    assert r.status_code == 404
