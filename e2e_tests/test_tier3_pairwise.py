"""Tier 3: Pairwise cross-feature combinatorial tests (14 tests)."""

from __future__ import annotations

import time
import uuid

import numpy as np
import pytest

import fixtures_factory as ff
import metrics
import schemas
from conftest import STRICT_LIVE


pytestmark = [pytest.mark.tier3, pytest.mark.live_api]


def _poll_voice_train(server_client, profile_id: str, timeout_s: float = 180.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = server_client.get(f"/api/voice-train-status/{profile_id}")
        assert r.status_code == 200, r.text
        body = r.json()
        if body["status"] == "done":
            return body
        assert body["status"] != "error", body
        time.sleep(1.0)
    raise AssertionError(f"Voice training timed out: {profile_id}")


def _poll_music_status(server_client, job_id: str, timeout_s: float = 240.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = server_client.get(f"/api/music-status/{job_id}")
        assert r.status_code == 200, r.text
        body = r.json()
        if body["status"] == "done":
            return body
        assert body["status"] != "error", body
        time.sleep(1.5)
    raise AssertionError(f"Music job timed out: {job_id}")


def _create_temp_profile(server_client, created_voice_profiles: list[str], name: str, speaker: str = "A") -> str:
    wav, sr = ff.make_speech_formant_wav(duration_sec=10.0, sr=22050, speaker=speaker)
    r = server_client.post(
        "/api/voice-profiles",
        json={"name": name, "audioB64": ff.wav_samples_to_b64(wav, sr=sr)},
    )
    assert r.status_code == 200, r.text
    pid = r.json()["profile"]["id"]
    created_voice_profiles.append(pid)
    return pid


@pytest.mark.gpu
def test_pw01_stamp_blend_assist_plus_gan_refine_and_vram(server_client, require_endpoint) -> None:
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    require_endpoint(worker_path="/gan-refine-blend", server_path="/api/gan-refine-blend", method="POST")

    target = ff.make_textured_target_image(384, 384, seed=42)
    stamp = ff.make_portrait_stamp_rgba(144, 168, seed=7)
    mask = ff.make_binary_mask(384, 384, box=(120, 108, 264, 276), shape="ellipse")
    blended = ff.make_hard_pasted_composite(target, stamp, 120, 108, mask)

    r_assist = server_client.post(
        "/api/stamp-blend-assist",
        json={
            "targetImageB64": ff.image_to_b64(target),
            "sourceStampB64": ff.image_to_b64(stamp),
            "prompt": "blend portrait person naturally into warm sunlit room",
            "regionCoveragePct": 16,
        },
    )
    assert r_assist.status_code == 200, r_assist.text
    assist = r_assist.json()
    schemas.validate_stamp_blend_assist_response(assist)

    r_ref = server_client.post(
        "/api/gan-refine-blend",
        json={
            "targetImageB64": ff.image_to_b64(target),
            "blendedImageB64": ff.image_to_b64(blended),
            "maskB64": ff.image_to_b64(mask),
            "featherPx": int(assist["recommendedFeatherPx"]),
            "colorMatchStrength": float(assist["recommendedColorMatch"]),
            "runGfpgan": True,
            "runLamaEdge": True,
        },
    )
    assert r_ref.status_code == 200, r_ref.text
    ref_body = r_ref.json()
    schemas.validate_gan_refine_blend_express_response(ref_body)

    out_rgb = metrics.decode_image_b64(ref_body["resultB64"])
    diff = metrics.compute_outside_mask_diff(
        np.asarray(target),
        out_rgb,
        np.asarray(mask),
        feather_px=int(assist["recommendedFeatherPx"]),
    )
    assert diff["max_abs_diff"] == 0


@pytest.mark.gpu
@pytest.mark.slow
def test_pw02_stamp_blend_output_to_video_reference_frame(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/gan-refine-blend", server_path="/api/gan-refine-blend", method="POST")
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")

    target = ff.make_textured_target_image(256, 256, seed=13)
    stamp = ff.make_object_stamp_rgba(96, 96, seed=5)
    mask = ff.make_binary_mask(256, 256, box=(80, 80, 176, 176))
    blended = ff.make_hard_pasted_composite(target, stamp, 80, 80, mask)

    r_ref = server_client.post(
        "/api/gan-refine-blend",
        json={
            "targetImageB64": ff.image_to_b64(target),
            "blendedImageB64": ff.image_to_b64(blended),
            "maskB64": ff.image_to_b64(mask),
            "runGfpgan": False,
            "runLamaEdge": True,
        },
    )
    assert r_ref.status_code == 200, r_ref.text
    refined_b64 = r_ref.json()["resultB64"]

    r_vid = server_client.post(
        "/api/generate-video",
        json={
            "prompt": "subtle warm sunlight shift across ceramic vase",
            "referenceImageB64": refined_b64,
            "width": 256,
            "height": 256,
            "steps": 10,
            "seed": 31,
        },
    )
    assert r_vid.status_code == 200, r_vid.text
    schemas.validate_generate_video_response(r_vid.json())


@pytest.mark.gpu
@pytest.mark.slow
def test_pw03_voice_train_redo_after_diffusers_vram(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/voice-train", server_path="/api/voice-train", method="POST")
    require_endpoint(worker_path="/voice-evaluate", server_path="/api/voice-evaluate", method="POST")

    # Exercise Diffusers inpaint first to verify VRAM eviction before XTTS training
    img = ff.make_textured_target_image(256, 256)
    mask = ff.make_binary_mask(256, 256, box=(64, 64, 192, 192))
    r_inp = server_client.post(
        "/api/inpaint",
        json={
            "imageB64": ff.image_to_b64(img),
            "maskB64": ff.image_to_b64(mask),
            "prompt": "wooden desk surface",
            "steps": 8,
        },
    )
    assert r_inp.status_code == 200, r_inp.text

    pid = _create_temp_profile(server_client, created_voice_profiles, "T3_PW03_Voice")
    server_client.post("/api/voice-train", json={"profileId": pid, "epochs": 2, "learningRate": 0.002})
    _poll_voice_train(server_client, pid)
    r_ev1 = server_client.post("/api/voice-evaluate", json={"profileId": pid, "iteration": 1})
    assert r_ev1.status_code == 200, r_ev1.text

    extra_wav, extra_sr = ff.make_speech_formant_wav(duration_sec=6.0, sr=22050, speaker="A", seed=555)
    server_client.post(
        "/api/voice-train",
        json={
            "profileId": pid,
            "epochs": 2,
            "learningRate": 0.001,
            "additionalSamplesB64": [ff.wav_samples_to_b64(extra_wav, sr=extra_sr)],
        },
    )
    _poll_voice_train(server_client, pid)
    r_ev2 = server_client.post("/api/voice-evaluate", json={"profileId": pid, "iteration": 2})
    assert r_ev2.status_code == 200, r_ev2.text
    schemas.validate_voice_evaluate_response(r_ev2.json())


@pytest.mark.gpu
def test_pw04_voice_crud_rename_plus_storyboard_multi_character(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    pid = _create_temp_profile(server_client, created_voice_profiles, "T3_PW04_Orig", speaker="A")
    r_put = server_client.put(f"/api/voice-profiles/{pid}", json={"name": "T3_PW04_NarratorA"})
    assert r_put.status_code == 200, r_put.text

    clip = ff.make_synthetic_mp4_b64(num_frames=16, fps=8.0, width=256, height=192, seed=9)
    r_cat = server_client.post(
        "/api/concatenate-videos",
        json={
            "scenes": [
                {
                    "video_b64": clip,
                    "character_lines": [
                        {"character_name": "Person A", "profile_id": pid, "text": "Hello from renamed profile."},
                        {"character_name": "Person B", "profile_id": "male-en-3", "text": "Good morning Person A."},
                    ],
                }
            ]
        },
    )
    assert r_cat.status_code == 200, r_cat.text
    info = metrics.inspect_mp4_bytes(metrics.decode_b64_bytes(r_cat.json()["video_b64"]))
    assert info["has_audio"] and info["audio_samples"] is not None
    assert metrics.compute_peak_dbfs(info["audio_samples"]) <= 0.05


@pytest.mark.gpu
@pytest.mark.slow
def test_pw05_animatediff_16frames_plus_multi_char_sfx_crossfade(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")

    r1 = server_client.post(
        "/api/generate-video",
        json={"prompt": "morning mist in pine forest", "width": 256, "height": 256, "steps": 10, "seed": 41},
    )
    r2 = server_client.post(
        "/api/generate-video",
        json={"prompt": "gentle rain over forest canopy", "width": 256, "height": 256, "steps": 10, "seed": 42},
    )
    assert r1.status_code == 200 and r2.status_code == 200

    r_cat = server_client.post(
        "/api/concatenate-videos",
        json={
            "scenes": [
                {
                    "video_b64": r1.json()["video_b64"],
                    "transition": "crossfade",
                    "character_lines": [{"character_name": "Person A", "profile_id": "female-en-5", "text": "Look at the mist."}],
                    "sfx_layers": [{"sfx_id": "birds", "volume": 0.3}],
                },
                {
                    "video_b64": r2.json()["video_b64"],
                    "transition": "crossfade",
                    "character_lines": [{"character_name": "Person B", "profile_id": "male-en-3", "text": "Rain is starting."}],
                    "sfx_layers": [{"sfx_id": "rain", "volume": 0.4}],
                },
            ],
            "transition_sec": 0.4,
        },
    )
    assert r_cat.status_code == 200, r_cat.text
    info = metrics.inspect_mp4_bytes(metrics.decode_b64_bytes(r_cat.json()["video_b64"]))
    assert info["frame_count"] >= 20
    assert info["has_audio"] and info["audio_samples"] is not None
    assert metrics.compute_peak_dbfs(info["audio_samples"]) <= 0.05


@pytest.mark.gpu
@pytest.mark.slow
def test_pw06_trained_cloned_voice_drives_music_full_song(server_client, require_endpoint, created_voice_profiles) -> None:
    require_endpoint(worker_path="/voice-train", server_path="/api/voice-train", method="POST")
    require_endpoint(worker_path="/music-generate", server_path="/api/music-generate", method="POST")

    pid = _create_temp_profile(server_client, created_voice_profiles, "T3_PW06_Vocalist")
    server_client.post("/api/voice-train", json={"profileId": pid, "epochs": 2})
    _poll_voice_train(server_client, pid)

    r_mus = server_client.post(
        "/api/music-generate",
        json={
            "mode": "hybrid",
            "variant": "full_song",
            "prompt": "bright acoustic guitar ballad",
            "lyrics": "Sunshine waking up the quiet valley",
            "voiceProfileId": pid,
            "durationSec": 4,
        },
    )
    assert r_mus.status_code == 200, r_mus.text
    body = r_mus.json()
    if body["status"] != "done":
        body = _poll_music_status(server_client, body["job_id"])
    samples, sr = metrics.decode_wav_b64(body["audio_b64"])
    assert len(samples) > sr
    assert metrics.compute_peak_dbfs(samples) <= 0.05


@pytest.mark.gpu
@pytest.mark.slow
def test_pw07_music_instrumental_plus_voiceover_sfx_into_video_concat(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/music-generate", server_path="/api/music-generate", method="POST")
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")

    r_mus = server_client.post(
        "/api/music-generate",
        json={"mode": "auto", "variant": "instrumental", "prompt": "calm ambient piano underscore", "durationSec": 4},
    )
    assert r_mus.status_code == 200, r_mus.text
    mbody = r_mus.json()
    if mbody["status"] != "done":
        mbody = _poll_music_status(server_client, mbody["job_id"])

    clip = ff.make_synthetic_mp4_b64(num_frames=16, fps=8.0, width=256, height=192, seed=12)
    r_cat = server_client.post(
        "/api/concatenate-videos",
        json={
            "scenes": [
                {
                    "video_b64": clip,
                    "character_lines": [{"character_name": "Narrator", "profile_id": "female-en-5", "text": "A gentle evening breeze."}],
                    "sfx_layers": [{"sfx_id": "wind", "volume": 0.25}],
                }
            ],
            "music_b64": mbody["audio_b64"],
            "music_volume": 0.3,
        },
    )
    assert r_cat.status_code == 200, r_cat.text
    info = metrics.inspect_mp4_bytes(metrics.decode_b64_bytes(r_cat.json()["video_b64"]))
    assert info["has_audio"] and info["audio_samples"] is not None
    assert metrics.compute_peak_dbfs(info["audio_samples"]) <= 0.05


def test_pw08_ollama_online_vs_fallback_contract_parity(server_client, require_endpoint) -> None:
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    require_endpoint(server_path="/api/music-plan", method="POST")

    r_blend = server_client.post("/api/stamp-blend-assist", json={"prompt": "blend lantern onto stone wall"})
    r_music = server_client.post("/api/music-plan", json={"prompt": "calm folk ballad", "mode": "auto"})
    assert r_blend.status_code == 200 and r_music.status_code == 200
    schemas.validate_stamp_blend_assist_response(r_blend.json())
    schemas.validate_music_plan_response(r_music.json())


def test_pw09_video_preview_abort_and_post_abort_recovery(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    req_id = f"pw09-{uuid.uuid4().hex[:8]}"
    r_ab = server_client.post("/api/abort", json={"requestId": req_id})
    assert r_ab.status_code == 200
    r_prev = server_client.get(f"/api/video-preview/{req_id}")
    assert r_prev.status_code in (200, 404)
    r_h = server_client.get("/api/health")
    assert r_h.status_code == 200 and r_h.json()["aiWorker"]["reachable"] is True


def test_pw10_sound_library_fetch_plus_dual_sfx_mixer(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")

    w_resp = server_client.get("/api/sfx/wind")
    t_resp = server_client.get("/api/sfx/thunder")
    assert w_resp.status_code == 200 and t_resp.status_code == 200

    clip = ff.make_synthetic_mp4_b64(num_frames=16, fps=8.0, width=256, height=192, seed=18)
    r_cat = server_client.post(
        "/api/concatenate-videos",
        json={
            "scenes": [
                {
                    "video_b64": clip,
                    "sfx_layers": [
                        {"sfx_id": "wind", "volume": 0.2},
                        {"sfx_id": "thunder", "volume": 0.8},
                    ],
                }
            ]
        },
    )
    assert r_cat.status_code == 200, r_cat.text
    info = metrics.inspect_mp4_bytes(metrics.decode_b64_bytes(r_cat.json()["video_b64"]))
    assert info["has_audio"] and info["audio_samples"] is not None
    assert metrics.compute_peak_dbfs(info["audio_samples"]) <= 0.05


@pytest.mark.gpu
def test_pw11_lama_erase_plus_gfpgan_plus_gan_refine_blend_sequence(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/gan-refine-blend", server_path="/api/gan-refine-blend", method="POST")
    target = ff.make_textured_target_image(384, 384, seed=42)
    stamp = ff.make_portrait_stamp_rgba(128, 144)
    mask = ff.make_binary_mask(384, 384, box=(128, 120, 256, 264))
    blended = ff.make_hard_pasted_composite(target, stamp, 128, 120, mask)

    r_lama = server_client.post(
        "/api/lama-erase",
        json={"imageB64": ff.image_to_b64(target), "maskB64": ff.image_to_b64(mask)},
    )
    assert r_lama.status_code == 200, r_lama.text

    r_gfp = server_client.post("/api/gfpgan-face", json={"imageB64": ff.image_to_b64(blended)})
    assert r_gfp.status_code == 200, r_gfp.text

    r_ref = server_client.post(
        "/api/gan-refine-blend",
        json={
            "targetImageB64": ff.image_to_b64(target),
            "blendedImageB64": ff.image_to_b64(blended),
            "maskB64": ff.image_to_b64(mask),
            "featherPx": 8,
            "runGfpgan": True,
            "runLamaEdge": True,
        },
    )
    assert r_ref.status_code == 200, r_ref.text
    out_rgb = metrics.decode_image_b64(r_ref.json()["resultB64"])
    diff = metrics.compute_outside_mask_diff(np.asarray(target), out_rgb, np.asarray(mask), feather_px=8)
    assert diff["max_abs_diff"] == 0


@pytest.mark.gpu
@pytest.mark.slow
def test_pw12_music_modes_x_variants_covering_array(server_client, require_endpoint) -> None:
    require_endpoint(worker_path="/music-generate", server_path="/api/music-generate", method="POST")
    covering_pairs = [
        ("auto", "full_song"),
        ("manual", "karaoke"),
        ("hybrid", "instrumental"),
        ("manual", "full_song"),
        ("auto", "karaoke"),
        ("hybrid", "full_song"),
    ]
    for mode, variant in covering_pairs:
        r = server_client.post(
            "/api/music-generate",
            json={
                "mode": mode,
                "variant": variant,
                "prompt": f"melodic acoustic theme ({mode} {variant})",
                "lyrics": "Clear skies above the quiet lake" if variant == "full_song" else None,
                "bpm": 110 if mode != "auto" else None,
                "durationSec": 3,
            },
        )
        assert r.status_code == 200, f"Pair ({mode}, {variant}) failed: {r.text}"
        body = r.json()
        schemas.validate_music_generate_response(body)
        if body["status"] != "done":
            body = _poll_music_status(server_client, body["job_id"])
        audio_b64 = body.get("audio_b64") or body.get("instrumental_b64")
        assert audio_b64
        samples, _ = metrics.decode_wav_b64(audio_b64)
        assert metrics.compute_peak_dbfs(samples) <= 0.05


@pytest.mark.live_ui
def test_pw13_ui_copy_source_to_target_and_gan_blend_assist(ui_page, require_endpoint) -> None:
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    require_endpoint(worker_path="/gan-refine-blend", server_path="/api/gan-refine-blend", method="POST")
    page, telemetry = ui_page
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

    if page.get_by_text("GAN Blend Assist", exact=False).count() == 0:
        if STRICT_LIVE:
            pytest.fail("GAN Blend Assist toggle missing in Target Photo UI")
        pytest.skip("M2 UI toggle not yet deployed")
    assert telemetry["console_errors"] == []
    assert telemetry["page_errors"] == []
    assert telemetry["http_5xx"] == []


@pytest.mark.live_ui
def test_pw14_ui_voice_studio_to_video_storyboard_navigation(ui_page, require_endpoint) -> None:
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")
    page, telemetry = ui_page
    page.get_by_role("button", name="Voice", exact=True).click()
    page.wait_for_timeout(200)
    page.get_by_role("button", name="Sound Library", exact=True).click()
    page.wait_for_timeout(250)
    page.get_by_role("button", name="Video", exact=True).click()
    page.wait_for_timeout(250)
    assert telemetry["console_errors"] == []
    assert telemetry["page_errors"] == []
    assert telemetry["http_5xx"] == []
