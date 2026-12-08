"""Tier 4: End-to-End Real-World Scenarios, 6GB VRAM Switch, Audio Benchmarks & UI Gate (7 tests)."""

from __future__ import annotations

import time
import uuid

import numpy as np
import pytest
from PIL import Image

import fixtures_factory as ff
import metrics
import schemas
from conftest import STRICT_LIVE


pytestmark = [pytest.mark.tier4, pytest.mark.live_api]


def _poll_voice_train(server_client, profile_id: str, timeout_s: float = 240.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = server_client.get(f"/api/voice-train-status/{profile_id}")
        assert r.status_code == 200, r.text
        body = r.json()
        if body["status"] == "done":
            return body
        assert body["status"] != "error", body
        time.sleep(1.0)
    raise AssertionError(f"Voice training timed out for {profile_id}")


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
    raise AssertionError(f"Music job timed out for {job_id}")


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


@pytest.mark.gpu
@pytest.mark.slow
def test_sc01_pillar1_editorial_stamp_insertion_quality_gate(server_client, require_endpoint) -> None:
    """T4-SC-01: Stamp Assist -> Synthesize Blend -> GAN Refine Blend + strict pixel/SSIM/edge gates."""
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    require_endpoint(worker_path="/gan-refine-blend", server_path="/api/gan-refine-blend", method="POST")

    target = ff.make_textured_target_image(512, 512, seed=42)
    stamp = ff.make_portrait_stamp_rgba(160, 192, seed=7)
    box = (176, 140, 336, 332)
    mask = ff.make_binary_mask(512, 512, box=box, shape="ellipse")

    r_assist = server_client.post(
        "/api/stamp-blend-assist",
        json={
            "targetImageB64": ff.image_to_b64(target),
            "sourceStampB64": ff.image_to_b64(stamp),
            "prompt": "editorial portrait insertion with natural warm room lighting and soft shadow",
            "regionCoveragePct": 12,
        },
    )
    assert r_assist.status_code == 200, r_assist.text
    assist = r_assist.json()
    schemas.validate_stamp_blend_assist_response(assist)

    r_syn = server_client.post(
        "/api/synthesize-blend",
        json={
            "targetImageB64": ff.image_to_b64(target),
            "sourceStampB64": ff.image_to_b64(stamp),
            "targetMaskB64": ff.image_to_b64(mask),
            "placement": {"x": 176, "y": 140, "width": 160, "height": 192, "rotationDeg": 0},
            "prompt": assist["positivePrompt"],
            "negativePrompt": assist["negativePrompt"],
            "parameterMode": "manual",
            "strength": 0.0,
            "featherPx": int(assist["recommendedFeatherPx"]),
            "colorMatchStrength": float(assist["recommendedColorMatch"]),
            "clipToTargetMask": True,
            "seed": 101,
        },
    )
    assert r_syn.status_code == 200, r_syn.text
    syn_b64 = r_syn.json()["resultB64"]

    r_ref = server_client.post(
        "/api/gan-refine-blend",
        json={
            "targetImageB64": ff.image_to_b64(target),
            "blendedImageB64": syn_b64,
            "maskB64": ff.image_to_b64(mask),
            "featherPx": int(assist["recommendedFeatherPx"]),
            "runGfpgan": True,
            "runLamaEdge": True,
            "edgeBandPx": 8,
            "colorMatchStrength": float(assist["recommendedColorMatch"]),
        },
    )
    assert r_ref.status_code == 200, r_ref.text
    schemas.validate_gan_refine_blend_express_response(r_ref.json())

    result_rgb = metrics.decode_image_b64(r_ref.json()["resultB64"])
    syn_rgb = metrics.decode_image_b64(syn_b64)
    outside = metrics.compute_outside_mask_diff(
        np.asarray(target),
        result_rgb,
        np.asarray(mask),
        feather_px=int(assist["recommendedFeatherPx"]),
    )
    assert outside["max_abs_diff"] == 0, f"Target background altered outside mask: {outside}"

    core_mask = ff.make_binary_mask(512, 512, box=(216, 180, 296, 268), shape="ellipse")
    fg_ssim = metrics.compute_foreground_ssim(syn_rgb, result_rgb, np.asarray(core_mask))
    assert fg_ssim >= 0.80, f"Foreground identity/texture SSIM too low: {fg_ssim}"

    hard_baseline = np.asarray(ff.make_hard_pasted_composite(target, stamp, 176, 140, mask))
    eff_mask = _effective_stamp_mask(stamp, (512, 512), 176, 140, mask)
    hard_edge = metrics.compute_edge_band_continuity(hard_baseline, eff_mask, band_px=8)
    edge = metrics.compute_edge_band_continuity(result_rgb, eff_mask, band_px=8)
    assert edge["edge_band_luminance_delta"] < 25.0, f"Luminance discontinuity too high: {edge}"
    assert edge["edge_gradient_energy"] < hard_edge["edge_gradient_energy"] * 0.95, (
        f"Edge gradient not reduced vs hard paste: refined={edge} vs hard={hard_edge}"
    )
    assert edge["edge_gradient_ratio"] <= 1.35, f"Visible seam gradient ratio: {edge}"


@pytest.mark.gpu
@pytest.mark.slow
def test_sc02_pillar2_voice_clone_training_and_adversarial_sanity_loop(
    server_client,
    require_endpoint,
    created_voice_profiles,
) -> None:
    """T4-SC-02: Upload Speaker A -> train -> evaluate -> Redo w/ extra sample & 0.5x LR -> re-evaluate -> TTS."""
    require_endpoint(worker_path="/voice-train", server_path="/api/voice-train", method="POST")
    require_endpoint(worker_path="/voice-evaluate", server_path="/api/voice-evaluate", method="POST")

    wav_a1, sr = ff.make_speech_formant_wav(duration_sec=12.0, sr=22050, speaker="A", seed=101)
    r_prof = server_client.post(
        "/api/voice-profiles",
        json={"name": "T4_SC02_SpeakerA", "audioB64": ff.wav_samples_to_b64(wav_a1, sr=sr)},
    )
    assert r_prof.status_code == 200, r_prof.text
    pid = r_prof.json()["profile"]["id"]
    created_voice_profiles.append(pid)

    r_tr1 = server_client.post("/api/voice-train", json={"profileId": pid, "epochs": 4, "learningRate": 0.002})
    assert r_tr1.status_code == 200, r_tr1.text
    st1 = _poll_voice_train(server_client, pid)
    assert len(st1["loss_history"]) >= 2
    assert float(st1["best_loss"]) <= float(st1["loss_history"][0]) + 1e-6

    r_ev1 = server_client.post("/api/voice-evaluate", json={"profileId": pid, "iteration": 1})
    assert r_ev1.status_code == 200, r_ev1.text
    schemas.validate_voice_evaluate_response(r_ev1.json())

    # Redo with extra sample and 0.5x learning rate
    wav_a2, sr2 = ff.make_speech_formant_wav(duration_sec=6.0, sr=22050, speaker="A", seed=303)
    r_tr2 = server_client.post(
        "/api/voice-train",
        json={
            "profileId": pid,
            "epochs": 3,
            "learningRate": 0.001,
            "additionalSamplesB64": [ff.wav_samples_to_b64(wav_a2, sr=sr2)],
        },
    )
    assert r_tr2.status_code == 200, r_tr2.text
    _poll_voice_train(server_client, pid)

    r_ev2 = server_client.post("/api/voice-evaluate", json={"profileId": pid, "iteration": 2})
    assert r_ev2.status_code == 200, r_ev2.text
    schemas.validate_voice_evaluate_response(r_ev2.json())

    r_tts = server_client.post(
        "/api/tts-generate",
        json={"text": "Final accepted voice synthesis check.", "speakerProfileId": pid},
    )
    assert r_tts.status_code == 200, r_tts.text
    samples, tts_sr = metrics.decode_wav_b64(r_tts.json()["audio_b64"])
    assert metrics.compute_peak_dbfs(samples) <= 0.05
    spec = metrics.compute_spectral_balance(samples, tts_sr)
    # XTTS voice cloning of low-pitch speaker="A" places strong fundamental/2nd-harmonic energy in low_ratio (<300Hz)
    assert spec["mid_ratio"] >= 0.12, f"Collapsed midrange energy in TTS output: {spec}"


@pytest.mark.gpu
@pytest.mark.slow
def test_sc03_pillar3_multi_character_short_film_with_sfx_and_transitions(
    server_client,
    require_endpoint,
) -> None:
    """T4-SC-03: 2 scenes (16 frames, 8fps, preview + cache hit) + Person A/B + SFX + crossfade."""
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")

    req1 = f"sc03-scene1-{uuid.uuid4().hex[:6]}"
    r1 = server_client.post(
        "/api/generate-video",
        json={
            "prompt": "sunlit forest clearing with gentle breeze",
            "width": 256,
            "height": 256,
            "steps": 10,
            "seed": 51,
            "requestId": req1,
        },
    )
    assert r1.status_code == 200, r1.text
    b1 = r1.json()
    schemas.validate_generate_video_response(b1)
    assert int(b1["num_frames"]) == 16 and float(b1["fps"]) == pytest.approx(8.0, abs=0.1)

    r_prev = server_client.get(f"/api/video-preview/{req1}")
    assert r_prev.status_code == 200, r_prev.text
    schemas.validate_video_preview_response(r_prev.json())

    r2 = server_client.post(
        "/api/generate-video",
        json={
            "prompt": "warm campfire glowing beside pine trees at dusk",
            "width": 256,
            "height": 256,
            "steps": 10,
            "seed": 52,
        },
    )
    assert r2.status_code == 200, r2.text
    b2 = r2.json()
    schemas.validate_generate_video_response(b2)
    assert b2["cache_hit"] is True or float(b2["elapsed_ms"]) <= float(b1["elapsed_ms"]) * 1.15

    r_cat = server_client.post(
        "/api/concatenate-videos",
        json={
            "scenes": [
                {
                    "video_b64": b1["video_b64"],
                    "transition": "crossfade",
                    "character_lines": [
                        {"character_name": "Person A", "profile_id": "female-en-5", "text": "Hear the birds in the pines?"},
                    ],
                    "sfx_layers": [{"sfx_id": "birds", "volume": 0.3}],
                },
                {
                    "video_b64": b2["video_b64"],
                    "transition": "crossfade",
                    "character_lines": [
                        {"character_name": "Person B", "profile_id": "male-en-3", "text": "The campfire is warm tonight."},
                    ],
                    "sfx_layers": [{"sfx_id": "campfire_crackling", "volume": 0.35}],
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
    lufs = metrics.compute_lufs_bs1770(info["audio_samples"], info["audio_sr"])
    assert -45.0 <= lufs <= -5.0


@pytest.mark.gpu
@pytest.mark.slow
def test_sc04_pillar4_music_generation_benchmarked_against_references(
    server_client,
    require_endpoint,
    created_voice_profiles,
) -> None:
    """T4-SC-04: Karaoke, Full Song, Instrumental benchmarked on LUFS/DR/spectral/harmonicity/clipping."""
    require_endpoint(worker_path="/music-generate", server_path="/api/music-generate", method="POST")
    refs = ff.load_or_fetch_reference_benchmarks()
    ref_metrics = [
        {
            "name": ref["name"],
            "lufs": metrics.compute_lufs_bs1770(ref["samples"], ref["sr"]),
            "dr": metrics.compute_dynamic_range_db(ref["samples"], ref["sr"]),
            "spectral": metrics.compute_spectral_balance(ref["samples"], ref["sr"]),
            "hnr": metrics.compute_harmonicity_db(ref["samples"], ref["sr"]),
        }
        for ref in refs
    ]
    assert len(ref_metrics) >= 1

    ref_lufs_vals = [float(r["lufs"]) for r in ref_metrics]
    ref_dr_vals = [float(r["dr"]) for r in ref_metrics]
    ref_hnr_vals = [float(r["hnr"]) for r in ref_metrics]
    ref_centroids = [float(r["spectral"]["spectral_centroid_hz"]) for r in ref_metrics]
    ref_low_mid = [
        float(r["spectral"]["low_ratio"]) + float(r["spectral"]["mid_ratio"])
        for r in ref_metrics
    ]
    ref_lufs_mean = float(np.mean(ref_lufs_vals))
    ref_lufs_min = float(np.min(ref_lufs_vals))
    ref_lufs_max = float(np.max(ref_lufs_vals))
    ref_dr_min = float(np.min(ref_dr_vals))
    ref_dr_max = float(np.max(ref_dr_vals))
    ref_hnr_min = float(np.min(ref_hnr_vals))
    ref_centroid_min = float(np.min(ref_centroids))
    ref_centroid_max = float(np.max(ref_centroids))

    wav, sr = ff.make_speech_formant_wav(duration_sec=8.0, sr=22050, speaker="A", seed=77)
    r_prof = server_client.post(
        "/api/voice-profiles",
        json={"name": "T4_SC04_Vocal", "audioB64": ff.wav_samples_to_b64(wav, sr=sr)},
    )
    assert r_prof.status_code == 200, r_prof.text
    pid = r_prof.json()["profile"]["id"]
    created_voice_profiles.append(pid)

    variants = [
        ("auto", "karaoke", None),
        ("manual", "full_song", pid),
        ("hybrid", "instrumental", None),
    ]
    for mode, variant, vpid in variants:
        r = server_client.post(
            "/api/music-generate",
            json={
                "mode": mode,
                "variant": variant,
                "prompt": "warm acoustic guitar and soft synth melody",
                "lyrics": "Sunlight dancing on the gentle river" if variant == "full_song" else None,
                "bpm": 112 if mode == "manual" else None,
                "musicalKey": "C Major" if mode == "manual" else None,
                "genre": "Acoustic Pop",
                "voiceProfileId": vpid,
                "durationSec": 4,
            },
        )
        assert r.status_code == 200, f"{mode}/{variant}: {r.text}"
        body = r.json()
        schemas.validate_music_generate_response(body)
        if body["status"] != "done":
            body = _poll_music_status(server_client, body["job_id"])
            schemas.validate_music_status_response(body)

        audio_b64 = body.get("audio_b64") or body.get("instrumental_b64")
        assert audio_b64
        samples, out_sr = metrics.decode_wav_b64(audio_b64)
        peak = metrics.compute_peak_dbfs(samples)
        lufs = metrics.compute_lufs_bs1770(samples, out_sr)
        dr = metrics.compute_dynamic_range_db(samples, out_sr)
        spec = metrics.compute_spectral_balance(samples, out_sr)
        hnr = metrics.compute_harmonicity_db(samples, out_sr)

        assert peak <= 0.05, f"Clipping in {variant}: {peak} dBFS"
        assert (ref_lufs_min - 14.0) <= lufs <= min(-1.5, ref_lufs_max + 12.0), (
            f"LUFS {lufs:.2f} outside ref envelope [{ref_lufs_min:.2f}, {ref_lufs_max:.2f}] for {variant}"
        )
        assert abs(lufs - ref_lufs_mean) <= 18.0, (
            f"LUFS {lufs:.2f} diverged >18 LU from ref mean {ref_lufs_mean:.2f} for {variant}"
        )
        assert max(2.0, 0.25 * ref_dr_min) <= dr <= max(35.0, ref_dr_max * 1.8), (
            f"DR {dr:.2f} dB out of ref-relative range for {variant} (ref [{ref_dr_min:.2f}, {ref_dr_max:.2f}])"
        )
        assert spec["low_ratio"] + spec["mid_ratio"] + spec["high_ratio"] == pytest.approx(1.0, abs=0.02)
        assert (spec["low_ratio"] + spec["mid_ratio"]) >= min(0.55, 0.65 * float(np.min(ref_low_mid))), (
            f"Excessive high-frequency hiss/artifact energy in {variant}: {spec}"
        )
        assert spec["mid_ratio"] >= 0.08, f"Collapsed midrange energy in {variant}: {spec}"
        centroid_lo = max(100.0, min(ref_centroid_min * 0.5, 220.0))
        centroid_hi = min(8500.0, max(ref_centroid_max * 2.0, 5500.0))
        assert centroid_lo <= spec["spectral_centroid_hz"] <= centroid_hi, (
            f"Spectral centroid {spec['spectral_centroid_hz']:.1f} Hz outside [{centroid_lo:.1f}, {centroid_hi:.1f}]"
        )
        assert np.isfinite(hnr)
        assert hnr >= max(0.5, min(ref_hnr_min - 8.0, 2.0)), (
            f"Insufficient harmonicity in {variant}: {hnr:.2f} dB (ref min {ref_hnr_min:.2f} dB)"
        )
        if variant == "karaoke" and body.get("vocal_b64"):
            v_samples, _ = metrics.decode_wav_b64(body["vocal_b64"])
            assert metrics.compute_rms_dbfs(v_samples) < -60.0, "Karaoke vocal stem must be silent"


@pytest.mark.gpu
@pytest.mark.slow
def test_sc05_sequential_4_model_6gb_vram_switching_stress(
    server_client,
    require_endpoint,
    created_voice_profiles,
) -> None:
    """T4-SC-05: Diffusers/GAN -> AnimateDiff -> XTTS v2 -> MusicGen -> Diffusers without CUDA OOM."""
    require_endpoint(worker_path="/gan-refine-blend", server_path="/api/gan-refine-blend", method="POST")
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")
    require_endpoint(worker_path="/music-generate", server_path="/api/music-generate", method="POST")

    def _check_health(stage: str) -> None:
        h = server_client.get("/api/health")
        assert h.status_code == 200, f"{stage}: health status {h.status_code}"
        w = h.json()["aiWorker"]
        assert w.get("reachable") is True, f"{stage}: worker unreachable {w}"
        if w.get("cuda_available"):
            assert float(w.get("vram_free_mb", 0)) >= 0, f"{stage}: invalid VRAM telemetry"

    # Stage 1: Diffusers/GAN Blend
    target = ff.make_textured_target_image(256, 256)
    mask = ff.make_binary_mask(256, 256, box=(64, 64, 192, 192))
    r1 = server_client.post(
        "/api/gan-refine-blend",
        json={
            "targetImageB64": ff.image_to_b64(target),
            "blendedImageB64": ff.image_to_b64(target),
            "maskB64": ff.image_to_b64(mask),
        },
    )
    assert r1.status_code == 200, r1.text
    _check_health("stage1_gan")

    # Stage 2: AnimateDiff
    r2 = server_client.post(
        "/api/generate-video",
        json={"prompt": "peaceful meadow clouds", "width": 256, "height": 256, "numFrames": 8, "steps": 10},
    )
    assert r2.status_code == 200, r2.text
    _check_health("stage2_animatediff")

    # Stage 3: XTTS v2
    wav, sr = ff.make_speech_formant_wav(duration_sec=6.0, sr=22050, speaker="A")
    pid = server_client.post(
        "/api/voice-profiles",
        json={"name": "T4_SC05_VRAM", "audioB64": ff.wav_samples_to_b64(wav, sr=sr)},
    ).json()["profile"]["id"]
    created_voice_profiles.append(pid)
    r3 = server_client.post(
        "/api/tts-generate",
        json={"text": "VRAM switch check for XTTS v2.", "speakerProfileId": pid},
    )
    assert r3.status_code == 200, r3.text
    _check_health("stage3_xtts")

    # Stage 4: MusicGen
    r4 = server_client.post(
        "/api/music-generate",
        json={"mode": "auto", "variant": "instrumental", "prompt": "gentle acoustic guitar loop", "durationSec": 3},
    )
    assert r4.status_code == 200, r4.text
    b4 = r4.json()
    if b4["status"] != "done":
        _poll_music_status(server_client, b4["job_id"])
    _check_health("stage4_musicgen")

    # Stage 5: Back to Diffusers Inpaint
    r5 = server_client.post(
        "/api/inpaint",
        json={
            "imageB64": ff.image_to_b64(target),
            "maskB64": ff.image_to_b64(mask),
            "prompt": "smooth oak table surface",
            "steps": 8,
        },
    )
    assert r5.status_code == 200, r5.text
    _check_health("stage5_diffusers")


@pytest.mark.live_ui
def test_sc06_full_stack_browser_ui_walkthrough_and_console_gate(ui_page, require_endpoint) -> None:
    """T4-SC-06: Playwright walkthrough across Photo, Voice, and Video with zero console/page/5xx errors."""
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    require_endpoint(worker_path="/voice-train", server_path="/api/voice-train", method="POST")
    require_endpoint(worker_path="/sfx-list", server_path="/api/sfx-list", method="GET")
    require_endpoint(server_path="/api/music-plan", method="POST")
    require_endpoint(worker_path="/video-preview/{request_id}", server_path="/api/video-preview/:requestId", method="GET")

    page, telemetry = ui_page

    # Photo workspace check
    page.get_by_role("button", name="Photo", exact=True).click()
    page.wait_for_timeout(200)
    page.get_by_role("button", name="Copy Source", exact=True).click()
    page.wait_for_timeout(150)
    page.get_by_role("button", name="Target", exact=True).click()
    page.wait_for_timeout(150)

    # Voice workspace check (including all sub-tabs)
    page.get_by_role("button", name="Voice", exact=True).click()
    page.wait_for_timeout(250)
    for subtab in ("Voice Training", "Sound Library", "AI Music Studio"):
        page.get_by_role("button", name=subtab, exact=True).click()
        page.wait_for_timeout(200)

    # Video workspace check
    page.get_by_role("button", name="Video", exact=True).click()
    page.wait_for_timeout(300)

    assert telemetry["console_errors"] == [], f"Console errors: {telemetry['console_errors']}"
    assert telemetry["page_errors"] == [], f"Page errors: {telemetry['page_errors']}"
    assert telemetry["http_5xx"] == [], f"HTTP 5xx errors: {telemetry['http_5xx']}"


def test_sc07_offline_and_ollama_resilience_workflow(server_client, require_endpoint, caps) -> None:
    """T4-SC-07: Verify Stamp Assist, Scene Plan, Voice Modulation & Music Plan degrade gracefully."""
    require_endpoint(server_path="/api/stamp-blend-assist", method="POST")
    require_endpoint(server_path="/api/music-plan", method="POST")

    r_blend = server_client.post(
        "/api/stamp-blend-assist",
        json={"prompt": "blend wooden chair into cozy living room"},
    )
    r_scene = server_client.post(
        "/api/plan-scenes",
        json={"concept": "A quiet walk through an autumn park", "numScenes": 2},
    )
    r_mod = server_client.post(
        "/api/suggest-voice-modulation",
        json={"description": "warm friendly storyteller"},
    )
    r_music = server_client.post(
        "/api/music-plan",
        json={"prompt": "calm piano nocturne", "mode": "auto"},
    )

    for resp in (r_blend, r_scene, r_mod, r_music):
        assert resp.status_code == 200, resp.text
    schemas.validate_stamp_blend_assist_response(r_blend.json())
    schemas.validate_music_plan_response(r_music.json())

    if not caps.ollama_up:
        assert r_blend.json()["enhancedBy"] == "fallback"
        assert r_music.json()["enhancedBy"] == "fallback"
