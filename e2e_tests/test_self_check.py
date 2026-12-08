"""Offline self-check tests verifying fixtures, analytical metric math, schemas, and coverage matrix."""

from __future__ import annotations

import ast
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

import fixtures_factory as ff
import metrics
import schemas


pytestmark = pytest.mark.self_check

E2E_DIR = Path(__file__).resolve().parent


def test_self_check_image_and_mask_fixtures() -> None:
    target = ff.make_textured_target_image(256, 256)
    portrait = ff.make_portrait_stamp_rgba(96, 112)
    obj = ff.make_object_stamp_rgba(64, 64)
    bin_mask = ff.make_binary_mask(256, 256, box=(64, 64, 192, 192))
    feath_mask = ff.make_feathered_mask(256, 256, box=(64, 64, 192, 192), feather_px=10)
    edges = ff.make_edge_masks(256, 256)

    assert target.size == (256, 256) and target.mode == "RGB"
    assert portrait.size == (96, 112) and portrait.mode == "RGBA"
    assert obj.size == (64, 64) and obj.mode == "RGBA"
    assert bin_mask.mode == "L" and feath_mask.mode == "L"
    assert edges["1x1"].size == (1, 1)
    assert edges["mismatched"].size == (128, 128)
    assert np.max(np.asarray(edges["all_black"])) == 0
    assert np.min(np.asarray(edges["all_white"])) == 255
    # Inward feathering preserves 0 strictly outside binary mask
    assert np.all(np.asarray(feath_mask)[np.asarray(bin_mask) == 0] == 0)


def test_self_check_audio_fixtures_and_wav_roundtrip() -> None:
    wav_a, sr_a = ff.make_speech_formant_wav(duration_sec=2.0, sr=16000, speaker="A")
    wav_b, sr_b = ff.make_speech_formant_wav(duration_sec=2.0, sr=22050, speaker="B")
    silent, _ = ff.make_silent_wav(1.0, 22050)
    short, _ = ff.make_ultrashort_wav(0.15, 22050)

    assert sr_a == 16000 and len(wav_a) == 32000
    assert sr_b == 22050 and len(wav_b) == 44100
    assert np.max(np.abs(silent)) == 0.0
    assert 0 < len(short) < 5000

    b64 = ff.wav_samples_to_b64(wav_a, sr=sr_a)
    decoded, dec_sr = metrics.decode_wav_b64(b64)
    assert dec_sr == 16000
    assert len(decoded) == len(wav_a)
    assert metrics.compute_rms_dbfs(decoded) > -30.0
    assert metrics.compute_peak_dbfs(decoded) <= 0.0


def test_self_check_video_fixture_inspection() -> None:
    mp4_b64 = ff.make_synthetic_mp4_b64(num_frames=16, fps=8.0, width=192, height=128)
    mp4_bytes = metrics.decode_b64_bytes(mp4_b64)
    info = metrics.inspect_mp4_bytes(mp4_bytes)

    assert info["frame_count"] == 16
    assert abs(info["fps"] - 8.0) < 0.2
    assert info["width"] == 192 and info["height"] == 128
    assert info["duration_sec"] == pytest.approx(2.0, abs=0.1)
    assert info["mean_frame_diff"] > 0.5


def test_self_check_1khz_sine_peak_and_bs1770_lufs_ground_truth() -> None:
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    sine_full = np.sin(2.0 * np.pi * 1000.0 * t)
    sine_clipped = 1.25 * sine_full

    peak = metrics.compute_peak_dbfs(sine_full)
    rms = metrics.compute_rms_dbfs(sine_full)
    lufs = metrics.compute_lufs_bs1770(sine_full, sr)

    assert abs(peak - 0.0) < 0.02
    assert abs(rms - (-3.0103)) < 0.05
    # BS.1770-4 K-weighting at 1 kHz yields ~ -3.01 LUFS (within ~0.35 LU tolerance)
    assert abs(lufs - (-3.01)) < 0.35
    # Clipping detection
    assert metrics.compute_peak_dbfs(sine_clipped) > 0.0


def test_self_check_spectral_balance_dynamic_range_and_harmonicity() -> None:
    sr = 24000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    low_tone = 0.5 * np.sin(2.0 * np.pi * 120.0 * t)
    high_tone = 0.5 * np.sin(2.0 * np.pi * 6500.0 * t)
    rng = np.random.default_rng(12)
    noise = rng.normal(0.0, 0.2, size=sr * 2)

    low_spec = metrics.compute_spectral_balance(low_tone, sr)
    high_spec = metrics.compute_spectral_balance(high_tone, sr)
    assert low_spec["low_ratio"] > 0.85
    assert high_spec["high_ratio"] > 0.85
    assert high_spec["spectral_centroid_hz"] > low_spec["spectral_centroid_hz"] + 4000.0

    hnr_tone = metrics.compute_harmonicity_db(low_tone, sr)
    hnr_noise = metrics.compute_harmonicity_db(noise, sr)
    assert hnr_tone > hnr_noise + 6.0

    music_ref, m_sr = ff.make_synthetic_music_reference(duration_sec=4.0, sr=sr)
    dr = metrics.compute_dynamic_range_db(music_ref, m_sr)
    assert dr > 3.0


def test_self_check_outside_mask_diff_exact_and_1px_perturbation() -> None:
    target = np.asarray(ff.make_textured_target_image(128, 128), dtype=np.uint8)
    mask = np.asarray(ff.make_binary_mask(128, 128, box=(32, 32, 96, 96)), dtype=np.uint8)

    # Unperturbed outside mask, completely modified inside mask
    result_clean = target.copy()
    result_clean[mask > 0] = [240, 200, 120]
    clean_stats = metrics.compute_outside_mask_diff(target, result_clean, mask)
    assert clean_stats["max_abs_diff"] == 0
    assert clean_stats["changed_pixel_count"] == 0

    # Perturb exactly 1 pixel outside mask
    result_dirty = result_clean.copy()
    result_dirty[5, 5, 0] = (int(result_dirty[5, 5, 0]) + 15) % 256
    dirty_stats = metrics.compute_outside_mask_diff(target, result_dirty, mask)
    assert dirty_stats["max_abs_diff"] > 0
    assert dirty_stats["changed_pixel_count"] == 1


def test_self_check_foreground_ssim() -> None:
    target = np.asarray(ff.make_textured_target_image(128, 128), dtype=np.uint8)
    mask = np.asarray(ff.make_binary_mask(128, 128, box=(32, 32, 96, 96)), dtype=np.uint8)

    identical = metrics.compute_foreground_ssim(target, target.copy(), mask)
    altered = target.copy()
    altered[40:88, 40:88] = 255 - altered[40:88, 40:88]
    lower = metrics.compute_foreground_ssim(target, altered, mask)

    assert identical == pytest.approx(1.0, abs=1e-4)
    assert lower < 0.7


def test_self_check_edge_band_feathering_reduces_discontinuity() -> None:
    bg = np.full((160, 160, 3), 30, dtype=np.uint8)
    fg = np.full((160, 160, 3), 220, dtype=np.uint8)
    mask = np.asarray(ff.make_binary_mask(160, 160, box=(40, 40, 120, 120)), dtype=np.uint8)

    hard = np.where(mask[..., None] > 127, fg, bg)
    hard_metrics = metrics.compute_edge_band_continuity(hard, mask, band_px=8)

    # Smooth Gaussian alpha feather across boundary
    alpha_img = Image.fromarray(mask, mode="L").filter(ImageFilter.GaussianBlur(radius=6.0))
    alpha = np.asarray(alpha_img, dtype=np.float32)[..., None] / 255.0
    feathered = np.clip(fg * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
    feath_metrics = metrics.compute_edge_band_continuity(feathered, mask, band_px=8)

    assert feath_metrics["edge_band_luminance_delta"] < hard_metrics["edge_band_luminance_delta"]
    assert feath_metrics["edge_gradient_energy"] < hard_metrics["edge_gradient_energy"]


def test_self_check_reference_audio_offline_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("E2E_DOWNLOAD_REFS", "0")
    refs = ff.load_or_fetch_reference_benchmarks()
    assert len(refs) >= 1
    for item in refs:
        samples = item["samples"]
        sr = item["sr"]
        assert len(samples) > sr
        assert metrics.compute_peak_dbfs(samples) <= 0.0
        lufs = metrics.compute_lufs_bs1770(samples, sr)
        assert -40.0 < lufs < -2.0


def test_self_check_schema_validators() -> None:
    schemas.validate_stamp_blend_assist_response(
        {
            "positivePrompt": "natural lighting match",
            "negativePrompt": "halo, seam",
            "presetId": "natural",
            "recommendedStrength": 0.25,
            "recommendedGuidance": 7.5,
            "recommendedSteps": 24,
            "recommendedFeatherPx": 12,
            "recommendedColorMatch": 0.6,
            "enhancedBy": "fallback",
            "model": "llama3.2:latest",
        }
    )
    schemas.validate_voice_evaluate_response(
        {
            "profile_id": "p1",
            "similarity_score": 94.2,
            "raw_cosine": 0.942,
            "tier": "excellent",
            "badge": "94% — Excellent",
            "original_audio_b64": "data:audio/wav;base64,AAAA",
            "synthesized_audio_b64": "data:audio/wav;base64,AAAA",
            "recommendation": "accept",
        }
    )
    with pytest.raises(AssertionError):
        schemas.validate_stamp_blend_assist_response({"positivePrompt": "missing fields"})


def test_self_check_test_infra_doc_exists() -> None:
    # Locate TEST_INFRA.md in Teamwork state directory or workspace fallback
    candidates = [
        Path(
            r"C:\Users\dell\.gemini\antigravity\scratch\teamwork"
            r"\7d61638d-7c08-480c-a102-52c805541748\.agents\teamwork\TEST_INFRA.md"
        ),
        E2E_DIR.parent / "TEST_INFRA.md",
    ]
    found = [p for p in candidates if p.exists()]
    assert found, f"TEST_INFRA.md not found in any expected path: {candidates}"
    text = found[0].read_text(encoding="utf-8")
    for fid in [f"F{i}" for i in range(1, 13)]:
        assert fid in text, f"{fid} missing from TEST_INFRA.md"
    for kw in ("Tier 1", "Tier 2", "Tier 3", "Tier 4"):
        assert kw in text


def test_self_check_feature_matrix_coverage_counts() -> None:
    def _test_names(path: Path) -> list[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        return [
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
        ]

    t1_names = _test_names(E2E_DIR / "test_tier1_features.py")
    t2_names = _test_names(E2E_DIR / "test_tier2_boundaries.py")
    t3_names = _test_names(E2E_DIR / "test_tier3_pairwise.py")
    t4_names = _test_names(E2E_DIR / "test_tier4_scenarios.py")

    for i in range(1, 13):
        prefix = f"test_f{i}_"
        t1_count = sum(1 for n in t1_names if n.startswith(prefix))
        t2_count = sum(1 for n in t2_names if n.startswith(prefix))
        assert t1_count >= 5, f"Feature F{i} has only {t1_count} Tier 1 tests (expected >= 5)"
        assert t2_count >= 5, f"Feature F{i} has only {t2_count} Tier 2 tests (expected >= 5)"

    assert len(t1_names) >= 60
    assert len(t2_names) >= 60
    assert len(t3_names) >= 14
    assert len(t4_names) >= 7


def test_self_check_schema_validators_strict_types_and_bounds() -> None:
    valid_assist = {
        "positivePrompt": "natural lighting match",
        "negativePrompt": "halo, seam",
        "presetId": "natural",
        "recommendedStrength": 0.25,
        "recommendedGuidance": 7.5,
        "recommendedSteps": 24,
        "recommendedFeatherPx": 12,
        "recommendedColorMatch": 0.6,
        "enhancedBy": "fallback",
        "model": "llama3.2:latest",
    }
    # Bool & string coercions must be rejected
    for key, bad_val in (
        ("recommendedStrength", True),
        ("recommendedStrength", "0.5"),
        ("recommendedStrength", float("nan")),
        ("recommendedSteps", True),
    ):
        bad = {**valid_assist, key: bad_val}
        with pytest.raises(AssertionError):
            schemas.validate_stamp_blend_assist_response(bad)

    with pytest.raises(AssertionError):
        schemas.validate_gan_refine_blend_worker_response(
            {
                "result_b64": "data:image/png;base64,AAAA",
                "faces_detected": True,
                "gfpgan_applied": False,
                "lama_applied": True,
                "elapsed_ms": 10.0,
            }
        )

    with pytest.raises(AssertionError):
        schemas.validate_music_plan_response(
            {
                "title": "Dawn",
                "lyrics": "Morning light",
                "bpm": "120",
                "musicalKey": "C Major",
                "genre": "Acoustic",
                "instrumentPrompt": "Acoustic guitar",
                "vocalStyle": "Warm",
                "enhancedBy": "fallback",
                "model": "llama3.2:latest",
            }
        )

    with pytest.raises(AssertionError):
        schemas.validate_sfx_list_response({"items": []})

    with pytest.raises(AssertionError):
        schemas.validate_worker_health({"status": "ok", "cuda_available": True, "vram_total_mb": 6144})


def test_self_check_outside_mask_diff_3d_mask_and_euclidean_feather() -> None:
    target = np.full((64, 64, 3), 50, dtype=np.uint8)
    mask_2d = np.zeros((64, 64), dtype=np.uint8)
    mask_2d[32, 32] = 255
    mask_3d = mask_2d[..., None]

    # Inside Euclidean radius 12: (dx=7, dy=7) -> r = sqrt(98) ~= 9.90 <= 12
    # Outside Euclidean radius 12: (dx=10, dy=10) -> r = sqrt(200) ~= 14.14 > 12
    res_inside_feather = target.copy()
    res_inside_feather[32 + 7, 32 + 7] = [200, 180, 160]
    inside_stats = metrics.compute_outside_mask_diff(target, res_inside_feather, mask_3d, feather_px=12)
    assert inside_stats["changed_pixel_count"] == 0

    res_outside_feather = target.copy()
    res_outside_feather[32 + 10, 32 + 10] = [200, 180, 160]
    outside_stats = metrics.compute_outside_mask_diff(target, res_outside_feather, mask_3d, feather_px=12)
    assert outside_stats["changed_pixel_count"] == 1

    # All-black mask with feather_px=12 must keep all pixels outside
    all_black = np.zeros((64, 64, 1), dtype=np.uint8)
    black_stats = metrics.compute_outside_mask_diff(target, target.copy(), all_black, feather_px=12)
    assert black_stats["outside_pixel_count"] == 64 * 64

    # (H, W, 1) masks also accepted by SSIM & edge continuity
    assert metrics.compute_foreground_ssim(target, target.copy(), all_black) == 0.0
    edge = metrics.compute_edge_band_continuity(target, mask_3d, band_px=4)
    assert np.isfinite(edge["edge_band_luminance_delta"])


def test_self_check_foreground_ssim_ignores_outside_mask_corners() -> None:
    rng = np.random.default_rng(7)
    stamp = rng.integers(30, 220, size=(128, 128, 3), dtype=np.uint8)
    mask = np.asarray(ff.make_binary_mask(128, 128, box=(24, 24, 104, 104), shape="ellipse"), dtype=np.uint8)

    # Corrupt corners inside bounding box [24:104, 24:104] where mask == 0
    result_corners_corrupted = stamp.copy()
    corner_bg = (mask == 0)
    result_corners_corrupted[corner_bg] = 255 - result_corners_corrupted[corner_bg]

    ssim_clean_fg = metrics.compute_foreground_ssim(stamp, result_corners_corrupted, mask)
    assert ssim_clean_fg == pytest.approx(1.0, abs=1e-4)

    result_fg_corrupted = stamp.copy()
    result_fg_corrupted[mask > 127] = 255 - result_fg_corrupted[mask > 127]
    assert metrics.compute_foreground_ssim(stamp, result_fg_corrupted, mask) < 0.7


def test_self_check_audio_metrics_reject_nan_inf_and_handle_1sample_stereo() -> None:
    sr = 24000
    for bad_val in (np.nan, np.inf, -np.inf):
        bad_audio = np.array([0.1, bad_val, -0.1, 0.05], dtype=np.float32)
        with pytest.raises(ValueError):
            metrics.compute_peak_dbfs(bad_audio)
        with pytest.raises(ValueError):
            metrics.compute_rms_dbfs(bad_audio)
        with pytest.raises(ValueError):
            metrics.compute_lufs_bs1770(bad_audio, sr)
        with pytest.raises(ValueError):
            metrics.compute_dynamic_range_db(bad_audio, sr)
        with pytest.raises(ValueError):
            metrics.compute_spectral_balance(bad_audio, sr)
        with pytest.raises(ValueError):
            metrics.compute_harmonicity_db(bad_audio, sr)

    # 1-sample stereo (1, 2): L=0.5, R=-0.5 -> peak=-6.02 dBFS, mono average=0.0 -> rms=-120.0
    one_sample_stereo_opp = np.array([[0.5, -0.5]], dtype=np.float64)
    assert metrics.compute_peak_dbfs(one_sample_stereo_opp) == pytest.approx(-6.0206, abs=0.02)
    assert metrics.compute_rms_dbfs(one_sample_stereo_opp) == -120.0

    # 1-sample stereo (1, 2): L=0.5, R=0.5 -> peak=-6.02 dBFS, rms=-6.02 dBFS
    one_sample_stereo_same = np.array([[0.5, 0.5]], dtype=np.float64)
    assert metrics.compute_peak_dbfs(one_sample_stereo_same) == pytest.approx(-6.0206, abs=0.02)
    assert metrics.compute_rms_dbfs(one_sample_stereo_same) == pytest.approx(-6.0206, abs=0.02)

    # Channels-first (2, 16000) must match channels-last (16000, 2) and analytical 440 Hz dual-mono LUFS (-6.71 LUFS)
    t = np.arange(16000, dtype=np.float64) / 16000.0
    ch = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    cf_stereo = np.stack([ch, ch], axis=0)
    cl_stereo = np.stack([ch, ch], axis=-1)
    assert cf_stereo.shape == (2, 16000)
    cf_lufs = metrics.compute_lufs_bs1770(cf_stereo, 16000)
    cl_lufs = metrics.compute_lufs_bs1770(cl_stereo, 16000)
    assert cf_lufs == pytest.approx(cl_lufs, abs=1e-6)
    assert cf_lufs == pytest.approx(-6.71, abs=0.2)


def test_self_check_inspect_mp4_with_muxed_audio_and_corrupt_bytes() -> None:
    wav, sr = ff.make_speech_formant_wav(duration_sec=2.0, sr=24000, speaker="A")
    wav_b64 = ff.wav_samples_to_b64(wav, sr=sr)
    mp4_b64 = ff.make_synthetic_mp4_b64(
        num_frames=16, fps=8.0, width=192, height=128, audio_wav_b64=wav_b64
    )
    info = metrics.inspect_mp4_bytes(metrics.decode_b64_bytes(mp4_b64))
    assert info["frame_count"] == 16
    assert info["has_audio"] is True
    assert info["audio_samples"] is not None and info["audio_sr"] is not None
    assert np.isfinite(metrics.compute_peak_dbfs(info["audio_samples"]))
    assert metrics.compute_rms_dbfs(info["audio_samples"]) > -50.0

    with pytest.raises(ValueError):
        metrics.inspect_mp4_bytes(b"")
    with pytest.raises(ValueError):
        metrics.inspect_mp4_bytes(b"corrupt_mp4_bytes_1234567890")


def test_self_check_reference_audio_download_failure_warns_and_falls_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("E2E_DOWNLOAD_REFS", "1")
    monkeypatch.setattr(ff, "REF_AUDIO_DIR", tmp_path)

    def _fail_get(*args, **kwargs):
        raise RuntimeError("simulated offline network error")

    monkeypatch.setattr(ff.requests, "get", _fail_get)

    with pytest.warns(RuntimeWarning):
        refs = ff.load_or_fetch_reference_benchmarks()
    assert len(refs) >= 2
    assert all(r["source"] == "offline_deterministic_fallback" for r in refs)
