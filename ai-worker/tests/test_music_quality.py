"""Test Suite 4 — Procedural SFX Library & AI Music Generation Quality & Benchmarks (M5, F16)."""

from __future__ import annotations

import base64
import io
import json
import os
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import librosa
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from scipy import signal

if os.getenv("RUN_REAL_MUSIC_TESTS", "0") != "1":
    os.environ.setdefault("MOCK_INPAINT", "1")

AI_WORKER_DIR = Path(__file__).resolve().parents[1]
if str(AI_WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(AI_WORKER_DIR))

from main import app  # noqa: E402
from abort_manager import abort_manager  # noqa: E402
import acestep_pipeline as acestep_pipeline_mod  # noqa: E402
import music_pipeline as music_pipeline_mod  # noqa: E402
from pipeline_manager import pipeline_manager  # noqa: E402
from sfx_generator import SFX_CACHE_DIR, SFX_CATALOG  # noqa: E402
from vram_manager import vram_manager  # noqa: E402

EXPECTED_SFX_IDS = [item["id"] for item in SFX_CATALOG]


# ── Audio Decoding & Reference Helpers ────────────────────────────────


def _decode_wav_b64(data_url: str) -> tuple[np.ndarray, int]:
    assert isinstance(data_url, str) and data_url.startswith("data:audio/wav;base64,"), (
        f"Expected WAV data URL, got: {str(data_url)[:48]}"
    )
    raw = base64.b64decode(data_url.split(",", 1)[1])
    audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = np.asarray(audio, dtype=np.float32)
    assert audio.size > 0
    assert np.all(np.isfinite(audio)), "Audio contains NaN or Inf samples"
    return audio, int(sr)


@contextmanager
def _temp_voice_profile(client: TestClient) -> Iterator[str]:
    """Create an isolated multi-harmonic speech-like voice profile and clean it up in finally."""
    sr = 22050
    dur = 1.6
    t = np.arange(int(sr * dur), dtype=np.float32) / sr
    # Voiced multi-harmonic syllable contour at ~135 Hz
    f0 = 135.0 + 18.0 * np.sin(2.0 * np.pi * 2.2 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    sig = (
        0.55 * np.sin(phase)
        + 0.30 * np.sin(2.0 * phase)
        + 0.18 * np.sin(3.0 * phase)
        + 0.10 * np.sin(4.0 * phase)
    )
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 3.0 * t)
    sig = (sig * env * 0.65).astype(np.float32)

    pcm = np.clip(sig * 32767.0, -32767, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<" + "h" * pcm.size, *pcm.tolist()))

    b64 = "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    resp = client.post("/voice-profiles", json={"name": "M5 Test Singer", "audio_b64": b64})
    assert resp.status_code == 200, resp.text
    pid = resp.json()["profile"]["id"]
    try:
        yield pid
    finally:
        client.delete(f"/voice-profiles/{pid}")


def _load_reference_track(name: str, max_sec: float = 15.0) -> tuple[np.ndarray, int]:
    """
    Load real public-domain / CC reference tracks strictly as audio quality benchmarks
    (never for training). Supports MUSIC_REF_DIR override or librosa's HTTPS-cached examples.
    """
    ref_dir = os.getenv("MUSIC_REF_DIR")
    if ref_dir:
        for ext in (".wav", ".ogg", ".flac", ".mp3"):
            cand = Path(ref_dir) / f"{name}{ext}"
            if cand.exists():
                y, sr = sf.read(str(cand), dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                return y[: int(sr * max_sec)].astype(np.float32), int(sr)

    try:
        path = librosa.ex(name)
        y, sr = sf.read(path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        return y[: int(sr * max_sec)].astype(np.float32), int(sr)
    except Exception as exc:
        pytest.skip(f"Reference track '{name}' unavailable offline and uncached: {exc}")


# ── DSP Audio Quality Metrics (ITU-R BS.1770-4, DR, Welch PSD, HPSS) ──


def compute_bs1770_lufs(x: np.ndarray, sr: int) -> float:
    """Compute integrated loudness in LUFS using ITU-R BS.1770-4 K-weighting + dual gating."""
    y = x.astype(np.float64)
    if sr != 48000:
        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=48000, res_type="soxr_hq").astype(np.float64)
        sr = 48000

    # Stage 1: High-shelf pre-filter
    b1 = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64)
    a1 = np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64)
    # Stage 2: RLB high-pass filter
    b2 = np.array([1.0, -2.0, 1.0], dtype=np.float64)
    a2 = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)

    y = signal.lfilter(b1, a1, y)
    y = signal.lfilter(b2, a2, y)

    block_len = int(0.400 * sr)
    hop_len = int(0.100 * sr)
    if y.size < block_len:
        mean_sq = float(np.mean(y * y))
        return float(-0.691 + 10.0 * np.log10(max(mean_sq, 1e-12)))

    powers = []
    for start in range(0, y.size - block_len + 1, hop_len):
        blk = y[start : start + block_len]
        powers.append(float(np.mean(blk * blk)))
    powers_arr = np.asarray(powers, dtype=np.float64)
    block_lufs = -0.691 + 10.0 * np.log10(np.maximum(powers_arr, 1e-12))

    # Absolute gate (-70 LUFS)
    abs_mask = block_lufs > -70.0
    if not np.any(abs_mask):
        return -70.0
    ungated_mean = float(np.mean(powers_arr[abs_mask]))
    rel_thresh = -0.691 + 10.0 * np.log10(max(ungated_mean, 1e-12)) - 10.0

    # Relative gate (-10 LU)
    rel_mask = block_lufs > rel_thresh
    if not np.any(rel_mask):
        return float(-0.691 + 10.0 * np.log10(max(ungated_mean, 1e-12)))
    gated_mean = float(np.mean(powers_arr[rel_mask]))
    return float(-0.691 + 10.0 * np.log10(max(gated_mean, 1e-12)))


def compute_dynamic_range(x: np.ndarray, sr: int) -> dict[str, float]:
    y = x.astype(np.float64)
    peak_lin = float(np.max(np.abs(y)))
    rms_lin = float(np.sqrt(np.mean(y * y)))
    peak_dbfs = float(20.0 * np.log10(peak_lin + 1e-12))
    rms_dbfs = float(20.0 * np.log10(rms_lin + 1e-12))
    crest_db = peak_dbfs - rms_dbfs

    win = max(16, int(1.0 * sr))
    hop = max(8, int(0.25 * sr))
    blk_rms_db = []
    for start in range(0, max(1, y.size - win + 1), hop):
        seg = y[start : start + win]
        r = float(np.sqrt(np.mean(seg * seg)))
        blk_rms_db.append(float(20.0 * np.log10(r + 1e-12)))
    blk_arr = np.asarray(blk_rms_db, dtype=np.float64)
    active = blk_arr[blk_arr > -55.0]
    lra_proxy_db = float(np.percentile(active, 95) - np.percentile(active, 10)) if active.size >= 2 else 0.0

    return {
        "peak_dbfs": peak_dbfs,
        "rms_dbfs": rms_dbfs,
        "crest_db": crest_db,
        "lra_proxy_db": lra_proxy_db,
        "clipped_fraction": float(np.mean(np.abs(y) >= 0.9999)),
        "dc_offset": float(abs(np.mean(y))),
        "active_frame_ratio": float(np.mean(blk_arr > -50.0)),
    }


def compute_spectral_balance(x: np.ndarray, sr: int) -> dict[str, float]:
    nperseg = min(4096, x.size)
    freqs, psd = signal.welch(x.astype(np.float64), fs=sr, nperseg=nperseg)
    total = float(np.sum(psd)) + 1e-18

    def _band_db(lo: float, hi: float) -> float:
        mask = (freqs >= lo) & (freqs < hi)
        pwr = float(np.sum(psd[mask])) if np.any(mask) else 0.0
        return float(10.0 * np.log10(max(pwr / total, 1e-12)))

    centroid = float(np.mean(librosa.feature.spectral_centroid(y=x.astype(np.float32), sr=sr)))
    return {
        "low_db": _band_db(20.0, 250.0),
        "mid_db": _band_db(250.0, 4000.0),
        "high_db": _band_db(4000.0, min(16000.0, 0.5 * sr)),
        "spectral_centroid_hz": centroid,
    }


def compute_harmonicity(x: np.ndarray, sr: int) -> dict[str, float]:
    y = x.astype(np.float32)
    y_harm, _y_perc = librosa.effects.hpss(y)
    total_e = float(np.sum(y * y)) + 1e-12
    harm_ratio = float(np.sum(y_harm * y_harm) / total_e)
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    return {
        "harmonic_ratio": harm_ratio,
        "spectral_flatness": flatness,
    }


def _evaluate_music_sample(x: np.ndarray, sr: int) -> dict[str, float]:
    dr = compute_dynamic_range(x, sr)
    spec = compute_spectral_balance(x, sr)
    harm = compute_harmonicity(x, sr)
    lufs = compute_bs1770_lufs(x, sr)
    return {"lufs": lufs, **dr, **spec, **harm}


def _generate_via_api(client: TestClient, payload: dict) -> dict:
    resp = client.post("/music-generate", json=payload)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    job_id = data["job_id"]

    if data.get("status") != "done" or not data.get("audio_b64"):
        deadline = time.time() + 60.0
        while time.time() < deadline:
            st = client.get(f"/music-status/{job_id}")
            assert st.status_code == 200, st.text
            st_data = st.json()
            if st_data["status"] == "done":
                data["audio_b64"] = st_data["audio_b64"]
                if st_data.get("instrumental_b64") is not None:
                    data["instrumental_b64"] = st_data["instrumental_b64"]
                if st_data.get("vocal_b64") is not None:
                    data["vocal_b64"] = st_data["vocal_b64"]
                data["status"] = "done"
                break
            if st_data["status"] == "error":
                pytest.fail(f"Async music job failed: {st_data.get('error')}")
            time.sleep(0.1)
        assert data.get("status") == "done", "Music generation timed out"

    # Also verify GET /music-status/{job_id} returns done for completed jobs
    st_check = client.get(f"/music-status/{job_id}")
    assert st_check.status_code == 200
    assert st_check.json()["status"] == "done"
    return data


# ── Tests ─────────────────────────────────────────────────────────────


def test_sfx_library_all_10_wavs_valid_and_distinct() -> None:
    with TestClient(app) as client:
        list_resp = client.get("/sfx-list")
        assert list_resp.status_code == 200, list_resp.text
        items = list_resp.json()["items"]
        assert len(items) == 10
        assert [i["id"] for i in items] == EXPECTED_SFX_IDS
        assert all(i["cached"] is True for i in items)

        decoded: dict[str, tuple[np.ndarray, int, dict[str, float]]] = {}
        spectral_profiles: list[np.ndarray] = []

        for sid in EXPECTED_SFX_IDS:
            wav_path = SFX_CACHE_DIR / f"{sid}.wav"
            assert wav_path.exists(), f"Missing cached WAV on disk: {wav_path}"
            assert wav_path.stat().st_size > 44

            sfx_resp = client.get(f"/sfx/{sid}")
            assert sfx_resp.status_code == 200, sfx_resp.text
            payload = sfx_resp.json()
            assert payload["id"] == sid

            audio, sr = _decode_wav_b64(payload["audio_b64"])
            dur = audio.size / float(sr)
            assert sr >= 16000
            assert dur >= 2.0

            dr = compute_dynamic_range(audio, sr)
            spec = compute_spectral_balance(audio, sr)
            assert dr["peak_dbfs"] <= 0.0, f"{sid} clipped: peak={dr['peak_dbfs']:.2f} dBFS"
            assert dr["dc_offset"] < 0.02, f"{sid} DC offset too high: {dr['dc_offset']}"
            assert -45.0 <= dr["rms_dbfs"] <= -5.0, f"{sid} RMS out of range: {dr['rms_dbfs']:.2f}"

            # 16-bin normalized spectral vector for pairwise distinctness
            _, psd = signal.welch(audio.astype(np.float64), fs=sr, nperseg=min(2048, audio.size))
            bins = np.array_split(psd, 16)
            vec = np.asarray([float(np.sum(b)) for b in bins], dtype=np.float64)
            vec /= np.linalg.norm(vec) + 1e-12
            spectral_profiles.append(vec)
            decoded[sid] = (audio, sr, {**dr, **spec})

        # Non-tautological acoustic distinctness assertions
        assert decoded["thunder"][2]["low_db"] > decoded["birds"][2]["low_db"]
        assert decoded["birds"][2]["spectral_centroid_hz"] - decoded["thunder"][2]["spectral_centroid_hz"] >= 500.0
        assert decoded["birds"][2]["spectral_centroid_hz"] - decoded["ocean_waves"][2]["spectral_centroid_hz"] >= 500.0
        assert decoded["dog_barking"][2]["crest_db"] >= 8.0
        assert decoded["cat_meowing"][2]["crest_db"] >= 8.0
        assert decoded["dog_barking"][2]["crest_db"] > decoded["wind"][2]["crest_db"]

        for i in range(len(spectral_profiles)):
            for j in range(i + 1, len(spectral_profiles)):
                cos_sim = float(np.dot(spectral_profiles[i], spectral_profiles[j]))
                assert cos_sim < 0.995, (
                    f"SFX {EXPECTED_SFX_IDS[i]} and {EXPECTED_SFX_IDS[j]} spectrally too similar ({cos_sim:.4f})"
                )

        # Unknown SFX returns 404
        assert client.get("/sfx/unknown_sound_123").status_code == 404


def test_music_variants_across_all_3_modes() -> None:
    with TestClient(app) as client:
        with _temp_voice_profile(client) as profile_id:
            # Verify standalone /music-plan works cleanly
            plan_resp = client.post(
                "/music-plan",
                json={"prompt": "uplifting twilight synth pop", "mode": "hybrid", "bpm": 116},
            )
            assert plan_resp.status_code == 200
            assert plan_resp.json()["bpm"] == 116

            for mode in ("auto", "manual", "hybrid"):
                for variant in ("karaoke", "full_song", "instrumental"):
                    payload = {
                        "mode": mode,
                        "variant": variant,
                        "prompt": "dreamy purple twilight pop melody",
                        "lyrics": "[Verse 1]\nSoft violet clouds drift over the city.",
                        "bpm": 114,
                        "musical_key": "C Major",
                        "genre": "Ambient Pop",
                        "duration_sec": 5.0,
                        "voice_profile_id": profile_id if variant == "full_song" else None,
                    }
                    res = _generate_via_api(client, payload)
                    assert res["mode"] == mode
                    assert res["variant"] == variant

                    mix_audio, mix_sr = _decode_wav_b64(res["audio_b64"])
                    mix_dr = compute_dynamic_range(mix_audio, mix_sr)
                    assert mix_dr["peak_dbfs"] <= 0.0, f"{mode}/{variant} clipped!"
                    assert mix_dr["rms_dbfs"] > -42.0

                    if variant in ("karaoke", "instrumental"):
                        assert not res.get("vocal_b64"), f"{variant} must have zero vocal stem"
                    else:
                        assert res.get("instrumental_b64"), "full_song must return instrumental_b64"
                        assert res.get("vocal_b64"), "full_song must return vocal_b64"
                        inst_audio, _ = _decode_wav_b64(res["instrumental_b64"])
                        voc_audio, _ = _decode_wav_b64(res["vocal_b64"])
                        voc_dr = compute_dynamic_range(voc_audio, mix_sr)
                        assert voc_dr["rms_dbfs"] > -45.0, "full_song vocal stem is silent"

                        n_cmp = min(mix_audio.size, inst_audio.size)
                        diff_rms = float(np.sqrt(np.mean((mix_audio[:n_cmp] - inst_audio[:n_cmp]) ** 2)))
                        assert diff_rms > 1e-3, (
                            f"{mode}/full_song mix does not differ meaningfully from instrumental ({diff_rms})"
                        )

            # Missing voice profile returns 404
            missing_resp = client.post(
                "/music-generate",
                json={
                    "mode": "manual",
                    "variant": "full_song",
                    "prompt": "test track",
                    "voice_profile_id": "nonexistent_profile_xyz",
                    "duration_sec": 5.0,
                },
            )
            assert missing_resp.status_code == 404


def _collect_benchmark_report() -> dict[str, dict[str, float]]:
    ref_vibeace, sr_v = _load_reference_track("vibeace", max_sec=15.0)
    ref_fishin, sr_f = _load_reference_track("fishin", max_sec=15.0)
    ref_inst_metrics = _evaluate_music_sample(ref_vibeace, sr_v)
    ref_song_metrics = _evaluate_music_sample(ref_fishin, sr_f)

    report: dict[str, dict[str, float]] = {
        "ref_vibeace": ref_inst_metrics,
        "ref_fishin": ref_song_metrics,
    }

    with TestClient(app) as client:
        with _temp_voice_profile(client) as profile_id:
            for variant in ("instrumental", "karaoke", "full_song"):
                res = _generate_via_api(
                    client,
                    {
                        "mode": "hybrid",
                        "variant": variant,
                        "prompt": "lush melodic pop with warm synth chords and crisp groove",
                        "lyrics": "Midnight echoes shimmer across the quiet horizon line",
                        "bpm": 112,
                        "musical_key": "A Minor",
                        "genre": "Ambient Pop",
                        "duration_sec": 8.0,
                        "voice_profile_id": profile_id if variant == "full_song" else None,
                    },
                )
                audio, sr = _decode_wav_b64(res["audio_b64"])
                m = _evaluate_music_sample(audio, sr)
                report[variant] = m

                ref = ref_song_metrics if variant == "full_song" else ref_inst_metrics
                assert m["peak_dbfs"] <= 0.0
                assert m["clipped_fraction"] < 0.001
                assert m["dc_offset"] < 0.01
                assert m["active_frame_ratio"] >= 0.70
                assert -28.0 <= m["lufs"] <= -8.0
                assert abs(m["lufs"] - ref["lufs"]) <= 12.0
                assert 6.0 <= m["crest_db"] <= 24.0
                assert m["harmonic_ratio"] >= 0.35
                assert m["spectral_flatness"] <= 0.15
                assert m["low_db"] > -25.0
                assert m["mid_db"] > -30.0
                assert m["high_db"] < -3.0
                assert 200.0 <= m["spectral_centroid_hz"] <= 5000.0

    return report


def test_music_quality_metrics_benchmarked_against_reference_tracks() -> None:
    report = _collect_benchmark_report()
    assert set(report.keys()) == {"ref_vibeace", "ref_fishin", "instrumental", "karaoke", "full_song"}


def test_music_agent_as_judge_rubric() -> None:
    report = _collect_benchmark_report()
    ref_inst = report["ref_vibeace"]
    ref_song = report["ref_fishin"]

    # Deterministic 5-dimension acoustic rubric (1-5 scale)
    scores_by_variant: dict[str, dict[str, int]] = {}
    for variant in ("instrumental", "karaoke", "full_song"):
        m = report[variant]
        ref = ref_song if variant == "full_song" else ref_inst
        lufs_diff = abs(m["lufs"] - ref["lufs"])
        scores = {
            "loudness_and_headroom": 5 if (m["peak_dbfs"] <= -0.3 and m["clipped_fraction"] == 0.0 and lufs_diff <= 6.0) else (4 if lufs_diff <= 10.0 else 3),
            "dynamic_range": 5 if 8.0 <= m["crest_db"] <= 18.0 else (4 if 6.0 <= m["crest_db"] <= 22.0 else 3),
            "spectral_balance": 5 if (m["low_db"] > -18.0 and m["mid_db"] > -18.0 and m["high_db"] < -6.0) else 4,
            "harmonicity_and_artifact_freedom": 5 if (m["harmonic_ratio"] >= 0.55 and m["spectral_flatness"] <= 0.05) else (4 if m["harmonic_ratio"] >= 0.35 else 3),
            "variant_fidelity": 5 if m["active_frame_ratio"] >= 0.85 else 4,
        }
        for dim, val in scores.items():
            assert val >= 3, f"{variant} failed rubric dimension {dim}: {val}"
        mean_score = sum(scores.values()) / float(len(scores))
        assert mean_score >= 3.5, f"{variant} mean rubric score too low: {mean_score}"
        scores_by_variant[variant] = scores

    # Optional / Live Ollama Llama 3.2 Agent-as-Judge evaluation when reachable
    ollama_url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    explicitly_requested = os.getenv("RUN_OLLAMA_JUDGE", "0") == "1"
    run_judge = explicitly_requested
    if not run_judge:
        try:
            with urllib.request.urlopen(f"{ollama_url}/api/tags", timeout=1.5) as r:
                run_judge = r.status == 200
        except Exception:
            run_judge = False

    if run_judge:
        prompt_payload = {
            "model": os.getenv("OLLAMA_MODEL", "llama3.2"),
            "stream": False,
            "format": "json",
            "keep_alive": 0,
            "options": {"temperature": 0.1},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an independent mastering engineer judging AI-generated music against real reference tracks. "
                        "Metric guide: peak_dbfs <= -0.5 with clipped_fraction == 0.0 means clean mastering headroom (no clipping); "
                        "lufs between -24 and -10 is standard streaming loudness; crest_db between 8 and 20 is healthy dynamic range; "
                        "harmonic_ratio >= 0.50 (higher is more tonal/musical, ref_vibeace=0.78, ref_fishin=0.54) and spectral_flatness <= 0.05 mean artifact-free musicality; "
                        "low_db/mid_db/high_db are dB relative to total power (high_db around -18 to -30 dB indicates warm non-harsh highs). "
                        "Reply ONLY with valid JSON: {\"verdict\": \"pass\"|\"fail\", \"overall_score\": 1-5, \"rationale\": \"...\"}"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Reference & generated acoustic metrics:\n{json.dumps(report, indent=2)}\n\n"
                        f"Deterministic rubric scores (1-5):\n{json.dumps(scores_by_variant, indent=2)}\n"
                        "Judge strictly using the metric guide above."
                    ),
                },
            ],
        }
        req = urllib.request.Request(
            f"{ollama_url}/api/chat",
            data=json.dumps(prompt_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                content = body.get("message", {}).get("content", "").strip()
                verdict_obj = json.loads(content)
                if explicitly_requested:
                    # Hard-fail only when user explicitly opted in
                    assert verdict_obj.get("verdict") == "pass", f"Ollama judge rejected output: {verdict_obj}"
                    assert float(verdict_obj.get("overall_score", 0)) >= 3.5
                else:
                    # Advisory: log verdict but don't fail the test on a non-deterministic LLM opinion
                    import warnings
                    if verdict_obj.get("verdict") != "pass":
                        warnings.warn(
                            f"Ollama judge advisory verdict: {verdict_obj.get('verdict')} "
                            f"(score={verdict_obj.get('overall_score')}, rationale={verdict_obj.get('rationale', '')[:120]})",
                            stacklevel=2,
                        )
        except (urllib.error.URLError, TimeoutError) as exc:
            if explicitly_requested:
                pytest.fail(f"RUN_OLLAMA_JUDGE=1 requested but Ollama judge failed: {exc}")


def test_music_vram_residency_and_cleanup() -> None:
    registered = set(vram_manager.get_status()["registered"])
    assert "music_pipeline" in registered, "music_pipeline must self-register with vram_manager"

    # Evict other subsystems cleanly and verify music_pipeline stays active without deadlocking
    unloaded = vram_manager.free_other_pipelines(keep="music_pipeline")
    assert "music_pipeline" not in unloaded
    assert vram_manager.get_status()["active_subsystem"] == "music_pipeline"

    # Verify calling unload_all() also releases music_pipeline cleanly
    unloaded_all = vram_manager.unload_all()
    assert "music_pipeline" in unloaded_all


def test_music_generate_rejects_voice_profile_path_traversal() -> None:
    with TestClient(app) as client:
        traversal_ids = [
            "../sfx_cache/rain",
            "..\\sfx_cache\\rain",
            "../../etc/passwd",
            "subdir/profile",
            "neural:../rain",
        ]
        for bad_id in traversal_ids:
            for variant in ("full_song", "karaoke"):
                resp = client.post(
                    "/music-generate",
                    json={
                        "mode": "manual",
                        "variant": variant,
                        "prompt": "path traversal security regression test",
                        "voice_profile_id": bad_id,
                        "duration_sec": 4.0,
                    },
                )
                assert resp.status_code == 400, (
                    f"Expected 400 for voice_profile_id={bad_id!r} variant={variant}, "
                    f"got {resp.status_code}: {resp.text[:160]}"
                )

        song_resp = client.post(
            "/generate-song",
            json={
                "prompt": "path traversal security regression test",
                "variant": "full_song",
                "voice_profile_id": "../sfx_cache/rain",
                "duration_sec": 4.0,
            },
        )
        assert song_resp.status_code == 400, (
            f"Expected 400 on /generate-song for traversal ID, got {song_resp.status_code}: {song_resp.text[:160]}"
        )


def test_music_abort_cancels_async_and_midflight_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(app) as client:
        # 1. Async queued/running job + immediate POST /abort
        start_resp = client.post(
            "/music-generate",
            json={
                "mode": "auto",
                "variant": "full_song",
                "prompt": "async abort cancellation regression test",
                "duration_sec": 10.0,
                "async_job": True,
            },
        )
        assert start_resp.status_code == 200, start_resp.text
        job_id = start_resp.json()["job_id"]

        abort_resp = client.post("/abort", json={"request_id": job_id})
        assert abort_resp.status_code == 200, abort_resp.text
        assert abort_resp.json()["aborted"] is True

        final_status = None
        deadline = time.time() + 10.0
        while time.time() < deadline:
            st = client.get(f"/music-status/{job_id}")
            assert st.status_code == 200, st.text
            st_data = st.json()
            if st_data["status"] not in ("queued", "generating"):
                final_status = st_data
                break
            time.sleep(0.05)

        assert final_status is not None, "Aborted async job did not reach terminal state"
        assert final_status["status"] == "error", f"Expected aborted job status=='error', got {final_status}"
        assert "aborted" in (final_status.get("error") or "").lower()

        # 2. Mid-flight abort_all() during Stage 1 procedural synth must abort (499) and skip Stage 2 vocals
        orig_synth_inst = music_pipeline_mod._synthesize_procedural_instrumental
        orig_synth_voc = music_pipeline_mod._synthesize_procedural_vocals
        vocal_called = False

        def _aborting_inst(*args, **kwargs):
            abort_manager.abort_all()
            return orig_synth_inst(*args, **kwargs)

        def _spy_voc(*args, **kwargs):
            nonlocal vocal_called
            vocal_called = True
            return orig_synth_voc(*args, **kwargs)

        monkeypatch.setattr(music_pipeline_mod, "_synthesize_procedural_instrumental", _aborting_inst)
        monkeypatch.setattr(music_pipeline_mod, "_synthesize_procedural_vocals", _spy_voc)

        mid_resp = client.post(
            "/music-generate",
            json={
                "mode": "auto",
                "variant": "full_song",
                "prompt": "midflight abort test",
                "duration_sec": 5.0,
                "async_job": False,
            },
        )
        assert mid_resp.status_code == 499, f"Expected 499 on mid-flight abort, got {mid_resp.status_code}: {mid_resp.text}"
        assert "aborted" in mid_resp.text.lower()
        assert vocal_called is False, "Stage 2 vocal synthesis must not run after Stage 1 abort"

        # 3. Abort inside _run_musicgen_instrumental must NOT fall back to procedural synth
        fallback_called = False

        def _mock_mg_abort(musicgen_prompt: str, duration_sec: float, request_id: str) -> np.ndarray:
            abort_manager.abort(request_id)
            raise RuntimeError(f"Music generation aborted (request {request_id})")

        def _spy_inst_fallback(*args, **kwargs):
            nonlocal fallback_called
            fallback_called = True
            return orig_synth_inst(*args, **kwargs)

        monkeypatch.setattr(pipeline_manager, "mock_mode", False)
        monkeypatch.setattr(music_pipeline_mod.music_pipeline, "_run_musicgen_instrumental", _mock_mg_abort)
        monkeypatch.setattr(music_pipeline_mod, "_synthesize_procedural_instrumental", _spy_inst_fallback)

        mg_resp = client.post(
            "/music-generate",
            json={
                "mode": "auto",
                "variant": "instrumental",
                "prompt": "musicgen abort no fallback test",
                "duration_sec": 4.0,
                "async_job": False,
            },
        )
        assert mg_resp.status_code == 499, f"Expected 499 on MusicGen abort, got {mg_resp.status_code}: {mg_resp.text}"
        assert fallback_called is False, "Procedural synth fallback must not run when MusicGen is aborted"


def test_music_status_includes_optional_stems_when_done() -> None:
    with TestClient(app) as client:
        start_resp = client.post(
            "/music-generate",
            json={
                "mode": "auto",
                "variant": "full_song",
                "prompt": "async status stems test",
                "duration_sec": 4.0,
                "async_job": True,
            },
        )
        assert start_resp.status_code == 200, start_resp.text
        job_id = start_resp.json()["job_id"]

        deadline = time.time() + 15.0
        final_status = None
        while time.time() < deadline:
            st = client.get(f"/music-status/{job_id}")
            assert st.status_code == 200, st.text
            st_data = st.json()
            if st_data["status"] == "done":
                final_status = st_data
                break
            if st_data["status"] == "error":
                pytest.fail(f"Async full_song failed: {st_data}")
            time.sleep(0.05)

        assert final_status is not None
        assert final_status["audio_b64"].startswith("data:audio/wav;base64,")
        assert final_status["instrumental_b64"].startswith("data:audio/wav;base64,")
        assert final_status["vocal_b64"].startswith("data:audio/wav;base64,")


def test_suggest_chords_from_key_major_and_minor_triads() -> None:
    assert acestep_pipeline_mod.suggest_chords_from_key("C Major", length=7) == [
        "C", "Dm", "Em", "F", "G", "Am", "Bdim"
    ]
    assert acestep_pipeline_mod.suggest_chords_from_key("A Minor", length=7) == [
        "Am", "Bdim", "C", "Dm", "Em", "F", "G"
    ]
    assert acestep_pipeline_mod.suggest_chords_from_key("A Minor", length=4) == [
        "Am", "Bdim", "C", "Dm"
    ]
    assert acestep_pipeline_mod.suggest_chords_from_key("G Major", length=4) == [
        "G", "Am", "Bm", "C"
    ]
    assert acestep_pipeline_mod.suggest_chords_from_key("E Minor", length=4) == [
        "Em", "F#dim", "G", "Am"
    ]
    assert acestep_pipeline_mod.suggest_chords_from_key("A Harmonic Minor", length=7) == [
        "Am", "Bdim", "Caug", "Dm", "E", "F", "G#dim"
    ]
    assert acestep_pipeline_mod.suggest_chords_from_key("Bb Major", length=4) == [
        "Bb", "Cm", "Dm", "Eb"
    ]
    assert len(acestep_pipeline_mod.suggest_chords_from_key("A Minor", length=10)) == 10


def test_acestep_status_and_suggest_chords_endpoints() -> None:
    assert "acestep_pipeline" in set(vram_manager.get_status()["registered"])

    with TestClient(app) as client:
        st_resp = client.get("/acestep-status")
        assert st_resp.status_code == 200, st_resp.text
        st = st_resp.json()
        assert isinstance(st["loaded"], bool)
        assert isinstance(st["loading"], bool)
        assert st["dtype"] in ("bfloat16", "float32")
        assert st["offload"] == "cpu_offload"

        minor_resp = client.post("/suggest-chords", json={"anchor_key": "A Minor", "num_chords": 4})
        assert minor_resp.status_code == 200, minor_resp.text
        minor_data = minor_resp.json()
        assert minor_data["anchor_key"] == "A Minor"
        assert minor_data["suggested_chords"] == ["Am", "Bdim", "C", "Dm"]
        assert minor_data["source"] == "diatonic_python_fallback"

        major_resp = client.post("/suggest-chords", json={"anchor_key": "C Major", "num_chords": 7})
        assert major_resp.status_code == 200, major_resp.text
        assert major_resp.json()["suggested_chords"] == ["C", "Dm", "Em", "F", "G", "Am", "Bdim"]

        song_resp = client.post(
            "/generate-song",
            json={
                "prompt": "ambient twilight synth pop",
                "lyrics": "[Verse]\nSoft purple light",
                "duration_sec": 3.0,
                "anchor_key": "A Minor",
                "chord_prog": ["Am", "F", "C", "G"],
                "song_structure": "[Intro] -> [Verse]",
                "include_stems": True,
                "variant": "full_song",
                "quality": "balanced",
            },
        )
        assert song_resp.status_code == 200, song_resp.text
        song_data = song_resp.json()
        audio, sr = _decode_wav_b64(song_data["audio_b64"])
        assert sr >= 16000
        assert audio.size >= sr * 2
        assert song_data["instrumental_b64"].startswith("data:audio/wav;base64,")
        assert song_data["karaoke_b64"].startswith("data:audio/wav;base64,")


def test_acestep_pipeline_manager_gpu_lock_and_generate_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = acestep_pipeline_mod.AceStepPipelineManager()

    # Dynamic mock-mode check respects pipeline_manager.mock_mode and MOCK_INPAINT
    monkeypatch.setattr(pipeline_manager, "mock_mode", False)
    monkeypatch.setenv("MOCK_INPAINT", "0")
    assert acestep_pipeline_mod._is_mock_mode() is False

    monkeypatch.setenv("MOCK_INPAINT", "1")
    assert acestep_pipeline_mod._is_mock_mode() is True
    monkeypatch.setenv("MOCK_INPAINT", "0")
    monkeypatch.setattr(pipeline_manager, "mock_mode", True)
    assert acestep_pipeline_mod._is_mock_mode() is True

    # Non-mock branch: verify vram_manager.gpu_lock -> mgr._lock are both held during generate()
    monkeypatch.setattr(pipeline_manager, "mock_mode", False)
    monkeypatch.setenv("MOCK_INPAINT", "0")

    lock_observations: list[tuple[bool, bool]] = []
    chunk_calls: list[dict] = []

    def _fake_ensure_loaded() -> None:
        pass

    def _fake_run_chunks(**kwargs) -> tuple[np.ndarray, int]:
        chunk_calls.append(kwargs)
        other_gpu_free: list[bool] = []
        other_mgr_free: list[bool] = []

        def _probe() -> None:
            got_gpu = vram_manager.gpu_lock.acquire(blocking=False)
            if got_gpu:
                vram_manager.gpu_lock.release()
            got_mgr = mgr._lock.acquire(blocking=False)
            if got_mgr:
                mgr._lock.release()
            other_gpu_free.append(got_gpu)
            other_mgr_free.append(got_mgr)

        t = threading.Thread(target=_probe)
        t.start()
        t.join(timeout=5.0)
        lock_observations.append((other_gpu_free[0], other_mgr_free[0]))

        sr = 48000
        dur = float(kwargs["duration_sec"])
        n_samples = int(sr * dur)
        tt = np.linspace(0.0, dur, n_samples, endpoint=False, dtype=np.float32)
        wave = (0.25 * np.sin(2.0 * np.pi * 220.0 * tt))[:, None].astype(np.float32)
        return wave, sr

    monkeypatch.setattr(mgr, "_ensure_loaded", _fake_ensure_loaded)
    monkeypatch.setattr(mgr, "_run_chunks", _fake_run_chunks)

    res_with_stems = mgr.generate(
        prompt="sunset synthwave",
        lyrics="Neon horizon",
        duration_sec=2.0,
        anchor_key="A Minor",
        chord_prog=["Am", "F", "C", "G"],
        allow_riffs=True,
        bpm=118,
        variant="full_song",
        quality="high",
        seed=42,
        song_structure="[Intro] -> [Chorus]",
        include_stems=True,
    )
    assert len(chunk_calls) == 2
    assert chunk_calls[0]["num_steps"] == acestep_pipeline_mod._QUALITY_STEPS["high"]
    assert chunk_calls[0]["instrumental"] is False
    assert chunk_calls[1]["instrumental"] is True
    assert lock_observations == [(False, False), (False, False)], (
        f"Expected both vram_manager.gpu_lock and mgr._lock held by generating thread, got {lock_observations}"
    )
    assert res_with_stems["generated_by"] == "acestep_v1_5_official"
    assert res_with_stems["model"] == acestep_pipeline_mod.ACESTEP_MODEL_NAME
    assert res_with_stems["sample_rate"] == 48000
    assert res_with_stems["duration_actual"] == 2.0
    assert "Song structure: [Intro] -> [Chorus]" in res_with_stems["chord_fragment"]
    assert "Am - F - C - G" in res_with_stems["chord_fragment"]
    assert res_with_stems["audio_b64"].startswith("data:audio/wav;base64,")
    assert res_with_stems["instrumental_b64"].startswith("data:audio/wav;base64,")
    assert res_with_stems["karaoke_b64"].startswith("data:audio/wav;base64,")

    # Verify include_stems=False skips second stem generation
    chunk_calls.clear()
    res_no_stems = mgr.generate(
        prompt="sunset synthwave",
        duration_sec=2.0,
        variant="full_song",
        quality="ultra",
        seed=42,
        include_stems=False,
    )
    assert len(chunk_calls) == 1
    assert chunk_calls[0]["num_steps"] == acestep_pipeline_mod._QUALITY_STEPS["ultra"]
    assert res_no_stems["instrumental_b64"] is None
    assert res_no_stems["karaoke_b64"] is None

