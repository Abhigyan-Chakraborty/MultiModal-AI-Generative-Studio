"""Test Suite 3 — Video Generation Optimization, Preview, Per-Character Voices, SFX & Transitions."""

from __future__ import annotations

import base64
import importlib.util
import io
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image

os.environ["MOCK_INPAINT"] = "1"
AI_WORKER_DIR = Path(__file__).resolve().parents[1]
if str(AI_WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(AI_WORKER_DIR))

from main import app  # noqa: E402
import video_pipeline as vp_mod  # noqa: E402
from video_pipeline import VideoPipelineManager, video_pipeline  # noqa: E402
from voice_pipeline import voice_pipeline  # noqa: E402
from vram_manager import vram_manager  # noqa: E402


def _make_sine_wav_bytes(freq_hz: float, duration_sec: float = 0.6, amp: float = 0.45, sr: int = 24000) -> bytes:
    n = int(round(sr * duration_sec))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)
    wave = (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _wav_bytes_to_data_url(wav_bytes: bytes) -> str:
    return "data:audio/wav;base64," + base64.b64encode(wav_bytes).decode("ascii")


def _decode_mp4_audio_and_duration(video_b64: str) -> tuple[np.ndarray, int, float]:
    payload = video_b64.split(",", 1)[1] if "," in video_b64 else video_b64
    mp4_bytes = base64.b64decode(payload)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    fd_mp4, mp4_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd_mp4)
    fd_wav, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd_wav)

    try:
        Path(mp4_path).write_bytes(mp4_bytes)

        # Read exact video duration via MoviePy
        try:
            from moviepy import VideoFileClip
        except ImportError:
            from moviepy.editor import VideoFileClip
        clip = VideoFileClip(mp4_path)
        try:
            duration = float(clip.duration or 0.0)
        finally:
            clip.close()

        subprocess.run(
            [ffmpeg_exe, "-y", "-i", mp4_path, "-vn", "-ac", "1", "-ar", "24000", wav_path],
            check=True,
            capture_output=True,
        )
        audio, sr = sf.read(wav_path)
        return np.asarray(audio, dtype=np.float32), int(sr), duration
    finally:
        for p in (mp4_path, wav_path):
            if os.path.exists(p):
                os.unlink(p)


def test_default_16_frame_2s_8fps_generation_and_preview_fields() -> None:
    video_pipeline.unload()
    client = TestClient(app)

    resp = client.post("/generate-video", json={"prompt": "golden hour ocean waves"})
    assert resp.status_code == 200
    body = resp.json()

    assert body["num_frames"] == 16
    assert body["fps"] == 8.0
    assert abs(body["duration_sec"] - 2.0) < 0.05
    assert body["video_b64"].startswith("data:video/mp4;base64,")
    assert body["first_frame_b64"].startswith("data:image/png;base64,")
    assert body["compiled_backend"]
    assert isinstance(body["cache_hit"], bool)
    assert isinstance(body["request_id"], str) and len(body["request_id"]) > 0

    # Verify first_frame_b64 decodes as valid PNG
    png_raw = base64.b64decode(body["first_frame_b64"].split(",", 1)[1])
    img = Image.open(io.BytesIO(png_raw))
    assert img.size == (640, 384)


def test_pipeline_caching_and_unload_invalidation(monkeypatch) -> None:
    video_pipeline.unload()
    client = TestClient(app)

    r1 = client.post("/generate-video", json={"prompt": "serene mountain lake at sunrise"})
    assert r1.status_code == 200
    assert r1.json()["cache_hit"] is False

    r2 = client.post("/generate-video", json={"prompt": "gentle breeze through pine trees"})
    assert r2.status_code == 200
    assert r2.json()["cache_hit"] is True

    video_pipeline.unload()
    r3 = client.post("/generate-video", json={"prompt": "calm meadow under blue sky"})
    assert r3.status_code == 200
    assert r3.json()["cache_hit"] is False

    # Unit-test real pipeline object reuse in VideoPipelineManager._load_keyframe_pipeline
    mgr = VideoPipelineManager()
    load_count = 0

    class DummyPipe:
        def __init__(self) -> None:
            self.unet = object()

        def to(self, _device):
            return self

        def enable_attention_slicing(self) -> None:
            pass

    class DummyAutoPipeline:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            nonlocal load_count
            load_count += 1
            return DummyPipe()

    import diffusers
    monkeypatch.setattr(diffusers, "AutoPipelineForText2Image", DummyAutoPipeline)
    monkeypatch.setattr(mgr, "_compile_unet_safe", lambda pipe: "aot_eager")
    monkeypatch.setattr(mgr, "_free_other_pipelines", lambda: None)

    p1 = mgr._load_keyframe_pipeline(has_reference=False)
    assert load_count == 1
    assert mgr.get_last_generation_meta()["cache_hit"] is False

    p2 = mgr._load_keyframe_pipeline(has_reference=False)
    assert p2 is p1
    assert load_count == 1
    assert mgr.get_last_generation_meta()["cache_hit"] is True
    assert mgr.get_status()["cache_hits"] == 1

    mgr.unload()
    assert mgr.get_status()["loaded"] is False
    assert mgr.get_status()["compiled_backend"] == "unloaded"


def test_progressive_first_frame_preview_endpoint() -> None:
    client = TestClient(app)

    # Unknown request_id starts as pending
    pending_resp = client.get("/video-preview/unknown-preview-id")
    assert pending_resp.status_code == 200
    pending_body = pending_resp.json()
    assert pending_body["request_id"] == "unknown-preview-id"
    assert pending_body["status"] == "pending"
    assert pending_body["first_frame_b64"] is None
    assert pending_body["progress"] == 0.0

    # Active preview published mid-generation is immediately readable via GET
    live_req = "live-preview-req-1"
    video_pipeline.init_preview(live_req)
    sample_img = Image.new("RGB", (128, 72), (110, 60, 190))
    video_pipeline.publish_first_frame(live_req, sample_img, progress=0.35)

    mid_resp = client.get(f"/video-preview/{live_req}")
    assert mid_resp.status_code == 200
    mid_body = mid_resp.json()
    assert mid_body["status"] == "generating"
    assert mid_body["first_frame_b64"].startswith("data:image/png;base64,")
    assert abs(mid_body["progress"] - 0.35) < 1e-6

    # Completing /generate-video with explicit request_id updates preview to done
    gen_req = "complete-preview-req-2"
    gen_resp = client.post(
        "/generate-video",
        json={"prompt": "starlit desert dunes", "request_id": gen_req},
    )
    assert gen_resp.status_code == 200
    done_resp = client.get(f"/video-preview/{gen_req}")
    assert done_resp.status_code == 200
    done_body = done_resp.json()
    assert done_body["status"] == "done"
    assert done_body["progress"] == 1.0
    assert done_body["first_frame_b64"] == gen_resp.json()["first_frame_b64"]


def test_torch_compile_windows_fallback_and_keyframe_batching(monkeypatch) -> None:
    import torch

    mgr = VideoPipelineManager()
    orig_unet = SimpleNamespace(name="raw_unet")
    pipe = SimpleNamespace(unet=orig_unet)

    # 1. Even if VIDEO_COMPILE_BACKEND=inductor, absence of triton must skip inductor -> aot_eager
    monkeypatch.setenv("VIDEO_COMPILE_BACKEND", "inductor")
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name == "triton" else importlib.util.find_spec.__wrapped__(name) if hasattr(importlib.util.find_spec, "__wrapped__") else object(),
    )
    tried_backends: list[str] = []

    def fake_compile_ok(mod, backend="inductor", mode="default"):
        tried_backends.append(backend)
        return SimpleNamespace(_orig_mod=mod, backend=backend)

    monkeypatch.setattr(torch, "compile", fake_compile_ok)
    chosen = mgr._compile_unet_safe(pipe)
    assert "inductor" not in tried_backends
    assert chosen == "aot_eager"
    assert getattr(pipe, "_compiled_backend") == "aot_eager"

    # 2. If torch.compile raises on aot_eager, falls back cleanly to eager with raw unet
    pipe2 = SimpleNamespace(unet=orig_unet)
    monkeypatch.setenv("VIDEO_COMPILE_BACKEND", "auto")

    def fake_compile_fail(mod, backend="inductor", mode="default"):
        raise RuntimeError("Simulated compiler failure")

    monkeypatch.setattr(torch, "compile", fake_compile_fail)
    chosen2 = mgr._compile_unet_safe(pipe2)
    assert chosen2 == "eager"
    assert pipe2.unet is orig_unet

    # 3. Lazy forward failure unwraps _orig_mod and retries uncompiled
    wrapped_unet = SimpleNamespace(_orig_mod=orig_unet)
    pipe3 = SimpleNamespace(unet=wrapped_unet, _compiled_backend="aot_eager", _orig_unet_ref=orig_unet)
    attempts = 0

    def lazy_failing_call():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("Lazy compile graph break")
        return "ok-unwrapped"

    res = mgr._run_pipe_with_compile_fallback(pipe3, lazy_failing_call)
    assert res == "ok-unwrapped"
    assert attempts == 2
    assert pipe3.unet is orig_unet
    assert pipe3._compiled_backend == "eager"

    # 4. VRAM-gated keyframe batching sizing
    assert VideoPipelineManager.compute_keyframe_batch_size(1200, 4) == 1
    assert VideoPipelineManager.compute_keyframe_batch_size(2800, 4) == 2
    assert VideoPipelineManager.compute_keyframe_batch_size(4500, 3) == 3
    assert VideoPipelineManager.compute_keyframe_batch_size(5000, 6) == 4
    assert VideoPipelineManager.compute_keyframe_batch_size(4500, 1) == 1

    # 5. VRAM manager registration includes video_pipeline
    assert "video_pipeline" in vram_manager.get_status()["registered"]


def test_multi_character_dialogue_sfx_transitions_and_no_clipping(monkeypatch, tmp_path) -> None:
    client = TestClient(app)

    # Generate 2 distinct 16-frame 2s clips
    s1 = client.post("/generate-video", json={"prompt": "calm forest stream at dawn"})
    s2 = client.post("/generate-video", json={"prompt": "warm campfire under starry night sky"})
    assert s1.status_code == 200 and s2.status_code == 200
    v1_b64 = s1.json()["video_b64"]
    v2_b64 = s2.json()["video_b64"]

    # Populate temporary sfx_cache with real WAVs (birds, rain); omit thunder_missing to test graceful fallback
    sfx_dir = tmp_path / "sfx_cache"
    sfx_dir.mkdir(parents=True, exist_ok=True)
    sf.write(sfx_dir / "birds.wav", np.frombuffer(_make_sine_wav_bytes(1200.0, 2.0, 0.25)[44:], dtype=np.int16).astype(np.float32) / 32768.0, 24000)
    sf.write(sfx_dir / "rain.wav", np.frombuffer(_make_sine_wav_bytes(180.0, 2.0, 0.25)[44:], dtype=np.int16).astype(np.float32) / 32768.0, 24000)
    monkeypatch.setattr(vp_mod, "SFX_CACHE_DIR", sfx_dir)

    # Monkeypatch voice_pipeline.generate_speech to verify sequential Person A vs Person B synthesis
    synth_calls: list[dict] = []

    def fake_generate_speech(text="", speaker_wav_path=None, language="en", speed=1.0, speaker_id=None, profile_id=None):
        pid = profile_id or speaker_id or "default"
        synth_calls.append({"text": text, "profile_id": pid})
        freq = 330.0 if "person_a" in pid else 660.0
        return _make_sine_wav_bytes(freq_hz=freq, duration_sec=0.45, amp=0.5), 24000

    monkeypatch.setattr(voice_pipeline, "generate_speech", fake_generate_speech)

    music_b64 = _wav_bytes_to_data_url(_make_sine_wav_bytes(freq_hz=110.0, duration_sec=3.0, amp=0.3))

    cat_resp = client.post(
        "/concatenate-videos",
        json={
            "scenes": [
                {
                    "video_b64": v1_b64,
                    "character_lines": [
                        {
                            "character_name": "Person A",
                            "profile_id": "person_a_voice",
                            "text": "Listen to the birds by the stream.",
                        },
                        {
                            "character_name": "Person B",
                            "profile_id": "person_b_voice",
                            "text": "What a peaceful morning.",
                        },
                    ],
                    "sfx_layers": [{"sfx_id": "birds", "volume": 0.45}],
                    "transition": "cut",
                },
                {
                    "video_b64": v2_b64,
                    "character_lines": [
                        {
                            "character_name": "Person A",
                            "profile_id": "person_a_voice",
                            "text": "Rain is starting near the campfire.",
                        }
                    ],
                    "sfx_layers": [
                        {"sfx_id": "rain", "volume": 0.55},
                        {"sfx_id": "thunder_missing", "volume": 0.5},
                    ],
                    "transition": "crossfade",
                },
            ],
            "music_b64": music_b64,
            "music_volume": 0.25,
            "transition_sec": 0.4,
        },
    )
    assert cat_resp.status_code == 200
    final_b64 = cat_resp.json()["video_b64"]
    assert final_b64.startswith("data:video/mp4;base64,")

    # Verify sequential synthesis order and distinct profiles
    assert [c["profile_id"] for c in synth_calls] == [
        "person_a_voice",
        "person_b_voice",
        "person_a_voice",
    ]

    # Decode final MP4 audio & verify duration, RMS, spectral presence of both voices, and zero clipping
    audio, sr, duration = _decode_mp4_audio_and_duration(final_b64)
    assert sr == 24000
    assert duration < 4.0  # crossfade overlap shortens 2.0 + 2.0 = 4.0s by ~0.4s
    assert duration > 3.2

    rms = float(np.sqrt(np.mean(audio**2)))
    peak = float(np.max(np.abs(audio)))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-12))

    assert rms > 0.02
    assert peak <= 1.0, f"Audio clipped! peak={peak:.4f} ({peak_dbfs:.2f} dBFS)"
    assert peak_dbfs <= 0.0

    # Verify both Person A (330 Hz) and Person B (660 Hz) tones appear in the mixed spectrum
    spectrum = np.abs(np.fft.rfft(audio))
    freqs = np.fft.rfftfreq(audio.size, d=1.0 / sr)
    band_a = float(np.max(spectrum[(freqs >= 315) & (freqs <= 345)]))
    band_b = float(np.max(spectrum[(freqs >= 645) & (freqs <= 675)]))
    noise_floor = float(np.median(spectrum))
    assert band_a > noise_floor * 5.0
    assert band_b > noise_floor * 5.0


def test_aggressive_loud_inputs_never_clip_above_zero_dbfs(monkeypatch, tmp_path) -> None:
    client = TestClient(app)

    s1 = client.post("/generate-video", json={"prompt": "sunlit waterfall in green valley"})
    s2 = client.post("/generate-video", json={"prompt": "bright wildflowers swaying in wind"})
    assert s1.status_code == 200 and s2.status_code == 200

    sfx_dir = tmp_path / "sfx_cache"
    sfx_dir.mkdir(parents=True, exist_ok=True)
    sf.write(sfx_dir / "wind.wav", np.full(24000, 0.9, dtype=np.float32) * np.sin(2 * np.pi * 240 * np.linspace(0, 1, 24000, dtype=np.float32)), 24000)
    monkeypatch.setattr(vp_mod, "SFX_CACHE_DIR", sfx_dir)

    loud_audio_b64 = _wav_bytes_to_data_url(_make_sine_wav_bytes(440.0, 2.0, amp=0.98))
    loud_music_b64 = _wav_bytes_to_data_url(_make_sine_wav_bytes(220.0, 2.0, amp=0.98))

    resp = client.post(
        "/concatenate-videos",
        json={
            "scenes": [
                {
                    "video_b64": s1.json()["video_b64"],
                    "character_lines": [
                        {
                            "character_name": "Narrator",
                            "profile_id": "en-US-AvaMultilingualNeural",
                            "text": "Loud mix stress test.",
                            "audio_b64": loud_audio_b64,
                        }
                    ],
                    "sfx_layers": [{"sfx_id": "wind", "volume": 1.8}],
                    "transition": "fade",
                },
                {
                    "video_b64": s2.json()["video_b64"],
                    "sfx_layers": [{"sfx_id": "wind", "volume": 1.8}],
                    "transition": "fade",
                },
            ],
            "audio_b64": loud_audio_b64,
            "music_b64": loud_music_b64,
            "music_volume": 1.8,
            "transition_sec": 0.3,
        },
    )
    assert resp.status_code == 200
    audio, _, _ = _decode_mp4_audio_and_duration(resp.json()["video_b64"])
    assert np.all(np.isfinite(audio))
    peak = float(np.max(np.abs(audio)))
    assert peak <= 1.0, f"Loud stress mix clipped: peak={peak:.4f}"


def _read_mp4_duration_and_size(video_b64: str) -> tuple[float, tuple[int, int]]:
    payload = video_b64.split(",", 1)[1] if "," in video_b64 else video_b64
    mp4_bytes = base64.b64decode(payload)
    fd_mp4, mp4_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd_mp4)
    try:
        Path(mp4_path).write_bytes(mp4_bytes)
        try:
            from moviepy import VideoFileClip
        except ImportError:
            from moviepy.editor import VideoFileClip
        clip = VideoFileClip(mp4_path)
        try:
            return float(clip.duration or 0.0), (int(clip.size[0]), int(clip.size[1]))
        finally:
            clip.close()
    finally:
        if os.path.exists(mp4_path):
            os.unlink(mp4_path)


def test_mixed_resolution_concatenation_no_duplication_and_exact_duration() -> None:
    client = TestClient(app)

    s1 = client.post(
        "/generate-video",
        json={"prompt": "calm lake reflections", "width": 320, "height": 256, "num_frames": 16, "fps": 8.0},
    )
    s2 = client.post(
        "/generate-video",
        json={"prompt": "mountain sunset glow", "width": 256, "height": 256, "num_frames": 16, "fps": 8.0},
    )
    s3 = client.post(
        "/generate-video",
        json={"prompt": "starlit pine forest", "width": 320, "height": 256, "num_frames": 16, "fps": 8.0},
    )
    assert s1.status_code == 200 and s2.status_code == 200 and s3.status_code == 200

    # 2-scene mixed resolution (2.0s + 2.0s -> exact 4.0s, NOT 6.0s)
    resp2 = client.post(
        "/concatenate-videos",
        json={
            "scenes": [
                {"video_b64": s1.json()["video_b64"], "transition": "cut"},
                {"video_b64": s2.json()["video_b64"], "transition": "cut"},
            ],
        },
    )
    assert resp2.status_code == 200
    dur2, size2 = _read_mp4_duration_and_size(resp2.json()["video_b64"])
    assert size2 == (320, 256)
    assert abs(dur2 - 4.0) < 0.15, f"Mixed-res 2x2s expected ~4.0s, got {dur2:.3f}s"

    # 3-scene mixed resolution (2.0s + 2.0s + 2.0s -> exact 6.0s, NOT 8.0s)
    resp3 = client.post(
        "/concatenate-videos",
        json={
            "scenes": [
                {"video_b64": s1.json()["video_b64"], "transition": "cut"},
                {"video_b64": s2.json()["video_b64"], "transition": "cut"},
                {"video_b64": s3.json()["video_b64"], "transition": "cut"},
            ],
        },
    )
    assert resp3.status_code == 200
    dur3, size3 = _read_mp4_duration_and_size(resp3.json()["video_b64"])
    assert size3 == (320, 256)
    assert abs(dur3 - 6.0) < 0.15, f"Mixed-res 3x2s expected ~6.0s, got {dur3:.3f}s"


def test_synthesize_character_line_rejects_profile_id_path_traversal(monkeypatch, tmp_path) -> None:
    import voice_pipeline as voice_mod

    profiles_dir = tmp_path / "voice_profiles"
    profiles_dir.mkdir(parents=True, exist_ok=True)
    outside_wav = tmp_path / "outside_secret.wav"
    outside_wav.write_bytes(_make_sine_wav_bytes(520.0, duration_sec=0.3, amp=0.4))
    safe_wav = profiles_dir / "valid_clone.wav"
    safe_wav.write_bytes(_make_sine_wav_bytes(390.0, duration_sec=0.3, amp=0.4))

    monkeypatch.setattr(voice_mod, "VOICE_PROFILES_DIR", profiles_dir)

    calls: list[dict] = []

    def fake_generate_speech(text="", speaker_wav_path=None, language="en", speed=1.0, speaker_id=None, profile_id=None):
        calls.append({"speaker_wav_path": speaker_wav_path, "speaker_id": speaker_id, "profile_id": profile_id})
        return _make_sine_wav_bytes(330.0, duration_sec=0.3, amp=0.4), 24000

    monkeypatch.setattr(voice_pipeline, "generate_speech", fake_generate_speech)

    mgr = VideoPipelineManager()

    # Traversal attempt must NEVER resolve outside VOICE_PROFILES_DIR
    mgr._synthesize_character_line("../outside_secret", "traversal check")
    mgr._synthesize_character_line("..\\outside_secret", "windows traversal check")
    assert len(calls) == 2
    for c in calls:
        assert c["speaker_wav_path"] is None
        assert "outside_secret" not in str(c["speaker_id"] or "")

    # Safe neural voice ID passes through to speaker_id fallback cleanly
    mgr._synthesize_character_line("en-US-AvaMultilingualNeural", "neural check")
    assert calls[-1]["speaker_wav_path"] is None
    assert calls[-1]["speaker_id"] == "en-US-AvaMultilingualNeural"

    # Safe cloned profile inside VOICE_PROFILES_DIR resolves speaker_wav_path
    mgr._synthesize_character_line("valid_clone", "cloned check")
    assert calls[-1]["speaker_wav_path"] is not None
    assert Path(calls[-1]["speaker_wav_path"]).resolve() == safe_wav.resolve()


def test_non_finite_float32_audio_sanitized_before_normalization() -> None:
    client = TestClient(app)

    # Build a malformed float32 WAV containing NaN, +Inf, -Inf alongside valid samples
    sr = 24000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    bad_wave = (0.4 * np.sin(2.0 * math.pi * 300.0 * t)).astype(np.float32)
    bad_wave[100] = np.nan
    bad_wave[200] = np.inf
    bad_wave[300] = -np.inf
    buf = io.BytesIO()
    sf.write(buf, bad_wave, sr, format="WAV", subtype="FLOAT")
    bad_wav_bytes = buf.getvalue()
    bad_audio_b64 = _wav_bytes_to_data_url(bad_wav_bytes)

    mgr = VideoPipelineManager()
    decoded = mgr._decode_audio_bytes_to_array(bad_wav_bytes, target_sr=24000)
    assert np.all(np.isfinite(decoded))

    vid_resp = client.post("/generate-video", json={"prompt": "peaceful morning mist"})
    assert vid_resp.status_code == 200
    cat_resp = client.post(
        "/concatenate-videos",
        json={
            "scenes": [
                {
                    "video_b64": vid_resp.json()["video_b64"],
                    "character_lines": [
                        {
                            "character_name": "Speaker",
                            "profile_id": "en-US-AvaMultilingualNeural",
                            "text": "Sanitized audio test",
                            "audio_b64": bad_audio_b64,
                        }
                    ],
                    "transition": "cut",
                }
            ],
            "audio_b64": bad_audio_b64,
        },
    )
    assert cat_resp.status_code == 200
    audio, _, _ = _decode_mp4_audio_and_duration(cat_resp.json()["video_b64"])
    assert np.all(np.isfinite(audio))
    peak = float(np.max(np.abs(audio)))
    assert peak <= 0.96, f"Non-finite audio caused peak overshoot/clipping: peak={peak:.4f}"


def test_update_preview_eviction_and_oom_preserves_torch_compile(monkeypatch) -> None:
    import torch

    # 1. update_preview() must evict oldest entries beyond _max_previews (64)
    mgr = VideoPipelineManager()
    for i in range(80):
        mgr.update_preview(f"upd-{i}", status="generating", progress=0.5)
    assert len(mgr._previews) == mgr._max_previews == 64
    assert "upd-0" not in mgr._previews
    assert "upd-15" not in mgr._previews
    assert "upd-79" in mgr._previews

    # 2. CUDA OOM during batched keyframes falls straight back to bs=1 without unwrapping torch.compile
    call_log: list[tuple[str, int]] = []
    orig_unet = SimpleNamespace(name="raw_unet")
    wrapped_unet = SimpleNamespace(_orig_mod=orig_unet, name="compiled_unet")

    class FakeI2IPipe:
        def __init__(self) -> None:
            self.unet = wrapped_unet
            self._compiled_backend = "aot_eager"
            self._orig_unet_ref = orig_unet

        def __call__(self, **kwargs):
            img_arg = kwargs.get("image")
            bs = len(img_arg) if isinstance(img_arg, list) else 1
            call_log.append(("i2i", bs))
            if bs > 1:
                raise RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB")
            return SimpleNamespace(images=[Image.new("RGB", (64, 64), (50, 90, 140))])

    fake_i2i = FakeI2IPipe()
    mgr2 = VideoPipelineManager()
    mgr2._i2i_pipeline = fake_i2i
    mgr2._compiled_backend = "aot_eager"

    monkeypatch.setattr(mgr2, "_load_animatediff_if_cached", lambda: None)
    monkeypatch.setattr(mgr2, "_load_keyframe_pipeline", lambda has_reference: fake_i2i)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=0: (3000 * 1024 * 1024, 6144 * 1024 * 1024))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    class FakeGenerator:
        def __init__(self, device="cpu") -> None:
            self.device = device

        def manual_seed(self, seed: int):
            return self

    monkeypatch.setattr(torch, "Generator", FakeGenerator)

    ref = Image.new("RGB", (64, 64), (20, 40, 80))
    frames, _, _ = mgr2.generate_clip(
        prompt="calm river valley",
        num_frames=48,
        width=64,
        height=64,
        fps=8.0,
        reference_image=ref,
    )
    assert len(frames) == 48
    # Keyframe 0 (bs=1), batched attempt (bs=2 -> immediate OOM re-raise, NO second bs=2 retry), then bs=1, bs=1
    assert call_log == [("i2i", 1), ("i2i", 2), ("i2i", 1), ("i2i", 1)]
    assert fake_i2i._compiled_backend == "aot_eager"
    assert fake_i2i.unet is wrapped_unet
