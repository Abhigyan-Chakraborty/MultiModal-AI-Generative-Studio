"""M1 unit tests for modular FastAPI routes, lifespan, VRAMManager, and voice_pipeline fixes."""

from __future__ import annotations

import ast
import os
import struct
import sys
import tempfile
import time
import warnings
import wave
from pathlib import Path

from fastapi.testclient import TestClient

os.environ["MOCK_INPAINT"] = "1"
AI_WORKER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI_WORKER_DIR))

from main import app  # noqa: E402
from voice_pipeline import voice_pipeline  # noqa: E402
from vram_manager import VRAMManager, vram_manager  # noqa: E402


EXPECTED_CORE_AND_DOMAIN_ROUTES = {
    ("GET", "/health"),
    ("POST", "/decode-image"),
    ("POST", "/abort"),
    ("POST", "/analyze-media"),
    ("POST", "/inpaint"),
    ("POST", "/synthesize-blend"),
    ("POST", "/lama-erase"),
    ("POST", "/esrgan-upscale"),
    ("POST", "/gfpgan-face"),
    ("POST", "/generate-video"),
    ("POST", "/concatenate-videos"),
    ("GET", "/voice-profiles"),
    ("POST", "/voice-profiles"),
    ("PUT", "/voice-profiles/{profile_id}"),
    ("DELETE", "/voice-profiles/{profile_id}"),
    ("POST", "/tts-generate"),
    ("POST", "/podcast-audio"),
}


def _collect_route_pairs(routes, prefix: str = "") -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for route in routes:
        if hasattr(route, "original_router"):
            ctx = getattr(route, "include_context", None)
            sub_prefix = f"{prefix}{getattr(ctx, 'prefix', '') or ''}"
            pairs.extend(_collect_route_pairs(route.original_router.routes, prefix=sub_prefix))
            continue
        methods = getattr(route, "methods", None)
        path = getattr(route, "path", None)
        if not methods or not path:
            continue
        for method in methods:
            if method in {"HEAD", "OPTIONS"}:
                continue
            pairs.append((method, f"{prefix}{path}"))
    return pairs


def test_routes_are_unique_and_complete() -> None:
    route_pairs = _collect_route_pairs(app.routes)

    assert len(route_pairs) == len(set(route_pairs)), f"Duplicate routes detected: {route_pairs}"
    assert EXPECTED_CORE_AND_DOMAIN_ROUTES.issubset(set(route_pairs))

    openapi_paths = set(app.openapi()["paths"].keys())
    expected_paths = {path for _, path in EXPECTED_CORE_AND_DOMAIN_ROUTES}
    assert expected_paths.issubset(openapi_paths)


def test_lifespan_has_no_on_event_deprecation_warning_and_health_includes_vram() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        with TestClient(app) as client:
            resp = client.get("/health")
            assert resp.status_code == 200
            body = resp.json()
            assert "vram" in body
            for expected_mgr in ("pipeline_manager", "gan_tools", "voice_pipeline", "video_pipeline"):
                assert expected_mgr in body["vram"]["registered"]

    on_event_warnings = [
        str(w.message)
        for w in caught
        if issubclass(w.category, DeprecationWarning) and "on_event" in str(w.message)
    ]
    assert on_event_warnings == []


def test_no_circular_import_main_in_subsystems_or_routers() -> None:
    modules_to_check = [
        "vram_manager.py",
        "image_utils.py",
        "pipeline_manager.py",
        "gan_tools.py",
        "voice_pipeline.py",
        "video_pipeline.py",
        "routes_blend.py",
        "routes_voice.py",
        "routes_video.py",
        "routes_music_sfx.py",
    ]
    for filename in modules_to_check:
        src = (AI_WORKER_DIR / filename).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=filename)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "main", f"Circular 'import main' found in {filename}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "main", f"Circular 'from main import ...' found in {filename}"


def test_vram_manager_registration_eviction_and_error_resilience() -> None:
    mgr = VRAMManager()
    calls: list[str] = []

    def unload_a() -> None:
        calls.append("a")

    def unload_failing() -> None:
        calls.append("failing")
        raise RuntimeError("simulated CUDA cleanup error")

    def unload_b() -> None:
        calls.append("b")

    mgr.register_manager("a", unload_a)
    mgr.register_manager("failing", unload_failing)
    mgr.register_manager("b", unload_b)

    unloaded = mgr.free_other_pipelines(keep="a")
    assert "a" not in calls
    assert "failing" in calls
    assert "b" in calls
    assert unloaded == ["b"]
    assert mgr.get_status()["active_subsystem"] == "a"

    calls.clear()
    unloaded_all = mgr.unload_all()
    assert set(calls) == {"a", "failing", "b"}
    assert set(unloaded_all) == {"a", "b"}
    assert mgr.get_status()["active_subsystem"] is None


def test_global_vram_manager_registers_all_subsystems() -> None:
    registered = set(vram_manager.get_status()["registered"])
    assert {"pipeline_manager", "gan_tools", "voice_pipeline", "video_pipeline"}.issubset(registered)


def test_voice_pipeline_status_model_reflects_loaded_state() -> None:
    orig_loaded = voice_pipeline._loaded
    orig_model = voice_pipeline._active_model_name
    try:
        voice_pipeline.unload()
        status_unloaded = voice_pipeline.get_status()
        assert status_unloaded["loaded"] is False
        assert status_unloaded["model"] is None

        voice_pipeline._loaded = True
        voice_pipeline._active_model_name = "your_tts"
        status_loaded = voice_pipeline.get_status()
        assert status_loaded["loaded"] is True
        assert status_loaded["model"] == "your_tts"
    finally:
        voice_pipeline._loaded = orig_loaded
        voice_pipeline._active_model_name = orig_model


def _write_test_wav(path: Path, sample_count: int = 4410, amplitude: int = 500) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(struct.pack("<" + "h" * sample_count, *([amplitude] * sample_count)))


def test_trimmed_speaker_wav_invalidates_cache_when_source_changes() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "same_profile_stem.wav"
        _write_test_wav(wav_path, sample_count=4410, amplitude=400)

        cached_1 = voice_pipeline._get_trimmed_speaker_wav(str(wav_path))
        cached_1_repeat = voice_pipeline._get_trimmed_speaker_wav(str(wav_path))
        assert cached_1 == cached_1_repeat
        assert Path(cached_1).exists()

        # Modify source file size and mtime
        time.sleep(0.02)
        _write_test_wav(wav_path, sample_count=6615, amplitude=700)
        cached_2 = voice_pipeline._get_trimmed_speaker_wav(str(wav_path))
        assert cached_2 != cached_1
        assert Path(cached_2).exists()

        for p in {cached_1, cached_2}:
            if p != str(wav_path) and os.path.exists(p):
                os.unlink(p)
