"""Strict opaque-box response schema validators matching PROJECT.md § Interface Contracts."""

from __future__ import annotations

import math
from typing import Any


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _assert_non_empty_str(value: Any, label: str) -> None:
    assert isinstance(value, str) and value.strip(), f"{label}: expected non-empty str, got {value!r}"


def _assert_keys(body: dict[str, Any], keys: list[str], context: str) -> None:
    assert isinstance(body, dict), f"{context}: expected dict, got {type(body).__name__}"
    missing = [k for k in keys if k not in body]
    assert not missing, f"{context}: missing required keys {missing}; got keys {sorted(body.keys())}"


def validate_worker_health(body: dict[str, Any]) -> None:
    _assert_keys(body, ["status", "cuda_available"], "worker /health")
    _assert_non_empty_str(body["status"], "worker /health status")
    assert isinstance(body["cuda_available"], bool)
    if body["cuda_available"]:
        _assert_keys(body, ["vram_total_mb", "vram_free_mb"], "worker /health (cuda)")
        assert _is_number(body["vram_total_mb"]) and float(body["vram_total_mb"]) > 0
        assert _is_number(body["vram_free_mb"]) and 0.0 <= float(body["vram_free_mb"]) <= float(body["vram_total_mb"])
    if "vram" in body and body["vram"] is not None:
        assert isinstance(body["vram"], dict), "worker /health vram must be dict"
        assert isinstance(body["vram"].get("registered"), list), "worker /health vram.registered must be list"


def validate_express_health(body: dict[str, Any]) -> None:
    _assert_keys(body, ["server", "ollama", "aiWorker"], "express /api/health")
    assert body["server"] == "ok"
    assert isinstance(body["ollama"], dict) and isinstance(body["ollama"].get("reachable"), bool)
    assert isinstance(body["aiWorker"], dict) and isinstance(body["aiWorker"].get("reachable"), bool)


def validate_stamp_blend_assist_response(body: dict[str, Any]) -> None:
    required = [
        "positivePrompt",
        "negativePrompt",
        "presetId",
        "recommendedStrength",
        "recommendedGuidance",
        "recommendedSteps",
        "recommendedFeatherPx",
        "recommendedColorMatch",
        "enhancedBy",
        "model",
    ]
    _assert_keys(body, required, "/api/stamp-blend-assist")
    _assert_non_empty_str(body["positivePrompt"], "positivePrompt")
    assert isinstance(body["negativePrompt"], str)
    _assert_non_empty_str(body["presetId"], "presetId")
    assert _is_number(body["recommendedStrength"]) and 0.0 <= float(body["recommendedStrength"]) <= 1.0
    assert _is_number(body["recommendedGuidance"]) and float(body["recommendedGuidance"]) > 0.0
    assert _is_int(body["recommendedSteps"]) and body["recommendedSteps"] >= 1
    assert _is_number(body["recommendedFeatherPx"]) and float(body["recommendedFeatherPx"]) >= 0.0
    assert _is_number(body["recommendedColorMatch"]) and 0.0 <= float(body["recommendedColorMatch"]) <= 1.0
    assert body["enhancedBy"] in {"ollama", "fallback"}
    _assert_non_empty_str(body["model"], "model")
    if "hasFaceHint" in body and body["hasFaceHint"] is not None:
        assert isinstance(body["hasFaceHint"], bool)
    if "presetLabel" in body and body["presetLabel"] is not None:
        _assert_non_empty_str(body["presetLabel"], "presetLabel")
    if "reasoning" in body and body["reasoning"] is not None:
        _assert_non_empty_str(body["reasoning"], "reasoning")


def validate_gan_refine_blend_worker_response(body: dict[str, Any]) -> None:
    required = ["result_b64", "faces_detected", "gfpgan_applied", "lama_applied", "elapsed_ms"]
    _assert_keys(body, required, "worker /gan-refine-blend")
    assert isinstance(body["result_b64"], str) and body["result_b64"].startswith("data:image/")
    assert _is_int(body["faces_detected"]) and body["faces_detected"] >= 0
    assert isinstance(body["gfpgan_applied"], bool)
    assert isinstance(body["lama_applied"], bool)
    assert _is_number(body["elapsed_ms"]) and float(body["elapsed_ms"]) >= 0.0


def validate_gan_refine_blend_express_response(body: dict[str, Any]) -> None:
    required = ["resultB64", "facesDetected", "gfpganApplied", "lamaApplied", "elapsedMs"]
    _assert_keys(body, required, "express /api/gan-refine-blend")
    assert isinstance(body["resultB64"], str) and body["resultB64"].startswith("data:image/")
    assert _is_int(body["facesDetected"]) and body["facesDetected"] >= 0
    assert isinstance(body["gfpganApplied"], bool)
    assert isinstance(body["lamaApplied"], bool)
    assert _is_number(body["elapsedMs"]) and float(body["elapsedMs"]) >= 0.0


def validate_voice_train_response(body: dict[str, Any]) -> None:
    required = ["job_id", "profile_id", "status", "epochs", "learning_rate"]
    _assert_keys(body, required, "/api/voice-train")
    _assert_non_empty_str(body["job_id"], "job_id")
    _assert_non_empty_str(body["profile_id"], "profile_id")
    assert body["status"] in {"training", "done", "error"}
    assert _is_int(body["epochs"]) and body["epochs"] >= 1
    assert _is_number(body["learning_rate"]) and float(body["learning_rate"]) > 0.0


def validate_voice_train_status_response(body: dict[str, Any]) -> None:
    required = [
        "profile_id",
        "status",
        "current_epoch",
        "total_epochs",
        "loss_history",
        "best_loss",
        "learning_rate",
    ]
    _assert_keys(body, required, "/api/voice-train-status")
    _assert_non_empty_str(body["profile_id"], "profile_id")
    assert body["status"] in {"idle", "training", "done", "error"}
    assert isinstance(body["loss_history"], list)
    assert all(_is_number(x) for x in body["loss_history"]), "loss_history must contain finite numbers"
    assert _is_number(body["best_loss"])
    assert _is_number(body["learning_rate"]) and float(body["learning_rate"]) > 0.0
    assert _is_int(body["current_epoch"]) and body["current_epoch"] >= 0
    assert _is_int(body["total_epochs"]) and body["total_epochs"] >= 0
    if body.get("similarity_score") is not None:
        assert _is_number(body["similarity_score"]) and 0.0 <= float(body["similarity_score"]) <= 100.0


def validate_voice_evaluate_response(body: dict[str, Any]) -> None:
    required = [
        "profile_id",
        "similarity_score",
        "raw_cosine",
        "tier",
        "badge",
        "original_audio_b64",
        "synthesized_audio_b64",
        "recommendation",
    ]
    _assert_keys(body, required, "/api/voice-evaluate")
    _assert_non_empty_str(body["profile_id"], "profile_id")
    assert _is_number(body["similarity_score"]) and 0.0 <= float(body["similarity_score"]) <= 100.0
    assert _is_number(body["raw_cosine"]) and -1.0 <= float(body["raw_cosine"]) <= 1.0
    assert body["tier"] in {"excellent", "good", "poor"}
    _assert_non_empty_str(body["badge"], "badge")
    assert body["recommendation"] in {"accept", "retrain_recommended", "redo_sample_recommended"}
    _assert_non_empty_str(body["original_audio_b64"], "original_audio_b64")
    _assert_non_empty_str(body["synthesized_audio_b64"], "synthesized_audio_b64")


def validate_voice_profile_audio_response(body: dict[str, Any]) -> None:
    _assert_keys(body, ["profile_id", "audio_b64", "sample_rate", "duration_sec"], "/api/voice-profiles/:id/audio")
    _assert_non_empty_str(body["profile_id"], "profile_id")
    _assert_non_empty_str(body["audio_b64"], "audio_b64")
    assert _is_int(body["sample_rate"]) and body["sample_rate"] > 0
    assert _is_number(body["duration_sec"]) and float(body["duration_sec"]) > 0.0


def validate_generate_video_response(body: dict[str, Any]) -> None:
    required = [
        "video_b64",
        "first_frame_b64",
        "num_frames",
        "fps",
        "duration_sec",
        "compiled_backend",
        "cache_hit",
        "elapsed_ms",
        "request_id",
    ]
    _assert_keys(body, required, "/api/generate-video")
    assert isinstance(body["video_b64"], str) and "base64," in body["video_b64"]
    assert isinstance(body["first_frame_b64"], str) and "base64," in body["first_frame_b64"]
    assert _is_int(body["num_frames"]) and body["num_frames"] >= 1
    assert _is_number(body["fps"]) and float(body["fps"]) > 0.0
    assert _is_number(body["duration_sec"]) and float(body["duration_sec"]) > 0.0
    _assert_non_empty_str(body["compiled_backend"], "compiled_backend")
    assert isinstance(body["cache_hit"], bool)
    assert _is_number(body["elapsed_ms"]) and float(body["elapsed_ms"]) >= 0.0
    _assert_non_empty_str(body["request_id"], "request_id")


def validate_video_preview_response(body: dict[str, Any]) -> None:
    _assert_keys(body, ["request_id", "status", "progress"], "/api/video-preview/:requestId")
    _assert_non_empty_str(body["request_id"], "request_id")
    assert body["status"] in {"pending", "generating", "done", "error"}
    assert _is_number(body["progress"]) and 0.0 <= float(body["progress"]) <= 100.0
    if body.get("first_frame_b64") is not None:
        assert isinstance(body["first_frame_b64"], str)


def validate_sfx_list_response(body: dict[str, Any]) -> None:
    _assert_keys(body, ["items"], "/api/sfx-list")
    assert isinstance(body["items"], list) and len(body["items"]) >= 1, "/api/sfx-list: items must be non-empty list"
    for item in body["items"]:
        _assert_keys(item, ["id", "label", "filename", "duration_sec", "sample_rate", "cached"], "sfx item")
        _assert_non_empty_str(item["id"], "sfx item id")
        _assert_non_empty_str(item["label"], "sfx item label")
        _assert_non_empty_str(item["filename"], "sfx item filename")
        assert isinstance(item["cached"], bool)
        assert _is_number(item["duration_sec"]) and float(item["duration_sec"]) > 0.0
        assert _is_int(item["sample_rate"]) and item["sample_rate"] > 0


def validate_sfx_item_response(body: dict[str, Any]) -> None:
    _assert_keys(body, ["id", "label", "audio_b64", "sample_rate", "duration_sec"], "/api/sfx/:id")
    _assert_non_empty_str(body["id"], "sfx id")
    _assert_non_empty_str(body["label"], "sfx label")
    _assert_non_empty_str(body["audio_b64"], "sfx audio_b64")
    assert _is_int(body["sample_rate"]) and body["sample_rate"] > 0
    assert _is_number(body["duration_sec"]) and float(body["duration_sec"]) > 0.0


def validate_music_plan_response(body: dict[str, Any]) -> None:
    required = [
        "title",
        "lyrics",
        "bpm",
        "musicalKey",
        "genre",
        "instrumentPrompt",
        "vocalStyle",
        "enhancedBy",
        "model",
    ]
    _assert_keys(body, required, "/api/music-plan")
    _assert_non_empty_str(body["title"], "title")
    assert isinstance(body["lyrics"], str)
    assert _is_int(body["bpm"]) and 40 <= body["bpm"] <= 240
    _assert_non_empty_str(body["musicalKey"], "musicalKey")
    _assert_non_empty_str(body["genre"], "genre")
    _assert_non_empty_str(body["instrumentPrompt"], "instrumentPrompt")
    _assert_non_empty_str(body["vocalStyle"], "vocalStyle")
    assert body["enhancedBy"] in {"ollama", "fallback"}
    _assert_non_empty_str(body["model"], "model")


def validate_music_generate_response(body: dict[str, Any]) -> None:
    required = ["job_id", "status", "variant", "mode", "duration_sec", "sample_rate"]
    _assert_keys(body, required, "/api/music-generate")
    _assert_non_empty_str(body["job_id"], "job_id")
    _assert_non_empty_str(body["status"], "status")
    assert body["variant"] in {"karaoke", "full_song", "instrumental"}
    assert body["mode"] in {"auto", "manual", "hybrid"}
    assert _is_number(body["duration_sec"]) and float(body["duration_sec"]) >= 0.0
    assert _is_int(body["sample_rate"]) and body["sample_rate"] > 0


def validate_music_status_response(body: dict[str, Any]) -> None:
    _assert_keys(body, ["job_id", "status", "progress"], "/api/music-status/:jobId")
    _assert_non_empty_str(body["job_id"], "job_id")
    assert body["status"] in {"queued", "generating", "done", "error"}
    assert _is_number(body["progress"]) and 0.0 <= float(body["progress"]) <= 100.0
