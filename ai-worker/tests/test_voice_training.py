"""Test Suite 2: Voice model training, similarity evaluation, and adversarial sanity loop."""

from __future__ import annotations

import base64
import io
import math
import os
import struct
import sys
import time
import wave
from pathlib import Path

import torch
from fastapi.testclient import TestClient

os.environ["MOCK_INPAINT"] = "1"
AI_WORKER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI_WORKER_DIR))

from main import app  # noqa: E402
from voice_pipeline import (  # noqa: E402
    VOICE_PROFILES_DIR,
    evaluate_similarity,
    get_training_status,
    score_to_tier_badge,
    train_voice_model,
    voice_pipeline,
)


def _make_test_wav_bytes(freq_hz: float = 210.0, duration_sec: float = 0.45, sr: int = 22050) -> bytes:
    """Create a valid non-silent 16-bit mono PCM WAV with harmonic overtones."""
    n = int(sr * duration_sec)
    samples = []
    for i in range(n):
        t = i / sr
        val = (
            0.55 * math.sin(2.0 * math.pi * freq_hz * t)
            + 0.25 * math.sin(2.0 * math.pi * (2.0 * freq_hz) * t)
            + 0.12 * math.sin(2.0 * math.pi * (3.0 * freq_hz) * t)
        )
        samples.append(max(-32767, min(32767, int(val * 18000))))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<" + "h" * n, *samples))
    return buf.getvalue()


def _make_test_wav_b64(freq_hz: float = 210.0, duration_sec: float = 0.45) -> str:
    raw = _make_test_wav_bytes(freq_hz=freq_hz, duration_sec=duration_sec)
    return "data:audio/wav;base64," + base64.b64encode(raw).decode("ascii")


def _decode_data_url_wav(data_url: str) -> tuple[int, int, bytes]:
    raw_b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = base64.b64decode(raw_b64)
    with wave.open(io.BytesIO(raw), "rb") as wf:
        return wf.getframerate(), wf.getnframes(), raw


def _create_profile(client: TestClient, name: str = "Test Speaker", freq_hz: float = 210.0) -> str:
    resp = client.post(
        "/voice-profiles",
        json={"name": name, "audio_b64": _make_test_wav_b64(freq_hz=freq_hz)},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["profile"]["id"]


def test_module_wrappers_epoch_progression_and_monotonic_loss() -> None:
    prof = voice_pipeline.save_profile(_make_test_wav_bytes(195.0), "Module Wrapper Test")
    pid = prof["id"]
    try:
        idle = get_training_status(pid)
        assert idle["status"] == "idle"
        assert idle["profile_id"] == pid

        res = train_voice_model(pid, epochs=8, learning_rate=0.001, mock_mode=True)
        assert res["status"] == "done"
        assert res["current_epoch"] == 8
        assert res["total_epochs"] == 8
        losses = res["loss_history"]
        assert len(losses) == 8
        assert losses[-1] < losses[0]
        assert all(b < a for a, b in zip(losses, losses[1:])), f"Non-monotonic losses: {losses}"
        assert res["best_loss"] == min(losses)

        model_path = Path(res["model_path"])
        assert model_path.exists()
        loaded_tensors = torch.load(model_path, map_location="cpu", weights_only=True)
        assert "speaker_embedding" in loaded_tensors

        polled = get_training_status(pid)
        assert polled["status"] == "done"
        assert polled["loss_history"] == losses
    finally:
        voice_pipeline.delete_profile(pid)


def test_evaluate_similarity_scoring_thresholds_and_audio_playback() -> None:
    tier_hi, badge_hi, rec_hi = score_to_tier_badge(94.2)
    assert tier_hi == "excellent"
    assert "94%" in badge_hi
    assert rec_hi == "accept"

    tier_mid, badge_mid, rec_mid = score_to_tier_badge(82.0)
    assert tier_mid == "good"
    assert "82%" in badge_mid
    assert rec_mid == "retrain_recommended"

    tier_lo, badge_lo, rec_lo = score_to_tier_badge(64.5)
    assert tier_lo == "poor"
    assert rec_lo == "redo_sample_recommended"

    prof = voice_pipeline.save_profile(_make_test_wav_bytes(225.0), "Similarity Eval Test")
    pid = prof["id"]
    try:
        untrained_eval = evaluate_similarity(pid, test_text="Sanity check one.", iteration=1, mock_mode=True)
        assert 0.0 <= untrained_eval["similarity_score"] <= 100.0
        assert -1.0 <= untrained_eval["raw_cosine"] <= 1.0

        train_voice_model(pid, epochs=10, learning_rate=0.0008, mock_mode=True)
        trained_eval = evaluate_similarity(pid, test_text="Sanity check two.", iteration=1, mock_mode=True)

        assert 0.0 <= trained_eval["similarity_score"] <= 100.0
        assert trained_eval["similarity_score"] >= untrained_eval["similarity_score"]
        assert trained_eval["tier"] in {"excellent", "good", "poor"}
        assert trained_eval["recommendation"] in {
            "accept",
            "retrain_recommended",
            "redo_sample_recommended",
        }

        sr_orig, frames_orig, _ = _decode_data_url_wav(trained_eval["original_audio_b64"])
        sr_syn, frames_syn, raw_syn = _decode_data_url_wav(trained_eval["synthesized_audio_b64"])
        assert sr_orig == 22050 and frames_orig > 1000
        assert sr_syn == 22050 and frames_syn > 1000

        # Ensure synthesized audio is non-silent
        pcm_samples = struct.unpack("<" + "h" * frames_syn, raw_syn[44 : 44 + frames_syn * 2])
        assert max(abs(s) for s in pcm_samples) > 100
    finally:
        voice_pipeline.delete_profile(pid)


def test_fastapi_voice_train_async_polling_evaluate_and_audio_endpoints() -> None:
    with TestClient(app) as client:
        pid = _create_profile(client, "FastAPI Async Speaker", freq_hz=185.0)
        try:
            train_resp = client.post(
                "/voice-train",
                json={"profile_id": pid, "epochs": 6, "learning_rate": 0.0008, "sync": False},
            )
            assert train_resp.status_code == 200, train_resp.text
            train_body = train_resp.json()
            assert train_body["profile_id"] == pid
            assert train_body["status"] in {"training", "done"}
            assert train_body["epochs"] == 6

            status_body = None
            for _ in range(50):
                st_resp = client.get(f"/voice-train-status/{pid}")
                assert st_resp.status_code == 200
                status_body = st_resp.json()
                if status_body["status"] == "done":
                    break
                time.sleep(0.02)

            assert status_body is not None
            assert status_body["status"] == "done"
            assert status_body["current_epoch"] == 6
            assert len(status_body["loss_history"]) == 6
            assert status_body["loss_history"][-1] < status_body["loss_history"][0]

            eval_resp = client.post(
                "/voice-evaluate",
                json={"profile_id": pid, "test_text": "Checking live FastAPI endpoint.", "iteration": 1},
            )
            assert eval_resp.status_code == 200, eval_resp.text
            eval_body = eval_resp.json()
            assert eval_body["profile_id"] == pid
            assert "%" in eval_body["badge"]
            assert eval_body["original_audio_b64"].startswith("data:audio/wav;base64,")
            assert eval_body["synthesized_audio_b64"].startswith("data:audio/wav;base64,")

            aud_resp = client.get(f"/voice-profiles/{pid}/audio")
            assert aud_resp.status_code == 200, aud_resp.text
            aud_body = aud_resp.json()
            assert aud_body["profile_id"] == pid
            assert aud_body["sample_rate"] == 22050
            assert aud_body["duration_sec"] > 0.3

            # Unknown profile 404 checks
            assert client.post("/voice-train", json={"profile_id": "missing-id"}).status_code == 404
            assert client.get("/voice-train-status/missing-id").status_code == 404
            assert client.post("/voice-evaluate", json={"profile_id": "missing-id"}).status_code == 404
            assert client.get("/voice-profiles/missing-id/audio").status_code == 404
        finally:
            client.delete(f"/voice-profiles/{pid}")


def test_model_management_rename_retrain_and_clean_delete() -> None:
    with TestClient(app) as client:
        pid = _create_profile(client, "Original Voice Name", freq_hz=205.0)
        try:
            r1 = client.post(
                "/voice-train",
                json={"profile_id": pid, "epochs": 5, "sync": True},
            )
            assert r1.status_code == 200
            lr1 = r1.json()["learning_rate"]

            # Rename
            ren = client.put(f"/voice-profiles/{pid}", json={"name": "Renamed Studio Voice"})
            assert ren.status_code == 200
            profiles = client.get("/voice-profiles").json()["profiles"]
            matched = [p for p in profiles if p["id"] == pid]
            assert len(matched) == 1
            assert matched[0]["name"] == "Renamed Studio Voice"

            # Re-train omitting explicit LR -> automatic LR adjustment
            r2 = client.post(
                "/voice-train",
                json={
                    "profile_id": pid,
                    "epochs": 5,
                    "additional_samples_b64": [_make_test_wav_b64(208.0, 0.45)],
                    "sync": True,
                },
            )
            assert r2.status_code == 200
            lr2 = r2.json()["learning_rate"]
            assert lr2 < lr1

            # Verify extra sample does NOT pollute list_profiles()
            profiles_after = client.get("/voice-profiles").json()["profiles"]
            assert len([p for p in profiles_after if p["id"] == pid]) == 1
            assert (VOICE_PROFILES_DIR / "samples" / pid / "sample_001.wav").exists()

            # Delete cleans up .wav, .meta, .cond.pt, .train.json, samples/{pid}/, and _training_jobs
            del_resp = client.delete(f"/voice-profiles/{pid}")
            assert del_resp.status_code == 200
            assert not (VOICE_PROFILES_DIR / f"{pid}.wav").exists()
            assert not (VOICE_PROFILES_DIR / f"{pid}.cond.pt").exists()
            assert not (VOICE_PROFILES_DIR / f"{pid}.train.json").exists()
            assert not (VOICE_PROFILES_DIR / "samples" / pid).exists()
            assert client.get(f"/voice-train-status/{pid}").status_code == 404
            assert client.get(f"/voice-profiles/{pid}/audio").status_code == 404
        finally:
            voice_pipeline.delete_profile(pid)


def test_adversarial_sanity_redo_loop_adjusted_lr_and_extra_sample() -> None:
    with TestClient(app) as client:
        pid = _create_profile(client, "Adversarial Loop Speaker", freq_hz=230.0)
        try:
            # Iteration 1
            t1 = client.post(
                "/voice-train",
                json={"profile_id": pid, "epochs": 6, "learning_rate": 0.0005, "sync": True},
            )
            assert t1.status_code == 200
            e1 = client.post(
                "/voice-evaluate",
                json={"profile_id": pid, "test_text": "Iteration one check", "iteration": 1},
            )
            assert e1.status_code == 200

            # Redo: attach extra recorded sample + decayed LR
            adjusted_lr = 0.0003
            t2 = client.post(
                "/voice-train",
                json={
                    "profile_id": pid,
                    "epochs": 6,
                    "learning_rate": adjusted_lr,
                    "additional_samples_b64": [_make_test_wav_b64(232.0, 0.45)],
                    "sync": True,
                },
            )
            assert t2.status_code == 200
            assert abs(t2.json()["learning_rate"] - adjusted_lr) < 1e-7

            st2 = client.get(f"/voice-train-status/{pid}").json()
            assert abs(st2["learning_rate"] - adjusted_lr) < 1e-7
            assert st2["sample_count"] == 2

            e2 = client.post(
                "/voice-evaluate",
                json={"profile_id": pid, "test_text": "Iteration two check", "iteration": 2},
            )
            assert e2.status_code == 200
            b2 = e2.json()
            assert b2["similarity_score"] >= e1.json()["similarity_score"] - 5.0
            assert b2["tier"] in {"excellent", "good", "poor"}
            assert b2["synthesized_audio_b64"].startswith("data:audio/wav;base64,")
        finally:
            client.delete(f"/voice-profiles/{pid}")


def test_corrupt_or_tiny_wav_profile_handled_safely() -> None:
    prof = voice_pipeline.save_profile(b"RIFF\x00\x00\x00\x00WAVEfmt ", "Tiny Corrupt Profile")
    pid = prof["id"]
    try:
        res = train_voice_model(pid, epochs=4, learning_rate=0.0005, mock_mode=True)
        assert res["status"] == "done"
        assert len(res["loss_history"]) == 4

        ev = evaluate_similarity(pid, mock_mode=True)
        assert 0.0 <= ev["similarity_score"] < 75.0
        assert ev["tier"] == "poor"
        assert ev["recommendation"] == "redo_sample_recommended"
        assert ev["synthesized_audio_b64"].startswith("data:audio/wav;base64,")

        aud = voice_pipeline.get_profile_audio(pid)
        assert aud["profile_id"] == pid
        assert aud["sample_rate"] == 22050
    finally:
        voice_pipeline.delete_profile(pid)


def test_xtts_real_branch_clones_out_of_inference_mode_and_uses_cond_in_inference() -> None:
    import numpy as np
    from types import SimpleNamespace

    class _SimulatedCudaTensor(torch.Tensor):
        """Tensor wrapper that raises TypeError if .numpy()/np.asarray is called without .cpu()."""

        @staticmethod
        def __new__(cls, data: torch.Tensor):
            raw = data.as_subclass(torch.Tensor).detach().clone()
            return torch.Tensor._make_subclass(cls, raw, require_grad=False)

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if kwargs is None:
                kwargs = {}
            res = super().__torch_function__(func, types, args, kwargs)
            if func is torch.Tensor.cpu:
                return res
            if isinstance(res, torch.Tensor) and not isinstance(res, cls):
                return cls(res)
            return res

        def cpu(self):
            return self.as_subclass(torch.Tensor).detach().clone()

        def numpy(self, *args, **kwargs):
            raise TypeError(
                "can't convert cuda:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first."
            )

        def __array__(self, dtype=None):
            raise TypeError(
                "can't convert cuda:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first."
            )

    class _FakeXtts:
        device = torch.device("cpu")
        gpt = SimpleNamespace(dtype=torch.float32)

        def __init__(self) -> None:
            self.inference_called = False
            self.speaker_emb_shapes: list[tuple[int, ...]] = []
            self.gpt_cond_calls = 0

        @torch.inference_mode()
        def get_conditioning_latents(self, **kwargs):
            assert kwargs.get("librosa_trim_db") is None, (
                f"Expected librosa_trim_db=None, got {kwargs.get('librosa_trim_db')!r}"
            )
            return (
                _SimulatedCudaTensor(torch.ones((1, 4, 8), dtype=torch.float32)),
                _SimulatedCudaTensor(torch.ones((1, 8, 1), dtype=torch.float32)),
            )

        @torch.inference_mode()
        def get_gpt_cond_latents(self, audio, sr, length=30, chunk_length=6):
            assert isinstance(audio, torch.Tensor) and audio.ndim == 2 and audio.shape[0] == 1, (
                f"Expected 2D CPU tensor [1, N], got {type(audio)} shape={getattr(audio, 'shape', None)}"
            )
            assert audio.device.type == "cpu"
            self.gpt_cond_calls += 1
            return _SimulatedCudaTensor(torch.full((1, 4, 8), 1.2, dtype=torch.float32))

        @torch.inference_mode()
        def get_speaker_embedding(self, audio_t, sr):
            assert isinstance(audio_t, torch.Tensor) and audio_t.ndim == 2 and audio_t.shape[0] == 1
            assert audio_t.device.type == "cpu"
            self.speaker_emb_shapes.append(tuple(audio_t.shape))
            base = torch.linspace(0.2, 1.0, 8, dtype=torch.float32)
            base = base / base.norm()
            return _SimulatedCudaTensor(base.view(1, 8, 1))

        def inference(self, text, language, gpt_cond_latent, speaker_embedding, **kwargs):
            self.inference_called = True
            t = np.linspace(0.0, 0.5, 12000, endpoint=False, dtype=np.float32)
            wav_t = torch.from_numpy((0.4 * np.sin(2.0 * np.pi * 215.0 * t)).astype(np.float32))
            return {"wav": _SimulatedCudaTensor(wav_t)}

    # Verify our simulated CUDA tensor guard actually raises if .numpy() is called without .cpu()
    guarded = _SimulatedCudaTensor(torch.zeros(4))
    try:
        guarded.numpy()
        raise AssertionError("Expected TypeError when calling .numpy() on guarded CUDA-like tensor")
    except TypeError:
        pass

    fake_xtts = _FakeXtts()
    fake_tts = SimpleNamespace(synthesizer=SimpleNamespace(tts_model=fake_xtts))

    orig_model = voice_pipeline._tts_model
    orig_name = voice_pipeline._active_model_name
    orig_loaded = voice_pipeline._loaded
    prof = voice_pipeline.save_profile(_make_test_wav_bytes(215.0, 0.7), "Fake XTTS Real Branch")
    pid = prof["id"]
    try:
        voice_pipeline._tts_model = fake_tts
        voice_pipeline._active_model_name = "xtts_v2"
        voice_pipeline._loaded = True

        res = train_voice_model(pid, epochs=5, learning_rate=0.05, mock_mode=False)
        assert res["status"] == "done"
        assert fake_xtts.gpt_cond_calls >= 1
        losses = res["loss_history"]
        assert len(losses) == 5
        assert all(b < a for a, b in zip(losses, losses[1:])), f"Non-monotonic XTTS losses: {losses}"

        # Temporarily disable external speaker embedding so the XTTS get_speaker_embedding path is exercised
        _orig_ext = voice_pipeline._extract_external_speaker_embedding
        voice_pipeline._extract_external_speaker_embedding = lambda *a, **kw: None
        try:
            ev = evaluate_similarity(pid, test_text="Real branch check", iteration=1, mock_mode=False)
        finally:
            voice_pipeline._extract_external_speaker_embedding = _orig_ext
        assert fake_xtts.inference_called is True
        assert len(fake_xtts.speaker_emb_shapes) >= 2
        assert 0.0 <= ev["similarity_score"] <= 100.0
        assert ev["synthesized_audio_b64"].startswith("data:audio/wav;base64,")
    finally:
        voice_pipeline._tts_model = orig_model
        voice_pipeline._active_model_name = orig_name
        voice_pipeline._loaded = orig_loaded
        voice_pipeline.delete_profile(pid)


def test_async_voice_train_invalid_additional_sample_sets_error_status() -> None:
    with TestClient(app) as client:
        pid = _create_profile(client, "Async Bad Redo Speaker", freq_hz=200.0)
        try:
            bad_b64 = "data:audio/wav;base64," + base64.b64encode(b"not-valid-audio-at-all").decode("ascii")
            resp = client.post(
                "/voice-train",
                json={
                    "profile_id": pid,
                    "epochs": 5,
                    "additional_samples_b64": [bad_b64],
                    "sync": False,
                },
            )
            assert resp.status_code == 200, resp.text

            final_status = None
            for _ in range(80):
                st_resp = client.get(f"/voice-train-status/{pid}")
                assert st_resp.status_code == 200
                final_status = st_resp.json()
                if final_status["status"] in {"error", "done"}:
                    break
                time.sleep(0.02)

            assert final_status is not None
            assert final_status["status"] == "error", f"Expected error status, got: {final_status}"
            assert final_status["error"]

            # Profile is not wedged: a valid subsequent training request succeeds
            retry_resp = client.post(
                "/voice-train",
                json={"profile_id": pid, "epochs": 3, "sync": True},
            )
            assert retry_resp.status_code == 200, retry_resp.text
            assert retry_resp.json()["status"] == "done"
        finally:
            client.delete(f"/voice-profiles/{pid}")


def test_concurrent_delete_during_async_training_leaves_zero_zombies() -> None:
    orig_write = voice_pipeline._write_train_state_locked
    mid_epoch_seen = False

    def _slow_write(profile_id: str, state: dict):
        nonlocal mid_epoch_seen
        if state.get("status") == "training" and state.get("current_epoch", 0) >= 1:
            mid_epoch_seen = True
            time.sleep(0.03)
        return orig_write(profile_id, state)

    with TestClient(app) as client:
        pid = _create_profile(client, "Concurrent Delete Speaker", freq_hz=210.0)
        voice_pipeline._write_train_state_locked = _slow_write
        try:
            resp = client.post(
                "/voice-train",
                json={"profile_id": pid, "epochs": 25, "sync": False},
            )
            assert resp.status_code == 200, resp.text

            # Wait until background worker enters epoch loop, then delete concurrently
            for _ in range(50):
                if mid_epoch_seen:
                    break
                time.sleep(0.01)

            del_resp = client.delete(f"/voice-profiles/{pid}")
            assert del_resp.status_code == 200, del_resp.text

            # Allow background thread ample time to finish / abort
            time.sleep(0.25)

            assert not (VOICE_PROFILES_DIR / f"{pid}.wav").exists()
            assert not (VOICE_PROFILES_DIR / f"{pid}.meta").exists()
            assert not (VOICE_PROFILES_DIR / f"{pid}.cond.pt").exists()
            assert not (VOICE_PROFILES_DIR / f"{pid}.cond.pt.tmp").exists()
            assert not (VOICE_PROFILES_DIR / f"{pid}.train.json").exists()
            assert not (VOICE_PROFILES_DIR / "samples" / pid).exists()
            assert list(VOICE_PROFILES_DIR.glob(f"{pid}*")) == []
            with voice_pipeline._train_lock:
                assert pid not in voice_pipeline._training_jobs

            assert client.get(f"/voice-train-status/{pid}").status_code == 404
        finally:
            voice_pipeline._write_train_state_locked = orig_write
            if (VOICE_PROFILES_DIR / f"{pid}.wav").exists():
                voice_pipeline.delete_profile(pid)


def test_post_voice_profiles_rejects_non_audio_bytes() -> None:
    with TestClient(app) as client:
        before_ids = {p["id"] for p in client.get("/voice-profiles").json()["profiles"]}
        bad_payloads = [
            "not-valid-base64!!!@@@",
            "data:audio/wav;base64," + base64.b64encode(b"plain text not audio bytes").decode("ascii"),
            "",
            "data:audio/wav;base64," + base64.b64encode(b"RIFF\x00\x00\x00\x00corruptnotwav").decode("ascii"),
        ]
        for bad_b64 in bad_payloads:
            resp = client.post(
                "/voice-profiles",
                json={"name": "Invalid Upload", "audio_b64": bad_b64},
            )
            assert resp.status_code in {400, 422}, f"Expected 400/422, got {resp.status_code}: {resp.text}"

        after_ids = {p["id"] for p in client.get("/voice-profiles").json()["profiles"]}
        assert after_ids == before_ids


def test_path_traversal_profile_id_rejected() -> None:
    with TestClient(app) as client:
        for bad_id in ("../outside_secret", "..\\outside_secret", "foo/bar", ".hidden"):
            r_train = client.post("/voice-train", json={"profile_id": bad_id})
            assert r_train.status_code in {400, 404}, f"{bad_id} -> {r_train.status_code}"

            r_eval = client.post("/voice-evaluate", json={"profile_id": bad_id})
            assert r_eval.status_code in {400, 404}, f"{bad_id} -> {r_eval.status_code}"

            r_status = client.get(f"/voice-train-status/{bad_id}")
            assert r_status.status_code in {400, 404}, f"{bad_id} -> {r_status.status_code}"

            r_audio = client.get(f"/voice-profiles/{bad_id}/audio")
            assert r_audio.status_code in {400, 404}, f"{bad_id} -> {r_audio.status_code}"

        assert not (VOICE_PROFILES_DIR.parent / "outside_secret.cond.pt").exists()
        assert not (VOICE_PROFILES_DIR.parent / "outside_secret.train.json").exists()


def test_silent_and_degenerate_wav_never_score_good_or_excellent() -> None:
    # 1. Pure silent PCM WAV (1.0s of zeros)
    buf_silent = io.BytesIO()
    with wave.open(buf_silent, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(struct.pack("<" + "h" * 22050, *([0] * 22050)))

    # 2. Constant DC-offset degenerate PCM WAV (1.0s of constant +8000)
    buf_dc = io.BytesIO()
    with wave.open(buf_dc, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(struct.pack("<" + "h" * 22050, *([8000] * 22050)))

    # 3. Ultra-tiny 0.001s WAV (22 samples)
    buf_tiny = io.BytesIO()
    with wave.open(buf_tiny, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(struct.pack("<" + "h" * 22, *([4000] * 22)))

    for label, wav_bytes in (
        ("Silent WAV", buf_silent.getvalue()),
        ("DC WAV", buf_dc.getvalue()),
        ("Tiny 1ms WAV", buf_tiny.getvalue()),
    ):
        prof = voice_pipeline.save_profile(wav_bytes, label)
        pid = prof["id"]
        try:
            train_voice_model(pid, epochs=5, learning_rate=0.0005, mock_mode=True)
            ev = evaluate_similarity(pid, mock_mode=True)
            assert ev["tier"] == "poor", f"{label} unexpectedly scored {ev}"
            assert ev["similarity_score"] < 75.0, f"{label} score too high: {ev['similarity_score']}"
        finally:
            voice_pipeline.delete_profile(pid)


def test_resemblyzer_runs_on_cpu_and_unloads_cleanly() -> None:
    prof = voice_pipeline.save_profile(_make_test_wav_bytes(190.0, 0.8), "CPU Encoder Check")
    pid = prof["id"]
    try:
        evaluate_similarity(pid, mock_mode=True)
        if voice_pipeline._ext_encoder is not None:
            kind, enc = voice_pipeline._ext_encoder
            if kind == "resemblyzer":
                assert enc.device.type == "cpu"
        voice_pipeline.unload()
        assert voice_pipeline._ext_encoder is None
        assert voice_pipeline._ext_encoder_checked is False
    finally:
        voice_pipeline.delete_profile(pid)


def test_approve_and_prune_voice_models_scale_and_http_endpoints(tmp_path, monkeypatch) -> None:
    import voice_pipeline as voice_pipeline_mod

    monkeypatch.setattr(voice_pipeline_mod, "VOICE_PROFILES_DIR", tmp_path)

    p_low = voice_pipeline.save_profile(_make_test_wav_bytes(195.0, 0.7), "Low Sim Unapproved")
    p_light = voice_pipeline.save_profile(_make_test_wav_bytes(205.0, 0.7), "Lightweight Unapproved")
    p_keep = voice_pipeline.save_profile(_make_test_wav_bytes(215.0, 0.7), "High Sim Heavyweight")
    p_approved = voice_pipeline.save_profile(_make_test_wav_bytes(225.0, 0.7), "Approved Low Sim")

    created_ids = [p_low["id"], p_light["id"], p_keep["id"], p_approved["id"]]
    try:
        # Heavyweight (>= 500 KB) vs lightweight (< 500 KB) conditioning payloads
        heavy_tensor = torch.zeros(140_000, dtype=torch.float32)  # ~560 KB
        light_tensor = torch.zeros(1_000, dtype=torch.float32)    # ~4 KB

        for pid, tensor, sim_pct in (
            (p_low["id"], heavy_tensor, 45.0),
            (p_light["id"], light_tensor, 91.0),
            (p_keep["id"], heavy_tensor, 88.5),
            (p_approved["id"], heavy_tensor, 40.0),
        ):
            cond_path = voice_pipeline._cond_path(pid)
            torch.save({"speaker_embedding": tensor}, cond_path)
            with voice_pipeline._train_lock:
                voice_pipeline._write_train_state_locked(
                    pid,
                    {
                        "profile_id": pid,
                        "status": "done",
                        "similarity_score": sim_pct,
                        "approved": False,
                    },
                )

        with TestClient(app) as client:
            # Approve p_approved via HTTP endpoint
            r_bad = client.post("/voice-profiles/bad..id/approve")
            assert r_bad.status_code == 400

            r_missing = client.post("/voice-profiles/nonexistent-id-000/approve")
            assert r_missing.status_code == 404

            r_app = client.post(f"/voice-profiles/{p_approved['id']}/approve")
            assert r_app.status_code == 200, r_app.text
            app_data = r_app.json()
            assert app_data["approved"] is True
            assert app_data["is_heavyweight"] is True

            # Invalid prune threshold (> 1.0) rejected by FastAPI validation
            r_bad_prune = client.post("/voice-profiles/prune", json={"min_similarity": 2.0})
            assert r_bad_prune.status_code == 422

            # Prune with min_similarity=0.72 (must normalize to 72.0% and prune 45.0% + lightweight)
            r_prune = client.post(
                "/voice-profiles/prune",
                json={"min_similarity": 0.72, "delete_unapproved": False},
            )
            assert r_prune.status_code == 200, r_prune.text
            prune_data = r_prune.json()

        assert p_low["id"] in prune_data["pruned_ids"], f"45.0% profile should be pruned at 0.72: {prune_data}"
        assert p_light["id"] in prune_data["pruned_ids"], f"Lightweight profile should be pruned: {prune_data}"
        assert p_keep["id"] in prune_data["kept_ids"], f"88.5% heavyweight should be kept: {prune_data}"
        assert p_approved["id"] in prune_data["kept_ids"], f"Approved profile must never be pruned: {prune_data}"
        assert prune_data["pruned_count"] >= 2
        assert prune_data["freed_bytes"] > 500_000
        assert not voice_pipeline._cond_path(p_low["id"]).exists()
        assert not voice_pipeline._cond_path(p_light["id"]).exists()
        assert voice_pipeline._cond_path(p_keep["id"]).exists()
        assert voice_pipeline._cond_path(p_approved["id"]).exists()

        # delete_unapproved=True removes unapproved .wav/.meta/.train.json while keeping approved
        res_del = voice_pipeline.prune_voice_models(min_similarity=0.95, delete_unapproved=True)
        assert p_keep["id"] in res_del["pruned_ids"]
        assert p_approved["id"] in res_del["kept_ids"]
        assert not (tmp_path / f"{p_keep['id']}.wav").exists()
        assert (tmp_path / f"{p_approved['id']}.wav").exists()
    finally:
        for pid in created_ids:
            voice_pipeline.delete_profile(pid)


def test_xtts_real_branch_handles_overshoot_lr_backtracking_without_divergence() -> None:
    from types import SimpleNamespace

    class _FakeXttsBacktrack:
        device = torch.device("cpu")
        gpt = SimpleNamespace(dtype=torch.float32)

        @torch.inference_mode()
        def get_conditioning_latents(self, **kwargs):
            return (
                torch.ones((1, 4, 8), dtype=torch.float32),
                torch.ones((1, 8, 1), dtype=torch.float32),
            )

        @torch.inference_mode()
        def get_gpt_cond_latents(self, audio, sr, length=30, chunk_length=6):
            return torch.full((1, 4, 8), 1.2, dtype=torch.float32)

        @torch.inference_mode()
        def get_speaker_embedding(self, audio_t, sr):
            base = torch.linspace(0.2, 1.0, 8, dtype=torch.float32)
            return (base / base.norm()).view(1, 8, 1)

    orig_model = voice_pipeline._tts_model
    orig_name = voice_pipeline._active_model_name
    orig_loaded = voice_pipeline._loaded
    prof = voice_pipeline.save_profile(_make_test_wav_bytes(210.0, 0.7), "XTTS Backtrack LR")
    pid = prof["id"]
    try:
        voice_pipeline._tts_model = SimpleNamespace(synthesizer=SimpleNamespace(tts_model=_FakeXttsBacktrack()))
        voice_pipeline._active_model_name = "xtts_v2"
        voice_pipeline._loaded = True

        # Aggressive LR triggers AdamW overshoot -> backtracking/grad fallback + optimizer.state.clear()
        res = train_voice_model(pid, epochs=5, learning_rate=0.25, mock_mode=False)
        assert res["status"] == "done"
        losses = res["loss_history"]
        assert len(losses) == 5
        assert all(b <= a for a, b in zip(losses, losses[1:])), f"Divergent XTTS losses under high LR: {losses}"
        assert losses[-1] < losses[0], f"Expected net decrease over 5 epochs, got {losses}"
    finally:
        voice_pipeline._tts_model = orig_model
        voice_pipeline._active_model_name = orig_name
        voice_pipeline._loaded = orig_loaded
        voice_pipeline.delete_profile(pid)
