"""FastAPI router for voice cloning profiles, TTS generation, and podcast audio."""

from __future__ import annotations

import base64
import io
import threading
import time
import uuid
from typing import Optional

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from pipeline_manager import pipeline_manager
import voice_pipeline as vp_module
from voice_pipeline import VOICE_PROFILES_DIR, voice_pipeline

router = APIRouter(tags=["voice"])


def _require_safe_profile_id(profile_id: str) -> str:
    try:
        return voice_pipeline._validate_profile_id(profile_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class SaveVoiceProfileRequest(BaseModel):
    name: str = Field(..., min_length=1)
    audio_b64: str
    # Optional list of additional audio files (any format, base64-encoded) to merge into the profile
    additional_audio_b64_list: Optional[list[str]] = None


class RenameVoiceProfileRequest(BaseModel):
    name: str = Field(..., min_length=1)


@router.get("/voice-profiles")
def list_voice_profiles() -> dict:
    return {"profiles": voice_pipeline.list_profiles()}


def _decode_any_audio_to_wav_bytes(b64_str: str) -> bytes:
    """Decode a base64 audio string (any format) and return raw 22050 Hz mono WAV bytes.

    Tries soundfile first (WAV/FLAC/OGG/AIFF), then falls back to librosa via a
    temporary file for MP3, M4A, AAC, OPUS, WEBM and other ffmpeg/audioread formats.
    Rejects non-audio or corrupt payloads with ValueError.
    """
    import os
    import tempfile
    import soundfile as sf

    payload = (b64_str.split(",", 1)[1] if "," in b64_str else b64_str).strip()
    if not payload:
        raise ValueError("Empty audio payload")
    raw_bytes = base64.b64decode(payload, validate=True)
    if len(raw_bytes) < 16:
        raise ValueError("Audio payload too small")

    # --- attempt 1: soundfile (fast path, covers WAV / FLAC / OGG / AIFF natively) ---
    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
        if data.shape[0] < 16 or sr <= 0:
            raise ValueError("Empty or too-short audio stream")
        mono = data.mean(axis=1)
        if sr != 22050:
            import librosa
            mono = librosa.resample(mono, orig_sr=sr, target_sr=22050)
        buf = io.BytesIO()
        sf.write(buf, mono.astype(np.float32), 22050, format="WAV", subtype="PCM_16")
        return buf.getvalue()
    except Exception:
        pass  # fall through to librosa temp-file path

    # --- attempt 2: librosa via temp file (handles MP3 / M4A / AAC / OPUS / WEBM) ---
    suffix = ".webm" if "webm" in b64_str[:48].lower() else ".audio"
    tmp_path = tempfile.mktemp(suffix=suffix)
    try:
        with open(tmp_path, "wb") as f:
            f.write(raw_bytes)
        import librosa
        mono, _ = librosa.load(tmp_path, sr=22050, mono=True)
        mono_arr = np.asarray(mono, dtype=np.float32)
        if mono_arr.size < 16:
            raise ValueError("Decoded audio contains insufficient samples")
        buf = io.BytesIO()
        sf.write(buf, mono_arr, 22050, format="WAV", subtype="PCM_16")
        return buf.getvalue()
    except Exception as lib_exc:
        raise ValueError(f"Unsupported or corrupt audio data: {lib_exc}") from lib_exc
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@router.post("/voice-profiles")
def create_voice_profile(req: SaveVoiceProfileRequest) -> dict:
    """Accept one primary audio file plus any number of additional files (any format, any size).

    All files are validated, decoded/resampled to 22050 Hz mono WAV and concatenated
    before the profile is saved. Invalid/non-audio bytes are rejected with HTTP 422.
    """
    clean_name = req.name.strip()
    if not clean_name:
        raise HTTPException(status_code=422, detail="Voice profile name is required.")

    try:
        import soundfile as sf

        # Decode & validate primary audio
        primary_wav = _decode_any_audio_to_wav_bytes(req.audio_b64)

        # If additional files provided, concatenate them all
        if req.additional_audio_b64_list:
            segments: list[np.ndarray] = []
            primary_arr, _ = sf.read(io.BytesIO(primary_wav), dtype="float32")
            if primary_arr.ndim > 1:
                primary_arr = primary_arr.mean(axis=1)
            segments.append(primary_arr.ravel())

            for extra_b64 in req.additional_audio_b64_list:
                try:
                    extra_wav = _decode_any_audio_to_wav_bytes(extra_b64)
                    arr, _ = sf.read(io.BytesIO(extra_wav), dtype="float32")
                    if arr.ndim > 1:
                        arr = arr.mean(axis=1)
                    segments.append(arr.ravel())
                except Exception:
                    continue

            combined = np.concatenate(segments)
            buf = io.BytesIO()
            sf.write(buf, combined.astype(np.float32), 22050, format="WAV", subtype="PCM_16")
            audio_bytes = buf.getvalue()
        else:
            audio_bytes = primary_wav

        profile = voice_pipeline.save_profile(audio_bytes, clean_name)
        return {"profile": profile}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid audio data: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to save voice profile: {exc}") from exc


@router.put("/voice-profiles/{profile_id}")
def rename_voice_profile(profile_id: str, req: RenameVoiceProfileRequest) -> dict:
    _require_safe_profile_id(profile_id)
    ok = voice_pipeline.rename_profile(profile_id, req.name.strip())
    if not ok:
        raise HTTPException(status_code=404, detail="Voice profile not found")
    return {"ok": True, "id": profile_id, "name": req.name.strip()}


@router.delete("/voice-profiles/{profile_id}")
def delete_voice_profile(profile_id: str) -> dict:
    _require_safe_profile_id(profile_id)
    ok = voice_pipeline.delete_profile(profile_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Voice profile not found")
    return {"ok": True, "id": profile_id}


class TtsGenerateRequest(BaseModel):
    text: str = Field(..., min_length=1)
    speaker_profile_id: Optional[str] = None
    generic_voice: Optional[str] = "female-en-5"
    language: str = Field(default="en")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    pitch_shift_semitones: float = Field(default=0.0, ge=-12.0, le=12.0)
    speed_factor: float = Field(default=1.0, ge=0.5, le=2.0)
    reverb: float = Field(default=0.0, ge=0.0, le=1.0)


@router.post("/tts-generate")
def tts_generate(req: TtsGenerateRequest) -> dict:
    t0 = time.perf_counter()
    speaker_wav_path: Optional[str] = None
    if req.speaker_profile_id:
        _require_safe_profile_id(req.speaker_profile_id)
        candidate = VOICE_PROFILES_DIR / f"{req.speaker_profile_id}.wav"
        if not candidate.exists():
            raise HTTPException(status_code=404, detail=f"Voice profile '{req.speaker_profile_id}' not found")
        speaker_wav_path = str(candidate)

    try:
        used_neural = False
        if pipeline_manager.mock_mode:
            # Generate 0.5s silent WAV in mock mode
            import struct
            import wave

            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(22050)
                wf.writeframes(struct.pack("<" + "h" * 11025, *([0] * 11025)))
            wav_bytes = buf.getvalue()
            sr = 22050
        elif not speaker_wav_path and req.generic_voice and "Neural" in req.generic_voice:
            # Use native edge-tts prosody directly so neural voices stay 100% human (no librosa robotic artifacts)
            wav_bytes, sr = voice_pipeline.generate_neural_speech(
                text=req.text,
                voice_id=req.generic_voice,
                pitch_shift_semitones=req.pitch_shift_semitones,
                speed_factor=req.speed_factor,
            )
            used_neural = True
        else:
            wav_bytes, sr = voice_pipeline.generate_speech(
                text=req.text,
                speaker_wav_path=speaker_wav_path,
                language=req.language,
                speed=req.speed,
                speaker_id=req.generic_voice or "en-US-AvaMultilingualNeural",
            )

        if used_neural:
            if req.reverb > 0.05:
                wav_bytes = voice_pipeline.modulate_voice(
                    wav_bytes=wav_bytes,
                    pitch_shift_semitones=0.0,
                    speed_factor=1.0,
                    reverb=req.reverb,
                )
        elif (
            abs(req.pitch_shift_semitones) > 0.1
            or abs(req.speed_factor - 1.0) > 0.05
            or req.reverb > 0.05
        ):
            wav_bytes = voice_pipeline.modulate_voice(
                wav_bytes=wav_bytes,
                pitch_shift_semitones=req.pitch_shift_semitones,
                speed_factor=req.speed_factor,
                reverb=req.reverb,
            )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"TTS generation failed: {exc}") from exc

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
    return {
        "audio_b64": f"data:audio/wav;base64,{audio_b64}",
        "sample_rate": sr,
        "model_id": "mock-xtts" if pipeline_manager.mock_mode else "xtts_v2",
        "elapsed_ms": elapsed_ms,
    }


class PodcastTurn(BaseModel):
    speaker: str
    text: str


class PodcastAudioRequest(BaseModel):
    turns: list[PodcastTurn] = Field(..., min_length=1)
    host_a_voice: str = Field(default="en-US-AvaMultilingualNeural")
    host_b_voice: str = Field(default="en-US-AndrewMultilingualNeural")


@router.post("/podcast-audio")
def podcast_audio(req: PodcastAudioRequest) -> dict:
    """Synthesize a NotebookLM-style 2-host conversational podcast with natural pauses."""
    import soundfile as sf

    t0 = time.perf_counter()
    segments: list[np.ndarray] = []
    target_sr = 24000
    pause = np.zeros(int(target_sr * 0.22), dtype=np.float32)

    try:
        for idx, turn in enumerate(req.turns):
            line = turn.text.strip()
            if not line:
                continue
            voice = req.host_a_voice if "a" in turn.speaker.lower() else req.host_b_voice
            wav_bytes, _ = voice_pipeline.generate_neural_speech(text=line, voice_id=voice)
            audio, sr = sf.read(io.BytesIO(wav_bytes))
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            segments.append(audio.astype(np.float32))
            if idx < len(req.turns) - 1:
                segments.append(pause)

        if not segments:
            raise ValueError("No spoken dialogue turns provided.")

        combined = np.concatenate(segments)
        peak = np.max(np.abs(combined))
        if peak > 0:
            combined = combined / peak * 0.92
        buf = io.BytesIO()
        sf.write(buf, combined, target_sr, format="WAV")
        audio_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Podcast synthesis failed: {exc}") from exc

    return {
        "audio_b64": f"data:audio/wav;base64,{audio_b64}",
        "sample_rate": target_sr,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }


# ── M3: Voice Training, Status, Evaluation & Audio Streaming ──────────


class VoiceTrainRequest(BaseModel):
    profile_id: str = Field(..., min_length=1)
    epochs: int = Field(default=10, ge=1, le=100)
    learning_rate: Optional[float] = Field(default=None, gt=0.0, le=0.1)
    additional_samples_b64: Optional[list[str]] = None
    sync: bool = Field(default=False)
    # Optional free-form description of the audio dataset supplied by the user (enhanced by Llama 3.2)
    dataset_description: Optional[str] = None


class VoiceEvaluateRequest(BaseModel):
    profile_id: str = Field(..., min_length=1)
    test_text: str = Field(
        default="Hello, this is a voice similarity sanity check for Nay's Imaginations.",
        min_length=1,
    )
    iteration: int = Field(default=1, ge=1, le=20)


@router.post("/voice-train")
def start_voice_training(req: VoiceTrainRequest) -> dict:
    _require_safe_profile_id(req.profile_id)
    profiles_dir = vp_module.VOICE_PROFILES_DIR
    wav_path = profiles_dir / f"{req.profile_id}.wav"
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail=f"Voice profile '{req.profile_id}' not found")

    current = voice_pipeline.get_training_status(req.profile_id)
    if current.get("status") == "training":
        return {
            "job_id": current.get("job_id") or str(uuid.uuid4())[:12],
            "profile_id": req.profile_id,
            "status": "training",
            "epochs": int(current.get("total_epochs") or req.epochs),
            "learning_rate": float(current.get("learning_rate") or 5e-4),
        }

    job_id = str(uuid.uuid4())[:12]
    effective_lr = voice_pipeline.resolve_effective_lr(req.profile_id, req.learning_rate)
    use_mock = bool(pipeline_manager.mock_mode)

    if req.sync:
        try:
            result = voice_pipeline.train_voice_model(
                profile_id=req.profile_id,
                epochs=req.epochs,
                learning_rate=effective_lr,
                additional_samples_b64=req.additional_samples_b64,
                job_id=job_id,
                mock_mode=use_mock,
                dataset_description=req.dataset_description,
            )
            return {
                "job_id": result.get("job_id", job_id),
                "profile_id": req.profile_id,
                "status": result.get("status", "done"),
                "epochs": int(result.get("total_epochs", req.epochs)),
                "learning_rate": float(result.get("learning_rate", effective_lr)),
            }
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Voice training failed: {exc}") from exc

    # Pre-populate 'training' state before spawning background worker so immediate status polls never race
    voice_pipeline.prepare_training_job(
        profile_id=req.profile_id,
        epochs=req.epochs,
        learning_rate=effective_lr,
        job_id=job_id,
    )

    def _run_job() -> None:
        try:
            voice_pipeline.train_voice_model(
                profile_id=req.profile_id,
                epochs=req.epochs,
                learning_rate=effective_lr,
                additional_samples_b64=req.additional_samples_b64,
                job_id=job_id,
                mock_mode=use_mock,
                dataset_description=req.dataset_description,
            )
        except Exception as exc:
            voice_pipeline.mark_training_error(
                req.profile_id, job_id, str(exc) or exc.__class__.__name__
            )

    threading.Thread(target=_run_job, daemon=True, name=f"voice-train-{req.profile_id}").start()
    return {
        "job_id": job_id,
        "profile_id": req.profile_id,
        "status": "training",
        "epochs": req.epochs,
        "learning_rate": effective_lr,
    }


@router.get("/voice-train-status/{profile_id}")
def get_voice_train_status(profile_id: str) -> dict:
    _require_safe_profile_id(profile_id)
    profiles_dir = vp_module.VOICE_PROFILES_DIR
    wav_exists = (profiles_dir / f"{profile_id}.wav").exists()
    if not wav_exists:
        raise HTTPException(status_code=404, detail=f"Voice profile '{profile_id}' not found")
    return voice_pipeline.get_training_status(profile_id)


@router.post("/voice-evaluate")
def evaluate_voice_similarity(req: VoiceEvaluateRequest) -> dict:
    _require_safe_profile_id(req.profile_id)
    profiles_dir = vp_module.VOICE_PROFILES_DIR
    wav_path = profiles_dir / f"{req.profile_id}.wav"
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail=f"Voice profile '{req.profile_id}' not found")
    try:
        return voice_pipeline.evaluate_similarity(
            profile_id=req.profile_id,
            test_text=req.test_text.strip(),
            iteration=req.iteration,
            mock_mode=bool(pipeline_manager.mock_mode),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Voice evaluation failed: {exc}") from exc


@router.get("/voice-profiles/{profile_id}/audio")
def get_voice_profile_audio(profile_id: str) -> dict:
    _require_safe_profile_id(profile_id)
    try:
        return voice_pipeline.get_profile_audio(profile_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read profile audio: {exc}") from exc


@router.get("/voice-profiles/{profile_id}/quality-guide")
def get_voice_profile_quality_guide(profile_id: str) -> dict:
    """Analyze raw audio quality of a voice profile and return ElevenLabs-grade improvement tips."""
    import librosa
    import soundfile as sf

    _require_safe_profile_id(profile_id)
    wav_path = vp_module.VOICE_PROFILES_DIR / f"{profile_id}.wav"
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail=f"Voice profile '{profile_id}' not found")

    try:
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        duration_sec = round(len(audio) / float(sr), 2)
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        clipped_ratio = float(np.mean(np.abs(audio) >= 0.99)) if len(audio) else 0.0

        # Speech vs silence ratio using librosa.effects.split
        intervals = librosa.effects.split(audio, top_db=28)
        speech_samples = sum(int(end - start) for start, end in intervals)
        speech_sec = round(speech_samples / float(sr), 2)
        silence_pct = round(100.0 * (1.0 - (speech_samples / max(1, len(audio)))), 1)

        # Estimate SNR from frame RMS (top 30% active speech vs bottom 15% noise floor)
        frame_len = max(256, int(sr * 0.025))
        hop_len = max(128, int(sr * 0.010))
        rms = librosa.feature.rms(y=audio, frame_length=frame_len, hop_length=hop_len)[0]
        if len(rms) >= 4:
            sorted_rms = np.sort(rms)
            noise_rms = float(np.mean(sorted_rms[: max(1, len(sorted_rms) // 7)])) + 1e-7
            signal_rms = float(np.mean(sorted_rms[-max(1, len(sorted_rms) // 3) :])) + 1e-7
            snr_db = round(20.0 * float(np.log10(signal_rms / noise_rms)), 1)
        else:
            snr_db = 0.0

        tips: list[str] = []
        score = 100

        if speech_sec < 10.0:
            score -= 30
            tips.append(
                f"Only {speech_sec}s of active speech detected. For ElevenLabs-grade cloning, upload 30s–180s of clean, varied speech across multiple clips."
            )
        elif speech_sec < 30.0:
            score -= 10
            tips.append(
                f"{speech_sec}s of active speech is good for instant cloning; adding 1–2 more 20s clips with natural emotion will noticeably improve prosody."
            )
        else:
            tips.append(f"Great dataset length ({speech_sec}s active speech) — ideal for rich XTTS v2 speaker conditioning.")

        if snr_db < 15.0:
            score -= 25
            tips.append(
                f"Low signal-to-noise ratio ({snr_db} dB). Room echo or background hum was detected; re-record closer to the mic in a quiet room."
            )
        elif snr_db < 24.0:
            score -= 8
            tips.append(f"Moderate room noise ({snr_db} dB SNR). Usable, though a drier room or pop filter will sharpen consonant clarity.")
        else:
            tips.append(f"Clean studio-level SNR ({snr_db} dB).")

        if silence_pct > 35.0:
            score -= 10
            tips.append(f"{silence_pct}% silence/pauses detected. Trim long gaps or record continuous sentences.")

        if clipped_ratio > 0.005 or peak >= 0.995:
            score -= 15
            tips.append("Audio peaks are clipping (>= 0.99). Lower mic input gain by 3–6 dB to avoid harsh/robotic timbre.")

        # Recommended training parameters
        rec_epochs = 25 if speech_sec < 20.0 else (18 if speech_sec < 60.0 else 14)
        rec_lr = 0.0005 if snr_db >= 20.0 else 0.0003
        grade = "Studio Ready" if score >= 85 else ("Good" if score >= 65 else "Needs Cleaner Audio")

        return {
            "profile_id": profile_id,
            "quality_score": max(0, min(100, score)),
            "grade": grade,
            "sample_rate": sr,
            "duration_sec": duration_sec,
            "active_speech_sec": speech_sec,
            "silence_pct": silence_pct,
            "estimated_snr_db": snr_db,
            "peak_level": round(peak, 3),
            "clipped_pct": round(clipped_ratio * 100.0, 2),
            "recommended_epochs": rec_epochs,
            "recommended_lr": rec_lr,
            "tips": tips,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to analyze profile quality: {exc}") from exc


class VoicePruneRequest(BaseModel):
    min_similarity: float = Field(default=0.72, ge=0.0, le=1.0)
    delete_unapproved: bool = Field(default=False)


@router.post("/voice-profiles/{profile_id}/approve")
def approve_voice_profile(profile_id: str) -> dict:
    """Lock and approve a trained heavy-weight voice model after user review."""
    _require_safe_profile_id(profile_id)
    try:
        return voice_pipeline.approve_voice_model(profile_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to approve voice model: {exc}") from exc


@router.post("/voice-profiles/prune")
def prune_voice_profiles(req: VoicePruneRequest = VoicePruneRequest()) -> dict:
    """Prune crappy, low-similarity, or lightweight unapproved voice models."""
    try:
        return voice_pipeline.prune_voice_models(
            min_similarity=req.min_similarity,
            delete_unapproved=req.delete_unapproved,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to prune voice models: {exc}") from exc
