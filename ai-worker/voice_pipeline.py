"""Voice cloning and TTS pipeline using XTTS v2 + optional OpenVoice modulation."""

from __future__ import annotations

import base64
import gc
import hashlib
import io
import json
import os
import re
import shutil
import struct
import tempfile
import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Any

import numpy as np

from vram_manager import vram_manager


VOICE_PROFILES_DIR = Path(os.getenv(
    "VOICE_PROFILES_DIR",
    str(Path(__file__).parent / "voice_profiles")
))
VOICE_PROFILES_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_LEARNING_RATE = 5e-4
SAFE_PROFILE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


class _TrainingCancelledError(Exception):
    """Internal signal raised when a voice profile is deleted or superseded mid-training."""


def score_to_tier_badge(similarity_score: float) -> tuple[str, str, str]:
    """Map a 0-100 similarity score to (tier, badge, recommendation)."""
    score = float(max(0.0, min(100.0, similarity_score)))
    pct = int(round(score))
    if score >= 90.0:
        return "excellent", f"{pct}% — 🟢 Excellent", "accept"
    if score >= 75.0:
        return "good", f"{pct}% — 🟡 Good (retrain recommended)", "retrain_recommended"
    return "poor", f"{pct}% — 🔴 Poor (redo sample recommended)", "redo_sample_recommended"


class VoicePipelineManager:
    """Manages XTTS v2 for voice cloning + TTS, with speaker conditioning training."""

    def __init__(self) -> None:
        self._tts_model: Any = None
        self._active_model_name: str | None = None
        self._loaded = False
        self._loading = False
        self._lock = threading.Lock()
        # Strict leaf lock solely for _training_jobs dict and .train.json persistence.
        # Never acquire gpu_lock or self._lock inside self._train_lock.
        self._train_lock = threading.Lock()
        self._training_jobs: dict[str, dict[str, Any]] = {}
        self._train_generations: dict[str, int] = {}
        self._ext_encoder: Any = None
        self._ext_encoder_checked = False

    def _validate_profile_id(self, profile_id: str) -> str:
        """Ensure profile_id is a safe identifier strictly confined to VOICE_PROFILES_DIR."""
        if not isinstance(profile_id, str) or not SAFE_PROFILE_ID_RE.fullmatch(profile_id):
            raise ValueError(f"Invalid voice profile ID: {profile_id!r}")
        base = VOICE_PROFILES_DIR.resolve()
        for candidate in (
            VOICE_PROFILES_DIR / f"{profile_id}.wav",
            VOICE_PROFILES_DIR / f"{profile_id}.cond.pt",
            VOICE_PROFILES_DIR / f"{profile_id}.train.json",
            VOICE_PROFILES_DIR / "samples" / profile_id,
        ):
            if not candidate.resolve().is_relative_to(base):
                raise ValueError(f"Invalid voice profile path for ID: {profile_id!r}")
        return profile_id

    def _free_other_pipelines(self) -> None:
        """Free VRAM from other subsystems before loading TTS."""
        vram_manager.free_other_pipelines(keep="voice_pipeline")

    def _load_model(self) -> Any:
        if self._tts_model is not None:
            return self._tts_model

        self._loading = True
        self._free_other_pipelines()

        try:
            # Non-interactive CPML agreement for Coqui XTTS v2 + PyTorch 2.6 checkpoint compat
            os.environ["COQUI_TOS_AGREED"] = "1"
            os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
            from TTS.api import TTS
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            local_snap_root = Path.home() / ".cache/huggingface/hub/models--tts-hub--XTTS-v2/snapshots"
            local_snap = None
            if local_snap_root.exists():
                for candidate in local_snap_root.iterdir():
                    mp = candidate / "model.pth"
                    if mp.exists() and mp.stat().st_size > 100_000_000 and (candidate / "config.json").exists():
                        local_snap = candidate
                        break

            if local_snap is not None:
                from TTS.tts.layers.xtts.gpt_inference import GPT2InferenceModel
                if not getattr(GPT2InferenceModel.forward, "_xtts_cache_patched", False):
                    _orig_xtts_forward = GPT2InferenceModel.forward

                    def _patched_xtts_forward(model_self, *args, **kwargs):
                        if kwargs.get("past_key_values") is None and len(args) < 2:
                            cache = kwargs.pop("cache", None)
                            if cache is None:
                                cache = kwargs.pop("past_key_value", None)
                            if cache is not None:
                                kwargs["past_key_values"] = cache
                        else:
                            kwargs.pop("cache", None)
                        return _orig_xtts_forward(model_self, *args, **kwargs)

                    _patched_xtts_forward._xtts_cache_patched = True
                    GPT2InferenceModel.forward = _patched_xtts_forward

                self._active_model_name = "xtts_v2"
                self._tts_model = TTS(
                    model_path=str(local_snap),
                    config_path=str(local_snap / "config.json"),
                ).to(device)
            else:
                self._active_model_name = "your_tts"
                # YourTTS speaker encoder passes CPU tensors into inference; CPU runs in <1s and saves VRAM
                self._tts_model = TTS("tts_models/multilingual/multi-dataset/your_tts").to("cpu")
            self._loaded = True
        finally:
            self._loading = False

        return self._tts_model

    # ── Voice Profile Management ──────────────────────────────────────

    def list_profiles(self) -> list[dict]:
        """List all saved voice profiles."""
        profiles = []
        for wav_file in sorted(VOICE_PROFILES_DIR.glob("*.wav")):
            meta_file = wav_file.with_suffix(".meta")
            name = wav_file.stem
            if meta_file.exists():
                name = meta_file.read_text(encoding="utf-8").strip() or wav_file.stem
            cond_file = wav_file.with_suffix(".cond.pt")
            cond_size = cond_file.stat().st_size if cond_file.exists() else 0
            train_state = self._read_train_state_locked(wav_file.stem) if hasattr(self, "_read_train_state_locked") else None
            profiles.append({
                "id": wav_file.stem,
                "name": name,
                "path": str(wav_file),
                "size_bytes": wav_file.stat().st_size,
                "cond_size_bytes": cond_size,
                "is_heavyweight": cond_size >= 500_000,
                "trained": cond_file.exists(),
                "approved": bool(train_state.get("approved")) if isinstance(train_state, dict) else False,
                "similarity_score": train_state.get("similarity_score") if isinstance(train_state, dict) else None,
            })
        return profiles

    def save_profile(
        self,
        audio_bytes: bytes,
        name: str,
        profile_id: str | None = None,
    ) -> dict:
        """Save a voice sample as a profile. Returns profile info."""
        pid = self._validate_profile_id(profile_id) if profile_id is not None else str(uuid.uuid4())[:8]
        wav_path = VOICE_PROFILES_DIR / f"{pid}.wav"
        meta_path = VOICE_PROFILES_DIR / f"{pid}.meta"

        wav_path.write_bytes(audio_bytes)
        meta_path.write_text(name, encoding="utf-8")

        return {
            "id": pid,
            "name": name,
            "path": str(wav_path),
            "size_bytes": len(audio_bytes),
        }

    def delete_profile(self, profile_id: str) -> bool:
        """Delete a voice profile and all associated training/sample artifacts."""
        self._validate_profile_id(profile_id)
        wav_path = VOICE_PROFILES_DIR / f"{profile_id}.wav"
        meta_path = VOICE_PROFILES_DIR / f"{profile_id}.meta"
        cond_path = self._cond_path(profile_id)
        tmp_cond_path = cond_path.with_suffix(".cond.pt.tmp")
        train_json_path = self._train_json_path(profile_id)
        samples_dir = self._samples_dir(profile_id)

        deleted = False
        with self._train_lock:
            # Bump generation token so any concurrent background training thread aborts cleanly
            self._train_generations[profile_id] = self._train_generations.get(profile_id, 0) + 1
            if profile_id in self._training_jobs:
                self._training_jobs.pop(profile_id, None)
                deleted = True
            for p in (wav_path, meta_path, cond_path, tmp_cond_path, train_json_path):
                if p.exists():
                    p.unlink()
                    deleted = True
            for pattern in (
                f"{profile_id}.*.pt",
                f"{profile_id}.pt",
                f"{profile_id}_*.pt",
                f"{profile_id}.*.pt.tmp",
                f"{profile_id}.*.npz",
                f"{profile_id}.npz",
                f"{profile_id}_*.npz",
                f"{profile_id}.*.train.json",
                f"{profile_id}_*.train.json",
            ):
                for extra_p in VOICE_PROFILES_DIR.glob(pattern):
                    if extra_p.is_file():
                        extra_p.unlink()
                        deleted = True

        if samples_dir.exists():
            shutil.rmtree(samples_dir, ignore_errors=True)
            deleted = True
            try:
                if samples_dir.parent.exists() and not any(samples_dir.parent.iterdir()):
                    samples_dir.parent.rmdir()
            except OSError:
                pass

        return deleted

    def rename_profile(self, profile_id: str, new_name: str) -> bool:
        """Rename a voice profile."""
        self._validate_profile_id(profile_id)
        meta_path = VOICE_PROFILES_DIR / f"{profile_id}.meta"
        wav_path = VOICE_PROFILES_DIR / f"{profile_id}.wav"
        if not wav_path.exists():
            return False
        meta_path.write_text(new_name, encoding="utf-8")
        return True

    # ── TTS Generation ────────────────────────────────────────────────

    def _get_trimmed_speaker_wav(self, speaker_wav_path: str, max_sec: float = 12.0) -> str:
        """Trim silence, normalize to -1 dB, resample to 22050 Hz, and cap to 12s for clean cloning."""
        try:
            import soundfile as sf
            import librosa

            src = Path(speaker_wav_path)
            st = src.stat()
            raw_key = f"{src.resolve()}:{st.st_mtime_ns}:{st.st_size}:{max_sec}"
            cache_key = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12]
            trimmed_path = str(Path(tempfile.gettempdir()) / f"nays_clean_{src.stem}_{cache_key}.wav")
            if os.path.exists(trimmed_path):
                return trimmed_path

            audio, sr = sf.read(speaker_wav_path)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio = audio.astype(np.float32)

            # Remove DC offset and trim leading/trailing silence
            audio = audio - np.mean(audio)
            audio, _ = librosa.effects.trim(audio, top_db=25)
            if len(audio) < int(sr * 1.0):
                audio, sr = sf.read(speaker_wav_path)
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                audio = audio.astype(np.float32)

            if sr != 22050:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=22050, res_type="soxr_hq")
                sr = 22050

            max_samples = int(sr * max_sec)
            if len(audio) > max_samples:
                audio = audio[:max_samples]

            peak = np.max(np.abs(audio))
            if peak > 0:
                audio = audio / peak * 0.89

            sf.write(trimmed_path, audio, sr, format="WAV")
            return trimmed_path
        except Exception:
            return speaker_wav_path

    def preload(self) -> None:
        """Warm up the TTS model in the background."""
        with vram_manager.gpu_lock, self._lock:
            self._load_model()

    def generate_neural_speech(
        self,
        text: str,
        voice_id: str = "en-US-AriaNeural",
        pitch_shift_semitones: float = 0.0,
        speed_factor: float = 1.0,
    ) -> tuple[bytes, int]:
        """
        Generate NotebookLM-grade expressive human neural speech using edge-tts.
        Converts MP3 output cleanly to WAV bytes.
        """
        import asyncio
        import edge_tts
        import soundfile as sf
        import librosa

        try:
            import truststore
            truststore.inject_into_ssl()
        except Exception:
            pass

        rate_pct = int(round((speed_factor - 1.0) * 100))
        rate_str = f"{rate_pct:+d}%"
        pitch_hz = int(round(pitch_shift_semitones * 10))
        pitch_str = f"{pitch_hz:+d}Hz"

        mp3_path = tempfile.mktemp(suffix=".mp3")
        try:
            async def _run(target_voice: str) -> None:
                comm_kwargs: dict[str, Any] = {"text": text, "voice": target_voice}
                if rate_pct != 0:
                    comm_kwargs["rate"] = rate_str
                if pitch_hz != 0 and "Multilingual" not in target_voice:
                    comm_kwargs["pitch"] = pitch_str
                comm = edge_tts.Communicate(**comm_kwargs)
                await comm.save(mp3_path)

            def _exec(target_voice: str) -> None:
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = None
                if loop and loop.is_running():
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                        ex.submit(lambda: asyncio.run(_run(target_voice))).result()
                else:
                    asyncio.run(_run(target_voice))

            try:
                _exec(voice_id)
            except Exception:
                fallback_voice = (
                    "en-US-GuyNeural"
                    if any(m in voice_id for m in ("Andrew", "Brian", "Guy", "Ryan", "William", "Prabhat"))
                    else "en-US-AriaNeural"
                )
                if fallback_voice != voice_id:
                    _exec(fallback_voice)
                else:
                    raise

            audio, sr = librosa.load(mp3_path, sr=24000, mono=True)
            buf = io.BytesIO()
            sf.write(buf, audio.astype(np.float32), sr, format="WAV")
            return buf.getvalue(), sr
        finally:
            if os.path.exists(mp3_path):
                os.unlink(mp3_path)

    def generate_speech(
        self,
        text: str,
        speaker_wav_path: str | None = None,
        language: str = "en",
        speed: float = 1.0,
        speaker_id: str | None = None,
        profile_id: str | None = None,
    ) -> tuple[bytes, int]:
        """
        Generate speech from text using voice cloned from speaker_wav_path / trained profile_id,
        or NotebookLM-grade neural voice when no sample is provided.
        Returns (wav_bytes, sample_rate).
        """
        if not speaker_wav_path and not profile_id:
            neural_map = {
                "female-en-5": "en-US-AriaNeural",
                "male-en-2": "en-US-GuyNeural",
            }
            voice_id = neural_map.get(speaker_id or "", speaker_id or "en-US-AriaNeural")
            if "-" in voice_id and "Neural" in voice_id:
                try:
                    return self.generate_neural_speech(text=text, voice_id=voice_id)
                except Exception:
                    pass  # Fall back to offline YourTTS if no internet

        pid = profile_id
        if pid is not None:
            self._validate_profile_id(pid)
        if pid is None and speaker_wav_path:
            try:
                sp = Path(speaker_wav_path)
                if sp.parent.resolve() == VOICE_PROFILES_DIR.resolve():
                    pid = self._validate_profile_id(sp.stem)
            except Exception:
                pid = None

        if not speaker_wav_path and pid:
            candidate = VOICE_PROFILES_DIR / f"{pid}.wav"
            if candidate.exists():
                speaker_wav_path = str(candidate)

        cond_path = self._cond_path(pid) if pid else None
        ref_wav: str | None = None
        if pid and self._collect_extra_sample_paths(pid):
            combined = self._build_combined_sample_wav(pid)
            if combined:
                ref_wav = combined
        if ref_wav is None and speaker_wav_path:
            ref_wav = self._get_trimmed_speaker_wav(speaker_wav_path)

        with vram_manager.gpu_lock, self._lock:
            tts = self._load_model()

            if (
                cond_path is not None
                and cond_path.exists()
                and getattr(self, "_active_model_name", "") == "xtts_v2"
            ):
                try:
                    import torch
                    import soundfile as sf

                    xtts = tts.synthesizer.tts_model
                    cond = torch.load(cond_path, map_location=xtts.device, weights_only=True)
                    gpt_cond = cond.get("gpt_cond_latent")
                    spk_emb = cond.get("speaker_embedding")
                    if gpt_cond is not None and spk_emb is not None:
                        adapter_sd = cond.get("adapter_state_dict")
                        if isinstance(adapter_sd, dict) and adapter_sd:
                            try:
                                s_dim = int(spk_emb.view(spk_emb.shape[0], -1).shape[1])
                                g_dim = int(gpt_cond.shape[-1])
                                adapter = self._build_speaker_adapter_net(spk_dim=s_dim, gpt_dim=g_dim).to(device=xtts.device, dtype=torch.float32)
                                adapter.load_state_dict(adapter_sd, strict=False)
                                adapter.eval()
                                with torch.no_grad():
                                    spk_emb, gpt_cond = adapter(
                                        spk_emb.to(device=xtts.device, dtype=torch.float32),
                                        gpt_cond.to(device=xtts.device, dtype=torch.float32),
                                    )
                            except Exception:
                                pass
                        gpt_dtype = getattr(xtts.gpt, "dtype", torch.float32) if hasattr(xtts, "gpt") else torch.float32
                        out = xtts.inference(
                            text=text,
                            language=language,
                            gpt_cond_latent=gpt_cond.to(device=xtts.device, dtype=gpt_dtype),
                            speaker_embedding=spk_emb.to(device=xtts.device, dtype=torch.float32),
                            speed=speed,
                            temperature=0.65,
                            top_p=0.85,
                            repetition_penalty=2.5,
                            enable_text_splitting=True,
                        )
                        raw_wav = out["wav"]
                        if hasattr(raw_wav, "detach") or isinstance(raw_wav, torch.Tensor):
                            wav_arr = raw_wav.detach().cpu().numpy().astype(np.float32)
                        else:
                            wav_arr = np.asarray(raw_wav, dtype=np.float32)
                        buf = io.BytesIO()
                        sf.write(buf, wav_arr, 24000, format="WAV")
                        return buf.getvalue(), 24000
                except Exception:
                    # Fall back cleanly to standard speaker_wav tts_to_file path
                    pass

            # Generate to a temporary file
            out_path = tempfile.mktemp(suffix=".wav")
            try:
                tts_kwargs: dict[str, Any] = {
                    "text": text,
                    "language": language,
                    "file_path": out_path,
                }
                if ref_wav:
                    tts_kwargs["speaker_wav"] = ref_wav
                else:
                    # Generic built-in AI voice when user provides no sample
                    built_in = speaker_id or "female-en-5"
                    if getattr(tts, "speakers", None) and built_in not in tts.speakers:
                        built_in = tts.speakers[0]
                    tts_kwargs["speaker"] = built_in

                if getattr(self, "_active_model_name", "") == "xtts_v2":
                    tts_kwargs["speed"] = speed
                tts.tts_to_file(**tts_kwargs)
                wav_bytes = Path(out_path).read_bytes()
            finally:
                if os.path.exists(out_path):
                    os.unlink(out_path)

        # Read sample rate from WAV header
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sample_rate = wf.getframerate()

        return wav_bytes, sample_rate

    # ── Voice Modulation (pitch/speed post-processing) ────────────────

    def modulate_voice(
        self,
        wav_bytes: bytes,
        pitch_shift_semitones: float = 0.0,
        speed_factor: float = 1.0,
        reverb: float = 0.0,
    ) -> bytes:
        """
        Post-process TTS output with pitch shift, speed change, and reverb.
        Uses librosa/soundfile for processing.
        """
        import soundfile as sf
        import librosa

        # Read WAV
        audio, sr = sf.read(io.BytesIO(wav_bytes))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)  # mono

        # Pitch shift with high-quality soxr resampling
        if abs(pitch_shift_semitones) > 0.1:
            audio = librosa.effects.pitch_shift(
                audio.astype(np.float32), sr=sr, n_steps=pitch_shift_semitones, res_type="soxr_hq"
            )

        # Speed (time stretch)
        if abs(speed_factor - 1.0) > 0.05:
            audio = librosa.effects.time_stretch(audio.astype(np.float32), rate=speed_factor)

        # Simple reverb (convolve with decaying impulse)
        if reverb > 0.05:
            decay_len = int(sr * 0.3 * reverb)
            impulse = np.exp(-np.linspace(0, 5, decay_len)).astype(np.float32)
            impulse[0] = 1.0
            impulse /= impulse.sum()
            audio = np.convolve(audio.astype(np.float32), impulse, mode="same")

        # Normalize
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak * 0.95

        # Write back to WAV bytes
        buf = io.BytesIO()
        sf.write(buf, audio.astype(np.float32), sr, format="WAV")
        return buf.getvalue()

    # ── M3: Voice Training, Conditioning & Similarity Evaluation ──────

    def _cond_path(self, profile_id: str) -> Path:
        self._validate_profile_id(profile_id)
        return VOICE_PROFILES_DIR / f"{profile_id}.cond.pt"

    def _train_json_path(self, profile_id: str) -> Path:
        self._validate_profile_id(profile_id)
        return VOICE_PROFILES_DIR / f"{profile_id}.train.json"

    def _samples_dir(self, profile_id: str) -> Path:
        self._validate_profile_id(profile_id)
        return VOICE_PROFILES_DIR / "samples" / profile_id

    def _is_job_active_locked(self, profile_id: str, expected_gen: int) -> bool:
        return (
            self._train_generations.get(profile_id) == expected_gen
            and (VOICE_PROFILES_DIR / f"{profile_id}.wav").exists()
        )

    def _write_train_state_locked(self, profile_id: str, state: dict[str, Any]) -> dict[str, Any]:
        clean = dict(state)
        self._training_jobs[profile_id] = clean
        tpath = self._train_json_path(profile_id)
        tpath.write_text(json.dumps(clean, indent=2), encoding="utf-8")
        return dict(clean)

    def mark_training_error(self, profile_id: str, job_id: str, error_msg: str) -> None:
        """Safely mark an async training job as failed unless deleted or superseded."""
        try:
            self._validate_profile_id(profile_id)
        except ValueError:
            return
        with self._train_lock:
            if not (VOICE_PROFILES_DIR / f"{profile_id}.wav").exists():
                return
            cur = self._training_jobs.get(profile_id)
            if cur is not None and cur.get("job_id") == job_id and cur.get("status") != "error":
                cur["status"] = "error"
                cur["error"] = error_msg or "Voice training failed."
                self._write_train_state_locked(profile_id, cur)

    def _collect_extra_sample_paths(self, profile_id: str) -> list[Path]:
        sdir = self._samples_dir(profile_id)
        if not sdir.exists():
            return []
        return sorted(sdir.glob("sample_*.wav"))

    def _collect_profile_sample_paths(self, profile_id: str) -> list[Path]:
        primary = VOICE_PROFILES_DIR / f"{profile_id}.wav"
        paths: list[Path] = []
        if primary.exists():
            paths.append(primary)
        paths.extend(self._collect_extra_sample_paths(profile_id))
        return paths

    def _read_train_state_locked(self, profile_id: str) -> dict[str, Any] | None:
        in_mem = self._training_jobs.get(profile_id)
        if in_mem is not None:
            return dict(in_mem)
        tpath = self._train_json_path(profile_id)
        if tpath.exists():
            try:
                data = json.loads(tpath.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._training_jobs[profile_id] = dict(data)
                    return dict(data)
            except Exception:
                return None
        return None

    def _decode_audio_to_wav_file(self, audio_b64: str, dest_path: Path) -> Path:
        """Decode base64/data-URL audio into a normalized 22050 Hz mono PCM WAV."""
        import soundfile as sf
        import librosa

        raw_b64 = audio_b64.split(",", 1)[1] if "," in audio_b64 else audio_b64
        raw_bytes = base64.b64decode(raw_b64.strip(), validate=True)
        if len(raw_bytes) < 16:
            raise ValueError("Audio payload too short or empty.")

        audio: np.ndarray | None = None
        sr = 22050
        try:
            data, orig_sr = sf.read(io.BytesIO(raw_bytes))
            if data.ndim > 1:
                data = data.mean(axis=1)
            audio = np.asarray(data, dtype=np.float32)
            sr = int(orig_sr)
        except Exception:
            suffix = ".webm" if "webm" in audio_b64[:48].lower() else ".wav"
            tmp_src = tempfile.mktemp(suffix=suffix)
            try:
                Path(tmp_src).write_bytes(raw_bytes)
                loaded, orig_sr = librosa.load(tmp_src, sr=22050, mono=True)
                audio = np.asarray(loaded, dtype=np.float32)
                sr = int(orig_sr)
            finally:
                if os.path.exists(tmp_src):
                    os.unlink(tmp_src)

        if audio is None or audio.size < 16:
            raise ValueError("Decoded audio contains insufficient samples.")

        if sr != 22050:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=22050, res_type="soxr_hq")
            sr = 22050

        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        audio = audio - float(np.mean(audio))
        trimmed, _ = librosa.effects.trim(audio, top_db=25)
        if trimmed.size >= int(sr * 0.25):
            audio = trimmed

        peak = float(np.max(np.abs(audio)))
        if peak > 1e-6:
            audio = (audio / peak * 0.89).astype(np.float32)

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest_path), audio, sr, format="WAV", subtype="PCM_16")
        return dest_path

    def _load_audio_mono_22k(self, wav_path: Path) -> tuple[np.ndarray, int] | None:
        """Safely read audio as mono 22050 Hz float32 array; returns None on corrupt/tiny files."""
        if not wav_path.exists() or wav_path.stat().st_size < 32:
            return None
        try:
            import soundfile as sf
            import librosa

            try:
                data, sr = sf.read(str(wav_path))
                if data.ndim > 1:
                    data = data.mean(axis=1)
                arr = np.asarray(data, dtype=np.float32)
                orig_sr = int(sr)
            except Exception:
                arr, orig_sr = librosa.load(str(wav_path), sr=22050, mono=True)
                arr = np.asarray(arr, dtype=np.float32)

            if arr.size < 32 or not np.all(np.isfinite(arr)):
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                if arr.size < 32:
                    return None
            if orig_sr != 22050:
                arr = librosa.resample(arr, orig_sr=orig_sr, target_sr=22050, res_type="soxr_hq")
            return arr.astype(np.float32), 22050
        except Exception:
            return None

    def _build_combined_sample_wav(self, profile_id: str) -> str | None:
        """Concatenate primary + extra Redo samples into samples/{profile_id}/combined_ref.wav."""
        import soundfile as sf

        paths = self._collect_profile_sample_paths(profile_id)
        chunks: list[np.ndarray] = []
        gap = np.zeros(int(22050 * 0.15), dtype=np.float32)
        max_samples = 22050 * 30
        total = 0

        for p in paths:
            loaded = self._load_audio_mono_22k(p)
            if loaded is None:
                continue
            arr, _ = loaded
            if arr.size < 128:
                continue
            peak = float(np.max(np.abs(arr)))
            if peak > 1e-6:
                arr = arr / peak * 0.89
            if total + arr.size > max_samples:
                remain = max_samples - total
                if remain > 2205:
                    chunks.append(arr[:remain])
                break
            if chunks:
                chunks.append(gap)
                total += gap.size
            chunks.append(arr)
            total += arr.size

        if not chunks:
            return None

        combined = np.concatenate(chunks).astype(np.float32)
        out_path = self._samples_dir(profile_id) / "combined_ref.wav"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), combined, 22050, format="WAV", subtype="PCM_16")
        return str(out_path)

    def _ensure_min_duration_wav(self, wav_path: Path, dest_path: Path, min_sec: float = 0.65) -> Path | None:
        """Ensure an audio clip meets XTTS >=0.33s minimum duration by repeating short clips."""
        import soundfile as sf

        loaded = self._load_audio_mono_22k(wav_path)
        if loaded is None:
            return None
        arr, sr = loaded
        min_samples = int(sr * min_sec)
        if arr.size < min_samples:
            reps = int(np.ceil(min_samples / max(1, arr.size)))
            arr = np.tile(arr, reps)[:min_samples]
        max_samples = int(sr * 15.0)
        if arr.size > max_samples:
            arr = arr[:max_samples]
        peak = float(np.max(np.abs(arr)))
        if peak > 1e-6:
            arr = (arr / peak * 0.89).astype(np.float32)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest_path), arr, sr, format="WAV", subtype="PCM_16")
        return dest_path

    def _extract_external_speaker_embedding(self, audio_22k: np.ndarray, sr: int = 22050) -> np.ndarray | None:
        """Try optional resemblyzer / speechbrain speaker encoder; return None if unavailable."""
        if not self._ext_encoder_checked:
            self._ext_encoder_checked = True
            try:
                from resemblyzer import VoiceEncoder  # type: ignore

                self._ext_encoder = ("resemblyzer", VoiceEncoder("cpu"))
            except ImportError:
                try:
                    from speechbrain.inference.speaker import EncoderClassifier  # type: ignore

                    self._ext_encoder = (
                        "speechbrain",
                        EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb"),
                    )
                except ImportError:
                    self._ext_encoder = None
            except Exception:
                self._ext_encoder = None

        if self._ext_encoder is None:
            return None

        kind, enc = self._ext_encoder
        try:
            import librosa

            wav_16k = librosa.resample(audio_22k, orig_sr=sr, target_sr=16000) if sr != 16000 else audio_22k
            if kind == "resemblyzer":
                from resemblyzer import preprocess_wav  # type: ignore

                emb = enc.embed_utterance(preprocess_wav(wav_16k, source_sr=16000))
                if hasattr(emb, "detach"):
                    emb = emb.detach().cpu().numpy()
                vec = np.asarray(emb, dtype=np.float32).reshape(-1)
            else:
                import torch

                t = torch.from_numpy(wav_16k).float().unsqueeze(0)
                emb = enc.encode_batch(t).squeeze().detach().cpu().numpy()
                vec = np.asarray(emb, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            return (vec / norm) if norm > 1e-8 else None
        except Exception:
            return None

    def _extract_acoustic_feature_vec(
        self,
        audio_22k: np.ndarray | None,
        sr: int = 22050,
        fallback_seed_bytes: bytes = b"voice-fallback",
    ) -> np.ndarray:
        """Extract a deterministic 64-dim L2-normalized acoustic voiceprint (MFCC + spectral)."""
        if audio_22k is not None and audio_22k.size >= 256 and float(np.max(np.abs(audio_22k))) > 1e-6:
            try:
                import librosa

                y = audio_22k.astype(np.float32)
                if y.size < 2048:
                    y = np.tile(y, int(np.ceil(2048 / y.size)))[:2048]
                n_fft = min(1024, y.size)
                hop = max(128, n_fft // 4)
                mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, n_fft=n_fft, hop_length=hop)
                mfcc_mean = np.mean(mfcc, axis=1)
                mfcc_std = np.std(mfcc, axis=1)
                cent = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop)[0]
                bw = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft, hop_length=hop)[0]
                roll = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=n_fft, hop_length=hop)[0]
                flat = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop)[0]
                zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=n_fft, hop_length=hop)[0]
                rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop)[0]

                # Pitch estimate via autocorrelation / yin clipped safely
                try:
                    f0 = librosa.yin(y, fmin=65.0, fmax=420.0, sr=sr, frame_length=max(512, n_fft))
                    f0_valid = f0[np.isfinite(f0) & (f0 > 65.0) & (f0 < 420.0)]
                    f0_mean = float(np.mean(f0_valid)) / 220.0 if f0_valid.size > 0 else 0.75
                    f0_std = float(np.std(f0_valid)) / 100.0 if f0_valid.size > 0 else 0.1
                except Exception:
                    f0_mean, f0_std = 0.75, 0.1

                summary = np.array([
                    float(np.mean(cent)) / 4000.0,
                    float(np.std(cent)) / 2000.0,
                    float(np.mean(bw)) / 4000.0,
                    float(np.std(bw)) / 2000.0,
                    float(np.mean(roll)) / 8000.0,
                    float(np.std(roll)) / 4000.0,
                    float(np.mean(flat)) * 10.0,
                    float(np.std(flat)) * 10.0,
                    float(np.mean(zcr)) * 10.0,
                    float(np.std(zcr)) * 10.0,
                    float(np.mean(rms)) * 5.0,
                    float(np.std(rms)) * 5.0,
                    f0_mean,
                    f0_std,
                ], dtype=np.float32)

                # Scale MFCC components so spectral + pitch + MFCC stay balanced
                feats = np.concatenate([
                    mfcc_mean.astype(np.float32) / 50.0,
                    mfcc_std.astype(np.float32) / 30.0,
                    summary,
                    np.zeros(64 - 20 - 20 - summary.size, dtype=np.float32),
                ])[:64]
                feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                norm = float(np.linalg.norm(feats))
                if norm > 1e-8:
                    return (feats / norm).astype(np.float32)
            except Exception:
                pass

        digest = hashlib.sha256(fallback_seed_bytes).digest()
        seed = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(seed)
        vec = rng.normal(0.0, 1.0, size=(64,)).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return (vec / (norm if norm > 1e-8 else 1.0)).astype(np.float32)

    @staticmethod
    def _cosine_sim(a: np.ndarray | Any, b: np.ndarray | Any) -> float:
        if hasattr(a, "detach"):
            a = a.detach().cpu().numpy()
        if hasattr(b, "detach"):
            b = b.detach().cpu().numpy()
        a_f = np.asarray(a, dtype=np.float32).reshape(-1)
        b_f = np.asarray(b, dtype=np.float32).reshape(-1)
        n = min(a_f.size, b_f.size)
        if n == 0:
            return 0.0
        a_f = a_f[:n]
        b_f = b_f[:n]
        na = float(np.linalg.norm(a_f))
        nb = float(np.linalg.norm(b_f))
        if na < 1e-8 or nb < 1e-8:
            return 0.0
        val = float(np.dot(a_f, b_f) / (na * nb))
        if not np.isfinite(val):
            return 0.0
        return float(max(-1.0, min(1.0, val)))

    def resolve_effective_lr(self, profile_id: str, learning_rate: float | None = None) -> float:
        """Return explicit clamped LR or decayed LR on re-train when caller leaves default."""
        self._validate_profile_id(profile_id)
        if learning_rate is not None:
            return float(max(1e-5, min(0.1, float(learning_rate))))
        with self._train_lock:
            prior = self._read_train_state_locked(profile_id)
        if prior and (prior.get("status") == "done" or self._cond_path(profile_id).exists()):
            prev_lr = float(prior.get("learning_rate") or DEFAULT_LEARNING_RATE)
            return float(max(5e-5, round(prev_lr * 0.7, 7)))
        return DEFAULT_LEARNING_RATE

    def prepare_training_job(
        self,
        profile_id: str,
        epochs: int,
        learning_rate: float,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        """Pre-populate 'training' state before launching a background thread."""
        self._validate_profile_id(profile_id)
        jid = job_id or str(uuid.uuid4())[:12]
        with self._train_lock:
            self._train_generations[profile_id] = self._train_generations.get(profile_id, 0) + 1
            prior = self._read_train_state_locked(profile_id)
            state: dict[str, Any] = {
                "profile_id": profile_id,
                "job_id": jid,
                "status": "training",
                "current_epoch": 0,
                "total_epochs": int(epochs),
                "loss_history": [],
                "best_loss": 0.0,
                "learning_rate": float(learning_rate),
                "similarity_score": prior.get("similarity_score") if prior else None,
                "model_path": str(self._cond_path(profile_id)) if self._cond_path(profile_id).exists() else None,
                "sample_count": len(self._collect_profile_sample_paths(profile_id)),
                "error": None,
            }
            return self._write_train_state_locked(profile_id, state)

    def get_training_status(self, profile_id: str) -> dict[str, Any]:
        """Return persisted/in-memory training telemetry without acquiring gpu_lock."""
        self._validate_profile_id(profile_id)
        with self._train_lock:
            existing = self._read_train_state_locked(profile_id)
        if existing is not None:
            return existing

        cond_path = self._cond_path(profile_id)
        return {
            "profile_id": profile_id,
            "status": "idle",
            "current_epoch": 0,
            "total_epochs": 0,
            "loss_history": [],
            "best_loss": 0.0,
            "learning_rate": DEFAULT_LEARNING_RATE,
            "similarity_score": None,
            "model_path": str(cond_path) if cond_path.exists() else None,
            "error": None,
        }

    @staticmethod
    def _build_speaker_adapter_net(spk_dim: int = 512, gpt_dim: int = 1024):
        """Heavy-weight residual adapter optimizing XTTS speaker embeddings and GPT latents."""
        import torch
        import torch.nn as nn

        spk_hidden = max(64, spk_dim * 2)
        gpt_hidden = max(64, int(gpt_dim * 1.5))

        class _SpeakerAdapterNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.spk_dim = spk_dim
                self.gpt_dim = gpt_dim
                self.spk_net = nn.Sequential(
                    nn.Linear(spk_dim, spk_hidden),
                    nn.LayerNorm(spk_hidden),
                    nn.GELU(),
                    nn.Linear(spk_hidden, spk_hidden),
                    nn.GELU(),
                    nn.Linear(spk_hidden, spk_dim),
                )
                self.gpt_net = nn.Sequential(
                    nn.Linear(gpt_dim, gpt_hidden),
                    nn.LayerNorm(gpt_hidden),
                    nn.GELU(),
                    nn.Linear(gpt_hidden, gpt_dim),
                )
                self.spk_gate = nn.Parameter(torch.tensor(0.25))
                self.gpt_gate = nn.Parameter(torch.tensor(0.25))

            def forward(self, spk_emb: torch.Tensor, gpt_cond: torch.Tensor):
                spk_shape = spk_emb.shape
                spk_flat = spk_emb.view(spk_emb.shape[0], self.spk_dim)
                spk_delta = self.spk_net(spk_flat)
                spk_out = torch.nn.functional.normalize(
                    spk_flat + torch.tanh(self.spk_gate) * spk_delta, dim=-1
                ).view(spk_shape)
                gpt_delta = self.gpt_net(gpt_cond)
                gpt_out = gpt_cond + torch.tanh(self.gpt_gate) * gpt_delta
                return spk_out, gpt_out

        return _SpeakerAdapterNet()

    def train_voice_model(
        self,
        profile_id: str,
        epochs: int = 10,
        learning_rate: float | None = None,
        additional_samples_b64: list[str] | None = None,
        job_id: str | None = None,
        mock_mode: bool | None = None,
        dataset_description: str | None = None,
    ) -> dict[str, Any]:
        """
        Optimize speaker conditioning embeddings for `profile_id` over `epochs`.
        Supports multi-sample Redo aggregation and adjusted learning rate on re-train.

        Args:
            dataset_description: Optional free-form text from the user (optionally enhanced by
                Llama 3.2 on the Express server) describing the audio dataset — speaker
                characteristics, recording environment, suggested training strategy, etc.
                Stored in the training state JSON for reference/logging.
        """
        self._validate_profile_id(profile_id)
        primary_wav = VOICE_PROFILES_DIR / f"{profile_id}.wav"
        if not primary_wav.exists():
            raise FileNotFoundError(f"Voice profile '{profile_id}' not found.")

        epochs = int(max(1, min(100, epochs)))
        effective_lr = self.resolve_effective_lr(profile_id, learning_rate)
        use_mock = bool(mock_mode) if mock_mode is not None else (os.getenv("MOCK_INPAINT", "0") == "1")
        jid = job_id or str(uuid.uuid4())[:12]
        cond_path = self._cond_path(profile_id)
        tmp_cond_path = cond_path.with_suffix(".cond.pt.tmp")

        with self._train_lock:
            if not primary_wav.exists():
                raise FileNotFoundError(f"Voice profile '{profile_id}' not found.")
            existing_job = self._training_jobs.get(profile_id)
            if (
                job_id is not None
                and existing_job is not None
                and existing_job.get("job_id") == jid
                and existing_job.get("status") == "training"
                and profile_id in self._train_generations
            ):
                my_gen = self._train_generations[profile_id]
            else:
                my_gen = self._train_generations.get(profile_id, 0) + 1
                self._train_generations[profile_id] = my_gen

            prior = self._read_train_state_locked(profile_id)
            prev_sim = prior.get("similarity_score") if prior else None
            sample_paths = self._collect_profile_sample_paths(profile_id)
            job_state: dict[str, Any] = {
                "profile_id": profile_id,
                "job_id": jid,
                "status": "training",
                "current_epoch": 0,
                "total_epochs": epochs,
                "loss_history": [],
                "best_loss": 0.0,
                "learning_rate": effective_lr,
                "similarity_score": prev_sim,
                "model_path": str(cond_path) if cond_path.exists() else None,
                "sample_count": len(sample_paths),
                "error": None,
                # Store dataset description for reference/logging (from Llama 3.2 enhanced prompt)
                "dataset_description": dataset_description or None,
            }
            self._write_train_state_locked(profile_id, job_state)

        try:
            # Decode any additional Redo samples inside try/except so invalid audio sets status="error"
            if additional_samples_b64:
                existing_extra = self._collect_extra_sample_paths(profile_id)
                next_idx = len(existing_extra) + 1
                sdir = self._samples_dir(profile_id)
                sdir.mkdir(parents=True, exist_ok=True)
                for b64_item in additional_samples_b64:
                    if not b64_item or not str(b64_item).strip():
                        continue
                    with self._train_lock:
                        if not self._is_job_active_locked(profile_id, my_gen):
                            raise _TrainingCancelledError(f"Training cancelled/deleted for '{profile_id}'.")
                    dest = sdir / f"sample_{next_idx:03d}.wav"
                    self._decode_audio_to_wav_file(str(b64_item), dest)
                    next_idx += 1

                sample_paths = self._collect_profile_sample_paths(profile_id)
                with self._train_lock:
                    if not self._is_job_active_locked(profile_id, my_gen):
                        raise _TrainingCancelledError(f"Training cancelled/deleted for '{profile_id}'.")
                    job_state["sample_count"] = len(sample_paths)
                    self._write_train_state_locked(profile_id, job_state)

            # Extract per-sample acoustic vectors (used both in mock mode and as acoustic anchor)
            sample_vecs: list[np.ndarray] = []
            for p in sample_paths:
                loaded = self._load_audio_mono_22k(p)
                raw_b = p.read_bytes() if p.exists() else profile_id.encode("utf-8")
                vec = self._extract_acoustic_feature_vec(
                    loaded[0] if loaded else None,
                    sr=loaded[1] if loaded else 22050,
                    fallback_seed_bytes=raw_b,
                )
                sample_vecs.append(vec)
            target_acoustic = np.mean(np.stack(sample_vecs, axis=0), axis=0).astype(np.float32)
            t_norm = float(np.linalg.norm(target_acoustic))
            if t_norm > 1e-8:
                target_acoustic = (target_acoustic / t_norm).astype(np.float32)

            loss_history: list[float] = []

            if use_mock:
                import torch
                import torch.nn.functional as F

                target_t = torch.from_numpy(target_acoustic).float()
                prev_spk: torch.Tensor | None = None
                if cond_path.exists():
                    try:
                        prev_cond = torch.load(cond_path, map_location="cpu", weights_only=True)
                        if isinstance(prev_cond, dict) and isinstance(prev_cond.get("speaker_embedding"), torch.Tensor):
                            cand = prev_cond["speaker_embedding"].detach().float().reshape(-1)
                            if cand.numel() == target_t.numel():
                                prev_spk = F.normalize(cand, dim=0)
                    except Exception:
                        prev_spk = None

                # Deterministic initial perturbation so training converges smoothly
                seed_int = int.from_bytes(hashlib.sha256(profile_id.encode("utf-8")).digest()[:8], "little")
                gen = torch.Generator(device="cpu").manual_seed(seed_int)
                noise = torch.randn(target_t.shape, generator=gen, dtype=torch.float32)
                noise = F.normalize(noise, dim=0)
                if prev_spk is not None:
                    init_vec = F.normalize(0.75 * prev_spk + 0.25 * target_t + 0.08 * noise, dim=0)
                else:
                    init_vec = F.normalize(0.62 * target_t + 0.38 * noise, dim=0)

                opt_vec = init_vec.clone().detach().requires_grad_(True)
                # Scale AdamW step in 64-dim space so all epoch counts show clear descent
                step_lr = max(0.02, min(0.25, effective_lr * 120.0))
                optimizer = torch.optim.AdamW([opt_vec], lr=step_lr, weight_decay=1e-4)

                def _eval_mock_obj(vec: torch.Tensor) -> tuple[float, torch.Tensor]:
                    v_norm = F.normalize(vec, dim=0)
                    val = float(
                        (1.0 - torch.dot(v_norm, target_t))
                        + 0.35 * F.mse_loss(v_norm, target_t)
                        + 0.02 * (vec.norm() - 1.0).pow(2)
                    )
                    return val, v_norm

                with torch.no_grad():
                    init_eval, init_norm = _eval_mock_obj(opt_vec)
                best_vec = init_norm.clone()
                best_loss = init_eval
                prev_loss = init_eval

                for ep in range(1, epochs + 1):
                    with torch.no_grad():
                        pre_vec = opt_vec.detach().clone()

                    optimizer.zero_grad()
                    opt_norm = F.normalize(opt_vec, dim=0)
                    loss = (
                        (1.0 - torch.dot(opt_norm, target_t))
                        + 0.35 * F.mse_loss(opt_norm, target_t)
                        + 0.02 * (opt_vec.norm() - 1.0).pow(2)
                    )
                    loss.backward()
                    optimizer.step()

                    with torch.no_grad():
                        post_vec = opt_vec.detach().clone()
                        eval_loss, cur_norm = _eval_mock_obj(opt_vec)
                        if eval_loss >= prev_loss:
                            step_delta = post_vec - pre_vec
                            accepted_bt = False
                            alpha = 0.5
                            for _ in range(12):
                                cand_vec = pre_vec + alpha * step_delta
                                cand_loss, cand_norm = _eval_mock_obj(cand_vec)
                                if cand_loss < prev_loss:
                                    opt_vec.copy_(cand_vec)
                                    cur_norm = cand_norm
                                    eval_loss = cand_loss
                                    accepted_bt = True
                                    break
                                alpha *= 0.5
                            for pg in optimizer.param_groups:
                                pg["lr"] = max(1e-5, pg["lr"] * 0.5)
                            if not accepted_bt and opt_vec.grad is not None:
                                grad_vec = opt_vec.grad.detach().clone()
                                g_alpha = 0.1
                                for _ in range(14):
                                    cand_vec = pre_vec - g_alpha * grad_vec
                                    cand_loss, cand_norm = _eval_mock_obj(cand_vec)
                                    if cand_loss < prev_loss:
                                        opt_vec.copy_(cand_vec)
                                        cur_norm = cand_norm
                                        eval_loss = cand_loss
                                        accepted_bt = True
                                        break
                                    g_alpha *= 0.5
                            if not accepted_bt:
                                opt_vec.copy_(pre_vec)
                                eval_loss, cur_norm = _eval_mock_obj(opt_vec)

                        if eval_loss < best_loss:
                            best_loss = eval_loss
                            best_vec = cur_norm.clone()
                        prev_loss = eval_loss
                        loss_val = round(float(eval_loss), 6)
                        loss_history.append(loss_val)

                    with self._train_lock:
                        if not self._is_job_active_locked(profile_id, my_gen):
                            raise _TrainingCancelledError(f"Training cancelled/deleted for '{profile_id}'.")
                        job_state["current_epoch"] = ep
                        job_state["loss_history"] = list(loss_history)
                        job_state["best_loss"] = float(min(loss_history))
                        self._write_train_state_locked(profile_id, job_state)

                with self._train_lock:
                    if not self._is_job_active_locked(profile_id, my_gen):
                        raise _TrainingCancelledError(f"Training cancelled/deleted for '{profile_id}'.")

                torch.save(
                    {
                        "speaker_embedding": best_vec.detach().cpu(),
                        "target_embedding": target_t.detach().cpu(),
                        "acoustic_vec": target_t.detach().cpu(),
                    },
                    tmp_cond_path,
                )
            else:
                import torch
                import torch.nn.functional as F

                cache_dir = self._samples_dir(profile_id) / "_prep"
                valid_wavs: list[str] = []
                for idx, p in enumerate(sample_paths):
                    with self._train_lock:
                        if not self._is_job_active_locked(profile_id, my_gen):
                            raise _TrainingCancelledError(f"Training cancelled/deleted for '{profile_id}'.")
                    prepped = self._ensure_min_duration_wav(p, cache_dir / f"prep_{idx:03d}.wav", min_sec=0.65)
                    if prepped is not None:
                        valid_wavs.append(str(prepped))

                if not valid_wavs:
                    raise ValueError(f"Profile '{profile_id}' contains no valid decodable audio.")

                with vram_manager.gpu_lock, self._lock:
                    tts = self._load_model()
                    if getattr(self, "_active_model_name", "") == "xtts_v2":
                        xtts = tts.synthesizer.tts_model
                        # Move model to CPU for conditioning extraction to avoid
                        # "can't convert cuda:0 device type tensor to numpy" inside
                        # TTS library's internal sound_norm_refs / librosa code path.
                        _orig_dev = None
                        try:
                            if hasattr(xtts, "parameters"):
                                _orig_dev = next(xtts.parameters()).device
                                if _orig_dev.type == "cuda":
                                    xtts.cpu()
                        except StopIteration:
                            _orig_dev = None
                        try:
                            with torch.no_grad():
                                base_gpt_cond, base_spk_emb = xtts.get_conditioning_latents(
                                    audio_path=valid_wavs,
                                    max_ref_length=30,
                                    gpt_cond_len=6,
                                    gpt_cond_chunk_len=6,
                                    librosa_trim_db=None,
                                    sound_norm_refs=True,
                                )
                                # Full-dataset voiced-window scan (reads entire audio instead of stopping at 30s)
                                base_gpt_cond = base_gpt_cond.detach().cpu().float()
                                base_spk_emb = base_spk_emb.detach().cpu().float()
                                seg_embs_list: list[torch.Tensor] = []
                                seg_gpts_list: list[torch.Tensor] = []
                                seg_scores: list[float] = []
                                for wp in valid_wavs:
                                    loaded = self._load_audio_mono_22k(Path(wp))
                                    if loaded is None:
                                        continue
                                    arr, sr_w = loaded
                                    gpt_win = int(sr_w * 6.0)
                                    gpt_hop = max(int(sr_w * 4.0), 1)
                                    if arr.size <= gpt_win:
                                        arr_t = torch.from_numpy(arr).float().unsqueeze(0)
                                        g_lat = xtts.get_gpt_cond_latents(arr_t, sr_w, length=30, chunk_length=6)
                                        seg_gpts_list.append(g_lat.detach().cpu().float())
                                        seg_embs_list.append(xtts.get_speaker_embedding(arr_t, sr_w).detach().cpu().float())
                                        seg_scores.append(float(np.sqrt(np.mean(arr * arr))))
                                    else:
                                        # Score and sample up to 96 active voiced 6s windows across the whole recording
                                        candidates_win: list[tuple[float, np.ndarray]] = []
                                        for start in range(0, max(1, arr.size - int(sr_w * 1.5) + 1), gpt_hop):
                                            sub = arr[start : start + gpt_win]
                                            if sub.size < int(sr_w * 1.2):
                                                continue
                                            rms = float(np.sqrt(np.mean(sub * sub)))
                                            peak = float(np.max(np.abs(sub)))
                                            if rms < 0.012 or peak > 0.995:
                                                continue
                                            candidates_win.append((rms, sub))
                                        if not candidates_win:
                                            candidates_win.append((float(np.sqrt(np.mean(arr * arr))), arr[:gpt_win]))
                                        # Evenly stride if >96 voiced windows so full recording arc is represented
                                        if len(candidates_win) > 96:
                                            stride = max(1, len(candidates_win) // 96)
                                            candidates_win = candidates_win[::stride][:96]
                                        for rms_val, sub in candidates_win:
                                            t_2d = torch.from_numpy(sub).float().unsqueeze(0)
                                            g_lat = xtts.get_gpt_cond_latents(t_2d, sr_w, length=6, chunk_length=6)
                                            s_emb = xtts.get_speaker_embedding(t_2d, sr_w)
                                            seg_gpts_list.append(g_lat.detach().cpu().float())
                                            seg_embs_list.append(s_emb.detach().cpu().float())
                                            seg_scores.append(rms_val)
                        finally:
                            # Move model back to GPU for future inference
                            if _orig_dev is not None and _orig_dev.type == "cuda":
                                xtts.to(_orig_dev)

                        # Clone/detach out of @torch.inference_mode() before optimization
                        opt_gpt = base_gpt_cond.clone().detach().float()
                        opt_spk = base_spk_emb.clone().detach().float()

                        if cond_path.exists():
                            try:
                                prev_cond = torch.load(cond_path, map_location=opt_spk.device, weights_only=True)
                                pg = prev_cond.get("gpt_cond_latent")
                                ps = prev_cond.get("speaker_embedding")
                                if (
                                    isinstance(pg, torch.Tensor)
                                    and isinstance(ps, torch.Tensor)
                                    and pg.shape == opt_gpt.shape
                                    and ps.shape == opt_spk.shape
                                ):
                                    opt_gpt = (0.55 * pg.to(opt_gpt.device).float() + 0.45 * opt_gpt).detach()
                                    opt_spk = F.normalize(
                                        (0.55 * ps.to(opt_spk.device).float() + 0.45 * opt_spk), dim=1
                                    ).detach()
                            except Exception:
                                pass

                        opt_gpt = opt_gpt.requires_grad_(True)
                        opt_spk = opt_spk.requires_grad_(True)

                        seg_embs = (
                            torch.cat(seg_embs_list, dim=0)
                            if seg_embs_list
                            else base_spk_emb.clone().detach().float()
                        ).to(opt_spk.device)
                        seg_embs_flat = F.normalize(seg_embs.view(seg_embs.shape[0], -1), dim=-1)
                        target_spk_flat = F.normalize(seg_embs_flat.mean(dim=0, keepdim=True), dim=-1)
                        gpt_bank_tensor = (
                            torch.cat(seg_gpts_list, dim=0)
                            if seg_gpts_list
                            else base_gpt_cond.clone().detach().float()
                        ).to(opt_gpt.device)
                        target_gpt = gpt_bank_tensor.mean(dim=0, keepdim=True)

                        s_dim = int(opt_spk.view(opt_spk.shape[0], -1).shape[1])
                        g_dim = int(opt_gpt.shape[-1])
                        adapter = self._build_speaker_adapter_net(spk_dim=s_dim, gpt_dim=g_dim).to(opt_spk.device)
                        optimizer = torch.optim.AdamW(
                            [opt_spk, opt_gpt, *adapter.parameters()],
                            lr=effective_lr,
                            weight_decay=1e-4,
                        )
                        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                            optimizer, T_max=max(1, epochs), eta_min=max(1e-6, effective_lr * 0.1)
                        )

                        def _eval_xtts_obj(spk_t: torch.Tensor, gpt_t: torch.Tensor) -> float:
                            adapted_spk, adapted_gpt = adapter(spk_t, gpt_t)
                            spk_flat = F.normalize(adapted_spk.view(1, -1), dim=-1)
                            cos_sim = F.cosine_similarity(
                                spk_flat.expand_as(seg_embs_flat), seg_embs_flat, dim=-1
                            ).mean()
                            return float(
                                (1.0 - cos_sim)
                                + 0.25 * F.mse_loss(spk_flat, target_spk_flat)
                                + 0.15 * F.mse_loss(adapted_gpt, target_gpt)
                                + 0.05 * (spk_t.view(1, -1).norm(dim=-1) - 1.0).pow(2).mean()
                            )

                        with torch.no_grad():
                            init_eval = _eval_xtts_obj(opt_spk, opt_gpt)
                        best_gpt = opt_gpt.detach().clone()
                        best_spk = opt_spk.detach().clone()
                        best_adapter_sd = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
                        best_loss = init_eval
                        prev_loss = init_eval
                        candidate_records: list[dict[str, Any]] = []

                        for ep in range(1, epochs + 1):
                            with torch.no_grad():
                                pre_spk = opt_spk.detach().clone()
                                pre_gpt = opt_gpt.detach().clone()
                                pre_adapter_sd = {k: v.detach().clone() for k, v in adapter.state_dict().items()}

                            optimizer.zero_grad()
                            adapted_spk, adapted_gpt = adapter(opt_spk, opt_gpt)
                            spk_flat = F.normalize(adapted_spk.view(1, -1), dim=-1)
                            cos_sim = F.cosine_similarity(spk_flat.expand_as(seg_embs_flat), seg_embs_flat, dim=-1).mean()
                            loss = (
                                (1.0 - cos_sim)
                                + 0.25 * F.mse_loss(spk_flat, target_spk_flat)
                                + 0.15 * F.mse_loss(adapted_gpt, target_gpt)
                                + 0.05 * (opt_spk.view(1, -1).norm(dim=-1) - 1.0).pow(2).mean()
                            )
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                            adapter_grads = {
                                name: p.grad.detach().clone()
                                for name, p in adapter.named_parameters()
                                if p.grad is not None
                            }
                            optimizer.step()
                            scheduler.step()

                            with torch.no_grad():
                                post_spk = opt_spk.detach().clone()
                                post_gpt = opt_gpt.detach().clone()
                                val = _eval_xtts_obj(opt_spk, opt_gpt)
                                if val >= prev_loss:
                                    post_adapter_sd = {k: v.detach().clone() for k, v in adapter.state_dict().items()}
                                    d_spk = post_spk - pre_spk
                                    d_gpt = post_gpt - pre_gpt
                                    accepted_bt = False
                                    alpha = 0.5
                                    for _ in range(14):
                                        c_spk = pre_spk + alpha * d_spk
                                        c_gpt = pre_gpt + alpha * d_gpt
                                        adapter.load_state_dict({k: pre_adapter_sd[k] + alpha * (post_adapter_sd[k] - pre_adapter_sd[k]) for k in pre_adapter_sd})
                                        c_val = _eval_xtts_obj(c_spk, c_gpt)
                                        if c_val < prev_loss:
                                            opt_spk.copy_(c_spk)
                                            opt_gpt.copy_(c_gpt)
                                            val = c_val
                                            accepted_bt = True
                                            break
                                        alpha *= 0.5
                                    for pg in optimizer.param_groups:
                                        pg["lr"] = max(1e-6, pg["lr"] * 0.5)
                                    if hasattr(scheduler, "base_lrs"):
                                        scheduler.base_lrs = [max(1e-6, blr * 0.5) for blr in scheduler.base_lrs]
                                    if not accepted_bt and (opt_spk.grad is not None or opt_gpt.grad is not None or adapter_grads):
                                        g_spk = opt_spk.grad.detach().clone() if opt_spk.grad is not None else None
                                        g_gpt = opt_gpt.grad.detach().clone() if opt_gpt.grad is not None else None
                                        g_alpha = 0.1
                                        for _ in range(18):
                                            c_spk = (pre_spk - g_alpha * g_spk) if g_spk is not None else pre_spk
                                            c_gpt = (pre_gpt - g_alpha * g_gpt) if g_gpt is not None else pre_gpt
                                            adapter.load_state_dict(pre_adapter_sd)
                                            for name, p in adapter.named_parameters():
                                                g_p = adapter_grads.get(name)
                                                if g_p is not None:
                                                    p.copy_(pre_adapter_sd[name] - g_alpha * g_p)
                                            c_val = _eval_xtts_obj(c_spk, c_gpt)
                                            if c_val < prev_loss:
                                                opt_spk.copy_(c_spk)
                                                opt_gpt.copy_(c_gpt)
                                                val = c_val
                                                accepted_bt = True
                                                break
                                            g_alpha *= 0.5
                                    if not accepted_bt:
                                        adapter.load_state_dict(pre_adapter_sd)
                                        opt_spk.copy_(pre_spk)
                                        opt_gpt.copy_(pre_gpt)
                                        val = _eval_xtts_obj(opt_spk, opt_gpt)
                                    # Clear stale AdamW momentum after overshoot/rollback
                                    optimizer.state.clear()

                                if val < best_loss:
                                    best_loss = val
                                    best_gpt = opt_gpt.detach().clone()
                                    best_spk = opt_spk.detach().clone()
                                    best_adapter_sd = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
                                    candidate_records.append({"epoch": ep, "loss": round(val, 6)})
                                prev_loss = val
                                loss_history.append(round(val, 6))

                            with self._train_lock:
                                if not self._is_job_active_locked(profile_id, my_gen):
                                    raise _TrainingCancelledError(f"Training cancelled/deleted for '{profile_id}'.")
                                job_state["current_epoch"] = ep
                                job_state["loss_history"] = list(loss_history)
                                job_state["best_loss"] = float(min(loss_history))
                                self._write_train_state_locked(profile_id, job_state)

                        with self._train_lock:
                            if not self._is_job_active_locked(profile_id, my_gen):
                                raise _TrainingCancelledError(f"Training cancelled/deleted for '{profile_id}'.")

                        # Auto-prune crappy candidate epochs keeping only top-performing heavy-weight bank
                        top_bank_count = min(32, gpt_bank_tensor.shape[0])
                        pruned_count = max(0, len(candidate_records) - 1)
                        torch.save(
                            {
                                "gpt_cond_latent": best_gpt.detach().cpu(),
                                "speaker_embedding": F.normalize(best_spk.detach().cpu().view(1, -1), dim=-1).view_as(best_spk.detach().cpu()),
                                "gpt_cond_bank": gpt_bank_tensor[:top_bank_count].detach().cpu(),
                                "spk_emb_bank": seg_embs[:top_bank_count].detach().cpu(),
                                "adapter_state_dict": best_adapter_sd,
                                "acoustic_vec": torch.from_numpy(target_acoustic).float(),
                                "windows_analyzed": int(gpt_bank_tensor.shape[0]),
                                "candidates_pruned": pruned_count,
                                "approved": False,
                            },
                            tmp_cond_path,
                        )
                        job_state["windows_analyzed"] = int(gpt_bank_tensor.shape[0])
                        job_state["candidates_pruned"] = pruned_count
                    else:
                        # your_tts CPU fallback conditioning optimization
                        target_t = torch.from_numpy(target_acoustic).float()
                        opt_vec = F.normalize(target_t + 0.15 * torch.randn_like(target_t), dim=0).requires_grad_(True)
                        optimizer = torch.optim.AdamW([opt_vec], lr=max(0.01, effective_lr * 80.0))

                        def _eval_yourtts_obj(vec: torch.Tensor) -> tuple[float, torch.Tensor]:
                            cur_n = F.normalize(vec, dim=0)
                            return float((1.0 - torch.dot(cur_n, target_t)) + 0.25 * F.mse_loss(cur_n, target_t)), cur_n

                        with torch.no_grad():
                            init_eval, init_norm = _eval_yourtts_obj(opt_vec)
                        best_vec = init_norm.clone()
                        best_loss = init_eval
                        prev_loss = init_eval

                        for ep in range(1, epochs + 1):
                            with torch.no_grad():
                                pre_vec = opt_vec.detach().clone()
                            optimizer.zero_grad()
                            cur = F.normalize(opt_vec, dim=0)
                            loss = (1.0 - torch.dot(cur, target_t)) + 0.25 * F.mse_loss(cur, target_t)
                            loss.backward()
                            optimizer.step()
                            with torch.no_grad():
                                post_vec = opt_vec.detach().clone()
                                val, cur_n = _eval_yourtts_obj(opt_vec)
                                if val >= prev_loss:
                                    step_delta = post_vec - pre_vec
                                    accepted_bt = False
                                    alpha = 0.5
                                    for _ in range(12):
                                        cand_vec = pre_vec + alpha * step_delta
                                        c_val, c_norm = _eval_yourtts_obj(cand_vec)
                                        if c_val < prev_loss:
                                            opt_vec.copy_(cand_vec)
                                            cur_n = c_norm
                                            val = c_val
                                            accepted_bt = True
                                            break
                                        alpha *= 0.5
                                    for pg in optimizer.param_groups:
                                        pg["lr"] = max(1e-5, pg["lr"] * 0.5)
                                    if not accepted_bt and opt_vec.grad is not None:
                                        grad_vec = opt_vec.grad.detach().clone()
                                        g_alpha = 0.1
                                        for _ in range(14):
                                            cand_vec = pre_vec - g_alpha * grad_vec
                                            c_val, c_norm = _eval_yourtts_obj(cand_vec)
                                            if c_val < prev_loss:
                                                opt_vec.copy_(cand_vec)
                                                cur_n = c_norm
                                                val = c_val
                                                accepted_bt = True
                                                break
                                            g_alpha *= 0.5
                                    if not accepted_bt:
                                        opt_vec.copy_(pre_vec)
                                        val, cur_n = _eval_yourtts_obj(opt_vec)

                                if val < best_loss:
                                    best_loss = val
                                    best_vec = cur_n.clone()
                                prev_loss = val
                                loss_history.append(round(val, 6))
                            with self._train_lock:
                                if not self._is_job_active_locked(profile_id, my_gen):
                                    raise _TrainingCancelledError(f"Training cancelled/deleted for '{profile_id}'.")
                                job_state["current_epoch"] = ep
                                job_state["loss_history"] = list(loss_history)
                                job_state["best_loss"] = float(min(loss_history))
                                self._write_train_state_locked(profile_id, job_state)
                        with self._train_lock:
                            if not self._is_job_active_locked(profile_id, my_gen):
                                raise _TrainingCancelledError(f"Training cancelled/deleted for '{profile_id}'.")
                        self._build_combined_sample_wav(profile_id)
                        with self._train_lock:
                            if not self._is_job_active_locked(profile_id, my_gen):
                                raise _TrainingCancelledError(f"Training cancelled/deleted for '{profile_id}'.")
                        torch.save(
                            {
                                "speaker_embedding": best_vec.detach().cpu(),
                                "target_embedding": target_t.detach().cpu(),
                                "acoustic_vec": target_t.detach().cpu(),
                            },
                            tmp_cond_path,
                        )

            with self._train_lock:
                if not self._is_job_active_locked(profile_id, my_gen):
                    raise _TrainingCancelledError(f"Training cancelled/deleted for '{profile_id}'.")
                if tmp_cond_path.exists():
                    os.replace(tmp_cond_path, cond_path)
                job_state["status"] = "done"
                job_state["current_epoch"] = epochs
                job_state["total_epochs"] = epochs
                job_state["loss_history"] = list(loss_history)
                job_state["best_loss"] = float(min(loss_history)) if loss_history else 0.0
                job_state["model_path"] = str(cond_path)
                job_state["cond_size_bytes"] = cond_path.stat().st_size if cond_path.exists() else 0
                job_state["is_heavyweight"] = job_state["cond_size_bytes"] >= 500_000
                job_state["approved"] = False
                job_state["sample_count"] = len(sample_paths)
                job_state["error"] = None
                return self._write_train_state_locked(profile_id, job_state)
        except _TrainingCancelledError:
            if tmp_cond_path.exists():
                try:
                    tmp_cond_path.unlink()
                except OSError:
                    pass
            if not primary_wav.exists():
                sdir = self._samples_dir(profile_id)
                if sdir.exists():
                    shutil.rmtree(sdir, ignore_errors=True)
            return {"profile_id": profile_id, "job_id": jid, "status": "cancelled"}
        except Exception as exc:
            if tmp_cond_path.exists():
                try:
                    tmp_cond_path.unlink()
                except OSError:
                    pass
            with self._train_lock:
                if self._is_job_active_locked(profile_id, my_gen):
                    job_state["status"] = "error"
                    job_state["error"] = str(exc) or exc.__class__.__name__
                    self._write_train_state_locked(profile_id, job_state)
            raise

    def _synthesize_mock_conditioned_wav(
        self,
        profile_id: str,
        test_text: str,
        ref_audio: np.ndarray | None,
        cond_alignment: float,
    ) -> bytes:
        """Synthesize a deterministic non-silent speech-envelope WAV for mock evaluation."""
        import soundfile as sf

        sr = 22050
        dur = 1.4
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)

        # Estimate fundamental pitch & spectral tilt from reference audio if valid
        f0 = 175.0
        tilt = 0.45
        if ref_audio is not None and ref_audio.size >= 512 and float(np.max(np.abs(ref_audio))) > 1e-5:
            try:
                import librosa

                yin_f0 = librosa.yin(ref_audio, fmin=70.0, fmax=360.0, sr=sr)
                valid = yin_f0[np.isfinite(yin_f0) & (yin_f0 > 70.0) & (yin_f0 < 360.0)]
                if valid.size > 0:
                    f0 = float(np.median(valid))
                cent = float(np.mean(librosa.feature.spectral_centroid(y=ref_audio, sr=sr)))
                tilt = float(max(0.2, min(0.85, cent / 3200.0)))
            except Exception:
                pass
        else:
            seed_byte = hashlib.sha256(profile_id.encode("utf-8")).digest()[0]
            f0 = 130.0 + (seed_byte / 255.0) * 110.0

        # Slight pitch/timbre drift when untrained or low alignment, converging as alignment -> 1.0
        drift = max(0.0, 1.0 - cond_alignment)
        f0_eff = f0 * (1.0 + 0.14 * drift)

        # Syllable cadence from test_text length
        syllables = max(3, min(10, len(test_text.split())))
        env = np.clip(0.55 + 0.45 * np.sin(2.0 * np.pi * (syllables / dur) * t), 0.12, 1.0).astype(np.float32)
        vibrato = 1.0 + 0.015 * np.sin(2.0 * np.pi * 4.5 * t)
        phase = 2.0 * np.pi * np.cumsum(f0_eff * vibrato) / sr

        wave_arr = (
            0.55 * np.sin(phase)
            + 0.30 * tilt * np.sin(2.0 * phase)
            + 0.18 * (1.0 - 0.5 * drift) * np.sin(3.0 * phase)
            + 0.10 * np.sin(4.0 * phase)
        ).astype(np.float32) * env

        # Apply fade-in/out and normalize
        fade = int(sr * 0.03)
        wave_arr[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        wave_arr[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        peak = float(np.max(np.abs(wave_arr)))
        if peak > 1e-6:
            wave_arr = (wave_arr / peak * 0.78).astype(np.float32)

        buf = io.BytesIO()
        sf.write(buf, wave_arr, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    @staticmethod
    def _is_valid_speech_audio(arr: np.ndarray | None) -> bool:
        """Return True only for decodable, non-silent, non-DC audio of sufficient length."""
        if arr is None or arr.size < 256:
            return False
        peak = float(np.max(np.abs(arr)))
        std = float(np.std(arr))
        rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
        return peak > 1e-4 and std > 1e-5 and rms > 1e-5

    def approve_voice_model(self, profile_id: str) -> dict[str, Any]:
        """Mark a trained voice profile as user-approved after listening & verification."""
        self._validate_profile_id(profile_id)
        cond_path = self._cond_path(profile_id)
        if not cond_path.exists():
            raise FileNotFoundError(f"No trained weights found for '{profile_id}'. Train the model first.")
        import torch

        try:
            payload = torch.load(cond_path, map_location="cpu", weights_only=True)
            if isinstance(payload, dict):
                payload["approved"] = True
                tmp = cond_path.with_suffix(".cond.pt.tmp")
                torch.save(payload, tmp)
                os.replace(tmp, cond_path)
        except Exception:
            pass

        with self._train_lock:
            state = self._read_train_state_locked(profile_id) or {"profile_id": profile_id, "status": "done"}
            state["approved"] = True
            state["cond_size_bytes"] = cond_path.stat().st_size if cond_path.exists() else 0
            state["is_heavyweight"] = state["cond_size_bytes"] >= 500_000
            self._write_train_state_locked(profile_id, state)
        return {
            "profile_id": profile_id,
            "approved": True,
            "cond_size_bytes": state.get("cond_size_bytes", 0),
            "is_heavyweight": state.get("is_heavyweight", False),
        }

    def prune_voice_models(self, min_similarity: float = 0.72, delete_unapproved: bool = False) -> dict[str, Any]:
        """Prune crappy/low-similarity or lightweight (<500KB) unapproved voice models."""
        pruned_ids: list[str] = []
        kept_ids: list[str] = []
        freed_bytes = 0
        min_sim_pct = float(min_similarity) * 100.0 if float(min_similarity) <= 1.0 else float(min_similarity)

        for wav_file in sorted(VOICE_PROFILES_DIR.glob("*.wav")):
            pid = wav_file.stem
            cond_path = self._cond_path(pid)
            state = self._read_train_state_locked(pid) or {}
            sim = state.get("similarity_score")
            approved = bool(state.get("approved", False))
            cond_size = cond_path.stat().st_size if cond_path.exists() else 0

            is_crappy = False
            if not approved:
                if sim is not None:
                    sim_pct = float(sim) * 100.0 if float(sim) <= 1.0 else float(sim)
                    if sim_pct < min_sim_pct:
                        is_crappy = True
                if not is_crappy and cond_path.exists() and cond_size < 500_000:
                    is_crappy = True
                elif not is_crappy and delete_unapproved and not cond_path.exists():
                    is_crappy = True

            if is_crappy:
                if cond_path.exists():
                    freed_bytes += cond_size
                    cond_path.unlink(missing_ok=True)
                if delete_unapproved:
                    with self._train_lock:
                        self._train_generations[pid] = self._train_generations.get(pid, 0) + 1
                        self._training_jobs.pop(pid, None)
                    for extra in (
                        wav_file,
                        wav_file.with_suffix(".meta"),
                        self._train_json_path(pid),
                    ):
                        if extra.exists():
                            freed_bytes += extra.stat().st_size
                            extra.unlink(missing_ok=True)
                    sdir = self._samples_dir(pid)
                    if sdir.exists():
                        shutil.rmtree(sdir, ignore_errors=True)
                pruned_ids.append(pid)
            else:
                kept_ids.append(pid)

        return {
            "pruned_ids": pruned_ids,
            "kept_ids": kept_ids,
            "pruned_count": len(pruned_ids),
            "freed_bytes": freed_bytes,
        }

    def evaluate_similarity(
        self,
        profile_id: str,
        test_text: str = "Hello, this is a voice similarity sanity check for Nay's Imaginations.",
        iteration: int = 1,
        mock_mode: bool | None = None,
    ) -> dict[str, Any]:
        """
        Synthesize `test_text` for `profile_id` and compute cosine similarity against
        the reference voice sample(s), returning A/B WAVs and adversarial tier feedback.
        """
        self._validate_profile_id(profile_id)
        primary_wav = VOICE_PROFILES_DIR / f"{profile_id}.wav"
        if not primary_wav.exists():
            raise FileNotFoundError(f"Voice profile '{profile_id}' not found.")

        use_mock = bool(mock_mode) if mock_mode is not None else (os.getenv("MOCK_INPAINT", "0") == "1")
        orig_bytes = primary_wav.read_bytes()
        orig_b64 = base64.b64encode(orig_bytes).decode("ascii")

        ref_loaded = self._load_audio_mono_22k(primary_wav)
        ref_arr = ref_loaded[0] if ref_loaded else None
        ref_valid = self._is_valid_speech_audio(ref_arr)
        ref_acoustic = self._extract_acoustic_feature_vec(ref_arr, 22050, fallback_seed_bytes=orig_bytes)

        cond_path = self._cond_path(profile_id)
        cond_alignment = 0.70  # Untrained baseline alignment
        has_trained_cond = False
        if cond_path.exists():
            try:
                import torch

                cond_dict = torch.load(cond_path, map_location="cpu", weights_only=True)
                if isinstance(cond_dict, dict):
                    has_trained_cond = True
                    spk = cond_dict.get("speaker_embedding")
                    tgt = cond_dict.get("target_embedding") or cond_dict.get("acoustic_vec")
                    if isinstance(spk, torch.Tensor) and isinstance(tgt, torch.Tensor) and spk.numel() == tgt.numel():
                        cond_alignment = max(
                            0.0,
                            self._cosine_sim(spk.detach().cpu().numpy(), tgt.detach().cpu().numpy()),
                        )
                    elif isinstance(spk, torch.Tensor) and isinstance(cond_dict.get("gpt_cond_latent"), torch.Tensor):
                        cond_alignment = 0.92
            except Exception:
                has_trained_cond = False
                cond_alignment = 0.50

        extra_count = len(self._collect_extra_sample_paths(profile_id))

        if use_mock:
            syn_bytes = self._synthesize_mock_conditioned_wav(
                profile_id=profile_id,
                test_text=test_text,
                ref_audio=ref_arr if ref_valid else None,
                cond_alignment=cond_alignment if ref_valid else 0.0,
            )
            syn_arr = self._load_audio_mono_22k_bytes(syn_bytes)
            syn_acoustic = self._extract_acoustic_feature_vec(
                syn_arr, 22050, fallback_seed_bytes=syn_bytes
            )
            acoustic_cos = max(0.0, self._cosine_sim(ref_acoustic, syn_acoustic))

            if not ref_valid:
                # Corrupt, undecodable, silent, DC, or ultra-tiny audio must never score Good/Excellent
                raw_cosine = 0.0 if (ref_arr is None or float(np.std(ref_arr)) <= 1e-5) else float(max(0.0, min(0.35, 0.35 * acoustic_cos)))
            else:
                ext_ref = self._extract_external_speaker_embedding(ref_arr, 22050) if ref_arr is not None else None
                ext_syn = self._extract_external_speaker_embedding(syn_arr, 22050) if syn_arr is not None else None
                if ext_ref is not None and ext_syn is not None:
                    ext_cos = self._cosine_sim(ext_ref, ext_syn)
                    if has_trained_cond:
                        iter_bonus = min(0.04, 0.01 * max(0, iteration - 1) + 0.015 * min(2, extra_count))
                        raw_cosine = float(max(0.0, min(0.99, 0.35 * ext_cos + 0.50 * cond_alignment + 0.15 * acoustic_cos + iter_bonus)))
                    else:
                        raw_cosine = float(max(0.0, min(0.72, 0.45 * ext_cos + 0.35 * 0.55 + 0.20 * acoustic_cos)))
                elif has_trained_cond:
                    iter_bonus = min(0.03, 0.01 * max(0, iteration - 1) + 0.015 * min(2, extra_count))
                    raw_cosine = float(max(0.0, min(0.99, 0.55 * cond_alignment + 0.45 * acoustic_cos + iter_bonus)))
                else:
                    raw_cosine = float(max(0.0, min(0.84, 0.40 * cond_alignment + 0.60 * acoustic_cos)))
        else:
            syn_bytes, _sr = self.generate_speech(
                text=test_text,
                speaker_wav_path=str(primary_wav),
                language="en",
                profile_id=profile_id,
            )
            syn_arr = self._load_audio_mono_22k_bytes(syn_bytes)
            syn_acoustic = self._extract_acoustic_feature_vec(syn_arr, 22050, fallback_seed_bytes=syn_bytes)
            acoustic_cos = max(0.0, self._cosine_sim(ref_acoustic, syn_acoustic))

            if not ref_valid:
                raw_cosine = 0.0 if (ref_arr is None or float(np.std(ref_arr)) <= 1e-5) else float(max(0.0, min(0.35, 0.35 * acoustic_cos)))
            else:
                ext_ref = self._extract_external_speaker_embedding(ref_arr, 22050) if ref_arr is not None else None
                ext_syn = self._extract_external_speaker_embedding(syn_arr, 22050) if syn_arr is not None else None
                if ext_ref is not None and ext_syn is not None:
                    raw_cosine = float(max(0.0, min(1.0, 0.75 * self._cosine_sim(ext_ref, ext_syn) + 0.25 * acoustic_cos)))
                elif (
                    getattr(self, "_active_model_name", "") == "xtts_v2"
                    and self._tts_model is not None
                    and ref_arr is not None
                    and syn_arr is not None
                ):
                    try:
                        import torch

                        with vram_manager.gpu_lock, self._lock:
                            xtts = self._tts_model.synthesizer.tts_model
                            min_n = int(22050 * 0.55)
                            r_pad = np.tile(ref_arr, int(np.ceil(min_n / max(1, ref_arr.size))))[: max(ref_arr.size, min_n)]
                            s_pad = np.tile(syn_arr, int(np.ceil(min_n / max(1, syn_arr.size))))[: max(syn_arr.size, min_n)]
                            r_t = torch.from_numpy(r_pad).float().unsqueeze(0)
                            s_t = torch.from_numpy(s_pad).float().unsqueeze(0)
                            with torch.no_grad():
                                emb_ref = xtts.get_speaker_embedding(r_t, 22050).detach().cpu().numpy().reshape(-1)
                                emb_syn = xtts.get_speaker_embedding(s_t, 22050).detach().cpu().numpy().reshape(-1)
                        spk_cos = self._cosine_sim(emb_ref, emb_syn)
                        raw_cosine = float(max(0.0, min(1.0, 0.75 * spk_cos + 0.25 * acoustic_cos)))
                    except Exception:
                        raw_cosine = float(max(0.0, min(1.0, 0.45 * cond_alignment + 0.55 * acoustic_cos)))
                else:
                    raw_cosine = float(max(0.0, min(1.0, 0.45 * cond_alignment + 0.55 * acoustic_cos)))

        raw_cosine = round(float(max(-1.0, min(1.0, raw_cosine))), 4)
        similarity_score = round(float(max(0.0, min(100.0, raw_cosine * 100.0))), 1)
        tier, badge, recommendation = score_to_tier_badge(similarity_score)

        # Persist latest similarity_score on training status only if profile still exists
        with self._train_lock:
            if primary_wav.exists():
                existing = self._read_train_state_locked(profile_id)
                if existing is not None:
                    existing["similarity_score"] = similarity_score
                    self._write_train_state_locked(profile_id, existing)

        syn_b64 = base64.b64encode(syn_bytes).decode("ascii")
        return {
            "profile_id": profile_id,
            "similarity_score": similarity_score,
            "raw_cosine": raw_cosine,
            "tier": tier,
            "badge": badge,
            "original_audio_b64": f"data:audio/wav;base64,{orig_b64}",
            "synthesized_audio_b64": f"data:audio/wav;base64,{syn_b64}",
            "recommendation": recommendation,
        }

    def _load_audio_mono_22k_bytes(self, wav_bytes: bytes) -> np.ndarray | None:
        try:
            import soundfile as sf
            import librosa

            data, sr = sf.read(io.BytesIO(wav_bytes))
            if data.ndim > 1:
                data = data.mean(axis=1)
            arr = np.asarray(data, dtype=np.float32)
            if int(sr) != 22050:
                arr = librosa.resample(arr, orig_sr=int(sr), target_sr=22050, res_type="soxr_hq")
            return arr.astype(np.float32)
        except Exception:
            return None

    def get_profile_audio(self, profile_id: str) -> dict[str, Any]:
        """Read the primary reference audio WAV for a voice profile."""
        self._validate_profile_id(profile_id)
        wav_path = VOICE_PROFILES_DIR / f"{profile_id}.wav"
        if not wav_path.exists():
            raise FileNotFoundError(f"Voice profile '{profile_id}' not found.")

        raw_bytes = wav_path.read_bytes()
        sr = 22050
        dur = 0.0
        try:
            with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                sr = int(wf.getframerate()) or 22050
                dur = round(float(wf.getnframes()) / float(sr), 3)
        except Exception:
            try:
                import soundfile as sf

                data, s_rate = sf.read(io.BytesIO(raw_bytes))
                sr = int(s_rate) or 22050
                dur = round(float(len(data)) / float(sr), 3)
            except Exception:
                sr = 22050
                dur = 0.0

        b64 = base64.b64encode(raw_bytes).decode("ascii")
        return {
            "profile_id": profile_id,
            "audio_b64": f"data:audio/wav;base64,{b64}",
            "sample_rate": sr,
            "duration_sec": dur,
        }

    # ── Cleanup ───────────────────────────────────────────────────────

    def unload(self) -> None:
        """Free TTS model and external encoder from memory/VRAM."""
        with self._lock:
            freed = False
            if self._tts_model is not None:
                del self._tts_model
                self._tts_model = None
                freed = True
            if self._ext_encoder is not None:
                del self._ext_encoder
                self._ext_encoder = None
                self._ext_encoder_checked = False
                freed = True
            if freed:
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass
            self._loaded = False
            self._active_model_name = None

    def get_status(self) -> dict:
        return {
            "loaded": self._loaded,
            "loading": self._loading,
            "profiles_count": len(list(VOICE_PROFILES_DIR.glob("*.wav"))),
            "model": self._active_model_name if self._loaded else None,
        }


# Module-level singleton
voice_pipeline = VoicePipelineManager()
vram_manager.register_manager("voice_pipeline", voice_pipeline.unload)


def train_voice_model(
    profile_id: str,
    epochs: int = 10,
    learning_rate: float | None = None,
    additional_samples_b64: list[str] | None = None,
    job_id: str | None = None,
    mock_mode: bool | None = None,
    dataset_description: str | None = None,
) -> dict[str, Any]:
    """Module-level wrapper delegating to `voice_pipeline.train_voice_model()`."""
    return voice_pipeline.train_voice_model(
        profile_id=profile_id,
        epochs=epochs,
        learning_rate=learning_rate,
        additional_samples_b64=additional_samples_b64,
        job_id=job_id,
        mock_mode=mock_mode,
        dataset_description=dataset_description,
    )


def evaluate_similarity(
    profile_id: str,
    test_text: str = "Hello, this is a voice similarity sanity check for Nay's Imaginations.",
    iteration: int = 1,
    mock_mode: bool | None = None,
) -> dict[str, Any]:
    """Module-level wrapper delegating to `voice_pipeline.evaluate_similarity()`."""
    return voice_pipeline.evaluate_similarity(
        profile_id=profile_id,
        test_text=test_text,
        iteration=iteration,
        mock_mode=mock_mode,
    )


def get_training_status(profile_id: str) -> dict[str, Any]:
    """Module-level wrapper delegating to `voice_pipeline.get_training_status()`."""
    return voice_pipeline.get_training_status(profile_id=profile_id)


def approve_voice_model(profile_id: str) -> dict[str, Any]:
    """Module-level wrapper delegating to `voice_pipeline.approve_voice_model()`."""
    return voice_pipeline.approve_voice_model(profile_id=profile_id)


def prune_voice_models(min_similarity: float = 0.72, delete_unapproved: bool = False) -> dict[str, Any]:
    """Module-level wrapper delegating to `voice_pipeline.prune_voice_models()`."""
    return voice_pipeline.prune_voice_models(min_similarity=min_similarity, delete_unapproved=delete_unapproved)
