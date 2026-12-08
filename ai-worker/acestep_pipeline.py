"""ACE-Step 1.5 Music & Song Generation Pipeline (Official ACE-Step-1.5 Package).

Uses the official `acestep` package (`AceStepHandler` + `generate_music`)
with `ACE-Step/Ace-Step1.5` (`acestep-v15-turbo`, 4.46 GB DiT) and
6 GB VRAM CPU-offload (`offload_to_cpu=True`, `offload_dit_to_cpu=True`).

Supports:
  - 1 s to unlimited duration (single-pass up to 600 s; crossfade-stitched >600 s)
  - Full lyrics aligned with section tags ([Intro], [Verse], [Chorus], [Bridge], [Outro])
  - Chord progression + anchor key/scale + song structure + riff control
  - Voice cloning via reference_audio from existing voice profiles
  - Separate downloadable stems: Full Song, Pure Instrumental, and Karaoke backing track
"""

from __future__ import annotations

import base64
import gc
import io
import logging
import os
import random
import tempfile
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf
import torch

from pipeline_manager import pipeline_manager
from vram_manager import vram_manager

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MOCK_MODE: bool = os.getenv("MOCK_INPAINT", "0") == "1"


def _is_mock_mode() -> bool:
    return bool(pipeline_manager.mock_mode or os.getenv("MOCK_INPAINT", "0") == "1")
ACESTEP_ROOT = Path(__file__).resolve().parent / "ACE-Step-1.5"
ACESTEP_CHECKPOINTS = ACESTEP_ROOT / "checkpoints"
ACESTEP_SFT_MODEL = "acestep-v15-sft"
ACESTEP_TURBO_MODEL = "acestep-v15-turbo"
SAMPLE_RATE = 48_000

DURATION_MIN = 1.0
DURATION_CHUNK_MAX = 600.0

_QUALITY_STEPS: dict[str, int] = {
    "draft": 16,      # Fast SFT pass (or 8 if turbo fallback)
    "balanced": 24,   # High-clarity SFT with CFG + ADG
    "high": 32,       # Studio-grade SFT
    "ultra": 45,      # Maximum fidelity SFT
}


def _resolve_active_dit_model() -> str:
    """Prefer full non-distilled SFT model (supports CFG + ADG + Heun) when downloaded."""
    sft_weights = ACESTEP_CHECKPOINTS / ACESTEP_SFT_MODEL / "model.safetensors"
    if sft_weights.exists() and sft_weights.stat().st_size > 1_000_000_000:
        return ACESTEP_SFT_MODEL
    return ACESTEP_TURBO_MODEL


ACESTEP_MODEL_NAME = _resolve_active_dit_model()

# ---------------------------------------------------------------------------
# Chord / key helpers
# ---------------------------------------------------------------------------
_SCALE_INTERVALS: dict[str, list[int]] = {
    "major":           [0, 2, 4, 5, 7, 9, 11],
    "minor":           [0, 2, 3, 5, 7, 8, 10],
    "dorian":          [0, 2, 3, 5, 7, 9, 10],
    "phrygian":        [0, 1, 3, 5, 7, 8, 10],
    "lydian":          [0, 2, 4, 6, 7, 9, 11],
    "mixolydian":      [0, 2, 4, 5, 7, 9, 10],
    "locrian":         [0, 1, 3, 5, 6, 8, 10],
    "pentatonic_min":  [0, 3, 5, 7, 10],
    "pentatonic_maj":  [0, 2, 4, 7, 9],
    "blues":           [0, 3, 5, 6, 7, 10],
    "harmonic_minor":  [0, 2, 3, 5, 7, 8, 11],
}

_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_FLAT_NOTE_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
_FLAT_TO_SHARP: dict[str, str] = {
    "Db": "C#",
    "Eb": "D#",
    "Fb": "E",
    "Gb": "F#",
    "Ab": "G#",
    "Bb": "A#",
    "Cb": "B",
}


def parse_anchor_key(anchor_key: str) -> tuple[str, str]:
    parts = anchor_key.strip().split()
    if len(parts) >= 2:
        root = parts[0].capitalize()
        mode = "_".join(parts[1:]).lower()
    else:
        root = parts[0].capitalize() if parts else "C"
        mode = "major"
    if mode not in _SCALE_INTERVALS:
        mode = "minor" if "min" in mode else "major"
    return root, mode


def chords_to_prompt_fragment(
    anchor_key: str,
    chord_prog: list[str],
    allow_riffs: bool,
    bpm: Optional[int],
    song_structure: Optional[str] = None,
) -> str:
    root, mode = parse_anchor_key(anchor_key)
    mode_label = mode.replace("_", " ").title()
    prog_str = " - ".join(chord_prog) if chord_prog else "auto"
    riff_note = (
        "Embellish with passing chords and melodic riffs."
        if allow_riffs
        else "Keep strictly to the given chord progression."
    )
    bpm_str = f"BPM: {bpm}." if bpm else ""
    struct_str = f"Song structure: {song_structure.strip()}." if song_structure and song_structure.strip() else ""
    return (
        f"Key: {root} {mode_label}. {bpm_str} "
        f"Chord progression: {prog_str}. {struct_str} {riff_note}"
    ).strip()


def suggest_chords_from_key(anchor_key: str, length: int = 4) -> list[str]:
    root, mode = parse_anchor_key(anchor_key)
    use_flats = root.endswith("b") and root in _FLAT_TO_SHARP
    lookup_root = _FLAT_TO_SHARP.get(root, root)
    if lookup_root not in _NOTE_NAMES:
        lookup_root = "A"
        use_flats = False
    root_idx = _NOTE_NAMES.index(lookup_root)
    note_names = _FLAT_NOTE_NAMES if use_flats else _NOTE_NAMES

    intervals = _SCALE_INTERVALS.get(mode, _SCALE_INTERVALS["minor"])
    n = len(intervals)
    interval_set = {iv % 12 for iv in intervals}
    chords: list[str] = []
    for step in range(max(1, length)):
        i = step % n
        interval = intervals[i]
        note_idx = (root_idx + interval) % 12
        note = note_names[note_idx]
        if n == 7:
            third_half_steps = (intervals[(i + 2) % n] - interval) % 12
            fifth_half_steps = (intervals[(i + 4) % n] - interval) % 12
            if third_half_steps == 3 and fifth_half_steps == 6:
                quality = "dim"
            elif third_half_steps == 3:
                quality = "m"
            elif third_half_steps == 4 and fifth_half_steps == 8:
                quality = "aug"
            else:
                quality = ""
        else:
            has_min3 = (interval + 3) % 12 in interval_set
            has_dim5 = (interval + 6) % 12 in interval_set
            has_perf5 = (interval + 7) % 12 in interval_set
            if has_min3 and has_dim5 and not has_perf5:
                quality = "dim"
            elif has_min3:
                quality = "m"
            else:
                quality = ""
        chords.append(f"{note}{quality}")
    return chords


class _DummyLLMHandler:
    """Minimal stub so generate_music runs DiT-only cleanly without 3.4 GB LM VRAM."""
    llm_initialized = False


# ---------------------------------------------------------------------------
# Pipeline singleton
# ---------------------------------------------------------------------------
class AceStepPipelineManager:
    """Thread-safe singleton wrapping official AceStepHandler + 5Hz LLMHandler."""

    def __init__(self) -> None:
        self._handler: Any = None
        self._llm: Any = _DummyLLMHandler()
        self._lock = threading.Lock()
        self._loaded = False
        self._loading = False

    def _unload(self) -> None:
        if self._handler is not None:
            logger.info("ACE-Step: unloading DiT + 5Hz LM from memory")
            del self._handler
            self._handler = None
        if self._llm is not None and not isinstance(self._llm, _DummyLLMHandler):
            del self._llm
            self._llm = _DummyLLMHandler()
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload(self) -> None:
        with self._lock:
            self._unload()

    @property
    def status(self) -> dict:
        active = getattr(self, "_active_model_name", None) or _resolve_active_dit_model()
        return {
            "loaded": self._loaded,
            "loading": self._loading,
            "model": active if self._loaded else None,
            "dtype": "bfloat16" if torch.cuda.is_available() else "float32",
            "offload": "cpu_offload",
        }

    def _load(self) -> None:
        if self._loaded:
            return
        self._loading = True
        active_model = _resolve_active_dit_model()
        self._active_model_name = active_model
        logger.info("ACE-Step 1.5: initializing official handler (%s) …", active_model)
        try:
            from acestep.handler import AceStepHandler  # type: ignore
            from vector_quantize_pytorch.residual_fsq import ResidualFSQ

            if not getattr(ResidualFSQ.__init__, "_cpu_patched", False):
                _orig_rfsq_init = ResidualFSQ.__init__

                def _patched_rfsq_init(rfsq_self, *args, **kwargs):
                    with torch.device("cpu"):
                        return _orig_rfsq_init(rfsq_self, *args, **kwargs)

                _patched_rfsq_init._cpu_patched = True
                ResidualFSQ.__init__ = _patched_rfsq_init

            handler = AceStepHandler()
            # 6 GB VRAM safe settings: offload_to_cpu=True + offload_dit_to_cpu=True
            status_msg, ok = handler.initialize_service(
                project_root=str(ACESTEP_ROOT),
                config_path=active_model,
                device="cuda" if torch.cuda.is_available() else "cpu",
                use_flash_attention=False,
                compile_model=False,
                offload_to_cpu=True,
                offload_dit_to_cpu=True,
            )
            if not ok:
                raise RuntimeError(f"AceStepHandler initialization failed: {status_msg}")

            # Initialize 5Hz LM planner (acestep-5Hz-lm-1.7B) for real melody & harmony
            from acestep.llm_inference import LLMHandler  # type: ignore

            llm = LLMHandler()
            lm_msg, lm_ok = llm.initialize(
                checkpoint_dir=str(ACESTEP_CHECKPOINTS),
                lm_model_path="acestep-5Hz-lm-1.7B",
                backend="pt",
                device="cuda" if torch.cuda.is_available() else "cpu",
                offload_to_cpu=True,
            )
            if lm_ok:
                self._llm = llm
                logger.info("ACE-Step 1.5: 5Hz LM planner loaded (%s)", lm_msg)
            else:
                logger.warning("ACE-Step 1.5: 5Hz LM failed (%s), falling back to DiT-only", lm_msg)
                self._llm = _DummyLLMHandler()

            self._handler = handler
            self._loaded = True
            logger.info("ACE-Step 1.5: official handler + 5Hz LM ready (%s)", status_msg)
        except Exception as exc:
            logger.error("ACE-Step 1.5: load failed — %s", exc)
            raise
        finally:
            self._loading = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        vram_manager.free_other_pipelines(keep="acestep_pipeline")
        self._load()

    def _run_chunks(
        self,
        *,
        caption: str,
        lyrics: str,
        duration_sec: float,
        instrumental: bool,
        bpm: Optional[int],
        keyscale: str,
        num_steps: int,
        shift: float,
        guidance_scale: float,
        ref_audio_path: Optional[str],
        seed: int,
    ) -> tuple[np.ndarray, int]:
        """Run official generate_music across <=600s chunks and return (audio_np, sample_rate)."""
        from acestep.inference import generate_music, GenerationParams, GenerationConfig  # type: ignore

        crossfade_sec = 2.0
        chunk_durations: list[float] = []
        remaining = max(DURATION_MIN, float(duration_sec))
        while remaining > 0:
            if remaining <= DURATION_CHUNK_MAX:
                chunk_durations.append(remaining)
                break
            chunk_durations.append(DURATION_CHUNK_MAX)
            remaining -= (DURATION_CHUNK_MAX - crossfade_sec)

        segments: list[np.ndarray] = []
        out_sr = SAMPLE_RATE
        use_thinking = bool(getattr(self._llm, "llm_initialized", False))
        is_turbo = getattr(self, "_active_model_name", "") == ACESTEP_TURBO_MODEL

        effective_steps = 8 if is_turbo else max(16, int(num_steps))
        effective_guidance = 1.0 if is_turbo else max(3.5, float(guidance_scale))
        effective_sampler = "euler"
        use_adg = not is_turbo

        with tempfile.TemporaryDirectory() as tmp_dir:
            for idx, chunk_dur in enumerate(chunk_durations):
                params = GenerationParams(
                    task_type="text2music",
                    caption=caption[:1200],
                    lyrics="[Instrumental]" if instrumental else (lyrics or "[Verse]\nHarmonic melody")[0:4090],
                    instrumental=instrumental,
                    bpm=int(bpm) if bpm else None,
                    keyscale=keyscale,
                    vocal_language="en",
                    duration=float(chunk_dur),
                    inference_steps=effective_steps,
                    guidance_scale=effective_guidance,
                    use_adg=use_adg,
                    sampler_mode=effective_sampler,
                    shift=float(shift),
                    seed=int(seed + idx),
                    reference_audio=ref_audio_path,
                    thinking=use_thinking,
                    lm_cfg_scale=2.5,
                    use_cot_metas=use_thinking,
                    use_cot_caption=use_thinking,
                    use_cot_language=use_thinking,
                    enable_normalization=True,
                    normalization_db=-1.0,
                )
                config = GenerationConfig(
                    batch_size=1,
                    use_random_seed=False,
                    seeds=[int(seed + idx)],
                    audio_format="wav",
                )
                result = generate_music(
                    dit_handler=self._handler,
                    llm_handler=self._llm,
                    params=params,
                    config=config,
                    save_dir=tmp_dir,
                )
                if not result.success or not result.audios:
                    raise RuntimeError(result.error or result.status_message or "ACE-Step generation failed")

                audio_info = result.audios[0]
                if audio_info.get("path") and Path(audio_info["path"]).exists():
                    arr, out_sr = sf.read(audio_info["path"], dtype="float32")
                elif audio_info.get("tensor") is not None:
                    t = audio_info["tensor"]
                    arr = t.detach().cpu().float().numpy() if isinstance(t, torch.Tensor) else np.asarray(t, dtype=np.float32)
                    out_sr = int(audio_info.get("sample_rate", SAMPLE_RATE))
                else:
                    raise RuntimeError("No audio tensor or path returned by ACE-Step")

                if arr.ndim == 2 and arr.shape[0] <= 4 and arr.shape[1] > arr.shape[0]:
                    arr = arr.T
                elif arr.ndim == 1:
                    arr = arr[:, None]
                segments.append(arr.astype(np.float32))

        if len(segments) == 1:
            final_audio = segments[0]
        else:
            fade_samples = int(crossfade_sec * out_sr)
            final_audio = segments[0]
            for seg in segments[1:]:
                ov = min(fade_samples, len(final_audio), len(seg))
                if ov > 0:
                    fade_out = np.linspace(1.0, 0.0, ov, dtype=np.float32)[:, None]
                    fade_in = np.linspace(0.0, 1.0, ov, dtype=np.float32)[:, None]
                    blended = final_audio[-ov:] * fade_out + seg[:ov] * fade_in
                    final_audio = np.concatenate([final_audio[:-ov], blended, seg[ov:]], axis=0)
                else:
                    final_audio = np.concatenate([final_audio, seg], axis=0)

        return final_audio, out_sr

    @staticmethod
    def _encode_wav_b64(audio_np: np.ndarray, sr: int) -> str:
        buf = io.BytesIO()
        sf.write(buf, audio_np.astype(np.float32), sr, format="WAV")
        return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    # ------------------------------------------------------------------
    # Core generation
    # ------------------------------------------------------------------
    def generate(
        self,
        *,
        prompt: str,
        lyrics: Optional[str] = None,
        duration_sec: float = 30.0,
        anchor_key: str = "C Major",
        chord_prog: Optional[list[str]] = None,
        allow_riffs: bool = True,
        bpm: Optional[int] = None,
        variant: str = "full_song",
        quality: str = "balanced",
        reference_audio_b64: Optional[str] = None,
        seed: Optional[int] = None,
        song_structure: Optional[str] = None,
        riff_directions: Optional[str] = None,
        inference_steps: Optional[int] = None,
        shift: Optional[float] = None,
        guidance_scale: Optional[float] = None,
        include_stems: bool = True,
    ) -> dict[str, Any]:
        if _is_mock_mode():
            return self._mock_generate(prompt, max(DURATION_MIN, float(duration_sec)))

        duration_sec = max(DURATION_MIN, float(duration_sec))
        num_steps = int(inference_steps) if inference_steps else _QUALITY_STEPS.get(quality, _QUALITY_STEPS["balanced"])
        used_shift = float(shift) if shift is not None else 3.0
        used_guidance = float(guidance_scale) if guidance_scale is not None else 7.0
        used_seed = int(seed) if seed is not None else random.randint(1, 2**31 - 1)

        chord_fragment = chords_to_prompt_fragment(
            anchor_key, chord_prog or [], allow_riffs, bpm, song_structure=song_structure
        )
        riff_text = f"Riff & motif plan: {riff_directions.strip()}." if riff_directions and riff_directions.strip() else ""
        variant_hint = {
            "full_song": "Full song with expressive vocals, harmonious instruments, and studio production.",
            "instrumental": "Pure instrumental arrangement, zero vocals.",
            "karaoke": "Karaoke backing track: full harmonious instrumental arrangement without lead vocals.",
        }.get(variant, "")
        full_caption = f"{prompt}. {chord_fragment} {riff_text} {variant_hint}".strip()
        formatted_lyrics = self._format_lyrics(lyrics) or ""

        with vram_manager.gpu_lock, self._lock:
            self._ensure_loaded()
            ref_audio_path = None
            try:
                if reference_audio_b64:
                    ref_audio_path = self._save_ref_audio(reference_audio_b64)

                is_inst_main = variant in ("instrumental", "karaoke")
                main_audio, sr = self._run_chunks(
                    caption=full_caption,
                    lyrics=formatted_lyrics,
                    duration_sec=duration_sec,
                    instrumental=is_inst_main,
                    bpm=bpm,
                    keyscale=anchor_key,
                    num_steps=num_steps,
                    shift=used_shift,
                    guidance_scale=used_guidance,
                    ref_audio_path=ref_audio_path if not is_inst_main else None,
                    seed=used_seed,
                )
                audio_b64 = self._encode_wav_b64(main_audio, sr)
                duration_actual = round(main_audio.shape[0] / float(sr), 2)

                instrumental_b64: Optional[str] = None
                karaoke_b64: Optional[str] = None

                if variant == "full_song" and include_stems:
                    inst_caption = f"{prompt}. {chord_fragment} {riff_text} Pure instrumental arrangement, no vocals.".strip()
                    inst_audio, inst_sr = self._run_chunks(
                        caption=inst_caption,
                        lyrics="[Instrumental]",
                        duration_sec=duration_sec,
                        instrumental=True,
                        bpm=bpm,
                        keyscale=anchor_key,
                        num_steps=num_steps,
                        shift=used_shift,
                        guidance_scale=used_guidance,
                        ref_audio_path=None,
                        seed=used_seed,
                    )
                    instrumental_b64 = self._encode_wav_b64(inst_audio, inst_sr)
                    karaoke_b64 = instrumental_b64
                elif variant == "instrumental":
                    instrumental_b64 = audio_b64
                elif variant == "karaoke":
                    karaoke_b64 = audio_b64
                    instrumental_b64 = audio_b64

                return {
                    "audio_b64": audio_b64,
                    "instrumental_b64": instrumental_b64,
                    "karaoke_b64": karaoke_b64,
                    "sample_rate": sr,
                    "duration_actual": duration_actual,
                    "generated_by": "acestep_v1_5_official",
                    "model": getattr(self, "_active_model_name", ACESTEP_MODEL_NAME),
                    "dtype": "bfloat16" if torch.cuda.is_available() else "float32",
                    "chord_fragment": chord_fragment,
                    "lrc_timestamps": None,
                }
            finally:
                if ref_audio_path and Path(ref_audio_path).exists():
                    Path(ref_audio_path).unlink(missing_ok=True)

    def generate_async(self, job_id: str, kwargs: dict, job_store: dict) -> None:
        job_store[job_id] = {"status": "pending", "progress": 0}

        def _run() -> None:
            job_store[job_id]["status"] = "running"
            try:
                result = self.generate(**kwargs)
                job_store[job_id].update({"status": "done", "result": result, "progress": 100})
            except Exception as exc:
                job_store[job_id].update({"status": "error", "error": str(exc)})

        threading.Thread(target=_run, daemon=True).start()

    @staticmethod
    def _format_lyrics(lyrics: Optional[str]) -> Optional[str]:
        if not lyrics:
            return None
        tags = ["[verse]", "[chorus]", "[bridge]", "[outro]", "[intro]", "[pre-chorus]"]
        lower = lyrics.lower()
        if not any(t in lower for t in tags):
            return f"[Verse]\n{lyrics}"
        return lyrics

    @staticmethod
    def _save_ref_audio(audio_b64: str) -> str:
        """Extract the cleanest high-energy 12s vocal window so long/noisy clips don't pollute music diffusion."""
        raw = audio_b64.split(",", 1)[-1]
        data = base64.b64decode(raw)
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        try:
            arr, sr = sf.read(io.BytesIO(data), dtype="float32")
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            max_samples = int(12.0 * sr)
            if len(arr) > max_samples:
                # Pick the 12s window with highest speech/vocal RMS energy
                hop = max(1, int(sr * 2.0))
                best_start = 0
                best_rms = -1.0
                for start in range(0, len(arr) - max_samples + 1, hop):
                    seg = arr[start : start + max_samples]
                    rms = float(np.sqrt(np.mean(seg * seg)))
                    if rms > best_rms:
                        best_rms = rms
                        best_start = start
                arr = arr[best_start : best_start + max_samples]
            peak = float(np.max(np.abs(arr))) if len(arr) > 0 else 0.0
            if peak > 1e-6:
                arr = (arr / peak) * 0.9
            sf.write(tmp.name, arr, sr, format="WAV")
        except Exception:
            tmp.write(data)
        tmp.close()
        return tmp.name

    def _mock_generate(self, prompt: str, duration_sec: float) -> dict:
        import hashlib
        sr = 44100
        samples = int(duration_sec * sr)
        t = np.linspace(0, duration_sec, samples)
        freqs = [261.63, 329.63, 392.00, 440.00]
        h = int(hashlib.md5(prompt.encode()).hexdigest(), 16)
        base_freq = freqs[h % len(freqs)]
        wave = 0.3 * (
            np.sin(2 * np.pi * base_freq * t)
            + 0.5 * np.sin(2 * np.pi * base_freq * 1.5 * t)
            + 0.25 * np.sin(2 * np.pi * base_freq * 2 * t)
        )
        fade = int(sr * 0.1)
        wave[:fade] *= np.linspace(0, 1, fade)
        wave[-fade:] *= np.linspace(1, 0, fade)
        b64 = self._encode_wav_b64(wave[:, None], sr)
        return {
            "audio_b64": b64,
            "instrumental_b64": b64,
            "karaoke_b64": b64,
            "sample_rate": sr,
            "duration_actual": duration_sec,
            "generated_by": "mock_procedural",
            "model": "mock",
            "dtype": "float32",
            "chord_fragment": chords_to_prompt_fragment("C Major", [], True, None),
            "lrc_timestamps": None,
        }


acestep_pipeline = AceStepPipelineManager()
vram_manager.register_manager("acestep_pipeline", acestep_pipeline.unload)
