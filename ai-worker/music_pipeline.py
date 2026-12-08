"""AI Music Generation Pipeline (Milestone M5, F12 & R4).

Uses `transformers.MusicgenForConditionalGeneration` (`facebook/musicgen-small`)
with sequential 6GB VRAM handoff to `voice_pipeline` (XTTS v2 / neural TTS)
plus a genuine polyphonic procedural synth + formant vocal fallback for
`MOCK_INPAINT=1` and offline resilience.
"""

from __future__ import annotations

import base64
import gc
import hashlib
import io
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

from abort_manager import abort_manager
from pipeline_manager import pipeline_manager
from voice_pipeline import VOICE_PROFILES_DIR, voice_pipeline
from vram_manager import vram_manager

MUSIC_SAMPLE_RATE = 32000
MUSICGEN_FRAME_RATE = 50  # 50 codec steps per second
MASTER_PEAK_LINEAR = 0.8912509381337456  # -1.0 dBFS (strictly <= 0 dBFS, clean streaming headroom)

VALID_MODES = {"auto", "manual", "hybrid"}
VALID_VARIANTS = {"karaoke", "full_song", "instrumental"}

_NOTE_SEMITONES = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3,
    "E": 4, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8,
    "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11,
}

_GENRE_DEFAULTS = {
    "pop": (116, "C Major"),
    "ambient pop": (104, "A Minor"),
    "synthwave": (118, "D Minor"),
    "lo-fi chill": (82, "F Major"),
    "acoustic folk": (96, "G Major"),
    "cinematic orchestral": (92, "D Minor"),
    "rock": (126, "E Minor"),
    "jazz": (108, "F Major"),
}


def _parse_key(musical_key: str | None) -> tuple[float, bool]:
    """Return (root_freq_hz in octave 3, is_minor)."""
    raw = (musical_key or "C Major").strip()
    is_minor = "minor" in raw.lower() or (raw.lower().endswith("m") and not raw.lower().endswith("maj"))
    m = re.match(r"^\s*([A-Ga-g][#bB]?)", raw)
    note = m.group(1).upper() if m else "C"
    semi = _NOTE_SEMITONES.get(note, 0)
    midi_root = 48 + semi  # C3 = 48 (130.81 Hz)
    freq = 440.0 * (2.0 ** ((midi_root - 69) / 12.0))
    return float(freq), is_minor


def _butter_highpass(x: np.ndarray, sr: int, cutoff_hz: float = 30.0) -> np.ndarray:
    nyq = 0.5 * sr
    wn = max(1e-4, min(0.95, cutoff_hz / nyq))
    sos = signal.butter(2, wn, btype="highpass", output="sos")
    return signal.sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)


def _butter_lowpass(x: np.ndarray, sr: int, cutoff_hz: float = 9500.0) -> np.ndarray:
    nyq = 0.5 * sr
    wn = max(1e-4, min(0.98, cutoff_hz / nyq))
    sos = signal.butter(3, wn, btype="lowpass", output="sos")
    return signal.sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)


def _peaking_eq(x: np.ndarray, sr: int, center_hz: float, gain_db: float, q: float = 1.4) -> np.ndarray:
    """Biquad peaking EQ filter for vocal presence polish."""
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * min(0.45 * sr, max(20.0, center_hz)) / sr
    alpha = np.sin(w0) / (2.0 * q)
    cos_w0 = np.cos(w0)
    b0 = 1.0 + alpha * a_lin
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_lin
    a0 = 1.0 + alpha / a_lin
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_lin
    b = np.array([b0, b1, b2], dtype=np.float64) / a0
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return signal.lfilter(b, a, x.astype(np.float64)).astype(np.float32)


def _soft_limit_and_master(
    x: np.ndarray,
    sr: int,
    target_peak: float = MASTER_PEAK_LINEAR,
    target_rms: float | None = None,
) -> np.ndarray:
    arr = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.size == 0:
        return arr
    arr = arr - float(np.mean(arr))
    if arr.size > 64:
        arr = _butter_highpass(arr, sr, cutoff_hz=30.0)

    if target_rms is not None:
        rms = float(np.sqrt(np.mean(arr * arr)))
        if rms > 1e-7:
            arr = arr * (target_rms / rms)

    peak = float(np.max(np.abs(arr)))
    if peak > target_peak:
        # Soft-knee limiter above 0.85 * target_peak to protect dynamics while preventing clipping
        drive = max(1.0, peak / (target_peak * 1.12))
        if drive > 1.15:
            arr = (np.tanh(arr / (target_peak * 1.15)) * target_peak).astype(np.float32)
        new_peak = float(np.max(np.abs(arr)))
        if new_peak > 1e-7:
            arr = arr * (target_peak / new_peak)

    # Gentle edge fade (15 ms) to avoid click boundaries
    n_fade = min(int(sr * 0.015), arr.size // 10)
    if n_fade >= 8:
        ramp = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
        arr[:n_fade] *= ramp
        arr[-n_fade:] *= ramp[::-1]

    arr = arr - float(np.mean(arr))
    final_peak = float(np.max(np.abs(arr)))
    if final_peak > target_peak:
        arr = arr * (target_peak / final_peak)
    return arr.astype(np.float32)


def _encode_wav_b64(audio: np.ndarray, sr: int = MUSIC_SAMPLE_RATE) -> str:
    clean = np.clip(np.nan_to_num(audio.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, clean, sr, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _fit_to_duration(audio: np.ndarray, sr: int, target_sec: float) -> np.ndarray:
    target_samples = int(round(target_sec * sr))
    if audio.size == target_samples:
        return audio.astype(np.float32)
    if audio.size > target_samples:
        out = audio[:target_samples].copy()
        n_fade = min(int(sr * 0.08), out.size // 8)
        if n_fade > 8:
            out[-n_fade:] *= np.linspace(1.0, 0.0, n_fade, dtype=np.float32)
        return out.astype(np.float32)
    # Pad/crossfade extend smoothly if slightly shorter than target
    ov = min(int(sr * 0.2), max(16, audio.size // 6))
    chunks = [audio.astype(np.float32)]
    total = audio.size
    while total < target_samples:
        nxt = audio.astype(np.float32).copy()
        if ov >= 16 and chunks[-1].size > ov and nxt.size > ov:
            fade = np.linspace(0.0, 1.0, ov, dtype=np.float32)
            chunks[-1][-ov:] = chunks[-1][-ov:] * (1.0 - fade) + nxt[:ov] * fade
            chunks.append(nxt[ov:])
            total += nxt.size - ov
        else:
            chunks.append(nxt)
            total += nxt.size
    return np.concatenate(chunks)[:target_samples].astype(np.float32)


def plan_song(
    prompt: str,
    mode: str = "auto",
    lyrics: str | None = None,
    bpm: int | None = None,
    musical_key: str | None = None,
    genre: str | None = None,
    duration_sec: float | None = None,
) -> dict[str, Any]:
    """Deterministic song planner for standalone worker `/music-plan`."""
    clean_prompt = (prompt or "").strip() or "Dreamy twilight synth melody"
    norm_mode = mode if mode in VALID_MODES else "auto"
    lower = clean_prompt.lower()

    inferred_genre = "Ambient Pop"
    for g_key in _GENRE_DEFAULTS:
        if g_key in lower or g_key.split()[0] in lower:
            inferred_genre = g_key.title()
            break
    if "cinematic" in lower or "orchestra" in lower:
        inferred_genre = "Cinematic Orchestral"
    elif "lo-fi" in lower or "lofi" in lower or "chill" in lower:
        inferred_genre = "Lo-Fi Chill"
    elif "synth" in lower or "retro" in lower or "neon" in lower:
        inferred_genre = "Synthwave"
    elif "acoustic" in lower or "folk" in lower or "guitar" in lower:
        inferred_genre = "Acoustic Folk"
    elif "rock" in lower or "electric" in lower:
        inferred_genre = "Rock"
    elif "jazz" in lower:
        inferred_genre = "Jazz"

    final_genre = (genre or "").strip() or inferred_genre
    default_bpm, default_key = _GENRE_DEFAULTS.get(final_genre.lower(), (112, "C Major"))
    final_bpm = int(max(50, min(200, bpm if bpm is not None else default_bpm)))
    final_key = (musical_key or "").strip() or default_key

    words = [w.strip(".,!?") for w in clean_prompt.split() if len(w.strip(".,!?")) > 2]
    theme_phrase = " ".join(words[:5]) if words else "velvet purple sky"
    default_lyrics = (
        f"[Verse 1]\nDrifting through the {theme_phrase},\n"
        f"Soft echoes shimmer as the night rolls by.\n"
        f"[Chorus]\nHold the rhythm steady in the glow,\n"
        f"Every heartbeat guides the melody below."
    )
    if norm_mode == "manual":
        final_lyrics = (lyrics or "").strip() or default_lyrics
    elif norm_mode == "hybrid":
        user_lyr = (lyrics or "").strip()
        final_lyrics = user_lyr if user_lyr else default_lyrics
    else:
        final_lyrics = default_lyrics

    title = " ".join(w.capitalize() for w in words[:4]) or "Midnight Studio Reverie"
    inst_prompt = (
        f"{final_genre}, {final_bpm} BPM, {final_key}, {clean_prompt}, "
        "warm layered harmonies, crisp percussion, lush studio mix, clean mastering"
    )
    vocal_style = (
        "intimate, melodic, warm breathy studio vocal"
        if "chill" in final_genre.lower() or "folk" in final_genre.lower()
        else "expressive, clear, modern studio lead vocal"
    )

    return {
        "title": title[:60],
        "lyrics": final_lyrics,
        "bpm": final_bpm,
        "musicalKey": final_key,
        "genre": final_genre,
        "instrumentPrompt": inst_prompt,
        "vocalStyle": vocal_style,
        "enhancedBy": "fallback",
        "model": "music-planner-local",
    }


def _synthesize_procedural_instrumental(
    prompt: str,
    bpm: int,
    musical_key: str,
    genre: str,
    variant: str,
    duration_sec: float,
    sr: int = MUSIC_SAMPLE_RATE,
) -> np.ndarray:
    """
    Synthesize a rich, musical polyphonic backing track (chords, bass, arpeggio,
    and drum groove) tuned to the requested BPM, key, genre, and variant.
    """
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / sr
    seed_bytes = hashlib.sha256(f"{prompt}|{bpm}|{musical_key}|{genre}|{variant}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "little"))

    root_hz, is_minor = _parse_key(musical_key)
    beat_sec = 60.0 / float(max(50, min(200, bpm)))
    bar_sec = beat_sec * 4.0

    # 4-bar harmonic progression in semitones relative to root
    if is_minor:
        chord_roots = [0, 8, 3, 10]  # i - VI - III - VII
        chord_qualities = [(0, 3, 7, 10), (0, 4, 7, 11), (0, 4, 7, 10), (0, 4, 7, 10)]
        scale_intervals = [0, 2, 3, 5, 7, 8, 10, 12]
    else:
        chord_roots = [0, 7, 9, 5]  # I - V - vi - IV
        chord_qualities = [(0, 4, 7, 11), (0, 4, 7, 10), (0, 3, 7, 10), (0, 4, 7, 11)]
        scale_intervals = [0, 2, 4, 5, 7, 9, 11, 12]

    pad = np.zeros(n, dtype=np.float32)
    bass = np.zeros(n, dtype=np.float32)
    arp = np.zeros(n, dtype=np.float32)
    drums = np.zeros(n, dtype=np.float32)

    # 1. Warm polyphonic pad chords & sub/mid bassline per bar
    num_bars = max(1, int(np.ceil(duration_sec / bar_sec)))
    for b_idx in range(num_bars):
        b_start = int(b_idx * bar_sec * sr)
        b_end = min(n, int((b_idx + 1) * bar_sec * sr))
        if b_start >= n:
            break
        m = b_end - b_start
        bt = np.arange(m, dtype=np.float32) / sr
        c_idx = b_idx % len(chord_roots)
        r_semi = chord_roots[c_idx]
        intervals = chord_qualities[c_idx]

        # Smooth pad swell envelope
        fade_len = min(m // 5, int(0.06 * sr))
        env = np.ones(m, dtype=np.float32)
        if fade_len > 4:
            env[:fade_len] = np.linspace(0.0, 1.0, fade_len)
            env[-fade_len:] = np.linspace(1.0, 0.0, fade_len)

        chord_wave = np.zeros(m, dtype=np.float32)
        for iv in intervals:
            f = root_hz * (2.0 ** ((r_semi + iv + 12) / 12.0))
            # Rich harmonic voice (fundamental + gentle 2nd/3rd + subtle detuned shimmer)
            chord_wave += (
                0.55 * np.sin(2.0 * np.pi * f * bt)
                + 0.22 * np.sin(2.0 * np.pi * (f * 1.003) * bt)
                + 0.16 * np.sin(4.0 * np.pi * f * bt)
                + 0.07 * np.sin(6.0 * np.pi * f * bt)
            )
        pad[b_start:b_end] += (chord_wave * env * 0.16).astype(np.float32)

    # 2. Rhythmic bass notes & arpeggio/melody plucks synced to eighth-notes
    eighth_sec = beat_sec * 0.5
    num_eighths = int(np.ceil(duration_sec / eighth_sec))
    for e_idx in range(num_eighths):
        pos = int(e_idx * eighth_sec * sr)
        if pos >= n:
            break
        bar_idx = int((e_idx * eighth_sec) // bar_sec)
        c_idx = bar_idx % len(chord_roots)
        r_semi = chord_roots[c_idx]

        # Bass plays on beats 1, 2.5, 3 (eighth steps 0, 3, 4, 6)
        step_in_bar = e_idx % 8
        if step_in_bar in (0, 3, 4, 6):
            note_dur = min(eighth_sec * 1.4, (n - pos) / float(sr))
            m = int(note_dur * sr)
            if m > 16:
                nt = np.arange(m, dtype=np.float32) / sr
                oct_shift = 0 if step_in_bar != 6 else 7
                f_bass = (root_hz * 0.5) * (2.0 ** ((r_semi + oct_shift) / 12.0))
                b_wave = (
                    0.75 * np.sin(2.0 * np.pi * f_bass * nt)
                    + 0.25 * np.sin(4.0 * np.pi * f_bass * nt)
                    + 0.08 * np.sin(6.0 * np.pi * f_bass * nt)
                )
                b_env = np.minimum(1.0, nt / 0.012) * np.exp(-4.5 * nt)
                bass[pos : pos + m] += (b_wave * b_env * 0.34).astype(np.float32)

        # Arpeggio / melody pluck
        play_arp = (variant != "full_song") or (step_in_bar % 2 == 0)
        if play_arp:
            note_dur = min(eighth_sec * 1.6, (n - pos) / float(sr))
            m = int(note_dur * sr)
            if m > 16:
                nt = np.arange(m, dtype=np.float32) / sr
                mel_deg = scale_intervals[(e_idx * 3 + bar_idx) % len(scale_intervals)]
                # Karaoke gets slightly brighter lead guide voice
                octave_up = 24 if variant == "karaoke" and step_in_bar in (0, 2, 5) else 12
                f_arp = root_hz * (2.0 ** ((r_semi + mel_deg + octave_up) / 12.0))
                a_wave = (
                    0.70 * np.sin(2.0 * np.pi * f_arp * nt)
                    + 0.24 * np.sin(4.0 * np.pi * f_arp * nt)
                    + 0.08 * np.sin(6.0 * np.pi * f_arp * nt)
                )
                a_env = np.minimum(1.0, nt / 0.008) * np.exp(-6.2 * nt)
                gain = 0.22 if variant == "karaoke" else (0.11 if variant == "full_song" else 0.19)
                arp[pos : pos + m] += (a_wave * a_env * gain).astype(np.float32)

        # 3. Clean synthesized kick / snare / hi-hat groove
        if step_in_bar in (0, 4):  # Kick
            k_len = min(int(0.18 * sr), n - pos)
            if k_len > 16:
                kt = np.arange(k_len, dtype=np.float32) / sr
                k_freq = 52.0 + 95.0 * np.exp(-38.0 * kt)
                k_ph = 2.0 * np.pi * np.cumsum(k_freq) / sr
                k_env = np.minimum(1.0, kt / 0.004) * np.exp(-13.0 * kt)
                drums[pos : pos + k_len] += (np.sin(k_ph) * k_env * 0.42).astype(np.float32)
        if step_in_bar in (2, 6):  # Snare
            s_len = min(int(0.14 * sr), n - pos)
            if s_len > 16:
                st = np.arange(s_len, dtype=np.float32) / sr
                s_body = np.sin(2.0 * np.pi * 185.0 * st) * np.exp(-20.0 * st)
                s_noise = rng.standard_normal(s_len).astype(np.float32) * np.exp(-24.0 * st)
                drums[pos : pos + s_len] += ((0.45 * s_body + 0.35 * s_noise) * 0.26).astype(np.float32)
        # Soft closed hi-hat on every eighth
        h_len = min(int(0.045 * sr), n - pos)
        if h_len > 16:
            ht = np.arange(h_len, dtype=np.float32) / sr
            h_noise = rng.standard_normal(h_len).astype(np.float32)
            # Differentiate to emphasize crisp highs without harsh aliasing
            h_hi = np.diff(h_noise, prepend=0.0) * 0.5
            h_env = np.exp(-75.0 * ht)
            drums[pos : pos + h_len] += (h_hi * h_env * 0.09).astype(np.float32)

    pad = _butter_lowpass(pad, sr, cutoff_hz=3600.0)
    arp = _butter_lowpass(arp, sr, cutoff_hz=5800.0)

    # Gentle warm reverb tail on pad + arp
    rev_len = int(0.18 * sr)
    rev_ir = np.exp(-np.linspace(0.0, 5.5, rev_len)).astype(np.float32)
    rev_ir[0] = 1.0
    rev_ir /= float(np.sum(rev_ir))
    wet = signal.fftconvolve(pad + arp * 0.5, rev_ir, mode="full")[:n].astype(np.float32)

    mix = 0.65 * pad + 0.35 * wet + bass + arp * 0.75 + drums
    return _soft_limit_and_master(mix, sr, target_peak=MASTER_PEAK_LINEAR, target_rms=0.16)


def _synthesize_procedural_vocals(
    lyrics: str,
    bpm: int,
    musical_key: str,
    duration_sec: float,
    voice_profile_id: str | None = None,
    sr: int = MUSIC_SAMPLE_RATE,
) -> np.ndarray:
    """
    Synthesize a melodic formant-filtered vocal stem aligned to the song's key,
    BPM, and lyric syllables (used in MOCK_INPAINT=1 or offline TTS fallback).
    """
    n = int(round(duration_sec * sr))
    out = np.zeros(n, dtype=np.float32)
    root_hz, is_minor = _parse_key(musical_key)
    # Shift vocal register into natural singing range (octave 4: ~220–440 Hz)
    pitch_seed = int.from_bytes(hashlib.sha256((voice_profile_id or "default").encode("utf-8")).digest()[:4], "little")
    voice_oct = 2.0 if (pitch_seed % 2 == 0) else 1.5
    base_f0 = root_hz * voice_oct
    scale = [0, 2, 3, 5, 7, 8, 10, 12] if is_minor else [0, 2, 4, 5, 7, 9, 11, 12]

    clean_words = [
        w for w in re.sub(r"\[[^\]]+\]", " ", lyrics or "la la melody").split()
        if w.strip()
    ]
    if not clean_words:
        clean_words = ["singing", "through", "the", "purple", "night"]

    beat_sec = 60.0 / float(max(50, min(200, bpm)))
    phrase_start = 0.45
    usable_end = max(phrase_start + 1.0, duration_sec - 0.35)
    step_sec = min(beat_sec * 0.75, max(0.24, (usable_end - phrase_start) / max(4, min(14, len(clean_words)))))

    # Vowel formant pairs (F1, F2 Hz) cycled naturally per syllable
    vowel_formants = [(700.0, 1220.0), (480.0, 1950.0), (350.0, 2200.0), (500.0, 950.0), (620.0, 1550.0)]

    t_cur = phrase_start
    idx = 0
    while t_cur < usable_end - 0.18:
        word = clean_words[idx % len(clean_words)]
        syl_dur = min(step_sec * 0.88, usable_end - t_cur)
        m = int(syl_dur * sr)
        pos = int(t_cur * sr)
        if m > 64 and pos + m < n:
            st = np.arange(m, dtype=np.float32) / sr
            deg = scale[(idx * 2 + len(word)) % len(scale)]
            f0 = base_f0 * (2.0 ** (deg / 12.0))
            vibrato = 1.0 + 0.012 * np.sin(2.0 * np.pi * 5.6 * st) * np.minimum(1.0, st / 0.15)
            phase = 2.0 * np.pi * np.cumsum(f0 * vibrato) / sr
            glottal = np.zeros(m, dtype=np.float32)
            for k in range(1, 10):
                glottal += (1.0 / (k ** 0.9)) * np.sin(k * phase)
            f1_hz, f2_hz = vowel_formants[idx % len(vowel_formants)]
            # Two resonant bandpass formants
            b1, a1 = signal.iirpeak(min(0.45, f1_hz / (0.5 * sr)), Q=5.0)
            b2, a2 = signal.iirpeak(min(0.45, f2_hz / (0.5 * sr)), Q=6.0)
            v1 = signal.lfilter(b1, a1, glottal.astype(np.float64)).astype(np.float32)
            v2 = signal.lfilter(b2, a2, glottal.astype(np.float64)).astype(np.float32) * 0.65
            voiced = _butter_lowpass(v1 + v2, sr, cutoff_hz=4500.0)
            env = np.minimum(1.0, st / 0.03) * np.minimum(1.0, (syl_dur - st) / 0.04)
            out[pos : pos + m] += (voiced * env * 0.45).astype(np.float32)
        t_cur += step_sec
        idx += 1
        if idx % 4 == 0:
            t_cur += step_sec * 0.35

    return _soft_limit_and_master(out, sr, target_peak=0.82, target_rms=0.14)


def _polish_and_place_vocals(
    vocal_wav_bytes: bytes,
    duration_sec: float,
    sr: int = MUSIC_SAMPLE_RATE,
) -> np.ndarray:
    """Resample, time-align, EQ-polish, and reverberate synthesized TTS vocals."""
    audio, orig_sr = sf.read(io.BytesIO(vocal_wav_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = np.nan_to_num(audio.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if audio.size < 64:
        return np.zeros(int(round(duration_sec * sr)), dtype=np.float32)

    if int(orig_sr) != sr:
        audio = librosa.resample(audio, orig_sr=int(orig_sr), target_sr=sr, res_type="soxr_hq").astype(np.float32)

    trimmed, _ = librosa.effects.trim(audio, top_db=28)
    if trimmed.size >= int(sr * 0.2):
        audio = trimmed

    # Fit cleanly inside [0.45s, duration_sec - 0.35s]
    lead_in = int(0.45 * sr)
    tail_pad = int(0.35 * sr)
    total_samples = int(round(duration_sec * sr))
    avail_samples = max(int(sr * 1.0), total_samples - lead_in - tail_pad)

    if audio.size > avail_samples:
        rate = min(1.30, max(0.82, audio.size / float(avail_samples)))
        if rate > 1.02:
            audio = librosa.effects.time_stretch(audio, rate=rate).astype(np.float32)
        if audio.size > avail_samples:
            audio = audio[:avail_samples].copy()
            fade = min(int(0.08 * sr), audio.size // 8)
            if fade > 4:
                audio[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    # Musical vocal polish: 90 Hz HPF + +2.2 dB @ 3 kHz presence + studio reverb
    audio = _butter_highpass(audio, sr, cutoff_hz=90.0)
    audio = _peaking_eq(audio, sr, center_hz=3000.0, gain_db=2.2, q=1.3)

    rev_len = int(0.16 * sr)
    rev_ir = np.exp(-np.linspace(0.0, 6.0, rev_len)).astype(np.float32)
    rev_ir[0] = 1.0
    rev_ir /= float(np.sum(rev_ir))
    wet = signal.fftconvolve(audio, rev_ir, mode="full")[: audio.size].astype(np.float32)
    polished = 0.84 * audio + 0.16 * wet

    # Subtle chorus shimmer (8 ms delay)
    d = int(0.008 * sr)
    if polished.size > d + 16:
        shimmer = np.zeros_like(polished)
        shimmer[d:] = polished[:-d]
        polished = 0.90 * polished + 0.10 * shimmer

    placed = np.zeros(total_samples, dtype=np.float32)
    end_idx = min(total_samples, lead_in + polished.size)
    placed[lead_in:end_idx] = polished[: end_idx - lead_in]
    return _soft_limit_and_master(placed, sr, target_peak=0.84, target_rms=0.14)


def _sidechain_mix(
    instrumental: np.ndarray,
    vocals: np.ndarray,
    sr: int = MUSIC_SAMPLE_RATE,
) -> np.ndarray:
    """Sidechain-duck instrumental around active vocal phrases and master cleanly."""
    n = min(instrumental.size, vocals.size)
    inst = instrumental[:n].astype(np.float32)
    voc = vocals[:n].astype(np.float32)

    # 50 ms RMS envelope of vocals
    win = max(16, int(0.050 * sr))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    rms_env = np.sqrt(np.maximum(0.0, np.convolve(voc * voc, kernel, mode="same")))
    max_env = float(np.max(rms_env))
    if max_env > 1e-6:
        norm_env = np.clip(rms_env / max_env, 0.0, 1.0)
        # Duck instrumental up to -3.5 dB (~0.67 linear) when vocals are active
        duck_gain = 1.0 - 0.33 * norm_env
    else:
        duck_gain = np.ones(n, dtype=np.float32)

    mix = inst * duck_gain * 0.88 + voc * 0.92
    return _soft_limit_and_master(mix, sr, target_peak=MASTER_PEAK_LINEAR, target_rms=0.17)


class MusicPipelineManager:
    """Manages MusicGen-Small generation + sequential XTTS v2 vocal mixing on 6GB VRAM."""

    def __init__(self) -> None:
        self.model_id = os.getenv("MUSICGEN_MODEL_ID", "facebook/musicgen-small")
        self._model: Any = None
        self._processor: Any = None
        self._loaded: bool = False
        self._loading: bool = False
        self._engine: str = "unloaded"
        self._lock = threading.Lock()
        self._jobs_lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def get_status(self) -> dict[str, Any]:
        return {
            "loaded": self._loaded,
            "loading": self._loading,
            "model_id": self.model_id,
            "engine": self._engine,
            "sample_rate": MUSIC_SAMPLE_RATE,
            "mock_mode": pipeline_manager.mock_mode,
        }

    def unload(self) -> None:
        """Release MusicGen-Small weights from VRAM."""
        with self._lock:
            if self._model is not None:
                del self._model
                self._model = None
            if self._processor is not None:
                del self._processor
                self._processor = None
            self._loaded = False
            self._loading = False
            self._engine = "unloaded"
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def _load_musicgen_locked(self) -> tuple[Any, Any]:
        """Load MusicGen-Small while holding `vram_manager.gpu_lock` and `self._lock`."""
        if self._model is not None and self._processor is not None:
            return self._model, self._processor

        self._loading = True
        try:
            vram_manager.free_other_pipelines(keep="music_pipeline")
            import torch
            from transformers import AutoProcessor, MusicgenForConditionalGeneration

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32

            processor = AutoProcessor.from_pretrained(self.model_id)
            model = MusicgenForConditionalGeneration.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
            )
            model = model.to(device)
            # Keep EnCodec audio_encoder in float32 on CUDA to avoid fp16 NaN decode artifacts
            if device == "cuda" and hasattr(model, "audio_encoder") and model.audio_encoder is not None:
                model.audio_encoder.to(torch.float32)
            model.eval()

            self._processor = processor
            self._model = model
            self._loaded = True
            self._engine = "musicgen-small"
            return self._model, self._processor
        finally:
            self._loading = False

    def _validate_voice_profile(self, voice_profile_id: str | None) -> str | None:
        """Validate explicit `voice_profile_id` up-front before touching GPU."""
        if not voice_profile_id or not voice_profile_id.strip():
            return None
        pid = voice_profile_id.strip()
        if pid.startswith("neural:"):
            return None
        wav_path = VOICE_PROFILES_DIR / f"{pid}.wav"
        if not wav_path.exists():
            raise FileNotFoundError(f"Voice profile '{pid}' not found.")
        if wav_path.stat().st_size < 44:
            raise ValueError(f"Voice profile '{pid}' audio file is invalid or too short (< 44 bytes).")
        try:
            data, sr = sf.read(str(wav_path), dtype="float32")
            if data.size == 0 or sr <= 0:
                raise ValueError(f"Voice profile '{pid}' contains empty audio.")
        except Exception as exc:
            raise ValueError(f"Voice profile '{pid}' WAV could not be decoded: {exc}") from exc
        return str(wav_path)

    def _set_job(self, job_id: str, **fields: Any) -> dict[str, Any]:
        with self._jobs_lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                entry = {"job_id": job_id, "created_at": time.time()}
                self._jobs[job_id] = entry
                if len(self._jobs) > 100:
                    oldest_key = min(self._jobs, key=lambda k: self._jobs[k].get("created_at", 0.0))
                    if oldest_key != job_id:
                        self._jobs.pop(oldest_key, None)
            entry.update(fields)
            return dict(entry)

    def get_job_status(self, job_id: str) -> dict[str, Any] | None:
        with self._jobs_lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                return None
            return {
                "job_id": entry["job_id"],
                "status": entry["status"],
                "progress": float(entry.get("progress", 0.0)),
                "stage": entry.get("stage"),
                "variant": entry.get("variant"),
                "audio_b64": entry.get("audio_b64"),
                "error": entry.get("error"),
            }

    def _build_musicgen_prompt(
        self,
        prompt: str,
        variant: str,
        bpm: int,
        musical_key: str,
        genre: str,
    ) -> str:
        if variant == "karaoke":
            prefix = "instrumental backing track, no vocals, karaoke arrangement, clear lead chord guide"
        elif variant == "instrumental":
            prefix = "pure instrumental music composition, no vocals, no singing"
        else:
            prefix = "rich instrumental song backing track, clear verse and chorus groove, space for lead vocal"
        return f"{prefix}, {genre}, {bpm} BPM, {musical_key}, {prompt}, high quality studio production"

    def _run_musicgen_instrumental(
        self,
        musicgen_prompt: str,
        duration_sec: float,
        request_id: str,
    ) -> np.ndarray:
        """Execute MusicGen-Small under `self._lock` (with `gpu_lock` already held)."""
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        class _AbortCriteria(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs) -> bool:
                return abort_manager.is_aborted(request_id)

        model, processor = self._load_musicgen_locked()
        device = next(model.parameters()).device
        inputs = processor(text=[musicgen_prompt], padding=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        max_new_tokens = max(50, min(1500, int(round(duration_sec * MUSICGEN_FRAME_RATE))))
        with torch.inference_mode():
            audio_values = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                guidance_scale=3.0,
                stopping_criteria=StoppingCriteriaList([_AbortCriteria()]),
            )

        if abort_manager.is_aborted(request_id):
            raise RuntimeError(f"Music generation aborted (request {request_id})")

        if not torch.isfinite(audio_values).all():
            raise RuntimeError("MusicGen output contained non-finite samples.")

        # [batch, channels, samples] -> mono float32 numpy
        arr = audio_values[0].detach().float().cpu().numpy()
        if arr.ndim > 1:
            arr = arr.mean(axis=0)
        return arr.astype(np.float32)

    def generate_music(
        self,
        *,
        mode: str = "auto",
        variant: str = "instrumental",
        prompt: str,
        lyrics: str | None = None,
        bpm: int | None = None,
        musical_key: str | None = None,
        genre: str | None = None,
        voice_profile_id: str | None = None,
        duration_sec: float = 12.0,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Generate music across `karaoke`, `full_song`, and `instrumental` variants.
        Enforces strict 6GB VRAM handoff (`gpu_lock` -> `self._lock` -> `self.unload()` -> `voice_pipeline`).
        """
        norm_mode = (mode or "auto").strip().lower()
        if norm_mode not in VALID_MODES:
            raise ValueError(f"Unsupported music mode '{mode}'. Expected one of {sorted(VALID_MODES)}.")

        norm_variant = (variant or "instrumental").strip().lower()
        if norm_variant not in VALID_VARIANTS:
            raise ValueError(f"Unsupported music variant '{variant}'. Expected one of {sorted(VALID_VARIANTS)}.")

        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise ValueError("Prompt must be a non-empty string.")

        dur = float(max(4.0, min(30.0, duration_sec or 12.0)))
        plan = plan_song(
            prompt=clean_prompt,
            mode=norm_mode,
            lyrics=lyrics,
            bpm=bpm,
            musical_key=musical_key,
            genre=genre,
            duration_sec=dur,
        )
        eff_bpm = int(plan["bpm"])
        eff_key = str(plan["musicalKey"])
        eff_genre = str(plan["genre"])
        eff_lyrics = (lyrics or "").strip() or str(plan["lyrics"])

        speaker_wav_path: str | None = None
        if norm_variant == "full_song" and voice_profile_id:
            speaker_wav_path = self._validate_voice_profile(voice_profile_id)

        jid = job_id or f"music_{uuid.uuid4().hex[:10]}"
        abort_manager.create_token(jid)
        self._set_job(jid, status="generating", progress=0.10, stage="preparing", variant=norm_variant)

        engine_used = "procedural-synth"
        inst_raw: np.ndarray | None = None
        vocal_arr: np.ndarray | None = None

        try:
            mg_prompt = self._build_musicgen_prompt(
                prompt=str(plan["instrumentPrompt"]),
                variant=norm_variant,
                bpm=eff_bpm,
                musical_key=eff_key,
                genre=eff_genre,
            )

            with vram_manager.gpu_lock:
                # Stage 1: Instrumental stem under self._lock (released BEFORE voice_pipeline)
                self._set_job(jid, status="generating", progress=0.25, stage="generating_instrumental")
                with self._lock:
                    if not pipeline_manager.mock_mode:
                        try:
                            inst_raw = self._run_musicgen_instrumental(mg_prompt, dur, jid)
                            engine_used = "musicgen-small"
                        except Exception:
                            inst_raw = None
                    if inst_raw is None:
                        inst_raw = _synthesize_procedural_instrumental(
                            prompt=clean_prompt,
                            bpm=eff_bpm,
                            musical_key=eff_key,
                            genre=eff_genre,
                            variant=norm_variant,
                            duration_sec=dur,
                            sr=MUSIC_SAMPLE_RATE,
                        )
                        engine_used = "procedural-synth"

                # Release self._lock BEFORE calling unload() or voice_pipeline (no ABBA deadlock)
                if engine_used != "musicgen-small":
                    self.unload()
                elif norm_variant == "full_song":
                    # Free ~1.1 GB MusicGen VRAM explicitly before loading XTTS v2
                    self.unload()

                # Stage 2: Vocal stem (ONLY for full_song)
                if norm_variant == "full_song":
                    self._set_job(jid, status="generating", progress=0.62, stage="synthesizing_vocals")
                    clean_sung_text = re.sub(r"\[[^\]]+\]", " ", eff_lyrics)
                    clean_sung_text = re.sub(r"\s+", " ", clean_sung_text).strip() or clean_prompt

                    if not pipeline_manager.mock_mode:
                        try:
                            if speaker_wav_path:
                                wav_bytes, _ = voice_pipeline.generate_speech(
                                    text=clean_sung_text,
                                    speaker_wav_path=speaker_wav_path,
                                    language="en",
                                    speed=1.0,
                                    profile_id=voice_profile_id,
                                )
                            else:
                                neural_id = (
                                    voice_profile_id.split("neural:", 1)[1]
                                    if voice_profile_id and voice_profile_id.startswith("neural:")
                                    else "en-US-AriaNeural"
                                )
                                wav_bytes, _ = voice_pipeline.generate_neural_speech(
                                    text=clean_sung_text,
                                    voice_id=neural_id,
                                )
                            vocal_arr = _polish_and_place_vocals(wav_bytes, dur, sr=MUSIC_SAMPLE_RATE)
                        except Exception:
                            vocal_arr = None

                    if vocal_arr is None or float(np.sqrt(np.mean(vocal_arr * vocal_arr))) < 1e-5:
                        vocal_arr = _synthesize_procedural_vocals(
                            lyrics=eff_lyrics,
                            bpm=eff_bpm,
                            musical_key=eff_key,
                            duration_sec=dur,
                            voice_profile_id=voice_profile_id,
                            sr=MUSIC_SAMPLE_RATE,
                        )

            # Stage 3: CPU Mixing & Mastering (outside gpu_lock)
            self._set_job(jid, status="generating", progress=0.88, stage="mixing")
            inst_fitted = _fit_to_duration(inst_raw, MUSIC_SAMPLE_RATE, dur)
            inst_master = _soft_limit_and_master(inst_fitted, MUSIC_SAMPLE_RATE, target_peak=MASTER_PEAK_LINEAR)

            if norm_variant == "full_song":
                assert vocal_arr is not None
                voc_fitted = _fit_to_duration(vocal_arr, MUSIC_SAMPLE_RATE, dur)
                master = _sidechain_mix(inst_master, voc_fitted, sr=MUSIC_SAMPLE_RATE)
                audio_b64 = _encode_wav_b64(master, MUSIC_SAMPLE_RATE)
                instrumental_b64 = _encode_wav_b64(inst_master, MUSIC_SAMPLE_RATE)
                vocal_b64: str | None = _encode_wav_b64(voc_fitted, MUSIC_SAMPLE_RATE)
            else:
                # Karaoke & Instrumental strictly have ZERO vocal stem
                audio_b64 = _encode_wav_b64(inst_master, MUSIC_SAMPLE_RATE)
                instrumental_b64 = audio_b64
                vocal_b64 = None

            result = {
                "job_id": jid,
                "status": "done",
                "variant": norm_variant,
                "mode": norm_mode,
                "audio_b64": audio_b64,
                "instrumental_b64": instrumental_b64,
                "vocal_b64": vocal_b64,
                "duration_sec": round(dur, 2),
                "sample_rate": MUSIC_SAMPLE_RATE,
                "engine": engine_used,
            }
            self._set_job(
                jid,
                status="done",
                progress=1.0,
                stage="done",
                variant=norm_variant,
                audio_b64=audio_b64,
                error=None,
            )
            return result
        except Exception as exc:
            self._set_job(
                jid,
                status="error",
                progress=0.0,
                stage="error",
                variant=norm_variant,
                error=str(exc),
            )
            raise
        finally:
            abort_manager.remove_token(jid)

    def start_music_job(self, **kwargs: Any) -> dict[str, Any]:
        """Start music generation asynchronously in a background thread and return initial job status."""
        variant = (kwargs.get("variant") or "instrumental").strip().lower()
        mode = (kwargs.get("mode") or "auto").strip().lower()
        dur = float(max(4.0, min(30.0, kwargs.get("duration_sec") or 12.0)))
        if variant == "full_song" and kwargs.get("voice_profile_id"):
            self._validate_voice_profile(kwargs.get("voice_profile_id"))

        jid = f"music_{uuid.uuid4().hex[:10]}"
        self._set_job(jid, status="queued", progress=0.02, stage="queued", variant=variant, error=None)

        def _worker() -> None:
            try:
                self.generate_music(job_id=jid, **kwargs)
            except Exception as exc:
                self._set_job(jid, status="error", progress=0.0, stage="error", error=str(exc))

        threading.Thread(target=_worker, daemon=True).start()
        return {
            "job_id": jid,
            "status": "queued",
            "variant": variant,
            "mode": mode,
            "audio_b64": None,
            "instrumental_b64": None,
            "vocal_b64": None,
            "duration_sec": round(dur, 2),
            "sample_rate": MUSIC_SAMPLE_RATE,
            "engine": "pending",
        }


music_pipeline = MusicPipelineManager()
vram_manager.register_manager("music_pipeline", music_pipeline.unload)
