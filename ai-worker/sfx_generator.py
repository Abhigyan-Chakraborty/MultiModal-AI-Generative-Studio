"""Procedural ambient background SFX synthesizer and WAV cache (Milestone M5, F11)."""

from __future__ import annotations

import base64
import io
import os
import threading
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

SFX_CACHE_DIR = Path(__file__).resolve().parent / "sfx_cache"
SFX_SAMPLE_RATE = 24000
TARGET_PEAK_LINEAR = 0.8912509381337456  # -1.0 dBFS

SFX_CATALOG: list[dict[str, Any]] = [
    {"id": "rain", "label": "Rain", "duration_sec": 5.0, "loopable": True},
    {"id": "birds", "label": "Birds", "duration_sec": 5.0, "loopable": True},
    {"id": "dog_barking", "label": "Dog Barking", "duration_sec": 4.5, "loopable": False},
    {"id": "cat_meowing", "label": "Cat Meowing", "duration_sec": 4.5, "loopable": False},
    {"id": "ocean_waves", "label": "Ocean Waves", "duration_sec": 6.0, "loopable": True},
    {"id": "city_traffic", "label": "City Traffic", "duration_sec": 5.0, "loopable": True},
    {"id": "forest_ambience", "label": "Forest Ambience", "duration_sec": 5.0, "loopable": True},
    {"id": "wind", "label": "Wind", "duration_sec": 5.0, "loopable": True},
    {"id": "thunder", "label": "Thunder", "duration_sec": 5.0, "loopable": False},
    {"id": "campfire_crackling", "label": "Campfire Crackling", "duration_sec": 5.0, "loopable": True},
]

SFX_CATALOG_MAP: dict[str, dict[str, Any]] = {item["id"]: item for item in SFX_CATALOG}

_CACHE_LOCK = threading.Lock()


def _butter_sos(
    low_hz: float | None,
    high_hz: float | None,
    sr: int,
    order: int = 4,
) -> np.ndarray:
    nyq = 0.5 * sr
    if low_hz is not None and high_hz is not None:
        lo = max(1e-4, min(0.98, low_hz / nyq))
        hi = max(lo + 1e-4, min(0.99, high_hz / nyq))
        return signal.butter(order, [lo, hi], btype="bandpass", output="sos")
    if low_hz is not None:
        lo = max(1e-4, min(0.98, low_hz / nyq))
        return signal.butter(order, lo, btype="highpass", output="sos")
    if high_hz is not None:
        hi = max(1e-4, min(0.99, high_hz / nyq))
        return signal.butter(order, hi, btype="lowpass", output="sos")
    raise ValueError("At least one cutoff frequency must be provided.")


def _filter_band(
    x: np.ndarray,
    sr: int,
    low_hz: float | None = None,
    high_hz: float | None = None,
    order: int = 4,
) -> np.ndarray:
    sos = _butter_sos(low_hz, high_hz, sr, order=order)
    return signal.sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)


def _resonator(x: np.ndarray, sr: int, freq_hz: float, q: float = 6.0) -> np.ndarray:
    w0 = max(1e-4, min(0.98, freq_hz / (0.5 * sr)))
    b, a = signal.iirpeak(w0, Q=q)
    return signal.lfilter(b, a, x.astype(np.float64)).astype(np.float32)


def _shaped_noise(rng: np.random.Generator, n: int, slope_exp: float = 0.5) -> np.ndarray:
    """Generate 1/f^slope_exp noise (slope_exp=0.5 -> pink, 1.0 -> brown)."""
    white = rng.standard_normal(n).astype(np.float64)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0)
    scale = np.ones_like(freqs)
    nz = freqs > 0
    scale[nz] = np.power(freqs[nz], -slope_exp)
    scale[0] = 0.0
    out = np.fft.irfft(spec * scale, n=n)
    std = float(np.std(out))
    if std > 1e-8:
        out /= std
    return out.astype(np.float32)


def _crossfade_loop(x: np.ndarray, sr: int, overlap_sec: float = 0.25) -> np.ndarray:
    """Make a signal loop seamlessly via equal-power overlap-add at edges."""
    ov = min(int(sr * overlap_sec), len(x) // 6)
    if ov < 32:
        return x
    theta = np.linspace(0.0, 0.5 * np.pi, ov, dtype=np.float32)
    fade_in = np.sin(theta)
    fade_out = np.cos(theta)
    out = x.copy()
    head = out[:ov]
    tail = out[-ov:]
    blended = tail * fade_out + head * fade_in
    out[:ov] = blended
    out[-ov:] = blended
    return out


def _apply_edge_fades(x: np.ndarray, sr: int, fade_sec: float = 0.03) -> np.ndarray:
    n_fade = min(int(sr * fade_sec), len(x) // 8)
    if n_fade < 8:
        return x
    out = x.copy()
    ramp = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
    out[:n_fade] *= ramp
    out[-n_fade:] *= ramp[::-1]
    return out


def _finalize_audio(
    x: np.ndarray,
    sr: int,
    target_rms: float = 0.14,
    peak_ceiling: float = TARGET_PEAK_LINEAR,
    loopable: bool = True,
) -> np.ndarray:
    arr = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr = arr - float(np.mean(arr))
    if loopable:
        arr = _crossfade_loop(arr, sr, overlap_sec=0.25)
    else:
        arr = _apply_edge_fades(arr, sr, fade_sec=0.03)

    # Scale toward natural RMS, then soft-knee limit + hard ceiling at -1.0 dBFS
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms > 1e-7:
        arr = arr * (target_rms / rms)

    peak = float(np.max(np.abs(arr)))
    if peak > peak_ceiling:
        # Gentle soft-knee compression for extreme peaks before exact normalization
        excess = peak / peak_ceiling
        if excess > 1.35:
            arr = np.tanh(arr / (peak_ceiling * 1.15)).astype(np.float32) * peak_ceiling
        new_peak = float(np.max(np.abs(arr)))
        if new_peak > 1e-7:
            arr = arr * (peak_ceiling / new_peak)
    elif peak > 1e-7 and not loopable:
        # Keep transient sounds punchy without clipping
        if peak < 0.45 * peak_ceiling:
            arr = arr * min(2.0, (0.75 * peak_ceiling) / peak)

    arr = arr - float(np.mean(arr))
    final_peak = float(np.max(np.abs(arr)))
    if final_peak > peak_ceiling:
        arr = arr * (peak_ceiling / final_peak)
    return arr.astype(np.float32)


def _synth_rain(sr: int, duration_sec: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(sr * duration_sec))
    sheet_pink = _shaped_noise(rng, n, slope_exp=0.52)
    sheet = _filter_band(sheet_pink, sr, 280.0, 6200.0, order=3) * 0.42
    low_bed = _filter_band(_shaped_noise(rng, n, slope_exp=0.8), sr, 80.0, 240.0, order=2) * 0.16

    # Poisson droplet pings (1.2 - 4.8 kHz damped micro-impulses)
    drops = np.zeros(n, dtype=np.float32)
    num_drops = int(duration_sec * 55)
    for _ in range(num_drops):
        pos = int(rng.integers(0, max(1, n - int(0.03 * sr))))
        d_len = int(sr * rng.uniform(0.008, 0.022))
        if pos + d_len >= n:
            continue
        t = np.arange(d_len, dtype=np.float32) / sr
        freq = rng.uniform(1200.0, 4800.0)
        decay = rng.uniform(140.0, 320.0)
        amp = rng.uniform(0.08, 0.30)
        ping = amp * np.exp(-decay * t) * np.sin(2.0 * np.pi * freq * t)
        drops[pos : pos + d_len] += ping.astype(np.float32)

    mix = sheet + low_bed + drops
    return _finalize_audio(mix, sr, target_rms=0.14, loopable=True)


def _synth_birds(sr: int, duration_sec: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(sr * duration_sec))
    # Very quiet airy canopy floor so silence between chirps isn't dead digital zero
    canopy = _filter_band(_shaped_noise(rng, n, slope_exp=0.5), sr, 350.0, 1800.0, order=2) * 0.035

    chirps = np.zeros(n, dtype=np.float32)
    t_cursor = 0.22
    while t_cursor < duration_sec - 0.35:
        notes_in_phrase = int(rng.integers(2, 6))
        for _ in range(notes_in_phrase):
            dur = float(rng.uniform(0.075, 0.19))
            start = int(t_cursor * sr)
            m = int(dur * sr)
            if start + m >= n - int(0.1 * sr):
                break
            t = np.arange(m, dtype=np.float32) / sr
            f0 = float(rng.uniform(2300.0, 4600.0))
            f1 = f0 * float(rng.uniform(0.78, 1.38))
            vib_rate = float(rng.uniform(20.0, 36.0))
            vib_depth = float(rng.uniform(70.0, 210.0))
            inst_freq = np.linspace(f0, f1, m) + vib_depth * np.sin(2.0 * np.pi * vib_rate * t)
            phase = 2.0 * np.pi * np.cumsum(inst_freq) / sr
            tone = np.sin(phase) + 0.22 * np.sin(2.0 * phase)
            # Asymmetrical bird chirp envelope
            env = np.power(np.sin(np.pi * t / dur), 0.75) * np.exp(-1.2 * t / dur)
            amp = float(rng.uniform(0.32, 0.75))
            chirps[start : start + m] += (tone * env * amp).astype(np.float32)
            t_cursor += dur + float(rng.uniform(0.03, 0.09))
        t_cursor += float(rng.uniform(0.35, 0.85))

    mix = canopy + chirps
    return _finalize_audio(mix, sr, target_rms=0.11, loopable=True)


def _synth_single_bark(sr: int, dur: float, f0_start: float, f0_end: float, rng: np.random.Generator) -> np.ndarray:
    m = int(sr * dur)
    t = np.arange(m, dtype=np.float32) / sr
    # Pitch drop glottal pulse train
    f0 = f0_start * np.exp(-np.log(f0_start / max(60.0, f0_end)) * (t / dur))
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    # Sawtooth-like harmonic glottal excitation
    glottal = np.zeros(m, dtype=np.float32)
    for k in range(1, 9):
        glottal += (1.0 / (k ** 0.85)) * np.sin(k * phase)
    # Subtle growl amplitude modulation + breath burst
    growl = 1.0 + 0.18 * np.sin(2.0 * np.pi * 46.0 * t)
    breath = _filter_band(rng.standard_normal(m).astype(np.float32), sr, 700.0, 2800.0, order=2) * 0.22
    src = glottal * growl + breath
    # Dual/triple vocal-tract formants (F1 ~820 Hz, F2 ~1560 Hz, F3 ~2450 Hz)
    # Emphasize F1/F2 bark formants above 700 Hz so bark timbre is punchy & distinct from sub-bass thunder/wind
    f1 = _resonator(src, sr, 820.0 + float(rng.uniform(-45, 45)), q=4.5) * 1.15
    f2 = _resonator(src, sr, 1560.0 + float(rng.uniform(-90, 90)), q=5.0) * 1.10
    f3 = _resonator(src, sr, 2450.0 + float(rng.uniform(-120, 120)), q=4.8) * 0.65
    voiced = _filter_band(f1 + f2 + f3, sr, 480.0, 4200.0, order=3)
    # Sharp percussive bark attack + fast exponential release
    attack = np.minimum(1.0, t / 0.014)
    decay = np.exp(-11.0 * np.maximum(0.0, t - 0.035))
    env = attack * decay
    bark = voiced * env
    # Early room reflection taps (35ms, 72ms)
    out = bark.copy()
    for delay_ms, gain in ((35, 0.26), (72, 0.14)):
        d = int(sr * delay_ms / 1000.0)
        if d < m:
            out[d:] += bark[:-d] * gain
    return out


def _synth_dog_barking(sr: int, duration_sec: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(sr * duration_sec))
    room = _filter_band(_shaped_noise(rng, n, slope_exp=0.5), sr, 320.0, 1800.0, order=2) * 0.012
    barks = np.zeros(n, dtype=np.float32)

    events = [
        (0.32, 0.20, 370.0, 175.0, 0.95),
        (0.64, 0.18, 395.0, 185.0, 0.85),
        (1.75, 0.21, 360.0, 165.0, 1.00),
        (2.08, 0.17, 385.0, 180.0, 0.82),
        (3.25, 0.22, 355.0, 160.0, 0.92),
    ]
    for onset, dur, f_hi, f_lo, gain in events:
        idx = int(onset * sr)
        b = _synth_single_bark(sr, dur, f_hi, f_lo, rng) * gain
        end = min(n, idx + len(b))
        if idx < n:
            barks[idx:end] += b[: end - idx]

    return _finalize_audio(room + barks, sr, target_rms=0.11, loopable=False)


def _synth_single_meow(sr: int, dur: float, f_base: float, rng: np.random.Generator) -> np.ndarray:
    m = int(sr * dur)
    t = np.arange(m, dtype=np.float32) / sr
    u = t / dur
    # Expressive pitch arc: rise to peak around 38% then gentle downward glide
    pitch_arc = f_base * (1.0 + 0.58 * np.sin(np.pi * np.power(u, 0.72))) * (1.0 - 0.18 * u)
    vibrato = 1.0 + 0.015 * np.sin(2.0 * np.pi * 6.2 * t)
    f0 = pitch_arc * vibrato
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    glottal = np.zeros(m, dtype=np.float32)
    for k in range(1, 8):
        glottal += (1.0 / (k ** 1.05)) * np.sin(k * phase)
    breath = _filter_band(rng.standard_normal(m).astype(np.float32), sr, 1500.0, 3800.0, order=2) * 0.08
    src = glottal + breath

    # Time-varying nasal/mouth vowel glide ("ee" -> "aa" -> "ow") via crossfaded formant bands
    formant_open = _resonator(src, sr, 880.0, q=5.0) + 0.7 * _resonator(src, sr, 1950.0, q=6.0)
    formant_closed = _resonator(src, sr, 520.0, q=5.0) + 0.5 * _resonator(src, sr, 1180.0, q=6.0)
    w_open = np.sin(np.pi * np.clip(u * 1.1, 0.0, 1.0))
    voiced = formant_open * w_open + formant_closed * (1.0 - w_open)
    voiced = _filter_band(voiced, sr, 250.0, 4800.0, order=3)

    env = np.sin(np.pi * np.power(u, 0.85)) ** 1.15
    return voiced * env


def _synth_cat_meowing(sr: int, duration_sec: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(sr * duration_sec))
    room = _filter_band(_shaped_noise(rng, n, slope_exp=0.6), sr, 180.0, 1200.0, order=2) * 0.014
    meows = np.zeros(n, dtype=np.float32)

    for onset, dur, f_base, gain in (
        (0.45, 0.72, 430.0, 0.95),
        (1.85, 0.65, 470.0, 0.90),
        (3.15, 0.80, 415.0, 0.92),
    ):
        idx = int(onset * sr)
        mw = _synth_single_meow(sr, dur, f_base, rng) * gain
        end = min(n, idx + len(mw))
        if idx < n:
            meows[idx:end] += mw[: end - idx]

    return _finalize_audio(room + meows, sr, target_rms=0.11, loopable=False)


def _synth_ocean_waves(sr: int, duration_sec: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(sr * duration_sec))
    t = np.arange(n, dtype=np.float32) / sr

    brown = _shaped_noise(rng, n, slope_exp=0.95)
    pink = _shaped_noise(rng, n, slope_exp=0.50)
    deep_swell = _filter_band(brown, sr, 40.0, 320.0, order=3)
    mid_body = _filter_band(pink, sr, 220.0, 1400.0, order=3)
    foam_hiss = _filter_band(pink, sr, 1200.0, 5600.0, order=3)

    # Two asymmetrical wave cycles over duration_sec (fast crest, slow receding wash)
    cycle = (t * 2.0 / duration_sec) % 1.0
    swell_env = 0.25 + 0.75 * np.power(np.sin(np.pi * np.power(cycle, 0.65)), 1.4)
    foam_env = np.power(np.maximum(0.0, np.sin(np.pi * np.clip((cycle - 0.12) / 0.78, 0.0, 1.0))), 2.2)

    mix = deep_swell * (0.45 + 0.55 * swell_env) + mid_body * (0.20 + 0.65 * swell_env) + foam_hiss * (0.08 + 0.75 * foam_env)
    return _finalize_audio(mix, sr, target_rms=0.16, loopable=True)


def _synth_city_traffic(sr: int, duration_sec: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(sr * duration_sec))
    t = np.arange(n, dtype=np.float32) / sr

    # Heavy sub-bass rumble — prominent low-end that distinguishes from dog_barking
    urban_rumble = _filter_band(_shaped_noise(rng, n, slope_exp=1.10), sr, 25.0, 180.0, order=3) * 0.65
    # Mid-band distant traffic wash
    distant_wash = _filter_band(_shaped_noise(rng, n, slope_exp=0.55), sr, 260.0, 1800.0, order=2) * 0.18

    # 3 Doppler vehicle pass-bys with tire hiss in higher bands
    passbys = np.zeros(n, dtype=np.float32)
    for center_t, width, f_eng in ((1.15, 0.75, 85.0), (2.75, 0.85, 72.0), (4.05, 0.65, 95.0)):
        rel = (t - center_t) / width
        env = np.exp(-1.8 * rel * rel)
        doppler_freq = f_eng * (1.0 - 0.16 * np.tanh(rel * 1.8))
        phase = 2.0 * np.pi * np.cumsum(doppler_freq) / sr
        engine = 0.40 * np.sin(phase) + 0.30 * np.sin(2.0 * phase) + 0.15 * np.sin(3.0 * phase)
        tire_hiss = _filter_band(_shaped_noise(rng, n, slope_exp=0.3), sr, 2800.0, 6500.0, order=3) * 0.35
        passbys += (engine + tire_hiss) * env * 0.42

    # Prominent dual-tone car horns (415 Hz + 523 Hz) — harmonic mid content
    horns = np.zeros(n, dtype=np.float32)
    for h_start, h_dur in ((1.85, 0.35), (2.22, 0.28), (3.60, 0.22)):
        idx = int(h_start * sr)
        m = int(h_dur * sr)
        if idx + m < n:
            ht = np.arange(m, dtype=np.float32) / sr
            h_wave = 0.55 * np.sin(2.0 * np.pi * 415.0 * ht) + 0.50 * np.sin(2.0 * np.pi * 523.25 * ht)
            h_wave += 0.25 * np.sin(2.0 * np.pi * 830.0 * ht) + 0.15 * np.sin(2.0 * np.pi * 1046.5 * ht)
            h_filt = _filter_band(h_wave, sr, 350.0, 3200.0, order=2)
            h_env = np.sin(np.pi * ht / h_dur) ** 0.35
            horns[idx : idx + m] += h_filt * h_env * 0.32

    # Continuous high-freq road surface noise — broadband hiss unique to traffic
    road_surface = _filter_band(_shaped_noise(rng, n, slope_exp=0.25), sr, 3500.0, 7500.0, order=3) * 0.08

    mix = urban_rumble + distant_wash + passbys + horns + road_surface
    return _finalize_audio(mix, sr, target_rms=0.15, loopable=True)


def _synth_forest_ambience(sr: int, duration_sec: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(sr * duration_sec))
    t = np.arange(n, dtype=np.float32) / sr

    # Leaf rustle modulated gently + soft low breeze
    rustle_lfo = 0.55 + 0.45 * np.sin(2.0 * np.pi * 0.35 * t + 0.7)
    leaves = _filter_band(_shaped_noise(rng, n, slope_exp=0.45), sr, 950.0, 4200.0, order=3) * rustle_lfo * 0.30
    breeze = _filter_band(_shaped_noise(rng, n, slope_exp=0.80), sr, 160.0, 520.0, order=2) * 0.32

    # Distant soft woodland chirps
    distant_birds = np.zeros(n, dtype=np.float32)
    for onset in (0.65, 1.45, 2.55, 3.60, 4.30):
        idx = int(onset * sr)
        m = int(0.14 * sr)
        if idx + m < n:
            ct = np.arange(m, dtype=np.float32) / sr
            freq = np.linspace(2600.0, 3900.0, m) + 90.0 * np.sin(2.0 * np.pi * 24.0 * ct)
            ph = 2.0 * np.pi * np.cumsum(freq) / sr
            distant_birds[idx : idx + m] += (np.sin(ph) * np.sin(np.pi * ct / 0.14) * 0.18).astype(np.float32)

    # Subtle insect/cricket shimmer
    cricket_pulse = 0.5 + 0.5 * np.sin(2.0 * np.pi * 9.0 * t)
    cricket = (0.035 * cricket_pulse * np.sin(2.0 * np.pi * 4900.0 * t)).astype(np.float32)

    mix = leaves + breeze + distant_birds + cricket
    return _finalize_audio(mix, sr, target_rms=0.12, loopable=True)


def _synth_wind(sr: int, duration_sec: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(sr * duration_sec))
    t = np.arange(n, dtype=np.float32) / sr

    # Very low-frequency sub-bass rumble — unique to wind, absent in dog_barking
    sub_bass = _filter_band(_shaped_noise(rng, n, slope_exp=1.15), sr, 20.0, 120.0, order=3) * 0.42
    # Narrow mid-band rush
    mid_rush = _filter_band(_shaped_noise(rng, n, slope_exp=0.70), sr, 150.0, 650.0, order=3) * 0.30

    # High-frequency whistling/howling (2-6 kHz) — spectrally distinct from dog_barking's 320-1800 Hz
    high_whistle_noise = _shaped_noise(rng, n, slope_exp=0.30)
    whistle_band = _filter_band(high_whistle_noise, sr, 2200.0, 6000.0, order=3)
    whistle_lfo = 0.3 + 0.7 * np.sin(2.0 * np.pi * 0.18 * t + 0.9) ** 2
    high_whistle = whistle_band * whistle_lfo * 0.22

    # Time-varying resonant howling — shifted lower than before to separate from barking range
    base_noise = _shaped_noise(rng, n, slope_exp=0.65)
    band_lo = _resonator(base_noise, sr, 180.0, q=5.5)
    band_mid = _resonator(base_noise, sr, 380.0, q=6.0)

    gust = 0.40 + 0.60 * np.sin(2.0 * np.pi * 0.22 * t + 0.4) ** 2
    w_lo = 0.5 + 0.5 * np.cos(2.0 * np.pi * 0.18 * t)
    w_mid = 0.5 + 0.5 * np.sin(2.0 * np.pi * 0.28 * t + 1.1)

    howl = band_lo * w_lo * 0.24 + band_mid * w_mid * 0.18
    mix = (sub_bass + mid_rush + howl + high_whistle) * gust
    return _finalize_audio(mix, sr, target_rms=0.15, loopable=True)


def _synth_thunder(sr: int, duration_sec: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(sr * duration_sec))
    t = np.arange(n, dtype=np.float32) / sr

    distant_rain = _filter_band(_shaped_noise(rng, n, slope_exp=0.55), sr, 350.0, 4200.0, order=2) * 0.07
    sub_rumble = _filter_band(_shaped_noise(rng, n, slope_exp=1.05), sr, 24.0, 150.0, order=3)
    mid_crack = _filter_band(_shaped_noise(rng, n, slope_exp=0.45), sr, 120.0, 1100.0, order=3)

    # Sharp lightning crack at t=0.42s followed by rolling echo dispersion
    crack_env = np.exp(-np.maximum(0.0, t - 0.42) * 14.0) * (t >= 0.42)
    roll_env = (
        1.00 * np.exp(-np.maximum(0.0, t - 0.45) * 1.15) * (t >= 0.45)
        + 0.72 * np.exp(-np.maximum(0.0, t - 1.15) * 1.30) * (t >= 1.15)
        + 0.55 * np.exp(-np.maximum(0.0, t - 1.95) * 1.05) * (t >= 1.95)
        + 0.36 * np.exp(-np.maximum(0.0, t - 2.85) * 0.90) * (t >= 2.85)
    )
    # Slow stochastic modulation on roll
    roll_mod = 0.65 + 0.35 * _filter_band(rng.standard_normal(n).astype(np.float32), sr, None, 12.0, order=2)
    mix = distant_rain + mid_crack * crack_env * 0.75 + sub_rumble * roll_env * np.maximum(0.2, roll_mod) * 1.25
    return _finalize_audio(mix, sr, target_rms=0.16, loopable=False)


def _synth_campfire_crackling(sr: int, duration_sec: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(sr * duration_sec))
    t = np.arange(n, dtype=np.float32) / sr

    flicker = 0.65 + 0.35 * np.sin(2.0 * np.pi * 1.7 * t + 0.3)
    flame_roar = _filter_band(_shaped_noise(rng, n, slope_exp=0.95), sr, 60.0, 360.0, order=3) * flicker * 0.38

    crackles = np.zeros(n, dtype=np.float32)
    # High-frequency ember crackles + occasional wood-pop transients
    num_pops = int(duration_sec * 32)
    for _ in range(num_pops):
        pos = int(rng.integers(0, max(1, n - int(0.05 * sr))))
        is_wood_pop = rng.random() < 0.18
        if is_wood_pop:
            d_len = int(sr * rng.uniform(0.015, 0.038))
            pt = np.arange(d_len, dtype=np.float32) / sr
            freq = float(rng.uniform(420.0, 980.0))
            burst = np.exp(-120.0 * pt) * (
                0.7 * np.sin(2.0 * np.pi * freq * pt)
                + 0.4 * _filter_band(rng.standard_normal(d_len).astype(np.float32), sr, 600.0, 3200.0, order=2)
            )
            amp = float(rng.uniform(0.45, 0.95))
        else:
            d_len = int(sr * rng.uniform(0.003, 0.012))
            pt = np.arange(d_len, dtype=np.float32) / sr
            raw = rng.standard_normal(d_len).astype(np.float32)
            burst = np.exp(-380.0 * pt) * _resonator(raw, sr, float(rng.uniform(1900.0, 6800.0)), q=3.5)
            amp = float(rng.uniform(0.25, 0.70))
        if pos + d_len < n:
            crackles[pos : pos + d_len] += (burst * amp).astype(np.float32)

    mix = flame_roar + crackles
    return _finalize_audio(mix, sr, target_rms=0.14, loopable=True)


_SYNTH_DISPATCH = {
    "rain": (_synth_rain, 101),
    "birds": (_synth_birds, 202),
    "dog_barking": (_synth_dog_barking, 303),
    "cat_meowing": (_synth_cat_meowing, 404),
    "ocean_waves": (_synth_ocean_waves, 505),
    "city_traffic": (_synth_city_traffic, 606),
    "forest_ambience": (_synth_forest_ambience, 707),
    "wind": (_synth_wind, 808),
    "thunder": (_synth_thunder, 909),
    "campfire_crackling": (_synth_campfire_crackling, 1010),
}


def synthesize_sfx_array(sfx_id: str) -> tuple[np.ndarray, int]:
    """Synthesize a procedural SFX waveform in memory as mono float32 at SFX_SAMPLE_RATE."""
    if sfx_id not in SFX_CATALOG_MAP:
        raise KeyError(f"Unknown SFX id '{sfx_id}'")
    meta = SFX_CATALOG_MAP[sfx_id]
    synth_fn, seed = _SYNTH_DISPATCH[sfx_id]
    audio = synth_fn(SFX_SAMPLE_RATE, float(meta["duration_sec"]), seed)
    return audio, SFX_SAMPLE_RATE


def _write_wav_atomic(path: Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        sf.write(str(tmp_path), audio.astype(np.float32), sr, format="WAV", subtype="PCM_16")
        os.replace(str(tmp_path), str(path))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def ensure_sfx_cache(force: bool = False) -> dict[str, Path]:
    """Ensure all 10 procedural SFX WAV files exist in `ai-worker/sfx_cache/`."""
    SFX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    result: dict[str, Path] = {}
    with _CACHE_LOCK:
        for item in SFX_CATALOG:
            sid = item["id"]
            wav_path = SFX_CACHE_DIR / f"{sid}.wav"
            needs_build = force or (not wav_path.exists()) or wav_path.stat().st_size < 1024
            if needs_build:
                audio, sr = synthesize_sfx_array(sid)
                _write_wav_atomic(wav_path, audio, sr)
            result[sid] = wav_path
    return result


def get_sfx_path(sfx_id: str) -> Path:
    """Return cached WAV path for a valid SFX id, generating if missing."""
    if sfx_id not in SFX_CATALOG_MAP:
        raise KeyError(f"Unknown SFX id '{sfx_id}'")
    wav_path = SFX_CACHE_DIR / f"{sfx_id}.wav"
    if not wav_path.exists() or wav_path.stat().st_size < 1024:
        ensure_sfx_cache(force=False)
    return wav_path


def list_sfx() -> list[dict[str, Any]]:
    """Ensure cache and return metadata for all 10 SFX items."""
    paths = ensure_sfx_cache(force=False)
    items: list[dict[str, Any]] = []
    for meta in SFX_CATALOG:
        sid = meta["id"]
        wav_path = paths[sid]
        dur = float(meta["duration_sec"])
        sr = SFX_SAMPLE_RATE
        cached = wav_path.exists() and wav_path.stat().st_size >= 1024
        if cached:
            try:
                info = sf.info(str(wav_path))
                dur = round(float(info.duration), 2)
                sr = int(info.samplerate)
            except Exception:
                pass
        items.append({
            "id": sid,
            "label": meta["label"],
            "filename": wav_path.name,
            "duration_sec": dur,
            "sample_rate": sr,
            "cached": bool(cached),
        })
    return items


def get_sfx_b64(sfx_id: str) -> dict[str, Any]:
    """Load cached SFX WAV as a browser-playable `data:audio/wav;base64,...` payload."""
    wav_path = get_sfx_path(sfx_id)
    meta = SFX_CATALOG_MAP[sfx_id]
    raw_bytes = wav_path.read_bytes()
    info = sf.info(io.BytesIO(raw_bytes))
    b64 = "data:audio/wav;base64," + base64.b64encode(raw_bytes).decode("ascii")
    return {
        "id": sfx_id,
        "label": meta["label"],
        "audio_b64": b64,
        "sample_rate": int(info.samplerate),
        "duration_sec": round(float(info.duration), 2),
    }


def load_sfx_audio(
    sfx_id: str,
    target_sr: int | None = None,
    duration_sec: float | None = None,
) -> tuple[np.ndarray, int]:
    """Load cached SFX audio as float32 mono, optionally resampled and looped/trimmed to duration_sec."""
    wav_path = get_sfx_path(sfx_id)
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = np.asarray(audio, dtype=np.float32)

    if target_sr is not None and target_sr != sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr, res_type="soxr_hq").astype(np.float32)
        sr = int(target_sr)

    if duration_sec is not None and duration_sec > 0:
        target_len = int(round(duration_sec * sr))
        if len(audio) >= target_len:
            audio = audio[:target_len].copy()
        else:
            ov = min(int(0.15 * sr), len(audio) // 4)
            chunks = [audio]
            total = len(audio)
            while total < target_len:
                prev = chunks[-1]
                nxt = audio.copy()
                if ov >= 16:
                    fade = np.linspace(0.0, 1.0, ov, dtype=np.float32)
                    prev[-ov:] = prev[-ov:] * (1.0 - fade) + nxt[:ov] * fade
                    chunks.append(nxt[ov:])
                    total += len(nxt) - ov
                else:
                    chunks.append(nxt)
                    total += len(nxt)
            audio = np.concatenate(chunks)[:target_len].astype(np.float32)
        audio = _apply_edge_fades(audio, sr, fade_sec=0.025)

    return audio, sr


if __name__ == "__main__":
    generated = ensure_sfx_cache(force=True)
    for sid, p in generated.items():
        data, sr = sf.read(str(p), dtype="float32")
        peak = float(np.max(np.abs(data)))
        rms = float(np.sqrt(np.mean(data * data)))
        dc = float(np.mean(data))
        print(f"{sid:20s} sr={sr} dur={len(data)/sr:.2f}s peak={peak:.4f} rms={rms:.4f} dc={dc:.6f} size={p.stat().st_size}")
