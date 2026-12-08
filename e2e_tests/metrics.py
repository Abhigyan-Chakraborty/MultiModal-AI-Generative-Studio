"""Opaque-box audio, image/blend, and video quality metrics for Nay's Imaginations E2E tests."""

from __future__ import annotations

import base64
import io
import logging
import os
import subprocess
import tempfile
from typing import Any

import cv2
import imageio_ffmpeg
import librosa
import numpy as np
import soundfile as sf
from PIL import Image
from scipy import ndimage, signal
from skimage.metrics import structural_similarity as skimage_ssim


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Decoding helpers
# ---------------------------------------------------------------------------

def decode_b64_bytes(data_or_url: str) -> bytes:
    """Decode raw base64 or data URL (`data:...;base64,...`) into bytes."""
    if not isinstance(data_or_url, str) or not data_or_url.strip():
        raise ValueError("Expected non-empty base64 string")
    payload = data_or_url.strip()
    if "," in payload and payload.lower().startswith("data:"):
        payload = payload.split(",", 1)[1]
    return base64.b64decode(payload)


def decode_image_b64(data_or_url: str) -> np.ndarray:
    """Decode base64 image string to uint8 RGB numpy array (H, W, 3)."""
    raw = decode_b64_bytes(data_or_url)
    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def decode_mask_b64(data_or_url: str) -> np.ndarray:
    """Decode base64 mask string to uint8 grayscale numpy array (H, W)."""
    raw = decode_b64_bytes(data_or_url)
    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img.convert("L"), dtype=np.uint8)


def decode_wav_b64(data_or_url: str) -> tuple[np.ndarray, int]:
    """Decode base64 WAV audio into float32 numpy array in [-1, 1] and sample rate."""
    raw = decode_b64_bytes(data_or_url)
    samples, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    return np.asarray(samples, dtype=np.float32), int(sr)


# ---------------------------------------------------------------------------
# Audio metrics (ITU-R BS.1770-4, DR, spectral balance, harmonicity, clipping)
# ---------------------------------------------------------------------------

def _validate_finite_audio(audio: np.ndarray) -> np.ndarray:
    out = np.asarray(audio, dtype=np.float64)
    if out.size > 0 and not np.all(np.isfinite(out)):
        raise ValueError("Audio array contains non-finite values (NaN or Inf)")
    return out


def _to_channels_list(arr: np.ndarray, channels_first: bool | None = None) -> list[np.ndarray]:
    if arr.ndim == 0:
        return [arr.reshape(1)]
    if arr.ndim == 1:
        return [arr]
    if channels_first is True or (channels_first is None and arr.shape[0] <= 8 and arr.shape[1] > 8):
        return [arr[c, :] for c in range(arr.shape[0])]
    return [arr[:, c] for c in range(arr.shape[1])]


def _to_mono_float(audio: np.ndarray) -> np.ndarray:
    arr = _validate_finite_audio(audio)
    if arr.size == 0:
        return arr.reshape(0)
    channels = _to_channels_list(arr)
    if len(channels) == 1:
        return channels[0]
    return np.mean(np.stack(channels, axis=0), axis=0)


def compute_peak_dbfs(audio: np.ndarray) -> float:
    """Compute sample peak amplitude in dBFS (0.0 dBFS == full scale 1.0)."""
    arr = _validate_finite_audio(audio)
    if arr.size == 0:
        return -120.0
    peak = float(np.max(np.abs(arr)))
    if peak <= 1e-12:
        return -120.0
    return float(20.0 * np.log10(peak))


def compute_rms_dbfs(audio: np.ndarray) -> float:
    """Compute RMS energy in dBFS."""
    mono = _to_mono_float(audio)
    if mono.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(mono))))
    if rms <= 1e-12:
        return -120.0
    return float(20.0 * np.log10(rms))


def _k_weighting_filters(sr: int) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Design ITU-R BS.1770-4 Stage 1 high-shelf and Stage 2 RLB high-pass via bilinear."""
    if sr <= 0:
        raise ValueError(f"Sample rate must be positive, got {sr}")

    # Stage 1: pre-filter high shelf (+4 dB above ~1682 Hz)
    db = 3.999843853973347
    f0_1 = 1681.974450955533
    q_1 = 0.7071752369554196
    vh = 10.0 ** (db / 20.0)
    vb = vh ** 0.4996667741545416
    w0_1 = 2.0 * sr * np.tan(np.pi * min(f0_1, 0.45 * sr) / sr)
    b1_s = np.array([vh, vb * w0_1 / q_1, w0_1 * w0_1], dtype=np.float64)
    a1_s = np.array([1.0, w0_1 / q_1, w0_1 * w0_1], dtype=np.float64)
    b1_z, a1_z = signal.bilinear(b1_s, a1_s, fs=sr)

    # Stage 2: RLB high-pass (~38.1 Hz)
    f0_2 = 38.13547087602444
    q_2 = 0.5003270373238773
    w0_2 = 2.0 * sr * np.tan(np.pi * min(f0_2, 0.45 * sr) / sr)
    b2_s = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    a2_s = np.array([1.0, w0_2 / q_2, w0_2 * w0_2], dtype=np.float64)
    b2_z, a2_z = signal.bilinear(b2_s, a2_s, fs=sr)

    return (b1_z, a1_z), (b2_z, a2_z)


def compute_lufs_bs1770(audio: np.ndarray, sr: int) -> float:
    """Compute ITU-R BS.1770-4 K-weighted integrated loudness (LUFS)."""
    arr = _validate_finite_audio(audio)
    if arr.size == 0:
        return -120.0
    channels = _to_channels_list(arr)

    (b1, a1), (b2, a2) = _k_weighting_filters(sr)
    filtered = []
    for ch in channels:
        y = signal.lfilter(b1, a1, ch)
        y = signal.lfilter(b2, a2, y)
        filtered.append(y)

    # Channel weights (1.0 for L/R/C; 1.41 for surround channels >= 4th)
    weights = [1.0 if i < 3 else 1.41 for i in range(len(filtered))]
    n_samples = len(filtered[0])
    block_len = int(round(0.4 * sr))
    step_len = max(1, int(round(0.1 * sr)))

    if n_samples < block_len or block_len <= 0:
        total_power = sum(w * float(np.mean(np.square(ch))) for w, ch in zip(weights, filtered))
        if total_power <= 1e-12:
            return -120.0
        return float(-0.691 + 10.0 * np.log10(total_power))

    # Gating blocks (400ms, 75% overlap / 100ms hop)
    block_powers: list[float] = []
    for start in range(0, n_samples - block_len + 1, step_len):
        end = start + block_len
        z_sum = sum(w * float(np.mean(np.square(ch[start:end]))) for w, ch in zip(weights, filtered))
        block_powers.append(z_sum)

    block_arr = np.asarray(block_powers, dtype=np.float64)
    # Absolute threshold -70 LKFS
    abs_mask = block_arr > (10.0 ** ((-70.0 + 0.691) / 10.0))
    if not np.any(abs_mask):
        return -120.0

    gamma_a = -0.691 + 10.0 * np.log10(float(np.mean(block_arr[abs_mask])))
    rel_thresh = 10.0 ** (((gamma_a - 10.0) + 0.691) / 10.0)
    rel_mask = abs_mask & (block_arr > rel_thresh)
    final_blocks = block_arr[rel_mask] if np.any(rel_mask) else block_arr[abs_mask]

    mean_power = float(np.mean(final_blocks))
    if mean_power <= 1e-12:
        return -120.0
    return float(-0.691 + 10.0 * np.log10(mean_power))


def compute_dynamic_range_db(audio: np.ndarray, sr: int) -> float:
    """Compute dynamic range (dB) combining active frame spread (P95-P10) and crest factor."""
    mono = _to_mono_float(audio)
    if mono.size == 0 or float(np.max(np.abs(mono))) <= 1e-12:
        return 0.0

    crest_db = max(0.0, compute_peak_dbfs(mono) - compute_rms_dbfs(mono))
    win = max(64, int(round(0.05 * sr)))
    hop = max(32, win // 2)
    if mono.size < win * 2:
        return float(crest_db)

    frame_rms_db = []
    for start in range(0, mono.size - win + 1, hop):
        seg = mono[start:start + win]
        rms = float(np.sqrt(np.mean(np.square(seg))))
        if rms > 1e-6:
            frame_rms_db.append(20.0 * np.log10(rms))

    if len(frame_rms_db) < 4:
        return float(crest_db)

    arr_db = np.asarray(frame_rms_db, dtype=np.float64)
    active = arr_db[arr_db > (float(np.max(arr_db)) - 50.0)]
    if active.size < 4:
        return float(crest_db)
    spread_db = float(np.percentile(active, 95) - np.percentile(active, 10))
    return float(max(spread_db, crest_db))


def compute_spectral_balance(audio: np.ndarray, sr: int) -> dict[str, float]:
    """Compute energy ratios in low (<250Hz), mid (250-4000Hz), high (>4000Hz) + spectral centroid."""
    mono = _to_mono_float(audio)
    if mono.size == 0 or float(np.max(np.abs(mono))) <= 1e-12:
        return {
            "low_ratio": 0.0,
            "mid_ratio": 0.0,
            "high_ratio": 0.0,
            "spectral_centroid_hz": 0.0,
        }

    window = np.hanning(mono.size)
    spectrum = np.abs(np.fft.rfft(mono * window)) ** 2
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / sr)
    total_energy = float(np.sum(spectrum))
    if total_energy <= 1e-18:
        return {
            "low_ratio": 0.0,
            "mid_ratio": 0.0,
            "high_ratio": 0.0,
            "spectral_centroid_hz": 0.0,
        }

    low_energy = float(np.sum(spectrum[freqs < 250.0]))
    mid_energy = float(np.sum(spectrum[(freqs >= 250.0) & (freqs <= 4000.0)]))
    high_energy = float(np.sum(spectrum[freqs > 4000.0]))

    centroid_frames = librosa.feature.spectral_centroid(y=mono.astype(np.float32), sr=sr)
    centroid_hz = float(np.mean(centroid_frames)) if centroid_frames.size else 0.0

    return {
        "low_ratio": low_energy / total_energy,
        "mid_ratio": mid_energy / total_energy,
        "high_ratio": high_energy / total_energy,
        "spectral_centroid_hz": centroid_hz,
    }


def compute_harmonicity_db(audio: np.ndarray, sr: int) -> float:
    """Estimate harmonic-to-noise/percussive energy ratio in dB via HPSS."""
    mono = _to_mono_float(audio).astype(np.float32)
    if mono.size == 0 or float(np.max(np.abs(mono))) <= 1e-12:
        return -60.0
    if mono.size < 2048:
        mono = np.pad(mono, (0, 2048 - mono.size))
    harmonic, percussive = librosa.effects.hpss(mono)
    residual = mono - harmonic
    h_power = float(np.mean(np.square(harmonic)))
    r_power = float(np.mean(np.square(residual)))
    if h_power <= 1e-12:
        return -60.0
    if r_power <= 1e-12:
        return 60.0
    _ = percussive  # residual captures both percussive & stochastic noise
    return float(10.0 * np.log10(h_power / r_power))


# ---------------------------------------------------------------------------
# Image & Stamp Blend metrics
# ---------------------------------------------------------------------------

def _to_2d_mask(mask_gray: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask_gray, dtype=np.uint8)
    if mask.ndim == 3 and mask.shape[2] == 1:
        mask = mask[:, :, 0]
    elif mask.ndim != 2:
        raise ValueError(f"Expected 2D or (H, W, 1) mask, got shape {mask.shape}")
    return mask


def compute_outside_mask_diff(
    target_rgb: np.ndarray,
    result_rgb: np.ndarray,
    mask_gray: np.ndarray,
    feather_px: int = 0,
) -> dict[str, Any]:
    """Verify exact pixel preservation strictly outside the mask (+ optional Euclidean feather radius)."""
    target = np.asarray(target_rgb, dtype=np.int16)
    result = np.asarray(result_rgb, dtype=np.int16)
    mask = _to_2d_mask(mask_gray)
    if target.shape != result.shape:
        raise ValueError(f"Image shape mismatch: {target.shape} vs {result.shape}")
    if mask.shape[:2] != target.shape[:2]:
        raise ValueError(f"Mask shape mismatch: {mask.shape[:2]} vs {target.shape[:2]}")

    active = mask > 0
    if feather_px > 0 and np.any(active):
        active = ndimage.distance_transform_edt(~active) <= float(feather_px)
    outside = ~active

    outside_count = int(np.sum(outside))
    if outside_count == 0:
        return {
            "max_abs_diff": 0,
            "mean_abs_diff": 0.0,
            "changed_pixel_count": 0,
            "outside_pixel_count": 0,
        }

    diff = np.abs(target - result)
    outside_diff = diff[outside]
    max_abs = int(np.max(outside_diff))
    mean_abs = float(np.mean(outside_diff))
    changed_pixels = int(np.sum(np.any(outside_diff > 0, axis=-1)))
    return {
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "changed_pixel_count": changed_pixels,
        "outside_pixel_count": outside_count,
    }


def compute_foreground_ssim(
    stamp_rgb: np.ndarray,
    result_rgb: np.ndarray,
    core_mask_gray: np.ndarray,
) -> float:
    """Compute SSIM strictly over foreground pixels inside core_mask_gray."""
    stamp = np.asarray(stamp_rgb, dtype=np.uint8)
    result = np.asarray(result_rgb, dtype=np.uint8)
    mask = _to_2d_mask(core_mask_gray)
    ys, xs = np.where(mask > 127)
    if ys.size == 0 or xs.size == 0:
        return 0.0

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    fg = mask[y0:y1, x0:x1] > 127
    crop_a = np.where(fg[..., None], stamp[y0:y1, x0:x1], 0)
    crop_b = np.where(fg[..., None], result[y0:y1, x0:x1], 0)
    min_dim = min(crop_a.shape[0], crop_a.shape[1])
    if min_dim < 3:
        mae = float(np.mean(np.abs(crop_a[fg].astype(np.float32) - crop_b[fg].astype(np.float32))))
        return float(max(0.0, 1.0 - mae / 255.0))

    win_size = min(7, min_dim if min_dim % 2 == 1 else min_dim - 1)
    _, ssim_map = skimage_ssim(
        crop_a, crop_b, channel_axis=-1, data_range=255, win_size=win_size, full=True
    )
    return float(np.mean(ssim_map[fg]))


def compute_edge_band_continuity(
    result_rgb: np.ndarray,
    mask_gray: np.ndarray,
    band_px: int = 8,
) -> dict[str, float]:
    """Measure luminance step delta across mask boundary and edge-vs-interior gradient ratio."""
    img = np.asarray(result_rgb, dtype=np.float32)
    lum = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    mask_bin = _to_2d_mask(mask_gray) > 127

    band = max(1, int(band_px))
    dilated = ndimage.binary_dilation(mask_bin, iterations=band)
    eroded = ndimage.binary_erosion(mask_bin, iterations=band)

    outer_ring = dilated & (~mask_bin)
    inner_ring = mask_bin & (~eroded)
    edge_band = outer_ring | inner_ring
    interior = eroded if np.any(eroded) else mask_bin

    if np.any(outer_ring) and np.any(inner_ring):
        lum_delta = float(abs(np.mean(lum[inner_ring]) - np.mean(lum[outer_ring])))
    else:
        lum_delta = 0.0

    gy, gx = np.gradient(lum)
    grad_mag = np.hypot(gx, gy)
    edge_grad = float(np.mean(grad_mag[edge_band])) if np.any(edge_band) else 0.0
    interior_grad = float(np.mean(grad_mag[interior])) if np.any(interior) else 0.0
    ratio = edge_grad / max(interior_grad, 1e-6)

    return {
        "edge_band_luminance_delta": lum_delta,
        "edge_gradient_energy": edge_grad,
        "interior_gradient_energy": interior_grad,
        "edge_gradient_ratio": ratio,
    }


# ---------------------------------------------------------------------------
# Video inspection (cv2 + imageio_ffmpeg)
# ---------------------------------------------------------------------------

def inspect_mp4_bytes(mp4_bytes: bytes) -> dict[str, Any]:
    """Inspect MP4 bytes via cv2 and imageio_ffmpeg without external system ffmpeg."""
    if not mp4_bytes:
        raise ValueError("Empty MP4 bytes")

    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
    os.makedirs(cache_dir, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".mp4", dir=cache_dir, delete=False) as tf:
        tf.write(mp4_bytes)
        tmp_mp4 = tf.name

    tmp_wav = tmp_mp4 + ".wav"
    try:
        cap = cv2.VideoCapture(tmp_mp4)
        if not cap.isOpened():
            raise ValueError("OpenCV failed to open MP4 stream")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frames: list[np.ndarray] = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()

        frame_count = len(frames)
        duration_sec = (frame_count / fps) if fps > 0 else 0.0
        mean_frame_diff = 0.0
        if frame_count >= 2:
            diffs = [
                float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32))))
                for i in range(1, frame_count)
            ]
            mean_frame_diff = float(np.mean(diffs))

        # Extract audio track via bundled imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        proc = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                tmp_mp4,
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "24000",
                "-ac",
                "1",
                tmp_wav,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        has_audio = proc.returncode == 0 and os.path.exists(tmp_wav) and os.path.getsize(tmp_wav) > 44
        audio_samples: np.ndarray | None = None
        audio_sr: int | None = None
        if has_audio:
            data, sr = sf.read(tmp_wav, dtype="float32")
            audio_samples = np.asarray(data, dtype=np.float32)
            audio_sr = int(sr)

        return {
            "frame_count": frame_count,
            "fps": fps,
            "width": width,
            "height": height,
            "duration_sec": duration_sec,
            "mean_frame_diff": mean_frame_diff,
            "has_audio": has_audio,
            "audio_samples": audio_samples,
            "audio_sr": audio_sr,
        }
    finally:
        for p in (tmp_mp4, tmp_wav):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError as exc:
                    logger.debug("Temp cleanup skipped for %s: %s", p, exc)
