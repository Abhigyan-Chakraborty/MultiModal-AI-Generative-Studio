"""Deterministic synthetic fixture generators & evaluation-only reference audio loader."""

from __future__ import annotations

import base64
import io
import logging
import os
import subprocess
import warnings
import wave
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
import requests
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter

logger = logging.getLogger(__name__)
REF_AUDIO_DIR = Path(__file__).resolve().parent / "fixtures" / "reference_audio"
LOCAL_CACHE_DIR = Path(__file__).resolve().parent / ".cache"


# ---------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------

def image_to_b64(img: Image.Image, fmt: str = "PNG", data_url: bool = True) -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    raw_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    if not data_url:
        return raw_b64
    mime = f"image/{fmt.lower()}"
    return f"data:{mime};base64,{raw_b64}"


def wav_samples_to_b64(
    samples: np.ndarray,
    sr: int = 22050,
    data_url: bool = True,
) -> str:
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16.tobytes())
    raw_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{raw_b64}" if data_url else raw_b64


# ---------------------------------------------------------------------------
# Image & Mask generators (strictly non-NSFW)
# ---------------------------------------------------------------------------

def make_textured_target_image(width: int = 512, height: int = 512, seed: int = 42) -> Image.Image:
    """Create a deterministic textured studio/interior background image."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = xx / max(1, width - 1)
    ny = yy / max(1, height - 1)

    # Warm wood/stone gradient + multi-frequency texture
    base_r = 45.0 + 70.0 * nx + 25.0 * np.sin(nx * 14.0) * np.cos(ny * 9.0)
    base_g = 52.0 + 55.0 * (1.0 - ny) + 20.0 * np.cos(nx * 11.0 + ny * 7.0)
    base_b = 75.0 + 45.0 * ny + 18.0 * np.sin(ny * 16.0)
    grain = rng.normal(0.0, 4.5, size=(height, width, 3))

    rgb = np.stack([base_r, base_g, base_b], axis=-1) + grain
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")

    draw = ImageDraw.Draw(img)
    # Subtle architectural background lines & shelf texture
    draw.rectangle([0, int(height * 0.72), width, height], fill=(78, 56, 44))
    for i in range(0, width, 32):
        draw.line([(i, int(height * 0.72)), (i, height)], fill=(64, 45, 35), width=1)
    return img


def make_portrait_stamp_rgba(width: int = 192, height: int = 224, seed: int = 7) -> Image.Image:
    """Create a stylized deterministic face/portrait stamp cutout with smooth alpha."""
    _ = seed
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx, cy = width // 2, int(height * 0.42)
    rx, ry = int(width * 0.30), int(height * 0.30)

    # Shoulders / jacket (teal sweater)
    draw.pieslice(
        [int(width * 0.12), int(height * 0.65), int(width * 0.88), int(height * 1.25)],
        start=180,
        end=360,
        fill=(38, 92, 118, 255),
    )
    # Neck
    draw.rectangle(
        [cx - int(width * 0.08), cy + ry - 8, cx + int(width * 0.08), int(height * 0.75)],
        fill=(218, 172, 144, 255),
    )
    # Hair backdrop
    draw.ellipse([cx - rx - 6, cy - ry - 12, cx + rx + 6, cy + ry], fill=(48, 34, 28, 255))
    # Face oval
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(228, 182, 154, 255))
    # Eyes (clear high-contrast features for GFPGAN/SSIM checks)
    ey = cy - int(ry * 0.15)
    ex_off = int(rx * 0.38)
    er = max(4, int(rx * 0.12))
    for ex in (cx - ex_off, cx + ex_off):
        draw.ellipse([ex - er - 2, ey - er, ex + er + 2, ey + er], fill=(248, 248, 248, 255))
        draw.ellipse([ex - er // 2, ey - er // 2, ex + er // 2, ey + er // 2], fill=(42, 32, 26, 255))
    # Nose & smile
    draw.line([(cx, ey + 6), (cx - 3, cy + 12), (cx + 3, cy + 14)], fill=(185, 132, 108, 255), width=2)
    draw.arc([cx - 16, cy + 14, cx + 16, cy + 32], start=15, end=165, fill=(172, 82, 82, 255), width=3)
    return img


def make_object_stamp_rgba(width: int = 128, height: int = 128, seed: int = 11) -> Image.Image:
    """Create a deterministic ceramic vase object stamp cutout."""
    _ = seed
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = width // 2
    draw.ellipse([cx - 34, int(height * 0.32), cx + 34, int(height * 0.90)], fill=(198, 132, 74, 255))
    draw.rectangle([cx - 14, int(height * 0.14), cx + 14, int(height * 0.40)], fill=(214, 152, 92, 255))
    draw.ellipse([cx - 18, int(height * 0.10), cx + 18, int(height * 0.20)], fill=(142, 88, 46, 255))
    return img


def make_binary_mask(
    width: int = 512,
    height: int = 512,
    box: tuple[int, int, int, int] = (160, 120, 352, 344),
    shape: str = "ellipse",
) -> Image.Image:
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    if shape == "rectangle":
        draw.rectangle(list(box), fill=255)
    else:
        draw.ellipse(list(box), fill=255)
    return mask


def make_feathered_mask(
    width: int = 512,
    height: int = 512,
    box: tuple[int, int, int, int] = (160, 120, 352, 344),
    feather_px: int = 12,
) -> Image.Image:
    binary = make_binary_mask(width, height, box=box, shape="ellipse")
    if feather_px <= 0:
        return binary
    blurred = binary.filter(ImageFilter.GaussianBlur(radius=float(feather_px) / 2.0))
    # Ensure strict 0 outside binary mask (inward feather)
    b_arr = np.asarray(binary, dtype=np.uint8)
    f_arr = np.asarray(blurred, dtype=np.uint8).copy()
    f_arr[b_arr == 0] = 0
    return Image.fromarray(f_arr, mode="L")


def make_edge_masks(width: int = 512, height: int = 512) -> dict[str, Image.Image]:
    return {
        "1x1": Image.new("L", (1, 1), 255),
        "mismatched": Image.new("L", (width // 2, height // 2), 255),
        "all_black": Image.new("L", (width, height), 0),
        "all_white": Image.new("L", (width, height), 255),
    }


def make_hard_pasted_composite(
    target_img: Image.Image,
    stamp_rgba: Image.Image,
    x: int,
    y: int,
    mask_gray: Image.Image,
) -> Image.Image:
    """Paste stamp onto target strictly inside mask_gray for blend refinement tests."""
    canvas = target_img.copy().convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    overlay.paste(stamp_rgba, (x, y), stamp_rgba)

    t_arr = np.asarray(canvas.convert("RGB"), dtype=np.uint8).copy()
    o_arr = np.asarray(overlay.convert("RGB"), dtype=np.uint8)
    a_arr = np.asarray(overlay.split()[3], dtype=np.uint8)
    m_arr = np.asarray(mask_gray, dtype=np.uint8)

    inside = (m_arr > 0) & (a_arr > 0)
    t_arr[inside] = o_arr[inside]
    return Image.fromarray(t_arr, mode="RGB")


# ---------------------------------------------------------------------------
# Audio generators (Speech A/B, Silent, Ultra-Short, Musical Benchmarks)
# ---------------------------------------------------------------------------

def make_speech_formant_wav(
    duration_sec: float = 12.0,
    sr: int = 22050,
    speaker: str = "A",
    seed: int = 101,
) -> tuple[np.ndarray, int]:
    """Synthesize multi-formant voiced speech-like PCM waveform for Voice Profile & Redo tests."""
    rng = np.random.default_rng(seed + (0 if speaker == "A" else 97))
    n = max(1, int(round(duration_sec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)

    if speaker.upper() == "A":
        f0_base = 135.0
        formants = (520.0, 1480.0, 2650.0)
    else:
        f0_base = 215.0
        formants = (720.0, 1850.0, 3050.0)

    # Natural pitch contour + syllabic modulation
    f0 = f0_base * (1.0 + 0.08 * np.sin(2.0 * np.pi * 0.45 * t) + 0.03 * np.sin(2.0 * np.pi * 1.7 * t))
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)

    glottal = np.zeros_like(t)
    for k in range(1, 9):
        glottal += (1.0 / (k ** 1.15)) * np.sin(k * phase)

    # Formant emphasis
    speech = 0.45 * glottal
    for idx, ff in enumerate(formants):
        mod = 1.0 + 0.2 * np.sin(2.0 * np.pi * (0.9 + 0.4 * idx) * t)
        speech += (0.28 / (idx + 1)) * np.sin(2.0 * np.pi * ff * t * mod)

    # Syllabic cadence envelope (~3.5 syllables/sec with short breaths)
    syllable_env = np.clip(0.5 + 0.5 * np.sin(2.0 * np.pi * 3.2 * t), 0.05, 1.0)
    phrase_env = np.clip(0.65 + 0.35 * np.sin(2.0 * np.pi * 0.35 * t), 0.0, 1.0)
    breath = rng.normal(0.0, 0.008, size=n)

    wave_out = (speech * syllable_env * phrase_env) + breath
    peak = float(np.max(np.abs(wave_out))) or 1.0
    wave_out = (wave_out / peak) * 0.72
    return wave_out.astype(np.float32), int(sr)


def make_silent_wav(duration_sec: float = 1.0, sr: int = 22050) -> tuple[np.ndarray, int]:
    return np.zeros(max(1, int(round(duration_sec * sr))), dtype=np.float32), int(sr)


def make_ultrashort_wav(duration_sec: float = 0.15, sr: int = 22050) -> tuple[np.ndarray, int]:
    t = np.arange(max(1, int(round(duration_sec * sr))), dtype=np.float32) / float(sr)
    return (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32), int(sr)


def make_synthetic_music_reference(
    duration_sec: float = 8.0,
    sr: int = 24000,
    seed: int = 77,
) -> tuple[np.ndarray, int]:
    """Deterministic studio-calibrated musical reference (~ -14 LUFS, peak <= -1 dBFS)."""
    _ = seed
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)

    # I - V - vi - IV chord progression at 120 BPM (2s per chord)
    chords = [
        (261.63, 329.63, 392.00, 130.81),  # C major + bass
        (196.00, 246.94, 293.66, 98.00),   # G major
        (220.00, 261.63, 329.63, 110.00),  # A minor
        (174.61, 220.00, 261.63, 87.31),   # F major
    ]
    out = np.zeros(n, dtype=np.float64)
    beat_env = 0.45 + 0.55 * np.abs(np.sin(np.pi * 2.0 * t))

    seg_len = n // len(chords)
    for idx, freqs in enumerate(chords):
        s = idx * seg_len
        e = n if idx == len(chords) - 1 else (idx + 1) * seg_len
        ts = t[s:e]
        pad = sum((0.28 / (i + 1)) * np.sin(2.0 * np.pi * f * ts) for i, f in enumerate(freqs[:3]))
        bass = 0.42 * np.sin(2.0 * np.pi * freqs[3] * ts) + 0.14 * np.sin(4.0 * np.pi * freqs[3] * ts)
        melody = 0.22 * np.sin(2.0 * np.pi * (freqs[0] * 2.0) * ts) * np.sin(np.pi * 1.5 * ts)
        out[s:e] = (pad + bass) * beat_env[s:e] + melody

    # Normalize to peak ~ -1.5 dBFS (~0.84) -> ~ -12 to -16 LUFS
    peak = float(np.max(np.abs(out))) or 1.0
    out = (out / peak) * 0.84
    return out.astype(np.float32), int(sr)


# ---------------------------------------------------------------------------
# Video & Corrupt payloads
# ---------------------------------------------------------------------------

def make_synthetic_mp4_b64(
    num_frames: int = 16,
    fps: float = 8.0,
    width: int = 256,
    height: int = 192,
    seed: int = 5,
    audio_wav_b64: str | None = None,
) -> str:
    """Create a deterministic synthetic MP4 clip via OpenCV / imageio_ffmpeg (with optional muxed WAV audio)."""
    _ = seed
    LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_avi = LOCAL_CACHE_DIR / f"tmp_synth_{os.getpid()}_{num_frames}.avi"
    tmp_mp4 = LOCAL_CACHE_DIR / f"tmp_synth_{os.getpid()}_{num_frames}.mp4"
    tmp_wav: Path | None = None
    try:
        if audio_wav_b64:
            payload = audio_wav_b64.strip()
            if "," in payload and payload.lower().startswith("data:"):
                payload = payload.split(",", 1)[1]
            tmp_wav = LOCAL_CACHE_DIR / f"tmp_synth_{os.getpid()}_{num_frames}.wav"
            tmp_wav.write_bytes(base64.b64decode(payload))

        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(tmp_avi), fourcc, float(fps), (width, height))
        for i in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[..., 0] = (30 + i * 8) % 255
            frame[..., 1] = 45
            frame[..., 2] = (180 - i * 6) % 255
            cx = int(30 + (width - 60) * (i / max(1, num_frames - 1)))
            cv2.circle(frame, (cx, height // 2), 20, (240, 220, 120), -1)
            writer.write(frame)
        writer.release()

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [ffmpeg_exe, "-y", "-i", str(tmp_avi)]
        if tmp_wav is not None:
            cmd.extend(["-i", str(tmp_wav), "-c:v", "libx264", "-c:a", "aac", "-shortest"])
        else:
            cmd.extend(["-c:v", "libx264"])
        cmd.extend(["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp_mp4)])
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0 or not tmp_mp4.exists():
            # Fallback to raw mp4v writer if libx264 unavailable
            fourcc_mp4 = cv2.VideoWriter_fourcc(*"mp4v")
            w2 = cv2.VideoWriter(str(tmp_mp4), fourcc_mp4, float(fps), (width, height))
            cap = cv2.VideoCapture(str(tmp_avi))
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                w2.write(fr)
            cap.release()
            w2.release()

        raw_b64 = base64.b64encode(tmp_mp4.read_bytes()).decode("ascii")
        return f"data:video/mp4;base64,{raw_b64}"
    finally:
        cleanup_paths = [tmp_avi, tmp_mp4] + ([tmp_wav] if tmp_wav is not None else [])
        for p in cleanup_paths:
            if p.exists():
                try:
                    p.unlink()
                except OSError as exc:
                    logger.debug("Temp cleanup skipped for %s: %s", p, exc)


def make_corrupt_b64_payloads() -> dict[str, str]:
    return {
        "invalid_base64": "not-valid-base64!!!@@@",
        "non_image_text": "data:image/png;base64," + base64.b64encode(b"plain text bytes").decode("ascii"),
        "non_audio_text": "data:audio/wav;base64," + base64.b64encode(b"not a wav header").decode("ascii"),
        "empty": "",
    }


# ---------------------------------------------------------------------------
# Reference Audio Benchmarks (Evaluation-only, NEVER training)
# ---------------------------------------------------------------------------

def load_or_fetch_reference_benchmarks() -> list[dict[str, Any]]:
    """
    Load cached or downloaded reference audio tracks strictly for quality benchmarking.
    NEVER used for voice training or copied to ai-worker/voice_profiles/.
    Falls back to deterministic studio-profile synthetic reference when offline.
    """
    REF_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    # 1. Check any pre-cached WAV/OGG files in e2e_tests/fixtures/reference_audio/
    for pattern, source_label in (("*.wav", "cached_wav"), ("*.ogg", "cached_ogg")):
        for path in sorted(REF_AUDIO_DIR.glob(pattern)):
            if path.stat().st_size == 0:
                msg = f"Skipping empty cached reference audio file: {path}"
                logger.warning(msg)
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
                continue
            try:
                samples, sr = sf.read(path, dtype="float32", always_2d=False)
            except Exception as exc:
                msg = f"Failed to read cached reference audio {path}: {exc}"
                logger.warning(msg)
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
                continue
            results.append(
                {
                    "name": path.stem,
                    "source": source_label,
                    "samples": np.asarray(samples, dtype=np.float32),
                    "sr": int(sr),
                }
            )

    download_enabled = os.environ.get("E2E_DOWNLOAD_REFS", "0") == "1"
    if download_enabled and not results:
        # Attempt iTunes 30s commercial preview + Wikimedia Commons OGG
        try:
            search_resp = requests.get(
                "https://itunes.apple.com/search",
                params={"term": "taylor swift love story", "media": "music", "limit": 1},
                timeout=12,
            )
            if search_resp.ok:
                items = search_resp.json().get("results", [])
                if items and items[0].get("previewUrl"):
                    m4a_path = REF_AUDIO_DIR / "itunes_ref_preview.m4a"
                    wav_path = REF_AUDIO_DIR / "itunes_ref_preview.wav"
                    r_audio = requests.get(items[0]["previewUrl"], timeout=20)
                    if r_audio.ok and len(r_audio.content) > 4096:
                        m4a_path.write_bytes(r_audio.content)
                        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
                        subprocess.run(
                            [ffmpeg_exe, "-y", "-i", str(m4a_path), "-ar", "24000", "-ac", "1", str(wav_path)],
                            capture_output=True,
                            timeout=30,
                            check=True,
                        )
                        samples, sr = sf.read(wav_path, dtype="float32")
                        results.append(
                            {
                                "name": "itunes_commercial_preview",
                                "source": "itunes_search_30s",
                                "samples": np.asarray(samples, dtype=np.float32),
                                "sr": int(sr),
                            }
                        )
        except Exception as exc:
            msg = f"Reference audio download/transcode failed (iTunes preview): {exc}"
            logger.warning(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

        try:
            ogg_resp = requests.get(
                "https://upload.wikimedia.org/wikipedia/commons/c/c8/Example.ogg",
                timeout=15,
            )
            if ogg_resp.ok and len(ogg_resp.content) > 4096:
                ogg_path = REF_AUDIO_DIR / "wikimedia_example.ogg"
                ogg_path.write_bytes(ogg_resp.content)
                samples, sr = sf.read(ogg_path, dtype="float32", always_2d=False)
                results.append(
                    {
                        "name": "wikimedia_example",
                        "source": "wikimedia_ogg",
                        "samples": np.asarray(samples, dtype=np.float32),
                        "sr": int(sr),
                    }
                )
        except Exception as exc:
            msg = f"Reference audio download/decode failed (Wikimedia OGG): {exc}"
            logger.warning(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

    if not results:
        music_samples, music_sr = make_synthetic_music_reference(duration_sec=8.0, sr=24000)
        speech_samples, speech_sr = make_speech_formant_wav(duration_sec=6.0, sr=24000, speaker="A")
        results.append(
            {
                "name": "synthetic_studio_music_ref",
                "source": "offline_deterministic_fallback",
                "samples": music_samples,
                "sr": music_sr,
            }
        )
        results.append(
            {
                "name": "synthetic_studio_vocal_ref",
                "source": "offline_deterministic_fallback",
                "samples": speech_samples,
                "sr": speech_sr,
            }
        )

    return results
