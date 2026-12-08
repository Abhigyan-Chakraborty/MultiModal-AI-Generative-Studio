"""Shared image decoding/encoding utilities with optional HEIF/HEIC support."""

from __future__ import annotations

import base64
import io

from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass


def decode_image(b64_str: str) -> Image.Image:
    payload = b64_str.split(",", 1)[1] if "," in b64_str else b64_str
    raw = base64.b64decode(payload)
    img = Image.open(io.BytesIO(raw))
    return ImageOps.exif_transpose(img)


def encode_png_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
