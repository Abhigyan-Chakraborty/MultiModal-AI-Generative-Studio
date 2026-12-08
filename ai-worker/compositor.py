"""Image cropping, inward mask feathering, and strict region-only compositing."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageFilter
from scipy.ndimage import distance_transform_edt


def align_dim(value: int, align: int = 8) -> int:
    """Round an integer up/nearest to a positive multiple of `align`."""
    if value <= align:
        return align
    return ((value + align - 1) // align) * align


def prepare_mask(mask: Image.Image, expand_px: int = 0) -> Image.Image:
    """Convert mask to grayscale L-mode and optionally dilate/erode."""
    gray = mask.convert("L")
    if expand_px > 0:
        size = max(3, int(expand_px) * 2 + 1)
        gray = gray.filter(ImageFilter.MaxFilter(size=size))
    elif expand_px < 0:
        size = max(3, abs(int(expand_px)) * 2 + 1)
        gray = gray.filter(ImageFilter.MinFilter(size=size))
    return gray


def compute_context_crop_box(
    mask: Image.Image,
    padding_ratio: float = 0.35,
    min_crop_size: int = 128,
    align: int = 8,
) -> tuple[int, int, int, int]:
    """
    Compute a context-padded bounding box around the non-zero mask region.

    Keeps small selections tightly framed (~2x mask size, min 128px) so the
    masked object occupies enough latent resolution when upscaled to 512px.
    """
    gray = mask.convert("L")
    bbox = gray.getbbox()
    if bbox is None:
        raise ValueError("Selection mask is empty; paint or draw a region first.")

    img_w, img_h = gray.size
    x0, y0, x1, y1 = bbox
    mask_w = x1 - x0
    mask_h = y1 - y0

    eff_pad = max(0.45, padding_ratio)
    pad_x = max(24, int(round(mask_w * eff_pad)))
    pad_y = max(24, int(round(mask_h * eff_pad)))

    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0

    target_w = max(mask_w + 2 * pad_x, min(min_crop_size, img_w))
    target_h = max(mask_h + 2 * pad_y, min(min_crop_size, img_h))

    # Keep crop reasonably balanced in aspect ratio for diffusion context
    max_side = max(target_w, target_h)
    if target_w < max_side * 0.65:
        target_w = int(round(max_side * 0.65))
    if target_h < max_side * 0.65:
        target_h = int(round(max_side * 0.65))

    target_w = min(img_w, align_dim(int(target_w), align))
    target_h = min(img_h, align_dim(int(target_h), align))

    # Ensure multiple of align <= image dimension
    if img_w >= align:
        target_w = max(align, (target_w // align) * align)
    if img_h >= align:
        target_h = max(align, (target_h // align) * align)

    left = int(round(cx - target_w / 2.0))
    top = int(round(cy - target_h / 2.0))

    left = max(0, min(left, img_w - target_w))
    top = max(0, min(top, img_h - target_h))

    return (left, top, left + target_w, top + target_h)


def compute_inference_size(
    crop_w: int,
    crop_h: int,
    target_max: int = 576,
    base_min: int = 512,
    align: int = 8,
) -> tuple[int, int]:
    """
    Choose diffusion inference dimensions preserving crop aspect ratio.

    Tuned for 6GB VRAM (SD 1.5 inpainting): keeps dimensions between 512 and 576
    for fast GPU execution and native SD 1.5 sharpness without PCIe RAM spill.
    """
    if crop_w <= 0 or crop_h <= 0:
        raise ValueError("Crop dimensions must be positive.")

    longest = max(crop_w, crop_h)
    shortest = min(crop_w, crop_h)

    if longest > target_max:
        scale = target_max / float(longest)
    elif shortest < base_min:
        scale = min(base_min / float(shortest), target_max / float(longest))
    else:
        scale = 1.0

    inf_w = max(align, ((int(round(crop_w * scale)) + align // 2) // align) * align)
    inf_h = max(align, ((int(round(crop_h * scale)) + align // 2) // align) * align)

    # Enforce hard cap at target_max
    inf_w = min(target_max, inf_w)
    inf_h = min(target_max, inf_h)
    inf_w = max(align, (inf_w // align) * align)
    inf_h = max(align, (inf_h // align) * align)
    return inf_w, inf_h


def feather_alpha(mask_crop: Image.Image, feather_px: int = 12) -> Image.Image:
    """
    Create an inward-feathered alpha mask strictly bounded to `mask_crop > 0`.

    Uses a C1 Hermite smoothstep on the Euclidean distance transform so
    pixels immediately inside the mask start smoothly from 0 with zero
    derivative step, thin 1-3px strokes stay visible, and `mask_crop == 0`
    remains strictly 0.
    """
    gray = mask_crop.convert("L")
    orig_arr = np.asarray(gray, dtype=np.float32) / 255.0

    if feather_px <= 0:
        return Image.fromarray((orig_arr * 255.0).clip(0, 255).astype(np.uint8), mode="L")

    inside = orig_arr > 0.0
    if not np.any(inside):
        return Image.new("L", gray.size, 0)

    dist = distance_transform_edt(inside).astype(np.float32)
    max_dist = float(dist.max())

    if max_dist < 2.0:
        # Thin 1-3px brush stroke fallback: preserve visibility while clamping strictly to mask > 0
        alpha = np.where(inside, orig_arr, 0.0)
    else:
        t = np.clip((dist - 1.0) / max(1.0, float(feather_px)), 0.0, 1.0)
        smooth = t * t * (3.0 - 2.0 * t)
        alpha = np.where(inside, smooth * orig_arr, 0.0)

    return Image.fromarray((alpha * 255.0).clip(0, 255).astype(np.uint8), mode="L")


def composite_patch(
    original: Image.Image,
    generated_crop: Image.Image,
    mask: Image.Image,
    crop_box: tuple[int, int, int, int],
    feather_px: int = 12,
) -> Image.Image:
    """
    Composite `generated_crop` onto `original` strictly within `mask` inside `crop_box`.

    Every pixel outside the non-zero mask stays bit-for-bit identical to `original`.
    """
    orig_rgb = original.convert("RGB")
    left, top, right, bottom = crop_box
    crop_w = right - left
    crop_h = bottom - top

    resized_gen = generated_crop.convert("RGB").resize((crop_w, crop_h), Image.Resampling.LANCZOS)
    mask_crop = mask.convert("L").crop(crop_box)
    scaled_feather = (
        0
        if feather_px <= 0
        else max(feather_px, int(round(feather_px * max(1.0, max(crop_w, crop_h) / 640.0))))
    )
    alpha = feather_alpha(mask_crop, feather_px=scaled_feather)

    orig_crop = orig_rgb.crop(crop_box)
    if min(crop_w, crop_h) >= 64 and scaled_feather > 0:
        blended_crop = multiband_laplacian_blend(resized_gen, orig_crop, alpha, levels=4)
    else:
        blended_crop = Image.composite(resized_gen, orig_crop, alpha)

    result = orig_rgb.copy()
    result.paste(blended_crop, (left, top))
    return result


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert float32 RGB [0..255] array (H, W, 3) to CIE LAB."""
    srgb = np.clip(rgb / 255.0, 0.0, 1.0)
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)

    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    l_ch = 116.0 * fy - 16.0
    a_ch = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([l_ch, a_ch, b_ch], axis=-1)


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE LAB array (H, W, 3) back to float32 RGB [0..255]."""
    l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (l_ch + 16.0) / 116.0
    fx = a_ch / 500.0 + fy
    fz = fy - b_ch / 200.0

    def _finv(t: np.ndarray) -> np.ndarray:
        return np.where(t > 0.206893, t ** 3, (t - 16.0 / 116.0) / 7.787)

    x = _finv(fx) * 0.95047
    y = _finv(fy) * 1.00000
    z = _finv(fz) * 1.08883

    r_lin = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b_lin = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    lin = np.clip(np.stack([r_lin, g_lin, b_lin], axis=-1), 0.0, 1.0)

    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return np.clip(srgb * 255.0, 0.0, 255.0)


def harmonize_stamp_color(
    stamp_rgba: Image.Image,
    target_crop: Image.Image,
    context_mask_crop: Image.Image,
    strength: float = 0.55,
) -> Image.Image:
    """
    Frequency-separated CIE LAB illumination & color-temperature harmonization.

    Splits L into low-frequency illumination (matched gently against the local
    background illumination field) and high-frequency identity/skin/clothing
    detail (`L_high`, preserved 100% untouched), while applying a conservative
    (a, b) white-balance shift.
    """
    if strength <= 0.0:
        return stamp_rgba

    rgba = np.asarray(stamp_rgba.convert("RGBA"), dtype=np.float32)
    alpha = rgba[..., 3]
    fg_mask = alpha > 15
    if not np.any(fg_mask):
        return stamp_rgba

    tgt_rgb = np.asarray(target_crop.convert("RGB"), dtype=np.float32)
    mask_l = context_mask_crop.convert("L")
    ctx_arr = np.asarray(mask_l, dtype=np.uint8)

    # Prefer the immediate surrounding border ring (within ~28px outside mask)
    ring_outer = np.asarray(mask_l.filter(ImageFilter.MaxFilter(size=57)), dtype=np.uint8)
    ring_inner = np.asarray(mask_l.filter(ImageFilter.MaxFilter(size=7)), dtype=np.uint8)
    bg_ring = (ring_outer > 20) & (ring_inner == 0)
    if np.sum(bg_ring) < 64:
        bg_ring = ctx_arr == 0
    if np.sum(bg_ring) < 64:
        bg_ring = np.ones(tgt_rgb.shape[:2], dtype=bool)

    src_lab = _rgb_to_lab(rgba[..., :3])
    tgt_lab = _rgb_to_lab(tgt_rgb)

    src_L = src_lab[..., 0]
    L_low = cv2.GaussianBlur(src_L, (0, 0), sigmaX=12.0, borderType=cv2.BORDER_REFLECT_101)
    L_high = src_L - L_low

    bg_weight = bg_ring.astype(np.float32)
    bg_L = tgt_lab[..., 0]
    bg_mean_L = float(bg_L[bg_ring].mean())
    num_L = cv2.GaussianBlur(bg_L * bg_weight, (0, 0), sigmaX=24.0, borderType=cv2.BORDER_REFLECT_101)
    den_L = cv2.GaussianBlur(bg_weight, (0, 0), sigmaX=24.0, borderType=cv2.BORDER_REFLECT_101)
    local_bg_L = np.where(den_L > 1e-4, num_L / np.maximum(den_L, 1e-4), bg_mean_L)

    src_L_fg = src_L[fg_mask]
    src_mean_L = float(src_L_fg.mean())
    src_std_L = max(float(src_L_fg.std()), 4.0)
    bg_std_L = max(float(bg_L[bg_ring].std()), 4.0)
    scale_L = float(np.clip(bg_std_L / src_std_L, 0.85, 1.15))

    target_base_L = 0.55 * bg_mean_L + 0.45 * local_bg_L
    L_low_matched = ((L_low - src_mean_L) * scale_L) + target_base_L
    delta_L = np.clip(L_low_matched - L_low, -14.0, 14.0)
    L_matched = np.clip(L_low + delta_L + L_high, 0.0, 100.0)

    src_ab = src_lab[..., 1:]
    bg_ab = tgt_lab[..., 1:]
    src_ab_fg = src_ab[fg_mask]
    bg_ab_ring = bg_ab[bg_ring]
    src_mean_ab = src_ab_fg.mean(axis=0)
    src_std_ab = np.maximum(src_ab_fg.std(axis=0), np.array([2.5, 2.5], dtype=np.float32))
    bg_mean_ab = bg_ab_ring.mean(axis=0)
    bg_std_ab = np.maximum(bg_ab_ring.std(axis=0), np.array([2.5, 2.5], dtype=np.float32))

    scale_ab = np.clip(bg_std_ab / src_std_ab, 0.88, 1.12)
    delta_ab_shift = np.clip(bg_mean_ab - src_mean_ab, -14.0, 14.0) * 0.65
    ab_matched = ((src_ab - src_mean_ab) * scale_ab) + src_mean_ab + delta_ab_shift

    l_strength = strength * 0.55
    active_2d = alpha > 0.0
    blended_L = np.where(active_2d, src_L * (1.0 - l_strength) + L_matched * l_strength, src_L)
    blended_ab = np.where(
        active_2d[..., None],
        src_ab * (1.0 - strength) + ab_matched * strength,
        src_ab,
    )
    blended_lab = np.dstack([blended_L, blended_ab])
    active = active_2d[..., None]
    matched_rgb = _lab_to_rgb(blended_lab)
    rgba[..., :3] = np.where(active, matched_rgb, rgba[..., :3])
    return Image.fromarray(np.clip(rgba, 0, 255).astype(np.uint8), mode="RGBA")


def _gaussian_downsample(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    nh, nw = max(1, h // 2), max(1, w // 2)
    blurred = cv2.GaussianBlur(
        arr.astype(np.float32), (0, 0), sigmaX=1.0, borderType=cv2.BORDER_REFLECT_101
    )
    return cv2.resize(blurred, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def _upsample(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    up = cv2.resize(
        arr.astype(np.float32), (target_w, target_h), interpolation=cv2.INTER_LINEAR
    )
    return cv2.GaussianBlur(
        up, (0, 0), sigmaX=0.7, borderType=cv2.BORDER_REFLECT_101
    ).astype(np.float32)


def multiband_laplacian_blend(
    fg_rgb: Image.Image,
    bg_rgb: Image.Image,
    alpha_l: Image.Image,
    levels: int = 4,
) -> Image.Image:
    """
    Seamless multi-frequency pyramid blending: smoothly harmonizes low-frequency
    lighting and skin tone across borders while preserving sharp fine textures.
    """
    fg = np.asarray(fg_rgb.convert("RGB"), dtype=np.float32)
    bg = np.asarray(bg_rgb.convert("RGB"), dtype=np.float32)
    alpha = np.asarray(alpha_l.convert("L"), dtype=np.float32)

    if min(fg.shape[0], fg.shape[1]) < 32 or levels <= 1:
        a = (alpha / 255.0)[..., None]
        out = fg * a + bg * (1.0 - a)
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

    max_levels = min(levels, int(np.floor(np.log2(min(fg.shape[0], fg.shape[1])))) - 2)
    max_levels = max(2, max_levels)

    g_fg = [fg]
    g_bg = [bg]
    g_a = [alpha]
    for _ in range(max_levels - 1):
        g_fg.append(_gaussian_downsample(g_fg[-1]))
        g_bg.append(_gaussian_downsample(g_bg[-1]))
        g_a.append(_gaussian_downsample(g_a[-1]))

    l_fg = []
    l_bg = []
    for i in range(max_levels - 1):
        h, w = g_fg[i].shape[:2]
        l_fg.append(g_fg[i] - _upsample(g_fg[i + 1], h, w))
        l_bg.append(g_bg[i] - _upsample(g_bg[i + 1], h, w))
    l_fg.append(g_fg[-1])
    l_bg.append(g_bg[-1])

    blended_pyr = []
    for i in range(max_levels):
        a_norm = (g_a[i] / 255.0)[..., None]
        blended_pyr.append(l_fg[i] * a_norm + l_bg[i] * (1.0 - a_norm))

    recon = blended_pyr[-1]
    for i in range(max_levels - 2, -1, -1):
        h, w = blended_pyr[i].shape[:2]
        recon = _upsample(recon, h, w) + blended_pyr[i]

    # Strictly preserve original background where alpha == 0
    hard_zero = alpha <= 0.5
    recon[hard_zero] = bg[hard_zero]
    return Image.fromarray(np.clip(recon, 0, 255).astype(np.uint8), mode="RGB")


def prepare_stamp_composite(
    target_img: Image.Image,
    stamp_rgba: Image.Image,
    x: float,
    y: float,
    width: float,
    height: float,
    rotation_deg: float = 0.0,
    target_mask: Image.Image | None = None,
    clip_to_target_mask: bool = True,
    color_match_strength: float = 0.55,
    feather_px: int = 16,
    shadow_expand_px: int = 6,
) -> tuple[Image.Image, Image.Image]:
    """
    Place `stamp_rgba` onto `target_img` with CIE LAB ring color harmonization
    and multi-band Laplacian pyramid blending strictly bounded to the target region.

    Returns (seamless_composited_rgb, synthesis_mask_l).
    """
    tgt_rgb = target_img.convert("RGB")
    tgt_w, tgt_h = tgt_rgb.size

    w = max(8, int(round(width)))
    h = max(8, int(round(height)))
    placed = stamp_rgba.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)

    if abs(rotation_deg) > 0.01:
        placed = placed.rotate(-rotation_deg, resample=Image.Resampling.BICUBIC, expand=True)

    cx = x + w / 2.0
    cy = y + h / 2.0
    paste_x = int(round(cx - placed.width / 2.0))
    paste_y = int(round(cy - placed.height / 2.0))

    stamp_canvas = Image.new("RGBA", (tgt_w, tgt_h), (0, 0, 0, 0))
    stamp_canvas.paste(placed, (paste_x, paste_y), placed)
    stamp_alpha = stamp_canvas.getchannel("A")

    has_target_mask = target_mask is not None and target_mask.convert("L").getbbox() is not None

    if has_target_mask and target_mask is not None:
        tgt_mask_l = target_mask.convert("L")
        if tgt_mask_l.size != (tgt_w, tgt_h):
            tgt_mask_l = tgt_mask_l.resize((tgt_w, tgt_h), Image.Resampling.BILINEAR)

        if clip_to_target_mask:
            effective_alpha = Image.fromarray(
                np.minimum(np.asarray(stamp_alpha), np.asarray(tgt_mask_l)), mode="L"
            )
            synthesis_mask = tgt_mask_l
        else:
            effective_alpha = stamp_alpha
            expanded_stamp = (
                prepare_mask(stamp_alpha, expand_px=shadow_expand_px)
                if shadow_expand_px > 0
                else stamp_alpha
            )
            synthesis_mask = ImageChops.lighter(expanded_stamp, tgt_mask_l)
    else:
        effective_alpha = stamp_alpha
        synthesis_mask = (
            prepare_mask(stamp_alpha, expand_px=shadow_expand_px)
            if shadow_expand_px > 0
            else stamp_alpha
        )

    if effective_alpha.getbbox() is None or synthesis_mask.getbbox() is None:
        raise ValueError("Target synthesis region is empty; place the stamp inside the canvas/mask.")

    bbox = synthesis_mask.getbbox()
    assert bbox is not None
    pad = 72
    crop_box = (
        max(0, bbox[0] - pad),
        max(0, bbox[1] - pad),
        min(tgt_w, bbox[2] + pad),
        min(tgt_h, bbox[3] + pad),
    )

    stamp_crop = stamp_canvas.crop(crop_box)
    eff_alpha_crop = effective_alpha.crop(crop_box)
    stamp_crop.putalpha(eff_alpha_crop)

    harmonized_crop = harmonize_stamp_color(
        stamp_crop,
        tgt_rgb.crop(crop_box),
        eff_alpha_crop,
        strength=color_match_strength,
    )

    # Create full-RGB foreground crop (with matched stamp over target pixels) + feathered alpha
    tgt_crop = tgt_rgb.crop(crop_box)
    if shadow_expand_px > 0:
        syn_crop_arr = np.asarray(synthesis_mask.crop(crop_box), dtype=np.uint8) > 0
        eff_norm = np.asarray(eff_alpha_crop, dtype=np.float32) / 255.0
        dy = max(2, int(shadow_expand_px) // 2)
        shifted = np.zeros_like(eff_norm)
        if dy < eff_norm.shape[0]:
            shifted[dy:, :] = eff_norm[:-dy, :]
        else:
            shifted[:] = eff_norm
        ao_sigma = max(2.0, float(shadow_expand_px) * 0.6)
        ao_blur = cv2.GaussianBlur(
            shifted, (0, 0), sigmaX=ao_sigma, borderType=cv2.BORDER_CONSTANT
        )
        shadow_ring = np.clip(ao_blur - eff_norm * 0.75, 0.0, 1.0)
        shadow_weight = np.where(syn_crop_arr, shadow_ring * 0.22, 0.0)
        tgt_arr = np.asarray(tgt_crop, dtype=np.float32)
        tgt_shadowed = np.where(
            syn_crop_arr[..., None],
            tgt_arr * (1.0 - shadow_weight[..., None]),
            tgt_arr,
        )
        tgt_crop = Image.fromarray(np.clip(tgt_shadowed, 0, 255).astype(np.uint8), mode="RGB")

    fg_crop = Image.alpha_composite(tgt_crop.convert("RGBA"), harmonized_crop).convert("RGB")
    eff_bbox = eff_alpha_crop.getbbox()
    eff_min_side = (
        min(eff_bbox[2] - eff_bbox[0], eff_bbox[3] - eff_bbox[1]) if eff_bbox else 64
    )
    adaptive_feather = min(feather_px, max(4, eff_min_side // 5))
    blend_alpha = feather_alpha(eff_alpha_crop, feather_px=adaptive_feather)
    pyr_levels = 3 if eff_min_side < 96 else 4
    blended_crop = multiband_laplacian_blend(fg_crop, tgt_crop, blend_alpha, levels=pyr_levels)

    pre_composited = tgt_rgb.copy()
    pre_composited.paste(blended_crop, (crop_box[0], crop_box[1]))
    return enforce_mask_preservation(tgt_rgb, pre_composited, synthesis_mask), synthesis_mask


def build_edge_band_mask(
    mask_l: Image.Image,
    edge_band_px: int = 8,
) -> tuple[Image.Image, Image.Image]:
    """
    Build a narrow inward edge-band binary mask and smooth bell-shaped alpha mask.

    Both outputs are strictly 0 outside `mask_l > 0` AND strictly 0 in the
    interior foreground (`dist > eff_band`), isolating LaMa seam cleanup to the
    perimeter transition band only.
    """
    gray = mask_l.convert("L")
    mask_arr = np.asarray(gray, dtype=np.uint8) > 0
    if not np.any(mask_arr):
        empty = Image.new("L", gray.size, 0)
        return empty, empty.copy()

    dist = distance_transform_edt(mask_arr).astype(np.float32)
    max_dist = float(dist.max())
    if max_dist < 2.0:
        empty = Image.new("L", gray.size, 0)
        return empty, empty.copy()

    eff_band = min(max(2, int(edge_band_px)), max(2, int(max_dist * 0.35)))
    band = (dist > 0.0) & (dist <= float(eff_band))
    if not np.any(band):
        empty = Image.new("L", gray.size, 0)
        return empty, empty.copy()

    band_binary_arr = np.where(band, 255, 0).astype(np.uint8)
    bell = np.where(band, np.sin(np.pi * (dist / float(eff_band))), 0.0)
    band_alpha_arr = np.where(band, np.clip(bell * 255.0, 0.0, 255.0), 0.0).astype(np.uint8)
    return (
        Image.fromarray(band_binary_arr, mode="L"),
        Image.fromarray(band_alpha_arr, mode="L"),
    )


def enforce_mask_preservation(
    target_img: Image.Image,
    candidate_img: Image.Image,
    mask_l: Image.Image,
) -> Image.Image:
    """Guarantee bit-for-bit preservation of `target_img` everywhere `mask_l == 0`."""
    tgt_rgb = target_img.convert("RGB")
    cand_rgb = candidate_img.convert("RGB")
    if cand_rgb.size != tgt_rgb.size:
        cand_rgb = cand_rgb.resize(tgt_rgb.size, Image.Resampling.LANCZOS)

    mask_norm = mask_l.convert("L")
    if mask_norm.size != tgt_rgb.size:
        mask_norm = mask_norm.resize(tgt_rgb.size, Image.Resampling.BILINEAR)

    tgt_arr = np.asarray(tgt_rgb, dtype=np.uint8)
    cand_arr = np.asarray(cand_rgb, dtype=np.uint8)
    mask_arr = np.asarray(mask_norm, dtype=np.uint8) > 0
    out_arr = np.where(mask_arr[..., None], cand_arr, tgt_arr)
    return Image.fromarray(out_arr, mode="RGB")


def harmonize_blended_lighting_and_color(
    target_img: Image.Image,
    blended_img: Image.Image,
    mask_l: Image.Image,
    strength: float = 0.35,
) -> Image.Image:
    """
    Harmonize low-frequency illumination and color temperature of `blended_img`
    inside `mask_l > 0` relative to the surrounding ring in `target_img`,
    keeping high-frequency foreground texture and exterior background untouched.
    """
    tgt_rgb = target_img.convert("RGB")
    bld_rgb = blended_img.convert("RGB")
    if bld_rgb.size != tgt_rgb.size:
        bld_rgb = bld_rgb.resize(tgt_rgb.size, Image.Resampling.LANCZOS)

    mask_norm = mask_l.convert("L")
    if mask_norm.size != tgt_rgb.size:
        mask_norm = mask_norm.resize(tgt_rgb.size, Image.Resampling.BILINEAR)

    bbox = mask_norm.getbbox()
    if bbox is None or strength <= 0.0:
        return enforce_mask_preservation(tgt_rgb, bld_rgb, mask_norm)

    pad = 64
    w, h = tgt_rgb.size
    crop_box = (
        max(0, bbox[0] - pad),
        max(0, bbox[1] - pad),
        min(w, bbox[2] + pad),
        min(h, bbox[3] + pad),
    )

    tgt_crop = tgt_rgb.crop(crop_box)
    bld_crop = bld_rgb.crop(crop_box)
    mask_crop = mask_norm.crop(crop_box)

    bld_rgba = bld_crop.convert("RGBA")
    bld_rgba.putalpha(mask_crop)
    harmonized_rgba = harmonize_stamp_color(bld_rgba, tgt_crop, mask_crop, strength=strength)

    harm_rgb_arr = np.asarray(harmonized_rgba.convert("RGB"), dtype=np.uint8)
    tgt_crop_arr = np.asarray(tgt_crop, dtype=np.uint8)
    mask_crop_arr = np.asarray(mask_crop, dtype=np.uint8) > 0
    comp_crop = Image.fromarray(
        np.where(mask_crop_arr[..., None], harm_rgb_arr, tgt_crop_arr), mode="RGB"
    )

    out_img = tgt_rgb.copy()
    out_img.paste(comp_crop, (crop_box[0], crop_box[1]))
    return enforce_mask_preservation(tgt_rgb, out_img, mask_norm)
