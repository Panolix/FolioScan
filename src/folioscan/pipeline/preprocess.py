"""Page flattening, edge detection, perspective correction, crop and deskew."""

from __future__ import annotations

import json
import os
import re
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .. import db, gpu, settings
from ..jobs import JobCancelled, JobContext
from ..maintenance import cleanup_intermediates
from ..provenance import (
    checkpoint,
    curl_enabled,
    file_hash,
    is_reference_page,
    prep_key,
    project_for_job,
    read_json,
    reference_hash,
    reference_path,
    require_current_import,
    save_manifest_safe,
    write_json,
)
from .calibration import (
    geometry_path,
    import_provenance_flags,
    page_reference,
    reference_covers_page,
    reference_wb_gains,
)
from .dewarp import dewarp_page
from .glare import detect_glare_plan, deveil_linear_rgb, normalize_ink_black_guarded
from .import_images import make_thumb_from_image
from .orientation import apply_rotation, detect_rotation, release_orientation_engine
from .page_boundary import warp_boundary_image
from .page_geometry import (
    find_page_boundary,
    find_page_quad as find_page_quad,
    normalize_quad_fraction,
    order_points,
    single_page_aspect,
)
from .smart_dewarp import neural_dewarp_page, smart_dewarp_page
from .syntheticdoc import syntheticdoc_dewarp_page
from .spread import (
    _quad_angles_ok,
    bright_page_box,
    crop_box,
    warp_spread_page,
)


def read_bgr(path: Path, frame_index: int | None = None) -> np.ndarray:
    with Image.open(path) as img:
        if frame_index is not None:
            img.seek(int(frame_index))
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        arr = np.array(rgb)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def apply_flatfield(
    page: np.ndarray, reference: np.ndarray, strength: float = 0.85
) -> np.ndarray:
    """Correct uneven light and colour cast using a blank white reference frame."""
    h, w = page.shape[:2]
    ref_h, ref_w = reference.shape[:2]
    # Compute the low-pass illumination map on a downscaled view (sigma >= 30 px
    # at full res is unaffected by downscaling to 1200 px) to cut RAM and CPU.
    scale = min(1.0, 1200.0 / max(h, w))
    sw = max(1, round(w * scale))
    sh = max(1, round(h * scale))
    ref_small = cv2.resize(
        reference,
        (sw, sh),
        interpolation=(cv2.INTER_LINEAR if sw > ref_w or sh > ref_h else cv2.INTER_AREA),
    ).astype(np.float32)
    # Ignore the dark stand around the sheet. A normalized blur prevents that
    # surround from bleeding into the paper's illumination map at its edges.
    gray = cv2.cvtColor(ref_small, cv2.COLOR_BGR2GRAY)
    paper = gray >= max(5.0, float(np.percentile(gray, 90)) * 0.5)
    if int(paper.sum()) < max(10, round(100 * scale * scale)):
        raise ValueError("White-sheet reference is too dark to measure the light")
    weights = paper.astype(np.float32)
    sigma = max(2.0, max(30.0, min(h, w) / 18.0) * scale)
    weight_blur = cv2.GaussianBlur(weights, (0, 0), sigmaX=sigma, sigmaY=sigma)
    ref_blur = cv2.GaussianBlur(
        ref_small * weights[..., None], (0, 0), sigmaX=sigma, sigmaY=sigma
    )
    ref_blur /= np.maximum(weight_blur[..., None], 0.001)
    # A shared neutral target corrects the sheet's colour cast as well as
    # vignetting. Per-channel targets would preserve the original colour cast.
    target = float(ref_small[paper].mean())
    ratio_small = np.clip(target / np.maximum(ref_blur, 1.0), 0.5, 2.0)
    # Smooth transition outside the white sheet instead of a hard step seam.
    alpha = np.clip((weight_blur - 0.05) / 0.15, 0.0, 1.0)[..., None]
    ratio_small = (1.0 + (ratio_small - 1.0) * alpha).astype(np.float32)
    ratio = (
        cv2.resize(ratio_small, (w, h), interpolation=cv2.INTER_LINEAR)
        if (sw != w or sh != h)
        else ratio_small
    )
    page_f = page.astype(np.float32)
    blended = page_f * (1.0 + (ratio - 1.0) * float(strength))
    return np.clip(_soft_highlight_shoulder(blended), 0, 255).astype(np.uint8)


def auto_white_balance(image: np.ndarray) -> np.ndarray:
    """Neutralize a mild paper colour cast without touching page layout.

    Bright, low-saturation pixels are assumed to be neutral paper; their
    per-channel means define the white point with bounded channel gains.
    Coloured covers/pastel pages with no neutral bright pixels are left
    untouched instead of being shifted toward gray.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    threshold = float(np.percentile(gray, 85))
    bright = gray >= threshold
    if int(bright.sum()) < 100:
        return image
    saturation = hsv[..., 1].astype(np.float32)
    # Only neutral bright pixels may define the paper white point. Coloured
    # covers/worksheets and full-bleed pastel artwork are left untouched rather
    # than neutralized toward gray; strong casts are bounded by the gain clamp.
    mask = bright & (saturation <= 45.0)
    if int(mask.sum()) < 100:
        return image
    means = np.array(
        [float(image[..., channel][mask].mean()) for channel in range(3)],
        dtype=np.float32,
    )
    target = float(means.mean())
    gains = np.clip(target / np.maximum(means, 1.0), 0.75, 1.35)
    corrected = image.astype(np.float32) * gains.reshape(1, 1, 3)
    return np.clip(corrected, 0, 255).astype(np.uint8)


_LEVEL_HIGHLIGHT_KNEE = 245.0
_LEVEL_HIGHLIGHT_CEILING = 255.0


def _build_lighting_luts() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    y = np.arange(256, dtype=np.float32)
    ty = np.clip((y - 28.0) / 85.0, 0.0, 1.0)
    ty_u8 = np.rint(ty * ty * (3.0 - 2.0 * ty) * 255.0).astype(np.uint8).reshape(1, 256)
    s = np.arange(256, dtype=np.float32) / 255.0
    ts = np.clip((s - 0.14) / 0.20, 0.0, 1.0)
    ts_u8 = np.rint(ts * ts * (3.0 - 2.0 * ts) * 255.0).astype(np.uint8).reshape(1, 256)
    knee = _LEVEL_HIGHLIGHT_KNEE
    span = max(_LEVEL_HIGHLIGHT_CEILING - knee, 1.0)
    v = np.arange(256, dtype=np.float32)
    mapped = np.where(
        v > knee,
        knee + span * (1.0 - np.exp(-(v - knee) / span)),
        v,
    )
    knee_u8 = np.clip(np.floor(mapped), 0.0, 254.0).astype(np.uint8).reshape(1, 256)
    hv = v * 2.0
    hm = np.where(
        hv > knee,
        knee + span * (1.0 - np.exp(-(hv - knee) / span)),
        hv,
    )
    knee_half_u8 = np.clip(np.floor(hm), 0.0, 254.0).astype(np.uint8).reshape(1, 256)
    return ty_u8, ts_u8, knee_u8, knee_half_u8


_INK_TAPER_Y_LUT, _INK_TAPER_S_LUT, _KNEE_U8_LUT, _KNEE_HALF_U8_LUT = (
    _build_lighting_luts()
)


def _soft_highlight_shoulder(
    scaled: np.ndarray,
    threshold: float = _LEVEL_HIGHLIGHT_KNEE,
    ceiling: float = _LEVEL_HIGHLIGHT_CEILING,
) -> np.ndarray:
    """Compress bright values with a C1 soft knee instead of hard clipping.

    Luminance at or below ``threshold`` is unchanged; above it, values roll off
    smoothly toward ``ceiling`` while preserving hue/channel ratios. This keeps
    paper bright (~236-242) but retains highlight detail in bright photos and
    white backgrounds instead of clipping them to 255 after leveling gain.
    """
    if scaled.dtype != np.float32:
        scaled = scaled.astype(np.float32)
    luminance = 0.114 * scaled[..., 0] + 0.587 * scaled[..., 1] + 0.299 * scaled[..., 2]
    over = luminance > threshold
    if np.any(over):
        span = max(float(ceiling) - float(threshold), 1.0)
        values = luminance[over]
        mapped = threshold + span * (1.0 - np.exp(-(values - threshold) / span))
        factor = mapped / np.maximum(values, 1e-3)
        scaled[over] *= factor[:, None]
    return scaled


def level_page_lighting(
    image: np.ndarray,
    *,
    side: str = "single",
    strength: float = 0.75,
    target_white: float = 252.0,
    neutralize_cast: float = 0.70,
) -> np.ndarray:
    """Soft flatbed lighting leveling + 1D inner-spine shadow recovery without artwork halos.

    Bright values use a luminance soft-knee shoulder so leveled paper stays
    bright while bright photos/white backgrounds retain highlight detail
    instead of clipping after the illumination gain.
    """
    h, w = image.shape[:2]
    if min(h, w) < 32:
        return image
    scale = min(1.0, 900.0 / max(h, w))
    sw, sh = max(32, round(w * scale)), max(32, round(h * scale))
    small_bgr = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
    small = small_bgr.astype(np.float32)

    hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[..., 1].astype(np.float32)
    val = hsv[..., 2].astype(np.float32)

    local_max = cv2.dilate(val, np.ones((21, 21), np.uint8))
    # Keep pastel table headers and shaded callout boxes out of the paper
    # estimate so leveling does not whiten intentional shading.
    sat_thresh = min(28.0, max(18.0, float(np.percentile(sat, 55)) * 1.4))
    paper = (val >= np.maximum(85.0, local_max * 0.80)) & (sat <= sat_thresh)
    if int(paper.sum()) < sw * sh * 0.05:
        paper = val >= np.percentile(val, 75)

    gw, gh = 24, 32
    cell_x = np.linspace(0, sw, gw + 1, dtype=int)
    cell_y = np.linspace(0, sh, gh + 1, dtype=int)
    grid_rgb = np.zeros((gh, gw, 3), dtype=np.float32)
    grid_w = np.zeros((gh, gw), dtype=np.float32)
    for iy in range(gh):
        y0, y1 = cell_y[iy], cell_y[iy + 1]
        for ix in range(gw):
            x0, x1 = cell_x[ix], cell_x[ix + 1]
            mask = paper[y0:y1, x0:x1]
            if int(mask.sum()) >= 12:
                pts = small[y0:y1, x0:x1][mask]
                n = pts.shape[0]
                pos = 0.88 * (n - 1)
                lo = int(pos)
                hi = min(n - 1, lo + 1)
                frac = pos - lo
                part = np.partition(pts, (lo, hi), axis=0)
                grid_rgb[iy, ix] = part[lo] * (1.0 - frac) + part[hi] * frac
                grid_w[iy, ix] = 1.0

    if int(grid_w.sum()) == 0:
        return image

    sigma_g = 2.5
    w_blur = cv2.GaussianBlur(grid_w, (0, 0), sigmaX=sigma_g, sigmaY=sigma_g)
    rgb_blur = cv2.GaussianBlur(
        grid_rgb * grid_w[..., None], (0, 0), sigmaX=sigma_g, sigmaY=sigma_g
    )
    bg_grid = rgb_blur / np.maximum(w_blur[..., None], 1e-4)
    bg_grid = cv2.GaussianBlur(bg_grid, (0, 0), sigmaX=1.2, sigmaY=1.2)
    bg_small = cv2.resize(bg_grid, (sw, sh), interpolation=cv2.INTER_CUBIC)

    # 1D horizontal illumination recovery strictly near the narrow inner spine edge
    # so binding shadows brighten smoothly without altering center paper or creating photo halos.
    gutter_cols = max(8, int(round(sw * 0.12)))
    col_indices: list[int] = []
    if side in ("left", "single"):
        col_indices.extend(range(max(0, sw - gutter_cols), sw))
    if side in ("right", "single"):
        col_indices.extend(range(0, min(sw, gutter_cols)))
    if col_indices:
        col_rgb = np.full((sw, 3), np.nan, dtype=np.float32)
        for cx in col_indices:
            col_paper = paper[:, cx]
            if int(col_paper.sum()) >= max(16, int(sh * 0.08)):
                col_rgb[cx] = np.percentile(small[col_paper, cx], 88, axis=0)
        valid = np.flatnonzero(np.isfinite(col_rgb[:, 0]))
        if len(valid) >= 4:
            smooth_1d = np.zeros((sw, 3), dtype=np.float32)
            for ch in range(3):
                interp_vals = np.interp(
                    np.arange(sw, dtype=np.float32),
                    valid.astype(np.float32),
                    col_rgb[valid, ch],
                )
                smooth_1d[:, ch] = cv2.GaussianBlur(
                    interp_vals.reshape(1, -1), (0, 0), sigmaX=max(2.0, sw * 0.008)
                ).ravel()
            for cx in col_indices:
                dist = (sw - 1 - cx) if (side == "left" or cx >= sw // 2) else cx
                blend_1d = max(0.0, 1.0 - dist / max(1.0, float(gutter_cols)))
                target_col = np.minimum(bg_small[:, cx, :], smooth_1d[None, cx, :])
                bg_small[:, cx, :] = (
                    bg_small[:, cx, :] * (1.0 - blend_1d) + target_col * blend_1d
                )

    # Combine illumination target, cast neutralization, and strength on the
    # small grid so only a single full-resolution resize is needed.
    bg_luma = bg_small.mean(axis=2, keepdims=True)
    target_rgb = target_white * (
        neutralize_cast + (1.0 - neutralize_cast) * (bg_small / np.maximum(bg_luma, 1.0))
    )
    gain_cap = 1.48 + max(0.0, float(strength) - 0.75) * 1.4
    gain_small = np.clip(target_rgb / np.maximum(bg_small, 40.0), 0.88, gain_cap)
    blended_small = (1.0 - strength) + gain_small * strength

    # Pure-OpenCV SIMD full-res path: preserves the soft-knee highlight ceiling
    # (never hard-clips 255) and applies a saturation-gated ink-protecting taper
    # on dark neutral text using blk + w * (scaled - blk).
    gain_full = cv2.resize(blended_small, (w, h), interpolation=cv2.INTER_LINEAR)
    gray_u8 = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    t_y = cv2.LUT(gray_u8, _INK_TAPER_Y_LUT)
    b_ch, g_ch, r_ch = cv2.split(image)
    cmax = cv2.max(cv2.max(b_ch, g_ch), r_ch)
    cmin = cv2.min(cv2.min(b_ch, g_ch), r_ch)
    sat_u8 = cv2.divide(cv2.subtract(cmax, cmin), cv2.max(cmax, 1), scale=255.0)
    t_s = cv2.LUT(sat_u8, _INK_TAPER_S_LUT)
    w_u8 = cv2.max(t_y, t_s)
    half = cv2.multiply(image, gain_full, scale=0.5, dtype=cv2.CV_8U)
    scaled_u8 = cv2.LUT(half, _KNEE_HALF_U8_LUT)
    direct_u8 = cv2.LUT(cv2.multiply(image, gain_full, dtype=cv2.CV_8U), _KNEE_U8_LUT)
    over_mask = cv2.compare(half, 127, cv2.CMP_GT)
    cv2.copyTo(scaled_u8, over_mask, direct_u8)
    diff_pos = cv2.subtract(direct_u8, image)
    diff_neg = cv2.subtract(image, direct_u8)
    w_3 = cv2.merge((w_u8, w_u8, w_u8))
    add_pos = cv2.multiply(diff_pos, w_3, scale=1.0 / 255.0, dtype=cv2.CV_8U)
    sub_neg = cv2.multiply(diff_neg, w_3, scale=1.0 / 255.0, dtype=cv2.CV_8U)
    return cv2.subtract(cv2.add(image, add_pos), sub_neg)


def reduce_glare(
    image: np.ndarray, plan: dict[str, object] | None = None
) -> np.ndarray:
    """Compatibility wrapper for pre-leveling linear-light glare de-veiling.

    The production pipeline calls :func:`detect_glare_plan` and
    :func:`deveil_linear_rgb` directly before ``level_page_lighting``. This
    helper keeps the public entry point available for callers/tests that apply
    glare correction to an already prepared page.
    """
    if plan is None:
        plan = detect_glare_plan(image)
    return deveil_linear_rgb(image, plan)


def warp_page(image: np.ndarray, points: np.ndarray, margin: int = 12) -> np.ndarray:
    rect = order_points(points)
    tl, tr, br, bl = rect
    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_width = max(int(width_a), int(width_b))
    max_height = max(int(height_a), int(height_b))
    if max_width < 50 or max_height < 50:
        raise ValueError("Detected page is too small")
    destination = np.array(
        [
            [margin, margin],
            [max_width + margin, margin],
            [max_width + margin, max_height + margin],
            [margin, max_height + margin],
        ],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(rect, destination)
    return cv2.warpPerspective(
        image,
        matrix,
        (max_width + margin * 2, max_height + margin * 2),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def deskew(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Find the small rotation that aligns text/table rows by projection sharpness.

    Long Hough Canny segments missed ordinary body-text pages (line fragments
    are shorter than the old minLineLength) while latching onto diagonal
    diagram strokes. Small text-like ink components are instead rotated over a
    coarse-to-fine angle search and the angle producing the sharpest row
    projection is chosen.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    scale = min(1.0, 1200.0 / max(h, w))
    if scale < 0.99:
        gray = cv2.resize(
            gray,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    gh, gw = gray.shape[:2]
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.zeros(count, dtype=bool)
    for idx in range(1, count):
        x, y, bw, bh, area = stats[idx]
        if (
            2 <= bh <= max(12, gh * 0.08)
            and area >= 3
            and bw <= gw * 0.5
            and x >= 0
            and y >= 0
        ):
            keep[idx] = True
    ink = keep[labels].astype(np.uint8) * 255
    if int(ink.sum()) < 255 * 200:
        return image, 0.0
    ink_f = ink.astype(np.uint8)
    center = (gw / 2.0, gh / 2.0)

    def projection_sharpness(angle: float) -> float:
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            ink_f, matrix, (gw, gh), flags=cv2.INTER_LINEAR, borderValue=0
        )
        return float(np.var(rotated.sum(axis=1, dtype=np.int64)))

    coarse_scale = min(1.0, 700.0 / max(gh, gw))
    if coarse_scale < 0.99:
        cw, ch = max(1, round(gw * coarse_scale)), max(1, round(gh * coarse_scale))
        coarse_ink = cv2.resize(ink, (cw, ch), interpolation=cv2.INTER_AREA)
    else:
        cw, ch = gw, gh
        coarse_ink = ink
    coarse_center = (cw / 2.0, ch / 2.0)

    def coarse_sharpness(angle: float) -> float:
        matrix = cv2.getRotationMatrix2D(coarse_center, angle, 1.0)
        rotated = cv2.warpAffine(
            coarse_ink, matrix, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=0
        )
        return float(np.var(rotated.sum(axis=1)))

    coarse = np.arange(-6.0, 6.0 + 1e-6, 0.5)
    coarse_scores = [coarse_sharpness(float(a)) for a in coarse]
    best = float(coarse[int(np.argmax(coarse_scores))])
    fine = np.arange(best - 0.5, best + 0.5 + 1e-6, 0.1)
    fine_scores = [projection_sharpness(float(a)) for a in fine]
    best_index = int(np.argmax(fine_scores))
    best = float(fine[best_index])
    best_score = fine_scores[best_index]
    if abs(best) < 0.2:
        return image, 0.0
    # Confidence gate (ScanTailor-style): tiny score wins on level pages are
    # noise. Require a clear gain over 0 degrees and over angles >=2.5 deg away,
    # all evaluated at the same resolution so variance scales match.
    zero_score = projection_sharpness(0.0)
    far_candidates = [
        (score, float(angle))
        for angle, score in zip(coarse, coarse_scores)
        if abs(angle - best) >= 2.5
    ]
    far_score = (
        projection_sharpness(max(far_candidates, key=lambda pair: pair[0])[1])
        if far_candidates
        else 0.0
    )
    if best_score < max(zero_score * 1.05, far_score * 1.35):
        return image, 0.0
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), best, 1.0)
    rotated = cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return rotated, best


_ATTENTION_FLAG_RE = re.compile(
    r"low_|error|failed|mismatch|review|unavailable|pending|blur|glare_detected|glare_clipped"
)


def fit_to_page(
    image: np.ndarray,
    page_size: str,
    dpi: int,
    width_mm: float | None = None,
    height_mm: float | None = None,
) -> tuple[np.ndarray, float]:
    """Downscale to the target page resolution; keep a truthful DPI for img2pdf."""
    long_mm = settings.page_long_edge_mm(page_size, width_mm, height_mm)
    target_px = int(round(long_mm / 25.4 * dpi))
    h, w = image.shape[:2]
    long_px = max(h, w)
    if long_px > target_px:
        scale = target_px / long_px
        image = cv2.resize(
            image,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        long_px = max(image.shape[:2])
    dpi_meta = long_px / (long_mm / 25.4)
    return image, dpi_meta


# Optional extra clarity toward the camera-facing outer page edge. Disabled by
# default: lens rim softness depends on the lens, aperture and framing (a
# centered single page in a wide frame sits in the sharp centre), so an
# unconditional boost is not lens-agnostic. Per-page center-vs-rim acutance
# gating was evaluated and is too content-confounded (sidebars, captions and
# multi-column layouts) to steer this reliably. The rim term remains available
# as an explicit opt-in parameter / constant for testing.
RIM_CLARITY_GAIN = 0.0
RIM_CLARITY_SIGMA = 0.9
RIM_CLARITY_SPAN = 0.22
# Noise-cored Y-channel clarity for resampled pages. A slightly stronger value
# than the old 0.22 recovers the edge acutance lost when warp-time sharpening
# was consolidated here (about 2-3% on previously dewarped pages) without
# raising paper noise, since the soft mask skips smooth low-contrast areas.
CLARITY_AMOUNT = 0.36


def restore_text_crispness(
    image: np.ndarray,
    *,
    amount: float = 0.22,
    sigma: float = 0.55,
    side: str = "single",
    rim_gain: float = 0.0,
    rim_sigma: float = RIM_CLARITY_SIGMA,
    rim_span: float = RIM_CLARITY_SPAN,
) -> np.ndarray:
    """Recover subtle post-warp/downscale typography clarity on luminance edges only.

    Uses soft-cored Y-channel unsharp masking so smooth paper backgrounds,
    subtle gradients, and color chroma stay free of amplification noise.
    ``rim_gain > 0`` adds a gentle second unsharp term that ramps smoothly
    toward the outer page edge (left side of a left page, right side of a
    right page, both sides of a single page) to offset lens softness toward
    the frame rim. The inner gutter side is never boosted.
    """
    if min(image.shape[:2]) < 1000 or amount <= 0.0:
        return image
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[..., 0].astype(np.float32)
    blurred = cv2.GaussianBlur(y, (0, 0), sigmaX=sigma, sigmaY=sigma)
    detail = y - blurred
    mask = np.clip((np.abs(detail) - 2.5) / 8.0, 0.0, 1.0)
    sharpened = y + detail * (amount * mask)
    if rim_gain > 0.0 and side in ("left", "right", "single"):
        rim_blurred = (
            cv2.GaussianBlur(y, (0, 0), sigmaX=rim_sigma, sigmaY=rim_sigma)
            if rim_sigma != sigma
            else blurred
        )
        rim_detail = y - rim_blurred
        rim_mask = np.clip((np.abs(rim_detail) - 3.0) / 10.0, 0.0, 1.0)
        width = image.shape[1]
        span = max(1.0, width * float(rim_span))
        positions = np.arange(width, dtype=np.float32)

        def _rim_ramp(distance: np.ndarray) -> np.ndarray:
            u = np.clip(1.0 - distance / span, 0.0, 1.0)
            return u * u * (3.0 - 2.0 * u)

        if side == "left":
            ramp = _rim_ramp(positions)
        elif side == "right":
            ramp = _rim_ramp((width - 1) - positions)
        else:
            ramp = np.maximum(_rim_ramp(positions), _rim_ramp((width - 1) - positions))
        sharpened = sharpened + rim_detail * (
            rim_mask * (float(rim_gain) * ramp[None, :])
        )
    ycrcb[..., 0] = np.clip(sharpened, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def save_jpeg(image: np.ndarray, path: Path, dpi: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    temporary = path.with_name(f".{path.name}-{uuid.uuid4().hex}.tmp")
    try:
        Image.fromarray(rgb).save(
            temporary, "JPEG", quality=92, subsampling=0, dpi=(dpi, dpi), optimize=True
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _preprocess_one_page(
    page,
    project,
    calibration_hash: str | None,
    reference: np.ndarray | None,
    external_reference: bool,
    wb_gains: np.ndarray | None,
    work_dir: Path,
    thumb_dir: Path,
    use_cache: bool,
    ctx: JobContext,
) -> tuple[str, int, dict | None, list[str]]:
    page_no = int(page["page_no"])
    logs: list[str] = []
    checkpoint(ctx)
    try:
        source = Path(page["source_path"])
        revision = prep_key(project, page, calibration_hash=calibration_hash)
        work_path = (
            work_dir / f"page_{page_no:04d}_{revision[:12]}_{uuid.uuid4().hex[:8]}.jpg"
        )
        if (
            use_cache
            and page["status"] == "preprocessed"
            and page["prep_revision"] == revision
            and page["work_path"]
            and Path(page["work_path"]).is_file()
            and file_hash(Path(page["work_path"])) == page["work_hash"]
        ):
            logs.append(f"Page {page_no}: reused validated preprocessing")
            return "cached", page["id"], None, logs
        # Keep import-stage provenance, but drop stale processing flags.
        flags = import_provenance_flags(page)
        if (
            not page["quad_override"]
            and "single_page" in flags
            and "low_edge_confidence" in (page["flags"] or "")
        ):
            flags.append("low_edge_confidence")
        override_quad = None
        if page["quad_override"]:
            try:
                override_quad = normalize_quad_fraction(
                    json.loads(page["quad_override"])
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Manual page corners are invalid: {exc}") from exc
        override_geometry = None
        if override_quad is not None:
            original = Path(page["original_path"]) if page["original_path"] else None
            if original is None or not original.is_file():
                raise ValueError(
                    "Camera photo is unavailable for this legacy import; re-import "
                    "the photos before using manual page corners"
                )
            source_geometry = read_json(geometry_path(source), {})
            if not isinstance(source_geometry, dict):
                source_geometry = {}
            rotation = source_geometry.get("rotation", 0)
            if rotation not in (0, 90, 180, 270):
                rotation = 0
            frame_index = source_geometry.get("frame_index")
            if not isinstance(frame_index, int) or isinstance(frame_index, bool):
                frame_index = None
            camera_upright = read_bgr(original, frame_index=frame_index)
            if rotation:
                camera_upright = apply_rotation(camera_upright, rotation)
            cam_h, cam_w = camera_upright.shape[:2]
            quad_pixels = np.asarray(override_quad, np.float32) * np.array(
                [float(cam_w - 1), float(cam_h - 1)], np.float32
            )
            aspect = single_page_aspect(
                quad_pixels,
                project["page_size"],
                project["page_width_mm"],
                project["page_height_mm"],
            )
            frame_size = source_geometry.get("frame_size")
            if not (isinstance(frame_size, (list, tuple)) and len(frame_size) == 2):
                frame_size = [cam_w, cam_h]
            override_geometry = {
                "frame_size": list(frame_size),
                "rotation": rotation,
                "quad": quad_pixels.tolist(),
                "aspect": aspect,
            }
            image = warp_spread_page(camera_upright, quad_pixels, aspect)
            flags = [
                flag
                for flag in flags
                if flag not in ("manual_quad", "page_rectified", "low_edge_confidence")
            ]
            flags.extend(["manual_quad", "page_rectified"])
            logs.append(
                f"Page {page_no}: rebuilt from the camera photo with manual page corners"
            )
        else:
            image = read_bgr(source)

        # Correct lighting in the page coordinate system before further processing.
        if reference is not None:
            if external_reference:
                try:
                    mapped_reference = page_reference(
                        reference,
                        source,
                        "split_spread" in flags or "single_page" in flags,
                        geometry_override=override_geometry,
                    )
                    if not reference_covers_page(mapped_reference):
                        raise ValueError("Sheet does not cover this page's image area")
                except ValueError as exc:
                    # Handheld/casual reference shots still supply a useful
                    # global white point. Do not stretch or extrapolate a
                    # shading map, and do not block the book pipeline.
                    image = np.clip(
                        np.rint(image.astype(np.float32) * wb_gains.reshape(1, 1, 3)),
                        0,
                        255,
                    ).astype(np.uint8)
                    flags.extend(["reference_wb", "reference_wb_only"])
                    logs.append(f"Page {page_no}: reference white balance only ({exc})")
                else:
                    image = apply_flatfield(image, mapped_reference)
                    flags.extend(["flatfield", "reference_wb"])
            elif override_geometry is None:
                image = apply_flatfield(image, reference)
                flags.extend(["flatfield", "reference_wb"])
            else:
                logs.append(
                    f"Page {page_no}: legacy page reference skipped for manual camera crop"
                )

        already_rotated = (
            "orientation_attempted" in flags
            or "orientation_checked" in flags
            or any(flag.startswith("rotated:") for flag in flags)
        )
        if project["auto_rotate"] and not already_rotated and override_quad is None:
            angle = detect_rotation(image, language=project["ocr_language"])
            if angle:
                image = apply_rotation(image, angle)
                flags.append(f"rotated:{angle}")
                logs.append(f"Page {page_no}: rotated {angle}°")
        elif already_rotated or override_quad is not None:
            logs.append(f"Page {page_no}: using orientation checked at import")

        # Bring existing raw single-page imports through the same known-
        # aspect warp before UVDoc can zoom or crop their margins. This is
        # a processing flag, not import provenance: every rerun starts raw.
        if (
            project["smart_crop"]
            and "split_spread" not in flags
            and "single_page" not in flags
            and "page_rectified" not in flags
            and "page_warped" not in flags
        ):
            boundary = find_page_boundary(image)
            if boundary is not None:
                aspect = single_page_aspect(
                    boundary.quad,
                    project["page_size"],
                    project["page_width_mm"],
                    project["page_height_mm"],
                )
                image = warp_boundary_image(image, boundary, aspect)
                flags.append("page_warped")
            else:
                flags.append("low_edge_confidence")
                logs.append(
                    f"Page {page_no}: paper edge not found; keeping full frame for review"
                )

        use_curl = curl_enabled(project, page)
        curl_override = (
            page["curl_override"] if "curl_override" in page.keys() else "inherit"
        )
        neural_requested = curl_override != "off" and (
            bool(project["dewarp"]) or curl_override == "neural"
        )

        if (
            project["dewarp"]
            and use_curl
            and "page_rectified" not in flags
            and "page_warped" not in flags
        ):
            try:
                image = dewarp_page(
                    image, cancel_check=getattr(ctx, "check_cancelled", None)
                )
                flags.append("dewarped")
            except Exception as exc:  # noqa: BLE001
                logs.append(f"Page {page_no}: UVDoc dewarp failed: {exc}")
                flags.append("dewarp_failed")
        elif project["dewarp"] and use_curl:
            logs.append(
                f"Page {page_no}: geometry rectified page; neural unwarp will run "
                "with edge-preserving normalization and quality guards"
            )

        # Preserve the pre-tone raster for the neural unwarp candidate: UVDoc
        # was trained on natural photos, so lighting leveling before it can
        # change its predicted grid.
        tone_source = image
        if project["auto_wb"] and reference is None:
            image = auto_white_balance(image)
            flags.append("auto_wb")

        if "page_rectified" in flags or "page_warped" in flags:
            # The page was already warped to a straight paper rectangle at
            # import; re-detecting edges here would only crop it again.
            logs.append(f"Page {page_no}: using import-rectified page")
        elif "split_spread" in flags and project["smart_crop"]:
            boundary = find_page_boundary(image)
            if boundary is None and project["smart_crop"]:
                box = bright_page_box(image)
                if box is not None and (
                    box[2] >= image.shape[1] * 0.75 and box[3] >= image.shape[0] * 0.75
                ):
                    pre_crop_shape = image.shape
                    same_tone = tone_source is image
                    image = crop_box(image, box, margin_ratio=0.012)
                    if same_tone:
                        tone_source = image
                    elif tone_source.shape == pre_crop_shape:
                        tone_source = crop_box(tone_source, box, margin_ratio=0.012)
                    flags.append("smart_crop")
                    logs.append(f"Page {page_no}: smart-cropped to page area")
                    boundary = find_page_boundary(image)
            if boundary is not None:
                quad = boundary.quad
                qh, qw = image.shape[:2]
                q_w = (
                    float(np.linalg.norm(quad[1] - quad[0]))
                    + float(np.linalg.norm(quad[2] - quad[3]))
                ) * 0.5
                q_h = (
                    float(np.linalg.norm(quad[3] - quad[0]))
                    + float(np.linalg.norm(quad[2] - quad[1]))
                ) * 0.5
                if (
                    not _quad_angles_ok(quad, 78.0, 102.0)
                    or q_w < qw * 0.77
                    or q_h < qh * 0.77
                ):
                    boundary = None
            if boundary is None:
                # Do not crop blindly: keeping the frame is safer than
                # cutting a map or a poster. The flag tells the user to
                # review the page.
                flags.append("low_edge_confidence")
                logs.append(f"Page {page_no}: page edge not found; keeping full frame")
            else:
                pre_warp_shape = image.shape
                if tone_source is image:
                    image = warp_boundary_image(image, boundary, None)
                    tone_source = image
                else:
                    warped_tone = (
                        warp_boundary_image(tone_source, boundary, None)
                        if tone_source.shape == pre_warp_shape
                        else None
                    )
                    image = warp_boundary_image(image, boundary, None)
                    if warped_tone is not None:
                        tone_source = warped_tone

        if "page_rectified" in flags or "page_warped" in flags:
            # The four-point warp already squared the page, and Hough
            # deskew on an illustration-heavy page tends to over-rotate.
            logs.append(f"Page {page_no}: page already squared by the four-point warp")
        elif "split_spread" in flags and project["smart_crop"]:
            pre_deskew_shape = image.shape
            same_tone = tone_source is image
            image, angle = deskew(image)
            if abs(angle) >= 0.25:
                flags.append(f"deskewed:{angle:.2f}")
                if same_tone:
                    tone_source = image
                elif tone_source.shape == pre_deskew_shape:
                    # Apply the same Hough angle so the pre-tone raster stays aligned.
                    th, tw = tone_source.shape[:2]
                    matrix = cv2.getRotationMatrix2D((tw / 2, th / 2), angle, 1.0)
                    tone_source = cv2.warpAffine(
                        tone_source,
                        matrix,
                        (tw, th),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(255, 255, 255),
                    )
            elif same_tone:
                tone_source = image

        # Crop percentages refer to the rectified page before manual rotation.
        if page["crop_override"]:
            x0, y0, x1, y1 = json.loads(page["crop_override"])
            h, w = image.shape[:2]
            pre_crop_shape = image.shape
            crop_slices = (
                slice(round(y0 * h), round(y1 * h)),
                slice(round(x0 * w), round(x1 * w)),
            )
            same_tone = tone_source is image
            image = image[crop_slices]
            if min(image.shape[:2]) < 10:
                raise ValueError("Manual crop is too small")
            if same_tone:
                tone_source = image
            elif tone_source.shape == pre_crop_shape:
                tone_source = tone_source[crop_slices]
            flags.append("manual_crop")
        if page["rotation_override"]:
            pre_rot_shape = image.shape
            same_tone = tone_source is image
            image = apply_rotation(image, page["rotation_override"])
            if same_tone:
                tone_source = image
            elif tone_source.shape == pre_rot_shape:
                tone_source = apply_rotation(tone_source, page["rotation_override"])
            flags.append(f"manual_rotation:{page['rotation_override']}")
        side = page["side"] if "side" in page.keys() and page["side"] else "single"
        proj_keys = set(project.keys()) if hasattr(project, "keys") else set(project)
        raw_strength = (
            project["lighting_strength"] if "lighting_strength" in proj_keys else 75
        )
        light_strength = max(0.25, min(1.0, float(raw_strength) / 100.0))
        glare_override = (
            page["glare_override"] if "glare_override" in page.keys() else "inherit"
        )
        book_glare = bool(
            project["glare_reduction"] if "glare_reduction" in proj_keys else False
        )
        if glare_override == "on":
            glare_enabled = True
        elif glare_override == "off":
            glare_enabled = False
        else:
            glare_enabled = book_glare
        enhance_enabled = bool(
            project["enhance_text_contrast"]
            if "enhance_text_contrast" in proj_keys
            else False
        )
        # Glare is detected/de-veiled before leveling: leveling multiplies
        # diffuse illumination and compresses highlights above 232, which would
        # crush the surviving contrast and erase the specular brightness bump.
        glare_plan = detect_glare_plan(image)
        glare_bbox_norm = (
            glare_plan.get("glare_bbox_norm") if glare_plan is not None else None
        )
        if glare_plan is not None:
            if glare_enabled:
                corrected = deveil_linear_rgb(image, glare_plan)
                if corrected is not image:
                    image = corrected
                    flags.append("glare_reduced")
                    logs.append(
                        f"Page {page_no}: reduced overhead glare in detected region"
                    )
            if glare_plan.get("has_clipped"):
                flags.append("glare_clipped")
                logs.append(
                    f"Page {page_no}: clipped glare detected; retake with the lamp or book angled away"
                )
            else:
                flags.append("glare_detected")
                logs.append(f"Page {page_no}: overhead glare detected")
        contrast_gate = image if enhance_enabled else None
        is_cover = "book_cover" in flags or (
            bool(project["split_spreads"]) and side == "single"
        )
        if project["level_lighting"] and "flatfield" not in flags and not is_cover:
            image = level_page_lighting(image, side=side, strength=light_strength)
            flags.append("leveled_lighting")
            logs.append(
                f"Page {page_no}: leveled uneven lighting (strength {int(round(light_strength * 100))}%)"
            )
        if enhance_enabled:
            enhanced = normalize_ink_black_guarded(image, gate_image=contrast_gate)
            if enhanced is not image:
                image = enhanced
                flags.append("text_contrast_enhanced")
                logs.append(f"Page {page_no}: enhanced lifted ink contrast")
        before_dewarp = work_path.with_name(work_path.stem + "_before_dewarp.jpg")
        report_path = work_path.with_suffix(".dewarp.json")
        glare_meta_path = work_path.with_suffix(".glare.json")
        report = {
            "status": "disabled",
            "reason": "disabled_in_settings",
            "metrics": {},
        }
        before_dewarp_image = None
        geometry_flags = "page_rectified" in flags or "page_warped" in flags
        syntheticdoc_done = False
        if use_curl and geometry_flags and not is_cover:
            try:
                # SyntheticDoc is the primary dewarp engine (round-1 and round-2
                # comparison winner). It runs on the pre-tone raster so lighting
                # leveling/clarity match the evaluated pipeline exactly.
                synth = syntheticdoc_dewarp_page(
                    tone_source,
                    project["ocr_language"] or "deu",
                    None,
                    side,
                    cancel_check=getattr(ctx, "check_cancelled", None),
                )
                logs.append(
                    f"Page {page_no}: SyntheticDoc dewarp {synth.status} — {synth.reason.replace('_', ' ')}"
                )
                if synth.status == "accepted":
                    edge_guard = (synth.metrics or {}).get("edge_guard") or {}
                    if edge_guard.get("applied"):
                        retry = edge_guard.get("retry") or {}
                        sides = ", ".join(edge_guard.get("sides") or [])
                        clipped = edge_guard.get("clipped_lines") or {}
                        clipped_count = max(
                            (
                                int(clipped.get(side, 0))
                                for side in edge_guard.get("sides") or []
                            ),
                            default=0,
                        )
                        logs.append(
                            f"Page {page_no}: SyntheticDoc dewarp edge guard applied — "
                            f"{clipped_count} clipped text line(s) on {sides or 'edge'}; "
                            f"paper border {retry.get('border_px', '?')} px"
                        )
                    elif edge_guard.get("triggered"):
                        sides = ", ".join(edge_guard.get("sides") or [])
                        clipped = edge_guard.get("clipped_lines") or {}
                        clipped_count = max(
                            (
                                int(clipped.get(side, 0))
                                for side in edge_guard.get("sides") or []
                            ),
                            default=0,
                        )
                        flags.append("edge_clip_review")
                        logs.append(
                            f"Page {page_no}: SyntheticDoc dewarp edge guard could not "
                            f"remove clipping — estimated {clipped_count} clipped text "
                            f"line(s) on {sides or 'edge'}; compare with the before-correction image"
                        )
                    corrected = synth.image
                    if "auto_wb" in flags:
                        corrected = auto_white_balance(corrected)
                    if "glare_reduced" in flags:
                        retone_plan = detect_glare_plan(corrected)
                        glare_bbox_norm = (
                            retone_plan.get("glare_bbox_norm")
                            if retone_plan is not None
                            else None
                        )
                        if retone_plan is not None:
                            corrected = deveil_linear_rgb(corrected, retone_plan)
                    retone_contrast_gate = corrected if enhance_enabled else None
                    if "leveled_lighting" in flags:
                        corrected = level_page_lighting(
                            corrected, side=side, strength=light_strength
                        )
                    if enhance_enabled:
                        corrected = normalize_ink_black_guarded(
                            corrected, gate_image=retone_contrast_gate
                        )
                    before_dewarp_image = image
                    image = corrected
                    flags.append("neural_dewarped")
                    report = {
                        "status": "accepted",
                        "reason": synth.reason,
                        "metrics": synth.metrics,
                    }
                    syntheticdoc_done = True
                elif synth.status == "flat":
                    # Intentionally rotated layout (e.g. sticky notes): keep
                    # the page untouched rather than forcing a rectangle.
                    report = {
                        "status": "flat",
                        "reason": synth.reason,
                        "metrics": synth.metrics,
                    }
                    syntheticdoc_done = True
                else:
                    logs.append(
                        f"Page {page_no}: SyntheticDoc dewarp unavailable ({synth.reason}); using guarded fallback"
                    )
            except Exception as exc:  # noqa: BLE001
                logs.append(
                    f"Page {page_no}: SyntheticDoc dewarp unavailable ({exc}); using guarded fallback"
                )
        if use_curl and geometry_flags and not syntheticdoc_done and not is_cover:
            try:
                # Fallback: run curl correction before downsampling so remapping samples full camera detail.
                correction = smart_dewarp_page(
                    image, project["ocr_language"] or "deu", None, side
                )
                report = {
                    "status": correction.status,
                    "reason": correction.reason,
                    "metrics": correction.metrics,
                }
                if correction.status == "accepted":
                    before_dewarp_image = image
                    image = correction.image
                    flags.append("smart_dewarped")
                elif correction.status == "review":
                    flags.append("dewarp_review")
                logs.append(
                    f"Page {page_no}: automatic curl check {correction.status} — {correction.reason.replace('_', ' ')}"
                )
            except Exception as exc:
                # A failed quality check must never drop a book page or
                # replace it with an unchecked experimental correction.
                report = {
                    "status": "review",
                    "reason": "check_failed",
                    "error": str(exc),
                    "metrics": {},
                }
                flags.append("dewarp_review")
                logs.append(
                    f"Page {page_no}: automatic curl check unavailable; keeping page ({exc})"
                )
        elif use_curl and not geometry_flags:
            report = {
                "status": "skipped",
                "reason": "page_geometry_uncertain",
                "metrics": {},
            }
        if (
            not syntheticdoc_done
            and geometry_flags
            and "dewarped" not in flags
            and use_curl
        ):
            smart_metrics = report.get("metrics") or {}
            strong_curl_evidence = (
                report.get("status") in ("skipped", "review")
                and float(smart_metrics.get("curl_before", 0.0)) >= 1.5
                and int(smart_metrics.get("lines_before", 0)) >= 4
            )
            try_neural = neural_requested or strong_curl_evidence
            if try_neural:
                try:
                    use_tone_source = report.get("status") != "accepted"
                    neural_input = tone_source if use_tone_source else image
                    neural = neural_dewarp_page(
                        neural_input,
                        project["ocr_language"] or "deu",
                        None,
                        side,
                        force=neural_requested,
                    )
                    logs.append(
                        f"Page {page_no}: neural unwarp check {neural.status} — "
                        f"{neural.reason.replace('_', ' ')}"
                    )
                    if neural.status == "accepted":
                        if before_dewarp_image is None:
                            before_dewarp_image = image
                        corrected = neural.image
                        if use_tone_source:
                            # Re-apply the same tone pipeline to the unwarped page.
                            if "auto_wb" in flags:
                                corrected = auto_white_balance(corrected)
                            if "glare_reduced" in flags:
                                retone_plan = detect_glare_plan(corrected)
                                glare_bbox_norm = (
                                    retone_plan.get("glare_bbox_norm")
                                    if retone_plan is not None
                                    else None
                                )
                                if retone_plan is not None:
                                    corrected = deveil_linear_rgb(
                                        corrected, retone_plan
                                    )
                            retone_contrast_gate = (
                                corrected if enhance_enabled else None
                            )
                            if "leveled_lighting" in flags:
                                corrected = level_page_lighting(
                                    corrected, side=side, strength=light_strength
                                )
                            if enhance_enabled:
                                corrected = normalize_ink_black_guarded(
                                    corrected, gate_image=retone_contrast_gate
                                )
                        image = corrected
                        if "dewarp_review" in flags:
                            flags = [flag for flag in flags if flag != "dewarp_review"]
                        flags.append("neural_dewarped")
                        report = {
                            "status": "accepted",
                            "reason": neural.reason,
                            "metrics": {
                                **neural.metrics,
                                "smart_trial": report,
                            },
                        }
                    elif not smart_metrics or report.get("status") != "accepted":
                        if neural.status == "review":
                            report = {
                                "status": "review",
                                "reason": neural.reason,
                                "metrics": neural.metrics,
                            }
                            if "dewarp_review" not in flags:
                                flags.append("dewarp_review")
                        else:
                            report.setdefault("metrics", {})["neural"] = {
                                "status": neural.status,
                                "reason": neural.reason,
                            }
                    else:
                        report.setdefault("metrics", {})["neural"] = {
                            "status": neural.status,
                            "reason": neural.reason,
                        }
                except Exception as exc:  # noqa: BLE001
                    logs.append(
                        f"Page {page_no}: neural unwarp check unavailable; keeping page ({exc})"
                    )
                    if report.get("status") != "accepted":
                        if "dewarp_review" not in flags:
                            flags.append("dewarp_review")
        image, dpi_meta = fit_to_page(
            image,
            project["page_size"],
            int(project["dpi"]),
            project["page_width_mm"],
            project["page_height_mm"],
        )
        dewarped = "smart_dewarped" in flags or "neural_dewarped" in flags
        was_resampled = (
            "page_rectified" in flags
            or "page_warped" in flags
            or dewarped
            or "dewarped" in flags
            or any(f.startswith("deskewed:") for f in flags)
        )
        if was_resampled:
            # Dewarp helpers no longer sharpen during remapping, so every
            # resampled page gets the same single Y-channel, noise-cored clarity
            # pass here.
            clarity_amount = CLARITY_AMOUNT
            image = restore_text_crispness(
                image,
                amount=clarity_amount,
                side=side,
                rim_gain=RIM_CLARITY_GAIN,
            )
            flags.append("clarity_restored")
        if before_dewarp_image is not None:
            before_fitted, before_dpi = fit_to_page(
                before_dewarp_image,
                project["page_size"],
                int(project["dpi"]),
                project["page_width_mm"],
                project["page_height_mm"],
            )
            if was_resampled:
                before_fitted = restore_text_crispness(
                    before_fitted, amount=CLARITY_AMOUNT
                )
            save_jpeg(before_fitted, before_dewarp, before_dpi)
            report["before_hash"] = file_hash(before_dewarp)
        if not dewarped:
            before_dewarp.unlink(missing_ok=True)
        write_json(report_path, report)
        if max(image.shape[:2]) < 1500:
            flags.append("low_resolution")
        if image.shape[1] > image.shape[0]:
            flags.append("landscape")

        checkpoint(ctx)
        save_jpeg(image, work_path, dpi_meta)
        if glare_bbox_norm is not None:
            write_json(glare_meta_path, {"glare_bbox_norm": glare_bbox_norm})
        else:
            glare_meta_path.unlink(missing_ok=True)
        thumb_path = thumb_dir / work_path.name
        make_thumb_from_image(
            Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)),
            thumb_path,
            in_place=True,
        )
        new_work_hash = file_hash(work_path)
        old_flags = {flag for flag in (page["flags"] or "").split(",") if flag}
        new_flags = set(flags)
        new_unresolved_issue = any(
            flag not in old_flags and _ATTENTION_FLAG_RE.search(flag)
            for flag in new_flags
        )
        output_unchanged = bool(
            page["status"] == "preprocessed"
            and page["work_hash"]
            and page["work_hash"] == new_work_hash
        )
        update = {
            "work_path": str(work_path),
            "thumb_path": str(thumb_path),
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "status": "preprocessed",
            "flags": ",".join(flags),
            "prep_revision": revision,
            "work_hash": new_work_hash,
        }
        if not output_unchanged or new_unresolved_issue:
            update["approved"] = 0
        return ("ok", page["id"], update, logs)
    except JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - one bad page must not stop the book
        logs.append(f"Page {page_no}: ERROR {exc}")
        logs.append(traceback.format_exc())
        try:
            error_flags = import_provenance_flags(page)
        except Exception:  # noqa: BLE001 - retain a usable error record
            error_flags = [
                flag
                for flag in (page["flags"] or "").split(",")
                if flag and flag != "error"
            ]
        if "error" not in error_flags:
            error_flags.append("error")
        return (
            "error",
            page["id"],
            {
                "status": "error",
                "flags": ",".join(error_flags),
                "prep_revision": "",
                "approved": 0,
            },
            logs,
        )


def _load_calibration(
    project, pages, ctx: JobContext
) -> tuple[Path | None, str | None, np.ndarray | None, bool, np.ndarray | None]:
    reference: np.ndarray | None = None
    external_reference = bool(project["flatfield_path"])
    wb_gains: np.ndarray | None = None
    reference_page = None if external_reference else project["flatfield_page"]
    calibration = reference_path(project, pages)
    calibration_hash = reference_hash(calibration)
    if external_reference:
        if calibration_hash is None:
            raise RuntimeError(
                "White-sheet reference is missing. Add it again or remove it"
            )
        reference = read_bgr(calibration)
        try:
            wb_gains = reference_wb_gains(reference)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        ctx.log(
            "Using white-sheet white balance; broad light correction only where reference framing and coverage are suitable"
        )
    elif reference_page:
        if calibration is not None:
            ctx.log(f"Using page {reference_page} as flat-field reference")
            reference = read_bgr(calibration)
        else:
            ctx.log(f"Flat-field page {reference_page} not found; skipping correction")
    if reference is not None and reference_hash(calibration) != calibration_hash:
        raise RuntimeError(
            "White-sheet reference changed while loading. Reprocess the book"
        )
    return calibration, calibration_hash, reference, external_reference, wb_gains


def _sync_project_status_after_page_reprocess(project_id: int) -> None:
    project = db.get_project(project_id)
    if project is None:
        return
    pages = db.list_pages(project_id)
    remaining = any(
        not page["excluded"]
        and not is_reference_page(project, page)
        and page["status"] != "preprocessed"
        for page in pages
    )
    if remaining:
        db.update_project(project_id, status="needs_preprocess")
    elif project["output_pdf"]:
        db.update_project(project_id, status="needs_pdf")
    else:
        db.update_project(project_id, status="preprocessed")


def reprocess_page(project_id: int, page_no: int, ctx: JobContext) -> None:
    """Reprocess a single page using current overrides without rebuilding PDF/OCR."""
    project = project_for_job(project_id, ctx)
    if project is None:
        raise RuntimeError("Project not found")
    pages = db.list_pages(project_id)
    page = next((item for item in pages if int(item["page_no"]) == page_no), None)
    if page is None:
        raise RuntimeError(f"Page {page_no} not found")
    if page["excluded"]:
        raise RuntimeError("Excluded pages cannot be reprocessed. Include it first.")
    if is_reference_page(project, page):
        raise RuntimeError("The flat-field reference page cannot be reprocessed.")
    source = Path(page["source_path"])
    if not source.is_file():
        raise RuntimeError("Source image is missing. Re-import the camera photos.")

    ctx.progress(10, f"Loading calibration for page {page_no}…")
    _cal, calibration_hash, reference, external_reference, wb_gains = _load_calibration(
        project, pages, ctx
    )
    root = Path(project["root_dir"])
    work_dir = root / "work"
    thumb_dir = root / "thumbs"
    work_dir.mkdir(parents=True, exist_ok=True)
    ctx.progress(30, f"Updating page {page_no}…")
    outcome, page_id, update, logs = _preprocess_one_page(
        page,
        project,
        calibration_hash,
        reference,
        external_reference,
        wb_gains,
        work_dir,
        thumb_dir,
        use_cache=False,
        ctx=ctx,
    )
    for msg in logs:
        ctx.log(msg)
    if outcome == "ok" and update is not None:
        db.update_page(page_id, **update)
        _sync_project_status_after_page_reprocess(project_id)
        save_manifest_safe(project_id, ctx.log)
        ctx.progress(100, f"Updated page {page_no}")
        return
    if update is not None:
        db.update_page(page_id, **update)
        save_manifest_safe(project_id, ctx.log)
    raise RuntimeError(logs[-1] if logs else f"Failed to update page {page_no}")


def preprocess_project(project_id: int, ctx: JobContext) -> None:
    project = project_for_job(project_id, ctx)
    if project is None:
        raise RuntimeError("Project not found")
    require_current_import(project)
    pages = db.list_pages(project_id)
    if not pages:
        raise RuntimeError("No pages imported yet")

    _cal, calibration_hash, reference, external_reference, wb_gains = _load_calibration(
        project, pages, ctx
    )
    reference_page = None if external_reference else project["flatfield_page"]

    root = Path(project["root_dir"])
    work_dir = root / "work"
    thumb_dir = root / "thumbs"
    work_dir.mkdir(parents=True, exist_ok=True)
    db.update_project(project_id, status="preprocessing")

    errors = 0
    total = len(pages)
    todo = []
    done = 0
    for page in pages:
        checkpoint(ctx)
        page_no = int(page["page_no"])
        if page["excluded"]:
            ctx.log(f"Page {page_no}: explicitly excluded")
            done += 1
            continue
        if is_reference_page(project, page):
            db.update_page(
                page["id"],
                status="reference",
                flags="flatfield_reference",
                work_path="",
            )
            ctx.log(f"Page {page_no}: reference page, excluded from output")
            done += 1
            continue
        todo.append(page)

    use_cache = bool(getattr(ctx, "cache", False))
    neural_active = bool(project["dewarp"] or project["smart_dewarp"])
    workers = max(1, min(4 if neural_active else 6, os.cpu_count() or 1, len(todo)))

    def apply_result(outcome: str, page_id: int, update: dict | None, logs: list[str]):
        nonlocal errors, done
        for msg in logs:
            ctx.log(msg)
        if outcome == "cached":
            if hasattr(ctx, "metrics"):
                ctx.metrics["cache_hits"] += 1
        elif outcome == "ok" and update is not None:
            db.update_page(page_id, **update)
        elif outcome == "error" and update is not None:
            errors += 1
            db.update_page(page_id, **update)
        done += 1

    try:
        if workers <= 1:
            for page in todo:
                outcome, page_id, update, logs = _preprocess_one_page(
                    page,
                    project,
                    calibration_hash,
                    reference,
                    external_reference,
                    wb_gains,
                    work_dir,
                    thumb_dir,
                    use_cache,
                    ctx,
                )
                apply_result(outcome, page_id, update, logs)
                ctx.progress(5 + int(90 * done / total), f"Processed {done}/{total} pages")
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="prep") as pool:
                futures = {
                    pool.submit(
                        _preprocess_one_page,
                        page,
                        project,
                        calibration_hash,
                        reference,
                        external_reference,
                        wb_gains,
                        work_dir,
                        thumb_dir,
                        use_cache,
                        ctx,
                    ): int(page["page_no"])
                    for page in todo
                }
                try:
                    for future in as_completed(futures):
                        checkpoint(ctx)
                        outcome, page_id, update, logs = future.result()
                        apply_result(outcome, page_id, update, logs)
                        # Report completed count, not the finishing photo's page
                        # number: parallel workers finish out of order and the
                        # page number in this counter appeared to jump backwards.
                        ctx.progress(
                            5 + int(90 * done / total), f"Processed {done}/{total} pages"
                        )
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
    finally:
        # Release the shared orientation/smart-dewarp RapidOCR engine once
        # preprocessing finishes, except on DirectML where tearing down an ONNX
        # session can corrupt the shared D3D12 device.
        if "DmlExecutionProvider" not in gpu.onnx_providers():
            release_orientation_engine()

    status = "preprocessed_with_errors" if errors else "preprocessed"
    db.update_project(project_id, status=status)
    manifest_saved = save_manifest_safe(project_id, ctx.log)
    if not errors and manifest_saved:
        try:
            cleanup_intermediates(project_id, ctx=ctx)
        except Exception as exc:  # noqa: BLE001 - cleanup must not fail a good stage
            ctx.log(f"Intermediate cleanup failed: {exc}")
    ctx.progress(
        100,
        f"Preprocessed {total - (1 if reference_page else 0)} page(s), {errors} error(s)",
    )
    if errors:
        raise RuntimeError(
            f"{errors} page(s) failed preprocessing. Fix or explicitly exclude them; "
            "the previous searchable PDF has been kept."
        )
