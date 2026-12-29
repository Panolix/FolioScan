"""Linear-light glare detection and conservative physical de-veiling.

This module intentionally uses deterministic OpenCV/NumPy operations only: no
neural models, no blurring/sharpen reconstruction of text. Pixels outside the
detected glare mask keep their exact input bytes.
"""

from __future__ import annotations

import cv2
import numpy as np

BETA_LOCALIZED_BASE = 0.34
BETA_LOCALIZED_GAIN = 0.57
BETA_LOCALIZED_MAX = 0.90
BETA_BUMP_BONUS = 0.13
BETA_GLOBAL_BASE = 0.62
BETA_GLOBAL_GAIN = 0.44
V_MAX = 2.0 / 3.0  # 1 - 1 / G_max with G_max = 3.0
NOISE_FLOOR = 0.015
NOISE_CEIL = 0.050
CONTRAST_K_OFF = 36.0
CONTRAST_K_MAX = 56.0
CONTRAST_K_TARGET = 26.0
CONTRAST_WHITE_MAX = 235.0
CONTRAST_ILLUM_MIN = 0.20
CONTRAST_NOISE_MIN = 0.30


def _build_luts() -> tuple[np.ndarray, np.ndarray]:
    srgb = np.arange(256, dtype=np.float64) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    srgb_to_lin = lin.astype(np.float32)
    grid = np.linspace(0.0, 1.0, 4096, dtype=np.float64)
    srgb_grid = np.where(
        grid <= 0.0031308, grid * 12.92, 1.055 * (grid ** (1.0 / 2.4)) - 0.055
    )
    lin_to_srgb = np.rint(np.clip(srgb_grid, 0.0, 1.0) * 255.0).astype(np.uint8)
    return srgb_to_lin, lin_to_srgb


_SRGB_TO_LIN, _LIN_TO_SRGB = _build_luts()
_SRGB_TO_LIN_CV = _SRGB_TO_LIN.reshape(1, 256)


def smoothstep(edge0, edge1, x):
    span = edge1 - edge0
    if isinstance(span, (int, float)) and abs(span) < 1e-12:
        return (x >= edge0).astype(np.float32)
    t = np.clip((x - edge0) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _box(img: np.ndarray, radius: int) -> np.ndarray:
    size = 2 * int(radius) + 1
    return cv2.boxFilter(
        img, -1, (size, size), normalize=True, borderType=cv2.BORDER_REFLECT
    )


def _build_contrast_luts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dark_y = np.arange(256, dtype=np.float32)
    dt = np.clip((dark_y - 115.0) / 100.0, 0.0, 1.0)
    dark_u8 = (
        np.rint((1.0 - dt * dt * (3.0 - 2.0 * dt)) * 255.0)
        .astype(np.uint8)
        .reshape(1, 256)
    )
    # Quantized squared chroma distance from 128 scaled by 1/4: fits 0..255
    # across the entire transition band (radius 10..28 -> q 25..196).
    d2_q = (
        np.clip(
            np.rint(((np.arange(256, dtype=np.float32) - 128.0) ** 2) * 0.25),
            0.0,
            255.0,
        )
        .astype(np.uint8)
        .reshape(1, 256)
    )
    q = np.arange(256, dtype=np.float32)
    r = np.sqrt(q * 4.0)
    ct = np.clip((r - 10.0) / 18.0, 0.0, 1.0)
    rad_u8 = (
        np.rint((1.0 - ct * ct * (3.0 - 2.0 * ct)) * 255.0)
        .astype(np.uint8)
        .reshape(1, 256)
    )
    return dark_u8, d2_q, rad_u8


_DARK_WEIGHT_U8_LUT, _CHROMA_D2_LUT, _CHROMA_RAD_LUT = _build_contrast_luts()


def _guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float):
    mean_i = _box(guide, radius)
    mean_p = _box(src, radius)
    corr_i = _box(guide * guide, radius)
    corr_ip = _box(guide * src, radius)
    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return _box(a, radius) * guide + _box(b, radius)


PAPER_DIST_MAX = 0.060
STROKE95_MIN = 12.0
STROKE_COV_MIN = 0.025
WHITE_MIN = 0.45
BUMP_MIN = 0.015
GLOBAL_CLEAN_R = 0.10
LOCAL_MIN_FRAC = 0.012
KEEP_MIN_V = 0.18
KEEP_CONTEXT_MIN = 0.75
PAGE_CLIP_MAX = 0.30
BRIGHT_PAPER_FRAC = 0.90
ENVELOPE_LOCAL_SIZE = 7
ENVELOPE_ITERS = 24


def _keep_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    keep = np.zeros_like(mask, dtype=bool)
    for idx in range(1, count):
        if int(stats[idx, cv2.CC_STAT_AREA]) >= min_area:
            keep |= labels == idx
    return keep


def _keep_components_shaped(
    mask: np.ndarray,
    min_area: int,
    *,
    min_dim: int = 2,
    max_aspect: float = 5.0,
    v_values: np.ndarray | None = None,
    min_median_v: float = 0.0,
) -> np.ndarray:
    """Keep 2-D glare blobs, rejecting one-cell-wide border/rule lines."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    keep = np.zeros_like(mask, dtype=bool)
    for idx in range(1, count):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if min(bw, bh) < min_dim:
            continue
        if float(max(bw, bh)) / float(max(1, min(bw, bh))) > max_aspect:
            continue
        comp = labels == idx
        if v_values is not None:
            if float(np.median(v_values[comp])) < min_median_v:
                continue
        keep |= comp
    return keep


def _preview_size(image: np.ndarray, max_side: float = 1100.0):
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        return cv2.resize(
            image,
            (max(32, round(w * scale)), max(32, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return image


def _cell_grid(ph: int, pw: int) -> tuple[int, int]:
    gh = int(np.clip(round(ph / 55.0), 12, 22))
    gw = int(np.clip(round(pw / 55.0), 12, 22))
    return gh, gw


def _upsample_grid(grid: np.ndarray, ph: int, pw: int) -> np.ndarray:
    return cv2.resize(grid.astype(np.float32), (pw, ph), interpolation=cv2.INTER_LINEAR)


def _smooth_grid(values: np.ndarray, weight: np.ndarray, sigma: float = 1.0):
    w = weight.astype(np.float32)
    ws = cv2.GaussianBlur(w, (0, 0), sigma)
    vs = cv2.GaussianBlur(values.astype(np.float32) * w, (0, 0), sigma)
    return vs / np.maximum(ws, 1e-4), ws


def detect_glare_plan(image: np.ndarray) -> dict[str, object] | None:
    """Detect recoverable/clipped glare on a pre-leveled BGR page."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        return None
    h, w = image.shape[:2]
    if min(h, w) < 32:
        return None

    preview = _preview_size(image, 1100.0)
    ph, pw = preview.shape[:2]
    gh, gw = _cell_grid(ph, pw)

    clip_px = preview.min(axis=2) >= 250
    # White pixels clipped over more than a quarter of the page mean a digital
    # white page or an overexposed capture; localized de-veil is not reliable
    # there and must never touch clean digital pages.
    if float(clip_px.mean()) > PAGE_CLIP_MAX:
        return None

    y_srgb = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY).astype(np.float32)
    y_dn = cv2.GaussianBlur(y_srgb, (3, 3), 0.75)
    bg_srgb = cv2.GaussianBlur(y_srgb, (0, 0), sigmaX=max(3.0, 0.004 * max(ph, pw)))
    stroke_srgb = np.maximum(0.0, bg_srgb - y_dn)
    quiet = stroke_srgb < 6.0
    if quiet.any():
        noise_sigma = float(
            np.clip(1.4826 * float(np.median(np.abs(y_srgb - y_dn)[quiet])), 1.0, 6.0)
        )
    else:
        noise_sigma = 1.0
    stroke_px = stroke_srgb > max(14.0, 5.0 * noise_sigma)

    lin = cv2.LUT(preview, _SRGB_TO_LIN_CV)
    y_lin = (0.0722 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.2126 * lin[..., 2]).astype(
        np.float32
    )
    min_c = lin.min(axis=2)

    # Page-relative paper chromaticity. A warm indoor-light cast shifts the
    # whole page, so compare bright pixels to the page's own paper chromaticity
    # instead of using an absolute neutrality threshold.
    rgb_sum = lin[..., 0] + lin[..., 1] + lin[..., 2] + 1e-4
    ratio_r = lin[..., 2] / rgb_sum
    ratio_g = lin[..., 1] / rgb_sum
    bright_mask = y_lin >= float(np.percentile(y_lin, 60))
    ref_mask = bright_mask & (~clip_px)
    if int(ref_mask.sum()) < max(100, int(0.02 * ph * pw)):
        ref_mask = bright_mask
    if int(ref_mask.sum()) < 100:
        ref_mask = np.ones_like(clip_px)
    ref_r = float(np.median(ratio_r[ref_mask]))
    ref_g = float(np.median(ratio_g[ref_mask]))
    paper_dist = np.sqrt((ratio_r - ref_r) ** 2 + (ratio_g - ref_g) ** 2)

    ys = np.linspace(0, ph, gh + 1).astype(int)
    xs = np.linspace(0, pw, gw + 1).astype(int)
    white = np.zeros((gh, gw), np.float32)
    white_rgb = np.zeros((gh, gw, 3), np.float32)
    paper_sat = np.zeros((gh, gw), np.float32)
    stroke_cov = np.zeros((gh, gw), np.float32)
    stroke95 = np.zeros((gh, gw), np.float32)
    k_min = np.full((gh, gw), np.nan, np.float32)

    for iy in range(gh):
        y0, y1 = ys[iy], max(ys[iy] + 1, ys[iy + 1])
        for ix in range(gw):
            x0, x1 = xs[ix], max(xs[ix] + 1, xs[ix + 1])
            y_flat = y_lin[y0:y1, x0:x1].reshape(-1)
            n_pixels = int(y_flat.size)
            if n_pixels == 0:
                continue
            k70 = min(n_pixels - 1, int(round(0.70 * (n_pixels - 1))))
            k95 = min(n_pixels - 1, int(round(0.95 * (n_pixels - 1))))
            y_part = np.partition(y_flat, (k70, k95))
            white[iy, ix] = float(y_part[k95])
            thresh70 = float(y_part[k70])
            lin_blk = lin[y0:y1, x0:x1]
            for channel in range(3):
                c_flat = lin_blk[..., channel].reshape(-1)
                white_rgb[iy, ix, channel] = float(np.partition(c_flat, k95)[k95])
            bright = y_flat >= thresh70
            d_flat = paper_dist[y0:y1, x0:x1].reshape(-1)
            if bright.any():
                d_bright = d_flat[bright]
                paper_sat[iy, ix] = float(
                    np.partition(d_bright, d_bright.size // 2)[d_bright.size // 2]
                )
            sp = stroke_px[y0:y1, x0:x1]
            stroke_cov[iy, ix] = float(sp.mean())
            st_flat = stroke_srgb[y0:y1, x0:x1].reshape(-1)
            stroke95[iy, ix] = float(np.partition(st_flat, k95)[k95])
            if sp.any():
                sp_vals = min_c[y0:y1, x0:x1][sp]
                k15 = min(sp_vals.size - 1, int(round(0.15 * (sp_vals.size - 1))))
                k_min[iy, ix] = float(np.partition(sp_vals, k15)[k15])

    text_cell = (
        (paper_sat < PAPER_DIST_MAX)
        & (white > 0.20)
        & (stroke_cov >= STROKE_COV_MIN)
        & (stroke95 >= STROKE95_MIN)
        & np.isfinite(k_min)
    )
    r = np.full((gh, gw), np.nan, dtype=np.float32)
    if text_cell.any():
        r[text_cell] = k_min[text_cell] / np.maximum(white[text_cell], 0.10)

    min_area = max(4, int(round(LOCAL_MIN_FRAC * gw * gh)))
    mode = "localized"
    rho_page = 0.025
    v_ink = np.zeros((gh, gw), np.float32)
    keep = np.zeros((gh, gw), dtype=bool)
    global_ok = False
    alt_global_ok = False
    veiled = np.zeros((gh, gw), dtype=bool)
    veiled_union = np.zeros((gh, gw), dtype=bool)
    veiled_global = np.zeros((gh, gw), dtype=bool)
    v_global = np.zeros((gh, gw), np.float32)

    if text_cell.any():
        rho_page = float(np.clip(np.percentile(r[text_cell], 15), 0.025, 0.12))
        v_ink[text_cell] = np.clip(
            (r[text_cell] - rho_page) / max(1.0 - rho_page, 1e-3), 0.0, 0.90
        )
        veiled = text_cell & (v_ink > 0.13) & (white > WHITE_MIN)

        rho_ref = 0.055
        v_global = np.zeros((gh, gw), np.float32)
        v_global[text_cell] = np.clip(
            (r[text_cell] - rho_ref) / (1.0 - rho_ref), 0.0, 0.90
        )
        veiled_global = text_cell & (v_global > 0.13) & (white > WHITE_MIN)
        clean_text = text_cell & (r <= GLOBAL_CLEAN_R)
        white_med = float(np.median(white[text_cell]))
        r_p10 = float(np.percentile(r[text_cell], 10))
        global_ok = (
            int(clean_text.sum()) < 6
            and int(veiled_global.sum()) >= max(8, int(round(0.06 * gw * gh)))
            and white_med >= 0.75
            and r_p10 >= 0.12
            and float(np.median(r[text_cell])) >= 0.17
        )
        if not global_ok and int(text_cell.sum()) >= 24:
            alt_global_ok = (
                float(clean_text.sum()) < 0.12 * float(text_cell.sum())
                and int(veiled_global.sum()) >= max(12, int(0.25 * text_cell.sum()))
                and white_med >= 0.75
                and r_p10 >= 0.12
                and float(np.median(r[text_cell])) >= 0.18
            ) or (
                float(clean_text.sum()) < 0.22 * float(text_cell.sum())
                and int(veiled_global.sum()) >= int(0.50 * text_cell.sum())
                and white_med >= 0.75
                and r_p10 >= 0.12
                and float(np.median(r[text_cell])) >= 0.22
            )
        if global_ok:
            mode = "global"
            v_ink = v_global
            keep = _keep_components_shaped(veiled_global, min_area)
            veiled_union = keep | veiled_global
        else:
            veiled_union = veiled

    # Cue 2: pre-leveled diffuse paper envelope and specular bump. Clipped
    # neutral paper is included: on clean white scans it is a valid paper
    # reference, while excluding it creates a fake bump on every clipped page.
    neutral_paper = (paper_sat < PAPER_DIST_MAX) & (white > 0.18) & (~veiled_union)
    v_bump = np.zeros((gh, gw), np.float32)
    bump = np.zeros((gh, gw), np.float32)
    if int(neutral_paper.sum()) >= 6:
        # Track the local bright-paper upper envelope, not the average of
        # intentional grey callout boxes or graphics: design shading must not
        # pull the baseline down and make flat white margins look like glare,
        # while a local reference still adapts across uneven page lighting.
        local_hi = cv2.dilate(
            np.where(neutral_paper, white, 0.0).astype(np.float32),
            np.ones((ENVELOPE_LOCAL_SIZE, ENVELOPE_LOCAL_SIZE), np.uint8),
        )
        bright_paper = neutral_paper & (white >= BRIGHT_PAPER_FRAC * local_hi)
        if int(bright_paper.sum()) < 6:
            bright_paper = neutral_paper
        base = white.copy()
        median_paper = float(np.median(white[bright_paper]))
        base[~bright_paper] = median_paper
        for _ in range(ENVELOPE_ITERS):
            blurred = cv2.blur(base, (3, 3), borderType=cv2.BORDER_REPLICATE)
            base[~bright_paper] = blurred[~bright_paper]
        diffuse = cv2.GaussianBlur(base, (0, 0), 2.5)
        bump = np.maximum(0.0, white - diffuse)
        v_bump = np.clip(bump / np.maximum(white, 0.10), 0.0, 0.90)

    if not global_ok and not text_cell.any():
        return None
    if mode == "localized" and text_cell.any():
        keep = _keep_components_shaped(
            veiled & (bump > BUMP_MIN),
            min_area,
            v_values=v_ink,
            min_median_v=KEEP_MIN_V,
        )
    near_keep = cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    neutral_context = (paper_sat < PAPER_DIST_MAX) & (white > 0.18)
    if keep.any():
        context_ring = (
            cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ) & (~keep)
        keep_context = float((neutral_context & context_ring).sum()) / float(
            max(1, int(context_ring.sum()))
        )
    else:
        keep_context = 0.0
    if mode == "localized" and keep.any() and keep_context < KEEP_CONTEXT_MIN:
        # A bright island inside a saturated advertisement/photo is not paper
        # glare; require the neighbourhood to be neutral paper.
        keep = np.zeros_like(keep)
        near_keep = np.zeros_like(near_keep)
        keep_context = 0.0
    if mode == "localized" and alt_global_ok and not keep.any():
        mode = "global"
        global_ok = True
        v_ink = v_global
        keep = _keep_components_shaped(veiled_global, min_area)
        near_keep = cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        keep_context = 1.0
    collapsed = (white > 0.72) & (paper_sat < PAPER_DIST_MAX) & (bump > 0.05)
    # Clipped/contrast-collapsed cores are only added when adjacent to a kept
    # glare anchor. Stand-alone compact bright peaks were evaluated and
    # rejected: clean white photo highlights and scan borders satisfied them.
    extra = collapsed & near_keep
    merged = keep | extra
    if not merged.any():
        return None
    v_cell = np.where(merged, np.maximum(v_ink, v_bump), 0.0).astype(np.float32)

    # Clipped highlight classification inside the glare region.
    mask_cells_preview = cv2.resize(
        merged.astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    clipped_inside = clip_px & mask_cells_preview
    clipped_total = float(clipped_inside.mean())
    has_clipped = clipped_total > 0.008
    if not has_clipped and clipped_inside.any():
        count, _, stats, _ = cv2.connectedComponentsWithStats(
            clipped_inside.astype(np.uint8), 8
        )
        if count > 1:
            largest = int(stats[1:, cv2.CC_STAT_AREA].max())
            has_clipped = largest / float(ph * pw) > 0.004

    # Smooth cell maps and upscale to preview size.
    weight = merged.astype(np.float32)
    v_grid, _ = _smooth_grid(v_cell, weight, 1.0)
    v_bump_grid, _ = _smooth_grid(v_bump, weight, 1.0)
    support_grid = cv2.dilate(weight, np.ones((3, 3), np.float32))
    support_s = cv2.GaussianBlur(support_grid, (0, 0), 0.8)
    v_grid = np.clip(v_grid * np.clip(support_s * 1.6, 0.0, 1.0), 0.0, 0.90)
    v_bump_grid = np.clip(v_bump_grid * np.clip(support_s * 1.6, 0.0, 1.0), 0.0, 0.90)
    v_map = np.clip(_upsample_grid(v_grid, ph, pw), 0.0, 0.90)
    v_bump_map = np.clip(_upsample_grid(v_bump_grid, ph, pw), 0.0, 0.90)

    guide = cv2.GaussianBlur(y_lin, (0, 0), sigmaX=0.015 * max(ph, pw)).astype(
        np.float32
    )
    radius = max(12, min(ph, pw) // 40)
    v_map = np.clip(
        _guided_filter(guide, v_map, radius, 0.02).astype(np.float32), 0.0, 0.92
    )
    mask = smoothstep(0.06, 0.14, v_map).astype(np.float32)
    if float(mask.max()) < 0.05 and not has_clipped:
        return None

    # Local per-channel paper-white field (linear RGB), smoothed on the grid.
    paper_w = (merged | ((paper_sat < PAPER_DIST_MAX) & (white > 0.18))).astype(
        np.float32
    )
    w_rgb_grid = np.zeros_like(white_rgb)
    for channel in range(3):
        smooth, ws = _smooth_grid(white_rgb[..., channel], paper_w, 1.0)
        w_rgb_grid[..., channel] = np.where(ws > 0.05, smooth, white)
    w_rgb_prev = np.clip(
        cv2.resize(w_rgb_grid, (pw, ph), interpolation=cv2.INTER_LINEAR),
        0.10,
        1.0,
    )

    # Keep the plan at preview resolution; deveil_linear_rgb upsamples on demand
    # only when correction is enabled, saving full-resolution work when glare
    # is merely detected/flagged.
    glare_bbox_norm: list[float] | None = None
    nz_mask = np.argwhere(mask > 0.05)
    if nz_mask.size:
        my0, mx0 = (int(v) for v in nz_mask.min(axis=0))
        my1, mx1 = (int(v) + 1 for v in nz_mask.max(axis=0))
        glare_bbox_norm = [
            round(mx0 / max(1, pw), 4),
            round(my0 / max(1, ph), 4),
            round(mx1 / max(1, pw), 4),
            round(my1 / max(1, ph), 4),
        ]
    return {
        "mask": mask.astype(np.float32),
        "v_map": v_map.astype(np.float32),
        "v_bump_map": v_bump_map.astype(np.float32),
        "w_rgb_lin": w_rgb_prev.astype(np.float32),
        "preview_shape": (ph, pw),
        "shape": (h, w),
        "has_glare": True,
        "has_clipped": bool(has_clipped),
        "mode": mode,
        "rho_page": rho_page,
        "veil_cells": int(merged.sum()),
        "glare_bbox_norm": glare_bbox_norm,
    }


def deveil_linear_rgb(image: np.ndarray, plan: dict[str, object] | None) -> np.ndarray:
    """Invert additive specular veil in linear RGB only inside the soft mask."""
    if plan is None:
        return image
    mask = np.asarray(plan["mask"], dtype=np.float32)
    if mask.size == 0 or float(mask.max()) < 0.05:
        return image
    v_map = np.asarray(plan["v_map"], dtype=np.float32)
    v_bump = np.asarray(plan["v_bump_map"], dtype=np.float32)
    w_rgb_plan = np.asarray(plan["w_rgb_lin"], dtype=np.float32)

    if plan.get("mode") == "global":
        sev = smoothstep(0.16, 0.50, v_map)
        beta = BETA_GLOBAL_BASE + BETA_GLOBAL_GAIN * sev
    else:
        sev = smoothstep(0.14, 0.46, v_map)
        bump_bonus = BETA_BUMP_BONUS * smoothstep(0.06, 0.16, v_bump)
        beta = np.minimum(
            BETA_LOCALIZED_BASE + BETA_LOCALIZED_GAIN * sev + bump_bonus,
            BETA_LOCALIZED_MAX,
        )
    v_eff_preview = np.minimum(beta * mask * v_map, V_MAX).astype(np.float32)

    h, w = image.shape[:2]
    if mask.shape != (h, w):
        # Crop to the preview bounding box of actual correction so localized
        # glare does not pay for the whole full-resolution page.
        nz = np.argwhere(v_eff_preview > 1e-4)
        if nz.size == 0:
            return image
        py0, px0 = (int(v) for v in nz.min(axis=0))
        py1, px1 = (int(v) + 1 for v in nz.max(axis=0))
        ph, pw = mask.shape
        # Pad in preview coordinates so the cropped veil/white maps and the
        # full-resolution ROI span the exact same physical area without stretching.
        px0 = max(0, px0 - 1)
        px1 = min(pw, px1 + 1)
        py0 = max(0, py0 - 1)
        py1 = min(ph, py1 + 1)
        fx0 = max(0, int(np.floor(px0 * w / pw)))
        fx1 = min(w, int(np.ceil(px1 * w / pw)))
        fy0 = max(0, int(np.floor(py0 * h / ph)))
        fy1 = min(h, int(np.ceil(py1 * h / ph)))
        if fx1 - fx0 < 1 or fy1 - fy0 < 1:
            return image
        roi_w, roi_h = fx1 - fx0, fy1 - fy0
        v_eff = cv2.resize(
            v_eff_preview[py0:py1, px0:px1],
            (roi_w, roi_h),
            interpolation=cv2.INTER_LINEAR,
        )
        w_rgb = cv2.resize(
            w_rgb_plan[py0:py1, px0:px1],
            (roi_w, roi_h),
            interpolation=cv2.INTER_LINEAR,
        )
        roi = image[fy0:fy1, fx0:fx1]
    else:
        roi = image
        v_eff = v_eff_preview
        w_rgb = np.clip(w_rgb_plan, 0.10, 1.0)

    lin = cv2.LUT(roi, _SRGB_TO_LIN_CV)
    c0, c1, c2 = lin[..., 0], lin[..., 1], lin[..., 2]
    w0, w1, w2 = w_rgb[..., 0], w_rgb[..., 1], w_rgb[..., 2]
    delta = np.maximum(w0 - c0, 0.0)
    tmp = w1 - c1
    np.maximum(tmp, 0.0, out=tmp)
    np.maximum(delta, tmp, out=delta)
    tmp = w2 - c2
    np.maximum(tmp, 0.0, out=tmp)
    np.maximum(delta, tmp, out=delta)
    v_eff *= smoothstep(NOISE_FLOOR, NOISE_CEIL, delta)

    min_ratio = c0 / w0
    tmp = c1 / w1
    np.minimum(min_ratio, tmp, out=min_ratio)
    tmp = c2 / w2
    np.minimum(min_ratio, tmp, out=min_ratio)
    v_pixel = np.minimum(v_eff, 0.94 * min_ratio)
    active = v_pixel > 1e-4
    if not active.any():
        return image
    lin_act = lin[active]
    w_act = w_rgb[active]
    v_act = v_pixel[active]
    denom = np.maximum(1.0 - v_act, 1.0 / 3.0)[:, None]
    restored = (lin_act - v_act[:, None] * w_act) / denom
    np.clip(restored, 0.0, 1.0, out=restored)
    np.minimum(restored, lin_act, out=restored)
    indices = np.rint(restored * 4095.0).astype(np.int32)
    if roi is image:
        out = image.copy()
        out[active] = _LIN_TO_SRGB[indices]
        return out
    out = image.copy()
    roi_out = out[fy0:fy1, fx0:fx1]
    roi_out[active] = _LIN_TO_SRGB[indices]
    out[fy0:fy1, fx0:fx1] = roi_out
    return out


def _neutral_stroke_stats(preview: np.ndarray, gh: int, gw: int):
    y_srgb = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY).astype(np.float32)
    y_dn = cv2.GaussianBlur(y_srgb, (3, 3), 0.75)
    bg = cv2.GaussianBlur(
        y_srgb, (0, 0), sigmaX=max(3.0, 0.004 * max(preview.shape[:2]))
    )
    stroke = np.maximum(0.0, bg - y_dn)
    ycrcb = cv2.cvtColor(preview, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    y = ycrcb[..., 0]
    chroma = np.sqrt((ycrcb[..., 1] - 128.0) ** 2 + (ycrcb[..., 2] - 128.0) ** 2)
    ph, pw = y.shape
    ys = np.linspace(0, ph, gh + 1).astype(int)
    xs = np.linspace(0, pw, gw + 1).astype(int)
    white_grid = np.zeros((gh, gw), np.float32)
    for iy in range(gh):
        y0, y1 = ys[iy], max(ys[iy] + 1, ys[iy + 1])
        for ix in range(gw):
            x0, x1 = xs[ix], max(xs[ix] + 1, xs[ix + 1])
            y_blk = y[y0:y1, x0:x1].reshape(-1)
            k95 = min(y_blk.size - 1, int(round(0.95 * (y_blk.size - 1))))
            white_grid[iy, ix] = float(np.partition(y_blk, k95)[k95])
    white = _upsample_grid(white_grid, ph, pw)
    neutral_stroke = (stroke > 18.0) & (chroma < 16.0) & (white > 210.0)
    paper = ((y > 185.0) & (chroma < 25.0)).astype(np.float32)
    paper_density = cv2.GaussianBlur(
        paper, (0, 0), sigmaX=max(4.0, 0.012 * max(ph, pw))
    )
    vals = white_grid[white_grid > 5.0]
    if vals.size:
        illum_range = float(
            (np.percentile(vals, 90) - np.percentile(vals, 10))
            / max(float(np.median(vals)), 1.0)
        )
    else:
        illum_range = 0.0
    noise = float(np.median(np.abs(y_srgb - y_dn)))
    gray_p95 = float(np.percentile(y_srgb, 95))
    return (
        y,
        neutral_stroke,
        paper_density,
        gray_p95,
        illum_range,
        noise,
    )


def normalize_ink_black_guarded(
    image: np.ndarray, *, gate_image: np.ndarray | None = None
) -> np.ndarray:
    """Optional guarded black-point normalization for lifted gray camera ink.

    Exact no-op on clean dark-ink pages/scans and on clean, evenly illuminated
    digital/flatbed pages. Operates on Y only, leaves chroma untouched,
    protects photos/colored regions and faint midtones. When ``gate_image`` is
    supplied (the pre-leveling raster), camera-capture eligibility is measured
    there while the tonal pull is applied to ``image``.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        return image
    h, w = image.shape[:2]
    if min(h, w) < 32:
        return image
    if gate_image is not None and gate_image is not image:
        gate_preview = _preview_size(gate_image, 1100.0)
        preview = None
    else:
        gate_preview = _preview_size(image, 1100.0)
        preview = gate_preview
    gate_gh, gate_gw = _cell_grid(*gate_preview.shape[:2])
    (
        gate_y,
        gate_stroke,
        _gate_paper,
        gate_p95,
        gate_illum,
        gate_noise,
    ) = _neutral_stroke_stats(gate_preview, gate_gh, gate_gw)
    if float(gate_stroke.mean()) < 0.005 or not gate_stroke.any():
        return image
    gate_k = float(np.percentile(gate_y[gate_stroke], 5.0))
    if gate_k <= CONTRAST_K_OFF:
        return image
    # The external-agent K<=36 gate alone altered most clean Lore pages and
    # flatbed scans because they contain gray headings/illustrations. Require
    # camera-like evidence of lifted/underexposed paper as well: the page must
    # not already have near-white paper (p95 >= 235), must have visibly uneven
    # illumination, and must carry sensor noise. Verified 0/252 Lore and
    # 0/65 DocUNet scans altered; 4 clean local gray phone photos eligible.
    if gate_p95 >= CONTRAST_WHITE_MAX:
        return image
    if gate_illum < CONTRAST_ILLUM_MIN:
        return image
    if gate_noise < CONTRAST_NOISE_MIN:
        return image

    if preview is None:
        preview = _preview_size(image, 1100.0)
    ph, pw = preview.shape[:2]
    gh, gw = _cell_grid(ph, pw)

    if gate_preview is preview:
        y_prev = gate_y
        neutral_stroke = gate_stroke
        paper_density = _gate_paper
    else:
        (
            y_prev,
            neutral_stroke,
            paper_density,
            _gray_p95,
            _illum,
            _noise,
        ) = _neutral_stroke_stats(preview, gh, gw)
    if float(neutral_stroke.mean()) < 0.005 or not neutral_stroke.any():
        return image
    k_page = float(np.percentile(y_prev[neutral_stroke], 5.0))
    if k_page <= CONTRAST_K_OFF:
        return image
    lift = float(np.clip(k_page - CONTRAST_K_TARGET, 0.0, 40.0))
    strength = float(0.72 * smoothstep(CONTRAST_K_OFF, CONTRAST_K_MAX, k_page))
    shift = strength * lift
    if shift <= 1e-4:
        return image

    non_photo = np.rint(smoothstep(0.12, 0.35, paper_density) * 255.0).astype(np.uint8)
    non_photo_full = cv2.resize(non_photo, (w, h), interpolation=cv2.INTER_LINEAR)

    # Full-res L1-cache uint8 SIMD path: ~2.1x faster than float32 LUT indexing
    # while leaving every pixel with delta == 0 byte-identical.
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y_u8, cr_u8, cb_u8 = cv2.split(ycrcb)
    d2_sum = cv2.add(cv2.LUT(cr_u8, _CHROMA_D2_LUT), cv2.LUT(cb_u8, _CHROMA_D2_LUT))
    cw = cv2.LUT(d2_sum, _CHROMA_RAD_LUT)
    dw = cv2.LUT(y_u8, _DARK_WEIGHT_U8_LUT)
    w_mask = cv2.multiply(cw, non_photo_full, scale=1.0 / 255.0)
    delta_lut = (
        np.rint((np.arange(256, dtype=np.float32) / 255.0) * shift)
        .astype(np.uint8)
        .reshape(1, 256)
    )
    sub = cv2.LUT(cv2.multiply(dw, w_mask, scale=1.0 / 255.0), delta_lut)
    if not np.any(sub):
        return image
    y_new = cv2.subtract(y_u8, sub)
    cv2.merge((y_new, cr_u8, cb_u8), ycrcb)
    corrected_bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    out = image.copy()
    cv2.copyTo(corrected_bgr, sub, out)
    return out
