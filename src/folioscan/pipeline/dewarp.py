"""Optional UVDoc page-unwarping (ONNX, CPU).

The model is the grid-output UVDoc export:
  https://huggingface.co/fredcallagan/uvdoc-grid-onnx
Input: 1x3x720x496 RGB, output: 1x2x45x31 coordinate grid.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .. import gpu, settings
from ..models import ensure_file

_SESSION: ort.InferenceSession | None = None
_SESSION_LOCK = gpu.execution_lock()


def ensure_model(cancel_check=None) -> Path:
    for name in ("UVDoc_grid.onnx", "UVDoc_grid.onnx.data"):
        ensure_file("uvdoc", name, cancel_check)
    return settings.UVDOC_DIR / "UVDoc_grid.onnx"


def _session(cancel_check=None) -> ort.InferenceSession:
    global _SESSION
    if _SESSION is None:
        # Download/verify weights before taking the execution lock so other
        # ONNX/GPU work is not blocked by a slow network download.
        model = ensure_model(cancel_check)
        with _SESSION_LOCK:
            if _SESSION is None:
                opts = ort.SessionOptions()
                opts.graph_optimization_level = (
                    ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                )
                opts.log_severity_level = 3
                _SESSION = gpu.create_inference_session(model, sess_options=opts)
    return _SESSION


_INTERPOLATE_STRIP_ROWS = 256


def _interpolate_grid(grid: np.ndarray, width: int, height: int) -> np.ndarray:
    # Model grid nodes span the first and last pixel centers, matching UVDoc's
    # align_corners=True interpolation. Process in row strips so peak transient
    # float32 memory drops by ~200-300 MB/page with bit-identical output.
    gh, gw = grid.shape[:2]
    out = np.empty((height, width, grid.shape[2]), dtype=grid.dtype)
    rows_all = np.linspace(0, gh - 1, height, dtype=np.float32)
    cols = np.linspace(0, gw - 1, width, dtype=np.float32)
    left = np.minimum(cols.astype(int), gw - 2)
    x = (cols - left).astype(np.float32)[None, :, None]
    for y0 in range(0, height, _INTERPOLATE_STRIP_ROWS):
        y1 = min(height, y0 + _INTERPOLATE_STRIP_ROWS)
        rows = rows_all[y0:y1]
        top = np.minimum(rows.astype(int), gh - 2)
        y = (rows - top).astype(np.float32)[:, None, None]
        vertical = grid[top] * (1 - y) + grid[top + 1] * y
        out[y0:y1] = vertical[:, left] * (1 - x) + vertical[:, left + 1] * x
    return out


def model_grid(image: np.ndarray, *, cancel_check=None) -> np.ndarray:
    """Return UVDoc's raw 45x31 normalized coordinate grid for an image."""
    resized_bgr = cv2.resize(image, (496, 720), interpolation=cv2.INTER_AREA)
    resized = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
    blob = resized.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[None, ...]
    session = _session(cancel_check)
    if cancel_check is not None:
        cancel_check()
    with _SESSION_LOCK:
        result = session.run(None, {session.get_inputs()[0].name: blob})[0]
    return np.transpose(result[0], (1, 2, 0))


def _coordinate_maps(
    grid: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    interpolated = _interpolate_grid(grid, width, height)
    map_x = ((interpolated[..., 0] + 1.0) / 2.0) * (width - 1)
    map_y = ((interpolated[..., 1] + 1.0) / 2.0) * (height - 1)
    return map_x.astype(np.float32), map_y.astype(np.float32)


def _grid_is_near_identity(grid: np.ndarray, width: int, height: int) -> bool:
    """Check identity on the tiny 45x31 grid before allocating full-res maps."""
    gh, gw = grid.shape[:2]
    xs = np.linspace(-1.0, 1.0, gw, dtype=np.float32)[None, :]
    ys = np.linspace(-1.0, 1.0, gh, dtype=np.float32)[:, None]
    max_dx = float(np.abs(grid[..., 0] - xs).max()) * 0.5 * max(0, width - 1)
    max_dy = float(np.abs(grid[..., 1] - ys).max()) * 0.5 * max(0, height - 1)
    return bool(max(max_dx, max_dy) < 1.0)


def _is_near_identity(map_x: np.ndarray, map_y: np.ndarray) -> bool:
    height, width = map_x.shape
    xs = np.arange(width, dtype=np.float32)[None, :]
    ys = np.arange(height, dtype=np.float32)[:, None]
    return bool(
        max(float(np.abs(map_x - xs).max()), float(np.abs(map_y - ys).max())) < 1.0
    )


def dewarp_page(image: np.ndarray, *, cancel_check=None) -> np.ndarray:
    """Return a flattened version of a photographed page."""
    height, width = image.shape[:2]
    # UVDoc's fixed 496x720 input expects a portrait page. Rotating a landscape
    # worksheet before inference avoids squashing wide tables/textures into a
    # portrait ratio; rotating the result back preserves its orientation.
    landscape = width > height
    source = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE) if landscape else image
    source_h, source_w = source.shape[:2]
    grid = model_grid(source, cancel_check=cancel_check)
    if _grid_is_near_identity(grid, source_w, source_h):
        return image
    # Bilinear interpolation attains its max displacement on grid vertices,
    # so the grid check above already covers the full-resolution maps.
    map_x, map_y = _coordinate_maps(grid, source_w, source_h)
    warped = cv2.remap(
        source,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if landscape:
        warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return warped
