"""SLANet-plus ONNX table structure recognition (optional, CPU-pinned, Apache-2.0).

Predicts HTML table grid topology and cell bounding boxes on blocks labeled
``table`` by PP-DocLayoutV4, then assigns OCR word tokens into the predicted
cells (expanding ``colspan`` / ``rowspan`` cleanly for Markdown export).
Falls back silently to ``None`` when the model file is unavailable or fails so
callers can use heuristic token clustering.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .. import gpu, models, settings

MODEL_FOLDER = "table"
MODEL_NAME = "slanet-plus.onnx"
_INPUT_SIZE = 488
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_COLSPAN_RE = re.compile(r'colspan="(\d+)"')
_ROWSPAN_RE = re.compile(r'rowspan="(\d+)"')

_SESSION_LOCK = threading.Lock()
_SESSION = None
_DICT_TOKENS: list[str] | None = None
_SESSION_KEY: tuple[str, int, int] | None = None


@dataclass(frozen=True)
class TableCell:
    row: int
    col: int
    rowspan: int
    colspan: int
    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1) in crop px


@dataclass(frozen=True)
class TableStructure:
    n_rows: int
    n_cols: int
    cells: list[TableCell]


def model_file() -> Path:
    return settings.TABLE_DIR / MODEL_NAME


def is_available() -> bool:
    return model_file().is_file()


def _session():
    global _SESSION, _DICT_TOKENS, _SESSION_KEY
    path = model_file()
    if not path.is_file():
        raise FileNotFoundError(f"SLANet-plus model not found: {path}")
    info = path.stat()
    key = (str(path), info.st_size, info.st_mtime_ns)
    if _SESSION is not None and _SESSION_KEY == key:
        return _SESSION, _DICT_TOKENS
    if any(
        e["folder"] == MODEL_FOLDER and e["name"] == MODEL_NAME
        for e in models.manifest().get("files", [])
    ):
        models.ensure_file(MODEL_FOLDER, MODEL_NAME)
    import onnxruntime as ort

    opts = ort.SessionOptions()
    # Silence benign Paddle2ONNX VerifyOutputSizes shape-merge warnings.
    opts.log_severity_level = 3
    opts.intra_op_num_threads = gpu.cpu_thread_count()
    opts.inter_op_num_threads = 1
    # Pinned to CPU: 7.8 MB graph runs in ~40-60 ms on CPU without GPU lock
    # contention or CoreML/DirectML compilation overhead.
    sess = ort.InferenceSession(
        str(path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    meta = sess.get_modelmeta().custom_metadata_map
    chars = (meta.get("character") or "").splitlines()
    if not chars:
        raise ValueError("slanet-plus.onnx is missing 'character' metadata dictionary")
    _DICT_TOKENS = ["sos", *chars, "eos"]
    _SESSION = sess
    _SESSION_KEY = key
    return _SESSION, _DICT_TOKENS


def _parse_structure_tokens(
    tokens: list[str], raw_boxes: list[tuple[float, float, float, float]]
) -> TableStructure | None:
    """Parse SLANet HTML token stream + cell boxes into row/col/span grid."""
    cells: list[TableCell] = []
    occupied: set[tuple[int, int]] = set()
    row_idx = -1
    col_idx = 0
    box_idx = 0
    max_cols = 0

    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == "<tr>":
            row_idx += 1
            col_idx = 0
        elif tok == "<td></td>" or tok == "<td>":
            if row_idx < 0:
                row_idx = 0
            while (row_idx, col_idx) in occupied:
                col_idx += 1
            bbox = raw_boxes[box_idx] if box_idx < len(raw_boxes) else (0.0, 0.0, 0.0, 0.0)
            box_idx += 1
            occupied.add((row_idx, col_idx))
            cells.append(TableCell(row_idx, col_idx, 1, 1, bbox))
            col_idx += 1
            max_cols = max(max_cols, col_idx)
        elif tok == "<td":
            if row_idx < 0:
                row_idx = 0
            rowspan = 1
            colspan = 1
            j = i + 1
            while j < n and tokens[j] != ">":
                m_c = _COLSPAN_RE.search(tokens[j])
                m_r = _ROWSPAN_RE.search(tokens[j])
                if m_c:
                    colspan = max(1, min(32, int(m_c.group(1))))
                if m_r:
                    rowspan = max(1, min(32, int(m_r.group(1))))
                j += 1
            i = j
            while (row_idx, col_idx) in occupied:
                col_idx += 1
            bbox = raw_boxes[box_idx] if box_idx < len(raw_boxes) else (0.0, 0.0, 0.0, 0.0)
            box_idx += 1
            for dr in range(rowspan):
                for dc in range(colspan):
                    occupied.add((row_idx + dr, col_idx + dc))
            cells.append(TableCell(row_idx, col_idx, rowspan, colspan, bbox))
            col_idx += colspan
            max_cols = max(max_cols, col_idx)
        i += 1

    if not cells or max_cols < 2:
        return None
    n_rows = max(c.row + c.rowspan for c in cells)
    if n_rows < 2:
        return None
    return TableStructure(n_rows=n_rows, n_cols=max_cols, cells=cells)


def recognize_table_structure(table_bgr: np.ndarray) -> TableStructure | None:
    """Run SLANet-plus on a BGR table crop; return ``None`` if unavailable/invalid."""
    if table_bgr is None or table_bgr.size == 0 or not is_available():
        return None
    ch, cw = table_bgr.shape[:2]
    if ch < 24 or cw < 24:
        return None
    scale = float(_INPUT_SIZE) / float(max(ch, cw))
    nw = max(1, round(cw * scale))
    nh = max(1, round(ch * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(table_bgr, (nw, nh), interpolation=interp)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
    canvas = np.zeros((_INPUT_SIZE, _INPUT_SIZE, 3), dtype=np.float32)
    canvas[:nh, :nw] = norm
    blob = np.transpose(canvas, (2, 0, 1))[None, ...]

    try:
        with _SESSION_LOCK:
            sess, dict_toks = _session()
            bboxes_out, probs_out = sess.run(None, {"x": blob})
    except Exception as exc:  # noqa: BLE001 - fall back to heuristic table clustering
        logging.getLogger(__name__).warning(
            "SLANet-plus table recognition failed (%s); using heuristic fallback", exc
        )
        return None

    preds = probs_out[0].argmax(axis=1)
    tokens: list[str] = []
    raw_boxes: list[tuple[float, float, float, float]] = []
    inv = float(_INPUT_SIZE) / scale
    for idx, tid in enumerate(preds):
        tid_i = int(tid)
        if tid_i < 0 or tid_i >= len(dict_toks):
            continue
        tok = dict_toks[tid_i]
        if tok == "eos":
            break
        if tok == "sos":
            continue
        tokens.append(tok)
        if tok in ("<td></td>", "<td", "<td>"):
            pts = bboxes_out[0][idx].reshape(4, 2) * inv
            x0 = float(np.clip(pts[:, 0].min(), 0.0, float(cw)))
            y0 = float(np.clip(pts[:, 1].min(), 0.0, float(ch)))
            x1 = float(np.clip(pts[:, 0].max(), x0, float(cw)))
            y1 = float(np.clip(pts[:, 1].max(), y0, float(ch)))
            raw_boxes.append((x0, y0, x1, y1))

    return _parse_structure_tokens(tokens, raw_boxes)


def assign_tokens_to_table_grid(
    structure: TableStructure,
    tokens: list[tuple[float, float, float, float, str]],
    origin: tuple[float, float] = (0.0, 0.0),
) -> list[list[str]]:
    """Assign OCR word tokens ``(x0, y0, x1, y1, text)`` into predicted table cells."""
    if not structure.cells or not tokens:
        return []
    ox, oy = float(origin[0]), float(origin[1])
    cell_boxes = [
        (
            c.bbox[0] + ox,
            c.bbox[1] + oy,
            c.bbox[2] + ox,
            c.bbox[3] + oy,
        )
        for c in structure.cells
    ]
    buckets: list[list[tuple[float, float, float, float, str]]] = [
        [] for _ in structure.cells
    ]
    for tok in tokens:
        tx0, ty0, tx1, ty1, _txt = tok
        tcx = 0.5 * (tx0 + tx1)
        tcy = 0.5 * (ty0 + ty1)
        best_idx = -1
        best_area = 0.0
        for idx, (bx0, by0, bx1, by1) in enumerate(cell_boxes):
            ix = min(tx1, bx1) - max(tx0, bx0)
            iy = min(ty1, by1) - max(ty0, by0)
            if ix > 0.0 and iy > 0.0:
                area = ix * iy
                if area > best_area:
                    best_area = area
                    best_idx = idx
        if best_idx < 0:
            # Nearest cell center fallback for words straddling outer padding.
            best_idx = min(
                range(len(cell_boxes)),
                key=lambda i: (
                    (tcx - 0.5 * (cell_boxes[i][0] + cell_boxes[i][2])) ** 2
                    + (tcy - 0.5 * (cell_boxes[i][1] + cell_boxes[i][3])) ** 2
                ),
            )
        buckets[best_idx].append(tok)

    grid: list[list[str]] = [
        ["" for _ in range(structure.n_cols)] for _ in range(structure.n_rows)
    ]
    for cell, items in zip(structure.cells, buckets, strict=True):
        if not items:
            continue
        # Order tokens top-to-bottom in line bands, then left-to-right.
        heights = sorted(max(4.0, t[3] - t[1]) for t in items)
        med_h = heights[len(heights) // 2]
        items_sorted = sorted(items, key=lambda t: (round((t[1] + t[3]) * 0.5 / max(4.0, med_h * 0.65)), t[0]))
        text = " ".join(t[4].strip() for t in items_sorted if t[4].strip()).strip()
        if not text:
            continue
        # Place text in top-left slot of spanned cell; leave spanned slots empty
        # so Markdown columns stay aligned without duplicating content.
        if 0 <= cell.row < structure.n_rows and 0 <= cell.col < structure.n_cols:
            grid[cell.row][cell.col] = text

    non_empty = [r for r in grid if any(c for c in r)]
    if len(non_empty) < 2:
        return []
    return non_empty
