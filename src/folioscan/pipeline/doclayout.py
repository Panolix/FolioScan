"""PP-DocLayoutV4 ONNX layout detection and Dual-Relation Reading Order decoding.

Identifies semantic regions (titles, multi-column text, sidebars, formulas,
tables, charts, figures, captions, headers, footnotes, page numbers) and
reconciles local successor relations with global precedence into reading order.
"""

from __future__ import annotations

import heapq
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .. import gpu, models, settings

LABELS: tuple[str, ...] = (
    "abstract",
    "algorithm",
    "aside_text",
    "chart",
    "content",
    "display_formula",
    "doc_title",
    "figure_title",
    "footer",
    "footer_image",
    "footnote",
    "formula_number",
    "header",
    "header_image",
    "image",
    "inline_formula",
    "number",
    "paragraph_title",
    "reference",
    "reference_content",
    "seal",
    "table",
    "text",
    "vertical_text",
    "vision_footnote",
)

VISUAL_LABELS: frozenset[str] = frozenset(
    {"image", "chart", "table", "seal", "header_image", "footer_image"}
)
TITLE_LABELS: frozenset[str] = frozenset(
    {
        "doc_title",
        "paragraph_title",
        "figure_title",
        "table",
        "display_formula",
        "algorithm",
    }
)
MARGIN_LABELS: frozenset[str] = frozenset(
    {"header", "footer", "number", "header_image", "footer_image"}
)

_SESSION_LOCK = gpu.execution_lock()
_SESSION_KEY: tuple[str, tuple[str, ...]] | None = None
_SESSION: ort.InferenceSession | None = None


@dataclass(frozen=True)
class LayoutBlock:
    """One detected layout element in logical reading order."""

    label: str
    score: float
    bbox: tuple[int, int, int, int]
    query_idx: int

    @property
    def is_visual(self) -> bool:
        return self.label in VISUAL_LABELS


@dataclass(frozen=True)
class LayoutWarpParams:
    """Page-level warp prediction from PP-DocLayoutV4 output #5.

    ``roll_deg``/``shear_deg`` are degrees; ``kx``/``ky`` are the model's
    keystone (perspective) terms. Advisory/telemetry only: production layout
    geometry is never changed from these values.
    """

    roll_deg: float
    roll_confidence: float
    shear_deg: float
    kx: float
    ky: float

    def to_dict(self) -> dict[str, float]:
        return {
            "roll_deg": round(self.roll_deg, 3),
            "roll_confidence": round(self.roll_confidence, 3),
            "shear_deg": round(self.shear_deg, 3),
            "kx": round(self.kx, 4),
            "ky": round(self.ky, 4),
        }


def parse_warp_params(outs: object) -> LayoutWarpParams | None:
    """Extract the optional PP-DocLayoutV4 warp head (``outs[5]``) safely.

    Older exports/mocks may provide only five outputs; malformed or non-finite
    values are ignored so layout detection keeps working unchanged.
    """
    if outs is None:
        return None
    try:
        if len(outs) < 6:  # type: ignore[arg-type]
            return None
        raw = outs[5]  # type: ignore[index]
        if raw is None:
            return None
        values = np.asarray(raw, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    if values.size < 5 or not bool(np.isfinite(values[:5]).all()):
        return None
    return LayoutWarpParams(*(float(value) for value in values[:5]))


def model_file() -> Path:
    return settings.LAYOUT_DIR / "PP-DocLayoutV4.onnx"


def is_available() -> bool:
    return model_file().is_file()


def _verify_model_file(path: Path) -> bool:
    try:
        entries = models.manifest().get("files", [])
        expected = next(
            str(entry["sha256"])
            for entry in entries
            if entry.get("folder") == "layout" and entry.get("name") == path.name
        )
        return models.verify(path, expected)
    except (OSError, StopIteration, KeyError, TypeError):
        return False


def _session() -> ort.InferenceSession:
    global _SESSION, _SESSION_KEY
    path = model_file()
    providers = tuple(gpu.onnx_providers())
    key = (str(path), providers)
    if _SESSION is not None and _SESSION_KEY == key:
        return _SESSION
    if not _verify_model_file(path):
        raise RuntimeError(
            "PP-DocLayoutV4.onnx failed checksum verification; using geometric layout"
        )
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    _SESSION = gpu.create_inference_session(path, sess_options=opts)
    _SESSION_KEY = key
    return _SESSION


def bbox_overlap_metrics(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> tuple[float, float]:
    """Public wrapper for overlap metrics shared with ocr_layout."""
    return _bbox_overlap_metrics(a, b)


def order_blocks_column_coherent(
    blocks: list["LayoutBlock"], width: float, height: float
) -> list["LayoutBlock"]:
    """Public wrapper for column-coherent reading order."""
    return _order_blocks_column_coherent(blocks, width, height)


def _bbox_overlap_metrics(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> tuple[float, float]:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0, 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    iou = inter / (area_a + area_b - inter)
    contain = inter / min(area_a, area_b)
    return float(iou), float(contain)


def _priority_key(block: LayoutBlock) -> tuple[float, int]:
    # Within close confidence scores, prefer semantic titles/captions over generic text.
    semantic_bonus = 0.05 if block.label in TITLE_LABELS else 0.0
    return (round(block.score + semantic_bonus, 3), 0 if block.label == "text" else 1)


def _deduplicate_blocks(raw: list[LayoutBlock]) -> list[LayoutBlock]:
    ranked = sorted(raw, key=_priority_key, reverse=True)
    kept: list[LayoutBlock] = []
    for candidate in ranked:
        duplicate = False
        for existing in kept:
            # Never let artwork/figures suppress overlapping captions or text blocks, nor vice versa.
            if (candidate.label in {"image", "chart", "seal"}) != (
                existing.label in {"image", "chart", "seal"}
            ):
                continue
            # Decorative header/footer logos duplicate text headers; suppress if text header already covers them.
            iou, contain = _bbox_overlap_metrics(candidate.bbox, existing.bbox)
            if iou > 0.45 or contain > 0.80:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    # Suppress header_image/footer_image only when heavily overlapping a kept header/footer.
    text_margins = [b for b in kept if b.label in {"header", "footer"}]
    filtered: list[LayoutBlock] = []
    for blk in kept:
        if blk.label in {"header_image", "footer_image"} and any(
            _bbox_overlap_metrics(blk.bbox, m.bbox)[1] > 0.60 for m in text_margins
        ):
            continue
        filtered.append(blk)
    return filtered


def is_small_gutter_block(
    blk: LayoutBlock,
    width: int,
    height: int,
    body_blocks: list[LayoutBlock],
) -> bool:
    """True for tiny aside/number blocks sitting next to body text."""
    if blk.label not in {"aside_text", "number"}:
        return False
    x0, y0, x1, y1 = blk.bbox
    bw, bh = x1 - x0, y1 - y0
    cy = 0.5 * (y0 + y1)
    if not (
        bw < width * 0.035
        and bh < height * 0.025
        and 0.07 * height <= cy <= 0.95 * height
    ):
        return False
    outer_margin = x1 <= width * 0.10 or x0 >= width * 0.90
    return any(
        (outer_margin or max(bx0 - width * 0.03, x0) <= min(bx1 + width * 0.03, x1))
        and by0 - height * 0.01 <= cy <= by1 + height * 0.01
        for bx0, by0, bx1, by1 in (b.bbox for b in body_blocks)
    )


def _suppress_gutter_line_numbers(
    blocks: list[LayoutBlock], width: int, height: int
) -> list[LayoutBlock]:
    body_blocks = [
        b
        for b in blocks
        if b.label in {"text", "content", "abstract", "reference_content"}
    ]
    if not body_blocks:
        return blocks
    return [
        blk
        for blk in blocks
        if not is_small_gutter_block(blk, width, height, body_blocks)
    ]


def decode_reading_order(
    blocks: list[LayoutBlock], roor: np.ndarray, succ: np.ndarray
) -> list[LayoutBlock]:
    """Order blocks via PP-DocLayoutV4 S2R (global precedence + successor DAG)."""
    n = len(blocks)
    if n <= 1:
        return list(blocks)
    qs = [b.query_idx for b in blocks]
    rel = np.asarray(roor[np.ix_(qs, qs)], dtype=np.float64)
    suc = np.asarray(succ[np.ix_(qs, qs)], dtype=np.float64)
    suc_shift = suc - suc.max(axis=1, keepdims=True)
    suc_exp = np.exp(np.clip(suc_shift, -50.0, 0.0))
    suc_prob = suc_exp / suc_exp.sum(axis=1, keepdims=True)

    # rel[i, j] > 0 predicts i precedes j; sigmoid sum estimates how many blocks follow i.
    prec_score = (1.0 / (1.0 + np.exp(-np.clip(rel, -20.0, 20.0) / 3.0))).sum(axis=1)

    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for u in range(n):
        v = int(np.argmax(suc_prob[u]))
        if v != u and suc_prob[u, v] >= 0.55 and rel[u, v] > -2.0:
            adj[u].append(v)
            indeg[v] += 1

    heap: list[tuple[float, int]] = [
        (-float(prec_score[u]), u) for u in range(n) if indeg[u] == 0
    ]
    heapq.heapify(heap)
    order: list[int] = []
    seen: set[int] = set()
    while len(order) < n:
        if not heap:
            rem = max(
                (u for u in range(n) if u not in seen),
                key=lambda u: float(prec_score[u]),
            )
            heapq.heappush(heap, (-float(prec_score[rem]), rem))
        _, u = heapq.heappop(heap)
        if u in seen:
            continue
        seen.add(u)
        order.append(u)
        for v in adj[u]:
            if v not in seen:
                indeg[v] -= 1
                if indeg[v] <= 0:
                    heapq.heappush(heap, (-float(prec_score[v]), v))
    return [blocks[u] for u in order]


def _cluster_x_overlap(
    items: list[LayoutBlock],
    overlap_ratio: float = 0.35,
    left_tol: float = 36.0,
) -> list[list[LayoutBlock]]:
    """Group blocks into columns by horizontal interval overlap.

    Blocks from neighbouring columns can bleed a few pixels into each other's
    x-range after detection; requiring a substantial overlap relative to the
    narrower block keeps such columns separate while still joining stacked
    paragraphs, headings and captions in the same column.
    """
    if len(items) <= 1:
        return [list(items)] if items else []
    parent = list(range(len(items)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    boxes = [b.bbox for b in items]
    for i in range(len(items)):
        ax0, _, ax1, _ = boxes[i]
        aw = max(1, ax1 - ax0)
        for j in range(i + 1, len(items)):
            bx0, _, bx1, _ = boxes[j]
            bw = max(1, bx1 - bx0)
            inter = min(ax1, bx1) - max(ax0, bx0)
            if inter <= 0:
                continue
            if inter / min(aw, bw) < overlap_ratio:
                continue
            width_ratio = max(aw, bw) / min(aw, bw)
            # Same column blocks share a left edge (headings, paragraphs,
            # captions) or have similar widths. Requiring one of the two
            # stops a wide note spanning two narrow columns from bridging them.
            center_close = abs((ax0 + ax1) * 0.5 - (bx0 + bx1) * 0.5) <= (
                0.22 * max(aw, bw)
            )
            if (
                abs(ax0 - bx0) <= left_tol
                or width_ratio <= 1.35
                or center_close
            ):
                union(i, j)
    groups: dict[int, list[LayoutBlock]] = {}
    for idx, block in enumerate(items):
        groups.setdefault(find(idx), []).append(block)
    return list(groups.values())


def _left_outer_margin_ids(
    items: list[LayoutBlock], width: float, height: float
) -> set[int]:
    """Identify a narrow, full-height outer-left sidebar column (glossary/tasks/sources).

    Textbook verso pages place glossaries, chronologies, source boxes or tasks
    in a narrow column hugging the left page edge, separate from the main prose
    and its headline. Reading that column before the page title is wrong. Only
    treat it as a sidebar when it hugs the edge, is clearly narrower than the
    main content, spans a substantial part of the page height and there is
    wider main content to its right.
    """
    if len(items) < 2:
        return set()
    candidates: list[LayoutBlock] = []
    for blk in items:
        x0, _, x1, _ = blk.bbox
        bw = x1 - x0
        if blk.label == "doc_title" or bw <= 0:
            continue
        if bw > width * 0.32:
            continue
        if x0 > width * 0.16 or x1 > width * 0.42:
            continue
        candidates.append(blk)
    if not candidates:
        return set()
    span_y = max(b.bbox[3] for b in candidates) - min(
        b.bbox[1] for b in candidates
    )
    if span_y < height * 0.30:
        return set()
    cand_ids = {id(b) for b in candidates}
    max_cw = max(b.bbox[2] - b.bbox[0] for b in candidates)
    max_x1 = max(b.bbox[2] for b in candidates)
    min_x0 = min(b.bbox[0] for b in candidates)
    span_x = max(1, max_x1 - min_x0)
    # The candidate column must be horizontally isolated from the main body.
    # A wide body block starting in the same x-range means these are fragments
    # of a normal text column, not an outer sidebar.
    for blk in items:
        if id(blk) in cand_ids:
            continue
        x0, _, x1, _ = blk.bbox
        overlap = max(0.0, min(max_x1, x1) - max(min_x0, x0))
        if overlap > span_x * 0.20:
            return set()
    for blk in items:
        if id(blk) in cand_ids or blk.label in {"image", "chart", "seal"}:
            continue
        x0, _, x1, _ = blk.bbox
        bw = x1 - x0
        if x0 >= max_x1 - width * 0.05 and bw >= max(
            width * 0.32, max_cw * 1.35
        ):
            return cand_ids
    return set()


def _visual_grid_order(
    items: list[LayoutBlock], width: int, height: int
) -> list[LayoutBlock] | None:
    """Row-major ordering for equal-sized poster/illustration grids with captions."""
    visual = [b for b in items if b.label in {"image", "chart"}]
    if len(visual) < 4:
        return None
    widths = [b.bbox[2] - b.bbox[0] for b in visual]
    heights = [b.bbox[3] - b.bbox[1] for b in visual]
    if min(widths) <= 0 or min(heights) <= 0:
        return None
    if max(widths) / min(widths) > 1.35 or max(heights) / min(heights) > 1.45:
        return None
    med_h = float(np.median(heights))
    med_w = float(np.median(widths))

    def y_center(b: LayoutBlock) -> float:
        return 0.5 * (b.bbox[1] + b.bbox[3])

    def x_center(b: LayoutBlock) -> float:
        return 0.5 * (b.bbox[0] + b.bbox[2])

    rows: list[list] = []
    for blk in sorted(visual, key=lambda b: (y_center(b), b.bbox[0])):
        cy = y_center(blk)
        if rows and abs(cy - rows[-1][0]) <= med_h * 0.45:
            rows[-1][1].append(blk)
            rows[-1][0] = float(
                np.mean([y_center(p) for p in rows[-1][1]])
            )
        else:
            rows.append([cy, [blk]])
    if len(rows) < 2 or any(len(r[1]) < 2 for r in rows):
        return None
    cols: list[list] = []
    for blk in sorted(visual, key=lambda b: (x_center(b), b.bbox[1])):
        cx = x_center(blk)
        if cols and abs(cx - cols[-1][0]) <= med_w * 0.50:
            cols[-1][1].append(blk)
            cols[-1][0] = float(
                np.mean([x_center(p) for p in cols[-1][1]])
            )
        else:
            cols.append([cx, [blk]])
    if len(cols) < 2:
        return None

    visual_ids = {id(b) for b in visual}
    attached: dict[int, list[LayoutBlock]] = {}
    for blk in visual:
        ax0, _, ax1, ay1 = blk.bbox
        aw = max(1, ax1 - ax0)
        caps: list[LayoutBlock] = []
        for other in items:
            if id(other) in visual_ids:
                continue
            if other.label not in {"vision_footnote", "figure_title"}:
                continue
            ox0, oy0, ox1, oy1 = other.bbox
            inter = min(ax1, ox1) - max(ax0, ox0)
            if inter <= 0.5 * min(aw, max(1, ox1 - ox0)):
                continue
            if (
                ay1 - 0.01 * height <= oy0 <= ay1 + 0.045 * height
                and oy1 <= ay1 + 0.10 * height
            ):
                caps.append(other)
        attached[id(blk)] = caps
    attached_ids = {id(c) for caps in attached.values() for c in caps}
    units: list[list[LayoutBlock]] = []
    for row in rows:
        for blk in sorted(row[1], key=lambda b: b.bbox[0]):
            caps = sorted(attached[id(blk)], key=lambda c: (c.bbox[1], c.bbox[0]))
            units.append([blk, *caps])
    remaining = [
        b
        for b in items
        if id(b) not in visual_ids and id(b) not in attached_ids
    ]
    rem_clusters = _cluster_x_overlap(
        remaining, left_tol=max(12.0, width * 0.015)
    )
    rem_clusters.sort(
        key=lambda col: sum(0.5 * (b.bbox[0] + b.bbox[2]) for b in col)
        / len(col)
    )
    ordered_remaining = [
        blk
        for col in rem_clusters
        for blk in sorted(col, key=lambda b: (b.bbox[1], b.bbox[0]))
    ]
    return [b for unit in units for b in unit] + ordered_remaining


def _order_blocks_column_coherent(
    blocks: list[LayoutBlock], width: float, height: float
) -> list[LayoutBlock]:
    """Enforce clean top->bottom column flow so sidebars/captions never interrupt prose."""
    if len(blocks) <= 1:
        return list(blocks)

    rank_map = {id(b): idx for idx, b in enumerate(blocks)}
    top_margins: list[LayoutBlock] = []
    bottom_margins: list[LayoutBlock] = []
    body: list[LayoutBlock] = []
    for blk in blocks:
        x0, y0, x1, y1 = blk.bbox
        bh = y1 - y0
        cy = 0.5 * (y0 + y1)
        is_thin = bh < height * 0.08
        if (
            blk.label in {"header", "number", "header_image"}
            and is_thin
            and cy < height * 0.19
        ):
            top_margins.append(blk)
        elif (
            blk.label in {"footer", "number", "footer_image"}
            and is_thin
            and cy > height * 0.86
        ):
            bottom_margins.append(blk)
        else:
            body.append(blk)

    top_margins.sort(
        key=lambda b: (b.bbox[1] // max(12, int(height * 0.015)), b.bbox[0])
    )
    bottom_margins.sort(key=lambda b: (b.bbox[1], b.bbox[0]))

    band_gap = max(18, int(round(height * 0.015)))
    inset_figure_labels = {"image", "chart", "seal", "figure_title"}

    def _partition_intervals(
        items: list[LayoutBlock], axis: int, tol: int, min_gap: int = 1
    ) -> list[list[LayoutBlock]]:
        # axis=0 -> horizontal x0..x1 intervals; axis=1 -> vertical y0..y1 bands
        spans: list[tuple[int, int, LayoutBlock]] = []
        for it in items:
            s0 = it.bbox[axis]
            s1 = it.bbox[axis + 2]
            if tol > 0:
                shrink = (
                    min(tol, max(0, (s1 - s0) // 6)) if (s1 - s0) > tol * 3 else 0
                )
            else:
                shrink = 0
            spans.append((s0 + shrink, s1 - shrink, it))
        spans.sort(key=lambda t: (t[0], t[1]))
        groups: list[list[LayoutBlock]] = []
        cur_end = -1
        cur_items: list[LayoutBlock] = []
        for s0, s1, it in spans:
            if cur_items and (s0 - cur_end) >= min_gap:
                groups.append(cur_items)
                cur_items = [it]
                cur_end = s1
            else:
                cur_items.append(it)
                cur_end = max(cur_end, s1)
        if cur_items:
            groups.append(cur_items)
        return groups

    def _leaf_sorted(items: list[LayoutBlock]) -> list[LayoutBlock]:
        return sorted(
            items,
            key=lambda b: (
                b.bbox[1],
                b.bbox[0],
                rank_map.get(id(b), 0),
            ),
        )

    def _spread_halves(
        items: list[LayoutBlock],
    ) -> tuple[list[LayoutBlock], list[LayoutBlock]] | None:
        """Split a two-page spread with a clean central gutter into page halves.

        A spread has independent left/right page columns sharing the same y
        coordinates; horizontal banding across the full width would hoist a
        right-page heading ahead of the left-page body. Only split when no
        block crosses the page centre and both halves carry real content.
        """
        if len(items) < 4 or width <= height * 1.15:
            # Two-page spreads are landscape; portrait two-column pages keep
            # their row/band ordering (e.g. 2x2 exercise-card grids).
            return None
        center = width * 0.5
        if any(
            b.bbox[0] < center < b.bbox[2]
            for b in items
        ):
            return None
        left = [b for b in items if b.bbox[2] <= center]
        right = [b for b in items if b.bbox[0] >= center]
        if len(left) < 2 or len(right) < 2:
            return None
        if max(b.bbox[2] for b in left) >= min(b.bbox[0] for b in right):
            return None
        min_span = height * 0.20
        for side in (left, right):
            if max(b.bbox[3] for b in side) - min(b.bbox[1] for b in side) < min_span:
                return None
        return left, right

    def _hoist_doc_titles(items: list[LayoutBlock]) -> list[LayoutBlock]:
        titles = [b for b in items if b.label == "doc_title"]
        if not titles:
            return items
        return [*titles, *(b for b in items if b.label != "doc_title")]

    used_spread_split = False

    def _order_zone(items: list[LayoutBlock], depth: int = 0) -> list[LayoutBlock]:
        nonlocal used_spread_split
        if len(items) <= 1 or depth > 16:
            return list(items)
        if depth == 0:
            margin_ids = _left_outer_margin_ids(items, width, height)
            if margin_ids:
                main_items = [b for b in items if id(b) not in margin_ids]
                margin_items = [b for b in items if id(b) in margin_ids]
                out = _order_zone(main_items, depth + 1) if main_items else []
                if margin_items:
                    out.extend(_order_zone(margin_items, depth + 1))
                return out
        spread = _spread_halves(items)
        if spread is not None:
            used_spread_split = True
            left, right = spread
            return [
                *_hoist_doc_titles(_order_zone(left, depth + 1)),
                *_hoist_doc_titles(_order_zone(right, depth + 1)),
            ]
        grid_order = _visual_grid_order(items, width, height)
        if grid_order is not None:
            return grid_order
        # 1) Real horizontal whitespace bands (full-width gaps >= ~2.6% height).
        # Separating bands first keeps stacked two-column lanes, full-width
        # figures/headings and aligned section rows in top-to-bottom order.
        bands = _partition_intervals(items, axis=1, tol=0, min_gap=band_gap)
        if len(bands) > 1:
            out: list[LayoutBlock] = []
            for band in bands:
                out.extend(_order_zone(band, depth + 1))
            return out
        # 2) A spanning block (full-width map/illustration/flowchart or a
        # full-width text/table block crossing the column gutter): keep the
        # block with any captions/labels inside it as one vertical unit, while
        # text columns above/below it keep their own column order. Treating
        # wide text blocks as normal column members lets them asymmetrically
        # merge with one column and push the other column past a block that
        # actually belongs below both.
        spanning_visuals = [
            b
            for b in items
            if (b.bbox[2] - b.bbox[0]) >= width * 0.60
            and (
                b.label in {"image", "chart", "seal"}
                or b.label
                in {
                    "text",
                    "content",
                    "abstract",
                    "reference_content",
                    "table",
                    "paragraph_title",
                    "doc_title",
                    "figure_title",
                    "vision_footnote",
                }
            )
        ]
        if spanning_visuals:
            sids = {id(b) for b in spanning_visuals}
            vy0 = min(b.bbox[1] for b in spanning_visuals)
            vy1 = max(b.bbox[3] for b in spanning_visuals)
            pad_top = height * 0.012
            caption_gap = height * 0.035
            loose: list[LayoutBlock] = list(spanning_visuals)
            above: list[LayoutBlock] = []
            below: list[LayoutBlock] = []
            ambiguous = False
            for blk in items:
                if id(blk) in sids:
                    continue
                x0, y0, x1, y1 = blk.bbox
                cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                bw = max(1, x1 - x0)
                containing = [
                    v
                    for v in spanning_visuals
                    if v.bbox[0] - 2 <= cx <= v.bbox[2] + 2
                    and v.bbox[1] - 2 <= cy <= v.bbox[3] + 2
                ]
                if containing:
                    # Labels/captions inside a spanning figure belong to it;
                    # an ordinary column block swallowed by a wide text/table
                    # box is ambiguous, so fall through to column clustering.
                    if any(
                        v.label in {"image", "chart", "seal"} for v in containing
                    ):
                        loose.append(blk)
                        continue
                    ambiguous = True
                    break
                if blk.label in {"vision_footnote", "figure_title"}:
                    attached = False
                    for v in spanning_visuals:
                        inter = min(x1, v.bbox[2]) - max(x0, v.bbox[0])
                        vw = max(1, v.bbox[2] - v.bbox[0])
                        if inter < 0.5 * min(bw, vw):
                            continue
                        gap_below = y0 - v.bbox[3]
                        gap_above = v.bbox[1] - y1
                        if -2 <= gap_below <= caption_gap or (
                            -2 <= gap_above <= caption_gap * 0.5
                        ):
                            attached = True
                            break
                    if attached:
                        loose.append(blk)
                        continue
                if y1 <= vy0 + pad_top:
                    above.append(blk)
                elif y0 >= vy1 - pad_top:
                    below.append(blk)
                else:
                    ambiguous = True
                    break
            if not ambiguous:
                out = []
                if above:
                    out.extend(_order_zone(above, depth + 1))
                out.extend(_leaf_sorted(loose))
                if below:
                    out.extend(_order_zone(below, depth + 1))
                return out
        # 3) Column clusters by horizontal interval overlap. Images/charts and
        # spanning blocks never form bridges; they are assigned to the column
        # they overlap most after the text columns are established.
        unassigned = [
            b for b in items if b.label in {"image", "chart", "seal"}
        ]
        unassigned_ids = {id(b) for b in unassigned}
        core = [b for b in items if id(b) not in unassigned_ids]
        clusters = _cluster_x_overlap(
            core, overlap_ratio=0.35, left_tol=max(12.0, width * 0.015)
        )
        if unassigned and clusters:
            for blk in unassigned:
                bx0, _, bx1, _ = blk.bbox
                overlap_scores = [
                    sum(
                        max(0.0, min(bx1, m.bbox[2]) - max(bx0, m.bbox[0]))
                        for m in col
                    )
                    for col in clusters
                ]
                if max(overlap_scores, default=0.0) > 0:
                    best = max(range(len(clusters)), key=overlap_scores.__getitem__)
                else:
                    bcx = 0.5 * (bx0 + bx1)
                    best = min(
                        range(len(clusters)),
                        key=lambda i: abs(
                            bcx
                            - sum(0.5 * (m.bbox[0] + m.bbox[2]) for m in clusters[i])
                            / len(clusters[i])
                        ),
                    )
                clusters[best].append(blk)
        elif unassigned and not clusters:
            clusters = [list(items)]
        if len(clusters) > 1:
            # Fold small clusters (short boxed labels beside a wide column)
            # into the wider column that contains them horizontally.
            def _xspan(col: list[LayoutBlock]) -> tuple[float, float]:
                return (
                    min(b.bbox[0] for b in col),
                    max(b.bbox[2] for b in col),
                )

            merged_any = True
            while merged_any and len(clusters) > 1:
                merged_any = False
                for i in range(len(clusters)):
                    ci = clusters[i]
                    cix0, cix1 = _xspan(ci)
                    ciw = max(1.0, cix1 - cix0)
                    for j, cj in enumerate(clusters):
                        if i == j:
                            continue
                        cjx0, cjx1 = _xspan(cj)
                        cjw = max(1.0, cjx1 - cjx0)
                        if (
                            ciw <= 0.5 * cjw
                            and cix0 >= cjx0 - width * 0.02
                            and cix1 <= cjx1 + width * 0.02
                        ):
                            cj.extend(ci)
                            clusters.pop(i)
                            merged_any = True
                            break
                    if merged_any:
                        break
            if len(clusters) > 1:
                clusters.sort(
                    key=lambda col: sum(
                        0.5 * (b.bbox[0] + b.bbox[2]) for b in col
                    )
                    / len(col)
                )
                if (
                    len(clusters) == 2
                    and all(b.label in inset_figure_labels for b in clusters[0])
                    and any(
                        b.label
                        in {"text", "content", "abstract", "paragraph_title"}
                        for b in clusters[1]
                    )
                ):
                    clusters = [clusters[1], clusters[0]]
                out = []
                for col in clusters:
                    out.extend(_order_zone(col, depth + 1))
                return out
        fallback = _cluster_x_overlap(
            items, overlap_ratio=0.35, left_tol=max(12.0, width * 0.015)
        )
        if len(fallback) > 1:
            fallback.sort(
                key=lambda col: sum(0.5 * (b.bbox[0] + b.bbox[2]) for b in col)
                / len(col)
            )
            out = []
            for col in fallback:
                out.extend(_leaf_sorted(col))
            return out
        return _leaf_sorted(items)

    ordered_body = _order_zone(body)
    # Lead with the page title even when a centred title separates into its own
    # x-cluster or overlaps a neighbouring column. On landscape two-page
    # spreads, each half already hoisted its own title above.
    if not used_spread_split:
        ordered_body = _hoist_doc_titles(ordered_body)
    return [*top_margins, *ordered_body, *bottom_margins]


def _merge_overlapping_blocks(blocks: list[LayoutBlock]) -> list[LayoutBlock]:
    """Merge blocks of the same family that cover largely the same region.

    The layout model occasionally emits two overlapping text boxes over a
    tightly wrapped callout card. OCR-ing both duplicates and garbles lines.
    Merging their bounding boxes keeps one clean OCR region.
    """
    body_labels = {"text", "content", "abstract", "reference_content"}
    visual_labels = {"image", "chart", "seal"}

    def family(label: str) -> str | None:
        if label in body_labels:
            return "body"
        if label in visual_labels:
            return "visual"
        return None

    merged = list(blocks)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        for i in range(len(merged)):
            a = merged[i]
            fam_a = family(a.label)
            if fam_a is None:
                continue
            ax0, ay0, ax1, ay1 = a.bbox
            aw, ah = max(1, ax1 - ax0), max(1, ay1 - ay0)
            for j in range(i + 1, len(merged)):
                b = merged[j]
                if family(b.label) != fam_a:
                    continue
                bx0, by0, bx1, by1 = b.bbox
                bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)
                ix = min(ax1, bx1) - max(ax0, bx0)
                iy = min(ay1, by1) - max(ay0, by0)
                if ix <= 0 or iy <= 0:
                    continue
                if ix / min(aw, bw) < 0.50 or iy / min(ah, bh) < 0.50:
                    continue
                keep = a if a.score >= b.score else b
                merged[i] = LayoutBlock(
                    label=keep.label,
                    score=max(a.score, b.score),
                    bbox=(
                        min(ax0, bx0),
                        min(ay0, by0),
                        max(ax1, bx1),
                        max(ay1, by1),
                    ),
                    query_idx=keep.query_idx,
                )
                merged.pop(j)
                changed = True
                break
            if changed:
                break
    return merged


def _merge_stacked_headings(blocks: list[LayoutBlock]) -> list[LayoutBlock]:
    """Join a two-line heading split into two adjacent paragraph_title blocks."""
    if len(blocks) <= 1:
        return blocks
    out: list[LayoutBlock] = []
    for blk in blocks:
        if (
            out
            and blk.label == "paragraph_title"
            and out[-1].label == "paragraph_title"
        ):
            prev = out[-1]
            px0, py0, px1, py1 = prev.bbox
            bx0, by0, bx1, by1 = blk.bbox
            ph, bh = max(1, py1 - py0), max(1, by1 - by0)
            pw, bw = max(1, px1 - px0), max(1, bx1 - bx0)
            gap = by0 - py1
            overlap = min(px1, bx1) - max(px0, bx0)
            if (
                -0.45 * min(ph, bh) <= gap <= max(6, 0.45 * min(ph, bh))
                and overlap >= 0.50 * min(pw, bw)
                and abs(px0 - bx0) <= max(14, 0.30 * min(pw, bw))
            ):
                out[-1] = LayoutBlock(
                    label="paragraph_title",
                    score=min(prev.score, blk.score),
                    bbox=(
                        min(px0, bx0),
                        min(py0, by0),
                        max(px1, bx1),
                        max(py1, by1),
                    ),
                    query_idx=prev.query_idx,
                )
                continue
        out.append(blk)
    return out


def _merge_adjacent_column_text(
    blocks: list[LayoutBlock], height: int
) -> list[LayoutBlock]:
    if len(blocks) <= 1:
        return blocks
    merged: list[LayoutBlock] = [blocks[0]]
    max_gap = max(12, int(round(height * 0.015)))
    for nxt in blocks[1:]:
        prev = merged[-1]
        if prev.label != "text" or nxt.label != "text":
            merged.append(nxt)
            continue
        px0, py0, px1, py1 = prev.bbox
        nx0, ny0, nx1, ny1 = nxt.bbox
        pw, nw = max(1, px1 - px0), max(1, nx1 - nx0)
        x_inter = max(0, min(px1, nx1) - max(px0, nx0))
        same_col = x_inter / min(pw, nw) >= 0.80 and max(pw, nw) / min(pw, nw) <= 1.25
        v_gap = ny0 - py1
        if same_col and -max_gap <= v_gap <= max_gap and ny0 >= py0:
            merged[-1] = LayoutBlock(
                label="text",
                score=min(prev.score, nxt.score),
                bbox=(min(px0, nx0), min(py0, ny0), max(px1, nx1), max(py1, ny1)),
                query_idx=prev.query_idx,
            )
        else:
            merged.append(nxt)
    return merged


def _split_vertical_overlaps(
    blocks: list[LayoutBlock], bgr: np.ndarray
) -> list[LayoutBlock]:
    """Resolve small vertical overlaps between stacked blocks at the whitest row valley."""
    if len(blocks) <= 1 or bgr.size == 0:
        return blocks
    updated = list(blocks)
    for i in range(len(updated)):
        a = updated[i]
        if a.is_visual:
            continue
        for j in range(len(updated)):
            if i == j:
                continue
            b = updated[j]
            if b.is_visual:
                continue
            ax0, ay0, ax1, ay1 = a.bbox
            bx0, by0, bx1, by1 = b.bbox
            if not (ay0 < by0 < ay1 < by1):
                continue
            x0, x1 = max(ax0, bx0), min(ax1, bx1)
            min_w = min(ax1 - ax0, bx1 - bx0)
            if x1 <= x0 or (x1 - x0) < 0.45 * min_w:
                continue
            ov_h = ay1 - by0
            if ov_h <= 0 or ov_h >= 0.80 * min(ay1 - ay0, by1 - by0):
                continue
            strip = bgr[by0:ay1, x0:x1]
            if strip.size == 0:
                continue
            roi = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
            paper = float(np.percentile(roi, 90))
            ink = np.maximum(0.0, paper - roi.astype(np.float32)).mean(axis=1)
            min_ink = float(ink.min())
            quiet = np.flatnonzero(ink <= min_ink + 2.5)
            split_offset = (
                int(round(float(np.median(quiet)))) if quiet.size else ov_h // 2
            )
            split_y = by0 + split_offset
            if split_y - ay0 >= 6 and by1 - (split_y + 1) >= 6:
                a = LayoutBlock(a.label, a.score, (ax0, ay0, ax1, split_y), a.query_idx)
                updated[i] = a
                updated[j] = LayoutBlock(
                    b.label, b.score, (bx0, split_y + 1, bx1, by1), b.query_idx
                )
    return updated


def detect_layout(
    bgr: np.ndarray,
    *,
    keep_tiny_numbers: bool = False,
    warp_out: dict[str, object] | None = None,
) -> list[LayoutBlock] | None:
    """Detect and order textbook layout blocks with PP-DocLayoutV4, or return None.

    ``keep_tiny_numbers=True`` keeps tiny aside/number blocks so OCR can decide
    from their recognized text whether they are gutter line numbers or real
    exercise labels (``1.``, ``a)``). When ``warp_out`` is provided, the
    optional fifth model output (``outs[5]``) is stored under ``"warp"`` as a
    :class:`LayoutWarpParams` (or ``None``); the block return contract is
    unchanged.
    """
    if bgr.size == 0 or not is_available():
        return None
    h, w = bgr.shape[:2]
    if h < 64 or w < 64:
        return None
    resampling = cv2.INTER_AREA if h > 800 or w > 800 else cv2.INTER_LINEAR
    resized_bgr = cv2.resize(bgr, (800, 800), interpolation=resampling)
    resized = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.transpose(resized, (2, 0, 1))[None, ...]
    im_shape = np.array([[800.0, 800.0]], dtype=np.float32)
    scale_factor = np.array([[800.0 / h, 800.0 / w]], dtype=np.float32)

    try:
        with _SESSION_LOCK:
            sess = _session()
            outs = sess.run(
                None,
                {"im_shape": im_shape, "image": blob, "scale_factor": scale_factor},
            )
    except Exception as exc:  # noqa: BLE001 - fall back to geometric XY-cut layout cleanly
        logging.getLogger(__name__).warning(
            "PP-DocLayoutV4 inference failed (%s); falling back to geometric layout",
            exc,
        )
        return None

    boxes = outs[0]
    count = min(int(outs[1][0]), len(boxes))
    q_indices = outs[2][0]
    roor = outs[3][0]
    succ = outs[4][0]
    warp = parse_warp_params(outs)
    if warp_out is not None:
        warp_out["warp"] = warp

    raw: list[LayoutBlock] = []
    for idx in range(count):
        cid = int(boxes[idx, 0])
        if cid < 0 or cid >= len(LABELS):
            continue
        label = LABELS[cid]
        score = float(boxes[idx, 1])
        min_score = 0.45 if label in TITLE_LABELS | {"image", "chart"} else 0.48
        if score < min_score:
            continue
        pts = boxes[idx, 2:10].reshape(4, 2)
        x0 = max(0, min(w, int(np.floor(pts[:, 0].min()))))
        y0 = max(0, min(h, int(np.floor(pts[:, 1].min()))))
        x1 = max(0, min(w, int(np.ceil(pts[:, 0].max()))))
        y1 = max(0, min(h, int(np.ceil(pts[:, 1].max()))))
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        raw.append(LayoutBlock(label, score, (x0, y0, x1, y1), int(q_indices[idx])))

    if not raw:
        return []
    deduped = _merge_overlapping_blocks(_deduplicate_blocks(raw))
    cleaned = (
        deduped if keep_tiny_numbers else _suppress_gutter_line_numbers(deduped, w, h)
    )
    ordered = decode_reading_order(cleaned, roor, succ)
    coherent = _order_blocks_column_coherent(ordered, w, h)
    coherent = _merge_stacked_headings(coherent)
    merged = _merge_adjacent_column_text(coherent, h)
    return _split_vertical_overlaps(merged, bgr)


def detect_layout_with_warp(
    bgr: np.ndarray, *, keep_tiny_numbers: bool = False
) -> tuple[list[LayoutBlock] | None, LayoutWarpParams | None]:
    """Like :func:`detect_layout`, also returning optional warp-head telemetry.

    When the loaded model exposes only the original five outputs, or its warp
    tensor is malformed, the second item is ``None`` while blocks are still
    returned normally.
    """
    warp_out: dict[str, object] = {}
    blocks = detect_layout(
        bgr, keep_tiny_numbers=keep_tiny_numbers, warp_out=warp_out
    )
    warp = warp_out.get("warp")
    return blocks, warp if isinstance(warp, LayoutWarpParams) else None


def has_complex_layout(blocks: list[LayoutBlock], width: int, height: int) -> bool:
    """Return True when the page has multi-column, inset-figure, table, or mixed layout."""
    body = [
        b
        for b in blocks
        if not (
            b.label in MARGIN_LABELS
            and (b.bbox[3] - b.bbox[1]) < height * 0.08
            and (b.bbox[1] < height * 0.14 or b.bbox[3] > height * 0.86)
        )
    ]
    if len(body) <= 1:
        return False
    # If the entire non-margin content is a single table/block, keep single-pass row order.
    non_margin_labels = {b.label for b in body}
    if any(b.label in {"image", "chart"} for b in body) and non_margin_labels - {
        "image",
        "chart",
    }:
        return True
    for i, a in enumerate(body):
        ax0, ay0, ax1, ay1 = a.bbox
        aw, ah = max(1, ax1 - ax0), max(1, ay1 - ay0)
        for b in body[i + 1 :]:
            bx0, by0, bx1, by1 = b.bbox
            bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)
            y_ov = max(0, min(ay1, by1) - max(ay0, by0))
            x_ov = max(0, min(ax1, bx1) - max(ax0, bx0))
            if y_ov >= 0.25 * min(ah, bh) and x_ov < 0.15 * min(aw, bw):
                return True
    return False
