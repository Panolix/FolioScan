"""Add an invisible German text layer with OCRmyPDF."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.constants import PageLabelStyle

from .. import db, gpu, ocr_layout, settings  # noqa: F401 - Register layout plugin for direct OCR calls.
from ..jobs import JobContext, StageContext
from ..models import bundled_rapidocr_rec_type, ensure_file
from ..provenance import (
    TEXT_EXPORT_REVISION,
    checkpoint,
    dewarp_paths,
    export_file_stamp,
    file_hash,
    file_hash_cached,
    fingerprint,
    ocr_comparison_key,
    output_pages,
    pdf_key,
    prep_key,
    project_for_job,
    read_json,
    reference_hash,
    reference_path,
    require_current_import,
    save_manifest_safe,
    write_json,
)
from ..qa import (
    dehyphenate_text,
    ocr_page_warnings,
    phrase_check,
    split_sidecar_pages,
)
from ..versions import model_identity, runtime_versions
from .build_pdf import write_image_pdf, write_lore_sidecar


def _ensure_tessdata() -> None:
    """Keep a known-good local tessdata folder independent of Tesseract updates."""
    settings.ensure_tessdata()


def choose_engine(project, pages) -> str:
    requested = (project["ocr_engine"] or "auto").lower()
    if requested in ("tesseract", "rapidocr"):
        return requested
    comparison = read_json(Path(project["root_dir"]) / "out/ocr-comparison.json")
    if isinstance(comparison, dict) and comparison.get(
        "comparison_key"
    ) == ocr_comparison_key(project, pages):
        if (
            comparison.get("recommended_engine") == "tesseract"
            and settings.find_tesseract()
            and set(project["ocr_language"].split("+"))
            <= set(settings.tesseract_languages())
        ):
            return "tesseract"
    # Prefer the bundled engine for portable OCR, not as a claim that it wins
    # on every layout. Tesseract can recover text that neural detection misses,
    # while RapidOCR can give better sidebar ordering on other pages.
    try:
        import rapidocr  # noqa: F401

        return "rapidocr"
    except Exception:
        return "tesseract"


# OCRmyPDF parallelizes page OCR. Keep the cap conservative: RapidOCR keeps a
# model set per worker (~1.2 GB), and Tesseract gains little beyond a few
# workers on a local book. Parallel page OCR was verified to produce identical
# text and page images; threads avoid reloading RapidOCR models per process.
OCR_WORKER_CAPS = {"tesseract": 4, "rapidocr": 2}
# macOS RapidOCR runs on CoreML. Threaded OCRmyPDF workers share one engine
# behind the process-wide GPU execution lock, so their OCR calls are serialized
# (measured 10.2 s/page for 2 threads on an M1 Pro, 16 GB). Worker processes
# each own a CoreML engine and run concurrently: 6.98 s/page with 2 processes,
# 5.53 s/page with 4 + CPUAndGPU, with byte-identical OCR text/structured
# output and ~2.5-3 GB RAM per worker. Three workers is the safe default for
# 16 GB Apple Silicon.
MACOS_RAPIDOCR_WORKERS = 3
# Measured peak combined RSS on a 16 GB M1 Pro with 3 CoreML worker processes
# over a 12-page real batch was ~7.2 GB (~2.0-2.65 GB RSS per worker plus the
# OCRmyPDF parent). Cap process workers by host RAM so 8 GB Macs do not swap
# while 24/32 GB+ machines can keep more workers in flight.
MACOS_RAPIDOCR_WORKERS_MAX = 4
MACOS_RAPIDOCR_RAM_FRACTION = 0.55
MACOS_RAPIDOCR_WORKER_RSS_GB = 2.8


def macos_rapidocr_worker_cap(ram_gb: float | None = None) -> int:
    """Maximum safe concurrent CoreML RapidOCR process workers for host RAM."""
    if ram_gb is None or float(ram_gb) <= 0:
        return MACOS_RAPIDOCR_WORKERS
    budget_gb = float(ram_gb) * MACOS_RAPIDOCR_RAM_FRACTION
    cap = int(budget_gb // MACOS_RAPIDOCR_WORKER_RSS_GB)
    return max(1, min(MACOS_RAPIDOCR_WORKERS_MAX, cap))
# Windows RapidOCR runs on DirectML. Threaded OCRmyPDF workers share one engine
# behind the process-wide GPU execution lock, so their OCR calls serialize;
# worker processes each own an engine and run concurrently. A real 19-page book
# on an RTX 4090 / Ryzen 7 7800X3D went from 2.40 s/page (2 threads) to
# 1.82 s/page (3 processes), 1.49 s/page (4 processes) and 1.30 s/page
# (6 processes), with byte-identical sidecar/structured JSON and identical PDF
# text and rendered pixels. Each extra worker costs roughly 2.3 GB of peak
# dedicated VRAM on top of the existing ~5 GB engine footprint, so the default
# scales with detected dedicated GPU memory and falls back to threaded workers
# when fewer than two workers fit (or VRAM cannot be determined).
WINDOWS_RAPIDOCR_WORKERS = 6
WINDOWS_RAPIDOCR_VRAM_RESERVE_MB = 3500
WINDOWS_RAPIDOCR_VRAM_PER_WORKER_MB = 2300


def _windows_rapidocr_process_cap(vram_mb: int | None) -> int:
    """How many concurrent Windows RapidOCR process engines fit in GPU memory."""
    if vram_mb is None:
        return 0
    budget = int(vram_mb) - WINDOWS_RAPIDOCR_VRAM_RESERVE_MB
    if budget < 2 * WINDOWS_RAPIDOCR_VRAM_PER_WORKER_MB:
        return 0
    return min(
        WINDOWS_RAPIDOCR_WORKERS,
        budget // WINDOWS_RAPIDOCR_VRAM_PER_WORKER_MB,
    )


def ocr_worker_count(
    engine: str,
    cpu_count: int | None = None,
    *,
    platform: str | None = None,
    gpu_active: bool = False,
    vram_mb: int | None = None,
    ram_gb: float | None = None,
) -> int:
    cpus = max(1, cpu_count if cpu_count is not None else (os.cpu_count() or 1))
    platform = platform or sys.platform
    if platform == "win32" and engine == "rapidocr" and gpu_active:
        cap = _windows_rapidocr_process_cap(vram_mb)
        if cap >= 2:
            return max(1, min(cap, cpus))
    cap = (
        macos_rapidocr_worker_cap(ram_gb)
        if platform == "darwin" and engine == "rapidocr"
        else OCR_WORKER_CAPS.get(engine, 1)
    )
    return max(1, min(cap, cpus))


_UNSET = object()


def ocr_options(
    engine: str,
    languages: list[str],
    sidecar: Path,
    cpu_count: int | None = None,
    *,
    platform: str | None = None,
    gpu_active: object = _UNSET,
    vram_mb: object = _UNSET,
    ram_gb: object = _UNSET,
) -> dict:
    """Options verified to leave the OCR text and visible page images unchanged.

    `optimize=1` is OCRmyPDF's safe, lossless optimization. The phone-page A/B
    produced identical extracted text and zero rendered-pixel differences with
    `jobs=4`/`jobs=2` and `optimize=1` compared with the serial lossless path.
    On macOS and Windows DirectML RapidOCR uses OCRmyPDF worker processes
    instead of threads: the threaded path serializes every RapidOCR call behind
    the shared GPU execution lock, while separate processes each own an engine
    and run in parallel (measured ~1.5-2x faster with byte-identical OCR
    output). Windows scales its process-worker cap with dedicated GPU memory;
    CPU fallback and low-VRAM GPUs keep the threaded worker pool.
    """
    platform = platform or sys.platform
    if platform in ("win32", "darwin") and engine == "rapidocr":
        if gpu_active is _UNSET:
            gpu_active = gpu.is_gpu_onnx_active()
        if vram_mb is _UNSET:
            vram_mb = (
                gpu.dedicated_gpu_memory_mb()
                if platform == "win32" and gpu_active
                else None
            )
    else:
        gpu_active = bool(gpu_active) if gpu_active is not _UNSET else False
        vram_mb = None if vram_mb is _UNSET else vram_mb
    gpu_active_bool = bool(gpu_active)
    vram = int(vram_mb) if isinstance(vram_mb, (int, float)) else None
    if ram_gb is _UNSET:
        ram_value = (
            gpu.host_memory_gb()
            if platform == sys.platform == "darwin" and engine == "rapidocr"
            else None
        )
    else:
        ram_value = float(ram_gb) if isinstance(ram_gb, (int, float)) else None
    jobs = ocr_worker_count(
        engine,
        cpu_count,
        platform=platform,
        gpu_active=gpu_active_bool,
        vram_mb=vram,
        ram_gb=ram_value,
    )
    use_processes = platform == "darwin" and engine == "rapidocr" and gpu_active_bool
    if platform == "win32" and engine == "rapidocr":
        use_processes = (
            gpu_active_bool and jobs >= 2 and _windows_rapidocr_process_cap(vram) >= 2
        )
    options: dict = {
        "language": languages,
        "output_type": "pdf",
        "optimize": 1,
        "jobs": jobs,
        "use_threads": not use_processes,
        "sidecar": str(sidecar),
        "progress_bar": False,
    }
    if engine == "rapidocr":
        options["ocr_engine"] = "rapidocr"
        options["rapidocr_model_dir"] = str(settings.RAPIDOCR_DIR)
    return options


_DIRECT_ENV_LOCK = threading.Lock()
_MAX_PDF_HISTORY = 5


def _prune_pdf_history(history_dir: Path, keep: int = _MAX_PDF_HISTORY) -> None:
    if keep < 1 or not history_dir.is_dir():
        return
    pdfs = sorted(
        (p for p in history_dir.glob("*.pdf") if p.is_file() and not p.is_symlink()),
        key=lambda p: p.stat().st_mtime_ns,
        reverse=True,
    )
    for stale in pdfs[keep:]:
        try:
            stale.unlink(missing_ok=True)
        except OSError:
            pass


def ocr_document(
    source: Path,
    output: Path,
    sidecar: Path,
    engine: str,
    languages: list[str],
    ctx,
) -> None:
    """Run OCR in an owned child process so cancellation cannot damage published output."""
    env = settings.tesseract_env()
    structured_dir = Path(output).parent / "structured"
    structured_dir.mkdir(parents=True, exist_ok=True)
    env["FOLIOSCAN_STRUCTURED_DIR"] = str(structured_dir)
    if engine == "rapidocr":
        names = ["PP-OCRv6_det_small.onnx"]
        # A frozen bundle may intentionally ship only the small rec tier
        # (models.bundled_rapidocr_rec_type prefers medium when present).
        small_bundled = (
            getattr(sys, "frozen", False)
            and bundled_rapidocr_rec_type(settings.RAPIDOCR_DIR) == "small"
            and not (settings.RAPIDOCR_DIR / "PP-OCRv6_rec_medium.onnx").is_file()
        )
        if not small_bundled:
            names.append("PP-OCRv6_rec_medium.onnx")
        for name in names:
            ensure_file("rapidocr", name, getattr(ctx, "check_cancelled", None))
    try:
        ensure_file(
            "layout", "PP-DocLayoutV4.onnx", getattr(ctx, "check_cancelled", None)
        )
    except Exception as exc:  # noqa: BLE001 - fall back to geometric XY-cut offline
        ctx.log(f"Layout model unavailable ({exc}); using geometric layout fallback")
    if engine == "tesseract":
        _ensure_tessdata()
        if not settings.find_tesseract():
            raise RuntimeError(
                "Tesseract is not installed. Choose RapidOCR or install Tesseract 5"
            )
        missing = [
            lang
            for lang in languages
            if not (settings.TESSDATA_DIR / f"{lang}.traineddata").exists()
        ]
        if missing:
            raise RuntimeError("Missing Tesseract data: " + ", ".join(missing))
    kwargs = ocr_options(engine, languages, sidecar)
    ctx.log(
        f"OCRmyPDF: engine={engine}, languages={languages}, workers={kwargs['jobs']}"
    )
    checkpoint(ctx)
    if not hasattr(ctx, "check_cancelled"):
        # Direct pipeline callers can supply a minimal context, without a job manager.
        # Serialize process-global env mutation for thread safety (single-threaded fallback).
        import ocrmypdf

        settings.suppress_windows_console_popups()
        with _DIRECT_ENV_LOCK:
            previous = {
                key: os.environ.get(key)
                for key in (
                    "PATH",
                    "TESSDATA_PREFIX",
                    "FOLIOSCAN_STRUCTURED_DIR",
                )
            }
            try:
                for key in previous:
                    if key in env:
                        os.environ[key] = env[key]
                    else:
                        os.environ.pop(key, None)
                code = ocrmypdf.ocr(
                    str(source),
                    str(output),
                    plugins=["folioscan.ocr_layout"],
                    **kwargs,
                )
            finally:
                for key, value in previous.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
        if int(code):
            raise RuntimeError(f"OCR failed with exit code {code}")
        return
    request_file = output.parent / "request.json"
    progress_file = output.parent / "progress.json"
    write_json(
        request_file, {"input": str(source), "output": str(output), "options": kwargs}
    )
    env["FOLIOSCAN_OCR_PROGRESS"] = str(progress_file)
    command = (
        [sys.executable, "--ocr-worker"]
        if getattr(sys, "frozen", False)
        else [sys.executable, "-m", "folioscan.ocr_worker"]
    ) + [str(request_file)]
    log_path = output.parent / "ocr.log"
    last_progress = None
    with log_path.open("w", encoding="utf-8") as log:
        child = subprocess.Popen(
            command,
            stdout=log,
            stderr=log,
            env=env,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            start_new_session=sys.platform != "win32",
        )
        try:
            while child.poll() is None:
                checkpoint(ctx)
                if progress_file.is_file():
                    data = read_json(progress_file, {})
                    if (
                        isinstance(data, dict)
                        and data != last_progress
                        and isinstance(data.get("total"), (int, float))
                        and data["total"] > 0
                        and isinstance(data.get("current"), (int, float))
                    ):
                        last_progress = data
                        fraction = min(1, data["current"] / data["total"])
                        phase = data.get("phase") or "OCR"
                        percent = 10 + 75 * fraction if phase == "OCR" else 90
                        ctx.progress(
                            percent,
                            f"{phase}: {data['current']:g}/{data['total']:g} {data.get('unit') or 'units'}",
                        )
                time.sleep(0.2)
            if child.returncode:
                raise RuntimeError(
                    "OCR process failed: "
                    + log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                )
        finally:
            if child.poll() is None:
                if sys.platform == "win32":
                    subprocess.run(
                        ["taskkill", "/PID", str(child.pid), "/T", "/F"],
                        capture_output=True,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                        check=False,
                    )
                else:
                    try:
                        os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    if sys.platform == "win32":
                        child.kill()
                    else:
                        try:
                            os.killpg(child.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    child.wait()


def _read_ocr_pdf(path: Path, count: int):
    try:
        reader = PdfReader(path)
        if len(reader.pages) != count:
            raise RuntimeError("OCR output lost book pages")
        return reader, [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:
        raise RuntimeError(f"OCR output could not be validated: {exc}") from exc


def _retry_before_curl(
    project, pages, failed, directory, engine, languages, ctx, reader
):
    root = Path(project["root_dir"])
    selected = {}
    for index in failed:
        page = pages[index]
        page_flags = set(page["flags"].split(","))
        if not page_flags.intersection(("smart_dewarped", "neural_dewarped")):
            continue
        before, report_path = dewarp_paths(root, page)
        report = read_json(report_path)
        if (
            isinstance(report, dict)
            and report.get("status") == "accepted"
            and report.get("before_hash")
            and before.is_file()
            and file_hash(before) == report["before_hash"]
        ):
            selected[index] = before
    if not selected:
        return {}
    ctx.progress(90, "Retrying OCR on pages before curl correction")
    retry = directory / "retry"
    retry.mkdir()
    source, candidate = retry / "images.pdf", retry / "searchable.pdf"
    selected_indices = list(selected)
    selected_boxes = [
        (
            float(reader.pages[index].mediabox.width),
            float(reader.pages[index].mediabox.height),
        )
        for index in selected_indices
    ]
    write_image_pdf(
        source,
        project,
        [selected[index] for index in selected_indices],
        page_boxes=selected_boxes,
    )
    retry_ctx = StageContext(ctx, 90, 98) if isinstance(ctx, JobContext) else ctx
    ocr_document(source, candidate, retry / "text.txt", engine, languages, retry_ctx)
    retry_reader, texts = _read_ocr_pdf(candidate, len(selected))
    return {
        index: replacement
        for index, replacement, text in zip(
            selected_indices, retry_reader.pages, texts, strict=True
        )
        if text.strip()
        and not phrase_check(text, json.loads(pages[index]["expected_phrases"]))[
            "missing_phrases"
        ]
    }


def _set_printed_labels(writer, first: int, pages) -> None:
    start = 0
    number = first + pages[0]["page_no"] - 1
    for index, page in enumerate(pages[1:], 1):
        printed = first + page["page_no"] - 1
        if printed != number + index - start:
            writer.set_page_label(
                start, index - 1, PageLabelStyle.DECIMAL, start=number
            )
            start, number = index, printed
    writer.set_page_label(start, len(pages) - 1, PageLabelStyle.DECIMAL, start=number)


_HEADING_DECORATION = re.compile(r"[▶►▸▹◀◄]")
_HEADING_ENUMERATOR = re.compile(r"^(?:[A-Za-z]\)|\d{1,2}[.)])\s*")
_HEADING_BAD_PATTERNS = (
    re.compile(r"\w\+\w"),
    re.compile(r"(?:^|[\s(])-\w+-"),
    re.compile(r"[?!.]\s*\."),
    re.compile(r"^\d[A-ZÄÖÜ]"),
    re.compile(r"^\d+\s+[a-zäöüß]"),
    re.compile(r"[eE][aA][eE]|[aA][eE][aA]"),
)


def _heading_text_plausible(text: str) -> bool:
    """Reject obvious OCR gibberish before promoting text to a heading/bookmark."""
    if len(text) < 3 or len(text) > 110:
        return False
    if not re.search(r"[^\W\d_]", text):
        return False
    probe = _HEADING_ENUMERATOR.sub("", text)
    if probe and probe[0].islower():
        return False
    if any(pattern.search(text) for pattern in _HEADING_BAD_PATTERNS):
        return False
    for token in re.findall(r"[A-Za-zÄÖÜäöüß][A-Za-zÄÖÜäöüß'’\-]*", text):
        if len(token) > 3 and re.search(r"[a-zäöüß][A-ZÄÖÜ]", token):
            return False
        if re.search(r"[aeiouäöüAEIOUÄÖÜ]{4,}", token):
            return False
        if re.search(r"([A-Za-zÄÖÜäöüß])\1\1", token):
            return False
    return True


def _clean_heading_text(raw: str) -> str:
    text = _HEADING_DECORATION.sub(" ", (raw or "").strip())
    text = dehyphenate_text(text)
    text = re.sub(r"\s+", " ", text).strip(" \t-–—·•|:")
    if not _heading_text_plausible(text):
        return ""
    return text


def _structured_heading_text(item: dict) -> str:
    conf = item.get("confidence")
    if isinstance(conf, (int, float)):
        value = float(conf) / 100.0 if float(conf) > 1.0 else float(conf)
        if value < 0.87:
            return ""
    return _clean_heading_text(str(item.get("text") or ""))


def _header_is_page_title(item: dict) -> bool:
    """True for a left/centre page-banner header, false for top-right folios/branding."""
    if item.get("label") not in ("header", "header_image"):
        return False
    bbox = item.get("bbox")
    page_size = item.get("page_size")
    if (
        not isinstance(bbox, (list, tuple))
        or len(bbox) < 4
        or not isinstance(page_size, (list, tuple))
        or len(page_size) < 2
    ):
        return False
    try:
        x0, y0, x1, y1 = (float(v) for v in bbox[:4])
        page_w, page_h = float(page_size[0]), float(page_size[1])
    except (TypeError, ValueError):
        return False
    if page_w <= 0 or page_h <= 0:
        return False
    if x0 > page_w * 0.55:
        return False
    if (x1 - x0) < page_w * 0.09:
        return False
    return True


def _repeated_margin_texts(
    structured_pages: list[list[dict]], min_pages: int = 3
) -> set[str]:
    """Normalised texts repeated as running headers/footers in page margins."""
    hits: dict[str, set[int]] = {}
    for page_idx, items in enumerate(structured_pages):
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("label") not in (
                "header",
                "footer",
                "header_image",
                "footer_image",
            ):
                continue
            if _is_margin_item(item) is False:
                continue
            key = re.sub(r"\s+", " ", str(item.get("text") or "")).strip().casefold()
            if key:
                hits.setdefault(key, set()).add(page_idx)
    return {key for key, pages in hits.items() if len(pages) >= min_pages}


def _collect_structured_pages(structured_dir: Path, count: int) -> list[list[dict]]:
    pages_data: list[list[dict]] = []
    for idx in range(count):
        path = structured_dir / f"page_{idx:06d}.json"
        raw = read_json(path, [])
        pages_data.append(raw if isinstance(raw, list) else [])
    return pages_data


def _collect_layout_warp_telemetry(
    structured_dir: Path, count: int
) -> dict[int, dict]:
    """Read optional diagnostic PP-DocLayoutV4 warp telemetry written per page."""
    telemetry: dict[int, dict] = {}
    for idx in range(count):
        raw = read_json(structured_dir / f"page_{idx:06d}.warp.json")
        if not isinstance(raw, dict):
            continue
        flags = raw.get("flags")
        metrics = ("roll_deg", "roll_confidence", "shear_deg", "kx", "ky")
        if not isinstance(flags, list) or not all(
            isinstance(flag, str) for flag in flags
        ):
            continue
        if not all(
            isinstance(raw.get(key), (int, float))
            and not isinstance(raw.get(key), bool)
            and math.isfinite(float(raw[key]))
            for key in metrics
        ):
            continue
        telemetry[idx] = raw
    return telemetry


def _is_margin_item(item: dict) -> bool | None:
    """Return True/False when bbox metadata identifies a top/bottom margin block."""
    bbox = item.get("bbox")
    page_size = item.get("page_size")
    if (
        not isinstance(bbox, (list, tuple))
        or len(bbox) < 4
        or not isinstance(page_size, (list, tuple))
        or len(page_size) < 2
    ):
        return None
    try:
        y0, y1 = float(bbox[1]), float(bbox[3])
        page_h = float(page_size[1])
    except (TypeError, ValueError):
        return None
    if page_h <= 0.0:
        return None
    return bool(y1 <= page_h * 0.16 or y0 >= page_h * 0.84)


def _extract_pdf_bookmarks(
    structured_pages: list[list[dict]],
) -> list[tuple[int, int, str]]:
    raw_candidates: list[tuple[int, int, str, bool | None]] = []
    page_hits: dict[str, set[int]] = {}
    for page_idx, items in enumerate(structured_pages):
        for item in items:
            if not isinstance(item, dict):
                continue
            label = str(item.get("label") or "")
            promoted_header = label in ("header", "header_image") and _header_is_page_title(
                item
            )
            if label not in ("doc_title", "paragraph_title") and not promoted_header:
                continue
            title = _structured_heading_text(item)
            if not title:
                continue
            level = 0 if label in ("doc_title", "header", "header_image") else 1
            raw_candidates.append((page_idx, level, title, _is_margin_item(item)))
            page_hits.setdefault(title.casefold(), set()).add(page_idx)

    # Suppress running headers/footers that repeat identically across 3+ pages
    # AND sit in the top/bottom margin. Recurring body headings such as
    # "Übungen" or "Zusammenfassung" stay valid bookmarks.
    bookmarks: list[tuple[int, int, str]] = []
    seen_keys: set[tuple[int, str]] = set()
    for page_idx, level, title, in_margin in raw_candidates:
        if len(page_hits.get(title.casefold(), ())) >= 3:
            # Legacy structured files without bbox metadata keep the old guard.
            if in_margin is None or in_margin:
                continue
        key = (page_idx, title)
        if key in seen_keys:
            continue
        bookmarks.append((page_idx, level, title))
        seen_keys.add(key)
    return bookmarks


def _set_pdf_bookmarks(writer: PdfWriter, bookmarks: list[tuple[int, int, str]]) -> int:
    current_chapter = None
    count = 0
    for page_idx, level, title in bookmarks:
        if level == 0:
            current_chapter = writer.add_outline_item(title=title, page_number=page_idx)
        else:
            writer.add_outline_item(
                title=title,
                page_number=page_idx,
                parent=current_chapter,
            )
        count += 1
    return count


def _format_table_md(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    cols = max(len(r) for r in rows)
    if cols < 2:
        return ""

    def _esc(cell: str) -> str:
        cleaned = dehyphenate_text((cell or "").strip())
        return re.sub(r"\s+", " ", cleaned).replace("|", r"\|")

    norm = [[_esc(r[c] if c < len(r) else "") for c in range(cols)] for r in rows]
    header = "| " + " | ".join(norm[0]) + " |"
    sep = "| " + " | ".join(["---"] * cols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm[1:]]
    return "\n".join([header, sep, *body])


def _escape_md_math_dollars(text: str) -> str:
    """Escape literal '$' signs inside Markdown math blocks without double-escaping '\\$'."""
    return re.sub(r"(?<!\\)((?:\\\\)*)\$", r"\1\\$", text)


def _build_structured_markdown(
    book_title: str,
    structured_pages: list[list[dict]],
    texts: list[str],
    pages: list,
    first_printed: int | None,
) -> str:
    lines: list[str] = [f"# {book_title.strip() or 'Textbook'}", ""]
    skip_labels = {"footer", "number", "footer_image"}
    repeated_margin = _repeated_margin_texts(structured_pages)
    for idx, (page, raw_text) in enumerate(zip(pages, texts, strict=True)):
        display_no = (
            first_printed + int(page["page_no"]) - 1
            if first_printed is not None
            else int(page["page_no"])
        )
        lines.append(f"## Page {display_no}")
        lines.append("")
        items = structured_pages[idx] if idx < len(structured_pages) else []
        rendered_any = False
        for item in items:
            if not isinstance(item, dict):
                continue
            label = str(item.get("label") or "text")
            if label in skip_labels:
                continue
            if label in ("header", "header_image"):
                if not _header_is_page_title(item):
                    continue
                margin_key = (
                    re.sub(r"\s+", " ", str(item.get("text") or "")).strip().casefold()
                )
                if margin_key in repeated_margin:
                    continue
                heading = _structured_heading_text(item)
                if heading:
                    lines.append(f"### {heading}")
                    lines.append("")
                    rendered_any = True
                continue
            if label == "table" and isinstance(item.get("table_rows"), list):
                table_md = _format_table_md(item["table_rows"])
                if table_md:
                    lines.append(table_md)
                    lines.append("")
                    rendered_any = True
                    continue
            body = dehyphenate_text(str(item.get("text") or "").strip())
            collapsed = re.sub(r"[\s\u00a0]+", " ", body).strip()
            if label in ("image", "chart", "seal"):
                lines.append(f"*[Figure: {collapsed}]*" if collapsed else "*[Figure]*")
                lines.append("")
                rendered_any = True
                continue
            if label == "display_formula":
                if collapsed:
                    lines.append(f"$$\n{_escape_md_math_dollars(collapsed)}\n$$")
                else:
                    lines.append("*[Formula]*")
                lines.append("")
                rendered_any = True
                continue
            if label == "inline_formula":
                if collapsed:
                    lines.append(f"${_escape_md_math_dollars(collapsed)}$")
                    lines.append("")
                    rendered_any = True
                continue
            if not body:
                continue
            rendered_any = True
            if label == "doc_title":
                heading = _structured_heading_text(item)
                lines.append(f"### {heading}" if heading else body)
            elif label == "paragraph_title":
                heading = _structured_heading_text(item)
                lines.append(f"#### {heading}" if heading else body)
            elif label == "figure_title":
                lines.append(f"*{collapsed}*")
            elif label == "footnote":
                lines.append(f"> **Footnote:** {collapsed}")
            elif label in ("aside_text", "abstract"):
                lines.extend(f"> {line}" if line else ">" for line in body.splitlines())
            else:
                lines.append(body)
            lines.append("")
        if not rendered_any:
            fallback = dehyphenate_text((raw_text or "").strip())
            if fallback:
                lines.append(fallback)
                lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def seal_report(report: dict) -> dict:
    """Record a self-digest so damaged published reports are detected."""
    report.pop("report_digest", None)
    report["report_digest"] = fingerprint(report)
    return report


def _ocr_companions_valid(project, pages, revision: str, export_md: bool) -> bool:
    out = Path(project["root_dir"]) / "out"
    report = read_json(out / "report.json")
    if (
        not isinstance(report, dict)
        or report.get("ocr_revision") != revision
        or report.get("text_export_revision") != TEXT_EXPORT_REVISION
    ):
        return False
    report_pages = report.get("pages")
    if (
        report.get("page_count") != len(pages)
        or not isinstance(report_pages, list)
        or len(report_pages) != len(pages)
        or [p.get("page_no") for p in report_pages if isinstance(p, dict)]
        != [int(p["page_no"]) for p in pages]
    ):
        return False
    digest = report.get("report_digest")
    if not isinstance(digest, str) or digest != fingerprint(
        {key: value for key, value in report.items() if key != "report_digest"}
    ):
        return False
    companions = report.get("companion_files")
    if not isinstance(companions, dict):
        return False
    for key in ("txt", "md") if export_md else ("txt",):
        entry = companions.get(key)
        if not isinstance(entry, dict):
            return False
        try:
            contents = (out / f"book.{key}").read_bytes()
            text = contents.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            return False
        if (
            not text.strip()
            or len(contents) != entry.get("size")
            or hashlib.sha256(contents).hexdigest() != entry.get("sha256")
            or (key == "txt" and len(split_sidecar_pages(text)) != len(pages))
        ):
            return False
    return True


def _same_file_content(first: Path, second: Path) -> bool:
    """Cheaply detect an identical existing export without reading both fully twice."""
    try:
        if first.stat().st_size != second.stat().st_size:
            return False
    except OSError:
        return False
    return file_hash(first) == file_hash(second)


def _exclusive_publish_file(source: Path, destination: Path) -> bool:
    """Publish ``source`` at ``destination`` without ever overwriting a file.

    A temporary staged copy is linked/hard-linked atomically when the
    filesystem supports it; otherwise an O_CREAT|O_EXCL reservation ensures a
    competing file created after candidate selection is preserved.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}-{uuid.uuid4().hex[:8]}.tmp")
    try:
        shutil.copy2(source, temporary)
        try:
            os.link(temporary, destination)
            return True
        except FileExistsError:
            return False
        except OSError:
            pass
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        try:
            fd = os.open(destination, flags, 0o666)
        except FileExistsError:
            return False
        try:
            with os.fdopen(fd, "wb") as output, temporary.open("rb") as input_file:
                shutil.copyfileobj(input_file, output, 1024 * 1024)
        except BaseException:
            # Remove only the file this operation exclusively created.
            destination.unlink(missing_ok=True)
            raise
        return True
    finally:
        temporary.unlink(missing_ok=True)


def _publish_export_file(
    source: Path, target_dir: Path, name: str, *, start_index: int = 1
) -> tuple[Path, int, str]:
    """Return (published path, version index, 'created'|'identical')."""
    path = Path(name)
    preferred = target_dir / name
    for index in range(start_index, 10000):
        candidate = (
            preferred
            if index == 1
            else target_dir / f"{path.stem} ({index}){path.suffix}"
        )
        for _attempt in range(3):
            if candidate.exists():
                if _same_file_content(source, candidate):
                    return candidate, index, "identical"
                break
            if _exclusive_publish_file(source, candidate):
                return candidate, index, "created"
            # The candidate appeared during publication; re-check content.
        else:
            break
    raise OSError(f"Could not find a free export filename for {name}")


def _export_finished_pdf(
    project, output_pdf: Path, ctx: JobContext | StageContext
) -> Path | None:
    """Copy finished searchable PDF (and Markdown sidecar if enabled) to the configured folder.

    Existing files in the auto-export folder are never overwritten. Identical
    copies are left in place; a changed PDF is saved under a numbered name so
    earlier exports are preserved without asking.
    """
    export_dir = db.get_setting("default_output_dir", "").strip()
    if not export_dir or not output_pdf.is_file():
        return None
    target_dir = Path(export_dir)
    export_pdf_name, collided = db.export_filename_for(project, ".pdf")
    preferred = target_dir / export_pdf_name
    kept_existing = False
    md_dest: Path | None = None
    try:
        dest, pdf_index, pdf_outcome = _publish_export_file(
            output_pdf, target_dir, export_pdf_name
        )
        if pdf_outcome == "identical":
            ctx.log(f"Auto-export copy already up to date: {dest}")
        elif pdf_index == 1:
            if collided:
                ctx.log(
                    f"Another book shares '{db.pdf_filename_for(project['title'])}'; saved finished PDF to {dest}"
                )
            else:
                ctx.log(f"Saved finished PDF to {dest}")
        else:
            kept_existing = True
            ctx.log(
                f"Kept existing export {preferred}; saved finished PDF as new version {dest}"
            )
        export_md = (
            bool(project["export_markdown"])
            if "export_markdown" in project.keys()
            else False
        )
        source_md = output_pdf.parent / "book.md"
        if export_md and source_md.is_file():
            md_name, _ = db.export_filename_for(project, ".md")
            md_preferred = target_dir / md_name
            start_index = pdf_index if pdf_index > 1 else 1
            md_dest, md_index, md_outcome = _publish_export_file(
                source_md, target_dir, md_name, start_index=start_index
            )
            if md_outcome == "identical":
                ctx.log(f"Auto-export Markdown already up to date: {md_dest}")
            elif md_index == 1 or (md_index == start_index and pdf_index > 1):
                ctx.log(f"Saved structured Markdown to {md_dest}")
            else:
                kept_existing = True
                ctx.log(
                    f"Kept existing Markdown {md_preferred}; saved new version {md_dest}"
                )
        stamp = export_file_stamp(dest)
        exported_hash = file_hash(dest)
        if stamp != export_file_stamp(dest):
            raise OSError("Exported PDF changed during verification")
        write_json(
            Path(project["root_dir"]) / "out" / "export.json",
            {
                "default_output_dir": str(target_dir.resolve()),
                "pdf": str(dest.resolve()),
                "pdf_sha256": exported_hash,
                "pdf_stamp": stamp,
                "md": str(md_dest.resolve()) if md_dest is not None else "",
                "md_sha256": file_hash(md_dest) if md_dest is not None else "",
                "kept_existing": kept_existing,
            },
        )
        return dest.resolve()
    except OSError as exc:
        ctx.log(f"Could not save finished PDF to {target_dir}: {exc}")
        try:
            write_json(
                Path(project["root_dir"]) / "out" / "export.json",
                {
                    "default_output_dir": str(target_dir.resolve()),
                    "error": str(exc)[:300],
                },
            )
        except Exception:  # noqa: BLE001, S110 - warning is best-effort
            pass
        return None


_OCR_PAGE_CACHE_VERSION = 1


def _page_ocr_cache_key(
    page,
    engine: str,
    languages: list[str],
    runtime_now: dict,
    models_now: dict,
) -> str:
    return fingerprint(
        {
            "version": _OCR_PAGE_CACHE_VERSION,
            "work_hash": str(page["work_hash"]),
            "engine": engine,
            "languages": languages,
            "runtime": runtime_now,
            "models": models_now,
            "expected_phrases": str(page["expected_phrases"] or "[]"),
        }
    )


def _load_cached_ocr_page(cache_dir: Path, key: str) -> dict | None:
    pdf_path = cache_dir / f"{key}.pdf"
    meta_path = cache_dir / f"{key}.json"
    if not pdf_path.is_file() or not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("version") != _OCR_PAGE_CACHE_VERSION:
            return None
        if meta.get("pdf_sha256") != file_hash(pdf_path):
            return None
        reader = PdfReader(pdf_path)
        if len(reader.pages) != 1:
            return None
        page_obj = reader.pages[0]
        text = meta.get("text")
        structured = meta.get("structured")
        layout_warp = meta.get("layout_warp")
        if not isinstance(text, str) or not isinstance(structured, list):
            return None
        if layout_warp is not None and not isinstance(layout_warp, dict):
            layout_warp = None
        return {
            "page": page_obj,
            "text": text,
            "structured": structured,
            "used_before_curl": bool(meta.get("used_before_curl")),
            "layout_warp": layout_warp,
        }
    except Exception:  # noqa: BLE001 - corrupt cache entry falls back to OCR
        return None


def _save_cached_ocr_page(
    cache_dir: Path,
    key: str,
    page_obj,
    text: str,
    structured: list[dict],
    *,
    used_before_curl: bool = False,
    layout_warp: dict | None = None,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = cache_dir / f"{key}.pdf"
    meta_path = cache_dir / f"{key}.json"
    pdf_tmp = cache_dir / f".{key}-{uuid.uuid4().hex[:8]}.pdf.tmp"
    meta_tmp = cache_dir / f".{key}-{uuid.uuid4().hex[:8]}.json.tmp"
    try:
        writer = PdfWriter()
        writer.add_page(page_obj)
        with pdf_tmp.open("wb") as stream:
            writer.write(stream)
        pdf_sha = file_hash(pdf_tmp)
        payload = {
            "version": _OCR_PAGE_CACHE_VERSION,
            "pdf_sha256": pdf_sha,
            "text": text,
            "structured": structured,
            "used_before_curl": bool(used_before_curl),
            "layout_warp": layout_warp,
        }
        meta_tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        pdf_tmp.replace(pdf_path)
        meta_tmp.replace(meta_path)
    finally:
        pdf_tmp.unlink(missing_ok=True)
        meta_tmp.unlink(missing_ok=True)


def _save_ocr_cache_entries(
    cache_dir: Path,
    keys: list[str],
    reader: PdfReader,
    texts: list[str],
    structured_pages: list[list[dict]],
    replacements: dict[int, object],
    layout_warp: dict[int, dict],
) -> None:
    if len(keys) != len(reader.pages) or len(keys) != len(texts):
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    for idx, key in enumerate(keys):
        alternate = replacements.get(idx)
        page_obj = alternate if alternate is not None else reader.pages[idx]
        structured = structured_pages[idx] if idx < len(structured_pages) else []
        try:
            _save_cached_ocr_page(
                cache_dir,
                key,
                page_obj,
                texts[idx],
                structured,
                used_before_curl=idx in replacements,
                layout_warp=layout_warp.get(idx),
            )
        except OSError:
            pass


def _prune_ocr_cache(cache_dir: Path, keep_keys: set[str], max_entries: int) -> None:
    if not cache_dir.is_dir():
        return
    entries: list[tuple[float, str]] = []
    for meta_path in cache_dir.glob("*.json"):
        key = meta_path.stem
        try:
            mtime = meta_path.stat().st_mtime
        except OSError:
            continue
        entries.append((mtime, key))
    if len(entries) <= max_entries:
        return
    entries.sort(key=lambda item: item[0])
    overflow = len(entries) - max_entries
    removed = 0
    for _mtime, key in entries:
        if removed >= overflow:
            break
        if key in keep_keys:
            continue
        for ext in (".pdf", ".json"):
            try:
                (cache_dir / f"{key}{ext}").unlink(missing_ok=True)
            except OSError:
                pass
        removed += 1


def run_ocr(project_id: int, ctx: JobContext) -> None:
    project = project_for_job(project_id, ctx)
    if project is None:
        raise RuntimeError("Project not found")
    require_current_import(project)
    root = Path(project["root_dir"])
    raw_pdf = root / "out" / "book_raw.pdf"
    if not raw_pdf.exists():
        raise RuntimeError("book_raw.pdf is missing. Build the PDF first.")
    output_pdf = root / "out" / "book.pdf"
    imported = db.list_pages(project_id)
    pages = output_pages(project, imported)
    calibration_hash = reference_hash(reference_path(project, imported))
    for page in pages:
        if (
            page["status"] != "preprocessed"
            or not page["work_path"]
            or not Path(page["work_path"]).is_file()
            or not Path(page["source_path"]).is_file()
            or page["prep_revision"]
            != prep_key(project, page, calibration_hash=calibration_hash)
            or page["work_hash"] != file_hash_cached(Path(page["work_path"]))
        ):
            raise RuntimeError(
                "Processed pages are stale or incomplete. Run Process book before OCR"
            )
    if (
        not pages
        or project["pdf_revision"] != pdf_key(project, pages)
        or file_hash_cached(raw_pdf) != project["raw_hash"]
    ):
        raise RuntimeError("Image-only PDF is stale. Run Process book before OCR")

    engine = choose_engine(project, pages)
    language_value = (project["ocr_language"] or "deu").strip()
    languages = [part for part in language_value.split("+") if part] or ["deu"]
    proj_keys = set(project.keys()) if hasattr(project, "keys") else set(project)
    export_md = (
        bool(project["export_markdown"]) if "export_markdown" in proj_keys else False
    )
    revision = fingerprint(
        {
            "pipeline": 5,
            "runtime": runtime_versions(),
            "models": model_identity(),
            "raw": project["raw_hash"],
            "engine": engine,
            "languages": languages,
            "expectations": [p["expected_phrases"] for p in pages],
            "first_printed_page": project["first_printed_page"],
            "export_markdown": int(export_md),
        }
    )
    pdf_cache_valid = bool(
        getattr(ctx, "cache", False)
        and project["ocr_revision"] == revision
        and output_pdf.is_file()
        and file_hash(output_pdf) == project["output_hash"]
    )
    if pdf_cache_valid and _ocr_companions_valid(project, pages, revision, export_md):
        checkpoint(ctx)
        if not output_pdf.with_suffix(".lore-sidecar.json").is_file():
            cached_report = read_json(root / "out/report.json", {})
            cached_warnings = {
                int(entry["page_no"]): str(entry["warning"])
                for entry in (cached_report.get("pages") or [])
                if isinstance(entry, dict) and entry.get("warning")
            }
            cached_before_curl = {
                int(entry["page_no"])
                for entry in (cached_report.get("pages") or [])
                if isinstance(entry, dict) and entry.get("used_before_curl")
            }
            write_lore_sidecar(
                output_pdf,
                project,
                pages,
                ocr_warnings=cached_warnings,
                stage="ocr",
                engine=cached_report.get("engine") or engine,
                languages=cached_report.get("languages") or languages,
                ocr_revision=revision,
                used_before_curl_pages=cached_before_curl or None,
            )
        db.update_project(
            project_id,
            status="done",
            output_pdf=str(output_pdf),
            output_txt=str(root / "out/book.txt"),
            output_md=str(root / "out/book.md") if export_md else "",
        )
        _export_finished_pdf(project, output_pdf, ctx)
        ctx.progress(100, "Reused validated searchable PDF")
        return
    if pdf_cache_valid:
        ctx.log(
            "Refreshing older, missing or damaged text exports and checksums; rerunning OCR"
        )
    ctx.progress(10, f"OCR engine: {engine}, languages: {'+'.join(languages)}")
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    runtime_now = runtime_versions()
    models_now = model_identity()
    use_page_cache = bool(getattr(ctx, "cache", False))
    allow_page_cache_read = use_page_cache and not pdf_cache_valid
    cache_dir = root / "out" / "ocr_cache"
    page_cache_keys = [
        _page_ocr_cache_key(p, engine, languages, runtime_now, models_now)
        for p in pages
    ]
    cached_entries: dict[int, dict] = {}
    if allow_page_cache_read:
        for idx, key in enumerate(page_cache_keys):
            entry = _load_cached_ocr_page(cache_dir, key)
            if entry is not None:
                cached_entries[idx] = entry
    miss_indices = [idx for idx in range(len(pages)) if idx not in cached_entries]
    with tempfile.TemporaryDirectory(prefix=".ocr-", dir=root / "out") as directory:
        temporary = Path(directory)
        candidate = temporary / "book.pdf"
        sidecar = temporary / "book.txt"
        structured_dir = temporary / "structured"
        expectations = [json.loads(page["expected_phrases"]) for page in pages]
        if allow_page_cache_read and cached_entries and not miss_indices:
            ctx.log(
                f"Reusing cached OCR for all {len(pages)} page(s); skipping OCRmyPDF"
            )
            ctx.progress(85, f"Reusing cached OCR for {len(pages)} page(s)")
            writer = PdfWriter()
            texts = []
            structured_pages = []
            layout_warp = {}
            used_before_curl_idx: set[int] = set()
            for idx in range(len(pages)):
                entry = cached_entries[idx]
                writer.add_page(entry["page"])
                texts.append(entry["text"])
                structured_pages.append(entry["structured"])
                if entry["used_before_curl"]:
                    used_before_curl_idx.add(idx)
                if entry.get("layout_warp") is not None:
                    layout_warp[idx] = entry["layout_warp"]
            bookmarks = _extract_pdf_bookmarks(structured_pages)
            if project["first_printed_page"] is not None:
                _set_printed_labels(writer, project["first_printed_page"], pages)
            if bookmarks:
                added_bookmarks = _set_pdf_bookmarks(writer, bookmarks)
                ctx.log(f"Added {added_bookmarks} PDF chapter bookmark(s)")
            candidate = temporary / "validated.pdf"
            with candidate.open("wb") as stream:
                writer.write(stream)
            replacements = {idx: None for idx in used_before_curl_idx}
            sidecar.write_text("\n\f\n".join(texts), encoding="utf-8")
        elif allow_page_cache_read and cached_entries and miss_indices:
            ctx.log(
                f"Reusing cached OCR for {len(cached_entries)}/{len(pages)} page(s); "
                f"running OCR on {len(miss_indices)} changed page(s)"
            )
            raw_reader = PdfReader(raw_pdf)
            delta_raw = temporary / "delta_raw.pdf"
            delta_writer = PdfWriter()
            for idx in miss_indices:
                delta_writer.add_page(raw_reader.pages[idx])
            with delta_raw.open("wb") as stream:
                delta_writer.write(stream)
            delta_dir = temporary / "delta"
            delta_dir.mkdir()
            delta_out = delta_dir / "book.pdf"
            delta_sidecar = delta_dir / "book.txt"
            ocr_document(delta_raw, delta_out, delta_sidecar, engine, languages, ctx)
            delta_reader, delta_texts = _read_ocr_pdf(delta_out, len(miss_indices))
            delta_pages = [pages[idx] for idx in miss_indices]
            delta_expectations = [expectations[idx] for idx in miss_indices]
            delta_failed = [
                d_idx
                for d_idx, (text, phrases) in enumerate(
                    zip(delta_texts, delta_expectations, strict=True)
                )
                if not text.strip() or phrase_check(text, phrases)["missing_phrases"]
            ]
            delta_replacements = _retry_before_curl(
                project,
                delta_pages,
                delta_failed,
                delta_dir,
                engine,
                languages,
                ctx,
                delta_reader,
            )
            delta_structured = _collect_structured_pages(
                delta_dir / "structured", len(miss_indices)
            )
            delta_layout_warp = _collect_layout_warp_telemetry(
                delta_dir / "structured", len(miss_indices)
            )
            for replaced_d_idx in delta_replacements:
                if 0 <= replaced_d_idx < len(delta_structured):
                    delta_structured[replaced_d_idx] = []
                delta_layout_warp.pop(replaced_d_idx, None)
            if delta_replacements:
                patched_delta = PdfWriter(clone_from=delta_reader)
                for d_idx, alternate in delta_replacements.items():
                    if tuple(alternate.mediabox) != tuple(
                        delta_reader.pages[d_idx].mediabox
                    ):
                        raise RuntimeError(
                            "OCR retry changed page dimensions. Previous PDF kept"
                        )
                    patched_delta.remove_page(d_idx, clean=True)
                    patched_delta.insert_page(alternate, d_idx)
                delta_fixed_pdf = delta_dir / "validated.pdf"
                with delta_fixed_pdf.open("wb") as stream:
                    patched_delta.write(stream)
                delta_reader, delta_texts = _read_ocr_pdf(
                    delta_fixed_pdf, len(miss_indices)
                )
            _save_ocr_cache_entries(
                cache_dir,
                [page_cache_keys[idx] for idx in miss_indices],
                delta_reader,
                delta_texts,
                delta_structured,
                delta_replacements,
                delta_layout_warp,
            )
            delta_map = {orig_idx: d_idx for d_idx, orig_idx in enumerate(miss_indices)}
            writer = PdfWriter()
            texts = []
            structured_pages = []
            layout_warp = {}
            replacements = {}
            for idx in range(len(pages)):
                if idx in delta_map:
                    d_idx = delta_map[idx]
                    writer.add_page(delta_reader.pages[d_idx])
                    texts.append(delta_texts[d_idx])
                    structured_pages.append(
                        delta_structured[d_idx] if d_idx < len(delta_structured) else []
                    )
                    if d_idx in delta_replacements:
                        replacements[idx] = delta_replacements[d_idx]
                    if d_idx in delta_layout_warp:
                        layout_warp[idx] = delta_layout_warp[d_idx]
                else:
                    entry = cached_entries[idx]
                    writer.add_page(entry["page"])
                    texts.append(entry["text"])
                    structured_pages.append(entry["structured"])
                    if entry["used_before_curl"]:
                        replacements[idx] = None
                    if entry.get("layout_warp") is not None:
                        layout_warp[idx] = entry["layout_warp"]
            bookmarks = _extract_pdf_bookmarks(structured_pages)
            if project["first_printed_page"] is not None:
                _set_printed_labels(writer, project["first_printed_page"], pages)
            if bookmarks:
                added_bookmarks = _set_pdf_bookmarks(writer, bookmarks)
                ctx.log(f"Added {added_bookmarks} PDF chapter bookmark(s)")
            candidate = temporary / "validated.pdf"
            with candidate.open("wb") as stream:
                writer.write(stream)
            sidecar.write_text("\n\f\n".join(texts), encoding="utf-8")
        else:
            ocr_document(raw_pdf, candidate, sidecar, engine, languages, ctx)
            reader, texts = _read_ocr_pdf(candidate, len(pages))
            failed_indexes = [
                index
                for index, (text, phrases) in enumerate(
                    zip(texts, expectations, strict=True)
                )
                if not text.strip() or phrase_check(text, phrases)["missing_phrases"]
            ]
            replacements = _retry_before_curl(
                project, pages, failed_indexes, temporary, engine, languages, ctx, reader
            )
            structured_pages = _collect_structured_pages(structured_dir, len(pages))
            layout_warp = _collect_layout_warp_telemetry(structured_dir, len(pages))
            for replaced_idx in replacements:
                if 0 <= replaced_idx < len(structured_pages):
                    structured_pages[replaced_idx] = []
                layout_warp.pop(replaced_idx, None)
            bookmarks = _extract_pdf_bookmarks(structured_pages)
            if replacements or bookmarks or project["first_printed_page"] is not None:
                checkpoint(ctx)
                writer = PdfWriter(clone_from=reader)
                for index, alternate in replacements.items():
                    if tuple(alternate.mediabox) != tuple(reader.pages[index].mediabox):
                        raise RuntimeError(
                            "OCR retry changed page dimensions. Previous PDF kept"
                        )
                    writer.remove_page(index, clean=True)
                    writer.insert_page(alternate, index)
                if replacements:
                    writer.compress_identical_objects(remove_duplicates=False)
                if project["first_printed_page"] is not None:
                    _set_printed_labels(writer, project["first_printed_page"], pages)
                if bookmarks:
                    added_bookmarks = _set_pdf_bookmarks(writer, bookmarks)
                    ctx.log(f"Added {added_bookmarks} PDF chapter bookmark(s)")
                candidate = temporary / "validated.pdf"
                with candidate.open("wb") as stream:
                    writer.write(stream)
                # Only replacements alter page content streams; bookmarks and page
                # labels leave extracted text unchanged, so skip a full re-parse.
                if replacements:
                    _, texts = _read_ocr_pdf(candidate, len(pages))
            if use_page_cache:
                _save_ocr_cache_entries(
                    cache_dir,
                    page_cache_keys,
                    reader,
                    texts,
                    structured_pages,
                    replacements,
                    layout_warp,
                )
        if not any(text.strip() for text in texts):
            raise RuntimeError("OCR produced an empty text layer. Previous PDF kept")
        checks = [
            dict(
                page_no=p["page_no"],
                characters=len(text),
                warning=warning,
                used_before_curl=index in replacements,
                **phrase_check(text, phrases),
            )
            for index, (p, text, phrases, warning) in enumerate(
                zip(pages, texts, expectations, ocr_page_warnings(texts), strict=True)
            )
        ]
        for index, check in enumerate(checks):
            if index in layout_warp:
                check["layout_warp"] = layout_warp[index]
        failed = [str(check["page_no"]) for check in checks if check["missing_phrases"]]
        if failed:
            raise RuntimeError(
                "Expected phrases are missing on page(s) "
                + ", ".join(failed)
                + ". Compare OCR engines; previous PDF kept"
            )
        checkpoint(ctx)
        if replacements or not sidecar.is_file():
            sidecar.write_text(dehyphenate_text("\n\f\n".join(texts)), encoding="utf-8")
        else:
            raw_sidecar = sidecar.read_text(encoding="utf-8", errors="replace")
            sidecar.write_text(dehyphenate_text(raw_sidecar), encoding="utf-8")
        # Keep a bounded history of prior published PDFs before replacing.
        if output_pdf.is_file():
            history = root / "history/pdf"
            history.mkdir(parents=True, exist_ok=True)
            previous = history / f"{file_hash(output_pdf)}.pdf"
            if not previous.exists():
                shutil.copy2(output_pdf, previous)
            _prune_pdf_history(history, _MAX_PDF_HISTORY)
        md_temp = None
        if export_md:
            md_temp = temporary / "book.md"
            md_temp.write_text(
                _build_structured_markdown(
                    project["title"],
                    structured_pages,
                    texts,
                    pages,
                    project["first_printed_page"],
                ),
                encoding="utf-8",
            )
        companion_files = {
            "txt": {
                "sha256": file_hash(sidecar),
                "size": sidecar.stat().st_size,
            }
        }
        if md_temp is not None:
            companion_files["md"] = {
                "sha256": file_hash(md_temp),
                "size": md_temp.stat().st_size,
            }
        report_file = temporary / "report.json"
        report_payload = {
            "engine": engine,
            "language": languages,
            "pages": checks,
            "page_count": len(pages),
            "text_characters": sum(map(len, texts)),
            "ocr_revision": revision,
            "runtime": runtime_versions(),
            "model_identity": model_identity(),
            "companion_files": companion_files,
            "text_export_revision": TEXT_EXPORT_REVISION,
            "note": "Text counts are not OCR accuracy scores",
        }
        seal_report(report_payload)
        write_json(report_file, report_payload)
        # Publish the PDF last. If a viewer locks any sidecar, roll back already
        # promoted files rather than mixing a new PDF with old text/diagnostics.
        promote = [
            (sidecar, root / "out/book.txt"),
            (report_file, root / "out/report.json"),
            (candidate, output_pdf),
        ]
        if md_temp is not None:
            promote.insert(1, (md_temp, root / "out/book.md"))
        else:
            # Defer removing a stale Markdown export until the rest of the
            # publish transaction succeeds; rollback restores the snapshot.
            promote.append((None, root / "out/book.md"))
        old_files = {}
        completed = []
        for _, destination in promote:
            if destination.is_file():
                saved = temporary / ("old-" + destination.name)
                shutil.copy2(destination, saved)
                old_files[destination] = saved
        try:
            for source, destination in promote:
                checkpoint(ctx)
                if source is None:
                    destination.unlink(missing_ok=True)
                else:
                    source.replace(destination)
                completed.append(destination)
        except BaseException:
            for destination in reversed(completed):
                if destination in old_files:
                    old_files[destination].replace(destination)
                else:
                    destination.unlink(missing_ok=True)
            raise
    sidecar = root / "out/book.txt"
    md_out = root / "out/book.md"
    ocr_warnings = {
        int(check["page_no"]): str(check["warning"])
        for check in checks
        if check.get("warning")
    }
    ocr_confidences = _page_structured_confidences(pages, structured_pages)
    if ocr_confidences:
        with db.connect() as conn:
            conn.executemany(
                "UPDATE pages SET ocr_confidence = ? WHERE id = ?",
                [
                    (round(float(ocr_confidences[int(p["page_no"])]), 4), int(p["id"]))
                    for p in pages
                    if int(p["page_no"]) in ocr_confidences
                ],
            )
    table_count = sum(
        1
        for page_items in structured_pages
        for item in page_items
        if isinstance(item, dict) and item.get("label") == "table"
    )
    used_before_curl_pages = {
        int(check["page_no"])
        for check in checks
        if check.get("used_before_curl")
    }
    write_lore_sidecar(
        output_pdf,
        project,
        pages,
        ocr_confidences=ocr_confidences,
        ocr_warnings=ocr_warnings,
        stage="ocr",
        engine=engine,
        languages=languages,
        ocr_revision=revision,
        bookmark_count=len(bookmarks),
        table_count=table_count,
        used_before_curl_pages=used_before_curl_pages or None,
    )
    db.update_project(
        project_id,
        output_pdf=str(output_pdf),
        output_txt=str(sidecar) if sidecar.exists() else "",
        output_md=str(md_out) if (export_md and md_out.exists()) else "",
        status="done",
        ocr_revision=revision,
        output_hash=file_hash(output_pdf),
    )
    save_manifest_safe(project_id, ctx.log)
    if use_page_cache:
        _prune_ocr_cache(cache_dir, set(page_cache_keys), max(len(pages) * 2, 100))
    _export_finished_pdf(project, output_pdf, ctx)
    ctx.progress(100, f"Searchable PDF written: {output_pdf}")


def _page_structured_confidences(
    pages, structured_pages: list[list[dict]]
) -> dict[int, float]:
    out: dict[int, float] = {}
    for page, items in zip(pages, structured_pages):
        values = [
            float(item["confidence"])
            for item in items
            if isinstance(item, dict)
            and isinstance(item.get("confidence"), (int, float))
        ]
        if values:
            out[int(page["page_no"])] = round(sum(values) / len(values), 4)
    return out


def _mean_structured_confidence(structured_dir: Path) -> float | None:
    if not structured_dir.is_dir():
        return None
    values: list[float] = []
    for path in sorted(structured_dir.glob("*.json")):
        data = read_json(path)
        items = data.get("items") if isinstance(data, dict) else data
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict) and isinstance(
                item.get("confidence"), (int, float)
            ):
                values.append(float(item["confidence"]))
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def ocr_single_page(
    project_id: int,
    page_no: int,
    ctx: JobContext,
    *,
    engine_override: str | None = None,
) -> dict:
    """Run OCR on a single processed page and store the fresh preview result."""
    project = project_for_job(project_id, ctx)
    if project is None:
        raise RuntimeError("Project not found")
    page = db.get_page(project_id, page_no)
    if page is None:
        raise RuntimeError(f"Page {page_no} not found")
    if page["excluded"]:
        raise RuntimeError("Excluded pages cannot be OCR'd. Include it first.")
    if page["status"] == "reference":
        raise RuntimeError("The flat-field reference page cannot be OCR'd.")
    work_path = Path(page["work_path"]) if page["work_path"] else None
    if work_path is None or not work_path.is_file():
        raise RuntimeError(
            "Processed page image is missing. Update this page before running OCR."
        )
    requested_engine = engine_override or project["ocr_engine"] or "auto"
    engine = (
        choose_engine(project, [page])
        if requested_engine == "auto"
        else requested_engine
    )
    if engine not in ("rapidocr", "tesseract"):
        raise RuntimeError(f"Unsupported OCR engine: {engine}")
    languages = [
        lang for lang in (project["ocr_language"] or "deu").split("+") if lang
    ]
    ctx.progress(15, f"Running {engine} OCR on page {page_no}…")
    with tempfile.TemporaryDirectory(prefix="tbs-page-ocr-") as tmp:
        directory = Path(tmp)
        source_pdf = directory / "page.pdf"
        output_pdf = directory / "searchable.pdf"
        sidecar_txt = directory / "text.txt"
        write_image_pdf(source_pdf, project, [work_path])
        ocr_ctx = StageContext(ctx, 20, 90) if isinstance(ctx, JobContext) else ctx
        ocr_document(
            source_pdf, output_pdf, sidecar_txt, engine, languages, ocr_ctx
        )
        text = ""
        if sidecar_txt.is_file():
            text = sidecar_txt.read_text(encoding="utf-8", errors="replace").strip()
        if not text and output_pdf.is_file():
            reader = PdfReader(output_pdf)
            if reader.pages:
                text = (reader.pages[0].extract_text() or "").strip()
        confidence = _mean_structured_confidence(directory / "structured")
    phrases = json.loads(page["expected_phrases"] or "[]")
    if not isinstance(phrases, list):
        phrases = []
    check = phrase_check(text, phrases)
    result = {
        "page_no": page_no,
        "work_hash": page["work_hash"] or file_hash(work_path),
        "engine": engine,
        "language": project["ocr_language"],
        "text": text[:16000],
        "confidence": confidence,
        "phrase_check": check,
        "updated_at": db.now(),
    }
    db.update_page(page["id"], manual_ocr_json=json.dumps(result, ensure_ascii=False))
    if project["status"] in ("done", "pdf_built"):
        db.bump_status(project_id, "needs_ocr")
    save_manifest_safe(project_id, ctx.log)
    ctx.progress(100, f"OCR updated for page {page_no} ({engine})")
    return result
