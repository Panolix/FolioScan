"""Assemble processed page images into a PDF without re-encoding them."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import img2pdf
from pypdf import PdfReader

from .. import db, settings
from ..jobs import JobContext
from ..provenance import (
    checkpoint,
    file_hash_cached,
    output_pages,
    pdf_key,
    prep_key,
    project_for_job,
    reference_hash,
    reference_path,
    require_current_import,
    save_manifest_safe,
)


def write_image_pdf(destination: Path, project, images, *, page_boxes=None) -> None:
    long_mm = settings.page_long_edge_mm(
        project["page_size"], project["page_width_mm"], project["page_height_mm"]
    )
    image_paths = [str(image) for image in images]
    boxes = list(page_boxes) if page_boxes is not None else None
    if boxes is not None and len(boxes) != len(image_paths):
        raise ValueError("Page box count must match the image count")

    def page_layout(width_px, height_px, dpi):
        # JPEG JFIF rounds DPI to integers; preserve the physical long edge.
        scale = img2pdf.mm_to_pt(long_mm) / max(width_px, height_px)
        width, height = width_px * scale, height_px * scale
        return width, height, width, height

    if boxes is not None:
        box_iter = iter(boxes)

        def retry_layout(width_px, height_px, dpi):
            box_width, box_height = next(box_iter)
            box_width, box_height = float(box_width), float(box_height)
            if box_width <= 0 or box_height <= 0:
                raise ValueError("Page box dimensions must be positive")
            image_ratio = float(width_px) / float(height_px)
            box_ratio = box_width / box_height
            if image_ratio > box_ratio:
                image_width = box_width
                image_height = box_width / image_ratio
            else:
                image_width = box_height * image_ratio
                image_height = box_height
            return box_width, box_height, image_width, image_height

        layout = retry_layout
    else:
        layout = page_layout

    with destination.open("wb") as stream:
        img2pdf.convert(
            image_paths,
            outputstream=stream,
            title=project["title"],
            author=project["author"],
            subject="Digitized textbook",
            keywords="textbook, scan, OCR",
            creator="Textbook Scanner",
            producer="Textbook Scanner",
            layout_fun=layout,
        )


def build_pdf(project_id: int, ctx: JobContext) -> None:
    project = project_for_job(project_id, ctx)
    if project is None:
        raise RuntimeError("Project not found")
    require_current_import(project)
    checkpoint(ctx)
    imported = db.list_pages(project_id)
    pages = output_pages(project, imported)
    if not pages:
        raise RuntimeError("No preprocessed pages yet. Run preprocessing first.")
    calibration_hash = reference_hash(reference_path(project, imported))
    failed = [
        str(page["page_no"])
        for page in pages
        if page["status"] != "preprocessed"
        or not page["work_path"]
        or not Path(page["work_path"]).is_file()
        or not Path(page["source_path"]).is_file()
        or page["prep_revision"]
        != prep_key(project, page, calibration_hash=calibration_hash)
        or page["work_hash"] != file_hash_cached(Path(page["work_path"]))
    ]
    if failed:
        raise RuntimeError(
            "Cannot build an incomplete book. Reprocess page(s): " + ", ".join(failed)
        )

    root = Path(project["root_dir"])
    output = root / "out" / "book_raw.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    revision = pdf_key(project, pages)
    if (
        getattr(ctx, "cache", False)
        and project["pdf_revision"] == revision
        and output.is_file()
        and file_hash_cached(output) == project["raw_hash"]
    ):
        if len(PdfReader(output).pages) == len(pages):
            write_lore_sidecar(output, project, pages, stage="raw")
            ctx.progress(100, "Reused validated image-only PDF")
            return
    ctx.progress(10, f"Assembling {len(pages)} page(s)")
    temporary = output.with_name(f".book_raw-{uuid.uuid4().hex}.pdf")
    try:
        write_image_pdf(temporary, project, (page["work_path"] for page in pages))
        if len(PdfReader(temporary).pages) != len(pages):
            raise RuntimeError("PDF page count does not match the complete book")
        checkpoint(ctx)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    db.update_project(
        project_id,
        pdf_revision=revision,
        raw_hash=file_hash_cached(output),
        status="pdf_built",
    )
    write_lore_sidecar(output, project, pages, stage="raw")
    save_manifest_safe(project_id, ctx.log)
    ctx.progress(100, f"PDF written: {output}")


def _page_flag_list(raw_flags: object) -> list[str]:
    if not raw_flags:
        return []
    return [part.strip() for part in str(raw_flags).split(",") if part.strip()]


_REVIEW_SIDE_CAR_FLAGS = frozenset(
    {
        "glare_clipped",
        "glare_detected",
        "low_edge_confidence",
        "no_text",
        "low_text",
        "ocr_low_confidence",
        "manual_pending",
    }
)
_LOW_OCR_CONF_THRESHOLD = 0.72
_HIGH_PRIORITY_OCR_CONF_THRESHOLD = 0.55


def _page_glare_bbox_norm(page) -> list[float] | None:
    if "work_path" not in page.keys() or not page["work_path"]:
        return None
    glare_meta = Path(page["work_path"]).with_suffix(".glare.json")
    if not glare_meta.is_file():
        return None
    try:
        data = json.loads(glare_meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    bbox = data.get("glare_bbox_norm") if isinstance(data, dict) else None
    if (
        isinstance(bbox, list)
        and len(bbox) == 4
        and all(isinstance(v, (int, float)) for v in bbox)
        and 0.0 <= bbox[0] < bbox[2] <= 1.0
        and 0.0 <= bbox[1] < bbox[3] <= 1.0
    ):
        return [round(float(v), 4) for v in bbox]
    return None


def build_lore_sidecar(
    project,
    pages,
    *,
    ocr_confidences: dict[int, float] | None = None,
    ocr_warnings: dict[int, str] | None = None,
    stage: str | None = None,
    engine: str | None = None,
    languages: list[str] | None = None,
    ocr_revision: str | None = None,
    bookmark_count: int | None = None,
    table_count: int | None = None,
    used_before_curl_pages: set[int] | None = None,
) -> dict:
    """Build an additive JSON handoff manifest for downstream tools (Lore/TeacherPro).

    Captures per-page quality flags (glare, low-edge confidence, low OCR
    confidence), optional printed page labels, glare ROI bounds, rescue
    priority, and structured OCR confidence summaries without altering PDF encoding.
    """
    proj_keys = set(project.keys()) if hasattr(project, "keys") else set(project)
    first_printed = (
        project["first_printed_page"]
        if "first_printed_page" in proj_keys
        else None
    )
    items = []
    for index, page in enumerate(pages, start=1):
        page_no = int(page["page_no"])
        flags = _page_flag_list(page["flags"] if "flags" in page.keys() else "")
        warning = ocr_warnings.get(page_no) if ocr_warnings else None
        if warning and warning not in flags:
            flags.append(warning)
        conf = ocr_confidences.get(page_no) if ocr_confidences is not None else None
        if (
            conf is None
            and "ocr_confidence" in page.keys()
            and page["ocr_confidence"] is not None
        ):
            conf = float(page["ocr_confidence"])
        if (
            conf is not None
            and float(conf) < _LOW_OCR_CONF_THRESHOLD
            and "ocr_low_confidence" not in flags
        ):
            flags.append("ocr_low_confidence")
        needs_review = any(f in _REVIEW_SIDE_CAR_FLAGS for f in flags)
        entry: dict = {
            "pdf_page": index,
            "page_no": page_no,
            "flags": flags,
            "needs_review": needs_review,
        }
        if first_printed is not None:
            entry["printed_page"] = str(int(first_printed) + page_no - 1)
        if used_before_curl_pages and page_no in used_before_curl_pages:
            entry["used_before_curl"] = True
        if needs_review:
            has_glare_and_text_loss = "glare_clipped" in flags and (
                "low_text" in flags or "no_text" in flags
            )
            very_low_conf = (
                conf is not None and float(conf) < _HIGH_PRIORITY_OCR_CONF_THRESHOLD
            )
            entry["rescue_priority"] = (
                "high" if (has_glare_and_text_loss or very_low_conf) else "normal"
            )
        glare_bbox = _page_glare_bbox_norm(page)
        if glare_bbox is not None:
            entry["glare_bbox_norm"] = glare_bbox
        if conf is not None:
            entry["ocr_confidence"] = round(float(conf), 4)
        items.append(entry)
    payload: dict = {
        "schema_version": 1,
        "producer": "textbook-scanner",
        "title": str(project["title"] or ""),
        "author": str(project["author"] or ""),
        "page_count": len(items),
        "pages": items,
    }
    if stage:
        payload["stage"] = str(stage)
    if engine:
        payload["engine"] = str(engine)
    if languages:
        payload["languages"] = [str(lang) for lang in languages]
    if ocr_revision:
        payload["ocr_revision"] = str(ocr_revision)
    if bookmark_count is not None:
        payload["bookmark_count"] = int(bookmark_count)
    if table_count is not None:
        payload["table_count"] = int(table_count)
    return payload


def write_lore_sidecar(
    pdf_path: Path,
    project,
    pages,
    *,
    ocr_confidences: dict[int, float] | None = None,
    ocr_warnings: dict[int, str] | None = None,
    stage: str | None = None,
    engine: str | None = None,
    languages: list[str] | None = None,
    ocr_revision: str | None = None,
    bookmark_count: int | None = None,
    table_count: int | None = None,
    used_before_curl_pages: set[int] | None = None,
) -> Path:
    """Atomically write ``<pdf_stem>.lore-sidecar.json`` alongside ``pdf_path``."""
    sidecar_path = pdf_path.with_suffix(".lore-sidecar.json")
    payload = build_lore_sidecar(
        project,
        pages,
        ocr_confidences=ocr_confidences,
        ocr_warnings=ocr_warnings,
        stage=stage,
        engine=engine,
        languages=languages,
        ocr_revision=ocr_revision,
        bookmark_count=bookmark_count,
        table_count=table_count,
        used_before_curl_pages=used_before_curl_pages,
    )
    tmp = sidecar_path.with_name(f".{sidecar_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(sidecar_path)
    finally:
        tmp.unlink(missing_ok=True)
    return sidecar_path
