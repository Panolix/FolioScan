"""Copy, rename, split and thumbnail source images."""

from __future__ import annotations

import json
import multiprocessing
import os
import re
import shutil
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .. import db, gpu, settings
from ..jobs import JobContext
from ..maintenance import cleanup_intermediates
from ..provenance import (
    checkpoint,
    file_hash,
    import_config,
    parse_json,
    project_for_job,
    read_json,
    save_manifest_safe,
)
from .calibration import geometry_path, save_geometry
from .orientation import (
    apply_rotation,
    detect_rotation,
    quick_verify_rotation,
    release_orientation_engine,
)
from .page_boundary import warp_boundary_image
from .page_geometry import (
    find_page_boundary,
    find_page_quad as find_page_quad,
    measure_page_quality,
    single_page_aspect,
)
from .spread import (
    bright_page_box,
    crop_box,
    detect_single_cover_quad,
    find_spine_x,
    page_aspect,
    spread_aspect,
    spread_page_boundaries,
    warp_spread_page,
)


def natural_key(path: Path) -> list[object]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def _boundary_fits_single_cover(
    boundary_quad: np.ndarray,
    cover_quad: np.ndarray | None,
    image_shape: tuple[int, ...],
) -> bool:
    """Return True when a generic single-page boundary matches a detected cover.

    Generic bright-page boundary fitting can latch onto a wide, light-colored
    wooden desk surrounding a smaller colored cover. Never let that desk
    boundary discard or expand past a detected portrait cover quad.
    """
    fh, fw = image_shape[:2]
    if fw <= 0 or fh <= 0:
        return False
    bq = np.asarray(boundary_quad, dtype=np.float32)
    bw = 0.5 * (
        float(np.linalg.norm(bq[1] - bq[0])) + float(np.linalg.norm(bq[2] - bq[3]))
    )
    bh = 0.5 * (
        float(np.linalg.norm(bq[3] - bq[0])) + float(np.linalg.norm(bq[2] - bq[1]))
    )
    b_area = max(0.0, float(cv2.contourArea(bq.reshape(-1, 1, 2))))
    if bw <= 1.0 or bh <= 1.0 or b_area <= 1.0:
        return False
    # A detected single cover in a landscape frame should never be replaced by
    # a landscape full-frame desk slab.
    if fw > fh * 1.1 and bw > fw * 0.84 and (bw / bh) > 1.08:
        return False
    if cover_quad is None:
        return True
    cq = np.asarray(cover_quad, dtype=np.float32)
    cw = 0.5 * (
        float(np.linalg.norm(cq[1] - cq[0])) + float(np.linalg.norm(cq[2] - cq[3]))
    )
    ch = 0.5 * (
        float(np.linalg.norm(cq[3] - cq[0])) + float(np.linalg.norm(cq[2] - cq[1]))
    )
    c_area = max(1.0, float(cv2.contourArea(cq.reshape(-1, 1, 2))))
    if cw <= 1.0 or ch <= 1.0:
        return True
    # Reject boundaries that dramatically expand beyond the cover quad (desk grab)
    # or flip orientation from portrait cover to landscape desk.
    if bw > cw * 1.18 or b_area > c_area * 1.24:
        return False
    if (cw / ch) < 0.98 and (bw / bh) > 1.05:
        return False
    # Require meaningful width/height overlap with the detected cover.
    bx0, bx1 = float(bq[:, 0].min()), float(bq[:, 0].max())
    by0, by1 = float(bq[:, 1].min()), float(bq[:, 1].max())
    cx0, cx1 = float(cq[:, 0].min()), float(cq[:, 0].max())
    cy0, cy1 = float(cq[:, 1].min()), float(cq[:, 1].max())
    iw = max(0.0, min(bx1, cx1) - max(bx0, cx0))
    ih = max(0.0, min(by1, cy1) - max(by0, cy0))
    inter = iw * ih
    union = max(1.0, (bx1 - bx0) * (by1 - by0) + (cx1 - cx0) * (cy1 - cy0) - inter)
    if (inter / union) < 0.72:
        return False
    return True


def _page_identity(page: dict | object) -> tuple[str, str, str]:
    return (
        page["original_hash"] or "",
        page["source_name"] or "",
        page["side"] or "single",
    )


def reconcile_page_order(
    records: list[dict], previous_pages: list[dict | object]
) -> None:
    """Give reimported records unique sort orders while preserving manual order.

    Naturally ordered books keep the newly generated sequential order (which
    inserts newly captured spreads between their filename neighbours).
    Manually reordered books keep the existing relative order and place new
    pages beside their nearest original neighbours from the generated order.
    """
    for index, record in enumerate(records, 1):
        record["sort_order"] = index
    if not records or not previous_pages:
        return
    previous_page_nos = [page["page_no"] for page in previous_pages]
    if all(
        left < right for left, right in zip(previous_page_nos, previous_page_nos[1:])
    ):
        return
    generated_ids = [_page_identity(record) for record in records]
    by_id = {_page_identity(record): record for record in records}
    old_ids = [
        _page_identity(page) for page in previous_pages if _page_identity(page) in by_id
    ]
    existing = set(old_ids)
    ordered_ids = list(old_ids)
    index = 0
    while index < len(generated_ids):
        if generated_ids[index] in existing:
            index += 1
            continue
        start = index
        while index < len(generated_ids) and generated_ids[index] not in existing:
            index += 1
        run = generated_ids[start:index]
        predecessor = next(
            (
                generated_ids[pos]
                for pos in range(start - 1, -1, -1)
                if generated_ids[pos] in existing
            ),
            None,
        )
        successor = next(
            (
                generated_ids[pos]
                for pos in range(index, len(generated_ids))
                if generated_ids[pos] in existing
            ),
            None,
        )
        if predecessor is not None:
            insert_at = ordered_ids.index(predecessor) + 1
        elif successor is not None:
            insert_at = ordered_ids.index(successor)
        else:
            insert_at = len(ordered_ids)
        ordered_ids[insert_at:insert_at] = run
    for sort_order, identity in enumerate(ordered_ids, 1):
        by_id[identity]["sort_order"] = sort_order


# Orientation verification OCR is serialized behind one shared GPU engine
# lock when run in threads. On macOS each worker process owns its CoreML engine
# and verifies photos concurrently (measured 1.73x on 12 real photos, 2.87 s/
# photo vs 4.98 s/photo, with identical results). Three workers is the safe
# default for 16 GB Apple Silicon.
ORIENTATION_PROCESS_WORKERS = 3
# Windows DirectML behaves the same way: worker processes each own an engine.
# On 22 real photos, 4 workers took 12.2 s vs 22.7 s threaded (1.86x) with
# identical orientation decisions; each worker uses ~1.3 GB peak dedicated
# VRAM. The process pool is only used for batches where its spawn cost pays off
# (>= 6 photos) and when at least two engines fit in detected GPU memory;
# smaller batches and low-VRAM/CPU systems keep the threaded pool.
WINDOWS_ORIENTATION_PROCESS_WORKERS = 4
WINDOWS_ORIENTATION_PROCESS_MIN_PHOTOS = 6
WINDOWS_ORIENTATION_VRAM_RESERVE_MB = 2500
WINDOWS_ORIENTATION_VRAM_PER_WORKER_MB = 1400


def orientation_worker_plan(
    total: int,
    cpu_count: int | None = None,
    *,
    platform: str | None = None,
    vram_mb: int | None = None,
) -> tuple[int, bool]:
    """Return (worker_count, use_process_pool) for import orientation checks."""
    cpus = max(1, cpu_count if cpu_count is not None else (os.cpu_count() or 1))
    total = max(1, int(total))
    platform = platform or sys.platform
    if platform == "darwin":
        workers = max(1, min(ORIENTATION_PROCESS_WORKERS, cpus, total))
        return workers, workers > 1
    thread_workers = max(1, min(4, cpus, total))
    if (
        platform == "win32"
        and total >= WINDOWS_ORIENTATION_PROCESS_MIN_PHOTOS
        and vram_mb is not None
        and cpus >= 2
    ):
        budget = int(vram_mb) - WINDOWS_ORIENTATION_VRAM_RESERVE_MB
        vram_cap = max(
            1,
            min(
                WINDOWS_ORIENTATION_PROCESS_WORKERS,
                budget // WINDOWS_ORIENTATION_VRAM_PER_WORKER_MB,
            ),
        )
        if vram_cap >= 2:
            return max(2, min(vram_cap, cpus, total)), True
    return thread_workers, False


def _orientation_executor(max_workers: int):
    """Separate GPU engine per process on macOS/Windows; threads elsewhere."""
    if sys.platform in ("darwin", "win32") and max_workers > 1:
        settings.suppress_windows_console_popups(patch_ocrmypdf=False)
        context = multiprocessing.get_context("spawn")
        return ProcessPoolExecutor(max_workers=max_workers, mp_context=context)
    return ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="orient")


def _probe_orientation(
    task: tuple[int, str, int | None, str, int | None],
) -> tuple[int, dict]:
    """Load one preview and verify/detect its orientation (picklable for spawn)."""
    idx, img_path, expected_angle, language, frame_index = task
    frame_bgr = load_preview_bgr(Path(img_path), max_side=1600, frame_index=frame_index)
    if expected_angle is not None:
        res = quick_verify_rotation(frame_bgr, expected_angle, language=language)
    else:
        res = detect_rotation(frame_bgr, detailed=True, language=language)
    if not isinstance(res, dict):
        res = {"angle": int(res), "status": "checked"}
    return idx, res


def _jpeg_has_non_upright_exif(path: Path) -> bool:
    """True when a JPEG carries an EXIF orientation tag that needs transposing."""
    try:
        with Image.open(path) as img:
            orientation = img.getexif().get(0x0112, 1)
        return int(orientation) not in (0, 1)
    except Exception:  # noqa: BLE001 - conservatively avoid raw copy
        return True


def tiff_frame_count(path: Path) -> int:
    """Return the frame count of a TIFF without decoding pixel data."""
    if path.suffix.lower() not in (".tif", ".tiff"):
        return 1
    try:
        with Image.open(path) as img:
            if img.format != "TIFF":
                return 1
            return max(1, int(getattr(img, "n_frames", 1)))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise RuntimeError(f"Could not verify TIFF frames: {path.name}") from exc


def _renamed_originals(previous, current, missing_names):
    """Match only unambiguous missing/new pairs; never deduplicate live files."""
    missing = set(missing_names)
    known = {item["name"] for item in previous}
    old, new = {}, {}
    for item in previous:
        if item["name"] in missing:
            old.setdefault(item["sha256"], []).append(item["name"])
    for item in current:
        if item["name"] not in known:
            new.setdefault(item["sha256"], []).append(item["name"])
    return {
        names[0]: new[digest][0]
        for digest, names in old.items()
        if len(names) == 1
        and len(new.get(digest, ())) == 1
        and Path(names[0]).suffix.lower() in settings.IMAGE_EXTS
        and Path(new[digest][0]).suffix.lower() in settings.IMAGE_EXTS
    }


def _convert_icc_to_srgb(rgb: Image.Image, icc_bytes: bytes | None) -> Image.Image:
    """Convert embedded wide-gamut ICC profiles (Display P3 / Adobe RGB) to sRGB."""
    if not icc_bytes:
        return rgb
    try:
        import io

        from PIL import ImageCms

        src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
        desc = (ImageCms.getProfileDescription(src_profile) or "").casefold()
        if "srgb" in desc and "display" not in desc and "p3" not in desc:
            return rgb
        dst_profile = ImageCms.createProfile("sRGB")
        return ImageCms.profileToProfile(
            rgb, src_profile, dst_profile, outputMode="RGB"
        )
    except Exception:  # noqa: BLE001 - corrupt/unsupported profiles fall back safely
        return rgb


def load_rgb(path: Path, frame_index: int | None = None) -> Image.Image:
    with Image.open(path) as img:
        if img.width * img.height > 80_000_000:
            raise ValueError(
                "Images above 80 megapixels exceed the safe processing budget"
            )
        if frame_index is not None:
            img.seek(int(frame_index))
        icc = img.info.get("icc_profile")
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        return _convert_icc_to_srgb(rgb, icc)


def load_preview_bgr(
    path: Path, max_side: int = 1800, frame_index: int | None = None
) -> np.ndarray:
    """Decode a downscaled BGR image quickly for lightweight geometric/orientation checks."""
    with Image.open(path) as img:
        if img.width * img.height > 80_000_000:
            raise ValueError(
                "Images above 80 megapixels exceed the safe processing budget"
            )
        if frame_index is not None:
            img.seek(int(frame_index))
        if max(img.size) > max_side * 2:
            img.draft("RGB", (max_side, max_side))
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        if max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)


def make_thumb_from_image(
    img: Image.Image,
    destination: Path,
    max_size: tuple[int, int] = (420, 560),
    *,
    in_place: bool = False,
) -> None:
    thumb = img if in_place else img.copy()
    thumb.thumbnail(max_size, Image.Resampling.LANCZOS)
    destination.parent.mkdir(parents=True, exist_ok=True)
    thumb.save(destination, "JPEG", quality=85, optimize=True)


def _estimated_import_bytes(paths: list[Path]) -> int:
    """Conservative staging estimate: archived originals + re-encoded source pages."""
    total = 0
    for path in paths:
        try:
            size = path.stat().st_size
        except OSError:
            continue
        # The camera original is archived as-is.
        total += size
        if path.suffix.lower() in settings.RAW_EXTS:
            # RAW files are archived untouched, never decoded to JPEG pages.
            continue
        try:
            with Image.open(path) as img:
                pixels = int(img.width) * int(img.height)
        except (OSError, ValueError, Image.DecompressionBombError):
            total += size * 2
            continue
        # q95 4:4:4 page re-encodes can exceed small source JPEGs, so estimate
        # from pixel count rather than trusting the compressed input size.
        total += max(size, int(pixels * 0.60))
    return total + 96 * 1024**2


def _geometry_base(
    frame_size: list[int], rotation: int, frame_index: int | None
) -> dict:
    geometry: dict = {"frame_size": frame_size, "rotation": rotation}
    if frame_index is not None:
        geometry["frame_index"] = int(frame_index)
    return geometry


def make_thumb(
    source: Path, destination: Path, max_size: tuple[int, int] = (420, 560)
) -> None:
    make_thumb_from_image(load_rgb(source), destination, max_size, in_place=True)


def import_images(
    project_id: int, ctx: JobContext, *, replace_source: bool = False
) -> None:
    project = project_for_job(project_id, ctx)
    if project is None:
        raise RuntimeError("Project not found")
    book = Path(project["root_dir"]).resolve()
    raw_source = (project["source_dir"] or "").strip()
    source = Path(raw_source).resolve() if raw_source else Path(project["source_dir"])
    if source == book or book in source.parents:
        raise RuntimeError(
            "Choose the camera folder, not a folder inside this book project"
        )
    raw_catalog = project["original_catalog"]
    archived_catalog = (
        []
        if raw_catalog is None
        or (isinstance(raw_catalog, str) and not raw_catalog.strip())
        else parse_json(raw_catalog, None)
    )
    if not isinstance(archived_catalog, list) or not all(
        isinstance(item, dict)
        and isinstance(item.get("name"), str)
        and item.get("name")
        and isinstance(item.get("path"), str)
        and item.get("path")
        and isinstance(item.get("sha256"), str)
        and len(item["sha256"]) == 64
        for item in archived_catalog
    ):
        raise RuntimeError(
            "Original camera catalog is unreadable; restore it from backup"
        )
    archived_by_name = {item["name"]: item for item in archived_catalog}
    source_changed = bool(
        project["import_source_dir"]
        and project["source_dir"] != project["import_source_dir"]
    )
    replace_source = bool(
        replace_source or getattr(ctx, "replace_source", False) or source_changed
    )
    available = (
        bool(raw_source) and source.is_dir() and not getattr(ctx, "use_archived", False)
    )
    if (
        raw_source
        and not available
        and (replace_source or project["source_dir"] != project["import_source_dir"])
    ):
        raise RuntimeError(
            "The new source folder does not exist. Choose a valid folder before importing"
        )
    missing_names = []
    verified_originals = {}
    expected_live_hashes: dict[Path, tuple[str, str]] = {}
    supported = settings.IMAGE_EXTS | settings.RAW_EXTS
    live_candidates: list[Path] = []
    if available:
        live_candidates = sorted(
            [
                p
                for p in source.iterdir()
                if p.is_file() and p.suffix.lower() in supported
            ],
            key=natural_key,
        )
        required = _estimated_import_bytes(live_candidates)
        if shutil.disk_usage(book).free < required:
            raise RuntimeError("Not enough free disk space to safely stage this import")
    if available:
        if archived_by_name and not replace_source:
            live_by_name = {p.name: p for p in live_candidates}
            used_names = {item["name"] for item in archived_catalog} | set(live_by_name)
            known_hashes = {item["sha256"] for item in archived_catalog}
            candidates = []
            names = {}
            reused_captures: list[tuple[Path, str]] = []

            def _next_disambiguated_name(original_name: str) -> str:
                stem = Path(original_name).stem
                suffix = Path(original_name).suffix
                counter = 2
                while True:
                    candidate_name = f"{stem}__{counter}{suffix}"
                    if candidate_name not in used_names:
                        used_names.add(candidate_name)
                        return candidate_name
                    counter += 1

            for item in archived_catalog:
                name = item["name"]
                live = live_by_name.get(name)
                if live is not None:
                    live_sha = file_hash(live)
                    verified_originals[live] = live_sha
                    if live_sha == item["sha256"]:
                        candidates.append(live)
                        names[str(live)] = name
                        expected_live_hashes[live] = (item["sha256"], name)
                        continue
                    # Reused camera filename (e.g. SD card counter reset): keep
                    # the archived page and its manual edits intact, and import
                    # the new capture under a disambiguated name unless its
                    # content is already in the book.
                    archived_path = book / item["path"]
                    if not archived_path.is_file():
                        raise RuntimeError(
                            f"Archived camera original is missing: {name}. Restore it from a backup"
                        )
                    digest = file_hash(archived_path)
                    if digest != item["sha256"]:
                        raise RuntimeError(
                            "An archived camera original has changed; restore it from backup"
                        )
                    candidates.append(archived_path)
                    names[str(archived_path)] = name
                    verified_originals[archived_path] = digest
                    if (
                        live_sha != project["flatfield_hash"]
                        and live_sha not in known_hashes
                    ):
                        alt_name = _next_disambiguated_name(name)
                        reused_captures.append((live, alt_name))
                        known_hashes.add(live_sha)
                        ctx.log(
                            f"{name}: source file content changed since it was archived; "
                            f"keeping the existing page and importing the new capture as {alt_name}"
                        )
                    else:
                        ctx.log(
                            f"{name}: source file content changed since it was archived; "
                            "keeping the existing page (new content is already archived)"
                        )
                    continue
                archived_path = book / item["path"]
                if not archived_path.is_file():
                    raise RuntimeError(
                        f"Archived camera original is missing: {name}. Restore it from a backup"
                    )
                digest = file_hash(archived_path)
                if digest != item["sha256"]:
                    raise RuntimeError(
                        "An archived camera original has changed; restore it from backup"
                    )
                candidates.append(archived_path)
                names[str(archived_path)] = name
                verified_originals[archived_path] = digest
                missing_names.append(name)
            new_names = []
            for live in live_candidates:
                if live.name not in archived_by_name:
                    candidates.append(live)
                    names[str(live)] = live.name
                    new_names.append(live.name)
            for live, alt_name in reused_captures:
                candidates.append(live)
                names[str(live)] = alt_name
                new_names.append(alt_name)
            if new_names:
                ctx.log(
                    f"Adding {len(new_names)} new camera capture(s) to the archived book"
                )
        else:
            candidates = list(live_candidates)
            names = {str(p): p.name for p in candidates}
            if replace_source and archived_by_name:
                live_names = {p.name for p in live_candidates}
                removed = [
                    item["name"]
                    for item in archived_catalog
                    if item.get("name") not in live_names
                ]
                ctx.log(
                    "Replacing the active source from the selected folder. Archived originals remain in the project"
                )
                if removed:
                    shown = ", ".join(removed[:5])
                    more = f" and {len(removed) - 5} more" if len(removed) > 5 else ""
                    ctx.log(
                        f"Pages from {len(removed)} file(s) no longer in the source folder will leave the active book: {shown}{more}"
                    )
    else:
        if not archived_catalog:
            raise RuntimeError(f"Source folder does not exist: {source}")
        candidates = []
        names = {}
        for item in archived_catalog:
            path = book / item["path"]
            digest = file_hash(path)
            if digest != item["sha256"]:
                raise RuntimeError(
                    "An archived camera original has changed; restore it from backup"
                )
            candidates.append(path)
            names[str(path)] = item["name"]
            verified_originals[path] = digest
        ctx.log("Camera folder unavailable; rebuilding from archived originals")
    catalog, archives, archive_names = [], [], {}
    archive_hashes = {}
    total_candidates = len(candidates)
    if total_candidates:
        ctx.log(f"Verifying and archiving {total_candidates} camera file(s)...")
    for idx_cand, path in enumerate(candidates, start=1):
        checkpoint(ctx)
        if idx_cand == 1 or idx_cand % 5 == 0 or idx_cand == total_candidates:
            ctx.progress(
                1 + int(14 * idx_cand / max(1, total_candidates)),
                f"Checking camera files ({idx_cand}/{total_candidates})",
            )
        sha = verified_originals.get(path) or file_hash(path)
        if sha == project["flatfield_hash"]:
            ctx.log(f"{path.name}: white-sheet reference, not imported as a book page")
            continue
        expected = expected_live_hashes.get(path)
        if expected is not None and sha != expected[0]:
            ctx.log(
                f"{expected[1]}: source file content changed since it was archived; "
                "using the new content and keeping the previous archived original"
            )
        archived = book / "originals" / sha / Path(names[str(path)]).name
        archived.parent.mkdir(parents=True, exist_ok=True)
        if archived.exists():
            if (verified_originals.get(archived) or file_hash(archived)) != sha:
                raise RuntimeError(f"Archived original is damaged: {names[str(path)]}")
        else:
            temporary = archived.with_suffix(".tmp")
            try:
                shutil.copy2(path, temporary)
                if file_hash(temporary) != sha:
                    raise RuntimeError("Camera file changed while it was being copied")
                temporary.replace(archived)
            finally:
                temporary.unlink(missing_ok=True)
        archives.append(archived)
        archive_names[str(archived)] = names[str(path)]
        archive_hashes[archived] = sha
        catalog.append(
            dict(
                name=names[str(path)],
                path=archived.relative_to(book).as_posix(),
                sha256=sha,
            )
        )
    renames = _renamed_originals(archived_catalog, catalog, missing_names)
    if renames:
        catalog = [item for item in catalog if item["name"] not in renames]
        archives = [
            path for path in archives if archive_names[str(path)] not in renames
        ]
        for old_name, new_name in renames.items():
            ctx.log(
                f"Matched renamed photo by checksum: {old_name} → {new_name}; keeping page edits"
            )
    preserved = [name for name in missing_names if name not in renames]
    if preserved:
        ctx.log(
            f"Preserving {len(preserved)} archived original(s) not present in the camera folder: {', '.join(preserved[:5])}"
        )
    generation = book / "generations" / uuid.uuid4().hex
    for name in ("source/raw", "thumbs"):
        (generation / name).mkdir(parents=True, exist_ok=True)
    records = []
    image_items: list[tuple[Path, str, str, int | None]] = []
    raw_files: list[Path] = []
    for archived in archives:
        name = archive_names[str(archived)]
        sha = archive_hashes[archived]
        if archived.suffix.lower() in settings.RAW_EXTS:
            raw_files.append(archived)
            continue
        frames = tiff_frame_count(archived)
        if frames > 1:
            # Multi-page TIFF (flatbed/ADF): each frame becomes its own page
            # while the original multi-page file remains the archived original.
            ctx.log(f"{name}: unpacking {frames} TIFF frame(s) as separate pages")
            for frame_index in range(frames):
                image_items.append(
                    (archived, f"{name} [{frame_index + 1}]", sha, frame_index)
                )
        else:
            image_items.append((archived, name, sha, None))
    try:
        _generate_images(
            project_id,
            ctx,
            generation,
            records,
            image_items,
            raw_files,
        )
        previous_pages = db.list_pages(project_id)
        if renames:
            previous_pages = [
                dict(
                    page,
                    source_name=renames.get(page["source_name"], page["source_name"]),
                )
                for page in previous_pages
            ]
        previous = {
            (p["original_hash"], p["source_name"], p["side"]): p for p in previous_pages
        }
        current_import_config = import_config(project)
        import_settings_unchanged = project["import_config"] == current_import_config
        for record in records:
            old = previous.get(
                (
                    record["original_hash"],
                    record["source_name"],
                    record.get("side", "single"),
                )
            )
            if old is not None:
                for key in (
                    "rotation_override",
                    "crop_override",
                    "excluded",
                    "expected_phrases",
                    "curl_override",
                    "glare_override",
                    "quad_override",
                ):
                    record[key] = old[key]
                same_source_image = (
                    Path(old["source_path"]).is_file()
                    and file_hash(Path(old["source_path"]))
                    == file_hash(Path(record["source_path"]))
                )
                if same_source_image and "manual_ocr_json" in old.keys():
                    record["manual_ocr_json"] = old["manual_ocr_json"]
                if (
                    import_settings_unchanged
                    and old["page_no"] == record["page_no"]
                    and same_source_image
                ):
                    for key in (
                        "work_path",
                        "work_hash",
                        "prep_revision",
                        "status",
                        "approved",
                        "flags",
                    ):
                        record[key] = old[key]
                    if old["status"] == "preprocessed" and old["work_path"]:
                        record.update(width=old["width"], height=old["height"])
        reconcile_page_order(records, previous_pages)
        checkpoint(ctx)
        db.replace_pages(
            project_id,
            records,
            original_catalog=json.dumps(catalog),
            import_config=import_config(project),
            import_source_dir=project["source_dir"],
        )
    except BaseException:
        # This directory was created by this invocation and is not the active book.
        shutil.rmtree(generation, ignore_errors=True)
        raise
    finally:
        # Releasing an ONNX session on Windows DirectML can corrupt the shared
        # D3D12 device for later sessions, so keep that provider's engine cached.
        if "DmlExecutionProvider" not in gpu.onnx_providers():
            release_orientation_engine()
    if save_manifest_safe(project_id, ctx.log):
        try:
            cleanup_intermediates(project_id, ctx=ctx)
        except Exception as exc:  # noqa: BLE001 - cleanup must not fail a good import
            ctx.log(f"Intermediate cleanup failed: {exc}")
    ctx.progress(100, f"Imported {len(records)} page(s); previous output preserved")


def _is_full_frame_page_scan(bgr: np.ndarray) -> bool:
    """Detect a portrait page-sized flat scan / PDF render that already fills the frame.

    Smart-crop and spread splitting are meant for camera photos with desk/background
    around the book. Running them on a flatbed scan or rendered PDF page whose paper
    already spans the frame crops into the text or splits a single page in two.
    """
    if bgr is None or getattr(bgr, "size", 0) == 0 or bgr.ndim != 3:
        return False
    height, width = bgr.shape[:2]
    if height < width * 1.05:
        return False
    scale = min(1.0, 640.0 / max(height, width))
    small = (
        cv2.resize(
            bgr,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 0.99
        else bgr
    )
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    paper = (gray >= 155) & (hsv[..., 1] <= 48)
    sh, sw = paper.shape
    xs = np.flatnonzero(paper.mean(axis=0) >= 0.15)
    ys = np.flatnonzero(paper.mean(axis=1) >= 0.15)
    if xs.size == 0 or ys.size == 0:
        return False
    x0, x1 = float(xs[0]) / sw, float(xs[-1]) / sw
    y0, y1 = float(ys[0]) / sh, float(ys[-1]) / sh
    if (x1 - x0) < 0.78 or (y1 - y0) < 0.78:
        return False
    touches = (
        int(x0 <= 0.04) + int(x1 >= 0.96) + int(y0 <= 0.04) + int(y1 >= 0.96)
    )
    return touches >= 3


def _generate_one_image(
    path: Path,
    source_name: str,
    original_hash: str,
    file_stem: str,
    project,
    split_overrides: dict,
    source_out: Path,
    thumbs: Path,
    ctx: JobContext,
    pre_decision: dict | None = None,
    frame_index: int | None = None,
) -> tuple[list[dict], list[str]]:
    checkpoint(ctx)
    logs: list[str] = []
    out_records: list[dict] = []
    slot = 0
    if project["split_spreads"]:
        img = load_rgb(path, frame_index=frame_index)
        frame_size = list(img.size)
        rotation = 0
        flags = ["split_spread"]
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        # Rotate the whole spread before splitting so the physical left
        # page stays first in reading order.
        if project["auto_rotate"]:
            decision = (
                pre_decision
                if pre_decision is not None
                else detect_rotation(
                    bgr, detailed=True, language=project["ocr_language"]
                )
            )
            angle = decision["angle"] if isinstance(decision, dict) else decision
            status = decision["status"] if isinstance(decision, dict) else "checked"
            flags.extend(["orientation_attempted", f"orientation_{status}"])
            if isinstance(decision, dict) and decision.get("consensus"):
                logs.append(
                    f"{path.name}: orientation matched book consensus ({angle}°)"
                )
            if angle:
                rotation = angle
                bgr = apply_rotation(bgr, angle)
                img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                flags.append(f"rotated:{angle}")
                logs.append(f"{path.name}: spread rotated {angle}°")
        pages: list[Image.Image] | None = None
        geometries: list[dict] = []
        crop_origin = (0, 0)
        split = split_overrides.get(original_hash)
        if split is None and _is_full_frame_page_scan(bgr):
            single_flags = [
                "single_page" if flag == "split_spread" else flag for flag in flags
            ]
            geometry = _geometry_base(frame_size, rotation, frame_index)
            height, width = bgr.shape[:2]
            geometry["crop"] = [0, 0, width, height]
            quality = measure_page_quality(
                bgr,
                project["page_size"],
                project["page_width_mm"],
                project["page_height_mm"],
            )
            geometry.update(
                effective_dpi=quality["effective_dpi"],
                sharpness=quality["sharpness"],
            )
            if quality["low_dpi"]:
                single_flags.append("low_dpi")
                logs.append(
                    f"{path.name}: low effective DPI ({quality['effective_dpi']:.0f} DPI)"
                )
            if quality["blurry"]:
                single_flags.append("blurry")
                logs.append(
                    f"{path.name}: image looks blurry (sharpness {quality['sharpness']:.0f})"
                )
            filename = f"{file_stem}_0.jpg"
            destination = source_out / filename
            thumb_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            thumb_img.save(
                destination,
                "JPEG",
                quality=95,
                subsampling=0,
                dpi=(quality["effective_dpi"], quality["effective_dpi"]),
            )
            save_geometry(destination, geometry)
            thumb = thumbs / filename
            make_thumb_from_image(thumb_img, thumb, in_place=True)
            logs.append(
                f"{path.name}: page-sized scan detected; kept full frame unsplit"
            )
            out_records.append(
                dict(
                    page_no=0,
                    source_name=source_name,
                    source_path=str(destination),
                    width=width,
                    height=height,
                    thumb_path=str(thumb),
                    flags=",".join(single_flags),
                    original_path=str(path),
                    original_hash=original_hash,
                    side="single",
                    sort_order=0,
                )
            )
            return out_records, logs
        if split is not None:
            flags.append("manual_split")
        elif project["smart_crop"]:
            is_cover, cover_quad = detect_single_cover_quad(bgr)
            if is_cover:
                single_flags = [
                    "single_page" if flag == "split_spread" else flag for flag in flags
                ]
                geometry = _geometry_base(frame_size, rotation, frame_index)
                boundary = find_page_boundary(bgr)
                if boundary is not None and not _boundary_fits_single_cover(
                    boundary.quad, cover_quad, bgr.shape
                ):
                    boundary = None
                if boundary is not None:
                    cover_quad = boundary.quad
                    aspect = single_page_aspect(
                        cover_quad,
                        project["page_size"],
                        project["page_width_mm"],
                        project["page_height_mm"],
                    )
                    bgr = warp_boundary_image(bgr, boundary, aspect)
                    geometry.update(
                        quad=cover_quad.tolist(),
                        boundary=boundary.to_dict(),
                        aspect=aspect,
                    )
                    single_flags.append("page_rectified")
                elif cover_quad is not None:
                    aspect = single_page_aspect(
                        cover_quad,
                        project["page_size"],
                        project["page_width_mm"],
                        project["page_height_mm"],
                    )
                    bgr = warp_spread_page(bgr, cover_quad, aspect)
                    geometry.update(quad=cover_quad.tolist(), aspect=aspect)
                    single_flags.append("page_rectified")
                else:
                    height, width = bgr.shape[:2]
                    geometry["crop"] = [0, 0, width, height]
                    single_flags.append("low_edge_confidence")
                logs.append(f"{path.name}: single page or cover detected; kept unsplit")
                single_flags.append("book_cover")
                quality = measure_page_quality(
                    bgr,
                    project["page_size"],
                    project["page_width_mm"],
                    project["page_height_mm"],
                    quad=cover_quad,
                )
                geometry.update(
                    effective_dpi=quality["effective_dpi"],
                    sharpness=quality["sharpness"],
                )
                if quality["low_dpi"]:
                    single_flags.append("low_dpi")
                    logs.append(
                        f"{path.name}: low effective DPI ({quality['effective_dpi']:.0f} DPI)"
                    )
                filename = f"{file_stem}_0.jpg"
                destination = source_out / filename
                thumb_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                thumb_img.save(
                    destination,
                    "JPEG",
                    quality=95,
                    subsampling=0,
                    dpi=(quality["effective_dpi"], quality["effective_dpi"]),
                )
                save_geometry(destination, geometry)
                thumb = thumbs / filename
                make_thumb_from_image(thumb_img, thumb, in_place=True)
                height, width = bgr.shape[:2]
                out_records.append(
                    dict(
                        page_no=0,
                        source_name=source_name,
                        source_path=str(destination),
                        width=width,
                        height=height,
                        thumb_path=str(thumb),
                        flags=",".join(single_flags),
                        original_path=str(path),
                        original_hash=original_hash,
                        side="single",
                        sort_order=0,
                    )
                )
                return out_records, logs
        boundaries = (
            spread_page_boundaries(bgr)
            if project["smart_crop"] and split is None
            else None
        )
        quads = (
            [boundary.quad for boundary in boundaries]
            if boundaries is not None
            else None
        )
        if boundaries is not None and quads is not None:
            aspect = page_aspect(
                project["page_size"],
                project["page_width_mm"],
                project["page_height_mm"],
            )
            if aspect is None:
                aspect = spread_aspect(quads)
                logs.append(
                    f"{path.name}: page shape {aspect:.3f} measured from the photo"
                )
            pages = [
                Image.fromarray(
                    cv2.cvtColor(
                        warp_boundary_image(bgr, boundary, aspect),
                        cv2.COLOR_BGR2RGB,
                    )
                )
                for boundary in boundaries
            ]
            geometries = [
                {
                    **_geometry_base(frame_size, rotation, frame_index),
                    "quad": boundary.quad.tolist(),
                    "boundary": boundary.to_dict(),
                    "aspect": aspect,
                }
                for boundary in boundaries
            ]
            flags.extend(["spread_crop", "page_rectified"])
            logs.append(
                f"{path.name}: page edges and fold detected; both pages rectified"
            )
        elif project["smart_crop"] and split is None:
            box = bright_page_box(bgr)
            if box is not None and (
                box[2] >= bgr.shape[1] * 0.72 and box[3] >= bgr.shape[0] * 0.68
            ):
                x, y, w, h = box
                crop_origin = (max(0, x - int(w * 0.01)), max(0, y - int(h * 0.01)))
                bgr = crop_box(bgr, box)
                flags.append("spread_crop")
        if pages is None:
            img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            width, height = img.size
            if split is not None:
                half = round(width * split)
            else:
                spine = find_spine_x(bgr)
                half = int(round(spine)) if spine is not None else width // 2
            # Keep a small gutter overlap so the split cannot cut off the
            # first or last letters of either page.
            overlap = max(8, int(width * 0.012))
            pages = [
                img.crop((0, 0, min(width, half + overlap), height)),
                img.crop((max(0, half - overlap), 0, width, height)),
            ]
            x, y = crop_origin
            geometries = [
                {
                    **_geometry_base(frame_size, rotation, frame_index),
                    "crop": [x + left, y, x + right, y + height],
                }
                for left, right in (
                    (0, min(width, half + overlap)),
                    (max(0, half - overlap), width),
                )
            ]
        for side, (part, geometry) in enumerate(zip(pages, geometries, strict=True)):
            part_bgr = cv2.cvtColor(np.asarray(part), cv2.COLOR_RGB2BGR)
            quad_arg = quads[side] if quads is not None else None
            quality = measure_page_quality(
                part_bgr,
                project["page_size"],
                project["page_width_mm"],
                project["page_height_mm"],
                quad=quad_arg,
            )
            geometry.update(
                effective_dpi=quality["effective_dpi"],
                sharpness=quality["sharpness"],
            )
            page_flags = list(flags)
            if quality["low_dpi"]:
                page_flags.append("low_dpi")
                logs.append(
                    f"{path.name} ({'left' if side == 0 else 'right'}): low effective DPI ({quality['effective_dpi']:.0f} DPI)"
                )
            if quality["blurry"]:
                page_flags.append("blurry")
                logs.append(
                    f"{path.name} ({'left' if side == 0 else 'right'}): image looks blurry (sharpness {quality['sharpness']:.0f})"
                )
            filename = f"{file_stem}_{slot}.jpg"
            destination = source_out / filename
            part.save(
                destination,
                "JPEG",
                quality=95,
                subsampling=0,
                dpi=(quality["effective_dpi"], quality["effective_dpi"]),
            )
            save_geometry(destination, geometry)
            thumb = thumbs / filename
            make_thumb_from_image(part, thumb, in_place=True)
            out_records.append(
                dict(
                    page_no=0,
                    source_name=source_name,
                    source_path=str(destination),
                    width=part.width,
                    height=part.height,
                    thumb_path=str(thumb),
                    flags=",".join(page_flags),
                    original_path=str(path),
                    original_hash=original_hash,
                    side="left" if side == 0 else "right",
                    sort_order=0,
                )
            )
            slot += 1
    else:
        img = load_rgb(path, frame_index=frame_index)
        frame_size = list(img.size)
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        rotation = 0
        flags = ["single_page"]
        if project["auto_rotate"]:
            decision = (
                pre_decision
                if pre_decision is not None
                else detect_rotation(
                    bgr, detailed=True, language=project["ocr_language"]
                )
            )
            rotation = decision["angle"] if isinstance(decision, dict) else decision
            status = decision["status"] if isinstance(decision, dict) else "checked"
            bgr = apply_rotation(bgr, rotation)
            flags.extend(["orientation_attempted", f"orientation_{status}"])
            if isinstance(decision, dict) and decision.get("consensus"):
                logs.append(
                    f"{path.name}: orientation matched book consensus ({rotation}°)"
                )
            if rotation:
                flags.append(f"rotated:{rotation}")
                logs.append(f"{path.name}: page rotated {rotation}°")
        geometry = _geometry_base(frame_size, rotation, frame_index)
        scan_frame = _is_full_frame_page_scan(bgr)
        boundary = (
            find_page_boundary(bgr)
            if project["smart_crop"] and not scan_frame
            else None
        )
        quad = boundary.quad if boundary is not None else None
        if boundary is not None and quad is not None:
            aspect = single_page_aspect(
                quad,
                project["page_size"],
                project["page_width_mm"],
                project["page_height_mm"],
            )
            bgr = warp_boundary_image(bgr, boundary, aspect)
            geometry.update(
                quad=quad.tolist(), boundary=boundary.to_dict(), aspect=aspect
            )
            flags.append("page_rectified")
            logs.append(
                f"{path.name}: single page rectified, height/width {aspect:.3f}"
            )
        else:
            height, width = bgr.shape[:2]
            geometry["crop"] = [0, 0, width, height]
            if scan_frame:
                logs.append(
                    f"{path.name}: page-sized scan detected; kept full frame"
                )
            elif project["smart_crop"]:
                flags.append("low_edge_confidence")
                logs.append(
                    f"{path.name}: paper edge not found; keeping full frame for review"
                )
        quality = measure_page_quality(
            bgr,
            project["page_size"],
            project["page_width_mm"],
            project["page_height_mm"],
            quad=quad,
        )
        geometry.update(
            effective_dpi=quality["effective_dpi"],
            sharpness=quality["sharpness"],
        )
        if quality["low_dpi"]:
            flags.append("low_dpi")
            logs.append(
                f"{path.name}: low effective DPI ({quality['effective_dpi']:.0f} DPI)"
            )
        if quality["blurry"]:
            flags.append("blurry")
            logs.append(
                f"{path.name}: image looks blurry (sharpness {quality['sharpness']:.0f})"
            )
        filename = f"{file_stem}_0.jpg"
        destination = source_out / filename
        if (
            path.suffix.lower() in (".jpg", ".jpeg")
            and quad is None
            and rotation == 0
            and not _jpeg_has_non_upright_exif(path)
        ):
            shutil.copy2(path, destination)
            thumb_img = img
        else:
            thumb_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            thumb_img.save(
                destination,
                "JPEG",
                quality=95,
                subsampling=0,
                dpi=(quality["effective_dpi"], quality["effective_dpi"]),
            )
        save_geometry(destination, geometry)
        thumb = thumbs / filename
        make_thumb_from_image(thumb_img, thumb, in_place=True)
        height, width = bgr.shape[:2]
        out_records.append(
            dict(
                page_no=0,
                source_name=source_name,
                source_path=str(destination),
                width=width,
                height=height,
                thumb_path=str(thumb),
                flags=",".join(flags),
                original_path=str(path),
                original_hash=original_hash,
                side="single",
                sort_order=0,
            )
        )
    return out_records, logs


def _generate_images(
    project_id: int,
    ctx: JobContext,
    root: Path,
    records: list,
    image_items: list[tuple[Path, str, str, int | None]],
    raw_files: list[Path],
) -> None:
    project = project_for_job(project_id, ctx)
    if project is None:
        raise RuntimeError("Project not found")
    images = sorted(image_items, key=lambda item: natural_key(Path(item[1])))
    raws = raw_files
    if not images:
        if raws:
            raise RuntimeError(
                "Found RAW files but no JPEG/PNG files. Shoot RAW+JPEG and "
                "import the JPEGs, or convert the RAWs first."
            )
        raise RuntimeError("No supported book images found")

    source_out = root / "source"
    raw_out = source_out / "raw"
    thumbs = root / "thumbs"

    # Copy RAW originals untouched. They are archived, not processed.
    for raw in raws:
        shutil.copy2(raw, raw_out / raw.name)
    if raws:
        ctx.log(f"Archived {len(raws)} RAW file(s) in source/raw")

    split_overrides = json.loads(project["split_overrides"])
    total = len(images)
    workers = max(1, min(4, os.cpu_count() or 1, total))
    pre_decisions: list[dict | None] = [None] * total
    if project["auto_rotate"] and total >= 3:
        from collections import Counter

        ctx.log(f"Checking orientation across {total} photo(s)...")
        ctx.progress(15, f"Checking orientation (0/{total})")

        orient_vram_mb = (
            gpu.dedicated_gpu_memory_mb() if sys.platform == "win32" else None
        )
        orient_workers, orient_processes = orientation_worker_plan(
            total,
            os.cpu_count() or 1,
            platform=sys.platform,
            vram_mb=orient_vram_mb,
        )
        orient_language = project["ocr_language"]
        if orient_processes:
            orient_pool = _orientation_executor(max(1, orient_workers))
        else:
            orient_pool = ThreadPoolExecutor(
                max_workers=max(1, min(orient_workers, total)),
                thread_name_prefix="orient",
            )
        max_in_flight = max(1, min(orient_workers, total))
        try:
            pool = orient_pool

            def _run_orient_batch(
                indices: list[int], expected_angle: int | None, done_offset: int
            ) -> int:
                if not indices:
                    return done_offset
                done_count = done_offset
                queue = iter(indices)
                orient_futures: dict = {}

                def _submit_next() -> bool:
                    try:
                        next_idx = next(queue)
                    except StopIteration:
                        return False
                    fut = pool.submit(
                        _probe_orientation,
                        (
                            next_idx,
                            str(images[next_idx][0]),
                            expected_angle,
                            orient_language,
                            images[next_idx][3],
                        ),
                    )
                    orient_futures[fut] = next_idx
                    return True

                # Keep only max_in_flight tasks queued so cancellation stops
                # promptly instead of waiting for every remaining photo.
                for _ in range(min(max_in_flight, len(indices))):
                    checkpoint(ctx)
                    if not _submit_next():
                        break
                try:
                    while orient_futures:
                        done_batch = next(as_completed(list(orient_futures)))
                        orient_futures.pop(done_batch, None)
                        checkpoint(ctx)
                        idx, res = done_batch.result()
                        pre_decisions[idx] = res
                        done_count += 1
                        if (
                            done_count == 1
                            or done_count % 5 == 0
                            or done_count == total
                        ):
                            ctx.progress(
                                15 + int(30 * done_count / total),
                                f"Checking orientation ({done_count}/{total})",
                            )
                        _submit_next()
                except BaseException:
                    for future in orient_futures:
                        future.cancel()
                    raise
                return done_count

            if total > 12:
                sample_indices = sorted({round(i * (total - 1) / 9) for i in range(10)})
                done_orient = _run_orient_batch(sample_indices, None, 0)
                sample_checked = [
                    int(pre_decisions[idx]["angle"])
                    for idx in sample_indices
                    if pre_decisions[idx] is not None
                    and pre_decisions[idx].get("status") == "checked"
                ]
                fast_angle: int | None = None
                if len(sample_checked) >= 6:
                    top_s_angle, top_s_count = Counter(sample_checked).most_common(1)[0]
                    if top_s_count >= max(6, len(sample_checked) * 0.80):
                        fast_angle = top_s_angle
                        ctx.log(
                            f"Strong book orientation consensus ({fast_angle}°) on {top_s_count}/{len(sample_checked)} sampled spreads; using fast single-pass verification"
                        )
                remaining = [idx for idx in range(total) if pre_decisions[idx] is None]
                _run_orient_batch(remaining, fast_angle, done_orient)
            else:
                _run_orient_batch(list(range(total)), None, 0)
        finally:
            orient_pool.shutdown(wait=True, cancel_futures=True)

        ctx.log(f"Orientation check completed for {total} photo(s)")

        checked_angles = [
            int(res["angle"])
            for res in pre_decisions
            if res is not None and res.get("status") == "checked"
        ]
        if len(checked_angles) >= 2:
            top_angle, top_count = Counter(checked_angles).most_common(1)[0]
            if top_count >= max(2, len(checked_angles) * 0.65):
                for idx, res in enumerate(pre_decisions):
                    if res is not None and res.get("status") in (
                        "review",
                        "unavailable",
                    ):
                        pre_decisions[idx] = {
                            "angle": top_angle,
                            "status": "checked",
                            "consensus": True,
                        }

    ordered: list[list[dict] | None] = [None] * total
    if workers == 1:
        for index, (path, source_name, original_hash, frame_index) in enumerate(images):
            ctx.progress(45 + int(50 * (index + 1) / total), f"Importing {source_name}")
            item_records, logs = _generate_one_image(
                path,
                source_name,
                original_hash,
                f"src_{index:05d}",
                project,
                split_overrides,
                source_out,
                thumbs,
                ctx,
                pre_decisions[index],
                frame_index,
            )
            for msg in logs:
                ctx.log(msg)
            ordered[index] = item_records
    else:
        with ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="import"
        ) as pool:
            futures = {
                pool.submit(
                    _generate_one_image,
                    path,
                    source_name,
                    original_hash,
                    f"src_{index:05d}",
                    project,
                    split_overrides,
                    source_out,
                    thumbs,
                    ctx,
                    pre_decisions[index],
                    frame_index,
                ): (index, source_name)
                for index, (path, source_name, original_hash, frame_index) in enumerate(
                    images
                )
            }
            done = 0
            try:
                for future in as_completed(futures):
                    checkpoint(ctx)
                    index, source_name = futures[future]
                    item_records, logs = future.result()
                    done += 1
                    ctx.progress(
                        45 + int(50 * done / total), f"Importing {source_name}"
                    )
                    for msg in logs:
                        ctx.log(msg)
                    ordered[index] = item_records
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    next_page_no = 1
    for item_records in ordered:
        for record in item_records or ():
            old_src = Path(record["source_path"])
            old_geom = geometry_path(old_src)
            old_thumb = Path(record["thumb_path"])
            new_src = source_out / f"page_{next_page_no:04d}.jpg"
            new_geom = geometry_path(new_src)
            new_thumb = thumbs / f"page_{next_page_no:04d}.jpg"
            old_src.replace(new_src)
            if old_geom.is_file():
                old_geom.replace(new_geom)
            if old_thumb.is_file():
                old_thumb.replace(new_thumb)
            record["page_no"] = next_page_no
            record["sort_order"] = next_page_no
            record["source_path"] = str(new_src)
            record["thumb_path"] = str(new_thumb)
            records.append(record)
            next_page_no += 1


def resplit_spread_page(project_id: int, page_no: int, ctx: JobContext) -> None:
    """Re-split one spread from its archived camera photo and reprocess both halves."""
    from .preprocess import reprocess_page

    project = project_for_job(project_id, ctx)
    if project is None:
        raise RuntimeError("Project not found")
    pages = db.list_pages(project_id)
    page = next((item for item in pages if int(item["page_no"]) == page_no), None)
    if page is None:
        raise RuntimeError(f"Page {page_no} not found")
    if not project["split_spreads"]:
        raise RuntimeError("Spread splitting is disabled for this book.")
    if page["side"] == "single" or not page["original_hash"]:
        raise RuntimeError("Override spread split only applies to imported spreads.")
    original = Path(page["original_path"]) if page["original_path"] else None
    if original is None or not original.is_file():
        raise RuntimeError(
            "Camera photo is unavailable for this legacy import; re-import the photos first."
        )
    siblings = [
        item for item in pages if item["original_hash"] == page["original_hash"]
    ]
    source_path = Path(page["source_path"])
    source_out = source_path.parent
    source_out.mkdir(parents=True, exist_ok=True)
    thumbs = Path(page["thumb_path"]).parent if page["thumb_path"] else (
        Path(project["root_dir"]) / "thumbs"
    )
    thumbs.mkdir(parents=True, exist_ok=True)
    metadata = geometry_path(source_path)
    geometry = read_json(metadata, {}) if metadata.is_file() else {}
    if not isinstance(geometry, dict):
        geometry = {}
    rotation = geometry.get("rotation", 0)
    if rotation not in (0, 90, 180, 270):
        rotation = 0
    frame_index = geometry.get("frame_index")
    if not isinstance(frame_index, int) or isinstance(frame_index, bool):
        frame_index = None
    split_overrides = parse_json(project["split_overrides"], {})
    if not isinstance(split_overrides, dict):
        split_overrides = {}
    pre_decision = {"angle": rotation, "status": "checked"}
    stem = f"resplit_{uuid.uuid4().hex[:8]}"
    ctx.progress(15, f"Re-splitting spread for page {page_no}…")
    new_records, logs = _generate_one_image(
        original,
        page["source_name"],
        page["original_hash"],
        stem,
        project,
        split_overrides,
        source_out,
        thumbs,
        ctx,
        pre_decision=pre_decision,
        frame_index=frame_index,
    )
    for msg in logs:
        ctx.log(msg)
    by_side = {record["side"]: record for record in new_records}
    updated_siblings = []
    for sibling in siblings:
        rec = by_side.get(sibling["side"])
        if rec is None:
            raise RuntimeError(
                f"Re-split did not produce a {sibling['side']} page for {page['source_name']}"
            )
        db.update_page(
            sibling["id"],
            source_path=rec["source_path"],
            width=rec["width"],
            height=rec["height"],
            thumb_path=rec["thumb_path"],
            flags=rec["flags"],
            crop_override="",
            quad_override="",
            approved=0,
            prep_revision="",
            manual_ocr_json="",
            status="imported",
        )
        updated_siblings.append(int(sibling["page_no"]))
    save_manifest_safe(project_id, ctx.log)
    total = max(1, len(updated_siblings))
    for idx, sib_no in enumerate(updated_siblings):
        sib = db.get_page(project_id, sib_no)
        if sib is None or sib["excluded"] or sib["status"] == "reference":
            continue
        ctx.progress(
            35 + int(60 * idx / total), f"Updating page {sib_no} after split…"
        )
        reprocess_page(project_id, sib_no, ctx)
    ctx.progress(100, f"Re-split spread for page(s) {', '.join(map(str, updated_siblings))}")
