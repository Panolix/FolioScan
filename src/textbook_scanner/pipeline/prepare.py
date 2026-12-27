"""Shared import/rebuild decision for processing and OCR comparison."""

from pathlib import Path
from .. import db
from ..jobs import StageContext
from ..provenance import (
    has_new_source_files,
    import_config,
    parse_json,
    project_for_job,
)
from .import_images import import_images


def _has_new_source_files(project, catalog) -> bool:
    """True when source_dir has importable files not yet in the archived catalog."""
    return has_new_source_files(project, catalog)


def ensure_import(project_id: int, ctx) -> None:
    project = project_for_job(project_id, ctx)
    if project is None:
        raise RuntimeError("Project not found")
    pages = db.list_pages(project_id)
    missing = any(
        not Path(page["source_path"]).is_file()
        for page in pages
        if not page["excluded"]
    )
    raw_catalog = project["original_catalog"]
    catalog = (
        []
        if raw_catalog is None
        or (isinstance(raw_catalog, str) and not raw_catalog.strip())
        else parse_json(raw_catalog, None)
    )
    changed = (project["import_config"] or "") != import_config(project)
    source_changed = bool(
        project["source_dir"] and project["source_dir"] != project["import_source_dir"]
    )
    new_source_files = _has_new_source_files(project, catalog)
    if (
        not pages
        or missing
        or changed
        or source_changed
        or project["status"] == "needs_import"
        or new_source_files
    ):
        if (
            project["import_source_dir"]
            and project["source_dir"] != project["import_source_dir"]
            and project["source_dir"]
            and not Path(project["source_dir"]).is_dir()
        ):
            raise RuntimeError(
                "The new source folder does not exist. Choose a valid folder before importing"
            )
        if not isinstance(catalog, list):
            raise RuntimeError("Original camera catalog is unreadable")
        stage = StageContext(ctx, 0, 15)
        same_source = project["source_dir"] == project["import_source_dir"] and bool(
            project["source_dir"]
        )
        stage.use_archived = bool(catalog) and (
            not project["source_dir"] or (same_source and not new_source_files)
        )
        if stage.use_archived:
            ctx.log("Rebuilding page geometry from the selected camera originals")
        else:
            ctx.log("Importing camera photos")
        import_images(project_id, stage, replace_source=source_changed)
