"""User-selected vault: all books, originals, working files and the library DB.

A vault is a normal folder the user chooses. Inside it FolioScan keeps:

    <vault>/folioscan-vault.json   marker / format version
    <vault>/projects/<slug>/       one self-contained workspace per book
                                   (archived originals, work/thumb files,
                                   sidecars, out/ PDF/OCR exports, logs)
    <vault>/captures/              camera tether capture folders
    <vault>/app.db                 SQLite library state

The pointer to the active vault lives outside the app install folder in the
platform config directory, so updating or reinstalling the app never touches
the books. Stored absolute paths are rebased whenever a vault is moved,
copied, migrated from the legacy app folder, or switched.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from . import db, settings
from .jobs import ProjectBusy, manager

VAULT_MARKER = settings.VAULT_MARKER_NAME
VAULT_VERSION = 1
_OPERATION_LOCK = threading.RLock()


class VaultError(ValueError):
    """A user-facing vault problem (bad folder, busy app, copy failure)."""


def normalize_path(raw: str) -> Path:
    text = (raw or "").strip().strip('"')
    if not text:
        raise VaultError("Choose a vault folder first.")
    try:
        path = Path(text).expanduser()
    except (OSError, RuntimeError) as exc:
        raise VaultError(f"That folder path could not be read: {exc}") from exc
    if not path.is_absolute():
        raise VaultError(
            "Enter the full path to a folder (for example "
            "C:\\Users\\you\\Documents\\FolioVault)."
        )
    return path


def suggested_vault_path() -> Path:
    documents = Path.home() / "Documents"
    base = documents if documents.is_dir() else Path.home()
    return base / "FolioVault"


def _is_marker_file(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(data, dict)
        and data.get("app") == "folioscan"
        and data.get("kind") == "vault"
    )


def is_vault(path: Path) -> bool:
    root = Path(path)
    if not root.is_dir():
        return False
    if _is_marker_file(root / VAULT_MARKER):
        return True
    # Accept a legacy-shaped folder (projects/ + app.db) so a manually moved
    # library can be adopted as a vault without a migration step.
    return (root / "projects").is_dir() and (root / "app.db").is_file()


def _is_empty_dir(path: Path) -> bool:
    try:
        return path.is_dir() and not any(path.iterdir())
    except OSError:
        return False


def _write_marker(path: Path) -> None:
    payload = {"app": "folioscan", "kind": "vault", "version": VAULT_VERSION}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def init_vault(path: Path) -> Path:
    """Create the vault structure in a new/empty folder."""
    root = Path(path)
    if root.exists():
        if not root.is_dir():
            raise VaultError(f"That path is a file, not a folder: {root}")
        if not _is_empty_dir(root) and not is_vault(root):
            raise VaultError(
                "That folder isn't empty and isn't a FolioScan vault. "
                "Choose an empty folder or the vault folder itself."
            )
    created_root = not root.exists()
    created_dirs: list[Path] = []
    marker_created = False
    try:
        root.mkdir(parents=True, exist_ok=True)
        for sub in ("projects", "captures"):
            directory = root / sub
            if not directory.exists():
                directory.mkdir()
                created_dirs.append(directory)
        marker = root / VAULT_MARKER
        if not marker.exists():
            _write_marker(marker)
            marker_created = True
        return root
    except OSError as exc:
        if created_root:
            shutil.rmtree(root, ignore_errors=True)
        else:
            if marker_created:
                try:
                    (root / VAULT_MARKER).unlink(missing_ok=True)
                except OSError:
                    pass
            for directory in reversed(created_dirs):
                try:
                    directory.rmdir()
                except OSError:
                    pass
        raise VaultError(f"Could not create the vault at {root}: {exc}") from exc


def classify_target(path: Path) -> str:
    """Classify a requested vault folder as same/existing/new or raise."""
    root = Path(path)
    if root == Path(root.anchor):
        raise VaultError("Choose a folder, not the drive root.")
    if root.exists() and not root.is_dir():
        raise VaultError(f"That path is a file, not a folder: {root}")
    try:
        resolved = root.resolve()
    except OSError:
        resolved = root
    if settings.vault_active() and settings.VAULT_DIR is not None:
        active_root = Path(settings.VAULT_DIR)
        try:
            active_resolved = active_root.resolve()
        except OSError:
            active_resolved = active_root
        if resolved == active_resolved and is_vault(active_root):
            return "same"
        if resolved != active_resolved and resolved.is_relative_to(active_resolved):
            raise VaultError("Choose a folder outside the current vault folder.")
    # Never allow the new vault to live inside anything we copy/move from
    # (projects/captures) or inside FolioScan's internal app-data folder;
    # nesting there would recursively copy the folder into itself.
    for protected, label in (
        (Path(settings.PROJECTS_DIR), "current projects folder"),
        (settings.captures_dir(), "camera captures folder"),
        (Path(settings.DATA_DIR), "app data folder"),
    ):
        try:
            protected_resolved = protected.resolve()
        except OSError:
            protected_resolved = protected
        if resolved == protected_resolved or resolved.is_relative_to(protected_resolved):
            raise VaultError(f"Choose a folder outside the {label}.")
    if is_vault(root):
        return "existing"
    if not root.exists() or _is_empty_dir(root):
        return "new"
    raise VaultError(
        "That folder isn't empty and isn't a FolioScan vault. "
        "Choose an empty folder or the vault folder itself."
    )


def current_book_count(db_path: Path | None = None) -> int:
    path = Path(db_path) if db_path is not None else Path(settings.DB_PATH)
    if not path.is_file():
        return 0
    try:
        uri = f"{path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5)
        try:
            return int(conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0])
        finally:
            conn.close()
    except (OSError, sqlite3.Error, ValueError):
        return 0


def library_info() -> dict[str, Any]:
    """Template context for the Settings vault card."""
    configured = settings.vault_active()
    vault_dir = Path(settings.VAULT_DIR) if configured and settings.VAULT_DIR else None
    display = vault_dir if vault_dir is not None else Path(settings.PROJECTS_DIR)
    try:
        default_legacy = (
            not configured
            and Path(settings.PROJECTS_DIR).resolve()
            == (Path(settings.APP_ROOT) / "projects").resolve()
        )
    except OSError:
        default_legacy = False
    return {
        "configured": configured,
        "vault_dir": str(vault_dir) if vault_dir is not None else "",
        "display_path": str(display),
        "projects_dir": str(settings.PROJECTS_DIR),
        "legacy": not configured,
        "is_app_folder": default_legacy,
        "books": current_book_count(),
        "input_path": str(vault_dir) if vault_dir is not None else str(suggested_vault_path()),
    }


def ensure_idle() -> None:
    try:
        if db.has_any_active_job():
            raise VaultError(
                "Wait for the running book job to finish (or cancel it) "
                "before switching vaults."
            )
    except sqlite3.Error:
        # The configured database may be corrupt/missing while choosing a new
        # vault; no records can be read then, and no job can be running here.
        pass
    if manager.has_active_workers():
        raise VaultError(
            "Wait for the running book job or backup to finish "
            "(or cancel it) before switching vaults."
        )


def _is_orphaned_deleting_dir(name: str) -> bool:
    return name.startswith(".deleting-")


def _tree_manifest(root: Path) -> dict[str, tuple[int, str]]:
    manifest: dict[str, tuple[int, str]] = {}
    if not root.exists():
        return manifest
    for current, dirs, files in os.walk(root):
        if Path(current) == root:
            dirs[:] = [d for d in dirs if not _is_orphaned_deleting_dir(d)]
        dirs.sort()
        for name in sorted(files):
            path = Path(current) / name
            try:
                size = path.stat().st_size
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
            except OSError as exc:
                raise VaultError(f"Could not read {path}: {exc}") from exc
            manifest[path.relative_to(root).as_posix()] = (size, digest)
    return manifest


def _copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if not src.is_dir():
        raise VaultError(f"Not a folder: {src}")
    if dst.exists():
        if not _is_empty_dir(dst):
            raise VaultError(f"Target folder already has content: {dst}")
        dst.rmdir()
    before = _tree_manifest(src)
    temp = dst.with_name(f"{dst.name}.copying-{uuid.uuid4().hex[:8]}")
    try:
        def _ignore_deleting(directory: str, names: list[str]) -> set[str]:
            if Path(directory) == src:
                return {n for n in names if _is_orphaned_deleting_dir(n)}
            return set()

        shutil.copytree(src, temp, ignore=_ignore_deleting)
        if _tree_manifest(temp) != before:
            raise VaultError(f"Copy verification failed for {src.name}")
        os.replace(temp, dst)
    except VaultError:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    except OSError as exc:
        shutil.rmtree(temp, ignore_errors=True)
        raise VaultError(f"Could not copy {src} to {dst}: {exc}") from exc


def _same_device(src: Path, dst_parent: Path) -> bool:
    return os.stat(src).st_dev == os.stat(dst_parent).st_dev


def _transfer_tree(src: Path, dst: Path, *, allow_rename: bool) -> str:
    """Move the folder by atomic rename on the same volume, else copy+verify."""
    if not src.exists():
        return "missing"
    if not src.is_dir():
        raise VaultError(f"Not a folder: {src}")
    if allow_rename:
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if _same_device(src, dst.parent):
                if dst.exists():
                    if not _is_empty_dir(dst):
                        raise VaultError(f"Target folder already has content: {dst}")
                    dst.rmdir()
                os.rename(src, dst)
                return "moved"
        except VaultError:
            raise
        except OSError:
            pass
    _copy_tree(src, dst)
    return "copied"


def _copy_db(src: Path, dst: Path) -> bool:
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    temp = dst.with_name(f"{dst.name}.copying-{uuid.uuid4().hex[:8]}")
    src_conn = None
    dst_conn = None
    try:
        src_conn = sqlite3.connect(src, timeout=30)
        dst_conn = sqlite3.connect(temp)
        src_conn.backup(dst_conn)
        result = dst_conn.execute("PRAGMA integrity_check").fetchone()
        dst_conn.close()
        dst_conn = None
        src_conn.close()
        src_conn = None
        if not result or str(result[0]).lower() != "ok":
            raise VaultError("The library database failed its copy check.")
        os.replace(temp, dst)
        return True
    except VaultError:
        raise
    except (OSError, sqlite3.Error) as exc:
        raise VaultError(f"Could not copy the library database: {exc}") from exc
    finally:
        if dst_conn is not None:
            dst_conn.close()
        if src_conn is not None:
            src_conn.close()
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


def _remove_source_library(
    source_projects: Path, source_db: Path, source_captures: Path
) -> list[str]:
    warnings: list[str] = []
    for path in (source_projects, source_captures):
        try:
            if path.exists():
                shutil.rmtree(path)
        except OSError as exc:
            warnings.append(f"Could not remove old folder {path}: {exc}")
    for suffix in ("", "-wal", "-shm"):
        old = Path(f"{source_db}{suffix}")
        try:
            if old.exists():
                old.unlink()
        except OSError as exc:
            warnings.append(f"Could not remove old database file {old}: {exc}")
    return warnings


def _rollback_created_vault(
    root: Path, created_root: bool, moved: list[tuple[Path, Path]]
) -> list[str]:
    warnings: list[str] = []
    revert_failed = False
    for src, dst in reversed(moved):
        try:
            if dst.exists() and not src.exists():
                src.parent.mkdir(parents=True, exist_ok=True)
                os.rename(dst, src)
        except OSError as exc:
            revert_failed = True
            warnings.append(
                f"Could not restore {src} from {dst}: {exc}. "
                f"Your files remain in {root}."
            )
    if revert_failed:
        # Keep the target intact rather than deleting the only remaining copy.
        return warnings
    if created_root:
        shutil.rmtree(root, ignore_errors=True)
    else:
        try:
            for child in root.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
        except OSError:
            pass
    return warnings


def _activate_vault(target: Path, old_state: dict[str, object]) -> None:
    try:
        settings.apply_vault(target, source="config")
        db.init_db()
        db.rebase_paths()
        db.fail_running_jobs()
        settings.write_vault_pointer(target)
        settings.VAULT_DB_ERROR = ""
    except Exception as exc:
        settings.restore_paths(old_state)
        if isinstance(exc, VaultError):
            raise
        raise VaultError(f"Could not switch to the vault at {target}: {exc}") from exc


def _open_existing_locked(target: Path) -> None:
    target = Path(target)
    old_state = settings.snapshot_paths()
    try:
        for sub in ("projects", "captures"):
            (target / sub).mkdir(parents=True, exist_ok=True)
        marker = target / VAULT_MARKER
        if not marker.exists():
            _write_marker(marker)
    except OSError as exc:
        raise VaultError(f"Could not open the vault at {target}: {exc}") from exc
    _activate_vault(target, old_state)


def _create_vault_locked(target: Path, *, migrate: bool) -> dict[str, Any]:
    target = Path(target)
    old_state = settings.snapshot_paths()
    source_projects = Path(settings.PROJECTS_DIR)
    source_db = Path(settings.DB_PATH)
    source_captures = settings.captures_dir()
    has_source = (
        source_projects.exists()
        or source_db.is_file()
        or source_captures.exists()
    )
    migrate_source = bool(migrate and has_source)
    created_root = not target.exists()
    moved: list[tuple[Path, Path]] = []
    root = init_vault(target)
    try:
        if migrate_source:
            for src, dst in (
                (source_projects, root / "projects"),
                (source_captures, root / "captures"),
            ):
                if not src.exists():
                    continue
                outcome = _transfer_tree(src, dst, allow_rename=True)
                if outcome == "moved":
                    moved.append((src, dst))
            if source_db.is_file():
                _copy_db(source_db, root / "app.db")
        _activate_vault(root, old_state)
    except VaultError as exc:
        warnings = _rollback_created_vault(root, created_root, moved)
        if warnings:
            raise VaultError(f"{exc} {' '.join(warnings)}") from exc
        raise
    except Exception as exc:
        warnings = _rollback_created_vault(root, created_root, moved)
        message = f"Could not create the vault at {target}: {exc}"
        if warnings:
            message = f"{message} {' '.join(warnings)}"
        raise VaultError(message) from exc

    warnings: list[str] = []
    if migrate_source:
        # Old copies are removed only after the new vault is live and the
        # pointer is safely written. Same-volume moves are already gone.
        warnings.extend(
            _remove_source_library(source_projects, source_db, source_captures)
        )
    return {
        "action": "created",
        "path": str(root.resolve()),
        "migrated": migrate_source,
        "books": current_book_count(),
        "warnings": warnings,
    }


def select_vault(raw_path: str, *, migrate: bool = True) -> dict[str, Any]:
    """Open an existing vault or create/migrate into a new vault folder."""
    target = normalize_path(raw_path)
    with _OPERATION_LOCK:
        try:
            with manager.vault_switch():
                ensure_idle()
                kind = classify_target(target)
                if kind == "same":
                    # Re-validate and rebase (the folder may have been copied
                    # back into place while the app was open).
                    _open_existing_locked(target)
                    return {
                        "action": "same",
                        "path": str(target.resolve()),
                        "migrated": False,
                        "books": current_book_count(),
                        "warnings": [],
                    }
                if kind == "existing":
                    _open_existing_locked(target)
                    return {
                        "action": "existing",
                        "path": str(target.resolve()),
                        "migrated": False,
                        "books": current_book_count(),
                        "warnings": [],
                    }
                return _create_vault_locked(target, migrate=migrate)
        except ProjectBusy as exc:
            raise VaultError(str(exc)) from exc
