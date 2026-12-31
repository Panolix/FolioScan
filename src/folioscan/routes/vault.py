"""Vault setup and switching routes."""

from __future__ import annotations

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse

from .. import settings, vault
from .shared import redirect_url, templates

router = APIRouter()


def _stop_camera_preview() -> None:
    try:
        from .camera import shutdown_camera

        shutdown_camera()
    except Exception:  # noqa: BLE001 - best-effort before moving captures
        pass


def _setup_context() -> dict:
    reason = settings.vault_setup_reason()
    missing_path = ""
    if (
        settings.VAULT_DIR is not None
        and settings.VAULT_SOURCE == "config"
        and not settings.VAULT_DIR.is_dir()
    ):
        missing_path = str(settings.VAULT_DIR)
    invalid_path = (
        str(settings.VAULT_DIR)
        if reason == "invalid" and settings.VAULT_DIR is not None
        else ""
    )
    suggested = str(vault.suggested_vault_path())
    return {
        "mode": reason,
        "missing_path": missing_path,
        "invalid_path": invalid_path,
        "db_error": settings.VAULT_DB_ERROR,
        "current_vault": str(settings.VAULT_DIR) if settings.VAULT_DIR is not None else "",
        "suggested_path": suggested,
        "input_path": missing_path or suggested,
        "book_count": vault.current_book_count(),
        "library_dir": str(settings.PROJECTS_DIR),
    }


def _migrate_requested(value: str | None) -> bool:
    return value not in (None, "", "0", "false", "off")


@router.get("/vault/setup", response_class=HTMLResponse)
def vault_setup_page(request: Request):
    return templates.TemplateResponse(request, "vault_setup.html", _setup_context())


@router.post("/vault/setup")
def save_vault_setup(vault_path: str = Form(""), migrate: str | None = Form(None)):
    existing_books = vault.current_book_count()
    _stop_camera_preview()
    try:
        result = vault.select_vault(vault_path, migrate=_migrate_requested(migrate))
    except vault.VaultError as exc:
        return redirect_url("/vault/setup", str(exc), "error")
    path = result["path"]
    if result["action"] == "existing":
        message = f"Opened the vault at {path}"
        if existing_books:
            message += (
                f". The {existing_books} book{'s' if existing_books != 1 else ''} "
                "in the app folder were left untouched"
            )
    elif result["migrated"]:
        count = int(result.get("books") or 0)
        books = f"{count} book{'s' if count != 1 else ''}"
        message = f"Created the vault at {path} with {books}" if count else f"Created the vault at {path}"
    else:
        message = f"Created the vault at {path}"
    if result.get("warnings"):
        return redirect_url("/", f"{message}. {result['warnings'][0]}", "error")
    return redirect_url("/", message)


@router.post("/settings/vault")
def save_vault_settings(vault_path: str = Form(""), migrate: str | None = Form(None)):
    _stop_camera_preview()
    try:
        result = vault.select_vault(vault_path, migrate=_migrate_requested(migrate))
    except vault.VaultError as exc:
        return redirect_url("/settings", str(exc), "error")
    path = result["path"]
    action = result["action"]
    if action == "same":
        message = f"Already using the vault at {path}"
    elif action == "existing":
        message = (
            f"Switched to the vault at {path}. "
            "The previous library was left untouched."
        )
    elif result["migrated"]:
        count = int(result.get("books") or 0)
        if count:
            message = (
                f"Moved {count} book{'s' if count != 1 else ''} "
                f"into the new vault at {path}"
            )
        else:
            message = f"Created the vault at {path}"
    else:
        message = (
            f"Created an empty vault at {path}. "
            "Your previous books were left where they were."
        )
    if result.get("warnings"):
        return redirect_url("/settings", f"{message}. {result['warnings'][0]}", "error")
    return redirect_url("/settings", message)
