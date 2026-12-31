"""Vault creation/migration/relocation and first-run setup regression tests."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from folioscan import db, provenance, settings, vault
from folioscan.jobs import ProjectBusy, manager
from folioscan.main import app

_EXPLICIT_ENV = {
    "FOLIOSCAN_HOME": "",
    "FOLIOSCAN_VAULT": "",
    "FOLIOSCAN_AUTOCLOSE": "",
    "FOLIOSCAN_BROWSER": "",
    "FOLIOSCAN_SHUTDOWN_FILE": "",
}


class VaultTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(
            tempfile.TemporaryDirectory(prefix="folioscan-vault-")
        )
        self.root = Path(self.temp)
        self.enterContext(
            patch.multiple(
                settings,
                APP_ROOT=self.root,
                DATA_DIR=self.root / "data",
                PROJECTS_DIR=self.root / "projects",
                DB_PATH=self.root / "data" / "app.db",
                LOG_DIR=self.root / "data" / "logs",
                VAULT_DIR=None,
                VAULT_SOURCE="legacy",
                CONFIG_DIR=self.root / "config",
                VAULT_CONFIG_PATH=self.root / "config" / "config.json",
            )
        )
        db.init_db()

    def _make_book(self, title: str = "Vault Book") -> dict:
        pid = db.create_project(title, "Author", "")
        project = db.get_project(pid)
        book = Path(project["root_dir"])
        capture = settings.captures_dir() / str(project["slug"])
        capture.mkdir(parents=True, exist_ok=True)
        (capture / "cap_01.jpg").write_bytes(b"camera-original")
        source = book / "source" / "raw" / "page_01.jpg"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"page-source")
        work = book / "work" / "page_01.jpg"
        work.parent.mkdir(parents=True, exist_ok=True)
        work.write_bytes(b"processed-page")
        thumb = book / "thumbs" / "page_01.jpg"
        thumb.parent.mkdir(parents=True, exist_ok=True)
        thumb.write_bytes(b"thumb")
        original = book / "originals" / ("a" * 64) / "cap_01.jpg"
        original.parent.mkdir(parents=True, exist_ok=True)
        original.write_bytes(b"camera-original")
        flatfield = book / "calibration" / "white-sheet.jpg"
        flatfield.parent.mkdir(parents=True, exist_ok=True)
        flatfield.write_bytes(b"white-sheet")
        out = book / "out" / "book.pdf"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"%PDF-1.4")
        out_txt = book / "out" / "book.txt"
        out_txt.write_bytes(b"text")
        logs = book / "logs" / "job.log"
        logs.parent.mkdir(parents=True, exist_ok=True)
        logs.write_text("job log", encoding="utf-8")
        catalog = json.dumps(
            [
                {
                    "name": "cap_01.jpg",
                    "path": original.relative_to(book).as_posix(),
                    "sha256": "a" * 64,
                }
            ]
        )
        db.replace_pages(
            pid,
            [
                {
                    "page_no": 1,
                    "source_name": "cap_01.jpg",
                    "source_path": str(source),
                    "work_path": str(work),
                    "thumb_path": str(thumb),
                    "original_path": str(original),
                    "original_hash": "a" * 64,
                    "width": 120,
                    "height": 160,
                    "sort_order": 1,
                }
            ],
            original_catalog=catalog,
            import_config="cfg",
            import_source_dir=str(capture),
        )
        db.update_project(
            pid,
            source_dir=str(capture),
            flatfield_path=str(flatfield),
            output_pdf=str(out),
            output_txt=str(out_txt),
        )
        self.external_exports = str(
            self.root.parent / f"{self.root.name}-exports"
        )
        db.set_setting("default_output_dir", self.external_exports)
        job_id = db.create_job(pid, "ocr", str(logs))
        db.update_job(job_id, status="done")
        provenance.save_manifest(pid)
        return {
            "pid": pid,
            "slug": str(project["slug"]),
            "old_root": book,
            "capture": capture,
            "source": source,
            "work": work,
            "thumb": thumb,
            "original": original,
            "flatfield": flatfield,
            "out": out,
            "out_txt": out_txt,
            "logs": logs,
        }

    def _assert_book_rebased(self, info: dict, new_root: Path) -> None:
        project = db.get_project(info["pid"])
        self.assertEqual(Path(project["root_dir"]), new_root)
        self.assertEqual(Path(project["source_dir"]), new_root.parent.parent / "captures" / info["slug"])
        self.assertEqual(Path(project["import_source_dir"]), new_root.parent.parent / "captures" / info["slug"])
        self.assertEqual(Path(project["flatfield_path"]), new_root / "calibration" / "white-sheet.jpg")
        self.assertEqual(Path(project["output_pdf"]), new_root / "out" / "book.pdf")
        self.assertEqual(Path(project["output_txt"]), new_root / "out" / "book.txt")
        page = db.list_pages(info["pid"])[0]
        self.assertEqual(Path(page["source_path"]), new_root / "source" / "raw" / "page_01.jpg")
        self.assertEqual(Path(page["work_path"]), new_root / "work" / "page_01.jpg")
        self.assertEqual(Path(page["thumb_path"]), new_root / "thumbs" / "page_01.jpg")
        self.assertEqual(Path(page["original_path"]), new_root / "originals" / ("a" * 64) / "cap_01.jpg")
        job = db.latest_job(info["pid"])
        self.assertEqual(Path(job["log_path"]), new_root / "logs" / "job.log")
        for key in ("source", "work", "thumb", "original", "flatfield", "out", "out_txt", "logs"):
            self.assertTrue(Path(project["root_dir"]).exists())
        self.assertTrue((new_root / "source" / "raw" / "page_01.jpg").is_file())
        self.assertTrue((new_root / "work" / "page_01.jpg").is_file())
        self.assertTrue((new_root / "thumbs" / "page_01.jpg").is_file())
        self.assertTrue((new_root / "originals" / ("a" * 64) / "cap_01.jpg").is_file())
        self.assertTrue((new_root / "calibration" / "white-sheet.jpg").is_file())
        self.assertTrue((new_root / "out" / "book.pdf").is_file())
        self.assertTrue((new_root / "logs" / "job.log").is_file())
        self.assertTrue((new_root.parent.parent / "captures" / info["slug"] / "cap_01.jpg").is_file())
        catalog = json.loads(project["original_catalog"])
        self.assertEqual(catalog[0]["path"], "originals/" + "a" * 64 + "/cap_01.jpg")
        # Still editable/verifiable after the move and manifest writes stay valid.
        db.update_page(int(page["id"]), approved=1)
        provenance.save_manifest(info["pid"])

    def test_migrate_legacy_library_into_vault_and_remove_old_copy(self):
        info = self._make_book()
        target = self.root / "MyVault"
        result = vault.select_vault(str(target), migrate=True)
        self.assertEqual(result["action"], "created")
        self.assertTrue(result["migrated"])
        self.assertEqual(result["books"], 1)
        self.assertEqual(result["warnings"], [])
        self.assertTrue(settings.vault_active())
        self.assertEqual(settings.VAULT_DIR, target)
        self.assertEqual(settings.PROJECTS_DIR, target / "projects")
        self.assertEqual(settings.DB_PATH, target / "app.db")
        self.assertEqual(settings.captures_dir(), target / "captures")
        marker = json.loads((target / vault.VAULT_MARKER).read_text(encoding="utf-8"))
        self.assertEqual(marker, {"app": "folioscan", "kind": "vault", "version": 1})
        new_root = target / "projects" / info["slug"]
        self._assert_book_rebased(info, new_root)
        self.assertTrue((target / "captures" / info["slug"] / "cap_01.jpg").is_file())
        self.assertEqual(
            db.get_setting("default_output_dir"), self.external_exports
        )
        pointer = json.loads(
            Path(settings.VAULT_CONFIG_PATH).read_text(encoding="utf-8")
        )
        self.assertEqual(Path(pointer["vault_path"]), target.resolve())
        self.assertFalse(info["old_root"].exists())
        self.assertFalse((self.root / "projects").exists())
        self.assertFalse(info["capture"].exists())
        self.assertFalse((self.root / "data" / "app.db").exists())
        # Rebasing again on startup is a no-op.
        self.assertEqual(db.rebase_paths(), 0)

    def test_moved_vault_folder_rebases_paths_when_reopened(self):
        info = self._make_book()
        target = self.root / "Vault A"
        vault.select_vault(str(target), migrate=True)
        # An output folder chosen inside the vault moves with the vault.
        db.set_setting("default_output_dir", str(target / "Exports"))
        moved = self.root / "Vault Moved"
        os.rename(target, moved)
        result = vault.select_vault(str(moved), migrate=False)
        self.assertEqual(result["action"], "existing")
        self.assertEqual(result["books"], 1)
        self._assert_book_rebased(info, moved / "projects" / info["slug"])
        self.assertTrue((moved / "captures" / info["slug"] / "cap_01.jpg").is_file())
        self.assertEqual(db.get_setting("default_output_dir"), str(moved / "Exports"))
        pointer = json.loads(
            Path(settings.VAULT_CONFIG_PATH).read_text(encoding="utf-8")
        )
        self.assertEqual(Path(pointer["vault_path"]), moved.resolve())
        self.assertFalse(target.exists())

    def test_cross_volume_copy_fallback_verifies_then_removes_source(self):
        info = self._make_book()
        target = self.root / "CopiedVault"
        with patch.object(vault, "_same_device", return_value=False):
            result = vault.select_vault(str(target), migrate=True)
        self.assertTrue(result["migrated"])
        self._assert_book_rebased(info, target / "projects" / info["slug"])
        self.assertFalse(info["old_root"].exists())
        self.assertFalse((self.root / "data" / "app.db").exists())
        self.assertFalse((self.root / "data" / "captures").exists())

    def test_failed_pointer_write_rolls_back_without_losing_source(self):
        info = self._make_book()
        target = self.root / "RollbackVault"
        with patch.object(
            settings, "write_vault_pointer", side_effect=OSError("disk full")
        ):
            with self.assertRaises(vault.VaultError):
                vault.select_vault(str(target), migrate=True)
        self.assertFalse(settings.vault_active())
        self.assertEqual(settings.PROJECTS_DIR, self.root / "projects")
        self.assertEqual(settings.DB_PATH, self.root / "data" / "app.db")
        self.assertTrue(info["old_root"].is_dir())
        self.assertTrue((info["old_root"] / "source" / "raw" / "page_01.jpg").is_file())
        self.assertTrue((self.root / "data" / "app.db").is_file())
        self.assertEqual(db.get_project(info["pid"])["title"], "Vault Book")
        page = db.list_pages(info["pid"])[0]
        self.assertEqual(Path(page["source_path"]), info["source"])
        self.assertFalse(target.exists())
        self.assertFalse(Path(settings.VAULT_CONFIG_PATH).exists())

    def test_non_vault_non_empty_folder_is_rejected(self):
        self._make_book()
        bad = self.root / "NotAVault"
        bad.mkdir()
        (bad / "notes.txt").write_text("keep me", encoding="utf-8")
        with self.assertRaises(vault.VaultError):
            vault.select_vault(str(bad), migrate=True)
        self.assertFalse(settings.vault_active())
        self.assertTrue((bad / "notes.txt").is_file())

    def test_new_empty_vault_without_migrate_leaves_old_books_untouched(self):
        info = self._make_book()
        fresh = self.root / "FreshVault"
        fresh.mkdir()
        result = vault.select_vault(str(fresh), migrate=False)
        self.assertEqual(result["action"], "created")
        self.assertFalse(result["migrated"])
        self.assertEqual(result["books"], 0)
        self.assertEqual(settings.VAULT_DIR, fresh)
        self.assertEqual(db.list_projects(), [])
        self.assertTrue((info["old_root"] / "out" / "book.pdf").is_file())
        self.assertTrue((self.root / "data" / "app.db").is_file())

    def test_nested_targets_are_rejected_without_creating_folders(self):
        self._make_book()
        for candidate in (
            self.root / "projects" / "Nested",
            self.root / "data" / "captures" / "Nested",
            self.root / "data" / "Nested",
        ):
            with self.assertRaises(vault.VaultError):
                vault.select_vault(str(candidate), migrate=True)
            self.assertFalse(candidate.exists())
        target = self.root / "ActiveVault"
        vault.select_vault(str(target), migrate=True)
        for candidate in (
            target / "Nested",
            target / "projects" / "Nested",
            target / "captures" / "Nested",
        ):
            with self.assertRaises(vault.VaultError):
                vault.select_vault(str(candidate), migrate=False)
            self.assertFalse(candidate.exists())

    def test_corrupt_vault_database_shows_recovery_and_allows_new_vault(self):
        info = self._make_book()
        target = self.root / "CorruptVault"
        vault.select_vault(str(target), migrate=True)
        bad_bytes = b"this is not a sqlite database"
        (target / "app.db").write_bytes(bad_bytes)
        (target / "app.db-wal").unlink(missing_ok=True)
        (target / "app.db-shm").unlink(missing_ok=True)
        fresh = self.root / "RecoveredVault"
        with (
            patch.multiple(
                settings,
                VAULT_DIR=target,
                VAULT_SOURCE="config",
                PROJECTS_DIR=target / "projects",
                DB_PATH=target / "app.db",
                VAULT_DB_ERROR="",
            ),
            patch.dict(os.environ, _EXPLICIT_ENV),
        ):
            with TestClient(app) as client:
                response = client.get("/", follow_redirects=False)
                self.assertEqual(response.status_code, 303)
                self.assertEqual(response.headers["location"], "/vault/setup")
                page = client.get("/vault/setup")
                self.assertEqual(page.status_code, 200)
                self.assertIn("could not open the library database", page.text)
                self.assertIn(str(target), page.text)
                response = client.post(
                    "/vault/setup",
                    data={"vault_path": str(fresh), "migrate": "0"},
                    follow_redirects=False,
                )
                self.assertEqual(response.status_code, 303)
                self.assertTrue(response.headers["location"].startswith("/?"))
                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                self.assertEqual(settings.VAULT_DIR, fresh)
                self.assertEqual(settings.VAULT_DB_ERROR, "")
                self.assertEqual(db.list_projects(), [])
        self.assertEqual((target / "app.db").read_bytes(), bad_bytes)
        self.assertTrue(
            (target / "projects" / info["slug"] / "out" / "book.pdf").is_file()
        )

    def test_recreated_empty_vault_folder_is_initialized_again(self):
        self._make_book()
        target = self.root / "RecreatedVault"
        vault.select_vault(str(target), migrate=True)
        aside = self.root / "OriginalVaultAside"
        os.rename(target, aside)
        target.mkdir()
        with (
            patch.multiple(
                settings,
                VAULT_DIR=target,
                VAULT_SOURCE="config",
                PROJECTS_DIR=target / "projects",
                DB_PATH=target / "app.db",
                VAULT_DB_ERROR="",
            ),
            patch.dict(os.environ, _EXPLICIT_ENV),
        ):
            with TestClient(app) as client:
                response = client.get("/", follow_redirects=False)
                self.assertEqual(response.status_code, 303)
                page = client.get("/vault/setup")
                self.assertEqual(page.status_code, 200)
                self.assertIn("Choose a vault folder", page.text)
                response = client.post(
                    "/vault/setup",
                    data={"vault_path": str(target), "migrate": "0"},
                    follow_redirects=False,
                )
                self.assertEqual(response.status_code, 303)
                self.assertTrue((target / vault.VAULT_MARKER).is_file())
                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                self.assertEqual(settings.VAULT_DIR, target)

    def test_job_guard_blocks_edits_and_switches_during_vault_switch(self):
        info = self._make_book()
        with manager.vault_switch():
            self.assertTrue(manager.busy())
            with self.assertRaises(ProjectBusy):
                with manager.edit(info["pid"]):
                    pass
            with self.assertRaises(vault.VaultError):
                vault.select_vault(str(self.root / "DuringSwitch"), migrate=False)
        self.assertFalse(manager.busy())
        vault.select_vault(str(self.root / "AfterSwitch"), migrate=True)
        self.assertEqual(settings.VAULT_DIR, self.root / "AfterSwitch")

    def test_capture_source_dir_rebases_even_when_project_root_is_unchanged(self):
        info = self._make_book()
        target = self.root / "CaptureVault"
        vault.select_vault(str(target), migrate=True)
        old_capture = str(
            self.root / "data" / "captures" / info["slug"]
        )
        db.update_project(info["pid"], source_dir=old_capture)
        changed = db.rebase_paths(
            extra_mappings=[(self.root / "data" / "captures", target / "captures")]
        )
        self.assertGreaterEqual(changed, 1)
        project = db.get_project(info["pid"])
        self.assertEqual(
            Path(project["source_dir"]),
            target / "captures" / info["slug"],
        )

    def test_failed_init_vault_cleans_partial_folders_for_retry(self):
        folder = self.root / "EmptyVaultFolder"
        folder.mkdir()
        with patch.object(vault, "_write_marker", side_effect=OSError("denied")):
            with self.assertRaises(vault.VaultError):
                vault.init_vault(folder)
        self.assertEqual(list(folder.iterdir()), [])
        vault.init_vault(folder)
        self.assertTrue((folder / "projects").is_dir())
        self.assertTrue((folder / "captures").is_dir())
        self.assertTrue((folder / vault.VAULT_MARKER).is_file())

    def test_rollback_revert_failure_keeps_files_in_target_and_reports_it(self):
        info = self._make_book()
        target = self.root / "LockedRollbackVault"
        old_projects = self.root / "projects"
        new_projects = target / "projects"
        real_rename = os.rename

        def flaky_rename(src, dst):
            if Path(src) == new_projects and Path(dst) == old_projects:
                raise OSError("locked by another process")
            return real_rename(src, dst)

        with (
            patch.object(vault.os, "rename", side_effect=flaky_rename),
            patch.object(
                settings, "write_vault_pointer", side_effect=OSError("disk full")
            ),
        ):
            with self.assertRaises(vault.VaultError) as caught:
                vault.select_vault(str(target), migrate=True)
        message = str(caught.exception)
        self.assertIn("Your files remain", message)
        self.assertIn(str(target), message)
        self.assertTrue(
            (new_projects / info["slug"] / "out" / "book.pdf").is_file()
        )

    def test_switching_to_existing_vault_keeps_previous_library(self):
        info = self._make_book()
        first = self.root / "FirstVault"
        vault.select_vault(str(first), migrate=True)
        second = self.root / "SecondVault"
        vault.init_vault(second)
        result = vault.select_vault(str(second), migrate=False)
        self.assertEqual(result["action"], "existing")
        self.assertEqual(settings.VAULT_DIR, second)
        self.assertEqual(db.list_projects(), [])
        self.assertTrue((first / "projects" / info["slug"] / "out" / "book.pdf").is_file())
        self.assertEqual(
            db.rebase_paths(), 0
        )

    def test_first_run_gate_requires_vault_and_migrates_books(self):
        info = self._make_book()
        target = self.root / "SetupVault"
        with (
            patch.dict(os.environ, _EXPLICIT_ENV),
            patch.object(settings.sys, "frozen", True, create=True),
        ):
            with TestClient(app) as client:
                response = client.get("/", follow_redirects=False)
                self.assertEqual(response.status_code, 303)
                self.assertEqual(response.headers["location"], "/vault/setup")
                page = client.get("/vault/setup")
                self.assertEqual(page.status_code, 200)
                self.assertIn("1 existing book", page.text)
                response = client.post(
                    "/vault/setup",
                    data={"vault_path": str(target), "migrate": "1"},
                    follow_redirects=False,
                )
                self.assertEqual(response.status_code, 303)
                self.assertTrue(response.headers["location"].startswith("/?"))
                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                self.assertIn("Vault Book", home.text)
                self.assertEqual(settings.VAULT_DIR, target)
                self._assert_book_rebased(info, target / "projects" / info["slug"])
                pointer = json.loads(
                    Path(settings.VAULT_CONFIG_PATH).read_text(encoding="utf-8")
                )
                self.assertEqual(Path(pointer["vault_path"]), target.resolve())

    def test_missing_configured_vault_shows_recovery_setup_page(self):
        missing = self.root / "MissingVault"
        with (
            patch.multiple(
                settings,
                VAULT_DIR=missing,
                VAULT_SOURCE="config",
                PROJECTS_DIR=missing / "projects",
                DB_PATH=missing / "app.db",
            ),
            patch.dict(os.environ, {**_EXPLICIT_ENV, "FOLIOSCAN_BROWSER": "1"}),
        ):
            with TestClient(app) as client:
                response = client.get("/", follow_redirects=False)
                self.assertEqual(response.status_code, 303)
                self.assertEqual(response.headers["location"], "/vault/setup")
                page = client.get("/vault/setup")
                self.assertEqual(page.status_code, 200)
                self.assertIn("Vault folder not found", page.text)
                self.assertIn(str(missing), page.text)
                self.assertFalse(missing.exists())
                # Submitting the same (still missing) folder creates a fresh
                # empty vault there instead of looping on "same vault".
                response = client.post(
                    "/vault/setup",
                    data={"vault_path": str(missing), "migrate": "1"},
                    follow_redirects=False,
                )
                self.assertEqual(response.status_code, 303)
                self.assertTrue(response.headers["location"].startswith("/?"))
                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                self.assertTrue(missing.is_dir())
                self.assertTrue((missing / vault.VAULT_MARKER).is_file())
                self.assertEqual(settings.VAULT_DIR, missing)

    def test_settings_route_can_create_empty_vault_without_moving(self):
        info = self._make_book()
        target = self.root / "SettingsVault"
        with TestClient(app) as client:
            response = client.post(
                "/settings/vault",
                data={"vault_path": str(target)},
                follow_redirects=False,
            )
            self.assertEqual(response.status_code, 303)
            self.assertTrue(response.headers["location"].startswith("/settings"))
            self.assertEqual(settings.VAULT_DIR, target)
            self.assertEqual(db.list_projects(), [])
            settings_page = client.get("/settings")
            self.assertEqual(settings_page.status_code, 200)
            self.assertIn(str(target), settings_page.text)
            self.assertIn("Switch vault", settings_page.text)
        self.assertTrue((info["old_root"] / "out" / "book.pdf").is_file())

    def test_settings_route_migrates_current_books(self):
        info = self._make_book()
        target = self.root / "MigratedVault"
        with TestClient(app) as client:
            response = client.post(
                "/settings/vault",
                data={"vault_path": str(target), "migrate": "1"},
                follow_redirects=False,
            )
            self.assertEqual(response.status_code, 303)
            self.assertEqual(settings.VAULT_DIR, target)
            self.assertEqual(len(db.list_projects()), 1)
            self._assert_book_rebased(info, target / "projects" / info["slug"])

    def test_config_dir_uses_platform_location_and_override(self):
        with patch.dict(
            os.environ,
            {"XDG_CONFIG_HOME": "/tmp/folioscan-xdg", "FOLIOSCAN_CONFIG_DIR": ""},
        ):
            self.assertEqual(
                settings._platform_config_dir("linux", os.environ, Path("/home/me")),
                Path("/tmp/folioscan-xdg/folioscan"),
            )
        with patch.dict(os.environ, {"FOLIOSCAN_CONFIG_DIR": "/tmp/custom-cfg"}):
            self.assertEqual(
                settings._platform_config_dir("linux", os.environ, Path("/home/me")),
                Path("/tmp/custom-cfg"),
            )


if __name__ == "__main__":
    unittest.main()
