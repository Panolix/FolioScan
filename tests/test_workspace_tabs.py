"""Book workspace tabs switch panels in place instead of scrolling the page."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from folioscan import db, settings
from folioscan.main import app
from folioscan.versions import runtime_versions


class WorkspaceTabTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(
            tempfile.TemporaryDirectory(prefix="folioscan-tabs-")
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
                VAULT_CONFIG_PATH=self.root / "config" / "config.json",
            )
        )
        db.init_db()
        self.pid = db.create_project("Tab Book", "Author", "")
        self.project = db.get_project(self.pid)
        self.book = Path(self.project["root_dir"])

    def _html(self) -> str:
        with TestClient(app) as client:
            response = client.get(f"/projects/{self.pid}")
            self.assertEqual(response.status_code, 200)
            return response.text

    def test_fresh_book_opens_setup_tab(self):
        html = self._html()
        self.assertIn('data-workspace-tab="setup"', html)
        self.assertIn('data-workspace-tab="review"', html)
        self.assertNotIn("data-jump-step", html)
        self.assertNotIn('data-workspace-tab="output"', html)
        self.assertIn('aria-selected="true" class="pillar-tab is-active" data-workspace-tab="setup"', html)
        self.assertIn('data-workspace-panel="setup" id="step-setup" class="card settings-panel" open', html)
        self.assertIn('data-workspace-panel="review" id="step-process" class="card hidden" hidden', html)

    def test_pages_without_pdf_open_review_tab(self):
        source = self.book / "source" / "raw" / "page_01.jpg"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"fake")
        db.add_page(self.pid, 1, "page_01.jpg", str(source), 120, 160, "")
        db.update_project(self.pid, status="imported")
        html = self._html()
        self.assertIn('aria-selected="true" class="pillar-tab is-active" data-workspace-tab="review"', html)
        self.assertIn('data-workspace-panel="review" id="step-process" class="card">', html)
        self.assertRegex(
            html,
            r'data-workspace-panel="setup" id="step-setup" class="card settings-panel"\s+hidden',
        )

    def test_ready_pdf_opens_output_tab_and_other_panels_are_hidden(self):
        out = self.book / "out"
        out.mkdir(parents=True, exist_ok=True)
        (out / "book.pdf").write_bytes(b"%PDF-1.4")
        (out / "report.json").write_text(
            json.dumps({"runtime": runtime_versions()}), encoding="utf-8"
        )
        db.update_project(self.pid, status="done", ocr_revision="rev-1")
        html = self._html()
        self.assertIn('aria-selected="true" class="pillar-tab is-active" data-workspace-tab="output"', html)
        self.assertIn('data-workspace-panel="output" id="step-output" class="card output-hero is-ready">', html)
        self.assertIn("data-workspace-panel=\"review\" id=\"step-process\" class=\"card\" hidden", html)

    def test_tab_click_handler_switches_panels_without_scrolling(self):
        app_js = (
            Path(__file__).resolve().parents[1]
            / "src/folioscan/static/app.js"
        ).read_text(encoding="utf-8")
        self.assertIn("function showWorkspaceTab(name)", app_js)
        self.assertIn("data-workspace-tab", app_js)
        self.assertNotIn("data-jump-step", app_js)
        tab_handler = app_js[app_js.index("const workspaceTab ="):]
        self.assertIn("showWorkspaceTab(workspaceTab.dataset.workspaceTab)", tab_handler)
        self.assertNotIn("scrollIntoView", tab_handler[:300])


if __name__ == "__main__":
    unittest.main()
