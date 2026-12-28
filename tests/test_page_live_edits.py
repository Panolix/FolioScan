"""Tests for instant single-page reprocess, single-spread resplit, and per-page OCR."""

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from textbook_scanner import db, settings
from textbook_scanner.jobs import JobContext, manager
from textbook_scanner.main import app
from textbook_scanner.pipeline.import_images import import_images
from textbook_scanner.pipeline.preprocess import preprocess_project


class QuietCtx(JobContext):
    def __init__(self):
        self.logs = []
        self.cache = True
        self.metrics = {"cache_hits": 0, "timings": {}}

    def check_cancelled(self):
        pass

    def log(self, message):
        self.logs.append(str(message))

    def progress(self, percent, message=None):
        if message:
            self.log(message)


class PageLiveEditsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.enterContext(
            patch.multiple(
                settings,
                DATA_DIR=self.root / "data",
                PROJECTS_DIR=self.root / "data/projects",
                DB_PATH=self.root / "data/app.db",
                LOG_DIR=self.root / "data/logs",
            )
        )
        self.client = self.enterContext(TestClient(app))
        self.camera = self.root / "camera"
        self.camera.mkdir()
        img = Image.new("RGB", (480, 320), (245, 245, 245))
        draw = ImageDraw.Draw(img)
        draw.rectangle([20, 40, 210, 260], fill=(30, 30, 30))
        draw.rectangle([270, 40, 460, 260], fill=(90, 90, 90))
        img.save(self.camera / "spread01.jpg")
        self.ctx = QuietCtx()

    def _wait(self, job_id: str) -> dict:
        self.assertTrue(manager.wait_workers(timeout=15))
        resp = self.client.get(f"/api/jobs/{job_id}")
        self.assertEqual(resp.status_code, 200)
        return resp.json()

    def _make_book(self, *, split_spreads: int = 0) -> int:
        pid = db.create_project(
            "Live Edits", "Author", str(self.camera), page_size="a4"
        )
        db.update_project(
            pid,
            auto_rotate=0,
            smart_crop=0,
            smart_dewarp=0,
            dewarp=0,
            split_spreads=split_spreads,
            level_lighting=0,
            glare_reduction=0,
            dpi=150,
        )
        import_images(pid, self.ctx)
        preprocess_project(pid, self.ctx)
        return pid

    def test_single_page_reprocess_applies_rotation_and_cache_busts(self):
        pid = self._make_book(split_spreads=0)
        before = self.client.get(f"/api/projects/{pid}/pages/1").json()
        self.assertEqual(before["rotation"], 0)
        self.assertIn("?v=", before["images"]["work"])
        self.assertIn("?v=", before["images"]["thumb"])
        with Image.open(db.get_page(pid, 1)["work_path"]) as im:
            before_size = im.size

        edit = self.client.post(f"/api/projects/{pid}/pages/1", json={"rotation": 90})
        self.assertEqual(edit.status_code, 200)
        self.assertEqual(edit.json()["rotation"], 90)
        self.assertIn("manual_pending", edit.json()["flags"])

        started = self.client.post(f"/api/projects/{pid}/pages/1/reprocess")
        self.assertEqual(started.status_code, 200)
        job = self._wait(started.json()["job_id"])
        self.assertEqual(job["status"], "done", job.get("message"))

        after = self.client.get(f"/api/projects/{pid}/pages/1").json()
        self.assertEqual(after["status"], "preprocessed")
        self.assertEqual(after["rotation"], 90)
        self.assertIn("manual_rotation:90", after["flags"])
        self.assertNotIn("manual_pending", after["flags"])
        self.assertNotEqual(after["work_hash"], before["work_hash"])
        with Image.open(db.get_page(pid, 1)["work_path"]) as im:
            self.assertEqual(im.size, (before_size[1], before_size[0]))

    def test_single_spread_resplit_updates_both_halves_and_returns_split(self):
        pid = self._make_book(split_spreads=1)
        pages = db.list_pages(pid)
        self.assertEqual(len(pages), 2)
        db.update_page(pages[0]["id"], crop_override="[0.05,0.05,0.95,0.95]")

        edit = self.client.post(f"/api/projects/{pid}/pages/1", json={"split": 0.4})
        self.assertEqual(edit.status_code, 200)
        self.assertAlmostEqual(edit.json()["split"], 0.4, places=3)

        started = self.client.post(f"/api/projects/{pid}/pages/1/resplit")
        self.assertEqual(started.status_code, 200)
        job = self._wait(started.json()["job_id"])
        self.assertEqual(job["status"], "done", job.get("message"))

        left = self.client.get(f"/api/projects/{pid}/pages/1").json()
        right = self.client.get(f"/api/projects/{pid}/pages/2").json()
        self.assertEqual(left["status"], "preprocessed")
        self.assertEqual(right["status"], "preprocessed")
        self.assertAlmostEqual(left["split"], 0.4, places=3)
        self.assertAlmostEqual(right["split"], 0.4, places=3)
        self.assertEqual(db.get_page(pid, 1)["crop_override"], "")
        with (
            Image.open(db.get_page(pid, 1)["source_path"]) as left_im,
            Image.open(db.get_page(pid, 2)["source_path"]) as right_im,
        ):
            self.assertLess(left_im.width, right_im.width)

    def test_per_page_ocr_stores_fresh_text_and_invalidates_on_reprocess(self):
        pid = self._make_book(split_spreads=0)
        self.client.post(
            f"/api/projects/{pid}/pages/1",
            json={"expected_phrases": ["Hallo Welt"]},
        )

        def fake_ocr(source, output, sidecar, engine, languages, ctx):
            Path(sidecar).write_text("Hallo Welt von Seite 1", encoding="utf-8")
            Path(output).write_bytes(Path(source).read_bytes())

        with patch("textbook_scanner.pipeline.ocr.ocr_document", side_effect=fake_ocr):
            started = self.client.post(
                f"/api/projects/{pid}/pages/1/ocr",
                json={"engine": "tesseract"},
            )
            self.assertEqual(started.status_code, 200)
            job = self._wait(started.json()["job_id"])
            self.assertEqual(job["status"], "done", job.get("message"))

        meta = self.client.get(f"/api/projects/{pid}/pages/1").json()
        self.assertEqual(meta["ocr_text"], "Hallo Welt von Seite 1")
        self.assertTrue(meta["manual_ocr"]["fresh"])
        self.assertEqual(meta["manual_ocr"]["engine"], "tesseract")
        self.assertEqual(meta["manual_ocr"]["phrase_check"]["missing_phrases"], [])

        # Rotating + reprocessing invalidates freshness of the previous manual OCR.
        self.client.post(f"/api/projects/{pid}/pages/1", json={"rotation": 180})
        reproc = self.client.post(f"/api/projects/{pid}/pages/1/reprocess")
        self.assertEqual(self._wait(reproc.json()["job_id"])["status"], "done")
        meta_after = self.client.get(f"/api/projects/{pid}/pages/1").json()
        self.assertFalse(meta_after["manual_ocr"]["fresh"])

    def test_excluded_page_rejects_reprocess_and_ocr(self):
        pid = self._make_book(split_spreads=0)
        self.client.post(f"/api/projects/{pid}/pages/1", json={"excluded": True})
        self.assertEqual(
            self.client.post(f"/api/projects/{pid}/pages/1/reprocess").status_code, 409
        )
        self.assertEqual(
            self.client.post(f"/api/projects/{pid}/pages/1/ocr").status_code, 409
        )

    def test_legacy_v5_database_gains_manual_ocr_column_and_split_edit_works(self):
        pid = self._make_book(split_spreads=1)
        # Simulate an existing install whose DB was created before v1.2.15:
        # schema v5, without the manual_ocr_json column that was mistakenly
        # placed in the v1 migration tables.
        legacy = sqlite3.connect(settings.DB_PATH)
        try:
            with legacy:
                legacy.execute("ALTER TABLE pages DROP COLUMN manual_ocr_json")
                legacy.execute("PRAGMA user_version = 5")
        finally:
            legacy.close()
        db.init_db()
        with db.connect() as conn:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(pages)")}
            version = conn.execute("PRAGMA user_version").fetchone()[0]
        self.assertIn("manual_ocr_json", columns)
        self.assertGreaterEqual(int(version), 6)

        edit = self.client.post(f"/api/projects/{pid}/pages/1", json={"split": 0.42})
        self.assertEqual(edit.status_code, 200, edit.text)
        self.assertAlmostEqual(edit.json()["split"], 0.42, places=3)
        started = self.client.post(f"/api/projects/{pid}/pages/1/resplit")
        self.assertEqual(started.status_code, 200)
        job = self._wait(started.json()["job_id"])
        self.assertEqual(job["status"], "done", job.get("message"))
        self.assertEqual(db.get_page(pid, 1)["status"], "preprocessed")
        self.assertEqual(db.get_page(pid, 2)["status"], "preprocessed")

    def test_page_metadata_keeps_published_ocr_text_after_page_edit(self):
        pid = self._make_book(split_spreads=0)
        out = Path(db.get_project(pid)["root_dir"]) / "out"
        out.mkdir(parents=True, exist_ok=True)
        (out / "book.txt").write_text("Hallo Seite eins", encoding="utf-8")
        db.update_project(pid, status="done")

        edited = self.client.post(
            f"/api/projects/{pid}/pages/1", json={"expected_phrases": ["Hallo"]}
        )
        self.assertEqual(edited.status_code, 200)
        self.assertEqual(edited.json()["project_status"], "needs_ocr")
        meta = self.client.get(f"/api/projects/{pid}/pages/1").json()
        self.assertEqual(meta["ocr_text"], "Hallo Seite eins")

    def test_page_filter_counts_reserve_width_without_inner_gaps(self):
        pid = self._make_book(split_spreads=0)
        html = self.client.get(f"/projects/{pid}").text
        self.assertIn('class="count-stack"', html)
        self.assertIn('class="count-ghost"', html)
        self.assertNotIn("count-slot", html)
        self.assertNotIn('ch" data-count-', html)
        self.assertIn("data-count-flagged>", html)
        self.assertIn("data-count-included>", html)

    def test_review_modal_places_feedback_outside_tabs_and_exposes_controls(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.text
        self.assertLess(
            html.index('id="review-feedback"'),
            html.index('data-inspector-pane="inspect"'),
        )
        for token in (
            'data-review-edit="rotate-ccw"',
            'data-review-edit="rotate-180"',
            'data-review-edit="rotate"',
            'id="rotation-badge"',
            'id="page-ocr-engine"',
            'data-review-edit="page-ocr"',
            'id="expected-phrases"',
        ):
            self.assertIn(token, html)


if __name__ == "__main__":
    unittest.main()
