"""Regression tests for Round 2 (v1.2.15) audit fixes."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from textbook_scanner import db, settings
from textbook_scanner.jobs import JobCancelled, JobContext, manager
from textbook_scanner.main import app
from textbook_scanner.pipeline import build_pdf, dewarp, glare, ocr, preprocess, syntheticdoc
from textbook_scanner.pipeline.import_images import import_images, resplit_spread_page
from textbook_scanner.qa import dehyphenate_text, fix_ocr_pipe_pronoun
from textbook_scanner.routes import pages as pages_route


class _QuietCtx(JobContext):
    def __init__(self, *, cache: bool = True):
        self.logs: list[str] = []
        self.cache = cache
        self.metrics = {"cache_hits": 0, "timings": {}}

    def check_cancelled(self):
        pass

    def log(self, message):
        self.logs.append(str(message))

    def progress(self, percent, message=None):
        if message:
            self.log(message)


class AuditV2FixesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tbs-audit-v2-")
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
        self.ctx = _QuietCtx()

    def _make_photo(self, path: Path, color=(240, 240, 240), size=(360, 260)) -> None:
        img = Image.new("RGB", size, color)
        draw = ImageDraw.Draw(img)
        draw.rectangle([20, 30, size[0] // 2 - 20, size[1] - 30], fill=(35, 35, 35))
        draw.rectangle([size[0] // 2 + 20, 30, size[0] - 20, size[1] - 30], fill=(75, 75, 75))
        img.save(path)

    def test_reimport_preserves_manual_ocr_json_for_unchanged_source(self):
        camera = self.root / "cam_reimport"
        camera.mkdir()
        self._make_photo(camera / "page_02.jpg", color=(245, 245, 245))
        pid = db.create_project("Manual OCR Reimport", "", str(camera), page_size="a4")
        db.update_project(pid, auto_rotate=0, smart_crop=0, split_spreads=0, dpi=150)
        import_images(pid, self.ctx)
        page1 = db.get_page(pid, 1)
        payload = json.dumps({"text": "Corrected text", "work_hash": "abc", "engine": "tesseract"})
        db.update_page(page1["id"], manual_ocr_json=payload)

        # Adding an earlier photo shifts page_no from 1 -> 2 while source bytes stay identical.
        self._make_photo(camera / "page_01.jpg", color=(230, 235, 240))
        import_images(pid, self.ctx)
        pages = db.list_pages(pid)
        self.assertEqual(len(pages), 2)
        shifted = next(p for p in pages if p["source_name"] == "page_02.jpg")
        self.assertEqual(shifted["page_no"], 2)
        self.assertEqual(shifted["manual_ocr_json"], payload)

        # Changing page_02 content on a normal re-import keeps the original
        # page + manual OCR intact and appends the new photo as page_02__2.jpg.
        self._make_photo(camera / "page_02.jpg", color=(210, 220, 210))
        import_images(pid, self.ctx)
        pages_after = db.list_pages(pid)
        original = next(p for p in pages_after if p["source_name"] == "page_02.jpg")
        disambiguated = next(p for p in pages_after if p["source_name"] == "page_02__2.jpg")
        self.assertEqual(original["manual_ocr_json"], payload)
        self.assertEqual(disambiguated["manual_ocr_json"], "")

        # Explicit replace_source=True replaces page_02 and discards stale manual_ocr_json.
        import_images(pid, self.ctx, replace_source=True)
        pages_replaced = db.list_pages(pid)
        changed = next(p for p in pages_replaced if p["source_name"] == "page_02.jpg")
        self.assertEqual(changed["manual_ocr_json"], "")

    def test_per_page_job_kinds_reject_second_page_instead_of_silently_dropping(self):
        camera = self.root / "cam_jobs"
        camera.mkdir()
        self._make_photo(camera / "p1.jpg")
        self._make_photo(camera / "p2.jpg", color=(230, 230, 230))
        pid = db.create_project("Job Isolation", "", str(camera), page_size="a4")
        db.update_project(pid, auto_rotate=0, smart_crop=0, split_spreads=0, dpi=150)
        import_images(pid, self.ctx)

        gate = threading.Event()
        entered = threading.Event()

        def slow_reprocess(_pid, _page_no, _ctx):
            entered.set()
            gate.wait(timeout=5)

        try:
            with patch("textbook_scanner.routes.pages.reprocess_page", side_effect=slow_reprocess):
                r1 = self.client.post(f"/api/projects/{pid}/pages/1/reprocess")
                self.assertEqual(r1.status_code, 200)
                self.assertTrue(entered.wait(timeout=5))

                # Same page deduplicates to the active job.
                r1_dup = self.client.post(f"/api/projects/{pid}/pages/1/reprocess")
                self.assertEqual(r1_dup.status_code, 200)
                self.assertEqual(r1_dup.json()["job_id"], r1.json()["job_id"])

                # A different page must return 409 ProjectBusy, not silently drop.
                r2 = self.client.post(f"/api/projects/{pid}/pages/2/reprocess")
                self.assertEqual(r2.status_code, 409)
        finally:
            gate.set()
            self.assertTrue(manager.wait_workers(timeout=10))

    def test_split_edit_and_resplit_clear_manual_ocr_on_both_siblings(self):
        camera = self.root / "cam_split"
        camera.mkdir()
        self._make_photo(camera / "spread.jpg", size=(480, 320))
        pid = db.create_project("Split Clear", "", str(camera), page_size="a4")
        db.update_project(
            pid, auto_rotate=0, smart_crop=0, split_spreads=1, level_lighting=0, dpi=150
        )
        import_images(pid, self.ctx)
        for p in db.list_pages(pid):
            db.update_page(p["id"], manual_ocr_json='{"text":"old"}')

        resp = self.client.post(f"/api/projects/{pid}/pages/1", json={"split": 0.45})
        self.assertEqual(resp.status_code, 200)
        for p in db.list_pages(pid):
            self.assertEqual(p["manual_ocr_json"], "")

        # Also verify resplit_spread_page directly clears stale manual_ocr_json.
        for p in db.list_pages(pid):
            db.update_page(p["id"], manual_ocr_json='{"text":"stale"}')
        resplit_spread_page(pid, 1, self.ctx)
        for p in db.list_pages(pid):
            self.assertEqual(p["manual_ocr_json"], "")

    def test_create_project_maps_ocr_language(self):
        cases = [
            ("en-US", "eng"),
            ("en-GB", "eng"),
            ("de-DE+en-US", "deu+eng"),
            ("de-DE", "deu"),
            ("fra+spa", "deu"),
        ]
        for lang, expected in cases:
            with self.subTest(lang=lang):
                r = self.client.post(
                    "/projects",
                    data={"title": f"Book {lang}", "language": lang},
                    follow_redirects=False,
                )
                self.assertEqual(r.status_code, 303)
                pid = int(r.headers["location"].split("/projects/")[1].split("?")[0])
                self.assertEqual(db.get_project(pid)["ocr_language"], expected)

    def test_capture_new_book_enforces_title_length(self):
        r = self.client.post("/capture/new-book", data={"title": "A" * 241})
        self.assertEqual(r.status_code, 400)
        r_ok = self.client.post(
            "/capture/new-book",
            data={"title": "B" * 240},
            follow_redirects=False,
        )
        self.assertEqual(r_ok.status_code, 303)

    def test_build_pdf_cache_hit_backfills_missing_lore_sidecar(self):
        camera = self.root / "cam_pdf"
        camera.mkdir()
        self._make_photo(camera / "p1.jpg")
        pid = db.create_project("Sidecar Cache", "", str(camera), page_size="a4")
        db.update_project(
            pid, auto_rotate=0, smart_crop=0, split_spreads=0, level_lighting=0, dpi=150
        )
        import_images(pid, self.ctx)
        preprocess.preprocess_project(pid, self.ctx)
        build_pdf.build_pdf(pid, self.ctx)

        project = db.get_project(pid)
        sidecar = Path(project["root_dir"]) / "out" / "book_raw.lore-sidecar.json"
        self.assertTrue(sidecar.is_file())
        sidecar.unlink()
        self.assertFalse(sidecar.is_file())

        build_pdf.build_pdf(pid, self.ctx)
        self.assertTrue(sidecar.is_file())
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        self.assertEqual(data["page_count"], 1)

    def test_sidecar_cache_refreshes_on_change(self):
        txt = self.root / "book.txt"
        txt.write_text("Page one\fPage two", encoding="utf-8")
        pages_route._cached_sidecar_pages.cache_clear()
        self.assertEqual(pages_route._read_sidecar_pages(txt), ("Page one", "Page two"))
        # Second read hits cache.
        self.assertEqual(pages_route._read_sidecar_pages(txt), ("Page one", "Page two"))
        self.assertGreaterEqual(pages_route._cached_sidecar_pages.cache_info().hits, 1)

        # Atomic replacement creates a new inode/size and refreshes cleanly.
        tmp_txt = self.root / "book.txt.new"
        tmp_txt.write_text("Updated 1\fUpdated 2\fPage 3", encoding="utf-8")
        tmp_txt.replace(txt)
        self.assertEqual(
            pages_route._read_sidecar_pages(txt), ("Updated 1", "Updated 2", "Page 3")
        )

    def test_qa_minus_and_pipe_contractions(self):
        # Math/unit minus signs are preserved, wrapped-word minus becomes hyphen & joins.
        self.assertEqual(dehyphenate_text("x \u2212 y = \u22125"), "x \u2212 y = \u22125")
        self.assertEqual(dehyphenate_text("sin\u2212 cos"), "sin\u2212 cos")
        self.assertEqual(dehyphenate_text("kg\u2212 m"), "kg\u2212 m")
        self.assertEqual(dehyphenate_text("x \u2212\ny"), "x \u2212\ny")
        self.assertEqual(dehyphenate_text("Verfas\u2212\nsungsrecht"), "Verfassungsrecht")
        self.assertEqual(dehyphenate_text("Staats\u2212\nund Bürger"), "Staats- und Bürger")

        # Pipe contractions (straight & curly apostrophes) repaired safely.
        self.assertEqual(fix_ocr_pipe_pronoun("|'m ready."), "I'm ready.")
        self.assertEqual(fix_ocr_pipe_pronoun("Now |'ve seen it."), "Now I've seen it.")
        self.assertEqual(fix_ocr_pipe_pronoun("Yes, |\u2019ll go."), "Yes, I\u2019ll go.")
        self.assertEqual(fix_ocr_pipe_pronoun("|'d prefer tea."), "I'd prefer tea.")
        # Existing safety guards remain intact.
        self.assertEqual(
            fix_ocr_pipe_pronoun("Frühstück ['fʁyːʃtʏk] | have breakfast"),
            "Frühstück ['fʁyːʃtʏk] | have breakfast",
        )
        self.assertEqual(fix_ocr_pipe_pronoun("| col 1 | col 2 |"), "| col 1 | col 2 |")
        self.assertEqual(fix_ocr_pipe_pronoun("Hund | dog"), "Hund | dog")

    def test_markdown_formula_escapes_literal_dollars(self):
        self.assertEqual(ocr._escape_md_math_dollars("cost $5 + $10"), r"cost \$5 + \$10")
        self.assertEqual(ocr._escape_md_math_dollars(r"already \$5"), r"already \$5")
        self.assertEqual(ocr._escape_md_math_dollars(r"esc \\$5"), r"esc \\\$5")
        md = ocr._build_structured_markdown(
            "Book",
            [
                [
                    {"label": "display_formula", "text": "x = $5 + $y"},
                    {"label": "inline_formula", "text": r"\$3 + $4"},
                ]
            ],
            [""],
            [{"page_no": 1}],
            None,
        )
        self.assertIn("$$\nx = \\$5 + \\$y\n$$", md)
        self.assertIn(r"$\$3 + \$4$", md)

    def test_deskew_recovers_large_angle_and_skips_level_page(self):
        img = np.full((1200, 900, 3), 248, np.uint8)
        for i in range(18):
            cv2.putText(
                img,
                f"{i + 1}. Aufgabe: berechne x und schreibe den Rechenweg",
                (50, 120 + i * 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (25, 25, 25),
                2,
            )
        _, zero_angle = preprocess.deskew(img)
        self.assertEqual(zero_angle, 0.0)

        for target in (2.5, 5.5, -5.0):
            with self.subTest(target=target):
                matrix = cv2.getRotationMatrix2D((450, 600), target, 1.0)
                rotated = cv2.warpAffine(
                    img,
                    matrix,
                    (900, 1200),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(248, 248, 248),
                )
                _, angle = preprocess.deskew(rotated)
                self.assertAlmostEqual(angle, -target, delta=0.4)

    def test_dewarp_checks_raw_grid_before_full_res_interpolation(self):
        image = np.full((600, 400, 3), 240, np.uint8)
        gx = np.linspace(-1.0, 1.0, 31, dtype=np.float32)
        gy = np.linspace(-1.0, 1.0, 45, dtype=np.float32)
        id_grid = np.stack(np.meshgrid(gx, gy), axis=-1)
        self.assertTrue(dewarp._grid_is_near_identity(id_grid, 400, 600))

        # 2px X displacement on 400px width is NOT near-identity.
        shifted_x = id_grid.copy()
        shifted_x[20, 15, 0] += 2.0 * 2.0 / 399.0
        self.assertFalse(dewarp._grid_is_near_identity(shifted_x, 400, 600))

        # Verify portrait X scaling does not use height (400 vs 600):
        # 0.8px X displacement should remain near-identity (< 1.0px).
        tiny_x = id_grid.copy()
        tiny_x[20, 15, 0] += 0.8 * 2.0 / 399.0
        self.assertTrue(dewarp._grid_is_near_identity(tiny_x, 400, 600))

        with (
            patch.object(dewarp, "model_grid", return_value=id_grid),
            patch.object(dewarp, "_coordinate_maps", side_effect=AssertionError("should skip")),
        ):
            out = dewarp.dewarp_page(image)
        self.assertIs(out, image)

    def test_syntheticdoc_model_grid_invokes_cancel_check_before_run(self):
        fake_session = MagicMock()
        dummy = np.zeros((100, 100, 3), np.uint8)

        def cancel():
            raise JobCancelled("cancelled")

        with patch.object(syntheticdoc, "_session", return_value=fake_session):
            with self.assertRaises(JobCancelled):
                syntheticdoc.model_grid(dummy, cancel_check=cancel)
        fake_session.run.assert_not_called()

    def test_deveil_linear_rgb_preview_padded_roi_preserves_outside_pixels(self):
        img = np.full((600, 450, 3), 210, np.uint8)
        ph, pw = 300, 225
        mask = np.zeros((ph, pw), np.float32)
        mask[80:140, 60:120] = 0.8
        v_map = mask * 0.45
        plan = {
            "mask": mask,
            "v_map": v_map,
            "v_bump_map": np.zeros_like(mask),
            "w_rgb_lin": np.full((ph, pw, 3), 0.75, np.float32),
            "mode": "localized",
        }
        out = glare.deveil_linear_rgb(img, plan)
        # Pixels far outside the glare ROI must be byte-identical.
        np.testing.assert_array_equal(out[:100, :], img[:100, :])
        np.testing.assert_array_equal(out[400:, :], img[400:, :])


if __name__ == "__main__":
    unittest.main()
