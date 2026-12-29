"""Regression/verification tests for the 2026-12-27 deep audit fixes."""

from __future__ import annotations

import io
import tempfile
import threading
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from textbook_scanner import db, gpu, provenance, settings
from textbook_scanner.jobs import JobContext, JobCancelled, StageContext
from textbook_scanner.pipeline import calibration, dewarp, layout_guard, orientation
from textbook_scanner.pipeline import page_boundary as pb
from textbook_scanner.pipeline import page_geometry
from textbook_scanner.pipeline import preprocess, smart_dewarp
from textbook_scanner.pipeline.build_pdf import build_pdf
from textbook_scanner.pipeline.import_images import (
    _estimated_import_bytes,
    import_images,
)
from textbook_scanner.pipeline.preprocess import preprocess_project
from textbook_scanner.pipeline.ocr import (
    _build_structured_markdown,
    _clean_heading_text,
    _extract_pdf_bookmarks,
)
from textbook_scanner.pipeline.prepare import ensure_import
from textbook_scanner import ocr_layout
from textbook_scanner.ocr_layout import (
    _structure_items_from_tree,
)
from textbook_scanner.pipeline import doclayout
from ocrmypdf.hocrtransform import BoundingBox, OcrClass, OcrElement


class QuietCtx:
    cache = True

    def __init__(self) -> None:
        self.logs: list[str] = []
        self.job_id = "test-job"
        self.log_path = Path("test-job.log")
        self.project = None
        self.metrics = {"cache_hits": 0, "timings": {}}

    def log(self, message):
        self.logs.append(str(message))

    def progress(self, percent, message=None):
        pass


def _isolate(root: Path):
    return patch.multiple(
        settings,
        APP_ROOT=root,
        DATA_DIR=root / "data",
        PROJECTS_DIR=root / "projects",
        DB_PATH=root / "data/app.db",
        LOG_DIR=root / "data/logs",
        TESSDATA_DIR=root / "data/tessdata",
        RAPIDOCR_DIR=root / "data/rapidocr",
        UVDOC_DIR=root / "data/uvdoc",
        LAYOUT_DIR=root / "data/layout",
    )


def _identity_grid() -> np.ndarray:
    xs = np.linspace(-1.0, 1.0, 31, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, 45, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx, gy], axis=-1)


class PrepareAndImportAuditTests(unittest.TestCase):
    def test_empty_catalog_and_config_change_trigger_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with _isolate(root):
                settings.ensure_dirs()
                db.init_db()
                camera = root / "camera"
                camera.mkdir()
                Image.new("RGB", (300, 400), "white").save(camera / "1.jpg")
                pid = db.create_project("Legacy", "", str(camera))
                db.update_project(pid, auto_rotate=0, smart_crop=0, smart_dewarp=0)
                ctx = QuietCtx()
                import_images(pid, ctx)
                # Emulate a migrated/legacy project with empty catalog + config.
                db.update_project(pid, original_catalog="", import_config="")
                with patch(
                    "textbook_scanner.pipeline.prepare.import_images"
                ) as mocked_import:
                    ensure_import(pid, ctx)
                self.assertTrue(mocked_import.called)

                # Malformed non-empty catalog still fails loudly.
                db.update_project(pid, original_catalog="{not json")
                with self.assertRaises(RuntimeError):
                    ensure_import(pid, ctx)

    def test_disk_estimate_handles_raw_and_reencoded_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "photo.jpg"
            Image.new("RGB", (1000, 1500), "white").save(img, "JPEG", quality=70)
            raw = root / "photo.raf"
            raw.write_bytes(b"0" * (2 * 1024 * 1024))
            image_est = _estimated_import_bytes([img])
            raw_est = _estimated_import_bytes([raw])
            # RAW is archived untouched: no 3x re-encoding tax.
            self.assertLess(raw_est, 2 * 1024 * 1024 * 3 + 128 * 1024**2)
            self.assertGreaterEqual(
                image_est,
                img.stat().st_size + int(1000 * 1500 * 0.60) + 96 * 1024**2 - 1,
            )

    def test_single_page_jpeg_dpi_metadata_uses_effective_dpi(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with _isolate(root):
                settings.ensure_dirs()
                db.init_db()
                camera = root / "camera"
                camera.mkdir()
                Image.new("RGB", (600, 800), "white").save(camera / "1.png")
                pid = db.create_project("DPI", "", str(camera))
                db.update_project(
                    pid, auto_rotate=0, smart_crop=0, smart_dewarp=0, page_size="a4"
                )
                import_images(pid, QuietCtx())
                page = db.list_pages(pid)[0]
                with Image.open(page["source_path"]) as stored:
                    dpi = stored.info.get("dpi")
                self.assertIsNotNone(dpi)
                self.assertLess(float(dpi[0]), 150.0)


class CalibrationAuditTests(unittest.TestCase):
    def test_shadowed_corners_are_kept_for_spatial_coverage(self):
        reference = np.full((400, 600, 3), 230, np.uint8)
        # Heavy vignetting/shadow darkens all four corners to ~105 (46% of p95).
        yy, xx = np.mgrid[0:400, 0:600]
        radius = np.sqrt(((xx - 300) / 300.0) ** 2 + ((yy - 200) / 200.0) ** 2)
        shade = np.clip(1.0 - 0.55 * np.clip((radius - 0.35) / 0.75, 0, 1), 0.42, 1.0)
        reference = np.clip(
            reference.astype(np.float32) * shade[..., None], 0, 255
        ).astype(np.uint8)
        self.assertTrue(calibration.reference_covers_page(reference))

    def test_page_reference_upscale_uses_linear_not_area(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "page.jpg"
            reference = np.tile(
                np.arange(150, dtype=np.uint8)[None, :, None], (100, 1, 3)
            )
            calibration.save_geometry(
                source,
                {"frame_size": [300, 200], "rotation": 0, "crop": [0, 0, 300, 200]},
            )
            mapped = calibration.page_reference(reference, source, False)
            expected = cv2.resize(reference, (300, 200), interpolation=cv2.INTER_LINEAR)
            interpolated = cv2.resize(
                reference, (300, 200), interpolation=cv2.INTER_LINEAR
            )
            np.testing.assert_array_equal(mapped, interpolated)
            area = cv2.resize(reference, (300, 200), interpolation=cv2.INTER_AREA)
            if not np.array_equal(expected, area):
                self.assertFalse(np.array_equal(mapped, area))

    def test_store_reference_prunes_replaced_originals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = (
                Image.new("RGB", (120, 140), "white"),
                Image.new("RGB", (120, 140), (244, 244, 244)),
            )
            buf1, buf2 = io.BytesIO(), io.BytesIO()
            first.save(buf1, "PNG")
            second.save(buf2, "PNG")
            calibration.store_reference(root, buf1.getvalue())
            calibration.store_reference(root, buf2.getvalue())
            originals = list((root / "calibration").glob("*.original"))
            self.assertEqual(len(originals), 1)


class PreprocessAuditTests(unittest.TestCase):
    def test_auto_white_balance_preserves_coloured_page(self):
        page = np.full((400, 300, 3), (200, 235, 245), np.uint8)  # pale yellow BGR
        cv2.rectangle(page, (60, 80), (240, 300), (245, 230, 200), -1)
        out = preprocess.auto_white_balance(page)
        np.testing.assert_array_equal(out, page)

    def test_auto_white_balance_corrects_mild_cast_with_bounded_gains(self):
        page = np.full((400, 300, 3), 230, np.uint8)
        page = np.clip(
            page.astype(np.float32) * np.array([0.90, 0.95, 1.0]), 0, 255
        ).astype(np.uint8)
        out = preprocess.auto_white_balance(page)
        src_sat = cv2.cvtColor(page, cv2.COLOR_BGR2HSV)[..., 1].mean()
        out_sat = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)[..., 1].mean()
        self.assertLess(out_sat, src_sat * 0.35)

    def test_deskew_recovers_skewed_text_page(self):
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
        matrix = cv2.getRotationMatrix2D((450, 600), 2.5, 1.0)
        rotated = cv2.warpAffine(
            img,
            matrix,
            (900, 1200),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(248, 248, 248),
        )
        _, angle = preprocess.deskew(rotated)
        self.assertAlmostEqual(angle, -2.5, delta=0.4)

    def test_level_lighting_preserves_pastel_box_shading(self):
        page = np.full((600, 450, 3), 238, np.uint8)
        # Pale blue callout box with text
        page[120:300, 70:380] = (238, 226, 208)
        cv2.putText(
            page,
            "Infobox",
            (110, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (40, 40, 40),
            2,
        )
        # Mild lamp gradient
        x = np.linspace(0.80, 1.0, 450, dtype=np.float32)[None, :, None]
        shaded = np.clip(page.astype(np.float32) * x, 0, 255).astype(np.uint8)
        out = preprocess.level_page_lighting(shaded)
        paper_in = shaded[40:100, 200:300].mean(axis=(0, 1))
        paper_out = out[40:100, 200:300].mean(axis=(0, 1))
        box_in = shaded[130:200, 90:350].mean(axis=(0, 1))
        box_out = out[130:200, 90:350].mean(axis=(0, 1))
        self.assertGreater(paper_out.mean(), paper_in.mean() + 8)
        # Blue-minus-red relation inside the box remains clearly tinted.
        self.assertGreater(box_in[0] - box_in[2], 15)
        self.assertGreater(box_out[0] - box_out[2], 10)


class GeometryAndDewarpAuditTests(unittest.TestCase):
    def test_blur_metric_handles_sparse_and_noisy_pages(self):
        sparse = np.full((1600, 1200, 3), 245, np.uint8)
        for i in range(4):
            cv2.putText(
                sparse,
                f"{i + 1}. Berechne die Aufgabe und schreibe den Loesungsweg auf.",
                (100, 350 + i * 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (20, 20, 20),
                2,
            )
        self.assertFalse(page_geometry.measure_page_quality(sparse, "a4")["blurry"])
        blurred = cv2.GaussianBlur(sparse, (0, 0), 4.0)
        self.assertTrue(page_geometry.measure_page_quality(blurred, "a4")["blurry"])
        noisy_blank = np.clip(
            np.full((1600, 1200, 3), 245, np.float32)
            + np.random.default_rng(0).normal(0, 15, (1600, 1200, 3)),
            0,
            255,
        ).astype(np.uint8)
        self.assertFalse(
            page_geometry.measure_page_quality(noisy_blank, "a4")["blurry"]
        )

    def test_find_page_quad_on_scaled_view_matches_large_page(self):
        image = np.full((3000, 4000, 3), (70, 90, 120), np.uint8)
        quad = np.array([[900, 300], [3150, 380], [3220, 2700], [820, 2620]], np.int32)
        cv2.fillConvexPoly(image, quad, (240, 238, 232))
        found = page_geometry.find_page_quad(image)
        self.assertIsNotNone(found)
        expected = page_geometry.order_points(quad.astype("float32"))
        got = page_geometry.order_points(found)
        self.assertLess(float(np.abs(got - expected).max()), 80.0)

    def test_dewarp_landscape_runs_model_on_rotated_portrait_and_skips_identity(self):
        image = np.zeros((80, 120, 3), np.uint8)
        seen: list[tuple[int, ...]] = []

        def fake_model_grid(frame, cancel_check=None):
            seen.append(frame.shape)
            return _identity_grid()

        with patch.object(dewarp, "model_grid", side_effect=fake_model_grid):
            result = dewarp.dewarp_page(image)
        self.assertIs(result, image)
        self.assertEqual(seen, [(120, 80, 3)])

    def test_outward_refinement_chroma_gate_blocks_warm_desk(self):
        h, w = 300, 600
        image = np.zeros((h, w, 3), np.uint8)
        image[:, :70] = (50, 50, 50)  # dark edge further out on the desk
        image[:, 70:100] = (170, 205, 225)  # bright warm wood desk, BGR
        image[:, 100:] = (232, 236, 238)  # neutral bright paper
        ex, ey = pb._edge_maps(image)
        profiles = {
            "x": 0,
            "y": 0,
            "w": w,
            "h": h,
            "rows": np.arange(30, h - 30),
            "cols": np.arange(30, w - 30),
            "left": np.full(h, 100.0, np.float32),
            "right": np.full(h, float(w - 1), np.float32),
            "top": np.zeros(w, np.float32),
            "bottom": np.full(w, float(h - 1), np.float32),
        }
        refined = pb._refine_profiles_outward(image, profiles, ex, ey)
        self.assertAlmostEqual(
            float(np.median(refined["left"][30 : h - 30])), 100.0, delta=1.0
        )


class OrientationJobsAndOcrAuditTests(unittest.TestCase):
    def test_tesseract_verifies_90_and_270_against_upright(self):
        page = np.full((600, 800, 3), 240, np.uint8)
        for deg, fake_rotate in ((90, 90), (270, 270)):
            scores = {}

            def score(_img, angle, _td, _lang, fake_rotate=fake_rotate, scores=scores):
                return scores.get(angle, 200.0)

            scores.update({0: 200.0, fake_rotate: 2000.0})
            fake_osd = SimpleNamespace(
                stdout=f"Rotate: {fake_rotate}\nOrientation confidence: 8.0\n",
                stderr="",
            )
            with (
                patch.object(orientation, "_rapid_detect_rotation", return_value=None),
                patch.object(
                    settings, "find_tesseract", return_value=Path("tesseract.exe")
                ),
                patch.object(
                    settings, "tesseract_languages", return_value={"deu", "eng"}
                ),
                patch("subprocess.run", return_value=fake_osd),
                patch.object(orientation, "_score_rotation", side_effect=score),
            ):
                self.assertEqual(
                    orientation.detect_rotation(page, detailed=True, language="deu")[
                        "angle"
                    ],
                    fake_rotate,
                )
            # Reverse: upright reads better -> reject false 90/270.
            scores.update({0: 2000.0, fake_rotate: 200.0})
            with (
                patch.object(orientation, "_rapid_detect_rotation", return_value=None),
                patch.object(
                    settings, "find_tesseract", return_value=Path("tesseract.exe")
                ),
                patch.object(
                    settings, "tesseract_languages", return_value={"deu", "eng"}
                ),
                patch("subprocess.run", return_value=fake_osd),
                patch.object(orientation, "_score_rotation", side_effect=score),
            ):
                self.assertEqual(
                    orientation.detect_rotation(page, detailed=True, language="deu")[
                        "angle"
                    ],
                    0,
                )

    def test_orientation_engine_release_clears_cache(self):
        orientation._RAPID_ORIENT_ENGINE = object()
        orientation._RAPID_ORIENT_KEY = ("x",)
        orientation.release_orientation_engine()
        self.assertIsNone(orientation._RAPID_ORIENT_ENGINE)
        self.assertIsNone(orientation._RAPID_ORIENT_KEY)

    def test_cancel_event_avoids_db_poll_and_log_writes_are_serialized(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "job.log"
            event = threading.Event()
            ctx = JobContext("job-1", log_path, cancel_event=event)
            with patch.object(db, "get_job", side_effect=AssertionError("db hit")):
                ctx.check_cancelled()
                event.set()
                with self.assertRaises(JobCancelled):
                    ctx.check_cancelled()

            with patch.object(db, "update_job"):

                def writer(index):
                    for line_no in range(20):
                        ctx.log(f"thread-{index}-line-{line_no:02d}-" + "x" * 40)

                threads = [threading.Thread(target=writer, args=(i,)) for i in range(6)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
            lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 120)
            self.assertTrue(all(line.count("thread-") == 1 for line in lines))
            self.assertTrue(all(line.endswith("x" * 40) for line in lines))

            # StageContext also works with minimal fake contexts.
            base = SimpleNamespace(
                job_id="job-2",
                log_path=log_path,
                project=None,
                cache=True,
                metrics={"cache_hits": 0, "timings": {}},
                log=lambda *_: None,
                progress=lambda *_: None,
                check_cancelled=lambda: None,
            )
            StageContext(base, 0, 10).check_cancelled()

    def test_layout_guard_detects_thin_dark_rule_contrast(self):
        image = np.full((700, 1000, 3), 245, np.uint8)
        cv2.line(image, (120, 260), (880, 260), (60, 60, 60), 1)
        chains = layout_guard.detect_straight_chains(image)
        self.assertTrue(chains)
        rule = max(chains, key=lambda c: c["length"])
        self.assertGreater(rule["contrast"], 40.0)

    def test_skip_posting_header_bookmarks_but_keep_recurring_body_headings(self):
        structured = [
            [
                {
                    "label": "doc_title",
                    "text": "Kapitel 3",
                    "bbox": [100, 20, 800, 60],
                    "page_size": [1000, 2000],
                },
                {
                    "label": "paragraph_title",
                    "text": "Übungen",
                    "bbox": [100, 800, 500, 850],
                    "page_size": [1000, 2000],
                },
            ],
            [
                {
                    "label": "doc_title",
                    "text": "Kapitel 3",
                    "bbox": [100, 20, 800, 60],
                    "page_size": [1000, 2000],
                },
                {
                    "label": "paragraph_title",
                    "text": "Übungen",
                    "bbox": [100, 700, 500, 750],
                    "page_size": [1000, 2000],
                },
            ],
            [
                {
                    "label": "doc_title",
                    "text": "Kapitel 3",
                    "bbox": [100, 20, 800, 60],
                    "page_size": [1000, 2000],
                },
                {
                    "label": "paragraph_title",
                    "text": "Übungen",
                    "bbox": [100, 900, 500, 950],
                    "page_size": [1000, 2000],
                },
            ],
        ]
        titles = [title for _, _, title in _extract_pdf_bookmarks(structured)]
        self.assertEqual(titles.count("Übungen"), 3)
        self.assertNotIn("Kapitel 3", titles)
        self.assertTrue(_clean_heading_text("Δημοκρατία"))

    def test_structured_markdown_formula_footnote_and_figures(self):
        markdown = _build_structured_markdown(
            "Book",
            [
                [
                    {"label": "doc_title", "text": "Titel"},
                    {"label": "display_formula", "text": "E = mc^2"},
                    {"label": "footnote", "text": "Siehe Anhang."},
                    {"label": "image", "text": ""},
                    {"label": "chart", "text": "Balkendiagramm"},
                ]
            ],
            [""],
            [{"page_no": 1}],
            None,
        )
        self.assertIn("$$\nE = mc^2\n$$", markdown)
        self.assertIn("**Footnote:** Siehe Anhang.", markdown)
        self.assertIn("*[Figure]*", markdown)
        self.assertIn("*[Figure: Balkendiagramm]*", markdown)

    def test_single_column_semantic_labels_preserved_in_structure(self):
        tree = OcrElement(
            ocr_class=OcrClass.PAGE,
            bbox=BoundingBox(left=0, top=0, right=1000, bottom=2000),
            children=[
                OcrElement(
                    ocr_class=OcrClass.LINE,
                    bbox=BoundingBox(left=100, top=100, right=800, bottom=150),
                    text="Die Verfassung",
                ),
                OcrElement(
                    ocr_class=OcrClass.LINE,
                    bbox=BoundingBox(left=100, top=400, right=900, bottom=450),
                    text="Der erste Absatz.",
                ),
            ],
        )
        blocks = [
            doclayout.LayoutBlock("doc_title", 0.99, (80, 80, 900, 180), 0),
            doclayout.LayoutBlock("text", 0.95, (80, 350, 920, 900), 1),
        ]
        items = _structure_items_from_tree(
            tree, blocks, "Die Verfassung\nDer erste Absatz.", 1000, 2000
        )
        self.assertEqual([item["label"] for item in items], ["doc_title", "text"])
        self.assertIn("Die Verfassung", items[0]["text"])
        self.assertIn("Der erste Absatz", items[1]["text"])
        self.assertEqual(items[0]["page_size"], [1000, 2000])
        self.assertEqual(items[0]["bbox"], [80, 80, 900, 180])

    def test_structured_items_record_block_ocr_confidence(self):
        tree = OcrElement(
            ocr_class=OcrClass.PAGE,
            bbox=BoundingBox(left=0, top=0, right=1000, bottom=2000),
            children=[
                OcrElement(
                    ocr_class=OcrClass.LINE,
                    bbox=BoundingBox(left=100, top=100, right=800, bottom=150),
                    text="Die Verfassung",
                    confidence=0.96,
                ),
                OcrElement(
                    ocr_class=OcrClass.LINE,
                    bbox=BoundingBox(left=100, top=400, right=900, bottom=450),
                    text="Der erste Absatz.",
                    confidence=82.0,
                ),
            ],
        )
        blocks = [
            doclayout.LayoutBlock("doc_title", 0.99, (80, 80, 900, 180), 0),
            doclayout.LayoutBlock("text", 0.95, (80, 350, 920, 900), 1),
        ]
        items = _structure_items_from_tree(
            tree, blocks, "Die Verfassung\nDer erste Absatz.", 1000, 2000
        )
        self.assertEqual(items[0]["confidence"], 0.96)
        self.assertEqual(items[1]["confidence"], 0.82)

    def test_is_ocr_garbage_block_filters_noise_and_preserves_content(self):
        from textbook_scanner.ocr_layout import is_ocr_garbage_block

        # Noise that must be dropped
        self.assertTrue(is_ocr_garbage_block({"label": "text", "text": "| > > |"}))
        self.assertTrue(is_ocr_garbage_block({"label": "text", "text": "x", "confidence": 0.45}))
        self.assertTrue(is_ocr_garbage_block({"label": "text", "text": "D > > > D P > F > D >"}))
        self.assertTrue(is_ocr_garbage_block({"label": "text", "text": "N An An A A A rt A a A nn"}))
        self.assertTrue(is_ocr_garbage_block({"label": "text", "text": "OOOOOOODC O05 pe", "confidence": 0.50}))
        self.assertTrue(is_ocr_garbage_block({"label": "text", "text": "glitched frag", "confidence": 0.22}))

        # Real content that must be kept
        self.assertFalse(is_ocr_garbage_block({"label": "doc_title", "text": "X", "confidence": 0.20}))
        self.assertFalse(is_ocr_garbage_block({"label": "table", "text": "| a | b |"}))
        self.assertFalse(is_ocr_garbage_block({"label": "text", "text": "dolphin ['dɔlfɪn] Delfin", "confidence": 0.25}))
        self.assertFalse(is_ocr_garbage_block({"label": "text", "text": "7", "confidence": 0.40}))
        self.assertFalse(is_ocr_garbage_block({"label": "text", "text": "x + y = z - 2 ( a + b )", "confidence": 0.80}))
        self.assertFalse(is_ocr_garbage_block({"label": "text", "text": "Complete: ____ + ____ = ____", "confidence": 0.85}))
        self.assertFalse(is_ocr_garbage_block({"label": "text", "text": "Der Bundestag beschließt Gesetze.", "confidence": 0.94}))

        # _structure_items_from_tree drops pure-noise text block while keeping heading
        tree = OcrElement(
            ocr_class=OcrClass.PAGE,
            bbox=BoundingBox(left=0, top=0, right=1000, bottom=2000),
            children=[
                OcrElement(
                    ocr_class=OcrClass.LINE,
                    bbox=BoundingBox(left=100, top=100, right=800, bottom=150),
                    text="Einheit 3",
                    confidence=95.0,
                ),
                OcrElement(
                    ocr_class=OcrClass.LINE,
                    bbox=BoundingBox(left=100, top=500, right=600, bottom=550),
                    text="D > > > D P > F > D >",
                    confidence=35.0,
                ),
            ],
        )
        blocks = [
            doclayout.LayoutBlock("doc_title", 0.98, (80, 80, 900, 180), 0),
            doclayout.LayoutBlock("text", 0.60, (80, 480, 700, 580), 1),
        ]
        items = _structure_items_from_tree(tree, blocks, "Einheit 3", 1000, 2000)
        self.assertEqual([item["text"] for item in items], ["Einheit 3"])

    def test_write_lore_sidecar_exports_flags_and_review_markers(self):
        import json
        from textbook_scanner.pipeline.build_pdf import write_lore_sidecar

        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "book_raw.pdf"
            pdf_path.write_bytes(b"%PDF-1.4")
            project = {"title": "Geschichte 9", "author": "Cornelsen"}
            pages = [
                {"page_no": 1, "flags": "single_page,glare_clipped,glare_reduced", "ocr_confidence": 0.91234},
                {"page_no": 2, "flags": "single_page,leveled_lighting"},
            ]
            sidecar = write_lore_sidecar(pdf_path, project, pages)
            self.assertEqual(sidecar.name, "book_raw.lore-sidecar.json")
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(data["schema_version"], 1)
            self.assertEqual(data["page_count"], 2)
            self.assertTrue(data["pages"][0]["needs_review"])
            self.assertEqual(data["pages"][0]["ocr_confidence"], 0.9123)
            self.assertFalse(data["pages"][1]["needs_review"])

            # Richer OCR sidecar flags low-confidence pages for Lore rescue.
            ocr_pdf = Path(tmp) / "book.pdf"
            ocr_pdf.write_bytes(b"%PDF-1.4")
            ocr_sidecar = write_lore_sidecar(
                ocr_pdf,
                project,
                [
                    {"page_no": 1, "flags": "single_page", "ocr_confidence": 0.48},
                    {"page_no": 2, "flags": "single_page", "ocr_confidence": 0.68},
                    {"page_no": 3, "flags": "single_page", "ocr_confidence": 0.95},
                ],
                stage="ocr",
                engine="rapidocr",
                languages=["deu"],
                ocr_revision="rev123",
                bookmark_count=4,
                table_count=2,
                used_before_curl_pages={2},
            )
            ocr_data = json.loads(ocr_sidecar.read_text(encoding="utf-8"))
            self.assertEqual(ocr_data["stage"], "ocr")
            self.assertEqual(ocr_data["engine"], "rapidocr")
            self.assertEqual(ocr_data["languages"], ["deu"])
            self.assertEqual(ocr_data["ocr_revision"], "rev123")
            self.assertEqual(ocr_data["bookmark_count"], 4)
            self.assertEqual(ocr_data["table_count"], 2)
            self.assertIn("ocr_low_confidence", ocr_data["pages"][0]["flags"])
            self.assertTrue(ocr_data["pages"][0]["needs_review"])
            self.assertEqual(ocr_data["pages"][0]["rescue_priority"], "high")
            self.assertIn("ocr_low_confidence", ocr_data["pages"][1]["flags"])
            self.assertEqual(ocr_data["pages"][1]["rescue_priority"], "normal")
            self.assertTrue(ocr_data["pages"][1]["used_before_curl"])
            self.assertFalse(ocr_data["pages"][2]["needs_review"])

    def test_macos_rapidocr_uses_threads_on_cpu_fallback(self):
        from unittest.mock import patch

        from textbook_scanner.pipeline import ocr

        cpu_opts = ocr.ocr_options(
            "rapidocr",
            ["deu"],
            Path("/tmp/sidecar.txt"),
            cpu_count=8,
            platform="darwin",
            gpu_active=False,
        )
        gpu_opts = ocr.ocr_options(
            "rapidocr",
            ["deu"],
            Path("/tmp/sidecar.txt"),
            cpu_count=8,
            platform="darwin",
            gpu_active=True,
        )
        with patch.object(ocr.gpu, "is_gpu_onnx_active", return_value=True):
            auto_gpu_opts = ocr.ocr_options(
                "rapidocr",
                ["deu"],
                Path("/tmp/sidecar.txt"),
                cpu_count=8,
                platform="darwin",
            )
        with patch.object(ocr.gpu, "is_gpu_onnx_active", return_value=False):
            auto_cpu_opts = ocr.ocr_options(
                "rapidocr",
                ["deu"],
                Path("/tmp/sidecar.txt"),
                cpu_count=8,
                platform="darwin",
            )
        self.assertTrue(cpu_opts["use_threads"])
        self.assertFalse(gpu_opts["use_threads"])
        self.assertFalse(auto_gpu_opts["use_threads"])
        self.assertTrue(auto_cpu_opts["use_threads"])


class SmartDewarpAndGpuAuditTests(unittest.TestCase):
    def test_horizontal_rules_and_large_print_are_detected(self):
        profile = smart_dewarp.Readability(
            95, 1500, frozenset(f"word{i}" for i in range(100)), "test"
        )
        h, w = 1400, 1000
        worksheet = np.full((h, w, 3), 245, np.uint8)
        for i in range(2):
            cv2.putText(
                worksheet,
                f"{i + 1}. Schreibe die Loesung in die Tabelle.",
                (80, 150 + i * 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (25, 25, 25),
                2,
                cv2.LINE_AA,
            )
        for y in range(320, 1200, 110):
            cv2.line(worksheet, (70, y), (930, y), (35, 35, 35), 2)
        for j, y in enumerate(range(320, 1200, 110)):
            cv2.putText(
                worksheet,
                f"Zelle {j}",
                (110, y + 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (30, 30, 30),
                2,
                cv2.LINE_AA,
            )
        self.assertGreaterEqual(len(smart_dewarp.horizontal_rule_lines(worksheet)), 5)
        x = np.linspace(-1, 1, w)
        yy = np.linspace(-1, 1, h)
        xx, yy = np.meshgrid(x, yy)
        field = np.zeros((h, w, 2), np.float32)
        field[..., 1] = 16.0 * (xx**2 - 1.0) * (1.0 + 0.2 * yy)
        edge = np.clip(np.minimum(np.arange(h), np.arange(h)[::-1]) / 100, 0, 1)
        field[..., 1] *= edge[:, None]
        curved = smart_dewarp.warp_with_mesh(worksheet, field)
        lines = smart_dewarp.inclusive_text_lines(curved)
        self.assertGreaterEqual(len(lines), 6)
        result = smart_dewarp.smart_dewarp_page(curved, scorer=lambda *_: profile)
        self.assertEqual(result.status, "accepted", result.metrics)
        self.assertLess(
            result.metrics["dev_after_mean"],
            result.metrics["dev_before_mean"] * 0.5,
        )

        big = np.full((h, w, 3), 245, np.uint8)
        for i in range(9):
            cv2.putText(
                big,
                f"Grosse Schrift Zeile {i}",
                (60, 180 + i * 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.35,
                (25, 25, 25),
                3,
                cv2.LINE_AA,
            )
        self.assertGreaterEqual(len(smart_dewarp.inclusive_text_lines(big)), 6)

    def test_cpu_thread_count_scales_and_respects_one_core(self):
        with (
            patch.object(gpu, "_windows_physical_cores", return_value=None),
            patch.object(gpu, "_macos_performance_cores", return_value=None),
        ):
            with patch.object(gpu.os, "cpu_count", return_value=16):
                self.assertEqual(gpu.cpu_thread_count(), 8)
            with patch.object(gpu.os, "cpu_count", return_value=1):
                self.assertEqual(gpu.cpu_thread_count(), 1)
        with (
            patch.object(gpu.sys, "platform", "win32"),
            patch.object(gpu, "_windows_physical_cores", return_value=6),
            patch.object(gpu.os, "cpu_count", return_value=12),
        ):
            self.assertEqual(gpu.cpu_thread_count(), 6)
        with (
            patch.object(gpu.sys, "platform", "win32"),
            patch.object(gpu, "_windows_physical_cores", return_value=6),
            patch.object(gpu.os, "cpu_count", return_value=1),
        ):
            self.assertEqual(gpu.cpu_thread_count(), 1)
        with patch.object(gpu, "onnx_providers", return_value=["CPUExecutionProvider"]):
            params = gpu.rapidocr_provider_params()
        self.assertEqual(
            params["EngineConfig.onnxruntime.intra_op_num_threads"],
            gpu.cpu_thread_count(),
        )


class SecondRoundAuditTests(unittest.TestCase):
    def test_glare_chroma_restored_inside_recovered_ink(self):
        base = np.full((300, 400, 3), 245, np.uint8)
        cv2.putText(
            base, "TEXT", (40, 140), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (180, 80, 40), 6
        )
        cv2.circle(base, (320, 230), 30, (40, 140, 220), -1)
        glare = np.clip(base.astype(np.float32) * 0.55 + 255 * 0.45, 0, 255).astype(
            np.uint8
        )
        out = preprocess.reduce_glare(glare)
        hsv_in = cv2.cvtColor(glare, cv2.COLOR_BGR2HSV)
        hsv_out = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
        ink_in = hsv_in[..., 2] < 230
        ink_out = hsv_out[..., 2] < 230
        sat_in = float(hsv_in[..., 1][ink_in].mean())
        sat_out = float(hsv_out[..., 1][ink_out].mean())
        self.assertGreater(sat_out, sat_in * 1.10)

    @staticmethod
    def _clean_grey_textbook_page() -> np.ndarray:
        img = np.full((1200, 900, 3), 246, dtype=np.uint8)
        cv2.rectangle(img, (40, 20), (860, 70), (40, 110, 230), -1)
        for i in range(24):
            y = 110 + i * 42
            cv2.putText(
                img,
                f"Line {i + 1}: The quick brown fox jumps over the lazy dog 0123456789",
                (60, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (25, 25, 25),
                1,
                cv2.LINE_AA,
            )
        cv2.rectangle(img, (80, 1040), (820, 1160), (235, 235, 235), -1)
        cv2.circle(img, (760, 1100), 40, (30, 140, 220), -1)
        return img

    def test_glare_is_noop_on_clean_textbook_pages(self):
        clean = self._clean_grey_textbook_page()
        out = preprocess.reduce_glare(clean)
        self.assertTrue(np.array_equal(out, clean))

        # Intentional grey shaded text boxes and table borders are design, not glare.
        boxed = np.full((1200, 900, 3), 246, dtype=np.uint8)
        for row in range(5):
            y0 = 120 + row * 190
            cv2.rectangle(boxed, (70, y0), (830, y0 + 150), (226, 226, 226), -1)
            cv2.rectangle(boxed, (70, y0), (830, y0 + 150), (140, 140, 140), 2)
            for line in range(3):
                cv2.putText(
                    boxed,
                    "Shaded exercise box with dark printed instructions",
                    (95, y0 + 45 + line * 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (30, 30, 30),
                    2,
                    cv2.LINE_AA,
                )
        out_boxed = preprocess.reduce_glare(boxed)
        self.assertTrue(np.array_equal(out_boxed, boxed))

    def test_glare_recovers_local_patch_without_altering_clean_text(self):
        img = np.full((1300, 1000, 3), 246, dtype=np.uint8)
        for i in range(30):
            y = 60 + i * 38
            cv2.putText(
                img,
                f"Line {i + 1}: The quick brown fox jumps over the lazy dog 0123456789",
                (40, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (25, 25, 25),
                2,
                cv2.LINE_AA,
            )
        yy, xx = np.mgrid[0:1300, 0:1000]
        patch = (((xx - 500) / 380.0) ** 2 + ((yy - 600) / 380.0) ** 2) <= 1.0
        glare = img.astype(np.float32)
        glare[patch] = glare[patch] * 0.28 + 255.0 * 0.72
        glare = np.clip(glare, 0, 255).astype(np.uint8)
        out = preprocess.reduce_glare(glare)
        self.assertFalse(np.array_equal(out, glare))
        inside_in = cv2.cvtColor(glare[420:780, 200:800], cv2.COLOR_BGR2GRAY)
        inside_out = cv2.cvtColor(out[420:780, 200:800], cv2.COLOR_BGR2GRAY)
        self.assertLess(
            float(np.percentile(inside_out, 2)),
            float(np.percentile(inside_in, 2)) - 12.0,
        )
        self.assertTrue(np.array_equal(out[20:100, :], glare[20:100, :]))

    def test_glare_detection_marks_flagged_page_but_not_glare_reduced(self):
        from textbook_scanner.routes import shared

        attention = shared.templates.env.tests["attention"]
        self.assertTrue(
            attention("single_page,leveled_lighting,glare_detected,glare_reduced")
        )
        self.assertTrue(attention("glare_detected"))
        self.assertTrue(attention("glare_clipped"))
        self.assertTrue(attention("single_page,glare_clipped,glare_reduced"))
        self.assertFalse(attention("glare_reduced"))
        self.assertFalse(attention("single_page,leveled_lighting"))

        pages_tpl = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "textbook_scanner"
            / "templates"
            / "partials"
            / "pages.html"
        ).read_text(encoding="utf-8")
        self.assertIn("'glare_clipped': 'Retake glare'", pages_tpl)
        self.assertIn("'glare_detected': 'Check glare'", pages_tpl)

    def test_books_overview_shows_review_count_until_approved(self):
        from fastapi.testclient import TestClient
        from textbook_scanner.main import app

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with _isolate(root):
                settings.ensure_dirs()
                db.init_db()
                camera = root / "camera"
                camera.mkdir()
                pid = db.create_project("Glare Book", "", str(camera))
                page_id = db.add_page(
                    pid,
                    1,
                    "p1.jpg",
                    str(camera / "p1.jpg"),
                    100,
                    140,
                    "",
                    status="preprocessed",
                    flags="single_page,glare_clipped,glare_reduced",
                )
                with (
                    patch("textbook_scanner.routes.projects.doctor_status", return_value=[]),
                    TestClient(app) as client,
                ):
                    html = client.get("/").text
                    self.assertIn("1 to review", html)
                    db.update_page(page_id, approved=1)
                    html_after = client.get("/").text
                    self.assertNotIn("1 to review", html_after)

    def test_glare_detection_keeps_clean_faint_line_numbers_exact(self):
        page = np.full((900, 700, 3), 246, dtype=np.uint8)
        for i in range(18):
            y = 70 + i * 42
            cv2.putText(
                page,
                "Body line with intentionally faint gutter number",
                (70, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (30, 30, 30),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                page,
                str((i + 1) * 5),
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (185, 185, 185),
                1,
                cv2.LINE_AA,
            )
        out = preprocess.reduce_glare(page)
        self.assertTrue(np.array_equal(out, page))

    def test_localized_donut_hole_detects_core_and_flags_clipped(self):
        from textbook_scanner.pipeline import glare as glare_mod

        h, w = 800, 1000
        page = np.full((h, w, 3), 246, dtype=np.uint8)
        for i in range((h - 80) // 42):
            cv2.putText(
                page,
                f"Line {i + 1}: The quick brown fox jumps over 0123456789",
                (40, 60 + i * 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (25, 25, 25),
                3,
                cv2.LINE_AA,
            )
        yy, xx = np.mgrid[0:h, 0:w]
        cy, cx = h // 2, w // 2
        radius = np.sqrt(0.05 * h * w / np.pi)
        ellipse = (((xx - cx) / radius) ** 2 + ((yy - cy) / radius) ** 2) <= 1.0
        core = (
            ((xx - cx) / (radius * 0.3)) ** 2 + ((yy - cy) / (radius * 0.3)) ** 2
        ) <= 1.0
        veiled = page.astype(np.float32)
        veiled[ellipse] = veiled[ellipse] * 0.15 + 255.0 * 0.85
        veiled[core] = 255.0
        glare = np.clip(veiled, 0, 255).astype(np.uint8)

        plan = glare_mod.detect_glare_plan(glare)
        self.assertIsNotNone(plan)
        self.assertTrue(plan["has_clipped"])
        self.assertEqual(plan["mode"], "localized")
        out = glare_mod.deveil_linear_rgb(glare, plan)
        self.assertFalse(np.array_equal(out, glare))
        gray_in = cv2.cvtColor(glare, cv2.COLOR_BGR2GRAY)
        gray_out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        ring = ellipse & ~core
        self.assertLess(
            float(np.percentile(gray_out[ring], 2)),
            float(np.percentile(gray_in[ring], 2)) - 12.0,
        )
        # Fully clipped white core cannot be restored, but must not be damaged.
        self.assertGreaterEqual(float(gray_out[core].mean()), 254.0)
        self.assertTrue(np.array_equal(out[:50], glare[:50]))

    def test_shadowed_clean_page_is_exact_noop(self):
        from textbook_scanner.pipeline import glare as glare_mod

        page = np.full((1300, 1000, 3), 246, dtype=np.uint8)
        for i in range(30):
            cv2.putText(
                page,
                f"Line {i + 1}: The quick brown fox jumps over the lazy dog 0123456789",
                (40, 60 + i * 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (25, 25, 25),
                2,
                cv2.LINE_AA,
            )
        shade = np.linspace(0.5, 1.0, page.shape[1], dtype=np.float32)
        shadowed = np.clip(
            page.astype(np.float32) * shade[None, :, None], 0, 255
        ).astype(np.uint8)
        self.assertIsNone(glare_mod.detect_glare_plan(shadowed))
        self.assertTrue(np.array_equal(preprocess.reduce_glare(shadowed), shadowed))

    def test_color_diagram_under_veil_restores_saturation_without_hue_shift(self):
        from textbook_scanner.pipeline import glare as glare_mod

        base = np.full((900, 1200, 3), 230, dtype=np.uint8)
        for i in range(14):
            cv2.putText(
                base,
                "Diagram label and explanation text 0123456789",
                (80, 110 + i * 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (25, 25, 25),
                2,
                cv2.LINE_AA,
            )
        red = np.zeros((900, 1200), dtype=bool)
        red[120:400, 700:1050] = True
        blue = np.zeros((900, 1200), dtype=bool)
        blue[450:780, 700:1050] = True
        base[red] = (0, 0, 230)
        base[blue] = (230, 0, 0)
        glare = np.clip(base.astype(np.float32) * 0.5 + 255.0 * 0.5, 0, 255).astype(
            np.uint8
        )
        plan = glare_mod.detect_glare_plan(glare)
        self.assertIsNotNone(plan)
        self.assertEqual(plan["mode"], "global")
        out = glare_mod.deveil_linear_rgb(glare, plan)
        self.assertFalse(np.array_equal(out, glare))
        hsv_in = cv2.cvtColor(glare, cv2.COLOR_BGR2HSV)
        hsv_out = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
        colored = red | blue
        sat_ratio = float(hsv_out[..., 1][colored].mean()) / float(
            hsv_in[..., 1][colored].mean()
        )
        self.assertGreater(sat_ratio, 1.10)
        hue_in = hsv_in[..., 0][colored].astype(np.int16)
        hue_out = hsv_out[..., 0][colored].astype(np.int16)
        hue_delta = np.abs(hue_out - hue_in)
        hue_delta = np.minimum(hue_delta, 180 - hue_delta)
        self.assertLess(float(hue_delta.mean()), 5.0)
        self.assertLess(int(out[colored].max()), 250)

    def test_enhance_text_contrast_noop_and_faint_preservation(self):
        from textbook_scanner.pipeline import glare as glare_mod

        h, w = 1300, 900
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        illumination = 1.0 - 0.28 * (xx / w) - 0.02 * (yy / h)

        def make_page(body_ink: int) -> np.ndarray:
            rng = np.random.default_rng(42)
            page = np.full((h, w, 3), 225, dtype=np.uint8)
            for i in range(20):
                y = 110 + i * 56
                cv2.putText(
                    page,
                    "Body text line for lifted gray ink sample 0123456789",
                    (90, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (body_ink, body_ink, body_ink),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    page,
                    str(40 + i),
                    (24, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (205, 205, 205),
                    1,
                    cv2.LINE_AA,
                )
            noisy = page.astype(np.float32) * illumination[..., None] + rng.normal(
                0.0, 1.2, page.shape
            )
            return np.clip(noisy, 0, 255).astype(np.uint8)

        clean = make_page(15)
        self.assertIsNone(glare_mod.detect_glare_plan(clean))
        self.assertTrue(
            np.array_equal(glare_mod.normalize_ink_black_guarded(clean), clean)
        )

        lifted = make_page(70)
        enhanced = glare_mod.normalize_ink_black_guarded(lifted)
        self.assertFalse(np.array_equal(enhanced, lifted))
        gray_in = cv2.cvtColor(lifted, cv2.COLOR_BGR2GRAY)
        gray_out = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        self.assertLess(
            float(np.percentile(gray_out[90:1220, 85:800], 5)),
            float(np.percentile(gray_in[90:1220, 85:800], 5)) - 10.0,
        )
        faint_delta = np.abs(
            gray_out[90:1220, 10:75].astype(np.int16)
            - gray_in[90:1220, 10:75].astype(np.int16)
        )
        self.assertLess(float(faint_delta.mean()), 5.0)
        self.assertLess(int(faint_delta.max()), 8)

    def test_enhance_text_contrast_setting_defaults_off_and_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with _isolate(root):
                settings.ensure_dirs()
                db.init_db()
                camera = root / "camera"
                camera.mkdir()
                pid = db.create_project("Contrast book", "", str(camera))
                self.assertEqual(db.get_project(pid)["enhance_text_contrast"], 0)
                db.update_project(pid, enhance_text_contrast=1)
                self.assertEqual(db.get_project(pid)["enhance_text_contrast"], 1)
                self.assertIn("enhance_text_contrast", provenance.PREP_FIELDS)

    def test_file_hash_cache_invalidates_on_change_and_preserves_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "page.bin"
            path.write_bytes(b"A" * 4096)
            first = provenance.file_hash_cached(path)
            self.assertEqual(first, provenance.file_hash(path))
            self.assertEqual(provenance.file_hash_cached(path), first)
            path.write_bytes(b"B" * 4096)
            changed = provenance.file_hash_cached(path)
            self.assertNotEqual(changed, first)
            self.assertEqual(changed, provenance.file_hash(path))

    def test_orientation_creation_shares_engine_with_guard_and_release(self):
        created = []

        class FakeEngine:
            def __init__(self, params=None):
                self.params = params
                created.append(self)

        fake_rapid = SimpleNamespace(
            RapidOCR=FakeEngine,
            OCRVersion=lambda value: value,
            ModelType=lambda value: value,
            LangRec=lambda value: value,
        )
        old_orient = (orientation._RAPID_ORIENT_ENGINE, orientation._RAPID_ORIENT_KEY)
        old_guard = (
            smart_dewarp._RAPID_GUARD_ENGINE,
            smart_dewarp._RAPID_GUARD_KEY,
        )
        try:
            with (
                patch.object(orientation, "_RAPID_ORIENT_ENGINE", None),
                patch.object(orientation, "_RAPID_ORIENT_KEY", None),
                patch.object(smart_dewarp, "_RAPID_GUARD_ENGINE", None),
                patch.object(smart_dewarp, "_RAPID_GUARD_KEY", None),
                patch.object(
                    orientation, "bundled_rapidocr_rec_type", return_value="medium"
                ),
                patch.object(
                    orientation.gpu,
                    "onnx_providers",
                    return_value=["CPUExecutionProvider"],
                ),
                patch.object(
                    orientation.gpu, "rapidocr_provider_params", return_value={}
                ),
                patch.object(
                    orientation.gpu,
                    "coreml_compile_lock",
                    side_effect=lambda: nullcontext(),
                ),
                patch.object(
                    orientation.gpu, "load_rapidocr_models", lambda engine: None
                ),
                patch.dict("sys.modules", {"rapidocr": fake_rapid}),
            ):
                engine = orientation._get_rapid_orient_engine()
                self.assertIsNotNone(engine)
                self.assertEqual(len(created), 1)
                self.assertIs(smart_dewarp._RAPID_GUARD_ENGINE, engine)
                self.assertEqual(
                    smart_dewarp._RAPID_GUARD_KEY,
                    orientation._RAPID_ORIENT_KEY,
                )
                orientation.release_orientation_engine()
                self.assertIsNone(orientation._RAPID_ORIENT_ENGINE)
                self.assertIsNone(smart_dewarp._RAPID_GUARD_ENGINE)
        finally:
            orientation._RAPID_ORIENT_ENGINE, orientation._RAPID_ORIENT_KEY = old_orient
            smart_dewarp._RAPID_GUARD_ENGINE, smart_dewarp._RAPID_GUARD_KEY = old_guard

    def test_guard_reuses_existing_orientation_engine(self):
        calls = []

        class FakeResult:
            txts = [f"word{i}" for i in range(80)]
            scores = [0.99] * 80

        class FakeEngine:
            def __call__(self, image):
                calls.append(image.shape)
                return FakeResult()

        fake = FakeEngine()
        key = (
            settings.RAPIDOCR_DIR,
            smart_dewarp.RAPID_GUARD_MAX_SIDE,
            ("CPUExecutionProvider",),
            "medium",
        )
        old_guard = (
            smart_dewarp._RAPID_GUARD_ENGINE,
            smart_dewarp._RAPID_GUARD_KEY,
        )
        old_orient = (orientation._RAPID_ORIENT_ENGINE, orientation._RAPID_ORIENT_KEY)
        try:
            orientation._RAPID_ORIENT_ENGINE = fake
            orientation._RAPID_ORIENT_KEY = key
            with (
                patch.object(smart_dewarp, "_RAPID_GUARD_ENGINE", None),
                patch.object(smart_dewarp, "_RAPID_GUARD_KEY", None),
                patch.object(
                    smart_dewarp, "_rapid_models_available", return_value=True
                ),
                patch.object(
                    smart_dewarp, "bundled_rapidocr_rec_type", return_value="medium"
                ),
                patch.object(
                    smart_dewarp.gpu,
                    "onnx_providers",
                    return_value=("CPUExecutionProvider",),
                ),
                patch("rapidocr.RapidOCR", side_effect=AssertionError("recreated")),
            ):
                readability = smart_dewarp._rapid_readability(
                    np.full((100, 120, 3), 255, np.uint8)
                )
                self.assertIsNotNone(readability)
                self.assertEqual(len(calls), 1)
                self.assertIs(smart_dewarp._RAPID_GUARD_ENGINE, fake)
        finally:
            smart_dewarp._RAPID_GUARD_ENGINE, smart_dewarp._RAPID_GUARD_KEY = old_guard
            orientation._RAPID_ORIENT_ENGINE, orientation._RAPID_ORIENT_KEY = old_orient

    def test_ocr_layout_text_aware_gutter_number_filter(self):
        bgr = np.full((300, 400, 3), 250, np.uint8)
        body = doclayout.LayoutBlock("text", 0.99, (100, 50, 350, 250), 0)
        aside = doclayout.LayoutBlock("aside_text", 0.85, (86, 60, 98, 66), 1)
        blocks = [(100, 50, 350, 250), (86, 60, 98, 66)]
        for tiny_text, expected_present in (("5", False), ("1.", True)):
            seen_texts = []

            def fake_region(_pil, _options, _pno, _dpi, tiny_text=tiny_text):
                seen_texts.append(tiny_text)
                tree = OcrElement(
                    ocr_class=OcrClass.PAGE,
                    bbox=BoundingBox(left=0, top=0, right=10, bottom=10),
                    children=[],
                )
                return tree, ("Body text" if len(seen_texts) == 1 else tiny_text)

            with (
                patch.object(ocr_layout, "_read_page_image", return_value=(bgr, 300.0)),
                patch.object(
                    ocr_layout,
                    "_detect_layout_plan",
                    return_value=([body, aside], blocks, [], 12.0),
                ),
                patch.object(
                    ocr_layout,
                    "_crop_region_image",
                    return_value=(np.full((40, 40, 3), 250, np.uint8), 0.0, 0.0),
                ),
            ):
                _root, text = ocr_layout._generate_layout_ocr(
                    Path("unused.png"),
                    SimpleNamespace(languages=["deu"]),
                    0,
                    lambda *_args, **_kwargs: (_ for _ in ()).throw(
                        AssertionError("single pass not expected")
                    ),
                    run_region=fake_region,
                )
            if expected_present:
                self.assertIn("1.", text)
            else:
                self.assertNotIn("5", text)

    def test_multipage_tiff_imports_preprocesses_and_builds_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with _isolate(root):
                settings.ensure_dirs()
                db.init_db()
                camera = root / "camera"
                camera.mkdir()
                frames = [
                    Image.new("RGB", (120, 160), (index * 80, 30, 60))
                    for index in range(2)
                ]
                frames[0].save(
                    camera / "scan.tiff",
                    format="TIFF",
                    save_all=True,
                    append_images=frames[1:],
                )
                pid = db.create_project("TIFF book", "", str(camera), page_size="a4")
                db.update_project(
                    pid,
                    auto_rotate=0,
                    smart_crop=0,
                    split_spreads=0,
                    smart_dewarp=0,
                    level_lighting=0,
                )
                ctx = QuietCtx()
                import_images(pid, ctx)
                self.assertEqual(len(db.list_pages(pid)), 2)
                preprocess_project(pid, ctx)
                pages = db.list_pages(pid)
                self.assertEqual(
                    [p["status"] for p in pages], ["preprocessed", "preprocessed"]
                )
                build_pdf(pid, ctx)
                from pypdf import PdfReader

                project = db.get_project(pid)
                reader = PdfReader(Path(project["root_dir"]) / "out" / "book_raw.pdf")
                self.assertEqual(len(reader.pages), 2)

    def test_dxgi_memory_preferred_for_directml_default_adapter(self):
        with (
            patch.object(gpu.sys, "platform", "win32"),
            patch.object(gpu, "_dxgi_adapter_memory_mb", return_value=8192) as dxgi,
        ):
            self.assertEqual(gpu.dedicated_gpu_memory_mb(), 8192)
            dxgi.assert_called_once_with(0)
        with patch.object(gpu.sys, "platform", "linux"):
            self.assertIsNone(gpu.dedicated_gpu_memory_mb())

    def test_qa_dehyphenate_handles_lore_textclean_rules(self):
        from textbook_scanner import qa

        self.assertEqual(qa.dehyphenate_text("ﬁnd ﬂow \x07\ue101"), "find flow")
        self.assertEqual(
            qa.dehyphenate_text("Staats\u00ad\nund Bürger"), "Staats- und Bürger"
        )
        self.assertEqual(
            qa.dehyphenate_text("Sydney is fantastic and | love it."),
            "Sydney is fantastic and I love it.",
        )
        # Markdown table rows and IPA dictionary lines keep their pipe separators.
        table_row = "| | have | a note |"
        self.assertEqual(qa.dehyphenate_text(table_row), table_row)
        ipa_line = "breakfast ['brekfast] Frühstück | have breakfast frühstücken"
        self.assertEqual(qa.dehyphenate_text(ipa_line), ipa_line)


if __name__ == "__main__":
    unittest.main()
