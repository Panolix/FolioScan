"""Tests for general layout-aware multi-column OCR and table/single-column safety."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import img2pdf
import numpy as np
import ocrmypdf
import pypdf
from PIL import Image, ImageDraw, ImageFont

from textbook_scanner import ocr_layout, settings


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default(size=size)


class LayoutSegmentationTests(unittest.TestCase):
    def test_single_column_block_prose_stays_unsplit(self):
        img = Image.new("RGB", (1685, 2339), (245, 245, 245))
        draw = ImageDraw.Draw(img)
        title_font = _load_font(42)
        body_font = _load_font(26)
        draw.text(
            (160, 180),
            "Die Verfassung der Republik",
            fill=(25, 25, 25),
            font=title_font,
        )
        y = 280
        line = "Im Zentrum der politischen Ordnung stand das Zusammenspiel von Senat und Volk."
        for _ in range(3):
            for _ in range(10):
                draw.text((160, y), line, fill=(30, 30, 30), font=body_font)
                y += 40
            y += 36
        draw.text((1450, 2220), "24", fill=(30, 30, 30), font=body_font)
        bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        blocks, _, _ = ocr_layout.detect_layout_regions(bgr)
        has_columns = any((x1 - x0) < bgr.shape[1] * 0.90 for x0, _, x1, _ in blocks)
        self.assertFalse(has_columns, f"Unexpected column split: {blocks}")

    def test_three_column_prose_with_gutter_numbers_splits_cleanly(self):
        img = Image.new("RGB", (1685, 2339), (244, 244, 242))
        draw = ImageDraw.Draw(img)
        texts = [
            "Die erste Spalte handelt von Rom und dem Gesetz.",
            "Die zweite Spalte berichtet vom Forum Romanum.",
            "Die dritte Spalte beschreibt die gesamte Stadt.",
        ]
        # Linux fonts (DejaVu) are wider than Arial; shrink if needed so the
        # three columns keep a clean gap instead of overlapping.
        font_size = 22
        font = _load_font(font_size)
        while font_size > 14:
            font = _load_font(font_size)
            widest = max(float(draw.textlength(text, font=font)) for text in texts)
            if widest <= 500.0:
                break
            font_size -= 1
        cols = list(zip((50, 600, 1150), texts))
        for row in range(24):
            y = 320 + row * 44
            for col_idx, (x, text) in enumerate(cols):
                draw.text((x, y), text, fill=(25, 25, 25), font=font)
                if row % 5 == 4 and col_idx > 0:
                    draw.text(
                        (x - 32, y + 2),
                        str((col_idx * 25) + row),
                        fill=(50, 50, 50),
                        font=_load_font(16),
                    )
        bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        blocks, words, med_h = ocr_layout.detect_layout_regions(bgr)
        narrow = [b for b in blocks if (b[2] - b[0]) < bgr.shape[1] * 0.45]
        self.assertEqual(len(narrow), 3, f"Expected 3 columns, got {blocks}")
        # Verify strict left-to-right column order
        self.assertLess(narrow[0][2], narrow[1][2])
        self.assertLess(narrow[1][2], narrow[2][2])
        # Seam crop of Column 1 must zero out words belonging to Column 2
        crop_col1, _, _ = ocr_layout._crop_region_image(bgr, narrow[0], words, med_h)
        self.assertLess(crop_col1.shape[1], 700)

    def test_recover_uncovered_text_blocks_skips_sparse_gutter_numbers(self):
        from textbook_scanner.pipeline import doclayout

        body = [
            doclayout.LayoutBlock("text", 0.9, (42, 319, 555, 1363), 0),
            doclayout.LayoutBlock("text", 0.9, (590, 318, 1093, 1364), 1),
            doclayout.LayoutBlock("text", 0.9, (1137, 319, 1613, 1365), 2),
        ]
        gutter_numbers = [
            (x, y, x + 19, y + 11, "word")
            for y in (503, 723, 943, 1163)
            for x in (568, 1118)
        ]
        result = ocr_layout._recover_uncovered_text_blocks(
            body, gutter_numbers, 1685, 2339, 12.0, []
        )
        self.assertEqual([b.bbox for b in result], [b.bbox for b in body])

        missed_words = [
            (100 + col * 105, 1500 + row * 44, 196 + col * 105, 1522 + row * 44, "word")
            for row in range(6)
            for col in range(4)
        ]
        recovered = ocr_layout._recover_uncovered_text_blocks(
            body, missed_words, 1685, 2339, 12.0, []
        )
        self.assertEqual(len(recovered), len(body) + 1)
        added = [b for b in recovered if b.bbox not in [x.bbox for x in body]]
        self.assertEqual(len(added), 1)
        self.assertLessEqual(added[0].bbox[0], 100)
        self.assertGreaterEqual(added[0].bbox[1], 1500)

    def test_pastel_callout_box_is_not_treated_as_opaque_artwork(self):
        img = Image.new("RGB", (1685, 2339), (248, 248, 248))
        draw = ImageDraw.Draw(img)
        font = _load_font(24)
        # Draw a flat pastel blue callout box across the left side
        draw.rectangle((80, 300, 820, 1200), fill=(212, 232, 248))
        for row in range(14):
            y = 340 + row * 48
            draw.text(
                (110, y),
                "Infobox: Hier stehen wichtige Begriffe zum Thema.",
                fill=(20, 25, 30),
                font=font,
            )
            draw.text(
                (900, y),
                "Der Haupttext auf der rechten Seite laeuft hier weiter.",
                fill=(20, 25, 30),
                font=font,
            )
        bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        _, art_boxes, _, _ = ocr_layout._analyze_page_elements(bgr)
        # Ensure the pastel box itself did not become an artwork box covering all text
        covering_art = [
            a for a in art_boxes if (a[2] - a[0]) > 500 and (a[3] - a[1]) > 500
        ]
        self.assertEqual(
            covering_art, [], f"Pastel box misread as artwork: {art_boxes}"
        )
        blocks, _, _ = ocr_layout.detect_layout_regions(bgr)
        cols = [b for b in blocks if (b[2] - b[0]) < bgr.shape[1] * 0.65]
        # Verify the pastel box and main column stay cleanly separated across
        # the gutter even when a Linux fallback font splits off the first line.
        left_cols = [b for b in cols if b[2] <= 840]
        right_cols = [b for b in cols if b[0] >= 840]
        self.assertEqual(
            len(left_cols), 1, f"Expected intact pastel sidebar, got {blocks}"
        )
        self.assertGreaterEqual(
            len(right_cols), 1, f"Expected main column right of gutter, got {blocks}"
        )
        self.assertEqual(
            len(left_cols) + len(right_cols),
            len(cols),
            f"Column crossed gutter: {blocks}",
        )

    def test_dense_flat_panel_words_are_recovered_without_duplicates(self):
        from textbook_scanner.pipeline import doclayout

        img = Image.new("RGB", (1685, 2339), (248, 248, 248))
        draw = ImageDraw.Draw(img)
        draw.rectangle((80, 300, 850, 1400), fill=(212, 232, 248))
        font = ImageFont.load_default(size=11)
        import random

        rng = random.Random(7)
        vocab = [
            "Infobox",
            "Begriffe",
            "Thema",
            "Erklaerungen",
            "wichtig",
            "Text",
            "Seite",
            "kurz",
            "lang",
            "Beispiel",
            "Zusammenfassung",
            "Hinweis",
            "Frage",
            "Antwort",
            "Kapitel",
            "Uebung",
        ]
        y = 330
        while y <= 1370:
            words_line = [rng.choice(vocab) for _ in range(rng.randint(5, 12))]
            draw.text((105, y), " ".join(words_line), fill=(80, 80, 80), font=font)
            y += 11
        bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

        words, _art_boxes, rules, med_h = ocr_layout._analyze_page_elements(bgr)
        panel_words = [
            w
            for w in words
            if 80 <= (w[0] + w[2]) / 2 <= 850 and 300 <= (w[1] + w[3]) / 2 <= 1400
        ]
        self.assertGreater(len(panel_words), 100)

        body = [doclayout.LayoutBlock("text", 0.95, (950, 300, 1600, 1250), 0)]
        elements = [(x0, y0, x1, y1, "word") for x0, y0, x1, y1 in words]
        recovered = ocr_layout._recover_uncovered_text_blocks(
            body, elements, 1685, 2339, med_h, rules
        )
        added = [b for b in recovered if b.bbox != body[0].bbox]
        self.assertGreaterEqual(len(added), 1)
        main = max(
            added, key=lambda b: (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1])
        )
        self.assertEqual(main.label, "text")
        self.assertLessEqual(main.bbox[0], 110)
        self.assertLessEqual(main.bbox[1], 340)
        self.assertGreaterEqual(main.bbox[2], 500)
        self.assertGreaterEqual(main.bbox[3], 1200)
        self.assertLess(main.bbox[0], body[0].bbox[0])
        # Added recovery blocks never overlap the existing body block.
        for block in added:
            ix = max(
                0, min(block.bbox[2], body[0].bbox[2]) - max(block.bbox[0], body[0].bbox[0])
            )
            iy = max(
                0, min(block.bbox[3], body[0].bbox[3]) - max(block.bbox[1], body[0].bbox[1])
            )
            self.assertEqual(ix * iy, 0)

    def test_borderless_short_cell_table_keeps_row_order(self):
        img = Image.new("RGB", (1685, 2339), (246, 246, 246))
        draw = ImageDraw.Draw(img)
        font = _load_font(24)
        pairs = [
            ("senatus", "Senat"),
            ("plebs", "Volk"),
            ("consul", "Konsul"),
            ("lex", "Gesetz"),
            ("pax", "Frieden"),
            ("rex", "Koenig"),
            ("urbs", "Stadt"),
            ("bellum", "Krieg"),
        ]
        for idx, (left, right) in enumerate(pairs):
            y = 400 + idx * 52
            draw.text((220, y), left, fill=(25, 25, 25), font=font)
            draw.text((920, y), right, fill=(25, 25, 25), font=font)
        bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        blocks, _, _ = ocr_layout.detect_layout_regions(bgr)
        has_columns = any((x1 - x0) < bgr.shape[1] * 0.90 for x0, _, x1, _ in blocks)
        self.assertFalse(has_columns, f"Table should not split vertically: {blocks}")

    def test_plugin_selects_matching_layout_wrapper_for_engine(self):
        tess = ocr_layout.get_ocr_engine(SimpleNamespace(ocr_engine="tesseract"))
        self.assertIsInstance(tess, ocr_layout.LayoutTesseractEngine)
        self.assertTrue(tess.supports_generate_ocr())
        rapid = ocr_layout.get_ocr_engine(SimpleNamespace(ocr_engine="rapidocr"))
        self.assertEqual(type(rapid).__name__, "LayoutRapidOcrEngine")
        self.assertTrue(rapid.supports_generate_ocr())

    def test_region_and_single_rapidocr_paths_share_locked_engine(self):
        from contextlib import nullcontext
        from unittest.mock import patch

        from ocrmypdf.builtin_plugins import rapidocr_ocr
        from ocrmypdf.rapidocr import engine as rapid_engine

        # Ensure the plugin's RapidOCR patches are installed in this process.
        ocr_layout.get_ocr_engine(SimpleNamespace(ocr_engine="rapidocr"))
        self.assertIs(rapid_engine._get_engine, rapidocr_ocr._get_engine)
        created: list[object] = []
        locks = 0

        def fake_lock():
            nonlocal locks
            locks += 1
            return nullcontext()

        def fake_create(config):
            created.append(config)
            return SimpleNamespace(config=config)

        config = ("region-shared-engine-test", "unique")
        try:
            with (
                patch.object(
                    ocr_layout.gpu, "rapidocr_uses_acceleration", return_value=True
                ),
                patch.object(
                    ocr_layout.gpu, "coreml_compile_lock", side_effect=fake_lock
                ),
                patch.object(rapidocr_ocr, "_create_engine", side_effect=fake_create),
            ):
                single = rapidocr_ocr._get_engine(config)
                region = rapid_engine._get_engine(config)
            self.assertIs(single, region)
            self.assertEqual(created, [config])
            self.assertEqual(locks, 1)
        finally:
            ocr_layout._GPU_RAPID_ENGINES.pop(config, None)

    def test_png_metadata_dpi_matches_png_roundtrip(self):
        import io

        for dpi in (72.0, 200.0, 300.0, 300.4, 400.5):
            image = Image.new("RGB", (8, 8), "white")
            buffer = io.BytesIO()
            image.save(buffer, "PNG", dpi=(dpi, dpi))
            buffer.seek(0)
            with Image.open(buffer) as reopened:
                expected = reopened.info["dpi"][0]
            self.assertEqual(ocr_layout._png_metadata_dpi(dpi), expected)

    def test_in_memory_region_ocr_skips_temp_png_roundtrip(self):
        from unittest.mock import patch

        from ocrmypdf.hocrtransform import BoundingBox, OcrClass, OcrElement

        bgr = np.full((300, 200, 3), 250, np.uint8)
        blocks = [(10, 10, 90, 100), (100, 20, 180, 120)]
        seen = []

        def fake_region(pil_image, options, page_number, dpi):
            seen.append((pil_image.mode, pil_image.size, dpi))
            tree = OcrElement(
                ocr_class=OcrClass.PAGE,
                bbox=BoundingBox(left=0.0, top=0.0, right=100.0, bottom=120.0),
                dpi=dpi,
                page_number=page_number,
                children=[],
            )
            return tree, "REGION"

        def forbidden_single(*args, **kwargs):
            raise AssertionError("run_single must not be called when run_region is set")

        with (
            patch.object(ocr_layout, "_read_page_image", return_value=(bgr, 300.0)),
            patch.object(
                ocr_layout,
                "_detect_layout_plan",
                return_value=(None, blocks, [], 12.0),
            ),
            patch.object(
                ocr_layout,
                "_crop_region_image",
                return_value=(np.full((120, 100, 3), 250, np.uint8), 5.0, 6.0),
            ),
        ):
            root, text = ocr_layout._generate_layout_ocr(
                Path("unused.png"),
                SimpleNamespace(languages=["deu"]),
                0,
                forbidden_single,
                run_region=fake_region,
            )
        self.assertEqual(text, "REGION\n\nREGION")
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0], ("RGB", (100, 120), 300.0))
        self.assertEqual(root.bbox.right, 200.0)
        self.assertEqual(root.bbox.bottom, 300.0)

    @unittest.skipUnless(
        settings.find_tesseract() is not None, "Tesseract not installed"
    )
    def test_end_to_end_pdf_reads_column_one_before_column_two(self):
        img = Image.new("RGB", (1685, 2339), (248, 248, 248))
        draw = ImageDraw.Draw(img)
        font = _load_font(26)
        col1 = [
            "ALPHA_START Erster Satz in der linken Spalte.",
            "Zweite Zeile bleibt weiterhin ganz links stehen.",
            "Dritte Zeile fuehrt den Text sauber weiter.",
            "Vierte Zeile gehoert noch zur ersten Spalte.",
            "ALPHA_END Schluss der linken Spalte unten.",
        ]
        col2 = [
            "BETA_START Erster Satz in der rechten Spalte.",
            "Rechts beginnt der naechste eigenstaendige Block.",
            "Alle Woerter rechts muessen spaeter folgen.",
            "Auch die vierte Zeile bleibt sauber rechts.",
            "BETA_END Schluss der rechten Spalte unten.",
        ]
        for idx in range(len(col1)):
            y = 420 + idx * 48
            draw.text((110, y), col1[idx], fill=(20, 20, 20), font=font)
            draw.text((920, y), col2[idx], fill=(20, 20, 20), font=font)

        env = settings.tesseract_env()
        previous = {k: os.environ.get(k) for k in ("PATH", "TESSDATA_PREFIX")}
        try:
            for k, v in env.items():
                if k in previous:
                    os.environ[k] = v
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                jpg = td_path / "two_col.jpg"
                raw_pdf = td_path / "raw.pdf"
                out_pdf = td_path / "out.pdf"
                sidecar = td_path / "out.txt"
                img.save(jpg, dpi=(200, 200), quality=95)
                raw_pdf.write_bytes(img2pdf.convert(str(jpg)))
                lang = "deu" if "deu" in settings.tesseract_languages() else "eng"
                code = ocrmypdf.ocr(
                    str(raw_pdf),
                    str(out_pdf),
                    language=[lang],
                    output_type="pdf",
                    optimize=1,
                    jobs=1,
                    use_threads=True,
                    sidecar=str(sidecar),
                    progress_bar=False,
                    plugins=["textbook_scanner.ocr_layout"],
                )
                self.assertEqual(int(code), 0)
                reader = pypdf.PdfReader(out_pdf)
                stream_chunks: list[str] = []
                reader.pages[0].extract_text(
                    visitor_text=lambda text, cm, tm, fd, fs: (
                        stream_chunks.append(text.strip())
                        if text and text.strip()
                        else None
                    )
                )
                joined = "\n".join(stream_chunks)
                self.assertIn("ALPHA_START", joined)
                self.assertIn("ALPHA_END", joined)
                self.assertIn("BETA_START", joined)
                self.assertIn("BETA_END", joined)
                self.assertLess(joined.index("ALPHA_END"), joined.index("BETA_START"))
        finally:
            for k, v in previous.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class LayoutWarpTelemetryTests(unittest.TestCase):
    def test_parse_warp_params_handles_optional_and_malformed_outputs(self):
        from textbook_scanner.pipeline import doclayout

        self.assertIsNone(doclayout.parse_warp_params(None))
        self.assertIsNone(doclayout.parse_warp_params([]))
        self.assertIsNone(doclayout.parse_warp_params([None] * 5))
        valid = [None] * 5 + [
            np.array([[1.25, 0.98, -0.4, 0.0123, -0.0045]], dtype=np.float32)
        ]
        warp = doclayout.parse_warp_params(valid)
        self.assertIsNotNone(warp)
        self.assertAlmostEqual(warp.roll_deg, 1.25)
        self.assertEqual(
            warp.to_dict(),
            {
                "roll_deg": 1.25,
                "roll_confidence": 0.98,
                "shear_deg": -0.4,
                "kx": 0.0123,
                "ky": -0.0045,
            },
        )
        nonfinite = [None] * 5 + [
            np.array([[1.0, 2.0, 3.0, float("nan"), 5.0]], dtype=np.float32)
        ]
        self.assertIsNone(doclayout.parse_warp_params(nonfinite))
        malformed = [None] * 5 + [np.array([["bad"]])]
        self.assertIsNone(doclayout.parse_warp_params(malformed))

    def test_detect_layout_accepts_legacy_and_warp_outputs(self):
        from unittest.mock import patch

        from textbook_scanner.pipeline import doclayout

        page = np.full((200, 300, 3), 250, dtype=np.uint8)
        cid = doclayout.LABELS.index("text")
        boxes = np.array(
            [[cid, 0.99, 20, 20, 180, 20, 180, 60, 20, 60]], dtype=np.float32
        )
        count = np.array([1], dtype=np.int64)
        qidx = np.array([[0]], dtype=np.int64)
        roor = np.zeros((1, 4, 4), dtype=np.float32)
        succ = np.full((1, 4, 4), -20.0, dtype=np.float32)
        legacy = [boxes, count, qidx, roor, succ]

        class FakeSession:
            def __init__(self, outs):
                self.outs = outs

            def run(self, *_args, **_kwargs):
                return self.outs

        with (
            patch.object(doclayout, "is_available", return_value=True),
            patch.object(doclayout, "_session", return_value=FakeSession(legacy)),
        ):
            warp_out: dict[str, object] = {}
            blocks = doclayout.detect_layout(page, warp_out=warp_out)
            self.assertIsNotNone(blocks)
            self.assertEqual(len(blocks), 1)
            self.assertIsNone(warp_out.get("warp"))
            self.assertEqual(len(doclayout.detect_layout(page)), 1)
            legacy_blocks, legacy_warp = doclayout.detect_layout_with_warp(page)
            self.assertEqual(len(legacy_blocks), 1)
            self.assertIsNone(legacy_warp)

        warp_arr = np.array([[2.5, 0.99, -0.3, 0.014, -0.002]], dtype=np.float32)
        with (
            patch.object(doclayout, "is_available", return_value=True),
            patch.object(
                doclayout,
                "_session",
                return_value=FakeSession(legacy + [warp_arr]),
            ),
        ):
            blocks, warp = doclayout.detect_layout_with_warp(page)
            self.assertEqual(len(blocks), 1)
            self.assertIsNotNone(warp)
            self.assertAlmostEqual(warp.roll_deg, 2.5)
            warp_out = {}
            doclayout.detect_layout(page, warp_out=warp_out)
            self.assertIsInstance(warp_out["warp"], doclayout.LayoutWarpParams)

    def test_layout_warp_advisory_thresholds_and_non_finite(self):
        from textbook_scanner import qa
        from textbook_scanner.pipeline.doclayout import LayoutWarpParams

        self.assertIsNone(qa.layout_warp_advisory(None))
        quiet = qa.layout_warp_advisory(
            LayoutWarpParams(0.49, 1.0, -0.2, 0.0099, 0.02)
        )
        self.assertEqual(quiet["flags"], [])
        flagged = qa.layout_warp_advisory(
            LayoutWarpParams(-0.5, 1.0, 0.1, -0.010, 0.02)
        )
        self.assertEqual(
            flagged["flags"],
            ["layout_skew_suspected", "layout_keystone_suspected"],
        )
        self.assertEqual(flagged["roll_deg"], -0.5)
        self.assertEqual(flagged["kx"], -0.01)
        ky_only = qa.layout_warp_advisory(
            {
                "roll_deg": 0.0,
                "roll_confidence": 1.0,
                "shear_deg": 0.0,
                "kx": 0.0,
                "ky": 0.5,
            }
        )
        self.assertEqual(ky_only["flags"], [])
        self.assertIsNone(
            qa.layout_warp_advisory(
                LayoutWarpParams(float("nan"), 1.0, 0.0, 0.0, 0.0)
            )
        )
        self.assertIsNone(qa.layout_warp_advisory({"roll_deg": 0.0}))
        self.assertIsNone(
            qa.layout_warp_advisory(
                {
                    "roll_deg": 1.0,
                    "roll_confidence": 1.0,
                    "shear_deg": 0.0,
                    "kx": 0.02,
                }
            )
        )
        self.assertIsNone(
            qa.layout_warp_advisory(
                {
                    "roll_deg": True,
                    "roll_confidence": 1.0,
                    "shear_deg": 0.0,
                    "kx": 0.02,
                    "ky": 0.0,
                }
            )
        )
        self.assertIsNone(
            qa.layout_warp_advisory(
                {
                    "roll_deg": 1.0,
                    "roll_confidence": False,
                    "shear_deg": 0.0,
                    "kx": 0.02,
                    "ky": 0.0,
                }
            )
        )

    def test_layout_warp_telemetry_roundtrips_into_report_data(self):
        import json
        from unittest.mock import patch

        from textbook_scanner import qa
        from textbook_scanner.pipeline import doclayout
        from textbook_scanner.pipeline import ocr as ocr_mod

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            warp = doclayout.LayoutWarpParams(1.25, 0.98, -0.4, 0.0123, -0.0045)
            with patch.dict(
                os.environ,
                {"TEXTBOOK_SCANNER_STRUCTURED_DIR": str(tmp_path)},
            ):
                ocr_layout._record_page_layout_warp(3, warp)
                ocr_layout._record_page_layout_warp(4, None)
            self.assertTrue((tmp_path / "page_000003.warp.json").is_file())
            self.assertFalse((tmp_path / "page_000004.warp.json").exists())
            telemetry = ocr_mod._collect_layout_warp_telemetry(tmp_path, 5)
            self.assertEqual(list(telemetry), [3])
            self.assertEqual(telemetry[3], qa.layout_warp_advisory(warp))
            (tmp_path / "page_000000.warp.json").write_text(
                "{bad json", encoding="utf-8"
            )
            (tmp_path / "page_000001.warp.json").write_text(
                json.dumps({"roll_deg": 1, "flags": ["x"]}), encoding="utf-8"
            )
            telemetry = ocr_mod._collect_layout_warp_telemetry(tmp_path, 5)
            self.assertEqual(list(telemetry), [3])


if __name__ == "__main__":
    unittest.main()
