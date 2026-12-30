"""Regression tests for real-file reading order, heading and scan-frame fixes."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from textbook_scanner import ocr_layout
from textbook_scanner.pipeline import doclayout
from textbook_scanner.pipeline.doclayout import LayoutBlock
from textbook_scanner.pipeline.import_images import _is_full_frame_page_scan
from textbook_scanner.pipeline.ocr import (
    _clean_heading_text,
    _extract_pdf_bookmarks,
    _header_is_page_title,
    _build_structured_markdown,
)
from textbook_scanner.qa import dehyphenate_text


class ReadingOrderFixTests(unittest.TestCase):
    def test_left_outer_margin_sidebar_is_read_after_main_prose(self):
        blocks = [
            LayoutBlock("doc_title", 0.99, (240, 120, 1300, 200), 0),
            LayoutBlock("text", 0.99, (240, 260, 760, 1500), 1),
            LayoutBlock("text", 0.99, (240, 1520, 760, 1900), 2),
            LayoutBlock("text", 0.99, (130, 260, 220, 1000), 3),
            LayoutBlock("text", 0.98, (130, 1040, 220, 1900), 4),
            LayoutBlock("text", 0.99, (820, 260, 1520, 1900), 5),
        ]
        # Sidebar width 90/1600 = 5.6%, main blocks span > 0.32W, sidebar isolated.
        ordered = doclayout._order_blocks_column_coherent(blocks, 1600, 2000)
        self.assertEqual(
            [b.bbox for b in ordered],
            [
                (240, 120, 1300, 200),
                (240, 260, 760, 1500),
                (240, 1520, 760, 1900),
                (820, 260, 1520, 1900),
                (130, 260, 220, 1000),
                (130, 1040, 220, 1900),
            ],
        )

    def test_two_page_spread_keeps_each_page_title_with_its_own_body(self):
        blocks = [
            LayoutBlock("paragraph_title", 0.97, (90, 90, 608, 150), 0),
            LayoutBlock("text", 0.99, (86, 196, 813, 636), 1),
            LayoutBlock("text", 0.99, (86, 656, 813, 1096), 2),
            LayoutBlock("text", 0.99, (87, 1117, 813, 1557), 3),
            LayoutBlock("paragraph_title", 0.97, (1292, 88, 1875, 150), 4),
            LayoutBlock("text", 0.99, (1287, 196, 2013, 636), 5),
            LayoutBlock("text", 0.99, (1286, 657, 2014, 1095), 6),
            LayoutBlock("text", 0.99, (1288, 1117, 2014, 1556), 7),
        ]
        ordered = doclayout._order_blocks_column_coherent(blocks, 2400, 1700)
        self.assertEqual(
            [b.bbox for b in ordered],
            [
                (90, 90, 608, 150),
                (86, 196, 813, 636),
                (86, 656, 813, 1096),
                (87, 1117, 813, 1557),
                (1292, 88, 1875, 150),
                (1287, 196, 2013, 636),
                (1286, 657, 2014, 1095),
                (1288, 1117, 2014, 1556),
            ],
        )

    def test_full_width_block_below_two_columns_stays_after_both_columns(self):
        # Gaps below band_gap so horizontal banding cannot handle this; the
        # spanning-block separator path must keep the wide block after both
        # columns instead of merging it into one column.
        blocks = [
            LayoutBlock("paragraph_title", 0.97, (160, 120, 400, 170), 0),
            LayoutBlock("text", 0.99, (160, 175, 620, 600), 1),
            LayoutBlock("text", 0.99, (760, 175, 1220, 600), 2),
            LayoutBlock("text", 0.99, (180, 600, 1220, 700), 3),
        ]
        ordered = doclayout._order_blocks_column_coherent(blocks, 1400, 1000)
        self.assertEqual(
            [b.bbox for b in ordered],
            [
                (160, 120, 400, 170),
                (160, 175, 620, 600),
                (760, 175, 1220, 600),
                (180, 600, 1220, 700),
            ],
        )

    def test_portrait_two_column_card_grid_keeps_row_bands(self):
        def card(x, y, label):
            return [
                LayoutBlock("paragraph_title", 0.97, (x, y, x + 126, y + 38), 0),
                LayoutBlock("text", 0.99, (x, y + 64, x + 174, y + 414), 1),
            ]

        blocks = [
            *card(137, 261, "A"),
            *card(878, 261, "B"),
            *card(137, 901, "C"),
            *card(878, 901, "D"),
            LayoutBlock("text", 0.99, (143, 1635, 387, 1836), 2),
        ]
        ordered = doclayout._order_blocks_column_coherent(blocks, 1650, 2330)
        self.assertEqual(
            [b.bbox[1] for b in ordered],
            [261, 325, 261, 325, 901, 965, 901, 965, 1635],
        )

    def test_spanning_block_keeps_columns_above_and_below_coherent(self):
        blocks = [
            LayoutBlock("text", 0.99, (160, 175, 620, 500), 0),
            LayoutBlock("text", 0.99, (760, 175, 1220, 500), 1),
            LayoutBlock("text", 0.99, (180, 500, 1220, 600), 2),
            LayoutBlock("text", 0.99, (160, 600, 620, 900), 3),
            LayoutBlock("text", 0.99, (760, 600, 1220, 900), 4),
        ]
        ordered = doclayout._order_blocks_column_coherent(blocks, 1400, 1000)
        self.assertEqual(
            [b.bbox for b in ordered],
            [
                (160, 175, 620, 500),
                (760, 175, 1220, 500),
                (180, 500, 1220, 600),
                (160, 600, 620, 900),
                (760, 600, 1220, 900),
            ],
        )

    def test_single_column_full_width_text_keeps_top_to_bottom_order(self):
        blocks = [
            LayoutBlock("text", 0.99, (160, 100, 1220, 200), 0),
            LayoutBlock("text", 0.99, (160, 205, 1220, 350), 1),
            LayoutBlock("text", 0.99, (180, 355, 1220, 500), 2),
        ]
        ordered = doclayout._order_blocks_column_coherent(blocks, 1400, 1000)
        self.assertEqual([b.bbox[1] for b in ordered], [100, 205, 355])

    def test_slightly_overlapping_two_column_blocks_read_column_by_column(self):
        blocks = [
            LayoutBlock("paragraph_title", 0.95, (0, 410, 845, 544), 0),
            LayoutBlock("paragraph_title", 0.95, (0, 556, 824, 713), 1),
            LayoutBlock("text", 0.99, (2, 714, 943, 1296), 2),
            LayoutBlock("text", 0.99, (27, 1297, 909, 2014), 3),
            LayoutBlock("text", 0.99, (51, 2015, 944, 2986), 4),
            LayoutBlock("text", 0.99, (891, 382, 1792, 1264), 5),
            LayoutBlock("text", 0.99, (923, 1265, 1793, 1606), 6),
            LayoutBlock("paragraph_title", 0.95, (942, 1776, 1742, 1936), 7),
            LayoutBlock("text", 0.99, (948, 1937, 1841, 2913), 8),
        ]
        ordered = doclayout._order_blocks_column_coherent(blocks, 2480, 3230)
        self.assertEqual([b.bbox[0] for b in ordered[:5]], [0, 0, 2, 27, 51])
        self.assertEqual([b.bbox[0] for b in ordered[5:]], [891, 923, 942, 948])

    def test_poster_grid_reads_row_major_with_captions_before_tasks(self):
        blocks = []
        q = 0
        for row in range(2):
            for col in range(3):
                x = 340 + col * 760
                y = 550 + row * 1150
                blocks.append(LayoutBlock("image", 0.99, (x, y, x + 720, y + 1010), q))
                q += 1
                blocks.append(
                    LayoutBlock(
                        "vision_footnote",
                        0.99,
                        (x - 5, y + 1020, x + 560, y + 1075),
                        q,
                    )
                )
                q += 1
        # Two task boxes below the grid: task 1 left column, task 2 right column.
        blocks.append(LayoutBlock("vision_footnote", 0.9, (340, 2875, 1040, 3280), q))
        blocks.append(
            LayoutBlock("vision_footnote", 0.9, (1110, 2875, 1810, 3280), q + 1)
        )
        ordered = doclayout._order_blocks_column_coherent(blocks, 2550, 3508)
        imgs = [b for b in ordered if b.label == "image"]
        self.assertEqual(
            [b.bbox[0] for b in imgs], [340, 1100, 1860, 340, 1100, 1860]
        )
        # Each caption directly follows its poster.
        self.assertEqual(ordered[-2].label, "vision_footnote")
        self.assertEqual(ordered[-2].bbox[0], 340)

    def test_overlapping_text_blocks_are_merged(self):
        blocks = [
            LayoutBlock("text", 0.95, (832, 2329, 1684, 2454), 0),
            LayoutBlock("text", 0.96, (836, 2350, 1832, 2626), 1),
            LayoutBlock("text", 0.99, (300, 500, 800, 700), 2),
        ]
        merged = doclayout._merge_overlapping_blocks(blocks)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].bbox, (832, 2329, 1832, 2626))

    def test_stacked_two_line_headings_merge(self):
        blocks = [
            LayoutBlock("paragraph_title", 0.95, (105, 2994, 610, 3051), 0),
            LayoutBlock("paragraph_title", 0.95, (105, 3054, 608, 3109), 1),
            LayoutBlock("text", 0.99, (107, 3111, 610, 3281), 2),
        ]
        merged = doclayout._merge_stacked_headings(blocks)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].bbox, (105, 2994, 610, 3109))

    def test_wide_figure_below_text_columns_stays_after_both_columns(self):
        blocks = [
            LayoutBlock("text", 0.99, (100, 350, 760, 950), 0),
            LayoutBlock("text", 0.99, (105, 1100, 760, 1430), 1),
            LayoutBlock("text", 0.99, (820, 350, 1450, 1130), 2),
            LayoutBlock("text", 0.99, (815, 1200, 1480, 1420), 3),
            LayoutBlock("paragraph_title", 0.95, (1515, 345, 2110, 510), 4),
            LayoutBlock("text", 0.99, (1520, 720, 2170, 1575), 5),
            LayoutBlock("vision_footnote", 0.99, (120, 1555, 970, 1615), 6),
            LayoutBlock("image", 0.99, (128, 1630, 2190, 3060), 7),
        ]
        ordered = doclayout._order_blocks_column_coherent(blocks, 2409, 3438)
        boxes = [b.bbox for b in ordered]
        self.assertEqual(
            boxes,
            [
                (100, 350, 760, 950),
                (105, 1100, 760, 1430),
                (820, 350, 1450, 1130),
                (815, 1200, 1480, 1420),
                (1515, 345, 2110, 510),
                (1520, 720, 2170, 1575),
                (120, 1555, 970, 1615),
                (128, 1630, 2190, 3060),
            ],
        )

    def test_table_rows_cluster_right_aligned_column(self):
        tokens = [
            (20, 20, 80, 40, "A"),
            (150, 20, 380, 40, "first"),
            (20, 70, 80, 90, "B"),
            (220, 70, 380, 90, "second"),
            (20, 120, 80, 140, "C"),
            (250, 120, 380, 140, "third"),
        ]
        rows = ocr_layout._table_rows_from_tokens(tokens)
        self.assertEqual(
            rows,
            [
                ["A", "first"],
                ["B", "second"],
                ["C", "third"],
            ],
        )

    def test_uncovered_text_cluster_recovers_missed_paragraph(self):
        body = [
            LayoutBlock("text", 0.9, (590, 300, 1500, 1300), 0),
            LayoutBlock("text", 0.9, (1550, 300, 2450, 1300), 1),
        ]
        missed = [
            (300 + col * 150, 1800 + row * 50, 420 + col * 150, 1830 + row * 50, "word")
            for row in range(15)
            for col in range(0, 5)
        ]
        recovered = ocr_layout._recover_uncovered_text_blocks(
            body, missed, 2550, 3508, 24.0, []
        )
        self.assertEqual(len(recovered), 3)
        added = [b for b in recovered if b.bbox not in [x.bbox for x in body]]
        self.assertEqual(len(added), 1)
        self.assertEqual(added[0].label, "text")
        self.assertLessEqual(added[0].bbox[0], 305)
        self.assertGreaterEqual(added[0].bbox[1], 1795)
        self.assertGreaterEqual(added[0].bbox[2], 1000)

    def test_uncovered_text_recovers_when_tiny_existing_block_sits_inside(self):
        # A tiny existing block inside a large missed paragraph covers well
        # under 30% of the candidate area and must not suppress recovery.
        body = [
            LayoutBlock("text", 0.9, (400, 1900, 460, 1940), 0),
        ]
        missed = [
            (300 + col * 150, 1800 + row * 50, 420 + col * 150, 1830 + row * 50, "word")
            for row in range(10)
            for col in range(5)
        ]
        recovered = ocr_layout._recover_uncovered_text_blocks(
            body, missed, 2550, 3508, 24.0, []
        )
        self.assertEqual(len(recovered), 2)

    def test_body_ocr_groups_compact_cards_and_skips_non_body_blocks(self):
        dl_blocks = [
            LayoutBlock("image", 0.99, (100, 100, 600, 280), 0),
            LayoutBlock("paragraph_title", 0.95, (100, 290, 600, 340), 1),
            LayoutBlock("text", 0.95, (100, 345, 600, 440), 2),
            LayoutBlock("paragraph_title", 0.95, (100, 445, 600, 495), 3),
            LayoutBlock("text", 0.95, (100, 500, 600, 620), 4),
            LayoutBlock("table", 0.99, (100, 625, 600, 800), 5),
        ]
        blocks = [b.bbox for b in dl_blocks]
        groups = ocr_layout._body_ocr_groups(dl_blocks, blocks, 1200, 2000)
        self.assertEqual(groups, [[0], [1, 2, 3, 4], [5]])

        # Runs shorter than 4 stay separate blocks.
        short = dl_blocks[1:4]
        self.assertEqual(
            ocr_layout._body_ocr_groups(short, [b.bbox for b in short], 1200, 2000),
            [[0], [1], [2]],
        )

    def test_grouped_body_ocr_assigns_lines_back_to_original_blocks(self):
        import json
        import os
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        from ocrmypdf.hocrtransform import BoundingBox, OcrClass, OcrElement

        dl_blocks = [
            LayoutBlock("paragraph_title", 0.95, (100, 100, 500, 150), 0),
            LayoutBlock("text", 0.95, (100, 155, 500, 220), 1),
            LayoutBlock("paragraph_title", 0.95, (100, 225, 500, 275), 2),
            LayoutBlock("text", 0.95, (100, 280, 500, 350), 3),
        ]
        blocks = [b.bbox for b in dl_blocks]
        bgr = np.full((600, 700, 3), 250, np.uint8)
        calls = 0

        def fake_region(pil_image, options, page_number, dpi):
            nonlocal calls
            calls += 1
            specs = [
                (110, 110, 300, 140, "First heading"),
                (110, 165, 420, 205, "First paragraph"),
                (110, 235, 320, 265, "Second heading"),
                (110, 290, 440, 330, "Second paragraph"),
            ]
            children = [
                OcrElement(
                    ocr_class=OcrClass.LINE,
                    bbox=BoundingBox(left=x0, top=y0, right=x1, bottom=y1),
                    text=txt,
                    confidence=0.98,
                )
                for x0, y0, x1, y1, txt in specs
            ]
            tree = OcrElement(
                ocr_class=OcrClass.PAGE,
                bbox=BoundingBox(left=0.0, top=0.0, right=500.0, bottom=400.0),
                dpi=dpi,
                page_number=page_number,
                children=children,
            )
            return tree, "\n".join(s[4] for s in specs)

        with tempfile.TemporaryDirectory() as td:
            old_env = os.environ.get("TEXTBOOK_SCANNER_STRUCTURED_DIR")
            os.environ["TEXTBOOK_SCANNER_STRUCTURED_DIR"] = td
            try:
                with (
                    patch.object(ocr_layout, "_read_page_image", return_value=(bgr, 300.0)),
                    patch.object(
                        ocr_layout,
                        "_detect_layout_plan",
                        return_value=(dl_blocks, blocks, [], 16.0),
                    ),
                    patch.object(
                        ocr_layout,
                        "_crop_region_image",
                        return_value=(np.full((400, 500, 3), 250, np.uint8), 0.0, 0.0),
                    ),
                ):
                    _root, text = ocr_layout._generate_layout_ocr(
                        Path("unused.png"),
                        SimpleNamespace(languages=["deu"]),
                        0,
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected")),
                        run_region=fake_region,
                    )
                self.assertEqual(calls, 1)
                self.assertEqual(len(_root.paragraphs), 4)
                self.assertEqual(
                    text,
                    "First heading\n\nFirst paragraph\n\nSecond heading\n\nSecond paragraph",
                )
                saved = json.loads((Path(td) / "page_000000.json").read_text("utf-8"))
                self.assertEqual(
                    [(item["label"], item["text"]) for item in saved],
                    [
                        ("paragraph_title", "First heading"),
                        ("text", "First paragraph"),
                        ("paragraph_title", "Second heading"),
                        ("text", "Second paragraph"),
                    ],
                )
            finally:
                if old_env is None:
                    os.environ.pop("TEXTBOOK_SCANNER_STRUCTURED_DIR", None)
                else:
                    os.environ["TEXTBOOK_SCANNER_STRUCTURED_DIR"] = old_env

    def test_body_ocr_groups_refuses_to_swallow_sibling_inside_union_bbox(self):
        # Block 5 (image) sits inside the convex union bbox of blocks 0..3 even
        # though it is ordered after them.
        dl_blocks = [
            LayoutBlock("paragraph_title", 0.95, (100, 100, 600, 150), 0),
            LayoutBlock("text", 0.95, (100, 155, 420, 240), 1),
            LayoutBlock("paragraph_title", 0.95, (100, 245, 600, 295), 2),
            LayoutBlock("text", 0.95, (100, 300, 600, 400), 3),
            LayoutBlock("image", 0.99, (460, 160, 580, 235), 4),
        ]
        groups = ocr_layout._body_ocr_groups(
            dl_blocks, [b.bbox for b in dl_blocks], 1200, 2000
        )
        self.assertEqual(groups, [[0], [1], [2], [3], [4]])

    def test_narrow_isolated_crop_reapplies_outside_word_mask(self):
        # An outside neighbor word left of bx0 falls inside the tight re-slice
        # (tight_x0 = words_left - reach) and must stay masked to paper color.
        bgr = np.full((300, 1200, 3), 245, np.uint8)
        bgr[40:60, 105:145] = (10, 10, 10)  # belonging word inside [100, 1190]
        bgr[40:60, 80:99] = (10, 10, 10)  # outside neighbor word left of bx0
        words = [(80, 40, 99, 60), (105, 40, 145, 60)]
        crop, dx, dy = ocr_layout._crop_region_image(
            bgr,
            (100, 30, 1190, 80),
            words,
            20.0,
            dpi=300.0,
            pad=12,
            min_canvas=0,
        )
        tx, ty = int(round(125 - dx)), int(round(50 - dy))
        nx, ny = int(round(90 - dx)), int(round(50 - dy))
        self.assertLess(int(crop[ty, tx, 0]), 50)
        self.assertGreater(int(crop[ny, nx, 0]), 200)

    def test_grouped_body_ocr_wraps_paragraphs_when_mixed_with_ungrouped(self):
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        from ocrmypdf.hocrtransform import BoundingBox, OcrClass, OcrElement

        dl_blocks = [
            LayoutBlock("paragraph_title", 0.95, (100, 100, 500, 150), 0),
            LayoutBlock("text", 0.95, (100, 155, 500, 220), 1),
            LayoutBlock("paragraph_title", 0.95, (100, 225, 500, 275), 2),
            LayoutBlock("text", 0.95, (100, 280, 500, 350), 3),
            LayoutBlock("text", 0.95, (650, 100, 1050, 220), 4),
        ]
        blocks = [b.bbox for b in dl_blocks]
        bgr = np.full((600, 1200, 3), 250, np.uint8)

        def fake_region(pil_image, options, page_number, dpi):
            w, h = pil_image.size
            if w == 500:
                children = [
                    OcrElement(
                        ocr_class=OcrClass.LINE,
                        bbox=BoundingBox(left=110, top=110 + i * 60, right=400, bottom=140 + i * 60),
                        text=f"Grouped {i}",
                        confidence=0.98,
                    )
                    for i in range(4)
                ]
                return (
                    OcrElement(
                        ocr_class=OcrClass.PAGE,
                        bbox=BoundingBox(left=0.0, top=0.0, right=500.0, bottom=400.0),
                        dpi=dpi,
                        page_number=page_number,
                        children=children,
                    ),
                    "grouped",
                )
            para = OcrElement(
                ocr_class=OcrClass.PARAGRAPH,
                bbox=BoundingBox(left=10.0, top=10.0, right=300.0, bottom=80.0),
                children=[
                    OcrElement(
                        ocr_class=OcrClass.LINE,
                        bbox=BoundingBox(left=10.0, top=10.0, right=300.0, bottom=40.0),
                        text="Ungrouped",
                        confidence=0.98,
                    )
                ],
            )
            return (
                OcrElement(
                    ocr_class=OcrClass.PAGE,
                    bbox=BoundingBox(left=0.0, top=0.0, right=400.0, bottom=120.0),
                    dpi=dpi,
                    page_number=page_number,
                    children=[para],
                ),
                "Ungrouped",
            )

        with (
            patch.object(ocr_layout, "_read_page_image", return_value=(bgr, 300.0)),
            patch.object(
                ocr_layout,
                "_detect_layout_plan",
                return_value=(dl_blocks, blocks, [], 16.0),
            ),
            patch.object(
                ocr_layout,
                "_crop_region_image",
                side_effect=[
                    (np.full((400, 500, 3), 250, np.uint8), 0.0, 0.0),
                    (np.full((120, 400, 3), 250, np.uint8), 650.0, 100.0),
                ],
            ),
        ):
            root, _text = ocr_layout._generate_layout_ocr(
                Path("unused.png"),
                SimpleNamespace(languages=["deu"]),
                0,
                lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected")),
                run_region=fake_region,
            )
        # Every block (4 grouped + 1 ungrouped) must be a PARAGRAPH so
        # Fpdf2PdfRenderer renders all text into book.pdf.
        self.assertEqual(len(root.paragraphs), 5)
        rendered_texts = [p.get_text_recursive() for p in root.paragraphs]
        self.assertIn("Grouped 0", " ".join(rendered_texts))
        self.assertIn("Grouped 3", " ".join(rendered_texts))
        self.assertIn("Ungrouped", " ".join(rendered_texts))

    def test_neural_displacement_base_matches_scaled_exactly(self):
        from textbook_scanner.pipeline import smart_dewarp

        gy, gx = np.meshgrid(
            np.linspace(-1.0, 1.0, 31, dtype=np.float32),
            np.linspace(-1.0, 1.0, 45, dtype=np.float32),
            indexing="ij",
        )
        grid = np.stack([gx + 0.03 * np.sin(gy * 3.0), gy + 0.02 * np.cos(gx * 2.0)], axis=-1)
        base = smart_dewarp._neural_displacement_base((300, 220), grid)
        self.assertIsNotNone(base)
        for s in (1.0, 0.75, 0.5, 0.35):
            direct = smart_dewarp._neural_displacement((300, 220), grid, s)
            np.testing.assert_array_equal(direct[0], (base[0] * s).astype(np.float32))
            np.testing.assert_array_equal(direct[1], (base[1] * s).astype(np.float32))

    def test_glare_plan_exits_early_on_clipped_white_page_without_blur(self):
        from unittest.mock import patch
        from textbook_scanner.pipeline import glare

        white = np.full((800, 600, 3), 255, np.uint8)
        with patch.object(glare.cv2, "GaussianBlur", side_effect=AssertionError("should exit early")):
            self.assertIsNone(glare.detect_glare_plan(white))

    def test_order_independent_visual_heading_dedup_keeps_short_titles(self):
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        from ocrmypdf.hocrtransform import BoundingBox, OcrClass, OcrElement

        # doc_title is hoisted BEFORE the image block; "Long Figure Title" must
        # be deduplicated, while short "Map" must be preserved.
        dl_blocks = [
            LayoutBlock("doc_title", 0.95, (120, 120, 420, 170), 0),
            LayoutBlock("doc_title", 0.95, (120, 200, 220, 250), 1),
            LayoutBlock("image", 0.99, (100, 100, 500, 400), 2),
        ]
        blocks = [b.bbox for b in dl_blocks]
        bgr = np.full((600, 700, 3), 250, np.uint8)
        responses = [
            "Long Figure Title",
            "Map",
            "Long Figure Title Map legend text",
        ]

        def fake_region(pil_image, options, page_number, dpi):
            txt = responses.pop(0)
            line = OcrElement(
                ocr_class=OcrClass.LINE,
                bbox=BoundingBox(left=10.0, top=10.0, right=150.0, bottom=40.0),
                text=txt,
                confidence=0.95,
            )
            return (
                OcrElement(
                    ocr_class=OcrClass.PAGE,
                    bbox=BoundingBox(left=0.0, top=0.0, right=200.0, bottom=100.0),
                    dpi=dpi,
                    page_number=page_number,
                    children=[line],
                ),
                txt,
            )

        with (
            patch.object(ocr_layout, "_read_page_image", return_value=(bgr, 300.0)),
            patch.object(
                ocr_layout,
                "_detect_layout_plan",
                return_value=(dl_blocks, blocks, [], 16.0),
            ),
            patch.object(
                ocr_layout,
                "_crop_region_image",
                return_value=(np.full((100, 200, 3), 250, np.uint8), 0.0, 0.0),
            ),
        ):
            _root, text = ocr_layout._generate_layout_ocr(
                Path("unused.png"),
                SimpleNamespace(languages=["deu"]),
                0,
                lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected")),
                run_region=fake_region,
            )
        self.assertEqual(text, "Map\n\nLong Figure Title Map legend text")

    def test_table_spanning_header_does_not_merge_columns(self):
        tokens = [
            (20, 20, 420, 40, "Wide spanning header"),
            (20, 70, 90, 90, "1947"),
            (180, 70, 250, 90, "335,3"),
            (340, 70, 410, 90, "108,2"),
            (20, 120, 90, 140, "1948"),
            (180, 120, 250, 140, "122,7"),
            (340, 120, 410, 140, "113,0"),
        ]
        rows = ocr_layout._table_rows_from_tokens(tokens)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1], ["1947", "335,3", "108,2"])
        self.assertEqual(rows[2], ["1948", "122,7", "113,0"])

    def test_german_am_pipe_separator_preserved_and_table_md_dehyphenated(self):
        from textbook_scanner.pipeline.ocr import _format_table_md
        from textbook_scanner.qa import fix_ocr_pipe_pronoun

        self.assertEqual(
            fix_ocr_pipe_pronoun("Termin | am Montag um 8 Uhr"),
            "Termin | am Montag um 8 Uhr",
        )
        self.assertEqual(
            fix_ocr_pipe_pronoun("| am going home"),
            "I am going home",
        )
        md = _format_table_md([["ﬁle", "Temp−\neratur"], ["oﬃce", "12"]])
        self.assertIn("file", md)
        self.assertIn("Temperatur", md)
        self.assertIn("office", md)

    def test_full_frame_scan_rejects_saturated_tan_desk(self):
        # Portrait frame with saturated tan/beige background (S ~ 90) around a page.
        scene = np.full((1600, 1200, 3), (120, 165, 200), np.uint8)
        cv2.rectangle(scene, (120, 140), (1080, 1460), (248, 248, 248), -1)
        self.assertFalse(_is_full_frame_page_scan(scene))

    def test_tesseract_title_fallback_rescues_empty_rapidocr_title(self):
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        from ocrmypdf.hocrtransform import BoundingBox, OcrClass, OcrElement

        dl_blocks = [
            LayoutBlock("doc_title", 0.95, (40, 40, 400, 100), 0),
            LayoutBlock("text", 0.95, (40, 140, 500, 300), 1),
        ]
        blocks = [b.bbox for b in dl_blocks]
        bgr = np.full((400, 600, 3), 250, np.uint8)
        calls = []

        def fake_region(pil_image, options, page_number, dpi):
            calls.append(len(calls))
            if len(calls) == 1:
                return (
                    OcrElement(
                        ocr_class=OcrClass.PAGE,
                        bbox=BoundingBox(left=0.0, top=0.0, right=400.0, bottom=100.0),
                        dpi=dpi,
                        page_number=page_number,
                        children=[],
                    ),
                    "",
                )
            line = OcrElement(
                ocr_class=OcrClass.LINE,
                bbox=BoundingBox(left=10.0, top=10.0, right=200.0, bottom=40.0),
                text="Body prose",
                confidence=0.98,
            )
            return (
                OcrElement(
                    ocr_class=OcrClass.PAGE,
                    bbox=BoundingBox(left=0.0, top=0.0, right=460.0, bottom=160.0),
                    dpi=dpi,
                    page_number=page_number,
                    children=[line],
                ),
                "Body prose",
            )

        fb_line = OcrElement(
            ocr_class=OcrClass.LINE,
            bbox=BoundingBox(left=10.0, top=10.0, right=220.0, bottom=50.0),
            text="Blockbildung",
            confidence=0.95,
        )
        fb_tree = OcrElement(
            ocr_class=OcrClass.PAGE,
            bbox=BoundingBox(left=0.0, top=0.0, right=400.0, bottom=100.0),
            children=[fb_line],
        )
        with (
            patch.object(ocr_layout, "_read_page_image", return_value=(bgr, 300.0)),
            patch.object(
                ocr_layout,
                "_detect_layout_plan",
                return_value=(dl_blocks, blocks, [], 16.0),
            ),
            patch.object(
                ocr_layout,
                "_crop_region_image",
                return_value=(np.full((100, 400, 3), 250, np.uint8), 0.0, 0.0),
            ),
            patch.object(
                ocr_layout,
                "_tesseract_fallback_title",
                return_value=(fb_tree, "Blockbildung"),
            ) as fb_mock,
        ):
            root, text = ocr_layout._generate_layout_ocr(
                Path("unused.png"),
                SimpleNamespace(languages=["deu"]),
                0,
                lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected")),
                run_region=fake_region,
            )
        fb_mock.assert_called_once()
        self.assertEqual(text, "Blockbildung\n\nBody prose")
        self.assertEqual(len(root.lines), 2)


class HeadingAndBookmarkFixTests(unittest.TestCase):
    def test_heading_plausibility_rejects_ocr_gibberish_but_keeps_titles(self):
        for good in (
            "Die Potsdamer Konferenz",
            "2. Schritt: Kontakte mit Zeitzeugen aufnehmen",
            "a) Der Historiker Wolfram Siemann über die Reichsverfassungskampagne (1985)",
            "M27 Die 1848/49er-Revolution in Sachsen und ihre Folgen",
            "…. und so wird's gemacht:",
            "Δημοκρατία",
            "1. Bildmaterial sammeln und ordnen",
            "17.Juni 1953",
        ):
            self.assertTrue(_clean_heading_text(good), good)
        for bad in (
            "1. Art und Inhalt des Textes klären C+all",
            "sein: 1. Fragen zum Text Ltat",
            "ten. 3 Informationen vergleichen und überprüfen L -f-oatdie sie se",
            "1. Quellensammlung anleaen",
            "TueeBdueee",
            "Fallbeispiel - Held oder Tyrann? . Crundriss der deutschen",
            "20 ich vierzig und in der Gewail ues roues.",
            "7Die 1848/49er-Revolution",
        ):
            self.assertEqual(_clean_heading_text(bad), "", bad)
        self.assertEqual(_clean_heading_text("Der ▶ 17. Juni 1953"), "Der 17. Juni 1953")

    def test_banner_header_becomes_bookmark_but_top_right_folio_does_not(self):
        structured = [
            [
                {
                    "label": "header",
                    "text": "Methode: Historische Quelleninterpretation",
                    "bbox": [88, 219, 1599, 316],
                    "page_size": [1700, 2400],
                    "confidence": 0.996,
                },
                {
                    "label": "header",
                    "text": "1000 v. Chr.",
                    "bbox": [1250, 200, 1450, 260],
                    "page_size": [1700, 2400],
                    "confidence": 0.99,
                },
                {
                    "label": "doc_title",
                    "text": "Titel",
                    "bbox": [150, 400, 1500, 500],
                    "page_size": [1700, 2400],
                },
            ]
        ]
        self.assertTrue(_header_is_page_title(structured[0][0]))
        self.assertFalse(_header_is_page_title(structured[0][1]))
        titles = [t for _, _, t in _extract_pdf_bookmarks(structured)]
        self.assertEqual(
            titles, ["Methode: Historische Quelleninterpretation", "Titel"]
        )

    def test_banner_headers_are_kept_in_markdown_unless_repeated(self):
        def page(idx, header):
            return [
                {
                    "label": "header",
                    "text": header,
                    "bbox": [80, 20, 900, 70],
                    "page_size": [1000, 1500],
                },
                {
                    "label": "doc_title",
                    "text": f"Kapitel {idx}",
                    "bbox": [100, 200, 900, 260],
                    "page_size": [1000, 1500],
                },
            ]

        structured = [
            page(1, "Running Book Title"),
            page(2, "Running Book Title"),
            page(3, "Running Book Title"),
        ]
        structured[1].append(
            {
                "label": "header",
                "text": "Methode: Arbeit mit Karten",
                "bbox": [80, 20, 700, 70],
                "page_size": [1000, 1500],
            }
        )
        md = _build_structured_markdown(
            "Book",
            structured,
            ["", "", ""],
            [{"page_no": 1}, {"page_no": 2}, {"page_no": 3}],
            None,
        )
        self.assertNotIn("Running Book Title", md)
        self.assertIn("### Methode: Arbeit mit Karten", md)


class ScanFrameAndDehyphenationTests(unittest.TestCase):
    def test_portrait_page_scan_is_kept_full_frame_but_camera_scene_is_not(self):
        page = np.full((1600, 1200, 3), 248, np.uint8)
        cv2.putText(
            page, "Seite 12", (80, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 2
        )
        self.assertTrue(_is_full_frame_page_scan(page))

        scene = np.full((1600, 1200, 3), (120, 140, 160), np.uint8)
        cv2.rectangle(scene, (90, 90), (1110, 1510), (245, 245, 245), -1)
        self.assertFalse(_is_full_frame_page_scan(scene))

        self.assertFalse(_is_full_frame_page_scan(np.full((900, 1400, 3), 248, np.uint8)))

    def test_dehyphenation_joins_across_block_breaks_but_not_page_breaks(self):
        self.assertEqual(dehyphenate_text("wer-\n\nden musste"), "werden musste")
        self.assertEqual(dehyphenate_text("wer-\n\n\nden musste"), "werden musste")
        self.assertEqual(dehyphenate_text("Eu-\n\f\nropa"), "Eu-\n\f\nropa")

    def test_find_page_boundary_skips_legacy_quad_when_curved(self):
        from unittest.mock import patch

        from textbook_scanner.pipeline import page_geometry
        from textbook_scanner.pipeline.page_boundary import BoundaryCurves

        top = np.array([[100, 100], [500, 130], [900, 100]], dtype=np.float32)
        right = np.array([[900, 100], [900, 1300]], dtype=np.float32)
        bottom = np.array([[900, 1300], [500, 1270], [100, 1300]], dtype=np.float32)
        left = np.array([[100, 1300], [100, 100]], dtype=np.float32)
        quad = np.array(
            [[100, 100], [900, 100], [900, 1300], [100, 1300]], dtype=np.float32
        )
        curved = BoundaryCurves(quad=quad, top=top, right=right, bottom=bottom, left=left)
        dummy = np.full((1400, 1000, 3), 240, np.uint8)
        with (
            patch.object(page_geometry, "detect_single_boundary", return_value=curved),
            patch.object(
                page_geometry,
                "find_page_quad",
                side_effect=AssertionError("should skip legacy quad on curved page"),
            ),
        ):
            self.assertIs(page_geometry.find_page_boundary(dummy), curved)

    def test_make_thumb_in_place_and_icc_safe_fallback(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from PIL import Image

        from textbook_scanner.pipeline import import_images

        img = Image.new("RGB", (600, 800), (240, 240, 240))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "thumb.jpg"
            with patch.object(
                img, "copy", side_effect=AssertionError("in_place must not copy")
            ):
                import_images.make_thumb_from_image(img, out, in_place=True)
            self.assertTrue(out.is_file())
        # Empty and corrupt ICC profiles return the original image safely.
        self.assertIs(import_images._convert_icc_to_srgb(img, None), img)
        self.assertIs(import_images._convert_icc_to_srgb(img, b"not-an-icc"), img)


if __name__ == "__main__":
    unittest.main()
