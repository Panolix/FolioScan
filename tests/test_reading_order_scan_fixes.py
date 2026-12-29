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


if __name__ == "__main__":
    unittest.main()
