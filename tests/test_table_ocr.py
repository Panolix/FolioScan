"""Tests for SLANet-plus ONNX table structure recognition and token assignment."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from textbook_scanner import models, settings
from textbook_scanner.pipeline import table_ocr


class TableOcrTests(unittest.TestCase):
    def test_parse_structure_tokens_handles_colspan_and_rowspan(self):
        tokens = [
            "<tr>",
            "<td",
            ' colspan="2"',
            ">",
            "</td>",
            "<td></td>",
            "</tr>",
            "<tr>",
            "<td",
            ' rowspan="2"',
            ">",
            "</td>",
            "<td></td>",
            "<td></td>",
            "</tr>",
            "<tr>",
            "<td></td>",
            "<td></td>",
            "</tr>",
        ]
        boxes = [
            (0, 0, 200, 40),
            (200, 0, 300, 40),
            (0, 40, 100, 120),
            (100, 40, 200, 80),
            (200, 40, 300, 80),
            (100, 80, 200, 120),
            (200, 80, 300, 120),
        ]
        struct = table_ocr._parse_structure_tokens(tokens, boxes)
        self.assertIsNotNone(struct)
        self.assertEqual((struct.n_rows, struct.n_cols), (3, 3))
        self.assertEqual([(c.row, c.col, c.rowspan, c.colspan) for c in struct.cells], [
            (0, 0, 1, 2),
            (0, 2, 1, 1),
            (1, 0, 2, 1),
            (1, 1, 1, 1),
            (1, 2, 1, 1),
            (2, 1, 1, 1),
            (2, 2, 1, 1),
        ])

    def test_parse_structure_rejects_single_row_or_column(self):
        self.assertIsNone(table_ocr._parse_structure_tokens(["<tr>", "<td></td>", "<td></td>", "</tr>"], []))
        self.assertIsNone(
            table_ocr._parse_structure_tokens(["<tr>", "<td></td>", "</tr>", "<tr>", "<td></td>", "</tr>"], [])
        )

    def test_assign_tokens_to_table_grid_orders_multiline_cells(self):
        struct = table_ocr.TableStructure(
            n_rows=2,
            n_cols=2,
            cells=[
                table_ocr.TableCell(0, 0, 1, 1, (0, 0, 120, 40)),
                table_ocr.TableCell(0, 1, 1, 1, (120, 0, 260, 40)),
                table_ocr.TableCell(1, 0, 1, 1, (0, 40, 120, 100)),
                table_ocr.TableCell(1, 1, 1, 1, (120, 40, 260, 100)),
            ],
        )
        tokens = [
            (10, 10, 50, 30, "Jahr"),
            (130, 10, 210, 30, "Export"),
            (10, 50, 60, 70, "1947"),
            (130, 50, 180, 68, "erste"),
            (190, 50, 240, 68, "Zeile"),
            (130, 75, 190, 93, "zweite"),
        ]
        grid = table_ocr.assign_tokens_to_table_grid(struct, tokens)
        self.assertEqual(grid, [["Jahr", "Export"], ["1947", "erste Zeile zweite"]])

    def test_manifest_pins_slanet_plus_model(self):
        entry = next(
            (e for e in models.manifest()["files"] if e["folder"] == "table" and e["name"] == "slanet-plus.onnx"),
            None,
        )
        self.assertIsNotNone(entry)
        self.assertEqual(
            entry["sha256"],
            "d57a942af6a2f57d6a4a0372573c696a2379bf5857c45e2ac69993f3b334514b",
        )

    @unittest.skipUnless(table_ocr.is_available(), "slanet-plus.onnx not present locally")
    def test_real_model_verifies_and_detects_simple_grid(self):
        entry = next(e for e in models.manifest()["files"] if e["name"] == "slanet-plus.onnx")
        self.assertTrue(models.verify(settings.TABLE_DIR / "slanet-plus.onnx", entry["sha256"]))
        img = np.full((300, 420, 3), 250, np.uint8)
        for y in (40, 100, 160, 220, 270):
            cv2.line(img, (20, y), (400, y), (40, 40, 40), 2)
        for x in (20, 150, 280, 400):
            cv2.line(img, (x, 40), (x, 270), (40, 40, 40), 2)
        struct = table_ocr.recognize_table_structure(img)
        self.assertIsNotNone(struct)
        self.assertGreaterEqual(struct.n_rows, 3)
        self.assertGreaterEqual(struct.n_cols, 3)


if __name__ == "__main__":
    unittest.main()
