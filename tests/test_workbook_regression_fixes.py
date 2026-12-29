from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from textbook_scanner import backups, db, provenance, settings
from textbook_scanner.jobs import JobContext
from textbook_scanner.main import app
from textbook_scanner.pipeline import (
    glare as glare_mod,
)
from textbook_scanner.pipeline import (
    import_images,
    page_boundary,
    page_geometry,
    preprocess,
    spread,
)


def _isolate(root: Path):
    return patch.multiple(
        settings,
        DATA_DIR=root / "data",
        PROJECTS_DIR=root / "projects",
        DB_PATH=root / "data" / "app.db",
    )


def _synthetic_red_cover_on_wood() -> np.ndarray:
    """Create a portrait red cover with dark lower graphic on a lit wood desk."""
    h, w = 800, 1200
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Wood desk with strong horizontal illumination gradient (L differs left vs right).
    shade = 0.72 + 0.28 * (xx / w)
    desk = np.stack(
        [
            115.0 * shade,
            152.0 * shade,
            188.0 * shade,
        ],
        axis=-1,
    )
    img = np.clip(desk, 0, 255).astype(np.uint8)
    # Realistic soft cast shadow just outside the cover (blurred well past the edge).
    cv2.rectangle(img, (340, 12), (835, 795), (90, 118, 145), -1)
    img = cv2.GaussianBlur(img, (61, 61), 0)
    # Sharp portrait red book cover (x=370..810, y=15..785).
    cv2.rectangle(img, (370, 15), (810, 785), (30, 35, 225), -1)
    # Dark artwork near bottom that punches holes in bright-paper masks.
    cv2.rectangle(img, (370, 560), (810, 785), (25, 25, 25), -1)
    cv2.circle(img, (630, 520), 120, (230, 230, 230), -1)
    cv2.putText(
        img,
        "Workbook 1",
        (430, 260),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.7,
        (250, 250, 250),
        5,
        cv2.LINE_AA,
    )
    return img


class CoverAndSpreadRegressionTests(unittest.TestCase):
    def test_boundary_fits_single_cover_rejects_desk_grab_and_orientation_flip(self):
        frame = (5152, 7728, 3)
        cover_quad = np.array(
            [[2240, 20], [5820, 20], [5900, 4960], [2280, 4960]], dtype=np.float32
        )
        desk_quad = np.array(
            [[450, 70], [7520, 70], [6960, 5040], [360, 5070]], dtype=np.float32
        )
        # Desk-sized landscape boundary must be rejected both with and without cover_quad.
        self.assertFalse(
            import_images._boundary_fits_single_cover(desk_quad, cover_quad, frame)
        )
        self.assertFalse(
            import_images._boundary_fits_single_cover(desk_quad, None, frame)
        )
        # Tightly matching portrait boundary must be accepted.
        tight_quad = np.array(
            [[2260, 25], [5840, 25], [5880, 4950], [2290, 4950]], dtype=np.float32
        )
        self.assertTrue(
            import_images._boundary_fits_single_cover(tight_quad, cover_quad, frame)
        )

    def test_refine_cover_quad_edges_snaps_loose_quad_to_colored_cover(self):
        img = _synthetic_red_cover_on_wood()
        loose_quad = np.array(
            [[250, 0], [920, 0], [920, 799], [250, 799]], dtype=np.float32
        )
        refined = spread._refine_cover_quad_edges(img, loose_quad)
        left_x = float(0.5 * (refined[0, 0] + refined[3, 0]))
        right_x = float(0.5 * (refined[1, 0] + refined[2, 0]))
        self.assertLess(abs(left_x - 370.0), 12.0)
        self.assertLess(abs(right_x - 810.0), 12.0)

    def test_gutter_prefers_persistent_near_spine_over_far_drawing_border(self):
        h, w = 800, 1200
        scene = np.full((h, w, 3), (120, 145, 175), dtype=np.uint8)
        # White open spread x=55..1173 (outer midpoint = 614, book width = 1118).
        cv2.rectangle(scene, (55, 18), (1173, 782), (242, 242, 242), -1)
        # Real physical spine crease slightly off midpoint at x=636 (+2.0% of width).
        cv2.line(scene, (636, 18), (636, 782), (200, 200, 200), 3)
        # Strong crisp vertical drawing border inside the right page at x=698 (+7.5% of width),
        # covering ~85% of height (like the tent box in page_0011.JPG).
        cv2.line(scene, (698, 60), (698, 720), (45, 45, 45), 3)
        # Small header marks on each page.
        cv2.rectangle(scene, (100, 40), (300, 62), (90, 90, 90), -1)
        cv2.rectangle(scene, (660, 40), (860, 62), (90, 90, 90), -1)

        boundaries = page_boundary.detect_spread_boundaries(scene)
        self.assertIsNotNone(boundaries)
        left, right = boundaries
        cut_x = float(np.median(left.right[:, 0]))
        self.assertLess(abs(cut_x - 636.0), 15.0)
        self.assertLess(cut_x, 665.0)


class GlareOverrideAndThresholdTests(unittest.TestCase):
    def test_glare_override_api_reset_batch_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with _isolate(root):
                settings.ensure_dirs()
                db.init_db()
                cam = root / "cam"
                cam.mkdir()
                src = cam / "p1.jpg"
                img = np.full((600, 450, 3), 240, np.uint8)
                cv2.imwrite(str(src), img)
                pid = db.create_project("Glare UX", "", str(cam))
                db.add_page(
                    pid,
                    1,
                    "p1.jpg",
                    str(src),
                    450,
                    600,
                    "",
                    status="preprocessed",
                    flags="single_page,glare_detected",
                )
                db.add_page(
                    pid,
                    2,
                    "p2.jpg",
                    str(src),
                    450,
                    600,
                    "",
                    status="preprocessed",
                    flags="single_page,glare_detected,glare_reduced",
                )
                db.add_page(
                    pid,
                    3,
                    "p3.jpg",
                    str(src),
                    450,
                    600,
                    "",
                    status="preprocessed",
                    flags="single_page",
                )
                project = db.get_project(pid)
                p1 = db.get_page(pid, 1)
                fp_inherit = provenance.prep_key(project, p1)

                with TestClient(app) as client:
                    info = client.get(f"/api/projects/{pid}/pages/1").json()
                    self.assertEqual(info["glare"], "inherit")
                    self.assertFalse(info["book_glare_reduction"])

                    # Set per-page glare override to "on", then back to "inherit"
                    r = client.post(
                        f"/api/projects/{pid}/pages/1", json={"glare": "on"}
                    )
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.json()["glare"], "on")
                    p1_on = db.get_page(pid, 1)
                    self.assertNotEqual(
                        fp_inherit, provenance.prep_key(project, p1_on)
                    )
                    r = client.post(
                        f"/api/projects/{pid}/pages/1", json={"glare": "inherit"}
                    )
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.json()["glare"], "inherit")

                    # Batch endpoint enables glare_override on unreduced glare-flagged pages only
                    r = client.post(
                        f"/api/projects/{pid}/pages/reduce-glare-flagged"
                    )
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.json()["updated_count"], 1)
                    self.assertEqual(db.get_page(pid, 1)["glare_override"], "on")
                    self.assertEqual(db.get_page(pid, 2)["glare_override"], "inherit")
                    self.assertEqual(db.get_page(pid, 3)["glare_override"], "inherit")

                    # Reset clears glare_override back to "inherit"
                    r = client.post(
                        f"/api/projects/{pid}/pages/1", json={"reset": True}
                    )
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.json()["glare"], "inherit")

                # Backup validator rejects invalid glare_override values
                self.assertIn("glare_override", db.ALLOWED_PAGE_COLUMNS)
                bad_page = {
                    "page_no": 1,
                    "source_name": "p1.jpg",
                    "source_path": "source/p1.jpg",
                    "original_hash": "",
                    "rotation_override": 0,
                    "side": "single",
                    "glare_override": "invalid_value",
                }
                with self.assertRaisesRegex(ValueError, "glare"):
                    backups._validate_backup_contract(
                        dict(project), [bad_page], {}, set()
                    )

    def test_glare_override_controls_preprocess_deveiling(self):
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
        el = (((xx - w // 2) / 220.0) ** 2 + ((yy - h // 2) / 180.0) ** 2) <= 1.0
        veiled = page.astype(np.float32)
        veiled[el] = veiled[el] * 0.28 + 255.0 * 0.72
        glared = np.clip(veiled, 0, 255).astype(np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with _isolate(root):
                settings.ensure_dirs()
                db.init_db()
                cam = root / "cam"
                cam.mkdir()
                src = cam / "p1.jpg"
                cv2.imwrite(str(src), glared, [cv2.IMWRITE_JPEG_QUALITY, 95])
                pid = db.create_project("Glare PerPage", "", str(cam))
                db.update_project(pid, glare_reduction=0, smart_dewarp=0, level_lighting=0)
                page_id = db.add_page(
                    pid,
                    1,
                    "p1.jpg",
                    str(src),
                    w,
                    h,
                    "",
                    status="imported",
                    flags="single_page",
                )
                db.update_page(page_id, glare_override="on")
                ctx = JobContext(
                    job_id="test-glare-on",
                    log_path=root / "glare_on.log",
                    project=db.get_project(pid),
                )
                preprocess.reprocess_page(pid, 1, ctx)
                updated = db.get_page(pid, 1)
                self.assertIn("glare_reduced", updated["flags"])

                # Now flip book glare ON, per-page override OFF -> must NOT reduce glare.
                db.update_project(pid, glare_reduction=1)
                db.update_page(updated["id"], glare_override="off", prep_revision="")
                ctx_off = JobContext(
                    job_id="test-glare-off",
                    log_path=root / "glare_off.log",
                    project=db.get_project(pid),
                )
                preprocess.reprocess_page(pid, 1, ctx_off)
                updated_off = db.get_page(pid, 1)
                self.assertNotIn("glare_reduced", updated_off["flags"])

    def test_tiny_clipped_specks_do_not_trigger_glare_clipped(self):
        h, w = 800, 1000
        page = np.full((h, w, 3), 244, dtype=np.uint8)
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
        el = (((xx - w // 2) / 210.0) ** 2 + ((yy - h // 2) / 170.0) ** 2) <= 1.0
        # Add recoverable veil (stays below 250 clip threshold) plus a tiny ~0.19%
        # clipped speck (below 0.4% blob / 0.8% total).
        speck = (((xx - w // 2) / 22.0) ** 2 + ((yy - h // 2) / 22.0) ** 2) <= 1.0
        veiled = page.astype(np.float32)
        veiled[el] = veiled[el] * 0.55 + 255.0 * 0.45
        veiled[speck] = 255.0
        img = np.clip(veiled, 0, 255).astype(np.uint8)

        plan = glare_mod.detect_glare_plan(img)
        self.assertIsNotNone(plan)
        self.assertFalse(plan["has_clipped"])

    def test_reblur_acutance_separates_sharp_and_defocused_pages(self):
        page = np.full((1200, 900, 3), 240, np.uint8)
        for i in range(18):
            cv2.putText(
                page,
                "The quick brown fox jumps over 0123456789",
                (60, 100 + i * 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (20, 20, 20),
                2,
                cv2.LINE_AA,
            )
        sharp = page_geometry.measure_page_quality(page, "auto")
        self.assertFalse(sharp["blurry"])
        self.assertGreaterEqual(sharp["acutance"], page_geometry.ACUTANCE_MIN)

        blurred = cv2.GaussianBlur(page, (0, 0), 3.0)
        soft = page_geometry.measure_page_quality(blurred, "auto")
        self.assertTrue(soft["blurry"])
        self.assertLess(soft["acutance"], page_geometry.ACUTANCE_MIN)


if __name__ == "__main__":
    unittest.main()
