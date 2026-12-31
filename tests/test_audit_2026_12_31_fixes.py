"""Regression tests for verified 2026-12-31 audit fixes."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from folioscan import db, maintenance, settings, vault
from folioscan.jobs import JobManager, ProjectBusy
from folioscan.main import app
from folioscan.pipeline import dewarp, doclayout, smart_dewarp, syntheticdoc
from folioscan.pipeline.doclayout import LayoutBlock


def _ref_interpolate_grid(grid: np.ndarray, width: int, height: int) -> np.ndarray:
    rows = np.linspace(0, grid.shape[0] - 1, height, dtype=np.float32)
    cols = np.linspace(0, grid.shape[1] - 1, width, dtype=np.float32)
    top = np.minimum(rows.astype(int), grid.shape[0] - 2)
    left = np.minimum(cols.astype(int), grid.shape[1] - 2)
    y = (rows - top).astype(np.float32)[:, None, None]
    x = (cols - left).astype(np.float32)[None, :, None]
    vertical = grid[top] * (1 - y) + grid[top + 1] * y
    return vertical[:, left] * (1 - x) + vertical[:, left + 1] * x


class Audit20261231Tests(unittest.TestCase):
    def test_interpolate_grid_row_strip_is_bit_exact_and_neutral(self):
        rng = np.random.default_rng(7)
        grid = rng.uniform(-1.0, 1.0, size=(45, 31, 2)).astype(np.float32)
        for w, h in ((311, 513), (640, 768), (1200, 1600)):
            with self.subTest(size=(w, h)):
                got = dewarp._interpolate_grid(grid, w, h)
                expected = _ref_interpolate_grid(grid, w, h)
                self.assertTrue(np.array_equal(got, expected))

        # Neutral identity grid remains identity.
        gh, gw = 12, 9
        neutral = np.empty((gh, gw, 2), dtype=np.float32)
        neutral[..., 0] = np.linspace(-1.0, 1.0, gw, dtype=np.float32)[None, :]
        neutral[..., 1] = np.linspace(-1.0, 1.0, gh, dtype=np.float32)[:, None]
        out = dewarp._interpolate_grid(neutral, 200, 600)
        np.testing.assert_allclose(
            out[..., 0],
            np.broadcast_to(np.linspace(-1.0, 1.0, 200, dtype=np.float32)[None, :], (600, 200)),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            out[..., 1],
            np.broadcast_to(np.linspace(-1.0, 1.0, 600, dtype=np.float32)[:, None], (600, 200)),
            atol=1e-6,
        )

    def test_b1_neural_dewarp_native_guard_uses_sample_scale(self):
        # Verify neural_dewarp_page itself passes a downsampled/rescaled
        # displacement field (matching sample coordinates) to
        # graphic_integrity_violation during its native-resolution check.
        native = np.full((2400, 1800, 3), 240, dtype=np.uint8)
        sample = smart_dewarp.analysis_image(native)
        sh, sw = sample.shape[:2]
        ih, iw = native.shape[:2]
        self.assertGreater(iw, sw)

        chain = {
            "xs": np.linspace(10.0, sw - 11.0, 40),
            "ys": np.full(40, sh * 0.8),
            "length": float(sw - 21.0),
            "rms": 0.0,
            "angle": 0.0,
        }
        gh, gw = 45, 31
        xs = np.linspace(-1.0, 1.0, gw, dtype=np.float32)[None, :]
        ys = np.linspace(-1.0, 1.0, gh, dtype=np.float32)[:, None]
        grid = np.empty((gh, gw, 2), dtype=np.float32)
        grid[..., 0] = xs
        grid[..., 1] = ys
        fake_lines = [
            smart_dewarp.TextLine(
                np.linspace(10, sw - 10, 10),
                np.full(10, float(100 + i * 80)),
                np.array([0.0, 0.0, 0.0, float(100 + i * 80)]),
                0.8,
                (100 + i * 80) / sh,
                2.0,
                0.1,
            )
            for i in range(6)
        ]
        after_lines = [
            smart_dewarp.TextLine(
                np.linspace(10, sw - 10, 10),
                np.full(10, float(100 + i * 80)),
                np.array([0.0, 0.0, 0.0, float(100 + i * 80)]),
                0.8,
                (100 + i * 80) / sh,
                0.1,
                0.05,
            )
            for i in range(6)
        ]
        seen_shapes: list[tuple[int, int]] = []

        def spy_guard(chains, displacement, strength, **kwargs):
            seen_shapes.append(displacement[0].shape)
            return None

        good_read = smart_dewarp.Readability(95.0, 300, frozenset(f"w{i}" for i in range(30)), "rapidocr")
        with (
            patch.object(smart_dewarp, "_text_lines_from_ink", return_value=fake_lines),
            patch.object(smart_dewarp, "text_lines", return_value=after_lines),
            patch.object(smart_dewarp, "inclusive_text_lines", return_value=fake_lines),
            patch.object(smart_dewarp, "detect_straight_chains", return_value=[chain]),
            patch.object(smart_dewarp, "graphic_integrity_violation", side_effect=spy_guard),
            patch.object(smart_dewarp, "_neural_displacement_base", side_effect=[
                (np.zeros((sh, sw), np.float64), np.zeros((sh, sw), np.float64)),
                (np.zeros((ih, iw), np.float64), np.zeros((ih, iw), np.float64)),
            ]),
        ):
            res = smart_dewarp.neural_dewarp_page(
                native,
                scorer=lambda _img, _lang: good_read,
                grid=grid,
                force=True,
            )
        self.assertEqual(res.status, "accepted")
        # Both analysis-scale trials and native-resolution guard ran in sample coords.
        self.assertGreaterEqual(len(seen_shapes), 5)
        self.assertTrue(all(shape == (sh, sw) for shape in seen_shapes), seen_shapes)

    def test_b6_save_settings_preserves_lighting_strength_when_omitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = settings.snapshot_paths()
            try:
                settings.PROJECTS_DIR = root / "projects"
                settings.DB_PATH = root / "app.db"
                settings.DATA_DIR = root / "data"
                db.init_db()
                pid = db.create_project("Test Book", "", "")
                db.update_project(pid, level_lighting=1, lighting_strength=90)
                client = TestClient(app)
                resp = client.post(
                    f"/projects/{pid}/settings",
                    data={
                        "title": "Test Book",
                        "page_size": "a4",
                        "dpi": "300",
                        "ocr_engine": "auto",
                        "ocr_language": "deu",
                        # level_lighting unchecked -> browser omits lighting_strength
                    },
                    follow_redirects=False,
                )
                self.assertEqual(resp.status_code, 303)
                updated = db.get_project(pid)
                self.assertEqual(updated["level_lighting"], 0)
                self.assertEqual(updated["lighting_strength"], 90)
            finally:
                settings.restore_paths(snap)

    def test_b8_restore_guard_blocks_vault_switch_not_edits(self):
        mgr = JobManager()
        with patch.object(db, "has_active_job", return_value=False):
            with mgr.restore_guard():
                self.assertTrue(mgr.busy())
                self.assertTrue(mgr.has_active_workers())
                # Unrelated edits remain allowed during restore.
                with mgr.edit(123):
                    pass
                with self.assertRaises(ProjectBusy):
                    with mgr.vault_switch():
                        pass
            self.assertFalse(mgr.has_active_workers())

    def test_b11_doc_title_does_not_cross_spread_halves(self):
        blocks = [
            LayoutBlock("doc_title", 0.99, (90, 90, 600, 150), 0),
            LayoutBlock("text", 0.99, (90, 200, 900, 900), 1),
            LayoutBlock("doc_title", 0.99, (1300, 90, 1900, 150), 2),
            LayoutBlock("text", 0.99, (1300, 200, 2100, 900), 3),
        ]
        ordered = doclayout._order_blocks_column_coherent(blocks, 2400, 1700)
        self.assertEqual([b.query_idx for b in ordered], [0, 1, 2, 3])

        # Single-page doc_title still hoists before body text.
        single = [
            LayoutBlock("text", 0.99, (90, 200, 800, 900), 0),
            LayoutBlock("doc_title", 0.99, (200, 90, 700, 150), 1),
        ]
        ordered_single = doclayout._order_blocks_column_coherent(single, 1200, 1600)
        self.assertEqual([b.query_idx for b in ordered_single], [1, 0])

    def test_b12_disk_free_gb_follows_projects_dir_dynamically(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = settings.snapshot_paths()
            try:
                settings.PROJECTS_DIR = root / "projects"
                settings.PROJECTS_DIR.mkdir()
                with patch.object(shutil, "disk_usage") as usage:
                    usage.return_value = shutil._ntuple_diskusage(10**10, 0, 5 * 1024**3)
                    self.assertEqual(settings.disk_free_gb(), 5.0)
                    self.assertEqual(Path(usage.call_args.args[0]), settings.PROJECTS_DIR)
            finally:
                settings.restore_paths(snap)

    def test_cross_os_rebase_value(self):
        new_root = Path("/tmp/new-vault/projects/book-1")
        # Windows path rebased on any OS
        win_old = Path(r"C:\Users\alice\FolioVault\projects\book-1")
        win_val = r"C:\Users\alice\FolioVault\projects\book-1\work\page_0001.jpg"
        got_win = db._rebase_value(win_val, [(win_old, new_root)])
        self.assertEqual(got_win, str(new_root / "work" / "page_0001.jpg"))

        # Case-insensitive Windows drive/folder matching even when evaluated on POSIX.
        win_ci_val = r"c:\users\ALICE\FolioVault\projects\book-1\work\page_0001.jpg"
        got_win_ci = db._rebase_value(win_ci_val, [(win_old, new_root)])
        self.assertEqual(got_win_ci, str(new_root / "work" / "page_0001.jpg"))

        # POSIX path rebased on any OS
        pos_old = Path("/Users/alice/FolioVault/projects/book-1")
        pos_val = "/Users/alice/FolioVault/projects/book-1/work/page_0001.jpg"
        got_pos = db._rebase_value(pos_val, [(pos_old, new_root)])
        self.assertEqual(got_pos, str(new_root / "work" / "page_0001.jpg"))

    def test_vault_copy_tree_skips_orphaned_deleting_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "dst"
            (src / "good-book").mkdir(parents=True)
            (src / "good-book" / "file.txt").write_text("ok", encoding="utf-8")
            (src / ".deleting-old-12345678").mkdir(parents=True)
            (src / ".deleting-old-12345678" / "junk.bin").write_bytes(b"junk")
            vault._copy_tree(src, dst)
            self.assertTrue((dst / "good-book" / "file.txt").is_file())
            self.assertFalse((dst / ".deleting-old-12345678").exists())

    def test_vault_setup_gate_and_same_origin_set_security_headers(self):
        client = TestClient(app)
        with patch.object(settings, "needs_vault_setup", return_value=True):
            r_get = client.get("/", follow_redirects=False)
            self.assertEqual(r_get.status_code, 303)
            self.assertEqual(r_get.headers.get("x-frame-options"), "DENY")
            self.assertEqual(r_get.headers.get("x-content-type-options"), "nosniff")
            r_post = client.post("/settings", follow_redirects=False)
            self.assertEqual(r_post.status_code, 409)
            self.assertEqual(r_post.headers.get("x-frame-options"), "DENY")
            self.assertEqual(r_post.headers.get("x-content-type-options"), "nosniff")
        with patch.object(settings, "needs_vault_setup", return_value=False):
            r_xorigin = client.post(
                "/settings",
                headers={"Origin": "https://evil.example"},
                follow_redirects=False,
            )
            self.assertEqual(r_xorigin.status_code, 403)
            self.assertEqual(r_xorigin.headers.get("x-frame-options"), "DENY")
            self.assertEqual(r_xorigin.headers.get("x-content-type-options"), "nosniff")
            r_fetch = client.post(
                "/settings",
                headers={"Sec-Fetch-Site": "cross-site"},
                follow_redirects=False,
            )
            self.assertEqual(r_fetch.status_code, 403)
            self.assertEqual(r_fetch.headers.get("x-frame-options"), "DENY")
            self.assertEqual(r_fetch.headers.get("x-content-type-options"), "nosniff")

    def test_maintenance_and_manifest_preserve_glare_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work" / "page_0001_abc.jpg"
            work.parent.mkdir(parents=True)
            work.write_bytes(b"img")
            glare = work.with_suffix(".glare.json")
            glare.write_text("{}", encoding="utf-8")
            _root, refs = maintenance.referenced_paths(
                {"root_dir": str(root), "original_catalog": "[]"},
                [{"work_path": str(work), "source_path": ""}],
            )
            self.assertIn(glare.resolve(), refs)
            # Also confirm provenance.save_manifest() hashes .glare.json
            src_prov = (Path(settings.PACKAGE_DIR) / "provenance.py").read_text(encoding="utf-8")
            self.assertIn('sidecars.add(work.with_suffix(".glare.json"))', src_prov)

    def test_backup_export_and_restore_round_trip_preserves_glare_sidecar(self):
        from folioscan.backups import export_project, restore_project

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = settings.snapshot_paths()
            try:
                settings.PROJECTS_DIR = root / "projects"
                settings.DB_PATH = root / "app.db"
                settings.DATA_DIR = root / "data"
                db.init_db()
                pid = db.create_project("Glare Book", "", "")
                project = db.get_project(pid)
                book_root = Path(project["root_dir"])
                src_img = book_root / "source" / "page_0001.jpg"
                work_img = book_root / "work" / "page_0001_abc.jpg"
                src_img.parent.mkdir(parents=True, exist_ok=True)
                work_img.parent.mkdir(parents=True, exist_ok=True)
                src_img.write_bytes(b"\xff\xd8\xff\xe0source")
                work_img.write_bytes(b"\xff\xd8\xff\xe0work")
                glare_path = work_img.with_suffix(".glare.json")
                glare_payload = '{"glare_bbox_norm": [0.1, 0.2, 0.5, 0.6]}'
                glare_path.write_text(glare_payload, encoding="utf-8")
                db.add_page(
                    pid,
                    1,
                    "page_0001.jpg",
                    str(src_img),
                    100,
                    100,
                    "",
                    status="preprocessed",
                    flags="glare_detected",
                )
                page = db.get_page(pid, 1)
                db.update_page(page["id"], work_path=str(work_img))

                backup_zip = export_project(pid)
                with backup_zip.open("rb") as stream:
                    restored_pid = restore_project(stream)
                restored_page = db.get_page(restored_pid, 1)
                restored_glare = Path(restored_page["work_path"]).with_suffix(".glare.json")
                self.assertTrue(restored_glare.is_file())
                self.assertEqual(restored_glare.read_text(encoding="utf-8"), glare_payload)
            finally:
                settings.restore_paths(snap)

    def test_capture_html_concurrency_hardening(self):
        html = (settings.TEMPLATES_DIR / "capture.html").read_text(encoding="utf-8")
        self.assertNotIn("setInterval(pollStatus", html)
        self.assertIn("statusBusy", html)
        self.assertIn("statusAbort", html)
        self.assertIn("btnStart.disabled = true;", html)
        self.assertIn("lastConfirmedConfig", html)
        self.assertIn('parseJsonOrThrow(res, "Could not update capture settings")', html)
        self.assertIn('parseJsonOrThrow(res, "Focus failed")', html)
        self.assertIn('parseJsonOrThrow(res, "Could not start processing")', html)

    def test_syntheticdoc_verify_delegates_and_session_keys_by_providers(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_model = Path(tmp) / syntheticdoc.MODEL_NAME
            fake_model.write_bytes(b"fake")
            with patch.object(syntheticdoc.models, "verify", return_value=True) as mock_verify:
                syntheticdoc._verify_model(fake_model)
                mock_verify.assert_called_once_with(fake_model, syntheticdoc.MODEL_SHA256)

            old_sess, old_key = syntheticdoc._SESSION, syntheticdoc._SESSION_KEY
            try:
                syntheticdoc._SESSION = None
                syntheticdoc._SESSION_KEY = None
                with (
                    patch.object(syntheticdoc, "model_path", return_value=fake_model),
                    patch.object(syntheticdoc.models, "verify", return_value=True),
                    patch.object(
                        syntheticdoc.gpu, "create_inference_session", side_effect=["s1", "s2"]
                    ) as mock_create,
                    patch.object(
                        syntheticdoc.gpu,
                        "onnx_providers",
                        side_effect=[["CPUExecutionProvider"], ["CPUExecutionProvider"], ["DmlExecutionProvider"]],
                    ),
                ):
                    self.assertEqual(syntheticdoc._session(), "s1")
                    self.assertEqual(syntheticdoc._session(), "s1")
                    self.assertEqual(syntheticdoc._session(), "s2")
                    self.assertEqual(mock_create.call_count, 2)
            finally:
                syntheticdoc._SESSION, syntheticdoc._SESSION_KEY = old_sess, old_key


if __name__ == "__main__":
    unittest.main()
