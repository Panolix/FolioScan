# FolioScan 1.5.5

## Pipeline & Reliability Fixes
- **Native-resolution dewarp guard (B1):** `smart_dewarp.neural_dewarp_page()` now evaluates `graphic_integrity_violation()` against `native_displacement` downsampled and rescaled into analysis-image coordinates, preventing ~2.5× bow inflation and corner mis-sampling (verified on real 3200×4200 pages: 4/6 flipped from false-reject to pass).
- **Lower peak dewarp RAM:** Replaced `dewarp._interpolate_grid()` with a bit-identical 256-row strip implementation (200–302 MB less peak NumPy memory per page) and capped `preprocess_project` concurrency at 4 workers when `smart_dewarp` or `dewarp` is enabled.
- **Prompt import cancellation (B3):** `import_images._generate_images()` now bounds in-flight orientation probes to `orient_workers` and calls `pool.shutdown(wait=True, cancel_futures=True)` on exit so cancelling large imports stops promptly.
- **Live-capture UI hardening (B2):** Converted `capture.html`'s `pollStatus` loop to chained `setTimeout` with an in-flight guard and 2 s `AbortController` timeout, disabled `btnStart` while connecting, routed `pushConfig`/`btnFocus`/`btnProcess` through `parseJsonOrThrow`, and reverted controls (including `syncManualFocus(false)`) to `lastConfirmedConfig` on rejected config updates.
- **Reading order on spreads (B11):** `doclayout._order_blocks_column_coherent()` now hoists `doc_title` inside each `_spread_halves` page half rather than pulling a right-page title ahead of the left-page body.
- **Settings preservation (B6):** `routes/projects.py::save_settings()` treats omitted `lighting_strength` (when `level_lighting` is unchecked) as `None` and preserves the saved value instead of resetting it to `75`.
- **Restore & close coordination (B8):** Added `JobManager.restore_guard()` to block vault switches and report busy during backup restores without blocking unrelated book edits, and updated `desktop.py::closing()` to check `manager.busy()`.
- **Dynamic disk free check (B12):** `settings.disk_free_gb()` now resolves dynamically to `PROJECTS_DIR` → `VAULT_DIR` → `APP_ROOT` so System health checks the active vault drive.
- **Glare sidecar consistency & cleanup:** Cleared `glare_bbox_norm` when `retone_plan is None` in the UVDoc branch, added `.glare.json` to `maintenance.referenced_paths()`, `provenance.save_manifest()`, and `backups._allowed_restored_file()`, and released the shared RapidOCR orientation/guard engine after `preprocess_project()` on non-DirectML platforms.
- **SyntheticDoc session & verification hygiene:** Keyed `_SESSION` by `(path, providers)` and delegated checksum verification to `models.verify()` (landscape 90° rotation was **not** added after real-file A/B benchmarks showed SyntheticDoc relies on upright horizontal text lines and breaks when rotated).

## Portability, Security & Docs
- **Cross-OS vault rebasing:** `db._rebase_value()` parses Windows drive/UNC and POSIX paths explicitly and matches Windows-rooted prefixes case-insensitively on any host OS.
- **Vault migration hygiene:** `vault._copy_tree()` and `_tree_manifest()` skip orphaned root `.deleting-*` folders.
- **Middleware ordering:** Reordered Starlette middleware registration in `main.py` so `TrustedHostMiddleware` wraps everything and `security_headers` covers gated `303`/`409` and cross-origin `403` responses.
- **Platform docs:** Aligned `.deb` and `.dmg` artifact names in `docs/PLATFORMS.md` with the release scripts and `.github/workflows/release-unix.yml`.
- **Tests:** Added `tests/test_audit_2026_12_31_fixes.py` (including an export/restore round-trip test with `.glare.json`).
