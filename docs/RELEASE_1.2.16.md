# Textbook Scanner 1.2.16

Quality-preserving fixes and performance improvements from the Round 2 (v1.2.15) deep audit:

- **Preserve manual OCR edits on re-import (`pipeline/import_images.py`):** copies `manual_ocr_json` when re-importing an unchanged `source_path` image (including when new photos shift `page_no`), and clears stale `manual_ocr_json` when a spread is re-split (`routes/pages.py`, `pipeline/import_images.py`).
- **Per-page job isolation (`routes/pages.py`):** scopes `page_reprocess`, `page_resplit`, and `page_ocr` job kinds with `:{page_no}` so triggering an action on a second page while one is active returns `409 ProjectBusy` instead of silently returning the first page's job ID.
- **English book creation (`routes/projects.py`):** maps English language values (`en-US`, `en-GB`, `en`, `eng`) to `ocr_language = "eng"` instead of defaulting to `"deu"`.
- **Title validation & backup sidecar (`routes/camera.py`, `pipeline/build_pdf.py`):** enforces the 240-character title cap in `capture_new_book` to match backup validation, and ensures `book_raw.lore-sidecar.json` is written if missing on PDF cache hits.
- **Text cleanup & Markdown math safety (`qa.py`, `pipeline/ocr.py`):** restricts U+2212 (`−`) hyphen conversion to wrapped words at line breaks so math/unit minus signs (`x − y = −5`, `sin− cos`, `kg− m`) are preserved; repairs pipe-to-`I` contractions (`|'m`, `|'ve`, `|'ll`, `|'d`, straight and curly apostrophes) while keeping IPA, table, and German word-list guards intact; escapes literal `$` signs inside Markdown math blocks without double-escaping `\$`.
- **Performance & geometry accuracy (`pipeline/preprocess.py`, `pipeline/dewarp.py`, `pipeline/glare.py`, `pipeline/syntheticdoc.py`, `routes/pages.py`):** removes the duplicate full-resolution `cv2.resize` in `level_page_lighting`; speeds up `deskew` with a `≤700 px` `uint8` coarse sweep over the full `±6.0°` range and apples-to-apples confidence gating at `1200 px`; checks UVDoc near-identity on the raw `45×31` grid with exact per-axis scaling before full-resolution map interpolation; aligns the glare de-veil ROI padding in preview coordinates to avoid stretching; invokes `cancel_check()` before SyntheticDoc ONNX inference; and stat-caches `book.txt` page reads in `page_metadata()`.

Note: the glare black-point gate (`normalize_ink_black_guarded`) and SIMD soft-knee LUT (`level_page_lighting`) were intentionally left unchanged to preserve the verified clean-scan and v1.2.14 SIMD speed baselines.

## Verification
- `uv run --locked python -m unittest discover -s tests -q` — 423 tests (5 skipped), all passing
- `node --test tests/job_controls.test.cjs` — 2/2 passed
- Added `tests/test_audit_v2_fixes.py` (13 regression tests)
