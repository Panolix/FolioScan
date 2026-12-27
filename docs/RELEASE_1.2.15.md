# Textbook Scanner 1.2.15

Live per-page review corrections, clearer rotation controls, single-spread re-splitting, and manual per-page OCR:

- **Instant rotation preview & explicit controls (`templates/base.html`, `static/app.js`):** replaces the blind `Rotate 90°` toggle with `↺ 90°`, `180°`, and `↻ 90°` buttons plus a live `#rotation-badge` (`0°/90°/180°/270°`), instant CSS rotation preview against the baked `manual_rotation` angle, and a 450 ms debounced single-page rebuild (keeping `R` and all other keyboard shortcuts).
- **Live single-page reprocessing (`pipeline/preprocess.py`, `routes/pages.py`):** adds `POST /api/projects/{id}/pages/{page_no}/reprocess` so rotation, trim crop, camera corners, curl override, and reset rebuild just that page right away using existing calibration/white-balance settings while keeping PDF/OCR batched for the final rebuild.
- **Single-spread re-split (`pipeline/import_images.py`, `routes/pages.py`):** adds `POST /api/projects/{id}/pages/{page_no}/resplit` to re-split only the edited spread from its archived camera photo and rebuild both halves, and returns/restores the saved `split` fold position in `page_metadata()`.
- **Manual per-page OCR (`pipeline/ocr.py`, `db.py`, `routes/pages.py`):** adds an engine selector (`auto` / `rapidocr` / `tesseract`) and **Re-run OCR on this page** button (`POST /api/projects/{id}/pages/{page_no}/ocr`) storing fresh text, mean structured confidence, and phrase checks in `pages.manual_ocr_json` (invalidated automatically when the page image changes), while keeping `#expected-phrases` editable.
- **Review modal polish:** moves `#review-feedback` above the `Inspect / Adjust / OCR` tabs so messages and errors are always visible, cache-busts preview/thumbnail URLs (`?v=...`), refreshes real card badges/flags, and restricts the trim crop overlay to the unrotated `source` image.

## Verification
- `node --check src/textbook_scanner/static/app.js` — OK
- `node --test tests/job_controls.test.cjs` — 2/2 passed
- `test_page_live_edits.py`, `test_phase3_provenance_review.py`, `test_phase4_ocr_publication.py`, `test_phase6_backup_export.py` — all passed
