# Textbook Scanner 1.2.17

Suite audit verification improvements across pipeline geometry, OCR safety, GPU handling, provenance, QA, and shared DE/EN text-cleaning regression fixtures:

- **Pipeline quality & speed (`gpu.py`, `pipeline/preprocess.py`, `pipeline/dewarp.py`, `pipeline/doclayout.py`, `pipeline/glare.py`, `pipeline/spread.py`, `pipeline/calibration.py`, `pipeline/orientation.py`, `pipeline/page_geometry.py`, `pipeline/layout_guard.py`, `pipeline/build_pdf.py`, `pipeline/import_images.py`, `pipeline/ocr.py`):**
  - Hardened spread splitting, orientation/geometry checks, doclayout/layout-guard fallbacks, calibration, glare handling, preprocessing, and PDF build reliability without reducing scan or OCR quality.
  - Improved GPU execution safety and image-import stability.
- **Provenance, QA & routes (`provenance.py`, `qa.py`, `routes/pages.py`, `static/app.js`):**
  - Refined provenance metadata, QA checks, page routes, and minor UI polish.
- **Shared cross-app regression fixtures (`tests/fixtures/`):**
  - Added DE/EN text-cleaning regression fixtures and expanded `tests/test_audit_v2_fixes.py`, `tests/test_phase1_identity_and_imports.py`, and `tests/test_qa.py`.

## Verification
- Verified against real textbook scans and full unit test suite prior to release.
