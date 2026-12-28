# Textbook-Scanner v1.4.1

## Highlights
- **Per-page edits fixed on existing installs:** Added schema migration v6 so databases created before v1.2.15 receive the missing `manual_ocr_json` column. This removes the 500 error on **Save & re-split spread** and lets per-page OCR write its result on upgraded books.
- **Review preview shows the edited image:** The page modal now always opens on the processed image instead of falling back to the pre-edit source/camera image when crop, corner, or split sections were open. Rotation previews immediately and switches to the newly processed page when the job finishes; split/corner overlays stay tied to the camera view.
- **Clear rotation state:** The rotation badge shows direction-aware values (`90° ↺`, `90° ↻`, `180°`) instead of a confusing raw clockwise total, and pending rotations flush cleanly when navigating or closing the modal.
- **Text and thumbnails stay current:** The published OCR text remains visible after edits change project status, and card thumbnails/work URLs are hash-versioned so refreshed pages never serve stale images.
- **Zero-jitter counts:** The included-pages pill and **Flagged** filter count reserve fixed digit slots so crossing `9 → 10` never shifts the surrounding controls.
- **Bundled fuji-tether 1.1.2:** Updated the bundled wheel to fuji-tether v1.1.2.
