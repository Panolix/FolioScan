# Textbook Scanner 1.2.13

Layout overlap fix, additive per-block OCR confidence, and faster opt-in text contrast:

- **Recovered text block overlap fix (`ocr_layout.py`):** checks overlap against all existing layout blocks (not only visual boxes) so stray gutter numbers cannot form a ghost block overlapping an existing text column (includes `test_recover_uncovered_text_blocks_skips_sparse_gutter_numbers`).
- **Additive per-block OCR confidence (`ocr_layout.py`):** records normalized `0..1` OCR confidence metadata on structured layout items from word/line confidences.
- **Faster `enhance_text_contrast` (`pipeline/glare.py`):** switches `normalize_ink_black_guarded` from a 65,536-entry `float32` chroma LUT to an L1-cache `uint8` OpenCV SIMD path, cutting active 12.6 MP runtime from ~`161–171 ms` to ~`87–99 ms` while keeping untouched pixels byte-identical.
- **Test fix:** uses `from textbook_scanner.main import app` in `test_books_overview_shows_review_count_until_approved`.

## Verification
- `pytest tests/test_audit_2026_12_27_fixes.py tests/test_ocr_layout.py tests/test_qa.py -q`: `58 passed, 42 subtests passed`.
- `ruff check src tests`: clean.
- Real-image `normalize_ink_black_guarded` check: `35_in.png` (12.6 MP) `99.1 ms`, `IMG_1019_off.png` `41.7 ms` (exact no-op), Lore `page-0010.png` (21.2 MP) `49.0 ms` (exact no-op).
