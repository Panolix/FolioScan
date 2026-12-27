# Textbook Scanner 1.2.14

Brighter digital-white leveled paper, ink-protecting taper, 4× faster OpenCV SIMD lighting, OCR garbage filtering, and Lore sidecar handoff:

- **Brighter paper curve & soft-knee ceiling (`pipeline/preprocess.py`):** lifts `target_white` to `252.0` with a `245 / 255` soft-knee highlight shoulder (clamped to `254` to prevent hard highlight clipping at `255`), matching real *Entdecken und Verstehen* and DocHighlight spreads cleanly while keeping full JPEG `q95 4:4:4` quality.
- **Ink-protecting gain taper + `3.6×–5.2×` OpenCV SIMD speedup (`pipeline/preprocess.py`):** keeps neutral dark text ink crisp/deep when lifting paper white while leaving colored photos untouched, cutting 25.5 MP X-T5 processing from `~1241–1287 ms` to `~274–340 ms` (and 21 MP color pages from `1186 ms` to `227 ms`).
- **OCR garbage-block filter & DE/EN cleanup corpus (`ocr_layout.py`, `tests/test_qa.py`):** filters photo/border OCR hallucinations out of structured items while protecting headings, tables, formulas, IPA `[...]`, digits, equations, and fill-in-the-blanks.
- **Lore sidecar manifest (`pipeline/build_pdf.py`):** writes `<pdf_stem>.lore-sidecar.json` alongside built PDFs with per-page glare/edge flags, `needs_review` markers, and optional OCR confidence.

## Verification
- Real-file `HEAD → AFTER` check across 4 X-T5 *Entdecken und Verstehen* spreads (`DSCF4475/4503/4536/4569`), DocHighlight (`35_in`, `44_in`), and Lore `page-0010`: `3.6×–5.2×` faster, `0.00%` hard clip at `255`, sharpness `1.021–1.077×`, deeper ink on text spreads.
- `pytest tests/test_calibration.py tests/test_audit_2026_12_27_fixes.py tests/test_ocr_layout.py tests/test_qa.py tests/test_audit_and_improvements.py -q` (and post-rounding-fix `test_calibration.py` `30/30`), `ruff check src tests` clean.
