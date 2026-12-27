# Textbook Scanner 1.2.11

Linear-light glare handling, Books overview review counts, OCR text cleanup, and 2026-12-27 audit fixes:

- **Pre-leveling linear-light glare detection & de-veiling (`pipeline/glare.py`):** runs before `level_page_lighting` (mirrored in SyntheticDoc and fallback retone branches) with per-cell stroke statistics, paper-relative chromaticity, and a local `7×7` bright-paper upper envelope so clean digital pages, shaded gray boxes, shadowed pages, and flatbed scans remain exact no-ops. Separate `glare_clipped` ("Retake glare") vs `glare_detected` ("Check glare") attention chips; `glare_reduced` stays unflagged.
- **Opt-in lifted-ink contrast (`enhance_text_contrast`):** default-OFF per-project setting ("Crisp text contrast (lifted gray ink)") with pre-leveling camera eligibility gates so clean digital pages and flatbed scans remain untouched.
- **Books overview review badge:** top-level Books list (`/`) now shows an amber `"N to review"` badge for unresolved flagged pages (excluding excluded, approved, and reference pages).
- **OCR text cleanup & CPU thread detection:** ported Lore's safe `strip_pdf_artifacts()` (preserving `\f` page separators), Unicode hyphen/ligature normalization, soft-coordination preservation, and `|` → `I` repair (skipping Markdown tables and IPA dictionary lines) into `qa.py`, plus macOS performance-core / Windows physical-core detection in `gpu.py`.
- **2026-12-27 audit fixes & test alignment:** includes the deep audit fixes across geometry, dewarp, orientation, layout OCR, provenance caching, and multi-page TIFF handling, and aligns `test_cross_platform.py` with the `#0b0d12` splash/window background.

## Verification
- Clean sets: `0/252` Lore digital pages, `0/65` DocUNet flatbed scans, `0/17` local phone photos, `0/7` `test_pages`, `0/4` `sample_pages` glare-active.
- DocHighlight 500 pairs: V1 `21.871 → 22.080 dB` (`216/220` active improved), V2 `22.015 → 22.247 dB` (`211/220` active improved, sharpness ratio `1.0055–1.4997×`).
- RapidOCR heavy-glare check: CER vs GT improved on pair 35 (`2.6% → 1.7%`), pair 419 (`10.3% → 9.3%`), and pair 440 (`11.7% → 9.1%`).
- `qa.py` real-file check: 302 genuine `|` → `I` fixes across 18,346 lines with 0 false IPA dictionary hits.
- `ruff check src tests` clean; full `pytest` suite green.
