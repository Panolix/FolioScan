# Textbook Scanner v1.4.12

- **Book card parity with Lore (Option A):** redesigned Library cards so the `PDF` format pill sits left beside the cover thumbnail, status and review pills always occupy the top-right corner, and a quiet ghost `⋯` quick-actions menu lives in the bottom-right footer row (outside the card link) and opens upward cleanly. Fixed the `.row-menu` CSS cascade bug that previously pushed `⋯` outside the card.
- **Charcoal Studio bootup splash screen:** updated the desktop launch splash HTML and native window `background_color` in `desktop.py` from the old `#0b0d12` blue-black palette to `#141414` Charcoal Studio (`#f5f5f5` text, `#a6a6a6` muted, `#262626` fallback mark, matching font settings) so startup no longer flashes navy before loading.
- **Status labels, drawers, toggles and palette cleanup:**
  - Fixed status pill casing (`Needs pdf` → `Needs PDF`, plus `Needs OCR`, `Needs processing`, `Needs import`, `PDF built`, `Reference changed`) and added matching semantic badge styles.
  - Removed conflicting `.calibration-panel` summary overrides so the white-sheet reference drawer matches the image cleanup drawer with zero extra gap when open.
  - Fixed checked pill toggle hover borders turning gray, reset the preview zoom slider's filled track when opening a new page, tightened `input[type="file"]` padding next to buttons, and aligned the Markdown export toggle cleanly beside the lighting slider.
  - Cleaned up remaining legacy navy/slate colors in `style.css` and `capture.html`, and added the Textbook Scanner × Lore comparison page (`docs/suite-book-cards-audit.html`).
- Includes everything from [1.4.11](RELEASE_1.4.11.md) (provider-aware OCR routing, warp telemetry, reading-order fixes).
