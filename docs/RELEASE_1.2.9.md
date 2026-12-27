# Textbook Scanner 1.2.9

Branding and startup UI fix:

- **App icon consistency:** replaced the placeholder blue inline SVG logo in both the top-left app header (`base.html`) and the desktop startup splash screen (`desktop.py`) with the real app icon generated from `assets/TextbookScanner.png` (`src/textbook_scanner/static/app-icon.png`, 256×256 cropped squircle).
- **Favicon & splash reliability:** added a PNG favicon link alongside `favicon.svg` and embedded `app-icon.png` as a `data:image/png;base64` URI in `_SPLASH_HTML` so the boot screen paints immediately before the local server starts.

## Verification
- Verified `test_inter_font_favicon_and_app_icon_assets`, `ruff check`, and desktop startup HTML generation.
