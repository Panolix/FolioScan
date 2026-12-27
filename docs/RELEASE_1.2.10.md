# Textbook Scanner 1.2.10

UI, layout, and motion congruence update aligning Textbook Scanner with TeacherPro and Lore:

- **Option A topbar:** compact `50px` `#14171f` header with the real `app-icon.png`, centered segmented `Books | Camera` pill, `+ New book` action, and sculpted Lucide settings cog button.
- **Silk Press & Calm Studio motion:** unified `--ease-calm: cubic-bezier(0.22, 1, 0.36, 1)`, smooth `200ms` hover and `110ms` `scale(0.982) brightness(0.93)` press (no color strobe), outer focus rings on `.btn-primary`, and smooth enter/exit transitions on dialogs, backdrops, and menus (respects `prefers-reduced-motion`).
- **Lore-parity screens & review dialog:** full-width books table with `•••` row overflow menu, `<dialog id="new-book-dialog">`, clickable `1. Setup › 2. Review › 3. Ready` stepper, fixed-header split-scroll review modal with `Inspect | Adjust | OCR` tabs and `<kbd>` hints, single solid primary shutter CTA (`Capture page` + `Space`) on Camera capture, and unsaved indicator + `About` card in Settings.
- **Splash & color-drift fixes:** aligned `desktop.py` startup splash and `webview` background color to `#0b0d12` / `#38aee6`, fixed stale hex values and placeholder contrast (`#64707f` → `#78869a`, `4.84:1` AA), and pruned dead legacy CSS.

All existing OS-native folder pickers (`pywebview.api.choose_directory`) and features remain intact.

## Verification
- `node --test tests/job_controls.test.cjs` (2/2 passed)
- `tests/test_capture_ui.py` (16/16 passed)
- `tests/test_audit_and_improvements.py` (31/31 passed)
