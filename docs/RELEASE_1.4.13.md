# FolioScan 1.4.13

- Replace reserved right-edge scrollbar gutter with a zero-gutter floating overlay scrollbar so the topbar runs edge-to-edge on short pages with no layout shift on scrollable pages.
- Unify button press feedback to GPU-locked `scale(0.98)` / `90ms ease-out` across `.btn`, `.icon-btn`, `.flash-close`, `.icon-close-btn`, `.row-menu-item`, `.book-card`, and `.project-row`.
- Bump `.btn-primary` font weight to `600` to match the Document Suite primary button spec (`13px / 600 / 28px / 0 12px / #56beee hover`).
- Keep already-active topbar nav icons/links clickable with crisp press feedback and zero redundant page-reload flash.
- Complete package/project rename to `folioscan` / `FolioScan` and align concentric `10/4/6` tab wells, pill toggles, and custom dark dropdowns.
