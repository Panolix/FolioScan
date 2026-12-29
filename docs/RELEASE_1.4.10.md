# Textbook Scanner v1.4.10

- **TeacherPro-matched pill toggles:** Styled all native checkboxes via pure CSS (`appearance: none`, preserving keyboard/ARIA/form behavior) — `.check` and `#cap-recovery label` controls use `44×24px` pill switches, and Camera `.capture-toggle` cards use compact `36×20px` pills.
- **Filled-track range sliders:** Styled `.range-field` and `.zoom-row` sliders with a `4px` rounded `--accent` fill track, `16px` white thumb, hover/focus rings, and Firefox progress track, synced via `syncRangeFill()` in `app.js` (including programmatic zoom reset).
- **Packaging fix:** Updated `packaging/tether/.gitignore` (`!.gitignore`, `!*.whl`) so future vendored `fuji_tether-*.whl` updates are tracked cleanly without `git add -f`.
- Includes everything from [1.4.9](RELEASE_1.4.9.md) (reblur acutance focus check, `book_cover` color/dewarp preservation, tilted top/bottom cover edge fit, tighter `mode="global"` glare floor, and vendored `fuji-tether 1.1.9`).
