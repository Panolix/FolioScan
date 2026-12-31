# FolioScan 1.5.4

## Suite Parity & UI Polish
- **Crisp text rendering:** Removed resting `will-change: transform` and `translateZ(0)` from buttons, icon buttons, cards, project rows, menu items, close buttons, scrollbar thumb, and toggle thumbs (`0` remaining).
- **Instant menu & dropdown hover:** Switched `.row-menu-item` and `.csd-option` to `transition: none` with solid `var(--btn-hover)` (`#2c2c2c`).
- **Button motion parity:** Tuned button/control/card hover & press transitions from `100ms / 90ms` to `80ms / 75ms`, matching TeacherPro.
- **Typography floor:** Raised `12px`/`12.5px` meta/footer/hint/error text to `13px` and normalized `.book-card-title` from `14.5px` to `14px`.
- **Pure neutral tokens & focus ring:** Replaced cool-zinc hardcoded grays (`#242429 / #52525b / #71717a / #1b1b1e / #35353a / #303030`) with Refined Charcoal tokens and restored the outer cyan focus ring on `.csd-trigger:focus-visible`.
