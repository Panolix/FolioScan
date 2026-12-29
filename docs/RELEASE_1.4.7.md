# Release 1.4.7

- Fixed single-cover cropping on wooden/light desks so `find_page_boundary()` never overwrites a portrait cover quad with the full desk frame; added GrabCut fallback and LAB chroma/vertical-edge refinement (`spread.py`, `import_images.py`).
- Fixed spread gutter detection jumping onto crisp interior vertical borders (such as drawing boxes) by adding valley persistence, a gentle offset prior, and tightening the asymmetry guard from `0.72` to `0.76` (`page_boundary.py`).
- Added per-page `glare_override` (`inherit` / `on` / `off`) end-to-end (DB migration v8, cache key, backups, preprocess, API, and review modal UI), a one-click **Reduce glare on this page** button, and a **Reduce glare on flagged** batch button.
- Raised `glare_clipped` thresholds (`0.008` total / `0.004` blob) so tiny specular specks no longer trigger false retake warnings (`glare.py`).
- Aligned surfaces, typography, borders, scrollbars, section titles, and inputs to **Refined Charcoal Studio** parity with TeacherPro and Lore.
- Reorganized **1. Setup & options** into `BOOK & SOURCE`, `LAYOUT & GEOMETRY`, and `OCR & NUMBERING` with elevated `#262626` inputs and bordered disclosure drawers.
- Switched **Your books** overview to matching grid cards with `48×64` cover thumbs, always-visible `⋯` menus, neutral hover/press feedback, and subtle Silk Press.
