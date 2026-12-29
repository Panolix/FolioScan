# Textbook Scanner v1.4.9

- **Reblur acutance focus check:** Ported `fuji-tether`'s contrast-normalized reblur acutance metric (`ACUTANCE_MIN = 0.46`, `ACUTANCE_SPARSE_MIN = 0.66`) into `page_geometry.measure_page_quality()` so sharp low-Laplacian covers and sparse interior pages are no longer falsely flagged as `blurry`, while truly defocused pages continue to flag cleanly.
- **Verified across both books:**
  - `Expedition Geschichte 1` (50 pp.): `p1` cover `acutance=0.624`, `p50` cover `0.529` (was `blurry` at Laplacian `35.3`), sparse `p44` `0.660` → `0/50` false blurry flags.
  - `Entdecken und Verstehen 9-10` (54 sampled pp.): `p1` cover `0.757`, `p260` back cover `0.638` (was `blurry` at Laplacian `1.8`), low-Laplacian `p202` `0.632` → `0/54` false blurry flags.
- Includes everything from [1.4.8](RELEASE_1.4.8.md) (`book_cover` color/dewarp preservation, tilted top/bottom cover edge fit, tighter `mode="global"` glare floor, and vendored `fuji-tether 1.1.9`).
