# Textbook Scanner v1.4.8

Verified across **Expedition Geschichte 1** (26 photos / 50 pages) and **Entdecken und Verstehen 9-10** (131 photos / 260 pages — 310 pages total):

- **Preserve flat cover color & sharpness:** Detected single covers on spread-mode books are tagged `book_cover`, skip `level_lighting` and `SyntheticDoc` curl dewarp (preventing red/back-cover saturation washout of `-20.5%` on `Expedition p50` and `-40.4%` on `Entdecken p260`), and are excluded from the Laplacian `blurry` check (`0` false blurry flags across all 310 pages).
- **Angled top/bottom cover edge fit:** `_refine_cover_quad_edges()` now fits tilted top/bottom lines across column bands with a `1.2%` desk-detection strip, removing the remaining thin wood wedge on tilted covers (`Expedition p50` top edge: `38.5 px` tilt; `p1` bottom edge: `32 px` tilt).
- **Tighter `mode="global"` glare floor:** Requires `white_med >= 0.75` and `r_p10 >= 0.12` so matte gray workbook pages with dark text/borders stop triggering page-wide glare flags (`Expedition`: `8 → 1` global flags; `Entdecken`: `0/260` global flags; localized glare detection untouched).
- **Bundled `fuji-tether 1.1.9`:** Eliminates false `edge_occluder` hand warnings on lit neutral white paper slivers peeking past slightly loose quads (`d_paper_chroma <= 4.0`, up to `+45 L` above shadowed interior median), verified on `Entdecken` `DSCF4600.JPG` while keeping all 615 `fuji-tether` tests passing.
- **CI/docs fixes included from `main`:** Removed unused `import json` in `test_workbook_regression_fixes.py` and kept `README.md` release notes links synchronized.
