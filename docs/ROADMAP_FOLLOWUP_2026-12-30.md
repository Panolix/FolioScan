# Textbook-Scanner Open Roadmap Follow-Up — 2026-12-30

Scope: execute the remaining open roadmap items after v1.4.10 and the
`warp_params` / margin-sidebar / `„` follow-up commits (`9b67de4`). All
measurements ran on an Apple M1 Pro, 16 GB RAM, macOS 27.3 with the repository
`.venv` (RapidOCR 3.10.1, ONNX Runtime 1.32.0, PP-OCRv6 `det_small` +
`rec_medium`, PP-DocLayoutV4, SLANet-plus, SyntheticDoc + UVDoc). Real source
scans from `ownCloud/Captured Books` and English textbook PDFs were copied
read-only into `/tmp/ts-roadmap/`; no user project, source folder, SQLite
database, model pin, packaging spec or Lore contract was changed.

## Completed steps

| Step | Commit | Key findings / metrics | Verdict |
| --- | --- | --- | --- |
| 1 — Roadmap triage | — (read-only) | Reconciled `FUTURE_AUDIT.md` / `HANDOFF.md` against current code; no remaining high-severity bug requiring a separate correctness commit. Optional warp-advisory nits and legacy 5-output coverage handled in commit `5e13ba8`. | Closed triage |
| 2 — Provider-aware OCR routing + parallel RSS audit | `1d8a1dc`, `9fb0f58` | 12-page real production batch on 16 GB M1 Pro: **3 CoreML worker processes**, warm wall **59.04 s** (cold 67.18 s), combined process-tree peak RSS **7,177.5 MB (7.18 GB)** — below the 10–11 GB danger line, no swap/OOM. Route `rec_medium` → accelerated EP (CoreML / DirectML / CUDA), `rec_small`/`rec_tiny` → CPU on macOS only. RAM-aware macOS worker cap: 8 GB → 1, 16 GB → 3, 24/32 GB → 4. `rec_small` optional profile not wired; `models.json` untouched (design below). | **Go** |
| 3 — Reading-order heuristic audit | `c3e07ab` | Raw D²RO was correct on synthetic `spread_pages` / `spread_pages__curve`; production banding across the full spread hoisted the right-page title before left-page body (pair accuracy **0.893 → 1.000**). General fixes: central-gutter spread split (landscape only) + full-width text/table/caption blocks treated as spanning separators (fixes real `en_context_p036` pair **0.983 → 0.992**). No caption-specific hack; reconstructed `figures_callouts__skew3` pair stayed 1.000. All existing reading-order tests pass. | **Go** |
| 4 — PP-DocLayoutV4 INT8-storage bundle gate | — (no code/model change) | 53-page sweep (26 English PDF renders + 27 German camera pages): block/order drift on 14/53 pages under strict matching. Deep 10-page production pipeline audit (6 drifted + 4 controls): FP32 vs INT8 wall 105.41 s vs 100.39 s; layout RSS **+167.3 MB** (551.6 → 718.9 MB); 1px bbox shifts changed final OCR text on controls, and `en_context_p080` changed real block extents by 35–62 px causing **bag CER 0.062 / sequence CER 0.261** plus reading-order disruption; `en_greenline_p030` swapped parallel headings. Lore flags/glare/page metadata equivalent; `bookmark_count` 48 → 47 and confidences drift. CoreML session + output parity worked for both. | **No-Go** — keep FP32 `PP-DocLayoutV4.onnx` |
| 5 — Curved-page OCR-after-dewarp check | — (read-only verdict) | 8 most-curved real pages (7 spread halves + 1 worksheet). Raw OCR already near ceiling (mean confidence 0.9881); SyntheticDoc flattened geometry strongly (curl 0.99) but lowered mean confidence 0.9839 / raised `<0.8` fraction 0.0252; `smart_dewarp` best mean 0.9895 / p10 0.9703 / frac 0.0121 / angle 0.132°; ArbDR `--fast_mode` 0.294 s/image was tied (0.9893 / 0.9683 / 0.0130) and did not beat `smart_dewarp` consistently. | **No-Go** — close ArbDR watchlist |
| 6 — Verification + docs | this document | Full unit suite: **485 tests OK (skipped=5)**; no model/pin/license/packaging changes; `/tmp/ts-roadmap/` removed. | **Done** |

## 1. FUTURE_AUDIT.md / HANDOFF.md reconciliation

### Closed

- **FUTURE_AUDIT §5 — global GPU → CPU fallback:** already resolved in current
  code by per-model `_MODEL_CPU_FALLBACK` in `gpu.py` (only the failed model
  falls back; global flag kept as diagnostics). Regression test
  `test_coreml_session_init_failure_falls_back_to_cpu` passes.
- **FUTURE_AUDIT §6 — duplicate `tether` optional dependencies:** already
  resolved — `pyproject.toml` exposes only the `linux-native` extra; `fuji-tether`
  and `cv2-enumerate-cameras` are base dependencies once, with `uv.lock` in sync.
- **FUTURE_AUDIT §8 — Camera API validation:** already implemented with explicit
  JSON-object / project-id guards returning 400 (kept instead of strict Pydantic).
- **HANDOFF — CoreML still needs real Apple Silicon performance/accuracy
  verification:** closed by the 2026-12-30 audit plus Steps 2/4 here (real M1
  Pro timings/RSS, byte-identical CoreML vs CPU OCR text, INT8/FP32 CoreML
  session parity, model-tier routing).
- **Optional warp telemetry review nits:** `qa.layout_warp_advisory` now rejects
  bool-coerced/partial numeric fields explicitly; legacy 5-output
  `detect_layout_with_warp` covered (`5e13ba8`).
- **INT8-storage and ArbDR watchlist items:** closed as **No-Go** with evidence
  below (FP32 layout kept; current SyntheticDoc + UVDoc + smart_dewarp kept).

### Still open / deferred (unchanged from FUTURE_AUDIT)

- **§1 UVDoc grid interpolation peak memory:** bit-exact row-strip version still
  deferred until very large pages need lower dewarp RAM. Step 5 showed UVDoc is
  not the OCR-quality bottleneck here.
- **§2 RapidOCR `small` tier vs `models.json`:** still deferred. `models.py`
  supports only one bundled fixed manifest; Step 2 made provider selection
  model-aware, but `models.json` remains medium-only (no +21 MB bundle bloat).
- **§3 SQLite connection churn:** negligible payoff (~0.3% runtime); deferred.
- **§4 Backup accumulation / `backups/` pruning:** deferred; deleting user
  backups conflicts with documented retention and existing tests.
- **§7 Pipeline micro-optimisations:** intentionally untouched (see original
  measurements).
- **§9 Repository scripts organisation:** organisational only; deferred.
- **§10 Calibration original retention:** provenance retention intentionally
  kept.
- **§11 Manual platform QA + remaining HANDOFF scope limits:** unsigned
  macOS/Linux distributables not manually launched here; no guaranteed full OCR
  on complex tables/captions; no GPU model rewrite; cross-platform limits
  unchanged.
- **Optional low-memory/CPU `rec_small` profile (future design):** `models.py`
  currently requires every `ensure_file` name to be a pinned manifest entry and
  `scripts/bundle_inputs.py` bundles all manifest entries; there is no optional
  non-bundled model channel. Future design (not implemented): add an explicit
  optional-profile manifest entry (for example `optional: true`, excluded from
  bundle checksums/size and `models.status()` required set), make
  `bundled_rapidocr_rec_type()`/`ensure_file()` choose the medium bundle by
  default, and let a settings/CLI profile download `PP-OCRv6_rec_small.onnx`
  on demand (SHA `6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884`,
  21.2 MB) and drop `rec_medium` only when intentionally shipping a small-only
  CPU bundle. Step 2 routing already sends `small` to CPU on macOS.

## 2. Provider-aware OCR routing and parallel CoreML memory audit

### Measured 16 GB M1 Pro parallel-coreml RSS

A 12-page real batch (six `Entdecken` spreads split left/right, resized to
2679×3508) was run through production `ocr_document()` /
`ocr_options()` (macOS CoreML, `rec_medium`, production 3 process workers),
sampling the entire descendant process tree every 150 ms.

| Metric | Cold run | Warm run |
| --- | ---: | ---: |
| Wall time | 67.18 s | 59.04 s |
| CoreML OCR worker processes | 3 | 3 |
| Per-worker peak RSS | — | 2,018 / 2,437 / 2,654 MB |
| OCRmyPDF parent + resource tracker | — | 61 + 9 MB |
| **Combined process-tree peak RSS** | — | **7,177.5 MB (7.18 GB)** |

The 10–11 GB danger threshold on 16 GB was **not** reached; 16 GB keeps 3
CoreML workers. The risk is smaller 8 GB Macs (3 workers ≈ 7.2 GB plus OS/app),
so the worker cap now scales with detected host RAM.

### Provider routing rule (`gpu.py`, `ocr_layout.py`, `pipeline/ocr.py`)

- `gpu.rapidocr_provider_for_tier(rec_tier)` / `rapidocr_provider_params(tier)`:
  - `rec_medium` (and legacy/unspecified tier): active accelerated provider
    (`CUDAExecutionProvider` → `DmlExecutionProvider` → `CoreMLExecutionProvider`
    → CPU).
  - `rec_small` / `rec_tiny`: **CPU on macOS only** (`platform == darwin`),
    avoiding the measured CoreML 2.5×/3.4× slowdown; Windows DirectML and Linux
    CUDA are unaffected.
- `rapidocr_uses_acceleration()` gates the shared engine/lock and plugin
  provider params; CPU-routed tiers use thread-count provider params without
  CoreML options. Orientation and smart-dewarp RapidOCR guard engines also pass
  their detected tier to `rapidocr_provider_params(rec_type)`.
  `ocr_options`/`ocr_worker_count` unchanged for `medium`.
- `gpu.host_memory_gb()`: `sysctl hw.memsize` on macOS, `GlobalMemoryStatusEx`
  on Windows, `sysconf` on Linux; failure falls back to the legacy safe 3.

| Host RAM | macOS RapidOCR worker cap (`macos_rapidocr_worker_cap`) |
| ---: | ---: |
| 8 GB | 1 |
| 16 GB | 3 |
| 24 GB | 4 |
| 32 GB | 4 |
| unknown | 3 (legacy 16 GB default) |

Tests added in `tests/test_cross_platform.py` (CoreML/DML/CUDA tier routing,
macOS CPU-small/tiny, host-memory parsing) and `tests/test_ocr_options.py`
(8/16/24/32 GB cap, CPU-count bound, auto-detect path, options wiring).

## 3. Reading-order heuristic audit (`doclayout.py` / `ocr_layout.py`)

- Diagnostic compared raw PP-DocLayoutV4 D²RO order against production
  `_order_blocks_column_coherent` on 32 pages (2 synthetic spread variants +
  12 processed pages + 9 English PDF renders + 8 German camera captures).
- **Spread regression reproduced and root-caused:** raw D²RO already ordered
  left title → left body → right title → right body; the production heuristic
  split horizontal whitespace bands across the full spread width and put both
  page titles in one band, hoisting the right title before left body (pair
  accuracy 0.8929). Fix: `_spread_halves` detects a clean central gutter on
  landscape two-page spreads (no block crossing centre, both halves substantial)
  and orders each half independently. Synthetic `spread_pages` and
  `spread_pages__curve` pair accuracy **0.8929 → 1.000**.
- **Wide-block class fix:** full-width text/table/title/caption blocks are now
  treated as spanning separators instead of ordinary column members; this fixes
  real `en_context_p036` where a full-width block below both columns had been
  merged into only the left cluster and pushed the right column after it
  (pair 0.9829 → 0.9915). A guard keeps portrait two-column card grids out of
  the spread split and keeps column blocks swallowed by wide text ambiguous
  rather than hoisting them into `loose`.
- **`figures_callouts__skew3` caption/body swap:** reconstructed variants
  (body left/right, narrow/wide, 0°/3° skew, caption under figure) gave pair
  accuracy 1.000 both before and after; the exact synthetic page geometry from
  the earlier temp audit was not recoverable, so no caption-specific hack was
  added. The general wide-block and spread fixes address the reproducible
  heuristic disagreements; existing real/synthetic reading-order tests pass.
- Tests added in `tests/test_reading_order_scan_fixes.py` (spread title/body
  order, full-width block below two columns, columns above/below a spanning
  block, single-column full-width stack, portrait two-column card grid).

## 4. Bundle-size gate: PP-DocLayoutV4 INT8-storage → No-Go

Model: `aloudreader/PP-DocLayoutV4-int8` rev
`5c1ce8100c61c0e9793c6dd5bd04bb25d403e018`, file
`PP-DocLayoutV4-int8.onnx`, 37,415,874 B, SHA-256
`738292afe985a7ee4eaae4dbdc25afa1d1531ad210b995f39e7b3bc09f9e6111`
(Apache-2.0). Staged only under `/tmp/ts-roadmap/`.

### 53-page FP32 vs INT8 sweep

26 English renders (`English G Access G9 Band 6`, `Context – Sachsen`,
`Green Line 6`) + 27 German captures (19 `Entdecken` spreads + 8 `Expedition`
worksheets), long side ≤2000 px. Strict block/order diff: **14/53 pages drifted**
(missed/extra blocks or order change), versus the audit's 6/79 exact-order
drift on a different 79-task set. Drifted page names: `de_entdecken_DSCF4480`,
`de_entdecken_DSCF4518`, `de_entdecken_DSCF4530`, `de_expedition_page_0004`,
`en_access_p020`, `en_access_p150`, `en_context_p065`, `en_context_p080`,
`en_context_p100`, `en_greenline_p030`, `en_greenline_p060`,
`en_greenline_p090`, `en_greenline_p120`, `en_greenline_p180`.

### Deep production pipeline on 6 drifted + 4 control pages

Full `doclayout → ocr_layout` plugin (`ocrmypdf` + production layout plugin,
CPU, current `PP-OCRv6 det_small + rec_medium`, current structured JSON) plus
production `build_lore_sidecar` helpers.

| Page | Group | Final structured bag CER | Sequence CER | Text equal | Mean conf FP32 → INT8 |
| --- | --- | ---: | ---: | :---: | ---: |
| `de_entdecken_DSCF4480` | drift | 0.00422 | 0.01266 | no | 0.9596 → 0.9784 |
| `de_entdecken_DSCF4518` | drift | 0.00449 | 0.01048 | no | 0.9902 → 0.9955 |
| `en_context_p080` | drift | **0.06195** | **0.26106** | **no** | 0.9793 → 0.9751 |
| `en_context_p100` | drift | 0.00000 | 0.00857 | no | 0.9833 → 0.9826 |
| `en_greenline_p030` | drift | 0.00000 | 0.00493 | no | 0.9806 → 0.9823 |
| `en_access_p150` | drift | 0.00000 | 0.00000 | yes | 0.9496 → 0.9566 |
| `en_access_p030` | control | 0.00000 | 0.00000 | yes | 0.9862 → 0.9862 |
| `en_context_p053` | control | 0.00777 | 0.00518 | no | 0.9717 → 0.9858 |
| `en_greenline_p218` | control | 0.02366 | 0.01749 | no | 0.9796 → 0.9801 |
| `de_entdecken_DSCF4483` | control | 0.00321 | 0.00214 | no | 0.9863 → 0.9870 |

- **Real text/order loss on `en_context_p080`:** INT8 moved block extents
  substantially (`text [57,249,379,442] → [57,249,379,504]` and
  `[441,170,1025,234] → [439,169,1045,269]`), changing body grouping and
  final OCR order/text (bag CER 0.062, sequence CER 0.261 — e.g. the Shakespeare
  dialogue column reorders/re-OCRs incorrectly). `en_greenline_p030` swapped two
  parallel headings at the same y (left `327,1336` vs right `903,1336`).
- **Controls also drift at final OCR level:** even matched blocks have 1 px bbox
  changes that alter crop pixels/OCR grouping (`en_context_p053` produced
  `2Famous` vs `2 Famous`; `en_greenline_p218` bag CER 0.0237).
- **Other sweep pages** included missed/extra real blocks: `en_access_p150`
  split one text block into 3; `en_access_p020`/`en_greenline_p060`/`p120`
  added text blocks; `en_context_p065`/`de_entdecken_DSCF4530` missed
  image/header; `en_greenline_p090`/`p180` missed page numbers; `page_0022`
  turned a table block into 3 text blocks (table structure loss).
- **Lore sidecar:** core schema/producer/flags/glare_bbox_norm/page metadata
  were equivalent (0 flags differences; fixed `glare_bbox_norm` round-trip
  equal; `table_count` 0/0); `bookmark_count` differed **48 → 47** and
  `ocr_confidence` decimals differed. Full sidecar JSON is not identical.
- **Latency / RSS / CoreML:** full 10-page OCR wall **105.41 s → 100.39 s**
  (4.8% faster); layout-only process peak RSS **551.6 MB → 718.9 MB
  (+167.3 MB)** and median layout time **0.742 s → 0.696 s** (−6.2%) on
  `en_context_p080`. Both models initialised and ran under CoreML with CPU
  block parity on the probe page (FP32 CoreML 0.879 s, INT8 CoreML 0.800 s).
- **Verdict: No-Go.** Real pages lose/degrade reading order and final OCR text;
  controls are not byte-equivalent either. Keep FP32 `PP-DocLayoutV4.onnx`;
  `models.json`, `THIRD_PARTY_LICENSES.md` and `packaging/THIRD-PARTY-NOTICES.txt`
  unchanged; close the watchlist item.

## 5. Real curved-page OCR-after-dewarp check → ArbDR No-Go

8 visibly curved real captures copied into `/tmp/ts-roadmap/curved/`:
`01_DSCF4486_R`, `02_DSCF4492_L`, `03_DSCF4507_R`, `04_DSCF4510_L`,
`05_DSCF4518_L`, `06_DSCF4530_L`, `07_DSCF4534_R`, `08_expedition_page_0018`
(long side 2000 px; spread halves chosen as the text-heavy half). Each condition
was run through the current PP-OCRv6 `det_small + rec_medium` engine (CoreML,
same params as production) and the repo smart-dewarp geometry metrics.

| Method | Mean lines | Mean conf | p10 conf | frac < 0.8 | Mean curl | Median line angle | Mean time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw undewarped | 116.4 | 0.9881 | 0.9632 | 0.0142 | 2.389 | 0.652° | — |
| UVDoc | 114.6 | 0.9885 | 0.9660 | 0.0122 | 2.391 | 0.310° | 0.073 s |
| SyntheticDoc | 115.9 | 0.9839 | 0.9611 | 0.0252 | 0.987 | 0.277° | 0.359 s |
| `smart_dewarp` | 116.1 | **0.9895** | **0.9703** | **0.0121** | 1.213 | 0.132° | 12.6 s |
| ArbDR `--fast_mode` | 118.0 | 0.9893 | 0.9683 | 0.0130 | 0.969 | 0.136° | 0.294 s |

- Raw OCR is already near saturation (mean 0.988). SyntheticDoc flattens
  curvature best among current engines (mean curl 2.39 → 0.99) but lowers mean
  confidence and raises the `<0.8` fraction; UVDoc slightly improves mean/p10
  but leaves/increases residual curvature on some pages (`01/03/07/08`).
  `smart_dewarp` gives the best OCR confidence overall and lowers angle to
  0.132°; on the worst worksheet (`08_expedition_page_0018`) it improves p10
  **0.8306 → 0.8791**, frac `<0.8` **0.0936 → 0.0710**, mean **0.9584 → 0.9680**.
- ArbDR fast mode (0.294 s/image, matching the audit's ~303 ms; external
  `/tmp` weights verified against all three pinned SHA-256s) did not beat the
  current stack: mean/p10/frac are effectively tied with `smart_dewarp`
  (0.9893 vs 0.9895 / 0.9683 vs 0.9703 / 0.0130 vs 0.0121); on the hardest
  worksheet ArbDR p10 0.8718 / frac 0.0714 was slightly behind `smart_dewarp`;
  on `02_DSCF4492_L` it raised frac `<0.8` from 0.0085 to 0.025 with lower mean
  than raw. There is no measurable curved-page CER/confidence gap worth adding
  a 94.8 MB third dewarp stack and porting upstream geometry code.
- **Verdict: No-Go** — close ArbDR; no repo code change.

## 6. Verification and cleanup

- Full suite: `.venv/bin/python -m unittest discover -s tests -q` →
  **485 tests OK (skipped=5)**.
- No edits to `src/textbook_scanner/models.json`, `pyproject.toml`,
  `uv.lock`, packaging `.spec` files, `THIRD_PARTY_LICENSES.md`,
  `packaging/THIRD-PARTY-NOTICES.txt`, or `pipeline/build_pdf.py::build_lore_sidecar`.
- `scripts/smoke_test.py` was not run as a verification target: it creates a
  live project in the repository `data/app.db`; one accidental invocation during
  CLI help inspection was rolled back (project/job/sequence restored, created
  `projects/smoke-test-*` directory removed). Packaged smoke (`scripts/packaged_ocr_smoke.py`)
  targets a rebuilt frozen app; the pre-existing `dist/Textbook Scanner.app`
  predates these source-only changes and no packaging/model pins changed.
- `/tmp/ts-roadmap/` (temporary copies, downloaded candidate weights, scripts
  and result JSONs) was removed after capturing all verified numbers above.
- Local commits only; nothing pushed. Final code commits:
  `1d8a1dc` + `9fb0f58` (Step 2 provider routing + guard/orientation tier
  propagation), `c3e07ab` (Step 3 reading order), `5e13ba8` (Step 1 optional
  warp-advisory nits + legacy warp API test), plus this documentation commit.
