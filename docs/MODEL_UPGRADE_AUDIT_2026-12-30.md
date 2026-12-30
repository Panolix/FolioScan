# Model & Engine Upgrade Audit — 2026-12-30

Isolated A/B audit of late-2026 local OCR, layout, table and dewarping candidates for
Textbook-Scanner 1.4.10. All candidate packages, models, benchmark pages and result JSON
files live outside the repository under `/tmp/ts-upgrade-audit/`; this document is the only
repository file added. No production code, pins, lockfiles, specs, databases, source photo
folders or real libraries were modified, and no paid or remote inference APIs were used.

**Bottom line:** nothing tested is a clear quality upgrade worth a default pin change. The
1.4.10 baseline (RapidOCR 3.10.1, PP-OCRv6 `det_small` + `rec_medium`, PP-DocLayoutV4,
SLANet-plus, SyntheticDoc + UVDoc) is already on the latest RapidOCR release and on the top
PP-OCRv6 detection/recognition tier that is useful in this pipeline. The only zero-risk
maintenance change is a re-export of PP-DocLayoutV4 (identical weights/outputs). The
strongest optional candidate is `PP-OCRv6_rec_small`, but only with provider-aware handling:
it is substantially better on CPU while being **slower** than the current model under the
macOS CoreML path that production actually uses. All 470 repository tests still pass.

## 1. Verdict summary

| Candidate | Current → Tested | Key quality & reading-order delta | Speed, RSS & bundle impact | Verdict |
| --- | --- | --- | --- | --- |
| PP-OCRv6 `rec_small` (with `det_small`) | `rec_medium` → `rec_small` | 99.8% of current lines matched (13 missed / 11 extra of 5,467); mean line CER 0.0135; unordered F1 0.984; no order-engine change | CPU 53-page median 2.56 vs 5.60 s (2.2× faster), RSS 1,517 vs 2,051 MB (−26%), −55.4 MB. macOS CoreML 3.68 vs 2.07 s on 6-page subset (**1.8× slower**), RSS 4,407 vs 3,911 MB | **Optional** — CPU/low-memory profile only, after provider-aware routing; not a drop-in default |
| PP-OCRv6 `det_tiny` + `rec_tiny` | `det_small`+`rec_medium` → tiny/tiny | 97.1% lines matched; mean line CER 0.0269; 3.3% lines with >0.15 diff; F1 0.968; drops all `„`, half of `“`; visible German drift | CPU 1.16 s (4.8× faster), RSS 864 MB (−58%), −80.2 MB; CoreML 1.41 vs 2.07 s (slower) | **No-Go** for main OCR |
| PP-OCRv6 `det_medium` + `rec_medium` | `det_small`+`rec_medium` → det_medium+rec_medium | 98.1% lines matched but +409 extra / −105 missed lines; curved page CER 0.0295 vs 0.0037, min score 0.716; no order gain | CPU 5.46 vs 5.60 s (≈0), RSS 3,721 MB (+81%), +52.2 MB | **No-Go** |
| PP-DocLayoutV4 latest opset 17 re-export | rev `70eac53` → `beb3488` | 1,578/1,578 blocks identical; 100% label/IoU/order parity; zero quality or reading-order delta | 0.368 vs 0.369 s; RSS 763 vs 737 MB; −31.7 KB | **Optional** (maintenance-only refresh) |
| PP-DocLayoutV4 INT8 storage (fp32 compute) | fp32 → INT8 storage | Recall 98.9%, precision 99.0%, label 99.7%, mIoU 0.990, order pair 0.9913; exact order 73/79 pages (6 pages drift); 17 missed blocks | 0.356 vs 0.369 s (−3.5%), RSS 879 vs 737 MB (+19%), **−99.4 MB** | **Watchlist** — best bundle saver, needs real-page overlay/order + Lore regression |
| PP-DocLayoutV4 INT8 QDQ | fp32 → QDQ | Recall 95.0%, precision 97.1%, label 97.9%, mIoU 0.981, order pair 0.9886; exact order 61/79 pages; 50 missed + 44 extra blocks | 0.159 vs 0.369 s (2.3× faster), RSS 558 MB (−24%), −73.6 MB | **No-Go** (recall/order drift; third-party adapter) |
| Geometric XY-cut fallback | PP-DocLayoutV4 → heuristic | Exact region/order 6/22 vs 15/22; collapses multi-block prose/figures; only wins on the margin sidebar that layout drops | 0.144 s median/page | **No-Go** (keep only as emergency fallback) |
| RapidOCRLite 5.0.0a18 | RapidOCR 3.10.1 → RapidOCRLite | Not benchmarked (alpha, metadata/docs only); `import rapidocr` package conflict; experimental `lite` Indra weights are OpenRAIL-M | 17.7 MB wheel; base has no ONNX Runtime/OpenCV; runtime cost unknown | **Watchlist** |
| RT-DETR-L wireless table-cell detector | SLANet-plus → RT-DETR-L | Cells only: no rows/columns/spans. 16/15/15 cells >0.5 on the 3 test tables vs 15/17/15 SLANet cells; cannot replace table structure | 0.235 vs 0.039 s (6.1× slower), 129.4 vs 7.8 MB (+121.6 MB) | **No-Go** (not drop-in; no spans) |
| ArbDR ONNX (L/C/F-Net) | UVDoc / SyntheticDoc → ArbDR | Not quality-evaluated here (outputs generated only); would require porting upstream numpy geometry code | 3 stages ≈68 ms each; pipeline 303 ms fast / 546 ms adaptive per image; RSS 1,040 MB; 94.8 MB (net +31.4 MB vs both current dewarpers) | **Watchlist** |

No candidate earned **Go** as a new default. **Optional** items are safe but non-urgent;
**Watchlist** items have a plausible payoff but a concrete blocker (macOS CoreML behavior,
missing quality evidence, or licensing/alpha status).

### Key surprises and blockers

1. **CoreML reverses the OCR tier ranking on this Mac.** On the same 6-page subset, CoreML
   is 2.3× faster than CPU for the current `rec_medium` model (2.07 vs 4.85 s median) but
   2.5× slower for `rec_small` (3.68 vs 1.46 s) and 3.4× slower for tiny (1.41 vs 0.42 s).
   CoreML RSS is also much higher (3.9–6.8 GB vs 0.9–3.7 GB on CPU). Switching the default
   recognition model on macOS without provider-aware routing would trade a 55 MB disk saving
   for a large per-page regression and higher RAM.
2. **No OCR tier gives a quality leap.** `rec_small` is effectively quality-neutral
   (99.8% line match); `det_tiny+rec_tiny` and `det_medium+rec_medium` are regressions in
   different ways (accuracy vs fragmentation/RSS). `det_medium` even regresses on the curved
   German page, which is the failure mode textbook photos care about most.
3. **PP-DocLayoutV4 output #5 (`warp_params`) is fetched and thrown away.** Raw block quads
   are unreliable as boxes (mean quad IoU 0.295 vs AABB 0.558 on synthetic regions; quads
   cover only ~59% of block area), so collapsing to AABB is correct. But `warp_params`
   `[roll_deg, confidence, shear_deg, kx, ky]` responds to synthetic skew/perspective
   (roll ≈1.9–4.4° on 3° skew, `kx` −0.033 on perspective) and is a plausible free
   deskew/quality signal after calibrating the clean-page shear bias (−0.13 to −0.92°).
4. **Layout drops margin sidebars.** PP-DocLayoutV4 missed the `margin_sidebar` region on
   all four synthetic `sidebar_notes` variants (pair accuracy still 1.0 for remaining
   blocks); the geometric fallback captured it on three of them. This is a potential
   real-world gap for margin notes worth a targeted test.
5. **The macOS reading order is mostly production heuristic, not D²RO.** The production
   heuristic changes the raw D²RO order on 52/79 layout tasks (median Kendall τ = 0.944),
   so layout-model parity mostly preserves reading order and model upgrades cannot claim
   reading-order gains on their own.
6. **Packaging is all-or-nothing through `models.json`.** Any pin change must update the
   SHA-256, `data/<folder>/` files, `THIRD_PARTY_LICENSES.md`,
   `packaging/THIRD-PARTY-NOTICES.txt`, and pass the frozen smoke/regression workflows.
   All tested candidates are Apache-2.0, except the RapidOCRLite `lite` weights
   (OpenRAIL-M, not benchmarked). Windows DirectML and Linux GPU paths were not measured.

Audit host/tooling: Apple M1 Pro, 16 GB RAM, macOS 27.3; isolated venv Python 3.14.10 with
`rapidocr==3.10.1`, `onnxruntime==1.32.0`, `opencv-python-headless==5.1.0.95`,
`numpy==2.5.5`, `pillow==13.0.0`, `pypdfium2==5.16.1`, `requests==2.34.2`,
`rapidfuzz==4.0.1`. Repository base: release v1.4.10, commit `7ea00df`, clean working tree.

## 2. Pinned model inventory (verified)

All 13 entries in `src/textbook_scanner/models.json` were present in `data/` and matched
their pinned SHA-256. Total pinned model bytes: **350,525,359 B (334.3 MiB)**.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `rapidocr/PP-OCRv6_det_small.onnx` | 9,929,594 | `090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f` |
| `rapidocr/PP-OCRv6_rec_medium.onnx` | 76,629,984 | `eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b` |
| `uvdoc/UVDoc_grid.onnx` | 242,890 | `044b406398e8accf2b8c896043f22d318221e443bb095c55d184e97f3eb003f7` |
| `uvdoc/UVDoc_grid.onnx.data` | 31,588,352 | `3a58a04944e59578200d7b0ed02ccb3ade934e9d88efa21454fbb8b53fa40f02` |
| `syntheticdoc/SyntheticDoc_highres_121x177.onnx` | 31,597,452 | `8e64a29c1c7a8e027448059be809882bbc43e1f2b8bcf1568d372112c64d57ac` |
| `layout/PP-DocLayoutV4.onnx` | 136,864,450 | `88729081d05408c7435a0c8766dc62f03d655767cca220bae00742e7a0cdf49a` |
| `table/slanet-plus.onnx` | 7,758,305 | `d57a942af6a2f57d6a4a0372573c696a2379bf5857c45e2ac69993f3b334514b` |
| `tessdata/deu.traineddata` | 8,628,461 | `8407331d6aa0229dc927685c01a7938fc5a641d1a9524f74838cdac599f0d06e` |
| `tessdata/eng.traineddata` | 15,400,601 | `8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba` |
| `tessdata/osd.traineddata` | 10,562,727 | `9cf5d576fcc47564f11265841e5ca839001e7e6f38ff7f7aacf46d15a96b00ff` |
| `fuji_tether/palm_detection_mediapipe_2023feb.onnx` | 3,905,734 | `78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c` |
| `fuji_tether/handpose_estimation_mediapipe_2023feb.onnx` | 4,099,621 | `db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c` |
| `fuji_tether/docquadnet256-entropia-v4.onnx` | 13,317,188 | `700b533eb6069342c4ab661ac308c5cd38fefcf483443883d8375d3905ef9021` |

Current OCR pins are fetched from ModelScope `RapidAI/RapidOCR` tag `v3.10.0`. The
`v3.10.1` release contains byte-identical `PP-OCRv6_det_small.onnx` and
`PP-OCRv6_rec_medium.onnx`, so the repository is not behind on either model or the
RapidOCR package (3.10.1 is the latest PyPI release as of 2026-12-08).

### Audited candidates

| Candidate | Source / revision | Bytes | SHA-256 | License |
| --- | --- | ---: | --- | --- |
| `PP-OCRv6_det_tiny.onnx` | ModelScope `RapidAI/RapidOCR` v3.10.1 | 1,829,618 | `f42c0fbd294d95eac1a550e131b277dac97462c8025fa4b6c3cec1b7894bd3d5` | Apache-2.0 |
| `PP-OCRv6_rec_tiny.onnx` | ModelScope `RapidAI/RapidOCR` v3.10.1 | 4,489,813 | `e16e242de5937ad92609223f19bc2aff3727ee40b095f996907c24749bad251b` | Apache-2.0 |
| `PP-OCRv6_rec_small.onnx` | ModelScope `RapidAI/RapidOCR` v3.10.1 | 21,234,383 | `6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884` | Apache-2.0 |
| `PP-OCRv6_det_medium.onnx` | ModelScope `RapidAI/RapidOCR` v3.10.1 | 62,119,454 | `92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2` | Apache-2.0 |
| `PP-DocLayoutV4-latest.onnx` | HF `PaddlePaddle/PP-DocLayoutV4_onnx` rev `beb3488e0d7f3a3610d5dc9c2277de8fbdf40d1c` | 136,832,715 | `47e158c877ba082674a00463e01a52aa84917f3ba5a2c77731688c85eb4b6e75` | Apache-2.0 |
| `PP-DocLayoutV4-int8-storage.onnx` | HF `aloudreader/PP-DocLayoutV4-int8` rev `5c1ce8100c61c0e9793c6dd5bd04bb25d403e018` | 37,415,874 | `738292afe985a7ee4eaae4dbdc25afa1d1531ad210b995f39e7b3bc09f9e6111` | Apache-2.0 |
| `PP-DocLayoutV4-int8-v2.onnx` (QDQ) | HF `stefanj0/PP-DocLayoutV4-int8-onnx` rev `239d33140715256e6b41dc2b990396f4e903e8e8` | 63,312,950 | `1fb0d383267d168e4ce2d7970ad56264517d5538d149d24440f27cdbe01bd186` | Apache-2.0 |
| `rtdetr_wireless_cell_det.onnx` | HF `PaddlePaddle/RT-DETR-L_wireless_table_cell_det_onnx` rev `94c021be206064f0136ef1383fbd4b68b168fa61` | 129,353,461 | `47515940ec5c37156e09aa9acb20c4e7e22456cad6ce49473661f1762fb46a78` | Apache-2.0 |
| `arbdr_lnet.onnx` | HF `Chao-Yun/ArbDR` rev `7dea00e09849d6c7e91c9e525c9e79b8319d7fdc` (`deploy/models/`) | 31,601,034 | `9f18453c365465f45572d9506d551d1c5bedc0ff33731e8d0693be59ac647e18` | Apache-2.0 |
| `arbdr_cnet.onnx` | same | 31,600,170 | `1554c78b77d255fa2e1f2906b295f92fc4d98667ea927240ca143730398721ec` | Apache-2.0 |
| `arbdr_fnet.onnx` | same | 31,601,034 | `dfcec19e898859628c2eaea59cc6b4d8854f5038ee599a78de869851c2103cdd` | Apache-2.0 |
| RapidOCRLite 5.0.0a18 wheel (`rapidocr`) | PyPI, uploaded 2026-12-11, cp314 macOS arm64 | 17,679,357 | `54013f50efb4c943cb510b662d0925065d7a4838a18277c1ef92b01c70834841` | Package Apache-2.0; experimental `lite` Indra weights OpenRAIL-M |

ArbDR total ONNX payload = 94,802,238 B. The upstream HF repository ships RAFT weights
(64.1 MB) for evaluation only, which were not downloaded into the inference test.

## 3. Benchmark collections and method

### Synthetic set (38 pages)

`/tmp/ts-upgrade-audit/pages/` contains 7 deterministic ground-truth base pages and 31
degradation variants generated with `make_pages.py`:

- `corpus_prose`, `de_typography` (German quotes, umlauts, `ß`, em dash, footnotes),
  `two_col_mixed` (columns, callout, caption), `sidebar_notes` (margin sidebar),
  `worksheet_cards` (six cards), `spread_pages` (two-page spread), `figures_callouts`
  (images, captions, callout, footnote).
- Variants: `blur`, `glare`, `curve`, `skew3`, `lowres`, plus `persp` where applicable;
  page-kind region masks and expected reading order are stored in
  `pages/ground_truth.json`.
- OCR quality CER/WER was scored on the single-column pages (`corpus_prose`,
  `de_typography`, and their 5 variants each = 12 pages) where line-order text scoring is
  meaningful; multi-column pages were used for layout, latency and confidence.

### Real set (53 pages, read-only sources)

`/tmp/ts-upgrade-audit/real/bench/` with `real/bench_manifest.json`:

- **25 German camera captures** from `ownCloud/Captured Books`:
  17 `Entdecken und Verstehen 9-10 Cornelsen` spreads (`camera_spread`, DSCF4480–DSCF4588
  selected set) and 8 `Expedition Geschichte 1` worksheets (`camera_worksheet`). The final
  ~5–10 right pages of `Entdecken` and visibly smeared/out-of-focus captures were skipped
  as instructed.
- **28 English textbook PDF pages**, rendered via pypdfium2:
  10 `English G Access G9 Band 6` (with embedded PDF text as ground truth), 8 `Context –
  Sachsen – Ausgabe 2015`, 10 `Green Line 6 – Ausgabe Bayern`.
- Long side normalized to ≤2000 px (camera photos 2000×1333; PDF renders 1316×1800 or
  1350×1800). Source files were only read; derivatives live only in `/tmp`.

Limitations: single machine/run, no Windows DirectML or Linux GPU measurement, no
ground-truth transcription for camera/Context/Green Line pages (quality there is reported
relative to current production, except Access G9 PDF text). Layout A/B uses CPU provider on
all models to isolate model effects.

### OCR method

`ocr_engine_runner.py` mirrors production RapidOCR parameters (`max_side_len=2000`,
`return_word_box=True`, `use_cls=False`, `box_thresh=0.3`, `max_candidates=100000`,
PP-OCRv6 version, ch lang type). CPU runs use 8 intra-op / 1 inter-op threads; real 53-page
runs use one warm process (single timed run per page). CoreML runs mirror
`gpu.coreml_provider_options()` (MLProgram, CPUAndGPU, FastPrediction, flexible shapes,
float32 accumulation) with the cache redirected to `/tmp/ts-upgrade-audit/ml-cache`
(1 warm-up + 2 timed repeats on a 6-page subset). `maxrss` is process peak RSS.

### Layout method

`bench_layout.py` invokes the production PP-DocLayoutV4 wrapper and exact
`doclayout.py` post-processing on 79 tasks (26 synthetic + 53 real) with CPU execution and
8 threads; the QDQ model uses a small adapter for its custom input/output names. Metrics:
per-page median latency, process peak RSS, block matching (IoU ≥ 0.5), label agreement,
reading-order pair accuracy, exact order pages, and synthetic region-mask IoU/order against
ground truth. A separate read-only `bench_geom_fallback.py` scores the production geometric
fallback on the same 22 synthetic tasks that have valid region evaluation.

### Table and dewarp method

- `bench_table.py`: three generated tables (`wired_simple` 5×3 with gridlines,
  `wired_merged_header` with a colspan header and rowspan column, `wireless_simple` 5×3
  borderless); SLANet-plus via production `table_ocr.recognize_table_structure`, RT-DETR-L
  via raw ONNX Runtime, 3 timed runs after warm-up.
- `bench_dewarp.py`: fixed-size single-model latency for SyntheticDoc (`1×3×1440×1024` →
  `1×2×121×177`), UVDoc (`1×3×720×496` → `1×2×45×31`), and each ArbDR stage
  (`1×3×712×488` → `1×2×45×31`). Arbitrary-shape full pipeline measured with upstream
  `ArbDR/deploy/infer_onnx.py --benchmark --threads 8` on 4 images (3 synthetic variants +
  1 real worksheet), adaptive and `--fast_mode`; peak RSS via `/usr/bin/time -l`.

### Repository tests

`/Users/pano/Documents/GitHub/Textbook-Scanner/.venv/bin/python -m unittest discover -s tests -q`
→ **Ran 470 tests in 186.640s — OK (skipped=5)**. The audit made no production changes.

## 4. OCR tier results

### 4.1 Synthetic quality (CER / WER, case-sensitive, whitespace-normalized)

| Page | tiny | small | current (det_small+rec_medium) | medium (det_medium+rec_medium) |
| --- | --- | --- | --- | --- |
| `corpus_prose` + blur/glare/curve/skew3/lowres | 0.0000 / 0.0000 all | 0.0000 / 0.0000 all | 0.0000 / 0.0000 all | 0.0000 / 0.0000 all |
| `de_typography` | 0.0092 / 0.0470 | 0.0037 / 0.0268 | 0.0037 / 0.0268 | 0.0037 / 0.0268 |
| `de_typography__blur` | 0.0065 / 0.0403 | 0.0037 / 0.0268 | 0.0037 / 0.0268 | 0.0037 / 0.0268 |
| `de_typography__glare` | 0.0102 / 0.0470 | 0.0055 / 0.0268 | 0.0037 / 0.0268 | 0.0037 / 0.0268 |
| `de_typography__curve` | 0.0055 / 0.0336 | 0.0037 / 0.0268 | 0.0037 / 0.0268 | **0.0295 / 0.0940** |
| `de_typography__skew3` | 0.0055 / 0.0336 | 0.0037 / 0.0268 | 0.0037 / 0.0268 | 0.0037 / 0.0268 |
| `de_typography__lowres` | 0.0065 / 0.0336 | 0.0037 / 0.0268 | 0.0037 / 0.0268 | 0.0037 / 0.0268 |

Special characters on clean `de_typography` (ground truth counts in parentheses):
all tiers preserved `ä` (8), `ö` (6), `ü` (14), `ß` (9), `Ä` (1), `Ö` (2), `Ü` (3) and
`—` (1). All tiers **dropped the German opening quote `„` (4 → 0)**; tiny also dropped half
of the closing quote `“` (4 → 2), while small/current/medium kept all 4.

Median line confidence was 0.99–1.00 for every tier on these clean synthetic pages;
`det_medium` produced the only synthetic low-confidence outlier:
`de_typography__curve` min line score 0.716 and 5% of lines below 0.8, vs min 0.936 and 0%
below 0.8 for current. On `two_col_mixed__curve`, medium likewise had min score 0.642 and
6% below 0.8 vs current min 0.876 and 0% below 0.8.

### 4.2 Real 53-page OCR accuracy (CPU)

Relative to current production (`rec_medium`), geometry-matched lines:

| Tier | Matched lines | Missed / extra | Mean line CER vs current | Lines >0.15 diff | Unordered F1 median (min) | Page-text CER vs current (median / mean) |
| --- | --- | --- | --- | --- | --- | --- |
| tiny | 5,307 / 5,467 (97.1%) | 160 / 158 | 0.0269 | 175 (3.3%) | 0.9684 (0.8260) | 0.0316 / 0.0986 |
| small | 5,454 / 5,467 (99.8%) | 13 / 11 | 0.0135 | 68 (1.2%) | 0.9843 (0.8785) | 0.0030 / 0.0054 |
| medium | 5,362 / 5,467 (98.1%) | 105 / 409 | 0.0163 | 121 (2.3%) | 0.9884 (0.8333) | 0.0145 / 0.0892 |

- `small` is the only tier that stays essentially aligned with current (99.8% of lines,
  median page CER 0.0030, German 0.0031, English 0.0029). Its German median line CER is
  0.0154 vs English 0.0104.
- `tiny` drifts mainly on German pages (median page CER 0.1244 vs English 0.0140); worst
  pages are large two-page German spreads (`DSCF4580` 0.498, `DSCF4500` 0.458,
  `DSCF4514` 0.422, `DSCF4495` 0.413, `DSCF4588` 0.381). Much of this is geometry/line
  fragmentation, not just character recognition.
- `medium` adds 409 extra lines and drops 105 current lines (4.8% more lines overall),
  mostly on German pages; its English unordered F1 is slightly higher (0.9906 vs current
  baseline) but the German page-text drift median is 0.0919.

Line-confidence distribution over all real lines (5,465–5,771 lines per tier):

| Tier | Total lines | Median score | p10 | p05 | frac <0.8 | frac <0.72 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | 5,465 | 0.9837 | 0.9519 | 0.9278 | 1.7% | 1.1% |
| small | 5,465 | 0.9959 | 0.9755 | 0.9589 | 1.0% | 0.6% |
| current | 5,467 | 0.9988 | 0.9788 | 0.9620 | 0.8% | 0.6% |
| medium | 5,771 | 0.9987 | 0.9757 | 0.9530 | 1.2% | 0.8% |

No page in any tier had a mean OCR confidence below 0.90 (minimum page means: tiny 0.9249,
small 0.9450, current 0.9574, medium 0.9334). The sidecar's `ocr_low_confidence` flag uses
page-level confidence against `_LOW_OCR_CONF_THRESHOLD = 0.72` (`pipeline/build_pdf.py`), so
no tier would trigger it from these pages; the per-line `<0.72` column is a finer-grained
proxy and also stays below 1.1%. `small` lowers the typical line score slightly (p10
0.9755 vs 0.9788) while staying well above that threshold.

German special characters on the 25 real German pages (raw line text sums, no ground
truth): all tiers emitted **zero `„`**; counts for `ä/ö/ü/ß/“`: tiny 395/178/467/105/11,
small 421/183/467/103/2, current 421/183/468/105/3, medium 423/184/470/104/4. The real
corpus confirms the opening-quote blind spot is a RapidOCR/PP-OCRv6 family issue, not fixed
by model size.

### 4.3 Access G9 embedded-text ground truth (10 English pages)

- Ordered PDF-text CER is 0.013–0.782 and is dominated by reading-order/layout differences
  and hyphenation rather than character recognition; all four tiers are within ~0.02 of
  each other on every page (e.g. `p015` 0.510–0.522, `p234` 0.779–0.782). No tier improves
  ordered CER.
- Unordered bag-of-words F1 (whitespace tokens, lowercased) was also essentially flat:
  ranges tiny 0.747–0.977 (median 0.9575), small 0.758–0.978 (0.9585), current 0.789–0.978
  (0.9625), medium 0.791–0.979 (0.9460). `p234` (a vocabulary-style page) is the hardest
  for all tiers (~0.75–0.79 F1); current `rec_medium` retains a slight aggregate edge.

### 4.4 OCR latency, memory, and CoreML

CPU, all 53 real pages, one process per tier:

| Tier | Load | Median all | Median de / en | p90 | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| tiny | 0.14 s | 1.16 s | 1.41 / 0.80 s | 2.08 s | 864 MB |
| small | 0.08 s | 2.56 s | 3.84 / 2.52 s | 4.89 s | 1,517 MB |
| current | 0.14 s | 5.60 s | 7.58 / 5.24 s | 9.46 s | 2,051 MB |
| medium | 0.11 s | 5.46 s | 7.62 / 5.40 s | 11.13 s | 3,721 MB |

(Latency is RapidOCR engine time per page; it excludes PDF assembly, OCRmyPDF overhead,
layout and dewarp. Production macOS runs RapidOCR over CoreML and parallelizes with worker
processes, so these CPU figures are a model-to-model comparison, not end-to-end app time.)

Synthetic quality-set latency (same warm protocol, CPU): tiny 0.42 s clean / 0.35 s
degraded; small 1.50 / 0.93 s; current 5.41 / 2.59 s; medium 6.24 / 4.25 s.

CoreML vs CPU on the same 6-page subset (1 warm-up + 2 repeats for CoreML; RSS is process
peak for CoreML):

| Tier | CoreML median | CPU median same pages | CoreML RSS | CoreML model cache |
| --- | ---: | ---: | ---: | ---: |
| tiny | 1.413 s | 0.421 s | 4,003 MB | 12 MB |
| small | 3.675 s | 1.456 s | 4,407 MB | 60 MB |
| current | 2.069 s | 4.845 s | 3,911 MB | 165 MB |
| medium | 2.731 s | 5.301 s | 6,822 MB | 265 MB |

CoreML vs CPU OCR text is byte-identical on all six pages for every tier (`textCER = 0.0`),
and line/text outputs match the CPU quality measurements (e.g. current `de_entdecken_DSCF4483`
193 lines, mean score 0.9938). CoreML engine load took 0.85–1.84 s in these runs (cache
redirected to `/tmp`). The crossover is
clear: CoreML pays off for the large `rec_medium` model but is a 2–3× latency regression for
`small`/`tiny`, and `medium` needs 6.8 GB peak RSS in one process on a 16 GB machine.

### 4.5 OCR verdicts

- **`rec_small` — Optional.** Quality is virtually unchanged on real pages (99.8% line
  match; mean CER 0.0135 vs current; no reading-order change) and it delivers a real CPU
  win (2.2× faster, −26% RSS, −55.4 MB model). The frozen-bundle fallback for shipping
  only `rec_small` already exists (`models.bundled_rapidocr_rec_type` prefers `medium` and
  falls back to `small`; `pipeline/ocr.py` skips ensuring `rec_medium` when only `small` is
  bundled). But on the production macOS CoreML path it is slower than current and uses
  more RSS, and Windows DML is unmeasured. Adopt only as an opt-in CPU/low-memory profile
  or platform-specific default after provider-aware routing is implemented and benchmarked
  end-to-end.
- **`det_tiny + rec_tiny` — No-Go.** Fast and tiny, but measurable accuracy loss (3.3% lines
  materially changed, German drift, quote loss). Not acceptable for main OCR.
- **`det_medium + rec_medium` — No-Go.** No speed gain, +81% RSS, +52 MB, line
  fragmentation (+409 lines) and a curved-page regression. The current `det_small` is the
  better detector at this scale.

## 5. Layout A/B results (PP-DocLayoutV4)

CPU, 8 threads, 79 tasks (26 synthetic variants + 53 real pages). Production
post-processing from `src/textbook_scanner/pipeline/doclayout.py` was used for all variants.

| Model | Load | Median synthetic | Median real | p90 real | Peak RSS | vs pinned |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| pinned `70eac53` op15/16 | 0.197 s | 0.362 s | 0.369 s | 0.414 s | 737 MB | baseline |
| latest `beb3488` opset 17 | 0.188 s | 0.362 s | 0.368 s | 0.395 s | 763 MB | exact parity |
| INT8 storage | 0.160 s | 0.359 s | 0.356 s | 0.367 s | 879 MB | near parity |
| INT8 QDQ (v2) | 0.176 s | 0.160 s | 0.159 s | 0.162 s | 558 MB | degraded recall |

Parity over all 1,578 baseline blocks / 79 tasks:

| Candidate | Recall | Precision | Label agreement | Mean IoU | Order pair acc | Exact-order pages | `warp_params` median max abs delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| latest opset 17 | 1.000 | 1.000 | 1.000 | 1.000 | 1.0000 | 79/79 | 0.000 |
| INT8 storage | 0.989 | 0.990 | 0.997 | 0.990 | 0.9913 | 73/79 | 0.049 |
| INT8 QDQ | 0.950 | 0.971 | 0.979 | 0.981 | 0.9886 | 61/79 | 0.117 |

### Synthetic region and reading-order accuracy

- Pinned PP-DocLayoutV4 achieved exact region/order on **15/22** valid synthetic tasks
  (mean pair accuracy 0.9827). Failures are localized: `spread_pages` and
  `spread_pages__curve` interleave the right title before left body (pair 0.833),
  `figures_callouts__skew3` swaps the caption/body pair (pair 0.952), and
  `sidebar_notes` (all 4 variants) drops `margin_sidebar` while keeping remaining order
  1.0.
- All three layout candidates keep the same synthetic exact-order score (15/22) and mean
  pair accuracy (0.9827); differences are only block counts/IoU. INT8 storage misses 2–4
  blocks on some synthetic variants; QDQ misses more, including 50 blocks across real pages.
- **Geometric fallback:** exact region/order on only **6/22** valid synthetic tasks
  (pair accuracy 1.0 where it detects the right blocks, but it merges/collapses blocks).
  It preserved `sidebar_notes` on 3 variants where layout dropped the margin sidebar, but
  collapsed `corpus_prose`, `de_typography`, `figures_callouts`, `two_col_mixed` callout/
  caption blocks and several skewed variants. Median fallback latency 0.144 s/page. It
  remains a reasonable emergency path but is not an upgrade or an equal alternative.

### Quads, `warp_params`, and reading order

- Raw quads are not usable as OCR boxes without further processing: on synthetic region
  masks, mean quad IoU is 0.295 vs 0.558 for AABB; mean quad area is only 0.59× the AABB
  area. The production quad→AABB collapse is therefore the right choice.
- `PP-DocLayoutV4` outputs six tensors; the wrapper uses boxes/count/indices/D²RO/successor
  (`outs[0..4]`) and ignores `outs[5]` (`warp_params` = `[roll_deg, explicit_conf,
  shear_deg, kx, ky]`). On synthetic variants, `warp_params` does react to the perturbations:
  roll is ~−0.2…0.12° on clean pages, ~1.83–4.36° on `__skew3`; `kx` moves to −0.033 on
  perspective pages. However, clean pages already show a shear bias of ~−0.13…−0.92°, so
  using it as a deskew or quality signal needs calibration and an A/B against the existing
  dewarp/skew logic before it can be trusted. Worth prototyping as a zero-cost internal
  signal; not a model change.
- On real pages, production heuristic post-processing changes the raw D²RO order on 52 of
  79 tasks, with median Kendall τ = 0.944 between raw D²RO and final order. Reading order is
  therefore largely determined by repository heuristics; layout model swaps can only change
  it through block detection/region differences, and none of the candidates improves
  synthetic order exactness.

### Layout verdicts

- **Latest opset 17 re-export — Optional (maintenance only).** Numerically identical blocks,
  labels, order and `warp_params`, 31.7 KB smaller, same speed (RSS +26 MB is within noise).
  Take it only when already touching the layout pin/release, with fresh SHA + smoke tests.
- **INT8 storage — Watchlist.** Largest safe-looking bundle reduction (−99.4 MB, −73% of the
  layout model) at 3.5% faster CPU and 98.9% recall, but it changes block membership on 6
  real pages, drops margin/small blocks, needs +142 MB RSS, and requires a new third-party
  attribution. Gate on a real-page block-overlay review, OCR text comparison, and Lore
  sidecar regression before adopting.
- **INT8 QDQ — No-Go.** Faster and smaller, but 5% block recall loss, 18/79 pages with
  order differences, and a custom input/output interface needing an adapter; not acceptable
  for an app whose sidecar flags depend on block-level confidence/layout.

## 6. Table structure results

| Model | Bytes | Load | `wired_simple` | `wired_merged_header` | `wireless_simple` | Output |
| --- | ---: | ---: | --- | --- | --- | --- |
| SLANet-plus (current) | 7,758,305 | 0.044 s | 0.0385 s, 5×3, 15 cells | 0.0391 s, 6×3, 17 cells (with spans) | 0.0376 s, 5×3, 15 cells | row/col index, rowspan/colspan |
| RT-DETR-L wireless cells | 129,353,461 | 0.157 s | 0.2365 s, 16 cells >0.5 | 0.2342 s, 15 cells >0.5 | 0.2348 s, 15 cells >0.5 | boxes/scores only; no rows, cols or spans |

RT-DETR-L is a cell detector, not a table-structure model: it cannot emit row/column
indices or merged-cell spans, so it cannot replace SLANet-plus without a new post-processing
layer. It is also 16.7× larger (+121.6 MB) and 6.1× slower, with inconsistent cell counts
(16 on a 15-cell simple table; 15 on a merged-header table where SLANet reports 17 span
cells). **No-Go** as a SLANet-plus replacement; not justified even as an auxiliary
wireless-table detector at this bundle/latency cost.

## 7. Dewarp / rectification results

| Model | Bytes | Input → output | Median latency | Notes |
| --- | ---: | --- | ---: | --- |
| UVDoc grid (current) | 31,831,242 | 1×3×720×496 → 1×2×45×31 | 0.068 s | Apache-2.0 export of MIT UVDoc |
| SyntheticDoc highres (current) | 31,597,452 | 1×3×1440×1024 → 1×2×121×177 | 0.250 s | MIT model |
| ArbDR L/C/F-Net ONNX | 94,802,238 | 1×3×712×488 → 1×2×45×31 each | L 0.068 s, C 0.067 s, F 0.067 s | each stage separately, CPU 8 threads |

Full ArbDR pipeline on 4 images (3 synthetic curve/perspective + 1 real worksheet, 8 CPU
threads):

| Mode | Avg iterations | Stage breakdown | Avg time/image | Wall for 4 images | Peak RSS |
| --- | ---: | --- | ---: | ---: | ---: |
| adaptive | 1.25 | L 73 ms, C 74 ms, F 321 ms, remap 70 ms | 546.5 ms | ~2.4 s | — |
| `--fast_mode` | 1.00 | L 72 ms, C 74 ms, F 79 ms, remap 71 ms | 303.3 ms | 1.70 s | 1,040 MB |

ArbDR is Apache-2.0 (upstream repo and HF model card) and runs cleanly from the upstream
`deploy/infer_onnx.py`, but it would add a third dewarping stack (94.8 MB, or a net
+31.4 MB if it replaced both UVDoc and SyntheticDoc), needs the upstream numpy geometry
code ported into the repository, and its fast mode (303 ms) is slower than SyntheticDoc
alone while adaptive mode is slower still. This audit did not measure whether ArbDR
improves OCR CER after rectification on the curved/perspective real captures, so there is
no quality case yet. **Watchlist**: revisit only if a real curved-page OCR gap is
demonstrated and a dewarp A/B with OCR-after-dewarp quality is run.

## 8. RapidOCRLite 5.0.0a18

Evaluated from PyPI metadata and package documentation only (not installed or benchmarked):

- PyPI release 5.0.0a18 on 2026-12-11, Apache-2.0 package license, cp314 macOS arm64 wheel
  17,679,357 B, SHA-256 `54013f50efb4c943cb510b662d0925065d7a4838a18277c1ef92b01c70834841`.
- Base wheel has no ONNX Runtime or OpenCV dependency and a different inference stack; the
  distribution/import name is `rapidocr`, which collides with RapidOCR 3.10.1 in the same
  environment.
- The experimental `model_type="lite"` path uses Indra weights under OpenRAIL-M, whose use
  restrictions would need explicit license addition and review; they are not a drop-in
  replacement for the Apache-2.0 PP-OCRv6 weights.
- Pre-release status, unmeasured quality/latency on our corpus, import collision and the
  restricted license make this **Watchlist** only. Re-evaluate after a stable release and
  with a license-clean model that can be benchmarked under the same OCR harness.

## 9. Packaging, licenses and release impact

`scripts/bundle_inputs.py` collects every entry in `src/textbook_scanner/models.json` after
SHA verification (tessdata from `data/tessdata`, other entries from `data/<folder>` and
`models/` for `fuji_tether`). The frozen app therefore grows or shrinks by the raw model
deltas, and any change requires a `models.json` edit, updated SHA-256, third-party notices
update, and frozen OCR/regression smoke runs.

Current local macOS artifact reference: `dist/Textbook Scanner.app` = 741 MB; latest local
release zip (`TextbookScanner-1.4.6-macOS-arm64.zip`) = 502 MB. Models inside the repository
total 334.3 MiB (350,525,359 B).

| Change | Raw model delta | Effect on bundle | License/notice action |
| --- | ---: | --- | --- |
| Replace `rec_medium` with `rec_small` | −55,395,601 B (−52.8 MiB) | ~55 MB smaller app; zip shrinks less due to compression | Update `THIRD_PARTY_LICENSES.md` RapidOCR/PP-OCRv6 list (`rec_medium` → `rec_small`), notices, `models.json` SHA + URL |
| Replace det+rec with tiny/tiny | −80,240,147 B (−76.5 MiB) | ~80 MB smaller app | Same notice update to `det_tiny`/`rec_tiny` |
| Replace `det_small` with `det_medium` | +52,189,860 B (+49.8 MiB) | ~52 MB larger app | Update notices/SHA; not recommended |
| Replace layout with latest opset 17 | −31,735 B | negligible | SHA/URL update only (same PP-DocLayoutV4 attribution) |
| Replace layout with INT8 storage | −99,448,576 B (−94.8 MiB) | ~99 MB smaller app | Add `aloudreader/PP-DocLayoutV4-int8` attribution (Apache-2.0) alongside PaddlePaddle notice |
| Replace layout with INT8 QDQ | −73,551,500 B (−70.1 MiB) | ~74 MB smaller app | Add `stefanj0/PP-DocLayoutV4-int8-onnx` attribution (Apache-2.0); custom I/O adapter |
| Add RT-DETR-L alongside SLANet | +129,353,461 B (+123.4 MiB) | ~129 MB larger app | Add PaddlePaddle RT-DETR-L notice; not recommended |
| Replace both dewarpers with ArbDR | +31,373,544 B net (+90.4 MiB additive) | ~31 MB larger if replacing UVDoc+SyntheticDoc; ~95 MB if additive | Add Chao-Yun/ArbDR Apache-2.0 notice; remove/retain UVDoc/SyntheticDoc notices accordingly |
| Adopt RapidOCRLite | n/a (separate package) | changes runtime dependency set | Package Apache-2.0; `lite` weights OpenRAIL-M if used |

Additional packaging details:

- On macOS the CoreML cache is separate from the bundle and regenerates per model set
  (observed temp cache footprints: 12 MB tiny, 60 MB `rec_small`, 165 MB current,
  265 MB `det_medium`+`rec_medium`). A model switch forces a new cache build; disk usage in
  the app data directory changes accordingly.
- All candidate ONNX files tested are Apache-2.0, matching the existing model licensing
  pattern (UVDoc/SyntheticDoc models are MIT with Apache-2.0 exports). No GPL/AGPL
  dependency was introduced by any tested candidate; RapidOCRLite's `lite` weights are the
  only restricted-license item and were not bundled.
- The `rec_small` swap is already supported by existing code: `models.py` prefers
  `rec_medium` but falls back to `rec_small`, and `pipeline/ocr.py` skips ensuring
  `rec_medium` when a frozen bundle ships only `rec_small`. By contrast, `det_tiny`,
  `rec_tiny` and `det_medium` would need model-name/type wiring (`ocr_layout.py` currently
  hardcodes `Det.model_type="small"` and `ocr.py` ensures `det_small` plus one of the two
  supported rec tiers). Layout needs only a pin/URL swap for the official opset-17
  re-export, whereas INT8 QDQ needs an adapter and RT-DETR/ArbDR need new pipeline
  components. Any default change must be validated in the Windows and Linux packaging
  workflows, which were out of scope on this machine.

## 10. Lore sidecar contract

The Lore handoff does not change with any candidate model:

- `pipeline/build_pdf.py::build_lore_sidecar` writes `producer="textbook-scanner"`,
  `schema_version=1`, and per-page entries keyed by `pdf_page`, including comma-separated
  `flags` (such as `glare_clipped`, `glare_detected`, `low_edge_confidence`,
  `ocr_low_confidence`) and optional `glare_bbox_norm` from the page's `.glare.json`.
- `Lore/crates/lore-extract/src/pipeline.rs` copies `<pdf>.lore-sidecar.json` to
  `scanner-sidecar.json`; `Lore/crates/lore-core/src/rescue.rs` and `health.rs` read the
  producer/schema/pages/flags/`glare_bbox_norm`. Glare ROI depends on the separate glare
  detection artifact, not on OCR or layout model choice, so OCR tier swaps do not alter
  glare handling.
- OCR tier effect on review flags is expected to be minimal: `ocr_low_confidence` is raised
  from page-level confidence against `_LOW_OCR_CONF_THRESHOLD = 0.72`
  (`pipeline/build_pdf.py`), and no tier had any page mean OCR confidence below 0.90. The
  per-line fraction below 0.72 stayed 0.6–1.1% (small/current 0.6%, tiny 1.1%, medium
  0.8%); `rec_small` changes line confidence only marginally (median 0.9959 vs 0.9988).
- Layout changes are the only ones that could alter block ordering or region coverage
  feeding page text/layout metadata; INT8 storage/QDQ show block/order drift on 6/79 and
  18/79 pages respectively, so any layout adoption must include a sidecar-equivalence
  check plus OCR text-order comparison on real pages.

If `rec_small` is later adopted as an optional profile, no sidecar schema or migration work
is needed; it only changes stored OCR text/confidence values within the existing contract.

## 11. Prioritized recommendations

1. **Keep the current pins as defaults.** No tested candidate is a clear quality upgrade;
   do not change `models.json`, `pyproject.toml`, `uv.lock`, or bundled models on this
   evidence. Re-verify by running the normal test suite and frozen smoke workflows after
   any future pin change.
2. **If speed/memory/bundle on CPU becomes a priority, prototype `rec_small` as an opt-in
   low-memory/CPU profile.** Do not flip the macOS default first: make OCR provider
   selection model-aware (current `rec_medium` wants CoreML; `rec_small` wants CPU on M1
   Pro), then benchmark Windows DirectML and Linux CPU, and compare OCR text + Lore flags
   before considering it a default. Adopting it as a default also requires dropping
   `rec_medium` to realize the 55 MB saving; keeping both adds 21 MB.
3. **Keep PP-DocLayoutV4 as is; put INT8 storage on the watchlist for bundle reduction.**
   If the ~99 MB saving matters, run a dedicated layout experiment comparing overlays,
   block counts, reading order and OCR text on the real 53-page corpus (plus Lore sidecar
   diff). Only accept if the 1.1% missed blocks and 6-page order drift are acceptable.
   Skip QDQ. Take the opset-17 re-export opportunistically as a maintenance update.
4. **Prototype two zero-cost in-repo improvements exposed by the audit:**
   (a) calibrate and evaluate `warp_params` (`outs[5]`) as a deskew/quality signal, and
   (b) improve margin-sidebar/minor-region retention where the layout model drops blocks
   (e.g. fallback region recovery without disturbing D²RO order). Both can be tested
   read-only against the synthetic/real manifest before any production change.
5. **Keep SLANet-plus and the current dewarp stack.** Revisit ArbDR only if a real-page
   curved/perspective OCR quality gap is measured and a full OCR-after-dewarp A/B favors
   it; RT-DETR-L is No-Go for table structure; re-check RapidOCRLite at a stable release
   with license-clean weights.
6. **When any change is accepted**, update the model file, URL and SHA-256 in
   `models.json`, the matching entries in `THIRD_PARTY_LICENSES.md` and
   `packaging/THIRD-PARTY-NOTICES.txt`, then run the unit suite plus packaged OCR smoke and
   release checks on macOS/Windows/Linux.

## 12. Reproduction

Temporary artifacts lived at `/tmp/ts-upgrade-audit/` (≈2.1 GB including venv, models,
pages and results) and were removed after the verified follow-ups to reclaim disk space.
The commands below are recorded for reproduction from that directory with the isolated
venv:

```bash
cd /tmp/ts-upgrade-audit

PAGES=$(./venv-ppocrv6/bin/python -c \
  "import json;print(','.join(e['path'] for e in json.load(open('real/bench_manifest.json'))))")
CORE_PAGES="pages/de_typography.png,pages/two_col_mixed.png,pages/figures_callouts.png,real/bench/de_entdecken_DSCF4483.jpg,real/bench/en_access_g9_p030.jpg,real/bench/en_context_sachsen_p053.jpg"

# OCR quality / latency (CPU), all 53 real pages
./venv-ppocrv6/bin/python ocr_engine_runner.py \
  --det models/ppocr/PP-OCRv6_det_small.onnx \
  --rec models/ppocr/PP-OCRv6_rec_small.onnx \
  --provider cpu --pages "$PAGES" --repeats 1 --warmup 0 \
  --out results/ocr/real_small_cpu.json
./venv-ppocrv6/bin/python analyze_real.py     # real accuracy/latency tables
./venv-ppocrv6/bin/python analyze_ocr.py      # synthetic CER/WER/confidence
# tiny/current/medium CPU runs: see run_real_heavy.sh and results/ocr/real_*_cpu.json

# OCR CoreML (6-page subset, cache in /tmp)
./venv-ppocrv6/bin/python ocr_engine_runner.py \
  --det models/ppocr/PP-OCRv6_det_small.onnx \
  --rec models/ppocr/PP-OCRv6_rec_small.onnx \
  --provider coreml --pages "$CORE_PAGES" --repeats 2 --warmup 1 \
  --out results/ocr/coreml_small.json
./venv-ppocrv6/bin/python analyze_coreml.py

# Layout A/B (all 4 models x 79 tasks, CPU)
for m in pinned_opset16 latest_opset17 int8_storage int8_qdq; do
  ./venv-ppocrv6/bin/python bench_layout.py --model $m --provider cpu \
    --synthetic --real --repeats 1 --out results/layout_${m}_cpu.json
done
./venv-ppocrv6/bin/python analyze_layout.py
./venv-ppocrv6/bin/python bench_quads.py
/Users/pano/Documents/GitHub/Textbook-Scanner/.venv/bin/python bench_geom_fallback.py

# Tables and dewarp
./venv-ppocrv6/bin/python bench_table.py
./venv-ppocrv6/bin/python bench_dewarp.py
./venv-ppocrv6/bin/python ArbDR/deploy/infer_onnx.py --input results/dewarp/arbdr_in \
  --output results/dewarp/arbdr_out --threads 8 --benchmark
./venv-ppocrv6/bin/python ArbDR/deploy/infer_onnx.py --input results/dewarp/arbdr_in \
  --output results/dewarp/arbdr_out_fast --threads 8 --fast_mode --benchmark

# Repository regression suite (read-only against production code)
cd /Users/pano/Documents/GitHub/Textbook-Scanner
.venv/bin/python -m unittest discover -s tests -q
```

Model download URLs and checksums are recorded in section 2; page sources and selections
are described by `copy_real.py`, `make_pages.py`, `real/bench_manifest.json` and
`pages/ground_truth.json`. Result JSONs and logs were under
`/tmp/ts-upgrade-audit/results/` before that temporary directory was removed after the
follow-ups.

## 13. Verified zero-cost follow-ups (2026-12-30)

Follow-up work stayed read-only against the same 38 synthetic + 53 real pages. No model
files, `models.json`, `pyproject.toml`, `uv.lock`, packaging specs, or the Lore sidecar
contract (`build_lore_sidecar`, schema/version/flags/`glare_bbox_norm`) changed. Model
pins remain `RapidOCR 3.10.1`, `PP-OCRv6_det_small.onnx` + `PP-OCRv6_rec_medium.onnx`,
`PP-DocLayoutV4.onnx`, `slanet-plus.onnx`, and `SyntheticDoc` + `UVDoc`.

### 13.1 `warp_params` calibration and diagnostic telemetry (Go, diagnostics only)

The fifth PP-DocLayoutV4 output `[roll_deg, roll_confidence, shear_deg, kx, ky]` was
measured on all 91 pages (raw output shape `1x5`; `roll_confidence` is identically `1.00`
on every page, so it carries no ranking signal).

| Group | n | roll median | max abs roll | max abs kx | Flags at roll >= 0.5 / kx >= 0.010 |
| --- | ---: | ---: | ---: | ---: | --- |
| Flat English PDF renders | 28 | 0.02° | 0.33° | 0.0056 | 0/28 / 0/28 |
| Clean + blur/glare/curve/lowres synthetic | 19 | -0.01° | 0.26° | 0.0063 | 0/19 / 0/19 |
| Synthetic `skew3` (3° injected) | 7 | 2.05° | 4.36° (range 1.86–4.36) | 0.0080 | 7/7 / 0/7 |
| Synthetic perspective | 5 | -0.82° | 1.22° | 0.0332 (range 0.0123–0.0332) | 5/5 / 5/5 |
| Synthetic curve | 7 | -0.36° | 0.77° | 0.0057 | 2/7 / 0/7 |
| Real camera German pages | 25 | 0.30° | 1.42° (p95 1.37°) | 0.0338 | 14/25 (8/10 overlap with abs deskew >= 0.25) / 7/25 |

Threshold scan (false-positive rate on flat/clean groups, recall on synthetic perturbations):

| Threshold | Flat PDF FP | Clean/degraded FP | Skew3 TP | Curve TP | Perspective TP | Camera flagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| roll >= 0.50 | 0/28 | 0/19 | 7/7 | 2/7 | 5/5 | 14/25 |
| roll >= 0.75 | 0/28 | 0/19 | 7/7 | 1/7 | 3/5 | 7/25 |
| roll >= 1.00 | 0/28 | 0/19 | 7/7 | 0/7 | 1/5 | 4/25 |
| kx >= 0.005 | 2/28 | 3/19 | 0/7 | 0/7 | 5/5 | 13/25 |
| kx >= 0.010 | 0/28 | 0/19 | 0/7 | 0/7 | 5/5 | 7/25 |
| kx >= 0.015 | 0/28 | 0/19 | 0/7 | 0/7 | 4/5 | 3/25 |

Decisions and implementation:

- **Chosen advisory thresholds:** `|roll_deg| >= 0.5` → `layout_skew_suspected`;
  `|kx| >= 0.010` → `layout_keystone_suspected`. Both have zero false positives on all 28
  flat English PDFs and all 19 clean/degraded synthetic pages, while catching all synthetic
  3° skew (roll) or perspective (kx) pages.
- **Excluded signals:** `shear_deg` (clean/degraded FP 4/19 at >=1.0, skew3 TP only 2/7 at
  >=2.0), `ky` (clean synthetic max 0.0193 exceeds perspective max 0.0036; threshold 0.005
  flags 7/19 clean pages), and `roll_confidence` (always 1.00). `ky` is recorded for
  telemetry but never flagged.
- **Diagnostics only:** no auto-deskew/rotate/rectify geometry change. Implementation adds
  `LayoutWarpParams`/`parse_warp_params`/`detect_layout_with_warp` in `doclayout.py`,
  `qa.layout_warp_advisory`, per-page `.warp.json` telemetry in `ocr_layout.py`, and an
  optional `layout_warp` entry per page check in `out/report.json`. Legacy five-output
  models, missing/malformed/non-finite warp tensors, and mocked `detect_layout` callers
  remain backward compatible.

### 13.2 Real-page margin-sidebar and uncovered OCR audit (Go, minimal recovery)

Baseline production layout (`_detect_layout_plan` with its existing uncovered-text
recovery) on the 53 real pages produced 5,467 OCR lines: 122 lines (1,857 chars) lay
outside model blocks before recovery, with dispositions **41 kept_post_recovery, 24
kept_crop_padding, 57 dropped_or_outside_blocks** (27 camera_spread/441 chars, 5
camera_worksheet/13 chars, 25 pdf_render/41 chars). There were 27 pages with >=1 uncovered
line, 17 with >=2, 10 with >=25 chars, and 13 pages with qualifying coherent clusters (20
clusters). No page was single-pass. Worst pages (uncovered lines/chars): `en_context_sachsen_p036`
14/601 (all kept post-recovery), `de_entdecken_DSCF4514` 20/421 (19 dropped), `en_greenline6_p218`
10/242 (all kept), `de_expedition_page_0018` 5/108 (1 dropped), `en_access_g9_p117` 1/75
(kept), `de_entdecken_DSCF4588` 9/68 (6 dropped), then 9 smaller pages <= 56 chars.

Root cause on the two substantive German pages was not the OCR model: dense text inside
light/pastel callout or timeline panels caused `_analyze_page_elements` to detect a large
"art" box that swallowed glyph components before `_recover_uncovered_text_blocks` could
see them. On raw `DSCF4514` the art box covered ~90% of the page and the analyzer returned
1 word (vs 1,417 with the fix), so the party chart and Staatsvertrag callout were never
offered for recovery.

Implemented a conservative flat-panel carve-out in `_analyze_page_elements`: photo-like
art is still skipped; flat light panels with a dominant bright background, limited
midtone clutter, and some dark ink are allowed to contribute words; per-component strong
ink contrast (`diff >= 55`) and a tiny dot/tick word-width filter (`< 1.2 * med_h` inside
flat panels) reject page-shadow noise and timeline ticks. Existing
`_recover_uncovered_text_blocks` then recovers missed blocks with no duplicate lines.

Before/after on the 53 real pages:

- Only **2/53 pages changed** (both raw German camera spreads); 51 pages including **all
  28 flat English PDFs** were byte-for-byte unchanged in layout blocks.
- **4 blocks total added**: `DSCF4514` gained 3 blocks covering 19 OCR lines (18 previously
  dropped + 1 already kept only by crop padding): party legend (12 lines), `BR Deutschland -
  DDR` / `Die wichtigsten Vertragsinhalte` (2), Finanzzuweisungen note (5); 1 dropped line
  (`Staatsvertrag`) remains outside block centers. `DSCF4588` gained 1 block covering 2
  dropped lines (`ab 1970`, `Sozial- und Wirt-`); 4 dropped lines remain (years
  2000/1990/1950 and `RAF`).
- **20 previously dropped lines recovered** corpus-wide (57 → 37 dropped outside blocks);
  zero OCR lines have centers inside >1 block and none of the added blocks overlaps an
  existing block.
- Caveat: these benchmark camera pages are raw two-page photos; production preprocessing
  splits/levels/warps spreads first. On naive 50/50 split halves, baseline still left 8
  lines uncovered on `DSCF4514` and 4 on `DSCF4588`; the final fix leaves 6 and 4
  respectively. The Go verdict is for the verified production `ocr_layout.py` drop/recovery
  gap and this minimal fix, not a claim of full recovery on preprocessed spreads.
- Tests added for dense flat-panel word recovery without duplicates and for the warp
  telemetry contract.

### 13.3 German `„` quote diagnostic (log-only, no product rewrite)

Tesseract `deu --psm 3` cross-check on the 25 real German pages detected **101 opening `„`
characters on 21/25 pages** (97 matched text lines). Cached production PP-OCRv6 output on
the same pages contains **0 `„`**, plus `"` 113, `'` 7, `“` 3. Across the 97 matched lines
none retained `„`: 72 dropped or glued the opening quote to the next word (including
line-start cases), 8 replaced it with a comma (e.g. `(„Kopfgeld“)` → `(,Kopfgeld")`), 6
dropped it after a colon, 2 after period/dash, 1 after `(`, and 8 involved line/word
reflow. Closing quotes are inconsistently normalized to ASCII `"` on real scans.
Examples: `„Umsiedler“ oder „Neubürger“` → `Umsiedler" oder Neubürger"`;
`sagte: „Ich schenke ...` → `sagte: Ich schenke ...`.

Determinism checks: on synthetic `de_typography` ground truth (`„` 4, closing `“` 4),
all PP-OCRv6 tiers emitted 0 `„` (closing `“` kept 4/4 for small/current/medium, 2/4 for
tiny), while Tesseract `deu` re-read all 4 `„` correctly. The mixed English/German line
`The constitution guarantees „Meinungsfreiheit“.` also loses `„` in OCR, so this is a
PP-OCRv6 family character blind spot rather than a German-only dictionary issue. Verdict:
**log-only diagnostic**; no speculative regex/quote rewriting was added.

### 13.4 Verification and cleanup

- Full repository suite: `475 tests OK (skipped=5)` (5 new tests covering malformed/legacy
  warp outputs, calibrated advisory thresholds, per-page telemetry round-trip, and dense
  flat-panel recovery without duplicates).
- Untouched verification targets: `src/textbook_scanner/models.json`, `pyproject.toml`,
  `uv.lock`, packaging `.spec` files, and `pipeline/build_pdf.py::build_lore_sidecar` /
  `scanner-sidecar.json` schema.
- `/tmp/ts-upgrade-audit/` (2.1 GB) was removed after capturing all numbers above; no
  temporary files remain in the workspace.
