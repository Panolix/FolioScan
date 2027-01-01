# FolioScan

<p align="center">
  <img src="assets/FolioScan.png" width="120" alt="FolioScan icon">
</p>

FolioScan *(formerly Textbook Scanner)* turns photos of textbook pages into clean, searchable PDFs offline. It runs on Windows, macOS and Linux and works on any ordinary folder of camera photos.

[![Scanner regressions](https://github.com/Panolix/FolioScan/actions/workflows/regression.yml/badge.svg)](https://github.com/Panolix/FolioScan/actions/workflows/regression.yml)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC_BY--NC--SA_4.0-blue.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
![Platform](https://img.shields.io/badge/Platform-Windows_%7C_macOS_%7C_Linux-blue.svg)

**[Download the latest release](https://github.com/Panolix/FolioScan/releases/latest)**

**Current release: v1.5.6** — [release notes](docs/RELEASE_1.5.6.md)

## Screenshots

<p align="center">
  <img src="docs/screenshots/books.png" width="880" alt="FolioScan Books library showing three demo books: two imported and one ready">
</p>

**Books library** — every card shows its cover page, format and processing status (Ready or Imported). Shown with three fictional demo books.

<p align="center">
  <img src="docs/screenshots/project-review.png" width="880" alt="FolioScan project review screen with five processed page thumbnails and Ready status">
</p>

**Process &amp; review** — a finished book with all five pages processed and included, the activity log and reprocess / rebuild / OCR tools one click away. Click a page thumbnail to inspect, rotate or re-crop it.

<p align="center">
  <img src="docs/screenshots/project-output.png" width="880" alt="FolioScan output screen with Latest PDF ready card and Save PDF, Open PDF and Open work folder buttons">
</p>

**Output &amp; export** — the searchable PDF with OCR text layer is ready to save, open or hand off from the Output tab.

*(Screenshots use a fictional demo vault with original synthetic textbook photos.)*

## Features

- **Book workflow.** Create a book from a camera photo folder or directly from the **Camera** tab, set title (with live PDF filename validation), author, spread splitting, page size, DPI, cleanup options and an optional white-sheet light reference, then process and review. Export a searchable PDF with clickable bookmarks, a plain-text sidecar (`book.txt`) and optional structured Markdown (`book.md`).
- **Review tools.** Live progress and activity log, flagged-page filter, approve/rotate/compare shortcuts, draggable margin crop, four-corner re-crop, spread-split overrides, expected OCR phrases and a side-by-side **Compare OCR** view.
- **Portable vault and backups.** Every book, camera capture, edit, OCR cache and output lives in one vault folder that can be moved or backed up as a unit. Verify and restore checksum-checked ZIP backups, keep the newest five PDFs in `history/pdf/`, and safely block vault switches while a restore is running.
- **Built-in camera capture.** The **Camera** tab uses the bundled `fuji-tether` engine (v1.1.11) for **Create new book** / **Add to existing book** workflows, connection modes (Auto, HDMI capture + USB, USB, Wi-Fi with optional camera IP), live page-quad and spine overlays, readiness checks (Page, Focus with reblur acutance check, Light, Steady, Hands, Glare), Manual lens, auto-refocus, live analysis and auto-capture toggles (with bundled palm/handpose/corner live-vision models in packaged builds). A crash-safe session ledger and uncertain-exposure recovery prevent lost or duplicate frames after a camera or cable hiccup. Overlays and live checks appear only while a page is confidently detected in frame, so setting up or moving the camera stays clear. Single pages and two-page spreads are recognised automatically — there is no Spread mode switch to set.
- **Geometry and cleanup.** Curved-boundary cropping, spine/gutter splitting, Coons mesh rectification, curl flattening with guarded SyntheticDoc neural page unwarping (legacy smart/UVDoc fallback), verified warp telemetry, flat-panel text recovery, illumination leveling, glare reduction and orientation consensus.
- **Offline OCR.** Bundled RapidOCR (PP-OCRv6) with provider-aware routing (DirectML on Windows, CoreML on Apple Silicon with small/tiny recognition routed to CPU, optional CUDA where `onnxruntime-gpu` is installed, and CPU fallback), RAM-aware macOS worker caps, quiet console-free Windows worker execution, plus optional Tesseract 5 (`deu`, `eng`, `deu+eng`).
- **Safe by default.** Original photos are never modified or deleted; cached pages survive restarts; failed pages block PDF replacement; existing `Textbook Scanner` user-data folders are detected automatically and migrated into the chosen vault. Cross-OS vault rebasing keeps Windows, macOS and Linux paths portable across machines.
- **Charcoal Studio suite UI.** Shares the same dark palette, full Inter v4 variable font (`opsz`, `cv02/03/04`), borderless 6px/24px tags, compact 28px buttons, and motion tokens with Lore and TeacherPro.

## Installation

Prebuilt installers are available on [GitHub Releases](https://github.com/Panolix/FolioScan/releases/latest):

| Platform | Installer |
| --- | --- |
| Windows x64 | `FolioScan-<version>-windows-x64-setup.exe` — per-user Inno Setup wizard |
| macOS 15+ (Apple Silicon) | `FolioScan-<version>-macos-arm64.dmg` — drag **FolioScan.app** to Applications |
| Linux x64 (Debian/Ubuntu) | `FolioScan-<version>-linux-amd64.deb` |

### Windows

The installer preserves `data/` and `projects/` across upgrades and installs Microsoft Edge WebView2 if it is missing. On first launch, FolioScan asks you to choose a vault folder (for example `Documents/FolioVault`) and moves any existing books and app data into it; later updates never touch the vault. It is unsigned, so Windows
SmartScreen may show an "Unknown publisher" prompt; choose **More info → Run anyway** if you downloaded the installer from this repository. See [docs/INSTALLER.md](docs/INSTALLER.md) for installer details.

### macOS

Open the DMG and drag **FolioScan.app** to **Applications**. The app runs natively on Apple Silicon (CoreML) in a native WKWebView window; Intel Macs are not supported. Builds are ad-hoc signed, so right-click → **Open** on first launch, or run:

```bash
xattr -dr com.apple.quarantine "/Applications/FolioScan.app"
```

### Linux

Install the Debian package with:

```bash
sudo apt install ./FolioScan-<version>-linux-amd64.deb
```

A vault folder holds every book (archived originals, work files, edits, OCR state and outputs), camera captures and the library database (`app.db`). You can move or back up the whole folder; FolioScan remembers its location in the OS config directory (`%LOCALAPPDATA%\FolioScan\config.json`, `~/Library/Application Support/FolioScan/config.json`, `$XDG_CONFIG_HOME/folioscan/config.json`) and re-points stored paths automatically. Without a vault (or in older installs before migration), the fallback app data (`projects/` and `data/`) lives in the OS user-data directory (`%LOCALAPPDATA%\FolioScan`, `~/Library/Application Support/FolioScan`, `$XDG_DATA_HOME/folioscan`). When upgrading from an earlier **Textbook Scanner** install, existing legacy folders (`Textbook Scanner` / `textbook-scanner`) are detected automatically when the new folder does not exist yet. See [docs/PLATFORMS.md](docs/PLATFORMS.md) for platform details.

## Quick start

1. **Add photos.** Create a book from **Books** with a camera photo folder, or capture directly into a new or existing book from the **Camera** tab.
2. **Configure.** Check **1. Setup & options** (spread splitting, page proportions, 300 DPI, auto-rotate, Auto-crop to paper edges, curl correction, 75% lighting leveling) and optionally add a blank white-sheet reference photo.
3. **Process and review.** Click **Start processing**. For flagged pages, drag corners, adjust splits, rotate, exclude or add expected OCR phrases, then **Reprocess changes** (cached pages are reused).
4. **Export.** Open or **Save PDF…** from the **Latest PDF ready** card, or set a **Finished PDF output folder** in **Settings** for automatic non-overwriting exports.

## Build from source

Requires Python 3.12+ (release builds target Python 3.14; macOS builds require Apple Silicon/arm64) and `uv`.

```bash
# Windows
uv sync --locked
uv run --locked python scripts/models.py --download
uv run --locked python desktop.py

# macOS / Linux
bash scripts/setup_macos.sh   # or scripts/setup_linux.sh
./start.sh                    # add --browser for browser mode
```

Tests, linting and platform packages:

```bash
uv run --locked python -m unittest discover -s tests -v
uv tool run ruff check src tests desktop.py
bash scripts/build_macos.sh                 # macOS arm64 .app + ZIP
bash scripts/make_macos_dmg.sh              # Apple Silicon macOS DMG
bash scripts/build_linux.sh                 # local Linux packages (.deb / .AppImage / .rpm / .tar.gz)
```

Useful environment variables: `FOLIOSCAN_HOME` (isolated app state), `FOLIOSCAN_MODELS` (shared model cache), `FOLIOSCAN_BROWSER=1` (force browser mode), `FOLIOSCAN_FORCE_CPU=1`. Windows executable and Inno Setup steps are in [docs/INSTALLER.md](docs/INSTALLER.md).

## Scope and limitations

- Built for clean searchable book PDFs from camera photos, not general PDF management, full image editing or AI table extraction.
- Keep original camera files and inspect flagged pages for complex layouts, maps or historical typefaces.
- Respect copyright and institutional policies when scanning textbooks.

## Documentation

- [Platforms and limits](docs/PLATFORMS.md) · [Windows installer](docs/INSTALLER.md) · [Release notes for 1.5.6](docs/RELEASE_1.5.6.md) · [Release history](https://github.com/Panolix/FolioScan/releases)
- [Third-party licenses](THIRD_PARTY_LICENSES.md)

## Contributing

Bug reports, reproducible sample cases and pull requests are welcome via [GitHub Issues](https://github.com/Panolix/FolioScan/issues). Run `uv run --locked python -m unittest discover -s tests -v` and `uv tool run ruff check src tests desktop.py` before opening a PR; contributions are accepted under [CLA.md](CLA.md).

## License

FolioScan is source-available under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) — see [LICENSE](LICENSE). Copyright © 2025–2026 Panagiotis Smponias. Non-commercial use requires attribution, a link back to this repository, disclosure of changes and share-alike licensing. Commercial use requires a paid license — see [COMMERCIAL.md](COMMERCIAL.md). See [NOTICE](NOTICE) and [CLA.md](CLA.md). Bundled third-party components keep their own licenses (including LGPL-3.0 for `fpdf2`, `img2pdf` and Linux Qt/PySide6); full texts and notices are documented in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and shipped in `docs/licenses/` in every release.
