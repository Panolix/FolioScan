# Textbook Scanner 1.2.8

Maintenance and dependency upgrade release:

- **Python dependencies (`uv.lock`):** upgraded `fastapi` (`0.168.5`), `httpcore2` / `httpx2` (`2.18.2`), `ocrmypdf` (`17.16.0`), and `pypdfium2` (`5.16.1`).
- **CI & Windows installer:** bumped `astral-sh/setup-uv` to `v10.4.2`, `actions/download-artifact` to `v8.0.2`, and Inno Setup to `7.1.1` with `Inno Setup 7` / `Inno Setup 6` compiler lookup fallback.

## Verification
- `node --check`, 2/2 frontend job-control tests, and `ruff check` passed.
- 358/358 Python regression unit tests passed (3 skipped).
