"""Isolated OCR process. Never writes the application's published book.pdf."""

import json
import sys
import traceback
from pathlib import Path
import ocrmypdf
from . import ocr_layout, ocr_progress, settings  # noqa: F401 - Included explicitly in frozen builds.


def main(request_file: str) -> int:
    settings.suppress_windows_console_popups()
    owned_stream = None
    if sys.stderr is None or sys.stdout is None:
        owned_stream = (Path(request_file).parent / "ocr.log").open(
            "a", encoding="utf-8", buffering=1
        )
        sys.stderr = sys.stderr or owned_stream
        sys.stdout = sys.stdout or owned_stream
    try:
        request = json.loads(Path(request_file).read_text(encoding="utf-8"))
        options = request["options"]
        options.update(
            progress_bar=True,
            plugins=["folioscan.ocr_progress", "folioscan.ocr_layout"],
        )
        try:
            return int(ocrmypdf.ocr(request["input"], request["output"], **options))
        except Exception:
            traceback.print_exc()
            return 1
    finally:
        if owned_stream is not None:
            try:
                owned_stream.close()
            except OSError:
                pass


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m folioscan.ocr_worker <request.json>", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1]))
