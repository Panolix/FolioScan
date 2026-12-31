"""Application paths and tool discovery."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path


def _is_writable_dir(path: Path) -> bool:
    probe_dir = path / "data" if (path / "data").is_dir() else path
    try:
        probe_dir.mkdir(parents=True, exist_ok=True)
        probe = probe_dir / f".write-check-{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _platform_user_data_dir(
    platform: str | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    """Per-user application data folder for Windows, macOS and Linux.

    Falls back to the legacy ``Textbook Scanner`` / ``textbook-scanner`` folder
    when upgrading an existing installation that already stored books there.
    """
    platform = platform or sys.platform
    env = os.environ if env is None else env
    home = home or Path.home()
    if platform == "win32":
        base = Path(env.get("LOCALAPPDATA") or (home / "AppData" / "Local"))
        preferred, legacy = base / "FolioScan", base / "Textbook Scanner"
    elif platform == "darwin":
        base = home / "Library" / "Application Support"
        preferred, legacy = base / "FolioScan", base / "Textbook Scanner"
    else:
        base = Path(env.get("XDG_DATA_HOME") or (home / ".local" / "share"))
        preferred, legacy = base / "folioscan", base / "textbook-scanner"
    if not preferred.exists() and legacy.exists():
        return legacy
    return preferred


def _platform_config_dir(
    platform: str | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    """Machine-local config folder holding the pointer to the user's vault.

    It deliberately lives outside the installed app folder (``APP_ROOT``) so
    reinstalling or updating FolioScan never loses the vault location.
    """
    platform = platform or sys.platform
    env = os.environ if env is None else env
    home = home or Path.home()
    override = (env.get("FOLIOSCAN_CONFIG_DIR") or "").strip()
    if override:
        return Path(override).expanduser()
    if platform == "win32":
        base = Path(env.get("LOCALAPPDATA") or (home / "AppData" / "Local"))
        return base / "FolioScan"
    if platform == "darwin":
        return home / "Library" / "Application Support" / "FolioScan"
    base = Path(env.get("XDG_CONFIG_HOME") or (home / ".config"))
    return base / "folioscan"


def _frozen_app_root() -> Path:
    # A signed macOS .app bundle is read-only; user data never lives inside it.
    if sys.platform == "darwin":
        return _platform_user_data_dir()
    exe_dir = Path(sys.executable).resolve().parent
    if _is_writable_dir(exe_dir):
        return exe_dir
    # Windows: %LOCALAPPDATA%\FolioScan
    # Linux (e.g. read-only AppImage/package): $XDG_DATA_HOME/folioscan
    return _platform_user_data_dir()


def _source_checkout_root() -> Path | None:
    """Repo root for an editable/source checkout, not a site-packages install."""
    candidate = Path(__file__).resolve().parents[2]
    pyproject = candidate / "pyproject.toml"
    try:
        if pyproject.is_file() and 'name = "folioscan"' in pyproject.read_text(
            encoding="utf-8"
        ):
            return candidate
    except OSError:
        pass
    return None


if getattr(sys, "frozen", False):
    # PyInstaller: keep user data/projects next to the executable when writable
    # (portable Windows/Linux builds), otherwise use the platform user-data folder.
    APP_ROOT = Path(os.environ.get("FOLIOSCAN_HOME") or _frozen_app_root())
else:
    APP_ROOT = Path(
        os.environ.get("FOLIOSCAN_HOME")
        or _source_checkout_root()
        or _platform_user_data_dir()
    )

DATA_DIR = APP_ROOT / "data"
LOG_DIR = DATA_DIR / "logs"

VAULT_MARKER_NAME = "folioscan-vault.json"
CONFIG_DIR = _platform_config_dir()
VAULT_CONFIG_PATH = CONFIG_DIR / "config.json"

# Env switches mark explicit/automated runs (tests, packaged smoke, browser
# mode). They keep the legacy app-folder layout and never block on vault setup.
_EXPLICIT_DATA_ENV = (
    "FOLIOSCAN_HOME",
    "FOLIOSCAN_VAULT",
    "FOLIOSCAN_AUTOCLOSE",
    "FOLIOSCAN_BROWSER",
    "FOLIOSCAN_SHUTDOWN_FILE",
)


def _explicit_data_location() -> bool:
    return any((os.environ.get(name) or "").strip() for name in _EXPLICIT_DATA_ENV)


def _read_vault_pointer() -> Path | None:
    try:
        data = json.loads(VAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    raw = data.get("vault_path") if isinstance(data, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        path = Path(raw).expanduser()
    except (OSError, RuntimeError):
        return None
    return path if path.is_absolute() else None


def _initial_vault() -> tuple[Path | None, str]:
    env_vault = (os.environ.get("FOLIOSCAN_VAULT") or "").strip()
    if env_vault:
        try:
            return Path(env_vault).expanduser(), "env"
        except (OSError, RuntimeError):
            return None, "legacy"
    # Isolated/automation runs must never pick up the developer's/user's
    # real vault pointer from the machine config folder.
    if any(
        (os.environ.get(name) or "").strip()
        for name in ("FOLIOSCAN_HOME", "FOLIOSCAN_AUTOCLOSE", "FOLIOSCAN_SHUTDOWN_FILE")
    ):
        return None, "legacy"
    pointer = _read_vault_pointer()
    if pointer is not None:
        return pointer, "config"
    return None, "legacy"


def _paths_for_vault(vault_dir: Path | None) -> tuple[Path, Path]:
    if vault_dir is None:
        return APP_ROOT / "projects", DATA_DIR / "app.db"
    root = Path(vault_dir)
    return root / "projects", root / "app.db"


VAULT_DIR, VAULT_SOURCE = _initial_vault()
PROJECTS_DIR, DB_PATH = _paths_for_vault(VAULT_DIR)
# Set when startup/migration could not open the library database so the vault
# recovery screen can explain the problem instead of crashing the server.
VAULT_DB_ERROR = ""


def vault_active() -> bool:
    """True when PROJECTS_DIR/DB_PATH currently point inside a selected vault."""
    if VAULT_DIR is None:
        return False
    try:
        return (
            Path(PROJECTS_DIR).resolve() == (Path(VAULT_DIR) / "projects").resolve()
            and Path(DB_PATH).resolve() == (Path(VAULT_DIR) / "app.db").resolve()
        )
    except OSError:
        return False


def captures_dir() -> Path:
    """Camera capture staging folder: inside the vault once one is active."""
    if vault_active():
        return Path(VAULT_DIR) / "captures"
    return Path(DATA_DIR) / "captures"


def snapshot_paths() -> dict[str, object]:
    return {
        "VAULT_DIR": VAULT_DIR,
        "VAULT_SOURCE": VAULT_SOURCE,
        "VAULT_DB_ERROR": VAULT_DB_ERROR,
        "PROJECTS_DIR": PROJECTS_DIR,
        "DB_PATH": DB_PATH,
    }


def restore_paths(state: Mapping[str, object]) -> None:
    global VAULT_DIR, VAULT_SOURCE, VAULT_DB_ERROR, PROJECTS_DIR, DB_PATH
    VAULT_DIR = state.get("VAULT_DIR")  # type: ignore[assignment]
    VAULT_SOURCE = str(state.get("VAULT_SOURCE") or "legacy")
    VAULT_DB_ERROR = str(state.get("VAULT_DB_ERROR") or "")
    PROJECTS_DIR = Path(state["PROJECTS_DIR"])  # type: ignore[arg-type]
    DB_PATH = Path(state["DB_PATH"])  # type: ignore[arg-type]


def apply_vault(vault_dir: Path | None, *, source: str = "config") -> None:
    """Point the running server at ``vault_dir`` (or the legacy app folders)."""
    global VAULT_DIR, VAULT_SOURCE, VAULT_DB_ERROR, PROJECTS_DIR, DB_PATH
    VAULT_DIR = Path(vault_dir) if vault_dir is not None else None
    VAULT_SOURCE = source if VAULT_DIR is not None else "legacy"
    VAULT_DB_ERROR = ""
    PROJECTS_DIR, DB_PATH = _paths_for_vault(VAULT_DIR)


def vault_setup_reason() -> str:
    """Return why the vault screen must be shown, or '' when the app is ready."""
    if VAULT_SOURCE == "config":
        if VAULT_DIR is None or not Path(VAULT_DIR).is_dir():
            return "missing"
        root = Path(VAULT_DIR)
        if not (root / VAULT_MARKER_NAME).is_file() and not (root / "projects").is_dir():
            return "invalid"
        if VAULT_DB_ERROR:
            return "db-error"
        return ""
    if _explicit_data_location():
        return ""
    if VAULT_DB_ERROR:
        return "db-error"
    if getattr(sys, "frozen", False):
        return "first-run"
    return ""


def needs_vault_setup() -> bool:
    return bool(vault_setup_reason())


def vault_unavailable() -> bool:
    return vault_setup_reason() in ("missing", "invalid", "db-error")


def write_vault_pointer(vault_dir: Path) -> None:
    """Atomically remember which vault folder this machine should open."""
    path = Path(VAULT_CONFIG_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    payload = (
        json.dumps({"vault_path": str(Path(vault_dir).resolve())}, ensure_ascii=False, indent=2)
        + "\n"
    )
    try:
        temp.write_text(payload, encoding="utf-8")
        os.replace(temp, path)
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass

# One-file builds embed the OCR models under _MEIPASS/data. A one-folder build
# keeps them next to the exe instead.
_MEIPASS = Path(getattr(sys, "_MEIPASS", "")) if getattr(sys, "frozen", False) else None
BUNDLED_DATA_DIR = (
    _MEIPASS / "data" if _MEIPASS is not None and (_MEIPASS / "data").is_dir() else None
)
_SOURCE_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _default_model_root() -> Path:
    if (DATA_DIR / "uvdoc" / "UVDoc_grid.onnx").is_file():
        return DATA_DIR
    if (
        not getattr(sys, "frozen", False)
        and (_SOURCE_DATA_DIR / "uvdoc" / "UVDoc_grid.onnx").is_file()
    ):
        return _SOURCE_DATA_DIR
    return DATA_DIR


def _bundled_fuji_tether_dir(meipass: Path | None, model_root: Path) -> Path:
    """Resolve the pinned fuji-tether model folder.

    Frozen builds embed the three fuji-tether models under ``_MEIPASS/models``
    (see ``scripts/bundle_inputs.py`` and fuji-tether's own ``_MEIPASS/models``
    resolver); source checkouts and downloads keep them under
    ``MODEL_ROOT/fuji_tether``.
    """
    if meipass is not None and (meipass / "models").is_dir():
        return meipass / "models"
    return model_root / "fuji_tether"


MODEL_ROOT = Path(os.environ.get("FOLIOSCAN_MODELS") or _default_model_root())
TESSDATA_DIR = (
    BUNDLED_DATA_DIR / "tessdata"
    if BUNDLED_DATA_DIR is not None and (BUNDLED_DATA_DIR / "tessdata").is_dir()
    else MODEL_ROOT / "tessdata"
)
RAPIDOCR_DIR = (
    BUNDLED_DATA_DIR / "rapidocr"
    if BUNDLED_DATA_DIR is not None and (BUNDLED_DATA_DIR / "rapidocr").is_dir()
    else MODEL_ROOT / "rapidocr"
)
UVDOC_DIR = (
    BUNDLED_DATA_DIR / "uvdoc"
    if BUNDLED_DATA_DIR is not None and (BUNDLED_DATA_DIR / "uvdoc").is_dir()
    else MODEL_ROOT / "uvdoc"
)
LAYOUT_DIR = (
    BUNDLED_DATA_DIR / "layout"
    if BUNDLED_DATA_DIR is not None and (BUNDLED_DATA_DIR / "layout").is_dir()
    else MODEL_ROOT / "layout"
)
SYNTHETICDOC_DIR = (
    BUNDLED_DATA_DIR / "syntheticdoc"
    if BUNDLED_DATA_DIR is not None and (BUNDLED_DATA_DIR / "syntheticdoc").is_dir()
    else MODEL_ROOT / "syntheticdoc"
)
TABLE_DIR = (
    BUNDLED_DATA_DIR / "table"
    if BUNDLED_DATA_DIR is not None and (BUNDLED_DATA_DIR / "table").is_dir()
    else MODEL_ROOT / "table"
)
FUJI_TETHER_DIR = _bundled_fuji_tether_dir(_MEIPASS, MODEL_ROOT)

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = PACKAGE_DIR / "templates"
STATIC_DIR = PACKAGE_DIR / "static"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
RAW_EXTS = {".raf", ".cr2", ".cr3", ".nef", ".arw", ".dng", ".orf", ".rw2"}

# Long-edge page sizes in millimetres. A4 portrait: 210 x 297; landscape uses
# the same long edge (297 mm). A3: 297 x 420.
PAGE_SIZES = {
    "a5": (148.0, 210.0),
    "a4": (210.0, 297.0),
    "a3": (297.0, 420.0),
}

if sys.platform == "win32":
    TESSERACT_CANDIDATES = [
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    ]
elif sys.platform == "darwin":
    # GUI-launched apps do not inherit the shell PATH; check Homebrew/MacPorts.
    TESSERACT_CANDIDATES = [
        Path("/opt/homebrew/bin/tesseract"),
        Path("/usr/local/bin/tesseract"),
        Path("/opt/local/bin/tesseract"),
    ]
else:
    TESSERACT_CANDIDATES = [
        Path("/usr/bin/tesseract"),
        Path("/usr/local/bin/tesseract"),
        Path("/snap/bin/tesseract"),
    ]


def ensure_dirs() -> None:
    paths: list[Path] = [
        DATA_DIR,
        TESSDATA_DIR,
        RAPIDOCR_DIR,
        UVDOC_DIR,
        LAYOUT_DIR,
        SYNTHETICDOC_DIR,
        TABLE_DIR,
        FUJI_TETHER_DIR,
        LOG_DIR,
    ]
    # A configured vault that is missing/invalid must not be silently recreated
    # empty; the vault recovery screen asks the user what to do instead.
    if not (VAULT_SOURCE == "config" and vault_setup_reason() in ("missing", "invalid")):
        paths.append(PROJECTS_DIR)
    for path in paths:
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError:
            # Read-only bundled model folders inside _MEIPASS must not abort
            # startup; missing models are reported by doctor/OCR fallback.
            if _MEIPASS is not None and (path == _MEIPASS or _MEIPASS in path.parents):
                continue
            raise


def find_tesseract() -> Path | None:
    found = shutil.which("tesseract")
    if found:
        return Path(found)
    for candidate in TESSERACT_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def tesseract_system_tessdata_dirs() -> list[Path]:
    """Existing tessdata folders shipped with system Tesseract installs."""
    dirs: list[Path] = []
    env_prefix = os.environ.get("TESSDATA_PREFIX")
    if env_prefix:
        dirs.append(Path(env_prefix))
    tesseract = find_tesseract()
    if tesseract is not None:
        dirs.append(tesseract.parent / "tessdata")
        # Homebrew and /usr/local installs keep shared data under share/tessdata.
        dirs.append(tesseract.parent.parent / "share" / "tessdata")
        dirs.append(tesseract.parent.parent / "share" / "tesseract-ocr" / "tessdata")
    if sys.platform == "darwin":
        dirs.extend(
            [
                Path("/opt/homebrew/share/tessdata"),
                Path("/usr/local/share/tessdata"),
                Path("/opt/local/share/tessdata"),
            ]
        )
    elif sys.platform != "win32":
        dirs.extend(
            [
                Path("/usr/share/tesseract-ocr/5/tessdata"),
                Path("/usr/share/tesseract-ocr/4.00/tessdata"),
                Path("/usr/share/tessdata"),
                Path("/usr/local/share/tessdata"),
            ]
        )
    seen: set[Path] = set()
    unique: list[Path] = []
    for directory in dirs:
        if directory not in seen and directory.is_dir():
            seen.add(directory)
            unique.append(directory)
    return unique


def tesseract_version() -> str | None:
    tesseract = find_tesseract()
    if not tesseract:
        return None
    try:
        out = subprocess.run(
            [str(tesseract), "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        lines = (out.stdout or out.stderr).splitlines()
        return lines[0].strip() or None if lines else None
    except Exception:
        return None


@lru_cache(maxsize=8)
def _tesseract_languages_cached(
    tesseract: str, _tessdata_dir: str, _tessdata_stamp: int
) -> tuple[str, ...]:
    # The directory and timestamp arguments are intentional lru_cache key
    # components: changing TESSDATA_DIR or its contents invalidates results.
    env = tesseract_env()
    try:
        out = subprocess.run(
            [tesseract, "--list-langs"],
            capture_output=True,
            text=True,
            timeout=15,
            env=env,
            check=False,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        if out.returncode != 0:
            return ()
        text = out.stdout or ""
        if not text.strip():
            text = out.stderr or ""
        return tuple(
            line.strip()
            for line in text.splitlines()
            if line.strip() and "List of available" not in line
        )
    except Exception:
        return ()


def tesseract_languages() -> list[str]:
    tesseract = find_tesseract()
    if not tesseract:
        return []
    try:
        stamp = TESSDATA_DIR.stat().st_mtime_ns
    except OSError:
        stamp = 0
    return list(_tesseract_languages_cached(str(tesseract), str(TESSDATA_DIR), stamp))


_WIN32_CREATE_NO_WINDOW = 0x08000000
_WIN32_DETACHED_PROCESS = 0x00000008
_WIN32_CREATE_NEW_CONSOLE = 0x00000010


def _with_no_window_flags(flags: int | None = 0) -> int:
    """Add CREATE_NO_WINDOW on Windows unless caller opted into a console/detached mode."""
    value = int(flags or 0)
    if sys.platform != "win32":
        return value
    create_new_console = getattr(
        subprocess, "CREATE_NEW_CONSOLE", _WIN32_CREATE_NEW_CONSOLE
    )
    detached_process = getattr(subprocess, "DETACHED_PROCESS", _WIN32_DETACHED_PROCESS)
    if value & (create_new_console | detached_process):
        return value
    create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", _WIN32_CREATE_NO_WINDOW)
    return value | create_no_window


class _NoWindowWinApiProxy:
    """Proxy for multiprocessing.popen_spawn_win32._winapi that hides spawned consoles."""

    _folio_no_window = True

    def __init__(self, wrapped):
        self._wrapped = wrapped

    def CreateProcess(self, *args, **kwargs):
        if len(args) >= 6:
            patched = list(args)
            patched[5] = _with_no_window_flags(patched[5])
            args = tuple(patched)
        return self._wrapped.CreateProcess(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)


def suppress_windows_console_popups(*, patch_ocrmypdf: bool = True) -> None:
    """Prevent console-less Windows processes from flashing terminal windows for children.

    Idempotently wraps:
    - ``multiprocessing.popen_spawn_win32._winapi`` (via a proxy, leaving global ``_winapi``
      untouched) so spawned worker processes receive ``CREATE_NO_WINDOW``.
    - ``ocrmypdf.subprocess._run.{subprocess_run, Popen}`` so Tesseract, Ghostscript,
      pngquant, jbig2 and other OCRmyPDF helpers receive ``CREATE_NO_WINDOW``.
    """
    if sys.platform != "win32":
        return
    try:
        import multiprocessing.popen_spawn_win32 as popen_spawn_win32

        current_winapi = popen_spawn_win32._winapi
        if not getattr(current_winapi, "_folio_no_window", False):
            popen_spawn_win32._winapi = _NoWindowWinApiProxy(current_winapi)
    except Exception:  # noqa: BLE001 - best-effort UI polish, never break processing
        pass
    if not patch_ocrmypdf:
        return
    try:
        from ocrmypdf.subprocess import _run as ocrmypdf_run

        original_run = ocrmypdf_run.subprocess_run
        if not getattr(original_run, "_folio_no_window", False):

            def _no_window_run(*args, **kwargs):
                kwargs["creationflags"] = _with_no_window_flags(
                    kwargs.get("creationflags")
                )
                return original_run(*args, **kwargs)

            _no_window_run._folio_no_window = True  # type: ignore[attr-defined]
            ocrmypdf_run.subprocess_run = _no_window_run

        original_popen = ocrmypdf_run.Popen
        if not getattr(original_popen, "_folio_no_window", False):

            def _no_window_popen(*args, **kwargs):
                kwargs["creationflags"] = _with_no_window_flags(
                    kwargs.get("creationflags")
                )
                return original_popen(*args, **kwargs)

            _no_window_popen._folio_no_window = True  # type: ignore[attr-defined]
            ocrmypdf_run.Popen = _no_window_popen
    except Exception:  # noqa: BLE001 - best-effort UI polish, never break processing
        pass


def tesseract_env() -> dict[str, str]:
    env = os.environ.copy()
    tesseract = find_tesseract()
    if tesseract:
        env["PATH"] = str(tesseract.parent) + os.pathsep + env.get("PATH", "")
    env["TESSDATA_PREFIX"] = str(TESSDATA_DIR)
    return env


def ensure_tessdata() -> None:
    """Keep a known-good local tessdata folder independent of Tesseract updates.

    Copies missing language data, pdf.ttf, and the configs/tessconfigs folders
    (needed e.g. for Tesseract's hocr output) from discovered system tessdata
    directories into the app-local TESSDATA_DIR without overwriting pinned files.
    """
    if BUNDLED_DATA_DIR is not None and TESSDATA_DIR == BUNDLED_DATA_DIR / "tessdata":
        # Frozen one-file/one-folder builds bundle a complete tessdata folder
        # inside _MEIPASS; copying into it is either lost on exit or fails on
        # read-only bundles (signed macOS .app), so treat it as self-contained.
        return
    TESSDATA_DIR.mkdir(parents=True, exist_ok=True)
    source_dirs = tesseract_system_tessdata_dirs()
    for name in ("deu.traineddata", "eng.traineddata", "osd.traineddata", "pdf.ttf"):
        destination = TESSDATA_DIR / name
        if destination.exists():
            continue
        for source_dir in source_dirs:
            source = source_dir / name
            if source.exists():
                shutil.copy2(source, destination)
                break
    for name in ("configs", "tessconfigs"):
        destination = TESSDATA_DIR / name
        if destination.exists():
            continue
        for source_dir in source_dirs:
            source = source_dir / name
            if source.exists():
                shutil.copytree(source, destination)
                break


def has_tesseract_german() -> bool:
    if (TESSDATA_DIR / "deu.traineddata").exists():
        return True
    return any(
        (directory / "deu.traineddata").exists()
        for directory in tesseract_system_tessdata_dirs()
    )


def ocrmypdf_version() -> str | None:
    try:
        import ocrmypdf

        return getattr(ocrmypdf, "__version__", None)
    except Exception:
        return None


def disk_free_gb(path: Path | None = None) -> float:
    candidates = (
        (path,)
        if path is not None
        else (PROJECTS_DIR, VAULT_DIR, APP_ROOT)
    )
    for candidate in candidates:
        if candidate is None:
            continue
        target = Path(candidate)
        if not target.exists():
            continue
        try:
            return round(shutil.disk_usage(target).free / (1024**3), 1)
        except Exception:
            continue
    return 0.0


def page_long_edge_mm(
    page_size: str,
    width_mm: float | None = None,
    height_mm: float | None = None,
) -> float:
    """Long edge used to set the output resolution.

    "auto" has no fixed size: 297 mm is only the scale reference, the page
    keeps the proportions measured from the photos. "custom" uses the values
    the user measured on the book.
    """
    if page_size == "custom" and width_mm and height_mm:
        return max(float(width_mm), float(height_mm))
    if page_size == "auto":
        return 297.0
    return max(PAGE_SIZES.get(page_size, PAGE_SIZES["a4"]))
