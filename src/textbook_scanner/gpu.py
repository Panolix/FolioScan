"""Runtime GPU / ONNX Execution Provider discovery and acceleration helpers."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

# DirectML shares a single D3D12 device queue per process; concurrent InferenceSession.run()
# calls across threads (e.g. layout + OCR workers) can trigger access violations unless serialized.
# CoreML sessions are serialized through the same lock so UVDoc, layout and RapidOCR never
# compete for unified memory, GPU or the Neural Engine at the same time.
_EXECUTION_LOCK = threading.RLock()
# Legacy first-fallback note (diagnostics only; no longer disables other models).
_RUNTIME_CPU_FALLBACK: str | None = None
# Per-model CPU fallback notes keyed by model path: one incompatible model must
# not force every other model (RapidOCR, UVDoc, layout) onto the CPU.
_MODEL_CPU_FALLBACK: dict[str, str] = {}
_COREML_COMPUTE_UNITS = {
    "ALL": "ALL",
    "CPUANDGPU": "CPUAndGPU",
    "CPUANDNEURALENGINE": "CPUAndNeuralEngine",
    "CPUONLY": "CPUOnly",
}


def execution_lock() -> threading.RLock:
    """Return a shared reentrant lock serializing GPU ONNX dispatches within the process."""
    return _EXECUTION_LOCK


def force_cpu_requested() -> bool:
    return os.environ.get("TEXTBOOK_SCANNER_FORCE_CPU", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


@lru_cache(maxsize=1)
def _preload_cuda_dlls() -> bool:
    """Preload pip-installed NVIDIA CUDA/cuDNN DLLs when onnxruntime-gpu is present."""
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def available_onnx_providers() -> tuple[str, ...]:
    try:
        import onnxruntime as ort

        _preload_cuda_dlls()
        return tuple(ort.get_available_providers())
    except Exception:
        return ()


@lru_cache(maxsize=1)
def _cuda_runtime_usable() -> bool:
    """Confirm CUDAExecutionProvider actually has CUDA/cuDNN DLLs loadable."""
    if "CUDAExecutionProvider" not in available_onnx_providers():
        return False
    if sys.platform != "win32":
        # WinDLL is Windows-only; on Linux/macOS a present CUDAExecutionProvider
        # is enough here (session creation still falls back to CPU on failure).
        try:
            _preload_cuda_dlls()
        except Exception:
            pass
        return True
    try:
        _preload_cuda_dlls()
        import ctypes

        for dll_name in ("cublasLt64_13.dll", "cublasLt64_12.dll"):
            try:
                ctypes.WinDLL(dll_name)
                return True
            except OSError:
                continue
    except Exception:
        return False
    return False


def _coreml_available() -> bool:
    """CoreML acceleration is enabled on macOS (Apple Silicon only)."""
    return (
        sys.platform == "darwin"
        and "CoreMLExecutionProvider" in available_onnx_providers()
    )


DEFAULT_COREML_COMPUTE_UNITS = "CPUAndGPU"


def coreml_compute_units() -> str:
    """Validated MLComputeUnits setting for CoreML (default CPUAndGPU).

    On Apple Silicon (measured on an M1 Pro, macOS 27, ONNX Runtime 1.32)
    CPUAndGPU matches ALL for SyntheticDoc (0.143 s vs 0.143 s warm, identical
    grid) and is faster for the RapidOCR PP-OCRv6 models used by OCR and
    orientation verification (no Neural Engine dispatch overhead there).
    Override with TEXTBOOK_SCANNER_COREML_COMPUTE_UNITS=ALL|CPUAndGPU|
    CPUAndNeuralEngine|CPUOnly.
    """
    raw = os.environ.get("TEXTBOOK_SCANNER_COREML_COMPUTE_UNITS", "").strip().upper()
    return _COREML_COMPUTE_UNITS.get(raw, DEFAULT_COREML_COMPUTE_UNITS)


def coreml_cache_dir() -> Path:
    """Writable cache for CoreML-compiled subgraphs (avoids slow recompiles)."""
    override = os.environ.get("TEXTBOOK_SCANNER_COREML_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    from . import settings

    return settings.DATA_DIR / "ml-cache" / "coreml"


_COREML_FILE_LOCK = threading.RLock()
_COREML_LOCK_DEPTH = threading.local()


def _prune_incomplete_coreml_cache(cache: Path) -> None:
    """Remove partially written ML Program packages left by an interrupted compile.

    ONNX Runtime's CoreML EP builds ``<cache>/<key>/<id>_*_mlprogram/model`` in
    place and treats any existing ``model`` directory as complete. If a
    process stops before ``Manifest.json`` is written, every later session
    fails until that directory is removed. Callers hold the cross-process
    compile lock, so no other installation worker is writing here.
    """
    try:
        entries = list(cache.glob("*/*_mlprogram"))
    except OSError:
        return
    for entry in entries:
        package = entry / "model"
        if package.is_dir() and not (package / "Manifest.json").is_file():
            try:
                shutil.rmtree(package)
            except OSError:
                pass


@contextmanager
def coreml_compile_lock():
    """Serialize CoreML compilation across processes sharing the model cache.

    ONNX Runtime's CoreML EP compiles models into ``ModelCacheDirectory`` when
    a session is created. Several OCRmyPDF worker processes (and import
    orientation workers) can start at the same time on a fresh install, so
    without a cross-process lock they race on the same cache directory and can
    observe a half-written package (missing Manifest.json). The lock is a
    no-op off macOS, with CPU forced, or when CoreML is unavailable.
    """
    if sys.platform != "darwin" or force_cpu_requested() or not _coreml_available():
        yield
        return
    try:
        import fcntl
    except ImportError:
        yield
        return
    with _COREML_FILE_LOCK:
        depth = getattr(_COREML_LOCK_DEPTH, "depth", 0)
        if depth:
            _COREML_LOCK_DEPTH.depth = depth + 1
            try:
                yield
            finally:
                _COREML_LOCK_DEPTH.depth = depth
            return
        cache = coreml_cache_dir()
        lock_path = cache.parent / "coreml-compile.lock"
        try:
            cache.mkdir(parents=True, exist_ok=True)
            handle = lock_path.open("a+b")
        except OSError:
            yield
            return
        _COREML_LOCK_DEPTH.depth = 1
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                _prune_incomplete_coreml_cache(cache)
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            _COREML_LOCK_DEPTH.depth = 0
            handle.close()


def load_rapidocr_models(engine) -> None:
    """Eagerly load RapidOCR's detection/recognition sessions."""
    for name in ("_load_det_model", "_load_rec_model"):
        loader = getattr(engine, name, None)
        if callable(loader):
            loader()


def coreml_provider_options() -> dict[str, str]:
    """Provider options for CoreMLExecutionProvider.

    MLProgram + flexible input shapes lets ONNX Runtime partition supported
    Conv/Gelu/LayerNorm/GridSample nodes to CoreML (GPU/ANE) and keep any
    unsupported nodes on the CPU EP. Float32 accumulation is kept for OCR and
    grid-prediction accuracy; a persistent cache avoids recompiling models.
    """
    cache = coreml_cache_dir()
    try:
        cache.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return {
        "ModelFormat": "MLProgram",
        "MLComputeUnits": coreml_compute_units(),
        "RequireStaticInputShapes": "0",
        "EnableOnSubgraphs": "0",
        "SpecializationStrategy": "FastPrediction",
        "AllowLowPrecisionAccumulationOnGPU": "0",
        "ModelCacheDirectory": str(cache),
    }


def onnx_providers() -> list[str]:
    """Return prioritized ONNX Runtime execution providers for inference."""
    if force_cpu_requested():
        return ["CPUExecutionProvider"]
    available = available_onnx_providers()
    providers: list[str] = []
    if _cuda_runtime_usable():
        providers.append("CUDAExecutionProvider")
    elif "DmlExecutionProvider" in available:
        providers.append("DmlExecutionProvider")
    elif _coreml_available():
        providers.append("CoreMLExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def onnx_provider_args() -> list[object]:
    """Provider sequence for InferenceSession, with options attached to CoreML."""
    args: list[object] = []
    for provider in onnx_providers():
        if provider == "CoreMLExecutionProvider":
            args.append((provider, coreml_provider_options()))
        else:
            args.append(provider)
    return args


def is_gpu_onnx_active() -> bool:
    providers = onnx_providers()
    return bool(providers and providers[0] != "CPUExecutionProvider")


def create_inference_session(model_path, sess_options=None):
    """Create an ONNX InferenceSession with per-model CPU fallback if GPU EP fails."""
    global _RUNTIME_CPU_FALLBACK
    import onnxruntime as ort

    key = str(model_path)
    with _EXECUTION_LOCK:
        known_fallback = _MODEL_CPU_FALLBACK.get(key)
    if known_fallback is not None:
        return ort.InferenceSession(
            key,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
    providers = onnx_providers()
    try:
        with coreml_compile_lock():
            return ort.InferenceSession(
                key,
                sess_options=sess_options,
                providers=onnx_provider_args(),
            )
    except Exception as exc:
        if providers == ["CPUExecutionProvider"]:
            raise
        session = ort.InferenceSession(
            key,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        note = (
            f"CPU ({providers[0]} failed at init: {type(exc).__name__}; "
            "using CPU fallback)"
        )
        with _EXECUTION_LOCK:
            _MODEL_CPU_FALLBACK[key] = note
            if _RUNTIME_CPU_FALLBACK is None:
                _RUNTIME_CPU_FALLBACK = note
        return session


@lru_cache(maxsize=1)
def nvidia_gpu_name() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        if out.returncode == 0:
            lines = [line.strip() for line in out.stdout.splitlines() if line.strip()]
            return lines[0] if lines else None
    except Exception:
        return None
    return None


@lru_cache(maxsize=1)
def apple_gpu_name() -> str | None:
    """Return the Apple Silicon chip name (e.g. 'Apple M3 Pro') on macOS."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if out.returncode == 0:
            lines = [line.strip() for line in out.stdout.splitlines() if line.strip()]
            if lines:
                return lines[0]
    except Exception:
        return None
    return None


def configure_rapidocr_directml() -> None:
    """Tune RapidOCR's ONNX Runtime sessions for DirectML on Windows.

    RapidOCR builds its own SessionOptions, and ONNX Runtime's default memory
    pattern planner re-plans allocations for every new input shape. Layout OCR
    feeds many differently sized region crops to the same engine, so disabling
    the memory pattern avoids that per-shape planning overhead (measured faster
    engine init and inference on DirectML with identical OCR output). Numerical
    results are unchanged.
    """
    if sys.platform != "win32":
        return
    try:
        if onnx_providers()[0] != "DmlExecutionProvider":
            return
        from rapidocr.inference_engine.onnxruntime.main import OrtInferSession

        with _EXECUTION_LOCK:
            if getattr(OrtInferSession, "_textbook_scanner_dml_tuned", False):
                return
            original_init_opts = OrtInferSession._init_sess_opts

            def tuned_init_sess_opts(cfg):
                sess_opt = original_init_opts(cfg)
                sess_opt.enable_mem_pattern = False
                return sess_opt

            OrtInferSession._init_sess_opts = staticmethod(tuned_init_sess_opts)
            OrtInferSession._textbook_scanner_dml_tuned = True
    except Exception:
        # Tuning must never prevent an engine from starting.
        pass


def _dxgi_adapter_memory_mb(adapter_index: int = 0) -> int | None:
    """Dedicated VRAM (MiB) of the DXGI adapter at ``adapter_index``.

    DirectML's default device 0 follows DXGI adapter enumeration order, which
    need not match the "largest GPU" registry entry on hybrid laptops.
    """
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        import uuid
        from ctypes import wintypes

        class _GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", wintypes.DWORD),
                ("Data2", wintypes.WORD),
                ("Data3", wintypes.WORD),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        class _AdapterDesc1(ctypes.Structure):
            _fields_ = [
                ("Description", wintypes.WCHAR * 128),
                ("VendorId", wintypes.UINT),
                ("DeviceId", wintypes.UINT),
                ("SubSysId", wintypes.UINT),
                ("Revision", wintypes.UINT),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuidLow", wintypes.DWORD),
                ("AdapterLuidHigh", wintypes.LONG),
                ("Flags", wintypes.UINT),
            ]

        def _call_com(ptr, index, restype, argtypes, *args):
            vtable_ptr = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0]
            vtable = ctypes.cast(vtable_ptr, ctypes.POINTER(ctypes.c_void_p))
            func = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(
                vtable[index]
            )
            return func(ptr, *args)

        dxgi = ctypes.WinDLL("dxgi")
        create = dxgi.CreateDXGIFactory1
        create.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
        create.restype = ctypes.c_long
        factory = ctypes.c_void_p()
        iid = _GUID.from_buffer_copy(
            uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le
        )
        if create(ctypes.byref(iid), ctypes.byref(factory)) != 0 or not factory.value:
            return None
        try:
            adapter = ctypes.c_void_p()
            hr = _call_com(
                factory,
                12,
                ctypes.c_long,
                [wintypes.UINT, ctypes.POINTER(ctypes.c_void_p)],
                max(0, int(adapter_index)),
                ctypes.byref(adapter),
            )
            if hr != 0 or not adapter.value:
                return None
            try:
                desc = _AdapterDesc1()
                hr = _call_com(
                    adapter,
                    10,
                    ctypes.c_long,
                    [ctypes.POINTER(_AdapterDesc1)],
                    ctypes.byref(desc),
                )
                if hr != 0:
                    return None
                size = int(desc.DedicatedVideoMemory)
                return size // (1024 * 1024) if size > 0 else None
            finally:
                _call_com(adapter, 2, wintypes.ULONG, [])
        finally:
            _call_com(factory, 2, wintypes.ULONG, [])
    except Exception:
        return None


def dedicated_gpu_memory_mb() -> int | None:
    """Return dedicated video memory (MiB) of the DirectML default GPU, if known.

    Prefers DXGI adapter 0 (DirectML's default device) and falls back to the
    largest Windows display-adapter registry entry. Non-Windows returns None.
    """
    if sys.platform != "win32":
        return None
    dxgi_memory = _dxgi_adapter_memory_mb(0)
    if dxgi_memory is not None:
        return dxgi_memory
    try:
        import winreg
    except ImportError:
        return None
    best = 0
    try:
        base = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Class"
            r"\{4d36e968-e325-11ce-bfc1-08002be10318}",
        )
    except OSError:
        return None
    try:
        index = 0
        while True:
            try:
                name = winreg.EnumKey(base, index)
            except OSError:
                break
            index += 1
            if not name.isdigit():
                continue
            try:
                with winreg.OpenKey(base, name) as key:
                    value, value_type = winreg.QueryValueEx(
                        key, "HardwareInformation.qwMemorySize"
                    )
            except OSError:
                continue
            if isinstance(value, bytes):
                if len(value) != 8:
                    continue
                value = int.from_bytes(value, "little")
            try:
                size_bytes = int(value)
            except (TypeError, ValueError):
                continue
            if size_bytes > best:
                best = size_bytes
    finally:
        try:
            winreg.CloseKey(base)
        except OSError:
            pass
    return best // (1024 * 1024) if best > 0 else None


def _macos_performance_cores() -> int | None:
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        value = int((proc.stdout or "").strip())
        return value if value > 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _windows_physical_cores() -> int | None:
    """Count physical CPU cores via GetLogicalProcessorInformationEx."""
    try:
        import ctypes
        import struct
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        query = kernel32.GetLogicalProcessorInformationEx
        query.argtypes = [
            wintypes.DWORD,
            ctypes.c_void_p,
            ctypes.POINTER(wintypes.DWORD),
        ]
        query.restype = wintypes.BOOL
        relation_processor_core = 0
        required = wintypes.DWORD(0)
        query(relation_processor_core, None, ctypes.byref(required))
        if required.value <= 0:
            return None
        size = required.value
        buffer = ctypes.create_string_buffer(size)
        if not query(relation_processor_core, buffer, ctypes.byref(required)):
            return None
        data = buffer.raw[:size]
        offset = 0
        cores = 0
        while offset + 8 <= len(data):
            relationship, entry_size = struct.unpack_from("<II", data, offset)
            if entry_size < 8:
                return None
            if relationship == relation_processor_core:
                cores += 1
            offset += entry_size
        if offset != len(data):
            return None
        return cores if cores > 0 else None
    except Exception:
        return None


def cpu_thread_count() -> int:
    """Worker threads for CPU-only RapidOCR engines (physical/perf cores, headroom kept)."""
    logical = max(1, os.cpu_count() or 2)
    physical: int | None = None
    if sys.platform == "darwin":
        physical = _macos_performance_cores()
    elif sys.platform == "win32":
        physical = _windows_physical_cores()
    if physical is not None and 1 <= physical <= 64:
        return max(1, min(physical, logical))
    return max(1, logical // 2)


# On Apple Silicon CoreML accelerates the large PP-OCRv6 rec_medium model
# (measured 2.3x faster than CPU on an M1 Pro) but is 2.5-3.4x slower for the
# small/tiny recognition tiers because graph-compilation/dispatch overhead
# dominates. Route those lighter recognition models to CPU on macOS.
MACOS_CPU_RAPIDOCR_REC_TIERS = frozenset({"small", "tiny"})


def rapidocr_provider_for_tier(
    rec_tier: str | None = None, *, platform: str | None = None
) -> str:
    """Return the RapidOCR execution provider for a recognition tier.

    Defaults to the active accelerated provider. On macOS, ``small``/``tiny``
    recognition models intentionally stay on CPU while ``medium`` (and an
    unspecified/legacy tier) uses CoreML when available. Windows DirectML and
    Linux CUDA are unaffected because only CoreML showed the slowdown.
    """
    platform = platform or sys.platform
    tier = str(rec_tier or "").strip().lower()
    if platform == "darwin" and tier in MACOS_CPU_RAPIDOCR_REC_TIERS:
        return "CPUExecutionProvider"
    providers = onnx_providers()
    return providers[0] if providers else "CPUExecutionProvider"


def rapidocr_uses_acceleration(
    rec_tier: str | None = None, *, platform: str | None = None
) -> bool:
    """True when the RapidOCR tier should run on an accelerated EP."""
    return (
        rapidocr_provider_for_tier(rec_tier, platform=platform)
        != "CPUExecutionProvider"
    )


@lru_cache(maxsize=1)
def host_memory_gb() -> float | None:
    """Total physical RAM in GiB, or None when it cannot be determined."""
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if out.returncode == 0:
                return int((out.stdout or "").strip()) / (1024**3)
        elif sys.platform == "win32":
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return float(status.ullTotalPhys) / (1024**3)
        else:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return (pages * page_size) / (1024**3)
    except Exception:
        return None
    return None


def rapidocr_provider_params(
    rec_tier: str | None = None, *, platform: str | None = None
) -> dict[str, object]:
    """Return RapidOCR EngineConfig ONNX Runtime parameters for active hardware."""
    provider = rapidocr_provider_for_tier(rec_tier, platform=platform)
    if provider == "CUDAExecutionProvider":
        # kSameAsRequested + HEURISTIC avoids cuDNN 9 / CUDA 13 memory-access failures
        # seen with RapidOCR's default kNextPowerOfTwo + EXHAUSTIVE configuration.
        return {
            "EngineConfig.onnxruntime.use_cuda": True,
            "EngineConfig.onnxruntime.cuda_ep_cfg.arena_extend_strategy": "kSameAsRequested",
            "EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search": "HEURISTIC",
        }
    if provider == "DmlExecutionProvider":
        configure_rapidocr_directml()
        return {"EngineConfig.onnxruntime.use_dml": True}
    if provider == "CoreMLExecutionProvider":
        options = coreml_provider_options()
        return {
            "EngineConfig.onnxruntime.use_coreml": True,
            "EngineConfig.onnxruntime.coreml_ep_cfg.ModelFormat": options[
                "ModelFormat"
            ],
            "EngineConfig.onnxruntime.coreml_ep_cfg.MLComputeUnits": options[
                "MLComputeUnits"
            ],
            "EngineConfig.onnxruntime.coreml_ep_cfg.RequireStaticInputShapes": 0,
            "EngineConfig.onnxruntime.coreml_ep_cfg.EnableOnSubgraphs": 0,
            "EngineConfig.onnxruntime.coreml_ep_cfg.SpecializationStrategy": options[
                "SpecializationStrategy"
            ],
            "EngineConfig.onnxruntime.coreml_ep_cfg.AllowLowPrecisionAccumulationOnGPU": 0,
            "EngineConfig.onnxruntime.coreml_ep_cfg.ModelCacheDirectory": options[
                "ModelCacheDirectory"
            ],
        }
    return {
        "EngineConfig.onnxruntime.intra_op_num_threads": cpu_thread_count(),
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }


def acceleration_summary() -> dict[str, object]:
    providers = onnx_providers()
    active = providers[0] if providers else "CPUExecutionProvider"
    gpu_name = nvidia_gpu_name()
    apple_name = apple_gpu_name()
    if active == "CUDAExecutionProvider":
        detail = f"CUDA ({gpu_name or 'NVIDIA GPU'})"
    elif active == "DmlExecutionProvider":
        detail = f"DirectML ({gpu_name or 'GPU'})"
    elif active == "CoreMLExecutionProvider":
        detail = (
            f"CoreML / Metal / ANE ({apple_name or 'Apple Silicon'}, "
            f"{coreml_compute_units()})"
        )
    elif apple_name and "CoreMLExecutionProvider" not in available_onnx_providers():
        detail = f"CPU (Apple GPU detected: {apple_name}; CoreML unavailable)"
    elif gpu_name:
        detail = (
            f"CPU (GPU detected: {gpu_name}; run scripts/setup_gpu_studio.ps1 for CUDA)"
        )
    else:
        detail = "CPU"
    with _EXECUTION_LOCK:
        fallbacks = dict(_MODEL_CPU_FALLBACK)
    if fallbacks:
        names = ", ".join(Path(path).name or path for path in sorted(fallbacks))
        reasons = "; ".join(sorted(set(fallbacks.values())))
        detail = f"{detail}; CPU fallback for: {names} ({reasons})"
    return {
        "active_provider": active,
        "providers": providers,
        "gpu_active": active != "CPUExecutionProvider",
        "nvidia_gpu": gpu_name,
        "apple_gpu": apple_name,
        "detail": detail,
        "cpu_fallbacks": fallbacks,
    }
