"""ClipMic Live AI Voice Changer runtime: GPU probe, isolated AI pack, voice library.

Design constraints (Wave 2A):
  * This module is imported by ClipMic's GUI process, so it must stay 100% dependency-free
    beyond the standard library + the bundled ClipMic modules. ``torch``/``onnxruntime`` are
    NEVER imported here; they only ever run inside the isolated venv under
    ``%LOCALAPPDATA%\\ClipMic\\ai``.
  * All writable AI state lives under :func:`paths.ai_dir` - never inside the install dir.
  * Downloads are HTTPS-only, host-allowlisted (including every redirect hop), SHA-256
    verified when a digest is known, streamed to ``.part`` and atomically promoted.
"""

from __future__ import annotations

import array
import ctypes
import hashlib
import hmac
import json
import logging
import os
import queue
import re
import shutil
import ssl
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
import zipfile
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import paths

logger = logging.getLogger("clipmic.ai_runtime")

__all__ = [
    "AI_PACK_VERSION",
    "ALLOWED_DOWNLOAD_HOSTS",
    "COMMUNITY_RVC_VOICES",
    "AiPackCancelled",
    "AiPackError",
    "GpuInfo",
    "UntrustedDownloadError",
    "detect_gpu",
    "recommend_preset",
    "preset_params",
    "get_venv_python",
    "manifest_path",
    "get_install_status",
    "is_ai_pack_installed",
    "install_ai_pack",
    "uninstall_ai_pack",
    "list_rvc_voices",
    "list_community_rvc_voices",
    "download_community_rvc_voice",
    "import_rvc_voice",
    "rename_rvc_voice",
    "delete_rvc_voice",
    "list_clone_refs",
    "import_clone_reference",
    "rename_clone_reference",
    "delete_clone_reference",
]

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
_DOWNLOAD_CHUNK = 256 * 1024
_MAX_DOWNLOAD_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB hard ceiling per file
_MAX_VOICE_ARCHIVE_BYTES = 1 * 1024 * 1024 * 1024  # 1 GiB uncompressed .zip cap
_MIN_CLONE_SECONDS = 1.5
_CLONE_SAMPLE_RATE = 22050
_SILENCE_PEAK = 150  # int16 peak below this (~-47 dBFS) is treated as a silent clip
_GPU_CACHE_TTL_S = 20.0

AI_PACK_VERSION = 1
CUDA_INDEX = "cu124"
TORCH_INDEX_URL = f"https://download.pytorch.org/whl/{CUDA_INDEX}"

ALLOWED_DOWNLOAD_HOSTS: frozenset[str] = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "raw.githubusercontent.com",
        "huggingface.co",
        "cdn-lfs.hf.co",
        "cdn-lfs-us-1.hf.co",
        "cdn-lfs-eu-1.hf.co",
        "us.aws.cdn.hf.co",
        "eu.aws.cdn.hf.co",
        "cas-bridge.xethub.hf.co",
        "transfer.xethub.hf.co",
        "download.pytorch.org",
        "download-r2.pytorch.org",
        "pypi.org",
        "files.pythonhosted.org",
    }
)
# Official regional CDN/XetHub subdomains owned exclusively by Hugging Face.
ALLOWED_DOWNLOAD_HOST_SUFFIXES: tuple[str, ...] = (".hf.co",)

_UV_WINDOWS_ZIP_URL = (
    "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
)

_TORCH_PACKAGES = ("torch", "torchaudio")
_AI_PACKAGES = (
    "truststore",
    "onnxruntime",
    "transformers",
    "safetensors",
    "einops",
    "pyyaml",
    "scipy",
    "numpy",
    "soundfile",
    "huggingface_hub",
    "torchfcpe",
    "munch",
    "faiss-cpu",
)

_WIN_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)

ProgressCb = Callable[[str, float, str], None]
DownloadProgressCb = Callable[[int, int], None]

_INSTALL_LOCK = threading.Lock()
_SIZE_CACHE: dict[str, tuple[float, float]] = {}
_SIZE_CACHE_LOCK = threading.Lock()


# --------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------
class AiPackError(RuntimeError):
    """Raised when provisioning, downloading, or managing the AI pack fails."""


class AiPackCancelled(AiPackError):
    """Raised when an AI pack install/download is cancelled by the user."""


class UntrustedDownloadError(AiPackError, ValueError):
    """Raised when a URL violates the strict HTTPS host allowlist."""


# --------------------------------------------------------------------------------------
# GPU detection (ctypes/NVML -> nvidia-smi -> WMI/PowerShell -> CPU-only)
# --------------------------------------------------------------------------------------
@dataclass
class GpuInfo:
    vendor: str = "unknown"  # "nvidia" | "amd" | "intel" | "unknown"
    name: str = "No NVIDIA GPU detected"
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    driver_version: str = ""
    compute_cap: str = ""
    cuda_supported: bool = False
    recommended_preset: str = "low_vram"
    tier_label: str = ""


_PRESET_LABELS = {
    "low_vram": "Low VRAM",
    "balanced": "Balanced",
    "high": "High performance",
}

_PRESET_PARAMS: dict[str, dict[str, object]] = {
    "low_vram": {
        "fp16": True,
        "f0_method": "fcpe",
        "rvc_block_ms": 150,
        "rvc_extra_time_s": 0.40,
        "seedvc_block_ms": 480,
        "seedvc_extra_time_s": 0.50,
        "diffusion_steps": 4,
    },
    "balanced": {
        "fp16": True,
        "f0_method": "rmvpe",
        "rvc_block_ms": 120,
        "rvc_extra_time_s": 0.50,
        "seedvc_block_ms": 480,
        "seedvc_extra_time_s": 0.50,
        "diffusion_steps": 6,
    },
    "high": {
        "fp16": True,
        "f0_method": "rmvpe",
        "rvc_block_ms": 100,
        "rvc_extra_time_s": 0.60,
        "seedvc_block_ms": 420,
        "seedvc_extra_time_s": 0.60,
        "diffusion_steps": 8,
    },
}


class _NVMLMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


_NVML_SUCCESS = 0
_GPU_CACHE: Optional[tuple[float, GpuInfo]] = None
_GPU_CACHE_LOCK = threading.Lock()


def _tier_label(
    name: str,
    vendor: str,
    vram_total_mb: int,
    compute_cap: str,
    preset: str,
    cuda_supported: bool,
) -> str:
    """Build a short human-readable GPU summary for the UI."""
    gb = max(0.0, float(vram_total_mb)) / 1024.0
    if not cuda_supported:
        if vram_total_mb <= 0:
            return "No NVIDIA GPU detected - CPU only"
        return f"{name} ({vendor}) - CUDA unavailable, CPU only"
    parts = [name or "NVIDIA GPU", f"{gb:.1f} GB VRAM"]
    if compute_cap:
        parts.append(f"CUDA {compute_cap}")
    parts.append(f"{_PRESET_LABELS.get(preset, preset)} preset")
    return " - ".join(parts)


def _build_gpu_info(
    *,
    vendor: str,
    name: str,
    vram_total_mb: int,
    vram_free_mb: int = 0,
    driver_version: str = "",
    compute_cap: str = "",
    cuda_supported: Optional[bool] = None,
) -> GpuInfo:
    total = max(0, int(vram_total_mb))
    free = max(0, int(vram_free_mb))
    if cuda_supported is None:
        cuda_supported = vendor == "nvidia" and total > 0
    info = GpuInfo(
        vendor=vendor or "unknown",
        name=(name or "").strip() or "No NVIDIA GPU detected",
        vram_total_mb=total,
        vram_free_mb=free,
        driver_version=str(driver_version or "").strip(),
        compute_cap=str(compute_cap or "").strip(),
        cuda_supported=bool(cuda_supported),
    )
    info.recommended_preset = recommend_preset(info)
    info.tier_label = _tier_label(
        info.name,
        info.vendor,
        info.vram_total_mb,
        info.compute_cap,
        info.recommended_preset,
        info.cuda_supported,
    )
    return info


def _load_nvml():
    """Load NVML without ever raising (returns None when the driver lacks it)."""
    candidates = ("nvml.dll", "nvml") if sys.platform == "win32" else ("libnvidia-ml.so.1",)
    for candidate in candidates:
        try:
            lib = ctypes.WinDLL(candidate) if sys.platform == "win32" else ctypes.CDLL(candidate)
        except OSError:
            continue
        except Exception:  # pragma: no cover - defensive
            continue
        if lib is not None:
            return lib
    return None


def _nvml_name(lib, handle) -> str:
    base = getattr(lib, "nvmlDeviceGetName", None)
    if base is None:
        return ""
    base.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
    base.restype = ctypes.c_int
    buf = ctypes.create_string_buffer(128)
    try:
        if base(handle, buf, ctypes.c_uint(len(buf))) != _NVML_SUCCESS:
            return ""
    except Exception:
        return ""
    return buf.value.decode("utf-8", errors="replace").strip()


def _nvml_memory(lib, handle) -> tuple[int, int]:
    fn = getattr(lib, "nvmlDeviceGetMemoryInfo", None)
    if fn is None:
        return 0, 0
    fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NVMLMemory)]
    fn.restype = ctypes.c_int
    mem = _NVMLMemory()
    try:
        if fn(handle, ctypes.byref(mem)) != _NVML_SUCCESS:
            return 0, 0
    except Exception:
        return 0, 0
    return int(mem.total // (1024 * 1024)), int(mem.free // (1024 * 1024))


def _nvml_compute_cap(lib, handle) -> str:
    fn = getattr(lib, "nvmlDeviceGetCudaComputeCapability", None)
    if fn is None:
        return ""
    fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    fn.restype = ctypes.c_int
    major = ctypes.c_int(0)
    minor = ctypes.c_int(0)
    try:
        if fn(handle, ctypes.byref(major), ctypes.byref(minor)) != _NVML_SUCCESS:
            return ""
    except Exception:
        return ""
    if major.value <= 0:
        return ""
    return f"{major.value}.{minor.value}"


def _detect_gpu_nvml() -> Optional[GpuInfo]:
    """Query the NVIDIA Management Library directly through ctypes (no pip packages)."""
    lib = _load_nvml()
    if lib is None:
        return None

    init = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
    shutdown = getattr(lib, "nvmlShutdown", None)
    get_handle = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(
        lib, "nvmlDeviceGetHandleByIndex", None
    )
    if init is None or get_handle is None:
        return None

    init.restype = ctypes.c_int
    get_handle.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
    get_handle.restype = ctypes.c_int

    initialized = False
    try:
        init.restype = ctypes.c_int
        if init() != _NVML_SUCCESS:
            return None
        initialized = True

        handle = ctypes.c_void_p()
        if get_handle(ctypes.c_uint(0), ctypes.byref(handle)) != _NVML_SUCCESS or not handle:
            return None

        name = _nvml_name(lib, handle) or "NVIDIA GPU"
        total_mb, free_mb = _nvml_memory(lib, handle)
        compute_cap = _nvml_compute_cap(lib, handle)

        driver = ""
        drv_fn = getattr(lib, "nvmlSystemGetDriverVersion", None)
        if drv_fn is not None:
            drv_fn.argtypes = [ctypes.c_char_p, ctypes.c_uint]
            drv_fn.restype = ctypes.c_int
            drv_buf = ctypes.create_string_buffer(80)
            try:
                if drv_fn(drv_buf, ctypes.c_uint(len(drv_buf))) == _NVML_SUCCESS:
                    driver = drv_buf.value.decode("utf-8", errors="replace").strip()
            except Exception:
                driver = ""

        if total_mb <= 0:
            return None
        return _build_gpu_info(
            vendor="nvidia",
            name=name,
            vram_total_mb=total_mb,
            vram_free_mb=free_mb,
            driver_version=driver,
            compute_cap=compute_cap,
            cuda_supported=True,
        )
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("NVML probe failed: %s", exc)
        return None
    finally:
        if initialized and shutdown is not None:
            try:
                shutdown.restype = ctypes.c_int
                shutdown()
            except Exception:
                pass


def _to_int(value: object) -> int:
    try:
        return max(0, int(float(str(value).strip().replace(",", ""))))
    except (TypeError, ValueError):
        return 0


def _detect_gpu_nvidia_smi() -> Optional[GpuInfo]:
    """Fallback probe using the bundled with-driver nvidia-smi.exe (hidden, 5s timeout)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        candidate = Path(system_root) / "System32" / "nvidia-smi.exe"
        if not candidate.is_file():
            return None
        exe = str(candidate)

    cmd = [
        exe,
        "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_NO_WINDOW,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("nvidia-smi probe failed: %s", exc)
        return None

    if res.returncode != 0:
        return None

    first_line = ""
    for line in (res.stdout or "").splitlines():
        if line.strip():
            first_line = line.strip()
            break
    if not first_line:
        return None

    parts = [part.strip() for part in first_line.rsplit(",", 4)]
    if len(parts) < 5:
        return None

    name, total_raw, free_raw, driver, cc_raw = parts
    compute_cap = "" if cc_raw.upper() in ("[N/A]", "N/A") else cc_raw
    total_mb = _to_int(total_raw)
    if total_mb <= 0:
        return None
    return _build_gpu_info(
        vendor="nvidia",
        name=name or "NVIDIA GPU",
        vram_total_mb=total_mb,
        vram_free_mb=_to_int(free_raw),
        driver_version="" if driver.upper() in ("[N/A]", "N/A") else driver,
        compute_cap=compute_cap,
        cuda_supported=True,
    )


def _classify_vendor(name: str) -> str:
    lowered = (name or "").lower()
    if any(token in lowered for token in ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla")):
        return "nvidia"
    if any(token in lowered for token in ("amd", "radeon", "firepro")):
        return "amd"
    if "intel" in lowered or "arc " in lowered or "iris" in lowered:
        return "intel"
    return "unknown"


def _detect_gpu_wmi() -> Optional[GpuInfo]:
    """Last-resort adapter probe via PowerShell/CIM Win32_VideoController (hidden)."""
    powershell = shutil.which("powershell") or shutil.which("pwsh")
    if not powershell:
        return None

    script = (
        "$ErrorActionPreference='SilentlyContinue';"
        "Get-CimInstance -ClassName Win32_VideoController |"
        " Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json -Compress"
    )
    cmd = [
        powershell,
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        script,
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_NO_WINDOW,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("WMI video adapter probe failed: %s", exc)
        return None

    raw = (res.stdout or "").strip()
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if isinstance(data, dict):
        adapters = [data]
    elif isinstance(data, list):
        adapters = [item for item in data if isinstance(item, dict)]
    else:
        return None
    if not adapters:
        return None

    chosen = next(
        (a for a in adapters if _classify_vendor(str(a.get("Name") or "")) == "nvidia"),
        adapters[0],
    )
    name = str(chosen.get("Name") or "").strip() or "Unknown display adapter"
    vendor = _classify_vendor(name)
    ram_raw = chosen.get("AdapterRAM")
    try:
        ram_bytes = abs(int(str(ram_raw).strip()))
    except (TypeError, ValueError):
        ram_bytes = 0
    total_mb = ram_bytes // (1024 * 1024)
    return _build_gpu_info(
        vendor=vendor,
        name=name,
        vram_total_mb=total_mb,
        vram_free_mb=0,
        driver_version=str(chosen.get("DriverVersion") or "").strip(),
        compute_cap="",
        cuda_supported=(vendor == "nvidia" and total_mb > 0),
    )


def _detect_gpu_uncached() -> GpuInfo:
    for probe in (_detect_gpu_nvml, _detect_gpu_nvidia_smi, _detect_gpu_wmi):
        try:
            info = probe()
        except Exception as exc:  # pragma: no cover - probes must never raise
            logger.debug("GPU probe %s failed: %s", getattr(probe, "__name__", probe), exc)
            info = None
        if info is not None:
            return info
    return _build_gpu_info(vendor="unknown", name="No NVIDIA GPU detected", vram_total_mb=0)


def detect_gpu() -> GpuInfo:
    """Detect the primary GPU with zero third-party dependencies. Never raises."""
    global _GPU_CACHE
    with _GPU_CACHE_LOCK:
        cached = _GPU_CACHE
        if cached is not None and (time.monotonic() - cached[0]) < _GPU_CACHE_TTL_S:
            return GpuInfo(**vars(cached[1]))
    try:
        info = _detect_gpu_uncached()
    except Exception as exc:  # pragma: no cover - absolute safety net
        logger.warning("GPU detection failed entirely: %s", exc)
        info = _build_gpu_info(vendor="unknown", name="No NVIDIA GPU detected", vram_total_mb=0)
    with _GPU_CACHE_LOCK:
        _GPU_CACHE = (time.monotonic(), info)
    return GpuInfo(**vars(info))


def recommend_preset(gpu: GpuInfo) -> str:
    """Map detected VRAM to the realtime AI preset (RTX 2060/3060/4060 => balanced)."""
    total = max(0, int(getattr(gpu, "vram_total_mb", 0) or 0))
    if total >= 10000:
        return "high"
    if total >= 6000:
        return "balanced"
    return "low_vram"


def preset_params(preset: str, gpu: Optional[GpuInfo] = None) -> dict:
    """Resolve a preset name ("auto" included) into concrete realtime tuning values."""
    name = str(preset or "auto").strip().lower()
    if name == "auto" or name not in _PRESET_PARAMS:
        name = recommend_preset(gpu if gpu is not None else detect_gpu())
    if name not in _PRESET_PARAMS:
        name = "low_vram"
    params = dict(_PRESET_PARAMS[name])
    params["preset"] = name
    # Stable key order for callers that persist the dict as JSON.
    ordered = {
        "preset": name,
        "fp16": bool(params["fp16"]),
        "f0_method": str(params["f0_method"]),
        "rvc_block_ms": int(params["rvc_block_ms"]),
        "rvc_extra_time_s": float(params["rvc_extra_time_s"]),
        "seedvc_block_ms": int(params["seedvc_block_ms"]),
        "seedvc_extra_time_s": float(params["seedvc_extra_time_s"]),
        "diffusion_steps": int(params["diffusion_steps"]),
    }
    return ordered


# --------------------------------------------------------------------------------------
# Download guardrails (mirrors updater.py: strict HTTPS + allowlisted hosts + redirects)
# --------------------------------------------------------------------------------------
def _build_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    if hasattr(ssl, "TLSVersion"):
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ctx


def _validate_download_url(url: str) -> str:
    """Return *url* unchanged when it is a safe allowlisted HTTPS URL, else raise."""
    if not isinstance(url, str) or not url:
        raise UntrustedDownloadError("Download URL must be a non-empty string.")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) >= 127 or ch == "\\" for ch in url):
        raise UntrustedDownloadError(f"Refused download URL with invalid characters: {url!r}")
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError as exc:
        raise UntrustedDownloadError(f"Refused malformed download URL: {url!r}") from exc

    if parsed.scheme.lower() != "https":
        raise UntrustedDownloadError(f"Refused non-HTTPS download URL: {url}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise UntrustedDownloadError(f"Refused download URL with credentials: {url}")
    try:
        port = parsed.port
    except ValueError as exc:
        raise UntrustedDownloadError(f"Refused download URL with invalid port: {url}") from exc
    if port not in (None, 443):
        raise UntrustedDownloadError(f"Refused download URL on non-443 port: {url}")

    host = (parsed.hostname or "").lower()
    if not host or host.endswith("."):
        raise UntrustedDownloadError(f"Refused download URL with invalid host: {url}")
    if parsed.netloc.lower() not in (host, f"{host}:443"):
        raise UntrustedDownloadError(f"Refused download URL with mismatched netloc: {url}")
    if host not in ALLOWED_DOWNLOAD_HOSTS and not any(
        host.endswith(suffix) and len(host) > len(suffix)
        for suffix in ALLOWED_DOWNLOAD_HOST_SUFFIXES
    ):
        raise UntrustedDownloadError(f"Refused download from untrusted host: {host}")
    if not parsed.path or not parsed.path.startswith("/") or parsed.path.strip("/") == "":
        raise UntrustedDownloadError(f"Refused download URL without a valid resource path: {url}")
    for segment in parsed.path.split("/"):
        if not segment:
            continue
        try:
            decoded = urllib.parse.unquote(segment, errors="strict")
        except (UnicodeDecodeError, ValueError):
            raise UntrustedDownloadError(f"Refused download URL with malformed escaping: {url}")
        if decoded in (".", "..") or "\\" in decoded or "\x00" in decoded:
            raise UntrustedDownloadError(f"Refused download URL with path traversal: {url}")
    return url


class _AiPackRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate EVERY redirect hop against the AI pack HTTPS host allowlist."""

    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        try:
            _validate_download_url(resolved)
        except UntrustedDownloadError:
            if fp is not None:
                try:
                    fp.close()
                except Exception:
                    pass
            raise
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _build_opener() -> urllib.request.OpenerDirector:
    opener = urllib.request.OpenerDirector()
    opener.add_handler(urllib.request.ProxyHandler())
    opener.add_handler(urllib.request.UnknownHandler())
    opener.add_handler(urllib.request.HTTPSHandler(context=_build_ssl_context()))
    opener.add_handler(_AiPackRedirectHandler())
    opener.add_handler(urllib.request.HTTPErrorProcessor())
    opener.add_handler(urllib.request.HTTPDefaultErrorHandler())
    return opener


def _open_trusted_url(url: str, *, timeout: float):
    _validate_download_url(url)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": f"ClipMic/{paths.APP_VERSION} (AI pack)",
            "Accept": "*/*",
            "Accept-Encoding": "identity",
        },
        method="GET",
    )
    resp = _build_opener().open(req, timeout=timeout)
    final_url = resp.geturl() if hasattr(resp, "geturl") else url
    if final_url:
        try:
            _validate_download_url(final_url)
        except UntrustedDownloadError:
            try:
                resp.close()
            except Exception:
                pass
            raise
    return resp


def _is_cancelled(cancel_event: Optional[threading.Event]) -> bool:
    return bool(cancel_event is not None and cancel_event.is_set())


def _download_file(
    url: str,
    dst_path: str | Path,
    *,
    expected_sha256: Optional[str] = None,
    progress_cb: Optional[DownloadProgressCb] = None,
    cancel_event: Optional[threading.Event] = None,
    timeout_s: float = 60,
) -> Path:
    """Stream an allowlisted HTTPS file into ``dst.part`` then atomically promote it."""
    _validate_download_url(url)
    expected = ""
    if expected_sha256:
        expected = str(expected_sha256).strip().lower()
        if re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            raise ValueError(f"Invalid SHA-256 digest: {expected_sha256!r}")

    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    if _is_cancelled(cancel_event):
        raise AiPackCancelled("Download cancelled.")

    max_attempts = 3
    last_exc: Optional[BaseException] = None
    for attempt in range(1, max_attempts + 1):
        if _is_cancelled(cancel_event):
            raise AiPackCancelled("Download cancelled.")
        digest = hashlib.sha256()
        downloaded = 0
        try:
            with _open_trusted_url(url, timeout=timeout_s) as resp:
                header_len = resp.headers.get("Content-Length") if resp.headers else None
                try:
                    total = int(header_len) if header_len is not None else 0
                except (TypeError, ValueError):
                    total = 0
                total = max(0, total)
                if total > _MAX_DOWNLOAD_BYTES:
                    raise AiPackError("Download exceeds the maximum allowed size.")

                with part.open("wb") as fh:
                    while True:
                        if _is_cancelled(cancel_event):
                            raise AiPackCancelled("Download cancelled.")
                        chunk = resp.read(_DOWNLOAD_CHUNK)
                        if not chunk:
                            break
                        downloaded += len(chunk)
                        if downloaded > _MAX_DOWNLOAD_BYTES:
                            raise AiPackError("Download exceeded the maximum allowed size.")
                        fh.write(chunk)
                        digest.update(chunk)
                        if progress_cb is not None:
                            try:
                                progress_cb(downloaded, total)
                            except Exception:
                                pass

            if _is_cancelled(cancel_event):
                raise AiPackCancelled("Download cancelled.")
            if downloaded <= 0:
                raise AiPackError(f"Downloaded file is empty: {url}")

            if expected:
                actual = digest.hexdigest()
                if not hmac.compare_digest(actual, expected):
                    raise AiPackError(
                        f"SHA-256 mismatch for {dst.name}: expected {expected}, got {actual}."
                    )

            os.replace(part, dst)
            return dst
        except (UntrustedDownloadError, AiPackCancelled, AiPackError, ValueError):
            try:
                if part.exists():
                    part.unlink()
            except OSError:
                pass
            raise
        except urllib.error.HTTPError as exc:
            try:
                if part.exists():
                    part.unlink()
            except OSError:
                pass
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt >= max_attempts:
                raise
            last_exc = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            try:
                if part.exists():
                    part.unlink()
            except OSError:
                pass
            if attempt >= max_attempts:
                raise
            last_exc = exc

        backoff = min(8.0, 2.0 * attempt)
        logger.warning(
            "Download attempt %d/%d failed for %s (%s); retrying in %.1fs...",
            attempt,
            max_attempts,
            dst.name,
            last_exc,
            backoff,
        )
        deadline = time.monotonic() + backoff
        while time.monotonic() < deadline:
            if _is_cancelled(cancel_event):
                raise AiPackCancelled("Download cancelled.")
            time.sleep(0.1)
    assert last_exc is not None
    raise last_exc


def _atomic_write_json(path: Path, data: dict) -> None:
    """Write JSON atomically (temp file + os.replace), matching ClipMic's config style."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _emit(progress_cb: Optional[ProgressCb], stage: str, pct: float, detail: str) -> None:
    if progress_cb is None:
        return
    try:
        progress_cb(stage, max(0.0, min(100.0, float(pct))), str(detail))
    except Exception:
        logger.debug("AI pack progress callback raised; ignoring.", exc_info=True)


# --------------------------------------------------------------------------------------
# AI pack layout, model specs, and status
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    """One downloadable base model (HTTP file or Hugging Face snapshot directory)."""

    key: str
    label: str
    rel_path: tuple[str, ...]
    url: str = ""
    sha256: str = ""
    snapshot_repo: str = ""
    allow_patterns: tuple[str, ...] = ()
    approx_mb: int = 1

    def target(self) -> Path:
        return paths.ai_models_dir().joinpath(*self.rel_path)


BASE_MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="silero_vad",
        label="Silero VAD",
        rel_path=("silero_vad.onnx",),
        url="https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx",
        approx_mb=2,
    ),
    ModelSpec(
        key="rvc_rmvpe",
        label="RVC RMVPE pitch model",
        rel_path=("rvc", "rmvpe.pt"),
        url="https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt",
        approx_mb=180,
    ),
    ModelSpec(
        key="rvc_contentvec",
        label="ContentVec (transformers format)",
        rel_path=("rvc", "contentvec"),
        snapshot_repo="lengyue233/content-vec-best",
        approx_mb=400,
    ),
    ModelSpec(
        key="seedvc_dit",
        label="Seed-VC DiT model",
        rel_path=("seedvc", "DiT_uvit_tat_xlsr_ema.pth"),
        url="https://huggingface.co/Plachta/Seed-VC/resolve/main/DiT_uvit_tat_xlsr_ema.pth",
        approx_mb=145,
    ),
    ModelSpec(
        key="seedvc_cfg",
        label="Seed-VC config",
        rel_path=("seedvc", "config_dit_mel_seed_uvit_xlsr_tiny.yml"),
        url="https://huggingface.co/Plachta/Seed-VC/resolve/main/config_dit_mel_seed_uvit_xlsr_tiny.yml",
        approx_mb=1,
    ),
    ModelSpec(
        key="seedvc_campplus",
        label="Seed-VC CAM++ speaker embedding",
        rel_path=("seedvc", "campplus_cn_common.bin"),
        url="https://huggingface.co/funasr/campplus/resolve/main/campplus_cn_common.bin",
        approx_mb=30,
    ),
    ModelSpec(
        key="seedvc_hift",
        label="Seed-VC HiFT vocoder",
        rel_path=("seedvc", "hift.pt"),
        url="https://huggingface.co/Plachta/Seed-VC/resolve/main/hift.pt",
        approx_mb=85,
    ),
    ModelSpec(
        key="seedvc_xlsr",
        label="wav2vec2 XLS-R 300M",
        rel_path=("seedvc", "xlsr"),
        snapshot_repo="facebook/wav2vec2-xls-r-300m",
        allow_patterns=(
            "config.json",
            "preprocessor_config.json",
            "pytorch_model.bin",
            "model.safetensors",
        ),
        approx_mb=1200,
    ),
)


def _ai_temp_dir() -> Path:
    d = paths.ai_dir() / "temp"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_venv_python() -> Path:
    """Path to the isolated AI runtime interpreter (may not exist yet)."""
    return paths.ai_venv_dir() / "Scripts" / "python.exe"


def manifest_path() -> Path:
    return paths.ai_dir() / "install_manifest.json"


def _read_manifest() -> dict:
    path = manifest_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Ignoring unreadable AI install manifest %s (%s)", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def _dir_has_files(path: Path) -> bool:
    if not path.is_dir():
        return False
    try:
        for item in path.rglob("*"):
            try:
                if item.is_file() and item.stat().st_size > 0:
                    return True
            except OSError:
                continue
    except OSError:
        return False
    return False


def _model_present(spec: ModelSpec) -> bool:
    target = spec.target()
    if spec.snapshot_repo:
        return _dir_has_files(target)
    try:
        return target.is_file() and target.stat().st_size > 1024
    except OSError:
        return False


def _missing_models() -> list[str]:
    return [spec.key for spec in BASE_MODEL_SPECS if not _model_present(spec)]


def _dir_size_mb(root: Path) -> float:
    """Total size of a directory tree in MB (cached for 60s; venv trees are large)."""
    key = str(root)
    now = time.monotonic()
    with _SIZE_CACHE_LOCK:
        cached = _SIZE_CACHE.get(key)
        if cached is not None and (now - cached[0]) < 60.0:
            return cached[1]

    total = 0
    if root.is_dir():
        try:
            for item in root.rglob("*"):
                try:
                    if item.is_file():
                        total += item.stat().st_size
                except OSError:
                    continue
        except OSError:
            pass
    value = round(total / (1024 * 1024), 1)
    with _SIZE_CACHE_LOCK:
        _SIZE_CACHE[key] = (now, value)
    return value


def get_install_status() -> dict:
    """Summarize AI pack health without importing torch or touching the network."""
    manifest = _read_manifest()
    try:
        version = int(manifest.get("version") or 0)
    except (TypeError, ValueError):
        version = 0
    venv_ok = get_venv_python().is_file()
    missing = _missing_models()
    models_ok = not missing
    installed = bool(version == AI_PACK_VERSION and venv_ok and models_ok)
    cuda_index = str(manifest.get("cuda_index") or CUDA_INDEX)
    return {
        "installed": installed,
        "version": version,
        "venv_ok": venv_ok,
        "models_ok": models_ok,
        "missing_models": missing,
        "disk_mb": _dir_size_mb(paths.ai_dir()),
        "cuda_index": cuda_index,
    }


def is_ai_pack_installed() -> bool:
    return bool(get_install_status()["installed"])


# --------------------------------------------------------------------------------------
# Subprocess helpers (hidden windows, streaming output, cancellation, tree kill)
# --------------------------------------------------------------------------------------
def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    for var in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "TCL_LIBRARY", "TK_LIBRARY"):
        env.pop(var, None)
    if paths.is_frozen():
        bundle_norm = os.path.normcase(os.path.normpath(str(paths.bundle_dir())))
        path_val = env.get("PATH", "")
        if path_val:
            cleaned = [
                p for p in path_val.split(os.pathsep)
                if p and os.path.normcase(os.path.normpath(p)) != bundle_norm
            ]
            env["PATH"] = os.pathsep.join(cleaned)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    env.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    env.setdefault("DO_NOT_TRACK", "1")
    # Always trust the Windows native system TLS certificate store in uv
    # (both uv >=0.10 UV_SYSTEM_CERTS and uv <0.10 UV_NATIVE_TLS) so Cloudflare R2,
    # Google Trust Services, and antivirus/ISP certs never fail with UnknownIssuer.
    env["UV_SYSTEM_CERTS"] = "true"
    env["UV_NATIVE_TLS"] = "true"
    env.setdefault("UV_HTTP_TIMEOUT", "300")
    env.setdefault("UV_HTTP_RETRIES", "5")
    # Keep uv's download cache and any managed Python fully inside the AI data dir so
    # ClipMic never scatters multi-GB artifacts across the user profile.
    env["UV_CACHE_DIR"] = str(paths.ai_dir() / "cache")
    env["UV_PYTHON_INSTALL_DIR"] = str(paths.ai_dir() / "python")
    return env


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Terminate a child process and all of its descendants (uv -> pip builders)."""
    try:
        if proc.poll() is None:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                creationflags=_NO_WINDOW,
                timeout=10,
                check=False,
            )
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        if proc.poll() is None:
            proc.kill()
    except (OSError, ValueError):
        pass
    try:
        proc.wait(timeout=5)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass


def _run_streaming(
    cmd: list[str],
    *,
    stage: str,
    start_pct: float,
    end_pct: float,
    progress_cb: Optional[ProgressCb] = None,
    cancel_event: Optional[threading.Event] = None,
    timeout_s: Optional[float] = None,
    cwd: Optional[Path] = None,
) -> str:
    """Run a console command hidden from the user, streaming output into progress."""
    logger.info("AI pack: running %s", " ".join(cmd[:4]))
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_NO_WINDOW,
        env=_child_env(),
        cwd=str(cwd) if cwd is not None else None,
    )
    sink: "queue.Queue[Optional[str]]" = queue.Queue()
    tail: deque[str] = deque(maxlen=120)

    def _reader() -> None:
        try:
            stream = proc.stdout
            if stream is not None:
                for line in stream:
                    sink.put(line)
        except Exception:  # pragma: no cover - reader must not raise into the thread
            pass
        finally:
            sink.put(None)

    reader = threading.Thread(target=_reader, name="clipmic-ai-log", daemon=True)
    reader.start()

    started = time.monotonic()
    pct = float(start_pct)
    step = max(0.05, (float(end_pct) - float(start_pct)) * 0.015)
    try:
        while True:
            if _is_cancelled(cancel_event):
                _kill_process_tree(proc)
                raise AiPackCancelled(f"{stage} cancelled.")
            if timeout_s is not None and (time.monotonic() - started) > timeout_s:
                _kill_process_tree(proc)
                raise AiPackError(f"{stage} timed out after {int(timeout_s)}s.")
            try:
                line = sink.get(timeout=0.4)
            except queue.Empty:
                pct = min(float(end_pct) - 0.1, pct + step * 0.2)
                _emit(progress_cb, stage, pct, f"Waiting for {stage.lower()}...")
                continue
            if line is None:
                break
            tail.append(line.rstrip("\r\n"))
            pct = min(float(end_pct) - 0.1, pct + step)
            text = tail[-1].strip()
            if text:
                _emit(progress_cb, stage, pct, text[:180])
    finally:
        if proc.poll() is None and _is_cancelled(cancel_event):
            _kill_process_tree(proc)

    try:
        proc.wait(timeout=30)
    except (OSError, subprocess.SubprocessError):
        _kill_process_tree(proc)
    rc = proc.returncode
    output = "\n".join(tail)
    if rc != 0:
        detail = output.strip() or f"exit code {rc}"
        logger.warning("AI pack %s failed (exit %d):\n%s", stage, rc, detail[-2000:])
        summary = _summarize_cli_error(detail, rc)
        raise AiPackError(f"{stage} failed: {summary}")
    _emit(progress_cb, stage, float(end_pct), f"{stage} complete.")
    return output


def _summarize_cli_error(output: str, rc: int) -> str:
    """Extract a short, readable error line from verbose CLI output."""
    lines = [ln.strip() for ln in (output or "").splitlines() if ln.strip()]
    important = [
        ln
        for ln in lines
        if any(
            ln.lower().startswith(prefix)
            for prefix in ("error:", "cause:", "runtimeerror:", "oserror:", "sslerror:")
        )
    ]
    if important:
        chosen = " | ".join(important[:3])
    elif lines:
        chosen = lines[-1]
    else:
        chosen = f"exit code {rc}"
    if len(chosen) > 320:
        chosen = chosen[:317] + "..."
    return chosen


def _run_streaming_with_retry(
    cmd: list[str],
    *,
    stage: str,
    start_pct: float,
    end_pct: float,
    progress_cb: Optional[ProgressCb] = None,
    cancel_event: Optional[threading.Event] = None,
    timeout_s: Optional[float] = None,
    cwd: Optional[Path] = None,
    retries: int = 2,
) -> str:
    """Run a streaming command with automatic retry on transient network/TLS hiccups."""
    attempts = max(1, int(retries) + 1)
    for attempt in range(1, attempts + 1):
        try:
            return _run_streaming(
                cmd,
                stage=stage,
                start_pct=start_pct,
                end_pct=end_pct,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
                timeout_s=timeout_s,
                cwd=cwd,
            )
        except AiPackCancelled:
            raise
        except AiPackError as exc:
            msg_low = str(exc).lower()
            transient = any(
                tok in msg_low
                for tok in (
                    "failed to fetch",
                    "timed out",
                    "timeout",
                    "connection",
                    "connect",
                    "reset",
                    "incompleteread",
                    "broken pipe",
                    "502",
                    "503",
                    "504",
                    "429",
                    "temporary failure",
                    "eof",
                )
            )
            if not transient or attempt >= attempts:
                raise
            backoff = min(10.0, 3.0 * attempt)
            _emit(
                progress_cb,
                stage,
                start_pct,
                f"Network hiccup during {stage.lower()}; retrying ({attempt + 1}/{attempts})...",
            )
            deadline = time.monotonic() + backoff
            while time.monotonic() < deadline:
                if _is_cancelled(cancel_event):
                    raise AiPackCancelled(f"{stage} cancelled.")
                time.sleep(0.1)
    raise AiPackError(f"{stage} failed.")


def _run_quiet(
    cmd: list[str],
    *,
    timeout_s: float,
    cwd: Optional[Path] = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_NO_WINDOW,
        env=_child_env(),
        timeout=timeout_s,
        cwd=str(cwd) if cwd is not None else None,
        check=False,
    )


# --------------------------------------------------------------------------------------
# uv bootstrap
# --------------------------------------------------------------------------------------
def _safe_zip_members(zf: zipfile.ZipFile) -> None:
    """Reject absolute paths, drive letters, and '..' traversal inside a zip archive."""
    total = 0
    for info in zf.infolist():
        raw_name = info.filename or ""
        name = raw_name.replace("\\", "/")
        if not name or name in (".", ".."):
            raise ValueError("Archive contains an invalid entry name.")
        if name.startswith("/"):
            raise ValueError(f"Archive contains an absolute path: {raw_name!r}")
        if re.match(r"^[A-Za-z]:", name):
            raise ValueError(f"Archive contains a drive-qualified path: {raw_name!r}")
        if "\x00" in name:
            raise ValueError("Archive contains a NUL byte in an entry name.")
        parts = [part for part in name.split("/") if part not in ("", ".")]
        if ".." in parts:
            raise ValueError(f"Archive entry escapes the target directory: {raw_name!r}")
        if info.flag_bits & 0x1:
            raise ValueError("Archive is encrypted and cannot be extracted.")
        total += max(0, int(info.file_size))
        if total > _MAX_VOICE_ARCHIVE_BYTES:
            raise ValueError("Archive is too large (max 1 GB uncompressed).")


def _ensure_uv_binary(
    progress_cb: Optional[ProgressCb] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Path:
    """Locate or download the official Astral ``uv`` executable into the AI bin dir."""
    local = paths.ai_bin_dir() / "uv.exe"
    if local.is_file() and local.stat().st_size > 0:
        return local

    found = shutil.which("uv")
    if found:
        candidate = Path(found)
        if candidate.is_file():
            return candidate

    _emit(progress_cb, "uv", 0.5, "Downloading the uv installer helper...")
    archive = _ai_temp_dir() / f"uv-{uuid.uuid4().hex[:8]}.zip"
    try:
        _download_file(
            _UV_WINDOWS_ZIP_URL,
            archive,
            progress_cb=lambda done, total: _emit(
                progress_cb,
                "uv",
                0.5 + (3.5 * (done / total) if total > 0 else 0.0),
                "Downloading uv...",
            ),
            cancel_event=cancel_event,
            timeout_s=90,
        )
        if _is_cancelled(cancel_event):
            raise AiPackCancelled("uv download cancelled.")

        try:
            with zipfile.ZipFile(archive) as zf:
                _safe_zip_members(zf)
                member = next(
                    (
                        info
                        for info in zf.infolist()
                        if not info.is_dir() and Path(info.filename.replace("\\", "/")).name.lower() == "uv.exe"
                    ),
                    None,
                )
                if member is None:
                    raise AiPackError("The downloaded uv archive did not contain uv.exe.")
                tmp_exe = local.with_name("uv.exe.part")
                with zf.open(member) as src, tmp_exe.open("wb") as out:
                    shutil.copyfileobj(src, out, _DOWNLOAD_CHUNK)
        except zipfile.BadZipFile as exc:
            raise AiPackError("Downloaded uv archive is corrupt.") from exc

        if not tmp_exe.is_file() or tmp_exe.stat().st_size <= 0:
            raise AiPackError("Failed to extract uv.exe.")
        os.replace(tmp_exe, local)
        try:
            os.chmod(local, stat.S_IEXEC | stat.S_IREAD | stat.S_IWRITE)
        except OSError:
            pass
        _emit(progress_cb, "uv", 4.0, "uv helper ready.")
        return local
    finally:
        try:
            if archive.exists():
                archive.unlink()
        except OSError:
            pass
        try:
            leftover = local.with_name("uv.exe.part")
            if leftover.exists():
                leftover.unlink()
        except OSError:
            pass


# --------------------------------------------------------------------------------------
# AI pack installation
# --------------------------------------------------------------------------------------
_HF_PULL_SCRIPT = '''
import json
import sys
import time

try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

from huggingface_hub import snapshot_download

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    payload = json.load(fh)

kwargs = {"repo_id": payload["repo"], "local_dir": payload["dest"]}
allow = payload.get("allow") or []
if allow:
    kwargs["allow_patterns"] = allow

last_exc = None
for attempt in range(1, 4):
    try:
        path = snapshot_download(**kwargs)
        print("CLIPMIC_SNAPSHOT_OK " + str(path))
        sys.exit(0)
    except Exception as exc:
        last_exc = exc
        if attempt >= 3:
            raise
        print(f"Download retry {attempt}/3 after error: {exc}", flush=True)
        time.sleep(2.5 * attempt)
raise last_exc
'''


_CUDA_CHECK_SCRIPT = '''
import json

info = {"cuda_available": False, "torch_version": "", "cuda_version": "", "device_name": ""}
try:
    import torch

    info["torch_version"] = str(getattr(torch, "__version__", ""))
    info["cuda_version"] = str(getattr(getattr(torch, "version", None), "cuda", "") or "")
    info["cuda_available"] = bool(torch.cuda.is_available())
    if info["cuda_available"]:
        try:
            info["device_name"] = str(torch.cuda.get_device_name(0))
        except Exception:
            info["device_name"] = ""
except Exception as exc:
    info["error"] = f"{type(exc).__name__}: {exc}"

print("CLIPMIC_CUDA_INFO:" + json.dumps(info))
'''


def _install_runtime_packages(uv: Path, venv_py: Path, progress_cb, cancel_event) -> None:
    """Install CUDA PyTorch + all AI runtime deps in one unified uv solve.

    Passing PyPI as ``--index-url`` and the PyTorch CUDA wheel repo as
    ``--extra-index-url`` with ``--index-strategy first-index`` makes uv check
    the CUDA wheel index FIRST for torch/torchaudio (preventing a later pip
    install from overwriting CUDA torch with CPU-only torch from PyPI) while
    resolving all remaining packages from PyPI.
    """
    _run_streaming_with_retry(
        [
            str(uv),
            "pip",
            "install",
            "--python",
            str(venv_py),
            "--index-url",
            "https://pypi.org/simple",
            "--extra-index-url",
            TORCH_INDEX_URL,
            "--index-strategy",
            "first-index",
            *_TORCH_PACKAGES,
            *_AI_PACKAGES,
        ],
        stage="Installing CUDA PyTorch & AI runtime",
        start_pct=12.0,
        end_pct=55.0,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
        timeout_s=60 * 45,
        retries=2,
    )


def _pull_hf_snapshot(
    venv_py: Path,
    spec: ModelSpec,
    progress_cb: Optional[ProgressCb],
    cancel_event: Optional[threading.Event],
    start_pct: float,
    end_pct: float,
) -> None:
    """Run a tiny venv-side script that snapshots a Hugging Face repo into ai/models."""
    dest = spec.target()
    dest.mkdir(parents=True, exist_ok=True)
    script = _ai_temp_dir() / "hf_pull.py"
    payload = _ai_temp_dir() / f"hf_payload_{spec.key}.json"
    script.write_text(_HF_PULL_SCRIPT, encoding="utf-8")
    payload.write_text(
        json.dumps(
            {
                "repo": spec.snapshot_repo,
                "dest": str(dest),
                "allow": list(spec.allow_patterns),
            }
        ),
        encoding="utf-8",
    )
    try:
        _run_streaming_with_retry(
            [str(venv_py), str(script), str(payload)],
            stage=f"Downloading {spec.label}",
            start_pct=start_pct,
            end_pct=end_pct,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
            timeout_s=60 * 45,
            cwd=_ai_temp_dir(),
            retries=2,
        )
    finally:
        for leftover in (payload, script):
            try:
                if leftover.exists():
                    leftover.unlink()
            except OSError:
                pass


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(_DOWNLOAD_CHUNK)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as exc:
        logger.warning("Could not hash %s: %s", path, exc)
        return ""
    return digest.hexdigest()


def install_ai_pack(
    progress_cb: Optional[ProgressCb] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict:
    """1-click provisioning of the isolated AI runtime under %LOCALAPPDATA%\\ClipMic\\ai."""
    if not _INSTALL_LOCK.acquire(blocking=False):
        raise AiPackError("An AI pack installation is already running.")
    try:
        started = time.monotonic()
        venv_dir = paths.ai_venv_dir()
        venv_py = get_venv_python()

        # ---------------- Stage 1: uv + Python 3.11 venv (0-10%) ----------------
        _emit(progress_cb, "preparing", 0.0, "Preparing the isolated AI runtime...")
        uv = _ensure_uv_binary(progress_cb, cancel_event)
        if _is_cancelled(cancel_event):
            raise AiPackCancelled("AI pack installation cancelled.")

        if venv_py.is_file():
            _emit(progress_cb, "venv", 10.0, "Reusing the existing AI runtime environment.")
        else:
            _emit(progress_cb, "venv", 5.0, "Creating a Python 3.11 environment...")
            venv_cmd = [str(uv), "venv", "--python", "3.11"]
            if venv_dir.is_dir() and any(venv_dir.iterdir()):
                venv_cmd.append("--clear")
            venv_cmd.append(str(venv_dir))
            _run_streaming_with_retry(
                venv_cmd,
                stage="Creating Python 3.11 environment",
                start_pct=5.0,
                end_pct=10.0,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
                timeout_s=60 * 20,
                retries=2,
            )
            venv_py = get_venv_python()
            if not venv_py.is_file():
                raise AiPackError(
                    "Python 3.11 environment creation failed; the venv interpreter is missing."
                )
            _emit(progress_cb, "venv", 10.0, "Python 3.11 environment ready.")

        # ---------------- Stage 2: CUDA torch + runtime packages (10-55%) ----------------
        _emit(progress_cb, "torch", 11.0, "Installing CUDA PyTorch (cu124) & AI runtime...")
        _install_runtime_packages(uv, venv_py, progress_cb, cancel_event)
        if _is_cancelled(cancel_event):
            raise AiPackCancelled("AI pack installation cancelled.")

        # ---------------- Stage 3: base models (55-95%) ----------------
        weights = [max(1.0, float(spec.approx_mb)) for spec in BASE_MODEL_SPECS]
        total_weight = sum(weights) or 1.0
        cursor = 55.0
        downloaded_keys: list[str] = []
        for spec, weight in zip(BASE_MODEL_SPECS, weights):
            span = (95.0 - 55.0) * (weight / total_weight)
            seg_start, seg_end = cursor, cursor + span
            cursor = seg_end
            if _is_cancelled(cancel_event):
                raise AiPackCancelled("AI pack installation cancelled.")

            if _model_present(spec):
                _emit(progress_cb, "models", seg_end, f"{spec.label} already present.")
                downloaded_keys.append(spec.key)
                continue

            if spec.snapshot_repo:
                _pull_hf_snapshot(
                    venv_py, spec, progress_cb, cancel_event, seg_start, seg_end
                )
            else:
                target = spec.target()
                target.parent.mkdir(parents=True, exist_ok=True)
                _emit(
                    progress_cb,
                    "models",
                    seg_start,
                    f"Downloading {spec.label} (~{spec.approx_mb} MB)...",
                )
                _download_file(
                    spec.url,
                    target,
                    expected_sha256=spec.sha256 or None,
                    progress_cb=lambda done, total, _s=seg_start, _e=seg_end, _l=spec.label: _emit(
                        progress_cb,
                        "models",
                        _s + (_e - _s) * (done / total) if total > 0 else _s,
                        f"Downloading {_l}...",
                    ),
                    cancel_event=cancel_event,
                    timeout_s=300,
                )
            if not _model_present(spec):
                raise AiPackError(f"Model verification failed after download: {spec.label}")
            downloaded_keys.append(spec.key)

        # ---------------- Stage 4: verify + manifest (95-100%) ----------------
        _emit(progress_cb, "verify", 95.0, "Verifying the CUDA runtime...")
        check_script = _ai_temp_dir() / "cuda_check.py"
        check_script.write_text(_CUDA_CHECK_SCRIPT, encoding="utf-8")
        cuda_info: dict = {"cuda_available": False, "torch_version": "", "cuda_version": ""}
        try:
            res = _run_quiet([str(venv_py), str(check_script)], timeout_s=180)
            for line in (res.stdout or "").splitlines():
                if line.startswith("CLIPMIC_CUDA_INFO:"):
                    try:
                        parsed = json.loads(line.split(":", 1)[1])
                    except (ValueError, TypeError):
                        parsed = None
                    if isinstance(parsed, dict):
                        cuda_info = parsed
                    break
            if not cuda_info.get("torch_version"):
                stderr_tail = (res.stderr or "").strip()[-400:]
                if stderr_tail:
                    logger.warning("CUDA import check output: %s", stderr_tail)
                raise AiPackError(
                    "PyTorch failed to import in the AI runtime environment after installation."
                )
            gpu_probe = detect_gpu()
            if (gpu_probe.vendor == "nvidia" or gpu_probe.cuda_supported) and not cuda_info.get(
                "cuda_available"
            ):
                raise AiPackError(
                    "CUDA PyTorch verification failed on NVIDIA GPU "
                    f"(torch={cuda_info.get('torch_version')}, cuda={cuda_info.get('cuda_version') or 'none'}). "
                    "Please ensure your NVIDIA driver is up to date and retry."
                )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("CUDA verification could not run: %s", exc)
        finally:
            try:
                check_script.unlink()
            except OSError:
                pass

        _emit(progress_cb, "verify", 97.0, "Hashing downloaded models...")
        digests: dict[str, str] = {}
        for spec in BASE_MODEL_SPECS:
            if spec.snapshot_repo:
                continue
            target = spec.target()
            if target.is_file():
                digest = _sha256_of(target)
                if digest:
                    digests[spec.key] = digest

        _emit(progress_cb, "finalizing", 99.0, "Cleaning download cache and writing manifest...")
        cache_dir = paths.ai_dir() / "cache"
        if cache_dir.is_dir():
            try:
                _rmtree(cache_dir)
            except OSError as exc:
                logger.debug("Could not prune uv cache dir %s: %s", cache_dir, exc)
        manifest = {
            "version": AI_PACK_VERSION,
            "installed_at": _utc_now_iso(),
            "cuda_index": CUDA_INDEX,
            "torch_index_url": TORCH_INDEX_URL,
            "venv_python": str(venv_py),
            "cuda_available": bool(cuda_info.get("cuda_available")),
            "torch_version": str(cuda_info.get("torch_version") or ""),
            "cuda_version": str(cuda_info.get("cuda_version") or ""),
            "device_name": str(cuda_info.get("device_name") or ""),
            "packages": list(_TORCH_PACKAGES) + list(_AI_PACKAGES),
            "models": downloaded_keys,
            "files": digests,
            "install_seconds": round(time.monotonic() - started, 1),
        }
        _atomic_write_json(manifest_path(), manifest)
        _emit(progress_cb, "done", 100.0, "AI voice runtime installed.")

        status = get_install_status()
        status.update(
            {
                "cuda_available": manifest["cuda_available"],
                "torch_version": manifest["torch_version"],
                "venv_python": str(venv_py),
                "manifest_path": str(manifest_path()),
                "models": list(downloaded_keys),
            }
        )
        if not status["installed"]:
            # Manifest + venv + models should be complete here; surface a precise reason.
            problems = []
            if not status["venv_ok"]:
                problems.append("venv interpreter missing")
            if not status["models_ok"]:
                problems.append("missing models: " + ", ".join(status["missing_models"]))
            raise AiPackError(
                "AI pack install finished but verification failed ("
                + ("; ".join(problems) or "unknown reason")
                + ")."
            )
        return status
    finally:
        try:
            _INSTALL_LOCK.release()
        except RuntimeError:  # pragma: no cover - release mismatch cannot happen
            pass


def _rmtree(path: Path) -> None:
    def _on_error(func, target, exc_info):  # pragma: no cover - Windows read-only files
        try:
            os.chmod(target, stat.S_IWRITE)
            func(target)
        except OSError:
            pass

    if not path.exists():
        return
    shutil.rmtree(path, onerror=_on_error)


def uninstall_ai_pack(remove_voices: bool = False) -> None:
    """Remove the isolated AI runtime. Voice assets survive unless ``remove_voices``."""
    targets = [
        paths.ai_venv_dir(),
        paths.ai_bin_dir(),
        paths.ai_runtime_dir(),
        paths.ai_models_dir(),
        paths.ai_ipc_dir(),
        paths.ai_dir() / "temp",
        paths.ai_dir() / "cache",
        paths.ai_dir() / "python",
    ]
    if remove_voices:
        targets.append(paths.ai_dir() / "voices")
    for target in targets:
        try:
            _rmtree(Path(target))
        except OSError as exc:
            logger.warning("Could not remove %s: %s", target, exc)
    try:
        manifest = manifest_path()
        if manifest.exists():
            manifest.unlink()
    except OSError as exc:
        logger.warning("Could not remove AI install manifest: %s", exc)
    logger.info("ClipMic AI pack removed (voices preserved=%s).", not remove_voices)


# --------------------------------------------------------------------------------------
# Voice library: ids, helpers
# --------------------------------------------------------------------------------------
def _sanitize_voice_id(name: str) -> str:
    """Turn an arbitrary display name into a safe, unique-ish folder id."""
    raw = str(name or "").strip()
    raw = re.sub(r"[\x00-\x1f\x7f<>:\"/\\|?*]+", "_", raw)
    raw = re.sub(r"[^A-Za-z0-9._-]+", "_", raw)
    raw = re.sub(r"[._]{2,}", "_", raw).strip("._- ")
    if not raw:
        raw = "voice"
    raw = raw[:64].strip("._- ") or "voice"
    raw = raw.lower()
    if raw in _WIN_RESERVED_NAMES:
        raw = f"{raw}_voice"
    return raw


def _clean_display_name(name: object, fallback: str) -> str:
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", str(name or "")).strip()
    text = re.sub(r"\s{2,}", " ", text)
    if not text:
        text = fallback
    return text[:80].strip() or fallback


def _safe_child(parent: Path, name: str) -> Optional[Path]:
    """Resolve ``parent/name`` refusing traversal, separators, and escapes."""
    if not isinstance(name, str) or not name or name in (".", ".."):
        return None
    if any(ch in name for ch in ("/", "\\", ":", "\x00")):
        return None
    if any(ord(ch) < 32 for ch in name):
        return None
    try:
        root = parent.resolve()
    except OSError:
        return None
    child = root / name
    try:
        resolved = child.resolve()
    except OSError:
        return None
    if resolved.parent != root:
        return None
    return resolved


def _contained_path(raw: object, root: Path) -> Optional[Path]:
    """Resolve ``raw`` and return it only when it lives inside ``root`` (symlink-safe)."""
    if not raw or not isinstance(raw, (str, os.PathLike)):
        return None
    try:
        path = Path(raw).resolve()
        path.relative_to(root.resolve())
    except (OSError, ValueError):
        return None
    return path


def _unique_child_dir(parent: Path, base_id: str) -> Path:
    candidate = _safe_child(parent, base_id)
    if candidate is None:
        candidate = parent / f"voice_{uuid.uuid4().hex[:8]}"
    if not candidate.exists():
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate
    for index in range(2, 100):
        alt = _safe_child(parent, f"{base_id}_{index}")
        if alt is not None and not alt.exists():
            alt.mkdir(parents=True, exist_ok=True)
            return alt
    alt = parent / f"{base_id}_{uuid.uuid4().hex[:6]}"
    alt.mkdir(parents=True, exist_ok=True)
    return alt


def _size_mb(path: Optional[Path]) -> float:
    if path is None:
        return 0.0
    try:
        if path.is_file():
            return round(path.stat().st_size / (1024 * 1024), 3)
    except OSError:
        return 0.0
    return 0.0


def _read_json_dict(path: Path) -> dict:
    try:
        if not path.is_file():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _first_file(directory: Path, pattern: str) -> Optional[Path]:
    try:
        for item in sorted(directory.glob(pattern)):
            if item.is_file():
                return item
    except OSError:
        return None
    return None


# --------------------------------------------------------------------------------------
# Voice library: RVC models (.pth/.zip)
# --------------------------------------------------------------------------------------
_CATALOG_SUGGESTED_PITCH: dict[str, int] = {
    "fairuz": 8,
    "nancy_ajram": 8,
    "sherine": 8,
    "elissa": 7,
    "angham": 8,
    "balqees": 8,
    "spongebob": 6,
    "patrick_star": -2,
    "darth_vader": -4,
    "morgan_freeman": -3,
}


def _rvc_entry(
    voice_id: str,
    name: str,
    pth: Optional[Path],
    index: Optional[Path],
    catalog_id: str = "",
) -> dict:
    cid = str(catalog_id or "")
    return {
        "id": voice_id,
        "name": name,
        "pth_path": str(pth) if pth is not None else "",
        "index_path": str(index) if index is not None else "",
        "size_mb": round(_size_mb(pth) + _size_mb(index), 3),
        "catalog_id": cid,
        "suggested_pitch": int(_CATALOG_SUGGESTED_PITCH.get(cid, 0)),
    }


# Verified public Hugging Face RVC v2 voice packs (all URLs strictly allowlisted HTTPS).
COMMUNITY_RVC_VOICES: tuple[dict, ...] = (
    # ---- Arab Singers & Legends ----
    {
        "id": "amr_diab",
        "name_en": "Amr Diab",
        "name_ar": "عمرو دياب",
        "category": "arab_stars",
        "url": "https://huggingface.co/MegaChud/Diab350/resolve/main/diab.zip",
        "index_url": "",
        "filename": "amr_diab.zip",
        "approx_mb": 77,
    },
    {
        "id": "fairuz",
        "name_en": "Fairuz",
        "name_ar": "فيروز",
        "category": "arab_stars",
        "url": "https://huggingface.co/MegaChud/Fairuz-200-RVC/resolve/main/fairuz.zip",
        "index_url": "",
        "filename": "fairuz.zip",
        "approx_mb": 222,
    },
    {
        "id": "nancy_ajram",
        "name_en": "Nancy Ajram",
        "name_ar": "نانسي عجرم",
        "category": "arab_stars",
        "url": "https://huggingface.co/emer4ldz/nancyajram/resolve/main/Nancy%20Ajram%20%28RVC%20v2%29%20400%20Epochs.zip",
        "index_url": "",
        "filename": "nancy_ajram.zip",
        "approx_mb": 74,
    },
    {
        "id": "sherine",
        "name_en": "Sherine Abdel Wahab",
        "name_ar": "شيرين عبد الوهاب",
        "category": "arab_stars",
        "url": "https://huggingface.co/MegaChud/SherineAbdelwahab-500/resolve/main/sherine.zip",
        "index_url": "",
        "filename": "sherine.zip",
        "approx_mb": 186,
    },
    {
        "id": "elissa",
        "name_en": "Elissa",
        "name_ar": "إليسا",
        "category": "arab_stars",
        "url": "https://huggingface.co/MegaChud/Elissa-150/resolve/main/Elissa150.zip",
        "index_url": "",
        "filename": "elissa.zip",
        "approx_mb": 193,
    },
    {
        "id": "tamer_hosny",
        "name_en": "Tamer Hosny",
        "name_ar": "تامر حسني",
        "category": "arab_stars",
        "url": "https://huggingface.co/emer4ldz/tamer/resolve/main/tamer%20v2%20325%20epoch.zip",
        "index_url": "",
        "filename": "tamer_hosny.zip",
        "approx_mb": 62,
    },
    {
        "id": "abdel_halim",
        "name_en": "Abdel Halim Hafez",
        "name_ar": "عبد الحليم حافظ",
        "category": "arab_stars",
        "url": "https://huggingface.co/BishoyMilad/Abd-el-Halim-voice/resolve/main/Abd-El-Halimv1.2.zip",
        "index_url": "",
        "filename": "abdel_halim.zip",
        "approx_mb": 88,
    },
    {
        "id": "ahmed_saad",
        "name_en": "Ahmed Saad",
        "name_ar": "أحمد سعد",
        "category": "arab_stars",
        "url": "https://huggingface.co/MegaChud/ahmedsa3d-500/resolve/main/ahmedsa3d.zip",
        "index_url": "",
        "filename": "ahmed_saad.zip",
        "approx_mb": 284,
    },
    {
        "id": "angham",
        "name_en": "Angham",
        "name_ar": "أنغام",
        "category": "arab_stars",
        "url": "https://huggingface.co/MegaChud/Angham-350/resolve/main/angham350.zip",
        "index_url": "",
        "filename": "angham.zip",
        "approx_mb": 219,
    },
    {
        "id": "hakim",
        "name_en": "Hakim",
        "name_ar": "حكيم",
        "category": "arab_stars",
        "url": "https://huggingface.co/MegaChud/hakim500/resolve/main/hakim500.zip",
        "index_url": "",
        "filename": "hakim.zip",
        "approx_mb": 207,
    },
    {
        "id": "omar_souleyman",
        "name_en": "Omar Souleyman",
        "name_ar": "عمر سليمان",
        "category": "arab_stars",
        "url": "https://huggingface.co/MegaChud/Omar-Souleyman500/resolve/main/omar-souleyman.zip",
        "index_url": "",
        "filename": "omar_souleyman.zip",
        "approx_mb": 259,
    },
    {
        "id": "balqees",
        "name_en": "Balqees",
        "name_ar": "بلقيس",
        "category": "arab_stars",
        "url": "https://huggingface.co/MAKHLWF/balqis/resolve/main/balqis.zip",
        "index_url": "",
        "filename": "balqees.zip",
        "approx_mb": 104,
    },
    # ---- Arab Creators & Spacetoon ----
    {
        "id": "banderitax",
        "name_en": "BanderitaX",
        "name_ar": "بندريتا",
        "category": "arab_creators",
        "url": "https://huggingface.co/Shu-Kun/banderitax/resolve/main/banderitax.zip",
        "index_url": "",
        "filename": "banderitax.zip",
        "approx_mb": 81,
    },
    {
        "id": "barrytube",
        "name_en": "BarryTube",
        "name_ar": "باري تيوب",
        "category": "arab_creators",
        "url": "https://huggingface.co/niobures/RVC-Models/resolve/main/Arabs/%D0%90%D1%80%D0%B0%D0%B1%D1%81%D0%BA%D0%B8%D0%B5%20%D1%8E%D1%82%D1%83%D0%B1%D0%B5%D1%80%D1%8B/BarryTube.zip",
        "index_url": "",
        "filename": "barrytube.zip",
        "approx_mb": 100,
    },
    {
        "id": "hussain_abdullah",
        "name_en": "Hussain Abdullah",
        "name_ar": "حسين عبدالله",
        "category": "arab_creators",
        "url": "https://huggingface.co/niobures/RVC-Models/resolve/main/Arabs/%D0%91%D0%BB%D0%BE%D0%B3%D0%B5%D1%80%D1%8B%20%D0%B8%20%D0%B2%D0%B5%D0%B4%D1%83%D1%89%D0%B8%D0%B5/Hussain%20Abdullah/Hussain%20Abdullah_e300_s7800.pth",
        "index_url": "https://huggingface.co/niobures/RVC-Models/resolve/main/Arabs/%D0%91%D0%BB%D0%BE%D0%B3%D0%B5%D1%80%D1%8B%20%D0%B8%20%D0%B2%D0%B5%D0%B4%D1%83%D1%89%D0%B8%D0%B5/Hussain%20Abdullah/added_IVF1074_Flat_nprobe_1_Hussain%20Abdullah_v2.index",
        "filename": "hussain_abdullah.pth",
        "approx_mb": 56,
    },
    {
        "id": "spacetoon_rotk",
        "name_en": "Spacetoon Classic (ROTK)",
        "name_ar": "سبيستون (صقور الأرض)",
        "category": "arab_creators",
        "url": "https://huggingface.co/nnumber5/SpaceToon_ROTK/resolve/main/SpaceToon_ROTK.zip",
        "index_url": "",
        "filename": "spacetoon_rotk.zip",
        "approx_mb": 152,
    },
    # ---- Iconic Cartoons, Movies & Gaming ----
    {
        "id": "spongebob",
        "name_en": "SpongeBob",
        "name_ar": "سبونج بوب",
        "category": "characters",
        "url": "https://huggingface.co/binant/SpongeBob_SquarePants__RVC_v2_/resolve/main/model.pth",
        "index_url": "",
        "filename": "spongebob.pth",
        "approx_mb": 54,
    },
    {
        "id": "patrick_star",
        "name_en": "Patrick Star",
        "name_ar": "بسيط نجم",
        "category": "characters",
        "url": "https://huggingface.co/binant/Patrick_Star__RVC_v2_/resolve/main/model.pth",
        "index_url": "",
        "filename": "patrick_star.pth",
        "approx_mb": 54,
    },
    {
        "id": "plankton",
        "name_en": "Plankton",
        "name_ar": "شمشون",
        "category": "characters",
        "url": "https://huggingface.co/binant/plankton_spongebob/resolve/main/model.pth",
        "index_url": "https://huggingface.co/binant/plankton_spongebob/resolve/main/model.index",
        "filename": "plankton.pth",
        "approx_mb": 58,
    },
    {
        "id": "peter_griffin",
        "name_en": "Peter Griffin",
        "name_ar": "بيتر غريفين",
        "category": "characters",
        "url": "https://huggingface.co/binant/Peter_Griffin__Family_Guy___RVC_V2__300_Epoch/resolve/main/model.pth",
        "index_url": "",
        "filename": "peter_griffin.pth",
        "approx_mb": 54,
    },
    {
        "id": "darth_vader",
        "name_en": "Darth Vader",
        "name_ar": "دارث فيدر",
        "category": "characters",
        "url": "https://huggingface.co/binant/darth_vader-male/resolve/main/model.pth",
        "index_url": "https://huggingface.co/binant/darth_vader-male/resolve/main/model.index",
        "filename": "darth_vader.pth",
        "approx_mb": 58,
    },
    {
        "id": "morgan_freeman",
        "name_en": "Morgan Freeman",
        "name_ar": "مورغان فريمان",
        "category": "characters",
        "url": "https://huggingface.co/binant/morgan_freeman-male/resolve/main/model.pth",
        "index_url": "https://huggingface.co/binant/morgan_freeman-male/resolve/main/model.index",
        "filename": "morgan_freeman.pth",
        "approx_mb": 60,
    },
    {
        "id": "joker_arkham",
        "name_en": "Joker (Arkham)",
        "name_ar": "الجوكر",
        "category": "characters",
        "url": "https://huggingface.co/binant/joker_arkham/resolve/main/model.pth",
        "index_url": "https://huggingface.co/binant/joker_arkham/resolve/main/model.index",
        "filename": "joker_arkham.pth",
        "approx_mb": 58,
    },
    {
        "id": "minecraft_villager",
        "name_en": "Minecraft Villager",
        "name_ar": "قروي ماينكرافت",
        "category": "characters",
        "url": "https://huggingface.co/binant/villager_nitwit_it/resolve/main/model.pth",
        "index_url": "https://huggingface.co/binant/villager_nitwit_it/resolve/main/model.index",
        "filename": "minecraft_villager.pth",
        "approx_mb": 58,
    },
)


def list_rvc_voices() -> list[dict]:
    """Scan the RVC voice library for subfolder voices and loose .pth files."""
    root = paths.ai_rvc_voices_dir()
    entries: list[dict] = []
    try:
        children = sorted(root.iterdir(), key=lambda p: p.name.casefold())
    except OSError:
        return []

    for child in children:
        try:
            if child.is_dir():
                meta = _read_json_dict(child / "meta.json")
                pth = child / str(meta.get("pth") or "model.pth")
                if not pth.is_file():
                    pth = _first_file(child, "*.pth")
                if pth is None:
                    continue
                index = child / str(meta.get("index") or "model.index")
                if not index.is_file():
                    index = _first_file(child, "*.index")
                name = _clean_display_name(meta.get("name"), child.name)
                catalog_id = str(meta.get("catalog_id") or "")
                entries.append(_rvc_entry(child.name, name, pth, index, catalog_id=catalog_id))
            elif child.is_file() and child.suffix.lower() == ".pth":
                stem = child.stem
                meta = _read_json_dict(child.with_suffix(".json"))
                name = _clean_display_name(meta.get("name"), stem)
                index = _first_file(root, f"{stem}.index") or _first_file(root, f"{stem}.INDEX")
                catalog_id = str(meta.get("catalog_id") or "")
                entries.append(_rvc_entry(_sanitize_voice_id(stem), name, child, index, catalog_id=catalog_id))
        except OSError as exc:
            logger.debug("Skipping unreadable RVC voice %s: %s", child, exc)
            continue

    entries.sort(key=lambda item: (str(item.get("name") or "").casefold(), str(item.get("id") or "")))
    return entries


def list_community_rvc_voices() -> list[dict]:
    """Return curated Hugging Face RVC v2 voices annotated with local install status."""
    installed_by_cat: dict[str, dict] = {}
    for entry in list_rvc_voices():
        cid = str(entry.get("catalog_id") or "")
        if cid:
            installed_by_cat[cid] = entry
    out: list[dict] = []
    for item in COMMUNITY_RVC_VOICES:
        cid = str(item["id"])
        existing = installed_by_cat.get(cid)
        row = dict(item)
        row["installed"] = existing is not None
        row["installed_id"] = str(existing["id"]) if existing is not None else ""
        out.append(row)
    return out


def download_community_rvc_voice(
    catalog_id: str,
    display_name: Optional[str] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict:
    """Download and import a verified community RVC v2 voice in one step.

    Reuses an already-imported copy when present, downloads strictly via the
    HTTPS host allowlist into a temporary file, extracts safely, and stamps
    ``catalog_id`` into ``meta.json``.
    """
    cid = str(catalog_id or "").strip()
    spec = next((item for item in COMMUNITY_RVC_VOICES if item["id"] == cid), None)
    if spec is None:
        raise ValueError(f"Unknown community RVC voice: {cid!r}")

    for existing in list_rvc_voices():
        if existing.get("catalog_id") == cid:
            if progress_cb is not None:
                try:
                    progress_cb(100.0, existing["name"])
                except Exception:
                    pass
            return existing

    url = str(spec["url"])
    index_url = str(spec.get("index_url") or "")
    _validate_download_url(url)
    if index_url:
        _validate_download_url(index_url)

    label = _clean_display_name(display_name or spec["name_en"], spec["name_en"])
    stage_dir = _ai_temp_dir() / f"rvc_dl_{cid}_{uuid.uuid4().hex[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    main_file = stage_dir / str(spec["filename"])
    idx_file = main_file.with_suffix(".index") if index_url else None

    try:
        main_share = 86.0 if index_url else 94.0

        def _on_main(done: int, total: int) -> None:
            if progress_cb is None:
                return
            pct = (main_share * done / total) if total > 0 else 10.0
            try:
                progress_cb(min(main_share, pct), label)
            except Exception:
                pass

        _download_file(
            url,
            main_file,
            progress_cb=_on_main,
            cancel_event=cancel_event,
            timeout_s=300,
        )

        if index_url and idx_file is not None:
            if _is_cancelled(cancel_event):
                raise AiPackCancelled("Download cancelled.")
            try:
                _download_file(
                    index_url,
                    idx_file,
                    progress_cb=lambda done, total: (
                        progress_cb(
                            main_share + (8.0 * done / total if total > 0 else 4.0),
                            label,
                        )
                        if progress_cb is not None
                        else None
                    ),
                    cancel_event=cancel_event,
                    timeout_s=120,
                )
            except AiPackCancelled:
                raise
            except Exception as exc:
                # Index files improve timbre subtly; never fail a voice if only the optional index hiccups.
                logger.warning("Optional RVC index download skipped for %s: %s", cid, exc)
                try:
                    if idx_file.exists():
                        idx_file.unlink()
                except OSError:
                    pass

        if _is_cancelled(cancel_event):
            raise AiPackCancelled("Download cancelled.")
        if progress_cb is not None:
            try:
                progress_cb(96.0, label)
            except Exception:
                pass

        entry = import_rvc_voice(main_file, display_name=label, id_hint=cid)
        voice_dir = paths.ai_rvc_voices_dir() / entry["id"]
        meta_file = voice_dir / "meta.json"
        if meta_file.is_file():
            meta = _read_json_dict(meta_file)
            meta["catalog_id"] = cid
            meta["source"] = url
            _atomic_write_json(meta_file, meta)
        entry["catalog_id"] = cid
        if progress_cb is not None:
            try:
                progress_cb(100.0, label)
            except Exception:
                pass
        return entry
    finally:
        try:
            _rmtree(stage_dir)
        except OSError:
            pass


def _find_rvc_entry(voice_id: str) -> Optional[dict]:
    target = _sanitize_voice_id(voice_id)
    for entry in list_rvc_voices():
        if entry["id"] == target:
            return entry
    return None


def _zip_pick_members(zf: zipfile.ZipFile) -> tuple[zipfile.ZipInfo, Optional[zipfile.ZipInfo]]:
    files = [info for info in zf.infolist() if not info.is_dir()]
    usable = [
        info
        for info in files
        if not info.filename.replace("\\", "/").startswith("__MACOSX/")
        and Path(info.filename.replace("\\", "/")).name.lower() != ".ds_store"
    ]
    pth_members = sorted(
        (info for info in usable if info.filename.lower().endswith(".pth")),
        key=lambda info: (info.filename.count("/"), len(info.filename)),
    )
    if not pth_members:
        raise ValueError("No .pth voice model was found inside the archive.")
    index_members = sorted(
        (info for info in usable if info.filename.lower().endswith(".index")),
        key=lambda info: (info.filename.count("/"), len(info.filename)),
    )
    return pth_members[0], (index_members[0] if index_members else None)


def import_rvc_voice(
    src_path: str | Path,
    display_name: Optional[str] = None,
    id_hint: Optional[str] = None,
) -> dict:
    """Import an RVC ``.pth`` model (plus sibling ``.index``) or an RVC ``.zip`` pack."""
    src = Path(src_path)
    if not src.is_file():
        raise ValueError(f"Voice model not found: {src}")
    suffix = src.suffix.lower()
    if suffix not in (".pth", ".zip"):
        raise ValueError("Unsupported RVC voice file. Choose a .pth model or a .zip pack.")
    name = _clean_display_name(display_name or src.stem, src.stem or "voice")
    voice_dir = _unique_child_dir(paths.ai_rvc_voices_dir(), _sanitize_voice_id(id_hint or name))
    dest_pth = voice_dir / "model.pth"
    dest_index: Optional[Path] = None
    source_note = str(src)

    try:
        if suffix == ".pth":
            shutil.copy2(src, dest_pth)
            candidates = []
            for sibling_suffix in (".index", ".INDEX"):
                candidates.append(src.with_suffix(sibling_suffix))
            sibling = next((c for c in candidates if c.is_file()), None)
            if sibling is None:
                sibling = _first_file(src.parent, f"{src.stem}*.index")
            if sibling is not None and sibling.is_file():
                dest_index = voice_dir / "model.index"
                shutil.copy2(sibling, dest_index)
        else:
            try:
                file_size = src.stat().st_size
            except OSError as exc:
                raise ValueError(f"Could not read archive: {exc}") from exc
            if file_size > _MAX_VOICE_ARCHIVE_BYTES:
                raise ValueError("Archive is too large (max 1 GB).")
            try:
                with zipfile.ZipFile(src) as zf:
                    _safe_zip_members(zf)
                    pth_member, index_member = _zip_pick_members(zf)
                    with zf.open(pth_member) as src_fh, dest_pth.open("wb") as out_fh:
                        shutil.copyfileobj(src_fh, out_fh, _DOWNLOAD_CHUNK)
                    if index_member is not None:
                        dest_index = voice_dir / "model.index"
                        with zf.open(index_member) as src_fh, dest_index.open("wb") as out_fh:
                            shutil.copyfileobj(src_fh, out_fh, _DOWNLOAD_CHUNK)
            except zipfile.BadZipFile as exc:
                raise ValueError("The selected file is not a valid .zip archive.") from exc
            except ValueError:
                raise
            except OSError as exc:
                raise ValueError(f"Could not extract the archive: {exc}") from exc

        if not dest_pth.is_file() or dest_pth.stat().st_size <= 0:
            raise ValueError("The imported voice model is empty or could not be copied.")

        meta = {
            "id": voice_dir.name,
            "name": name,
            "pth": dest_pth.name,
            "index": dest_index.name if dest_index is not None else "",
            "source": source_note,
            "created_at": _utc_now_iso(),
        }
        _atomic_write_json(voice_dir / "meta.json", meta)
        return _rvc_entry(voice_dir.name, name, dest_pth, dest_index)
    except BaseException:
        try:
            _rmtree(voice_dir)
        except OSError:
            pass
        raise


def rename_rvc_voice(voice_id: str, new_name: str) -> bool:
    """Rename the display name of an imported RVC voice (folder ids stay stable)."""
    entry = _find_rvc_entry(voice_id)
    if entry is None:
        return False
    name = _clean_display_name(new_name, entry["name"])
    root = paths.ai_rvc_voices_dir()
    pth = _contained_path(entry["pth_path"], root)
    if pth is None or not pth.is_file():
        return False
    index = _contained_path(entry["index_path"], root) if entry["index_path"] else None

    if pth.parent != root.resolve():
        # Subfolder voice: only the human-readable name changes.
        meta_file = pth.parent / "meta.json"
        meta = _read_json_dict(meta_file)
        meta.update(
            {
                "id": pth.parent.name,
                "name": name,
                "pth": pth.name,
                "index": index.name if index is not None else "",
            }
        )
        try:
            _atomic_write_json(meta_file, meta)
        except OSError as exc:
            logger.warning("Could not rename RVC voice %s: %s", pth.parent, exc)
            return False
        return True

    # Loose .pth voice: rename the model file (and its sidecar index) in place.
    new_pth = root / f"{_sanitize_voice_id(name)}.pth"
    if new_pth.exists():
        return False
    try:
        pth.rename(new_pth)
        if index is not None and index.is_file():
            index.rename(new_pth.with_suffix(".index"))
        sidecar = pth.with_suffix(".json")
        if sidecar.is_file():
            sidecar.rename(new_pth.with_suffix(".json"))
    except OSError as exc:
        logger.warning("Could not rename RVC voice %s: %s", pth, exc)
        return False
    return True


def delete_rvc_voice(voice_id: str) -> bool:
    """Delete an imported RVC voice (folder or loose .pth) from the AI data dir."""
    entry = _find_rvc_entry(voice_id)
    if entry is None:
        return False
    root = paths.ai_rvc_voices_dir().resolve()
    pth = _contained_path(entry["pth_path"], root)
    if pth is None or not pth.exists():
        return False
    index = _contained_path(entry["index_path"], root) if entry["index_path"] else None
    try:
        if pth.parent == root:
            pth.unlink()
            if index is not None and index.is_file():
                index.unlink()
            return True
        if pth.parent.parent == root:
            _rmtree(pth.parent)
            return not pth.parent.exists()
    except OSError as exc:
        logger.warning("Could not delete RVC voice %s: %s", pth, exc)
    return False


# --------------------------------------------------------------------------------------
# Voice library: clone reference clips (5-25 s, 22.05 kHz mono WAV)
# --------------------------------------------------------------------------------------
def _ffmpeg_exe() -> str:
    """Resolve ClipMic's bundled ffmpeg (effects.find_ffmpeg) or a PATH install."""
    try:
        from effects import find_ffmpeg  # local import keeps module import light

        return find_ffmpeg()
    except Exception:
        pass
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise AiPackError(
        "FFmpeg (ffmpeg.exe) was not found. ClipMic needs FFmpeg to prepare clone "
        "reference clips. Install it with 'winget install Gyan.FFmpeg' and try again."
    )


def _wav_info(path: Path) -> tuple[float, int]:
    """Return (duration_seconds, peak_int16) for a 16-bit PCM WAV; (0, 0) if unreadable."""
    try:
        with wave.open(str(path), "rb") as wf:
            channels = max(1, int(wf.getnchannels()))
            sample_rate = int(wf.getframerate())
            frames = int(wf.getnframes())
            if sample_rate <= 0 or frames <= 0:
                return 0.0, 0
            duration = frames / float(sample_rate)
            raw = wf.readframes(min(frames, sample_rate * 30))
    except (OSError, EOFError, wave.Error) as exc:
        logger.debug("Could not inspect WAV %s: %s", path, exc)
        return 0.0, 0

    usable = len(raw) - (len(raw) % 2)
    if usable <= 0:
        return duration, 0
    samples = array.array("h")
    samples.frombytes(raw[:usable])
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return duration, 0
    peak = max(max(samples), -min(samples))
    return duration, int(peak)


def _clone_entry(ref_id: str, name: str, wav: Path) -> dict:
    duration, _peak = _wav_info(wav)
    return {
        "id": ref_id,
        "name": name,
        "wav_path": str(wav),
        "duration_s": round(float(duration), 2),
    }


def list_clone_refs() -> list[dict]:
    """Scan the clone reference library for prepared 22.05 kHz mono WAV clips."""
    root = paths.ai_clone_refs_dir()
    entries: list[dict] = []
    try:
        children = sorted(root.iterdir(), key=lambda p: p.name.casefold())
    except OSError:
        return []
    for child in children:
        try:
            if not child.is_dir():
                continue
            wav = child / "ref.wav"
            if not wav.is_file():
                wav = _first_file(child, "*.wav")
            if wav is None:
                continue
            meta = _read_json_dict(child / "meta.json")
            name = _clean_display_name(meta.get("name"), child.name)
            entries.append(_clone_entry(child.name, name, wav))
        except OSError as exc:
            logger.debug("Skipping unreadable clone reference %s: %s", child, exc)
            continue
    entries.sort(key=lambda item: (str(item.get("name") or "").casefold(), str(item.get("id") or "")))
    return entries


def _find_clone_entry(ref_id: str) -> Optional[dict]:
    target = _sanitize_voice_id(ref_id)
    for entry in list_clone_refs():
        if entry["id"] == target:
            return entry
    return None


def import_clone_reference(
    src_path: str | Path,
    display_name: Optional[str] = None,
    max_seconds: float = 25.0,
) -> dict:
    """Decode a 5-25 s voice sample into a normalized 22.05 kHz mono clone reference."""
    src = Path(src_path)
    if not src.is_file():
        raise ValueError(f"Reference clip not found: {src}")

    try:
        limit = float(max_seconds)
    except (TypeError, ValueError):
        limit = 25.0
    limit = max(_MIN_CLONE_SECONDS, min(60.0, limit))

    ffmpeg = _ffmpeg_exe()
    name = _clean_display_name(display_name or src.stem, src.stem or "clone")
    ref_dir = _unique_child_dir(paths.ai_clone_refs_dir(), _sanitize_voice_id(name))
    out_wav = ref_dir / "ref.wav"
    temp_wav = _ai_temp_dir() / f"clone_{uuid.uuid4().hex[:8]}.wav"

    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-vn",
        "-sn",
        "-dn",
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        str(_CLONE_SAMPLE_RATE),
        "-acodec",
        "pcm_s16le",
        "-t",
        f"{limit:.3f}",
        str(temp_wav),
    ]
    try:
        try:
            res = _run_quiet(cmd, timeout_s=120)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("Timed out decoding the reference clip.") from exc
        except OSError as exc:
            raise AiPackError(f"Could not launch FFmpeg: {exc}") from exc

        if res.returncode != 0 or not temp_wav.is_file():
            detail = (res.stderr or "").strip().splitlines()
            reason = detail[-1] if detail else f"exit code {res.returncode}"
            raise ValueError(f"Could not decode the reference clip: {reason}")

        duration, peak = _wav_info(temp_wav)
        if duration <= 0.0:
            raise ValueError("The reference clip contains no audio.")
        if duration < _MIN_CLONE_SECONDS:
            raise ValueError(
                f"The reference clip is too short ({duration:.1f}s). Use at least "
                f"{_MIN_CLONE_SECONDS:.1f}s of clear speech."
            )
        if peak < _SILENCE_PEAK:
            raise ValueError("The reference clip is silent or too quiet. Record the voice again.")

        shutil.move(str(temp_wav), str(out_wav))
    except BaseException:
        try:
            _rmtree(ref_dir)
        except OSError:
            pass
        raise
    finally:
        try:
            if temp_wav.exists():
                temp_wav.unlink()
        except OSError:
            pass

    try:
        meta = {
            "id": ref_dir.name,
            "name": name,
            "source": str(src),
            "created_at": _utc_now_iso(),
            "duration_s": round(float(duration), 2),
            "sample_rate": _CLONE_SAMPLE_RATE,
            "channels": 1,
        }
        _atomic_write_json(ref_dir / "meta.json", meta)
        entry = _clone_entry(ref_dir.name, name, out_wav)
        if entry["duration_s"] <= 0.0:
            raise ValueError("The prepared reference clip could not be read back.")
        return entry
    except BaseException:
        try:
            _rmtree(ref_dir)
        except OSError:
            pass
        raise


def rename_clone_reference(ref_id: str, new_name: str) -> bool:
    """Rename a clone reference display name without touching the prepared WAV."""
    entry = _find_clone_entry(ref_id)
    if entry is None:
        return False
    ref_dir = _safe_child(paths.ai_clone_refs_dir(), entry["id"])
    if ref_dir is None or not ref_dir.is_dir():
        return False
    name = _clean_display_name(new_name, entry["name"])
    meta = _read_json_dict(ref_dir / "meta.json")
    meta.update({"id": entry["id"], "name": name})
    try:
        _atomic_write_json(ref_dir / "meta.json", meta)
    except OSError as exc:
        logger.warning("Could not rename clone reference %s: %s", ref_dir, exc)
        return False
    return True


def delete_clone_reference(ref_id: str) -> bool:
    """Delete a clone reference folder (WAV + metadata)."""
    entry = _find_clone_entry(ref_id)
    if entry is None:
        return False
    ref_dir = _safe_child(paths.ai_clone_refs_dir(), entry["id"])
    if ref_dir is None:
        return False
    try:
        if ref_dir.is_dir():
            _rmtree(ref_dir)
            return not ref_dir.exists()
    except OSError as exc:
        logger.warning("Could not delete clone reference %s: %s", ref_dir, exc)
    return False
