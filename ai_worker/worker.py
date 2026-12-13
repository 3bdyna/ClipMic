#!/usr/bin/env python3
"""ClipMic Live AI Voice - isolated, headless worker subprocess.

This module owns *all* GPU / ML work for the Live AI Voice Changer.  It runs
inside the dedicated AI virtual environment (``%LOCALAPPDATA%\\ClipMic\\ai\\venv``)
so a CUDA crash, an OOM, or a broken model file can never take the ClipMic GUI
down with it.

Protocol
--------
The GUI writes one JSON object per line to our ``stdin`` and reads one JSON
object per line from our ``stdout``.  Third-party ML libraries (torch, onnxruntime,
huggingface, ...) love to ``print()`` banners and warnings, so the *real*
protocol stream is captured at import time and ``sys.stdout`` is permanently
rewired to ``stderr``.  Nothing can corrupt the JSON stream after that.

Audio
-----
Live microphone audio never touches the pipe: it travels through the shared
memory rings from :mod:`ai_worker.ipc`, both created by the GUI process::

    ipc_in.bin    dry 48 kHz mono float32 mic audio   (GUI   -> worker)
    ipc_out.bin   AI  48 kHz mono float32 voice audio (worker -> GUI)

Commands (see :meth:`AiWorker._dispatch`): ``init``, ``load_engine``,
``set_params``, ``set_active``, ``convert_clip``, ``unload``, ``ping``,
``simulate_oom`` (``--mock`` only) and ``shutdown``.

Run standalone with ``python ai_worker/worker.py [--mock]``.  ``--mock`` swaps
the CUDA engines for a tiny numpy pitch/gain transform so the whole IPC path,
including offline clip conversion, can be tested on machines without any AI
runtime installed.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import threading
import time
import traceback
import wave
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Protocol stream isolation.  This MUST happen before torch/onnxruntime are
# imported: they print to stdout during import, which would corrupt the JSON
# line protocol the GUI parses.
# ---------------------------------------------------------------------------
_PROTO_STREAM = sys.stdout


def _isolate_protocol_stream() -> None:
    """Capture original stdout for JSON protocol and route library prints to stderr."""
    global _PROTO_STREAM
    _PROTO_STREAM = sys.stdout
    if sys.stderr is None:  # windowed builds can have no stderr at all
        try:
            sys.stderr = open(os.devnull, "w", encoding="utf-8", buffering=1)
        except OSError:
            sys.stderr = None
    sys.stdout = sys.stderr if sys.stderr is not None else _PROTO_STREAM

_SCRIPT_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _SCRIPT_DIR.parent
if str(_ROOT_DIR) not in sys.path:
    # Append (never insert at 0) so the isolated AI venv's site-packages always
    # win over ClipMic's frozen PyInstaller _internal directory.
    sys.path.append(str(_ROOT_DIR))

import numpy as np  # noqa: E402  (import order is intentional)

from ai_worker.dsp import SileroVadGate, SolaCrossfader, resample_audio, soft_limit  # noqa: E402
from ai_worker.ipc import SharedAudioRing  # noqa: E402

SAMPLE_RATE = 48000
VAD_RATE = 16000
POLL_INTERVAL_S = 0.005
TELEMETRY_INTERVAL_S = 0.5
DEFAULT_BLOCK_MS = 60.0
_MIN_BLOCK_MS = 10.0
_MAX_BLOCK_MS = 400.0
_BACKLOG_BLOCKS = 8  # never let the input backlog exceed ~8 processing blocks
_LIMITER_CEILING = 0.98

# Live parameters exposed by ``set_params`` (plus preset aliases, see _clean_params).
_PARAM_KEYS = (
    "pitch",
    "vad_threshold",
    "index_rate",
    "f0_method",
    "diffusion_steps",
    "block_ms",
    "extra_time_s",
    "fp16",
)


def _log(message: str) -> None:
    """Diagnostics go to stderr, which the GUI drains into the ClipMic log."""
    stream = sys.stderr
    if stream is None:
        return
    try:
        stream.write(str(message).rstrip("\n") + "\n")
        stream.flush()
    except (OSError, ValueError):
        pass


# ---------------------------------------------------------------------------
# JSON line protocol writer
# ---------------------------------------------------------------------------
_EMIT_LOCK = threading.Lock()


def _emit(obj: dict) -> None:
    """Thread-safe write of one JSON line to the real (saved) protocol stream."""
    stream = _PROTO_STREAM
    if stream is None:
        return
    try:
        # ensure_ascii keeps the wire format pure ASCII, so Windows console code
        # pages and non-ASCII voice paths can never raise UnicodeEncodeError.
        line = json.dumps(obj, ensure_ascii=True, default=str)
    except (TypeError, ValueError):
        return
    with _EMIT_LOCK:
        try:
            stream.write(line + "\n")
            stream.flush()
        except (OSError, ValueError):
            pass


# ---------------------------------------------------------------------------
# Parameter coercion
# ---------------------------------------------------------------------------
def _as_float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _as_int(value: Any) -> Optional[int]:
    out = _as_float(value)
    return None if out is None else int(round(out))


def _clean_params(raw: Any) -> dict:
    """Coerce a GUI params dict into the validated live-parameter subset."""
    out: dict[str, Any] = {}
    if not isinstance(raw, dict):
        return out

    if "pitch" in raw:
        value = _as_float(raw.get("pitch"))
        out["pitch"] = float(np.clip(value, -24.0, 24.0)) if value is not None else 0.0
    for key in ("vad_threshold", "index_rate"):
        if key in raw:
            value = _as_float(raw.get(key))
            if value is not None:
                out[key] = float(np.clip(value, 0.0, 1.0))
    if "f0_method" in raw:
        method = str(raw.get("f0_method") or "").strip().lower()
        if method:
            out["f0_method"] = method
    if "diffusion_steps" in raw:
        value = _as_int(raw.get("diffusion_steps"))
        if value is not None:
            out["diffusion_steps"] = int(np.clip(value, 1, 64))
    if "block_ms" in raw:
        value = _as_float(raw.get("block_ms"))
        if value is not None:
            out["block_ms"] = float(np.clip(value, _MIN_BLOCK_MS, _MAX_BLOCK_MS))
    if "extra_time_s" in raw:
        value = _as_float(raw.get("extra_time_s"))
        if value is not None:
            out["extra_time_s"] = float(np.clip(value, 0.0, 5.0))
    if "fp16" in raw:
        out["fp16"] = bool(raw.get("fp16"))

    # Accept ai_runtime.preset_params() output directly by mapping the per-engine
    # aliases onto the generic live knobs when the generic ones are absent.
    if "block_ms" not in out:
        for alias in ("rvc_block_ms", "seedvc_block_ms"):
            if alias in raw:
                value = _as_float(raw.get(alias))
                if value is not None:
                    out["block_ms"] = float(np.clip(value, _MIN_BLOCK_MS, _MAX_BLOCK_MS))
                    break
    if "extra_time_s" not in out:
        for alias in ("rvc_extra_time_s", "seedvc_extra_time_s"):
            if alias in raw:
                value = _as_float(raw.get(alias))
                if value is not None:
                    out["extra_time_s"] = float(np.clip(value, 0.0, 5.0))
                    break
    return out


def _is_oom(exc: BaseException) -> bool:
    """True for CUDA/host out-of-memory failures (also matches torch's class)."""
    if isinstance(exc, MemoryError):
        return True
    try:
        import torch  # type: ignore

        oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        if isinstance(oom_cls, type) and isinstance(exc, oom_cls):
            return True
    except Exception:
        pass
    text = str(exc).lower()
    return "out of memory" in text or "cuda_error_out_of_memory" in text


# ---------------------------------------------------------------------------
# Minimal WAV I/O (stdlib only - used by the mock engine's convert_file)
# ---------------------------------------------------------------------------
def _read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        channels = max(1, int(handle.getnchannels()))
        width = int(handle.getsampwidth())
        rate = int(handle.getframerate()) or SAMPLE_RATE
        raw = handle.readframes(int(handle.getnframes()))
    if width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {width * 8} bit")
    if channels > 1 and data.size >= channels:
        data = data[: data.size - (data.size % channels)].reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32), rate


def _write_wav_mono(path: Path, data: np.ndarray, rate: int) -> None:
    arr = np.asarray(data, dtype=np.float32).reshape(-1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    pcm = np.clip(arr, -1.0, 1.0) * 32767.0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(rate) or SAMPLE_RATE)
        handle.writeframes(pcm.astype("<i2").tobytes())


# ---------------------------------------------------------------------------
# Mock engine (--mock): zero torch dependency, same interface as the real ones
# ---------------------------------------------------------------------------
class _MockEngine:
    """Drop-in stand-in for RvcRealtimeEngine / SeedVcRealtimeEngine.

    Applies a gentle pitch shift plus a small gain so tests can verify that
    audio actually round-trips through the whole live IPC + offline conversion
    path without a GPU, torch, or any downloaded model.
    """

    MODE = "mock"
    GAIN = 0.9
    MOCK_VRAM_MB = 512

    def __init__(self, models_dir: Any = None, device: str = "cpu", fp16: bool = False) -> None:
        self.models_dir = Path(models_dir) if models_dir else None
        self.device = str(device or "cpu")
        self.fp16 = bool(fp16)
        self.params: dict[str, Any] = {}
        self.voice = ""
        self.index = ""
        self.loaded = False
        self.vram_used_mb = self.MOCK_VRAM_MB

    # -- engine interface ------------------------------------------------
    def load_voice(
        self,
        voice_path: Path,
        index_path: Optional[Path] = None,
        f0_method: str = "fcpe",
    ) -> dict:
        if voice_path is None:
            raise ValueError("voice_path is required")
        self.voice = str(voice_path)
        self.index = str(index_path) if index_path else ""
        self.params.setdefault("f0_method", str(f0_method or "fcpe"))
        self.loaded = True
        return {"voice": self.voice, "index": self.index, "mock": True}

    def update_params(self, params: dict) -> None:
        if isinstance(params, dict):
            self.params.update(params)

    def process_chunk_48k(self, chunk_48k: np.ndarray) -> np.ndarray:
        arr = np.asarray(chunk_48k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return np.zeros(0, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        pitch = _as_float(self.params.get("pitch", 0.0)) or 0.0
        factor = float(2.0 ** (float(np.clip(pitch, -12.0, 12.0)) / 12.0))
        n = int(arr.size)
        out = arr
        if abs(factor - 1.0) > 1e-3:
            # Read the block at a shifted rate (pitch change), then restore its
            # exact length so the live stream can never drift.
            out_len = max(1, int(round(n / factor)))
            src = np.arange(n, dtype=np.float64)
            shifted = np.interp(
                np.linspace(0.0, max(0.0, n - 1.0), out_len, dtype=np.float64),
                src,
                arr.astype(np.float64),
            )
            out = np.interp(
                np.linspace(0.0, max(0.0, out_len - 1.0), n, dtype=np.float64),
                np.arange(out_len, dtype=np.float64),
                shifted,
            ).astype(np.float32)
        gain = _as_float(self.params.get("gain", self.GAIN))
        gain = self.GAIN if gain is None else float(np.clip(gain, 0.05, 1.5))
        return np.ascontiguousarray(out * gain, dtype=np.float32)

    def convert_file(self, src_wav: Path, dst_wav: Path) -> None:
        audio, rate = _read_wav_mono(Path(src_wav))
        block = max(1024, int(rate * 0.1))
        pieces = [
            self.process_chunk_48k(audio[start: start + block])
            for start in range(0, audio.size, block)
        ]
        converted = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
        _write_wav_mono(Path(dst_wav), converted, rate)

    def reset_state(self) -> None:
        return None

    def unload(self) -> None:
        self.params.clear()
        self.voice = ""
        self.index = ""
        self.loaded = False


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
class AiWorker:
    """Owns the shared rings, the VAD gate, the engine and the live audio thread."""

    def __init__(self, *, mock: bool = False) -> None:
        self.mock = bool(mock)

        self._models_dir: Optional[Path] = None
        self._ring_in: Optional[SharedAudioRing] = None
        self._ring_out: Optional[SharedAudioRing] = None
        self._vad: Optional[SileroVadGate] = None
        self._sola = SolaCrossfader(SAMPLE_RATE)

        self._engine: Any = None
        self._engine_mode = ""
        self._voice_key: tuple[str, str, str] = ()
        self._params: dict[str, Any] = {}

        self._device = "cpu"
        self._gpu_name = ""
        self._vram_total_mb = 0
        self._torch: Any = None

        self._lock = threading.RLock()
        self._active = False
        self._speaking = False
        self._was_speaking = False
        self._pre_roll = np.zeros(0, dtype=np.float32)
        self._audio_stop = threading.Event()
        self._audio_thread: Optional[threading.Thread] = None
        self._shutdown = False
        self._init_done = False

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @property
    def _block_ms(self) -> float:
        value = _as_float(self._params.get("block_ms", DEFAULT_BLOCK_MS))
        if value is None:
            value = DEFAULT_BLOCK_MS
        return float(np.clip(value, _MIN_BLOCK_MS, _MAX_BLOCK_MS))

    def _vad_threshold(self) -> float:
        value = _as_float(self._params.get("vad_threshold", 0.45))
        return 0.45 if value is None else float(np.clip(value, 0.0, 1.0))

    def _current_engine(self) -> Any:
        with self._lock:
            return self._engine

    def _detect_device(self) -> tuple[str, str, int]:
        if self.mock:
            return "mock", "Mock GPU (numpy only)", 8192
        try:
            import torch  # type: ignore
        except Exception as exc:
            _log(f"[worker] torch unavailable, running CPU-only: {exc}")
            return "cpu", "", 0
        self._torch = torch
        try:
            if not torch.cuda.is_available():
                return "cpu", "", 0
            name = ""
            total_mb = 0
            try:
                name = str(torch.cuda.get_device_name(0))
            except Exception:
                name = "NVIDIA GPU"
            try:
                props = torch.cuda.get_device_properties(0)
                total_mb = int(getattr(props, "total_memory", 0) // (1024 * 1024))
            except Exception:
                total_mb = 0
            return "cuda", name, max(0, total_mb)
        except Exception as exc:
            _log(f"[worker] CUDA probe failed: {exc}")
            return "cpu", "", 0

    def _empty_cuda_cache(self) -> None:
        torch = self._torch
        if torch is None:
            return
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _vram_used_mb(self) -> int:
        engine = self._current_engine()
        if engine is not None:
            reported = getattr(engine, "vram_used_mb", None)
            value = _as_float(reported)
            if value is not None and value > 0:
                return int(value)
        if self.mock:
            return _MockEngine.MOCK_VRAM_MB if engine is not None else 0
        torch = self._torch
        if torch is None:
            return 0
        try:
            if torch.cuda.is_available():
                return int(torch.cuda.memory_allocated() // (1024 * 1024))
        except Exception:
            pass
        return 0

    def _write_out(self, samples: np.ndarray) -> None:
        ring = self._ring_out
        if ring is None:
            return
        try:
            arr = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
            if arr.size:
                ring.write(arr)
        except Exception as exc:  # shared memory can vanish if the GUI vanished
            _log(f"[worker] ipc_out write failed: {exc}")

    def _drain_rings(self) -> None:
        """Discard stale audio and restart both rings at a clean position."""
        for ring in (self._ring_in, self._ring_out):
            if ring is None:
                continue
            try:
                for _ in range(8):
                    chunk, _rate = ring.read(65536)
                    if chunk.size == 0:
                        break
                ring.reset()
            except Exception:
                pass

    def _warm_up_dsp(self) -> None:
        """Pay every one-time import/allocation cost *before* live audio starts.

        ``resample_audio`` lazily imports SciPy, which can take seconds on a cold
        disk.  If that happened on the first live block the user would hear a
        multi-second dropout, so we prime it (and the VAD / crossfader / limiter)
        during ``init`` instead.
        """
        try:
            resample_audio(np.zeros(4800, dtype=np.float32), SAMPLE_RATE, VAD_RATE)
        except Exception as exc:
            _log(f"[worker] resampler warm-up skipped: {exc}")
        try:
            probe = np.zeros(int(SAMPLE_RATE * 0.06), dtype=np.float32)
            self._sola.reset()
            self._sola.process(probe)
            soft_limit(probe, _LIMITER_CEILING)
        except Exception as exc:
            _log(f"[worker] crossfader warm-up skipped: {exc}")
        vad = self._vad
        if vad is not None:
            try:
                vad.process_16k(np.zeros(1600, dtype=np.float32), threshold=0.5)
                vad.reset()
            except Exception as exc:
                _log(f"[worker] VAD warm-up skipped: {exc}")

    def _reset_stream_state(self) -> None:
        try:
            self._sola.reset()
        except Exception:
            pass
        vad = self._vad
        if vad is not None:
            try:
                vad.reset()
            except Exception:
                pass
        engine = self._current_engine()
        if engine is not None:
            try:
                engine.reset_state()
            except Exception:
                pass
        self._speaking = False
        self._was_speaking = False
        self._pre_roll = np.zeros(0, dtype=np.float32)

    # ------------------------------------------------------------------
    # engine lifecycle
    # ------------------------------------------------------------------
    def _create_engine(self, mode: str, params: dict) -> Any:
        if self.mock:
            return _MockEngine(
                self._models_dir,
                device="mock",
                fp16=bool(params.get("fp16", False)),
            )
        device = self._device if self._device == "cuda" else "cpu"
        fp16 = bool(params.get("fp16", True)) and device == "cuda"
        if mode == "rvc":
            try:
                from ai_worker.rvc_engine import RvcRealtimeEngine  # type: ignore
            except Exception as exc:
                raise RuntimeError(f"RVC engine unavailable: {exc}") from exc
            return RvcRealtimeEngine(self._models_dir, device=device, fp16=fp16)
        if mode == "clone":
            try:
                from ai_worker.seedvc_engine import SeedVcRealtimeEngine  # type: ignore
            except Exception as exc:
                raise RuntimeError(f"Seed-VC engine unavailable: {exc}") from exc
            return SeedVcRealtimeEngine(self._models_dir, device=device, fp16=fp16)
        raise ValueError(f"Unknown AI voice mode: {mode!r}")

    def _unload_engine(self) -> None:
        """Drop the active engine and return every byte of VRAM we can."""
        with self._lock:
            engine = self._engine
            self._engine = None
            self._engine_mode = ""
            self._voice_key = ()
        if engine is not None:
            try:
                engine.unload()
            except Exception as exc:
                _log(f"[worker] engine.unload() failed: {exc}")
        try:
            gc.collect()
        except Exception:
            pass
        self._empty_cuda_cache()

    def _reload_engine(
        self,
        mode: str,
        voice_path: str,
        index_path: str,
        params: dict,
    ) -> Any:
        """Strict mutual VRAM exclusion: the old engine is always gone first."""
        self._unload_engine()
        self._params.update(params)
        engine = self._create_engine(mode, self._params)
        if not voice_path:
            # Release the freshly created (but unused) engine before raising.
            try:
                engine.unload()
            except Exception:
                pass
            raise ValueError("voice_path is required")
        path = Path(voice_path)
        index = Path(index_path) if index_path else None
        # Apply active preset block_ms/extra_time_s BEFORE load_voice so the
        # CUDA warmup runs at the exact fixed streaming tensor shape.
        engine.update_params(dict(self._params))
        engine.load_voice(
            path,
            index,
            f0_method=str(self._params.get("f0_method", "fcpe") or "fcpe"),
        )
        engine.update_params(dict(self._params))
        with self._lock:
            self._engine = engine
            self._engine_mode = mode
            self._voice_key = (mode, str(path), str(index or ""))
        return engine

    def _apply_params(self, raw: Any) -> dict:
        cleaned = _clean_params(raw)
        if not cleaned:
            return {}
        self._params.update(cleaned)
        engine = self._current_engine()
        if engine is not None:
            try:
                engine.update_params(dict(cleaned))
            except Exception as exc:
                _log(f"[worker] engine.update_params failed: {exc}")
        return cleaned

    # ------------------------------------------------------------------
    # live streaming
    # ------------------------------------------------------------------
    def _set_active(self, active: bool) -> None:
        active = bool(active)
        if active:
            self._audio_stop.clear()
            self._reset_stream_state()
            self._drain_rings()
            self._active = True
            thread = self._audio_thread
            if thread is None or not thread.is_alive():
                self._audio_thread = threading.Thread(
                    target=self._audio_loop,
                    name="ClipMic-AI-Worker-Audio",
                    daemon=True,
                )
                self._audio_thread.start()
            return

        self._active = False
        self._audio_stop.set()
        thread = self._audio_thread
        self._audio_thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.5)
        self._reset_stream_state()

    def _process_block(self, block: np.ndarray) -> tuple[bool, float]:
        """Run VAD then (only when speaking) GPU inference for one audio block."""
        chunk_16k = resample_audio(block, SAMPLE_RATE, VAD_RATE)
        vad = self._vad
        speaking = True
        if vad is not None:
            speaking, _prob = vad.process_16k(chunk_16k, threshold=self._vad_threshold())
        was_speaking = self._was_speaking
        self._speaking = bool(speaking)
        self._was_speaking = bool(speaking)

        n = int(block.size)
        engine = self._current_engine()
        if not speaking or engine is None:
            # Keep a rolling 200 ms dry pre-roll so the first syllable of the next
            # sentence has full acoustic context with 0% GPU usage while silent.
            max_pre = int(SAMPLE_RATE * 0.20)
            self._pre_roll = (
                np.concatenate((self._pre_roll, block))[-max_pre:]
                if self._pre_roll.size
                else block[-max_pre:].copy()
            )
            if was_speaking:
                tail = self._sola.fade_out_tail(n)
                self._write_out(soft_limit(tail, _LIMITER_CEILING))
            else:
                self._write_out(np.zeros(n, dtype=np.float32))
            return bool(speaking), 0.0

        # Transitioning from silence -> speech: prime engine context with dry pre-roll.
        if not was_speaking and self._pre_roll.size > 0 and hasattr(engine, "prime_context_48k"):
            try:
                engine.prime_context_48k(self._pre_roll)
            except Exception:
                pass
            self._pre_roll = np.zeros(0, dtype=np.float32)

        started = time.perf_counter()
        if hasattr(engine, "process_chunk_48k_sola"):
            extra = self._sola.extra_samples
            ext = engine.process_chunk_48k_sola(block, extra_out_samples=extra)
            infer_ms = (time.perf_counter() - started) * 1000.0
            arr = self._sola.process_overlap(ext, n)
        else:
            converted = engine.process_chunk_48k(block)
            infer_ms = (time.perf_counter() - started) * 1000.0
            arr = np.asarray(converted, dtype=np.float32).reshape(-1)
            if arr.size < n:
                arr = np.pad(arr, (0, n - arr.size))
            elif arr.size > n:
                arr = arr[:n]
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            arr = self._sola.process(arr)

        arr = soft_limit(arr, _LIMITER_CEILING)
        self._write_out(arr)
        return True, infer_ms

    def _emit_telemetry(
        self, latency_ms: float, infer_ms: float, active: bool
    ) -> None:
        _emit(
            {
                "event": "telemetry",
                "latency_ms": round(float(latency_ms), 2),
                "infer_ms": round(float(infer_ms), 2),
                "vram_used_mb": self._vram_used_mb(),
                "vram_total_mb": self._vram_total_mb,
                "vad_speaking": bool(self._speaking),
                "active_engine": self._engine_mode or None,
                "active": bool(active),
            }
        )

    def _audio_loop(self) -> None:
        block_samples = max(160, int(SAMPLE_RATE * self._block_ms / 1000.0))
        backlog: np.ndarray = np.zeros(0, dtype=np.float32)
        first_seen = 0.0
        last_telemetry = 0.0
        infer_ms = 0.0
        latency_ms = 0.0

        while not self._audio_stop.is_set():
            target = max(160, int(SAMPLE_RATE * self._block_ms / 1000.0))
            if target != block_samples and backlog.size == 0:
                block_samples = target

            ring = self._ring_in
            if ring is None:
                if self._audio_stop.wait(POLL_INTERVAL_S):
                    break
                continue

            chunk = np.zeros(0, dtype=np.float32)
            try:
                chunk, _rate = ring.read(block_samples)
            except Exception:
                chunk = np.zeros(0, dtype=np.float32)

            if chunk.size:
                if backlog.size == 0:
                    first_seen = time.perf_counter()
                backlog = (
                    np.concatenate((backlog, chunk))
                    if backlog.size
                    else np.array(chunk, dtype=np.float32, copy=True)
                )
                max_backlog = block_samples * _BACKLOG_BLOCKS
                if backlog.size > max_backlog:
                    backlog = backlog[-max_backlog:]
                    first_seen = time.perf_counter()

            processed = False
            while backlog.size >= block_samples:
                block = backlog[:block_samples]
                backlog = backlog[block_samples:]
                block_seen = first_seen
                if backlog.size:
                    first_seen = time.perf_counter()
                processed = True
                try:
                    _speaking, block_infer = self._process_block(block)
                    infer_ms = block_infer
                except BaseException as exc:  # noqa: BLE001 - worker must survive
                    if _is_oom(exc):
                        self._handle_oom(exc)
                        return
                    _log(f"[worker] inference error: {exc}\n{traceback.format_exc()}")
                    _emit(
                        {
                            "event": "error",
                            "where": "audio",
                            "message": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    self._write_out(np.zeros(int(block.size), dtype=np.float32))
                latency_ms = max(0.0, (time.perf_counter() - block_seen) * 1000.0)

            now = time.perf_counter()
            if now - last_telemetry >= TELEMETRY_INTERVAL_S:
                last_telemetry = now
                self._emit_telemetry(latency_ms, infer_ms, self._active)

            if not processed and chunk.size == 0:
                if self._audio_stop.wait(POLL_INTERVAL_S):
                    break

    def _handle_oom(self, exc: BaseException) -> None:
        """Single OOM recovery path shared by the live thread and ``simulate_oom``."""
        message = f"{type(exc).__name__}: {exc}"
        self._active = False
        self._audio_stop.set()
        # Emit *before* the (slower) teardown so the GUI can restore the dry mic
        # and switch the user back to passthrough as fast as possible.
        _emit({"event": "oom_fallback", "message": message})
        _log(f"[worker] CUDA OOM - unloading engine: {message}")
        self._unload_engine()
        self._write_out(np.zeros(2400, dtype=np.float32))  # 50 ms of silence tail
        self._reset_stream_state()

    # ------------------------------------------------------------------
    # command handlers
    # ------------------------------------------------------------------
    def cmd_init(self, msg: dict) -> None:
        ipc_in = str(msg.get("ipc_in") or "").strip()
        ipc_out = str(msg.get("ipc_out") or "").strip()
        models_dir = str(msg.get("models_dir") or "").strip()
        if not ipc_in or not ipc_out:
            raise ValueError("init requires ipc_in and ipc_out paths")

        self._models_dir = Path(models_dir) if models_dir else None
        if self._models_dir is not None:
            try:
                self._models_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass

        self._close_rings()
        self._ring_in = SharedAudioRing(Path(ipc_in), create=True)
        self._ring_out = SharedAudioRing(Path(ipc_out), create=True)
        self._drain_rings()

        vad_model = (
            self._models_dir / "silero_vad.onnx" if self._models_dir is not None else None
        )
        try:
            self._vad = SileroVadGate(vad_model)
        except Exception as exc:
            _log(f"[worker] Silero VAD unavailable, using energy gate: {exc}")
            self._vad = SileroVadGate(None)

        self._warm_up_dsp()
        self._device, self._gpu_name, self._vram_total_mb = self._detect_device()
        self._init_done = True
        _emit(
            {
                "event": "ready",
                "device": self._device,
                "gpu_name": self._gpu_name,
                "vram_total_mb": self._vram_total_mb,
                "mock": self.mock,
            }
        )

    def cmd_load_engine(self, msg: dict) -> None:
        req_id = msg.get("req_id")
        mode = str(msg.get("mode") or "rvc").strip().lower()
        voice = str(msg.get("voice_path") or "").strip()
        index = str(msg.get("index_path") or "").strip()
        params = _clean_params(msg.get("params"))
        try:
            if mode not in ("rvc", "clone"):
                raise ValueError(f"Unknown AI voice mode: {mode!r}")
            self._reload_engine(mode, voice, index, params)
            _emit(
                {
                    "event": "engine_loaded",
                    "req_id": req_id,
                    "mode": mode,
                    "voice": voice,
                    "vram_used_mb": self._vram_used_mb(),
                }
            )
        except Exception as exc:
            self._unload_engine()
            _emit(
                {
                    "event": "error",
                    "req_id": req_id,
                    "where": "load_engine",
                    "message": f"{type(exc).__name__}: {exc}",
                }
            )

    def cmd_set_params(self, msg: dict) -> None:
        changed = self._apply_params(msg.get("params"))
        _emit({"event": "params_updated", "req_id": msg.get("req_id"), "changed": changed})

    def cmd_set_active(self, msg: dict) -> None:
        active = bool(msg.get("active"))
        self._set_active(active)
        _emit({"event": "active_changed", "active": active})

    def cmd_convert_clip(self, msg: dict) -> None:
        req_id = msg.get("req_id")
        src = str(msg.get("src_wav") or "").strip()
        dst = str(msg.get("dst_wav") or "").strip()
        mode = str(msg.get("mode") or "rvc").strip().lower()
        voice = str(msg.get("voice_path") or "").strip()
        index = str(msg.get("index_path") or "").strip()
        params = _clean_params(msg.get("params"))

        was_active = self._active
        if was_active:
            self._set_active(False)

        ok = False
        error = ""
        try:
            if not src or not dst:
                raise ValueError("convert_clip requires src_wav and dst_wav")
            source = Path(src)
            if not source.is_file():
                raise FileNotFoundError(f"Source clip not found: {source}")
            if mode not in ("rvc", "clone"):
                raise ValueError(f"Unknown AI voice mode: {mode!r}")
            if params:
                self._apply_params(params)

            key = (mode, str(Path(voice)) if voice else "", str(Path(index)) if index else "")
            with self._lock:
                need_load = (
                    self._engine is None
                    or self._engine_mode != mode
                    or self._voice_key != key
                )
            if need_load:
                self._reload_engine(mode, voice, index, self._params)

            engine = self._current_engine()
            if engine is None:
                raise RuntimeError("No AI voice engine is loaded")
            engine.convert_file(source, Path(dst))
            if not Path(dst).is_file():
                raise RuntimeError("Conversion finished without writing the output file")
            ok = True
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            _log(f"[worker] convert_clip failed: {error}\n{traceback.format_exc()}")
        finally:
            _emit(
                {
                    "event": "convert_done",
                    "req_id": req_id,
                    "ok": bool(ok),
                    "dst_wav": dst,
                    "error": error,
                }
            )
            if was_active:
                try:
                    self._set_active(True)
                except Exception as exc:
                    _log(f"[worker] failed to resume live streaming: {exc}")

    def cmd_unload(self, msg: dict) -> None:
        self._set_active(False)
        self._unload_engine()
        _emit({"event": "unloaded", "req_id": msg.get("req_id")})

    def cmd_ping(self, msg: dict) -> None:
        _emit({"event": "pong", "req_id": msg.get("req_id")})

    def cmd_simulate_oom(self, msg: dict) -> None:
        if not self.mock:
            _emit(
                {
                    "event": "error",
                    "req_id": msg.get("req_id"),
                    "where": "simulate_oom",
                    "message": "simulate_oom is only available in --mock mode",
                }
            )
            return
        self._handle_oom(RuntimeError("CUDA out of memory (simulated)"))

    def cmd_shutdown(self, msg: Optional[dict] = None) -> None:
        self._active = False
        self._audio_stop.set()
        thread = self._audio_thread
        self._audio_thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.5)
        self._unload_engine()
        self._close_rings()
        self._shutdown = True
        _emit({"event": "bye"})

    def _close_rings(self) -> None:
        for attr in ("_ring_in", "_ring_out"):
            ring = getattr(self, attr, None)
            setattr(self, attr, None)
            if ring is not None:
                try:
                    ring.close()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # dispatch / main loop
    # ------------------------------------------------------------------
    def _dispatch(self, msg: dict) -> None:
        command = str(msg.get("cmd") or "").strip().lower()
        handler = {
            "init": self.cmd_init,
            "load_engine": self.cmd_load_engine,
            "set_params": self.cmd_set_params,
            "set_active": self.cmd_set_active,
            "convert_clip": self.cmd_convert_clip,
            "unload": self.cmd_unload,
            "ping": self.cmd_ping,
            "simulate_oom": self.cmd_simulate_oom,
            "shutdown": self.cmd_shutdown,
        }.get(command)

        if handler is None:
            _emit(
                {
                    "event": "error",
                    "req_id": msg.get("req_id"),
                    "where": "dispatch",
                    "message": f"Unknown command: {command or '<empty>'}",
                }
            )
            return
        try:
            handler(msg)
        except Exception as exc:
            _log(f"[worker] command {command!r} failed: {exc}\n{traceback.format_exc()}")
            _emit(
                {
                    "event": "error",
                    "req_id": msg.get("req_id"),
                    "where": command,
                    "message": f"{type(exc).__name__}: {exc}",
                }
            )

    def run(self) -> int:
        stream = sys.stdin
        if stream is None:
            _log("[worker] stdin is unavailable; exiting")
            return 1
        _log(f"[worker] started (mock={self.mock}, pid={os.getpid()})")
        try:
            for raw in stream:
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except (ValueError, TypeError):
                    _log(f"[worker] ignoring malformed command: {line[:200]}")
                    continue
                if not isinstance(msg, dict):
                    continue
                self._dispatch(msg)
                if self._shutdown:
                    break
        except KeyboardInterrupt:
            pass
        except Exception as exc:
            _log(f"[worker] stdin loop failed: {exc}")
            _emit({"event": "error", "where": "stdin", "message": str(exc)})
        finally:
            try:
                self.cmd_shutdown()
            except Exception:
                pass
        return 0


def main(argv: Optional[list[str]] = None) -> int:
    _isolate_protocol_stream()
    parser = argparse.ArgumentParser(
        description="ClipMic Live AI Voice worker (headless, JSON line protocol)."
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use the numpy-only mock engine (no torch, no CUDA, no models).",
    )
    args = parser.parse_args(argv)
    worker = AiWorker(mock=bool(args.mock))
    try:
        return int(worker.run())
    except BaseException as exc:  # noqa: BLE001 - never leak a traceback to stdout
        _log(f"[worker] fatal error: {exc}\n{traceback.format_exc()}")
        try:
            _emit({"event": "error", "where": "main", "message": f"{type(exc).__name__}: {exc}"})
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
