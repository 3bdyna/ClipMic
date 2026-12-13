"""Crash-proof supervisor for ClipMic's isolated Live AI Voice worker.

This module runs inside the **main ClipMic GUI process** and must stay cheap:
the Python standard library, NumPy, ``sounddevice`` and ClipMic's own modules.
It never imports ``torch`` / ``onnxruntime`` - all ML work happens in the
isolated worker subprocess (:mod:`ai_worker.worker`).

Responsibilities
----------------
* Spawn / supervise ``ai_worker/worker.py`` with a line-delimited JSON protocol.
* Own the two shared-memory audio rings (``ipc_in.bin`` / ``ipc_out.bin``).
* Pump dry microphone audio into the worker and the converted voice back into
  :class:`mic_inject.MicInjector`.
* Guarantee **dry-mic recovery in under 50 ms** if the worker crashes, is
  killed, or reports a CUDA OOM: ``injector.stop_live_voice()`` is always the
  very first thing that happens, before any slower cleanup.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

try:  # PortAudio can be missing on headless/test machines; importing must still work.
    import sounddevice as sd  # type: ignore
except Exception:  # pragma: no cover - environment dependent
    sd = None  # type: ignore[assignment]

import ai_runtime
import paths
from ai_worker.ipc import SharedAudioRing
from mic_inject import MicInjector, MicTapReader, _to_48k_mono

_log = logging.getLogger("clipmic.ai_voice")

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
_PUMP_POLL_S = 0.005
_OUT_READ_FRAMES = 960  # up to 20 ms per ipc_out poll
_TAP_READ_FRAMES = 2400  # up to 50 ms per mic-tap poll
_MAX_STDERR_LINES = 200
_CONVERT_TIMEOUT_S = 900.0
_WATCHDOG_INTERVAL_S = 0.05


class AiVoiceClient:
    """Supervises the AI worker process and owns the live audio pumps."""

    def __init__(
        self,
        injector: MicInjector,
        on_telemetry: Optional[Callable[[dict], None]] = None,
        on_state_changed: Optional[Callable[[bool], None]] = None,
        on_engine_loaded: Optional[Callable[[dict], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._injector = injector
        self._on_telemetry = on_telemetry
        self._on_state_changed = on_state_changed
        self._on_engine_loaded = on_engine_loaded
        self._on_error = on_error

        # ---- process / protocol -------------------------------------
        self._proc: Optional[subprocess.Popen] = None
        self._stdin_lock = threading.Lock()
        self._cond = threading.Condition()
        self._pending: dict[str, dict] = {}
        self._proc_gone = False
        self._dead_reported = False
        self._fail_lock = threading.Lock()
        self._shutting_down = False
        self._watchdog_stop = threading.Event()
        self._reader_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._watchdog_thread: Optional[threading.Thread] = None
        self._stderr_tail: list[str] = []

        # ---- public-ish state ---------------------------------------
        self.device = ""
        self.gpu_name = ""
        self.vram_total_mb = 0
        self.mock = False
        self._mode = ""
        self._voice_path = ""
        self._telemetry: dict = {}
        self._engine_loaded: Optional[dict] = None

        # ---- audio rings / pumps ------------------------------------
        self._ring_in: Optional[SharedAudioRing] = None
        self._ring_out: Optional[SharedAudioRing] = None
        self._pump_stop = threading.Event()
        self._in_thread: Optional[threading.Thread] = None
        self._out_thread: Optional[threading.Thread] = None
        self._capture_ready = threading.Event()
        self._capture_error = ""
        self._mic_stream: Any = None
        self._tap_reader: Optional[MicTapReader] = None
        self._live = False
        self._monitor = False
        self._monitor_volume = 0.85

        # ---- state callback de-duplication --------------------------
        self._state_lock = threading.Lock()
        self._last_state: Optional[bool] = None

    # ------------------------------------------------------------------
    # properties
    # ------------------------------------------------------------------
    @property
    def worker_running(self) -> bool:
        proc = self._proc
        return bool(proc is not None and proc.poll() is None and not self._proc_gone)

    @property
    def live_active(self) -> bool:
        return bool(self._live)

    @property
    def active_mode(self) -> str:
        return self._mode

    @property
    def last_telemetry(self) -> dict:
        return dict(self._telemetry)

    @property
    def engine_loaded(self) -> Optional[dict]:
        return dict(self._engine_loaded) if self._engine_loaded else None

    # ------------------------------------------------------------------
    # callback plumbing
    # ------------------------------------------------------------------
    def _safe_call(self, callback: Optional[Callable], *args: Any) -> None:
        if callback is None:
            return
        try:
            callback(*args)
        except Exception:
            _log.debug("AI voice callback raised; ignoring.", exc_info=True)

    def _notify_state(self, active: bool) -> None:
        active = bool(active)
        with self._state_lock:
            if self._last_state is active:
                return
            self._last_state = active
        self._safe_call(self._on_state_changed, active)

    def _report_error(self, message: str) -> None:
        text = str(message or "").strip()
        if not text:
            return
        _log.warning("AI voice: %s", text)
        self._safe_call(self._on_error, text)

    # ------------------------------------------------------------------
    # worker lifecycle
    # ------------------------------------------------------------------
    def start_worker(
        self,
        python_exe: Optional[Path] = None,
        extra_args: Optional[list[str]] = None,
        timeout_s: float = 20.0,
    ) -> bool:
        """Spawn the worker (if needed), create the rings, wait for ``ready``."""
        if self.worker_running:
            return True
        self._teardown_process()

        python = Path(python_exe) if python_exe is not None else ai_runtime.get_venv_python()
        try:
            python = Path(python).expanduser()
        except TypeError:
            self._report_error(f"Invalid AI runtime interpreter path: {python!r}")
            return False
        if not python.is_file():
            self._report_error(
                f"AI runtime interpreter not found: {python}. Install the AI voice pack first."
            )
            return False

        worker_script = paths.ai_worker_script_dir() / "worker.py"
        if not worker_script.is_file():
            self._report_error(f"AI worker script is missing: {worker_script}")
            return False

        ipc_dir = paths.ai_ipc_dir()
        ring_in_path = ipc_dir / "ipc_in.bin"
        ring_out_path = ipc_dir / "ipc_out.bin"
        try:
            self._ring_in = SharedAudioRing(ring_in_path, create=True)
            self._ring_out = SharedAudioRing(ring_out_path, create=True)
            self._ring_in.reset()
            self._ring_out.reset()
        except Exception as exc:
            self._close_rings()
            self._report_error(f"Could not create the AI audio IPC rings: {exc}")
            return False

        cmd = [str(python), str(worker_script)]
        cmd.extend(str(arg) for arg in (extra_args or []))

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
        env.setdefault("PYTHONUTF8", "1")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        env.setdefault("DO_NOT_TRACK", "1")

        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=_CREATE_NO_WINDOW,
                cwd=str(paths.ai_dir()),
                env=env,
            )
        except (OSError, ValueError) as exc:
            self._close_rings()
            self._report_error(f"Could not start the AI voice worker: {exc}")
            return False

        with self._cond:
            self._pending.clear()
        self._proc_gone = False
        self._dead_reported = False
        self._shutting_down = False
        self._stderr_tail = []
        self._proc = proc

        self._reader_thread = threading.Thread(
            target=self._stdout_reader, name="ClipMic-AIVoice-Stdout", daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._stderr_drain, name="ClipMic-AIVoice-Stderr", daemon=True
        )
        self._watchdog_stop.clear()
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop, name="ClipMic-AIVoice-Watchdog", daemon=True
        )
        self._reader_thread.start()
        self._stderr_thread.start()
        self._watchdog_thread.start()

        sent = self._send(
            {
                "cmd": "init",
                "ipc_in": str(ring_in_path),
                "ipc_out": str(ring_out_path),
                "models_dir": str(paths.ai_models_dir()),
            }
        )
        if not sent:
            self._teardown_process()
            self._close_rings()
            self._report_error("AI voice worker exited before the init handshake.")
            return False

        ready = self._wait_event("ready", timeout_s)
        if ready is None:
            tail = self._stderr_summary()
            self._teardown_process()
            self._close_rings()
            self._report_error(
                "AI voice worker did not become ready in time."
                + (f" Last output: {tail}" if tail else "")
            )
            return False

        self.device = str(ready.get("device") or "")
        self.gpu_name = str(ready.get("gpu_name") or "")
        self.vram_total_mb = int(ready.get("vram_total_mb") or 0)
        self.mock = bool(ready.get("mock"))
        _log.info(
            "AI voice worker ready (device=%s, gpu=%s, vram=%d MB, mock=%s)",
            self.device,
            self.gpu_name,
            self.vram_total_mb,
            self.mock,
        )
        return True

    def load_voice(
        self,
        mode: str,
        voice_path: str | Path,
        index_path: str = "",
        params: Optional[dict] = None,
        timeout_s: float = 45.0,
    ) -> bool:
        """Load (and always VRAM-exclusively swap to) one voice engine."""
        if not self.worker_running and not self.start_worker():
            return False
        mode = str(mode or "rvc").strip().lower()
        req_id = uuid.uuid4().hex
        sent = self._send(
            {
                "cmd": "load_engine",
                "req_id": req_id,
                "mode": mode,
                "voice_path": str(voice_path),
                "index_path": str(index_path or ""),
                "params": dict(params or {}),
            }
        )
        if not sent:
            self._report_error("AI voice worker is not accepting commands.")
            return False

        result = self._wait_result(req_id, timeout_s)
        if result is None:
            if not self.worker_running:
                self._report_error("AI voice worker exited while loading the voice.")
            else:
                self._report_error("Loading the AI voice timed out.")
            return False
        if result.get("event") != "engine_loaded":
            self._report_error(
                str(result.get("message") or "The AI voice engine failed to load.")
            )
            return False
        self._mode = str(result.get("mode") or mode)
        self._voice_path = str(voice_path)
        return True

    def update_params(self, params: dict) -> None:
        """Push live parameter changes (pitch, block size, VAD, ...) to the worker."""
        if not params:
            return
        if self.worker_running:
            self._send({"cmd": "set_params", "params": dict(params)})

    def unload_engine(self) -> None:
        """Release the engine and all VRAM held by the worker."""
        if self.worker_running:
            self._send({"cmd": "unload"})
        self._mode = ""
        self._voice_path = ""
        self._engine_loaded = None

    # ------------------------------------------------------------------
    # live streaming
    # ------------------------------------------------------------------
    def start_live(
        self,
        *,
        monitor: bool = False,
        monitor_volume: float = 0.85,
        mic_device_index: Optional[int] = None,
        use_apo_tap: Optional[bool] = None,
    ) -> bool:
        """Start live voice: dry mic -> worker -> injector, plus Hear-Myself."""
        if self._live:
            self.set_monitor(monitor, monitor_volume)
            return True
        if not self.worker_running and not self.start_worker():
            return False
        if self._ring_in is None or self._ring_out is None:
            self._report_error("AI voice audio rings are not open.")
            return False

        if not self._injector.start_live_voice(
            monitor=bool(monitor), monitor_volume=float(monitor_volume)
        ):
            self._report_error(
                "Live voice could not start: install the Direct-Mic APO or enable Hear-Myself."
            )
            return False

        self._monitor = bool(monitor)
        self._monitor_volume = float(np.clip(float(monitor_volume), 0.0, 1.5))

        # Clear stale audio, then let the worker (re)arm its VAD/crossfader.
        try:
            self._ring_in.reset()
            self._ring_out.reset()
        except Exception:
            pass
        if not self._send({"cmd": "set_active", "active": True}):
            return self._abort_live_start("AI voice worker is not accepting commands.")
        self._drain_out_ring()

        self._pump_stop.clear()
        self._capture_ready.clear()
        self._capture_error = ""

        reader = self._open_capture(mic_device_index, use_apo_tap)
        if reader is None:
            return self._abort_live_start(self._capture_error or "Microphone capture failed.")

        self._out_thread = threading.Thread(
            target=self._output_loop, name="ClipMic-AIVoice-Out", daemon=True
        )
        self._out_thread.start()

        self._live = True
        self._notify_state(True)
        return True

    def _open_capture(
        self, mic_device_index: Optional[int], use_apo_tap: Optional[bool]
    ) -> Optional[str]:
        """Start the dry-audio capture thread; returns ``"tap"``/``"stream"``."""
        want_tap = use_apo_tap is not False
        if want_tap:
            reader: Optional[MicTapReader] = None
            candidate: Optional[MicTapReader] = None
            try:
                candidate = MicTapReader()
                if candidate.ensure_open() and (
                    use_apo_tap is True
                    or bool(getattr(self._injector, "apo_installed", False))
                ):
                    reader = candidate
                    candidate = None  # ownership transferred to the pump thread
            except Exception as exc:
                _log.debug("Mic tap unavailable: %s", exc)
                reader = None
            finally:
                if candidate is not None:
                    try:
                        candidate.close()
                    except Exception:
                        pass
            if reader is not None:
                self._tap_reader = reader
                self._in_thread = threading.Thread(
                    target=self._input_loop_tap,
                    args=(reader,),
                    name="ClipMic-AIVoice-InTap",
                    daemon=True,
                )
                self._in_thread.start()
                self._capture_ready.set()
                return "tap"

        if sd is None:
            self._capture_error = "sounddevice is unavailable, so the microphone cannot be opened."
            return None

        self._in_thread = threading.Thread(
            target=self._input_loop_stream,
            args=(mic_device_index,),
            name="ClipMic-AIVoice-InMic",
            daemon=True,
        )
        self._in_thread.start()
        if not self._capture_ready.wait(3.0):
            self._capture_error = "Timed out opening the microphone input stream."
            return None
        if self._capture_error:
            return None
        return "stream"

    def _abort_live_start(self, message: str) -> bool:
        self._live = False
        self._pump_stop.set()
        self._stop_pumps(close_capture=True)
        if self.worker_running:
            self._send({"cmd": "set_active", "active": False})
        try:
            self._injector.stop_live_voice()
        except Exception:
            pass
        self._report_error(message)
        self._notify_state(False)
        return False

    def stop_live(self) -> None:
        """Stop live voice and hand the microphone straight back to the user."""
        was_live = self._live
        self._live = False
        self._pump_stop.set()
        if self.worker_running:
            self._send({"cmd": "set_active", "active": False})
        self._stop_pumps(close_capture=True)
        try:
            self._injector.stop_live_voice()
        except Exception as exc:
            _log.debug("stop_live_voice failed: %s", exc)
        self._notify_state(False)
        if not was_live:
            _log.debug("stop_live() called while live voice was already idle.")

    def set_monitor(self, enabled: bool, volume: Optional[float] = None) -> None:
        """Toggle / adjust the Hear-Myself monitor without interrupting injection."""
        self._monitor = bool(enabled)
        if volume is not None:
            try:
                self._monitor_volume = float(np.clip(float(volume), 0.0, 1.5))
            except (TypeError, ValueError):
                pass
        try:
            self._injector.set_live_monitor(bool(enabled), self._monitor_volume)
        except Exception as exc:
            _log.debug("set_live_monitor failed: %s", exc)

    # ------------------------------------------------------------------
    # audio pumps
    # ------------------------------------------------------------------
    def _input_loop_tap(self, reader: MicTapReader) -> None:
        while not self._pump_stop.is_set():
            data: np.ndarray
            rate = 48000
            try:
                data, rate = reader.poll_samples(_TAP_READ_FRAMES)
            except Exception:
                data = np.zeros(0, dtype=np.float32)
            if data.size:
                ring = self._ring_in
                if ring is not None:
                    try:
                        ring.write(_to_48k_mono(data, int(rate) or 48000))
                    except Exception:
                        break
            else:
                self._pump_stop.wait(_PUMP_POLL_S)

    def _input_loop_stream(self, device_index: Optional[int]) -> None:
        try:
            rate = self._query_input_rate(device_index)
            blocksize = max(64, int(round(rate * 0.01)))  # ~10 ms per callback

            def _callback(indata, frames, _time_info, _status) -> None:
                ring = self._ring_in
                if ring is None or self._pump_stop.is_set():
                    return
                try:
                    mono = np.asarray(indata, dtype=np.float32)
                    if mono.ndim > 1:
                        mono = mono.mean(axis=1)
                    if mono.size:
                        ring.write(_to_48k_mono(mono, rate))
                except Exception:
                    pass

            with sd.InputStream(
                device=device_index,
                samplerate=rate,
                channels=1,
                dtype="float32",
                blocksize=blocksize,
                callback=_callback,
            ) as stream:
                self._mic_stream = stream
                self._capture_ready.set()
                while not self._pump_stop.is_set():
                    self._pump_stop.wait(0.025)
        except Exception as exc:
            self._capture_error = f"Could not open the microphone: {exc}"
            _log.warning("AI voice mic capture failed: %s", exc)
        finally:
            self._mic_stream = None
            self._capture_ready.set()

    def _output_loop(self) -> None:
        while not self._pump_stop.is_set():
            ring = self._ring_out
            if ring is None:
                self._pump_stop.wait(_PUMP_POLL_S)
                continue
            try:
                chunk, _rate = ring.read(_OUT_READ_FRAMES)
            except Exception:
                chunk = np.zeros(0, dtype=np.float32)
            if chunk.size:
                try:
                    self._injector.push_live_voice_samples(chunk)
                except Exception:
                    pass
            else:
                self._pump_stop.wait(_PUMP_POLL_S)

    @staticmethod
    def _query_input_rate(device_index: Optional[int]) -> int:
        try:
            if device_index is None:
                info = sd.query_devices(kind="input")
            else:
                info = sd.query_devices(device_index, "input")
            rate = int(float(info.get("default_samplerate") or 0))
            if 8000 <= rate <= 192000:
                return rate
        except Exception:
            pass
        return 48000

    def _drain_out_ring(self) -> None:
        ring = self._ring_out
        if ring is None:
            return
        try:
            for _ in range(8):
                chunk, _rate = ring.read(65536)
                if chunk.size == 0:
                    break
        except Exception:
            pass

    def _stop_pumps(self, *, close_capture: bool = True) -> None:
        self._pump_stop.set()
        for thread in (self._in_thread, self._out_thread):
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=0.5)
        self._in_thread = None
        self._out_thread = None
        if close_capture:
            self._close_capture()

    def _close_capture(self) -> None:
        stream = self._mic_stream
        self._mic_stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        reader = self._tap_reader
        self._tap_reader = None
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # offline conversion
    # ------------------------------------------------------------------
    def convert_clip_async(
        self,
        src_wav: Path,
        dst_wav: Path,
        mode: str,
        voice_path: Path,
        index_path: str = "",
        params: Optional[dict] = None,
        on_done: Optional[Callable[[bool, str], None]] = None,
    ) -> None:
        """Convert one clip in the worker; ``on_done(ok, dst_path_or_error)``."""

        def _run() -> None:
            ok = False
            detail = ""
            try:
                if not self.worker_running and not self.start_worker():
                    detail = "AI voice worker is not running."
                else:
                    req_id = uuid.uuid4().hex
                    sent = self._send(
                        {
                            "cmd": "convert_clip",
                            "req_id": req_id,
                            "src_wav": str(src_wav),
                            "dst_wav": str(dst_wav),
                            "mode": str(mode or "rvc"),
                            "voice_path": str(voice_path),
                            "index_path": str(index_path or ""),
                            "params": dict(params or {}),
                        }
                    )
                    if not sent:
                        detail = "AI voice worker is not accepting commands."
                    else:
                        result = self._wait_result(req_id, _CONVERT_TIMEOUT_S)
                        if result is None:
                            detail = "AI voice conversion timed out."
                        elif not result.get("ok"):
                            detail = str(result.get("error") or "AI voice conversion failed.")
                        else:
                            ok = True
                            detail = str(result.get("dst_wav") or dst_wav)
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
            if not ok and detail:
                _log.warning("AI voice conversion failed: %s", detail)
            if on_done is not None:
                try:
                    on_done(bool(ok), detail if detail else str(dst_wav))
                except Exception:
                    _log.debug("convert on_done callback raised; ignoring.", exc_info=True)

        threading.Thread(
            target=_run, name="ClipMic-AIVoice-Convert", daemon=True
        ).start()

    # ------------------------------------------------------------------
    # process supervision
    # ------------------------------------------------------------------
    def _send(self, obj: dict) -> bool:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            return False
        try:
            payload = json.dumps(obj, ensure_ascii=True, default=str) + "\n"
        except (TypeError, ValueError):
            return False
        with self._stdin_lock:
            try:
                proc.stdin.write(payload)
                proc.stdin.flush()
                return True
            except (OSError, ValueError):
                return False

    def _wait_result(self, req_id: str, timeout_s: float) -> Optional[dict]:
        return self._wait_key(str(req_id), timeout_s)

    def _wait_event(self, name: str, timeout_s: float) -> Optional[dict]:
        return self._wait_key("event:" + str(name), timeout_s)

    def _wait_key(self, key: str, timeout_s: float) -> Optional[dict]:
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        with self._cond:
            while True:
                if key in self._pending:
                    return self._pending.pop(key)
                if self._proc_gone:
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(min(remaining, 0.25))

    def _stdout_reader(self) -> None:
        proc = self._proc
        stream = proc.stdout if proc is not None else None
        if stream is not None:
            try:
                for line in stream:
                    text = line.strip()
                    if not text:
                        continue
                    try:
                        msg = json.loads(text)
                    except (ValueError, TypeError):
                        _log.debug("Ignoring non-JSON worker output: %s", text[:300])
                        continue
                    if isinstance(msg, dict):
                        self._dispatch_event(msg)
            except (OSError, ValueError):
                pass
            except Exception as exc:  # pragma: no cover - reader must never raise
                _log.debug("AI voice stdout reader failed: %s", exc)
        # EOF: either a clean shutdown or a crash/kill.
        if not self._shutting_down:
            self._fail_worker("The AI voice worker stopped unexpectedly.")

    def _stderr_drain(self) -> None:
        proc = self._proc
        stream = proc.stderr if proc is not None else None
        if stream is None:
            return
        try:
            for line in stream:
                text = line.rstrip()
                if not text:
                    continue
                self._stderr_tail.append(text)
                if len(self._stderr_tail) > _MAX_STDERR_LINES:
                    del self._stderr_tail[: len(self._stderr_tail) - _MAX_STDERR_LINES]
                _log.info("[ai_worker] %s", text)
        except (OSError, ValueError):
            pass
        except Exception as exc:  # pragma: no cover
            _log.debug("AI voice stderr drain failed: %s", exc)

    def _stderr_summary(self) -> str:
        tail = [line for line in self._stderr_tail[-6:] if line.strip()]
        return " | ".join(tail)[:600]

    def _watchdog_loop(self) -> None:
        proc = self._proc
        while not self._watchdog_stop.wait(_WATCHDOG_INTERVAL_S):
            if proc is None:
                return
            if proc.poll() is not None:
                if not self._shutting_down:
                    code = proc.returncode
                    tail = self._stderr_summary()
                    self._fail_worker(
                        f"The AI voice worker exited unexpectedly (code {code})."
                        + (f" Last output: {tail}" if tail else "")
                    )
                return

    def _dispatch_event(self, msg: dict) -> None:
        event = str(msg.get("event") or "")
        req_id = msg.get("req_id")
        with self._cond:
            if req_id:
                self._pending[str(req_id)] = msg
            if event:
                self._pending["event:" + event] = msg
            self._cond.notify_all()

        if event == "telemetry":
            self._telemetry = dict(msg)
            if self.vram_total_mb <= 0:
                try:
                    self.vram_total_mb = int(msg.get("vram_total_mb") or 0)
                except (TypeError, ValueError):
                    pass
            self._safe_call(self._on_telemetry, dict(msg))
        elif event == "engine_loaded":
            self._mode = str(msg.get("mode") or "")
            self._voice_path = str(msg.get("voice") or "")
            self._engine_loaded = dict(msg)
            self._safe_call(self._on_engine_loaded, dict(msg))
        elif event == "unloaded":
            self._mode = ""
            self._voice_path = ""
            self._engine_loaded = None
        elif event == "oom_fallback":
            self._handle_oom_fallback(str(msg.get("message") or "CUDA out of memory"))
        elif event == "ready":
            self.mock = bool(msg.get("mock"))

        if event == "error" and not req_id:
            self._report_error(str(msg.get("message") or "AI voice worker error."))

    # ------------------------------------------------------------------
    # crash / OOM recovery
    # ------------------------------------------------------------------
    def _restore_dry_mic(self) -> bool:
        """Return the user's real microphone as fast as physically possible."""
        try:
            self._injector.stop_live_voice()
        except Exception as exc:
            _log.debug("Emergency stop_live_voice failed: %s", exc)
        was_live = self._live
        self._live = False
        self._pump_stop.set()
        self._stop_pumps(close_capture=True)
        self._notify_state(False)
        return was_live

    def _handle_oom_fallback(self, message: str) -> None:
        """Worker is still alive but lost the GPU: recover the dry mic now."""
        was_live = self._restore_dry_mic()
        if was_live:
            self._report_error(f"AI voice GPU error - switched back to the dry microphone. {message}")
        else:
            _log.warning("AI voice worker OOM while idle: %s", message)

    def _fail_worker(self, message: str) -> None:
        """Worker crashed / was killed: recover first, report second."""
        with self._fail_lock:
            if self._dead_reported:
                return
            self._dead_reported = True
        self._proc_gone = True
        with self._cond:
            self._cond.notify_all()
        # Dry mic first - everything else can be slow.
        self._restore_dry_mic()
        proc = self._proc
        if proc is not None and proc.poll() is not None:
            try:
                proc.wait(timeout=0.2)
            except Exception:
                pass
        self._report_error(message)

    # ------------------------------------------------------------------
    # teardown
    # ------------------------------------------------------------------
    def _teardown_process(self, grace_s: float = 1.5) -> None:
        """Stop the worker process and its threads (never raises)."""
        self._watchdog_stop.set()
        proc = self._proc
        if proc is not None:
            if proc.poll() is None:
                try:
                    self._send({"cmd": "shutdown"})
                except Exception:
                    pass
                try:
                    proc.wait(timeout=max(0.0, grace_s))
                except (subprocess.TimeoutExpired, OSError, ValueError):
                    pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=0.5)
                except (subprocess.TimeoutExpired, OSError, ValueError):
                    pass
            if proc.poll() is None:
                try:
                    proc.kill()
                except (OSError, ValueError):
                    pass
        for thread in (self._reader_thread, self._stderr_thread, self._watchdog_thread):
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=1.0)
        self._reader_thread = None
        self._stderr_thread = None
        self._watchdog_thread = None
        self._close_process_pipes()
        self._proc = None
        with self._cond:
            self._proc_gone = True
            self._cond.notify_all()

    def _close_process_pipes(self) -> None:
        proc = self._proc
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    def _close_rings(self) -> None:
        for attr in ("_ring_in", "_ring_out"):
            ring = getattr(self, attr, None)
            setattr(self, attr, None)
            if ring is not None:
                try:
                    ring.close()
                except Exception:
                    pass

    def shutdown(self) -> None:
        """Stop live voice, stop the worker, release the rings. Idempotent."""
        self._shutting_down = True
        try:
            self.stop_live()
        except Exception:
            _log.debug("stop_live during shutdown failed.", exc_info=True)
        self._teardown_process()
        self._close_rings()
        _log.info("AI voice client shut down.")

    # ------------------------------------------------------------------
    # introspection helpers
    # ------------------------------------------------------------------
    def ping(self, timeout_s: float = 2.0) -> bool:
        if not self.worker_running:
            return False
        req_id = uuid.uuid4().hex
        if not self._send({"cmd": "ping", "req_id": req_id}):
            return False
        result = self._wait_result(req_id, timeout_s)
        return bool(result and result.get("event") == "pong")

    def simulate_oom(self) -> bool:
        """Test hook: ask a ``--mock`` worker to run its OOM recovery path."""
        return self._send({"cmd": "simulate_oom"})

    def __del__(self):  # pragma: no cover - best effort cleanup
        try:
            proc = self._proc
            if proc is not None and proc.poll() is None:
                proc.kill()
        except Exception:
            pass
        try:
            self._close_rings()
        except Exception:
            pass
