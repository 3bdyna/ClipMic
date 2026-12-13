from __future__ import annotations

import ctypes
import logging
import mmap
import os
import struct
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import sounddevice as sd

from effects import read_wav
from native.directmic import apo_setup

_log = logging.getLogger("clipmic.mic_inject")

RING_MAGIC = 0x434D5043  # "CPMC"
RING_VERSION = 1
RING_RATE = 48000
RING_CAPACITY = 65536  # power of two (~1.36s at 48 kHz)
HEADER_BYTES = 4096
HEADER_FMT = "<IIIIQQIIffIIII"
MODE_ADD = 0
MODE_REPLACE = 1

# Pre-Mix Mic Tap ring written by ClipMicAPO (mic_tap_ring.bin) for unified Live Voice mixing.
MIC_TAP_MAGIC = 0x434D4D54  # "CMMT"
MIC_TAP_VERSION = 1
MIC_TAP_HEADER_BYTES = 4096
MIC_TAP_CAPACITY = 65536
MIC_TAP_TOTAL_BYTES = MIC_TAP_HEADER_BYTES + MIC_TAP_CAPACITY * 4
MIC_TAP_HEADER_FMT = "<IIIIQQQiIIIQ"  # magic, version, capacity, rate, write_pos, apo_tick, reader_tick, owner, channels, effect_ver, pad0, blocks
MIC_TAP_READER_TICK_OFFSET = 32  # exact byte offset of reader_tick (<Q)
MIC_TAP_READER_TIMEOUT_MS = 250

_LIVE_CHUNK_FRAMES = 480  # 10 ms at 48 kHz
_LIVE_CHUNK_SECONDS = _LIVE_CHUNK_FRAMES / float(RING_RATE)
_LIVE_JITTER_PRIME_FRAMES = int(RING_RATE * 0.06)  # 60 ms jitter cushion prevents GPU-variance chops
_LIVE_QUEUE_MAX_FRAMES = int(RING_RATE * 0.6)  # bound AI voice latency so it can never accumulate
_LIVE_MONITOR_PRIME_FRAMES = int(RING_RATE * 0.03)  # 30 ms Hear-Myself WASAPI cushion
_LIVE_MONITOR_MAX_FRAMES = int(RING_RATE * 0.30)  # low-latency Hear-Myself queue


def _tick64() -> int:
    return int(ctypes.windll.kernel32.GetTickCount64())


def _match_endpoint_guid(dev_name: str, endpoints: list[dict]) -> Optional[str]:
    low = dev_name.lower()
    for ep in endpoints:
        if ep["name"].lower() == low:
            return ep["guid"]
    for ep in endpoints:
        if ep["friendly"] and ep["friendly"].lower() in low:
            return ep["guid"]
    for ep in endpoints:
        if ep["desc"] and ep["desc"].lower() in low:
            return ep["guid"]
    return endpoints[0]["guid"] if len(endpoints) == 1 else None


def list_microphones() -> list[dict]:
    """List Windows WASAPI input devices (microphones), putting the default mic first."""
    try:
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
    except Exception as exc:
        _log.warning("Failed to query audio devices: %s", exc)
        return []
    wasapi_idx = next(
        (i for i, h in enumerate(hostapis) if "WASAPI" in h.get("name", "").upper()),
        None,
    )
    default_in_idx = None
    if wasapi_idx is not None:
        default_in_idx = hostapis[wasapi_idx].get("default_input_device")
    endpoints = apo_setup.list_capture_endpoints()
    mics: list[dict] = []
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        if wasapi_idx is not None and dev.get("hostapi") != wasapi_idx:
            continue
        name = str(dev.get("name", f"Device {idx}"))
        if "(Loopback)" in name or "[Loopback]" in name:
            continue
        mics.append({
            "index": idx,
            "name": name,
            "guid": _match_endpoint_guid(name, endpoints),
            "is_default": idx == default_in_idx,
        })
    mics.sort(key=lambda m: (not m["is_default"], "steam streaming" in m["name"].lower()))
    return mics


class DirectMicRing:
    """Memory-mapped ring buffer writer for ClipMic Direct Mic APO (ring.bin)."""

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self._dir = data_dir or apo_setup.DATA_DIR
        self._path = self._dir / "ring.bin"
        self._file = None
        self._mm: Optional[mmap.mmap] = None
        self._write_pos = 0
        self._mask = RING_CAPACITY - 1
        self._lock = threading.RLock()

    def ensure_open(self) -> bool:
        with self._lock:
            if self._mm is not None:
                return True
            try:
                total_bytes = HEADER_BYTES + RING_CAPACITY * 4
                exists = self._path.is_file() and self._path.stat().st_size == total_bytes
                if not exists:
                    # Only attempt creating ring.bin if we have directory write permission (admin/dev)
                    self._dir.mkdir(parents=True, exist_ok=True)
                    self._file = open(self._path, "w+b")
                    self._file.truncate(total_bytes)
                else:
                    self._file = open(self._path, "r+b")
                self._mm = mmap.mmap(self._file.fileno(), total_bytes, access=mmap.ACCESS_WRITE)
                if not exists:
                    self._mm[:HEADER_BYTES] = b"\x00" * HEADER_BYTES
                    self._write_pos = 0
                    self._write_header(enabled=0, mode=MODE_ADD, gain=1.0, mic_gain=1.0)
                else:
                    hdr = struct.unpack_from(HEADER_FMT, self._mm, 0)
                    if hdr[0] != RING_MAGIC or hdr[1] != RING_VERSION or hdr[3] != RING_CAPACITY:
                        self._mm[:HEADER_BYTES] = b"\x00" * HEADER_BYTES
                        self._write_pos = 0
                        self._write_header(enabled=0, mode=MODE_ADD, gain=1.0, mic_gain=1.0)
                    else:
                        self._write_pos = int(hdr[4])
                return True
            except OSError as exc:
                _log.warning("Could not open Direct Mic ring %s: %s", self._path, exc)
                self.close()
                return False

    def _write_header(self, *, enabled: int, mode: int, gain: float, mic_gain: float) -> None:
        if self._mm is None:
            return
        # Pack offsets 0..52 so we never clobber effect_version (offset 52) written by the APO
        struct.pack_into(
            "<IIIIQQIIffI",
            self._mm,
            0,
            RING_MAGIC,
            RING_VERSION,
            RING_RATE,
            RING_CAPACITY,
            self._write_pos,
            _tick64(),
            enabled,
            mode,
            float(gain),
            float(mic_gain),
            0,  # default lead
        )
        struct.pack_into("<I", self._mm, 56, os.getpid())

    def write_samples(
        self,
        mono_f32: np.ndarray,
        *,
        enabled: int = 1,
        gain: float = 1.0,
        mode: int = MODE_ADD,
        mic_gain: float = 1.0,
    ) -> None:
        with self._lock:
            if self._mm is None or mono_f32.size == 0:
                return
            arr = np.ascontiguousarray(mono_f32, dtype="<f4")
            n = int(arr.size)
            pos = self._write_pos & self._mask
            first = min(n, RING_CAPACITY - pos)
            off = HEADER_BYTES + pos * 4
            self._mm[off:off + first * 4] = arr[:first].tobytes()
            if first < n:
                rem = n - first
                self._mm[HEADER_BYTES:HEADER_BYTES + rem * 4] = arr[first:].tobytes()
            self._write_pos += n
            self._write_header(enabled=enabled, mode=mode, gain=gain, mic_gain=mic_gain)

    def set_idle(self) -> None:
        with self._lock:
            if self._mm is not None:
                self._write_header(enabled=0, mode=MODE_ADD, gain=1.0, mic_gain=1.0)

    def flush_and_idle(self) -> None:
        """Immediately disable APO mixing and zero all queued sample data in the ring."""
        with self._lock:
            if self._mm is not None:
                self._write_header(enabled=0, mode=MODE_ADD, gain=0.0, mic_gain=1.0)
                sample_bytes = RING_CAPACITY * 4
                self._mm[HEADER_BYTES:HEADER_BYTES + sample_bytes] = b"\x00" * sample_bytes
                self._write_header(enabled=0, mode=MODE_ADD, gain=1.0, mic_gain=1.0)

    def close(self) -> None:
        with self._lock:
            if self._mm is not None:
                try:
                    self._write_header(enabled=0, mode=MODE_ADD, gain=1.0, mic_gain=1.0)
                    self._mm.close()
                except Exception:
                    pass
                self._mm = None
            if self._file is not None:
                try:
                    self._file.close()
                except Exception:
                    pass
                self._file = None


class MicTapReader:
    """Read-only sample reader for the ClipMicAPO mic tap ring (mic_tap_ring.bin).

    The APO owns the samples and the write position; ClipMic only updates the
    reader_tick heartbeat at byte offset 32 so the APO can tell whether a live
    consumer is attached.
    """

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self._dir = data_dir or apo_setup.DATA_DIR
        self._path = self._dir / "mic_tap_ring.bin"
        self._file = None
        self._mm: Optional[mmap.mmap] = None
        self._read_pos = 0
        self._rate = RING_RATE
        self._lock = threading.RLock()

    def ensure_open(self) -> bool:
        with self._lock:
            if self._mm is not None:
                return True
            try:
                if not self._path.is_file() or self._path.stat().st_size != MIC_TAP_TOTAL_BYTES:
                    return False
                self._file = open(self._path, "r+b")
                self._mm = mmap.mmap(self._file.fileno(), MIC_TAP_TOTAL_BYTES, access=mmap.ACCESS_WRITE)
                hdr = struct.unpack_from(MIC_TAP_HEADER_FMT, self._mm, 0)
                magic, version, capacity = int(hdr[0]), int(hdr[1]), int(hdr[2])
                if magic != MIC_TAP_MAGIC or version != MIC_TAP_VERSION or capacity != MIC_TAP_CAPACITY:
                    self._mm.close()
                    self._mm = None
                    if self._file is not None:
                        self._file.close()
                        self._file = None
                    return False
                self._rate = int(hdr[3]) or RING_RATE
                # Start at the current write position so we never replay stale audio.
                self._read_pos = int(hdr[4])
                return True
            except (OSError, ValueError, struct.error) as exc:
                _log.debug("Could not open Mic Tap ring %s: %s", self._path, exc)
                self._close_handles()
                return False

    def _close_handles(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass
            self._file = None

    def heartbeat(self) -> None:
        with self._lock:
            if self._mm is None:
                return
            try:
                struct.pack_into("<Q", self._mm, MIC_TAP_READER_TICK_OFFSET, _tick64())
            except (struct.error, ValueError):
                pass

    def clear_heartbeat(self) -> None:
        with self._lock:
            if self._mm is None:
                return
            try:
                struct.pack_into("<Q", self._mm, MIC_TAP_READER_TICK_OFFSET, 0)
            except (struct.error, ValueError):
                pass

    def poll_samples(self, max_frames: int = 4800) -> tuple[np.ndarray, int]:
        empty = np.zeros(0, dtype=np.float32)
        with self._lock:
            if self._mm is None and not self.ensure_open():
                return empty, self._rate
            if self._mm is None:
                return empty, self._rate
            try:
                struct.pack_into("<Q", self._mm, MIC_TAP_READER_TICK_OFFSET, _tick64())
                hdr = struct.unpack_from(MIC_TAP_HEADER_FMT, self._mm, 0)
            except (struct.error, ValueError):
                return empty, self._rate
            self._rate = int(hdr[3]) or RING_RATE
            write_pos = int(hdr[4])
            # Writer restarted or we fell hopelessly behind: resync close to the write head.
            if write_pos < self._read_pos or write_pos - self._read_pos > MIC_TAP_CAPACITY // 2:
                self._read_pos = max(0, write_pos - min(int(max_frames), 960))
            available = write_pos - self._read_pos
            if available <= 0:
                return empty, self._rate
            n = min(available, int(max_frames), MIC_TAP_CAPACITY)
            if n <= 0:
                return empty, self._rate
            pos = self._read_pos % MIC_TAP_CAPACITY
            first = min(n, MIC_TAP_CAPACITY - pos)
            off = MIC_TAP_HEADER_BYTES + pos * 4
            out = np.empty(n, dtype=np.float32)
            chunk = np.frombuffer(bytes(self._mm[off:off + first * 4]), dtype="<f4")
            out[:first] = chunk
            if first < n:
                rem = n - first
                head = np.frombuffer(
                    bytes(self._mm[MIC_TAP_HEADER_BYTES:MIC_TAP_HEADER_BYTES + rem * 4]), dtype="<f4"
                )
                out[first:] = head
            self._read_pos += n
            return np.ascontiguousarray(out, dtype=np.float32), self._rate

    def close(self) -> None:
        with self._lock:
            if self._mm is not None:
                try:
                    struct.pack_into("<Q", self._mm, MIC_TAP_READER_TICK_OFFSET, 0)
                except Exception:
                    pass
            self._close_handles()
            self._read_pos = 0


def _default_wasapi_output_device() -> Optional[int]:
    """Return Windows WASAPI default output device index for low-latency speaker playback."""
    try:
        hostapis = sd.query_hostapis()
        for h in hostapis:
            if "WASAPI" in str(h.get("name", "")).upper():
                out_idx = h.get("default_output_device")
                if out_idx is not None and int(out_idx) >= 0:
                    return int(out_idx)
    except Exception:
        pass
    return None


def _close_stream_quietly(stream: sd.OutputStream) -> None:
    try:
        stream.close()
    except Exception:
        pass


def _to_48k_mono(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    arr = np.asarray(audio)
    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / 32768.0
    else:
        arr = arr.astype(np.float32, copy=False)
    mono = arr.mean(axis=1) if arr.ndim > 1 else arr
    if int(sample_rate) == RING_RATE or mono.size == 0:
        return np.ascontiguousarray(mono, dtype=np.float32)
    out_len = max(1, int(round(mono.size * (RING_RATE / float(sample_rate)))))
    x_old = np.linspace(0.0, 1.0, mono.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
    return np.interp(x_new, x_old, mono).astype(np.float32)


class MicInjector:
    """Audio playback & Windows Direct-Mic APO bridge (with safe speaker fallback)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._play_lock = threading.Lock()
        self._stream: Optional[sd.OutputStream] = None
        self._apo_thread: Optional[threading.Thread] = None
        self._playing = False
        self._play_gen = 0
        self._stop_event = threading.Event()
        self._on_done: Optional[Callable[[], None]] = None
        self._endpoint_guid: Optional[str] = None
        self._ring = DirectMicRing()
        self._status_cache: dict = apo_setup.get_status(None)

        # Unified Live Voice state (AI voice + soundboard clip overlay into DirectMicRing).
        self._live = False
        self._live_lock = threading.RLock()
        self._live_thread: Optional[threading.Thread] = None
        self._live_stop = threading.Event()
        self._live_monitor = False
        self._live_monitor_volume = 0.85
        self._live_buf_lock = threading.Lock()
        self._live_q: deque[np.ndarray] = deque()
        self._live_q_frames = 0
        self._live_primed = False
        self._live_last_sample = 0.0
        self._live_monitor_lock = threading.Lock()
        self._live_monitor_stream: Optional[sd.OutputStream] = None
        self._live_monitor_q: deque[np.ndarray] = deque()
        self._live_monitor_frames = 0
        self._live_monitor_primed = False
        self._clip_data: Optional[np.ndarray] = None
        self._clip_pos = 0
        self._clip_gain = 1.0
        self._clip_loop = False
        self._clip_done: Optional[Callable[[], None]] = None

    def set_target_endpoint(self, endpoint_guid: Optional[str]) -> None:
        self._endpoint_guid = endpoint_guid
        self.refresh_apo_status()

    def refresh_apo_status(self) -> dict:
        self._status_cache = apo_setup.get_status(self._endpoint_guid)
        if self._status_cache.get("active"):
            self._ring.ensure_open()
        return self._status_cache

    def ensure_ring_ready(self) -> bool:
        return bool(self._ring.ensure_open())

    def apo_status(self) -> dict:
        return dict(self._status_cache)

    @property
    def apo_installed(self) -> bool:
        return bool(self._status_cache.get("active", False))

    @property
    def is_playing(self) -> bool:
        return self._playing

    def status_label(self) -> str:
        return "Direct-Mic APO Active" if self.apo_installed else "Speaker Preview Mode (No APO)"

    def stop_all(self) -> bool:
        """Immediately abort active mic/monitor playback and soundboard clips.

        While Live Voice mixing is active the shared DirectMicRing is left under the
        live pacer's control (only the soundboard clip overlay / speaker preview are
        stopped). Returns True if playback was active when called, False if already idle.
        """
        live = self._live
        with self._lock:
            stream = self._stream
            apo_t = self._apo_thread
            was_playing = bool(
                self._playing
                or stream is not None
                or (apo_t is not None and apo_t.is_alive())
            )
            self._play_gen += 1
            old_stop = self._stop_event
            self._stop_event = threading.Event()
            self._stream = None
            self._apo_thread = None
            self._playing = False
            self._on_done = None
        self._clear_live_clip()
        old_stop.set()
        if not live:
            self._ring.flush_and_idle()
        if stream is not None:
            try:
                stream.abort()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        if not live:
            # Never call sd.stop() in live mode: it would also kill the Hear-Myself stream.
            try:
                sd.stop()
            except Exception:
                pass
        if apo_t is not None and apo_t is not threading.current_thread():
            apo_t.join(timeout=0.35)
        if not live:
            self._ring.flush_and_idle()
        return was_playing

    def stop(self) -> None:
        self.stop_all()

    def close(self) -> None:
        """Stop Live Voice, all playback, and release the shared Direct Mic ring buffer."""
        self.stop_live_voice()
        self.stop_all()
        self._ring.close()

    def play_wav(
        self,
        wav_path: str | Path,
        *,
        volume: float = 1.0,
        mic_volume: Optional[float] = None,
        send_to_mic: bool = False,
        monitor_enabled: bool = True,
        start_sec: float = 0.0,
        loop: bool = False,
        on_done: Optional[Callable[[], None]] = None,
    ) -> bool:
        data, sr = read_wav(wav_path)
        return self.play_array(
            data,
            sr,
            volume=volume,
            mic_volume=mic_volume,
            send_to_mic=send_to_mic,
            monitor_enabled=monitor_enabled,
            start_sec=start_sec,
            loop=loop,
            on_done=on_done,
        )

    def play_array(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        volume: float = 1.0,
        mic_volume: Optional[float] = None,
        send_to_mic: bool = False,
        monitor_enabled: bool = True,
        start_sec: float = 0.0,
        loop: bool = False,
        on_done: Optional[Callable[[], None]] = None,
    ) -> bool:
        call_done_immediately = False
        started = False
        with self._play_lock:
            self.stop()
            with self._lock:
                base_gen = self._play_gen
            sr = int(sample_rate)
            arr = np.asarray(audio)
            if arr.size == 0 or sr <= 0:
                call_done_immediately = True
            else:
                start_frame = int(round(max(0.0, float(start_sec)) * sr)) if start_sec > 0.0 else 0
                if start_frame >= len(arr):
                    call_done_immediately = True
                else:
                    fade_in = start_frame > 0
                    if start_frame > 0:
                        arr = arr[start_frame:]

                    live_clip = bool(send_to_mic and self.live_voice_active)
                    use_apo = bool(
                        send_to_mic
                        and not live_clip
                        and self.apo_installed
                        and self._ring.ensure_open()
                    )
                    play_speaker = bool(
                        monitor_enabled or (send_to_mic and not use_apo and not live_clip)
                    )
                    if not use_apo and not play_speaker and not live_clip:
                        call_done_immediately = True
                    else:
                        stop_evt = threading.Event()
                        aborted = False
                        with self._lock:
                            if self._play_gen != base_gen:
                                aborted = True
                            else:
                                self._play_gen += 1
                                gen = self._play_gen
                                self._stop_event = stop_evt
                                self._on_done = on_done
                        if not aborted:
                            started = True
                            pending = {
                                "count": (1 if use_apo else 0)
                                + (1 if play_speaker else 0)
                                + (1 if live_clip else 0)
                            }

                            def mark_done():
                                cb = None
                                with self._lock:
                                    if gen != self._play_gen or stop_evt.is_set():
                                        return
                                    pending["count"] -= 1
                                    if pending["count"] <= 0:
                                        self._playing = False
                                        cb = self._on_done
                                        self._on_done = None
                                if cb:
                                    try:
                                        cb()
                                    except Exception:
                                        pass

                            if use_apo:
                                mono_48k = _to_48k_mono(arr, sr)
                                if fade_in and mono_48k.size > 1:
                                    mono_48k = mono_48k.copy()
                                    fn = min(mono_48k.size, 120)
                                    mono_48k[:fn] *= np.linspace(0.0, 1.0, fn, dtype=np.float32)
                                apo_gain = float(np.clip(volume if mic_volume is None else mic_volume, 0.0, 2.0))
                                self._start_apo_stream(
                                    mono_48k, gain=apo_gain, loop=loop, gen=gen, stop_evt=stop_evt, on_done=mark_done
                                )

                            if live_clip:
                                # Feed the soundboard clip into the unified live mixer instead of a
                                # competing APO feed thread; the pacer mixes it with AI voice.
                                mono_48k = _to_48k_mono(arr, sr)
                                if fade_in and mono_48k.size > 1:
                                    mono_48k = mono_48k.copy()
                                    fn = min(mono_48k.size, 120)
                                    mono_48k[:fn] *= np.linspace(0.0, 1.0, fn, dtype=np.float32)
                                clip_gain = float(np.clip(volume if mic_volume is None else mic_volume, 0.0, 2.0))
                                self._set_live_clip(mono_48k, gain=clip_gain, loop=loop, on_done=mark_done)
                                with self._lock:
                                    if gen == self._play_gen:
                                        self._playing = True

                            if play_speaker:
                                self._start_speaker_stream(
                                    arr,
                                    sr,
                                    volume=float(np.clip(volume, 0.0, 2.0)),
                                    fade_in=fade_in,
                                    loop=loop,
                                    gen=gen,
                                    stop_evt=stop_evt,
                                    on_done=mark_done,
                                )

        if call_done_immediately and on_done:
            on_done()
        return started

    # ------------------------------------------------------------------
    # Unified Live Voice mixing (AI voice + soundboard overlay -> APO ring)
    # ------------------------------------------------------------------

    @property
    def live_voice_active(self) -> bool:
        return bool(self._live)

    def start_live_voice(self, monitor: bool = False, monitor_volume: float = 0.85) -> bool:
        """Enable unified Live Voice mixing into the Direct-Mic APO ring.

        If the APO is unavailable the call still succeeds when ``monitor`` is True so
        Hear-Myself preview can run standalone for testing.
        """
        monitor = bool(monitor)
        try:
            vol = float(monitor_volume)
        except (TypeError, ValueError):
            vol = 0.85
        vol = float(np.clip(vol, 0.0, 1.5))

        with self._live_lock:
            already = self._live
            self._live_monitor = monitor
            self._live_monitor_volume = vol
            if not already:
                self._live = True
                self._live_stop = threading.Event()
                stop_evt = self._live_stop
            else:
                stop_evt = self._live_stop

        if already:
            if monitor:
                self._open_live_monitor_stream()
            else:
                self._close_live_monitor_stream()
            return True

        ring_ok = False
        if self.apo_installed:
            try:
                ring_ok = bool(self._ring.ensure_open())
            except Exception:
                ring_ok = False
        if not ring_ok and not monitor:
            with self._live_lock:
                self._live = False
                self._live_monitor = False
            return False

        worker = threading.Thread(
            target=self._live_mix_loop,
            args=(stop_evt,),
            name="ClipMic-LiveVoice-Mix",
            daemon=True,
        )
        with self._live_lock:
            self._live_thread = worker
        worker.start()
        if monitor:
            self._open_live_monitor_stream()
        return True

    def push_live_voice_samples(self, mono_48k_f32: np.ndarray) -> None:
        """Queue 48 kHz mono AI voice samples for the live mixer (bounded, drop-oldest)."""
        arr = np.asarray(mono_48k_f32)
        if arr.size == 0:
            return
        mono = _to_48k_mono(arr, RING_RATE)
        if mono.size == 0:
            return
        mono = np.ascontiguousarray(mono, dtype=np.float32).copy()
        with self._live_buf_lock:
            self._live_q.append(mono)
            self._live_q_frames += int(mono.size)
            excess = self._live_q_frames - _LIVE_QUEUE_MAX_FRAMES
            while excess > 0 and self._live_q:
                head = self._live_q[0]
                if head.size <= excess:
                    self._live_q.popleft()
                    self._live_q_frames -= int(head.size)
                    excess -= int(head.size)
                else:
                    self._live_q[0] = head[excess:]
                    self._live_q_frames -= excess
                    excess = 0

    def set_live_monitor(self, enabled: bool, volume: Optional[float] = None) -> None:
        """Toggle or adjust the Hear-Myself monitor without interrupting mic injection."""
        enabled = bool(enabled)
        with self._live_lock:
            self._live_monitor = enabled
            if volume is not None:
                try:
                    vol = float(volume)
                except (TypeError, ValueError):
                    vol = self._live_monitor_volume
                self._live_monitor_volume = float(np.clip(vol, 0.0, 1.5))
            live = self._live
        if not enabled:
            self._close_live_monitor_stream()
        elif live:
            self._open_live_monitor_stream()

    def stop_live_voice(self) -> None:
        """Stop the live pacer/monitor and return the APO ring to zero-overhead idle."""
        with self._live_lock:
            was_live = self._live
            had_clip = self._clip_data is not None
            self._live = False
            self._live_monitor = False
            stop_evt = self._live_stop
            thread = self._live_thread
            self._live_thread = None
            self._live_stop = threading.Event()
        self._clear_live_clip()
        if stop_evt is not None:
            stop_evt.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=0.5)
        if had_clip:
            # The overlay + its speaker preview were owned by the live mixer; tear both down
            # so on_done/_playing never linger after Live Voice is switched off.
            self.stop_all()
        self._close_live_monitor_stream()
        with self._live_buf_lock:
            self._live_q.clear()
            self._live_q_frames = 0
            self._live_primed = False
            self._live_last_sample = 0.0
        if was_live:
            try:
                self._ring.set_idle()
            except Exception:
                pass

    def _set_live_clip(
        self,
        mono_48k: np.ndarray,
        *,
        gain: float,
        loop: bool,
        on_done: Optional[Callable[[], None]],
    ) -> None:
        data = np.ascontiguousarray(mono_48k, dtype=np.float32)
        with self._live_lock:
            self._clip_data = data
            self._clip_pos = 0
            self._clip_gain = float(gain)
            self._clip_loop = bool(loop)
            self._clip_done = on_done

    def _clear_live_clip(self) -> None:
        with self._live_lock:
            self._clip_data = None
            self._clip_pos = 0
            self._clip_loop = False
            self._clip_done = None

    def _take_live_clip_block(self, frames: int) -> tuple[Optional[np.ndarray], Optional[Callable[[], None]]]:
        with self._live_lock:
            data = self._clip_data
            done_cb: Optional[Callable[[], None]] = None
            if data is None or data.size == 0:
                return None, None
            total = int(data.size)
            gain = self._clip_gain
            if self._clip_loop:
                pos = self._clip_pos % total
                need = int(frames)
                parts: list[np.ndarray] = []
                while need > 0:
                    take = min(need, total - pos)
                    parts.append(data[pos:pos + take])
                    pos = (pos + take) % total
                    need -= take
                block = parts[0] if len(parts) == 1 else np.concatenate(parts)
                self._clip_pos = pos
                return (block * gain).astype(np.float32, copy=False), None
            pos = min(self._clip_pos, total)
            take = min(int(frames), total - pos)
            block = data[pos:pos + take]
            self._clip_pos = pos + take
            if self._clip_pos >= total:
                self._clip_data = None
                self._clip_loop = False
                done_cb = self._clip_done
                self._clip_done = None
            return (block * gain).astype(np.float32, copy=False), done_cb

    def _take_live_samples(self, frames: int) -> np.ndarray:
        out = np.zeros(frames, dtype=np.float32)
        filled = 0
        with self._live_buf_lock:
            if not self._live_primed:
                if self._live_q_frames < _LIVE_JITTER_PRIME_FRAMES:
                    return out
                self._live_primed = True
            while filled < frames and self._live_q:
                head = self._live_q[0]
                need = frames - filled
                if head.size <= need:
                    out[filled:filled + head.size] = head
                    filled += int(head.size)
                    self._live_q.popleft()
                    self._live_q_frames -= int(head.size)
                else:
                    out[filled:filled + need] = head[:need]
                    self._live_q[0] = head[need:]
                    self._live_q_frames -= need
                    filled += need
            if filled < frames:
                # Smooth 4 ms fade-out on underrun instead of a hard zero chop,
                # then re-prime the jitter cushion cleanly.
                last = float(out[filled - 1]) if filled > 0 else self._live_last_sample
                rem = frames - filled
                fade_n = min(rem, 192)
                if fade_n > 0 and abs(last) > 1e-5:
                    out[filled:filled + fade_n] = last * np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
                self._live_primed = False
                self._live_last_sample = 0.0
            else:
                self._live_last_sample = float(out[-1]) if frames > 0 else 0.0
        return out

    def _live_mix_loop(self, stop_evt: threading.Event) -> None:
        """10 ms real-time pacer: AI voice + soundboard overlay -> APO ring (+ monitor)."""
        # Request 1 ms Windows multimedia timer precision so stop_evt.wait(0.01)
        # doesn't quantize to 15.6 ms and starve the WASAPI output stream.
        timer_set = False
        try:
            if ctypes.windll.winmm.timeBeginPeriod(1) == 0:
                timer_set = True
        except Exception:
            timer_set = False
        t0 = time.perf_counter()
        blocks = 0
        ring_ok = False
        prefilled = False
        try:
            while not stop_evt.is_set():
                if self.apo_installed and (not ring_ok or blocks % 100 == 0):
                    try:
                        ring_ok = bool(self._ring.ensure_open())
                    except Exception:
                        ring_ok = False
                if ring_ok and not prefilled:
                    try:
                        # Pre-fill 50 ms lead silence so ClipMicAPO latches MODE_REPLACE on block 0.
                        self._ring.write_samples(
                            np.zeros(2400, dtype=np.float32),
                            enabled=1, mode=MODE_REPLACE, gain=1.0, mic_gain=0.0,
                        )
                        prefilled = True
                    except Exception:
                        ring_ok = False

                mixed = self._take_live_samples(_LIVE_CHUNK_FRAMES)
                clip_block, done_cb = self._take_live_clip_block(_LIVE_CHUNK_FRAMES)
                if clip_block is not None and clip_block.size > 0:
                    if clip_block.size == mixed.size:
                        mixed = mixed + clip_block
                    else:
                        mixed = mixed.copy()
                        mixed[:clip_block.size] += clip_block

                peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
                if peak > 0.98:
                    mixed = np.tanh(mixed).astype(np.float32)
                else:
                    mixed = np.clip(mixed, -1.0, 1.0).astype(np.float32, copy=False)

                if ring_ok:
                    try:
                        # MODE_REPLACE + mic_gain=0 => pure injected voice, no dry mic leak.
                        self._ring.write_samples(
                            mixed, enabled=1, mode=MODE_REPLACE, gain=1.0, mic_gain=0.0
                        )
                    except Exception as exc:
                        _log.debug("Live Voice ring write failed: %s", exc)
                        ring_ok = False

                with self._live_lock:
                    want_monitor = self._live_monitor
                    monitor_vol = self._live_monitor_volume
                if want_monitor:
                    try:
                        self._push_live_monitor(np.clip(mixed * monitor_vol, -1.0, 1.0))
                    except Exception:
                        pass

                if done_cb is not None:
                    try:
                        done_cb()
                    except Exception:
                        pass

                blocks += 1
                target = t0 + blocks * _LIVE_CHUNK_SECONDS
                wait = target - time.perf_counter()
                if wait > 0.001:
                    stop_evt.wait(min(wait, 0.05))
                elif wait < -0.25:
                    # Major stall: resync pacing instead of burst-filling the ring.
                    t0 = time.perf_counter() - blocks * _LIVE_CHUNK_SECONDS
        finally:
            if timer_set:
                try:
                    ctypes.windll.winmm.timeEndPeriod(1)
                except Exception:
                    pass

    def _push_live_monitor(self, block: np.ndarray) -> None:
        block = np.ascontiguousarray(block, dtype=np.float32)
        if block.size == 0:
            return
        with self._live_monitor_lock:
            if self._live_monitor_stream is None:
                return
            self._live_monitor_q.append(block)
            self._live_monitor_frames += int(block.size)
            excess = self._live_monitor_frames - _LIVE_MONITOR_MAX_FRAMES
            while excess > 0 and self._live_monitor_q:
                head = self._live_monitor_q[0]
                if head.size <= excess:
                    self._live_monitor_q.popleft()
                    self._live_monitor_frames -= int(head.size)
                    excess -= int(head.size)
                else:
                    self._live_monitor_q[0] = head[excess:]
                    self._live_monitor_frames -= excess
                    excess = 0

    def _open_live_monitor_stream(self) -> bool:
        with self._live_lock:
            if not self._live or not self._live_monitor:
                return False
        with self._live_monitor_lock:
            if self._live_monitor_stream is not None:
                return True
            self._live_monitor_primed = False

        def callback(outdata, frames, _time_info, _status):
            filled = 0
            with self._live_monitor_lock:
                if not self._live_monitor_primed:
                    if self._live_monitor_frames < _LIVE_MONITOR_PRIME_FRAMES:
                        outdata.fill(0)
                        return
                    self._live_monitor_primed = True
                while filled < frames and self._live_monitor_q:
                    head = self._live_monitor_q[0]
                    need = frames - filled
                    if head.size <= need:
                        outdata[filled:filled + head.size, 0] = head
                        filled += int(head.size)
                        self._live_monitor_q.popleft()
                        self._live_monitor_frames -= int(head.size)
                    else:
                        outdata[filled:filled + need, 0] = head[:need]
                        self._live_monitor_q[0] = head[need:]
                        self._live_monitor_frames -= need
                        filled += need
                if filled < frames:
                    outdata[filled:].fill(0)
                    self._live_monitor_primed = False

        stream: Optional[sd.OutputStream] = None
        try:
            wasapi_out = _default_wasapi_output_device()
            extra = None
            if wasapi_out is not None and hasattr(sd, "WasapiSettings"):
                try:
                    extra = sd.WasapiSettings(auto_convert=True)
                except Exception:
                    extra = None
            if wasapi_out is not None:
                try:
                    stream = sd.OutputStream(
                        device=wasapi_out,
                        samplerate=RING_RATE,
                        channels=1,
                        dtype="float32",
                        latency="low",
                        extra_settings=extra,
                        callback=callback,
                    )
                except Exception as exc:
                    _log.debug("WASAPI live monitor open failed, falling back: %s", exc)
                    stream = None
            if stream is None:
                stream = sd.OutputStream(
                    samplerate=RING_RATE,
                    channels=1,
                    dtype="float32",
                    latency="low",
                    callback=callback,
                )
        except Exception as exc:
            _log.warning("Hear-Myself monitor playback failed: %s", exc)
            return False

        stale: Optional[sd.OutputStream] = None
        with self._live_monitor_lock:
            if self._live_monitor_stream is not None:
                stale = stream
            else:
                self._live_monitor_stream = stream
        if stale is not None:
            try:
                stale.close()
            except Exception:
                pass
            return True
        try:
            stream.start()
            return True
        except Exception as exc:
            with self._live_monitor_lock:
                if self._live_monitor_stream is stream:
                    self._live_monitor_stream = None
            try:
                stream.close()
            except Exception:
                pass
            _log.warning("Hear-Myself monitor start failed: %s", exc)
            return False

    def _close_live_monitor_stream(self) -> None:
        with self._live_monitor_lock:
            stream = self._live_monitor_stream
            self._live_monitor_stream = None
            self._live_monitor_q.clear()
            self._live_monitor_frames = 0
        if stream is not None:
            try:
                stream.abort()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _start_apo_stream(
        self,
        mono_48k: np.ndarray,
        *,
        gain: float,
        loop: bool = False,
        gen: int,
        stop_evt: threading.Event,
        on_done: Callable[[], None],
    ) -> None:
        holder: dict[str, Optional[threading.Thread]] = {"t": None}

        def worker():
            try:
                chunk = 480  # 10 ms at 48 kHz
                lead_frames = 2400  # 50 ms pre-fill so APO starts immediately on 10ms or 20ms engines
                pos = 0
                total = int(mono_48k.size)
                t0 = time.perf_counter()
                written = 0

                def next_slice(count: int) -> np.ndarray:
                    nonlocal pos
                    if not loop:
                        end = min(total, pos + count)
                        out = mono_48k[pos:end]
                        pos = end
                        return out
                    if pos + count <= total:
                        out = mono_48k[pos:pos + count]
                        pos = (pos + count) % total
                        return out
                    parts = []
                    rem = count
                    while rem > 0:
                        take = min(rem, total - pos)
                        parts.append(mono_48k[pos:pos + take])
                        pos = (pos + take) % total
                        rem -= take
                    return np.concatenate(parts)

                first = (lead_frames if loop else min(total, lead_frames)) if total > 0 else 0
                if first > 0 and not stop_evt.is_set():
                    blk = next_slice(first)
                    self._ring.write_samples(blk, enabled=1, gain=gain)
                    written = int(blk.size)

                while total > 0 and (loop or pos < total) and not stop_evt.is_set():
                    target_t = t0 + max(0.0, (written - lead_frames) / float(RING_RATE))
                    wait = target_t - time.perf_counter()
                    if wait > 0.001:
                        stop_evt.wait(min(wait, 0.015))
                        if stop_evt.is_set():
                            break
                    blk = next_slice(chunk)
                    if blk.size == 0:
                        break
                    self._ring.write_samples(blk, enabled=1, gain=gain)
                    written += int(blk.size)

                if not stop_evt.is_set():
                    # Flush 30 ms tail silence so APO plays the end cleanly & fades out
                    self._ring.write_samples(np.zeros(lead_frames, dtype=np.float32), enabled=1, gain=gain)
                    stop_evt.wait(0.035)
            finally:
                with self._lock:
                    is_current = gen == self._play_gen
                    if self._apo_thread is holder["t"]:
                        self._apo_thread = None
                if is_current:
                    self._ring.set_idle()
                on_done()

        t = threading.Thread(target=worker, name="ClipMic-APO-Feed", daemon=True)
        holder["t"] = t
        with self._lock:
            if gen != self._play_gen or stop_evt.is_set():
                return
            self._apo_thread = t
            self._playing = True
        t.start()

    def _start_speaker_stream(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        volume: float,
        fade_in: bool = False,
        loop: bool = False,
        gen: int,
        stop_evt: threading.Event,
        on_done: Callable[[], None],
    ) -> None:
        arr = np.asarray(audio)
        if np.issubdtype(arr.dtype, np.integer):
            arr = arr.astype(np.float32) / 32768.0
        else:
            arr = arr.astype(np.float32, copy=True)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[1] > 2:
            arr = arr[:, :2].copy()
        if volume != 1.0:
            arr = np.clip(arr * volume, -1.0, 1.0)
        if fade_in and len(arr) > 1:
            fade_n = min(len(arr), max(1, int(round(sample_rate * 0.0025))))
            ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)[:, None]
            arr[:fade_n] *= ramp

        state = {"pos": 0}
        total = len(arr)
        channels = arr.shape[1]
        holder: dict[str, Optional[sd.OutputStream]] = {"stream": None}

        def callback(outdata, frames, _time, _status):
            if stop_evt.is_set():
                outdata.fill(0)
                raise sd.CallbackStop()
            if loop:
                if total <= 0:
                    outdata.fill(0)
                    raise sd.CallbackStop()
                written = 0
                pos = state["pos"]
                while written < frames:
                    take = min(frames - written, total - pos)
                    outdata[written:written + take] = arr[pos:pos + take]
                    written += take
                    pos = (pos + take) % total
                state["pos"] = pos
                return
            pos = state["pos"]
            rem = total - pos
            if rem <= 0:
                outdata.fill(0)
                raise sd.CallbackStop()
            take = min(frames, rem)
            outdata[:take] = arr[pos:pos + take]
            if take < frames:
                outdata[take:].fill(0)
            state["pos"] = pos + take
            if state["pos"] >= total:
                raise sd.CallbackStop()

        def finished():
            my_stream = holder["stream"]
            should_close = False
            with self._lock:
                if self._stream is my_stream:
                    self._stream = None
                    should_close = True
            on_done()
            # Never call Pa_CloseStream inside PortAudio's finished_callback; close off-thread.
            if should_close and my_stream is not None:
                threading.Thread(
                    target=_close_stream_quietly,
                    args=(my_stream,),
                    name="ClipMic-StreamClose",
                    daemon=True,
                ).start()

        def _open_output_stream() -> sd.OutputStream:
            wasapi_out = _default_wasapi_output_device()
            if wasapi_out is not None:
                extra = None
                if hasattr(sd, "WasapiSettings"):
                    try:
                        extra = sd.WasapiSettings(auto_convert=True)
                    except Exception:
                        extra = None
                try:
                    return sd.OutputStream(
                        device=wasapi_out,
                        samplerate=sample_rate,
                        channels=channels,
                        dtype="float32",
                        latency="low",
                        extra_settings=extra,
                        callback=callback,
                        finished_callback=finished,
                    )
                except Exception as exc:
                    _log.debug("WASAPI output open failed (%d Hz, %dch), falling back: %s", sample_rate, channels, exc)
            return sd.OutputStream(
                samplerate=sample_rate,
                channels=channels,
                dtype="float32",
                latency="low",
                callback=callback,
                finished_callback=finished,
            )

        try:
            stream = _open_output_stream()
            holder["stream"] = stream
            with self._lock:
                if gen != self._play_gen or stop_evt.is_set():
                    try:
                        stream.close()
                    except Exception:
                        pass
                    return
                self._stream = stream
                self._playing = True
            stream.start()
        except Exception as exc:
            _log.warning("Speaker preview playback failed (%d Hz, %dch): %s", sample_rate, channels, exc)
            on_done()
