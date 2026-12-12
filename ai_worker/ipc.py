"""Cross-process shared-memory audio ring for ClipMic Live AI Voice.

This module is the *only* part of the AI worker package that is imported by the
main ClipMic process, so it must depend on nothing but the Python standard
library and NumPy.  Both the GUI process (``ai_voice_client.py``) and the
isolated AI worker process (``ai_worker/worker.py``) memory-map the same two
files:

    ipc_in.bin   raw 48 kHz mono float32 microphone audio  (GUI -> worker)
    ipc_out.bin  converted 48 kHz mono float32 voice audio (worker -> GUI)

Layout (little endian)::

    [ 4096 byte header ][ capacity * float32 samples ]

Header (``IPC_HEADER_FMT`` = ``<IIIIQQQQ``, 48 bytes)::

    magic, version, capacity, rate, write_pos, read_pos, writer_tick, reader_tick

``write_pos``/``read_pos`` are absolute 64-bit frame counters (never wrapped).
The ring is a classic SPSC overwrite buffer: if the reader falls behind the
writer simply keeps writing and the reader resynchronises to the newest
``capacity`` frames (dropping the oldest audio, which is exactly what a live
voice changer wants).  A writer restart (position moving backwards) is also
detected and handled on the reader side.
"""

from __future__ import annotations

import mmap
import struct
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

IPC_RING_MAGIC = 0x434D4149  # "CMAI"
IPC_RING_VERSION = 1
IPC_HEADER_BYTES = 4096
IPC_CAPACITY = 65536  # power of two, ~1.36 s at 48 kHz mono float32
IPC_TOTAL_BYTES = IPC_HEADER_BYTES + IPC_CAPACITY * 4
IPC_HEADER_FMT = "<IIIIQQQQ"  # 48 bytes
IPC_HEADER_SIZE = struct.calcsize(IPC_HEADER_FMT)  # 48

_HEADER = struct.Struct(IPC_HEADER_FMT)
_SAMPLE_BYTES = 4
_DEFAULT_RATE = 48000


def _now_ms() -> int:
    """System-wide monotonic milliseconds shared by all processes on Windows."""
    return int(time.monotonic() * 1000.0)


class SharedAudioRing:
    """A single-writer / single-reader memory-mapped ring of float32 samples.

    The same object can be used either as the writer or as the reader of one
    direction; ClipMic uses one instance per direction.  All public methods are
    thread safe.
    """

    def __init__(self, path: Path, create: bool = False, rate: int = 48000) -> None:
        self.path = Path(path)
        self.rate = int(rate) if int(rate or 0) > 0 else _DEFAULT_RATE
        self._capacity = IPC_CAPACITY
        self._lock = threading.RLock()
        self._file = None
        self._mm: Optional[mmap.mmap] = None
        self._write_pos = 0
        self._read_pos = 0
        self._open(create=bool(create))

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def _open(self, create: bool) -> None:
        path = self.path
        exists = False
        try:
            exists = path.is_file() and path.stat().st_size == IPC_TOTAL_BYTES
        except OSError:
            exists = False

        if not exists:
            if not create:
                raise FileNotFoundError(f"Shared audio ring does not exist: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            # Create (or recreate) the backing file with exactly the right size.
            with open(path, "w+b") as fp:
                fp.truncate(IPC_TOTAL_BYTES)
            exists = False

        self._file = open(path, "r+b")
        self._mm = mmap.mmap(self._file.fileno(), IPC_TOTAL_BYTES, access=mmap.ACCESS_WRITE)

        if not exists:
            self._init_header()
            return

        try:
            magic, version, capacity, rate = _HEADER.unpack_from(self._mm, 0)[:4]
        except struct.error:
            magic = 0
            version = 0
            capacity = 0
            rate = 0

        if magic != IPC_RING_MAGIC or version != IPC_RING_VERSION or capacity != IPC_CAPACITY:
            if create:
                self._init_header()
                return
            self._close_handles()
            raise OSError(f"Invalid shared audio ring header: {path}")

        if int(rate or 0) > 0:
            self.rate = int(rate)
        with self._lock:
            hdr = _HEADER.unpack_from(self._mm, 0)
            self._write_pos = int(hdr[4])
            self._read_pos = int(hdr[5])

    def _init_header(self) -> None:
        assert self._mm is not None
        self._mm[:IPC_HEADER_BYTES] = b"\x00" * IPC_HEADER_BYTES
        self._write_pos = 0
        self._read_pos = 0
        self._pack_header(write_pos=0, read_pos=0, writer_tick=0, reader_tick=0)

    def _pack_header(
        self,
        *,
        write_pos: int,
        read_pos: int,
        writer_tick: int,
        reader_tick: int,
    ) -> None:
        if self._mm is None:
            return
        try:
            _HEADER.pack_into(
                self._mm,
                0,
                IPC_RING_MAGIC,
                IPC_RING_VERSION,
                self._capacity,
                int(self.rate),
                int(write_pos),
                int(read_pos),
                int(writer_tick),
                int(reader_tick),
            )
        except (struct.error, ValueError, BufferError):
            pass

    def _read_header(self) -> Tuple[int, int, int, int, int, int, int, int]:
        if self._mm is None:
            return (0, 0, self._capacity, self.rate, 0, 0, 0, 0)
        try:
            return _HEADER.unpack_from(self._mm, 0)
        except (struct.error, ValueError, BufferError):
            return (
                IPC_RING_MAGIC,
                IPC_RING_VERSION,
                self._capacity,
                self.rate,
                self._write_pos,
                self._read_pos,
                0,
                0,
            )

    # ------------------------------------------------------------------
    # writer
    # ------------------------------------------------------------------
    def write(self, mono_f32: np.ndarray, rate: Optional[int] = None) -> int:
        """Append mono float32 frames, returning the number of frames written."""
        arr = np.asarray(mono_f32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return 0
        if rate is not None and int(rate) > 0 and int(rate) != self.rate:
            arr = _resample_linear(arr, int(rate), self.rate)
        if arr.size == 0:
            return 0

        with self._lock:
            if self._mm is None:
                return 0
            cap = self._capacity
            # Keep the newest frames when an oversized block arrives.
            if arr.size > cap:
                arr = arr[-cap:]
            n = int(arr.size)

            try:
                hdr = _HEADER.unpack_from(self._mm, 0)
                header_write = int(hdr[4])
                header_read = int(hdr[5])
                writer_tick = int(hdr[6])
                reader_tick = int(hdr[7])
            except (struct.error, ValueError, BufferError):
                header_write = self._write_pos
                header_read = self._read_pos
                writer_tick = 0
                reader_tick = 0

            # If another writer restarted behind our position, resync forward so
            # we never move the stream backwards under the reader.
            write_pos = max(self._write_pos, header_write)
            pos = write_pos % cap
            first = min(n, cap - pos)
            off = IPC_HEADER_BYTES + pos * _SAMPLE_BYTES
            try:
                self._mm[off: off + first * _SAMPLE_BYTES] = arr[:first].tobytes()
                if first < n:
                    rem = n - first
                    self._mm[IPC_HEADER_BYTES: IPC_HEADER_BYTES + rem * _SAMPLE_BYTES] = (
                        arr[first:].tobytes()
                    )
            except (ValueError, BufferError, OSError):
                return 0

            write_pos += n
            self._write_pos = write_pos
            # The reader owns read_pos; re-read it so our header update cannot
            # move a concurrent reader backwards.
            try:
                header_read = int(_HEADER.unpack_from(self._mm, 0)[5])
            except (struct.error, ValueError, BufferError):
                pass
            self._pack_header(
                write_pos=write_pos,
                read_pos=header_read,
                writer_tick=_now_ms(),
                reader_tick=reader_tick,
            )
            return n

    # ------------------------------------------------------------------
    # reader
    # ------------------------------------------------------------------
    def read(self, max_frames: int = 4800) -> Tuple[np.ndarray, int]:
        """Read up to ``max_frames`` frames as ``(mono_float32, rate)``."""
        empty = np.zeros(0, dtype=np.float32)
        limit = int(max_frames)
        if limit <= 0:
            return empty, self.rate

        with self._lock:
            if self._mm is None:
                return empty, self.rate
            try:
                hdr = _HEADER.unpack_from(self._mm, 0)
            except (struct.error, ValueError, BufferError):
                return empty, self.rate

            magic = int(hdr[0])
            if magic != IPC_RING_MAGIC:
                return empty, self.rate

            cap = self._capacity
            write_pos = int(hdr[4])
            read_pos = self._read_pos
            writer_tick = int(hdr[6])

            if write_pos < read_pos:
                # Writer restarted (positions reset): jump to the new head.
                read_pos = write_pos
            available = write_pos - read_pos
            if available <= 0:
                self._read_pos = read_pos
                return empty, self.rate
            if available > cap:
                # Reader overrun: drop the oldest audio and follow the head.
                read_pos = write_pos - cap
                available = cap

            n = min(available, limit, cap)
            if n <= 0:
                self._read_pos = read_pos
                return empty, self.rate

            pos = read_pos % cap
            first = min(n, cap - pos)
            off = IPC_HEADER_BYTES + pos * _SAMPLE_BYTES
            try:
                chunk = np.frombuffer(
                    bytes(self._mm[off: off + first * _SAMPLE_BYTES]), dtype="<f4"
                )
                out = np.empty(n, dtype=np.float32)
                out[:first] = chunk
                if first < n:
                    rem = n - first
                    head = np.frombuffer(
                        bytes(
                            self._mm[
                                IPC_HEADER_BYTES: IPC_HEADER_BYTES + rem * _SAMPLE_BYTES
                            ]
                        ),
                        dtype="<f4",
                    )
                    out[first:] = head
            except (ValueError, BufferError, OSError):
                return empty, self.rate

            read_pos += n
            self._read_pos = read_pos
            self._pack_header(
                write_pos=write_pos,
                read_pos=read_pos,
                writer_tick=writer_tick,
                reader_tick=_now_ms(),
            )
            return np.ascontiguousarray(out, dtype=np.float32), self.rate

    # ------------------------------------------------------------------
    # utilities
    # ------------------------------------------------------------------
    def available(self) -> int:
        """Frames currently queued between the write head and the read head."""
        with self._lock:
            if self._mm is None:
                return 0
            try:
                hdr = _HEADER.unpack_from(self._mm, 0)
            except (struct.error, ValueError, BufferError):
                return 0
            write_pos = int(hdr[4])
            read_pos = max(int(hdr[5]), self._read_pos)
            return int(np.clip(write_pos - read_pos, 0, self._capacity))

    def reset(self) -> None:
        """Drop all queued audio and restart both positions at zero."""
        with self._lock:
            if self._mm is None:
                return
            self._write_pos = 0
            self._read_pos = 0
            self._pack_header(
                write_pos=0,
                read_pos=0,
                writer_tick=_now_ms(),
                reader_tick=_now_ms(),
            )

    def close(self) -> None:
        """Close the memory map and file handles (safe to call repeatedly)."""
        with self._lock:
            self._close_handles()

    def _close_handles(self) -> None:
        mm = self._mm
        self._mm = None
        if mm is not None:
            try:
                mm.close()
            except (BufferError, ValueError, OSError):
                pass
        fp = self._file
        self._file = None
        if fp is not None:
            try:
                fp.close()
            except OSError:
                pass

    def __del__(self):  # pragma: no cover - best effort cleanup
        try:
            self.close()
        except Exception:
            pass


def _resample_linear(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Cheap linear resampler used only when the caller supplies a foreign rate."""
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    if arr.size == 0 or src_sr <= 0 or dst_sr <= 0 or src_sr == dst_sr:
        return arr
    out_len = max(1, int(round(arr.size * (dst_sr / float(src_sr)))))
    x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, out_len, endpoint=False, dtype=np.float64)
    return np.interp(x_new, x_old, arr).astype(np.float32)
