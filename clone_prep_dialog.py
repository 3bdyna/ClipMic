"""ClipMic AI voice-clone *source preparation* dialog.

The Live Voice AI clone needs a short, clean **5-20 second** monophonic sample.
This module gives the user one focused window to:

* decode any audio/video file into a temporary 22050 Hz mono WAV (FFmpeg),
* trim the usable ``[start_s, end_s]`` window on an OLED-style waveform,
* mark noisy parts ("Mute Part") and optionally cut those gaps out entirely,
* preview the exact result that the clone engine will hear,
* and hand a cleaned WAV back to the caller.

Design notes
------------
The module is intentionally split in two halves:

* **Pure NumPy helpers** (:func:`merge_mute_regions`,
  :func:`compute_effective_duration_s`, :func:`render_clone_audio`) — fully
  deterministic and testable without a ``QApplication``.
* **Qt widgets** (:class:`CloneWaveformWidget`, :class:`ClonePrepDialog`) — a
  self-contained dialog that imports the shared theme from :mod:`ui` lazily to
  avoid a circular import at startup.
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

import effects
import i18n
import paths

_log = logging.getLogger("clipmic.clone_prep_dialog")

#: Decode target — small, fast, and exactly what the clone trainer consumes.
_TARGET_SR = 22050

#: A clone sample shorter than this is rejected (too little speech to learn from).
_MIN_KEEP_S = 3.0
#: Longer than this just wastes training time and tends to over-fit background noise.
_MAX_KEEP_S = 25.0
#: Ideal window advertised by the badge.
_IDEAL_MIN_S = 5.0
_IDEAL_MAX_S = 20.0
#: Initial trim window when a (usually long) source file is decoded.
_INITIAL_TRIM_S = 15.0

_GREEN = "#65d692"
_AMBER = "#fbbf24"
_RED = "#ef4444"
_TEXT = "#f2f3f5"
_MUTED = "#848a94"
_MONO_FONT = '"IBM Plex Mono", "Cascadia Mono", Consolas, monospace'

# Workers whose FFmpeg call outlived the dialog's short shutdown wait. They keep
# themselves alive here until their thread finishes, then delete themselves.
_ORPHAN_WORKERS: list[QThread] = []


# --------------------------------------------------------------------------------------
# Pure NumPy helpers (no Qt, no FFmpeg — deterministic and unit-testable)
# --------------------------------------------------------------------------------------
def _as_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Return contiguous 1D ``float32`` mono samples (channels are averaged)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1) if arr.shape[1] > 0 else np.zeros(arr.shape[0], dtype=np.float32)
    return np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)


def _fade_curve(n: int, *, rising: bool) -> np.ndarray:
    """Raised-cosine ramp of ``n`` samples (0..1 rising, 1..0 falling)."""
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = np.linspace(0.0, 1.0, int(n), endpoint=True, dtype=np.float32)
    ramp = 0.5 - 0.5 * np.cos(np.pi * t)
    return np.ascontiguousarray(ramp if rising else ramp[::-1], dtype=np.float32)


def _apply_edge_fades(audio: np.ndarray, sample_rate: int, fade_ms: float) -> np.ndarray:
    """Short symmetric fade-in/fade-out so the clip never starts or ends on a step."""
    if audio.size == 0 or sample_rate <= 0:
        return audio
    n = min(int(round(max(0.0, float(fade_ms)) * sample_rate / 1000.0)), audio.size // 2)
    if n <= 0:
        return audio
    audio[:n] *= _fade_curve(n, rising=True)
    audio[-n:] *= _fade_curve(n, rising=False)
    return audio


def _join_with_crossfade(prev: np.ndarray, nxt: np.ndarray, max_fade: int) -> np.ndarray:
    """Concatenate two kept chunks with a click-free raised-cosine crossfade."""
    n = int(min(max(0, max_fade), len(prev) // 3, len(nxt) // 3))
    if n <= 0:
        return np.concatenate([prev, nxt])
    up = _fade_curve(n, rising=True)
    blend = prev[-n:] * up[::-1] + nxt[:n] * up
    return np.concatenate([prev[:-n], blend, nxt[n:]])


def merge_mute_regions(
    regions: list[tuple[float, float]], start_s: float, end_s: float
) -> list[tuple[float, float]]:
    """Clamp, sort, and merge ``(a, b)`` mute spans inside ``[start_s, end_s]``.

    Zero/negative spans are dropped and spans that touch (within ``1e-4`` s) are
    merged, so the caller always gets disjoint, ordered regions.
    """
    lo = float(start_s)
    hi = float(end_s)
    if hi < lo:
        lo, hi = hi, lo

    spans: list[tuple[float, float]] = []
    for region in regions or ():
        try:
            a = float(region[0])
            b = float(region[1])
        except (TypeError, ValueError, IndexError):
            continue
        a = max(lo, min(hi, a))
        b = max(lo, min(hi, b))
        if b < a:
            a, b = b, a
        if b - a <= 0.0:
            continue
        spans.append((a, b))

    if not spans:
        return []

    spans.sort(key=lambda span: (span[0], span[1]))
    merged: list[tuple[float, float]] = [spans[0]]
    for a, b in spans[1:]:
        last_a, last_b = merged[-1]
        if a <= last_b + 1e-4:
            merged[-1] = (last_a, max(last_b, b))
        else:
            merged.append((a, b))
    return merged


def compute_effective_duration_s(
    start_s: float,
    end_s: float,
    mute_regions: list[tuple[float, float]],
    *,
    remove_muted: bool = True,
) -> float:
    """Duration of the audio the clone engine would actually receive, in seconds."""
    span = max(0.0, float(end_s) - float(start_s))
    if not remove_muted:
        return span
    removed = sum(b - a for a, b in merge_mute_regions(mute_regions, start_s, end_s))
    return max(0.0, span - removed)


def _kept_spans(
    start_s: float, end_s: float, merged: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Unmuted ``(a, b)`` sub-spans of ``[start_s, end_s]`` after removing ``merged``."""
    spans: list[tuple[float, float]] = []
    cursor = float(start_s)
    for a, b in merged:
        if a > cursor:
            spans.append((cursor, a))
        cursor = max(cursor, b)
    if float(end_s) > cursor:
        spans.append((cursor, float(end_s)))
    return spans


def _elapsed_to_source(elapsed: float, spans: list[tuple[float, float]]) -> Optional[float]:
    """Map a playback position (seconds into the rendered preview) back to source time."""
    remaining = max(0.0, float(elapsed))
    for a, b in spans:
        length = b - a
        if remaining <= length:
            return a + remaining
        remaining -= length
    return spans[-1][1] if spans else None


def _source_to_elapsed(sec: float, spans: list[tuple[float, float]]) -> float:
    """Map a source time onto the rendered preview timeline (0.0 when outside)."""
    target = float(sec)
    elapsed = 0.0
    for a, b in spans:
        if target < a:
            return elapsed
        if target <= b:
            return elapsed + (target - a)
        elapsed += b - a
    return elapsed


def render_clone_audio(
    audio: np.ndarray,
    sample_rate: int,
    start_s: float,
    end_s: float,
    mute_regions: list[tuple[float, float]],
    *,
    remove_muted: bool = True,
    fade_ms: float = 15.0,
) -> np.ndarray:
    """Slice ``[start_s, end_s]`` of ``audio`` and apply the mute plan.

    ``remove_muted=True`` cuts the muted spans out and seamless-crossfades the
    remaining chunks (plus a short fade at both ends). ``remove_muted=False``
    keeps the timeline intact and silences the muted spans with smooth ramps so
    the result never clicks. Always returns contiguous 1D ``float32`` audio.
    """
    mono = _as_mono_float32(audio)
    sr = int(sample_rate) if sample_rate and int(sample_rate) > 0 else _TARGET_SR
    total_s = mono.size / float(sr) if mono.size else 0.0

    lo = max(0.0, float(start_s))
    hi = min(total_s, float(end_s))
    if hi <= lo or mono.size == 0:
        return np.zeros(0, dtype=np.float32)

    i0 = int(round(lo * sr))
    i1 = int(round(hi * sr))
    i0 = max(0, min(i0, mono.size))
    i1 = max(i0, min(i1, mono.size))
    sliced = np.array(mono[i0:i1], dtype=np.float32, copy=True)
    if sliced.size == 0:
        return np.zeros(0, dtype=np.float32)

    merged = merge_mute_regions(mute_regions, lo, hi)
    fade_samples = int(round(max(0.0, float(fade_ms)) * sr / 1000.0))

    if not remove_muted:
        out = sliced
        for a, b in merged:
            sa = max(0, min(int(round((a - lo) * sr)), out.size))
            sb = max(sa, min(int(round((b - lo) * sr)), out.size))
            out[sa:sb] = 0.0
            ramp_out = min(fade_samples, sa, max(0, sb - sa))
            if ramp_out > 0:
                out[sa - ramp_out : sa] *= _fade_curve(ramp_out, rising=False)
            ramp_in = min(fade_samples, out.size - sb, max(0, sb - sa))
            if ramp_in > 0:
                out[sb : sb + ramp_in] *= _fade_curve(ramp_in, rising=True)
        return np.ascontiguousarray(out, dtype=np.float32)

    chunks: list[np.ndarray] = []
    for a, b in _kept_spans(lo, hi, merged):
        sa = max(0, min(int(round((a - lo) * sr)), sliced.size))
        sb = max(sa, min(int(round((b - lo) * sr)), sliced.size))
        if sb > sa:
            chunks.append(sliced[sa:sb])
    if not chunks:
        return np.zeros(0, dtype=np.float32)

    out = chunks[0]
    for nxt in chunks[1:]:
        out = _join_with_crossfade(out, nxt, fade_samples)

    out = np.ascontiguousarray(out, dtype=np.float32)
    _apply_edge_fades(out, sr, min(5.0, max(0.0, float(fade_ms))))
    return out


# --------------------------------------------------------------------------------------
# Background media decode (FFmpeg in a worker thread, never on the GUI thread)
# --------------------------------------------------------------------------------------
class _MediaDecodeWorker(QThread):
    """Decode any supported media file into a 22050 Hz mono WAV plus waveform peaks."""

    decoded = Signal(object, int, object, str)  # (audio_mono_f32, sr, peaks, error)

    def __init__(self, src_path: Path, out_wav: Path, parent=None) -> None:
        super().__init__(parent)
        self._src = Path(src_path)
        self._out_wav = Path(out_wav)

    def run(self) -> None:  # noqa: D102 - Qt entry point
        try:
            effects.decode_audio_to_wav(
                self._src, self._out_wav, sample_rate=_TARGET_SR, channels=1
            )
            audio, sr = effects.read_wav(self._out_wav)
            audio = _as_mono_float32(audio)
            peaks = effects.compute_waveform_peaks(audio, bins=280)
            self.decoded.emit(audio, int(sr), peaks, "")
        except Exception as exc:  # noqa: BLE001 - reported to the UI as text
            _log.warning("Clone prep decode failed for %s: %s", self._src, exc)
            self.decoded.emit(None, 0, None, str(exc))


# --------------------------------------------------------------------------------------
# Interactive OLED waveform (trim handles + mute overlays + pending selection)
# --------------------------------------------------------------------------------------
class CloneWaveformWidget(QWidget):
    """Waveform editor: trim handles, drag-to-mark mute selection, and mute overlays."""

    range_changed = Signal(float, float)
    selection_changed = Signal(float, float)
    mutes_changed = Signal()
    clicked_seek = Signal(float)

    _BG_COLOR = QColor("#141618")
    _BORDER_PEN = QPen(QColor("#191b1e"), 1)
    _BASE_PEN = QPen(QColor("#25272b"), 1)
    _BAR_DIM = QColor("#3a3e45")
    _BAR_LIT = QColor("#f2f3f5")
    _SEL_FILL = QColor(101, 214, 146, 20)
    _START_COLOR = QColor("#65d692")
    _END_COLOR = QColor("#ff6229")
    _START_PEN = QPen(_START_COLOR, 2)
    _END_PEN = QPen(_END_COLOR, 2)
    _PLAYHEAD_COLOR = QColor("#ff8659")
    _PLAYHEAD_PEN = QPen(_PLAYHEAD_COLOR, 2)
    _MUTE_FILL = QColor(239, 68, 68, 85)
    _MUTE_HATCH_COLOR = QColor(248, 113, 113, 110)
    _MUTE_BORDER = QColor("#ef4444")
    _PENDING_FILL = QColor(251, 191, 36, 70)
    _PENDING_BORDER = QColor("#fbbf24")

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        # The time axis is always left-to-right, even in Arabic (RTL) layouts.
        self.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.setMinimumHeight(132)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._pad_x = 14
        self._peaks = np.zeros(280, dtype=np.float32)
        self._duration = 0.0
        self._start_s = 0.0
        self._end_s = 0.0
        self._playhead_s: Optional[float] = None
        self._mutes: list[tuple[float, float]] = []
        self._mute_history: list[list[tuple[float, float]]] = []
        self._mark_a: Optional[float] = None
        self._mark_b: Optional[float] = None
        self._dragging: Optional[str] = None
        self._press_x = 0.0
        self._select_moved = False
        self._cache_dim: Optional[QPixmap] = None
        self._cache_lit: Optional[QPixmap] = None
        self._cache_key: Optional[tuple[int, int, int]] = None

    # -- public API ---------------------------------------------------------------
    def set_audio(self, peaks, duration_s: float) -> None:
        arr = np.asarray(peaks if peaks is not None else [], dtype=np.float32).reshape(-1)
        if arr.size == 0:
            arr = np.zeros(280, dtype=np.float32)
        self._peaks = np.clip(arr, 0.0, 1.0)
        self._duration = max(0.0, float(duration_s))
        self._start_s = 0.0
        self._end_s = self._duration
        self._mutes = []
        self._mute_history = []
        self._mark_a = None
        self._mark_b = None
        self._playhead_s = None
        self._invalidate_cache()
        self.update()
        self.range_changed.emit(self._start_s, self._end_s)

    def set_range(self, start_s: float, end_s: float) -> None:
        gap = self._min_gap()
        self._start_s = max(0.0, min(float(start_s), max(0.0, self._duration - gap)))
        self._end_s = min(self._duration, max(float(end_s), self._start_s + gap))
        if self._playhead_s is not None:
            self._playhead_s = max(self._start_s, min(self._end_s, self._playhead_s))
        self.update()
        self.range_changed.emit(self._start_s, self._end_s)

    def trim_range(self) -> tuple[float, float]:
        return self._start_s, self._end_s

    def pending_selection(self) -> Optional[tuple[float, float]]:
        if self._mark_a is None or self._mark_b is None:
            return None
        a, b = sorted((self._mark_a, self._mark_b))
        if b - a <= 0.0:
            return None
        return a, b

    def clear_selection(self) -> None:
        self._mark_a = None
        self._mark_b = None
        self.update()
        self.selection_changed.emit(0.0, 0.0)

    def add_mute_region(self, a: float, b: float) -> None:
        merged = merge_mute_regions(
            [*self._mutes, (float(a), float(b))], self._start_s, self._end_s
        )
        if merged == self._mutes:
            return
        self._mute_history.append(list(self._mutes))
        self._mutes = merged
        self.update()
        self.mutes_changed.emit()

    def undo_mute(self) -> None:
        if self._mute_history:
            self._mutes = self._mute_history.pop()
            self.update()
            self.mutes_changed.emit()
            return
        if not self._mutes:
            return
        self._mutes.pop()
        self.update()
        self.mutes_changed.emit()

    def clear_mutes(self) -> None:
        if not self._mutes:
            return
        self._mute_history.append(list(self._mutes))
        self._mutes = []
        self.update()
        self.mutes_changed.emit()

    def mute_regions(self) -> list[tuple[float, float]]:
        return list(self._mutes)

    def set_playhead(self, sec: Optional[float]) -> None:
        self._playhead_s = None if sec is None else float(sec)
        self.update()

    def playhead(self) -> Optional[float]:
        return self._playhead_s

    def release_cache(self) -> None:
        self._invalidate_cache()

    # -- geometry helpers ---------------------------------------------------------
    def _min_gap(self) -> float:
        return min(0.25, self._duration) if self._duration > 0.0 else 0.0

    def _usable_w(self) -> float:
        return max(1.0, float(self.width()) - 2.0 * self._pad_x)

    def _s_to_x(self, sec: float) -> float:
        if self._duration <= 0.0:
            return float(self._pad_x)
        frac = max(0.0, min(1.0, float(sec) / self._duration))
        return self._pad_x + frac * self._usable_w()

    def _x_to_s(self, x: float) -> float:
        if self._duration <= 0.0:
            return 0.0
        frac = (float(x) - self._pad_x) / self._usable_w()
        return max(0.0, min(self._duration, frac * self._duration))

    def _clamp_to_range(self, sec: float) -> float:
        return max(self._start_s, min(self._end_s, float(sec)))

    def _mute_at(self, sec: float) -> Optional[int]:
        for idx, (a, b) in enumerate(self._mutes):
            if a - 1e-6 <= sec <= b + 1e-6:
                return idx
        return None

    # -- peak pixmap cache (HiDPI dim + lit layers) -------------------------------
    def _invalidate_cache(self) -> None:
        self._cache_dim = None
        self._cache_lit = None
        self._cache_key = None

    def _ensure_peak_cache(self) -> None:
        w, h = max(1, self.width()), max(1, self.height())
        dpr = max(1.0, float(self.devicePixelRatioF()))
        key = (w, h, int(round(dpr * 100)))
        if key == self._cache_key and self._cache_dim is not None and self._cache_lit is not None:
            return

        pw = max(1, int(round(w * dpr)))
        ph = max(1, int(round(h * dpr)))

        dim_pm = QPixmap(pw, ph)
        dim_pm.setDevicePixelRatio(dpr)
        dim_pm.fill(Qt.GlobalColor.transparent)

        lit_pm = QPixmap(pw, ph)
        lit_pm.setDevicePixelRatio(dpr)
        lit_pm.fill(Qt.GlobalColor.transparent)

        mid_y = h / 2.0
        p_dim = QPainter(dim_pm)
        p_dim.setRenderHint(QPainter.RenderHint.Antialiasing)
        p_dim.setBrush(self._BG_COLOR)
        p_dim.setPen(self._BORDER_PEN)
        p_dim.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 8.0, 8.0)
        p_dim.setPen(self._BASE_PEN)
        p_dim.drawLine(self._pad_x, int(round(mid_y)), w - self._pad_x, int(round(mid_y)))

        p_lit = QPainter(lit_pm)
        p_lit.setRenderHint(QPainter.RenderHint.Antialiasing)

        n = int(self._peaks.size)
        if n > 0:
            step = self._usable_w() / n
            bar_w = max(1.5, step * 0.65)
            max_amp = max(4.0, (h - 24) / 2.0)
            p_dim.setBrush(self._BAR_DIM)
            p_dim.setPen(Qt.PenStyle.NoPen)
            p_lit.setBrush(self._BAR_LIT)
            p_lit.setPen(Qt.PenStyle.NoPen)
            for i in range(n):
                bx = self._pad_x + i * step
                bh = max(2.0, float(self._peaks[i]) * max_amp * 2.0)
                rect = QRectF(bx, mid_y - bh / 2.0, bar_w, bh)
                p_dim.drawRoundedRect(rect, 1.0, 1.0)
                p_lit.drawRoundedRect(rect, 1.0, 1.0)

        p_dim.end()
        p_lit.end()
        self._cache_dim = dim_pm
        self._cache_lit = lit_pm
        self._cache_key = key

    # -- mouse interaction --------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._duration <= 0.0:
            super().mousePressEvent(event)
            return
        x = float(event.position().x())
        sx = self._s_to_x(self._start_s)
        ex = self._s_to_x(self._end_s)
        if abs(x - sx) <= 12.0 and abs(x - sx) <= abs(x - ex):
            self._dragging = "start"
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif abs(x - ex) <= 12.0:
            self._dragging = "end"
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            sec = self._x_to_s(x)
            if self._start_s <= sec <= self._end_s:
                self._dragging = "select"
                self._press_x = x
                self._mark_a = sec
                self._mark_b = sec
                self._select_moved = False
                self.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self._dragging = None

    def mouseMoveEvent(self, event) -> None:
        x = float(event.position().x())
        if self._dragging in ("start", "end"):
            self._move_handle(x)
            return
        if self._dragging == "select":
            if abs(x - self._press_x) >= 5.0:
                self._select_moved = True
                self._mark_b = self._clamp_to_range(self._x_to_s(x))
                self.update()
            return
        sx = self._s_to_x(self._start_s)
        ex = self._s_to_x(self._end_s)
        if abs(x - sx) <= 12.0 or abs(x - ex) <= 12.0:
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)

    def mouseReleaseEvent(self, event) -> None:
        mode = self._dragging
        self._dragging = None
        self.setCursor(Qt.CursorShape.CrossCursor)
        if event.button() != Qt.MouseButton.LeftButton or mode != "select":
            return
        if self._select_moved:
            sel = self.pending_selection()
            if sel is not None:
                self.update()
                self.selection_changed.emit(sel[0], sel[1])
                return
        sec = self._clamp_to_range(self._mark_b if self._mark_b is not None else self._x_to_s(
            float(event.position().x())
        ))
        self._mark_a = None
        self._mark_b = None
        self.update()
        self.selection_changed.emit(0.0, 0.0)
        self.clicked_seek.emit(sec)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._duration <= 0.0:
            super().mouseDoubleClickEvent(event)
            return
        idx = self._mute_at(self._x_to_s(float(event.position().x())))
        self._dragging = None
        self._mark_a = None
        self._mark_b = None
        self.update()
        self.selection_changed.emit(0.0, 0.0)
        if idx is None:
            return
        self._mute_history.append(list(self._mutes))
        del self._mutes[idx]
        self.update()
        self.mutes_changed.emit()

    def _move_handle(self, x: float) -> None:
        sec = self._x_to_s(x)
        gap = self._min_gap()
        if self._dragging == "start":
            self._start_s = max(0.0, min(sec, self._end_s - gap))
        elif self._dragging == "end":
            self._end_s = min(self._duration, max(sec, self._start_s + gap))
        self._start_s = max(0.0, self._start_s)
        self._end_s = max(self._start_s, self._end_s)
        if self._playhead_s is not None:
            self._playhead_s = max(self._start_s, min(self._end_s, self._playhead_s))
        self.update()
        self.range_changed.emit(self._start_s, self._end_s)

    # -- painting -----------------------------------------------------------------
    def paintEvent(self, event) -> None:
        self._ensure_peak_cache()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        h = float(self.height())

        if self._cache_dim is not None:
            p.drawPixmap(0, 0, self._cache_dim)

        sx = self._s_to_x(self._start_s)
        ex = self._s_to_x(self._end_s)
        sel_w = max(1.0, ex - sx)

        p.fillRect(QRectF(sx, 2.0, sel_w, h - 4.0), self._SEL_FILL)
        if self._cache_lit is not None:
            p.save()
            p.setClipRect(QRectF(sx, 0.0, sel_w, h))
            p.drawPixmap(0, 0, self._cache_lit)
            p.restore()

        # Committed muted spans: crimson hatch overlays inside the trim window.
        hatch = QBrush(self._MUTE_HATCH_COLOR)
        hatch.setStyle(Qt.BrushStyle.BDiagPattern)
        for a, b in self._mutes:
            a = max(self._start_s, min(self._end_s, a))
            b = max(self._start_s, min(self._end_s, b))
            if b <= a:
                continue
            x0 = self._s_to_x(a)
            x1 = self._s_to_x(b)
            rect = QRectF(x0, 2.0, max(1.0, x1 - x0), h - 4.0)
            p.fillRect(rect, self._MUTE_FILL)
            p.fillRect(rect, hatch)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(self._MUTE_BORDER, 1.5))
            p.drawRect(rect)

        # Live amber "pending" selection (not yet committed as a mute).
        sel = self.pending_selection()
        if sel is not None:
            x0 = self._s_to_x(sel[0])
            x1 = self._s_to_x(sel[1])
            rect = QRectF(x0, 2.0, max(1.0, x1 - x0), h - 4.0)
            p.fillRect(rect, self._PENDING_FILL)
            pen = QPen(self._PENDING_BORDER, 1.0, Qt.PenStyle.DashLine)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(pen)
            p.drawRect(rect)

        for hx, pen, col in (
            (sx, self._START_PEN, self._START_COLOR),
            (ex, self._END_PEN, self._END_COLOR),
        ):
            p.setPen(pen)
            p.drawLine(int(round(hx)), 4, int(round(hx)), int(round(h - 4.0)))
            p.setBrush(col)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(QRectF(hx - 5.0, 4.0, 10.0, 16.0), 3.0, 3.0)

        if self._playhead_s is not None:
            px = self._s_to_x(max(0.0, min(self._duration, self._playhead_s)))
            p.setPen(self._PLAYHEAD_PEN)
            p.drawLine(int(round(px)), 3, int(round(px)), int(round(h - 3.0)))
            p.setBrush(self._PLAYHEAD_COLOR)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QRectF(px - 3.5, h - 10.0, 7.0, 7.0))
        p.end()


# --------------------------------------------------------------------------------------
# The preparation dialog
# --------------------------------------------------------------------------------------
class ClonePrepDialog(QDialog):
    """Trim + clean a source recording before it is used as a voice-clone sample."""

    playback_done = Signal(int)  # generation token from the injector callback thread

    def __init__(
        self,
        source_path: str | Path,
        injector=None,
        default_name: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._source = Path(source_path)
        self._injector = injector
        self._default_name = str(default_name or "").strip()
        self._audio: Optional[np.ndarray] = None
        self._sr = _TARGET_SR
        self._duration_s = 0.0
        self._eff_dur = 0.0
        self._worker: Optional[_MediaDecodeWorker] = None
        self._decode_wav: Optional[Path] = None
        self._preview_wav: Optional[Path] = None
        self._playing = False
        self._play_gen = 0
        self._play_t0 = 0.0
        self._play_offset = 0.0
        self._play_total = 0.0
        self._play_spans: list[tuple[float, float]] = []
        self._closed = False
        self._ready = False

        self.result_wav: Optional[Path] = None
        self.result_name: str = self._default_name or self._source.stem

        self._build_ui()
        self._start_decode()

    # -- construction -------------------------------------------------------------
    def _build_ui(self) -> None:
        from ui import DARK_QSS, _svg_icon, make_app_icon

        self._svg_icon = _svg_icon
        self.setStyleSheet(DARK_QSS)
        self.setWindowTitle(i18n.t("ai.prep_window_title"))
        self.setWindowIcon(make_app_icon())
        self.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft
            if i18n.is_rtl()
            else Qt.LayoutDirection.LeftToRight
        )
        self.resize(700, 440)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        self._title = QLabel(
            f"{i18n.t('ai.prep_window_title')} — {self._source.name}", self
        )
        self._title.setStyleSheet(
            f"color: {_TEXT}; font-size: 15px; font-weight: 700;"
        )
        root.addWidget(self._title)

        self._status = QLabel("", self)
        self._status.setStyleSheet(
            f"color: {_MUTED}; font-family: {_MONO_FONT}; font-size: 11px;"
        )
        self._status.setWordWrap(True)
        root.addWidget(self._status)

        self._waveform = CloneWaveformWidget(self)
        root.addWidget(self._waveform, 1)

        # Mute toolbar
        mute_row = QHBoxLayout()
        mute_row.setSpacing(8)
        self._mute_btn = QPushButton(i18n.t("ai.prep_mute_btn"), self)
        self._mute_btn.setIcon(_svg_icon("scissors", _AMBER, 13))
        self._undo_btn = QPushButton(i18n.t("ai.prep_undo_btn"), self)
        self._undo_btn.setIcon(_svg_icon("refresh", _TEXT, 12))
        self._clear_mutes_btn = QPushButton(i18n.t("ai.prep_clear_mutes_btn"), self)
        self._clear_mutes_btn.setObjectName("Danger")
        self._mutes_count = QLabel("", self)
        self._mutes_count.setStyleSheet(
            f"color: {_MUTED}; font-family: {_MONO_FONT}; font-size: 11px;"
        )
        self._dur_badge = QLabel("", self)
        self._dur_badge.setStyleSheet(
            f"color: {_GREEN}; font-family: {_MONO_FONT}; font-size: 11px; font-weight: 600;"
        )
        self._dur_badge.setAlignment(
            Qt.AlignmentFlag.AlignRight if not i18n.is_rtl() else Qt.AlignmentFlag.AlignLeft
        )
        mute_row.addWidget(self._mute_btn)
        mute_row.addWidget(self._undo_btn)
        mute_row.addWidget(self._clear_mutes_btn)
        mute_row.addWidget(self._mutes_count)
        mute_row.addStretch(1)
        mute_row.addWidget(self._dur_badge)
        root.addLayout(mute_row)

        # Gap removal + preview transport
        gap_row = QHBoxLayout()
        gap_row.setSpacing(8)
        self._remove_gaps = QCheckBox(i18n.t("ai.prep_remove_gaps"), self)
        self._remove_gaps.setChecked(True)
        self._remove_gaps.setToolTip(i18n.t("ai.prep_remove_gaps_tip"))
        self._play_btn = QPushButton(i18n.t("ai.prep_play_btn"), self)
        self._play_btn.setIcon(_svg_icon("play", _GREEN, 12))
        self._stop_btn = QPushButton(i18n.t("ai.prep_stop_btn"), self)
        self._stop_btn.setIcon(_svg_icon("stop", _TEXT, 12))
        self._hint = QLabel(i18n.t("ai.prep_hint"), self)
        self._hint.setStyleSheet(f"color: {_MUTED}; font-size: 11px;")
        self._hint.setWordWrap(True)
        gap_row.addWidget(self._remove_gaps)
        gap_row.addStretch(1)
        gap_row.addWidget(self._play_btn)
        gap_row.addWidget(self._stop_btn)
        root.addLayout(gap_row)
        root.addWidget(self._hint)

        # Name row
        name_row = QHBoxLayout()
        name_row.setSpacing(8)
        self._name_label = QLabel(i18n.t("ai.prep_name_label"), self)
        self._name_label.setStyleSheet(f"color: {_MUTED}; font-size: 12px;")
        self._name_edit = QLineEdit(self)
        self._name_edit.setPlaceholderText(i18n.t("ai.prep_name_placeholder"))
        self._name_edit.setText(self._default_name or self._source.stem)
        name_row.addWidget(self._name_label)
        name_row.addWidget(self._name_edit, 1)
        root.addLayout(name_row)

        # Dialog buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._cancel_btn = QPushButton(i18n.t("common.cancel"), self)
        self._use_btn = QPushButton(i18n.t("ai.prep_use_btn"), self)
        self._use_btn.setObjectName("Primary")
        btn_row.addWidget(self._cancel_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self._use_btn)
        root.addLayout(btn_row)

        # Preview transport state
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(30)
        self._play_timer.timeout.connect(self._on_play_tick)

        # Signals
        self.playback_done.connect(self._on_playback_done)
        self._waveform.range_changed.connect(self._on_range_changed)
        self._waveform.selection_changed.connect(self._on_selection_changed)
        self._waveform.mutes_changed.connect(self._on_mutes_changed)
        self._waveform.clicked_seek.connect(self._on_clicked_seek)
        self._mute_btn.clicked.connect(self._on_mute_part)
        self._undo_btn.clicked.connect(self._waveform.undo_mute)
        self._clear_mutes_btn.clicked.connect(self._waveform.clear_mutes)
        self._remove_gaps.toggled.connect(self._on_remove_gaps_toggled)
        self._play_btn.clicked.connect(self._start_preview)
        self._stop_btn.clicked.connect(self._stop_preview)
        self._cancel_btn.clicked.connect(self.reject)
        self._use_btn.clicked.connect(self._on_use)

        self._set_ready(False)
        self._refresh_controls()

    def _set_ready(self, ready: bool) -> None:
        self._ready = bool(ready)
        for widget in (
            self._mute_btn,
            self._undo_btn,
            self._clear_mutes_btn,
            self._remove_gaps,
            self._play_btn,
            self._stop_btn,
            self._name_edit,
            self._use_btn,
        ):
            widget.setEnabled(self._ready)
        if not self._ready:
            self._mute_btn.setEnabled(False)
            self._undo_btn.setEnabled(False)
            self._clear_mutes_btn.setEnabled(False)
            self._play_btn.setEnabled(False)
            self._stop_btn.setEnabled(False)

    # -- decode lifecycle ---------------------------------------------------------
    def _start_decode(self) -> None:
        self._status.setStyleSheet(
            f"color: {_MUTED}; font-family: {_MONO_FONT}; font-size: 11px;"
        )
        self._status.setText(i18n.t("ai.prep_loading", name=self._source.name))
        self._decode_wav = paths.temp_dir() / f"clone_prep_src_{uuid.uuid4().hex[:8]}.wav"
        worker = _MediaDecodeWorker(self._source, self._decode_wav, self)
        worker.decoded.connect(self._on_decoded)
        self._worker = worker
        worker.start()

    def _on_decoded(self, audio, sr, peaks, error: str) -> None:
        if self._closed:
            return
        if error:
            self._status.setStyleSheet(
                f"color: {_RED}; font-family: {_MONO_FONT}; font-size: 11px;"
            )
            self._status.setText(i18n.t("ai.prep_decode_failed", err=error))
            self._set_ready(False)
            return

        self._audio = _as_mono_float32(audio) if audio is not None else np.zeros(0, np.float32)
        self._sr = int(sr) if sr else _TARGET_SR
        self._duration_s = self._audio.size / float(self._sr) if self._audio.size else 0.0
        self._status.setText("")
        self._waveform.set_audio(peaks, self._duration_s)
        self._waveform.set_range(0.0, min(self._duration_s, _INITIAL_TRIM_S))
        self._set_ready(True)
        self._refresh_controls()

    # -- UI state -----------------------------------------------------------------
    def _refresh_controls(self) -> None:
        ready = self._ready
        mutes = self._waveform.mute_regions()
        sel = self._waveform.pending_selection()
        sel_len = (sel[1] - sel[0]) if sel else 0.0

        self._mute_btn.setEnabled(ready and sel_len >= 0.05)
        self._undo_btn.setEnabled(ready and (bool(mutes) or bool(self._waveform._mute_history)))
        self._clear_mutes_btn.setEnabled(ready and bool(mutes))
        self._play_btn.setEnabled(ready and not self._playing)
        self._stop_btn.setEnabled(ready and self._playing)
        self._use_btn.setEnabled(ready)

        self._mutes_count.setText(
            i18n.t("ai.prep_mutes_count", n=len(mutes)) if mutes else ""
        )
        self._update_effective_duration()

    def _update_effective_duration(self) -> None:
        start_s, end_s = self._waveform.trim_range()
        eff = compute_effective_duration_s(
            start_s,
            end_s,
            self._waveform.mute_regions(),
            remove_muted=self._remove_gaps.isChecked(),
        )
        self._eff_dur = eff
        dur_txt = i18n.ltr(f"{eff:.1f}")

        if _IDEAL_MIN_S <= eff <= _IDEAL_MAX_S:
            key, color = "ai.prep_dur_ideal", _GREEN
        elif eff < _IDEAL_MIN_S:
            key = "ai.prep_dur_short"
            color = _RED if eff < _MIN_KEEP_S else _AMBER
        else:
            key = "ai.prep_dur_long"
            color = _RED if eff > _MAX_KEEP_S else _AMBER

        self._dur_badge.setText(i18n.t(key, dur=dur_txt))
        self._dur_badge.setStyleSheet(
            f"color: {color}; font-family: {_MONO_FONT}; font-size: 11px; font-weight: 600;"
        )

    # -- waveform callbacks -------------------------------------------------------
    def _on_range_changed(self, _start_s: float, _end_s: float) -> None:
        if not self._ready:
            return
        if self._playing:
            self._stop_preview()
        self._update_effective_duration()

    def _on_selection_changed(self, _a: float, _b: float) -> None:
        self._refresh_controls()

    def _on_mutes_changed(self) -> None:
        if self._playing:
            self._stop_preview()
        self._refresh_controls()

    def _on_clicked_seek(self, sec: float) -> None:
        if self._playing:
            self._stop_preview()
        self._waveform.set_playhead(max(0.0, min(self._duration_s, float(sec))))

    def _on_remove_gaps_toggled(self, _checked: bool) -> None:
        if self._playing:
            self._stop_preview()
        self._refresh_controls()

    def _on_mute_part(self) -> None:
        if not self._ready:
            return
        sel = self._waveform.pending_selection()
        if sel is None or (sel[1] - sel[0]) < 0.05:
            return
        if self._playing:
            self._stop_preview()
        self._waveform.add_mute_region(sel[0], sel[1])
        self._waveform.clear_selection()
        self._refresh_controls()

    # -- preview playback ---------------------------------------------------------
    def _preview_spans(self, remove_muted: bool) -> list[tuple[float, float]]:
        start_s, end_s = self._waveform.trim_range()
        if not remove_muted:
            return [(start_s, end_s)] if end_s > start_s else []
        merged = merge_mute_regions(self._waveform.mute_regions(), start_s, end_s)
        return _kept_spans(start_s, end_s, merged)

    def _render_current(self) -> np.ndarray:
        if self._audio is None:
            return np.zeros(0, dtype=np.float32)
        start_s, end_s = self._waveform.trim_range()
        return render_clone_audio(
            self._audio,
            self._sr,
            start_s,
            end_s,
            self._waveform.mute_regions(),
            remove_muted=self._remove_gaps.isChecked(),
        )

    def _start_preview(self) -> None:
        if not self._ready or self._playing:
            return
        audio = self._render_current()
        if audio.size == 0:
            return
        sr = int(self._sr or _TARGET_SR)
        out_wav = paths.temp_dir() / f"clone_prep_preview_{uuid.uuid4().hex[:8]}.wav"
        try:
            effects.write_wav(out_wav, audio, sr)
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            _log.warning("Clone preview write failed: %s", exc)
            self._status.setStyleSheet(
                f"color: {_RED}; font-family: {_MONO_FONT}; font-size: 11px;"
            )
            self._status.setText(i18n.t("ai.prep_decode_failed", err=str(exc)))
            return

        play_wav = getattr(self._injector, "play_wav", None)
        if not callable(play_wav):
            _log.debug("No injector available for clone preview")
            try:
                out_wav.unlink(missing_ok=True)
            except OSError:
                pass
            return

        self._stop_preview()
        if self._preview_wav is not None and self._preview_wav != out_wav:
            _unlink_quietly(self._preview_wav)
        self._preview_wav = out_wav

        spans = self._preview_spans(self._remove_gaps.isChecked())
        playhead = self._waveform.playhead()
        offset = 0.0
        if playhead is not None and spans:
            offset = _source_to_elapsed(playhead, spans)
        total = audio.size / float(sr)
        if offset >= total:
            offset = 0.0

        self._play_gen += 1
        gen = self._play_gen
        self._play_spans = spans
        self._play_total = total
        self._play_offset = offset
        self._play_t0 = time.monotonic()
        self._playing = True

        started = False
        try:
            started = play_wav(
                out_wav,
                volume=1.0,
                send_to_mic=False,
                monitor_enabled=True,
                start_sec=offset,
                on_done=lambda: self.playback_done.emit(gen),
            )
        except Exception as exc:  # noqa: BLE001 - never break the dialog on playback
            _log.warning("Clone preview playback failed: %s", exc)
            started = False

        if started is False:
            self._playing = False
            self._play_gen += 1
            self._waveform.set_playhead(None)
            self._refresh_controls()
            return

        self._waveform.set_playhead(
            _elapsed_to_source(offset, spans) if spans else self._waveform.trim_range()[0]
        )
        self._play_timer.start()
        self._refresh_controls()

    def _on_play_tick(self) -> None:
        if not self._playing:
            return
        elapsed = self._play_offset + (time.monotonic() - self._play_t0)
        if self._play_total <= 0.0 or elapsed >= self._play_total:
            self._stop_preview()
            return
        sec = _elapsed_to_source(elapsed, self._play_spans)
        if sec is None:
            return
        self._waveform.set_playhead(sec)

    def _on_playback_done(self, gen: int) -> None:
        if self._closed or gen != self._play_gen:
            return
        self._play_timer.stop()
        self._playing = False
        self._waveform.set_playhead(None)
        self._refresh_controls()

    def _stop_preview(self) -> None:
        self._play_timer.stop()
        was_playing = self._playing
        self._playing = False
        self._play_gen += 1  # invalidate any in-flight on_done callback
        if was_playing and self._injector is not None:
            stop = getattr(self._injector, "stop", None)
            if callable(stop):
                try:
                    stop()
                except Exception:  # noqa: BLE001 - best-effort transport stop
                    _log.debug("Injector stop failed", exc_info=True)
        self._waveform.set_playhead(None)
        if self._ready:
            self._refresh_controls()

    # -- accept / cleanup ---------------------------------------------------------
    def _on_use(self) -> None:
        if not self._ready:
            return
        self._update_effective_duration()
        eff = self._eff_dur
        dur_txt = i18n.ltr(f"{eff:.1f}")
        if eff < _MIN_KEEP_S:
            QMessageBox.warning(
                self,
                i18n.t("ai.prep_window_title"),
                i18n.t("ai.prep_too_short_err", dur=dur_txt),
            )
            return
        if eff > _MAX_KEEP_S:
            QMessageBox.warning(
                self,
                i18n.t("ai.prep_window_title"),
                i18n.t("ai.prep_too_long_err", dur=dur_txt),
            )
            return

        audio = self._render_current()
        if audio.size == 0:
            QMessageBox.warning(
                self,
                i18n.t("ai.prep_window_title"),
                i18n.t("ai.prep_too_short_err", dur=i18n.ltr("0.0")),
            )
            return

        out_wav = paths.temp_dir() / f"clone_prep_out_{uuid.uuid4().hex[:8]}.wav"
        try:
            effects.write_wav(out_wav, audio, int(self._sr or _TARGET_SR))
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            _log.warning("Clone prep output write failed: %s", exc)
            QMessageBox.warning(
                self,
                i18n.t("ai.prep_window_title"),
                i18n.t("ai.prep_decode_failed", err=str(exc)),
            )
            return

        self._stop_preview()
        name = self._name_edit.text().strip() or self._default_name or self._source.stem
        self.result_name = name
        self.result_wav = out_wav
        self._closed = True
        self._shutdown_worker()
        self._cleanup_temp_files()
        self._waveform.release_cache()
        self.accept()

    def _cleanup_temp_files(self) -> None:
        for candidate in (self._decode_wav, self._preview_wav):
            if candidate is None:
                continue
            if self.result_wav is not None and candidate == self.result_wav:
                continue
            _unlink_quietly(candidate)
        self._decode_wav = None
        self._preview_wav = None

    def _shutdown_worker(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is None:
            return
        try:
            worker.decoded.disconnect(self._on_decoded)
        except (RuntimeError, TypeError):
            pass
        if worker.isRunning():
            worker.requestInterruption()
            if not worker.wait(3000):
                # FFmpeg is still busy; keep the thread alive so Python never
                # garbage-collects a running QThread. It cleans up after itself.
                worker.finished.connect(lambda w=worker: _drop_orphan_worker(w))
                worker.setParent(None)
                _ORPHAN_WORKERS.append(worker)
                return
        worker.deleteLater()

    def _shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._play_timer.stop()
        self._stop_preview()
        self._shutdown_worker()
        self._cleanup_temp_files()
        self._waveform.release_cache()

    def reject(self) -> None:  # noqa: D102 - Qt override
        self._shutdown()
        super().reject()

    def closeEvent(self, event) -> None:  # noqa: D102 - Qt override
        self._shutdown()
        super().closeEvent(event)


def _unlink_quietly(path: Path) -> None:
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass


def _drop_orphan_worker(worker: QThread) -> None:
    if worker in _ORPHAN_WORKERS:
        _ORPHAN_WORKERS.remove(worker)
    worker.deleteLater()
