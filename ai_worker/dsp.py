"""Streaming DSP helpers for the ClipMic Live AI Voice worker.

Contains:

* :func:`resample_audio` - polyphase (scipy) or linear (numpy) resampling.
* :class:`SileroVadGate` - Silero VAD v5/v4 with a calibrated RMS fallback.
* :class:`SolaCrossfader` - phase-aware, zero-drift Hann crossfader.
* :func:`soft_limit` - transparent soft-knee limiter.

Everything degrades gracefully when scipy/onnxruntime are unavailable, because
the base ClipMic Python environment (used for unit tests) does not install the
AI runtime dependencies.
"""

from __future__ import annotations

import time
from math import gcd
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

_VAD_FRAME_16K = 512  # Silero VAD frame size at 16 kHz
_DEFAULT_VAD_RATE = 16000


# ----------------------------------------------------------------------
# resampling
# ----------------------------------------------------------------------
def resample_audio(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample mono audio from ``src_sr`` to ``dst_sr``.

    Uses ``scipy.signal.resample_poly`` when available and falls back to a
    clean linear ``np.interp`` resampler otherwise.
    """
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    src = int(src_sr)
    dst = int(dst_sr)
    if arr.size == 0 or src <= 0 or dst <= 0 or src == dst:
        return np.ascontiguousarray(arr, dtype=np.float32)

    try:  # scipy is part of the AI venv, but not of the base app/tests.
        from scipy.signal import resample_poly  # type: ignore

        factor = gcd(src, dst)
        out = resample_poly(arr, dst // factor, src // factor)
        return np.ascontiguousarray(out, dtype=np.float32)
    except Exception:
        pass

    out_len = max(1, int(round(arr.size * (dst / float(src)))))
    x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, out_len, endpoint=False, dtype=np.float64)
    out = np.interp(x_new, x_old, arr.astype(np.float64))
    return np.ascontiguousarray(out, dtype=np.float32)


# ----------------------------------------------------------------------
# voice activity detection
# ----------------------------------------------------------------------
class SileroVadGate:
    """Silero VAD gate with hangover, plus a pure-numpy energy fallback.

    ``process_16k`` accepts arbitrary chunk sizes (the worker feeds 10 ms
    slices) and internally accumulates the 512-sample frames required by
    Silero.  The gate stays open for ``hangover_ms`` after the last speech
    frame so word endings are never clipped.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        sample_rate: int = _DEFAULT_VAD_RATE,
        friction: float = 0.0,
    ) -> None:
        self.sample_rate = int(sample_rate) or _DEFAULT_VAD_RATE
        self._model_path = Path(model_path) if model_path else self._default_model_path()
        self._session = None
        self._version = 0
        self._onnx_available = False
        self._state = None
        self._context = None
        self._h = None
        self._c = None
        self._sr_input = None
        self._buf = np.zeros(0, dtype=np.float32)
        self._prob = 0.0
        self._speaking = False
        self._last_voice_t = -1e9
        # Energy-gate calibration.
        self._noise_floor_db = -65.0
        self._energy_floor_db = -55.0
        self._friction = 0.0  # kept for signature compatibility / future tuning
        self._load()

    # -- setup ---------------------------------------------------------
    @staticmethod
    def _default_model_path() -> Optional[Path]:
        import os

        env = os.environ.get("CLIPMIC_SILERO_VAD")
        if env:
            p = Path(env)
            if p.is_file():
                return p
        here = Path(__file__).resolve().parent
        for candidate in (
            here / "silero_vad.onnx",
            here.parent / "models" / "rvc" / "silero_vad.onnx",
        ):
            if candidate.is_file():
                return candidate
        return None

    def _load(self) -> None:
        path = self._model_path
        if path is None or not Path(path).is_file():
            return
        try:
            import onnxruntime as ort  # type: ignore

            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            so.log_severity_level = 3
            self._session = ort.InferenceSession(
                str(path),
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )
            names = {inp.name: inp for inp in self._session.get_inputs()}
            if "state" in names:
                self._version = 5
                self._state = np.zeros((2, 1, 128), dtype=np.float32)
                ctx_len = 64 if self.sample_rate == 16000 else 32
                self._context = np.zeros((1, ctx_len), dtype=np.float32)
            elif "h" in names and "c" in names:
                self._version = 4
                self._h = np.zeros((2, 1, 64), dtype=np.float32)
                self._c = np.zeros((2, 1, 64), dtype=np.float32)
            else:
                # Unknown graph: do not risk mis-shaped inference.
                self._session = None
                return
            if "sr" in names:
                shape = names["sr"].shape
                if shape is None or len(shape) == 0:
                    self._sr_input = np.array(self.sample_rate, dtype=np.int64)
                else:
                    self._sr_input = np.array([self.sample_rate], dtype=np.int64)
            self._onnx_available = True
        except Exception:
            self._session = None
            self._onnx_available = False

    @property
    def using_onnx(self) -> bool:
        return self._onnx_available

    # -- inference -----------------------------------------------------
    def _infer_frame(self, frame: np.ndarray) -> float:
        if self._session is None:
            return self._energy_prob(frame)
        inp = np.ascontiguousarray(frame, dtype=np.float32).reshape(1, -1)
        try:
            if self._version == 5:
                # Official Silero VAD v5 requires prepending 64 context samples
                # at 16 kHz (576 total) and rolling the last 64 into the next frame.
                ctx_len = 64 if self.sample_rate == 16000 else 32
                if self._context is None or self._context.shape != (1, ctx_len):
                    self._context = np.zeros((1, ctx_len), dtype=np.float32)
                inp_v5 = np.concatenate((self._context, inp), axis=1)
                self._context = inp_v5[:, -ctx_len:].copy()
                out = self._session.run(
                    None,
                    {"input": inp_v5, "state": self._state, "sr": self._sr_input},
                )
                self._state = np.asarray(out[1], dtype=np.float32)
            else:
                out = self._session.run(
                    None,
                    {"input": inp, "h": self._h, "c": self._c, "sr": self._sr_input},
                )
                self._h = np.asarray(out[1], dtype=np.float32)
                self._c = np.asarray(out[2], dtype=np.float32)
            prob = float(np.asarray(out[0]).reshape(-1)[0])
        except Exception:
            # Disable a broken model and fall back to the energy gate.
            self._session = None
            self._onnx_available = False
            return self._energy_prob(frame)
        if not np.isfinite(prob):
            return 0.0
        return float(np.clip(prob, 0.0, 1.0))

    def _energy_prob(self, frame: np.ndarray) -> float:
        arr = np.asarray(frame, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return 0.0
        rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
        db = 20.0 * np.log10(max(rms, 1e-9))
        if db < self._noise_floor_db:
            self._noise_floor_db = 0.9 * self._noise_floor_db + 0.1 * db
        else:
            # Very slow upward drift keeps the floor honest in quieter rooms.
            self._noise_floor_db = min(-35.0, self._noise_floor_db + 0.02)
        if db < self._energy_floor_db:
            return 0.0
        snr = db - self._noise_floor_db
        return float(np.clip((snr - 6.0) / 18.0, 0.0, 1.0))

    # -- public API ----------------------------------------------------
    def process_16k(
        self,
        chunk_16k: np.ndarray,
        threshold: float = 0.35,
        hangover_ms: float = 450.0,
    ) -> Tuple[bool, float]:
        """Run VAD over a 16 kHz chunk, returning ``(is_speaking, probability)``."""
        if float(threshold) <= 0.01:
            self._speaking = True
            self._prob = 1.0
            self._last_voice_t = time.monotonic()
            return True, 1.0
        now = time.monotonic()
        chunk = np.asarray(chunk_16k, dtype=np.float32).reshape(-1)
        if chunk.size:
            chunk = np.nan_to_num(chunk, nan=0.0, posinf=0.0, neginf=0.0)
            if self._session is not None:
                self._buf = (
                    np.concatenate((self._buf, chunk))
                    if self._buf.size
                    else chunk.copy()
                )
                probs = []
                while self._buf.size >= _VAD_FRAME_16K:
                    frame = self._buf[:_VAD_FRAME_16K]
                    self._buf = self._buf[_VAD_FRAME_16K:]
                    probs.append(self._infer_frame(frame))
                if probs:
                    self._prob = max(probs)
            else:
                self._prob = self._energy_prob(chunk)

        speech = self._prob >= float(threshold)
        if speech:
            self._last_voice_t = now
        hangover_s = max(0.0, float(hangover_ms)) / 1000.0
        self._speaking = bool(speech or (now - self._last_voice_t) <= hangover_s)
        return self._speaking, float(self._prob)

    def reset(self) -> None:
        """Clear filter state, buffered samples and hangover tracking."""
        self._buf = np.zeros(0, dtype=np.float32)
        self._prob = 0.0
        self._speaking = False
        self._last_voice_t = -1e9
        self._noise_floor_db = -65.0
        if self._version == 5:
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
            ctx_len = 64 if self.sample_rate == 16000 else 32
            self._context = np.zeros((1, ctx_len), dtype=np.float32)
        elif self._version == 4:
            self._h = np.zeros((2, 1, 64), dtype=np.float32)
            self._c = np.zeros((2, 1, 64), dtype=np.float32)


# ----------------------------------------------------------------------
# SOLA crossfader
# ----------------------------------------------------------------------
class SolaCrossfader:
    """Phase-aligned, click-free block crossfader for streaming audio.

    The crossfader keeps the tail of the previously emitted block and splices
    the incoming block into it with a raised-cosine (Hann) window.  It computes
    the normalised cross-correlation offset of the incoming block within a
    ``search_ms`` window to decide how long the splice needs to be, but it never
    drops or repeats samples: every call emits exactly ``len(block)`` frames so
    the real-time stream can never drift against the microphone clock.
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        crossfade_ms: float = 15.0,
        search_ms: float = 10.0,
    ) -> None:
        self.sample_rate = int(sample_rate) or 48000
        self.crossfade_ms = float(crossfade_ms)
        self.search_ms = float(search_ms)
        self._fade = max(1, int(round(self.sample_rate * self.crossfade_ms / 1000.0)))
        self._search = max(1, int(round(self.sample_rate * self.search_ms / 1000.0)))
        self._prev = np.zeros(0, dtype=np.float32)
        self._sola_buf = np.zeros(0, dtype=np.float32)
        self._ramp = self._make_ramp(self._fade)
        self._last_offset = 0
        self._last_correlation = 0.0

    @property
    def fade_samples(self) -> int:
        return int(self._fade)

    @property
    def extra_samples(self) -> int:
        """Extra overlap samples (``fade + search``) needed for true overlap-add SOLA."""
        return int(self._fade + self._search)

    @staticmethod
    def _make_ramp(n: int) -> np.ndarray:
        n = max(1, int(n))
        # Raised-cosine (Hann) fade-in: 0 -> 1.
        return (0.5 - 0.5 * np.cos(np.pi * (np.arange(n, dtype=np.float64) + 0.5) / n)).astype(
            np.float32
        )

    @property
    def last_offset(self) -> int:
        return int(self._last_offset)

    @property
    def last_correlation(self) -> float:
        return float(self._last_correlation)

    def process_overlap(self, extended_block: np.ndarray, out_len: int) -> np.ndarray:
        """True phase-locked W-Okada SOLA overlap-add using real overlapping audio.

        ``extended_block`` must contain ``out_len + fade + search`` samples of
        continuous audio where the first ``fade + search`` samples overlap the
        previous block's tail.  Returns exactly ``out_len`` click-free samples
        with zero RMS dip and zero sample drift.
        """
        n = max(0, int(out_len))
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        ext = np.asarray(extended_block, dtype=np.float32).reshape(-1)
        ext = np.nan_to_num(ext, nan=0.0, posinf=0.0, neginf=0.0)
        fade = min(self._fade, n)
        if ext.size < n + fade:
            return self.process(ext[-n:] if ext.size >= n else np.pad(ext, (0, n - ext.size)))

        search = min(self._search, ext.size - n - fade)
        mid = search // 2
        if self._sola_buf.size != fade:
            # First block after reset/silence: start dead-center in the search
            # margin so subsequent blocks can phase-align freely left OR right.
            start = mid
            out = ext[start: start + n].copy()
            in_n = min(max(1, int(self.sample_rate * 0.004)), n)
            out[:in_n] *= self._make_ramp(in_n)
            self._sola_buf = ext[start + n: start + n + fade].copy()
            self._prev = out[-fade:].copy()
            self._last_offset = int(start)
            self._last_correlation = 1.0
            return np.ascontiguousarray(out, dtype=np.float32)

        pref = int(max(0, min(search, self._last_offset if search > 0 else 0)))
        offset = pref
        corr = 0.0
        if search > 0:
            offset, corr = self._best_offset(self._sola_buf, ext, fade, search, preferred=pref)
        self._last_offset = int(offset)
        self._last_correlation = float(corr)

        ramp = self._ramp if fade == self._fade else self._make_ramp(fade)
        out = ext[offset: offset + n].copy()
        out[:fade] = self._sola_buf * (1.0 - ramp) + out[:fade] * ramp
        self._sola_buf = ext[offset + n: offset + n + fade].copy()
        self._prev = out[-fade:].copy()
        return np.ascontiguousarray(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)

    def fade_out_tail(self, out_len: int) -> np.ndarray:
        """Emit a smooth fade-out from the stored SOLA overlap tail when speech ends."""
        n = max(0, int(out_len))
        out = np.zeros(n, dtype=np.float32)
        if n == 0:
            self.reset()
            return out
        if self._sola_buf.size > 0:
            k = min(self._sola_buf.size, n)
            ramp_down = 1.0 - self._make_ramp(k)
            out[:k] = self._sola_buf[:k] * ramp_down
        elif self._prev.size > 0:
            k = min(max(1, int(self.sample_rate * 0.005)), n)
            out[:k] = float(self._prev[-1]) * (1.0 - self._make_ramp(k))
        self.reset()
        return out

    def process(self, block: np.ndarray) -> np.ndarray:
        b = np.asarray(block, dtype=np.float32).reshape(-1)
        if b.size == 0:
            return np.zeros(0, dtype=np.float32)
        b = np.nan_to_num(b, nan=0.0, posinf=0.0, neginf=0.0)
        n = int(b.size)
        fade = min(self._fade, n)
        prev = self._prev

        if prev.size == 0 or fade <= 1:
            out = np.array(b, dtype=np.float32, copy=True)
            self._prev = out[-self._fade:].copy()
            self._last_offset = 0
            self._last_correlation = 0.0
            return out

        # Single-block fallback (no overlapping tail provided): use a very short
        # de-click bridge (<=2 ms) so we never mute 10 ms into a flat DC hold.
        tail = prev[-fade:]
        search = min(self._search, max(0, n - fade))
        offset = 0
        corr = 0.0
        if search > 0:
            offset, corr = self._best_offset(tail, b, fade, search)
        self._last_offset = int(offset)
        self._last_correlation = float(corr)

        out = np.array(b, dtype=np.float32, copy=True)
        declick = min(n, max(16, int(self.sample_rate * 0.002)))
        jump = abs(float(out[0]) - float(tail[-1]))
        if jump > 0.02 and declick > 1:
            ramp = self._make_ramp(declick)
            hold = float(tail[-1])
            out[:declick] = out[:declick] * ramp + hold * (1.0 - ramp)

        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        self._prev = out[-self._fade:].copy()
        return out

    def _best_offset(
        self,
        tail: np.ndarray,
        block: np.ndarray,
        fade: int,
        search: int,
        preferred: Optional[int] = None,
    ) -> Tuple[int, float]:
        """Fast vectorized normalised cross-correlation of ``tail`` vs ``block[d:d+fade]``."""
        pref = int(search // 2) if preferred is None else int(max(0, min(search, preferred)))
        t = np.asarray(tail, dtype=np.float64)
        t = t - float(np.mean(t))
        t_norm = float(np.sqrt(np.dot(t, t)))
        if t_norm < 1e-6:
            return pref, 0.0
        win = min(int(search) + 1, max(1, block.size - fade + 1))
        if win <= 1:
            return 0, 0.0
        pref = min(pref, win - 1)
        seg_all = np.asarray(block[:fade + win - 1], dtype=np.float64)
        # Vectorised sliding dot product and window energy (100x faster than Python loop).
        num = np.correlate(seg_all, t, mode="valid")
        csum = np.concatenate(([0.0], np.cumsum(seg_all)))
        csq = np.concatenate(([0.0], np.cumsum(seg_all * seg_all)))
        w_sum = csum[fade:] - csum[:-fade]
        w_sq = csq[fade:] - csq[:-fade]
        var = np.maximum(w_sq - (w_sum * w_sum) / float(fade), 0.0)
        denom = t_norm * np.sqrt(var)
        raw_scores = np.where(denom > 1e-6, num / np.maximum(denom, 1e-6), -1.0)
        # Mild proximity preference prevents periodic vowels or noisy consonants
        # from jumping 8-10 ms and causing audible micro-stutters.
        dists = (np.arange(win, dtype=np.float64) - float(pref)) / float(max(search, 1))
        penalized = raw_scores - 0.08 * (dists * dists)
        best_d = int(np.argmax(penalized))
        best_score = float(raw_scores[best_d])
        if best_score < 0.15:
            return pref, max(0.0, float(raw_scores[pref]))
        return best_d, float(np.clip(best_score, 0.0, 1.0))

    def reset(self) -> None:
        self._prev = np.zeros(0, dtype=np.float32)
        self._sola_buf = np.zeros(0, dtype=np.float32)
        self._last_offset = 0
        self._last_correlation = 0.0


# ----------------------------------------------------------------------
# limiting
# ----------------------------------------------------------------------
def soft_limit(x: np.ndarray, ceiling: float = 0.98) -> np.ndarray:
    """Soft-knee limiter that leaves quiet audio untouched and never clips hard."""
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    arr = np.nan_to_num(arr, nan=0.0, posinf=ceiling, neginf=-ceiling)
    ceil = float(np.clip(abs(ceiling), 0.01, 1.0))
    peak = float(np.max(np.abs(arr)))
    if peak <= ceil:
        return arr.astype(np.float32, copy=False)
    scaled = np.tanh(arr / ceil) * ceil
    return np.ascontiguousarray(scaled, dtype=np.float32)
