"""Fairseq-free RVC v2 realtime voice conversion engine.

Streaming path (48 kHz in/out): rolling 16 kHz context window -> ContentVec
features -> FCPE/RMVPE pitch -> RVC v2 generator -> resample to 48 kHz.
The offline path reuses the same pipeline with 4 s overlapping windows.

PyTorch/transformers/torchfcpe/faiss are optional dependencies: the module
imports cleanly without them and only raises when a voice is actually loaded.
"""

from __future__ import annotations

import gc
import logging
import math
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ai_worker.dsp import resample_audio, soft_limit
from ai_worker.rvc_models import (
    RMVPEPitchExtractor,
    _import_torch,
    build_synthesizer,
    load_matching_state_dict,
    torch_available,
)

_log = logging.getLogger(__name__)

STREAM_SR = 48000
MODEL_SR = 16000
_F0_MIN = 50.0
_F0_MAX = 1100.0
_WINDOW_S = 10.0
_WINDOW_OVERLAP_S = 0.04
_OFFLINE_PAD_S = 0.50       # Reflect-pad context on both edges for studio offline quality
_RIGHT_LOOKAHEAD_S = 0.040  # 40 ms right-side context eliminates edge muffling
_HPF_CUTOFF_HZ = 55.0       # Official RVC 5th-order Butterworth HPF clears mic rumble/plosives
_CONTENTVEC_HOP_16K = 320   # 20 ms at 16 kHz (ContentVec CNN stride)

# Precomputed 5th-order Butterworth high-pass SOS (55 Hz @ 16 kHz) so the
# filter works identically even in minimal environments without SciPy.
_HPF_SOS_16K_FALLBACK = np.array(
    [
        [0.9656557593657018, -0.9656557593657018, 0.0, 1.0, -0.9786314832265903, 0.0],
        [1.0, -2.0, 1.0, 1.0, -1.965197294984245, 0.9656557595075653],
        [1.0, -2.0, 1.0, 1.0, -1.9862775673806095, 0.9867409497597911],
    ],
    dtype=np.float64,
)


def _build_hpf_sos() -> np.ndarray:
    try:
        from scipy.signal import butter  # type: ignore

        return np.asarray(
            butter(5, _HPF_CUTOFF_HZ, btype="high", fs=float(MODEL_SR), output="sos"),
            dtype=np.float64,
        )
    except Exception:
        return _HPF_SOS_16K_FALLBACK.copy()


def _sosfilt_cascade(
    sos: np.ndarray, x: np.ndarray, zi: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Stateful second-order-sections filter (uses SciPy C path when installed)."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n_sec = int(sos.shape[0])
    state = (
        np.zeros((n_sec, 2), dtype=np.float64)
        if zi is None
        else np.array(zi, dtype=np.float64, copy=True)
    )
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32), state
    try:
        from scipy.signal import sosfilt  # type: ignore

        y, zf = sosfilt(sos, arr, zi=state)
        return np.ascontiguousarray(y, dtype=np.float32), np.asarray(zf, dtype=np.float64)
    except Exception:
        pass

    # Pure-NumPy Direct Form II Transposed fallback for unit-test environments.
    y = arr.copy()
    for s in range(n_sec):
        b0, b1, b2, _a0, a1, a2 = sos[s]
        z1 = float(state[s, 0])
        z2 = float(state[s, 1])
        out = np.empty_like(y)
        for i in range(y.size):
            xi = float(y[i])
            yi = b0 * xi + z1
            z1 = b1 * xi - a1 * yi + z2
            z2 = b2 * xi - a2 * yi
            out[i] = yi
        state[s, 0] = z1
        state[s, 1] = z2
        y = out
    return np.ascontiguousarray(y, dtype=np.float32), state

_CONFIG_KEYS = (
    "spec_channels",
    "segment_size",
    "inter_channels",
    "hidden_channels",
    "filter_channels",
    "n_heads",
    "n_layers",
    "kernel_size",
    "p_dropout",
    "resblock",
    "resblock_kernel_sizes",
    "resblock_dilation_sizes",
    "upsample_rates",
    "upsample_initial_channel",
    "upsample_kernel_sizes",
    "spk_embed_dim",
    "gin_channels",
    "sr",
)


# ----------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------
def _as_float(value: Any, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _read_wav_mono(path: Path) -> Tuple[np.ndarray, int]:
    """Read any PCM/float WAV into ``(float32 mono, sample_rate)``."""
    import wave

    try:
        with wave.open(str(path), "rb") as handle:
            channels = int(handle.getnchannels())
            width = int(handle.getsampwidth())
            rate = int(handle.getframerate())
            raw = handle.readframes(int(handle.getnframes()))
        if width == 2:
            data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 1:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif width == 3:
            buf = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            ints = buf[:, 0] | (buf[:, 1] << 8) | (buf[:, 2] << 16)
            ints = np.where(ints & 0x800000, ints - 0x1000000, ints)
            data = ints.astype(np.float32) / 8388608.0
        elif width == 4:
            data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"unsupported WAV sample width: {width}")
        if channels > 1 and data.size:
            data = data.reshape(-1, channels).mean(axis=1)
        return np.ascontiguousarray(data, dtype=np.float32), rate
    except Exception as exc:
        _log.debug("[rvc] wave reader failed (%s), trying soundfile", exc)

    import soundfile as sf  # type: ignore

    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return np.ascontiguousarray(data.mean(axis=1), dtype=np.float32), int(rate)


def _write_wav_16bit(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm = np.rint(pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())


def _align_f0_frames(values: np.ndarray, frames: int) -> np.ndarray:
    """Slice/pad 10 ms F0 frames to ``frames`` without stretching the time axis."""
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if frames <= 0:
        return np.zeros(0, dtype=np.float32)
    if arr.size == frames:
        return arr
    if arr.size > frames:
        return np.ascontiguousarray(arr[:frames], dtype=np.float32)
    return np.ascontiguousarray(np.pad(arr, (0, frames - arr.size)), dtype=np.float32)


def _coarse_pitch(f0: np.ndarray) -> np.ndarray:
    """Official RVC coarse pitch bins: 1 for unvoiced/floor, 1..255 for voiced.

    RVC checkpoints never train embedding index 0; unvoiced frames MUST map to 1.
    """
    hz = np.asarray(f0, dtype=np.float32).reshape(-1)
    mel = 1127.0 * np.log(1.0 + np.maximum(hz, 0.0) / 700.0)
    lo = 1127.0 * math.log(1.0 + _F0_MIN / 700.0)
    hi = 1127.0 * math.log(1.0 + _F0_MAX / 700.0)
    pos = mel > 0.0
    mel[pos] = (mel[pos] - lo) * 254.0 / (hi - lo) + 1.0
    mel[mel <= 1.0] = 1.0
    mel[mel > 255.0] = 255.0
    return np.rint(mel).astype(np.int64)


def _checkpoint_meta(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    """Extract ``(.pth config)`` version, sample rate, f0 flag and kwargs."""
    args = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    kwargs = dict(zip(_CONFIG_KEYS, list(args or [])))
    version = str(checkpoint.get("version") or "v2").strip().lower()
    sr = int(_as_float(kwargs.get("sr"), 40000.0))
    try:
        use_f0 = int(checkpoint.get("f0", 1)) == 1
    except (TypeError, ValueError):
        use_f0 = True
    return {"version": version, "sr": sr, "f0": use_f0, "kwargs": kwargs}


# ----------------------------------------------------------------------
# engine
# ----------------------------------------------------------------------
class RvcRealtimeEngine:
    """Realtime/offline RVC v2 inference with a fairseq-free ContentVec."""

    def __init__(self, models_dir: Path, device: str = "cuda", fp16: bool = True) -> None:
        self.models_dir = Path(models_dir)
        self.fp16 = bool(fp16)

        self._torch = None
        self._dtype = None
        self.device = "cpu"
        if torch_available():
            torch = _import_torch()
            self._torch = torch
            if str(device).startswith("cuda") and torch.cuda.is_available():
                self.device = "cuda"
            self._dtype = (
                torch.float16
                if self.fp16 and self.device == "cuda"
                else torch.float32
            )

        self._lock = threading.RLock()
        self._hubert = None
        self._model = None
        self._voice_path: Optional[Path] = None
        self._index = None
        self._index_vectors: Optional[np.ndarray] = None
        self._fcpe = None
        self._rmvpe: Optional[RMVPEPitchExtractor] = None
        self._f0_method = "fcpe"
        self._tgt_sr = 40000
        self._ready = False

        self._pitch = 0.0
        self._index_rate = 0.0
        self._block_ms = 60.0
        self._extra_time_s = 0.5
        self._right_lookahead_s = _RIGHT_LOOKAHEAD_S
        self._hpf_sos = _build_hpf_sos()
        self._hpf_zi = np.zeros((self._hpf_sos.shape[0], 2), dtype=np.float64)
        self._buf16 = np.zeros(0, dtype=np.float32)

    def _apply_hpf_16k(self, wav16: np.ndarray) -> np.ndarray:
        """Apply stateful 55 Hz 5th-order Butterworth HPF to 16 kHz mic audio."""
        if wav16.size == 0:
            return wav16
        filtered, self._hpf_zi = _sosfilt_cascade(self._hpf_sos, wav16, self._hpf_zi)
        return filtered

    def _streaming_window_samples(self, extra_out_samples: int = 1200) -> int:
        """Compute fixed 16 kHz rolling window aligned to ContentVec's 20 ms stride."""
        block_s = max(self._block_ms / 1000.0, 0.01)
        extra_s = max(0, int(extra_out_samples)) / float(STREAM_SR)
        total_s = float(
            np.clip(self._extra_time_s + block_s + extra_s + self._right_lookahead_s + 0.04, 0.25, 6.0)
        )
        raw = int(math.ceil(MODEL_SR * total_s))
        rem = raw % _CONTENTVEC_HOP_16K
        return raw if rem == 0 else raw + (_CONTENTVEC_HOP_16K - rem)

    def _streaming_decode_frames(self, target_out_samples: int) -> int:
        """Number of 10 ms vocoder frames needed for HiFi-GAN tail decode.

        Includes the output block + SOLA overlap + 40 ms right lookahead + 80 ms
        left receptive-field/resampler guard margin so HiFi-GAN produces audio
        identical to full-window synthesis at ~2.5-3x higher speed.
        """
        need_s = (max(0, int(target_out_samples)) / float(STREAM_SR)) + self._right_lookahead_s + 0.080
        return max(16, int(math.ceil(need_s * 100.0)))

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def load_voice(self, voice_path: Path, index_path: Optional[Path] = None,
                   f0_method: str = "fcpe") -> dict:
        """Load an RVC ``.pth`` voice (+ optional FAISS index)."""
        torch = _import_torch()
        self._torch = torch
        self._dtype = torch.float16 if (self.fp16 and self.device == "cuda") else torch.float32
        path = Path(voice_path)
        if not path.is_file():
            raise FileNotFoundError(f"RVC voice not found: {path}")

        with self._lock:
            self.unload()
            try:
                checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
            except TypeError:
                checkpoint = torch.load(str(path), map_location="cpu")
            if not isinstance(checkpoint, dict):
                raise RuntimeError(f"Unsupported RVC checkpoint format: {path}")
            weight = (
                checkpoint.get("weight")
                or checkpoint.get("model")
                or checkpoint.get("state_dict")
                or checkpoint
            )
            if not isinstance(weight, dict):
                raise RuntimeError(f"RVC checkpoint has no weights: {path}")
            meta = _checkpoint_meta(checkpoint)
            kwargs = dict(meta["kwargs"])
            kwargs.pop("sr", None)
            kwargs.pop("f0", None)
            kwargs.pop("in_channels", None)
            kwargs.pop("mean_only", None)

            g_key = "emb_g.weight"
            emb_shape = getattr(weight.get(g_key), "shape", None)
            if emb_shape is not None and len(emb_shape) > 0:
                kwargs["spk_embed_dim"] = int(emb_shape[0])
            post = weight.get("flow.flows.0.post.weight")
            mean_only = True
            if getattr(post, "shape", None) is not None:
                half = int(kwargs.get("inter_channels", 192)) // 2
                mean_only = int(post.shape[0]) == half
            in_channels = 256 if meta["version"].startswith("v1") else 768

            model = build_synthesizer(
                sr=meta["sr"], f0=bool(meta["f0"]), in_channels=in_channels,
                mean_only=mean_only, **kwargs,
            )
            loaded, skipped = load_matching_state_dict(model, weight)
            model.eval()
            if hasattr(model, "remove_weight_norm"):
                model.remove_weight_norm()
            model.to(self.device)
            if self._dtype == torch.float16:
                model.half()
            self._model = model
            self._tgt_sr = int(getattr(model, "sr", meta["sr"]) or 40000)
            self._voice_path = path

            self._ensure_hubert()
            self._load_index(index_path)
            self._f0_method = str(f0_method or "fcpe").strip().lower()
            if self._f0_method not in ("fcpe", "rmvpe"):
                self._f0_method = "fcpe"
            self._buf16 = np.zeros(0, dtype=np.float32)
            self._hpf_zi = np.zeros((self._hpf_sos.shape[0], 2), dtype=np.float64)
            self._ready = True
            # Warm up pitch extractor + CUDA kernels at the exact fixed streaming
            # window size and tail-decode frame count so Block 0 runs at steady-state speed.
            try:
                warm_len = self._streaming_window_samples(1200)
                warm_frames = self._streaming_decode_frames(
                    int(round(self._block_ms * STREAM_SR / 1000.0)) + 1200
                )
                self._infer_window(np.zeros(warm_len, dtype=np.float32), return_frames=warm_frames)
            except Exception as exc:
                _log.debug("[rvc] warmup skipped: %s", exc)

        _log.info(
            "[rvc] loaded %s (sr=%d f0=%s device=%s fp16=%s keys=%d skipped=%d)",
            path.name, self._tgt_sr, meta["f0"], self.device,
            self._dtype == torch.float16, loaded, skipped,
        )
        return {
            "voice": str(path),
            "name": path.stem,
            "sr": self._tgt_sr,
            "f0": bool(meta["f0"]),
            "version": meta["version"],
            "device": self.device,
            "fp16": self._dtype == torch.float16,
            "index": self._index is not None,
            "keys_loaded": loaded,
            "keys_skipped": skipped,
        }

    def update_params(self, params: dict) -> None:
        """Apply live parameters (pitch, index_rate, f0_method, block timings)."""
        if not isinstance(params, dict):
            return
        with self._lock:
            if "pitch" in params:
                value = _as_float(params.get("pitch"), self._pitch)
                self._pitch = float(np.clip(value, -12.0, 12.0))
            if "index_rate" in params:
                value = _as_float(params.get("index_rate"), self._index_rate)
                self._index_rate = float(np.clip(value, 0.0, 1.0))
            if "f0_method" in params:
                method = str(params.get("f0_method") or "").strip().lower()
                if method in ("fcpe", "rmvpe"):
                    self._f0_method = method
            if "block_ms" in params:
                value = _as_float(params.get("block_ms"), self._block_ms)
                self._block_ms = float(np.clip(value, 10.0, 400.0))
            if "extra_time_s" in params:
                value = _as_float(params.get("extra_time_s"), self._extra_time_s)
                self._extra_time_s = float(np.clip(value, 0.0, 5.0))

    def prime_context_48k(self, chunk_48k: np.ndarray) -> None:
        """Append dry mic audio to the rolling 16 kHz context without running GPU."""
        chunk = np.ascontiguousarray(np.asarray(chunk_48k, dtype=np.float32).reshape(-1))
        if chunk.size == 0:
            return
        with self._lock:
            wav16 = self._apply_hpf_16k(resample_audio(chunk, STREAM_SR, MODEL_SR))
            self._buf16 = (
                np.concatenate([self._buf16, wav16]).astype(np.float32, copy=False)
                if self._buf16.size else wav16.astype(np.float32, copy=False)
            )
            window = self._streaming_window_samples(1200)
            if self._buf16.size > window:
                self._buf16 = np.ascontiguousarray(self._buf16[-window:])

    def process_chunk_48k_sola(self, chunk_48k: np.ndarray, extra_out_samples: int = 0) -> np.ndarray:
        """Convert one 48 kHz block, returning ``len(chunk) + extra_out_samples`` continuous frames.

        The returned slice sits ``_right_lookahead_s`` (40 ms) inside the rolling
        buffer so ContentVec, RMVPE/FCPE, HiFi-GAN, and the polyphase resampler
        all see real future context on the right edge (eliminating consonant and
        vowel muffling). The leading ``extra_out_samples`` frames overlap the
        preceding output tail for phase-locked SOLA blending.
        """
        chunk = np.ascontiguousarray(np.asarray(chunk_48k, dtype=np.float32).reshape(-1))
        extra = max(0, int(extra_out_samples))
        target_len = int(chunk.size) + extra
        if chunk.size == 0:
            return np.zeros(0, dtype=np.float32)
        with self._lock:
            if not self._ready or self._model is None:
                return np.zeros(target_len, dtype=np.float32)

            wav16 = self._apply_hpf_16k(resample_audio(chunk, STREAM_SR, MODEL_SR))
            self._buf16 = (
                np.concatenate([self._buf16, wav16]).astype(np.float32, copy=False)
                if self._buf16.size else wav16.astype(np.float32, copy=False)
            )
            window = self._streaming_window_samples(extra)
            # Always keep a fixed-size rolling window (left zero-padded until full)
            # so PyTorch/cuDNN never re-allocates or stalls on growing shapes on blocks 0..4.
            if self._buf16.size > window:
                self._buf16 = np.ascontiguousarray(self._buf16[-window:])
            elif self._buf16.size < window:
                self._buf16 = np.ascontiguousarray(
                    np.pad(self._buf16, (window - self._buf16.size, 0)), dtype=np.float32
                )

            try:
                decode_frames = self._streaming_decode_frames(target_len)
                audio = self._infer_window(self._buf16, return_frames=decode_frames)
            except Exception as exc:
                _log.warning("[rvc] inference failed: %s", exc)
                self._buf16 = np.zeros(0, dtype=np.float32)
                self._hpf_zi = np.zeros((self._hpf_sos.shape[0], 2), dtype=np.float64)
                return np.zeros(target_len, dtype=np.float32)

            # Slice the interior [-(target_len + right_out) : -right_out] with a
            # 20 ms left polyphase guard margin (the 40 ms right tail acts as a
            # free right polyphase guard margin as well).
            right_out = int(round(self._right_lookahead_s * STREAM_SR))
            total_out = target_len + right_out
            need_tgt = max(1, int(round(total_out * self._tgt_sr / float(STREAM_SR))))
            guard_tgt = int(round(0.020 * self._tgt_sr))
            slice_tgt = min(audio.size, need_tgt + guard_tgt)
            seg = audio[-slice_tgt:] if slice_tgt > 0 else audio
            resamp = resample_audio(seg, self._tgt_sr, STREAM_SR)
            if resamp.size >= total_out and right_out > 0:
                end_idx = resamp.size - right_out
                out = resamp[end_idx - target_len : end_idx]
            elif resamp.size >= target_len:
                out = resamp[-target_len:]
            else:
                out = np.pad(resamp, (target_len - resamp.size, 0))

            # Time-aligned per-20ms-frame smooth RMS envelope matching (rms_mix_rate=0.25)
            # + soft silence gating across the entire target_len (including SOLA overlap)
            # so word starts/endings are never clipped and pauses stay dead silent.
            target_16k = max(1, int(round(target_len * MODEL_SR / float(STREAM_SR))))
            right_16k = int(round(self._right_lookahead_s * MODEL_SR))
            if right_16k > 0 and self._buf16.size >= target_16k + right_16k:
                end16 = self._buf16.size - right_16k
                ref_in16 = self._buf16[end16 - target_16k : end16]
            elif self._buf16.size >= target_16k:
                ref_in16 = self._buf16[-target_16k:]
            else:
                ref_in16 = wav16
            if out.size > 0 and ref_in16.size > 0:
                ref48 = resample_audio(ref_in16, MODEL_SR, STREAM_SR)
                if ref48.size < out.size:
                    ref48 = np.pad(ref48, (out.size - ref48.size, 0))
                else:
                    ref48 = ref48[-out.size:]
                frame_n = 960  # 20 ms @ 48 kHz
                n_frames = max(1, (out.size + frame_n - 1) // frame_n)
                pad_n = n_frames * frame_n - out.size
                r_pad = np.pad(ref48, (0, pad_n)) if pad_n else ref48
                o_pad = np.pad(out, (0, pad_n)) if pad_n else out
                in_rms = np.sqrt(np.mean(r_pad.reshape(n_frames, frame_n).astype(np.float64) ** 2, axis=1))
                out_rms = np.sqrt(np.mean(o_pad.reshape(n_frames, frame_n).astype(np.float64) ** 2, axis=1))
                silence_gate = np.clip((in_rms - 0.0012) / 0.0030, 0.0, 1.0)
                ratio = np.where(
                    out_rms > 1e-4,
                    np.clip((in_rms * 2.2 + 1e-4) / (out_rms + 1e-4), 0.15, 1.5),
                    1.0,
                )
                gains = (np.power(ratio, 0.25) * silence_gate).astype(np.float32)
                centers = (np.arange(n_frames, dtype=np.float64) + 0.5) * frame_n
                sample_gains = np.interp(
                    np.arange(out.size, dtype=np.float64), centers, gains.astype(np.float64)
                ).astype(np.float32)
                out = out * sample_gains

            out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
            return np.ascontiguousarray(soft_limit(out, 0.98), dtype=np.float32)

    def process_chunk_48k(self, chunk_48k: np.ndarray) -> np.ndarray:
        """Convert one 48 kHz block, returning exactly the same sample count."""
        return self.process_chunk_48k_sola(chunk_48k, extra_out_samples=0)

    def convert_file(self, src_wav: Path, dst_wav: Path) -> None:
        """Studio-quality offline conversion using 10 s windows with 0.5 s edge context."""
        torch = _import_torch()
        with self._lock:
            if not self._ready or self._model is None:
                raise RuntimeError("No RVC voice loaded")
            audio, sr = _read_wav_mono(Path(src_wav))
            if audio.size == 0:
                _write_wav_16bit(Path(dst_wav), np.zeros(0, dtype=np.float32), STREAM_SR)
                return
            wav16 = resample_audio(audio, sr, MODEL_SR)
            if wav16.size > 32:
                try:
                    from scipy.signal import sosfiltfilt  # type: ignore

                    wav16 = np.ascontiguousarray(
                        sosfiltfilt(self._hpf_sos, wav16.astype(np.float64)), dtype=np.float32
                    )
                except Exception:
                    wav16, _ = _sosfilt_cascade(self._hpf_sos, wav16)

            win = int(MODEL_SR * _WINDOW_S)
            overlap = int(MODEL_SR * _WINDOW_OVERLAP_S)
            pad16 = int(MODEL_SR * _OFFLINE_PAD_S)
            hop = max(1, win - overlap)
            fade = int(round(overlap * STREAM_SR / float(MODEL_SR)))

            out = np.zeros(0, dtype=np.float32)
            start = 0
            while start < wav16.size:
                end = min(wav16.size, start + win)
                seg_len = end - start
                if seg_len <= 0:
                    break
                # Pull real neighboring context when available; reflect-pad at clip ends.
                ctx_l = max(0, start - pad16)
                ctx_r = min(wav16.size, end + pad16)
                left_pad = pad16 - (start - ctx_l)
                right_pad = pad16 - (ctx_r - end)
                seg = wav16[ctx_l:ctx_r]
                if left_pad > 0 or right_pad > 0:
                    mode = "reflect" if seg.size > max(left_pad, right_pad) else "constant"
                    seg = np.pad(seg, (left_pad, right_pad), mode=mode).astype(np.float32, copy=False)
                # Align to ContentVec 20 ms stride so output centers cleanly.
                rem = seg.size % _CONTENTVEC_HOP_16K
                if rem:
                    seg = np.pad(seg, (0, _CONTENTVEC_HOP_16K - rem)).astype(np.float32, copy=False)

                with torch.inference_mode():
                    raw_piece = self._infer_window(seg)
                full_piece = resample_audio(raw_piece, self._tgt_sr, STREAM_SR)
                # Account for ContentVec's centered ~10 ms trim on each side.
                pad_out = max(0, int(round((_OFFLINE_PAD_S - 0.010) * STREAM_SR)))
                want_out = max(1, int(round(seg_len * STREAM_SR / float(MODEL_SR))))
                if pad_out + want_out <= full_piece.size:
                    piece = full_piece[pad_out : pad_out + want_out]
                else:
                    piece = full_piece[min(pad_out, max(0, full_piece.size - 1)) :]
                    if piece.size < want_out:
                        piece = np.pad(piece, (0, want_out - piece.size))
                    else:
                        piece = piece[:want_out]

                if out.size == 0:
                    out = piece.copy()
                else:
                    n = int(min(fade, out.size, piece.size))
                    if n > 0:
                        t_r = np.linspace(0.0, 1.0, n, dtype=np.float32)
                        ramp = 0.5 - 0.5 * np.cos(np.pi * t_r)
                        out[-n:] = out[-n:] * (1.0 - ramp) + piece[:n] * ramp
                    out = np.concatenate([out, piece[n:]])
                if end >= wav16.size:
                    break
                start += hop

            # Gentle per-frame RMS envelope matching (rms_mix_rate=0.25) so pauses stay
            # quiet without vocoder hum while preserving natural loudness dynamics.
            if out.size > 0 and wav16.size > 0:
                ref48 = resample_audio(wav16, MODEL_SR, STREAM_SR)
                if ref48.size < out.size:
                    ref48 = np.pad(ref48, (0, out.size - ref48.size))
                else:
                    ref48 = ref48[: out.size]
                frame_n = 960  # 20 ms @ 48 kHz
                n_frames = max(1, (out.size + frame_n - 1) // frame_n)
                pad_n = n_frames * frame_n - out.size
                r_pad = np.pad(ref48, (0, pad_n)) if pad_n else ref48
                o_pad = np.pad(out, (0, pad_n)) if pad_n else out
                in_rms = np.sqrt(np.mean(r_pad.reshape(n_frames, frame_n).astype(np.float64) ** 2, axis=1))
                out_rms = np.sqrt(np.mean(o_pad.reshape(n_frames, frame_n).astype(np.float64) ** 2, axis=1))
                # Soft-gate pure silence (<-52 dB) and match speech RMS smoothly.
                silence_gate = np.clip((in_rms - 0.0015) / 0.0035, 0.0, 1.0)
                ratio = np.where(out_rms > 1e-4, np.clip((in_rms * 2.0 + 1e-4) / (out_rms + 1e-4), 0.15, 1.5), 1.0)
                gains = (np.power(ratio, 0.25) * silence_gate).astype(np.float32)
                # Interpolate per-frame gains smoothly across samples to avoid stepping.
                centers = (np.arange(n_frames, dtype=np.float64) + 0.5) * frame_n
                sample_gains = np.interp(
                    np.arange(out.size, dtype=np.float64), centers, gains.astype(np.float64)
                ).astype(np.float32)
                out = out * sample_gains

        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        _write_wav_16bit(Path(dst_wav), soft_limit(out, 0.98), STREAM_SR)

    def reset_state(self) -> None:
        """Drop the rolling context (e.g. after a stream restart)."""
        with self._lock:
            self._buf16 = np.zeros(0, dtype=np.float32)
            self._hpf_zi = np.zeros((self._hpf_sos.shape[0], 2), dtype=np.float64)

    def unload(self) -> None:
        """Release every GPU/CPU model and tensor held by the engine."""
        with self._lock:
            self._ready = False
            self._buf16 = np.zeros(0, dtype=np.float32)
            self._hpf_zi = np.zeros((self._hpf_sos.shape[0], 2), dtype=np.float64)
            self._index = None
            self._index_vectors = None
            self._fcpe = None
            self._f0_extractor_rmvpe = None
            self._rmvpe = None
            self._hubert = None
            self._model = None
            self._voice_path = None
        try:
            gc.collect()
        except Exception:
            pass
        torch = self._torch
        if torch is not None and getattr(torch, "cuda", None) is not None:
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # model loading helpers
    # ------------------------------------------------------------------
    def _ensure_hubert(self):
        if self._hubert is not None:
            return self._hubert
        torch = self._torch or _import_torch()
        try:
            from transformers import HubertModel  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("transformers is required for RVC (HubertModel)") from exc

        candidates = [
            self.models_dir / "rvc" / "contentvec",
            self.models_dir / "contentvec",
        ]
        folder = next((p for p in candidates if p.is_dir()), None)
        if folder is None:
            raise FileNotFoundError(
                f"ContentVec model not found (expected {candidates[0]})"
            )
        try:
            model = HubertModel.from_pretrained(str(folder), local_files_only=True)
        except TypeError:  # very old transformers
            model = HubertModel.from_pretrained(str(folder))
        model.eval().to(self.device)
        if self._dtype == torch.float16:
            model.half()
        self._hubert = model
        return model

    def _load_index(self, index_path: Optional[Path]) -> None:
        if not index_path:
            return
        path = Path(index_path)
        if not path.is_file():
            _log.warning("[rvc] index not found: %s", path)
            return
        try:
            import faiss  # type: ignore

            index = faiss.read_index(str(path))
            vectors = index.reconstruct_n(0, index.ntotal)
            self._index = index
            self._index_vectors = np.ascontiguousarray(vectors, dtype=np.float32)
            _log.info("[rvc] loaded FAISS index %s (%d vectors)", path.name, index.ntotal)
        except Exception as exc:
            _log.warning("[rvc] FAISS index unavailable (%s)", exc)
            self._index = None
            self._index_vectors = None

    # ------------------------------------------------------------------
    # feature / pitch extraction
    # ------------------------------------------------------------------
    def _blend_index(self, feats):
        if self._index is None or self._index_rate <= 0.0 or self._index_vectors is None:
            return feats
        torch = self._torch
        arr = feats[0].detach().float().cpu().numpy()
        try:
            scores, ids = self._index.search(np.ascontiguousarray(arr, dtype=np.float32), 8)
            valid = (ids >= 0).all(axis=1) & np.isfinite(scores).all(axis=1)
            safe_scores = np.clip(scores.astype(np.float64), 1e-4, 1e6)
            weight = 1.0 / np.square(safe_scores)
            weight = np.where(valid[:, None], weight, 0.0)
            weight = (weight / np.maximum(weight.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
            neighbors = self._index_vectors[np.maximum(ids, 0)]
            blended = np.einsum("bk,bkc->bc", weight, neighbors).astype(np.float32)
            rate = float(self._index_rate)
            arr = np.where(valid[:, None], rate * blended + (1.0 - rate) * arr, arr)
        except Exception as exc:
            _log.debug("[rvc] index blend skipped: %s", exc)
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).unsqueeze(0).to(self.device)

    def _content_features(self, wav16: np.ndarray):
        """Extract ContentVec layer-12 features, returning ``(blended, clean_feats0)``."""
        torch = self._torch
        hubert = self._ensure_hubert()
        arr = np.ascontiguousarray(wav16, dtype=np.float32)
        # Peak-safe normalization (never clips speech peaks into distortion!).
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if 1e-3 < peak < 0.5:
            scale = min(6.0, 0.85 / peak)
            arr = (arr * scale).astype(np.float32, copy=False)
        tensor = torch.from_numpy(arr).unsqueeze(0)
        tensor = tensor.to(self.device)
        if self._dtype == torch.float16:
            tensor = tensor.half()
        with torch.inference_mode():
            out = hubert(tensor, output_hidden_states=True, return_dict=True)
            hidden = getattr(out, "hidden_states", None)
            if hidden is not None and len(hidden) > 12:
                feats0 = hidden[12]
            else:  # pragma: no cover - defensive for odd transformer builds
                feats0 = getattr(out, "last_hidden_state", out[0])
        feats0 = torch.nan_to_num(feats0.float(), nan=0.0, posinf=0.0, neginf=0.0)
        feats = self._blend_index(feats0)
        return feats, feats0

    def _ensure_fcpe(self):
        if self._fcpe is not None:
            return self._fcpe
        try:
            from torchfcpe import spawn_bundled_infer_model  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("torchfcpe is required for FCPE pitch") from exc
        self._fcpe = spawn_bundled_infer_model(device=self.device)
        return self._fcpe

    def _ensure_rmvpe(self) -> Optional[RMVPEPitchExtractor]:
        if self._rmvpe is not None:
            return self._rmvpe
        candidates = [self.models_dir / "rvc" / "rmvpe.pt", self.models_dir / "rmvpe.pt"]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            return None
        self._rmvpe = RMVPEPitchExtractor(
            path, device=self.device, is_half=self._dtype == self._torch.float16
        )
        return self._rmvpe

    def _fcpe_f0(self, wav16: np.ndarray) -> np.ndarray:
        torch = self._torch
        model = self._ensure_fcpe()
        audio = torch.from_numpy(np.ascontiguousarray(wav16, dtype=np.float32))
        audio = audio.unsqueeze(0).unsqueeze(-1).to(self.device)
        with torch.inference_mode():
            try:
                out = model.infer(
                    audio, sr=MODEL_SR, decoder_mode="local_argmax",
                    threshold=0.006, f0_min=_F0_MIN, f0_max=_F0_MAX, interp_uv=False,
                )
            except TypeError:
                out = model.infer(audio.squeeze(-1), sr=MODEL_SR)
        if hasattr(out, "detach"):
            out = out.detach().float().cpu().numpy()
        f0 = np.asarray(out, dtype=np.float32).reshape(-1)
        f0 = np.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0)
        return np.maximum(f0, 0.0).astype(np.float32)

    def _extract_f0(self, wav16: np.ndarray) -> np.ndarray:
        # Official RVC/Applio peak-quantile normalization so quiet mics/clips
        # don't hit RMVPE's log-mel clamp floor and drop voiced frames.
        wav_f0 = np.ascontiguousarray(wav16, dtype=np.float32)
        if wav_f0.size > 0:
            scale = float(np.quantile(np.abs(wav_f0), 0.999))
            if scale > 1e-3:
                wav_f0 = np.clip(wav_f0 / scale, -1.0, 1.0).astype(np.float32, copy=False)
        if self._f0_method == "rmvpe":
            extractor = self._ensure_rmvpe()
            if extractor is None:
                _log.warning("[rvc] rmvpe.pt missing, falling back to FCPE")
            else:
                try:
                    return extractor.infer(wav_f0)
                except Exception as exc:
                    _log.warning("[rvc] RMVPE failed (%s), falling back to FCPE", exc)
        try:
            return self._fcpe_f0(wav_f0)
        except Exception as exc:
            _log.error("[rvc] pitch extraction failed: %s", exc)
            return np.zeros(max(1, wav16.size // 160), dtype=np.float32)

    # ------------------------------------------------------------------
    # inference core
    # ------------------------------------------------------------------
    def _infer_window(self, wav16: np.ndarray, return_frames: Optional[int] = None) -> np.ndarray:
        torch = self._torch
        model = self._model
        if model is None:
            raise RuntimeError("No RVC voice loaded")
        wav16 = np.ascontiguousarray(np.asarray(wav16, dtype=np.float32).reshape(-1))
        if wav16.size < 1600:
            wav16 = np.pad(wav16, (0, 1600 - wav16.size))

        feats, feats0 = self._content_features(wav16)
        feats = torch.nn.functional.interpolate(
            feats.transpose(1, 2), scale_factor=2.0, mode="nearest"
        ).transpose(1, 2).contiguous()
        p_len = int(feats.shape[1])
        lengths = torch.LongTensor([p_len]).to(self.device)
        sid = torch.LongTensor([0]).to(self.device)
        ret_len = int(return_frames) if return_frames is not None and int(return_frames) < p_len else None

        with torch.inference_mode():
            if getattr(model, "use_f0", True):
                f0 = self._extract_f0(wav16) * (2.0 ** (float(self._pitch) / 12.0))
                f0 = _align_f0_frames(f0, p_len)
                pitch = torch.from_numpy(_coarse_pitch(f0)).unsqueeze(0).long().to(self.device)
                nsff0_f32 = torch.from_numpy(f0.astype(np.float32)).unsqueeze(0).to(self.device)
                # Official RVC protect=0.33 preserves crisp voiceless consonants/breaths
                # instead of letting FAISS replace them with voiced vowel frames.
                if self._index is not None and self._index_rate > 0.0:
                    feats0_up = torch.nn.functional.interpolate(
                        feats0.transpose(1, 2), scale_factor=2.0, mode="nearest"
                    ).transpose(1, 2).contiguous()
                    pf_mask = torch.where(nsff0_f32 > 0.0, 1.0, 0.33).unsqueeze(-1)
                    feats = feats * pf_mask + feats0_up * (1.0 - pf_mask)
                phone = feats.to(self._dtype) if self._dtype is not None else feats
                nsff0 = nsff0_f32.half() if self._dtype == torch.float16 else nsff0_f32
                if ret_len is not None:
                    audio = model.infer(phone, lengths, pitch, nsff0, sid, return_length=ret_len)[0]
                else:
                    audio = model.infer(phone, lengths, pitch, nsff0, sid)[0]
            else:
                phone = feats.to(self._dtype) if self._dtype is not None else feats
                if ret_len is not None:
                    audio = model.infer(phone, lengths, sid, return_length=ret_len)[0]
                else:
                    audio = model.infer(phone, lengths, sid)[0]

        out = audio[0, 0].float().cpu().numpy().astype(np.float32)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
