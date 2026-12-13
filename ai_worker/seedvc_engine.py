"""Seed-VC v1 real-time voice conversion engine for ClipMic Live AI Voice.

This module implements a self-contained, pure-PyTorch port of the
`Plachta/Seed-VC <https://github.com/Plachtaa/seed-vc>`_ v1 inference stack for
the tiny multilingual model (``DiT_uvit_tat_xlsr_ema.pth`` +
``config_dit_mel_seed_uvit_xlsr_tiny.yml``):

* :class:`_SeedVcMel`-equivalent log-mel extractor (22 050 Hz, 80 bands,
  ``n_fft=1024``, ``hop_length=256``, ``win_length=1024``) matching
  ``modules/audio.py`` / librosa Slaney mel filters.
* Multilingual content encoder: ``facebook/wav2vec2-xls-r-300m`` (XLS-R) via
  Transformers, truncated to layer 12 (``hidden_states[12]``) so Arabic and
  English phonetics are preserved.
* CAM++ (Context-Aware Masking++) 192-dim speaker embedding from
  ``campplus_cn_common.bin`` with Kaldi-compatible 80-dim FBank features at
  16 kHz.
* Seed-VC v1 UViT/DiT conditional flow matching (CFM) with an Euler ODE solver,
  classifier-free guidance and a length regulator (4x nearest interpolation).
* HiFT (HiFi-GAN + iSTFT + neural F0 predictor) 22 050 Hz vocoder from
  ``hift.pt``.

Design goals
------------
* **Lazy imports** - importing this module never pulls in ``torch``,
  ``transformers``, ``scipy`` or ``soundfile``; the heavy stack is imported
  when a model is actually loaded.  The module therefore imports cleanly in
  ClipMic's base environment (unit tests) and only pays the cost inside the
  isolated AI virtualenv.
* **Reference caching** - :meth:`SeedVcRealtimeEngine.load_voice` decodes the
  reference clip once and caches its prompt mel, XLSR prompt condition and
  CAM++ style vector on the GPU.  Live streaming never re-extracts anything
  from the reference.
* **Streaming safety** - :meth:`SeedVcRealtimeEngine.process_chunk_48k` always
  returns exactly ``len(chunk_48k)`` float32 samples, degrades to pass-through
  on any failure, sanitises NaN/Inf and soft-limits the output.

The public class/method contract is fixed by ``ai_worker/worker.py``.
"""

from __future__ import annotations

import gc
import logging
import math
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:  # Reuse the worker DSP helpers (stdlib/numpy/scipy only).
    from .dsp import resample_audio, soft_limit
except Exception:  # pragma: no cover - direct script execution
    try:
        from ai_worker.dsp import resample_audio, soft_limit  # type: ignore
    except Exception:  # pragma: no cover - last-resort standalone fallbacks

        def resample_audio(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
            arr = np.asarray(x, dtype=np.float32).reshape(-1)
            if arr.size == 0 or int(src_sr) <= 0 or int(dst_sr) <= 0 or int(src_sr) == int(dst_sr):
                return np.ascontiguousarray(arr, dtype=np.float32)
            out_len = max(1, int(round(arr.size * (int(dst_sr) / float(src_sr)))))
            x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False, dtype=np.float64)
            x_new = np.linspace(0.0, 1.0, out_len, endpoint=False, dtype=np.float64)
            return np.ascontiguousarray(np.interp(x_new, x_old, arr), dtype=np.float32)

        def soft_limit(x: np.ndarray, ceiling: float = 0.98) -> np.ndarray:
            arr = np.asarray(x, dtype=np.float32).reshape(-1)
            if arr.size == 0:
                return arr
            arr = np.nan_to_num(arr, nan=0.0, posinf=ceiling, neginf=-ceiling)
            peak = float(np.max(np.abs(arr)))
            if peak <= ceiling:
                return arr
            return np.ascontiguousarray(np.tanh(arr / ceiling) * ceiling, dtype=np.float32)


__all__ = ["SeedVcRealtimeEngine"]

# --------------------------------------------------------------------------------------
# Model constants (Seed-VC v1 tiny multilingual preset)
# --------------------------------------------------------------------------------------
_AI_SR = 22050
_AI_HOP = 256
_AI_N_FFT = 1024
_AI_WIN = 1024
_AI_N_MELS = 80
_AI_FMIN = 0.0
_AI_FMAX = 8000.0
_AI_HEAD_DIM = 384  # length regulator output channels / DiT hidden dim

_XLSR_SR = 16000
_XLSR_MIN_SAMPLES = 400
_XLSR_DIM = 1024
_STYLE_DIM = 192

_LIVE_STEPS = 8
_OFFLINE_STEPS = 20
_DEFAULT_CFG_RATE = 0.7
_LIVE_FADE_MS = 12.0

_RESAMPLE_MIN = 1000  # never resample to a rate below this (defensive)

_MODEL_FILES = {
    "dit": "DiT_uvit_tat_xlsr_ema.pth",
    "config": "config_dit_mel_seed_uvit_xlsr_tiny.yml",
    "campplus": "campplus_cn_common.bin",
    "hift": "hift.pt",
    "xlsr": "xlsr",
}


# --------------------------------------------------------------------------------------
# Small numpy / IO helpers
# --------------------------------------------------------------------------------------
def _read_audio(path: Path) -> Tuple[np.ndarray, int]:
    """Decode an audio file to mono float32 without a hard third-party dependency."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        import soundfile as sf  # type: ignore

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = np.asarray(data, dtype=np.float32).mean(axis=1)
        return np.ascontiguousarray(mono, dtype=np.float32), int(sr)
    except Exception:
        pass

    try:
        from scipy.io import wavfile  # type: ignore

        sr, data = wavfile.read(str(path))
        arr = np.asarray(data)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if arr.dtype == np.int16:
            arr = arr.astype(np.float32) / 32768.0
        elif arr.dtype == np.int32:
            arr = arr.astype(np.float32) / 2147483648.0
        elif arr.dtype == np.uint8:
            arr = (arr.astype(np.float32) - 128.0) / 128.0
        else:
            arr = arr.astype(np.float32)
        return np.ascontiguousarray(arr, dtype=np.float32), int(sr)
    except Exception:
        pass

    import wave

    with wave.open(str(path), "rb") as fp:
        sr = int(fp.getframerate())
        channels = int(fp.getnchannels())
        width = int(fp.getsampwidth())
        frames = fp.readframes(fp.getnframes())
    if width == 2:
        arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        arr = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        arr = np.frombuffer(frames, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(arr, dtype=np.float32), sr


def _write_wav(path: Path, audio: np.ndarray, sample_rate: int = _AI_SR) -> None:
    """Write a mono float waveform as 16-bit PCM WAV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(np.asarray(audio, dtype=np.float32).reshape(-1))
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, -1.0, 1.0)

    try:
        import soundfile as sf  # type: ignore

        sf.write(str(path), arr, int(sample_rate), subtype="PCM_16")
        return
    except Exception:
        pass

    from scipy.io import wavfile  # type: ignore

    wavfile.write(str(path), int(sample_rate), (arr * 32767.0).astype(np.int16))


def _fit_length(x: np.ndarray, n: int, pad_value: float = 0.0) -> np.ndarray:
    """Trim or zero-pad a 1-D array to exactly ``n`` samples."""
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    n = int(max(0, n))
    if arr.size == n:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.size > n:
        return np.ascontiguousarray(arr[:n], dtype=np.float32)
    if arr.size == 0:
        return np.zeros(n, dtype=np.float32)
    return np.ascontiguousarray(
        np.pad(arr, (0, n - arr.size), mode="constant", constant_values=pad_value), dtype=np.float32
    )


def _crossfade_arrays(tail: np.ndarray, head: np.ndarray) -> np.ndarray:
    """Raised-cosine crossfade of the previous tail into the incoming head."""
    a = np.asarray(tail, dtype=np.float32).reshape(-1)
    b = np.asarray(head, dtype=np.float32).reshape(-1)
    n = int(min(a.size, b.size))
    if n <= 0:
        return np.ascontiguousarray(b, dtype=np.float32)
    t = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    fade_in = np.sin(0.5 * np.pi * t).astype(np.float32)
    fade_out = np.cos(0.5 * np.pi * t).astype(np.float32)
    out = np.array(b, dtype=np.float32, copy=True)
    out[:n] = b[:n] * fade_in + a[-n:] * fade_out
    return out


# --------------------------------------------------------------------------------------
# Feature front-ends (numpy / torch-free definitions)
# --------------------------------------------------------------------------------------
def _librosa_mel_basis(
    sample_rate: int = _AI_SR,
    n_fft: int = _AI_N_FFT,
    n_mels: int = _AI_N_MELS,
    fmin: float = _AI_FMIN,
    fmax: Optional[float] = _AI_FMAX,
) -> np.ndarray:
    """Librosa-compatible (Slaney) mel filterbank.

    Reproduces ``librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax)`` with the
    default ``htk=False, norm="slaney"`` so the front-end matches Seed-VC's
    ``modules/audio.py`` without requiring librosa at runtime.
    """
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    nyquist = 0.5 * float(sample_rate)
    fmax = nyquist if fmax is None else float(fmax)

    def hz_to_mel(f: np.ndarray) -> np.ndarray:
        freqs = np.asarray(f, dtype=np.float64)
        mels = (freqs - f_min) / f_sp
        if freqs.ndim == 0:
            if float(freqs) >= min_log_hz:
                mels = min_log_mel + math.log(float(freqs) / min_log_hz) / logstep
            return np.asarray(mels, dtype=np.float64)
        log_t = freqs >= min_log_hz
        mels = np.array(mels, dtype=np.float64, copy=True)
        mels[log_t] = min_log_mel + np.log(freqs[log_t] / min_log_hz) / logstep
        return mels

    def mel_to_hz(mels: np.ndarray) -> np.ndarray:
        m = np.asarray(mels, dtype=np.float64)
        freqs = f_min + f_sp * m
        log_t = m >= min_log_mel
        freqs = np.array(freqs, dtype=np.float64, copy=True)
        freqs[log_t] = min_log_hz * np.exp(logstep * (m[log_t] - min_log_mel))
        return freqs

    mel_f = mel_to_hz(np.linspace(hz_to_mel(np.asarray(fmin)), hz_to_mel(np.asarray(fmax)), n_mels + 2))
    fft_freqs = np.linspace(0.0, nyquist, 1 + n_fft // 2, endpoint=True)
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_freqs[None, :]

    weights = np.zeros((n_mels, fft_freqs.size), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
        weights[i] *= 2.0 / (mel_f[i + 2] - mel_f[i])
    return weights.astype(np.float32)


def _kaldi_mel_bins(
    num_bins: int = 80,
    window_length_padded: int = 512,
    sample_rate: float = float(_XLSR_SR),
    low_freq: float = 20.0,
    high_freq: float = 0.0,
) -> np.ndarray:
    """Kaldi-style (torchaudio.compliance.kaldi) triangular mel banks."""
    num_fft_bins = window_length_padded // 2
    nyquist = 0.5 * sample_rate
    if high_freq <= 0.0:
        high_freq += nyquist

    def mel_scale(freq: np.ndarray) -> np.ndarray:
        return 1127.0 * np.log(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)

    fft_bin_width = sample_rate / float(window_length_padded)
    mel_low = mel_scale(low_freq)
    mel_high = mel_scale(high_freq)
    delta = (mel_high - mel_low) / (num_bins + 1)

    idx = np.arange(num_bins, dtype=np.float64).reshape(-1, 1)
    left = mel_low + idx * delta
    center = mel_low + (idx + 1.0) * delta
    right = mel_low + (idx + 2.0) * delta

    freqs = fft_bin_width * np.arange(num_fft_bins, dtype=np.float64)
    mel_freqs = mel_scale(freqs).reshape(1, -1)
    up_slope = (mel_freqs - left) / (center - left)
    down_slope = (right - mel_freqs) / (right - center)
    bins = np.maximum(0.0, np.minimum(up_slope, down_slope))
    return bins.astype(np.float32)


# --------------------------------------------------------------------------------------
# Lazy PyTorch model definitions (imported/built only when models are loaded)
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _build_torch_models() -> SimpleNamespace:
    """Define the Seed-VC torch modules once, on first use.

    Keeping every ``torch``/``torch.nn`` import inside this factory is what lets
    ``import ai_worker.seedvc_engine`` succeed in the base ClipMic environment
    (no torch installed).
    """
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.nn.utils import weight_norm

    def find_multiple(n: int, k: int) -> int:
        if n % k == 0:
            return n
        return n + k - (n % k)

    def sequence_mask(length, max_length=None):
        if max_length is None:
            max_length = length.max()
        x = torch.arange(max_length, dtype=length.dtype, device=length.device)
        return x.unsqueeze(0) < length.unsqueeze(1)

    def modulate(x, shift, scale):
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    # ------------------------------------------------------------------ DiT
    class AdaptiveLayerNorm(nn.Module):
        """Adaptive Layer Normalization used by the UViT/DiT blocks."""

        def __init__(self, d_model: int, norm: nn.Module) -> None:
            super().__init__()
            self.project_layer = nn.Linear(d_model, 2 * d_model)
            self.norm = norm
            self.d_model = int(d_model)
            self.eps = self.norm.eps

        def forward(self, input, embedding=None):
            if embedding is None:
                return self.norm(input)
            weight, bias = torch.split(self.project_layer(embedding), self.d_model, dim=-1)
            return weight * self.norm(input) + bias

    class ModelArgs:
        def __init__(
            self,
            block_size: int = 2048,
            vocab_size: int = 32000,
            n_layer: int = 32,
            n_head: int = 32,
            dim: int = 4096,
            intermediate_size: Optional[int] = None,
            n_local_heads: int = -1,
            head_dim: int = 64,
            rope_base: float = 10000.0,
            norm_eps: float = 1e-5,
            uvit_skip_connection: bool = False,
            time_as_token: bool = False,
        ) -> None:
            self.block_size = int(block_size)
            self.vocab_size = int(vocab_size)
            self.n_layer = int(n_layer)
            self.n_head = int(n_head)
            self.dim = int(dim)
            self.n_local_heads = int(n_head if n_local_heads == -1 else n_local_heads)
            self.head_dim = int(head_dim)
            self.rope_base = float(rope_base)
            self.norm_eps = float(norm_eps)
            self.uvit_skip_connection = bool(uvit_skip_connection)
            self.time_as_token = bool(time_as_token)
            if intermediate_size is None:
                hidden_dim = 4 * self.dim
                n_hidden = int(2 * hidden_dim / 3)
                self.intermediate_size = find_multiple(n_hidden, 256)
            else:
                self.intermediate_size = int(intermediate_size)

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-5):
            super().__init__()
            self.eps = float(eps)
            self.weight = nn.Parameter(torch.ones(dim))

        def _norm(self, x):
            return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)

        def forward(self, x):
            output = self._norm(x.float()).type_as(x)
            return output * self.weight

    class Attention(nn.Module):
        def __init__(self, config: ModelArgs) -> None:
            super().__init__()
            assert config.dim % config.n_head == 0
            total_head_dim = (config.n_head + 2 * config.n_local_heads) * config.head_dim
            self.wqkv = nn.Linear(config.dim, total_head_dim, bias=False)
            self.wo = nn.Linear(config.head_dim * config.n_head, config.dim, bias=False)
            self.n_head = config.n_head
            self.head_dim = config.head_dim
            self.n_local_heads = config.n_local_heads
            self.dim = config.dim
            self.kv_cache = None

        def forward(self, x, freqs_cis, mask, input_pos=None, context=None, context_freqs_cis=None):
            bsz, seqlen, _ = x.shape
            kv_size = self.n_local_heads * self.head_dim
            q, k, v = self.wqkv(x).split([kv_size, kv_size, kv_size], dim=-1)
            context_seqlen = seqlen

            q = q.view(bsz, seqlen, self.n_head, self.head_dim)
            k = k.view(bsz, context_seqlen, self.n_local_heads, self.head_dim)
            v = v.view(bsz, context_seqlen, self.n_local_heads, self.head_dim)

            q = apply_rotary_emb(q, freqs_cis)
            k = apply_rotary_emb(k, context_freqs_cis if context_freqs_cis is not None else freqs_cis)

            q, k, v = map(lambda t: t.transpose(1, 2), (q, k, v))
            k = k.repeat_interleave(self.n_head // self.n_local_heads, dim=1)
            v = v.repeat_interleave(self.n_head // self.n_local_heads, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
            y = y.transpose(1, 2).contiguous().view(bsz, seqlen, self.head_dim * self.n_head)
            return self.wo(y)

    class FeedForward(nn.Module):
        def __init__(self, config: ModelArgs) -> None:
            super().__init__()
            self.w1 = nn.Linear(config.dim, config.intermediate_size, bias=False)
            self.w3 = nn.Linear(config.dim, config.intermediate_size, bias=False)
            self.w2 = nn.Linear(config.intermediate_size, config.dim, bias=False)

        def forward(self, x):
            return self.w2(F.silu(self.w1(x)) * self.w3(x))

    class TransformerBlock(nn.Module):
        def __init__(self, config: ModelArgs) -> None:
            super().__init__()
            self.attention = Attention(config)
            self.feed_forward = FeedForward(config)
            self.ffn_norm = AdaptiveLayerNorm(config.dim, RMSNorm(config.dim, eps=config.norm_eps))
            self.attention_norm = AdaptiveLayerNorm(config.dim, RMSNorm(config.dim, eps=config.norm_eps))
            self.has_cross_attention = False
            self.uvit_skip_connection = bool(config.uvit_skip_connection)
            if self.uvit_skip_connection:
                self.skip_in_linear = nn.Linear(config.dim * 2, config.dim)
            self.time_as_token = bool(config.time_as_token)

        def forward(self, x, c, input_pos, freqs_cis, mask, context=None, context_freqs_cis=None,
                    cross_attention_mask=None, skip_in_x=None):
            c = None if self.time_as_token else c
            if self.uvit_skip_connection and skip_in_x is not None:
                x = self.skip_in_linear(torch.cat([x, skip_in_x], dim=-1))
            h = x + self.attention(self.attention_norm(x, c), freqs_cis, mask, input_pos)
            out = h + self.feed_forward(self.ffn_norm(h, c))
            return out

    class Transformer(nn.Module):
        def __init__(self, config: ModelArgs) -> None:
            super().__init__()
            self.config = config
            self.layers = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layer))
            self.norm = AdaptiveLayerNorm(config.dim, RMSNorm(config.dim, eps=config.norm_eps))
            self.freqs_cis = None
            self.max_batch_size = -1
            self.max_seq_length = -1
            self.use_kv_cache = False
            self.uvit_skip_connection = bool(config.uvit_skip_connection)
            self.causal_mask = None

        def setup_caches(self, max_batch_size, max_seq_length, use_kv_cache=False):
            if self.max_seq_length >= max_seq_length and self.max_batch_size >= max_batch_size:
                return
            head_dim = self.config.dim // self.config.n_head
            max_seq_length = find_multiple(int(max_seq_length), 8)
            self.max_seq_length = int(max_seq_length)
            self.max_batch_size = int(max_batch_size)
            dtype = self.norm.project_layer.weight.dtype
            device = self.norm.project_layer.weight.device
            self.freqs_cis = precompute_freqs_cis(
                self.config.block_size, self.config.head_dim, self.config.rope_base, dtype
            ).to(device)
            self.causal_mask = torch.tril(
                torch.ones(self.max_seq_length, self.max_seq_length, dtype=torch.bool)
            ).to(device)
            self.use_kv_cache = bool(use_kv_cache)
            if self.uvit_skip_connection:
                self.layers_emit_skip = [i for i in range(self.config.n_layer) if i < self.config.n_layer // 2]
                self.layers_receive_skip = [i for i in range(self.config.n_layer) if i > self.config.n_layer // 2]
            else:
                self.layers_emit_skip = []
                self.layers_receive_skip = []

        def forward(self, x, c, input_pos=None, mask=None):
            assert self.freqs_cis is not None, "Caches must be initialized first"
            if mask is None:
                mask = self.causal_mask[None, None, input_pos]
                mask = mask[..., input_pos]
            freqs_cis = self.freqs_cis[input_pos]
            skip_in_x_list = []
            for i, layer in enumerate(self.layers):
                if self.uvit_skip_connection and i in self.layers_receive_skip:
                    skip_in_x = skip_in_x_list.pop(-1)
                else:
                    skip_in_x = None
                x = layer(x, c, input_pos, freqs_cis, mask, None, None, None, skip_in_x)
                if self.uvit_skip_connection and i in self.layers_emit_skip:
                    skip_in_x_list.append(x)
            return self.norm(x, c)

    def precompute_freqs_cis(seq_len: int, n_elem: int, base: float = 10000.0,
                             dtype: torch.dtype = torch.bfloat16):
        freqs = 1.0 / (float(base) ** (torch.arange(0, n_elem, 2)[: (n_elem // 2)].float() / n_elem))
        t = torch.arange(seq_len, device=freqs.device)
        freqs = torch.outer(t, freqs)
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
        cache = torch.stack([freqs_cis.real, freqs_cis.imag], dim=-1)
        return cache.to(dtype=dtype)

    def apply_rotary_emb(x, freqs_cis):
        xshaped = x.float().reshape(*x.shape[:-1], -1, 2)
        freqs_cis = freqs_cis.view(1, xshaped.size(1), 1, xshaped.size(3), 2)
        x_out2 = torch.stack(
            [
                xshaped[..., 0] * freqs_cis[..., 0] - xshaped[..., 1] * freqs_cis[..., 1],
                xshaped[..., 1] * freqs_cis[..., 0] + xshaped[..., 0] * freqs_cis[..., 1],
            ],
            -1,
        )
        return x_out2.flatten(3).type_as(x)

    class TimestepEmbedder(nn.Module):
        def __init__(self, hidden_size, frequency_embedding_size=256):
            super().__init__()
            self.mlp = nn.Sequential(
                nn.Linear(frequency_embedding_size, hidden_size, bias=True),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size, bias=True),
            )
            self.frequency_embedding_size = int(frequency_embedding_size)
            self.max_period = 10000
            self.scale = 1000
            half = self.frequency_embedding_size // 2
            freqs = torch.exp(
                -math.log(self.max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
            )
            self.register_buffer("freqs", freqs)

        def timestep_embedding(self, t):
            args = self.scale * t[:, None].float() * self.freqs[None]
            embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
            if self.frequency_embedding_size % 2:
                embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
            return embedding

        def forward(self, t):
            return self.mlp(self.timestep_embedding(t))

    class FinalLayer(nn.Module):
        def __init__(self, hidden_size, patch_size, out_channels):
            super().__init__()
            self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
            self.linear = weight_norm(nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True))
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
            )

        def forward(self, x, c):
            shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
            x = modulate(self.norm_final(x), shift, scale)
            return self.linear(x)

    class DiT(nn.Module):
        """Seed-VC v1 UViT-style conditional flow-matching estimator."""

        def __init__(self, args) -> None:
            super().__init__()
            d = args.DiT
            self.time_as_token = bool(getattr(d, "time_as_token", False))
            self.style_as_token = bool(getattr(d, "style_as_token", False))
            self.uvit_skip_connection = bool(getattr(d, "uvit_skip_connection", False))

            model_args = ModelArgs(
                block_size=16384,
                n_layer=d.depth,
                n_head=d.num_heads,
                dim=d.hidden_dim,
                head_dim=d.hidden_dim // d.num_heads,
                vocab_size=1024,
                uvit_skip_connection=self.uvit_skip_connection,
                time_as_token=self.time_as_token,
            )
            self.transformer = Transformer(model_args)
            self.in_channels = int(d.in_channels)
            self.out_channels = int(d.in_channels)
            self.num_heads = int(d.num_heads)

            self.x_embedder = weight_norm(nn.Linear(self.in_channels, d.hidden_dim, bias=True))
            self.content_type = getattr(d, "content_type", "continuous")
            self.content_codebook_size = int(getattr(d, "content_codebook_size", 1024))
            self.content_dim = int(getattr(d, "content_dim", d.hidden_dim))
            self.cond_embedder = nn.Embedding(self.content_codebook_size, d.hidden_dim)
            self.cond_projection = nn.Linear(self.content_dim, d.hidden_dim, bias=True)
            self.is_causal = bool(getattr(d, "is_causal", False))
            self.t_embedder = TimestepEmbedder(d.hidden_dim)

            input_pos = torch.arange(16384)
            self.register_buffer("input_pos", input_pos)

            self.final_layer_type = getattr(d, "final_layer_type", "mlp")
            self.final_mlp = nn.Sequential(
                nn.Linear(d.hidden_dim, d.hidden_dim),
                nn.SiLU(),
                nn.Linear(d.hidden_dim, self.in_channels),
            )
            self.transformer_style_condition = bool(getattr(d, "style_condition", False))
            self.class_dropout_prob = float(getattr(d, "class_dropout_prob", 0.0))
            self.content_mask_embedder = nn.Embedding(1, d.hidden_dim)
            self.long_skip_connection = bool(getattr(d, "long_skip_connection", False))
            self.skip_linear = nn.Linear(d.hidden_dim + self.in_channels, d.hidden_dim)

            style_dim = int(args.style_encoder.dim)
            self.cond_x_merge_linear = nn.Linear(
                d.hidden_dim + self.in_channels * 2
                + style_dim * int(self.transformer_style_condition) * int(not self.style_as_token),
                d.hidden_dim,
            )
            if self.style_as_token:
                self.style_in = nn.Linear(style_dim, d.hidden_dim)

        def setup_caches(self, max_batch_size: int, max_seq_length: int) -> None:
            self.transformer.setup_caches(max_batch_size, max_seq_length, use_kv_cache=False)

        def forward(self, x, prompt_x, x_lens, t, style, cond, mask_content=False):
            class_dropout = bool(self.training and torch.rand(1) < self.class_dropout_prob)
            if not self.training and mask_content:
                class_dropout = True

            B, _, T = x.size()
            t1 = self.t_embedder(t)
            cond = self.cond_projection(cond)

            x = x.transpose(1, 2)
            prompt_x = prompt_x.transpose(1, 2)
            x_in = torch.cat([x, prompt_x, cond], dim=-1)
            if self.transformer_style_condition and not self.style_as_token:
                x_in = torch.cat([x_in, style[:, None, :].repeat(1, T, 1)], dim=-1)
            if class_dropout:
                x_in[..., self.in_channels:] = x_in[..., self.in_channels:] * 0
            x_in = self.cond_x_merge_linear(x_in)

            if self.style_as_token:
                style_tok = self.style_in(style)
                style_tok = torch.zeros_like(style_tok) if class_dropout else style_tok
                x_in = torch.cat([style_tok.unsqueeze(1), x_in], dim=1)
            if self.time_as_token:
                x_in = torch.cat([t1.unsqueeze(1), x_in], dim=1)

            x_mask = sequence_mask(
                x_lens + int(self.style_as_token) + int(self.time_as_token)
            ).to(x.device).unsqueeze(1)
            input_pos = self.input_pos[: x_in.size(1)]
            x_mask_expanded = (
                x_mask[:, None, :].repeat(1, 1, x_in.size(1), 1) if not self.is_causal else None
            )
            x_res = self.transformer(x_in, t1.unsqueeze(1), input_pos, x_mask_expanded)
            if self.time_as_token:
                x_res = x_res[:, 1:]
            if self.style_as_token:
                x_res = x_res[:, 1:]
            if self.long_skip_connection:
                x_res = self.skip_linear(torch.cat([x_res, x], dim=-1))
            return self.final_mlp(x_res).transpose(1, 2)

    class CFM(nn.Module):
        """Conditional flow matching with the Seed-VC Euler ODE solver."""

        def __init__(self, args) -> None:
            super().__init__()
            self.sigma_min = 1e-6
            self.estimator = None
            self.in_channels = int(args.DiT.in_channels)
            self.reg_loss_type = getattr(args, "reg_loss_type", "l1")
            self.criterion = nn.MSELoss() if self.reg_loss_type == "l2" else nn.L1Loss()
            self.zero_prompt_speech_token = bool(getattr(args.DiT, "zero_prompt_speech_token", False))
            if getattr(args, "dit_type", "DiT") != "DiT":
                raise NotImplementedError(f"Unknown diffusion type {args.dit_type}")
            self.estimator = DiT(args)

        @torch.inference_mode()
        def inference(self, mu, x_lens, prompt, style, f0, n_timesteps,
                      temperature=1.0, inference_cfg_rate=0.5):
            B, T = mu.size(0), mu.size(1)
            z = torch.randn([B, self.in_channels, T], device=mu.device) * temperature
            t_span = torch.linspace(0, 1, int(n_timesteps) + 1, device=mu.device)
            return self.solve_euler(z, x_lens, prompt, mu, style, f0, t_span, inference_cfg_rate)

        def solve_euler(self, x, x_lens, prompt, mu, style, f0, t_span, inference_cfg_rate=0.5):
            t = t_span[0]
            sol = []
            prompt_len = prompt.size(-1)
            prompt_x = torch.zeros_like(x)
            prompt_x[..., :prompt_len] = prompt[..., :prompt_len]
            x[..., :prompt_len] = 0
            if self.zero_prompt_speech_token:
                mu[..., :prompt_len] = 0

            for step in range(1, len(t_span)):
                dt = t_span[step] - t_span[step - 1]
                if inference_cfg_rate > 0:
                    stacked_prompt_x = torch.cat([prompt_x, torch.zeros_like(prompt_x)], dim=0)
                    stacked_style = torch.cat([style, torch.zeros_like(style)], dim=0)
                    stacked_mu = torch.cat([mu, torch.zeros_like(mu)], dim=0)
                    stacked_x = torch.cat([x, x], dim=0)
                    stacked_t = torch.cat([t.unsqueeze(0), t.unsqueeze(0)], dim=0)

                    stacked_dphi_dt = self.estimator(
                        stacked_x, stacked_prompt_x, x_lens, stacked_t, stacked_style, stacked_mu
                    )
                    dphi_dt, cfg_dphi_dt = stacked_dphi_dt.chunk(2, dim=0)
                    dphi_dt = (1.0 + inference_cfg_rate) * dphi_dt - inference_cfg_rate * cfg_dphi_dt
                else:
                    dphi_dt = self.estimator(x, prompt_x, x_lens, t.unsqueeze(0), style, mu)

                x = x + dt * dphi_dt
                t = t + dt
                sol.append(x)
                if step < len(t_span) - 1:
                    dt = t_span[step + 1] - t
                x[:, :, :prompt_len] = 0

            return sol[-1]

    class InterpolateRegulator(nn.Module):
        """Seed-VC length regulator: content features -> target mel frames."""

        def __init__(self, channels=384, sampling_ratios=(1, 1, 1, 1), is_discrete=False,
                     in_channels=1024, codebook_size=1024, out_channels=None, groups=1,
                     n_codebooks=2, f0_condition=False, n_f0_bins=512):
            super().__init__()
            self.sampling_ratios = tuple(sampling_ratios)
            out_channels = out_channels or channels
            model = nn.ModuleList([])
            if len(self.sampling_ratios) > 0:
                self.interpolate = True
                for _ in self.sampling_ratios:
                    model.extend([
                        nn.Conv1d(channels, channels, 3, 1, 1),
                        nn.GroupNorm(groups, channels),
                        nn.Mish(),
                    ])
            else:
                self.interpolate = False
            model.append(nn.Conv1d(channels, out_channels, 1, 1))
            self.model = nn.Sequential(*model)
            self.embedding = nn.Embedding(codebook_size, channels)
            self.is_discrete = bool(is_discrete)
            self.mask_token = nn.Parameter(torch.zeros(1, channels))
            self.n_codebooks = int(n_codebooks)
            if self.n_codebooks > 1:
                self.extra_codebooks = nn.ModuleList(
                    [nn.Embedding(codebook_size, channels) for _ in range(self.n_codebooks - 1)]
                )
                self.extra_codebook_mask_tokens = nn.ParameterList(
                    [nn.Parameter(torch.zeros(1, channels)) for _ in range(self.n_codebooks - 1)]
                )
            self.f0_condition = bool(f0_condition)
            if self.f0_condition:
                self.f0_embedding = nn.Embedding(n_f0_bins, channels)
                self.n_f0_bins = int(n_f0_bins)
            if not self.is_discrete:
                self.content_in_proj = nn.Linear(in_channels, channels)

        def forward(self, x, ylens=None, n_quantizers=None, f0=None):
            if self.is_discrete:
                if x.dim() == 3:
                    x = self.embedding(x[:, 0])
                else:
                    x = self.embedding(x)
            else:
                x = self.content_in_proj(x)
            mask = sequence_mask(ylens).unsqueeze(-1)
            if self.interpolate:
                x = F.interpolate(
                    x.transpose(1, 2).contiguous(), size=int(ylens.max()), mode="nearest"
                )
            else:
                x = x.transpose(1, 2).contiguous()
                mask = mask[:, : x.size(2), :]
                ylens = ylens.clamp(max=x.size(2)).long()
            out = self.model(x).transpose(1, 2).contiguous()
            return out * mask, ylens, None, None, None

    # ------------------------------------------------------------------ HiFT vocoder
    def get_padding(kernel_size, dilation=1):
        return int((kernel_size * dilation - dilation) / 2)

    def init_weights(m, mean=0.0, std=0.01):
        if m.__class__.__name__.find("Conv") != -1:
            m.weight.data.normal_(mean, std)

    class Snake(nn.Module):
        def __init__(self, in_features, alpha=1.0, alpha_trainable=True, alpha_logscale=False):
            super().__init__()
            self.in_features = in_features
            self.alpha_logscale = alpha_logscale
            if alpha_logscale:
                self.alpha = nn.Parameter(torch.zeros(in_features) * alpha)
            else:
                self.alpha = nn.Parameter(torch.ones(in_features) * alpha)
            self.alpha.requires_grad = alpha_trainable
            self.no_div_by_zero = 1e-9

        def forward(self, x):
            alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
            if self.alpha_logscale:
                alpha = torch.exp(alpha)
            return x + (1.0 / (alpha + self.no_div_by_zero)) * torch.sin(x * alpha).pow(2)

    class ResBlock(nn.Module):
        def __init__(self, channels=512, kernel_size=3, dilations=(1, 3, 5)):
            super().__init__()
            self.convs1 = nn.ModuleList()
            self.convs2 = nn.ModuleList()
            for dilation in dilations:
                self.convs1.append(
                    weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=dilation,
                                          padding=get_padding(kernel_size, dilation)))
                )
                self.convs2.append(
                    weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1,
                                          padding=get_padding(kernel_size, 1)))
                )
            self.convs1.apply(init_weights)
            self.convs2.apply(init_weights)
            self.activations1 = nn.ModuleList([Snake(channels) for _ in range(len(self.convs1))])
            self.activations2 = nn.ModuleList([Snake(channels) for _ in range(len(self.convs2))])

        def forward(self, x):
            for idx in range(len(self.convs1)):
                xt = self.activations1[idx](x)
                xt = self.convs1[idx](xt)
                xt = self.activations2[idx](xt)
                xt = self.convs2[idx](xt)
                x = xt + x
            return x

    class SineGen(nn.Module):
        def __init__(self, samp_rate, harmonic_num=0, sine_amp=0.1, noise_std=0.003,
                     voiced_threshold=0):
            super().__init__()
            self.sine_amp = sine_amp
            self.noise_std = noise_std
            self.harmonic_num = harmonic_num
            self.sampling_rate = samp_rate
            self.voiced_threshold = voiced_threshold

        def _f02uv(self, f0):
            return (f0 > self.voiced_threshold).type(torch.float32)

        @torch.no_grad()
        def forward(self, f0):
            F_mat = torch.zeros((f0.size(0), self.harmonic_num + 1, f0.size(-1))).to(f0.device)
            for i in range(self.harmonic_num + 1):
                F_mat[:, i: i + 1, :] = f0 * (i + 1) / self.sampling_rate

            theta_mat = 2 * np.pi * (torch.cumsum(F_mat, dim=-1) % 1)
            u_dist = torch.distributions.uniform.Uniform(low=-np.pi, high=np.pi)
            phase_vec = u_dist.sample(
                sample_shape=(f0.size(0), self.harmonic_num + 1, 1)
            ).to(F_mat.device)
            phase_vec[:, 0, :] = 0

            sine_waves = self.sine_amp * torch.sin(theta_mat + phase_vec)
            uv = self._f02uv(f0)
            noise_amp = uv * self.noise_std + (1 - uv) * self.sine_amp / 3
            noise = noise_amp * torch.randn_like(sine_waves)
            sine_waves = sine_waves * uv + noise
            return sine_waves, uv, noise

    class SourceModuleHnNSF(nn.Module):
        def __init__(self, sampling_rate, upsample_scale, harmonic_num=0, sine_amp=0.1,
                     add_noise_std=0.003, voiced_threshod=0):
            super().__init__()
            self.sine_amp = sine_amp
            self.noise_std = add_noise_std
            self.l_sin_gen = SineGen(sampling_rate, harmonic_num, sine_amp, add_noise_std,
                                     voiced_threshod)
            self.l_linear = nn.Linear(harmonic_num + 1, 1)
            self.l_tanh = nn.Tanh()

        def forward(self, x):
            with torch.no_grad():
                sine_wavs, uv, _ = self.l_sin_gen(x.transpose(1, 2))
                sine_wavs = sine_wavs.transpose(1, 2)
                uv = uv.transpose(1, 2)
            sine_merge = self.l_tanh(self.l_linear(sine_wavs))
            noise = torch.randn_like(uv) * self.sine_amp / 3
            return sine_merge, noise, uv

    def _hann_window(n_fft: int) -> np.ndarray:
        try:
            from scipy.signal import get_window  # type: ignore

            return get_window("hann", n_fft, fftbins=True).astype(np.float32)
        except Exception:  # pragma: no cover - scipy is part of the AI venv
            n = np.arange(n_fft, dtype=np.float64)
            return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / n_fft)).astype(np.float32)

    class HiFTGenerator(nn.Module):
        """HiFTNet generator: neural source filter + iSTFTNet (CosyVoice HiFT)."""

        def __init__(self, in_channels=80, base_channels=512, nb_harmonics=8,
                     sampling_rate=22050, nsf_alpha=0.1, nsf_sigma=0.003,
                     nsf_voiced_threshold=10, upsample_rates=(8, 8),
                     upsample_kernel_sizes=(16, 16), istft_params=None,
                     resblock_kernel_sizes=(3, 7, 11),
                     resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
                     source_resblock_kernel_sizes=(7, 11),
                     source_resblock_dilation_sizes=((1, 3, 5), (1, 3, 5)),
                     lrelu_slope=0.1, audio_limit=0.99, f0_predictor=None):
            super().__init__()
            istft_params = dict(istft_params or {"n_fft": 16, "hop_len": 4})
            self.out_channels = 1
            self.nb_harmonics = nb_harmonics
            self.sampling_rate = sampling_rate
            self.istft_params = istft_params
            self.lrelu_slope = lrelu_slope
            self.audio_limit = audio_limit
            self.num_kernels = len(resblock_kernel_sizes)
            self.num_upsamples = len(upsample_rates)

            self.m_source = SourceModuleHnNSF(
                sampling_rate=sampling_rate,
                upsample_scale=np.prod(upsample_rates) * istft_params["hop_len"],
                harmonic_num=nb_harmonics,
                sine_amp=nsf_alpha,
                add_noise_std=nsf_sigma,
                voiced_threshod=nsf_voiced_threshold,
            )
            self.f0_upsamp = nn.Upsample(scale_factor=np.prod(upsample_rates) * istft_params["hop_len"])
            self.conv_pre = weight_norm(nn.Conv1d(in_channels, base_channels, 7, 1, padding=3))

            self.ups = nn.ModuleList()
            for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
                self.ups.append(
                    weight_norm(
                        nn.ConvTranspose1d(
                            base_channels // (2 ** i),
                            base_channels // (2 ** (i + 1)),
                            k,
                            u,
                            padding=(k - u) // 2,
                        )
                    )
                )

            self.source_downs = nn.ModuleList()
            self.source_resblocks = nn.ModuleList()
            downsample_rates = [1] + list(upsample_rates[::-1][:-1])
            downsample_cum_rates = np.cumprod(downsample_rates)
            for i, (u, k, d) in enumerate(
                zip(downsample_cum_rates[::-1], source_resblock_kernel_sizes,
                    source_resblock_dilation_sizes)
            ):
                if u == 1:
                    self.source_downs.append(
                        nn.Conv1d(istft_params["n_fft"] + 2, base_channels // (2 ** (i + 1)), 1, 1)
                    )
                else:
                    self.source_downs.append(
                        nn.Conv1d(istft_params["n_fft"] + 2, base_channels // (2 ** (i + 1)),
                                  int(u) * 2, int(u), padding=(int(u) // 2))
                    )
                self.source_resblocks.append(ResBlock(base_channels // (2 ** (i + 1)), k, d))

            self.resblocks = nn.ModuleList()
            for i in range(len(self.ups)):
                ch = base_channels // (2 ** (i + 1))
                for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                    self.resblocks.append(ResBlock(ch, k, d))

            self.conv_post = weight_norm(
                nn.Conv1d(ch, istft_params["n_fft"] + 2, 7, 1, padding=3)
            )
            self.ups.apply(init_weights)
            self.conv_post.apply(init_weights)
            self.reflection_pad = nn.ReflectionPad1d((1, 0))
            self.register_buffer(
                "stft_window",
                torch.from_numpy(_hann_window(istft_params["n_fft"])),
                persistent=False,
            )
            self.f0_predictor = f0_predictor

        def _f02source(self, f0):
            f0 = self.f0_upsamp(f0[:, None]).transpose(1, 2)
            har_source, _, _ = self.m_source(f0)
            return har_source.transpose(1, 2)

        def _stft(self, x):
            spec = torch.stft(
                x,
                self.istft_params["n_fft"],
                self.istft_params["hop_len"],
                self.istft_params["n_fft"],
                window=self.stft_window.to(x.device),
                return_complex=True,
            )
            spec = torch.view_as_real(spec)
            return spec[..., 0], spec[..., 1]

        def _istft(self, magnitude, phase):
            magnitude = torch.clip(magnitude, max=1e2)
            real = magnitude * torch.cos(phase)
            img = magnitude * torch.sin(phase)
            return torch.istft(
                torch.complex(real, img),
                self.istft_params["n_fft"],
                self.istft_params["hop_len"],
                self.istft_params["n_fft"],
                window=self.stft_window.to(magnitude.device),
            )

        def forward(self, x, f0=None):
            if f0 is None:
                f0 = self.f0_predictor(x)
            s = self._f02source(f0)
            s_stft_real, s_stft_imag = self._stft(s.squeeze(1))
            s_stft = torch.cat([s_stft_real, s_stft_imag], dim=1)

            x = self.conv_pre(x)
            for i in range(self.num_upsamples):
                x = F.leaky_relu(x, self.lrelu_slope)
                x = self.ups[i](x)
                if i == self.num_upsamples - 1:
                    x = self.reflection_pad(x)

                si = self.source_downs[i](s_stft)
                si = self.source_resblocks[i](si)
                x = x + si

                xs = None
                for j in range(self.num_kernels):
                    if xs is None:
                        xs = self.resblocks[i * self.num_kernels + j](x)
                    else:
                        xs = xs + self.resblocks[i * self.num_kernels + j](x)
                x = xs / self.num_kernels

            x = F.leaky_relu(x)
            x = self.conv_post(x)
            magnitude = torch.exp(x[:, : self.istft_params["n_fft"] // 2 + 1, :])
            phase = torch.sin(x[:, self.istft_params["n_fft"] // 2 + 1:, :])
            x = self._istft(magnitude, phase)
            return torch.clamp(x, -self.audio_limit, self.audio_limit)

        @torch.inference_mode()
        def inference(self, mel, f0=None):
            return self.forward(x=mel, f0=f0)

    class ConvRNNF0Predictor(nn.Module):
        def __init__(self, num_class=1, in_channels=80, cond_channels=512):
            super().__init__()
            self.num_class = num_class
            self.condnet = nn.Sequential(
                weight_norm(nn.Conv1d(in_channels, cond_channels, kernel_size=3, padding=1)),
                nn.ELU(),
                weight_norm(nn.Conv1d(cond_channels, cond_channels, kernel_size=3, padding=1)),
                nn.ELU(),
                weight_norm(nn.Conv1d(cond_channels, cond_channels, kernel_size=3, padding=1)),
                nn.ELU(),
                weight_norm(nn.Conv1d(cond_channels, cond_channels, kernel_size=3, padding=1)),
                nn.ELU(),
                weight_norm(nn.Conv1d(cond_channels, cond_channels, kernel_size=3, padding=1)),
                nn.ELU(),
            )
            self.classifier = nn.Linear(in_features=cond_channels, out_features=self.num_class)

        def forward(self, x):
            x = self.condnet(x)
            x = x.transpose(1, 2)
            return torch.abs(self.classifier(x).squeeze(-1))

    # ------------------------------------------------------------------ CAM++
    def get_nonlinear(config_str, channels):
        nonlinear = nn.Sequential()
        for name in config_str.split("-"):
            if name == "relu":
                nonlinear.add_module("relu", nn.ReLU(inplace=True))
            elif name == "prelu":
                nonlinear.add_module("prelu", nn.PReLU(channels))
            elif name == "batchnorm":
                nonlinear.add_module("batchnorm", nn.BatchNorm1d(channels))
            elif name == "batchnorm_":
                nonlinear.add_module("batchnorm", nn.BatchNorm1d(channels, affine=False))
            else:
                raise ValueError(f"Unexpected module ({name}).")
        return nonlinear

    def statistics_pooling(x, dim=-1, keepdim=False, unbiased=True):
        mean = x.mean(dim=dim)
        std = x.std(dim=dim, unbiased=unbiased)
        stats = torch.cat([mean, std], dim=-1)
        if keepdim:
            stats = stats.unsqueeze(dim=dim)
        return stats

    class StatsPool(nn.Module):
        def forward(self, x, x_lens=None):
            if x_lens is not None:
                stats = []
                for i, x_len in enumerate(x_lens):
                    x_i = x[i, :, :x_len]
                    stats.append(torch.cat([x_i.mean(dim=-1), x_i.std(dim=-1, unbiased=True)], dim=-1))
                return torch.stack(stats, dim=0)
            return statistics_pooling(x)

    class TDNNLayer(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                     dilation=1, bias=False, config_str="batchnorm-relu"):
            super().__init__()
            if padding < 0:
                padding = (kernel_size - 1) // 2 * dilation
            self.linear = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride,
                                    padding=padding, dilation=dilation, bias=bias)
            self.nonlinear = get_nonlinear(config_str, out_channels)

        def forward(self, x):
            return self.nonlinear(self.linear(x))

    class CAMLayer(nn.Module):
        def __init__(self, bn_channels, out_channels, kernel_size, stride, padding,
                     dilation, bias, reduction=2):
            super().__init__()
            self.linear_local = nn.Conv1d(bn_channels, out_channels, kernel_size, stride=stride,
                                          padding=padding, dilation=dilation, bias=bias)
            self.linear1 = nn.Conv1d(bn_channels, bn_channels // reduction, 1)
            self.relu = nn.ReLU(inplace=True)
            self.linear2 = nn.Conv1d(bn_channels // reduction, out_channels, 1)
            self.sigmoid = nn.Sigmoid()

        def forward(self, x):
            y = self.linear_local(x)
            context = x.mean(-1, keepdim=True) + self.seg_pooling(x)
            context = self.relu(self.linear1(context))
            m = self.sigmoid(self.linear2(context))
            return y * m

        def seg_pooling(self, x, seg_len=100, stype="avg"):
            if stype == "avg":
                seg = F.avg_pool1d(x, kernel_size=seg_len, stride=seg_len, ceil_mode=True)
            else:
                seg = F.max_pool1d(x, kernel_size=seg_len, stride=seg_len, ceil_mode=True)
            shape = seg.shape
            seg = seg.unsqueeze(-1).expand(*shape, seg_len).reshape(*shape[:-1], -1)
            return seg[..., : x.shape[-1]]

    class CAMDenseTDNNLayer(nn.Module):
        def __init__(self, in_channels, out_channels, bn_channels, kernel_size, stride=1,
                     dilation=1, bias=False, config_str="batchnorm-relu", memory_efficient=False):
            super().__init__()
            padding = (kernel_size - 1) // 2 * dilation
            self.memory_efficient = memory_efficient
            self.nonlinear1 = get_nonlinear(config_str, in_channels)
            self.linear1 = nn.Conv1d(in_channels, bn_channels, 1, bias=False)
            self.nonlinear2 = get_nonlinear(config_str, bn_channels)
            self.cam_layer = CAMLayer(bn_channels, out_channels, kernel_size, stride=stride,
                                      padding=padding, dilation=dilation, bias=bias)

        def bn_function(self, x):
            return self.linear1(self.nonlinear1(x))

        def forward(self, x):
            x = self.bn_function(x)
            return self.cam_layer(self.nonlinear2(x))

    class CAMDenseTDNNBlock(nn.ModuleList):
        def __init__(self, num_layers, in_channels, out_channels, bn_channels, kernel_size,
                     stride=1, dilation=1, bias=False, config_str="batchnorm-relu",
                     memory_efficient=False):
            super().__init__()
            for i in range(num_layers):
                layer = CAMDenseTDNNLayer(
                    in_channels=in_channels + i * out_channels,
                    out_channels=out_channels,
                    bn_channels=bn_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    dilation=dilation,
                    bias=bias,
                    config_str=config_str,
                    memory_efficient=memory_efficient,
                )
                self.add_module("tdnnd%d" % (i + 1), layer)

        def forward(self, x):
            for layer in self:
                x = torch.cat([x, layer(x)], dim=1)
            return x

    class TransitLayer(nn.Module):
        def __init__(self, in_channels, out_channels, bias=True, config_str="batchnorm-relu"):
            super().__init__()
            self.nonlinear = get_nonlinear(config_str, in_channels)
            self.linear = nn.Conv1d(in_channels, out_channels, 1, bias=bias)

        def forward(self, x):
            return self.linear(self.nonlinear(x))

    class DenseLayer(nn.Module):
        def __init__(self, in_channels, out_channels, bias=False, config_str="batchnorm-relu"):
            super().__init__()
            self.linear = nn.Conv1d(in_channels, out_channels, 1, bias=bias)
            self.nonlinear = get_nonlinear(config_str, out_channels)

        def forward(self, x):
            if x.dim() == 2:
                x = self.linear(x.unsqueeze(dim=-1)).squeeze(dim=-1)
            else:
                x = self.linear(x)
            return self.nonlinear(x)

    class BasicResBlock(nn.Module):
        expansion = 1

        def __init__(self, in_planes, planes, stride=1):
            super().__init__()
            self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=(stride, 1),
                                   padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(planes)
            self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(planes)
            self.shortcut = nn.Sequential()
            if stride != 1 or in_planes != self.expansion * planes:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1,
                              stride=(stride, 1), bias=False),
                    nn.BatchNorm2d(self.expansion * planes),
                )

        def forward(self, x):
            out = F.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            out = out + self.shortcut(x)
            return F.relu(out)

    class FCM(nn.Module):
        def __init__(self, block=BasicResBlock, num_blocks=(2, 2), m_channels=32, feat_dim=80):
            super().__init__()
            self.in_planes = m_channels
            self.conv1 = nn.Conv2d(1, m_channels, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(m_channels)
            self.layer1 = self._make_layer(block, m_channels, num_blocks[0], stride=2)
            self.layer2 = self._make_layer(block, m_channels, num_blocks[1], stride=2)
            self.conv2 = nn.Conv2d(m_channels, m_channels, kernel_size=3, stride=(2, 1),
                                   padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(m_channels)
            self.out_channels = m_channels * (feat_dim // 8)

        def _make_layer(self, block, planes, num_blocks, stride):
            strides = [stride] + [1] * (num_blocks - 1)
            layers = []
            for s in strides:
                layers.append(block(self.in_planes, planes, s))
                self.in_planes = planes * block.expansion
            return nn.Sequential(*layers)

        def forward(self, x):
            x = x.unsqueeze(1)
            out = F.relu(self.bn1(self.conv1(x)))
            out = self.layer1(out)
            out = self.layer2(out)
            out = F.relu(self.bn2(self.conv2(out)))
            shape = out.shape
            return out.reshape(shape[0], shape[1] * shape[2], shape[3])

    class CAMPPlus(nn.Module):
        def __init__(self, feat_dim=80, embedding_size=512, growth_rate=32, bn_size=4,
                     init_channels=128, config_str="batchnorm-relu", memory_efficient=True):
            super().__init__()
            self.head = FCM(feat_dim=feat_dim)
            channels = self.head.out_channels
            # Build the xvector stack explicitly so checkpoint names stay stable.
            xvector = nn.Sequential()
            xvector.add_module(
                "tdnn",
                TDNNLayer(channels, init_channels, 5, stride=2, dilation=1, padding=-1,
                          config_str=config_str),
            )
            channels = init_channels
            for i, (num_layers, kernel_size, dilation) in enumerate(
                zip((12, 24, 16), (3, 3, 3), (1, 2, 2))
            ):
                block = CAMDenseTDNNBlock(
                    num_layers=num_layers,
                    in_channels=channels,
                    out_channels=growth_rate,
                    bn_channels=bn_size * growth_rate,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    config_str=config_str,
                    memory_efficient=memory_efficient,
                )
                xvector.add_module("block%d" % (i + 1), block)
                channels = channels + num_layers * growth_rate
                xvector.add_module(
                    "transit%d" % (i + 1),
                    TransitLayer(channels, channels // 2, bias=False, config_str=config_str),
                )
                channels //= 2
            xvector.add_module("out_nonlinear", get_nonlinear(config_str, channels))
            self.xvector = xvector
            self.stats = StatsPool()
            self.dense = DenseLayer(channels * 2, embedding_size, config_str="batchnorm_")

            for m in self.modules():
                if isinstance(m, (nn.Conv1d, nn.Linear)):
                    nn.init.kaiming_normal_(m.weight.data)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        def forward(self, x, x_lens=None):
            x = x.permute(0, 2, 1)  # (B, T, F) -> (B, F, T)
            x = self.head(x)
            x = self.xvector(x)
            x = self.stats(x, x_lens)
            return self.dense(x)

    return SimpleNamespace(
        torch=torch,
        CFM=CFM,
        InterpolateRegulator=InterpolateRegulator,
        HiFTGenerator=HiFTGenerator,
        ConvRNNF0Predictor=ConvRNNF0Predictor,
        CAMPPlus=CAMPPlus,
    )


# --------------------------------------------------------------------------------------
# Checkpoint helpers
# --------------------------------------------------------------------------------------
def _unwrap_state_dict(obj: Any) -> Dict[str, Any]:
    """Find the tensor state dict inside common checkpoint wrappers."""
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model", "net", "generator", "hift"):
            inner = obj.get(key)
            if isinstance(inner, dict) and inner and all(hasattr(v, "shape") for v in inner.values()):
                return inner
        if obj and all(hasattr(v, "shape") for v in obj.values()):
            return obj
    return {} if not isinstance(obj, dict) else obj


def _strip_prefixes(state: Dict[str, Any]) -> Dict[str, Any]:
    """Strip PyTorch DDP ``module.`` prefix and expose wrapper-stripped aliases.

    Preserves keys like ``model.0.weight`` (used directly by
    :class:`InterpolateRegulator`) while still matching wrapped checkpoints.
    """
    wrapper_prefixes = ("model.", "generator.", "hift.", "campplus.")
    out: Dict[str, Any] = {}
    for key, value in state.items():
        base = key
        while base.startswith("module."):
            base = base[len("module."):]
        out[base] = value
        alt = base
        changed = True
        while changed:
            changed = False
            for prefix in wrapper_prefixes:
                if alt.startswith(prefix):
                    alt = alt[len(prefix):]
                    changed = True
        if alt and alt != base:
            out.setdefault(alt, value)
    return out


def _expand_weight_norm_keys(state: Dict[str, Any]) -> Dict[str, Any]:
    """Support both legacy (weight_g/weight_v) and parametrized weight-norm keys."""
    out = dict(state)
    pairs = (
        (".parametrizations.weight.original0", ".weight_g"),
        (".parametrizations.weight.original1", ".weight_v"),
        (".weight_g", ".parametrizations.weight.original0"),
        (".weight_v", ".parametrizations.weight.original1"),
    )
    for key, value in state.items():
        for suffix, alias_suffix in pairs:
            if key.endswith(suffix):
                out.setdefault(key[: -len(suffix)] + alias_suffix, value)
    return out


def _load_state_dict_filtered(module, state: Dict[str, Any], label: str) -> Tuple[int, int]:
    """Load shape-compatible weights with ``strict=False`` and diagnostic logging."""
    state = _expand_weight_norm_keys(_strip_prefixes(state))
    target = module.state_dict()
    filtered: Dict[str, Any] = {}
    for key, value in state.items():
        ref = target.get(key)
        if ref is None or not hasattr(value, "shape"):
            continue
        if tuple(value.shape) != tuple(ref.shape):
            continue
        filtered[key] = value
    missing = [k for k in target.keys() if k not in filtered]
    unexpected = [k for k in state.keys() if k not in filtered]
    module.load_state_dict(filtered, strict=False)

    total = max(1, len(target))
    matched = len(filtered)
    logger.info(
        "Seed-VC %s: loaded %d/%d tensors (%d missing, %d unexpected)",
        label, matched, total, len(missing), len(unexpected),
    )
    if missing:
        logger.debug("Seed-VC %s missing keys (first 12): %s", label, missing[:12])
    if unexpected:
        logger.debug("Seed-VC %s unexpected keys (first 12): %s", label, unexpected[:12])
    if matched == 0:
        raise RuntimeError(f"Seed-VC {label}: checkpoint does not match the model (0 tensors loaded).")
    if matched < total * 0.5:
        logger.warning(
            "Seed-VC %s: only %d/%d tensors matched; conversion quality may be poor.",
            label, matched, total,
        )
    return matched, total


def _torch_load(path: Path, map_location: str = "cpu") -> Any:
    import torch

    try:
        return torch.load(str(path), map_location=map_location, weights_only=False)
    except TypeError:  # older PyTorch
        return torch.load(str(path), map_location=map_location)


# --------------------------------------------------------------------------------------
# Public engine
# --------------------------------------------------------------------------------------
class SeedVcRealtimeEngine:
    """Instant zero-shot voice cloning engine (Seed-VC v1, tiny multilingual).

    Parameters
    ----------
    models_dir:
        Directory containing the ``seedvc`` model files
        (``DiT_uvit_tat_xlsr_ema.pth``, config YAML, ``campplus_cn_common.bin``,
        ``hift.pt`` and the ``xlsr`` snapshot directory).  Usually
        ``paths.ai_models_dir()``.
    device:
        Torch device string (``"cuda"``, ``"cuda:0"`` or ``"cpu"``).  Falls back
        to CPU when CUDA is unavailable.
    fp16:
        Use FP16 for the flow-matching DiT and the XLSR encoder on CUDA.
    """

    def __init__(self, models_dir: Path, device: str = "cuda", fp16: bool = True) -> None:
        self.models_dir = Path(models_dir)
        self._device_str = str(device or "cuda")
        self._want_fp16 = bool(fp16)
        self._token_bundle: Optional[SimpleNamespace] = None

        # Torch handles (lazy).
        self._torch = None
        self._device = None
        self._fp16 = False
        self._cfm = None
        self._length_reg = None
        self._hift = None
        self._xlsr = None
        self._campplus = None
        self._mel_basis = None
        self._hann = None
        self._kaldi_mel = None

        # Front-end config (updated from the checkpoint YAML).
        self._sr = _AI_SR
        self._hop = _AI_HOP
        self._n_fft = _AI_N_FFT
        self._win = _AI_WIN
        self._n_mels = _AI_N_MELS
        self._fmin = _AI_FMIN
        self._fmax: Optional[float] = _AI_FMAX

        # Tunables (update_params / constructor defaults).
        self.pitch = 0.0
        self.diffusion_steps = _LIVE_STEPS
        self.block_ms = 480.0
        self.extra_time_s = 0.5
        self.cfg_rate = _DEFAULT_CFG_RATE

        # Cached target reference (device tensors).
        self._prompt_mel = None
        self._prompt_cond = None
        self._style = None
        self._prompt_len = 0
        self._voice_info: Dict[str, Any] = {}

        # Streaming state (numpy at 22.05 kHz / 48 kHz).
        self._hist22 = np.zeros(0, dtype=np.float32)
        self._in_acc = np.zeros(0, dtype=np.float32)
        self._out_fifo = np.zeros(0, dtype=np.float32)
        self._prev_tail22 = np.zeros(0, dtype=np.float32)

        self._ready = False
        self._load_lock = None
        self._fail_streak = 0
        self._underrun_streak = 0
        self.last_latency_ms = 0.0

    # ------------------------------------------------------------------ properties
    @property
    def is_ready(self) -> bool:
        """True once models and a target voice are loaded."""
        return bool(self._ready and self._prompt_mel is not None)

    @property
    def voice_loaded(self) -> bool:
        return self._prompt_mel is not None

    @property
    def sample_rate_out(self) -> int:
        return 48000

    @property
    def sample_rate_model(self) -> int:
        return int(self._sr)

    # ------------------------------------------------------------------ lifecycle
    def load_voice(
        self,
        voice_path: Path,
        index_path: Optional[Path] = None,
        f0_method: str = "fcpe",
    ) -> dict:
        """Cache the reference voice embeddings for instant zero-shot cloning.

        Decodes/resamples the reference clip once, then precomputes and caches
        the 22 050 Hz prompt mel, the XLSR prompt condition and the 192-dim
        CAM++ speaker embedding on the GPU.  ``index_path``/``f0_method`` are
        accepted for worker compatibility: Seed-VC performs zero-shot cloning
        without a trained index and predicts F0 internally in the HiFT
        vocoder.
        """
        self._ensure_models()
        torch = self._torch
        device = self._device

        voice_path = Path(voice_path)
        self._voice_info = {}
        if index_path is not None:
            logger.debug("Seed-VC ignores index_path (%s); zero-shot cloning.", index_path)
        if f0_method not in ("fcpe", "rmvpe", "pm", "harvest", "crepe"):
            logger.debug("Seed-VC ignores f0_method=%r; HiFT predicts F0 internally.", f0_method)

        audio, sr = _read_audio(voice_path)
        if audio.size < int(sr * 0.25):
            raise ValueError(f"Reference clip is too short ({audio.size / float(sr):.2f}s): {voice_path}")

        audio = resample_audio(audio, sr, self._sr)
        max_samples = int(self._sr * 25)
        if audio.size > max_samples:
            audio = audio[:max_samples]
        duration_s = audio.size / float(self._sr)
        if duration_s < 3.0:
            logger.warning(
                "Seed-VC reference %s is only %.2fs; 3-25s is recommended for stable timbre.",
                voice_path.name, duration_s,
            )

        with torch.inference_mode():
            prompt_mel = self._mel_torch(torch.from_numpy(audio).to(device))
            prompt_len = int(prompt_mel.size(2))
            if prompt_len < 2:
                raise ValueError(f"Reference clip produced too few mel frames: {voice_path}")

            wav16 = resample_audio(audio, self._sr, _XLSR_SR)
            wav16_t = torch.from_numpy(np.ascontiguousarray(wav16, dtype=np.float32)).to(device)
            feats = self._xlsr_features(wav16_t)
            prompt_cond = self._length_regulate(feats, prompt_len)

            fbank = self._kaldi_fbank(wav16_t)
            fbank = fbank - fbank.mean(dim=0, keepdim=True)
            style = self._campplus(fbank.unsqueeze(0).float()).float()

            if not torch.isfinite(prompt_mel).all():
                prompt_mel = torch.nan_to_num(prompt_mel, nan=0.0, posinf=0.0, neginf=0.0)
            if not torch.isfinite(prompt_cond).all():
                prompt_cond = torch.nan_to_num(prompt_cond, nan=0.0, posinf=0.0, neginf=0.0)
            if not torch.isfinite(style).all():
                style = torch.nan_to_num(style, nan=0.0, posinf=0.0, neginf=0.0)

        self._prompt_mel = prompt_mel.float().contiguous()
        self._prompt_cond = prompt_cond.float().contiguous()
        self._style = style.float().contiguous()
        self._prompt_len = prompt_len
        self._voice_info = {
            "engine": "seed-vc-v1",
            "model": "seed-uvit-tat-xlsr-tiny",
            "voice": voice_path.stem,
            "voice_path": str(voice_path),
            "index_path": str(index_path) if index_path else None,
            "f0_method": str(f0_method),
            "sample_rate": int(self._sr),
            "duration_s": round(float(duration_s), 3),
            "prompt_frames": int(prompt_len),
            "style_dim": int(self._style.size(-1)),
            "multilingual": True,
            "device": str(self._device),
            "fp16": bool(self._fp16),
        }
        self.reset_state()
        logger.info(
            "Seed-VC voice cached: %s (%.2fs, %d mel frames, style dim %d, %s)",
            voice_path.name, duration_s, prompt_len, self._style.size(-1), self._device,
        )
        return dict(self._voice_info)

    def update_params(self, params: dict) -> None:
        """Apply live tunables.  Unknown keys are ignored; values are clamped."""
        if not isinstance(params, dict):
            return
        if "pitch" in params and params["pitch"] is not None:
            self.pitch = float(np.clip(float(params["pitch"]), -24.0, 24.0))
        if "diffusion_steps" in params and params["diffusion_steps"] is not None:
            self.diffusion_steps = int(np.clip(int(params["diffusion_steps"]), 4, 25))
        if "block_ms" in params and params["block_ms"] is not None:
            self.block_ms = float(np.clip(float(params["block_ms"]), 50.0, 2000.0))
        if "extra_time_s" in params and params["extra_time_s"] is not None:
            self.extra_time_s = float(np.clip(float(params["extra_time_s"]), 0.0, 3.0))
        if "cfg_rate" in params and params["cfg_rate"] is not None:
            self.cfg_rate = float(np.clip(float(params["cfg_rate"]), 0.0, 1.5))

    def reset_state(self) -> None:
        """Clear the rolling live audio history (the cached target stays intact)."""
        self._hist22 = np.zeros(0, dtype=np.float32)
        self._in_acc = np.zeros(0, dtype=np.float32)
        self._out_fifo = np.zeros(0, dtype=np.float32)
        self._prev_tail22 = np.zeros(0, dtype=np.float32)
        self._fail_streak = 0
        self._underrun_streak = 0

    def unload(self) -> None:
        """Release every CUDA model and cached reference tensor."""
        self._cfm = None
        self._length_reg = None
        self._hift = None
        self._xlsr = None
        self._campplus = None
        self._mel_basis = None
        self._hann = None
        self._kaldi_mel = None
        self._prompt_mel = None
        self._prompt_cond = None
        self._style = None
        self._prompt_len = 0
        self._voice_info = {}
        self.reset_state()

        torch = self._torch
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                logger.debug("Seed-VC CUDA cache cleanup failed", exc_info=True)
        self._ready = False
        gc.collect()
        logger.info("Seed-VC engine unloaded.")

    # ------------------------------------------------------------------ model loading
    def _ensure_models(self) -> None:
        if self._ready:
            return
        if self._load_lock is None:
            import threading

            self._load_lock = threading.RLock()
        with self._load_lock:
            if self._ready:
                return
            self._load_models()

    def _model_paths(self) -> Dict[str, Path]:
        root = self.models_dir
        return {
            "dit": root / "seedvc" / _MODEL_FILES["dit"],
            "config": root / "seedvc" / _MODEL_FILES["config"],
            "campplus": root / "seedvc" / _MODEL_FILES["campplus"],
            "hift": root / "seedvc" / _MODEL_FILES["hift"],
            "xlsr": root / "seedvc" / _MODEL_FILES["xlsr"],
        }

    def _load_models(self) -> None:
        paths = self._model_paths()
        missing = []
        for key in ("dit", "config", "campplus", "hift"):
            if not paths[key].is_file():
                missing.append(str(paths[key]))
        if not paths["xlsr"].is_dir():
            missing.append(str(paths["xlsr"]))
        if missing:
            raise FileNotFoundError(
                "Seed-VC model files are not installed. Missing: " + ", ".join(missing)
            )

        import yaml  # type: ignore

        torch = _build_torch_models().torch
        self._torch = torch
        self._device = self._resolve_device(torch)
        self._fp16 = bool(self._want_fp16 and self._device.type == "cuda")

        try:
            config = yaml.safe_load(paths["config"].read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Unable to read Seed-VC config {paths['config']}: {exc}") from exc
        if not isinstance(config, dict):
            raise RuntimeError(f"Invalid Seed-VC config: {paths['config']}")

        pre = config.get("preprocess_params", {}) or {}
        spect = pre.get("spect_params", {}) or {}
        self._sr = int(pre.get("sr", _AI_SR))
        self._hop = int(spect.get("hop_length", _AI_HOP))
        self._n_fft = int(spect.get("n_fft", _AI_N_FFT))
        self._win = int(spect.get("win_length", _AI_WIN))
        self._n_mels = int(spect.get("n_mels", _AI_N_MELS))
        self._fmin = float(spect.get("fmin", _AI_FMIN))
        raw_fmax = spect.get("fmax", _AI_FMAX)
        if raw_fmax is None or str(raw_fmax).strip().lower() in ("none", "null", ""):
            self._fmax = None
        else:
            self._fmax = float(raw_fmax)

        if (self._sr, self._hop, self._n_mels) != (_AI_SR, _AI_HOP, _AI_N_MELS):
            logger.warning(
                "Seed-VC config uses sr=%d hop=%d n_mels=%d (expected 22050/256/80); "
                "HiFT vocoder was trained for 22050 Hz.",
                self._sr, self._hop, self._n_mels,
            )

        model_params = _make_namespace(config.get("model_params", {}) or {})
        if not hasattr(model_params, "DiT"):
            raise RuntimeError("Seed-VC config is missing model_params.DiT.")

        self._build_frontends(torch, model_params)

        M = _build_torch_models()
        logger.info(
            "Loading Seed-VC v1 (device=%s, fp16=%s): %s",
            self._device, self._fp16, self.models_dir,
        )

        try:
            # ---- flow-matching DiT + length regulator -----------------------------
            cfm = M.CFM(model_params)
            length_reg = M.InterpolateRegulator(
                channels=int(getattr(model_params.length_regulator, "channels", _AI_HEAD_DIM)),
                sampling_ratios=tuple(getattr(model_params.length_regulator, "sampling_ratios",
                                              (1, 1, 1, 1))),
                is_discrete=bool(getattr(model_params.length_regulator, "is_discrete", False)),
                in_channels=int(getattr(model_params.length_regulator, "in_channels", _XLSR_DIM)),
                codebook_size=int(getattr(model_params.length_regulator, "content_codebook_size", 1024)),
                n_codebooks=int(getattr(model_params.length_regulator, "n_codebooks", 2)),
                f0_condition=bool(getattr(model_params.length_regulator, "f0_condition", False)),
                n_f0_bins=int(getattr(model_params.length_regulator, "n_f0_bins", 512)),
            )

            ckpt = _torch_load(paths["dit"])
            net = ckpt.get("net", ckpt) if isinstance(ckpt, dict) else {}
            if not isinstance(net, dict) or not net:
                raise RuntimeError(f"Seed-VC checkpoint has no 'net' state: {paths['dit']}")

            cfm_state = net.get("cfm")
            if not isinstance(cfm_state, dict):
                cfm_state = {k[len("cfm."):]: v for k, v in net.items() if k.startswith("cfm.")}
            lr_state = net.get("length_regulator")
            if not isinstance(lr_state, dict):
                lr_state = {
                    k[len("length_regulator."):]: v
                    for k, v in net.items()
                    if k.startswith("length_regulator.")
                }

            _load_state_dict_filtered(cfm, cfm_state, "cfm")
            _load_state_dict_filtered(length_reg, lr_state, "length_regulator")

            cfm.eval().to(self._device)
            length_reg.eval().to(self._device)
            if self._fp16:
                cfm.half()
            for p in cfm.parameters():
                p.requires_grad_(False)
            for p in length_reg.parameters():
                p.requires_grad_(False)
            cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
            self._cfm = cfm
            self._length_reg = length_reg

            # ---- multilingual XLSR-300M content encoder ---------------------------
            from transformers import Wav2Vec2Model  # type: ignore

            output_layer = int(getattr(getattr(model_params, "speech_tokenizer", None),
                                       "output_layer", 12) or 12)
            logger.info("Loading XLSR content encoder (%s, layer %d)", paths["xlsr"].name, output_layer)
            xlsr = Wav2Vec2Model.from_pretrained(str(paths["xlsr"]))
            try:
                xlsr.encoder.layers = xlsr.encoder.layers[:output_layer]
                xlsr.config.num_hidden_layers = min(
                    int(getattr(xlsr.config, "num_hidden_layers", output_layer)), output_layer
                )
            except Exception:
                logger.warning("Could not truncate XLSR encoder layers; using full encoder.")
            xlsr.eval().to(self._device)
            if self._fp16:
                xlsr.half()
            for p in xlsr.parameters():
                p.requires_grad_(False)
            self._xlsr = xlsr

            # ---- CAM++ speaker embedding ------------------------------------------
            campplus = M.CAMPPlus(feat_dim=80, embedding_size=_STYLE_DIM)
            cam_state = _unwrap_state_dict(_torch_load(paths["campplus"]))
            cam_state = {
                k.replace("xvector.stats", "stats").replace("xvector.dense", "dense"): v
                for k, v in cam_state.items()
            }
            _load_state_dict_filtered(campplus, cam_state, "campplus")
            campplus.eval().to(self._device)
            for p in campplus.parameters():
                p.requires_grad_(False)
            self._campplus = campplus

            # ---- HiFT vocoder ------------------------------------------------------
            f0_predictor = M.ConvRNNF0Predictor(num_class=1, in_channels=80, cond_channels=512)
            hift = M.HiFTGenerator(
                in_channels=80,
                base_channels=512,
                nb_harmonics=8,
                sampling_rate=self._sr,
                nsf_alpha=0.1,
                nsf_sigma=0.003,
                nsf_voiced_threshold=10,
                upsample_rates=(8, 8),
                upsample_kernel_sizes=(16, 16),
                istft_params={"n_fft": 16, "hop_len": 4},
                resblock_kernel_sizes=(3, 7, 11),
                resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
                source_resblock_kernel_sizes=(7, 11),
                source_resblock_dilation_sizes=((1, 3, 5), (1, 3, 5)),
                lrelu_slope=0.1,
                audio_limit=0.99,
                f0_predictor=f0_predictor,
            )
            hift_state = _unwrap_state_dict(_torch_load(paths["hift"]))
            _load_state_dict_filtered(hift, hift_state, "hift")
            hift.eval().to(self._device)
            # HiFT runs in FP32 (iSTFT stability); it is only ~85 MB.
            for p in hift.parameters():
                p.requires_grad_(False)
            self._hift = hift

        except Exception:
            logger.exception("Seed-VC model loading failed; releasing partial state.")
            self._cfm = None
            self._length_reg = None
            self._hift = None
            self._xlsr = None
            self._campplus = None
            self._mel_basis = None
            self._hann = None
            self._kaldi_mel = None
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            gc.collect()
            raise

        self._ready = True
        logger.info(
            "Seed-VC v1 ready (fp16=%s, XLSR layer %d, %d mel bands).",
            self._fp16, int(getattr(getattr(model_params, "speech_tokenizer", None),
                                     "output_layer", 12) or 12), self._n_mels,
        )

    def _resolve_device(self, torch):
        requested = self._device_str.strip() or "cuda"
        try:
            device = torch.device(requested)
        except Exception:
            logger.warning("Invalid device %r; using CPU.", requested)
            return torch.device("cpu")

        if device.type == "cuda":
            if not torch.cuda.is_available():
                logger.warning("CUDA requested but unavailable; Seed-VC falls back to CPU.")
                return torch.device("cpu")
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            except Exception:
                pass
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
        return device

    def _build_frontends(self, torch, model_params) -> None:
        import numpy as _np

        mel_np = _np.asarray(
            _librosa_mel_basis(self._sr, self._n_fft, self._n_mels, self._fmin, self._fmax),
            dtype=_np.float32,
        )
        kaldi_np = _np.asarray(_kaldi_mel_bins(80, 512, _XLSR_SR, 20.0, 0.0), dtype=_np.float32)
        kaldi_np = _np.pad(kaldi_np, ((0, 0), (0, 1)), mode="constant")

        self._mel_basis = torch.from_numpy(mel_np).to(self._device)
        self._kaldi_mel = torch.from_numpy(kaldi_np).to(self._device)
        self._hann = torch.hann_window(self._win, device=self._device)

    # ------------------------------------------------------------------ front-end math
    def _mel_torch(self, wav):
        torch = self._torch
        y = wav.reshape(1, -1).float()
        if y.size(1) < self._n_fft:
            y = torch.nn.functional.pad(y, (0, self._n_fft - y.size(1)))
        pad = (self._n_fft - self._hop) // 2
        if y.size(1) <= pad + 1:
            y = torch.nn.functional.pad(y, (0, pad + 2 - y.size(1)))
        y = torch.nn.functional.pad(y, (pad, pad), mode="reflect")
        spec = torch.stft(
            y,
            self._n_fft,
            hop_length=self._hop,
            win_length=self._win,
            window=self._hann,
            center=False,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
        mel = torch.matmul(self._mel_basis, mag)
        return torch.log(torch.clamp(mel, min=1e-5)).float()

    def _xlsr_features(self, wav16):
        torch = self._torch
        x = wav16.reshape(1, -1).float()
        if x.size(1) < _XLSR_MIN_SAMPLES:
            x = torch.nn.functional.pad(x, (0, _XLSR_MIN_SAMPLES - x.size(1)))
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, unbiased=False, keepdim=True)
        x = (x - mean) / torch.sqrt(var + 1e-7)

        dtype = next(self._xlsr.parameters()).dtype
        with torch.inference_mode():
            out = self._xlsr(x.to(dtype))
        return out.last_hidden_state.float()

    def _length_regulate(self, feats, frames: int):
        torch = self._torch
        ylens = torch.tensor([int(max(1, frames))], dtype=torch.long, device=self._device)
        with torch.inference_mode():
            out = self._length_reg(feats.float(), ylens=ylens, n_quantizers=3, f0=None)
        return out[0].float()

    def _kaldi_fbank(self, wav16):
        torch = self._torch
        x = wav16.reshape(-1).float()
        frame_len, frame_shift, padded = 400, 160, 512
        if x.numel() < frame_len:
            x = torch.nn.functional.pad(x, (0, frame_len - x.numel()))
        if x.numel() < frame_len + frame_shift:
            x = torch.nn.functional.pad(x, (0, frame_len + frame_shift - x.numel()))

        frames = x.unfold(0, frame_len, frame_shift)
        frames = frames - frames.mean(dim=1, keepdim=True)
        padded_frames = torch.nn.functional.pad(
            frames.unsqueeze(0), (1, 0), mode="replicate"
        ).squeeze(0)
        frames = frames - 0.97 * padded_frames[:, :-1]

        window = torch.hann_window(frame_len, periodic=False, device=x.device, dtype=x.dtype)
        frames = frames * window.pow(0.85)
        frames = torch.nn.functional.pad(frames, (0, padded - frame_len))

        spec = torch.fft.rfft(frames).abs().pow(2.0)
        mel = spec @ self._kaldi_mel.t().to(dtype=spec.dtype)
        eps = torch.finfo(torch.float32).eps
        return torch.clamp(mel, min=eps).log().float()

    # ------------------------------------------------------------------ seed-vc inference
    def _convert_window_torch(self, audio22: np.ndarray, steps: int, cfg_rate: float) -> np.ndarray:
        """Convert a 22 050 Hz window with the cached target reference."""
        torch = self._torch
        device = self._device
        sr = self._sr

        x = np.ascontiguousarray(np.asarray(audio22, dtype=np.float32).reshape(-1))
        target_len = int(x.size)
        if target_len == 0:
            return np.zeros(0, dtype=np.float32)
        if target_len < self._n_fft:
            x = np.pad(x, (0, self._n_fft - target_len))

        x_t = torch.from_numpy(x).to(device).view(1, -1)
        steps = int(np.clip(int(steps), 4, 25))
        pitch = float(self.pitch)

        with torch.inference_mode():
            mel = self._mel_torch(x_t)
            frames = int(mel.size(2))
            if frames < 1:
                return np.zeros(target_len, dtype=np.float32)

            if abs(pitch) > 1e-3:
                # Pitch shift by resampling the source, then let the length
                # regulator restore the original frame count (duration).
                factor = float(2.0 ** (pitch / 12.0))
                step_sr = max(_RESAMPLE_MIN, int(round(sr / factor)))
                shifted = resample_audio(x, sr, step_sr)
                wav16 = resample_audio(shifted, sr, _XLSR_SR)
            else:
                wav16 = resample_audio(x, sr, _XLSR_SR)

            wav16_t = torch.from_numpy(np.ascontiguousarray(wav16, dtype=np.float32)).to(device)
            feats = self._xlsr_features(wav16_t)
            cond = self._length_regulate(feats, frames)

            mu = torch.cat([self._prompt_cond, cond], dim=1).float()
            x_lens = torch.tensor([int(mu.size(1))], dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=self._fp16):
                generated = self._cfm.inference(
                    mu,
                    x_lens,
                    self._prompt_mel,
                    self._style,
                    None,
                    steps,
                    inference_cfg_rate=float(cfg_rate),
                )
            generated = generated[:, :, self._prompt_len:]
            if not torch.isfinite(generated).all():
                generated = torch.nan_to_num(generated, nan=0.0, posinf=0.0, neginf=0.0)

            wave = self._hift(generated.float())
            wave = wave.reshape(-1).detach().float().cpu().numpy()

        wave = np.nan_to_num(np.asarray(wave, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if wave.size < target_len:
            if wave.size == 0:
                return np.zeros(target_len, dtype=np.float32)
            wave = np.pad(wave, (target_len - wave.size, 0), mode="edge")
        return np.ascontiguousarray(wave[:target_len], dtype=np.float32)

    # ------------------------------------------------------------------ live streaming
    def _history_samples(self, block22_len: int) -> int:
        base_s = self.block_ms / 1000.0 + float(self.extra_time_s) + 0.08
        base_s = float(np.clip(base_s, 0.25, 4.0))
        return int(max(int(self._sr * base_s), int(block22_len) + 1024))

    def _convert_live_block(self, block48: np.ndarray) -> np.ndarray:
        block48 = np.ascontiguousarray(np.asarray(block48, dtype=np.float32).reshape(-1))
        n48 = int(block48.size)
        if n48 == 0:
            return np.zeros(0, dtype=np.float32)

        block22 = resample_audio(block48, 48000, self._sr)
        if block22.size == 0:
            return np.zeros(n48, dtype=np.float32)

        self._hist22 = np.concatenate((self._hist22, block22))
        max_hist = self._history_samples(block22.size)
        if self._hist22.size > max_hist:
            self._hist22 = self._hist22[-max_hist:]

        if self._hist22.size < max(512, self._n_fft):
            return np.zeros(n48, dtype=np.float32)

        wave = self._convert_window_torch(self._hist22, self.diffusion_steps, self.cfg_rate)

        need = int(block22.size)
        if wave.size < need:
            wave = np.pad(wave, (need - wave.size, 0), mode="edge")
        tail = np.array(wave[-need:], dtype=np.float32, copy=True)

        fade = int(min(
            max(1, int(self._sr * _LIVE_FADE_MS / 1000.0)),
            max(1, tail.size // 4),
        ))
        if self._prev_tail22.size == 0:
            ramp = (0.5 - 0.5 * np.cos(
                np.pi * (np.arange(fade, dtype=np.float64) + 0.5) / float(fade)
            )).astype(np.float32)
            tail[:fade] *= ramp
        else:
            tail[:fade] = _crossfade_arrays(self._prev_tail22[-fade:], tail[:fade])[:fade]
        self._prev_tail22 = np.array(tail[-fade:], dtype=np.float32, copy=True)

        out48 = resample_audio(tail, self._sr, 48000)
        out48 = _fit_length(out48, n48)
        return soft_limit(out48)

    def process_chunk_48k(self, chunk_48k: np.ndarray) -> np.ndarray:
        """Convert a block of microphone audio in real time.

        The incoming 48 kHz audio is accumulated until ``block_ms`` of input is
        available; the sliding history buffer (``block_ms + extra_time_s``) is
        then converted and the newest portion is returned.  Output is buffered
        so the method always returns exactly ``len(chunk_48k)`` float32 samples
        and never drifts against the microphone clock.
        """
        chunk = np.asarray(chunk_48k, dtype=np.float32).reshape(-1)
        n = int(chunk.size)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        chunk = np.nan_to_num(chunk, nan=0.0, posinf=0.0, neginf=0.0)

        if not self.is_ready:
            return soft_limit(chunk)

        import time

        t0 = time.perf_counter()
        try:
            self._in_acc = np.concatenate((self._in_acc, chunk))
            block_samples = int(max(480, self._sr * 0 + 48000 * self.block_ms / 1000.0))
            max_block = int(48000 * 4.0)

            produced = False
            while self._in_acc.size >= block_samples:
                take = int(min(self._in_acc.size, max(block_samples, min(self._in_acc.size, max_block))))
                block = np.array(self._in_acc[:take], dtype=np.float32, copy=True)
                self._in_acc = self._in_acc[take:]
                out = self._convert_live_block(block)
                if self._out_fifo.size:
                    self._out_fifo = np.concatenate((self._out_fifo, out))
                else:
                    self._out_fifo = out
                produced = True

            # Bound latency/memory if the consumer stops draining.
            max_hold = int(48000 * 2.0)
            if self._out_fifo.size > max_hold:
                self._out_fifo = self._out_fifo[-max_hold:]

            if self._out_fifo.size >= n:
                out = np.array(self._out_fifo[:n], dtype=np.float32, copy=True)
                self._out_fifo = self._out_fifo[n:]
                self._underrun_streak = 0
            else:
                out = _fit_length(self._out_fifo, n)
                self._out_fifo = np.zeros(0, dtype=np.float32)
                if produced or self._underrun_streak == 0:
                    logger.debug("Seed-VC output FIFO underrun (%d/%d samples).", out.size, n)
                self._underrun_streak += 1

            self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
            self._fail_streak = 0
            return soft_limit(out)
        except Exception:
            self._fail_streak += 1
            self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
            if self._fail_streak <= 3:
                logger.exception("Seed-VC live conversion failed; passing audio through.")
            self._in_acc = np.zeros(0, dtype=np.float32)
            self._out_fifo = np.zeros(0, dtype=np.float32)
            return soft_limit(chunk)

    # ------------------------------------------------------------------ offline cloning
    def convert_file(self, src_wav: Path, dst_wav: Path, diffusion_steps: int = 20) -> None:
        """High-quality offline clip voice swap using crossfaded 8 s windows."""
        if not self.is_ready:
            raise RuntimeError("Seed-VC engine has no cached target voice; call load_voice() first.")

        src, sr = _read_audio(src_wav)
        if src.size == 0:
            raise ValueError(f"Source audio is empty: {src_wav}")
        src = resample_audio(src, sr, self._sr)
        total = int(src.size)
        if total == 0:
            raise ValueError(f"Source audio is empty after resampling: {src_wav}")

        steps = int(np.clip(int(diffusion_steps or _OFFLINE_STEPS), 4, 30))
        window = int(self._sr * 8)
        overlap = int(self._sr * 0.5)

        if total <= window:
            starts = [0]
        else:
            hop = max(1, window - overlap)
            starts = []
            pos = 0
            while pos < total:
                starts.append(pos)
                if pos + window >= total:
                    break
                pos += hop

        result = np.zeros(0, dtype=np.float32)
        prev_end = 0
        for start in starts:
            end = min(total, start + window)
            segment = src[start:end]
            if segment.size == 0:
                break
            converted = self._convert_window_torch(
                segment, steps, float(self.cfg_rate)
            )
            converted = _fit_length(converted, int(segment.size))

            if result.size == 0:
                result = converted
                prev_end = end
                continue

            actual_overlap = max(0, prev_end - start)
            fade = int(min(overlap, actual_overlap, result.size, converted.size))
            skip_head = max(0, actual_overlap - fade)
            if fade > 0:
                blended = _crossfade_arrays(
                    result[-fade:], converted[skip_head : skip_head + fade]
                )
                result = np.concatenate((result[:-fade], blended, converted[skip_head + fade :]))
            else:
                result = np.concatenate((result, converted[skip_head:]))
            prev_end = end

        result = _fit_length(result, total)
        result = soft_limit(np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0))
        _write_wav(Path(dst_wav), result, self._sr)
        logger.info(
            "Seed-VC convert_file: %s -> %s (%.2fs, %d steps, %d windows)",
            Path(src_wav).name, Path(dst_wav).name, total / float(self._sr), steps, len(starts),
        )


def _make_namespace(obj: Any) -> Any:
    if isinstance(obj, dict):
        return SimpleNamespace(**{str(k): _make_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_make_namespace(v) for v in obj]
    return obj
