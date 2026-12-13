"""Fairseq-free PyTorch building blocks for RVC v2 (and v1) voice models.

The module is import-safe without PyTorch: every class is defined, but the
constructors raise a clear :class:`RuntimeError` when torch is missing.  The
architecture mirrors the community ``.pth`` checkpoints, i.e. the state-dict
keys look like ``enc_p.*``, ``flow.*``, ``dec.*`` and ``emb_g.*``.

A compact RMVPE pitch extractor (DeepUNet + BiGRU + 360-bin decoder) is also
provided.  It loads ``rmvpe.pt`` best-effort: tensors whose shape does not
match are skipped instead of failing the whole load.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:  # torch is only required at model-construction time.
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - exercised by the base app/tests.
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

    class _StubModule:  # minimal stand-in so class definitions stay valid
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

    class _StubNN:
        Module = _StubModule

    nn = _StubNN()  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

_LRELU_SLOPE = 0.1


def torch_available() -> bool:
    """Return ``True`` when PyTorch could be imported."""
    return bool(_TORCH_AVAILABLE)


def _require_torch() -> Any:
    if not _TORCH_AVAILABLE or torch is None:
        raise RuntimeError(
            "PyTorch is required for the RVC engine; install torch in the "
            "ClipMic AI runtime."
        )
    return torch


_import_torch = _require_torch


# ----------------------------------------------------------------------
# legacy weight-norm convolutions (weight_g / weight_v checkpoint keys)
# ----------------------------------------------------------------------
if _TORCH_AVAILABLE:

    class _WNConv1d(nn.Conv1d):  # type: ignore[misc]
        """``Conv1d`` exposing legacy ``weight_g``/``weight_v`` parameters."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            weight = self.weight.data
            g = weight.norm(dim=(1, 2), keepdim=True)
            del self.weight
            self.register_parameter("weight", None)
            self.weight_g = nn.Parameter(g)
            self.weight_v = nn.Parameter(weight.clone())
            self._wn_baked = False

        def _wn_weight(self) -> Any:
            v = self.weight_v
            return v * (self.weight_g / v.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8))

        def remove_weight_norm(self) -> None:
            if getattr(self, "_wn_baked", False):
                return
            with torch.no_grad():
                baked = self._wn_weight().detach().clone()
            del self.weight_g
            del self.weight_v
            self.weight = nn.Parameter(baked)
            self._wn_baked = True

        def forward(self, x: Any) -> Any:
            weight = self.weight if getattr(self, "_wn_baked", False) else self._wn_weight()
            return self._conv_forward(x, weight, self.bias)

    class _WNConvT1d(nn.ConvTranspose1d):  # type: ignore[misc]
        """``ConvTranspose1d`` exposing legacy ``weight_g``/``weight_v``."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            weight = self.weight.data
            g = weight.norm(dim=(1, 2), keepdim=True)
            del self.weight
            self.register_parameter("weight", None)
            self.weight_g = nn.Parameter(g)
            self.weight_v = nn.Parameter(weight.clone())
            self._wn_baked = False

        def _wn_weight(self) -> Any:
            v = self.weight_v
            return v * (self.weight_g / v.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8))

        def remove_weight_norm(self) -> None:
            if getattr(self, "_wn_baked", False):
                return
            with torch.no_grad():
                baked = self._wn_weight().detach().clone()
            del self.weight_g
            del self.weight_v
            self.weight = nn.Parameter(baked)
            self._wn_baked = True

        def forward(self, x: Any) -> Any:
            weight = self.weight if getattr(self, "_wn_baked", False) else self._wn_weight()
            return F.conv_transpose1d(
                x,
                weight,
                self.bias,
                self.stride,
                self.padding,
                self.output_padding,
                self.groups,
                self.dilation,
            )

else:  # pragma: no cover
    _WNConv1d = None  # type: ignore[assignment]
    _WNConvT1d = None  # type: ignore[assignment]


def _wn_conv1d(*args: Any, **kwargs: Any) -> Any:
    if _WNConv1d is None:
        raise RuntimeError("PyTorch is required for the RVC engine")
    return _WNConv1d(*args, **kwargs)


def _wn_convt1d(*args: Any, **kwargs: Any) -> Any:
    if _WNConvT1d is None:
        raise RuntimeError("PyTorch is required for the RVC engine")
    return _WNConvT1d(*args, **kwargs)


# ----------------------------------------------------------------------
# text encoder (ContentVec -> hidden states)
# ----------------------------------------------------------------------
class LayerNorm(nn.Module):
    """Channel-last layer norm (``gamma``/``beta`` keys match VITS/RVC v2 ``.pth``)."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: Any) -> Any:
        x = x.transpose(1, -1)
        x = F.layer_norm(x, (self.channels,), self.gamma, self.beta, self.eps)
        return x.transpose(1, -1)


class WN(nn.Module):
    """Gated WaveNet used by the residual coupling flow."""

    def __init__(
        self,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        gin_channels: int = 0,
        p_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate
        self.n_layers = n_layers
        self.gin_channels = gin_channels
        self.drop = nn.Dropout(p_dropout)

        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()
        if gin_channels != 0:
            self.cond_layer = _wn_conv1d(gin_channels, 2 * hidden_channels * n_layers, 1)

        for i in range(n_layers):
            dilation = dilation_rate ** i
            padding = int((kernel_size * dilation - dilation) / 2)
            self.in_layers.append(
                _wn_conv1d(hidden_channels, 2 * hidden_channels, kernel_size,
                           dilation=dilation, padding=padding)
            )
            out_ch = 2 * hidden_channels if i < n_layers - 1 else hidden_channels
            self.res_skip_layers.append(_wn_conv1d(hidden_channels, out_ch, 1))

    def forward(self, x: Any, x_mask: Any, g: Optional[Any] = None) -> Any:
        output = torch.zeros_like(x)
        h = self.hidden_channels
        g_cond = self.cond_layer(g) if g is not None and self.gin_channels != 0 else None
        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            if g_cond is not None:
                in_act = x_in + g_cond[:, i * 2 * h:(i + 1) * 2 * h, :]
            else:
                in_act = x_in
            acts = torch.tanh(in_act[:, :h, :]) * torch.sigmoid(in_act[:, h:, :])
            acts = self.drop(acts)
            res_skip = self.res_skip_layers[i](acts)
            if i < self.n_layers - 1:
                x = (x + res_skip[:, :h]) * x_mask
                output = output + res_skip[:, h:]
            else:
                output = output + res_skip
        return output * x_mask

    def remove_weight_norm(self) -> None:
        if hasattr(self, "cond_layer") and hasattr(self.cond_layer, "remove_weight_norm"):
            self.cond_layer.remove_weight_norm()
        for layer in self.in_layers:
            if hasattr(layer, "remove_weight_norm"):
                layer.remove_weight_norm()
        for layer in self.res_skip_layers:
            if hasattr(layer, "remove_weight_norm"):
                layer.remove_weight_norm()


class FFN(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, filter_channels: int,
                 kernel_size: int, p_dropout: float = 0.0) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size, padding=padding)
        self.conv_2 = nn.Conv1d(filter_channels, out_channels, kernel_size, padding=padding)
        self.drop = nn.Dropout(p_dropout)

    def forward(self, x: Any, x_mask: Any) -> Any:
        x = torch.relu(self.conv_1(x * x_mask))
        x = self.drop(x)
        return self.conv_2(x * x_mask) * x_mask


class MultiHeadAttention(nn.Module):
    """Self attention with official VITS/RVC Shaw-style relative position embeddings."""

    def __init__(self, channels: int, out_channels: int, n_heads: int,
                 p_dropout: float = 0.0, window_size: int = 10,
                 heads_share: bool = True) -> None:
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.k_channels = channels // n_heads
        self.window_size = window_size
        self.scale = math.sqrt(self.k_channels)

        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(out_channels, out_channels, 1)
        self.drop = nn.Dropout(p_dropout)

        if window_size is not None:
            n_heads_rel = 1 if heads_share else n_heads
            std = self.k_channels ** -0.5
            self.emb_rel_k = nn.Parameter(
                torch.randn(n_heads_rel, window_size * 2 + 1, self.k_channels) * std
            )
            self.emb_rel_v = nn.Parameter(
                torch.randn(n_heads_rel, window_size * 2 + 1, self.k_channels) * std
            )
        for conv in (self.conv_q, self.conv_k, self.conv_v, self.conv_o):
            nn.init.xavier_uniform_(conv.weight)

    @staticmethod
    def _get_relative_embeddings(relative_embeddings: Any, length: int, window_size: int) -> Any:
        pad_length = max(length - (window_size + 1), 0)
        slice_start = max((window_size + 1) - length, 0)
        slice_end = slice_start + 2 * length - 1
        if pad_length > 0:
            padded = F.pad(relative_embeddings, (0, 0, pad_length, pad_length, 0, 0))
        else:
            padded = relative_embeddings
        return padded[:, slice_start:slice_end]

    @staticmethod
    def _relative_position_to_absolute_position(x: Any) -> Any:
        b, h, length, _ = x.size()
        x = F.pad(x, (0, 1, 0, 0, 0, 0, 0, 0))
        x_flat = x.view(b, h, length * 2 * length)
        x_flat = F.pad(x_flat, (0, length - 1, 0, 0, 0, 0))
        return x_flat.view(b, h, length + 1, 2 * length - 1)[:, :, :length, length - 1:]

    @staticmethod
    def _absolute_position_to_relative_position(x: Any) -> Any:
        b, h, length, _ = x.size()
        x = F.pad(x, (0, length - 1, 0, 0, 0, 0, 0, 0))
        x_flat = x.view(b, h, length * length + length * (length - 1))
        x_flat = F.pad(x_flat, (length, 0, 0, 0, 0, 0))
        return x_flat.view(b, h, length, 2 * length)[:, :, :, 1:]

    def forward(self, x: Any, x_mask: Any) -> Any:
        b, _, t = x.shape
        h, kc = self.n_heads, self.k_channels
        q = self.conv_q(x).view(b, h, kc, t).transpose(2, 3)
        k = self.conv_k(x).view(b, h, kc, t).transpose(2, 3)
        v = self.conv_v(x).view(b, h, kc, t).transpose(2, 3)

        scores = torch.matmul(q / self.scale, k.transpose(-2, -1))
        if self.window_size is not None:
            key_rel = self._get_relative_embeddings(self.emb_rel_k, t, self.window_size)
            rel_logits = torch.matmul(q / self.scale, key_rel.unsqueeze(0).transpose(-2, -1))
            scores = scores + self._relative_position_to_absolute_position(rel_logits)

        attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
        scores = scores.masked_fill(attn_mask == 0, -1e4)
        p_attn = self.drop(F.softmax(scores, dim=-1))
        out = torch.matmul(p_attn, v)

        if self.window_size is not None:
            rel_weights = self._absolute_position_to_relative_position(p_attn)
            val_rel = self._get_relative_embeddings(self.emb_rel_v, t, self.window_size)
            out = out + torch.matmul(rel_weights, val_rel.unsqueeze(0))

        out = out.transpose(2, 3).contiguous().view(b, self.out_channels, t)
        return self.conv_o(out) * x_mask


class Encoder(nn.Module):
    def __init__(self, hidden_channels: int, filter_channels: int, n_heads: int,
                 n_layers: int, kernel_size: int = 1, p_dropout: float = 0.0,
                 window_size: int = 10) -> None:
        super().__init__()
        self.drop = nn.Dropout(p_dropout)
        self.attn_layers = nn.ModuleList()
        self.norm_layers_1 = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        self.norm_layers_2 = nn.ModuleList()
        for _ in range(n_layers):
            self.attn_layers.append(
                MultiHeadAttention(hidden_channels, hidden_channels, n_heads,
                                   p_dropout=p_dropout, window_size=window_size)
            )
            self.norm_layers_1.append(LayerNorm(hidden_channels))
            self.ffn_layers.append(
                FFN(hidden_channels, hidden_channels, filter_channels, kernel_size,
                    p_dropout=p_dropout)
            )
            self.norm_layers_2.append(LayerNorm(hidden_channels))

    def forward(self, x: Any, x_mask: Any) -> Any:
        x = x * x_mask
        for attn, norm1, ffn, norm2 in zip(
            self.attn_layers, self.norm_layers_1, self.ffn_layers, self.norm_layers_2
        ):
            x = norm1(x + self.drop(attn(x, x_mask)))
            x = norm2(x + self.drop(ffn(x, x_mask)))
        return x * x_mask


class TextEncoder(nn.Module):
    def __init__(self, out_channels: int, hidden_channels: int, filter_channels: int,
                 n_heads: int, n_layers: int, kernel_size: int, p_dropout: float,
                 embedding_dim: int = 768, f0: bool = True) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.emb_phone = nn.Linear(embedding_dim, hidden_channels)
        self.lrelu = nn.LeakyReLU(_LRELU_SLOPE)
        self.emb_pitch = nn.Embedding(256, hidden_channels) if f0 else None
        self.encoder = Encoder(hidden_channels, filter_channels, n_heads, n_layers,
                               kernel_size, p_dropout)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, phone: Any, pitch: Optional[Any], lengths: Any) -> Tuple[Any, Any, Any]:
        x = self.emb_phone(phone)
        if self.emb_pitch is not None and pitch is not None:
            x = x + self.emb_pitch(pitch)
        x = self.lrelu(x * math.sqrt(self.hidden_channels)).transpose(1, -1)
        steps = torch.arange(x.size(2), device=x.device).unsqueeze(0)
        x_mask = (steps < lengths.unsqueeze(1)).unsqueeze(1).to(x.dtype)
        x = self.encoder(x, x_mask)
        stats = self.proj(x) * x_mask
        m_p, logs_p = torch.split(stats, self.out_channels, dim=1)
        return m_p, logs_p, x_mask


# ----------------------------------------------------------------------
# flow (invertible residual coupling used at inference)
# ----------------------------------------------------------------------
class Flip(nn.Module):
    def forward(self, x: Any, x_mask: Any, g: Optional[Any] = None,
                reverse: bool = False) -> Any:
        return x.flip([1])


class ResidualCouplingLayer(nn.Module):
    def __init__(self, channels: int, hidden_channels: int, kernel_size: int,
                 dilation_rate: int, n_layers: int, p_dropout: float = 0.0,
                 gin_channels: int = 0, mean_only: bool = False) -> None:
        super().__init__()
        assert channels % 2 == 0
        self.half_channels = channels // 2
        self.mean_only = mean_only
        self.pre = nn.Conv1d(self.half_channels, hidden_channels, 1)
        self.enc = WN(hidden_channels, kernel_size, dilation_rate, n_layers,
                      gin_channels=gin_channels, p_dropout=p_dropout)
        self.post = nn.Conv1d(hidden_channels,
                              self.half_channels * (2 - int(mean_only)), 1)
        self.post.weight.data.zero_()
        self.post.bias.data.zero_()

    def forward(self, x: Any, x_mask: Any, g: Optional[Any] = None,
                reverse: bool = False) -> Any:
        x0, x1 = torch.split(x, [self.half_channels] * 2, 1)
        h = self.enc(self.pre(x0) * x_mask, x_mask, g=g)
        stats = self.post(h) * x_mask
        if self.mean_only:
            m = stats
            logs = torch.zeros_like(m)
        else:
            m, logs = torch.split(stats, self.half_channels, dim=1)
        if not reverse:
            x1 = m + x1 * torch.exp(logs) * x_mask
            return torch.cat([x0, x1], 1), torch.sum(logs, [1, 2])
        return torch.cat([x0, (x1 - m) * torch.exp(-logs) * x_mask], 1)


class ResidualCouplingBlock(nn.Module):
    def __init__(self, channels: int, hidden_channels: int, kernel_size: int,
                 dilation_rate: int, n_layers: int, n_flows: int = 4,
                 gin_channels: int = 0, mean_only: bool = True) -> None:
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(
                ResidualCouplingLayer(channels, hidden_channels, kernel_size,
                                      dilation_rate, n_layers,
                                      gin_channels=gin_channels, mean_only=mean_only)
            )
            self.flows.append(Flip())

    def forward(self, x: Any, x_mask: Any, g: Optional[Any] = None,
                reverse: bool = False) -> Any:
        if not reverse:
            for flow in self.flows:
                x, _ = flow(x, x_mask, g=g, reverse=False)
            return x
        for flow in reversed(self.flows):
            x = flow(x, x_mask, g=g, reverse=True)
        return x

    def remove_weight_norm(self) -> None:
        for flow in self.flows:
            if hasattr(flow, "enc"):
                flow.enc.remove_weight_norm()


# ----------------------------------------------------------------------
# NSF source + HiFi-GAN generator
# ----------------------------------------------------------------------
class SineGen(nn.Module):
    """Harmonic sine excitation, optionally upsampled by the decoder rate."""

    def __init__(self, samp_rate: int, harmonic_num: int = 0, sine_amp: float = 0.1,
                 noise_std: float = 0.003, voiced_threshold: float = 0.0) -> None:
        super().__init__()
        self.samp_rate = int(samp_rate)
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.dim = harmonic_num + 1
        self.voiced_threshold = voiced_threshold

    def forward(self, f0: Any, upp: int = 1) -> Tuple[Any, Any, Any]:
        """Exact official RVC/Applio NSF SineGenerator phase-locked synthesis."""
        with torch.no_grad():
            f0_in = f0.float().unsqueeze(-1)  # [B, T, 1]
            batch_size = int(f0_in.shape[0])
            u = max(1, int(upp))

            # Exact piecewise-constant frame phase increments with wrap-free carry
            # (never sweeps pitch toward 0 Hz at voiced/unvoiced boundaries).
            grid = torch.arange(1, u + 1, dtype=torch.float32, device=f0_in.device)
            phase_inc = (f0_in / float(self.samp_rate)) * grid
            if f0_in.shape[1] > 1:
                phase_rem = torch.fmod(phase_inc[:, :-1, -1:] + 0.5, 1.0) - 0.5
                cum_phase = phase_rem.cumsum(dim=1).fmod(1.0)
                phase_inc = phase_inc + F.pad(cum_phase, (0, 0, 1, 0), mode="constant")
            phase_inc = phase_inc.reshape(batch_size, -1, 1)

            harm = torch.arange(1, self.dim + 1, dtype=torch.float32, device=f0_in.device).reshape(1, 1, -1)
            phase_inc = phase_inc * harm
            if self.dim > 1:
                rand_phase = torch.rand(1, 1, self.dim, device=f0_in.device)
                rand_phase[..., 0] = 0.0
                phase_inc = phase_inc + rand_phase
            sine_waves = torch.sin(2.0 * math.pi * phase_inc) * self.sine_amp

            uv_frame = (f0_in > self.voiced_threshold).float()
            if u > 1:
                uv = F.interpolate(
                    uv_frame.transpose(2, 1), scale_factor=float(u), mode="nearest"
                ).transpose(2, 1)
            else:
                uv = uv_frame
            noise_amp = uv * self.noise_std + (1.0 - uv) * (self.sine_amp / 3.0)
            noise = noise_amp * torch.randn_like(sine_waves)
            sine = sine_waves * uv + noise
            dtype = self.l_linear.weight.dtype if hasattr(self, "l_linear") else sine.dtype
        return sine.to(dtype), uv.squeeze(-1).to(dtype), noise.to(dtype)


class SourceModuleHnNSF(nn.Module):
    def __init__(self, sampling_rate: int, harmonic_num: int = 0, sine_amp: float = 0.1,
                 add_noise_std: float = 0.003, voiced_threshold: float = 0.0) -> None:
        super().__init__()
        self.l_sin_gen = SineGen(sampling_rate, harmonic_num, sine_amp,
                                 add_noise_std, voiced_threshold)
        self.l_linear = nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = nn.Tanh()

    def forward(self, x: Any, upp: int = 1) -> Tuple[Any, Any, Any]:
        sine_wavs, uv, _ = self.l_sin_gen(x, upp)
        sine_wavs = sine_wavs.to(self.l_linear.weight.dtype)
        uv = uv.to(self.l_linear.weight.dtype)
        return self.l_tanh(self.l_linear(sine_wavs)), uv, None


class ResBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3,
                 dilation: Tuple[int, ...] = (1, 3, 5)) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        for d in dilation:
            self.convs1.append(_wn_conv1d(channels, channels, kernel_size, 1,
                                          dilation=d, padding=(kernel_size * d - d) // 2))
            self.convs2.append(_wn_conv1d(channels, channels, kernel_size, 1,
                                          dilation=1, padding=(kernel_size - 1) // 2))

    def forward(self, x: Any) -> Any:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, _LRELU_SLOPE)
            xt = c2(F.leaky_relu(c1(xt), _LRELU_SLOPE))
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for conv in self.convs1:
            if hasattr(conv, "remove_weight_norm"):
                conv.remove_weight_norm()
        for conv in self.convs2:
            if hasattr(conv, "remove_weight_norm"):
                conv.remove_weight_norm()


class ResBlock2(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3,
                 dilation: Tuple[int, ...] = (1, 3)) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        for d in dilation:
            self.convs.append(_wn_conv1d(channels, channels, kernel_size, 1,
                                         dilation=d, padding=(kernel_size * d - d) // 2))

    def forward(self, x: Any) -> Any:
        for conv in self.convs:
            x = conv(F.leaky_relu(x, _LRELU_SLOPE)) + x
        return x

    def remove_weight_norm(self) -> None:
        for conv in self.convs:
            if hasattr(conv, "remove_weight_norm"):
                conv.remove_weight_norm()


def _resblock(name: str) -> Any:
    return ResBlock1 if str(name) == "1" else ResBlock2


class Generator(nn.Module):
    """Plain HiFi-GAN generator (RVC f0-free models)."""

    def __init__(self, initial_channel: int, resblock: str,
                 resblock_kernel_sizes: Any, resblock_dilation_sizes: Any,
                 upsample_rates: Any, upsample_initial_channel: int,
                 upsample_kernel_sizes: Any, gin_channels: int = 0) -> None:
        super().__init__()
        block = _resblock(resblock)
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.conv_pre = nn.Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                _wn_convt1d(upsample_initial_channel // (2 ** i),
                            upsample_initial_channel // (2 ** (i + 1)),
                            k, u, padding=(k - u) // 2)
            )
        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(block(ch, k, d))
        self.conv_post = nn.Conv1d(ch, 1, 7, 1, padding=3, bias=False)
        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1)

    def forward(self, x: Any, g: Optional[Any] = None) -> Any:
        x = self.conv_pre(x)
        if g is not None and hasattr(self, "cond"):
            x = x + self.cond(g)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, _LRELU_SLOPE)
            x = self.ups[i](x)
            xs = None
            for j in range(self.num_kernels):
                part = self.resblocks[i * self.num_kernels + j](x)
                xs = part if xs is None else xs + part
            x = xs / self.num_kernels
        x = self.conv_post(F.leaky_relu(x))
        return torch.tanh(x)

    def remove_weight_norm(self) -> None:
        for up in self.ups:
            if hasattr(up, "remove_weight_norm"):
                up.remove_weight_norm()
        for rb in self.resblocks:
            if hasattr(rb, "remove_weight_norm"):
                rb.remove_weight_norm()


class GeneratorNSF(Generator):
    """HiFi-GAN generator with the NSF harmonic source injected per block."""

    def __init__(self, initial_channel: int, resblock: str,
                 resblock_kernel_sizes: Any, resblock_dilation_sizes: Any,
                 upsample_rates: Any, upsample_initial_channel: int,
                 upsample_kernel_sizes: Any, gin_channels: int = 0,
                 sr: int = 40000, is_half: bool = False) -> None:
        super().__init__(initial_channel, resblock, resblock_kernel_sizes,
                         resblock_dilation_sizes, upsample_rates,
                         upsample_initial_channel, upsample_kernel_sizes,
                         gin_channels=gin_channels)
        self.upp = int(np.prod(upsample_rates))
        self.m_source = SourceModuleHnNSF(sampling_rate=sr, harmonic_num=0,
                                          sine_amp=0.1, add_noise_std=0.003)
        self.noise_convs = nn.ModuleList()
        for i in range(len(upsample_rates)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            if i + 1 < len(upsample_rates):
                stride = int(np.prod(upsample_rates[i + 1:]))
                self.noise_convs.append(nn.Conv1d(1, ch, stride * 2, stride=stride,
                                                  padding=stride // 2))
            else:
                self.noise_convs.append(nn.Conv1d(1, ch, 1))

    def forward(self, x: Any, f0: Any, g: Optional[Any] = None) -> Any:
        har_source, _, _ = self.m_source(f0, self.upp)
        har_source = har_source.transpose(1, 2)
        target = x.shape[-1] * self.upp
        if har_source.shape[-1] < target:
            har_source = F.pad(har_source, (0, target - har_source.shape[-1]))
        else:
            har_source = har_source[..., :target]

        x = self.conv_pre(x)
        if g is not None and hasattr(self, "cond"):
            x = x + self.cond(g)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, _LRELU_SLOPE)
            x = self.ups[i](x)
            x = x + self.noise_convs[i](har_source)
            xs = None
            for j in range(self.num_kernels):
                part = self.resblocks[i * self.num_kernels + j](x)
                xs = part if xs is None else xs + part
            x = xs / self.num_kernels
        x = self.conv_post(F.leaky_relu(x))
        return torch.tanh(x)


# ----------------------------------------------------------------------
# full RVC synthesizers
# ----------------------------------------------------------------------
class SynthesizerTrnMs768NSFsid(nn.Module):
    """RVC v2 generator (768-dim ContentVec, pitch conditioned, NSF)."""

    def __init__(self, spec_channels: int, segment_size: int, inter_channels: int,
                 hidden_channels: int, filter_channels: int, n_heads: int,
                 n_layers: int, kernel_size: int, p_dropout: float, resblock: str,
                 resblock_kernel_sizes: Any, resblock_dilation_sizes: Any,
                 upsample_rates: Any, upsample_initial_channel: int,
                 upsample_kernel_sizes: Any, spk_embed_dim: int,
                 gin_channels: int, sr: int, in_channels: int = 768,
                 **kwargs: Any) -> None:
        super().__init__()
        _require_torch()
        self.sr = int(sr)
        self.use_f0 = True
        self.in_channels = int(in_channels)
        self.enc_p = TextEncoder(
            inter_channels, hidden_channels, filter_channels, n_heads, n_layers,
            kernel_size, p_dropout, embedding_dim=self.in_channels, f0=True,
        )
        self.dec = GeneratorNSF(
            inter_channels, resblock, resblock_kernel_sizes, resblock_dilation_sizes,
            upsample_rates, upsample_initial_channel, upsample_kernel_sizes,
            gin_channels=gin_channels, sr=self.sr,
            is_half=bool(kwargs.get("is_half", False)),
        )
        self.flow = ResidualCouplingBlock(
            inter_channels, hidden_channels, 5, 1, 3, gin_channels=gin_channels,
            mean_only=bool(kwargs.get("mean_only", True)),
        )
        self.emb_g = nn.Embedding(spk_embed_dim, gin_channels)

    def infer(self, phone: Any, phone_lengths: Any, pitch: Any, nsff0: Any,
              sid: Any, rate: Optional[Any] = None,
              return_length: Optional[int] = None) -> Tuple[Any, Any, Any]:
        g = self.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths)
        z_p = (m_p + torch.exp(logs_p) * torch.randn_like(m_p) * 0.66666) * x_mask
        z = self.flow(z_p, x_mask, g=g, reverse=True)
        z_in = z * x_mask
        if return_length is not None and 0 < int(return_length) < int(z_in.shape[-1]):
            keep = int(return_length)
            z_in = z_in[..., -keep:]
            nsff0 = nsff0[..., -keep:]
        audio = self.dec(z_in, nsff0, g=g)
        return audio, x_mask, (z, z_p, m_p, logs_p)

    def remove_weight_norm(self) -> None:
        self.dec.remove_weight_norm()
        self.flow.remove_weight_norm()


class SynthesizerTrnMs768NSFsid_nono(nn.Module):
    """RVC v2 generator without pitch conditioning (plain HiFi-GAN decoder)."""

    def __init__(self, spec_channels: int, segment_size: int, inter_channels: int,
                 hidden_channels: int, filter_channels: int, n_heads: int,
                 n_layers: int, kernel_size: int, p_dropout: float, resblock: str,
                 resblock_kernel_sizes: Any, resblock_dilation_sizes: Any,
                 upsample_rates: Any, upsample_initial_channel: int,
                 upsample_kernel_sizes: Any, spk_embed_dim: int,
                 gin_channels: int, sr: int, in_channels: int = 768,
                 **kwargs: Any) -> None:
        super().__init__()
        _require_torch()
        self.sr = int(sr)
        self.use_f0 = False
        self.in_channels = int(in_channels)
        self.enc_p = TextEncoder(
            inter_channels, hidden_channels, filter_channels, n_heads, n_layers,
            kernel_size, p_dropout, embedding_dim=self.in_channels, f0=False,
        )
        self.dec = Generator(
            inter_channels, resblock, resblock_kernel_sizes, resblock_dilation_sizes,
            upsample_rates, upsample_initial_channel, upsample_kernel_sizes,
            gin_channels=gin_channels,
        )
        self.flow = ResidualCouplingBlock(
            inter_channels, hidden_channels, 5, 1, 3, gin_channels=gin_channels,
            mean_only=bool(kwargs.get("mean_only", True)),
        )
        self.emb_g = nn.Embedding(spk_embed_dim, gin_channels)

    def infer(self, phone: Any, phone_lengths: Any, sid: Any,
              rate: Optional[Any] = None,
              return_length: Optional[int] = None) -> Tuple[Any, Any, Any]:
        g = self.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = self.enc_p(phone, None, phone_lengths)
        z_p = (m_p + torch.exp(logs_p) * torch.randn_like(m_p) * 0.66666) * x_mask
        z = self.flow(z_p, x_mask, g=g, reverse=True)
        z_in = z * x_mask
        if return_length is not None and 0 < int(return_length) < int(z_in.shape[-1]):
            keep = int(return_length)
            z_in = z_in[..., -keep:]
        audio = self.dec(z_in, g=g)
        return audio, x_mask, (z, z_p, m_p, logs_p)

    def remove_weight_norm(self) -> None:
        self.dec.remove_weight_norm()
        self.flow.remove_weight_norm()


def build_synthesizer(sr: int = 40000, f0: bool = True, in_channels: int = 768,
                      **overrides: Any) -> Any:
    """Build an RVC v2 generator with sane per-rate defaults."""
    sr = int(sr or 40000)
    cfg: Dict[str, Any] = dict(
        spec_channels=1024, segment_size=32, inter_channels=192,
        hidden_channels=192, filter_channels=768, n_heads=2, n_layers=6,
        kernel_size=3, p_dropout=0.0, resblock="1",
        resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        upsample_rates=[10, 10, 2, 2], upsample_initial_channel=512,
        upsample_kernel_sizes=[16, 16, 4, 4], spk_embed_dim=109,
        gin_channels=256, sr=sr, in_channels=int(in_channels),
    )
    if sr >= 48000:
        cfg.update(upsample_rates=[12, 10, 2, 2], upsample_kernel_sizes=[24, 20, 4, 4])
    elif sr <= 32000:
        cfg.update(upsample_rates=[8, 8, 2, 2], upsample_kernel_sizes=[16, 16, 4, 4])
    for key, value in overrides.items():
        if value is not None and key in cfg:
            cfg[key] = value
    cls = SynthesizerTrnMs768NSFsid if f0 else SynthesizerTrnMs768NSFsid_nono
    return cls(**cfg)


def load_matching_state_dict(model: Any, state_dict: Any) -> Tuple[int, int]:
    """Load every tensor whose key/shape matches, skipping the rest.

    Returns ``(loaded, skipped)`` counts so callers can log a partial load
    (community checkpoints contain training-only branches such as ``enc_q``).
    """
    if not isinstance(state_dict, dict):
        raise TypeError("state_dict must be a mapping")
    own = model.state_dict()
    matched: Dict[str, Any] = {}
    skipped = 0
    for key, value in state_dict.items():
        name = key[7:] if key.startswith("module.") else key
        target = own.get(name)
        try:
            same = target is not None and tuple(target.shape) == tuple(value.shape)
        except Exception:
            same = False
        if same:
            matched[name] = value
        else:
            skipped += 1
    model.load_state_dict(matched, strict=False)
    return len(matched), skipped


# ----------------------------------------------------------------------
# RMVPE pitch extractor (compact DeepUNet + BiGRU + 360-bin decoder)
# ----------------------------------------------------------------------
class _ConvBlockRes(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, momentum: float = 0.01) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(inplace=True),
        )
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else None
        )

    def forward(self, x: Any) -> Any:
        out = self.conv(x)
        return out + (self.shortcut(x) if self.shortcut is not None else x)


class _ResEncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: Any,
                 n_blocks: int = 4, momentum: float = 0.01) -> None:
        super().__init__()
        self.n_blocks = int(n_blocks)
        self.kernel_size = kernel_size
        self.conv = nn.ModuleList()
        self.conv.append(_ConvBlockRes(in_channels, out_channels, momentum))
        for _ in range(self.n_blocks - 1):
            self.conv.append(_ConvBlockRes(out_channels, out_channels, momentum))
        self.pool = nn.AvgPool2d(kernel_size=kernel_size) if kernel_size is not None else None

    def forward(self, x: Any) -> Any:
        for block in self.conv:
            x = block(x)
        if self.pool is not None:
            return x, self.pool(x)
        return x


class _Encoder(nn.Module):
    def __init__(self, in_channels: int, in_size: int, n_encoders: int,
                 kernel_size: Any, n_blocks: int, out_channels: int = 16,
                 momentum: float = 0.01) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.layers = nn.ModuleList()
        self.latent_channels = []
        for _ in range(n_encoders):
            self.layers.append(
                _ResEncoderBlock(in_channels, out_channels, kernel_size, n_blocks, momentum)
            )
            self.latent_channels.append([out_channels, in_size])
            in_channels = out_channels
            out_channels *= 2
            in_size //= 2
        self.out_size = in_size
        self.out_channel = out_channels

    def forward(self, x: Any) -> Tuple[Any, List[Any]]:
        skips = []
        x = self.bn(x)
        for layer in self.layers:
            t, x = layer(x)
            skips.append(t)
        return x, skips


class _Intermediate(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, n_inters: int,
                 n_blocks: int, momentum: float = 0.01) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(_ResEncoderBlock(in_channels, out_channels, None, n_blocks, momentum))
        for _ in range(n_inters - 1):
            self.layers.append(_ResEncoderBlock(out_channels, out_channels, None, n_blocks, momentum))

    def forward(self, x: Any) -> Any:
        for layer in self.layers:
            x = layer(x)
        return x


class _ResDecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: Any,
                 n_blocks: int = 4, momentum: float = 0.01) -> None:
        super().__init__()
        out_padding = (0, 1) if stride == (1, 2) else (1, 1)
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=(3, 3),
                stride=stride,
                padding=(1, 1),
                output_padding=out_padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        self.conv2 = nn.ModuleList()
        self.conv2.append(_ConvBlockRes(out_channels * 2, out_channels, momentum))
        for _ in range(n_blocks - 1):
            self.conv2.append(_ConvBlockRes(out_channels, out_channels, momentum))

    def forward(self, x: Any, concat_tensor: Any) -> Any:
        x = self.conv1(x)
        if x.shape[-2:] != concat_tensor.shape[-2:]:
            x = F.interpolate(x, size=concat_tensor.shape[-2:], mode="nearest")
        x = torch.cat((x, concat_tensor), dim=1)
        for block in self.conv2:
            x = block(x)
        return x


class _Decoder(nn.Module):
    def __init__(self, in_channels: int, n_decoders: int, stride: Any,
                 n_blocks: int, momentum: float = 0.01) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_decoders):
            out_channels = in_channels // 2
            self.layers.append(_ResDecoderBlock(in_channels, out_channels, stride, n_blocks, momentum))
            in_channels = out_channels

    def forward(self, x: Any, skips: List[Any]) -> Any:
        for i, layer in enumerate(self.layers):
            x = layer(x, skips[-1 - i])
        return x


class _DeepUnet(nn.Module):
    """Exact RMVPE 5-level U-Net matching ``rmvpe.pt`` (741/741 tensors)."""

    def __init__(self, kernel_size: Any = (2, 2), n_blocks: int = 4,
                 en_de_layers: int = 5, inter_layers: int = 4,
                 in_channels: int = 1, en_out_channels: int = 16) -> None:
        super().__init__()
        self.encoder = _Encoder(in_channels, 128, en_de_layers, kernel_size, n_blocks, en_out_channels)
        self.intermediate = _Intermediate(
            self.encoder.out_channel // 2, self.encoder.out_channel, inter_layers, n_blocks
        )
        self.decoder = _Decoder(self.encoder.out_channel, en_de_layers, kernel_size, n_blocks)

    def forward(self, x: Any) -> Any:
        x, skips = self.encoder(x)
        x = self.intermediate(x)
        return self.decoder(x, skips)


class _BiGRU(nn.Module):
    def __init__(self, in_dim: int, hidden: int, n_layers: int) -> None:
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, num_layers=max(1, n_layers),
                          batch_first=True, bidirectional=True)

    def forward(self, x: Any) -> Any:
        return self.gru(x)[0]


class _RmvpeModel(nn.Module):
    """Exact RMVPE E2E salience model: ``[b, 1, T, 128]`` mel -> ``[b, T, 360]``."""

    def __init__(self, n_mels: int = 128, n_classes: int = 360,
                 n_gru: int = 1, inter_layers: int = 4) -> None:
        super().__init__()
        self.unet = _DeepUnet((2, 2), 4, 5, inter_layers, 1, 16)
        self.cnn = nn.Conv2d(16, 3, (3, 3), padding=(1, 1))
        self.fc = nn.Sequential(
            _BiGRU(3 * n_mels, 256, n_gru),
            nn.Linear(512, n_classes),
            nn.Dropout(0.25),
            nn.Sigmoid(),
        )

    def forward(self, mel: Any) -> Any:
        x = self.cnn(self.unet(mel))
        x = x.transpose(1, 2).flatten(-2)
        return self.fc(x)


def _htk_hz_to_mel(freq: Any) -> Any:
    return 2595.0 * np.log10(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def _htk_mel_to_hz(mel: Any) -> Any:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def _mel_filterbank(sr: int = 16000, n_fft: int = 1024, n_mels: int = 128,
                    fmin: float = 30.0, fmax: float = 8000.0) -> np.ndarray:
    """HTK mel filterbank with Slaney normalization matching librosa/RMVPE."""
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    hz = _htk_mel_to_hz(np.linspace(_htk_hz_to_mel(fmin), _htk_hz_to_mel(fmax), n_mels + 2))
    bank = np.zeros((n_mels, freqs.size), dtype=np.float32)
    for i in range(n_mels):
        lo, ctr, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - lo) / max(ctr - lo, 1e-9)
        down = (hi - freqs) / max(hi - ctr, 1e-9)
        enorm = 2.0 / max(hi - lo, 1e-9)
        bank[i] = np.maximum(0.0, np.minimum(up, down)) * enorm
    return bank


def _decode_cents(salience: np.ndarray, thred: float = 0.03) -> np.ndarray:
    """Local-average decoding of the 360-bin salience map into cents."""
    frames = int(salience.shape[0])
    out = np.zeros(frames, dtype=np.float32)
    if frames == 0:
        return out
    padded = np.pad(salience.astype(np.float32), ((0, 0), (4, 4)))
    center = np.argmax(salience, axis=1).astype(np.int64) + 4
    offsets = np.arange(-4, 5)
    idx = center[:, None] + offsets[None, :]
    window = np.take_along_axis(padded, idx, axis=1)
    cents = 20.0 * np.arange(-4, 364, dtype=np.float64) + 1997.3794084376191
    mapping = cents[idx]
    weight = window.sum(axis=1)
    valid = (weight > 1e-6) & (window.max(axis=1) > thred)
    out[valid] = (window[valid] * mapping[valid]).sum(axis=1) / weight[valid]
    return out


class RMVPEPitchExtractor:
    """RMVPE f0 estimator returning 10 ms frames (Hz) from 16 kHz audio."""

    def __init__(self, model_path: Any, device: str = "cuda", is_half: bool = False,
                 hop_length: int = 160, n_mels: int = 128) -> None:
        torch_ = _require_torch()
        self._torch = torch_
        self.model_path = Path(model_path)
        self.device = "cuda" if str(device).startswith("cuda") and torch_.cuda.is_available() else "cpu"
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.model = _RmvpeModel(n_mels=self.n_mels)
        self.loaded_keys = 0
        self.skipped_keys = 0
        if self.model_path.is_file():
            try:
                state = torch_.load(str(self.model_path), map_location="cpu", weights_only=False)
            except TypeError:
                state = torch_.load(str(self.model_path), map_location="cpu")
            if isinstance(state, dict):
                for key in ("model", "state_dict", "weight", "net_g"):
                    if isinstance(state.get(key), dict):
                        state = state[key]
                        break
            self.loaded_keys, self.skipped_keys = load_matching_state_dict(self.model, state)
        self.model.eval().to(self.device)
        if is_half and self.device == "cuda":
            self.model.half()
        self._half = is_half and self.device == "cuda"
        self._mel_basis = torch_.from_numpy(_mel_filterbank(n_mels=self.n_mels)).float().to(self.device)
        self._hann_window = torch_.hann_window(1024, device=self.device)

    def _mel(self, audio16: np.ndarray) -> Any:
        torch_ = self._torch
        wav = torch_.from_numpy(np.ascontiguousarray(audio16, dtype=np.float32)).to(self.device)
        spec = torch_.stft(wav, n_fft=1024, hop_length=self.hop_length, win_length=1024,
                           window=self._hann_window, center=True, pad_mode="reflect",
                           return_complex=True)
        mag = spec.abs()
        mel = torch_.matmul(self._mel_basis, mag).clamp_min(1e-5).log()
        # Official RMVPE expects [B, 1, T, n_mels]
        return mel.transpose(-1, -2).unsqueeze(0).unsqueeze(0)

    def infer(self, audio16: np.ndarray) -> np.ndarray:
        """Return f0 in Hz, one value per 10 ms frame."""
        wav = np.ascontiguousarray(np.asarray(audio16, dtype=np.float32).reshape(-1))
        if wav.size < 1024:
            wav = np.pad(wav, (0, 1024 - wav.size))
        with self._torch.inference_mode():
            mel = self._mel(wav)  # [1, 1, T, 128]
            frames = int(mel.shape[2])
            pad = (-frames) % 32
            if pad:
                mel = F.pad(mel, (0, 0, 0, pad), mode="reflect" if frames > pad else "constant")
            if self._half:
                mel = mel.half()
            logits = self.model(mel)
        salience = logits[0, :frames].float().cpu().numpy()
        cents = _decode_cents(salience)
        f0 = 10.0 * np.power(2.0, cents.astype(np.float64) / 1200.0)
        f0[cents <= 0.0] = 0.0
        return f0.astype(np.float32)
