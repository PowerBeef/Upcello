"""Metal 4.1 hardware-verified weight quantizers for Upcello.

Implements:
1. Reference BF16 (`tensor_to_bf16_bytes`)
2. Studio W8A8 (`quantize_w8a8_per_channel`): unscaled `int8_t` weights (`[-127, 127]`)
   + FP32 per-channel scales + optional SmoothQuant input migration vector.
   Executes via `int8_t x int8_t -> int32_t` (2.10x BF16, 2.87x MXFP8 on Apple Silicon).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch


@dataclass(frozen=True)
class QuantizedW8A8:
    data_i8: np.ndarray        # [N, K] int8 (K innermost, transpose_right=true)
    ch_scale: np.ndarray       # [N] float32
    smooth_scale: np.ndarray   # [K] float32 (activation divides by smooth_scale)


def tensor_to_bf16_bytes(tensor: torch.Tensor) -> bytes:
    """Convert any tensor to contiguous raw IEEE-754 bfloat16 bytes."""
    bf16 = tensor.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
    return bf16.view(torch.uint16).numpy().tobytes()


def compute_smoothquant_scale(
    weight: torch.Tensor,
    act_absmax: torch.Tensor | None = None,
    alpha: float = 0.5,
) -> torch.Tensor:
    """Compute SmoothQuant channel migration vector `s[K]`.

    At runtime: `X_smooth = X / s` (fused into AdaLN LayerNorm), `W_smooth = W * s`.
    When `act_absmax` is not provided, returns identity ones `[K]`.
    """
    k = weight.shape[1]
    if not torch.isfinite(weight).all():
        raise ValueError("Non-finite values in weight tensor passed to compute_smoothquant_scale")
    if act_absmax is None:
        return torch.ones(k, dtype=torch.float32)
    if not torch.isfinite(act_absmax).all():
        raise ValueError("Non-finite values in act_absmax passed to compute_smoothquant_scale")
    w_max = weight.detach().float().abs().amax(dim=0).clamp(min=1e-5)
    a_max = act_absmax.detach().float().abs().clamp(min=1e-5)
    s = (a_max.pow(alpha) / w_max.pow(1.0 - alpha)).clamp(min=1e-3, max=1e3)
    return s.to(torch.float32)


def quantize_w8a8_per_channel(
    weight: torch.Tensor,
    act_absmax: torch.Tensor | None = None,
    smooth_alpha: float = 0.5,
) -> QuantizedW8A8:
    """Symmetric per-output-channel int8 quantization (`[-127, 127]`) for W8A8."""
    w = weight.detach().to(dtype=torch.float32, device="cpu")
    if not torch.isfinite(w).all():
        raise ValueError("Non-finite values in weight tensor passed to quantize_w8a8_per_channel")
    smooth = compute_smoothquant_scale(w, act_absmax, alpha=smooth_alpha)
    w_smooth = w * smooth[None, :]
    row_max = w_smooth.abs().amax(dim=1).clamp(min=1e-8)
    ch_scale = row_max / 127.0
    q = torch.round(w_smooth / ch_scale[:, None]).clamp(-127.0, 127.0).to(torch.int8)
    return QuantizedW8A8(
        data_i8=np.ascontiguousarray(q.numpy()),
        ch_scale=np.ascontiguousarray(ch_scale.numpy().astype(np.float32)),
        smooth_scale=np.ascontiguousarray(smooth.numpy().astype(np.float32)),
    )


def dequantize_w8a8(q: QuantizedW8A8) -> torch.Tensor:
    """Reconstruct FP32 effective weight (removing SmoothQuant migration) for error checks."""
    w = torch.from_numpy(q.data_i8.astype(np.float32)) * torch.from_numpy(q.ch_scale)[:, None]
    return w / torch.from_numpy(q.smooth_scale)[None, :]
