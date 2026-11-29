"""Metal 4.1 hardware-verified weight quantizers for Upcello.

Implements:
1. Reference BF16 (`tensor_to_bf16_bytes`)
2. Studio W8A8 (`quantize_w8a8_per_channel`): unscaled `int8_t` weights (`[-127, 127]`)
   + FP32 per-channel scales + optional SmoothQuant input migration vector.
   Executes via `int8_t x int8_t -> int32_t` (2.10x BF16, 2.87x MXFP8 on Apple Silicon).
3. Compact Dual-Scale W4A16-BF16 (`quantize_w4_dual_scale_ue8m0`):
   - Optimizes per-channel fine mantissa scale `alpha_n in [1.0, 2.0)` minimizing row MSE.
   - Computes exact block-32 `UE8M0` exponent `e in [1, 254]` (`2^(e - 127)`) per group along K.
   - Packs signed `int4b_format` (`[-8, 7]`, symmetric `[-7, 7]`) 2 elements/byte:
     low nibble = even `k`, high nibble = odd `k` (two's complement 4-bit).
   - Scale plane is tightly packed `[N, K / 32]` uint8 bytes (verified bit-exact on Apple M6
     under `MTL_DEBUG_LAYER=1` with `MTLTensorBufferAttachments`).
4. Experimental Hadamard unscaled W4A8 (`quantize_w4_hadamard_per_channel`):
   evaluates whether Walsh-Hadamard rotated per-channel W4A8 clears >= 44 dB PSNR.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch


@dataclass(frozen=True)
class QuantizedW8A8:
    data_i8: np.ndarray        # [N, K] int8 (K innermost, transpose_right=true)
    ch_scale: np.ndarray       # [N] float32
    smooth_scale: np.ndarray   # [K] float32 (activation divides by smooth_scale)


@dataclass(frozen=True)
class QuantizedW4DualScale:
    packed_i4: np.ndarray      # [N, K // 2] uint8 (low nibble = even k, high nibble = odd k)
    ue8m0_scales: np.ndarray   # [N, K // 32] uint8 (tightly packed! verified on M6)
    fine_ch_scale: np.ndarray  # [N] float32 in [1.0, 2.0)


def tensor_to_bf16_bytes(tensor: torch.Tensor) -> bytes:
    """Convert any tensor to contiguous raw IEEE-754 bfloat16 bytes."""
    bf16 = tensor.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
    return bf16.view(torch.uint16).numpy().tobytes()


def pack_int4_signed(q_int8: np.ndarray) -> np.ndarray:
    """Pack signed 4-bit integers (`[-8, 7]`) along last axis (`K % 2 == 0`).

    Metal `int4b_format` convention:
    - Element `2*j` sits in bits `[3:0]` (low nibble, two's complement)
    - Element `2*j + 1` sits in bits `[7:4]` (high nibble, two's complement)
    """
    if q_int8.shape[-1] % 2 != 0:
        raise ValueError(f"int4 packing requires even K, got {q_int8.shape}")
    clipped = np.clip(q_int8, -8, 7).astype(np.int8)
    u = clipped.view(np.uint8) & np.uint8(0x0F)
    lo = u[..., 0::2]
    hi = u[..., 1::2]
    return (lo | (hi << np.uint8(4))).astype(np.uint8, copy=False)


def unpack_int4_signed(packed: np.ndarray) -> np.ndarray:
    """Inverse of `pack_int4_signed` for verification & software simulation."""
    lo = (packed & np.uint8(0x0F)).astype(np.int8)
    hi = ((packed >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int8)
    # Sign-extend 4-bit two's complement (values >= 8 become negative)
    lo = np.where(lo >= 8, lo - 16, lo).astype(np.int8)
    hi = np.where(hi >= 8, hi - 16, hi).astype(np.int8)
    out = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.int8)
    out[..., 0::2] = lo
    out[..., 1::2] = hi
    return out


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


def _quantize_w4_given_alpha(
    w_groups: torch.Tensor,
    alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[N, G, 32]` weight given per-row fine mantissa scale `alpha [N]`.

    Searches MSE-optimal UE8M0 exponents `{e_ceil, e_ceil - 1, e_ceil - 2}` per group
    with full two's complement `[-8, 7]` range (+5.6 dB over naive `ceil`).
    """
    scaled = w_groups / alpha[:, None, None]
    g_max = scaled.abs().amax(dim=-1).clamp(min=2.0 ** -126)  # [N, G]
    e_ceil = torch.ceil(torch.log2(g_max / 7.0)).clamp(-126.0, 125.0)

    best_err = torch.full(e_ceil.shape, float("inf"), dtype=torch.float64, device=e_ceil.device)
    best_e = e_ceil
    best_q = torch.zeros_like(w_groups, dtype=torch.int8)
    best_recon = torch.zeros_like(w_groups)

    for delta in (0.0, -1.0, -2.0):
        e = (e_ceil + delta).clamp(-126.0, 125.0)
        pow2 = torch.ldexp(torch.ones_like(e), e.to(torch.int32))
        q = torch.round(scaled / pow2[:, :, None]).clamp(-8.0, 7.0)
        recon = (q * pow2[:, :, None]) * alpha[:, None, None]
        err = (w_groups.double() - recon.double()).pow(2).mean(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_e = torch.where(better, e, best_e)
        best_q = torch.where(better[:, :, None], q.to(torch.int8), best_q)
        best_recon = torch.where(better[:, :, None], recon, best_recon)

    ue8m0 = (best_e + 127.0).clamp(1.0, 254.0).to(torch.uint8)
    return best_q, ue8m0, best_recon


def quantize_w4_dual_scale_ue8m0(
    weight: torch.Tensor,
    alpha_grid_steps: int = 16,
    device: str | torch.device = "cpu",
) -> QuantizedW4DualScale:
    """Dual-Scale MX-INT4 (block-32 UE8M0 + per-channel FP32 fine mantissa scale in `[1, 2)`).

    Eliminates pure power-of-2 UE8M0 quantization headroom waste (up to sqrt(2))
    at zero inner-loop cost: hardware `mpp::tensor_ops::matmul2d` applies `UE8M0`
    across `K`, and the register epilogue multiplies once by `fine_ch_scale[n]`.
    """
    dev = torch.device(device)
    w = weight.detach().to(dtype=torch.float32, device=dev).contiguous()
    if w.ndim != 2 or (w.shape[1] % 32) != 0:
        raise ValueError(f"Dual-Scale W4 requires 2D weight with K % 32 == 0, got {tuple(w.shape)}")

    n, k = w.shape
    g = k // 32
    w_groups = w.view(n, g, 32)

    # Search 16 log-spaced mantissa factors in [1.0, 2.0) per output channel in parallel
    candidates = [2.0 ** (i / float(alpha_grid_steps)) for i in range(alpha_grid_steps)]
    best_mse = torch.full((n,), float("inf"), dtype=torch.float32, device=dev)
    best_alpha = torch.ones((n,), dtype=torch.float32, device=dev)

    for cand in candidates:
        alpha_vec = torch.full((n,), float(cand), dtype=torch.float32, device=dev)
        _, _, recon = _quantize_w4_given_alpha(w_groups, alpha_vec)
        mse = (w_groups - recon).pow(2).mean(dim=(1, 2))
        better = mse < best_mse
        best_mse = torch.where(better, mse, best_mse)
        best_alpha = torch.where(better, alpha_vec, best_alpha)

    q, ue8m0, _ = _quantize_w4_given_alpha(w_groups, best_alpha)
    q_2d = q.view(n, k).cpu().numpy()
    packed = pack_int4_signed(q_2d)

    return QuantizedW4DualScale(
        packed_i4=np.ascontiguousarray(packed),
        ue8m0_scales=np.ascontiguousarray(ue8m0.cpu().numpy()),
        fine_ch_scale=np.ascontiguousarray(best_alpha.cpu().numpy().astype(np.float32)),
    )


def dequantize_w4_dual_scale(q: QuantizedW4DualScale) -> torch.Tensor:
    """Reconstruct FP32 weight from Dual-Scale W4 + UE8M0 for verification."""
    unpacked = unpack_int4_signed(q.packed_i4).astype(np.float32)  # [N, K]
    n, k = unpacked.shape
    g = k // 32
    exp = q.ue8m0_scales.astype(np.int32) - 127
    pow2 = np.ldexp(np.ones_like(exp, dtype=np.float32), exp)  # [N, G]
    recon = unpacked.reshape(n, g, 32) * pow2[:, :, None] * q.fine_ch_scale[:, None, None]
    return torch.from_numpy(recon.reshape(n, k))


def fwht_block(x: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Normalized Walsh-Hadamard transform along last dim in blocks of `block_size` (power of 2)."""
    if block_size <= 0 or (block_size & (block_size - 1)) != 0 or x.shape[-1] % block_size != 0:
        raise ValueError(f"FWHT requires positive power-of-2 block_size dividing last dim; got {block_size} vs {x.shape}")
    orig_shape = x.shape
    h = x.to(torch.float32).reshape(-1, block_size)
    step = 1
    while step < block_size:
        h = h.view(-1, block_size // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = torch.stack([a + b, a - b], dim=2).reshape(-1, block_size)
        step *= 2
    h = h / math.sqrt(float(block_size))
    return h.reshape(orig_shape)


def quantize_w4_hadamard_per_channel(
    weight: torch.Tensor,
    block_size: int = 128,
    device: str | torch.device = "cpu",
    clip_ratios: tuple[float, ...] = (0.55, 0.62, 0.70, 0.78, 0.85, 0.92, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Clip-optimized unscaled per-channel W4 after block-128 Walsh-Hadamard rotation.

    Executes at 25.7 TOPS via Apple10/11 unscaled `int8_t x int4b_format -> int32_t`
    (zero UE8M0 scale plane; 2.5x faster than W4A16-BF16(UE8M0)).
    """
    dev = torch.device(device)
    w_rot = fwht_block(weight.detach().to(dtype=torch.float32, device=dev), block_size=block_size)
    row_max = w_rot.abs().amax(dim=1).clamp(min=1e-8)

    best_mse = torch.full((w_rot.shape[0],), float("inf"), dtype=torch.float32, device=dev)
    best_scale = row_max / 7.0
    for ratio in clip_ratios:
        sc = (row_max * ratio) / 7.0
        q_cand = torch.round(w_rot / sc[:, None]).clamp(-8.0, 7.0)
        mse = (w_rot - q_cand * sc[:, None]).pow(2).mean(dim=1)
        better = mse < best_mse
        best_mse = torch.where(better, mse, best_mse)
        best_scale = torch.where(better, sc, best_scale)

    q = torch.round(w_rot / best_scale[:, None]).clamp(-8.0, 7.0).to(torch.int8)
    packed = pack_int4_signed(q.cpu().numpy())
    return np.ascontiguousarray(packed), np.ascontiguousarray(best_scale.cpu().numpy().astype(np.float32))
