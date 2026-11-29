"""Bit-exact offline pre-baking & structural transforms for Kandinsky-ImageSR-2.0.

Eliminates 2.29 GB (596M FP32 modulation params vs. unbaked AdaLN) with 0.000000 error by:
1. Pre-evaluating all 50 `visual_modulation` layers (or upstream `visual_modulation_table`)
   and `out_layer.modulation` across the 26 fixed `baked_timesteps` (`x1`, `x2`, `x4`),
   baking `+ 1.0` directly into `sa_scale` and `ff_scale`, and interleaving
   `xattn_bias_table` into `block_cond_table[i]` of shape `[26, 7, 2560]` FP32 (`93.72 MB` total).
2. Precomputing the static 24 KiB 3D RoPE cos/sin tables (`12 KiB` per spatial axis)
   for `128x128` latents (`T=0 -> dims 0..31` unrotated, `32..79` Y, `80..127` X).
3. Pruning dead `encoder.conv_out` logvar channels `16..31`.
4. Fusing DiT Q/K/V into `[7680, 2560]` and VAE mid-block Q/K/V into `[1536, 512]`.
5. Pre-transposing VAE Conv2d `[C_out, C_in, kH, kW]` -> `HWIO [kH, kW, C_in, C_out]`.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .spec import AXES_DIMS, MODEL_DIM, ROPE_MAX_PERIOD


def prebake_block_conditioning(
    time_embed_table: torch.Tensor,
    mod_weight: torch.Tensor,
    mod_bias: torch.Tensor,
    xattn_bias_table: torch.Tensor,
) -> torch.Tensor:
    """Collapse a block's FP32 AdaLN modulation + xattn_bias into `[T, 7, D]` FP32.

    Slot layout along dim 1:
      0: sa_shift
      1: sa_scale + 1.0
      2: sa_gate
      3: xattn_bias
      4: ff_shift
      5: ff_scale + 1.0
      6: ff_gate
    """
    te = time_embed_table.to(torch.float32)
    w = mod_weight.to(torch.float32)
    b = mod_bias.to(torch.float32)
    xb = xattn_bias_table.to(torch.float32)

    # Evaluate per-row (batch=1) so BLAS GEMV matches runtime batch=1 bit-for-bit (0.0 diff).
    mod = torch.cat([F.linear(F.silu(te[k : k + 1]), w, b) for k in range(te.shape[0])], dim=0)
    sa_params, _dead_xattn_params, ff_params = mod.chunk(3, dim=-1)
    sa_shift, sa_scale, sa_gate = sa_params.chunk(3, dim=-1)
    ff_shift, ff_scale, ff_gate = ff_params.chunk(3, dim=-1)

    return torch.stack(
        [
            sa_shift,
            sa_scale + 1.0,
            sa_gate,
            xb,
            ff_shift,
            ff_scale + 1.0,
            ff_gate,
        ],
        dim=1,
    ).contiguous()


def prebake_block_conditioning_from_table(
    visual_modulation_table: torch.Tensor,
    xattn_bias_table: torch.Tensor,
) -> torch.Tensor:
    """Convert an upstream pre-baked `visual_modulation_table` (`[T, 6*D]`) + `xattn_bias_table` (`[T, D]`)
    into Upcello's canonical `[T, 7, D]` FP32 `block_cond_table` layout (`scale + 1.0` folded).
    """
    mod = visual_modulation_table.to(torch.float32)
    xb = xattn_bias_table.to(torch.float32)
    sa_params, ff_params = mod.chunk(2, dim=-1)
    sa_shift, sa_scale, sa_gate = sa_params.chunk(3, dim=-1)
    ff_shift, ff_scale, ff_gate = ff_params.chunk(3, dim=-1)
    return torch.stack(
        [
            sa_shift,
            sa_scale + 1.0,
            sa_gate,
            xb,
            ff_shift,
            ff_scale + 1.0,
            ff_gate,
        ],
        dim=1,
    ).contiguous()


def prebake_out_conditioning(
    time_embed_table: torch.Tensor,
    out_mod_weight: torch.Tensor,
    out_mod_bias: torch.Tensor,
) -> torch.Tensor:
    """Collapse `out_layer.modulation` into `[T, 2, D]` FP32: `[out_shift, out_scale + 1.0]`."""
    te = time_embed_table.to(torch.float32)
    w = out_mod_weight.to(torch.float32)
    b = out_mod_bias.to(torch.float32)
    mod = torch.cat([F.linear(F.silu(te[k : k + 1]), w, b) for k in range(te.shape[0])], dim=0)
    out_shift, out_scale = mod.chunk(2, dim=-1)
    return torch.stack([out_shift, out_scale + 1.0], dim=1).contiguous()


def build_static_rope_tables(
    grid_h: int = 64,
    grid_w: int = 64,
    axes_dims: tuple[int, int, int] = AXES_DIMS,
    max_period: float = ROPE_MAX_PERIOD,
) -> dict[str, np.ndarray]:
    """Build factored 24 KiB FP32 cos/sin tables (`12 KiB` per axis) for `1 x grid_h x grid_w` patches.

    Since T=1 (`t=0`), dims `0..31` have angle 0 (identity) and are omitted.
    `cos_h` / `sin_h`: `[grid_h, axes_dims[1] // 2]` = `[64, 24]` FP32.
    `cos_w` / `sin_w`: `[grid_w, axes_dims[2] // 2]` = `[64, 24]` FP32.
    """
    _, dh, dw = axes_dims
    half_h = dh // 2
    half_w = dw // 2

    freq_h = np.power(max_period, -np.arange(half_h, dtype=np.float64) / float(half_h))
    freq_w = np.power(max_period, -np.arange(half_w, dtype=np.float64) / float(half_w))

    pos_h = np.arange(grid_h, dtype=np.float64)[:, None]
    pos_w = np.arange(grid_w, dtype=np.float64)[:, None]

    ang_h = pos_h * freq_h[None, :]
    ang_w = pos_w * freq_w[None, :]

    return {
        "rope.cos_h": np.cos(ang_h).astype(np.float32),
        "rope.sin_h": np.sin(ang_h).astype(np.float32),
        "rope.cos_w": np.cos(ang_w).astype(np.float32),
        "rope.sin_w": np.sin(ang_w).astype(np.float32),
    }


def fuse_qkv(
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    b_q: torch.Tensor,
    b_k: torch.Tensor,
    b_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse Q, K, V `[D, D]` projections into `[3D, D]` weight and `[3D]` bias."""
    weight = torch.cat([w_q, w_k, w_v], dim=0).contiguous()
    bias = torch.cat([b_q, b_k, b_v], dim=0).contiguous()
    return weight, bias


def prune_vae_encoder_conv_out(
    weight: torch.Tensor,
    bias: torch.Tensor,
    latent_channels: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prune dead `logvar` channels `[16..31]` from FLUX.1 VAE `encoder.conv_out`."""
    if weight.shape[0] == latent_channels * 2:
        return weight[:latent_channels].contiguous(), bias[:latent_channels].contiguous()
    return weight.contiguous(), bias.contiguous()


def conv_oihw_to_hwio(weight: torch.Tensor) -> torch.Tensor:
    """Transpose PyTorch Conv2d `[C_out, C_in, kH, kW]` -> Metal MPP `HWIO [kH, kW, C_in, C_out]`."""
    if weight.ndim != 4:
        raise ValueError(f"Expected 4D Conv2d weight, got shape {tuple(weight.shape)}")
    return weight.permute(2, 3, 1, 0).contiguous()


def verify_prebake_bit_exact(
    x: torch.Tensor,
    time_embed_table: torch.Tensor,
    mod_weight: torch.Tensor,
    mod_bias: torch.Tensor,
    xattn_bias_table: torch.Tensor,
    t_idx: int,
) -> float:
    """Verify pre-baked AdaLN + xattn_bias matches unbaked reference with 0.0 max diff."""
    cond = prebake_block_conditioning(time_embed_table, mod_weight, mod_bias, xattn_bias_table)

    # Reference path
    te = time_embed_table[t_idx : t_idx + 1].to(torch.float32)
    mod = F.linear(F.silu(te), mod_weight.to(torch.float32), mod_bias.to(torch.float32))
    sa_p, _, ff_p = mod.chunk(3, dim=-1)
    sa_shift, sa_scale, sa_gate = sa_p.chunk(3, dim=-1)
    ff_shift, ff_scale, ff_gate = ff_p.chunk(3, dim=-1)
    xb = xattn_bias_table[t_idx : t_idx + 1].to(torch.float32)

    normed = F.layer_norm(x.float(), (x.shape[-1],), eps=1e-5)
    ref_sa = (normed * (sa_scale + 1.0) + sa_shift).to(torch.bfloat16)
    baked_sa = (normed * cond[t_idx, 1] + cond[t_idx, 0]).to(torch.bfloat16)

    ref_ff = (normed * (ff_scale + 1.0) + ff_shift).to(torch.bfloat16)
    baked_ff = (normed * cond[t_idx, 5] + cond[t_idx, 4]).to(torch.bfloat16)

    ref_res = (x.float() + sa_gate * ref_sa.float() + xb + ff_gate * ref_ff.float())
    baked_res = (x.float() + cond[t_idx, 2] * baked_sa.float() + cond[t_idx, 3] + cond[t_idx, 6] * baked_ff.float())

    return float((ref_res - baked_res).abs().max().item())


def expect_dit_dim(tensor: torch.Tensor, expected_last: int = MODEL_DIM) -> None:
    if tensor.shape[-1] != expected_last:
        raise ValueError(f"Expected last dim {expected_last}, got {tuple(tensor.shape)}")
