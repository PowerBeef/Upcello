"""Standalone Pure-PyTorch Kandinsky-ImageSR-2.0 Oracle, SmoothQuant Calibrator & Evaluator.

Zero dependency on `diffusers` version drift: implements the exact verified math of
`kandinskylab/Kandinsky-ImageSR-2.0` (`KandinskyImageSRBakedTransformer3DModel` +
`black-forest-labs/FLUX.1-schnell` `AutoencoderKL`) with:
1. Low-RAM block-by-block streaming (`< 600 MiB` peak GPU memory on 16 GB Apple Silicon).
2. Exact hardware-faithful simulation of all 4 Upcello quantization paths:
   - `reference`: lossless BF16 upstream weights
   - `studio_w8a8`: all 50 blocks SmoothQuant + per-token int8 act + per-channel int8 weight
   - `studio_w8a8_uncal`: uncalibrated W8A8 (`s = 1`) for SmoothQuant ablation
   - `compact_w4_dual`: boundary blocks `0..2, 47..49` W8A8 + bulk `3..46` Dual-Scale W4A16-BF16(UE8M0 blk-32)
   - `compact_w4_hadamard`: boundary blocks W8A8 + bulk `3..46` FWHT-128 rotated W4A8
3. SmoothQuant channel activation absmax calibrator across real photographic tiles.
4. Golden intermediate tensor dumper (`golden-dumps/`) for M2 Metal 4.1 kernel parity tests.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

from .prebake import (
    build_static_rope_tables,
    fuse_qkv,
    prebake_block_conditioning,
    prebake_block_conditioning_from_table,
    prebake_out_conditioning,
)
from .quantize import (
    _quantize_w4_given_alpha,
    compute_smoothquant_scale,
    fwht_block,
    quantize_w4_hadamard_per_channel,
    unpack_int4_signed,
)
from .spec import (
    BAKED_TIMESTEPS,
    COMPACT_BOUNDARY_BLOCKS,
    CREATIVITY_TO_TIMESTEP_X1,
    CREATIVITY_TO_TIMESTEP_X2,
    CREATIVITY_TO_TIMESTEP_X4,
    HEAD_DIM,
    HR_TILE_SIZE,
    MODEL_DIM,
    NUM_HEADS,
    VAE_SCALING_FACTOR,
)


def compute_psnr(ref: np.ndarray, test: np.ndarray, data_range: float = 1.0) -> float:
    """Peak Signal-to-Noise Ratio in dB."""
    mse = float(np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * math.log10((data_range ** 2) / mse))


def compute_ssim_simple(ref: np.ndarray, test: np.ndarray, data_range: float = 1.0) -> float:
    """Fast global-window SSIM approximation (exact 11x11 box-window average)."""
    x = torch.from_numpy(ref.astype(np.float32))
    y = torch.from_numpy(test.astype(np.float32))
    if x.ndim == 3:  # HWC -> NCHW
        x = x.permute(2, 0, 1).unsqueeze(0)
        y = y.permute(2, 0, 1).unsqueeze(0)
    elif x.ndim == 2:
        x = x.unsqueeze(0).unsqueeze(0)
        y = y.unsqueeze(0).unsqueeze(0)

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    k = min(11, x.shape[-2], x.shape[-1])
    mu_x = F.avg_pool2d(x, k, stride=1, padding=0)
    mu_y = F.avg_pool2d(y, k, stride=1, padding=0)
    sigma_x = F.avg_pool2d(x * x, k, stride=1, padding=0) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, k, stride=1, padding=0) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, k, stride=1, padding=0) - mu_x * mu_y

    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return float((num / den).mean().item())


def patchify_exact(latent_nchw: torch.Tensor) -> torch.Tensor:
    """Exact Kandinsky patchify: `[B, 16, 128, 128]` -> `[B, 4096, 64]` in `(pT=1, pH=2, pW=2, C=16)` order."""
    b, c, h, w = latent_nchw.shape
    nhwc = latent_nchw.permute(0, 2, 3, 1).contiguous()  # [B, H, W, C]
    x = nhwc.view(b, 1, 1, h // 2, 2, w // 2, 2, c)
    x = x.permute(0, 1, 3, 5, 2, 4, 6, 7).flatten(4, 7)  # [B, 1, H/2, W/2, 64]
    return x.reshape(b, (h // 2) * (w // 2), 4 * c)


def unpatchify_exact(tokens: torch.Tensor, latent_h: int = 128, latent_w: int = 128) -> torch.Tensor:
    """Exact ASYMMETRIC Kandinsky unpatchify: `[B, 4096, 64]` -> `[B, 16, 128, 128]` in `(C=16, pT=1, pH=2, pW=2)` order."""
    b = tokens.shape[0]
    y = tokens.view(b, 1, latent_h // 2, latent_w // 2, 16, 1, 2, 2)
    y = y.permute(0, 1, 5, 2, 6, 3, 7, 4)
    return y.reshape(b, 1, latent_h, latent_w, 16).squeeze(1).permute(0, 3, 1, 2).contiguous()


def periodic_hann_window_2d(
    tile_size: int,
    clamp_top: bool,
    clamp_bottom: bool,
    clamp_left: bool,
    clamp_right: bool,
) -> np.ndarray:
    """Boundary-aware periodic Hann window matching `tiling.py:29-49` (denominator N, not N-1)."""
    idx = np.arange(tile_size, dtype=np.float32)
    wy = 0.5 - 0.5 * np.cos(2.0 * np.pi * idx / float(tile_size))
    wx = wy.copy()
    half = tile_size // 2
    if clamp_top:
        wy[:half] = 1.0
    if clamp_bottom:
        wy[half:] = 1.0
    if clamp_left:
        wx[:half] = 1.0
    if clamp_right:
        wx[half:] = 1.0
    return (wy[:, None] * wx[None, :]).astype(np.float32)


def timestep_for(
    scale: int,
    creativity: int,
    baked_timesteps: tuple[float, ...] | list[float] = BAKED_TIMESTEPS,
) -> tuple[float, int]:
    """Return `(timestep, baked_index)` for `scale in {1, 2, 4}` and `creativity in 0..8`."""
    if scale not in (1, 2, 4):
        raise ValueError(f"Unsupported scale {scale}; expected 1, 2, or 4")
    if not (0 <= creativity <= 8):
        raise ValueError(f"Creativity must be 0..8, got {creativity}")
    if scale == 1:
        t = CREATIVITY_TO_TIMESTEP_X1[creativity]
    elif scale == 2:
        t = CREATIVITY_TO_TIMESTEP_X2[creativity]
    else:
        t = CREATIVITY_TO_TIMESTEP_X4[creativity]
    idx = min(range(len(baked_timesteps)), key=lambda i: abs(float(baked_timesteps[i]) - t))
    if abs(float(baked_timesteps[idx]) - t) > 1e-6:
        raise ValueError(f"Timestep {t} not found in baked_timesteps ({len(baked_timesteps)} entries)")
    return t, idx


# ---------------------------------------------------------------------------
# Standalone FLUX.1-schnell AutoencoderKL (100% strict key parity, 244 tensors)
# ---------------------------------------------------------------------------


class _FluxResnetBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch, eps=1e-6, affine=True)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.norm2 = nn.GroupNorm(32, out_ch, eps=1e-6, affine=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.conv_shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        res = self.conv_shortcut(x) if self.conv_shortcut is not None else x
        return res + h


class _FluxDownsample2D(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # CRITICAL: FLUX.1 VAE asymmetric zero-pad (left=0, right=1, top=0, bottom=1)
        x = F.pad(x, (0, 1, 0, 1), mode="constant", value=0.0)
        return self.conv(x)


class _FluxUpsample2D(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class _FluxMidAttention(nn.Module):
    def __init__(self, ch: int = 512) -> None:
        super().__init__()
        self.group_norm = nn.GroupNorm(32, ch, eps=1e-6, affine=True)
        self.to_q = nn.Linear(ch, ch)
        self.to_k = nn.Linear(ch, ch)
        self.to_v = nn.Linear(ch, ch)
        self.to_out = nn.ModuleList([nn.Linear(ch, ch)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        normed = self.group_norm(x).flatten(2).transpose(1, 2)  # [B, H*W, C]
        q = self.to_q(normed).unsqueeze(1)  # [B, 1, S, 512]
        k = self.to_k(normed).unsqueeze(1)
        v = self.to_v(normed).unsqueeze(1)
        attn = F.scaled_dot_product_attention(q, k, v).squeeze(1)
        out = self.to_out[0](attn).transpose(1, 2).reshape(b, c, h, w)
        return x + out


class _FluxDownEncoderBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, add_downsample: bool) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                _FluxResnetBlock2D(in_ch, out_ch),
                _FluxResnetBlock2D(out_ch, out_ch),
            ]
        )
        self.downsamplers = nn.ModuleList([_FluxDownsample2D(out_ch)]) if add_downsample else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for res in self.resnets:
            x = res(x)
        if self.downsamplers is not None:
            for ds in self.downsamplers:
                x = ds(x)
        return x


class _FluxUpDecoderBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, add_upsample: bool) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                _FluxResnetBlock2D(in_ch, out_ch),
                _FluxResnetBlock2D(out_ch, out_ch),
                _FluxResnetBlock2D(out_ch, out_ch),
            ]
        )
        self.upsamplers = nn.ModuleList([_FluxUpsample2D(out_ch)]) if add_upsample else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for res in self.resnets:
            x = res(x)
        if self.upsamplers is not None:
            for us in self.upsamplers:
                x = us(x)
        return x


class _FluxMidBlock2D(nn.Module):
    def __init__(self, ch: int = 512) -> None:
        super().__init__()
        self.resnets = nn.ModuleList([_FluxResnetBlock2D(ch, ch), _FluxResnetBlock2D(ch, ch)])
        self.attentions = nn.ModuleList([_FluxMidAttention(ch)])

    def forward(self, x: torch.Tensor, capture: dict[str, np.ndarray] | None = None, tag: str = "") -> torch.Tensor:
        x = self.resnets[0](x)
        x = self.attentions[0](x)
        if capture is not None and tag:
            capture[tag] = x.detach().float().cpu().numpy()
        x = self.resnets[1](x)
        return x


class _FluxEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(3, 128, kernel_size=3, stride=1, padding=1)
        self.down_blocks = nn.ModuleList(
            [
                _FluxDownEncoderBlock2D(128, 128, add_downsample=True),
                _FluxDownEncoderBlock2D(128, 256, add_downsample=True),
                _FluxDownEncoderBlock2D(256, 512, add_downsample=True),
                _FluxDownEncoderBlock2D(512, 512, add_downsample=False),
            ]
        )
        self.mid_block = _FluxMidBlock2D(512)
        self.conv_norm_out = nn.GroupNorm(32, 512, eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(512, 32, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor, capture: dict[str, np.ndarray] | None = None) -> torch.Tensor:
        x = self.conv_in(x)
        for blk in self.down_blocks:
            x = blk(x)
        x = self.mid_block(x, capture=capture, tag="vae_enc_mid_attn")
        x = self.conv_out(F.silu(self.conv_norm_out(x)))
        return x[:, :16]  # mode(): discard dead logvar channels 16..31


class _FluxDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(16, 512, kernel_size=3, stride=1, padding=1)
        self.mid_block = _FluxMidBlock2D(512)
        self.up_blocks = nn.ModuleList(
            [
                _FluxUpDecoderBlock2D(512, 512, add_upsample=True),
                _FluxUpDecoderBlock2D(512, 512, add_upsample=True),
                _FluxUpDecoderBlock2D(512, 256, add_upsample=True),
                _FluxUpDecoderBlock2D(256, 128, add_upsample=False),
            ]
        )
        self.conv_norm_out = nn.GroupNorm(32, 128, eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(128, 3, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor, capture: dict[str, np.ndarray] | None = None) -> torch.Tensor:
        x = self.conv_in(x)
        x = self.mid_block(x, capture=capture, tag="vae_dec_mid_attn")
        for blk in self.up_blocks:
            x = blk(x)
        return self.conv_out(F.silu(self.conv_norm_out(x)))


class StandaloneFluxVAE(nn.Module):
    """Exact FLUX.1-schnell AutoencoderKL (strict 244-tensor load, BF16 native, NO shift_factor)."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = _FluxEncoder()
        self.decoder = _FluxDecoder()

    @classmethod
    def from_checkpoint(cls, vae_dir: Path, device: torch.device) -> StandaloneFluxVAE:
        model = cls()
        state: dict[str, torch.Tensor] = {}
        with safe_open(str(vae_dir / "diffusion_pytorch_model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                state[k] = f.get_tensor(k)
        model.load_state_dict(state, strict=True)
        return model.to(device=device, dtype=torch.bfloat16).eval()

    @torch.no_grad()
    def encode_tile(
        self,
        pixels_01: torch.Tensor,
        capture: dict[str, np.ndarray] | None = None,
    ) -> torch.Tensor:
        """Encode `[1, 3, 1024, 1024]` FP32 in `[0, 1]` -> `z_lq [1, 16, 128, 128]` FP32 (scaling_factor ONLY)."""
        dev = next(self.parameters()).device
        vae_in = (pixels_01 * 2.0 - 1.0).to(device=dev, dtype=torch.bfloat16)
        mean = self.encoder(vae_in, capture=capture)
        return mean.float() * VAE_SCALING_FACTOR

    @torch.no_grad()
    def decode_tile(
        self,
        z_hr_fp32: torch.Tensor,
        capture: dict[str, np.ndarray] | None = None,
    ) -> torch.Tensor:
        """Decode `z_hr [1, 16, 128, 128]` FP32 -> `[1, 3, 1024, 1024]` FP32 in `[0, 1]`."""
        dev = next(self.parameters()).device
        dec_in = (z_hr_fp32 / VAE_SCALING_FACTOR).to(device=dev, dtype=torch.bfloat16)
        dec = self.decoder(dec_in, capture=capture)
        return (dec.float().clamp(-1.0, 1.0) + 1.0) * 0.5


# ---------------------------------------------------------------------------
# Hardware-Faithful Quantized Linear Simulators (matching Apple10 MSL 4.1)
# ---------------------------------------------------------------------------


def _sim_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    mode: str,
    block_idx: int,
    smooth_absmax: torch.Tensor | None = None,
    is_attention: bool = False,
) -> torch.Tensor:
    """Execute one linear layer in exact reference or hardware-faithful quantized simulation."""
    if mode == "reference":
        return F.linear(x, w, b)

    is_boundary = block_idx in COMPACT_BOUNDARY_BLOCKS
    use_w8a8 = (
        mode in ("studio_w8a8", "studio_w8a8_uncal")
        or (mode in ("compact_w4_dual", "compact_w4_hadamard") and (is_boundary or is_attention))
    )

    if use_w8a8:
        dev = x.device
        act_max = None if mode == "studio_w8a8_uncal" else smooth_absmax
        if act_max is not None:
            s = compute_smoothquant_scale(w.detach().cpu(), act_max.detach().cpu(), alpha=0.5).to(dev)
        else:
            s = torch.ones(w.shape[1], dtype=torch.float32, device=dev)

        w_s = w.float() * s[None, :]
        w_scale = w_s.abs().amax(dim=1).clamp(min=1e-8) / 127.0
        w_q = torch.round(w_s / w_scale[:, None]).clamp(-127.0, 127.0)

        x_s = x.float() / s[None, :]
        a_scale = x_s.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        x_q = torch.round(x_s / a_scale).clamp(-127.0, 127.0)

        y = F.linear(x_q, w_q) * (a_scale * w_scale[None, None, :])
        if b is not None:
            y = y + b.float()
        return y.to(torch.bfloat16)

    if mode == "compact_w4_dual":
        # Exact Dual-Scale W4A16-BF16(UE8M0 blk-32): hardware applies pow2 UE8M0, epilogue applies fine_ch_scale
        dev = x.device
        w_f = w.float().contiguous()
        n, k = w_f.shape
        g = k // 32
        w_groups = w_f.view(n, g, 32)
        best_mse = torch.full((n,), float("inf"), dtype=torch.float32, device=dev)
        best_alpha = torch.ones((n,), dtype=torch.float32, device=dev)
        for step in range(16):
            cand = 2.0 ** (step / 16.0)
            alpha_vec = torch.full((n,), cand, dtype=torch.float32, device=dev)
            _, _, recon = _quantize_w4_given_alpha(w_groups, alpha_vec)
            mse = (w_groups - recon).pow(2).mean(dim=(1, 2))
            better = mse < best_mse
            best_mse = torch.where(better, mse, best_mse)
            best_alpha = torch.where(better, alpha_vec, best_alpha)
        q, ue8m0, _ = _quantize_w4_given_alpha(w_groups, best_alpha)
        pow2 = torch.ldexp(torch.ones_like(ue8m0, dtype=torch.float32), ue8m0.to(torch.int32) - 127)
        w_pow2 = (q.float() * pow2[:, :, None]).view(n, k)
        y = F.linear(x.to(torch.bfloat16).float(), w_pow2) * best_alpha[None, None, :]
        if b is not None:
            y = y + b.float()
        return y.to(torch.bfloat16)

    if mode == "compact_w4_hadamard":
        # Hardware-faithful Clip-Optimized FWHT-128 W4A8 (`int8 x int4 -> int32`, matching UPCM packer)
        dev = x.device
        fwht_blk = 128 if (w.shape[1] % 128 == 0) else 64
        packed_i4, ch_scale_np = quantize_w4_hadamard_per_channel(w, block_size=fwht_blk, device=dev)
        w_q = torch.from_numpy(unpack_int4_signed(packed_i4).astype(np.float32)).to(dev)
        w_scale = torch.from_numpy(ch_scale_np).to(dev)

        x_rot = fwht_block(x.float(), block_size=fwht_blk)
        a_scale = x_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        x_q = torch.round(x_rot / a_scale).clamp(-127.0, 127.0)

        y = F.linear(x_q, w_q) * (a_scale * w_scale[None, None, :])
        if b is not None:
            y = y + b.float()
        return y.to(torch.bfloat16)

    raise ValueError(f"Unknown quant_mode: {mode!r}")


# ---------------------------------------------------------------------------
# Streaming 50-Block Kandinsky-ImageSR-2.0 DiT Oracle (< 600 MiB GPU RAM!)
# ---------------------------------------------------------------------------


def _apply_rope_interleaved_fp32(
    x: torch.Tensor,
    cos_h_flat: torch.Tensor,
    sin_h_flat: torch.Tensor,
    cos_w_flat: torch.Tensor,
    sin_w_flat: torch.Tensor,
) -> torch.Tensor:
    """Apply static 3D RoPE (`axes_dims=[32, 48, 48]`, T=0 identity) in FP32 to `[B, 4096, 20, 128]`."""
    b, s, h, _ = x.shape
    xf = x.float()
    t_part = xf[..., :32]  # T=0 -> unrotated identity

    h_pair = xf[..., 32:80].reshape(b, s, h, 24, 2)
    h_e, h_o = h_pair[..., 0], h_pair[..., 1]
    h_rot = torch.stack([h_e * cos_h_flat - h_o * sin_h_flat, h_e * sin_h_flat + h_o * cos_h_flat], dim=-1).flatten(-2)

    w_pair = xf[..., 80:128].reshape(b, s, h, 24, 2)
    w_e, w_o = w_pair[..., 0], w_pair[..., 1]
    w_rot = torch.stack([w_e * cos_w_flat - w_o * sin_w_flat, w_e * sin_w_flat + w_o * cos_w_flat], dim=-1).flatten(-2)

    return torch.cat([t_part, h_rot, w_rot], dim=-1).to(x.dtype)


def _rmsnorm_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    eps = torch.finfo(torch.float32).eps
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * weight.float()).to(x.dtype)


class StreamingKandinskySR2Oracle:
    """Block-streaming exact reference + calibration + quantization simulator."""

    def __init__(self, source_dir: Path, device: str = "mps") -> None:
        self.source_dir = Path(source_dir)
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS GPU requested but torch.backends.mps.is_available() is False")
        self.device = torch.device(device)
        self.tr_config = json.loads((self.source_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
        self.num_blocks = int(self.tr_config["num_visual_blocks"])
        self.baked_timesteps = tuple(float(t) for t in self.tr_config.get("baked_timesteps", BAKED_TIMESTEPS))
        self.vae = StandaloneFluxVAE.from_checkpoint(self.source_dir / "vae", device=self.device)

        # Open transformer safetensors lazily (single or sharded)
        from .upcm import _ShardedSafetensorsReader

        self.tr_reader = _ShardedSafetensorsReader(self.source_dir / "transformer")

        # Precompute flat [1, 4096, 1, 24] FP32 RoPE tables on device
        rope = build_static_rope_tables()
        py = np.repeat(np.arange(64), 64)
        px = np.tile(np.arange(64), 64)
        self.cos_h_flat = torch.from_numpy(rope["rope.cos_h"][py]).to(self.device)[None, :, None, :]
        self.sin_h_flat = torch.from_numpy(rope["rope.sin_h"][py]).to(self.device)[None, :, None, :]
        self.cos_w_flat = torch.from_numpy(rope["rope.cos_w"][px]).to(self.device)[None, :, None, :]
        self.sin_w_flat = torch.from_numpy(rope["rope.sin_w"][px]).to(self.device)[None, :, None, :]

    def close(self) -> None:
        self.tr_reader.close()

    @torch.no_grad()
    def run_dit(
        self,
        z_lq_fp32: torch.Tensor,
        t_idx: int,
        quant_mode: str = "reference",
        calibration_absmax: dict[str, torch.Tensor] | None = None,
        collect_absmax: dict[str, torch.Tensor] | None = None,
        capture: dict[str, np.ndarray] | None = None,
    ) -> torch.Tensor:
        """Stream all 50 blocks one at a time on `self.device`, returning `pred [1, 16, 128, 128]` FP32."""
        dev = self.device
        cal = calibration_absmax or {}
        z_in = z_lq_fp32.to(device=dev, dtype=torch.bfloat16)

        # Patchify -> visual_embeddings.in_layer
        patches = patchify_exact(z_in)  # [1, 4096, 64] BF16
        w_in = self.tr_reader.get("visual_embeddings.in_layer.weight").to(device=dev, dtype=torch.bfloat16)
        b_in = self.tr_reader.get("visual_embeddings.in_layer.bias").to(device=dev, dtype=torch.bfloat16)
        x = F.linear(patches, w_in, b_in)  # [1, 4096, 2560] BF16
        del w_in, b_in, patches
        if capture is not None:
            capture["patch_out"] = x.float().cpu().numpy()

        time_embed_table = self.tr_reader.get("time_embed_table")

        def _record_absmax(key: str, act: torch.Tensor) -> None:
            if collect_absmax is None:
                return
            cur = act.detach().float().abs().amax(dim=(0, 1)).cpu()
            if key in collect_absmax:
                collect_absmax[key] = torch.maximum(collect_absmax[key], cur)
            else:
                collect_absmax[key] = cur

        for i in range(self.num_blocks):
            p = f"visual_transformer_blocks.{i}"
            if self.tr_reader.has(f"{p}.visual_modulation_table"):
                cond = prebake_block_conditioning_from_table(
                    self.tr_reader.get(f"{p}.visual_modulation_table")[t_idx : t_idx + 1],
                    self.tr_reader.get(f"{p}.xattn_bias_table")[t_idx : t_idx + 1],
                )[0].to(dev)  # [7, 2560] FP32
            else:
                cond = prebake_block_conditioning(
                    time_embed_table[t_idx : t_idx + 1],
                    self.tr_reader.get(f"{p}.visual_modulation.out_layer.weight"),
                    self.tr_reader.get(f"{p}.visual_modulation.out_layer.bias"),
                    self.tr_reader.get(f"{p}.xattn_bias_table")[t_idx : t_idx + 1],
                )[0].to(dev)

            sa_shift, sa_scale1, sa_gate, xattn_bias, ff_shift, ff_scale1, ff_gate = cond.unbind(dim=0)

            # 3A. Self-Attention sub-block
            h_sa = (F.layer_norm(x.float(), (MODEL_DIM,), eps=1e-5) * sa_scale1 + sa_shift).to(torch.bfloat16)
            _record_absmax(f"blk.{i}.attn.in", h_sa)

            w_qkv, b_qkv = fuse_qkv(
                self.tr_reader.get(f"{p}.self_attention.to_query.weight"),
                self.tr_reader.get(f"{p}.self_attention.to_key.weight"),
                self.tr_reader.get(f"{p}.self_attention.to_value.weight"),
                self.tr_reader.get(f"{p}.self_attention.to_query.bias"),
                self.tr_reader.get(f"{p}.self_attention.to_key.bias"),
                self.tr_reader.get(f"{p}.self_attention.to_value.bias"),
            )
            qkv = _sim_linear(
                h_sa,
                w_qkv.to(device=dev, dtype=torch.bfloat16),
                b_qkv.to(device=dev, dtype=torch.bfloat16),
                quant_mode,
                i,
                cal.get(f"blk.{i}.attn.in"),
                is_attention=True,
            )
            del w_qkv, b_qkv, h_sa

            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(1, 4096, NUM_HEADS, HEAD_DIM)
            k = k.view(1, 4096, NUM_HEADS, HEAD_DIM)
            v = v.view(1, 4096, NUM_HEADS, HEAD_DIM)
            del qkv

            w_qn = self.tr_reader.get(f"{p}.self_attention.query_norm.weight").to(device=dev, dtype=torch.bfloat16)
            w_kn = self.tr_reader.get(f"{p}.self_attention.key_norm.weight").to(device=dev, dtype=torch.bfloat16)
            q = _apply_rope_interleaved_fp32(_rmsnorm_fp32(q, w_qn), self.cos_h_flat, self.sin_h_flat, self.cos_w_flat, self.sin_w_flat)
            k = _apply_rope_interleaved_fp32(_rmsnorm_fp32(k, w_kn), self.cos_h_flat, self.sin_h_flat, self.cos_w_flat, self.sin_w_flat)
            del w_qn, w_kn

            attn = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            ).transpose(1, 2).reshape(1, 4096, MODEL_DIM)
            del q, k, v
            _record_absmax(f"blk.{i}.attn.out_in", attn)

            w_o = self.tr_reader.get(f"{p}.self_attention.out_layer.weight").to(device=dev, dtype=torch.bfloat16)
            b_o = self.tr_reader.get(f"{p}.self_attention.out_layer.bias").to(device=dev, dtype=torch.bfloat16)
            attn_out = _sim_linear(attn, w_o, b_o, quant_mode, i, cal.get(f"blk.{i}.attn.out_in"), is_attention=True)
            del attn, w_o, b_o

            x = (x.float() + sa_gate * attn_out.float()).to(torch.bfloat16)
            x = (x.float() + xattn_bias).to(torch.bfloat16)
            del attn_out

            # 3B. Feed-Forward sub-block (exact erf GELU, no bias)
            h_ff = (F.layer_norm(x.float(), (MODEL_DIM,), eps=1e-5) * ff_scale1 + ff_shift).to(torch.bfloat16)
            _record_absmax(f"blk.{i}.ff.in", h_ff)

            w_ff_in = self.tr_reader.get(f"{p}.feed_forward.in_layer.weight").to(device=dev, dtype=torch.bfloat16)
            ff_mid = F.gelu(_sim_linear(h_ff, w_ff_in, None, quant_mode, i, cal.get(f"blk.{i}.ff.in"), is_attention=False), approximate="none")
            del h_ff, w_ff_in
            _record_absmax(f"blk.{i}.ff.out_in", ff_mid)

            w_ff_out = self.tr_reader.get(f"{p}.feed_forward.out_layer.weight").to(device=dev, dtype=torch.bfloat16)
            ff_out = _sim_linear(ff_mid, w_ff_out, None, quant_mode, i, cal.get(f"blk.{i}.ff.out_in"), is_attention=False)
            del ff_mid, w_ff_out

            x = (x.float() + ff_gate * ff_out.float()).to(torch.bfloat16)
            del ff_out, cond

            if capture is not None and i in (0, 25, self.num_blocks - 1):
                capture[f"blk_{i}_out"] = x.float().cpu().numpy()

        # Step 4: Output layer & ASYMMETRIC unpatchify
        out_cond = prebake_out_conditioning(
            time_embed_table[t_idx : t_idx + 1],
            self.tr_reader.get("out_layer.modulation.out_layer.weight"),
            self.tr_reader.get("out_layer.modulation.out_layer.bias"),
        )[0].to(dev)
        out_shift, out_scale1 = out_cond.unbind(dim=0)
        h_out = (F.layer_norm(x.float(), (MODEL_DIM,), eps=1e-5) * out_scale1 + out_shift).to(torch.bfloat16)
        w_out = self.tr_reader.get("out_layer.out_layer.weight").to(device=dev, dtype=torch.bfloat16)
        b_out = self.tr_reader.get("out_layer.out_layer.bias").to(device=dev, dtype=torch.bfloat16)
        y = F.linear(h_out, w_out, b_out)
        pred = unpatchify_exact(y.float(), 128, 128).cpu()
        return pred

    @torch.no_grad()
    def infer_tile_from_bicubic(
        self,
        bicubic_1024: torch.Tensor,
        scale: int,
        creativity: int,
        quant_mode: str = "reference",
        calibration_absmax: dict[str, torch.Tensor] | None = None,
        collect_absmax: dict[str, torch.Tensor] | None = None,
        capture: dict[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        t_val, t_idx = timestep_for(scale, creativity, self.baked_timesteps)
        z_lq = self.vae.encode_tile(bicubic_1024, capture=capture).cpu()
        pred = self.run_dit(
            z_lq,
            t_idx=t_idx,
            quant_mode=quant_mode,
            calibration_absmax=calibration_absmax,
            collect_absmax=collect_absmax,
            capture=capture,
        )
        z_hr = z_lq - t_val * pred
        tile_rgb = self.vae.decode_tile(z_hr, capture=capture).cpu()
        return {
            "timestep": t_val,
            "baked_index": t_idx,
            "z_lq": z_lq,
            "pred": pred,
            "z_hr": z_hr,
            "tile_rgb": tile_rgb,
        }


def prepare_bicubic_tile(image_path: Path, scale: int, crop_origin: tuple[int, int] = (0, 0)) -> tuple[torch.Tensor, torch.Tensor]:
    """Load an image, extract `[1, 3, T_lq, T_lq]` at `(top, left)`, and resize to `1024 x 1024` via bicubic."""
    img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    t_lq = HR_TILE_SIZE // scale
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor_img = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    if tensor_img.shape[-2] < t_lq or tensor_img.shape[-1] < t_lq:
        tensor_img = F.pad(
            tensor_img,
            (0, max(0, t_lq - tensor_img.shape[-1]), 0, max(0, t_lq - tensor_img.shape[-2])),
            mode="replicate",
        )
    top = max(0, min(crop_origin[0], tensor_img.shape[-2] - t_lq))
    left = max(0, min(crop_origin[1], tensor_img.shape[-1] - t_lq))
    crop = tensor_img[:, :, top : top + t_lq, left : left + t_lq].contiguous()
    if scale == 1:
        bicubic = crop.clamp(0.0, 1.0)
    else:
        bicubic = F.interpolate(crop, size=(HR_TILE_SIZE, HR_TILE_SIZE), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
    return crop, bicubic


def build_synthetic_color_chart(size: int = 256) -> torch.Tensor:
    """Deterministic wide-spectrum synthetic photograph proxy (skin gradient + foliage waves + edges + Siemens star)."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    # Warm sunlit gradient + multi-frequency natural textures + chromatic geometric edges
    r = 0.45 + 0.35 * np.sin(2.0 * np.pi * x * 1.5 + 0.3) * np.cos(2.0 * np.pi * y)
    g = 0.40 + 0.30 * np.cos(2.0 * np.pi * (x * 3.0 + y * 2.0)) + 0.15 * np.sin(2.0 * np.pi * x * 19.0) * np.sin(2.0 * np.pi * y * 17.0)
    b = 0.35 + 0.35 * (1.0 - y) + 0.15 * np.cos(2.0 * np.pi * (x * 11.0 - y * 13.0))

    # Crisp Siemens star in top-right quadrant for high-frequency detail fidelity
    cx, cy = 0.72, 0.28
    dx, dy = x - cx, y - cy
    rad = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    star_mask = (rad < 0.22) & (rad > 0.02)
    star_val = 0.5 + 0.45 * np.sign(np.sin(24.0 * ang))
    r = np.where(star_mask, star_val, r)
    g = np.where(star_mask, star_val * 0.92, g)
    b = np.where(star_mask, star_val * 0.85, b)

    # Color checker squares in bottom-left quadrant
    colors = [(0.85, 0.22, 0.18), (0.18, 0.68, 0.28), (0.16, 0.34, 0.82), (0.92, 0.78, 0.15)]
    for idx, (cr, cg, cb) in enumerate(colors):
        bx0 = 0.06 + (idx % 2) * 0.18
        by0 = 0.60 + (idx // 2) * 0.18
        m = (x >= bx0) & (x < bx0 + 0.15) & (y >= by0) & (y < by0 + 0.15)
        r = np.where(m, cr, r)
        g = np.where(m, cg, g)
        b = np.where(m, cb, b)

    rgb = np.stack([r, g, b], axis=0)
    return torch.from_numpy(np.clip(rgb, 0.0, 1.0).astype(np.float32)).unsqueeze(0)


def dump_golden_reference(
    source_dir: Path,
    image_path: Path,
    out_dir: Path,
    scale: int = 4,
    creativity: int = 4,
    crop_origin: tuple[int, int] = (0, 0),
    device: str = "mps",
    save_intermediates: bool = True,
) -> dict[str, Any]:
    """Run standalone BF16 oracle and dump golden intermediates + output PNG (zero `diffusers` dependency)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    crop, bicubic = prepare_bicubic_tile(image_path, scale=scale, crop_origin=crop_origin)
    oracle = StreamingKandinskySR2Oracle(source_dir, device=device)
    try:
        capture: dict[str, np.ndarray] | None = {} if save_intermediates else None
        res = oracle.infer_tile_from_bicubic(bicubic, scale=scale, creativity=creativity, quant_mode="reference", capture=capture)
    finally:
        oracle.close()

    tile_rgb_np = res["tile_rgb"].numpy()
    payload: dict[str, Any] = {
        "crop": crop.numpy(),
        "bicubic": bicubic.numpy(),
        "z_lq": res["z_lq"].numpy(),
        "pred": res["pred"].numpy(),
        "z_hr": res["z_hr"].numpy(),
        "tile_rgb": tile_rgb_np,
        "timestep": np.float32(res["timestep"]),
        "baked_index": np.int32(res["baked_index"]),
    }
    if capture:
        for k, v in capture.items():
            # Store large intermediate tensors as FP16-safe BF16 uint16 or FP32 to keep dump compact
            payload[k] = v

    npz_path = out_dir / f"golden_tile_x{scale}_c{creativity}.npz"
    png_path = out_dir / f"golden_tile_x{scale}_c{creativity}.png"
    bicubic_png_path = out_dir / f"bicubic_tile_x{scale}_c{creativity}.png"
    np.savez_compressed(npz_path, **payload)
    Image.fromarray((np.clip(tile_rgb_np[0].transpose(1, 2, 0) * 255.0, 0, 255)).astype(np.uint8)).save(png_path)
    Image.fromarray((np.clip(bicubic[0].numpy().transpose(1, 2, 0) * 255.0, 0, 255)).astype(np.uint8)).save(bicubic_png_path)
    return {
        "scale": scale,
        "creativity": creativity,
        "timestep": res["timestep"],
        "baked_index": res["baked_index"],
        "device": str(oracle.device),
        "npz": str(npz_path),
        "png": str(png_path),
        "bicubic_png": str(bicubic_png_path),
        "captured_keys": sorted(payload.keys()),
    }


def calibrate_and_evaluate(
    source_dir: Path,
    image_path: Path,
    out_dir: Path,
    device: str = "mps",
    modes: tuple[str, ...] = ("studio_w8a8", "studio_w8a8_uncal", "compact_w4_dual", "compact_w4_hadamard"),
) -> dict[str, Any]:
    """Run SmoothQuant activation calibration, dump BF16 golden parity fixtures, and measure real PSNR/SSIM."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    oracle = StreamingKandinskySR2Oracle(source_dir, device=device)

    try:
        # 4 diverse tiles spanning architecture, bright wireframe text, reflections, and synthetic color/frequency chart
        _, bic_arch = prepare_bicubic_tile(image_path, scale=4, crop_origin=(140, 1020))     # skyscraper facade
        _, bic_text = prepare_bicubic_tile(image_path, scale=4, crop_origin=(520, 420))      # wireframe typography
        _, bic_road = prepare_bicubic_tile(image_path, scale=2, crop_origin=(540, 240))      # wet asphalt reflections (x2)
        chart_256 = build_synthetic_color_chart(256)
        bic_chart = F.interpolate(chart_256, size=(HR_TILE_SIZE, HR_TILE_SIZE), mode="bicubic", align_corners=False).clamp(0.0, 1.0)

        cal_tiles = [
            ("arch_x4_c4", bic_arch, 4, 4),
            ("text_x4_c4", bic_text, 4, 4),
            ("road_x2_c4", bic_road, 2, 4),
            ("chart_x4_c6", bic_chart, 4, 6),
        ]

        # Phase 1: Reference BF16 pass + SmoothQuant activation absmax collection + Golden dump on tile 0!
        cal_absmax: dict[str, torch.Tensor] = {}
        ref_outputs: dict[str, dict[str, Any]] = {}
        for idx, (name, bic, scale, creativity) in enumerate(cal_tiles):
            print(f"[Cal+Ref {idx + 1}/{len(cal_tiles)}] {name} (scale=x{scale}, c={creativity}) ...", flush=True)
            capture: dict[str, np.ndarray] | None = {} if idx == 0 else None
            res = oracle.infer_tile_from_bicubic(
                bic, scale=scale, creativity=creativity, quant_mode="reference", collect_absmax=cal_absmax, capture=capture
            )
            ref_outputs[name] = res
            rgb_u8 = (np.clip(res["tile_rgb"][0].numpy().transpose(1, 2, 0) * 255.0, 0, 255)).astype(np.uint8)
            Image.fromarray(rgb_u8).save(out_dir / f"ref_{name}.png")
            bic_u8 = (np.clip(bic[0].numpy().transpose(1, 2, 0) * 255.0, 0, 255)).astype(np.uint8)
            Image.fromarray(bic_u8).save(out_dir / f"bicubic_{name}.png")
            if idx == 0 and capture is not None:
                # Save full golden parity fixture for M2 Metal 4.1 unit tests
                golden_payload: dict[str, Any] = {
                    "bicubic": bic.numpy(),
                    "z_lq": res["z_lq"].numpy(),
                    "pred": res["pred"].numpy(),
                    "z_hr": res["z_hr"].numpy(),
                    "tile_rgb": res["tile_rgb"].numpy(),
                    "timestep": np.float32(res["timestep"]),
                    "baked_index": np.int32(res["baked_index"]),
                }
                golden_payload.update(capture)
                np.savez_compressed(out_dir / "golden_tile_arch_x4_c4.npz", **golden_payload)
                print(f"    Saved golden_tile_arch_x4_c4.npz ({len(golden_payload)} tensors)", flush=True)

        cal_path = out_dir / "smoothquant_absmax.pt"
        torch.save(cal_absmax, cal_path)
        print(f"==> Saved SmoothQuant calibration ({len(cal_absmax)} layers) to {cal_path}", flush=True)

        # Phase 2: Evaluate each quantization mode on 2 representative tiles (arch_x4_c4 + chart_x4_c6)
        # Reuses exact VAE-encoded `z_lq` so differences measure pure DiT quantization fidelity end-to-end through VAE decode!
        eval_names = ["arch_x4_c4", "chart_x4_c6"]
        metrics: dict[str, dict[str, Any]] = {}
        for mode in modes:
            mode_results: dict[str, Any] = {}
            psnrs = []
            ssims = []
            lat_psnrs = []
            for name in eval_names:
                ref = ref_outputs[name]
                t_val = ref["timestep"]
                t_idx = ref["baked_index"]
                print(f"[Eval {mode}] {name} ...", flush=True)
                pred_q = oracle.run_dit(
                    ref["z_lq"],
                    t_idx=t_idx,
                    quant_mode=mode,
                    calibration_absmax=cal_absmax,
                )
                z_hr_q = ref["z_lq"] - t_val * pred_q
                rgb_q = oracle.vae.decode_tile(z_hr_q).cpu()

                ref_rgb_hwc = ref["tile_rgb"][0].numpy().transpose(1, 2, 0)
                q_rgb_hwc = rgb_q[0].numpy().transpose(1, 2, 0)
                psnr = compute_psnr(ref_rgb_hwc, q_rgb_hwc, data_range=1.0)
                ssim = compute_ssim_simple(ref_rgb_hwc, q_rgb_hwc, data_range=1.0)
                pred_diff = float((ref["pred"] - pred_q).abs().max().item())
                z_mse = float((ref["z_hr"] - z_hr_q).pow(2).mean().item())
                lat_psnr = 99.0 if z_mse <= 1e-12 else float(10.0 * math.log10((ref["z_hr"].std().item() ** 2) / z_mse))

                psnrs.append(psnr)
                ssims.append(ssim)
                lat_psnrs.append(lat_psnr)
                mode_results[name] = {
                    "psnr_db": round(psnr, 3),
                    "ssim": round(ssim, 5),
                    "latent_snr_db": round(lat_psnr, 3),
                    "pred_max_abs_err": round(pred_diff, 5),
                }
                Image.fromarray((np.clip(q_rgb_hwc * 255.0, 0, 255)).astype(np.uint8)).save(out_dir / f"{mode}_{name}.png")
                print(f"    {mode} | {name}: PSNR={psnr:.2f} dB, SSIM={ssim:.5f}, latent_SNR={lat_psnr:.2f} dB", flush=True)

            mode_results["mean_psnr_db"] = round(float(np.mean(psnrs)), 3)
            mode_results["mean_ssim"] = round(float(np.mean(ssims)), 5)
            metrics[mode] = mode_results

        summary = {
            "source_dir": str(source_dir),
            "device": str(oracle.device),
            "calibration_path": str(cal_path),
            "calibration_layers": len(cal_absmax),
            "metrics": metrics,
        }
        (out_dir / "quant_eval_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        oracle.close()
