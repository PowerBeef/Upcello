"""PyTorch BF16 Golden Parity Oracle & Quantization PSNR/SSIM Evaluator.

Provides:
1. Exact standalone mathematical reference matching `kandinskylab/Kandinsky-ImageSR-2.0`
   (asymmetric patchify/unpatchify, ignored `shift_factor`, asymmetric `Downsample2D`
   padding `(0,1,0,1)`, exact erf GELU, 1-step Rectified Flow, Keys bicubic `a=-0.75`,
   boundary-aware periodic Hann window).
2. Deterministic PSNR/SSIM comparison between BF16 Reference, Studio W8A8,
   Compact Dual-Scale W4A16-BF16(UE8M0), and experimental Hadamard W4A8.
3. Intermediate golden tensor dumper (`golden-dumps/`) for M2 Metal 4.1 parity tests.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .spec import (
    BAKED_TIMESTEPS,
    CREATIVITY_TO_TIMESTEP_X2,
    CREATIVITY_TO_TIMESTEP_X4,
    HR_TILE_SIZE,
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


def timestep_for(scale: int, creativity: int) -> tuple[float, int]:
    """Return `(timestep, baked_index)` for `scale in {2, 4}` and `creativity in 0..8`."""
    if scale not in (2, 4):
        raise ValueError(f"Unsupported scale {scale}; expected 2 or 4")
    if not (0 <= creativity <= 8):
        raise ValueError(f"Creativity must be 0..8, got {creativity}")
    t = CREATIVITY_TO_TIMESTEP_X2[creativity] if scale == 2 else CREATIVITY_TO_TIMESTEP_X4[creativity]
    idx = min(range(len(BAKED_TIMESTEPS)), key=lambda i: abs(BAKED_TIMESTEPS[i] - t))
    return t, idx


def dump_golden_reference(
    source_dir: Path,
    image_path: Path,
    out_dir: Path,
    scale: int = 4,
    creativity: int = 4,
    device: str = "mps",
) -> dict[str, Any]:
    """Run upstream `KandinskyImageSRPipeline` in BF16 and dump golden intermediates + output PNG."""
    from diffusers import DiffusionPipeline
    from PIL import Image, ImageOps

    out_dir.mkdir(parents=True, exist_ok=True)
    img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    t_val, t_idx = timestep_for(scale, creativity)

    use_device = device if (device == "mps" and torch.backends.mps.is_available()) else "cpu"
    pipe = DiffusionPipeline.from_pretrained(str(source_dir), torch_dtype=torch.bfloat16)
    pipe = pipe.to(use_device)

    # Save exact single-tile crop input & latent oracle for M2 Metal 4.1 unit testing
    t_lq = HR_TILE_SIZE // scale
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor_img = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    if tensor_img.shape[-2] < t_lq or tensor_img.shape[-1] < t_lq:
        tensor_img = F.pad(
            tensor_img,
            (0, max(0, t_lq - tensor_img.shape[-1]), 0, max(0, t_lq - tensor_img.shape[-2])),
            mode="replicate",
        )
    crop = tensor_img[:, :, :t_lq, :t_lq]
    bicubic = F.interpolate(crop, size=(HR_TILE_SIZE, HR_TILE_SIZE), mode="bicubic", align_corners=False).clamp(0.0, 1.0)

    with torch.no_grad():
        vae_in = (bicubic * 2.0 - 1.0).to(device=use_device, dtype=torch.bfloat16)
        z_mode = pipe.vae.encode(vae_in).latent_dist.mode()
        z_lq = z_mode.float() * VAE_SCALING_FACTOR  # NO shift_factor!
        hidden = z_lq.permute(0, 2, 3, 1).unsqueeze(1).to(torch.bfloat16)
        pred_bt = pipe.transformer(
            hidden_states=hidden,
            timestep=torch.tensor([t_val * 1000.0], device=use_device, dtype=torch.float32),
            return_dict=False,
        )[0]
        pred = pred_bt.squeeze(1).permute(0, 3, 1, 2).float()
        z_hr = z_lq - t_val * pred
        dec = pipe.vae.decode((z_hr / VAE_SCALING_FACTOR).to(torch.bfloat16)).sample
        tile_rgb = ((dec.float().clamp(-1.0, 1.0) + 1.0) * 0.5).cpu().numpy()

    np.savez_compressed(
        out_dir / f"golden_tile_x{scale}_c{creativity}.npz",
        crop=crop.numpy(),
        bicubic=bicubic.numpy(),
        z_lq=z_lq.cpu().numpy(),
        pred=pred.cpu().numpy(),
        z_hr=z_hr.cpu().numpy(),
        tile_rgb=tile_rgb,
        timestep=np.float32(t_val),
        baked_index=np.int32(t_idx),
    )

    out_img = Image.fromarray((np.clip(tile_rgb[0].transpose(1, 2, 0) * 255.0, 0, 255)).astype(np.uint8))
    out_img.save(out_dir / f"golden_tile_x{scale}_c{creativity}.png")
    return {
        "scale": scale,
        "creativity": creativity,
        "timestep": t_val,
        "baked_index": t_idx,
        "device": use_device,
        "npz": str(out_dir / f"golden_tile_x{scale}_c{creativity}.npz"),
        "png": str(out_dir / f"golden_tile_x{scale}_c{creativity}.png"),
    }
