#!/usr/bin/env python3
"""Upcello Image Quality, Upstream Parity & Visual Proof Harness.

Computes deterministic full-reference & perceptual image-quality metrics comparing
Upcello's Metal 4.1 tiers (Studio W8A8, Reference BF16) against
upstream PyTorch BF16 (`kandinskylab/Kandinsky-ImageSR-2.0`) and bicubic baselines:

  - RGB PSNR (dB) & BT.709 Luminance Y-PSNR (dB)
  - Windowed SSIM (11x11 Gaussian) & 3-Scale MS-SSIM
  - Exact CIEDE2000 perceptual color difference (mean, p95, % < 1.0 JND, % < 2.0)
  - High-Frequency Sobel & Laplacian Sharpness Gain vs. Bicubic & Parity vs. Oracle
  - Multi-Tile Seam Continuity Index across actual tile overlap boundaries
  - ICC conversion and image metadata presence
  - Publication-grade darkroom visual proof sheet PNG (full + magnified detail crop + 10x diff map)
"""
from __future__ import annotations

import argparse
import io
import json
import math
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFont, ImageOps

from fixtures import MODELS, sha256, verify_models


# ---------------------------------------------------------------------------
# Color & Perceptual Math (Pure NumPy, Deterministic)
# ---------------------------------------------------------------------------

def load_rgb_f32(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load an image or raw `.f32` / `.npz` tensor into float32 HWC [0, 1]."""
    suffix = path.suffix.lower()
    meta: dict[str, Any] = {"path": str(path), "format": suffix.lstrip(".")}
    if suffix in (".npz", ".f32"):
        if suffix == ".npz":
            with np.load(path, allow_pickle=False) as z:
                key = next((k for k in ("tile_rgb", "rgb_out", "hr_rgb", "golden_rgb", "output") if k in z), None)
                if key is None:
                    raise ValueError(f"No RGB array in {path}")
                arr = np.asarray(z[key], dtype=np.float32)
                meta["npz_key"] = key
            if arr.ndim == 4 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
                arr = arr.transpose(1, 2, 0)
        else:
            if path.stat().st_size != 3 * 1024 * 1024 * 4:
                raise ValueError(f"Expected one 3x1024x1024 float32 tile in {path}")
            arr = np.fromfile(path, dtype="<f4").reshape(3, 1024, 1024).transpose(1, 2, 0)
        if arr.ndim != 3 or arr.shape[2] != 3 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid or non-finite RGB tensor in {path}")
        meta["shape"] = list(arr.shape)
        meta["clipped_samples"] = int(np.count_nonzero((arr < 0) | (arr > 1)))
        return np.clip(arr, 0.0, 1.0), meta

    with Image.open(path) as im:
        meta["mode"] = im.mode
        meta["size"] = list(im.size)
        meta["has_icc"] = "icc_profile" in im.info and bool(im.info["icc_profile"])
        meta["has_exif"] = "exif" in im.info and bool(im.info["exif"])
        meta["has_xmp"] = any(k.lower().endswith("xmp") for k in im.info.keys())
        meta["digital_source_type"] = im.info.get("DigitalSourceType")
        meta["has_gps"] = bool(im.getexif().get_ifd(0x8825))
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        if meta["has_icc"]:
            profile = ImageCms.getOpenProfile(io.BytesIO(im.info["icc_profile"]))
            meta["icc_description"] = ImageCms.getProfileDescription(profile).strip()
            rgb = ImageCms.profileToProfile(rgb, profile, ImageCms.createProfile("sRGB"))
        meta["metric_space"] = "8-bit sRGB"
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        meta["shape"] = list(arr.shape)
        return arr, meta


def bicubic_resize(img_f32: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    """Reference bicubic upscale in [0, 1] float32 for baseline sharpness/gain comparison."""
    u8 = np.clip(np.round(img_f32 * 255.0), 0, 255).astype(np.uint8)
    im = Image.fromarray(u8).resize((dst_w, dst_h), resample=Image.Resampling.BICUBIC)
    return np.asarray(im, dtype=np.float32) / 255.0


def rgb_to_luma_bt709(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float64)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Exact sRGB [0,1] -> CIE L*a*b* (D65) in float64."""
    c = np.clip(rgb.astype(np.float64), 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    # sRGB to XYZ D65
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    fx = np.where(x > eps, np.cbrt(x), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(y), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(z), (kappa * z + 16.0) / 116.0)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([L, a, b_ch], axis=-1)


def ciede2000(rgb1: np.ndarray, rgb2: np.ndarray) -> np.ndarray:
    """Vectorized exact CIEDE2000 Delta-E between two sRGB [0,1] HWC images."""
    lab1 = srgb_to_lab(rgb1)
    lab2 = srgb_to_lab(rgb2)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p

    prodC = C1p * C2p
    dh = h2p - h1p
    dhp = np.where(
        prodC == 0.0,
        0.0,
        np.where(np.abs(dh) <= 180.0, dh, np.where(dh > 180.0, dh - 360.0, dh + 360.0)),
    )
    dHp = 2.0 * np.sqrt(prodC) * np.sin(np.radians(0.5 * dhp))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1p + C2p)
    h_sum = h1p + h2p
    h_bar_p = np.where(
        prodC == 0.0,
        h_sum,
        np.where(
            np.abs(dh) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p ** 7
    RC = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7))
    L50_sq = (L_bar_p - 50.0) ** 2
    SL = 1.0 + (0.015 * L50_sq) / np.sqrt(20.0 + L50_sq)
    SC = 1.0 + 0.045 * C_bar_p
    SH = 1.0 + 0.015 * C_bar_p * T
    RT = -np.sin(np.radians(2.0 * d_theta)) * RC

    term_L = dLp / SL
    term_C = dCp / SC
    term_H = dHp / SH
    return np.sqrt(np.maximum(0.0, term_L ** 2 + term_C ** 2 + term_H ** 2 + RT * term_C * term_H))


def delta_e_map(candidate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Per-pixel CIEDE2000. Bands limit peak Lab working buffers on large photos."""
    de = np.empty(candidate.shape[:2], dtype=np.float64)
    for row in range(0, candidate.shape[0], 128):
        band = slice(row, row + 128)
        de[band] = ciede2000(candidate[band], reference[band])
    return de


def _gaussian_blur_1d(arr: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    pad = len(kernel) // 2
    pad_spec = [(0, 0)] * arr.ndim
    pad_spec[axis] = (pad, pad)
    padded = np.pad(arr, pad_spec, mode="reflect")
    out = np.zeros_like(arr, dtype=np.float64)
    for i, w in enumerate(kernel):
        sl = [slice(None)] * arr.ndim
        sl[axis] = slice(i, i + arr.shape[axis])
        out += w * padded[tuple(sl)]
    return out


def _gaussian_filter_2d(img: np.ndarray, sigma: float = 1.5, radius: int = 5) -> np.ndarray:
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (xs / sigma) ** 2)
    k /= k.sum()
    tmp = _gaussian_blur_1d(img, k, axis=0)
    return _gaussian_blur_1d(tmp, k, axis=1)


def compute_ssim_channel(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return (SSIM, contrast-structure CS) on a 2D float64 image in [0, 1]."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = _gaussian_filter_2d(x)
    mu_y = _gaussian_filter_2d(y)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sig_x2 = np.maximum(0.0, _gaussian_filter_2d(x * x) - mu_x2)
    sig_y2 = np.maximum(0.0, _gaussian_filter_2d(y * y) - mu_y2)
    sig_xy = _gaussian_filter_2d(x * y) - mu_xy

    cs_map = (2.0 * sig_xy + c2) / (sig_x2 + sig_y2 + c2)
    ssim_map = ((2.0 * mu_xy + c1) / (mu_x2 + mu_y2 + c1)) * cs_map
    return float(ssim_map.mean()), float(np.maximum(0.0, cs_map.mean()))


def compute_ssim_and_msssim(rgb1: np.ndarray, rgb2: np.ndarray) -> tuple[float, float]:
    """Compute RGB-averaged SSIM and 3-scale luminance MS-SSIM."""
    ch_ssims = [compute_ssim_channel(rgb1[..., c].astype(np.float64), rgb2[..., c].astype(np.float64))[0] for c in range(3)]
    ssim_val = float(np.mean(ch_ssims))

    # 3-scale MS-SSIM on BT.709 luminance (fast & accurate for 1024px+ photos)
    y1 = rgb_to_luma_bt709(rgb1)
    y2 = rgb_to_luma_bt709(rgb2)
    weights = [0.2856, 0.4288, 0.2856]
    cs_vals = []
    final_ssim = ssim_val
    for lvl in range(3):
        s_val, cs_val = compute_ssim_channel(y1, y2)
        if lvl < 2:
            cs_vals.append(max(1e-6, cs_val))
            h, w = y1.shape
            if h < 32 or w < 32:
                final_ssim = max(1e-6, s_val)
                break
            y1 = 0.25 * (y1[0:h - (h % 2):2, 0:w - (w % 2):2] + y1[1:h - (h % 2):2, 0:w - (w % 2):2] +
                         y1[0:h - (h % 2):2, 1:w - (w % 2):2] + y1[1:h - (h % 2):2, 1:w - (w % 2):2])
            y2 = 0.25 * (y2[0:h - (h % 2):2, 0:w - (w % 2):2] + y2[1:h - (h % 2):2, 0:w - (w % 2):2] +
                         y2[0:h - (h % 2):2, 1:w - (w % 2):2] + y2[1:h - (h % 2):2, 1:w - (w % 2):2])
        else:
            final_ssim = max(1e-6, s_val)
    ms_ssim = final_ssim ** weights[-1]
    for w_i, cs_i in zip(weights[:-1], cs_vals):
        ms_ssim *= cs_i ** w_i
    return ssim_val, float(ms_ssim)


def compute_sharpness_metrics(rgb: np.ndarray) -> dict[str, float]:
    """High-frequency detail metrics: Sobel mean gradient magnitude & Laplacian variance."""
    if min(rgb.shape[:2]) < 3:
        raise ValueError("Sharpness requires at least 3x3 pixels")
    y = rgb_to_luma_bt709(rgb)
    # 3x3 Sobel
    gx = (
        -y[:-2, :-2] + y[:-2, 2:]
        - 2.0 * y[1:-1, :-2] + 2.0 * y[1:-1, 2:]
        - y[2:, :-2] + y[2:, 2:]
    )
    gy = (
        -y[:-2, :-2] - 2.0 * y[:-2, 1:-1] - y[:-2, 2:]
        + y[2:, :-2] + 2.0 * y[2:, 1:-1] + y[2:, 2:]
    )
    sobel_mag = np.hypot(gx, gy)
    lap = (
        y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:]
        - 4.0 * y[1:-1, 1:-1]
    )
    return {
        "sobel_mean": float(sobel_mag.mean()),
        "sobel_p95": float(np.percentile(sobel_mag, 95)),
        "laplacian_var": float(lap.var()),
    }


def seam_coordinates(length: int, tile_size: int, stride: int) -> list[int]:
    """Follow TileGridPlanner.tilePositions, including a shifted last tile."""
    if length <= tile_size:
        return []
    last = length - tile_size
    starts = [*range(0, last, stride), last]
    return sorted({pos for left, right in zip(starts, starts[1:])
                   for pos in (right, (right + left + tile_size) // 2, left + tile_size)
                   if 3 <= pos <= length - 3})


def compute_seam_continuity(rgb: np.ndarray, tile_size: int = 1024, stride: int = 768) -> dict[str, Any]:
    """Compare overlap edges and midpoints to adjacent gradients. One tile has no seams."""
    y = rgb_to_luma_bt709(rgb)
    ratios: list[float] = []
    for plane in (y, y.T):
        for x in seam_coordinates(plane.shape[1], tile_size, stride):
            jump = float(np.abs(plane[:, x] - plane[:, x - 1]).mean())
            neighbors = float(0.5 * (np.abs(plane[:, x - 2] - plane[:, x - 3]).mean()
                                     + np.abs(plane[:, x + 2] - plane[:, x + 1]).mean()))
            ratios.append(jump / max(neighbors, 1e-6) if jump or neighbors else 1.0)
    return {
        "seam_boundaries_checked": len(ratios),
        "mean_seam_ratio": float(np.mean(ratios)) if ratios else None,
        "max_seam_ratio": max(ratios, default=None),
    }


def seam_label(seams: dict[str, Any]) -> str:
    ratio = seams["mean_seam_ratio"]
    return f"Seam {ratio:.3f}x" if ratio is not None else "No tile boundaries"


@dataclass
class PairQualityMetrics:
    psnr_rgb_db: float
    psnr_luma_db: float
    ssim: float
    ms_ssim: float
    delta_e2000_mean: float
    delta_e2000_p95: float
    delta_e2000_below_1_pct: float
    delta_e2000_below_2_pct: float
    mae: float
    max_abs_err: float
    sharpness_candidate_sobel: float
    sharpness_reference_sobel: float
    sharpness_ratio_vs_ref: float
    laplacian_var_candidate: float
    laplacian_var_reference: float


def evaluate_pair(candidate: np.ndarray, reference: np.ndarray) -> PairQualityMetrics:
    if candidate.shape != reference.shape:
        raise ValueError(f"Shape mismatch: candidate {candidate.shape} vs reference {reference.shape}")
    diff = candidate.astype(np.float64) - reference.astype(np.float64)
    mse_rgb = float(np.mean(diff ** 2))
    psnr_rgb = 99.0 if mse_rgb <= 1e-12 else float(-10.0 * math.log10(mse_rgb))

    y_diff = rgb_to_luma_bt709(candidate) - rgb_to_luma_bt709(reference)
    mse_y = float(np.mean(y_diff ** 2))
    psnr_y = 99.0 if mse_y <= 1e-12 else float(-10.0 * math.log10(mse_y))

    ssim_val, msssim_val = compute_ssim_and_msssim(candidate, reference)
    de = delta_e_map(candidate, reference)
    sc = compute_sharpness_metrics(candidate)
    sr = compute_sharpness_metrics(reference)

    return PairQualityMetrics(
        psnr_rgb_db=round(psnr_rgb, 3),
        psnr_luma_db=round(psnr_y, 3),
        ssim=round(ssim_val, 5),
        ms_ssim=round(msssim_val, 5),
        delta_e2000_mean=round(float(de.mean()), 4),
        delta_e2000_p95=round(float(np.percentile(de, 95)), 4),
        delta_e2000_below_1_pct=round(float((de < 1.0).mean() * 100.0), 2),
        delta_e2000_below_2_pct=round(float((de < 2.0).mean() * 100.0), 2),
        mae=round(float(np.abs(diff).mean()), 6),
        max_abs_err=round(float(np.abs(diff).max()), 6),
        sharpness_candidate_sobel=round(sc["sobel_mean"], 5),
        sharpness_reference_sobel=round(sr["sobel_mean"], 5),
        sharpness_ratio_vs_ref=round(sc["sobel_mean"] / max(1e-8, sr["sobel_mean"]), 4),
        laplacian_var_candidate=round(sc["laplacian_var"], 6),
        laplacian_var_reference=round(sr["laplacian_var"], 6),
    )


# ---------------------------------------------------------------------------
# Visual Proof Contact Sheet Generator (-ello Obsidian Aesthetic)
# ---------------------------------------------------------------------------

def find_highest_detail_crop(rgb: np.ndarray, crop_size: int = 192) -> tuple[int, int]:
    """Locate the highest high-frequency detail region automatically for 300% zoom inspection."""
    h, w, _ = rgb.shape
    cs = min(crop_size, h, w)
    y = rgb_to_luma_bt709(rgb)
    gx = np.abs(np.diff(y, axis=1))
    gy = np.abs(np.diff(y, axis=0))
    energy = gx[:-1, :] + gy[:, :-1]
    step = max(16, cs // 4)
    best_score = -1.0
    best_xy = (max(0, (w - cs) // 2), max(0, (h - cs) // 2))
    for cy in range(0, max(1, h - cs), step):
        for cx in range(0, max(1, w - cs), step):
            sc = float(energy[cy:cy + cs - 1, cx:cx + cs - 1].mean())
            if sc > best_score:
                best_score = sc
                best_xy = (cx, cy)
    return best_xy


def build_contact_sheet(
    panels: list[dict[str, Any]],
    out_path: Path,
    title: str,
    subtitle: str,
) -> None:
    """Render a crisp darkroom contact sheet: top row full view, bottom row magnified detail crop."""
    n = len(panels)
    if n == 0:
        return
    panel_w = 340
    gap = 14
    margin = 24
    header_h = 74
    label_h = 54
    crop_h = 260

    sample_rgb = panels[-2 if panels[-1].get("heatmap") else -1]["rgb"]
    img_h, img_w, _ = sample_rgb.shape
    full_h = int(round(panel_w * (img_h / max(1, img_w))))
    full_h = max(200, min(360, full_h))
    crop_src = min(144, img_h, img_w)
    crop_x, crop_y = find_highest_detail_crop(sample_rgb, crop_size=crop_src)

    total_w = margin * 2 + n * panel_w + (n - 1) * gap
    total_h = margin * 2 + header_h + full_h + label_h + 14 + crop_h + 24

    canvas = Image.new("RGB", (total_w, total_h), (13, 14, 18))  # #0D0E12
    draw = ImageDraw.Draw(canvas)

    def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
        candidates = (
            ["/System/Library/Fonts/SFNSRounded.ttf", "/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc"]
            if bold else
            ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Helvetica.ttc"]
        )
        for p in candidates:
            if Path(p).exists():
                try:
                    return ImageFont.truetype(p, size=size)
                except Exception:
                    pass
        return ImageFont.load_default()

    f_title = load_font(22, bold=True)
    f_sub = load_font(13, bold=False)
    f_label = load_font(14, bold=True)
    f_meta = load_font(11, bold=False)

    draw.text((margin, margin), title, fill=(242, 240, 235), font=f_title)
    draw.text((margin, margin + 30), subtitle, fill=(199, 194, 184), font=f_sub)

    y_full = margin + header_h
    y_label = y_full + full_h + 6
    y_crop = y_label + label_h + 6

    for idx, p in enumerate(panels):
        x0 = margin + idx * (panel_w + gap)
        rgb = p["rgb"]
        u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
        im_full = ImageOps.contain(Image.fromarray(u8), (panel_w, full_h), Image.Resampling.LANCZOS)
        left = x0 + (panel_w - im_full.width) // 2
        top = y_full + (full_h - im_full.height) // 2
        canvas.paste(im_full, (left, top))

        # Highlight auto-selected detail ROI on full panel
        rx0 = left + int(crop_x / img_w * im_full.width)
        ry0 = top + int(crop_y / img_h * im_full.height)
        rx1 = left + int((crop_x + crop_src) / img_w * im_full.width)
        ry1 = top + int((crop_y + crop_src) / img_h * im_full.height)
        draw.rectangle([rx0, ry0, rx1, ry1], outline=(122, 196, 186), width=2)
        draw.rectangle([x0, y_full, x0 + panel_w - 1, y_full + full_h - 1], outline=(48, 52, 66), width=1)

        accent = p.get("accent", (122, 196, 186))
        draw.text((x0 + 2, y_label), p["title"], fill=accent, font=f_label)
        draw.text((x0 + 2, y_label + 20), p.get("line1", ""), fill=(242, 240, 235), font=f_meta)
        draw.text((x0 + 2, y_label + 35), p.get("line2", ""), fill=(158, 153, 140), font=f_meta)

        crop_u8 = u8[crop_y:crop_y + crop_src, crop_x:crop_x + crop_src]
        im_crop = Image.fromarray(crop_u8).resize((crop_h, crop_h), resample=Image.Resampling.NEAREST)
        canvas.paste(im_crop, (x0 + (panel_w - crop_h) // 2, y_crop))
        draw.rectangle([x0, y_crop, x0 + panel_w - 1, y_crop + crop_h - 1], outline=(122, 196, 186), width=1)

    draw.text(
        (margin, y_crop + crop_h + 6),
        f"Auto-selected highest-detail ROI ({crop_src}x{crop_src} px @ ({crop_x},{crop_y}), nearest-neighbor pixel-accurate zoom)",
        fill=(158, 153, 140),
        font=f_meta,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def make_diff_heatmap(candidate: np.ndarray, reference: np.ndarray, gain: float = 10.0) -> np.ndarray:
    """10x amplified absolute RGB error heatmap (black -> teal -> gold -> coral)."""
    err = np.clip(np.abs(candidate - reference).mean(axis=-1) * gain, 0.0, 1.0)
    r = np.clip(err * 2.2 - 0.35, 0.0, 1.0)
    g = np.clip(1.6 * err * (1.0 - 0.55 * err), 0.0, 1.0)
    b = np.clip(0.85 * err * (1.0 - err * 1.1), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# CLI Commands
# ---------------------------------------------------------------------------

def cmd_compare(args: argparse.Namespace) -> int:
    cand, cand_meta = load_rgb_f32(Path(args.candidate))
    ref, ref_meta = load_rgb_f32(Path(args.reference))
    pair = evaluate_pair(cand, ref)
    seams = compute_seam_continuity(cand)

    result: dict[str, Any] = {
        "candidate": cand_meta,
        "reference": ref_meta,
        "parity": asdict(pair),
        "seam_continuity": seams,
    }
    if args.baseline:
        base, _ = load_rgb_f32(Path(args.baseline))
        if base.shape != cand.shape:
            base = bicubic_resize(base, cand.shape[1], cand.shape[0])
        base_pair = evaluate_pair(base, ref)
        result["baseline_vs_reference"] = asdict(base_pair)
        result["sharpness_gain_vs_baseline"] = round(
            pair.sharpness_candidate_sobel / max(1e-8, base_pair.sharpness_candidate_sobel), 4
        )
        result["psnr_gain_vs_baseline_db"] = round(pair.psnr_rgb_db - base_pair.psnr_rgb_db, 3)

    if args.contact_sheet:
        panels: list[dict[str, Any]] = []
        if args.baseline:
            panels.append({"title": "Bicubic Baseline", "rgb": base, "accent": (173, 181, 194), "line1": "Standard interpolation", "line2": ""})
        panels.append({
            "title": args.label or Path(args.candidate).stem,
            "rgb": cand,
            "accent": (122, 196, 186),
            "line1": f"PSNR {pair.psnr_rgb_db:.2f} dB · SSIM {pair.ssim:.4f}",
            "line2": f"dE00 {pair.delta_e2000_mean:.2f} · {pair.delta_e2000_below_1_pct:.1f}% < 1 JND",
        })
        panels.append({
            "title": "Reference",
            "rgb": ref,
            "accent": (237, 204, 138),
            "line1": Path(args.reference).name,
            "line2": f"Sobel {pair.sharpness_reference_sobel:.4f}",
        })
        panels.append({
            "title": "10x Error Heatmap", "heatmap": True,
            "rgb": make_diff_heatmap(cand, ref, gain=10.0),
            "accent": (217, 128, 128),
            "line1": f"MAE {pair.mae:.5f} · Max {pair.max_abs_err:.4f}",
            "line2": f"{seam_label(seams)}",
        })
        build_contact_sheet(
            panels,
            Path(args.contact_sheet),
            title="Upcello Image Quality & Parity Verification",
            subtitle=f"{cand.shape[1]}x{cand.shape[0]} · Candidate vs. supplied reference",
        )

    failed = []
    for flag, metric, below in (("min_psnr", pair.psnr_rgb_db, True), ("min_ms_ssim", pair.ms_ssim, True),
                                ("max_delta_e", pair.delta_e2000_mean, False)):
        limit = getattr(args, flag)
        if limit is not None and (not math.isfinite(limit) or (metric < limit if below else metric > limit)):
            failed.append(flag)
    if args.exact and not np.array_equal(cand, ref):
        failed.append("exact")
    result["failed_checks"] = failed
    return emit_report(args, result, bool(failed))


def worst_regions(de: np.ndarray, crop: int, top: int) -> list[dict[str, Any]]:
    """Rank square crops by mean CIEDE2000 on a half-crop grid and keep non-overlapping ones."""
    h, w = de.shape
    if min(h, w) < crop:
        raise ValueError(f"Crop {crop} exceeds the {w}x{h} image")
    step = max(1, crop // 2)
    rows = sorted({*range(0, h - crop + 1, step), h - crop})
    cols = sorted({*range(0, w - crop + 1, step), w - crop})
    integral = np.pad(de, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    scored = sorted(((integral[y + crop, x + crop] - integral[y, x + crop] - integral[y + crop, x] + integral[y, x],
                      y, x) for y in rows for x in cols), key=lambda item: (-item[0], item[1], item[2]))
    kept: list[dict[str, Any]] = []
    for score, y, x in scored:
        if len(kept) == top or score <= 0:
            break
        if all(abs(y - k["y"]) >= crop or abs(x - k["x"]) >= crop for k in kept):
            kept.append({"x": x, "y": y, "mean_delta_e": score / crop ** 2})
    return kept


def cmd_inspect(args: argparse.Namespace) -> int:
    """Write the highest-error regions as images small enough to view without resampling."""
    if args.top < 1 or args.crop < 32 or args.crop > 512:
        raise ValueError("Expected --top >= 1 and --crop between 32 and 512")
    cand, cand_meta = load_rgb_f32(Path(args.candidate))
    ref, ref_meta = load_rgb_f32(Path(args.reference))
    if cand.shape != ref.shape:
        raise ValueError(f"Shape mismatch: candidate {cand.shape} vs reference {ref.shape}")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    de = delta_e_map(cand, ref)
    zoom = 512 // args.crop  # Sheets stay within 1552 px, so an image viewer keeps every source pixel.
    regions = worst_regions(de, args.crop, args.top)
    for i, region in enumerate(regions, 1):
        box = np.s_[region["y"]:region["y"] + args.crop, region["x"]:region["x"] + args.crop]
        a, b = cand[box], ref[box]
        side = args.crop * zoom
        sheet = Image.new("RGB", (3 * side + 16, side), (122, 196, 186))
        for slot, panel in enumerate((a, b, make_diff_heatmap(a, b))):
            tile = Image.fromarray(np.round(np.clip(panel, 0, 1) * 255).astype(np.uint8))
            sheet.paste(tile.resize((side, side), Image.Resampling.NEAREST), (slot * (side + 8), 0))
        name = f"region-{i:02d}.png"
        sheet.save(out / name)
        region.update(file=name, mean_delta_e=round(float(region["mean_delta_e"]), 4),
                      p95_delta_e=round(float(np.percentile(de[box], 95)), 4),
                      max_delta_e=round(float(de[box].max()), 4))
    result = {"candidate": cand_meta, "reference": ref_meta, "identical": bool(np.array_equal(cand, ref)),
              "panels": ["candidate", "reference", "10x absolute error"], "crop": args.crop, "zoom": zoom,
              "image_mean_delta_e": round(float(de.mean()), 4), "regions": regions}
    args.out_json = str(out / "inspection.json")
    return emit_report(args, result, False)


def cmd_seams(args: argparse.Namespace) -> int:
    rgb, meta = load_rgb_f32(Path(args.candidate))
    seams = compute_seam_continuity(rgb)
    return emit_report(args, {"candidate": meta, "seam_continuity": seams}, not seams["seam_boundaries_checked"])


def emit_report(args: argparse.Namespace, result: dict, failed: bool) -> int:
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    print(json.dumps(result, indent=2, allow_nan=False))
    return int(failed)


def cmd_audit_tiers(args: argparse.Namespace) -> int:
    """Run Upcello CLI sequentially across Studio/Reference and build full proof report."""
    cli = Path(args.cli).resolve()
    models_dir = Path(args.models_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = args.tiers.split(",")
    if args.input_image:
        if args.golden_ref or args.bicubic_f32 or args.bicubic_in:
            raise ValueError("Use either a photo or a golden tile")
    elif not (args.golden_ref and args.bicubic_f32):
        raise ValueError("Oracle mode requires --golden-ref and --bicubic-f32")
    else:
        args.bicubic_in = args.bicubic_in or args.bicubic_f32
    verify_models(models_dir, selected)
    bp = None
    oracle_rgb: np.ndarray | None = None
    bicubic_rgb: np.ndarray | None = None
    if args.golden_ref:
        oracle_rgb, _ = load_rgb_f32(Path(args.golden_ref))
    if args.bicubic_in:
        bicubic_rgb, _ = load_rgb_f32(Path(args.bicubic_in))

    tier_reports: list[dict[str, Any]] = []
    panels: list[dict[str, Any]] = []

    if args.input_image:
        src_img, _ = load_rgb_f32(Path(args.input_image))
        scale = int(args.scale)
        ratio = min(1.0, (8192 // scale) / max(src_img.shape[:2]))
        dst_h, dst_w = [max(1, int(dim * ratio + 0.5)) * scale for dim in src_img.shape[:2]]
        bicubic_rgb = bicubic_resize(src_img, dst_w, dst_h)
        panels.append({
            "title": f"Pillow Bicubic x{scale}",
            "rgb": bicubic_rgb,
            "accent": (173, 181, 194),
            "line1": f"{dst_w}x{dst_h} baseline",
            "line2": f"Sobel {compute_sharpness_metrics(bicubic_rgb)['sobel_mean']:.4f}",
        })
    elif bicubic_rgb is not None:
        base_sharp = compute_sharpness_metrics(bicubic_rgb)["sobel_mean"]
        line1 = f"{bicubic_rgb.shape[1]}x{bicubic_rgb.shape[0]} input"
        if oracle_rgb is not None:
            bp = evaluate_pair(bicubic_rgb, oracle_rgb)
            line1 = f"PSNR {bp.psnr_rgb_db:.2f} dB · SSIM {bp.ssim:.4f}"
        panels.append({
            "title": "Bicubic Baseline",
            "rgb": bicubic_rgb,
            "accent": (173, 181, 194),
            "line1": line1,
            "line2": f"Sobel {base_sharp:.4f}",
        })

    for slug in selected:
        executable = Path(args.reference_cli).resolve() if slug == "reference" else cli
        model = MODELS[slug]
        model_path = models_dir / model["filename"]
        display = f"{model['displayName']} ({model['bytes'] / 1e9:.2f} GB)"
        accent = (122, 196, 186) if slug == "studio" else (191, 170, 220)
        filename = f"upcello_{slug}.png" if args.input_image else f"upcello_{slug}_tile.f32"
        # A stale file must never satisfy a successful CLI invocation with missing output.
        with tempfile.TemporaryDirectory(dir=out_dir) as staging:
            candidate = Path(staging) / filename
            if args.input_image:
                cmd = [
                    str(executable), "upscale", str(Path(args.input_image).resolve()), "-o", str(candidate),
                    "--model", str(model_path), "--scale", str(args.scale), "--creativity", str(args.creativity),
                    "--format", "png", "--bit-depth", "8", "--strip-gps", "--json",
                ]
            else:
                cmd = [
                    str(executable), "bench-tile", str(model_path), "--rgb-in", str(Path(args.bicubic_f32).resolve()),
                    "--out-rgb", str(candidate), "--t", str(args.timestep), "--tidx", str(args.tidx), "--json",
                ]
            if args.strip_512:
                cmd.append("--strip-512")
            t0 = time.monotonic()
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
            wall_ms = (time.monotonic() - t0) * 1000.0
            envelope = json.loads(proc.stdout)
            if proc.returncode or envelope.get("ok") is not True or envelope.get("command") != cmd[1]:
                raise ValueError(f"{slug} failed: {envelope.get('error')}")
            res = envelope["result"]
            gpu_ms = float(res["totalGpuMilliseconds" if args.input_image else "totalMs"])
            heap_mib = int(res["heapMiB"])
            if (res["tierID"] != (2 if slug == "studio" else 3) or not math.isfinite(gpu_ms)
                    or gpu_ms <= 0 or heap_mib != (512 if args.strip_512 else 768)):
                raise ValueError(f"Unexpected {slug} tier, timing or heap")
            cand_rgb, cand_meta = load_rgb_f32(candidate)
            if cand_rgb.shape != bicubic_rgb.shape or cand_meta.get("has_gps"):
                raise ValueError(f"{slug} output dimensions or GPS stripping failed")
            candidate.replace(out_dir / filename)
            cand_meta["path"] = str(out_dir / filename)
        if not args.input_image:
            u8 = np.clip(np.round(cand_rgb * 255.0), 0, 255).astype(np.uint8)
            Image.fromarray(u8).save(out_dir / f"upcello_{slug}_tile.png")

        sharp = compute_sharpness_metrics(cand_rgb)
        seams = compute_seam_continuity(cand_rgb)
        base_sobel = compute_sharpness_metrics(bicubic_rgb)["sobel_mean"] if bicubic_rgb is not None else sharp["sobel_mean"]
        sharp_gain = sharp["sobel_mean"] / max(1e-8, base_sobel)

        entry: dict[str, Any] = {
            "tier": slug,
            "display_name": display,
            "model_bytes": model_path.stat().st_size,
            "model_sha256": model["sha256"],
            "heap_mib": heap_mib,
            "gpu_ms": round(gpu_ms, 2),
            "wall_ms": round(wall_ms, 2),
            "sharpness": sharp,
            "sharpness_gain_vs_bicubic": round(sharp_gain, 4),
            "seam_continuity": seams,
            "metadata": cand_meta,
        }

        ref_target = oracle_rgb
        if ref_target is not None:
            pair = evaluate_pair(cand_rgb, ref_target)
            entry["vs_pytorch_bf16"] = asdict(pair)
            line1 = f"PSNR {pair.psnr_rgb_db:.2f} dB · SSIM {pair.ssim:.4f} · dE00 {pair.delta_e2000_mean:.2f}"
            line2 = f"{gpu_ms / 1000.0:.2f} s GPU · {heap_mib} MiB heap · {sharp_gain:.2f}x detail"
        else:
            line1 = f"{gpu_ms / 1000.0:.2f} s GPU · {heap_mib} MiB heap"
            line2 = f"Detail {sharp_gain:.2f}x vs Bicubic · {seam_label(seams)}"

        tier_reports.append(entry)
        panels.append({
            "title": display,
            "rgb": cand_rgb,
            "accent": accent,
            "line1": line1,
            "line2": line2,
        })

    # If no external oracle was provided, compute cross-tier parity against Reference tier!
    ref_tier_rgb = next((p["rgb"] for p, r in zip(panels[1:], tier_reports) if r["tier"] == "reference"), None)
    if oracle_rgb is None and ref_tier_rgb is not None:
        for entry, panel in zip(tier_reports, panels[1:]):
            if entry["tier"] != "reference":
                pair = evaluate_pair(panel["rgb"], ref_tier_rgb)
                entry["vs_reference_tier"] = asdict(pair)

    if oracle_rgb is not None:
        panels.append({
            "title": "Upstream PyTorch BF16",
            "rgb": oracle_rgb,
            "accent": (237, 204, 138),
            "line1": "Reference ground truth",
            "line2": f"Sobel {compute_sharpness_metrics(oracle_rgb)['sobel_mean']:.4f}",
        })

    sheet_path = out_dir / "quality_proof_sheet.png"
    build_contact_sheet(
        panels,
        sheet_path,
        title="Upcello Metal 4.1 Real-Silicon Quality & Parity Proof",
        subtitle=("Photo comparison · Pillow bicubic baseline" if args.input_image else "Tile parity · Upstream PyTorch BF16")
                 + " · " + ", ".join(selected),
    )

    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "photo" if args.input_image else "golden_tile_oracle",
        "input_sha256": sha256(Path(args.input_image or args.bicubic_f32)),
        "reference_sha256": sha256(Path(args.golden_ref)) if args.golden_ref else None,
        "cli_sha256": sha256(cli),
        "reference_cli_sha256": sha256(Path(args.reference_cli)) if "reference" in selected else None,
        "parameters": ({"scale": args.scale, "creativity": args.creativity} if args.input_image
                       else {"timestep": args.timestep, "baked_index": args.tidx}),
        "bicubic_vs_oracle": asdict(bp) if bp else None,
        "tiers": tier_reports,
        "contact_sheet": str(sheet_path),
    }
    json_path = out_dir / "quality_report.json"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    # Emit crisp Markdown summary
    md_lines = [
        "# Upcello image quality",
        "",
        "Photo comparison against the Reference tier when available." if args.input_image else "Tile comparison against PyTorch BF16.",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
    ]
    if report["bicubic_vs_oracle"]:
        b = report["bicubic_vs_oracle"]
        md_lines.append(
            f"- **Keys Bicubic Baseline vs. PyTorch BF16 Oracle:** "
            f"`{b['psnr_rgb_db']:.2f} dB` PSNR · `{b['ssim']:.5f}` SSIM · "
            f"`{b['delta_e2000_mean']:.2f}` ΔE₀₀ · Sobel `{b['sharpness_candidate_sobel']:.4f}` vs `{b['sharpness_reference_sobel']:.4f}`"
        )
        md_lines.append("")
    md_lines.extend([
        "| Tier | Disk | Heap | GPU Time | RGB PSNR | SSIM | MS-SSIM | Mean ΔE₀₀ | < 2.0 ΔE₀₀ | Detail Gain vs. Bicubic |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in tier_reports:
        gb = r["model_bytes"] / 1_000_000_000.0
        p = r.get("vs_pytorch_bf16") or r.get("vs_reference_tier")
        if p:
            md_lines.append(
                f"| **{r['display_name']}** | `{gb:.2f} GB` | `{r['heap_mib']} MiB` | `{r['gpu_ms']:.1f} ms` | "
                f"`{p['psnr_rgb_db']:.2f} dB` | `{p['ssim']:.5f}` | `{p['ms_ssim']:.5f}` | "
                f"`{p['delta_e2000_mean']:.3f}` | `{p['delta_e2000_below_2_pct']:.1f}%` | `{r['sharpness_gain_vs_bicubic']:.2f}×` |"
            )
        else:
            md_lines.append(
                f"| **{r['display_name']}** | `{gb:.2f} GB` | `{r['heap_mib']} MiB` | `{r['gpu_ms']:.1f} ms` | "
                f"— | — | — | — | — | `{r['sharpness_gain_vs_bicubic']:.2f}×` |"
            )
    md_text = "\n".join(md_lines) + "\n"
    (out_dir / "quality_report.md").write_text(md_text)
    print(md_text)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Upcello Image Quality & Parity Analysis Harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cmp = sub.add_parser("compare", help="Compare candidate image against reference image")
    p_cmp.add_argument("--candidate", required=True)
    p_cmp.add_argument("--reference", required=True)
    p_cmp.add_argument("--baseline", default=None)
    p_cmp.add_argument("--label", default=None)
    p_cmp.add_argument("--contact-sheet", default=None)
    p_cmp.add_argument("--out-json", default=None)
    p_cmp.add_argument("--min-psnr", type=float)
    p_cmp.add_argument("--min-ms-ssim", type=float)
    p_cmp.add_argument("--max-delta-e", type=float)
    p_cmp.add_argument("--exact", action="store_true", help="Require exact equality of decoded RGB samples")
    p_cmp.set_defaults(func=cmd_compare)

    p_ins = sub.add_parser("inspect", help="Crop the regions with the highest color error for visual review")
    p_ins.add_argument("--candidate", required=True)
    p_ins.add_argument("--reference", required=True)
    p_ins.add_argument("--out-dir", required=True, help="New directory for the crops and inspection.json")
    p_ins.add_argument("--top", type=int, default=6)
    p_ins.add_argument("--crop", type=int, default=128, help="Source pixels per side")
    p_ins.set_defaults(func=cmd_inspect)

    p_seams = sub.add_parser("seams", help="Measure multi-tile seams without a self-comparison")
    p_seams.add_argument("--candidate", required=True)
    p_seams.add_argument("--out-json")
    p_seams.set_defaults(func=cmd_seams)

    p_aud = sub.add_parser("audit-tiers", help="Run Upcello CLI across tiers and generate parity report + proof sheet")
    p_aud.add_argument("--cli", required=True, help="Path to upcello CLI binary")
    p_aud.add_argument("--models-dir", default="Models/packed")
    p_aud.add_argument("--reference-cli", default="build/OfflineQC/Build/Products/Release/upcello-reference-qc")
    p_aud.add_argument("--tiers", default="studio")
    p_aud.add_argument("--out-dir", required=True)
    p_aud.add_argument("--input-image", default=None, help="Arbitrary user photo path for multi-tier upscale evaluation")
    p_aud.add_argument("--strip-512", action="store_true")
    p_aud.add_argument("--scale", type=int, choices=(1, 2, 4), default=4)
    p_aud.add_argument("--creativity", type=int, choices=range(9), default=4)
    p_aud.add_argument("--bicubic-f32", default=None, help="Raw 3x1024x1024 float32 tile for oracle parity mode")
    p_aud.add_argument("--bicubic-in", default=None, help="PNG/f32 bicubic baseline image")
    p_aud.add_argument("--golden-ref", default=None, help="Upstream PyTorch BF16 golden PNG/.npz/.f32")
    p_aud.add_argument("--timestep", type=float, default=0.244)
    p_aud.add_argument("--tidx", type=int, default=19)
    p_aud.set_defaults(func=cmd_audit_tiers)

    args = parser.parse_args()
    try:
        return args.func(args)
    except (ValueError, KeyError, OSError, ImageCms.PyCMSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
