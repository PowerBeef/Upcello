#!/usr/bin/env python3
"""Deterministic generator for Upcello's sculpted 3D satin folded 'U' AppIcon set.

Generates macOS (16..1024) + iOS (Default / Dark / Tinted 1024) PNG icons and
Asset Catalog Contents.json under Sources/Resources/Assets.xcassets/AppIcon.appiconset.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "Sources" / "Resources" / "Assets.xcassets"
APPICON = CATALOG / "AppIcon.appiconset"


def _signed_distance_u(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute signed distance to the centerline of a smooth U ribbon plus parameter t in [0, 1]
    and local surface normal offset for sculpted cylindrical shading.

    Coordinates x, y are normalized in [-1, 1] x [-1, 1] with y pointing downward.
    """
    half_w = 0.375
    top_y = -0.44
    arc_cy = 0.085
    radius = half_w

    # 1. Left vertical arm: x = -half_w, y in [top_y, arc_cy]
    ly = np.clip(y, top_y, arc_cy)
    dx_l = x - (-half_w)
    dy_l = y - ly
    d_l = np.hypot(dx_l, dy_l)
    # Parameter t in [0.0, 0.30]
    t_l = 0.30 * (ly - top_y) / (arc_cy - top_y)
    # Normal across stroke pointing right (+x)
    nx_l = dx_l / np.maximum(d_l, 1e-6)
    ny_l = dy_l / np.maximum(d_l, 1e-6)

    # 2. Right vertical arm: x = +half_w, y in [top_y, arc_cy]
    ry = np.clip(y, top_y, arc_cy)
    dx_r = x - half_w
    dy_r = y - ry
    d_r = np.hypot(dx_r, dy_r)
    # Parameter t in [0.70, 1.0] (rising from arc_cy to top_y)
    t_r = 0.70 + 0.30 * (arc_cy - ry) / (arc_cy - top_y)
    nx_r = dx_r / np.maximum(d_r, 1e-6)
    ny_r = dy_r / np.maximum(d_r, 1e-6)

    # 3. Bottom semicircular arc centered at (0, arc_cy), radius = half_w, angle in [0, pi] (downward)
    ay = y - arc_cy
    ang = np.arctan2(np.maximum(ay, 0.0), x)  # 0 at right, pi at left
    # Nearest point on lower semicircle
    cx = radius * np.cos(ang)
    cy = arc_cy + radius * np.sin(ang)
    dx_a = x - cx
    dy_a = y - cy
    d_a = np.hypot(dx_a, dy_a)
    # Parameter t goes from 0.30 (at left, ang=pi) to 0.70 (at right, ang=0)
    t_a = 0.30 + 0.40 * (1.0 - ang / math.pi)
    nx_a = dx_a / np.maximum(d_a, 1e-6)
    ny_a = dy_a / np.maximum(d_a, 1e-6)

    # Combine min distance across the 3 segments
    d = d_l.copy()
    t = t_l.copy()
    nx = nx_l.copy()
    ny = ny_l.copy()

    mask_a = d_a < d
    d = np.where(mask_a, d_a, d)
    t = np.where(mask_a, t_a, t)
    nx = np.where(mask_a, nx_a, nx)
    ny = np.where(mask_a, ny_a, ny)

    mask_r = d_r < d
    d = np.where(mask_r, d_r, d)
    t = np.where(mask_r, t_r, t)
    nx = np.where(mask_r, nx_r, nx)
    ny = np.where(mask_r, ny_r, ny)

    return d, t, np.stack([nx, ny], axis=-1)


def _color_ramp(t: np.ndarray, variant: str) -> np.ndarray:
    """Evaluate 3-stop satin porcelain gradient along the U ribbon."""
    if variant == "tinted":
        c0 = np.array([0.92, 0.94, 0.96])
        c1 = np.array([0.76, 0.80, 0.84])
        c2 = np.array([0.96, 0.97, 0.99])
    else:
        # Warm Ivory (#F2F0EB) -> Optical Prism Teal (#7AC4BA) -> Champagne Gold (#EDCC8A)
        c0 = np.array([0.950, 0.940, 0.920])
        c1 = np.array([0.478, 0.769, 0.729])
        c2 = np.array([0.929, 0.800, 0.541])

    t1 = np.clip(t / 0.52, 0.0, 1.0)[..., None]
    t2 = np.clip((t - 0.52) / 0.48, 0.0, 1.0)[..., None]
    col = np.where((t <= 0.52)[..., None], c0 * (1.0 - t1) + c1 * t1, c1 * (1.0 - t2) + c2 * t2)
    return col


def render_master_icon(size: int = 1024, variant: str = "default") -> Image.Image:
    """Render a 1024x1024 sculpted icon (full bleed for iOS/macOS Apple squircle masking)."""
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)

    # 1. Obsidian-indigo studio slate backdrop (#2E333E top-left -> #11131B bottom-right)
    diag = np.clip((xx + yy + 2.0) / 4.0, 0.0, 1.0)[..., None]
    if variant == "dark":
        bg_top = np.array([0.135, 0.148, 0.188], dtype=np.float32)
        bg_bot = np.array([0.045, 0.052, 0.070], dtype=np.float32)
    elif variant == "tinted":
        bg_top = np.array([0.160, 0.172, 0.205], dtype=np.float32)
        bg_bot = np.array([0.070, 0.078, 0.098], dtype=np.float32)
    else:
        bg_top = np.array([0.182, 0.202, 0.246], dtype=np.float32)
        bg_bot = np.array([0.068, 0.078, 0.106], dtype=np.float32)

    img = bg_top * (1.0 - diag) + bg_bot * diag

    # Subtle optical prism floor glow centered below the U curve
    glow_r = np.hypot((xx - 0.0) * 1.05, (yy - 0.34) * 1.15)
    glow = np.exp(-2.8 * glow_r * glow_r)[..., None]
    if variant == "tinted":
        img += glow * np.array([0.16, 0.18, 0.21], dtype=np.float32)
    else:
        img += glow * np.array([0.11, 0.20, 0.19], dtype=np.float32)

    # Subtle champagne top-right studio rim light
    rim_r = np.hypot(xx - 0.65, yy + 0.72)
    rim = np.exp(-3.4 * rim_r * rim_r)[..., None]
    if variant != "tinted":
        img += rim * np.array([0.12, 0.10, 0.07], dtype=np.float32)

    # 2. Soft drop shadow underneath the 3D U ribbon
    stroke_r = 0.155
    d_shadow, _, _ = _signed_distance_u(xx - 0.018, yy - 0.055)
    shadow_mask = np.clip((stroke_r + 0.04 - d_shadow) / 0.08, 0.0, 1.0)
    shadow_img = Image.fromarray((shadow_mask * 255).astype(np.uint8), mode="L").filter(
        ImageFilter.GaussianBlur(radius=size * 0.038)
    )
    shadow_alpha = (np.asarray(shadow_img, dtype=np.float32) / 255.0)[..., None] * 0.55
    img = img * (1.0 - shadow_alpha)

    # 3. Sculpted 3D cylindrical satin ribbon shading
    d, t, n2d = _signed_distance_u(xx, yy)
    aa_px = 2.4 / size
    alpha = np.clip((stroke_r - d) / aa_px + 0.5, 0.0, 1.0)

    # Cylindrical surface normal z = sqrt(1 - (d/r)^2)
    u_frac = np.clip(d / stroke_r, 0.0, 0.995)
    nz = np.sqrt(np.maximum(0.0, 1.0 - u_frac * u_frac))
    nx = n2d[..., 0] * u_frac
    ny = n2d[..., 1] * u_frac

    # Studio 3-point lighting: key top-left, cool prism fill bottom, warm gold rim top-right
    key_dir = np.array([-0.42, -0.56, 0.71], dtype=np.float32)
    key_dir /= np.linalg.norm(key_dir)
    ndotl = np.clip(nx * key_dir[0] + ny * key_dir[1] + nz * key_dir[2], 0.0, 1.0)

    # Satin porcelain specular highlight (soft, never blown-out plastic)
    view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    half_v = key_dir + view_dir
    half_v /= np.linalg.norm(half_v)
    ndoth = np.clip(nx * half_v[0] + ny * half_v[1] + nz * half_v[2], 0.0, 1.0)
    spec = np.power(ndoth, 16.0) * 0.20

    # Fresnel edge sheen
    fresnel = np.power(1.0 - nz, 3.0) * 0.12

    base_col = _color_ramp(t, variant)
    lit = base_col * (0.48 + 0.56 * ndotl)[..., None] + (spec + fresnel)[..., None]

    # Subtle recessed optical crease on lower bend for folded satin depth
    fold = np.exp(-((t - 0.50) / 0.12) ** 2) * (0.09 * (1.0 - nz))
    lit -= fold[..., None]

    lit = np.clip(lit, 0.0, 1.0)
    out = img * (1.0 - alpha[..., None]) + lit * alpha[..., None]

    rgb8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(rgb8, mode="RGB")


def render_transparent_mark(size: int = 320) -> Image.Image:
    """Render the freestanding 3D sculpted satin 'U' ribbon on a transparent background (for hero lockups)."""
    # Tightly frame [-0.72, 0.72] so the sculpted U fills ~84% of the canvas with room for soft drop shadow
    coords = np.linspace(-0.72, 0.72, size, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords - 0.02)

    stroke_r = 0.155
    d_shadow, _, _ = _signed_distance_u(xx - 0.016, yy - 0.048)
    shadow_mask = np.clip((stroke_r + 0.035 - d_shadow) / 0.075, 0.0, 1.0)
    shadow_img = Image.fromarray((shadow_mask * 255).astype(np.uint8), mode="L").filter(
        ImageFilter.GaussianBlur(radius=size * 0.036)
    )
    sh_a = (np.asarray(shadow_img, dtype=np.float32) / 255.0) * 0.48

    d, t, n2d = _signed_distance_u(xx, yy)
    aa_px = (1.44 * 2.2) / size
    alpha = np.clip((stroke_r - d) / aa_px + 0.5, 0.0, 1.0)

    u_frac = np.clip(d / stroke_r, 0.0, 0.995)
    nz = np.sqrt(np.maximum(0.0, 1.0 - u_frac * u_frac))
    nx = n2d[..., 0] * u_frac
    ny = n2d[..., 1] * u_frac

    key_dir = np.array([-0.42, -0.56, 0.71], dtype=np.float32)
    key_dir /= np.linalg.norm(key_dir)
    ndotl = np.clip(nx * key_dir[0] + ny * key_dir[1] + nz * key_dir[2], 0.0, 1.0)

    view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    half_v = key_dir + view_dir
    half_v /= np.linalg.norm(half_v)
    ndoth = np.clip(nx * half_v[0] + ny * half_v[1] + nz * half_v[2], 0.0, 1.0)
    spec = np.power(ndoth, 16.0) * 0.22
    fresnel = np.power(1.0 - nz, 3.0) * 0.13

    base_col = _color_ramp(t, "default")
    lit = base_col * (0.50 + 0.56 * ndotl)[..., None] + (spec + fresnel)[..., None]
    fold = np.exp(-((t - 0.50) / 0.12) ** 2) * (0.09 * (1.0 - nz))
    lit = np.clip(lit - fold[..., None], 0.0, 1.0)

    # Composite foreground ribbon over soft black drop shadow with exact straight-alpha math
    out_a = alpha + sh_a * (1.0 - alpha)
    safe_a = np.maximum(out_a, 1e-6)[..., None]
    out_rgb = (lit * alpha[..., None]) / safe_a
    rgba = np.dstack([
        np.clip(np.round(out_rgb * 255.0), 0, 255).astype(np.uint8),
        np.clip(np.round(out_a * 255.0), 0, 255).astype(np.uint8),
    ])
    return Image.fromarray(rgba, mode="RGBA")


def _render_macos_squircle(master_rgb: Image.Image) -> Image.Image:
    """Place the sculpted icon inside Apple's standard macOS squircle safe frame (824/1024) with subtle drop shadow."""
    size = master_rgb.width
    inner = int(round(size * 0.805))
    pad = (size - inner) // 2
    scaled = master_rgb.resize((inner, inner), Image.Resampling.LANCZOS)

    # Superellipse (squircle) alpha mask matching Apple continuous corner curve (n ~ 4.6)
    c = np.linspace(-1.0, 1.0, inner, dtype=np.float32)
    xx, yy = np.meshgrid(c, c)
    n = 4.6
    r = (np.abs(xx) ** n + np.abs(yy) ** n) ** (1.0 / n)
    aa = 2.6 / inner
    mask_f = np.clip((1.0 - r) / aa + 0.5, 0.0, 1.0)

    # Subtle 1 px glass rim highlight along squircle perimeter
    rim_f = np.clip(1.0 - np.abs(1.0 - r - 0.008) / 0.012, 0.0, 1.0) * mask_f * 0.16
    arr = np.asarray(scaled, dtype=np.float32) / 255.0
    arr = np.clip(arr + rim_f[..., None], 0.0, 1.0)
    rgba_inner = np.dstack([
        np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8),
        np.clip(np.round(mask_f * 255.0), 0, 255).astype(np.uint8),
    ])
    squircle_img = Image.fromarray(rgba_inner, mode="RGBA")

    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    # Soft macOS dock drop shadow
    shadow_alpha = Image.fromarray(np.clip(np.round(mask_f * 135.0), 0, 255).astype(np.uint8), mode="L")
    shadow_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    shadow_solid = Image.new("RGBA", (inner, inner), (0, 0, 0, 255))
    shadow_solid.putalpha(shadow_alpha)
    shadow_layer.paste(shadow_solid, (pad, pad + int(size * 0.016)))
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=size * 0.022))

    canvas = Image.alpha_composite(canvas, shadow_layer)
    canvas.paste(squircle_img, (pad, pad), squircle_img)
    return canvas


def main() -> None:
    APPICON.mkdir(parents=True, exist_ok=True)
    (CATALOG / "Contents.json").write_text(
        json.dumps({"info": {"author": "xcode", "version": 1}}, indent=2) + "\n",
        encoding="utf-8",
    )

    master_default = render_master_icon(1024, "default")
    master_dark = render_master_icon(1024, "dark")
    master_tinted = render_master_icon(1024, "tinted")

    # Save iOS 1024 variants
    master_default.save(APPICON / "AppIcon-iOS-Default-1024.png", optimize=True)
    master_dark.save(APPICON / "AppIcon-iOS-Dark-1024.png", optimize=True)
    master_tinted.save(APPICON / "AppIcon-iOS-Tinted-1024.png", optimize=True)

    # Save macOS icon sizes (16..512 at 1x and 2x)
    mac_specs = [
        (16, 1), (16, 2),
        (32, 1), (32, 2),
        (128, 1), (128, 2),
        (256, 1), (256, 2),
        (512, 1), (512, 2),
    ]
    images_json: list[dict] = [
        {
            "filename": "AppIcon-iOS-Default-1024.png",
            "idiom": "universal",
            "platform": "ios",
            "size": "1024x1024",
        },
        {
            "appearances": [{"appearance": "luminosity", "value": "dark"}],
            "filename": "AppIcon-iOS-Dark-1024.png",
            "idiom": "universal",
            "platform": "ios",
            "size": "1024x1024",
        },
        {
            "appearances": [{"appearance": "luminosity", "value": "tinted"}],
            "filename": "AppIcon-iOS-Tinted-1024.png",
            "idiom": "universal",
            "platform": "ios",
            "size": "1024x1024",
        },
    ]

    master_mac = _render_macos_squircle(master_default)
    for pt, scale in mac_specs:
        px = pt * scale
        fname = f"AppIcon-macOS-{pt}x{pt}@{scale}x.png"
        resized = master_mac if px == 1024 else master_mac.resize((px, px), Image.Resampling.LANCZOS)
        resized.save(APPICON / fname, optimize=True)
        images_json.append(
            {
                "filename": fname,
                "idiom": "mac",
                "scale": f"{scale}x",
                "size": f"{pt}x{pt}",
            }
        )

    contents = {
        "images": images_json,
        "info": {"author": "xcode", "version": 1},
    }
    (APPICON / "Contents.json").write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")

    # Also emit freestanding 3D sculpted satin U mark for README hero lockup & launch screens
    mark_dir = CATALOG / "UpcelloLaunchMark.imageset"
    mark_dir.mkdir(parents=True, exist_ok=True)
    mark_png = render_transparent_mark(320)
    mark_png.save(mark_dir / "upcello_launch_mark@3x.png", optimize=True)
    (mark_dir / "Contents.json").write_text(
        json.dumps(
            {
                "images": [
                    {"idiom": "universal", "scale": "1x"},
                    {"idiom": "universal", "scale": "2x"},
                    {"filename": "upcello_launch_mark@3x.png", "idiom": "universal", "scale": "3x"},
                ],
                "info": {"author": "xcode", "version": 1},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Generated {len(images_json)} AppIcon PNGs + freestanding UpcelloLaunchMark in {CATALOG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
