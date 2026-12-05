"""Upcello's branded README art and benchmark charts, drawn as deterministic SVG.

Every graphic in the README sits on Upcello's shared -ello darkroom charcoal canvas
(identical in GitHub's light and dark themes, matching config/public-product-facts.json).
Every wide card (880 px) has a mobile twin (400 px, *-narrow.svg) switched via <picture>
so text stays native-size on phones instead of shrinking.

The hero lockup embeds Upcello's own freestanding 3D sculpted satin 'U' mark
(UpcelloLaunchMark) as a data URI rather than redrawing it loosely.

Output rules: Python stdlib only, zero scripts, zero external fonts or URLs, zero em-dashes,
fixed float formatting so rebuilds are byte-identical, and accessible <title> + <desc>.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

# --- Upcello -ello family tokens (config/public-product-facts.json) ----------

CANVAS = "#161823"
STAGE = "#1C1E26"
CARD = "#0D0E12"
DEEP = "#0A0B0E"
RAISED = "#232632"
FIELD = "#2D3140"
LINE = "#3A3F50"
TEXT = "#F2F0EB"
SECONDARY = "#C7C2B8"
MUTED = "#9E998C"

PRISM = "#7AC4BA"       # Upcello signature Brand.prism accent
PRISM_DEEP = "#4A9188"
PRISM_BAR = "#5BB8AC"   # Dataviz-validated bar fill on #1C1E26
GLACIER = "#8AB0C8"
GLACIER_BAR = "#6B9EC0"
GOLD = "#EDCC8A"        # Champagne gold (right crest of Upcello U mark)
GOLD_BAR = "#C99A3B"
LAVENDER = "#BFAADC"
LAVENDER_BAR = "#987EC8"
TERRACOTTA = "#D97A54"
CORAL = "#C96060"

DISPLAY = "ui-rounded, 'SF Pro Rounded', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
BODY = "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, 'SF Mono', SFMono-Regular, Menlo, Consolas, monospace"

WIDE = 880
NARROW = 400

LAUNCH_MARK = Path("Sources/Resources/Assets.xcassets/UpcelloLaunchMark.imageset/upcello_launch_mark@3x.png")

# --- 24-unit stroke icons, round caps and joins ------------------------------

ICONS = {
    "x1": (
        '<circle cx="12" cy="12" r="8.3"/>'
        '<path d="M10.5 9.2L12.5 8v8M10.3 16h4.4"/>'
    ),
    "x2": (
        '<rect x="4" y="4" width="16" height="16" rx="3.2"/>'
        '<path d="M12 4v16M4 12h16"/>'
    ),
    "x4": (
        '<rect x="3.5" y="3.5" width="7" height="7" rx="1.6"/>'
        '<rect x="13.5" y="3.5" width="7" height="7" rx="1.6"/>'
        '<rect x="3.5" y="13.5" width="7" height="7" rx="1.6"/>'
        '<rect x="13.5" y="13.5" width="7" height="7" rx="1.6"/>'
    ),
    "wipe": (
        '<rect x="3.5" y="4.5" width="17" height="15" rx="2.6"/>'
        '<path d="M12 3.5v17"/><circle cx="12" cy="12" r="2.4"/>'
    ),
    "dial": (
        '<circle cx="12" cy="12" r="8.3"/>'
        '<path d="M12 12l4.2-4.2"/><circle cx="12" cy="12" r="1.5"/>'
        '<path d="M12 3.7v1.7M20.3 12h-1.7M5.4 12H3.7"/>'
    ),
    "color": (
        '<circle cx="12" cy="8.5" r="4.5"/>'
        '<circle cx="8.8" cy="14.5" r="4.5"/>'
        '<circle cx="15.2" cy="14.5" r="4.5"/>'
    ),
    "tiling": (
        '<rect x="3.5" y="3.5" width="10.5" height="10.5" rx="2"/>'
        '<rect x="10" y="10" width="10.5" height="10.5" rx="2"/>'
    ),
    "folder": (
        '<path d="M3.5 7.5a2 2 0 0 1 2-2h4l2 2.2h7a2 2 0 0 1 2 2v7.8a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z"/>'
    ),
    "history": (
        '<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/>'
    ),
    "terminal": (
        '<rect x="3.5" y="5" width="17" height="14" rx="2.5"/>'
        '<path d="M7.5 10l2.8 2.5-2.8 2.5"/><path d="M12.5 15.5h4"/>'
    ),
    "shield": (
        '<path d="M12 3.5l7 2.8v5.2c0 4.3-2.9 7.6-7 9-4.1-1.4-7-4.7-7-9V6.3z"/>'
        '<path d="M9 12.2l2.1 2.1 4-4.3"/>'
    ),
    "mac": (
        '<rect x="3" y="4.5" width="18" height="12" rx="2"/><path d="M9 20h6M12 16.5V20"/>'
    ),
    "phone": (
        '<rect x="7" y="3" width="10" height="18" rx="2.5"/><path d="M11 18h2"/>'
    ),
    "download": (
        '<path d="M12 4v11"/><path d="M7.5 11l4.5 4.5 4.5-4.5"/><path d="M5 20h14"/>'
    ),
}


@dataclass(frozen=True)
class TierRow:
    key: str
    name: str
    disk_gb: str
    working_set_gb: str
    heap_mib: int
    enc_ms: float
    dit_ms: float
    dec_ms: float
    total_ms: float
    best_ms: float
    tflops: float
    psnr_db: float
    ms_ssim: float
    de00: float
    color: str
    bar_color: str
    note: str


@dataclass(frozen=True)
class SameModelRow:
    label: str
    sublabel: str
    seconds: float | None       # None means swap-stalled overflow (> max_s)
    badge: str
    memory_note: str
    bar_color: str
    highlight: bool = False


@dataclass(frozen=True)
class AlternativeRow:
    name: str
    arch: str
    tile_s: float
    mem_label: str
    ms_ssim: float
    psnr_db: float
    de00: float
    bar_color: str
    verdict: str
    highlight: bool = False


@dataclass(frozen=True)
class Measured:
    """Verified live Apple M6 (16 GB) Release measurements (benchmarks/HISTORY.md)."""

    version: str
    mac_minimum: str
    ios_minimum: str
    hardware: str
    os_version: str
    xcode_version: str
    warm_pso_ms: str
    cold_pso_ms: str
    speedup_vs_comfy: str
    tiers: tuple[TierRow, ...]
    same_model_rows: tuple[SameModelRow, ...]
    alternatives: tuple[AlternativeRow, ...]


# --- Primitives --------------------------------------------------------------

def num(value: float) -> str:
    s = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def text_width(value: str, size: float, *, bold: bool = False) -> float:
    narrow = sum(value.count(c) for c in "ilI.,:;'|!·()[]/ ")
    wide = sum(value.count(c) for c in "MWmw@%×")
    regular = len(value) - narrow - wide
    unit = 0.58 if bold else 0.54
    return size * (regular * unit + narrow * 0.30 + wide * 0.84)


def text(
    x: float,
    y: float,
    value: str,
    *,
    size: float,
    fill: str = TEXT,
    weight: int = 400,
    family: str = BODY,
    anchor: str = "start",
    opacity: float | None = None,
    spacing: float | None = None,
) -> str:
    attrs = [
        f'x="{num(x)}"',
        f'y="{num(y)}"',
        f'font-family="{family}"',
        f'font-size="{num(size)}"',
        f'font-weight="{weight}"',
        f'fill="{fill}"',
    ]
    if anchor != "start":
        attrs.append(f'text-anchor="{anchor}"')
    if opacity is not None:
        attrs.append(f'fill-opacity="{num(opacity)}"')
    if spacing is not None:
        attrs.append(f'letter-spacing="{num(spacing)}"')
    return f"<text {' '.join(attrs)}>{escape(value)}</text>"


def icon(name: str, x: float, y: float, *, color: str, size: float = 24, width: float = 1.8) -> str:
    scale = size / 24
    return (
        f'<g transform="translate({num(x)} {num(y)}) scale({num(scale)})" fill="none" stroke="{color}" '
        f'stroke-width="{num(width)}" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</g>'
    )


def icon_tile(name: str, x: float, y: float, *, color: str, size: float = 44) -> str:
    inner = size * 0.56
    offset = (size - inner) / 2
    return (
        f'<rect x="{num(x)}" y="{num(y)}" width="{num(size)}" height="{num(size)}" rx="{num(size * 0.28)}" '
        f'fill="{color}" fill-opacity="0.12" stroke="{color}" stroke-opacity="0.38"/>'
        + icon(name, x + offset, y + offset, color=color, size=inner)
    )


def pill(x: float, y: float, label: str, color: str, *, size: float = 14, height: float = 34) -> tuple[str, float]:
    width = text_width(label, size, bold=True) + 44
    markup = (
        f'<rect x="{num(x)}" y="{num(y)}" width="{num(width)}" height="{num(height)}" rx="{num(height / 2)}" '
        f'fill="{color}" fill-opacity="0.13" stroke="{color}" stroke-opacity="0.42"/>'
        f'<circle cx="{num(x + 18)}" cy="{num(y + height / 2)}" r="4.2" fill="{color}"/>'
        + text(x + 30, y + height / 2 + size * 0.36, label, size=size, fill=color, weight=600)
    )
    return markup, width


def card(
    width: float,
    height: float,
    *,
    glows: tuple[tuple[float, float, float, str, float], ...] = (),
) -> tuple[str, str]:
    defs = [
        f'<linearGradient id="canvas" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0" stop-color="{STAGE}"/><stop offset="0.52" stop-color="{CANVAS}"/>'
        f'<stop offset="1" stop-color="{DEEP}"/></linearGradient>'
    ]
    bg = [f'<rect width="{num(width)}" height="{num(height)}" rx="24" fill="url(#canvas)"/>']
    for idx, (cx, cy, radius, color, opacity) in enumerate(glows):
        defs.append(
            f'<radialGradient id="glow{idx}" cx="{num(cx)}" cy="{num(cy)}" r="{num(radius)}" '
            f'gradientUnits="userSpaceOnUse"><stop offset="0" stop-color="{color}" stop-opacity="{num(opacity)}"/>'
            f'<stop offset="1" stop-color="{color}" stop-opacity="0"/></radialGradient>'
        )
        bg.append(f'<rect width="{num(width)}" height="{num(height)}" rx="24" fill="url(#glow{idx})"/>')
    bg.append(
        f'<rect x="0.5" y="0.5" width="{num(width - 1)}" height="{num(height - 1)}" rx="23.5" '
        f'fill="none" stroke="#FFFFFF" stroke-opacity="0.08"/>'
    )
    return "".join(defs), "".join(bg)


def svg(width: float, height: float, title: str, description: str, body: list[str], defs: str = "") -> str:
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{num(width)}" height="{num(height)}" '
        f'viewBox="0 0 {num(width)} {num(height)}" role="img" aria-labelledby="title desc">'
    )
    parts = [head, f'<title id="title">{escape(title)}</title>', f'<desc id="desc">{escape(description)}</desc>']
    if defs:
        parts.append(f"<defs>{defs}</defs>")
    parts.extend(body)
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def wrap(value: str, size: float, width: float, *, bold: bool = False) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in value.split():
        candidate = f"{current} {word}".strip()
        if current and text_width(candidate, size, bold=bold) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def paragraph(
    x: float,
    y: float,
    value: str,
    *,
    size: float,
    width: float,
    leading: float,
    fill: str = SECONDARY,
    anchor: str = "start",
    weight: int = 400,
) -> tuple[str, float]:
    lines = wrap(value, size, width, bold=weight >= 600)
    markup = "".join(
        text(x, y + idx * leading, line, size=size, fill=fill, anchor=anchor, weight=weight)
        for idx, line in enumerate(lines)
    )
    return markup, y + (len(lines) - 1) * leading


def _box(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    stroke: str = "#FFFFFF",
    opacity: float = 0.08,
    fill: str = RAISED,
    fill_opacity: float = 0.75,
    radius: float = 14,
) -> str:
    return (
        f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" rx="{num(radius)}" '
        f'fill="{fill}" fill-opacity="{num(fill_opacity)}" stroke="{stroke}" stroke-opacity="{num(opacity)}"/>'
    )


def _rbar(x: float, y: float, w: float, h: float, fill: str, *, r: float = 4.5, opacity: float = 1.0) -> str:
    """Horizontal bar with flat left origin and rounded right cap, matching Vocello's speed chart."""
    w = max(w, r * 2)
    op = f' fill-opacity="{num(opacity)}"' if opacity < 1.0 else ""
    return (
        f'<path d="M{num(x)} {num(y)} h{num(w - r)} a{num(r)} {num(r)} 0 0 1 {num(r)} {num(r)} '
        f'v{num(h - 2 * r)} a{num(r)} {num(r)} 0 0 1 -{num(r)} {num(r)} h-{num(w - r)} z" fill="{fill}"{op}/>'
    )


ARROW_MARKER = (
    f'<marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
    f'orient="auto-start-reverse"><path d="M1 1L9 5L1 9" fill="none" stroke="{MUTED}" '
    f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker>'
)


def _arrow(x1: float, y1: float, x2: float, y2: float, *, color: str = MUTED) -> str:
    return (
        f'<path d="M{num(x1)} {num(y1)} L{num(x2)} {num(y2)}" stroke="{color}" stroke-width="1.6" '
        f'fill="none" marker-end="url(#arrow)"/>'
    )


# --- Brand Lockup & Sculpted Optical Resolution Motif ------------------------

def launch_mark(root: Path, x: float, y: float, size: float) -> str:
    """Embed Upcello's freestanding 3D sculpted satin 'U' mark (transparent alpha, no box)."""
    data = base64.b64encode((root / LAUNCH_MARK).read_bytes()).decode("ascii")
    return (
        f'<image x="{num(x)}" y="{num(y)}" width="{num(size)}" height="{num(size)}" '
        f'href="data:image/png;base64,{data}" preserveAspectRatio="xMidYMid meet"/>'
    )


def brand_gradient(identifier: str, x1: float, x2: float) -> str:
    """Signature 3-stop Upcello ribbon gradient: Warm Ivory -> Optical Prism Teal -> Champagne Gold."""
    return (
        f'<linearGradient id="{identifier}" x1="{num(x1)}" y1="0" x2="{num(x2)}" y2="0" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0" stop-color="{TEXT}"/><stop offset="0.48" stop-color="{PRISM}"/>'
        f'<stop offset="1" stop-color="{GOLD}"/></linearGradient>'
    )


def optical_spectrum(x: float, y: float, width: float, height: float, *, bars: int, gradient: str) -> str:
    """Sculpted super-resolution harmonic bars: coarse soft bands resolving into crisp fine detail."""
    parts: list[str] = []
    # Progressive pitch: bars tighten and sharpen from left (low-res) to right (4x super-resolved)
    weights = [1.45 - 0.82 * (i / max(bars - 1, 1)) ** 0.85 for i in range(bars)]
    total_units = sum(weights)
    cursor = x
    cy = y + height / 2

    for idx, w_unit in enumerate(weights):
        slot = width * (w_unit / total_units)
        t = idx / max(bars - 1, 1)
        # Fill ratio becomes crisper on the right while maintaining optical rhythm
        bar_w = max(2.6, slot * (0.56 if t < 0.45 else 0.50))
        envelope = 0.18 + 0.82 * (
            0.60 * math.sin(math.pi * t) ** 1.25
            + 0.40 * abs(math.sin(2.8 * math.pi * (t ** 1.15))) ** 1.8
        )
        harmonic = 0.74 + 0.26 * math.cos(idx * 1.45) ** 2
        h = max(bar_w, height * min(1.0, envelope * harmonic))
        bx = cursor + (slot - bar_w) / 2
        opacity = 0.50 + 0.50 * (t ** 0.7)
        parts.append(
            f'<rect x="{num(bx)}" y="{num(cy - h / 2)}" width="{num(bar_w)}" height="{num(h)}" '
            f'rx="{num(bar_w / 2)}" fill="url(#{gradient})" fill-opacity="{num(opacity)}"/>'
        )
        cursor += slot

    # Subtle optical focal plane line at the golden ratio point
    fx = x + width * 0.46
    parts.append(
        f'<line x1="{num(fx)}" y1="{num(y + 6)}" x2="{num(fx)}" y2="{num(y + height - 6)}" '
        f'stroke="{PRISM}" stroke-opacity="0.55" stroke-width="1.5" stroke-dasharray="3 4"/>'
    )
    parts.append(
        f'<circle cx="{num(fx)}" cy="{num(cy)}" r="9.5" fill="{CARD}" stroke="{PRISM}" stroke-width="1.8"/>'
        f'<path d="M{num(fx - 3.2)} {num(cy)}l2-2.2M{num(fx - 3.2)} {num(cy)}l2 2.2'
        f'M{num(fx + 3.2)} {num(cy)}l-2-2.2M{num(fx + 3.2)} {num(cy)}l-2 2.2" '
        f'fill="none" stroke="{PRISM}" stroke-width="1.35" stroke-linecap="round"/>'
    )
    return "".join(parts)


# --- 1. Hero -----------------------------------------------------------------

TAGLINE = ("Private image super-resolution", "for your Mac, iPhone and iPad.")
HERO_LINE = (
    "Turn soft photos, tight crops and illustrations into crisp 1×, 2× or 4× images up to 8K, "
    "right on your own Apple Silicon."
)


def hero(root: Path) -> str:
    width, height = WIDE, 396
    defs, background = card(
        width,
        height,
        glows=(
            (96, 36, 430, PRISM, 0.20),
            (820, 110, 380, GOLD, 0.14),
            (640, 396, 330, LAVENDER, 0.12),
        ),
    )
    defs += brand_gradient("prismWave", 544, 836)
    body = [
        background,
        launch_mark(root, 44, 28, 96),
        text(152, 95, "Upcello", size=58, weight=700, family=DISPLAY, spacing=-0.8),
        text(56, 198, TAGLINE[0], size=33, weight=600, family=DISPLAY),
        text(56, 238, TAGLINE[1], size=33, weight=600, family=DISPLAY, fill=PRISM),
    ]
    line, after = paragraph(56, 274, HERO_LINE, size=15.5, width=462, leading=22.5)
    body.append(line)
    body.append(optical_spectrum(544, 92, 292, 204, bars=28, gradient="prismWave"))

    px = 56.0
    for label, col in (("×1 Enhance", LAVENDER), ("×2 Upscale", GLACIER), ("×4 Upscale", PRISM)):
        markup, pw = pill(px, after + 24, label, col, size=14, height=34)
        body.append(markup)
        px += pw + 10

    return svg(
        width,
        height,
        "Upcello: private image super-resolution for your Mac, iPhone and iPad",
        "The sculpted satin Upcello U logo and wordmark above Private image super-resolution for your Mac, iPhone and iPad, "
        "an optical resolution wave in ivory, prism teal and champagne gold, and the three scales: x1 Enhance, x2 Upscale and x4 Upscale.",
        body,
        defs,
    )


def hero_narrow(root: Path) -> str:
    width = NARROW
    body = [
        launch_mark(root, 58, 22, 74),
        text(142, 74, "Upcello", size=44, weight=700, family=DISPLAY, spacing=-0.6),
        text(width / 2, 148, TAGLINE[0], size=25.5, weight=600, family=DISPLAY, anchor="middle"),
        text(width / 2, 181, TAGLINE[1], size=25.5, weight=600, family=DISPLAY, fill=PRISM, anchor="middle"),
    ]
    line, after = paragraph(width / 2, 214, HERO_LINE, size=14.5, width=334, leading=21.5, anchor="middle")
    body.append(line)
    body.append(optical_spectrum(38, after + 20, 324, 108, bars=24, gradient="prismWaveN"))

    y = after + 150
    for label, col in (("×1 Enhance", LAVENDER), ("×2 Upscale", GLACIER), ("×4 Upscale", PRISM)):
        pw = text_width(label, 14, bold=True) + 44
        markup, _ = pill((width - pw) / 2, y, label, col, size=14, height=34)
        body.append(markup)
        y += 44

    height = y + 18
    defs, background = card(
        width,
        height,
        glows=(
            (40, 20, 300, PRISM, 0.21),
            (370, 290, 260, GOLD, 0.14),
            (120, height, 260, LAVENDER, 0.12),
        ),
    )
    defs += brand_gradient("prismWaveN", 38, 362)
    return svg(
        width,
        height,
        "Upcello: private image super-resolution for your Mac, iPhone and iPad",
        "The sculpted Upcello U logo, tagline, optical resolution wave and x1 Enhance, x2 Upscale and x4 Upscale modes.",
        [background, *body],
        defs,
    )


# --- 2. CTA Buttons ----------------------------------------------------------

def _button(width: float, title: str, line1: str, line2: str, glyph: str, *, primary: bool) -> str:
    ink_dark = "#111318"
    fill, stroke, ink = (PRISM, PRISM_DEEP, ink_dark) if primary else (STAGE, PRISM, TEXT)
    stroke_op = 0.60 if primary else 0.48
    glyph_col = ink_dark if primary else PRISM
    body = [
        f'<rect x="0.5" y="0.5" width="{num(width - 1)}" height="55" rx="27.5" fill="{fill}" stroke="{stroke}" '
        f'stroke-opacity="{num(stroke_op)}"/>',
        icon(glyph, 24, 16, color=glyph_col, size=24, width=2.0),
        text(60, 25, line1, size=16, weight=600, fill=ink),
        text(60, 42, line2, size=12, weight=500, fill=ink, opacity=0.74 if primary else 0.66),
    ]
    return svg(width, 56, title, title, body)


def buttons(measured: Measured) -> dict[str, str]:
    mac = f"macOS {measured.mac_minimum}+"
    return {
        "download-mac.svg": _button(
            242,
            f"Download Upcello {measured.version} for macOS {measured.mac_minimum} or newer",
            "Download for Mac",
            f"Upcello {measured.version} · {mac}",
            "download",
            primary=True,
        ),
        "install-cli.svg": _button(
            242,
            f"Install the upcello {measured.version} command line and MCP server for macOS {measured.mac_minimum} or newer",
            "Install the CLI",
            f"upcello {measured.version} · {mac}",
            "terminal",
            primary=False,
        ),
    }


# --- 3. Modes (Vocello 3-Card Rhythm) ----------------------------------------

MODE_CARDS = (
    (
        "×1 Enhance",
        "x1",
        LAVENDER,
        "Clean up JPEG blocks, lens softness and sensor noise at native size without changing dimensions.",
        "9 creativity stops · native size",
    ),
    (
        "×2 Upscale",
        "x2",
        GLACIER,
        "Double width and height for portraits, everyday photos and web graphics with seamless overlap blending.",
        "9 creativity stops · 4× the pixels",
    ),
    (
        "×4 Upscale",
        "x4",
        PRISM,
        "Quadruple resolution up to 8192 × 8192 for large prints, tight wildlife crops and detailed illustrations.",
        "9 creativity stops · up to 8K",
    ),
)


def _mode_card(
    x: float,
    y: float,
    w: float,
    h: float,
    name: str,
    glyph: str,
    color: str,
    line: str,
    tag: str,
    *,
    compact: bool = False,
) -> str:
    parts = [
        f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" rx="18" fill="{RAISED}" '
        f'fill-opacity="0.72" stroke="{color}" stroke-opacity="0.32"/>',
        f'<rect x="{num(x + 24)}" y="{num(y)}" width="{num(w - 48)}" height="3" rx="1.5" fill="{color}"/>',
    ]
    if compact:
        parts.append(icon_tile(glyph, x + 20, y + 24, color=color, size=42))
        parts.append(text(x + 78, y + 46, name, size=19, weight=600, family=DISPLAY))
        parts.append(text(x + 78, y + 66, tag, size=12.5, fill=color, weight=600))
        markup, _ = paragraph(x + 20, y + 98, line, size=14, width=w - 40, leading=20)
        parts.append(markup)
    else:
        parts.append(icon_tile(glyph, x + 22, y + 28, color=color, size=46))
        parts.append(text(x + 22, y + 108, name, size=21, weight=600, family=DISPLAY))
        markup, _ = paragraph(x + 22, y + 138, line, size=14.5, width=w - 44, leading=21)
        parts.append(markup)
        parts.append(text(x + 22, y + h - 24, tag, size=12.5, fill=color, weight=600))
    return "".join(parts)


def modes() -> str:
    width, height = WIDE, 300
    defs, background = card(width, height, glows=((160, 0, 380, PRISM, 0.08), (740, 300, 360, GOLD, 0.07)))
    body = [background]
    w, gap, margin = 264.0, 16.0, 28.0
    for idx, (name, glyph, color, line, tag) in enumerate(MODE_CARDS):
        body.append(_mode_card(margin + idx * (w + gap), 28, w, 244, name, glyph, color, line, tag))
    return svg(
        width,
        height,
        "Three scales from one single-step model",
        "x1 Enhance for native-resolution restoration, x2 Upscale for 4x pixels, and x4 Upscale up to 8192x8192.",
        body,
        defs,
    )


def modes_narrow() -> str:
    width, card_h, gap, margin = NARROW, 150.0, 14.0, 24.0
    height = margin * 2 + card_h * 3 + gap * 2
    defs, background = card(width, height)
    body = [background]
    for idx, (name, glyph, color, line, tag) in enumerate(MODE_CARDS):
        body.append(
            _mode_card(
                margin,
                margin + idx * (card_h + gap),
                width - margin * 2,
                card_h,
                name,
                glyph,
                color,
                line,
                tag,
                compact=True,
            )
        )
    return svg(width, height, "Three scales from one single-step model", "x1 Enhance, x2 Upscale and x4 Upscale.", body, defs)


# --- 4. Features (Vocello 4x2 Clean Grid) ------------------------------------

FEATURES = (
    ("wipe", "Split-curtain wipe", "Compare before and after live"),
    ("dial", "Creativity 0 to 8", "Faithful to richly detailed"),
    ("color", "Color and HDR I/O", "P3, 16-bit, RAW & Gain Maps"),
    ("tiling", "Up to 8K output", "Seamless Hann-blended tiles"),
    ("folder", "Batch and watch", "Whole folders, hands-free"),
    ("history", "Searchable History", "Every render kept on device"),
    ("terminal", "CLI and AI agents", "JSON output and MCP server"),
    ("shield", "Private and signed", "Notarized, zero cloud"),
)


def _feature_tile(x: float, y: float, w: float, h: float, glyph: str, title: str, line: str) -> str:
    return (
        f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" rx="16" fill="{RAISED}" '
        f'fill-opacity="0.62" stroke="#FFFFFF" stroke-opacity="0.06"/>'
        + icon_tile(glyph, x + 18, y + 18, color=PRISM, size=40)
        + text(x + 18, y + 84, title, size=15.5, weight=600, family=DISPLAY)
        + text(x + 18, y + 105, line, size=12.4, fill=MUTED)
    )


def features(columns: int = 4) -> str:
    width = WIDE if columns == 4 else NARROW
    margin, gap, h = (28.0, 14.0, 128.0) if columns == 4 else (22.0, 12.0, 128.0)
    rows = -(-len(FEATURES) // columns)
    w = (width - margin * 2 - gap * (columns - 1)) / columns
    height = margin * 2 + rows * h + (rows - 1) * gap
    defs, background = card(width, height, glows=((width * 0.16, 0, width * 0.7, PRISM, 0.08),))
    body = [background]
    for idx, (glyph, title, line) in enumerate(FEATURES):
        row, col = divmod(idx, columns)
        body.append(_feature_tile(margin + col * (w + gap), margin + row * (h + gap), w, h, glyph, title, line))
    return svg(
        width,
        height,
        "Made for real darkroom workflows",
        "Split-curtain wipe, Creativity 0 to 8, Color and HDR I/O, up to 8K output, Batch and watch folders, "
        "searchable History, CLI and MCP server, and notarized local-only privacy.",
        body,
        defs,
    )


# --- 5. Headline Performance Card (Vocello 3-Column Rhythm) ------------------

def _stat(
    x: float, y: float, value: str, label: str, note: str, color: str, *, room: float, largest: float = 50
) -> str:
    size = min(largest, room / max(text_width(value, 1, bold=True), 0.01))
    return (
        text(x, y, value, size=size, weight=700, family=DISPLAY, fill=color, spacing=-0.5)
        + text(x, y + 34, label, size=16, weight=600)
        + text(x, y + 57, note, size=13, fill=MUTED)
    )


def performance(measured: Measured, *, narrow: bool = False) -> str:
    studio = next(t for t in measured.tiers if t.key == "studio")
    stats = (
        (f"{studio.best_ms / 1000:.1f} s", "to upscale a 1024² tile", f"{studio.total_ms / 1000:.2f} s mean · Studio W8A8", PRISM),
        (measured.speedup_vs_comfy, "faster than Python MPS", "same 4.6B model on 16 GB Mac", GOLD),
        (f"{studio.psnr_db:.1f} dB", "fidelity vs. BF16 oracle", f"{studio.ms_ssim:.3f} MS-SSIM · {studio.de00:.2f} ΔE₀₀", LAVENDER),
    )
    header = f"Upcello {measured.version} on an {measured.hardware}"
    source = (
        f"Measured in Release ({measured.os_version}, {measured.xcode_version}) · warm PSO load {measured.warm_pso_ms} ms · benchmarks/HISTORY.md"
        if not narrow
        else f"Release ({measured.os_version}) · warm PSO {measured.warm_pso_ms} ms · benchmarks/HISTORY.md"
    )
    if narrow:
        width, height = NARROW, 506
        defs, background = card(width, height, glows=((0, 0, 320, PRISM, 0.12), (400, 506, 280, GOLD, 0.09)))
        body = [background, text(26, 44, header.upper(), size=11.5, fill=MUTED, weight=600, spacing=1.2)]
        for idx, (val, label, note, col) in enumerate(stats):
            y = 112 + idx * 130
            if idx:
                body.append(f'<rect x="26" y="{num(y - 52)}" width="{num(width - 52)}" height="1" fill="{FIELD}"/>')
            body.append(_stat(26, y, val, label, note, col, room=width - 52, largest=46))
        markup, _ = paragraph(26, height - 38, source, size=11.5, width=width - 52, leading=16, fill=MUTED)
        body.append(markup)
    else:
        width, height = WIDE, 270
        defs, background = card(width, height, glows=((60, 0, 420, PRISM, 0.12), (840, 270, 360, GOLD, 0.09)))
        body = [background, text(36, 50, header.upper(), size=12, fill=MUTED, weight=600, spacing=1.4)]
        col_w = (width - 72) / 3
        for idx, (val, label, note, col) in enumerate(stats):
            x = 36 + idx * col_w
            if idx:
                body.append(f'<rect x="{num(x - 18)}" y="96" width="1" height="104" fill="{FIELD}"/>')
            body.append(_stat(x, 132, val, label, note, col, room=col_w - 30))
        body.append(text(36, height - 26, source, size=11.5, fill=MUTED))
    return svg(
        width,
        height,
        "How Upcello performs on Apple M6",
        f"Upcello {measured.version} on an {measured.hardware}: {studio.best_ms / 1000:.1f} s per 1024x1024 tile, "
        f"{measured.speedup_vs_comfy} faster than ComfyUI/Diffusers MPS, and {studio.psnr_db:.1f} dB PSNR vs upstream BF16.",
        body,
        defs,
    )


# --- 6. NEW Chart: Same 4.9B Model Across Runtimes (Speed & Memory) ----------

def same_model_comparison(measured: Measured, *, narrow: bool = False) -> str:
    rows = measured.same_model_rows
    max_s = 65.0

    if narrow:
        width = NARROW
        margin = 24.0
        top = 152.0
        row_step = 74.0
        height = top + len(rows) * row_step + 48.0
        defs, background = card(width, height, glows=((60, 0, 320, PRISM, 0.11), (380, height, 280, GOLD, 0.08)))
        body = [
            background,
            text(margin, 42, "SAME 4.6B MODEL · APPLE M6, 16 GB", size=11, fill=MUTED, weight=600, spacing=1.2),
            text(margin, 72, f"{measured.speedup_vs_comfy} faster than Python MPS", size=22, weight=600, family=DISPLAY),
            text(margin, 95, "Seconds per 1024² tile on Kandinsky-ImageSR-2.0,", size=13, fill=SECONDARY),
            text(margin, 113, "lower is faster", size=13, fill=MUTED),
        ]
        x0 = margin
        x1 = width - margin - 84.0
        for idx, r in enumerate(rows):
            y = top + idx * row_step
            if idx:
                body.append(f'<rect x="{num(margin)}" y="{num(y - 12)}" width="{num(width - margin * 2)}" height="1" fill="{FIELD}" fill-opacity="0.65"/>')
            lbl_col = TEXT if r.highlight else SECONDARY
            body.append(text(margin, y + 10, r.label, size=13.5, weight=600 if r.highlight else 500, fill=lbl_col))
            body.append(text(width - margin, y + 10, r.memory_note, size=11, fill=PRISM if r.highlight else MUTED, weight=600, anchor="end"))

            by = y + 20
            bh = 18.0
            if r.seconds is not None:
                bw = max(6.0, (min(r.seconds, max_s) / max_s) * (x1 - x0))
                body.append(_rbar(x0, by, bw, bh, r.bar_color))
                body.append(text(x0 + bw + 8, by + 13.5, f"{r.seconds:.2f} s", size=12.5, weight=700, fill=TEXT))
            else:
                bw = x1 - x0
                body.append(
                    f'<rect x="{num(x0)}" y="{num(by)}" width="{num(bw)}" height="{num(bh)}" rx="4.5" '
                    f'fill="{CORAL}" fill-opacity="0.18" stroke="{CORAL}" stroke-opacity="0.65" stroke-dasharray="5 4"/>'
                )
                body.append(text(x0 + 10, by + 13, "Stalls in swap (> 100 s/tile on 16 GB)", size=11.2, fill=TEXT, weight=600))
            body.append(text(margin, by + 34, r.sublabel, size=11, fill=MUTED))

        body.append(text(margin, height - 18, "Apple M6 (16 GB, macOS 27.2.1) · benchmarks/HISTORY.md", size=10.8, fill=MUTED))
        return svg(
            width,
            height,
            "Kandinsky-ImageSR-2.0 runtime comparison on Apple M6 16 GB",
            "Seconds per 1024x1024 tile on Apple M6 16 GB: Upcello Studio 2.49 s, Upcello Reference 3.73 s, "
            "Block-Streaming PyTorch MPS 34.19 s, ComfyUI/Diffusers stage-offload 60.67 s, and resident Diffusers swap-stalling past 100 s.",
            body,
            defs,
        )

    width = WIDE
    top = 148.0
    row_step = 50.0
    height = top + len(rows) * row_step + 56.0
    defs, background = card(width, height, glows=((88, 0, 500, PRISM, 0.11), (820, height - 24, 360, GOLD, 0.08)))
    body = [
        background,
        text(36, 48, "SAME 4.6B MODEL ACROSS RUNTIMES · APPLE M6, 16 GB", size=12, fill=MUTED, weight=600, spacing=1.3),
        text(36, 84, f"{measured.speedup_vs_comfy} faster than Python MPS, with zero swap", size=26, weight=600, family=DISPLAY),
        text(36, 110, "Mean seconds per 1024 × 1024 tile running Kandinsky-ImageSR-2.0 + FLUX.1 VAE (lower is faster)", size=14.2, fill=SECONDARY),
    ]

    x0 = 284.0
    x1 = 550.0
    chart_bottom = top + (len(rows) - 1) * row_step + 26.0

    for tick in (0, 15, 30, 45, 60):
        tx = x0 + (tick / max_s) * (x1 - x0)
        body.append(
            f'<line x1="{num(tx)}" y1="{num(top - 10)}" x2="{num(tx)}" y2="{num(chart_bottom)}" '
            f'stroke="{FIELD}" stroke-width="1" stroke-dasharray="3 4"/>'
        )
        body.append(text(tx, chart_bottom + 20, f"{tick} s", size=12, fill=MUTED, anchor="middle"))

    for idx, r in enumerate(rows):
        y = top + idx * row_step
        dot_col = r.bar_color if r.seconds is not None else CORAL
        body.append(f'<circle cx="44" cy="{num(y + 11)}" r="5" fill="{dot_col}"/>')
        body.append(text(58, y + 15, r.label, size=14.5, weight=600 if r.highlight else 500, family=DISPLAY if r.highlight else BODY, fill=TEXT if r.highlight else SECONDARY))
        body.append(text(58, y + 32, r.sublabel, size=11.3, fill=MUTED))

        bh = 20.0
        by = y + 3.0
        if r.seconds is not None:
            bw = max(6.0, (min(r.seconds, max_s) / max_s) * (x1 - x0))
            body.append(_rbar(x0, by, bw, bh, r.bar_color))
            val_label = f"{r.seconds:.2f} s"
            if r.badge:
                val_label += f"  ({r.badge})"
            body.append(text(x0 + bw + 10, by + 14.5, val_label, size=12.4, weight=600, fill=TEXT if r.highlight else SECONDARY))
        else:
            bw = 398.0
            body.append(
                f'<rect x="{num(x0)}" y="{num(by)}" width="{num(bw)}" height="{num(bh)}" rx="4.5" '
                f'fill="{CORAL}" fill-opacity="0.17" stroke="{CORAL}" stroke-opacity="0.65" stroke-dasharray="6 4"/>'
            )
            body.append(text(x0 + 12, by + 14.5, "> 100 s · stalls in SSD swap on 16 GB (crashes unpatched)", size=11.8, weight=600, fill=TEXT))

        # Right-aligned unified memory pill
        mem_col = PRISM if r.highlight else (CORAL if r.seconds is None else MUTED)
        pw = 138.0
        px = width - 36.0 - pw
        body.append(
            f'<rect x="{num(px)}" y="{num(by - 1)}" width="{num(pw)}" height="22" rx="11" '
            f'fill="{mem_col}" fill-opacity="0.13" stroke="{mem_col}" stroke-opacity="0.38"/>'
        )
        body.append(
            text(px + pw / 2, by + 14, r.memory_note, size=11.2, weight=600, fill=mem_col if r.highlight or r.seconds is None else SECONDARY, anchor="middle")
        )

    footer = "Measured sequentially on Apple M6 (16 GB, macOS 27.2.1) · kandinsky-image-sr 1.1.1 on MPS BF16 · benchmarks/HISTORY.md"
    body.append(text(36, height - 22, footer, size=11.2, fill=MUTED))
    return svg(
        width,
        height,
        "Same 4.6B Kandinsky-ImageSR-2.0 model across runtimes on Apple M6 16 GB",
        "Bar chart comparing seconds per 1024x1024 tile and memory footprint on Apple M6 16 GB: Upcello Studio 2.49 s (5.1 GB), "
        "Upcello Reference 3.73 s (9.0 GB), Block-Streaming PyTorch MPS 34.19 s, "
        "ComfyUI/Diffusers stage-offload 60.67 s, and resident Diffusers stalling in swap past 100 s.",
        body,
        defs,
    )


# --- 7. NEW Chart: Upcello vs. Popular Local Upscalers (Speed + Fidelity) ----

def alternatives_comparison(measured: Measured, *, narrow: bool = False) -> str:
    alts = measured.alternatives
    max_s = 12.0

    if narrow:
        width = NARROW
        margin = 22.0
        top = 148.0
        card_h = 102.0
        gap = 10.0
        height = top + len(alts) * (card_h + gap) + 38.0
        defs, background = card(width, height, glows=((340, 0, 300, GOLD, 0.10), (40, height, 280, PRISM, 0.10)))
        body = [
            background,
            text(margin, 40, "POPULAR LOCAL UPSCALERS · APPLE M6, 16 GB", size=10.8, fill=MUTED, weight=600, spacing=1.1),
            text(margin, 70, "Generative fidelity without the wait", size=19.5, weight=600, family=DISPLAY),
            text(margin, 93, "Measured across portrait, wildlife and illustration", size=12.2, fill=SECONDARY),
            text(margin, 111, "4× upscales on the same 16 GB Mac", size=12.2, fill=MUTED),
        ]
        for idx, a in enumerate(alts):
            y = top + idx * (card_h + gap)
            stroke = a.bar_color if a.highlight else "#FFFFFF"
            sop = 0.42 if a.highlight else 0.08
            body.append(_box(margin, y, width - margin * 2, card_h, stroke=stroke, opacity=sop, fill=RAISED, fill_opacity=0.72, radius=14))
            body.append(text(margin + 14, y + 23, a.name, size=14, weight=600, family=DISPLAY, fill=TEXT))
            body.append(text(width - margin - 14, y + 23, f"{a.tile_s:.2f} s · {a.mem_label}", size=12, weight=600, fill=a.bar_color if a.highlight else SECONDARY, anchor="end"))
            body.append(text(margin + 14, y + 41, a.arch, size=11.2, fill=MUTED))
            body.append(
                text(
                    margin + 14,
                    y + 61,
                    f"MS-SSIM {a.ms_ssim:.3f}  ·  {a.psnr_db:.1f} dB  ·  ΔE₀₀ {a.de00:.2f}",
                    size=11.4,
                    weight=600,
                    family=MONO,
                    fill=PRISM if a.highlight else SECONDARY,
                )
            )
            parts = a.verdict.split("|")
            body.append(text(margin + 14, y + 78, parts[0], size=11.0, weight=500, fill=SECONDARY))
            if len(parts) > 1:
                body.append(text(margin + 14, y + 93, parts[1], size=10.5, fill=MUTED))
        body.append(text(margin, height - 16, "3-sample ground-truth 4× suite · benchmarks/HISTORY.md", size=10.8, fill=MUTED))
        return svg(
            width,
            height,
            "Upcello compared with popular local upscalers on Apple M6 16 GB",
            "Comparison of Upcello Studio, Upcello Reference, Stable Diffusion x4 Upscaler, Swin2SR, and Real-ESRGAN x4plus on Apple M6 16 GB.",
            body,
            defs,
        )

    width, height = WIDE, 488
    defs, background = card(width, height, glows=((800, 0, 440, GOLD, 0.10), (80, 488, 380, PRISM, 0.10)))
    body = [
        background,
        text(36, 48, "POPULAR LOCAL UPSCALERS · APPLE M6, 16 GB · 4× SUPER-RESOLUTION", size=12, fill=MUTED, weight=600, spacing=1.3),
        text(36, 84, "Generative detail without the multi-step diffusion wait", size=25.5, weight=600, family=DISPLAY),
        text(36, 110, "Single 1024² tile speed alongside 3-sample ground-truth structural fidelity (MS-SSIM) and color error (ΔE₀₀)", size=13.5, fill=SECONDARY),
    ]

    # Column headers (balanced widths so every header and verdict fits with generous inner padding inside x=852)
    hy = 144.0
    col_engine = 36.0
    col_speed_x0 = 268.0
    col_speed_x1 = 428.0
    col_ssim_x0 = 450.0
    col_ssim_x1 = 610.0
    col_verdict = 630.0

    body.append(text(col_engine, hy, "ENGINE & ARCHITECTURE", size=10.8, fill=MUTED, weight=600, spacing=0.8))
    body.append(text(col_speed_x0, hy, "1024² TILE TIME", size=10.8, fill=MUTED, weight=600, spacing=0.8))
    body.append(text(col_ssim_x0, hy, "FIDELITY · MS-SSIM & ΔE₀₀", size=10.8, fill=MUTED, weight=600, spacing=0.6))
    body.append(text(col_verdict, hy, "REAL-WORLD BEHAVIOR", size=10.8, fill=MUTED, weight=600, spacing=0.7))
    body.append(f'<rect x="36" y="{num(hy + 10)}" width="{num(width - 72)}" height="1" fill="{FIELD}"/>')

    row_top = 172.0
    row_h = 54.0
    for idx, a in enumerate(alts):
        y = row_top + idx * row_h
        if a.highlight:
            body.append(
                f'<rect x="28" y="{num(y - 8)}" width="{num(width - 56)}" height="{num(row_h - 4)}" rx="12" '
                f'fill="{a.bar_color}" fill-opacity="0.08" stroke="{a.bar_color}" stroke-opacity="0.28"/>'
            )
        elif idx:
            body.append(f'<rect x="36" y="{num(y - 8)}" width="{num(width - 72)}" height="1" fill="{FIELD}" fill-opacity="0.55"/>')

        # 1. Engine & params
        body.append(f'<circle cx="44" cy="{num(y + 11)}" r="4.8" fill="{a.bar_color}"/>')
        body.append(text(57, y + 15, a.name, size=14.0, weight=600 if a.highlight else 500, family=DISPLAY if a.highlight else BODY, fill=TEXT))
        body.append(text(57, y + 32, f"{a.arch} · {a.mem_label}", size=10.8, fill=MUTED))

        # 2. Speed bar (0..12 s)
        sw = max(5.0, (min(a.tile_s, max_s) / max_s) * (col_speed_x1 - col_speed_x0 - 50))
        body.append(_rbar(col_speed_x0, y + 5, sw, 16, a.bar_color))
        body.append(text(col_speed_x0 + sw + 8, y + 17.5, f"{a.tile_s:.2f} s", size=12.2, weight=600, fill=TEXT if a.highlight else SECONDARY))

        # 3. Fidelity bar (MS-SSIM scaled across 0.80 .. 0.93 for visual discrimination)
        ssim_norm = max(0.08, min(1.0, (a.ms_ssim - 0.80) / 0.13))
        fw = ssim_norm * (col_ssim_x1 - col_ssim_x0 - 54)
        body.append(_rbar(col_ssim_x0, y + 5, fw, 16, PRISM_BAR if a.highlight else GLACIER_BAR, opacity=0.95 if a.highlight else 0.68))
        body.append(text(col_ssim_x0 + fw + 8, y + 17.5, f"{a.ms_ssim:.3f}", size=12.0, weight=600, fill=TEXT if a.highlight else SECONDARY))
        body.append(text(col_ssim_x0, y + 34, f"{a.psnr_db:.1f} dB PSNR · {a.de00:.2f} ΔE₀₀", size=10.6, fill=MUTED))

        # 4. Verdict
        body.append(text(col_verdict, y + 17, a.verdict.split("|")[0], size=11.8, weight=600 if a.highlight else 500, fill=PRISM if a.highlight else SECONDARY))
        if "|" in a.verdict:
            body.append(text(col_verdict, y + 33, a.verdict.split("|")[1], size=10.8, fill=MUTED))

    footer = (
        "Apple M6 (16 GB), 4× suite (portrait, wildlife & illustration) · Upcello leads all generative models · benchmarks/HISTORY.md"
    )
    body.append(text(36, height - 20, footer, size=10.8, fill=MUTED))
    return svg(
        width,
        height,
        "Upcello vs popular local super-resolution models on Apple M6 16 GB",
        "Comparison of speed, memory, MS-SSIM, PSNR and CIEDE2000 color accuracy on Apple M6 16 GB across Upcello Studio, "
        "Upcello Reference, Stable Diffusion x4 Upscaler, Swin2SR RealWorld x4, and Real-ESRGAN x4plus.",
        body,
        defs,
    )


# --- 8. Stage Breakdown By Upcello Tier (Vocello rtf-by-mode Style) ----------

def tiers_chart(measured: Measured, *, narrow: bool = False) -> str:
    width = NARROW if narrow else WIDE
    row_count = len(measured.tiers)
    top = 162.0 if narrow else 164.0
    row_step = 78.0 if narrow else 60.0
    bar_h = 22.0
    bottom = top + (row_count - 1) * row_step + bar_h + 14.0
    height = bottom + (82.0 if narrow else 72.0)
    margin = 24.0 if narrow else 36.0
    defs, background = card(width, height, glows=((88, 0, 460, PRISM, 0.10), (width - 80, height, 340, GOLD, 0.08)))
    body = [
        background,
        text(margin, 46, "STAGE BREAKDOWN BY MODEL TIER & SILICON", size=11.0 if narrow else 12, fill=MUTED, weight=600, spacing=1.2 if narrow else 1.3),
        text(
            margin,
            80,
            "2.5 s on Mac, 6.8 s on iPhone" if narrow else "2.5 to 3.7 s on Mac M6, 6.5 to 6.8 s on iPhone 17 Pro",
            size=20.5 if narrow else 23.5,
            weight=600,
            family=DISPLAY,
        ),
        text(
            margin,
            104,
            "VAE Encode + 50-Block DiT + VAE Decode (s)" if narrow else "Mean GPU seconds per 1024 × 1024 tile (Apple M6 16 GB & iPhone 17 Pro 12 GB, lower is faster)",
            size=12.2 if narrow else 13.8,
            fill=SECONDARY,
        ),
    ]

    # Stage legend
    ly = 130.0
    lx = margin
    for lab, col in (("VAE Encode", GLACIER_BAR), ("50-Block DiT", PRISM_BAR), ("VAE Decode", GOLD_BAR)):
        body.append(f'<rect x="{num(lx)}" y="{num(ly - 9)}" width="11" height="11" rx="3" fill="{col}"/>')
        body.append(text(lx + 16, ly, lab, size=11.5, fill=SECONDARY, weight=600))
        lx += text_width(lab, 11.5, bold=True) + (28 if narrow else 36)

    x0 = margin + (98.0 if narrow else 166.0)
    x1 = width - margin - (74.0 if narrow else 244.0)
    max_s = 8.0

    def x_for(sec: float) -> float:
        return x0 + (sec / max_s) * (x1 - x0)

    for tick in (0, 2, 4, 6, 8):
        tx = x_for(float(tick))
        body.append(
            f'<line x1="{num(tx)}" y1="{num(top - 8)}" x2="{num(tx)}" y2="{num(bottom)}" '
            f'stroke="{FIELD}" stroke-width="1" stroke-dasharray="3 4"/>'
        )
        body.append(text(tx, bottom + 20, f"{tick} s", size=11.5, fill=MUTED, anchor="middle"))

    for idx, t in enumerate(measured.tiers):
        y = top + idx * row_step
        enc_s = t.enc_ms / 1000.0
        dit_s = t.dit_ms / 1000.0
        tot_s = t.total_ms / 1000.0
        is_mobile = t.key.startswith("iphone")

        if is_mobile:
            body.append(
                f'<line x1="{num(margin)}" y1="{num(y - 14)}" x2="{num(width - margin)}" y2="{num(y - 14)}" '
                f'stroke="{FIELD}" stroke-width="1" stroke-dasharray="4 4"/>'
            )

        body.append(f'<circle cx="{num(margin + 6)}" cy="{num(y + bar_h / 2)}" r="5" fill="{t.color}"/>')
        display_name = "A19 Pro" if (narrow and is_mobile) else t.name
        body.append(text(margin + 20, y + bar_h / 2 + 4.5, display_name, size=13.5 if narrow else 15.0, weight=600, family=DISPLAY))
        if is_mobile:
            sub = "Studio · 512M" if narrow else "Studio · 512 MiB strip"
        else:
            sub = f"{t.disk_gb} · {t.heap_mib}M" if narrow else f"{t.disk_gb} · {t.heap_mib} MiB heap"
        body.append(text(margin + 20, y + bar_h + 15, sub, size=10.8 if narrow else 11.0, fill=MUTED))

        w_enc = max(3.0, x_for(enc_s) - x0)
        w_dit = max(3.0, x_for(enc_s + dit_s) - x_for(enc_s))
        w_dec = max(4.0, x_for(tot_s) - x_for(enc_s + dit_s))

        body.append(f'<rect x="{num(x0)}" y="{num(y)}" width="{num(w_enc)}" height="{num(bar_h)}" fill="{GLACIER_BAR}"/>')
        body.append(f'<rect x="{num(x0 + w_enc)}" y="{num(y)}" width="{num(w_dit)}" height="{num(bar_h)}" fill="{PRISM_BAR}"/>')
        body.append(_rbar(x0 + w_enc + w_dit, y, w_dec, bar_h, GOLD_BAR, r=4.5))
        body.append(f'<rect x="{num(x0 + w_enc - 0.75)}" y="{num(y)}" width="1.5" height="{num(bar_h)}" fill="{DEEP}" fill-opacity="0.6"/>')
        body.append(f'<rect x="{num(x0 + w_enc + w_dit - 0.75)}" y="{num(y)}" width="1.5" height="{num(bar_h)}" fill="{DEEP}" fill-opacity="0.6"/>')

        vx = x0 + w_enc + w_dit + w_dec + 10
        body.append(text(vx, y + bar_h / 2 + 4.5, f"{tot_s:.2f} s", size=12.5 if narrow else 13.2, weight=700))
        if narrow:
            body.append(text(vx, y + bar_h + 15, f"{t.psnr_db:.1f} dB", size=10.8, fill=t.color, weight=600))
        else:
            body.append(
                text(
                    vx + 56,
                    y + bar_h / 2 + 4.5,
                    f"{t.psnr_db:.2f} dB · {t.ms_ssim:.3f} MS-SSIM",
                    size=12,
                    fill=SECONDARY,
                )
            )

    foot = (
        "Mac M6 & iPhone 17 Pro Release · vs PyTorch BF16"
        if narrow
        else f"Apple M6 & iPhone 17 Pro A19 Pro (v{measured.version}) · PSNR & MS-SSIM vs PyTorch BF16 · benchmarks/HISTORY.md"
    )
    body.append(text(width - margin, height - 20, foot, size=11.0, fill=MUTED, anchor="end"))
    return svg(
        width,
        height,
        "Stage breakdown by Upcello model tier on Apple M6 and iPhone 17 Pro",
        "Stacked bar chart of VAE Encode, 50-Block DiT, and VAE Decode GPU latency: "
        "Apple M6 Studio 2.49 s (44.26 dB), Reference 3.73 s (48.53 dB), "
        "and iPhone 17 Pro A19 Pro Studio 6.83 s mean / 6.55 s best (44.63 dB, 512 MiB strip).",
        body,
        defs,
    )


# --- 9. Architecture (Vocello 'One Engine, Three Hosts' Vertical Diagram) ----

def architecture() -> str:
    width, height = WIDE, 600
    defs, background = card(width, height, glows=((440, 330, 420, PRISM, 0.08),))
    defs += ARROW_MARKER
    body = [background, text(36, 50, "ONE ENGINE, THREE HOSTS", size=12, fill=MUTED, weight=600, spacing=1.4)]

    hosts = (
        ("mac", "Mac app", "SwiftUI, 120 Hz darkroom"),
        ("phone", "iPhone & iPad", "SwiftUI, 512 MiB strip heap"),
        ("terminal", "upcello", "Terminal, JSON and MCP"),
    )
    host_w, gap = 252.0, 26.0
    for idx, (glyph, title, line) in enumerate(hosts):
        x = 36 + idx * (host_w + gap)
        body.append(_box(x, 72, host_w, 74))
        body.append(icon_tile(glyph, x + 16, 87, color=PRISM, size=44))
        body.append(text(x + 74, 104, title, size=17, weight=600, family=DISPLAY))
        body.append(text(x + 74, 126, line, size=13, fill=MUTED))
        body.append(_arrow(x + host_w / 2, 146, x + host_w / 2, 178))

    body.append(_box(36, 184, width - 72, 62, stroke=GOLD, opacity=0.35))
    body.append(text(56, 211, "EngineHostLease & EngineStore", size=17, weight=600, family=DISPLAY, fill=GOLD))
    body.append(
        text(
            56,
            233,
            "Cross-process flock GPU arbitration on Mac, hardware & thermal policy, UI telemetry",
            size=13,
            fill=SECONDARY,
        )
    )
    body.append(_arrow(width / 2, 246, width / 2, 278))

    body.append(_box(36, 284, width - 72, 160, stroke=PRISM, opacity=0.40, fill=DEEP, fill_opacity=0.62))
    body.append(text(56, 314, "UpcelloInferenceEngine", size=17, weight=600, family=MONO, fill=PRISM))
    body.append(text(width - 56, 314, "an actor on Metal 4.1 and Neural Accelerators", size=13, fill=MUTED, anchor="end"))

    stages = (
        ("FLUX.1 VAE Encode", "1024² tile to 128²×16 latent"),
        ("50-Block Kandinsky DiT", "1-step flow, 26 baked steps"),
        ("Strip-Tiled VAE Decode", "512 or 768 MiB (0.0 diff BF16)"),
    )
    stage_w, stage_gap = 236.0, 32.0
    for idx, (title, line) in enumerate(stages):
        x = 56 + idx * (stage_w + stage_gap)
        body.append(_box(x, 334, stage_w, 70, fill=RAISED, fill_opacity=0.85))
        body.append(text(x + 16, 362, title, size=15.5, weight=600, family=DISPLAY))
        body.append(text(x + 16, 384, line, size=12.8, fill=MUTED))
        if idx < len(stages) - 1:
            body.append(_arrow(x + stage_w + 4, 369, x + stage_w + stage_gap - 6, 369))

    body.append(
        text(
            56,
            428,
            "Zero-copy UPCM v1 mmap weights, mode-filtered MTL4Archive v3 (2.4 - 7.2 ms), Hybrid W8A8 or BF16",
            size=12.8,
            fill=SECONDARY,
        )
    )
    body.append(_arrow(width / 2, 444, width / 2, 476))
    body.append(text(width / 2 - 14, 466, "25% overlap tiles stream into a periodic Hann ring", size=12.5, fill=MUTED, anchor="end"))
    body.append(text(width / 2 + 14, 466, "bounded at ≤ 128 MiB even at 8K", size=12.5, fill=MUTED))

    outputs = (
        ("Hann blend", SECONDARY),
        ("ICC & Gain Map", SECONDARY),
        ("Parallel PNG", SECONDARY),
        ("Privacy policy", SECONDARY),
        ("Export & History", GOLD),
    )
    out_w, out_gap = 144.0, 20.0
    for idx, (title, col) in enumerate(outputs):
        x = 36 + idx * (out_w + out_gap)
        body.append(_box(x, 482, out_w, 50, stroke=col, opacity=0.30))
        body.append(
            text(
                x + out_w / 2,
                512,
                title,
                size=14,
                weight=600,
                anchor="middle",
                fill=col if col != SECONDARY else TEXT,
            )
        )
        if idx < len(outputs) - 1:
            body.append(_arrow(x + out_w + 2, 507, x + out_w + out_gap - 4, 507))

    body.append(
        text(
            36,
            570,
            "Exports land atomically after ICC, Gain Map and metadata rules succeed (and record in app History).",
            size=12.5,
            fill=MUTED,
        )
    )
    return svg(
        width,
        height,
        "How Upcello works",
        "The Mac app, the iPhone and iPad app, and the upcello CLI/MCP server host the same engine in-process. "
        "EngineHostLease arbitrates cross-process GPU access on Mac while EngineStore drives app telemetry; "
        "the UpcelloInferenceEngine actor runs FLUX.1 VAE Encode, 50-Block Kandinsky DiT, and Strip-Tiled VAE Decode on Metal 4.1; "
        "tiles blend through a bounded Hann ring, ICC and HDR Gain Map preservation, parallel PNG/HEIC encoding, and privacy checks before atomic export.",
        body,
        defs,
    )


def architecture_narrow() -> str:
    width = NARROW
    body = [text(24, 44, "ONE ENGINE, THREE HOSTS", size=11.5, fill=MUTED, weight=600, spacing=1.2)]
    hosts = (("mac", "Mac app"), ("phone", "iOS app"), ("terminal", "upcello"))
    host_w, gap = 108.0, 14.0
    for idx, (glyph, title) in enumerate(hosts):
        x = 24 + idx * (host_w + gap)
        body.append(_box(x, 62, host_w, 86))
        body.append(icon_tile(glyph, x + (host_w - 38) / 2, 74, color=PRISM, size=38))
        body.append(text(x + host_w / 2, 134, title, size=14, weight=600, family=DISPLAY, anchor="middle"))

    body.append(_arrow(width / 2, 148, width / 2, 176))
    body.append(_box(24, 182, width - 48, 76, stroke=GOLD, opacity=0.35))
    body.append(text(42, 210, "Lease & EngineStore", size=16, weight=600, family=DISPLAY, fill=GOLD))
    markup, _ = paragraph(42, 232, "flock GPU arbitration, thermal policy, telemetry", size=13, width=width - 84, leading=18)
    body.append(markup)
    body.append(_arrow(width / 2, 258, width / 2, 286))

    stages = (
        ("FLUX.1 VAE Encode", "1024² tile to 128²×16 latent"),
        ("50-Block Kandinsky DiT", "1-step flow, 26 baked steps"),
        ("Strip-Tiled VAE Decode", "512 or 768 MiB (0.0 diff BF16)"),
    )
    body.append(_box(24, 292, width - 48, 330, stroke=PRISM, opacity=0.40, fill=DEEP, fill_opacity=0.62))
    body.append(text(42, 322, "UpcelloInferenceEngine", size=15, weight=600, family=MONO, fill=PRISM))
    body.append(text(42, 343, "an actor on Metal 4.1", size=13, fill=MUTED))
    for idx, (title, line) in enumerate(stages):
        y = 362 + idx * 78
        body.append(_box(42, y, width - 84, 62, fill=RAISED, fill_opacity=0.85))
        body.append(text(58, y + 27, title, size=15, weight=600, family=DISPLAY))
        body.append(text(58, y + 47, line, size=13, fill=MUTED))
        if idx < len(stages) - 1:
            body.append(_arrow(width / 2, y + 62, width / 2, y + 76))

    body.append(text(42, 610, "Zero-copy UPCM v1 · 2.4 - 7.2 ms warm PSOs", size=12.5, fill=SECONDARY))
    body.append(_arrow(width / 2, 622, width / 2, 650))
    body.append(text(width / 2 + 12, 642, "≤ 128 MiB Hann ring", size=12, fill=MUTED))

    outputs = (
        ("Hann blend", TEXT),
        ("ICC & Gain Map", TEXT),
        ("Parallel PNG", TEXT),
        ("Privacy policy", TEXT),
        ("Export & History", GOLD),
    )
    y = 656.0
    for idx, (title, col) in enumerate(outputs):
        stroke = col if col != TEXT else "#FFFFFF"
        body.append(_box(84, y, width - 168, 34, stroke=stroke, opacity=0.30 if col != TEXT else 0.08, radius=17))
        body.append(text(width / 2, y + 22, title, size=14, weight=600, anchor="middle", fill=col))
        if idx < len(outputs) - 1:
            body.append(_arrow(width / 2, y + 34, width / 2, y + 54))
        y += 56

    markup, end = paragraph(24, y + 6, "Cancelled renders never reach History.", size=12.5, width=width - 48, leading=18, fill=MUTED)
    body.append(markup)
    height = end + 26
    defs, background = card(width, height, glows=((200, 470, 320, PRISM, 0.08),))
    defs += ARROW_MARKER
    return svg(
        width,
        height,
        "How Upcello works",
        "Mac, iOS and upcello CLI host one Metal 4.1 engine running FLUX.1 VAE Encode, 50-Block DiT and Strip-Tiled VAE Decode.",
        [background, *body],
        defs,
    )


# --- 10. Numbers (Vocello Hairline-Divided 3x2 Editorial Grid) ---------------

NUMBERS = (
    ("4.6B", "parameters", "50-block DiT + FLUX.1 VAE", PRISM),
    ("56.3T", "FLOPs per 1024² tile", "in a single deterministic step", GOLD),
    ("512 MiB", "mobile placement heap", "0.000000 strip diff on Ref BF16", LAVENDER),
    ("2.4 ms", "iPhone warm shader load", "7.2 ms Mac · MTL4Archive v3", PRISM),
    ("Swift 6", "strict memory safety", "actors own the GPU engine", GOLD),
    ("0", "lines of Python", "at runtime", LAVENDER),
)


def numbers(columns: int = 3) -> str:
    wide = columns == 3
    width = WIDE if wide else NARROW
    margin = 28.0 if wide else 22.0
    rows = -(-len(NUMBERS) // columns)
    cell_h = 124.0 if wide else 116.0
    height = margin * 2 + rows * cell_h
    defs, background = card(width, height, glows=((width, 0, width * 0.7, PRISM, 0.08),))
    body = [background]
    cell_w = (width - margin * 2) / columns
    for idx, (val, line1, line2, col) in enumerate(NUMBERS):
        row, column = divmod(idx, columns)
        x = margin + column * cell_w + (22 if wide else 12)
        y = margin + row * cell_h
        if column:
            body.append(
                f'<rect x="{num(x - (22 if wide else 12))}" y="{num(y + 20)}" width="1" '
                f'height="{num(cell_h - 40)}" fill="{FIELD}"/>'
            )
        if row:
            body.append(
                f'<rect x="{num(x)}" y="{num(y)}" width="{num(cell_w - (44 if wide else 24))}" height="1" '
                f'fill="{FIELD}"/>'
            )
        body.append(text(x, y + 56, val, size=38 if wide else 30, weight=700, family=DISPLAY, fill=col, spacing=-0.5))
        body.append(text(x, y + 82, line1, size=14 if wide else 13, fill=TEXT, weight=600))
        body.append(text(x, y + 101, line2, size=13 if wide else 12.5, fill=MUTED))
    return svg(
        width,
        height,
        "Upcello by the numbers",
        "4.6 billion parameters, 56.3 TFLOPs per 1024x1024 tile, 512 MiB mobile placement heap with 0.000000 strip diff on Reference BF16, "
        "2.4 ms iPhone / 7.2 ms Mac warm shader startup (mode-filtered MTL4Archive v3), Swift 6 strict memory safety, and zero lines of Python at runtime.",
        body,
        defs,
    )


# --- 11. 40x40 Engineering Highlight Icons (Vocello Card Style) --------------

HIGHLIGHT_ICONS = {
    "metal4": (
        PRISM,
        '<rect x="14" y="14" width="12" height="12" rx="2.4"/><rect x="17.5" y="17.5" width="5" height="5" rx="1"/>'
        '<path d="M17 11v3M23 11v3M17 26v3M23 26v3M11 17h3M11 23h3M26 17h3M26 23h3"/>',
    ),
    "prebake": (
        GOLD,
        '<path d="M20 11l9 4.5-9 4.5-9-4.5z"/><path d="M11 20l9 4.5 9-4.5"/><path d="M11 24.5l9 4.5 9-4.5"/>',
    ),
    "heap": (
        LAVENDER,
        '<rect x="12" y="12.5" width="16" height="4.2" rx="1.4"/>'
        '<rect x="12" y="18" width="16" height="4.2" rx="1.4"/>'
        '<rect x="12" y="23.5" width="16" height="4.2" rx="1.4"/>',
    ),
    "tiling": (
        PRISM,
        '<rect x="11.5" y="11.5" width="10.5" height="10.5" rx="2"/>'
        '<rect x="18" y="18" width="10.5" height="10.5" rx="2"/>',
    ),
    "color": (
        GOLD,
        '<path d="M12 14h16M12 20h16M12 26h16" stroke-opacity="0.45"/>'
        '<circle cx="24" cy="14" r="2.4"/><circle cx="16" cy="20" r="2.4"/><circle cx="21" cy="26" r="2.4"/>',
    ),
    "proof": (
        LAVENDER,
        '<path d="M20 10.5l7.5 3v6c0 4.6-3.2 8.2-7.5 9.5-4.3-1.3-7.5-4.9-7.5-9.5v-6z"/>'
        '<path d="M16.5 20l2.5 2.5 4.5-5"/>',
    ),
}


def highlight_icon(name: str) -> str:
    col, strokes = HIGHLIGHT_ICONS[name]
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40" aria-hidden="true">\n'
        f'<rect width="40" height="40" rx="11" fill="{STAGE}"/>\n'
        f'<rect x="0.5" y="0.5" width="39" height="39" rx="10.5" fill="none" stroke="{col}" stroke-opacity="0.35"/>\n'
        f'<g fill="none" stroke="{col}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        f"{strokes}</g>\n</svg>\n"
    )


def render(measured: Measured, root: Path) -> dict[str, str]:
    out: dict[str, str] = {
        "hero.svg": hero(root),
        "hero-narrow.svg": hero_narrow(root),
        "modes.svg": modes(),
        "modes-narrow.svg": modes_narrow(),
        "features.svg": features(4),
        "features-narrow.svg": features(2),
        "performance.svg": performance(measured, narrow=False),
        "performance-narrow.svg": performance(measured, narrow=True),
        "same-model-comparison.svg": same_model_comparison(measured, narrow=False),
        "same-model-comparison-narrow.svg": same_model_comparison(measured, narrow=True),
        "alternatives-comparison.svg": alternatives_comparison(measured, narrow=False),
        "alternatives-comparison-narrow.svg": alternatives_comparison(measured, narrow=True),
        "tiers-by-model.svg": tiers_chart(measured, narrow=False),
        "tiers-by-model-narrow.svg": tiers_chart(measured, narrow=True),
        "architecture.svg": architecture(),
        "architecture-narrow.svg": architecture_narrow(),
        "numbers.svg": numbers(3),
        "numbers-narrow.svg": numbers(2),
    }
    out.update(buttons(measured))
    out.update({f"icons/{name}.svg": highlight_icon(name) for name in HIGHLIGHT_ICONS})
    return out
