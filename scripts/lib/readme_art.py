"""Upcello's branded README art, drawn as deterministic SVG.

Every image in the README is a self-contained vector card on the shared -ello
family deep-navy canvas (identical in GitHub's light and dark themes, matching
Upcello's pinned tokens in config/public-product-facts.json and docs/DESIGN_SYSTEM.md).
Every wide card (880 px) has a dedicated mobile twin (400 px, *-narrow.svg)
switched via <picture> so text stays native-size on phones instead of shrinking.

Output rules: Python stdlib only, no scripts, no external fonts or external URLs,
fixed float formatting so rebuilds are byte-identical, and accessible <title> +
<desc> metadata on every card.
"""

from __future__ import annotations

from dataclasses import dataclass
from xml.sax.saxutils import escape

# --- Upcello -ello family design tokens (config/public-product-facts.json) ---

CANVAS = "#161823"
STAGE = "#1C1E26"
CARD = "#0D0E12"
DEEP = "#0A0B0E"
RAISED = "#232632"
FIELD = "#2F3342"
TEXT = "#F2F0EB"
SECONDARY = "#C7C2B8"
MUTED = "#948F84"

PRISM = "#7AC4BA"      # Upcello signature Brand.prism accent
GLACIER = "#8AB0C8"    # Metal 4.1 / x2 scale
GOLD = "#EDCC8A"       # Creativity / W8A8 / M3 active
LAVENDER = "#BFAADC"   # x1 Enhance / Reference BF16
SILVER = "#ADB5C2"     # Neutral chrome

DISPLAY = "ui-rounded, 'SF Pro Rounded', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
BODY = "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, 'SF Mono', SFMono-Regular, Menlo, Consolas, monospace"

WIDE = 880
NARROW = 400


@dataclass(frozen=True)
class TierRow:
    key: str
    name: str
    disk_gb: str
    heap_mib: int
    enc_ms: float
    dit_ms: float
    dec_ms: float
    total_ms: float
    tflops: float
    psnr_db: float
    ssim: float
    color: str
    note: str


@dataclass(frozen=True)
class Measured:
    """Verified live Apple M6 Release measurements (benchmarks/HISTORY.md)."""

    hardware: str
    os_version: str
    xcode_version: str
    warm_pso_ms: str
    cold_pso_ms: str
    warm_init_ms: str
    vae_dec_psnr_db: float
    vae_dec_ssim: float
    conv2d_tflops: float
    tiers: tuple[TierRow, ...]


# --- 24-unit stroke icons, round caps and joins ------------------------------

ICONS = {
    "x1": (
        '<circle cx="12" cy="12" r="8.2"/>'
        '<path d="M10.5 9.2L12.5 8v8M10.5 16h4"/>'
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
    "dial": (
        '<circle cx="12" cy="12" r="8.2"/>'
        '<path d="M12 12l4.2-4.2"/><circle cx="12" cy="12" r="1.5"/>'
        '<path d="M12 3.8v1.6M20.2 12h-1.6M5.4 12H3.8"/>'
    ),
    "metal4": (
        '<rect x="6" y="6" width="12" height="12" rx="2.4"/><rect x="9.5" y="9.5" width="5" height="5" rx="1"/>'
        '<path d="M9 3v3M15 3v3M9 18v3M15 18v3M3 9h3M3 15h3M18 9h3M18 15h3"/>'
    ),
    "prebake": (
        '<path d="M12 3.5l8 4.4v8.2l-8 4.4-8-4.4V7.9z"/>'
        '<path d="M4 7.9l8 4.4 8-4.4M12 12.3v8.2"/>'
    ),
    "heap": (
        '<rect x="4" y="4.5" width="16" height="4.2" rx="1.4"/>'
        '<rect x="4" y="10" width="16" height="4.2" rx="1.4"/>'
        '<rect x="4" y="15.5" width="16" height="4.2" rx="1.4"/>'
    ),
    "tiling": (
        '<rect x="3.5" y="3.5" width="10.5" height="10.5" rx="2"/>'
        '<rect x="10" y="10" width="10.5" height="10.5" rx="2"/>'
    ),
    "color": (
        '<circle cx="12" cy="8.5" r="4.5"/>'
        '<circle cx="8.8" cy="14.5" r="4.5"/>'
        '<circle cx="15.2" cy="14.5" r="4.5"/>'
    ),
    "proof": (
        '<path d="M12 3.2l7.2 3v5.4c0 4.6-3 8.1-7.2 9.4-4.2-1.3-7.2-4.8-7.2-9.4V6.2z"/>'
        '<path d="M8.8 12.2l2.2 2.2 4.4-4.6"/>'
    ),
    "loupe": (
        '<circle cx="10.8" cy="10.8" r="6.8"/>'
        '<path d="M15.8 15.8L20.5 20.5M8.2 10.8h5.2M10.8 8.2v5.2"/>'
    ),
    "terminal": (
        '<rect x="3.5" y="5" width="17" height="14" rx="2.5"/>'
        '<path d="M7.5 10l2.8 2.2-2.8 2.2M12.2 14.5h4.2"/>'
    ),
    "lock": (
        '<rect x="5.5" y="10.5" width="13" height="9.5" rx="2.3"/>'
        '<path d="M8.5 10.5V7.8a3.5 3.5 0 0 1 7 0v2.7"/><path d="M12 14.2v2.4"/>'
    ),
    "phone": (
        '<rect x="7" y="3" width="10" height="18" rx="2.5"/><path d="M11 18h2"/>'
    ),
    "spark": (
        '<path d="M12 3.5l1.9 5.6 5.6 1.9-5.6 1.9L12 18.5l-1.9-5.6-5.6-1.9 5.6-1.9z"/>'
        '<path d="M18.5 15.5l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8z"/>'
    ),
}


# --- SVG Primitives ----------------------------------------------------------

def num(value: float) -> str:
    text_val = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text_val in ("-0", "") else text_val


def text_width(value: str, size: float, *, bold: bool = False) -> float:
    narrow = sum(value.count(c) for c in "ilI.,:;'|!·()[]/ ")
    wide = sum(value.count(c) for c in "MWmw@—%×")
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


def icon(name: str, x: float, y: float, *, color: str, size: float = 24, width: float = 1.85) -> str:
    scale = size / 24
    return (
        f'<g transform="translate({num(x)} {num(y)}) scale({num(scale)})" fill="none" stroke="{color}" '
        f'stroke-width="{num(width)}" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</g>'
    )


def icon_tile(name: str, x: float, y: float, *, color: str, size: float = 44) -> str:
    inner = size * 0.55
    offset = (size - inner) / 2
    return (
        f'<rect x="{num(x)}" y="{num(y)}" width="{num(size)}" height="{num(size)}" rx="{num(size * 0.27)}" '
        f'fill="{color}" fill-opacity="0.13" stroke="{color}" stroke-opacity="0.38"/>'
        + icon(name, x + offset, y + offset, color=color, size=inner)
    )


def pill(x: float, y: float, label: str, color: str, *, size: float = 13.5, height: float = 34) -> tuple[str, float]:
    width = text_width(label, size, bold=True) + 40
    markup = (
        f'<rect x="{num(x)}" y="{num(y)}" width="{num(width)}" height="{num(height)}" rx="{num(height / 2)}" '
        f'fill="{color}" fill-opacity="0.13" stroke="{color}" stroke-opacity="0.42"/>'
        f'<circle cx="{num(x + 16)}" cy="{num(y + height / 2)}" r="4" fill="{color}"/>'
        + text(x + 28, y + height / 2 + size * 0.35, label, size=size, fill=color, weight=600)
    )
    return markup, width


def card(
    width: float,
    height: float,
    *,
    glows: tuple[tuple[float, float, float, str, float], ...] = (),
) -> tuple[str, str]:
    defs = [
        f'<linearGradient id="canvas" x1="0" y1="0" x2="0.85" y2="1">'
        f'<stop offset="0" stop-color="{CANVAS}"/><stop offset="0.48" stop-color="{STAGE}"/>'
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
        f'fill="none" stroke="#F7EBD1" stroke-opacity="0.10"/>'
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
    stroke: str = "#F7EBD1",
    opacity: float = 0.10,
    fill: str = RAISED,
    fill_opacity: float = 0.72,
    radius: float = 14,
) -> str:
    return (
        f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" rx="{num(radius)}" '
        f'fill="{fill}" fill-opacity="{num(fill_opacity)}" stroke="{stroke}" stroke-opacity="{num(opacity)}"/>'
    )


def _arrow_right(x1: float, y: float, x2: float, *, color: str = MUTED) -> str:
    return (
        f'<line x1="{num(x1)}" y1="{num(y)}" x2="{num(x2 - 1.5)}" y2="{num(y)}" '
        f'stroke="{color}" stroke-width="1.6" stroke-linecap="round"/>'
        f'<path d="M{num(x2 - 6)} {num(y - 4.2)} L{num(x2 - 1)} {num(y)} L{num(x2 - 6)} {num(y + 4.2)}" '
        f'fill="none" stroke="{color}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'
    )


def _arrow_down(x: float, y1: float, y2: float, *, color: str = MUTED) -> str:
    return (
        f'<line x1="{num(x)}" y1="{num(y1)}" x2="{num(x)}" y2="{num(y2 - 1.5)}" '
        f'stroke="{color}" stroke-width="1.6" stroke-linecap="round"/>'
        f'<path d="M{num(x - 4.2)} {num(y2 - 6)} L{num(x)} {num(y2 - 1)} L{num(x + 4.2)} {num(y2 - 6)}" '
        f'fill="none" stroke="{color}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'
    )


# --- Upcello Satin Prism "U" App Emblem --------------------------------------

def _upcello_mark(x: float, y: float, size: float, grad_prefix: str = "um") -> tuple[str, str]:
    """Sculpted satin folded prism 'U' emblem matching the -ello family aesthetic."""
    rx = size * 0.225
    s = size / 68.0
    defs = (
        f'<linearGradient id="{grad_prefix}Bg" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0" stop-color="#1E2330"/><stop offset="1" stop-color="#0B0D12"/></linearGradient>'
        f'<radialGradient id="{grad_prefix}Glow" cx="0.28" cy="0.22" r="0.85">'
        f'<stop offset="0" stop-color="{PRISM}" stop-opacity="0.34"/>'
        f'<stop offset="0.6" stop-color="{GLACIER}" stop-opacity="0.10"/>'
        f'<stop offset="1" stop-color="{DEEP}" stop-opacity="0"/></radialGradient>'
        f'<linearGradient id="{grad_prefix}RibbonL" x1="0" y1="0" x2="0.4" y2="1">'
        f'<stop offset="0" stop-color="#F7F5F0"/><stop offset="0.55" stop-color="{PRISM}"/>'
        f'<stop offset="1" stop-color="#4A8F86"/></linearGradient>'
        f'<linearGradient id="{grad_prefix}RibbonR" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0" stop-color="#B7E7E0"/><stop offset="0.5" stop-color="{PRISM}"/>'
        f'<stop offset="1" stop-color="{GLACIER}"/></linearGradient>'
    )
    markup = (
        f'<rect x="{num(x)}" y="{num(y)}" width="{num(size)}" height="{num(size)}" rx="{num(rx)}" fill="url(#{grad_prefix}Bg)"/>'
        f'<rect x="{num(x)}" y="{num(y)}" width="{num(size)}" height="{num(size)}" rx="{num(rx)}" fill="url(#{grad_prefix}Glow)"/>'
        f'<g transform="translate({num(x)} {num(y)}) scale({num(s)})">'
        # Left satin arm of U curving into base
        f'<path d="M18 16 C18 14.2 19.4 13 21.2 13 L26.8 13 C28.6 13 30 14.2 30 16 L30 37.5 '
        f'C30 41.8 32.1 44.2 34.8 44.2 C37.5 44.2 39.2 42.2 39.2 38.2 L39.2 49.5 '
        f'C36.8 53.2 32.6 55 28.4 55 C21.8 55 18 49.4 18 40.6 Z" fill="url(#{grad_prefix}RibbonL)"/>'
        # Right folded prism arm rising higher (optical expansion cue)
        f'<path d="M38 14 C38 12.2 39.4 11 41.2 11 L46.8 11 C48.6 11 50 12.2 50 14 L50 40.6 '
        f'C50 49.6 44.2 55 34.4 55 C29.8 55 26.2 53.5 23.8 50.8 C27.8 51.6 38 49.4 38 38.4 Z" '
        f'fill="url(#{grad_prefix}RibbonR)" fill-opacity="0.94"/>'
        # Subtle prism highlight facet
        f'<path d="M41.2 11 L46.8 11 C48.6 11 50 12.2 50 14 L50 22 L38 28 L38 14 C38 12.2 39.4 11 41.2 11 Z" '
        f'fill="#FFFFFF" fill-opacity="0.16"/>'
        f'</g>'
        f'<rect x="{num(x + 0.5)}" y="{num(y + 0.5)}" width="{num(size - 1)}" height="{num(size - 1)}" '
        f'rx="{num(rx - 0.5)}" fill="none" stroke="#F7EBD1" stroke-opacity="0.20"/>'
    )
    return defs, markup


def app_icon_svg() -> str:
    defs, mark = _upcello_mark(4, 4, 120, grad_prefix="standalone")
    return svg(
        128,
        128,
        "Upcello emblem",
        "Sculpted satin prism U emblem in Brand.prism teal on an obsidian darkroom squircle.",
        [mark],
        defs,
    )


def _prism_stage_motif(x: float, y: float, w: float, h: float, *, compact: bool = False) -> tuple[str, str]:
    """Optical resolution expansion motif: coarse pixels -> crisp prism grid + loupe reticle."""
    cx = x + w / 2
    cy = y + h * (0.43 if compact else 0.44)
    defs = (
        f'<linearGradient id="prismSplit" x1="{num(x)}" y1="{num(y)}" x2="{num(x + w)}" y2="{num(y + h)}" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0" stop-color="{PRISM}"/><stop offset="0.55" stop-color="{GLACIER}"/>'
        f'<stop offset="1" stop-color="{LAVENDER}"/></linearGradient>'
        f'<radialGradient id="loupeGlow" cx="{num(cx + 18)}" cy="{num(cy)}" r="{num(96 if compact else 118)}" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0" stop-color="{PRISM}" stop-opacity="0.28"/>'
        f'<stop offset="0.6" stop-color="{GLACIER}" stop-opacity="0.10"/>'
        f'<stop offset="1" stop-color="{PRISM}" stop-opacity="0"/></radialGradient>'
    )
    parts = [
        f'<circle cx="{num(cx + 12)}" cy="{num(cy)}" r="{num(92 if compact else 112)}" fill="url(#loupeGlow)"/>'
    ]

    # Left half: coarse 4x4 low-res pixel mosaic (muted neutral darkroom tiles)
    grid_w = 196.0 if compact else 224.0
    grid_h = 112.0 if compact else 148.0
    gx = cx - grid_w / 2
    gy = cy - grid_h / 2
    split_x = gx + grid_w * 0.46

    # Coarse blocks on left side
    blk = 22.0 if compact else 26.0
    cols_l = int((split_x - gx) // blk)
    rows_l = int(grid_h // blk)
    shades_l = (0.14, 0.22, 0.18, 0.28, 0.16, 0.25)
    for r in range(rows_l):
        for c in range(cols_l):
            bx = gx + c * blk
            by = gy + r * blk
            op = shades_l[(r * 3 + c) % len(shades_l)]
            parts.append(
                f'<rect x="{num(bx + 1.5)}" y="{num(by + 1.5)}" width="{num(blk - 3)}" height="{num(blk - 3)}" '
                f'rx="3" fill="{SILVER}" fill-opacity="{num(op)}"/>'
            )

    # Right half: sharp high-res fine architectural / geometric prism lattice
    fine = blk / 2.0
    rx0 = split_x + 4
    cols_r = int((gx + grid_w - rx0) // fine)
    rows_r = int(grid_h // fine)
    for r in range(rows_r):
        for c in range(cols_r):
            bx = rx0 + c * fine
            by = gy + r * fine
            diag = (r + c) % 4 == 0
            col = PRISM if diag else (GLACIER if (r * 2 + c) % 3 == 0 else TEXT)
            op = 0.72 if diag else (0.28 if (r + c) % 2 == 0 else 0.14)
            parts.append(
                f'<rect x="{num(bx + 1)}" y="{num(by + 1)}" width="{num(fine - 2)}" height="{num(fine - 2)}" '
                f'rx="1.5" fill="{col}" fill-opacity="{num(op)}"/>'
            )

    # Outer stage image border + razor-sharp vertical split-curtain wipe handle
    parts.append(
        f'<rect x="{num(gx)}" y="{num(gy)}" width="{num(grid_w)}" height="{num(grid_h)}" rx="10" '
        f'fill="none" stroke="#F7EBD1" stroke-opacity="0.18"/>'
    )
    parts.append(
        f'<line x1="{num(split_x)}" y1="{num(gy - 8)}" x2="{num(split_x)}" y2="{num(gy + grid_h + 8)}" '
        f'stroke="{PRISM}" stroke-width="2" stroke-linecap="round"/>'
    )
    parts.append(f'<circle cx="{num(split_x)}" cy="{num(cy)}" r="11" fill="{CARD}" stroke="{PRISM}" stroke-width="2"/>')
    parts.append(
        f'<path d="M{num(split_x - 4)} {num(cy)} L{num(split_x - 1.5)} {num(cy - 2.6)} M{num(split_x - 4)} {num(cy)} L{num(split_x - 1.5)} {num(cy + 2.6)} '
        f'M{num(split_x + 4)} {num(cy)} L{num(split_x + 1.5)} {num(cy - 2.6)} M{num(split_x + 4)} {num(cy)} L{num(split_x + 1.5)} {num(cy + 2.6)}" '
        f'fill="none" stroke="{PRISM}" stroke-width="1.5" stroke-linecap="round"/>'
    )

    # Subtle darkroom corner tags
    parts.append(text(gx + 8, gy + grid_h + 22, "Bicubic LQ", size=11, fill=MUTED, weight=600))
    parts.append(text(gx + grid_w - 8, gy + grid_h + 22, "Metal 4.1 SR · 4×", size=11, fill=PRISM, weight=600, anchor="end"))
    return defs, "".join(parts)


# --- 1. Hero -----------------------------------------------------------------

TAGLINE = ("Private AI image super-resolution,", "built natively for Apple Silicon.")
HERO_COPY = (
    "Upscale photographs and artwork 1×, 2×, or 4× right on your Mac, iPhone, and iPad "
    "with Kandinsky-ImageSR-2.0 and a ground-up Metal 4.1 runtime. No cloud, no credits, no Python."
)


def hero() -> str:
    width, height = WIDE, 404
    defs, bg = card(
        width,
        height,
        glows=(
            (110, 40, 440, PRISM, 0.20),
            (720, 80, 340, GLACIER, 0.14),
            (760, 340, 300, LAVENDER, 0.12),
        ),
    )
    mark_defs, mark_svg = _upcello_mark(48, 36, 68, grad_prefix="hero")
    stage_defs, stage_svg = _prism_stage_motif(546, 36, 298, 332, compact=False)
    defs += mark_defs + stage_defs

    body = [
        bg,
        mark_svg,
        text(134, 88, "Upcello", size=54, weight=700, family=DISPLAY),
        # Honest early-development pill right beside wordmark
        f'<rect x="336" y="54" width="202" height="26" rx="13" fill="{GOLD}" fill-opacity="0.14" stroke="{GOLD}" stroke-opacity="0.45"/>',
        f'<circle cx="350" cy="67" r="3.6" fill="{GOLD}"/>',
        text(361, 71, "Early Dev · M4 macOS App Live", size=11.3, fill=GOLD, weight=600),
        text(48, 158, TAGLINE[0], size=29, weight=600, family=DISPLAY),
        text(48, 194, TAGLINE[1], size=29, weight=600, family=DISPLAY, fill=PRISM),
    ]
    copy_svg, after = paragraph(48, 228, HERO_COPY, size=15, width=468, leading=22)
    body.append(copy_svg)

    scales = (("×1 Enhance", LAVENDER), ("×2 Upscale", GLACIER), ("×4 Upscale", PRISM))
    px = 48.0
    for label, col in scales:
        p_svg, pw = pill(px, after + 24, label, col, size=13.5, height=34)
        body.append(p_svg)
        px += pw + 10

    # Right showcase stage
    body.append(_box(546, 36, 298, 332, stroke=PRISM, opacity=0.24, fill=DEEP, fill_opacity=0.62, radius=22))
    body.append(stage_svg)
    body.append(text(695, 348, "Kandinsky-ImageSR-2.0 · Metal 4.1", size=11.8, fill=MUTED, weight=600, anchor="middle"))

    return svg(
        width,
        height,
        "Upcello: private AI image super-resolution, built natively for Apple Silicon",
        "The Upcello satin prism U emblem and wordmark with Early Dev M2 Engine Live status badge, "
        "tagline, split-curtain super-resolution motif, and x1 Enhance, x2 Upscale, and x4 Upscale pills.",
        body,
        defs,
    )


def hero_narrow() -> str:
    width = NARROW
    mark_defs, mark_svg = _upcello_mark(96, 26, 52, grad_prefix="heron")
    body = [
        mark_svg,
        text(162, 66, "Upcello", size=40, weight=700, family=DISPLAY),
        f'<rect x="82" y="92" width="236" height="25" rx="12.5" fill="{GOLD}" fill-opacity="0.14" stroke="{GOLD}" stroke-opacity="0.45"/>',
        f'<circle cx="96" cy="104.5" r="3.4" fill="{GOLD}"/>',
        text(107, 108.5, "Early Dev · M4 macOS App Live", size=11.5, fill=GOLD, weight=600),
        text(width / 2, 148, "Private AI super-resolution,", size=24, weight=600, family=DISPLAY, anchor="middle"),
        text(width / 2, 178, "built for Apple Silicon.", size=24, weight=600, family=DISPLAY, fill=PRISM, anchor="middle"),
    ]
    copy_svg, after_copy = paragraph(width / 2, 208, HERO_COPY, size=14, width=344, leading=20.5, anchor="middle")
    body.append(copy_svg)

    stage_y = after_copy + 18
    stage_defs, stage_svg = _prism_stage_motif(28, stage_y, width - 56, 198, compact=True)
    body.append(_box(28, stage_y, width - 56, 198, stroke=PRISM, opacity=0.22, fill=DEEP, fill_opacity=0.60, radius=20))
    body.append(stage_svg)

    py = stage_y + 216
    pills_data = (("×1 Enhance", LAVENDER), ("×2 Upscale", GLACIER), ("×4 Upscale", PRISM))
    total_w = sum(text_width(l, 12.5, bold=True) + 34 for l, _ in pills_data) + 16
    sx = (width - total_w) / 2
    for label, col in pills_data:
        pw = text_width(label, 12.5, bold=True) + 34
        body.append(
            f'<rect x="{num(sx)}" y="{num(py)}" width="{num(pw)}" height="32" rx="16" '
            f'fill="{col}" fill-opacity="0.13" stroke="{col}" stroke-opacity="0.42"/>'
            f'<circle cx="{num(sx + 14)}" cy="{num(py + 16)}" r="3.6" fill="{col}"/>'
            + text(sx + 24, py + 20.5, label, size=12.5, fill=col, weight=600)
        )
        sx += pw + 8

    height = py + 52
    defs, bg = card(
        width,
        height,
        glows=(
            (60, 30, 280, PRISM, 0.20),
            (350, 260, 240, GLACIER, 0.14),
        ),
    )
    defs += mark_defs + stage_defs
    return svg(
        width,
        height,
        "Upcello: private AI image super-resolution for Apple Silicon",
        "Upcello emblem, Early Dev M2 Engine Live status, tagline, split-curtain super-resolution motif, and x1, x2, x4 pills.",
        [bg, *body],
        defs,
    )


# --- 2. Scales & Creativity Modes --------------------------------------------

MODE_CARDS = (
    ("x1", "×1 Enhance", LAVENDER, "Native-resolution restoration: remove compression noise and recover fine texture at 1024².", "9 baked steps · t = 0.005–0.118"),
    ("x2", "×2 Upscale", GLACIER, "Double width and height from 512² crops with seamless 25% Hann overlap blending.", "9 baked steps · t = 0.070–0.300"),
    ("x4", "×4 Upscale", PRISM, "Quadruple resolution up to 8192 × 8192 from 256² crops in a single deterministic step.", "9 baked steps · t = 0.170–0.380"),
    ("dial", "Creativity 0–8", GOLD, "Dial from Faithful (0) to Balanced (4) to Reimagined (8) with zero prompt engineering.", "26 pre-baked timesteps"),
)


def _mode_card(
    x: float,
    y: float,
    w: float,
    h: float,
    glyph: str,
    title: str,
    color: str,
    line: str,
    tag: str,
    *,
    compact: bool = False,
) -> str:
    parts = [
        f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" rx="18" fill="{RAISED}" '
        f'fill-opacity="0.74" stroke="{color}" stroke-opacity="0.34"/>',
        f'<rect x="{num(x + 22)}" y="{num(y)}" width="{num(w - 44)}" height="3" rx="1.5" fill="{color}"/>',
    ]
    if compact:
        parts.append(icon_tile(glyph, x + 18, y + 18, color=color, size=42))
        parts.append(text(x + 74, y + 39, title, size=18.5, weight=600, family=DISPLAY))
        parts.append(text(x + 74, y + 58, tag, size=11.8, fill=color, weight=600))
        markup, _ = paragraph(x + 18, y + 86, line, size=13.5, width=w - 36, leading=19.5)
        parts.append(markup)
    else:
        parts.append(icon_tile(glyph, x + 18, y + 22, color=color, size=44))
        parts.append(text(x + 18, y + 94, title, size=19, weight=600, family=DISPLAY))
        markup, _ = paragraph(x + 18, y + 122, line, size=13.2, width=w - 36, leading=19)
        parts.append(markup)
        parts.append(text(x + 18, y + h - 18, tag, size=11.5, fill=color, weight=600))
    return "".join(parts)


def modes() -> str:
    width, height = WIDE, 294
    defs, bg = card(width, height, glows=((160, 0, 380, PRISM, 0.09), (720, 294, 380, GOLD, 0.08)))
    body = [bg]
    margin, gap = 24.0, 12.0
    w = (width - margin * 2 - gap * 3) / 4
    for idx, (glyph, title, color, line, tag) in enumerate(MODE_CARDS):
        body.append(_mode_card(margin + idx * (w + gap), 24, w, 246, glyph, title, color, line, tag))
    return svg(
        width,
        height,
        "Three scales and a Creativity dial, one deterministic 1-step model",
        "x1 Enhance, x2 Upscale, x4 Upscale, and Creativity 0 to 8 across 26 pre-baked timesteps.",
        body,
        defs,
    )


def modes_narrow() -> str:
    width, card_h, gap, margin = NARROW, 140.0, 14.0, 22.0
    height = margin * 2 + card_h * 4 + gap * 3
    defs, bg = card(width, height)
    body = [bg]
    for idx, (glyph, title, color, line, tag) in enumerate(MODE_CARDS):
        body.append(
            _mode_card(
                margin,
                margin + idx * (card_h + gap),
                width - margin * 2,
                card_h,
                glyph,
                title,
                color,
                line,
                tag,
                compact=True,
            )
        )
    return svg(width, height, "Three scales and a Creativity dial", "x1 Enhance, x2 Upscale, x4 Upscale, Creativity 0 to 8.", body, defs)


# --- 3. Capabilities Grid (Honest Live vs Planned badges) --------------------

FEATURES = (
    ("metal4", "Metal 4.1 engine", "DiT + VAE live today", PRISM, "LIVE"),
    ("tiling", "8K Hann tiling", "≤ 128 MiB blend ring", GLACIER, "LIVE"),
    ("color", "Color & HDR I/O", "ProRAW, 16-bit, Gain Map", PRISM, "LIVE"),
    ("terminal", "upcello CLI", "upscale, preview, models", GLACIER, "LIVE"),
    ("spark", "Batch & MCP", "Watch folders & agents", PRISM, "LIVE"),
    ("loupe", "120 Hz Darkroom", "Wipe, loupe & GatedGlass", PRISM, "LIVE"),
    ("phone", "iOS 27 Studio", "512 MiB heap & GPU BG", GOLD, "M5"),
    ("lock", "100% local-first", "Zero cloud, zero telemetry", PRISM, "ALWAYS"),
)


def _feature_tile(
    x: float, y: float, w: float, h: float, glyph: str, title: str, line: str, color: str, badge: str
) -> str:
    bw = text_width(badge, 9.5, bold=True) + 14
    badge_col = PRISM if badge in ("LIVE", "ALWAYS") else (GOLD if badge in ("M3", "M4") else LAVENDER)
    return (
        f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" rx="16" fill="{RAISED}" '
        f'fill-opacity="0.65" stroke="#F7EBD1" stroke-opacity="0.08"/>'
        + icon_tile(glyph, x + 16, y + 16, color=color, size=38)
        + f'<rect x="{num(x + w - 14 - bw)}" y="{num(y + 18)}" width="{num(bw)}" height="19" rx="9.5" '
        f'fill="{badge_col}" fill-opacity="0.16" stroke="{badge_col}" stroke-opacity="0.45"/>'
        + text(x + w - 14 - bw / 2, y + 30.8, badge, size=9.5, fill=badge_col, weight=700, anchor="middle")
        + text(x + 16, y + 80, title, size=15, weight=600, family=DISPLAY)
        + text(x + 16, y + 101, line, size=12, fill=MUTED)
    )


def features(columns: int = 4) -> str:
    width = WIDE if columns == 4 else NARROW
    margin, gap, h = (24.0, 14.0, 122.0) if columns == 4 else (20.0, 12.0, 122.0)
    rows = -(-len(FEATURES) // columns)
    w = (width - margin * 2 - gap * (columns - 1)) / columns
    height = margin * 2 + rows * h + (rows - 1) * gap
    defs, bg = card(width, height, glows=((width * 0.2, 0, width * 0.65, PRISM, 0.08),))
    body = [bg]
    for idx, (glyph, title, line, color, badge) in enumerate(FEATURES):
        row, col = divmod(idx, columns)
        body.append(_feature_tile(margin + col * (w + gap), margin + row * (h + gap), w, h, glyph, title, line, color, badge))
    return svg(
        width,
        height,
        "Built for local super-resolution: live engine today, native apps next",
        "Eight capability tiles clearly labeled LIVE (Metal 4.1 engine, 8K Hann tiling, Color & HDR I/O, upcello CLI) "
        "and upcoming milestones M3 to M5 (Batch & MCP, 120 Hz Darkroom, iOS 27 Studio).",
        body,
        defs,
    )


# --- 4. Headline Performance (Measured on Live Apple M6) ---------------------

def _stat(
    x: float, y: float, value: str, label: str, note: str, color: str, *, room: float, largest: float = 44
) -> str:
    size = min(largest, room / max(text_width(value, 1, bold=True), 0.01))
    return (
        text(x, y, value, size=size, weight=700, family=DISPLAY, fill=color, spacing=-0.5)
        + text(x, y + 32, label, size=15, weight=600)
        + text(x, y + 54, note, size=12, fill=MUTED)
    )


def performance(measured: Measured, *, narrow: bool = False) -> str:
    studio = measured.tiers[1]
    stats = (
        (f"{studio.total_ms / 1000.0:.2f} s", "per 1024² full tile", f"Studio W8A8 · {studio.tflops:.2f} eff. TFLOPS", PRISM),
        (f"{measured.warm_pso_ms} ms", "warm MTL4Archive PSOs", f"81× faster than cold ({measured.cold_pso_ms} ms)", GOLD),
        (f"{measured.vae_dec_psnr_db:.2f} dB", "Metal VAE Decoder PSNR", "0.000000 seam diff on 512 MiB heap", GLACIER),
    )
    header = (
        f"{measured.hardware.upper()} · RELEASE"
        if narrow
        else f"{measured.hardware} · {measured.os_version} · {measured.xcode_version} · RELEASE"
    )
    source = (
        "M2 exit gate · 56.28 TFLOPs/tile · MTL_DEBUG_LAYER=1: 0 errors"
        if narrow
        else "M2 exit gate (benchmarks/HISTORY.md) · 56.279 TFLOPs per 1024×1024 tile · MTL_DEBUG_LAYER=1: 0 validation errors"
    )
    if narrow:
        width, height = NARROW, 520
        defs, bg = card(width, height, glows=((0, 0, 320, PRISM, 0.12), (400, 520, 280, GOLD, 0.10)))
        body = [bg, text(24, 40, header, size=10.8, fill=MUTED, weight=600, spacing=0.9)]
        for idx, (val, label, note, color) in enumerate(stats):
            y = 114 + idx * 126
            if idx:
                body.append(f'<rect x="24" y="{num(y - 50)}" width="{num(width - 48)}" height="1" fill="{FIELD}"/>')
            body.append(_stat(24, y, val, label, note, color, room=width - 48, largest=42))
        foot_svg, _ = paragraph(24, height - 44, source, size=11, width=width - 48, leading=16, fill=MUTED)
        body.append(foot_svg)
    else:
        width, height = WIDE, 272
        defs, bg = card(width, height, glows=((80, 0, 420, PRISM, 0.12), (820, 272, 360, GOLD, 0.10)))
        body = [bg, text(34, 48, header.upper(), size=11.8, fill=MUTED, weight=600, spacing=1.2)]
        col_w = (width - 68) / 3
        for idx, (val, label, note, color) in enumerate(stats):
            x = 34 + idx * col_w
            if idx:
                body.append(f'<rect x="{num(x - 16)}" y="92" width="1" height="106" fill="{FIELD}"/>')
            body.append(_stat(x, 128, val, label, note, color, room=col_w - 28, largest=44))
        body.append(text(34, height - 26, source, size=11.5, fill=MUTED))
    return svg(
        width,
        height,
        "Measured Apple M6 Metal 4.1 performance",
        f"On {measured.hardware}: {studio.total_ms / 1000.0:.2f} s per 1024x1024 tile, {measured.warm_pso_ms} ms warm MTL4Archive PSO load, "
        f"and {measured.vae_dec_psnr_db:.2f} dB standalone Metal VAE Decoder PSNR with 0.000000 strip seam diff.",
        body,
        defs,
    )


# --- 5. Stacked Stage Latency Chart Across All 3 Tiers -----------------------

def tiers_chart(measured: Measured, *, narrow: bool = False) -> str:
    width = NARROW if narrow else WIDE
    height = 416 if narrow else 348
    margin = 22.0 if narrow else 34.0
    defs, bg = card(width, height, glows=((width * 0.85, 0, 360, PRISM, 0.09),))
    body = [bg]

    title_str = "End-to-end 1024² tile latency by tier"
    sub_str = (
        "Apple M6 Release (seconds, lower is faster)"
        if narrow
        else "Mean GPU seconds per 1024 × 1024 tile on Apple M6 (Release, 2-run average, lower is faster)"
    )
    body.append(text(margin, 42, title_str, size=17.5 if narrow else 20, weight=600, family=DISPLAY))
    body.append(text(margin, 63, sub_str, size=11.8 if narrow else 13.2, fill=MUTED))

    # Inline stage legend (VAE Enc / 50-Blk DiT / VAE Dec)
    ly = 90.0
    leg_items = (("VAE Encode", GLACIER), ("50-Block DiT", PRISM), ("VAE Decode", GOLD))
    lx = margin
    for lab, col in leg_items:
        body.append(f'<rect x="{num(lx)}" y="{num(ly - 9)}" width="11" height="11" rx="3" fill="{col}"/>')
        body.append(text(lx + 16, ly, lab, size=11.2, fill=SECONDARY, weight=600))
        lx += text_width(lab, 11.2, bold=True) + (30 if narrow else 36)

    x0 = margin + (84.0 if narrow else 132.0)
    x1 = width - margin - (82.0 if narrow else 300.0)
    max_s = 9.0

    def x_for(sec: float) -> float:
        return x0 + (sec / max_s) * (x1 - x0)

    top = 122.0 if narrow else 120.0
    row_step = 76.0 if narrow else 56.0
    bar_h = 26.0
    bottom = top + (len(measured.tiers) - 1) * row_step + bar_h + 12.0

    for tick in (0, 3, 6, 9):
        tx = x_for(float(tick))
        body.append(f'<line x1="{num(tx)}" y1="{num(top - 6)}" x2="{num(tx)}" y2="{num(bottom)}" stroke="{FIELD}" stroke-width="1"/>')
        body.append(text(tx, bottom + 18, f"{tick}s", size=11, fill=MUTED, anchor="middle"))

    col_val_x = x1 + (10.0 if narrow else 16.0)
    col_badge_x = col_val_x + (48.0 if narrow else 66.0)
    badge_w = 56.0 if narrow else 70.0

    for idx, t in enumerate(measured.tiers):
        y = top + idx * row_step
        enc_s = t.enc_ms / 1000.0
        dit_s = t.dit_ms / 1000.0
        dec_s = t.dec_ms / 1000.0
        tot_s = t.total_ms / 1000.0

        body.append(f'<circle cx="{num(margin + 6)}" cy="{num(y + bar_h / 2)}" r="4.5" fill="{t.color}"/>')
        body.append(text(margin + 18, y + bar_h / 2 + 4.5, t.name, size=13 if narrow else 14.5, weight=600))
        sub_row = f"{t.disk_gb} · {t.heap_mib}M" if narrow else f"{t.disk_gb} · {t.heap_mib} MiB heap"
        body.append(text(margin + 18, y + bar_h + 14, sub_row, size=10.5, fill=MUTED))

        # Full-scale track
        body.append(
            f'<rect x="{num(x0)}" y="{num(y)}" width="{num(x1 - x0)}" height="{num(bar_h)}" rx="6" '
            f'fill="{DEEP}" fill-opacity="0.74" stroke="#F7EBD1" stroke-opacity="0.06"/>'
        )
        # Stacked segments: Enc | DiT | Dec
        w_enc = max(3.0, x_for(enc_s) - x0)
        w_dit = max(3.0, x_for(enc_s + dit_s) - x_for(enc_s))
        w_dec = max(3.0, x_for(tot_s) - x_for(enc_s + dit_s))
        body.append(f'<rect x="{num(x0)}" y="{num(y)}" width="{num(w_enc)}" height="{num(bar_h)}" rx="5" fill="{GLACIER}"/>')
        body.append(f'<rect x="{num(x0 + w_enc)}" y="{num(y)}" width="{num(w_dit)}" height="{num(bar_h)}" fill="{PRISM}"/>')
        body.append(f'<rect x="{num(x0 + w_enc + w_dit)}" y="{num(y)}" width="{num(w_dec)}" height="{num(bar_h)}" rx="5" fill="{GOLD}"/>')
        # Clean crisp inner junctions
        body.append(f'<rect x="{num(x0 + w_enc - 1)}" y="{num(y)}" width="2" height="{num(bar_h)}" fill="{DEEP}" fill-opacity="0.55"/>')
        body.append(f'<rect x="{num(x0 + w_enc + w_dit - 1)}" y="{num(y)}" width="2" height="{num(bar_h)}" fill="{DEEP}" fill-opacity="0.55"/>')

        body.append(text(col_val_x, y + bar_h / 2 + 4.5, f"{tot_s:.2f} s", size=12.5 if narrow else 13.2, weight=700))
        if narrow:
            body.append(text(col_val_x, y + bar_h + 14, f"{t.psnr_db:.1f} dB", size=10.5, fill=t.color, weight=600))
        else:
            body.append(
                f'<rect x="{num(col_badge_x)}" y="{num(y + 3)}" width="{num(badge_w)}" height="{num(bar_h - 6)}" rx="10" '
                f'fill="{t.color}" fill-opacity="0.16" stroke="{t.color}" stroke-opacity="0.42"/>'
            )
            body.append(
                text(col_badge_x + badge_w / 2, y + bar_h / 2 + 4, f"{t.psnr_db:.2f} dB", size=11, weight=700, fill=t.color, anchor="middle")
            )
            body.append(
                text(col_badge_x + badge_w + 10, y + bar_h / 2 + 4.5, f"SSIM {t.ssim:.3f} · {t.note}", size=11.2, fill=MUTED)
            )

    footer = (
        "upcello bench --runs 2 · vs PyTorch BF16 golden"
        if narrow
        else "Measured via upcello bench --runs 2 on Apple M6 (16 GB) · E2E PSNR/SSIM vs PyTorch BF16 golden (golden_tile_arch_x4_c4)"
    )
    body.append(text(width - margin, height - 18, footer, size=10.8, fill=MUTED, anchor="end"))
    return svg(
        width,
        height,
        "End-to-end 1024x1024 tile latency by model tier on Apple M6",
        "Stacked bar chart of VAE Encode, 50-Block DiT, and VAE Decode GPU latency on Apple M6: "
        "Compact 5.66 s (36.13 dB), Studio 5.60 s (44.08 dB), Reference 8.30 s (48.42 dB).",
        body,
        defs,
    )


# --- 6. Architecture Diagram -------------------------------------------------

def architecture(*, narrow: bool = False) -> str:
    if narrow:
        width = NARROW
        height = 556
        defs, bg = card(width, height, glows=((60, 40, 280, PRISM, 0.10), (340, 500, 260, GLACIER, 0.08)))
        body = [
            bg,
            text(22, 38, "Ground-up Metal 4.1 architecture", size=17.5, weight=600, family=DISPLAY),
            text(22, 57, "Single Swift 6 actor · Zero Python · Zero private APIs", size=11.5, fill=MUTED),
        ]
        stages = (
            ("UpcelloImageIO & TileGridPlanner", "EXIF upright · ICC/P3 · Alpha · ISO 21496-1 Gain Map", SILVER),
            ("K7 · Keys Bicubic (a = −0.75)", "LQ crop → 1024² FP32 directly in GPU tile buffer", GLACIER),
            ("K6 · FLUX.1 VAE Encoder (BF16)", "MPP Conv2D 19.34 TFLOPS · D=512 FlashAttn · 0.3611", PRISM),
            ("K1–K5 · 50-Block DiT + 1-Step Flow", "SmoothQuant W8A8 / FWHT-128 W4A8 / BF16 · 26 steps", GOLD),
            ("K6 · Strip-Tiled VAE Decoder (BF16)", "512 MiB iOS / 768 MiB Mac · 0.000000 seam diff", PRISM),
            ("K7 · Periodic Hann Ring (≤ 128 MiB)", "Row-streaming FP32 blend → 8/16-bit ICC/HDR export", GLACIER),
        )
        sy = 76.0
        for idx, (st_title, st_sub, col) in enumerate(stages):
            body.append(_box(22, sy, width - 44, 54, stroke=col, opacity=0.32, fill=RAISED, fill_opacity=0.76, radius=13))
            body.append(text(36, sy + 23, st_title, size=13, weight=600, family=DISPLAY, fill=col))
            body.append(text(36, sy + 41, st_sub, size=11, fill=SECONDARY))
            if idx < len(stages) - 1:
                body.append(_arrow_down(width / 2, sy + 54, sy + 68, color=MUTED))
            sy += 68.0

        # Bottom memory rail
        body.append(_box(22, sy + 4, width - 44, 52, stroke=LAVENDER, opacity=0.30, fill=DEEP, fill_opacity=0.72, radius=13))
        body.append(text(width / 2, sy + 25, "UPCM v1 zero-copy mmap · MTL4Archive (2.2 ms)", size=11.8, fill=LAVENDER, weight=600, anchor="middle"))
        body.append(text(width / 2, sy + 43, "Unified placement MTLHeap: 512 MiB (iOS) / 768 MiB (Mac)", size=11, fill=MUTED, anchor="middle"))
        return svg(width, height, "Upcello Metal 4.1 architecture", "End-to-end Metal 4.1 super-resolution pipeline.", body, defs)

    width, height = WIDE, 362
    defs, bg = card(width, height, glows=((140, 40, 380, PRISM, 0.10), (740, 320, 340, GLACIER, 0.08)))
    body = [
        bg,
        text(32, 42, "Ground-up Metal 4.1 inference architecture", size=19.5, weight=600, family=DISPLAY),
        text(32, 62, "One Swift 6 actor (UpcelloInferenceEngine) serves CLI, macOS 27 Studio, and iOS 27 Pocket Studio in-process", size=12.5, fill=MUTED),
    ]

    # Top row: 4 pipeline stages left-to-right
    y1 = 84.0
    bw, bh, gap = 188.0, 96.0, 22.0
    row1 = (
        ("1 · ImageIO + K7", "Keys Bicubic Tile", "EXIF upright, ICC/P3,\nalpha & Gain Map kept;\na = −0.75 → 1024²", GLACIER),
        ("2 · K6 VAE Encode", "FLUX.1 BF16", "MPP Conv2D (19.3T),\nChan GroupNorm, D=512\nFlashAttn → 128²×16", PRISM),
        ("3 · K1–K5 DiT", "50 Blocks · 1-NFE", "W8A8 / FWHT-W4A8 /\nBF16, 3D RoPE, 26 baked\ntimesteps → 1-step flow", GOLD),
        ("4 · K6 + K7 Blend", "Strip VAE + Hann", "512 MiB strip decode\n(0.000000 seam diff) +\n≤ 128 MiB FP32 ring", PRISM),
    )
    x = 32.0
    for idx, (tag, head, desc, col) in enumerate(row1):
        body.append(_box(x, y1, bw, bh, stroke=col, opacity=0.36, fill=RAISED, fill_opacity=0.76, radius=15))
        body.append(text(x + 14, y1 + 21, tag, size=10.8, fill=col, weight=700, spacing=0.4))
        body.append(text(x + 14, y1 + 41, head, size=14.5, weight=600, family=DISPLAY))
        for li, line in enumerate(desc.split("\n")):
            body.append(text(x + 14, y1 + 60 + li * 14.5, line, size=11, fill=SECONDARY))
        if idx < 3:
            body.append(_arrow_right(x + bw + 3, y1 + bh / 2, x + bw + gap - 3, color=MUTED))
        x += bw + gap

    # Bottom backing substrate: 3 architectural pillars inside deep rail
    y2 = 210.0
    body.append(_box(32, y2, width - 64, 122, stroke=PRISM, opacity=0.22, fill=DEEP, fill_opacity=0.66, radius=18))
    body.append(text(48, y2 + 25, "SHARED METAL 4.1 SUBSTRATE  ·  APPLE10+ GPU NEURAL ACCELERATORS (M5 / A19 PRO+)", size=11, fill=MUTED, weight=700, spacing=0.9))

    pillars = (
        ("Zero-Copy UPCM v1 Weights", "16 KiB page-aligned mmap zero-copy\nExact INT4 slices · 16 MiB SHA-256", LAVENDER),
        ("Unified Placement MTLHeap", "512 MiB (iOS) or 768 MiB (Mac)\nDiT + VAE aliased · Dispatch|Blit", PRISM),
        ("MTL4Archive PSO Disk Cache", "34 MSL 4.1 PSOs harvested to disk\nWarm 2.2–3.2 ms (81×) · no backup", GOLD),
    )
    pw = (width - 64 - 32 - 24) / 3
    px = 48.0
    for head, desc, col in pillars:
        body.append(_box(px, y2 + 40, pw, 68, stroke=col, opacity=0.28, fill=RAISED, fill_opacity=0.64, radius=12))
        body.append(text(px + 12, y2 + 61, head, size=12.8, fill=col, weight=600, family=DISPLAY))
        for li, line in enumerate(desc.split("\n")):
            body.append(text(px + 12, y2 + 79 + li * 15, line, size=10.6, fill=SECONDARY))
        px += pw + 12

    return svg(
        width,
        height,
        "Upcello ground-up Metal 4.1 architecture",
        "Four-stage Metal 4.1 pipeline (ImageIO + Keys Bicubic, FLUX.1 VAE Encode, 50-Block DiT + 1-Step Flow, "
        "Strip-Tiled VAE Decode + Hann Ring) backed by zero-copy UPCM v1 mmap, 512/768 MiB placement MTLHeap, and MTL4Archive PSO cache.",
        body,
        defs,
    )


# --- 7. By The Numbers -------------------------------------------------------

NUMBERS = (
    ("56.3T", "FLOPs per 1024² tile", "DiT 40.9T + VAE 15.4T", PRISM),
    ("2.2 ms", "warm PSO load", "34 Metal 4.1 kernels cached", GOLD),
    ("512 MiB", "iOS activation heap", "0.000000 strip seam diff", GLACIER),
    ("−2.32 GB", "offline AdaLN pre-bake", "26 timesteps, 0.0 error", LAVENDER),
    ("19.3T", "BF16 MPP Conv2D", "Measured on live Apple M6", PRISM),
    ("0", "Python at runtime", "Swift 6 + MSL 4.1 native", GOLD),
)


def numbers(*, narrow: bool = False) -> str:
    cols = 2 if narrow else 3
    width = NARROW if narrow else WIDE
    margin, gap, h = (20.0, 12.0, 106.0) if narrow else (24.0, 14.0, 114.0)
    rows = -(-len(NUMBERS) // cols)
    w = (width - margin * 2 - gap * (cols - 1)) / cols
    height = margin * 2 + rows * h + (rows - 1) * gap
    defs, bg = card(width, height, glows=((width * 0.85, height, 340, PRISM, 0.10),))
    body = [bg]
    for idx, (val, label, note, col) in enumerate(NUMBERS):
        row, col_i = divmod(idx, cols)
        x = margin + col_i * (w + gap)
        y = margin + row * (h + gap)
        body.append(_box(x, y, w, h, stroke=col, opacity=0.22, fill=RAISED, fill_opacity=0.68, radius=16))
        body.append(text(x + 16, y + (42 if narrow else 46), val, size=27 if narrow else 32, weight=700, family=DISPLAY, fill=col, spacing=-0.5))
        body.append(text(x + 16, y + (68 if narrow else 74), label, size=13 if narrow else 14, weight=600))
        body.append(text(x + 16, y + (88 if narrow else 95), note, size=11 if narrow else 11.8, fill=MUTED))
    return svg(
        width,
        height,
        "Upcello engineering by the numbers",
        "56.3 TFLOPs per tile, 2.2 ms warm PSO load, 512 MiB iOS heap with 0.000000 seam diff, "
        "minus 2.32 GB offline pre-baking, 19.3 TFLOPS BF16 Conv2D, and zero Python at runtime.",
        body,
        defs,
    )


# --- 8. Honest Early-Development Roadmap Progress Card -----------------------

MILESTONES = (
    ("M0", "Foundation", "Repo, XcodeGen, Metal 4.1 smoke", "DONE", PRISM),
    ("M1", "Model Packer", "3 UPCM v1 tiers live on HF Hub", "DONE", PRISM),
    ("M2", "Metal 4.1 Engine", "DiT + VAE + K7 + PSO cache", "DONE", PRISM),
    ("M3", "Core & CLI/MCP", "ModelStore, ProRAW, batch, MCP", "DONE", PRISM),
    ("M4", "macOS Studio", "120 Hz Darkroom, Watch, AppIcon", "DONE", PRISM),
    ("M5", "iOS / iPadOS", "iPhone 17 Pro, BG GPU, Share Ext", "NEXT", GOLD),
    ("M6", "v1.0 Launch", "Notarized DMG, App Store release", "PLANNED", SILVER),
)


def roadmap(*, narrow: bool = False) -> str:
    if narrow:
        width = NARROW
        margin = 20.0
        row_h = 46.0
        gap = 8.0
        height = 96 + len(MILESTONES) * (row_h + gap) + 18
        defs, bg = card(width, height, glows=((40, 30, 260, PRISM, 0.10), (340, 260, 220, GOLD, 0.09)))
        body = [
            bg,
            text(margin, 38, "Development roadmap (M0 → M6)", size=17.5, weight=600, family=DISPLAY),
            text(margin, 57, "M0–M4 verified on Apple M6 · iOS 27 Studio next", size=11.5, fill=MUTED),
        ]
        y = 78.0
        for code, name, desc, status, col in MILESTONES:
            body.append(_box(margin, y, width - margin * 2, row_h, stroke=col, opacity=0.30 if status != "PLANNED" else 0.14, fill=RAISED, fill_opacity=0.72, radius=12))
            body.append(text(margin + 12, y + 20, f"{code} · {name}", size=12.8, weight=700, family=DISPLAY, fill=col if status != "PLANNED" else TEXT))
            body.append(text(margin + 12, y + 36, desc, size=10.8, fill=MUTED))
            bw = text_width(status, 9.5, bold=True) + 14
            body.append(
                f'<rect x="{num(width - margin - 10 - bw)}" y="{num(y + 13)}" width="{num(bw)}" height="20" rx="10" '
                f'fill="{col}" fill-opacity="0.16" stroke="{col}" stroke-opacity="0.45"/>'
            )
            body.append(text(width - margin - 10 - bw / 2, y + 26.2, status, size=9.5, fill=col, weight=700, anchor="middle"))
            y += row_h + gap
        return svg(width, height, "Upcello development roadmap M0 to M6", "M0, M1, and M2 complete; M3 next; M4 through M6 planned.", body, defs)

    width, height = WIDE, 214
    defs, bg = card(width, height, glows=((140, 20, 360, PRISM, 0.10), (480, 200, 300, GOLD, 0.08)))
    body = [
        bg,
        text(32, 40, "Development status — early build (M4 macOS Studio Workstation complete)", size=18.5, weight=600, family=DISPLAY),
        text(32, 60, "Engine, HF Hub models, CLI & MCP, and 120 Hz macOS 27 Darkroom app are live; iOS/iPadOS 27 Studio next", size=12.2, fill=MUTED),
    ]
    margin, gap = 32.0, 9.0
    cw = (width - margin * 2 - gap * (len(MILESTONES) - 1)) / len(MILESTONES)
    y = 80.0
    ch = 108.0
    for idx, (code, name, desc, status, col) in enumerate(MILESTONES):
        x = margin + idx * (cw + gap)
        active = status != "PLANNED"
        body.append(_box(x, y, cw, ch, stroke=col, opacity=0.40 if active else 0.14, fill=RAISED, fill_opacity=0.76 if active else 0.45, radius=13))
        if active:
            body.append(f'<rect x="{num(x + 12)}" y="{num(y)}" width="{num(cw - 24)}" height="3" rx="1.5" fill="{col}"/>')
        body.append(text(x + 10, y + 24, code, size=12, weight=700, family=MONO, fill=col))
        bw = text_width(status, 8.8, bold=True) + 12
        body.append(
            f'<rect x="{num(x + cw - 8 - bw)}" y="{num(y + 11)}" width="{num(bw)}" height="17" rx="8.5" '
            f'fill="{col}" fill-opacity="0.16" stroke="{col}" stroke-opacity="0.45"/>'
        )
        body.append(text(x + cw - 8 - bw / 2, y + 22.5, status, size=8.8, fill=col, weight=700, anchor="middle"))
        body.append(text(x + 10, y + 48, name, size=12.2, weight=600, family=DISPLAY, fill=TEXT if active else SECONDARY))
        p_svg, _ = paragraph(x + 10, y + 66, desc, size=10.3, width=cw - 20, leading=14, fill=SECONDARY if active else MUTED)
        body.append(p_svg)

    return svg(
        width,
        height,
        "Upcello development roadmap M0 to M6",
        "Seven milestone cards: M0 Foundation, M1 Model Packer, and M2 Metal 4.1 Engine are DONE; M3 Core and CLI/MCP is NEXT; M4 macOS Studio, M5 iOS/iPadOS, and M6 v1.0 Launch are PLANNED.",
        body,
        defs,
    )


# --- 9. 40x40 Highlight Icons ------------------------------------------------

HIGHLIGHT_ICONS = (
    ("metal4", PRISM),
    ("prebake", LAVENDER),
    ("heap", GLACIER),
    ("tiling", GOLD),
    ("color", PRISM),
    ("proof", GLACIER),
)


def highlight_icon(name: str, color: str) -> str:
    body = [icon_tile(name, 0, 0, color=color, size=40)]
    return svg(40, 40, f"{name} icon", f"Upcello {name} highlight icon.", body)


def render(measured: Measured) -> dict[str, str]:
    out: dict[str, str] = {
        "icon.svg": app_icon_svg(),
        "hero.svg": hero(),
        "hero-narrow.svg": hero_narrow(),
        "modes.svg": modes(),
        "modes-narrow.svg": modes_narrow(),
        "features.svg": features(columns=4),
        "features-narrow.svg": features(columns=2),
        "performance.svg": performance(measured, narrow=False),
        "performance-narrow.svg": performance(measured, narrow=True),
        "tiers-by-model.svg": tiers_chart(measured, narrow=False),
        "tiers-by-model-narrow.svg": tiers_chart(measured, narrow=True),
        "architecture.svg": architecture(narrow=False),
        "architecture-narrow.svg": architecture(narrow=True),
        "numbers.svg": numbers(narrow=False),
        "numbers-narrow.svg": numbers(narrow=True),
        "roadmap.svg": roadmap(narrow=False),
        "roadmap-narrow.svg": roadmap(narrow=True),
    }
    for name, color in HIGHLIGHT_ICONS:
        out[f"icons/{name}.svg"] = highlight_icon(name, color)
    return out
