#!/usr/bin/env python3
"""Generate every Upcello README graphic as deterministic, branded SVG.

Writes docs/readme/ (paired wide 880 px and narrow 400 px SVGs, emblem, and
40x40 highlight icons) from scripts/lib/readme_art.py. Python stdlib only;
output is byte-deterministic so `--check` fails closed if any committed SVG is stale.

Usage:
  python3 scripts/generate_readme_art.py            # rebuild docs/readme/
  python3 scripts/generate_readme_art.py --check    # verify committed SVGs match
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "docs" / "readme"

if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from lib import readme_art as art  # noqa: E402

# Source of truth: benchmarks/HISTORY.md (v1.0.0 Apple M6, macOS 27.2.1, Xcode 27.2, Release)
MEASURED = art.Measured(
    hardware="Apple M6 · 16 GB",
    os_version="macOS 27.2.1",
    xcode_version="Xcode 27.2",
    warm_pso_ms="2.2",
    cold_pso_ms="258.9",
    warm_init_ms="5.0",
    vae_dec_psnr_db=63.89,
    vae_dec_ssim=0.99981,
    conv2d_tflops=19.34,
    tiers=(
        art.TierRow(
            key="compact",
            name="Compact",
            disk_gb="3.05 GB",
            heap_mib=512,
            enc_ms=997.98,
            dit_ms=2424.18,
            dec_ms=1750.70,
            total_ms=5172.85,
            tflops=10.88,
            psnr_db=36.14,
            ssim=0.96974,
            color=art.GLACIER,
            note="512M strip",
        ),
        art.TierRow(
            key="studio",
            name="Studio",
            disk_gb="4.20 GB",
            heap_mib=768,
            enc_ms=715.78,
            dit_ms=2291.54,
            dec_ms=1706.48,
            total_ms=4713.79,
            tflops=11.94,
            psnr_db=43.90,
            ssim=0.99296,
            color=art.PRISM,
            note="Default W8A8",
        ),
        art.TierRow(
            key="reference",
            name="Reference",
            disk_gb="8.13 GB",
            heap_mib=768,
            enc_ms=772.63,
            dit_ms=4831.86,
            dec_ms=1596.95,
            total_ms=7201.43,
            tflops=7.81,
            psnr_db=48.15,
            ssim=0.99597,
            color=art.LAVENDER,
            note="BF16 lossless",
        ),
    ),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if committed README SVGs are stale")
    args = parser.parse_args()

    rendered = art.render(MEASURED, ROOT)
    icon_src = ROOT / "Sources" / "Resources" / "Assets.xcassets" / "AppIcon.appiconset" / "AppIcon-macOS-256x256@1x.png"
    icon_dst = OUTPUT_DIR / "icon.png"
    on_disk = (
        {path.relative_to(OUTPUT_DIR).as_posix() for path in OUTPUT_DIR.rglob("*.svg")}
        if OUTPUT_DIR.exists()
        else set()
    )

    if args.check:
        stale = [
            name
            for name, content in rendered.items()
            if not (OUTPUT_DIR / name).is_file()
            or (OUTPUT_DIR / name).read_text(encoding="utf-8") != content
        ]
        stale += [f"{name} (extra file)" for name in sorted(on_disk - set(rendered))]
        if not icon_dst.is_file() or icon_dst.read_bytes() != icon_src.read_bytes():
            stale.append("icon.png")
        if stale:
            print(f"error: README SVGs are stale: {', '.join(sorted(stale))}", file=sys.stderr)
            print("run: python3 scripts/generate_readme_art.py", file=sys.stderr)
            return 1
        print(f"README art: fresh ({len(rendered)} SVGs + icon.png)")
        return 0

    for name in sorted(on_disk - set(rendered)):
        (OUTPUT_DIR / name).unlink()
    for name, content in rendered.items():
        target = OUTPUT_DIR / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    icon_dst.parent.mkdir(parents=True, exist_ok=True)
    icon_dst.write_bytes(icon_src.read_bytes())
    print(f"Rendered {len(rendered)} deterministic SVG files + icon.png -> {OUTPUT_DIR.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
