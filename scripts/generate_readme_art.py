#!/usr/bin/env python3
"""Generate every Upcello README graphic and benchmark chart as deterministic SVG.

Writes docs/readme/ (paired wide 880 px and narrow 400 px SVGs, CTA pills,
40x40 highlight icons, and synced icon.png) from scripts/lib/readme_art.py.
Python stdlib only; output is byte-deterministic so `--check` fails closed if
any committed SVG is stale or if any em-dash slips into README art or README.md.

Usage:
  python3 scripts/generate_readme_art.py            # rebuild docs/readme/
  python3 scripts/generate_readme_art.py --check    # verify committed SVGs & prose hygiene
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "docs" / "readme"
FACTS_PATH = ROOT / "config" / "public-product-facts.json"
README_PATH = ROOT / "README.md"

if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from lib import readme_art as art  # noqa: E402


def build_measured() -> art.Measured:
    facts = json.loads(FACTS_PATH.read_text(encoding="utf-8"))
    version = str(facts["version"])
    mac_min = str(facts["platforms"]["macOS"]["minimumVersion"]).split(".")[0]
    ios_min = str(facts["platforms"]["iOS"]["minimumVersion"]).split(".")[0]

    # Source of truth: benchmarks/HISTORY.md (v1.0.0 Apple M6, 16 GB, macOS 27.2.1, Xcode 27.2)
    return art.Measured(
        version=version,
        mac_minimum=mac_min,
        ios_minimum=ios_min,
        hardware="Apple M6, 16 GB",
        os_version="macOS 27.2.1",
        xcode_version="Xcode 27.2",
        warm_pso_ms="2.2",
        cold_pso_ms="258.9",
        speedup_vs_comfy="12.9×",
        tiers=(
            art.TierRow(
                key="compact",
                name="Compact",
                disk_gb="3.05 GB",
                working_set_gb="3.6 GB",
                heap_mib=512,
                enc_ms=997.98,
                dit_ms=2424.18,
                dec_ms=1750.70,
                total_ms=5172.85,
                best_ms=4996.90,
                tflops=10.88,
                psnr_db=36.14,
                ms_ssim=0.98660,
                de00=1.133,
                color=art.GLACIER,
                bar_color=art.GLACIER_BAR,
                note="512M strip",
            ),
            art.TierRow(
                key="studio",
                name="Studio",
                disk_gb="4.20 GB",
                working_set_gb="4.9 GB",
                heap_mib=768,
                enc_ms=715.78,
                dit_ms=2291.54,
                dec_ms=1706.48,
                total_ms=4713.79,
                best_ms=4527.73,
                tflops=11.94,
                psnr_db=43.90,
                ms_ssim=0.99732,
                de00=0.566,
                color=art.PRISM,
                bar_color=art.PRISM_BAR,
                note="Default W8A8",
            ),
            art.TierRow(
                key="reference",
                name="Reference",
                disk_gb="8.13 GB",
                working_set_gb="8.9 GB",
                heap_mib=768,
                enc_ms=772.63,
                dit_ms=4831.86,
                dec_ms=1596.95,
                total_ms=7201.43,
                best_ms=6814.42,
                tflops=7.81,
                psnr_db=48.15,
                ms_ssim=0.99857,
                de00=0.424,
                color=art.LAVENDER,
                bar_color=art.LAVENDER_BAR,
                note="Lossless BF16",
            ),
            art.TierRow(
                key="iphone-compact",
                name="iPhone 17 Pro",
                disk_gb="3.05 GB",
                working_set_gb="0.62 GiB dirty",
                heap_mib=512,
                enc_ms=1900.90,
                dit_ms=5142.69,
                dec_ms=4130.76,
                total_ms=11174.36,
                best_ms=10515.31,
                tflops=5.04,
                psnr_db=36.11,
                ms_ssim=0.98666,
                de00=1.131,
                color=art.GOLD,
                bar_color=art.GOLD_BAR,
                note="A19 Pro · Compact",
            ),
        ),
        same_model_rows=(
            art.SameModelRow(
                label="Upcello 1.0 · Studio",
                sublabel="Native Metal 4.1 · SmoothQuant W8A8",
                seconds=4.71,
                badge="12.9× faster",
                memory_note="4.9 GB · zero swap",
                bar_color=art.PRISM_BAR,
                highlight=True,
            ),
            art.SameModelRow(
                label="Upcello 1.0 · Compact",
                sublabel="Metal 4.1 · FWHT-128 W4A8 · 512M strip",
                seconds=5.17,
                badge="11.7× faster",
                memory_note="3.6 GB · mobile tier",
                bar_color=art.GLACIER_BAR,
                highlight=True,
            ),
            art.SameModelRow(
                label="Upcello 1.0 · Reference",
                sublabel="Native Metal 4.1 · Lossless pre-baked BF16",
                seconds=7.20,
                badge="8.4× faster",
                memory_note="8.9 GB · lossless",
                bar_color=art.LAVENDER_BAR,
                highlight=True,
            ),
            art.SameModelRow(
                label="Block-Streaming PyTorch 2.15",
                sublabel="Per-block BF16 MPS streaming",
                seconds=34.19,
                badge="7.3× slower",
                memory_note="9.0 GiB MPS + RSS",
                bar_color=art.GOLD_BAR,
                highlight=False,
            ),
            art.SameModelRow(
                label="ComfyUI / Diffusers Offload",
                sublabel="kandinsky-image-sr 1.1.1 (stage offload)",
                seconds=60.67,
                badge="12.9× slower",
                memory_note="9.6 GiB + 8.1G host",
                bar_color=art.TERRACOTTA,
                highlight=False,
            ),
            art.SameModelRow(
                label="Official Diffusers Resident",
                sublabel="pipe.to('mps') BF16 (exceeds 16 GB RAM)",
                seconds=None,
                badge="",
                memory_note="> 16 GB · swap stall",
                bar_color=art.CORAL,
                highlight=False,
            ),
        ),
        alternatives=(
            art.AlternativeRow(
                name="Upcello 1.0 · Studio",
                arch="4.9B 1-step Flow DiT · Metal 4.1",
                tile_s=4.71,
                mem_label="4.9 GB",
                ms_ssim=0.886,
                psnr_db=25.9,
                de00=3.44,
                bar_color=art.PRISM_BAR,
                verdict="Sharp natural micro-detail|Best generative fidelity & color",
                highlight=True,
            ),
            art.AlternativeRow(
                name="Upcello 1.0 · Reference",
                arch="4.9B BF16 Flow DiT · Metal 4.1",
                tile_s=7.20,
                mem_label="8.9 GB",
                ms_ssim=0.887,
                psnr_db=26.0,
                de00=3.43,
                bar_color=art.LAVENDER_BAR,
                verdict="Lossless BF16 ceiling|48.2 dB parity vs PyTorch",
                highlight=True,
            ),
            art.AlternativeRow(
                name="Stable Diffusion ×4",
                arch="1.3B 20-step UNet · MPS FP16",
                tile_s=11.12,
                mem_label="7.8 GiB",
                ms_ssim=0.850,
                psnr_db=24.5,
                de00=4.14,
                bar_color=art.TERRACOTTA,
                verdict="2.4× slower, color drift|OOMs at 16 GiB without slicing",
                highlight=False,
            ),
            art.AlternativeRow(
                name="Swin2SR RealWorld ×4",
                arch="12M Regression ViT · MPS FP16",
                tile_s=1.39,
                mem_label="3.4 GiB",
                ms_ssim=0.909,
                psnr_db=27.6,
                de00=2.84,
                bar_color=art.GOLD_BAR,
                verdict="Non-generative smoothing|Only +0.2 dB over Lanczos",
                highlight=False,
            ),
            art.AlternativeRow(
                name="Real-ESRGAN ×4plus",
                arch="16.7M RRDB GAN · Upscayl default",
                tile_s=0.34,
                mem_label="1.1 GiB",
                ms_ssim=0.874,
                psnr_db=25.5,
                de00=3.64,
                bar_color=art.GLACIER_BAR,
                verdict="Fast lightweight GAN|Waxy skin & feather ringing",
                highlight=False,
            ),
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if committed README SVGs are stale")
    args = parser.parse_args()

    measured = build_measured()
    rendered = art.render(measured, ROOT)
    for name, content in rendered.items():
        if "\u2014" in content:
            print(f"error: em-dash found in generated SVG {name}", file=sys.stderr)
            return 1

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
        if README_PATH.is_file() and "\u2014" in README_PATH.read_text(encoding="utf-8"):
            print("error: em-dash (U+2014) found in README.md", file=sys.stderr)
            return 1
        print(f"README art: fresh ({len(rendered)} SVGs + icon.png, 0 em-dashes)")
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
