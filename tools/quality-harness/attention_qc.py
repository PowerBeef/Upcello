"""Serial before/after Studio image checks with a common full-heap Reference target."""
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

from fixtures import MODELS, ROOT, metallib_sha256, prepare_oracle, require_distinct_builds, sha256, verify_models
from upcello_quality_eval import build_contact_sheet, evaluate_pair, load_rgb_f32, make_diff_heatmap

sys.path.insert(0, str(ROOT / "tools/model-packer"))
from upcello_packer.oracle import build_synthetic_color_chart, prepare_bicubic_tile, timestep_for


def scenes():
    """The first scene comes from the golden NPZ. The other scenes are cross-tier tests."""
    yield "arch", 4, 4, None
    chart = build_synthetic_color_chart(256)
    yield "chart", 4, 6, F.interpolate(chart, size=(1024, 1024), mode="bicubic", align_corners=False)
    page = Image.new("RGB", (256, 256), "#edeae4")
    draw = ImageDraw.Draw(page)
    for row, size in enumerate((10, 12, 16, 20, 24, 30, 34)):
        draw.text((4, 36 * row), "Upcello 0123 Aa Bj 8.5%", font=ImageFont.load_default(size), fill="#25242a")
    t = torch.from_numpy(np.asarray(page, dtype=np.float32) / 255).permute(2, 0, 1).unsqueeze(0)
    yield "type", 4, 4, F.interpolate(t, size=(1024, 1024), mode="bicubic", align_corners=False)
    for name, scale, creativity in (
        ("wildlife", 4, 8), ("portrait", 4, 0), ("illustration", 2, 4),
        ("portrait", 2, 8), ("wildlife", 1, 4),
    ):
        path = ROOT / f"docs/images/sample-{name}-4x.png"
        with Image.open(path) as im:
            side = 1024 // scale
            origin = ((im.height - side) // 2, (im.width - side) // 2)
        yield name, scale, creativity, prepare_bicubic_tile(path, scale, origin)[1]


def render(cli, model_dir, tier, heap, source, dest, timestep, index):
    cmd = [str(cli.resolve()), "bench-tile", str((model_dir / MODELS[tier]["filename"]).resolve()),
           "--rgb-in", str(source), "--out-rgb", str(dest), "--t", str(timestep),
           "--tidx", str(index), "--json"]
    if heap == 512:
        cmd.append("--strip-512")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
    payload = json.loads(proc.stdout)
    result = payload.get("result") or {}
    if (payload.get("ok") is not True or payload.get("command") != "bench-tile"
            or result.get("heapMiB") != heap or result.get("tierID") != (2 if tier == "studio" else 3)
            or not math.isfinite(result["totalMs"]) or result["totalMs"] <= 0):
        raise ValueError(f"Invalid CLI result for {dest}")
    rgb, meta = load_rgb_f32(dest)
    if meta["clipped_samples"]:
        raise ValueError(f"Out-of-range RGB output in {dest}")
    return rgb


def exact_checks(row):
    """Reference shares a desktop target. Each Studio heap has its own rounding."""
    return {
        **{f"studio_{heap}": row[f"candidate_{heap}"]["sha256"] == row[f"control_{heap}"]["sha256"]
           for heap in (768, 512)},
        "reference_768": row["reference"]["sha256"] == row["reference_control"]["sha256"],
        "reference_512": row["reference_strip"]["sha256"] == row["reference_control"]["sha256"],
    }


def write_summary(root, report):
    """Show each tradeoff alongside the equal-weight scene means."""
    lines = ["# Studio comparison", "",
             "Scores compare Studio with the same 768 MiB Reference output. "
             "Each scene has equal weight. Higher PSNR and MS-SSIM and lower mean ΔE₀₀ indicate closer agreement.",
             ""]
    for heap in (768, 512):
        lines.extend([f"## {heap} MiB", "",
                      "| Scene | PSNR dB, control → candidate | MS-SSIM | Mean ΔE₀₀ |",
                      "|---|---:|---:|---:|"])
        scores = []
        for key, row in report["scenes"].items():
            folder = root / key
            target = load_rgb_f32(folder / "reference.f32")[0]
            panels = []
            values = []
            for label in ("control", "candidate"):
                tag = f"{label}_{heap}"
                metrics = row[tag]["vs_reference"]
                psnr, ms, de = (metrics[k] for k in ("psnr_rgb_db", "ms_ssim", "delta_e2000_mean"))
                values.extend([psnr, ms, de])
                panels.append(dict(title=label.title(), rgb=load_rgb_f32(folder / f"{tag}.f32")[0],
                                   line1=f"PSNR {psnr:.3f} dB · MS-SSIM {ms:.5f}", line2=f"Mean ΔE00 {de:.4f}"))
            heat = make_diff_heatmap(panels[1]["rgb"], panels[0]["rgb"])
            panels.extend([dict(title="Reference", rgb=target, line1="768 MiB"),
                           dict(title="10× change", heatmap=True, rgb=heat, line1="Absolute candidate − control")])
            build_contact_sheet(panels, folder / f"{heap}.png", key, f"Studio · {heap} MiB · Scores vs Reference")
            scores.append((f"[{key}]({key}/{heap}.png)", values))
        scores.append(("**Mean**", [mean(series) for series in zip(*(v for _, v in scores))]))
        for label, (a, b, c, x, y, z) in scores:
            lines.append(f"| {label} | {a:.3f} → {x:.3f} | {b:.5f} → {y:.5f} | {c:.4f} → {z:.4f} |")
        lines.append("")
    golden = report["scenes"]["arch_x4_c4"]
    lines.extend(["## Architecture tile against the saved PyTorch BF16 oracle", "",
                  "| Output | PSNR dB | MS-SSIM | Mean ΔE₀₀ |", "|---|---:|---:|---:|"])
    for label in ("control_768", "candidate_768", "control_512", "candidate_512", "reference"):
        score = golden[label]["vs_oracle"]
        lines.append(f"| {label} | {score['psnr_rgb_db']:.3f} | {score['ms_ssim']:.5f} | "
                     f"{score['delta_e2000_mean']:.4f} |")
    if "reference_strip" in golden:
        lines.extend(["", "## Reference across heaps", "",
                      "The equality check compares the raw 512 and 768 MiB RGB tensors by SHA-256.", "",
                      "| Scene | Byte-identical | PSNR dB | MS-SSIM | Mean ΔE₀₀ |", "|---|---|---:|---:|---:|"])
        for key, row in report["scenes"].items():
            strip = row["reference_strip"]
            score = strip["vs_reference"]
            psnr = "∞" if strip["exact"] else f"{score['psnr_rgb_db']:.3f}"
            lines.append(f"| {key} | {'Yes' if strip['exact'] else 'No'} | {psnr} | "
                         f"{score['ms_ssim']:.5f} | {score['delta_e2000_mean']:.4f} |")
    if report.get("require_exact"):
        lines.extend(["", "## Raw RGB equality with the original build", "",
                      "Studio uses its matching heap as the control. Both Reference heaps use the 768 MiB control.", "",
                      "| Scene | Studio 768 | Studio 512 | Reference 768 | Reference 512 |",
                      "|---|---|---|---|---|"])
        for key, row in report["scenes"].items():
            cells = ["Pass" if ok else "FAIL" for ok in row["exact_checks"].values()]
            lines.append(f"| {key} | " + " | ".join(cells) + " |")
    (root / "summary.md").write_text("\n".join(lines) + "\n")


def run(args):
    root = args.out_dir
    root.mkdir(parents=True, exist_ok=False)
    prepare_oracle(args.npz, root / "inputs")
    verify_models(args.models_dir, ["studio", "reference"])
    require_distinct_builds(args.cli, args.control_cli)
    builds = {"control": args.control_cli, "candidate": args.cli, "reference": args.reference_cli}
    if args.require_exact:
        if not args.reference_control_cli:
            raise ValueError("--require-exact needs --reference-control-cli from the saved QC build")
        require_distinct_builds(args.reference_cli, args.reference_control_cli)
        builds["reference_control"] = args.reference_control_cli
    report = {"cli_sha256": {name: sha256(path) for name, path in builds.items()},
              "metallib_sha256": {name: metallib_sha256(path) for name, path in builds.items()},
              "models": {k: v["sha256"] for k, v in MODELS.items()},
              "oracle_sha256": sha256(args.npz), "scenes": {}, "complete": False,
              "require_exact": args.require_exact}
    mismatches = []
    for name, scale, creativity, tile in scenes():
        key = f"{name}_x{scale}_c{creativity}"
        folder = root / key
        folder.mkdir()
        source = root / "inputs/golden_bicubic.f32"
        if tile is not None:
            source = folder / "input.f32"
            tile.clamp(0, 1).contiguous().numpy().astype("<f4").tofile(source)
        timestep, index = timestep_for(scale, creativity)
        row = {"input_sha256": sha256(source), "timestep": timestep, "baked_index": index}
        report["scenes"][key] = row

        def render_case(label, cli, tier, heap):
            dest = folder / f"{label}.f32"
            rgb = render(cli, args.models_dir, tier, heap, source, dest, timestep, index)
            row[label] = {"sha256": sha256(dest)}
            return rgb

        reference = render_case("reference", args.reference_cli, "reference", 768)
        oracle = None if tile is not None else load_rgb_f32(root / "inputs/golden_tile_rgb.f32")[0]
        if oracle is not None:
            row["reference"]["vs_oracle"] = asdict(evaluate_pair(reference, oracle))
        if args.require_exact:
            render_case("reference_control", args.reference_control_cli, "reference", 768)
        if args.reference_strip or args.require_exact:
            strip = render_case("reference_strip", args.reference_cli, "reference", 512)
            row["reference_strip"]["exact"] = row["reference"]["sha256"] == row["reference_strip"]["sha256"]
            row["reference_strip"]["vs_reference"] = asdict(evaluate_pair(strip, reference))
            print(f"{key} Reference byte-identical across heaps: {row['reference_strip']['exact']}", flush=True)
        for heap in (768, 512):
            for label, cli in (("control", args.control_cli), ("candidate", args.cli)):
                tag = f"{label}_{heap}"
                rgb = render_case(tag, cli, "studio", heap)
                row[tag]["vs_reference"] = asdict(evaluate_pair(rgb, reference))
                if oracle is not None:
                    row[tag]["vs_oracle"] = asdict(evaluate_pair(rgb, oracle))
            before, after = (row[f"{k}_{heap}"]["vs_reference"] for k in ("control", "candidate"))
            print(f"{key} {heap} MiB PSNR vs Reference "
                  f"{before['psnr_rgb_db']} -> {after['psnr_rgb_db']} dB", flush=True)
        if args.require_exact:
            row["exact_checks"] = exact_checks(row)
            mismatches.extend(f"{key}/{tag}" for tag, ok in row["exact_checks"].items() if not ok)
        (root / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_summary(root, report)
    report["complete"] = True
    if args.require_exact:
        report["passed"] = not mismatches
    (root / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if mismatches:
        raise SystemExit("Raw RGB mismatches in " + ", ".join(mismatches))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-cli", type=Path, required=True)
    parser.add_argument("--reference-control-cli", type=Path, help="Prior offline QC build for --require-exact")
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--control-cli", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory for local tensors and results")
    parser.add_argument("--models-dir", type=Path, default=os.getenv("UPCELLO_MODELS_DIR", "Models/packed"))
    parser.add_argument("--npz", type=Path, default=os.getenv("UPCELLO_GOLDEN_NPZ", "golden-dumps/golden_tile_arch_x4_c4.npz"))
    parser.add_argument("--reference-strip", action="store_true", help="Also diagnose Reference heap equivalence")
    parser.add_argument("--require-exact", action="store_true",
                        help="Require both Studio heaps to match their controls and both Reference heaps to "
                             "match the 768 MiB control. Includes --reference-strip.")
    run(parser.parse_args())
