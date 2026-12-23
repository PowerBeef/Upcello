"""Require raw Reference RGB equality across real 512 and 768 MiB placement heaps."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

import numpy as np

from attention_qc import render, scenes, timestep_for
from fixtures import MODELS, metallib_sha256, prepare_oracle, require_distinct_builds, sha256, verify_models
from upcello_packer.oracle import BAKED_TIMESTEPS
from upcello_quality_eval import build_contact_sheet, evaluate_pair, load_rgb_f32, make_diff_heatmap


def cases(inputs, exhaustive):
    """Keep the shared scene suite, then cover missing UI combinations and baked rows."""
    pairs, indices, examples = set(), set(), {}
    for name, scale, creativity, tensor in scenes():
        key = f"{name}_x{scale}_c{creativity}"
        source = inputs / "golden_bicubic.f32"
        if tensor is not None:
            source = inputs / f"{key}.f32"
            tensor.clamp(0, 1).contiguous().numpy().astype("<f4").tofile(source)
        timestep, index = timestep_for(scale, creativity)
        pairs.add((scale, creativity))
        indices.add(index)
        examples[scale] = (name, source)
        yield key, source, timestep, index
    if exhaustive:
        for scale in (1, 2, 4):
            name, source = examples[scale]
            for creativity in range(9):
                if (scale, creativity) in pairs:
                    continue
                timestep, index = timestep_for(scale, creativity)
                indices.add(index)
                yield f"{name}_x{scale}_c{creativity}", source, timestep, index
        for index, timestep in enumerate(BAKED_TIMESTEPS):
            if index not in indices:
                yield f"baked_{index}", examples[1][1], timestep, index


def difference(left, right):
    """Count unequal float bit patterns, including signed zeros, before any conversion."""
    a = np.fromfile(left, dtype="<u4")
    b = np.fromfile(right, dtype="<u4")
    if not a.size or a.shape != b.shape:
        raise ValueError("Expected nonempty matching raw tensors")
    return {"samples": int(a.size), "different": int(np.count_nonzero(a != b)),
            "max_abs": float(np.max(np.abs(a.view("<f4") - b.view("<f4"))))}


def run(args):
    root = args.out_dir
    root.mkdir(parents=True, exist_ok=False)
    prepare_oracle(args.npz, root / "inputs")
    verify_models(args.models_dir, ["reference"])
    jobs = [("full", args.cli, 768), ("strip", args.cli, 512)]
    if args.control_cli:
        require_distinct_builds(args.cli, args.control_cli)
        jobs.append(("control", args.control_cli, 768))
    report = dict(complete=False, passed=False, model_sha256=MODELS["reference"]["sha256"],
                  cli_sha256={name: sha256(cli) for name, cli, _ in jobs},
                  metallib_sha256={name: metallib_sha256(cli) for name, cli, _ in jobs},
                  oracle_sha256=sha256(args.npz), all_timesteps=args.all_timesteps, scenes={})
    receipt = root / "results.json"

    def save():
        receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    save()
    failures = []
    for key, source, timestep, index in cases(root / "inputs", args.all_timesteps):
        folder = root / key
        folder.mkdir()
        row = dict(input_sha256=sha256(source), timestep=timestep, baked_index=index, outputs={})
        images = {}
        for name, cli, heap in jobs:
            dest = folder / f"{name}.f32"
            images[name] = render(cli, args.models_dir, "reference", heap, source, dest, timestep, index)
            row["outputs"][name] = dict(heap_mib=heap, sha256=sha256(dest))
        row["comparisons"] = {name: difference(folder / "full.f32", folder / f"{name}.f32")
                              for name in images if name != "full"}
        row["exact"] = all(d["different"] == 0 for d in row["comparisons"].values())
        if not row["exact"]:
            failures.append(key)
            row["strip_vs_full"] = asdict(evaluate_pair(images["strip"], images["full"]))
        if key == "arch_x4_c4":
            oracle = load_rgb_f32(root / "inputs/golden_tile_rgb.f32")[0]
            row["vs_oracle"] = {name: asdict(evaluate_pair(arr, oracle)) for name, arr in images.items()}
            panels = [dict(title=f"Reference · {heap} MiB", rgb=images[name],
                           line1=f"PSNR {row['vs_oracle'][name]['psnr_rgb_db']:.3f} dB vs oracle")
                      for name, _, heap in jobs[:2]]
            panels.append(dict(title="PyTorch BF16", rgb=oracle, line1="Saved oracle"))
            panels.append(dict(title="10× heap difference", heatmap=True,
                               rgb=make_diff_heatmap(images["strip"], images["full"]),
                               line1=f"{row['comparisons']['strip']['different']:,} unequal RGB samples"))
            build_contact_sheet(panels, root / "proof.png", "Reference · architecture", "4× · creativity 4")
        report["scenes"][key] = row
        save()
        print(f"{key} / baked {index} / {'exact' if row['exact'] else 'MISMATCH'}", flush=True)
    if not report["scenes"]:
        raise ValueError("No Reference scenes evaluated")
    report.update(complete=True, passed=not failures)
    save()
    if failures:
        raise SystemExit("Reference bit mismatches in " + ", ".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--control-cli", type=Path, help="Also require agreement with this prior 768 MiB build")
    parser.add_argument("--out-dir", type=Path, required=True, help="New local directory for raw tensors and receipts")
    parser.add_argument("--models-dir", type=Path, default=os.getenv("UPCELLO_MODELS_DIR", "Models/packed"))
    parser.add_argument("--npz", type=Path, default=os.getenv("UPCELLO_GOLDEN_NPZ", "golden-dumps/golden_tile_arch_x4_c4.npz"))
    parser.add_argument("--all-timesteps", action="store_true", help="Cover all scale/creativity pairs and all baked rows")
    run(parser.parse_args())
