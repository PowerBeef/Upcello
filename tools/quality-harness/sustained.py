"""Compare two Release builds on serial 25-tile PNG exports, including startup."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
from statistics import mean
import subprocess
import time

from PIL import Image

from fixtures import MODELS, metallib_sha256, require_distinct_builds, sha256, verify_models
from preflight import host_conditions


def analyze(events, tier):
    """Separate the first submission from later tiles. Arrival times include pipe latency."""
    expected = ["started", "model_loading"] + ["tile_completed"] * 25 + ["output_published", "result"]
    if [e.get("event") for e in events] != expected or not events[0].get("requestID"):
        raise ValueError("Expected a complete 25-tile NDJSON export")
    if any(e.get("requestID") != events[0]["requestID"] or e.get("command") != "upscale" for e in events):
        raise ValueError("Mismatched command or request ID")
    arrival = [e["elapsed_ms"] for e in events]
    if not all(math.isfinite(t) and t >= 0 for t in arrival) or arrival != sorted(arrival):
        raise ValueError("Invalid event timing")
    tiles = events[2:-2]
    if any(e["completedTiles"] != i or e["totalTiles"] != 25 for i, e in enumerate(tiles, 1)):
        raise ValueError("Out-of-order or missing tile")
    gpu = [e["tileGpuMilliseconds"] for e in tiles]
    result = events[-1].get("result", {})
    contract = dict(tierID=3 if tier == "reference" else 2, heapMiB=768, totalTiles=25, tileRows=5,
                    tileColumns=5, scale=4, creativity=4, format="png", bitDepth=8,
                    inputWidth=1024, inputHeight=1024, outputWidth=4096, outputHeight=4096)
    if events[-1].get("ok") is not True or any(result.get(k) != v for k, v in contract.items()):
        raise ValueError("Unexpected export settings or incomplete run")
    total, wall = result["totalGpuMilliseconds"], result["totalWallMilliseconds"]
    if not all(math.isfinite(t) and t > 0 for t in [*gpu, total, wall]) or total > wall + 1:
        raise ValueError("Invalid GPU or wall time")
    # The initial ring clear counts toward total GPU time, outside the per-tile intervals.
    if not -0.01 <= total - sum(gpu) <= result["tilingGpuMilliseconds"] + 0.01:
        raise ValueError("Inconsistent per-tile and job GPU totals")
    # Older controls can omit the model breakdown. Never attribute a partial sum to the DiT.
    stages = None
    if any(f"{key}GpuMilliseconds" in result for key in ("vaeEnc", "dit", "vaeDec")):
        stages = {key: result.get(f"{key}GpuMilliseconds") for key in ("vaeEnc", "dit", "vaeDec", "tiling")}
        if (not all(type(ms) in (float, int) and math.isfinite(ms) and ms > 0 for ms in stages.values())
                or abs(sum(stages.values()) - total) > 0.01):
            raise ValueError("Invalid or inconsistent GPU stage times")
    intervals = [arrival[i] - arrival[i - 1] for i in range(2, 27)]
    # Older builds flush multiple lines together when piped. Their GPU and total
    # wall times are still useful, but the residuals do not represent host delays.
    streamed = all(dt >= 0.9 * ms for dt, ms in zip(intervals, gpu))
    return dict(wall_ms=wall, gpu_ms=total, stage_gpu_ms=stages, non_gpu_ms=wall - total, tile_gpu_ms=gpu,
                first_row_ms=mean(gpu[:5]), last_row_ms=mean(gpu[-5:]), steady_ms=mean(gpu[1:]),
                startup_estimate_ms=intervals[0] - gpu[0] if streamed else None,
                tile_intervals_ms=intervals if streamed else None, archive_hit=result["psoArchiveHit"])


def summarize(runs):
    """Report timings per export and per steady tile independently of PNG equivalence."""
    metrics = {"wall": lambda row: row["wall_ms"], "steady": lambda row: row["steady_ms"]}
    if all(row["stage_gpu_ms"] is not None for row in runs):
        metrics["dit"] = lambda row: row["stage_gpu_ms"]["dit"]
    summary = {}
    for key, value in metrics.items():
        means = {build: mean(value(row) for row in runs if row["build"] == build)
                 for build in ("control", "candidate")}
        summary[f"mean_{key}_ms"] = means
        summary[f"{key}_change_pct"] = 100 * (means["candidate"] / means["control"] - 1)
    return summary


def export(cli, model, tier, source, output):
    cmd = [str(cli.resolve()), "upscale", str(source.resolve()), "--model", str(model.resolve()),
           "--scale", "4", "--creativity", "4", "--format", "png", "--bit-depth", "8",
           "--strip-gps", "--ndjson", "-o", str(output.resolve())]
    events = []
    with output.with_suffix(".jsonl").open("x") as log:
        start = time.monotonic()
        with subprocess.Popen(cmd, text=True, stdout=subprocess.PIPE) as proc:
            for line in proc.stdout:
                elapsed = (time.monotonic() - start) * 1000
                event = json.loads(line)
                event["elapsed_ms"] = elapsed
                events.append(event)
                print(json.dumps(event, allow_nan=False), file=log, flush=True)
            if proc.wait():
                raise RuntimeError(f"Export failed for {output.name}")
    row = analyze(events, tier)
    if Path(events[-1]["result"]["outputPath"]).resolve() != output.resolve() or not output.stat().st_size:
        raise ValueError("Missing or unexpected output")
    with Image.open(output) as image:
        if image.format != "PNG" or image.size != (4096, 4096):
            raise ValueError("Expected 4096 × 4096 PNG output")
        image.verify()
    row["png_sha256"] = sha256(output)
    return row


def run(args):
    tier, root = args.tier, args.out_dir
    candidate = args.reference_cli if tier == "reference" else args.cli
    builds = dict(control=args.control_cli, candidate=candidate)
    require_distinct_builds(candidate, args.control_cli)
    if not args.input.is_file():
        raise ValueError("Missing 1024² fixture. Run ./scripts/quality_eval.sh prepare --device")
    with Image.open(args.input) as image:
        if image.size != (1024, 1024):
            raise ValueError("Expected 1024 × 1024 input")
        image.verify()
    verify_models(args.models_dir, [tier])
    model = args.models_dir / MODELS[tier]["filename"]
    root.mkdir(parents=True, exist_ok=False)
    report = dict(tier=tier, input_sha256=sha256(args.input), model_sha256=MODELS[tier]["sha256"],
                  macos=platform.mac_ver()[0], complete=False, passed=False, runs=[],
                  cli_sha256={name: sha256(cli) for name, cli in builds.items()},
                  metallib_sha256={name: metallib_sha256(cli) for name, cli in builds.items()})

    def save():
        (root / "results.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")

    save()
    # Repeat with the opposite order to balance startup and late-run effects
    # without swapping build labels, hashes or the denominator for comparisons.
    first, second = ("candidate", "control") if args.candidate_first else ("control", "candidate")
    for i, name in enumerate((first, second, second, first), 1):
        cli = builds[name]
        doctor = json.loads(subprocess.check_output([str(cli.resolve()), "doctor", "--json"]))
        if not doctor["ok"] or not doctor["result"]["eligible"] or doctor["result"].get("activeLeaseOwner"):
            raise RuntimeError("GPU ineligible or engine lease in use")
        hardware = {k: doctor["result"][k] for k in ("deviceName", "physicalMemoryGiB")}
        if report.setdefault("hardware", hardware) != hardware:
            raise ValueError("Hardware changed between runs")
        host = host_conditions()
        row = dict(host=host, **export(cli, model, tier, args.input, root / f"{i}-{name}.png"))
        report["runs"].append(dict(build=name, **row))
        save()
        print(f"{i} {name}  {row['wall_ms']:.1f} ms wall  {row['gpu_ms']:.1f} ms GPU", flush=True)
    runs = report["runs"]
    report.update(complete=True, passed=len({r["png_sha256"] for r in runs}) == 1, **summarize(runs))
    save()
    if not report["passed"]:
        raise SystemExit("PNG bytes differ. See results.json and the four exported files.")
    dit = f", DiT {report['dit_change_pct']:+.2f}%" if "dit_change_pct" in report else ""
    print(f"Identical PNGs. Mean wall change {report['wall_change_pct']:+.2f}%, "
          f"steady GPU {report['steady_change_pct']:+.2f}%{dit}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-cli", type=Path, default=Path("build/OfflineQC/Build/Products/Release/upcello-reference-qc"))
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--control-cli", type=Path, required=True)
    parser.add_argument("--candidate-first", action="store_true",
                        help="Run candidate, control, control, candidate for a second comparison")
    parser.add_argument("--tier", choices=("studio", "reference"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, default="golden-dumps/prepared/wildlife_1024x1024.png")
    parser.add_argument("--models-dir", type=Path, default=os.getenv("UPCELLO_MODELS_DIR", "Models/packed"))
    run(parser.parse_args())
