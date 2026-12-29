"""Capture one local, sequential matrix of Release CLI benchmark receipts."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import tempfile

from fixtures import MODELS, metallib_sha256, sha256, verify_models
from preflight import concerns, host_conditions

DEFAULT_CASES = ("studio", "studio-strip")
CASES = {"studio": ("studio", 768), "studio-strip": ("studio", 512),
         "reference": ("reference", 768), "reference-strip": ("reference", 512)}


def capture(args, out: Path) -> None:
    cases = args.cases
    verify_models(args.models_dir, list(dict.fromkeys(CASES[case][0] for case in cases)))
    if args.compare:
        for case in cases:
            if not (args.compare / f"{case}.json").is_file():
                raise ValueError(f"Missing baseline for {case} in {args.compare}")

    def command(*argv):
        return subprocess.check_output(argv, text=True).strip()

    manifest = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "commit": command("git", "rev-parse", "HEAD"),
        "dirty": bool(command("git", "status", "--porcelain")),
        "os": platform.mac_ver()[0], "xcode": command("xcodebuild", "-version"),
        "cli_sha256": sha256(args.cli), "runs": args.runs, "warmup": args.warmup,
        "metallib_sha256": metallib_sha256(args.cli),
        "profile": args.profile, "max_regression_pct": args.max_regression_pct,
        "baseline": str(args.compare) if args.compare else None,
        "cases": {case: MODELS[CASES[case][0]]["sha256"] for case in cases},
        "host_before": host_conditions(),
    }
    for issue in concerns(manifest["host_before"]):
        print(f"Host warning: {issue}", flush=True)
    if any(CASES[c][0] == "reference" for c in cases):
        manifest["reference_cli_sha256"] = sha256(args.reference_cli)
        manifest["reference_metallib_sha256"] = metallib_sha256(args.reference_cli)
    if args.compare:
        previous = json.loads((args.compare / "manifest.json").read_text())
        if any(previous["cases"].get(c) != digest for c, digest in manifest["cases"].items()):
            raise ValueError("Baseline model digest differs")
        if previous.get("complete") is not True:
            raise ValueError("Incomplete benchmark matrix")
        if previous["runs"] != args.runs or previous["warmup"] != args.warmup:
            raise ValueError("Baseline sampling differs")
    manifest["complete"] = False
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for case in cases:
        tier, heap = CASES[case]
        model = args.models_dir / MODELS[tier]["filename"]
        cli = args.reference_cli if tier == "reference" else args.cli
        cmd = [str(cli), "bench", str(model.resolve()), "--json",
               "--runs", str(args.runs), "--warmup", str(args.warmup)]
        if heap == 512:
            cmd.append("--strip-512")
        if args.profile:
            cmd.append("--profile")
        if args.compare:
            cmd += ["--compare", str(args.compare / f"{case}.json")]
        if args.max_regression_pct is not None:
            cmd += ["--max-regression-pct", str(args.max_regression_pct)]
        proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE)
        (out / f"{case}.json").write_text(proc.stdout)
        envelope = json.loads(proc.stdout)
        if proc.returncode or envelope.get("ok") is not True or envelope.get("command") != "bench":
            raise ValueError(f"{case} failed: {envelope.get('error')}")
        data = envelope["result"]
        if (data["heapMiB"] != heap or data["strip512Mode"] != (heap == 512)
                or data["tierID"] != (2 if tier == "studio" else 3)
                or data["runs"] != args.runs or data["warmupRuns"] != args.warmup
                or len(data["perRunTotalMs"]) != args.runs or data["tilesPerRun"] != 1
                or not all(math.isfinite(ms) and ms > 0 for ms in data["perRunTotalMs"])
                or not math.isclose(sum(data["perRunTotalMs"]) / args.runs, data["meanTotalMs"])
                or (args.profile and not (data.get("kernelProfile") or {}).get("buckets"))):
            raise ValueError(f"Unexpected benchmark result for {case}")
        print(f"{case}: {data['meanTotalMs']:.2f} ms mean, {data['cvPercent']:.2f}% CV", flush=True)
        if args.compare:
            print(f"  change {data['comparison']['totalDeltaPercent']:+.2f}%")
    manifest["host_after"] = host_conditions()
    manifest["complete"] = True
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-cli", type=Path, default=Path("build/OfflineQC/Build/Products/Release/upcello-reference-qc"))
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--models-dir", type=Path, default=os.getenv("UPCELLO_MODELS_DIR", "Models/packed"))
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(DEFAULT_CASES))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--compare", type=Path, help="Prior matrix directory")
    parser.add_argument("--max-regression-pct", type=float)
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0 or len(set(args.cases)) != len(args.cases):
        parser.error("Expected distinct cases, positive runs and nonnegative warmup")
    limit = args.max_regression_pct
    if limit is not None and (not args.compare or not math.isfinite(limit) or limit < 0):
        parser.error("A finite nonnegative regression limit requires --compare")
    if os.getenv("MTL_DEBUG_LAYER") not in (None, "0"):
        parser.error("Disable Metal validation for timing")
    root = Path("build/benchmarks")
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(dir=root, prefix=datetime.now().strftime("%Y%m%d-%H%M%S-")))
    print(f"Benchmark receipts: {output}", flush=True)
    try:
        capture(args, output)
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
