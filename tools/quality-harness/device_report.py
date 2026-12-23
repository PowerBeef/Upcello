"""Validate a completed physical-device run and compare matching 512 MiB outputs."""
import json
from pathlib import Path
import subprocess
import sys


def report(root: Path, skip_soak: bool) -> None:
    device = root / "device-outputs"
    if (device / "outputs").is_dir():
        device /= "outputs"
    mac = root / "mac-reference"
    inputs = root / "staged-inputs"
    telemetry = json.loads((device / "ios_oracle_benchmark_telemetry.json").read_text())
    checkpoint = json.loads((device / "ios_multitile_checkpoint_report.json").read_text())
    if not telemetry["usedGoldenOracleInput"] or not telemetry["forceStrip512MiB"]:
        raise ValueError("Device did not use the staged oracle and strip heap")
    if not checkpoint["gpsStrippedVerified"] or checkpoint["checkpointResumeMaxAbsDiff"] != 0:
        raise ValueError("Device GPS or checkpoint verification failed")
    for name in ("tile", "photo"):
        receipt = json.loads((mac / f"{name}.json").read_text())
        if not receipt["ok"] or receipt["result"]["heapMiB"] != 512 or receipt["result"]["tierID"] != 2:
            raise ValueError(f"Expected Mac Studio 512 MiB {name} receipt")

    results = {}

    def measure(name, candidate, reference=None, *extra):
        path = root / f"quality_{name}.json"
        cmd = [sys.executable, str(Path(__file__).with_name("upcello_quality_eval.py")),
               "compare" if reference else "seams", "--candidate", str(device / candidate), "--out-json", str(path)]
        if reference:
            cmd.extend(["--reference", str(reference), "--label", name, *map(str, extra)])
        subprocess.run(cmd, check=True)
        results[name] = json.loads(path.read_text())

    tile = "ios_studio_oracle_tile.f32"
    photo = "ios_wildlife_x4_studio.png"
    measure("device_vs_oracle", tile, inputs / "golden_tile_rgb.f32", "--baseline", inputs / "golden_bicubic.f32",
            "--contact-sheet", root / "device_vs_oracle.png")
    measure("device_vs_mac", tile, mac / "studio.f32", "--contact-sheet", root / "device_vs_mac.png")
    measure("checkpoint_resume", "ios_wildlife_x4_studio_resumed.png", device / photo, "--exact")
    measure("wildlife_vs_mac", photo, mac / "wildlife.png", "--contact-sheet", root / "wildlife_vs_mac.png")
    if not skip_soak:
        measure("soak_seams", "ios_4k_25tile_studio.png")
    (root / "ios_quality_analysis_summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    report(Path(sys.argv[1]), sys.argv[2] == "1")
