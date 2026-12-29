"""Run the lossless Studio change protocol serially against one saved control.

Runs model inference. Exact image suite first, then sustained exports in both orders.
The layout matches the retention rules in scripts/maintenance.py.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

from control import REFERENCE, STUDIO
from fixtures import ROOT
from preflight import inspect_host

HARNESS = Path(__file__).resolve().parent


def plan(control: Path, out: Path, *, images_only: bool = False) -> list[tuple[str, list[str]]]:
    cli = ["--reference-cli", str(ROOT / REFERENCE), "--cli", str(ROOT / STUDIO)]
    studio = ["--control-cli", str(control / "upcello")]
    steps = [("Exact images, 56 tiles", ["attention_qc.py", *cli, *studio, "--require-exact",
              "--reference-control-cli", str(control / "reference/upcello-reference-qc"),
              "--out-dir", str(out / "suite")])]
    if not images_only:
        for name, extra in (("grid", []), ("reverse", ["--candidate-first"])):
            steps.append((f"Sustained exports, {name}, 100 tiles",
                          ["sustained.py", *cli, *studio, "--tier", "studio", *extra,
                           "--out-dir", str(out / f"studio-{name}")]))
        # Pooling reads the original PNGs and event logs, so do it before any pruning.
        steps.append(("Pooled timing", ["sustained_summary.py", str(out / "studio-grid"),
                                        str(out / "studio-reverse")]))
    return steps


def check_control(control: Path) -> None:
    receipt = control / "control.json"
    if not receipt.is_file():
        raise ValueError(f"No control receipt in {control}. Use ./scripts/dev.sh save-control LABEL")
    for name in ("upcello", "reference/upcello-reference-qc"):
        if not (control / name).is_file():
            raise ValueError(f"Missing {name} in {control}")
    for name in (STUDIO, REFERENCE):
        if not (ROOT / name).is_file():
            raise ValueError(f"Missing candidate build {name}")


def run(args) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.label):
        raise ValueError("Use letters, digits, hyphens and underscores in the label")
    out = ROOT / "golden-dumps" / f"{args.label}-{datetime.now():%Y%m%d}"
    control = args.control.resolve()
    steps = plan(control, out, images_only=args.images_only)
    if args.dry_run:
        for title, argv in steps:
            print(f"# {title}\n{shlex.join(argv)}")
        return
    check_control(control)
    if out.exists():
        raise ValueError(f"{out} already exists. Use a new label for each study")
    issues = inspect_host(ROOT / STUDIO)["issues"]
    if issues and not (args.images_only or args.accept_host):
        raise ValueError("Host not ready for timing: " + "; ".join(issues)
                         + ". Fix this, or pass --accept-host and disclose it")
    for title, argv in steps:
        print(f"==> {title}", flush=True)
        cmd = [sys.executable, str(HARNESS / argv[0]), *argv[1:]]
        if argv[0] == "sustained_summary.py":
            text = subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True).stdout
            (out / "sustained.json").write_text(text)
            pooled = json.loads(text)
            print(json.dumps({key: pooled[key] for key in pooled if key.endswith(("_change_pct", "_delta_ms"))},
                             indent=2))
        else:
            subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"Study complete: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True, help="Folder from ./scripts/dev.sh save-control")
    parser.add_argument("--label", required=True, help="Name for golden-dumps/<label>-YYYYMMDD")
    parser.add_argument("--images-only", action="store_true", help="Skip the 200-tile sustained timing")
    parser.add_argument("--accept-host", action="store_true", help="Time despite preflight issues")
    parser.add_argument("--dry-run", action="store_true", help="Print the steps without running a model")
    options = parser.parse_args()
    try:
        run(options)
    except ValueError as error:
        parser.error(str(error))
    except subprocess.CalledProcessError as error:
        sys.exit(f"Study stopped at {Path(error.cmd[1]).name} (exit {error.returncode}). Later steps did not run.")
