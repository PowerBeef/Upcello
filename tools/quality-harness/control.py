"""Save the current builds with their matching Metal libraries as a comparison control."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess

from fixtures import ROOT, metallib_sha256, sha256

BUNDLE = "UpcelloRuntime_UpcelloKernels.bundle"
STUDIO = Path("build/DerivedData/Build/Products/Release/upcello")
REFERENCE = Path("build/OfflineQC/Build/Products/Release/upcello-reference-qc")
SOURCES = ("Packages/UpcelloRuntime/Sources", "Sources/UpcelloCLICore", "Sources/UpcelloCore",
           "Sources/UpcelloPolicies")


def stale_sources(root: Path, cli: Path) -> list[str]:
    """Name sources edited after the build. Such a control does not match the working tree."""
    built = cli.stat().st_mtime_ns
    return sorted(str(path.relative_to(root)) for folder in SOURCES for path in (root / folder).rglob("*")
                  if path.is_file() and path.name != ".DS_Store" and path.stat().st_mtime_ns > built)


def copy_build(cli: Path, folder: Path) -> dict:
    """The CLI loads the package bundle before default.metallib. Always keep all three together."""
    products = cli.parent
    parts = (cli, products / "default.metallib", products / BUNDLE)
    missing = [str(path) for path in parts if not path.exists()]
    if missing:
        raise ValueError(f"Incomplete build, missing {', '.join(missing)}")
    folder.mkdir(parents=True)
    shutil.copy2(cli, folder / cli.name)
    shutil.copy2(parts[1], folder / parts[1].name)
    shutil.copytree(parts[2], folder / BUNDLE, symlinks=True)
    copy = folder / cli.name
    row = {"path": str(copy), "cli_sha256": sha256(copy), "metallib_sha256": metallib_sha256(copy)}
    if row["cli_sha256"] != sha256(cli) or row["metallib_sha256"] != metallib_sha256(cli):
        raise ValueError(f"Copied build differs from {cli}")
    return row


def save(label: str, root: Path = ROOT) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", label):
        raise ValueError("Use letters, digits, hyphens and underscores in the label")
    cli = root / STUDIO
    if not cli.is_file():
        raise ValueError("Missing Studio CLI. Run ./scripts/dev.sh cli")

    def git(*argv):
        return subprocess.check_output(("git", *argv), cwd=root, text=True).strip()

    out = root / "build/controls" / f"{label}-{datetime.now():%Y%m%d-%H%M%S}"
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "commit": git("rev-parse", "HEAD"),
                "dirty": bool(git("status", "--porcelain")), "sources_newer_than_build": stale_sources(root, cli)}
    try:
        manifest["studio"] = copy_build(cli, out)
        reference = root / REFERENCE
        manifest["reference"] = copy_build(reference, out / "reference") if reference.is_file() else None
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)  # Never leave a partial control to compare against.
        raise
    (out / "control.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="./scripts/dev.sh save-control", description=__doc__)
    parser.add_argument("label", help="Short name for the change you are about to make")
    args = parser.parse_args()
    try:
        folder = save(args.label)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    saved = json.loads((folder / "control.json").read_text())
    newer = saved["sources_newer_than_build"]
    if newer:
        print(f"Warning: {len(newer)} sources are newer than this build, for example {newer[0]}. "
              "The control reflects the last build, not the working tree.")
    if not saved["reference"]:
        print("No offline Reference build was present. Exact checks need one. See ./scripts/build_offline_qc.sh")
    print(f"Saved control {folder.relative_to(ROOT)}")
