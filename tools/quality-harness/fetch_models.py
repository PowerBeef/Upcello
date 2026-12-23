"""Explicit, resumable download of catalog weights to the ignored local model folder."""
import argparse
from pathlib import Path
import shutil
import subprocess

from fixtures import MODELS, ROOT, sha256, verify_models


def fetch(tier: str, directory: Path) -> None:
    model = MODELS[tier]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / model["filename"]
    if path.exists():
        verify_models(directory, [tier])
        print(f"Verified existing {path.name}")
        return
    partial = path.with_suffix(".upcello.partial")
    remaining = model["bytes"] - (partial.stat().st_size if partial.exists() else 0)
    if remaining > shutil.disk_usage(directory).free:
        raise ValueError(f"Insufficient space for {path.name}")
    if remaining > 0:
        print(f"Downloading {path.name} ({remaining:,} bytes remaining)", flush=True)
        subprocess.run(["curl", "--proto", "=https", "--fail", "--location", "--silent", "--show-error",
                        "--retry", "3", "--continue-at", "-", "--output", str(partial), model["downloadURL"]], check=True)
    if partial.stat().st_size != model["bytes"] or sha256(partial) != model["sha256"]:
        raise ValueError(f"Failed size or SHA-256 verification. Inspect and move aside {partial} before retrying.")
    path.hardlink_to(partial)  # Never overwrite a concurrently installed file.
    partial.unlink()
    print(f"Verified {path.name} {model['sha256']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tiers", nargs="+", choices=list(MODELS))
    args = parser.parse_args()
    try:
        for slug in args.tiers:
            fetch(slug, ROOT / "Models/packed")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
