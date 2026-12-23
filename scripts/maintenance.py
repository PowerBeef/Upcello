"""Preview and reclaim generated Upcello files inside this checkout only."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATED = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]*-[0-9]{8}")
CACHE_NAMES = ("ModuleCache.noindex", "SDKExplicitPrecompiledModules",
               "SDKStatCaches.noindex", "CompilationCache.noindex")
RAW = {".f32", ".bin", ".png"}
OUTPUTS = ("control_768", "control_512", "candidate_768", "candidate_512",
           "reference_control", "reference", "reference_strip")


def size(path, links, *, removing=False):
    """Count hard links once, or only at the last unlink when estimating savings."""
    info = path.lstat()
    total = info.st_blocks * 512
    if not path.is_symlink() and path.is_dir():
        total += sum(size(child, links, removing=removing) for child in path.iterdir())
    elif info.st_nlink > 1:
        key = (info.st_dev, info.st_ino)
        links[key] += 1
        if links[key] != (info.st_nlink if removing else 1):
            return 0
    return total


def display(n):
    return f"{n / 2**30:.3f} GiB" if n >= 2**30 else f"{n / 2**20:.2f} MiB"


def real_dir(path):
    return path.resolve() == path and path.is_dir()


def caches(root):
    # Never clean a whole build tree. Saved controls often live beside intermediates.
    build = root / "build"
    derived = [build / name for name in ("DerivedData", "DerivedData-iOSTests", "OfflineQC")]
    swift = Path("Packages/UpcelloRuntime/.build/out")
    packages = [root / swift]
    if real_dir(build / "benchmarks"):
        for run in (build / "benchmarks").iterdir():
            if DATED.fullmatch(run.name) and real_dir(run):
                for snapshot in run.iterdir():
                    if real_dir(snapshot):
                        derived.append(snapshot / "build/DerivedData")
                        packages.append(snapshot / swift)
    paths = [build / "metal/ModuleCache"]
    for base in derived + packages:
        paths.extend(base / name for name in CACHE_NAMES)
    paths.extend(base / "Build/Intermediates.noindex" for base in derived)
    paths.extend(base / "Intermediates.noindex" for base in packages)
    return sorted(path for path in paths if real_dir(path))


def report(path):
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


def verify_baseline(suite, scenes):
    """A missing or corrupted newest suite must never cause an older one to be lost."""
    for scene, row in scenes.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", scene) or not isinstance(row, dict):
            raise ValueError(f"Invalid scene in {suite}")
        checks = row.get("exact_checks")
        if not isinstance(checks, dict) or len(checks) != 4 or not all(v is True for v in checks.values()):
            raise ValueError(f"Missing exact checks in {suite / scene}")
        for key in OUTPUTS:
            path = suite / scene / f"{key}.f32"
            record = row.get(key)
            if not isinstance(record, dict) or not path.is_file() or path.resolve() != path:
                raise ValueError(f"Missing or unsafe baseline output {path}")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != record.get("sha256"):
                    raise ValueError(f"Baseline hash mismatch for {path}")


def qc_plan(root, legacy):
    dumps = root / "golden-dumps"
    runs = {}
    if real_dir(dumps):
        for run in sorted(dumps.iterdir()):
            if DATED.fullmatch(run.name) and real_dir(run) and real_dir(run / "suite"):
                receipt = run / "suite/results.json"
                if receipt.is_file() and not receipt.is_symlink():
                    runs[run] = report(receipt)
    for name in legacy:
        if not DATED.fullmatch(name) or not real_dir(dumps / name) or not real_dir(dumps):
            raise ValueError(f"Expected an existing dated QC run name, got {name!r}")
        runs.setdefault(dumps / name, {})

    def passed(data):
        return data.get("complete") is True and data.get("passed") is True and data.get("cli_sha256")

    exact = [p for p, data in runs.items() if passed(data) and data.get("require_exact") is True]
    if not exact:
        print("No validated exact suite found. Keeping all QC files.")
        return []
    newest = max(exact, key=lambda p: (p.name[-8:], (p / "suite/results.json").stat().st_mtime_ns))
    suite = newest / "suite"
    cutoff = (suite / "results.json").stat().st_mtime_ns
    print(f"Retaining {newest.relative_to(root)} and all newer files.")
    scenes = runs[newest].get("scenes")
    if not isinstance(scenes, dict) or not scenes:
        raise ValueError("Missing baseline scene records")
    verify_baseline(suite, scenes)

    targets = []
    for run, data in runs.items():
        if run == newest or run.name[-8:] > newest.name[-8:] or (run / ".keep").exists():
            continue
        if not passed(data) and run.name not in legacy:
            continue
        entries = list(run.rglob("*"))
        # A run is one unit. Protect unfinished work, newer exports and linked folders.
        if any(f.is_symlink() or f.name == ".git" for f in entries):
            continue
        files = [f for f in entries if f.is_file()]
        if any(f.stat().st_mtime_ns >= cutoff for f in files):
            continue
        receipts = [report(f) for f in files if f.name == "results.json"]
        # Only expressly named legacy runs can lack completion fields.
        if any(not d or d.get("complete", run.name in legacy) is not True
               or d.get("passed", run.name in legacy) is not True for d in receipts):
            continue
        targets.extend(f for f in files if f.suffix in RAW)
    return sorted(targets)


def remove(root, paths):
    # Protect even force-added files under normally ignored paths.
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    targets = set(paths)
    for name in filter(None, tracked):
        path = root / name
        if path in targets or targets.intersection(path.parents):
            raise ValueError(f"Refusing to delete tracked file {name}")
    for path in paths:
        if not path.is_relative_to(root) or path == root or path.resolve() != path:
            raise ValueError(f"Unsafe cleanup path {path}")
    for path in paths:
        # QC cleanup is always file by file, even if a path changed after preview.
        if path.is_relative_to(root / "golden-dumps"):
            path.unlink()
        else:
            shutil.rmtree(path)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="./scripts/dev.sh", allow_abbrev=False)
    parser.add_argument("command", choices=("storage", "clean", "prune-qc"))
    parser.add_argument("--apply", action="store_true", help="Delete the listed targets (default is preview)")
    parser.add_argument("--legacy-run", action="append", default=[], metavar="NAME",
                        help="Also consider a reviewed dated run predating pass/fail receipts")
    args = parser.parse_args(argv)
    if args.command == "storage" and args.apply:
        parser.error("storage is read-only")
    if args.command == "clean" and args.legacy_run:
        parser.error("--legacy-run applies only to QC")
    if args.command == "storage":
        links = Counter()
        usage = sorted(((size(p, links), p.name) for p in ROOT.iterdir()), reverse=True)
        for n, name in usage:
            if n >= 2**20:
                print(f"{display(n):>13}  {name}")
        print(f"Checkout {display(sum(n for n, _ in usage))}, volume free {display(shutil.disk_usage(ROOT).free)}")
    paths = []
    if args.command != "prune-qc":
        paths.extend(caches(ROOT))
    if args.command != "clean":
        paths.extend(qc_plan(ROOT, args.legacy_run))
    groups = {}
    links = Counter()
    for path in paths:
        rel = path.relative_to(ROOT)
        label = rel if rel.parts[0] != "golden-dumps" else Path(*rel.parts[:2])
        groups[label] = groups.get(label, 0) + size(path, links, removing=True)
    for label, n in groups.items():
        if args.command != "storage" or label.parts[0] == "golden-dumps":
            print(f"{display(n):>13}  {label}")
    total = sum(groups.values())
    if args.command == "storage":
        qc = sum(n for label, n in groups.items() if label.parts[0] == "golden-dumps")
        print(f"Reclaimable estimate {display(total)} (clean {display(total-qc)}, prune-qc {display(qc)})")
    elif not args.apply:
        print(f"Preview only. {len(paths)} targets, {display(total)}. Add --apply to delete.")
    elif paths:
        remove(ROOT, paths)
        print(f"Removed {len(paths)} targets, {display(total)} allocated. Actual free space may differ.")
    else:
        print("Nothing to remove.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Maintenance stopped. {error}")
