"""Local, reproducible inputs for host and physical-device verification."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms

ROOT = Path(__file__).resolve().parents[2]
CATALOG = json.loads((ROOT / "config/model-catalog.json").read_text())
REFERENCE = json.loads(Path(__file__).with_name("reference-model.json").read_text())
MODELS = {m["id"].removeprefix("kandinsky-sr2-"): m for m in [*CATALOG["models"], REFERENCE]}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metallib_sha256(cli: Path) -> str | None:
    """Follow the Release CLI's bundled-then-adjacent Metal library lookup."""
    base = cli.resolve().parent
    bundle = "UpcelloRuntime_UpcelloKernels.bundle"
    for root in (base / bundle, base.parent / "Resources" / bundle):
        if root.is_dir():
            resources = root / "Contents/Resources"
            for folder in (resources, root):
                for name in ("Shaders/UpcelloKernels.metallib", "UpcelloKernels.metallib"):
                    if (folder / name).is_file():
                        return sha256(folder / name)
            break
    for path in (base / "default.metallib", base / "UpcelloKernels.metallib",
                 base.parent / "Resources/default.metallib"):
        if path.is_file():
            return sha256(path)
    return None


def require_distinct_builds(cli: Path, control: Path) -> None:
    if sha256(cli) != sha256(control):
        return
    candidate, baseline = metallib_sha256(cli), metallib_sha256(control)
    if not candidate or not baseline or candidate == baseline:
        raise ValueError("Identical CLI executables require two distinct, identifiable Metal libraries")


def verify_models(directory: Path, tiers: list[str]) -> None:
    if not tiers or len(set(tiers)) != len(tiers) or not set(tiers) <= MODELS.keys():
        raise ValueError(f"Expected unique tiers from {list(MODELS)}, received {tiers}")
    for tier in tiers:
        model = MODELS[tier]
        path = directory / model["filename"]
        if not path.is_file() or path.stat().st_size != model["bytes"]:
            raise ValueError(f"Missing or incomplete {path} (expected {model['bytes']} bytes)")
    for tier in tiers:
        model = MODELS[tier]
        path = directory / model["filename"]
        if sha256(path) != model["sha256"]:
            raise ValueError(f"Catalog SHA-256 mismatch for {path}")


def prepare_oracle(source: Path, output: Path) -> None:
    if not source.is_file():
        raise ValueError(f"Missing {source}. Supply the packer x4/c4 NPZ via UPCELLO_GOLDEN_NPZ.")
    with np.load(source, allow_pickle=False) as z:
        if not {"bicubic", "tile_rgb", "baked_index", "timestep"} <= set(z.files):
            raise ValueError("Incomplete golden fixture")
        if z["baked_index"].item() != 19 or not np.isclose(z["timestep"].item(), 0.244, atol=1e-7, rtol=0):
            raise ValueError("Expected x4, creativity 4, timestep 0.244, baked index 19")
        tensors = {}
        for key in ("bicubic", "tile_rgb"):
            data = z[key]
            if data.shape != (1, 3, 1024, 1024) or data.dtype != np.float32 or not np.isfinite(data).all():
                raise ValueError(f"Invalid {key}. Expected finite float32 [1,3,1024,1024]")
            if data.min() < 0 or data.max() > 1:
                raise ValueError(f"{key} outside [0,1]")
            tensors[key] = data
    output.mkdir(parents=True, exist_ok=True)
    receipt = {"source": source.name, "sha256": sha256(source), "timestep": 0.244, "baked_index": 19}
    for key, data in tensors.items():
        path = output / f"golden_{key}.f32"
        data.tofile(path)
        receipt[path.name] = sha256(path)
    (output / "oracle.json").write_text(json.dumps(receipt, indent=2) + "\n")


def prepare_photos(output: Path) -> None:
    p3 = Path("/System/Library/ColorSync/Profiles/Display P3.icc")
    profile = p3.read_bytes()
    with Image.open(ROOT / "docs/images/sample-wildlife-4x.png") as src:
        img = ImageCms.profileToProfile(src.convert("RGB"), ImageCms.createProfile("sRGB"), str(p3))
    exif = Image.Exif()
    exif[0x010F] = "Upcello Test Camera"
    exif[0x8825] = {1: "N", 2: (45.0, 30.0, 6.0), 3: "W", 4: (73.0, 34.0, 1.0)}
    output.mkdir(parents=True, exist_ok=True)
    for size in ((384, 256), (1024, 1024)):
        path = output / f"wildlife_{size[0]}x{size[1]}.png"
        img.resize(size, Image.Resampling.LANCZOS).save(path, exif=exif, icc_profile=profile)
        with Image.open(path) as check:
            gps = check.getexif().get_ifd(0x8825)
            if not {1, 2, 3, 4} <= gps.keys() or check.info.get("icc_profile") != profile:
                raise ValueError(f"GPS or P3 fixture failed round trip: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, default=os.getenv("UPCELLO_GOLDEN_NPZ", "golden-dumps/golden_tile_arch_x4_c4.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("golden-dumps/prepared"))
    parser.add_argument("--device", action="store_true", help="Also prepare P3 and GPS fixtures")
    parser.add_argument("--verify-studio", type=Path, metavar="MODELS_DIR")
    args = parser.parse_args()
    try:
        if args.verify_studio:
            verify_models(args.verify_studio, ["studio"])
        prepare_oracle(args.npz, args.out_dir)
        if args.device:
            prepare_photos(args.out_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Prepared fixtures in {args.out_dir}")
