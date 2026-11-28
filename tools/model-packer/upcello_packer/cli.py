"""Command-line interface for `upcello-pack` (M1 offline model packer & oracle)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .oracle import dump_golden_reference
from .spec import TIER_CATALOG_IDS, TIER_FROM_NAME, UPSTREAM_MODEL_REPO, TierID
from .upcm import pack_kandinsky_checkpoint, verify_upcm_file


def _resolve_source_dir(source: str, revision: str) -> tuple[Path, str]:
    candidate = Path(source)
    if candidate.exists():
        return candidate, revision
    from huggingface_hub import snapshot_download

    local = Path(snapshot_download(repo_id=source, revision=revision))
    return local, revision


def cmd_pack(args: argparse.Namespace) -> int:
    source_dir, rev = _resolve_source_dir(args.source, args.revision)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tiers: list[TierID]
    if args.tier == "all":
        tiers = [TierID.COMPACT, TierID.STUDIO, TierID.REFERENCE]
    else:
        tiers = [TIER_FROM_NAME[args.tier]]

    results = []
    for tier in tiers:
        catalog_id = TIER_CATALOG_IDS[tier]
        out_file = out_dir / f"{catalog_id}.upcello"
        print(f"==> Packing {catalog_id} -> {out_file} ...", flush=True)
        info = pack_kandinsky_checkpoint(
            source_dir=source_dir,
            output_path=out_file,
            tier=tier,
            upstream_revision=rev,
        )
        print(
            f"    Packed {info['size_bytes'] / 1e9:.3f} GB "
            f"({info['tensor_count']} tensors, {info['slab_count']} slabs, sha256={info['sha256'][:16]}...)",
            flush=True,
        )
        verify_upcm_file(out_file)
        print("    Verified chunk SHA-256s and 16 KiB / 128 B alignment.", flush=True)
        results.append(info)

    manifest_out = out_dir / "pack-receipt.json"
    manifest_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"==> Wrote {manifest_out}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    info = verify_upcm_file(Path(args.file))
    summary = {k: v for k, v in info.items() if k != "manifest"}
    print(json.dumps(summary, indent=2))
    return 0


def cmd_golden(args: argparse.Namespace) -> int:
    source_dir, _ = _resolve_source_dir(args.source, args.revision)
    res = dump_golden_reference(
        source_dir=source_dir,
        image_path=Path(args.image),
        out_dir=Path(args.out_dir),
        scale=args.scale,
        creativity=args.creativity,
        device=args.device,
    )
    print(json.dumps(res, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="upcello-pack",
        description="Pre-bake, quantize, pack, and verify UPCM v1 .upcello containers for Kandinsky-ImageSR-2.0",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pack = sub.add_parser("pack", help="Pre-bake and pack Kandinsky-ImageSR-2.0 into .upcello containers")
    p_pack.add_argument("--source", default=UPSTREAM_MODEL_REPO, help="Local directory or HF repo ID")
    p_pack.add_argument("--revision", default="main", help="Pinned HF commit SHA or branch")
    p_pack.add_argument("--tier", choices=["compact", "studio", "reference", "all"], default="studio")
    p_pack.add_argument("--out-dir", required=True, help="Output directory for .upcello files")
    p_pack.set_defaults(func=cmd_pack)

    p_ver = sub.add_parser("verify", help="Verify a .upcello container's alignment and chunk SHA-256s")
    p_ver.add_argument("file", help="Path to .upcello file")
    p_ver.set_defaults(func=cmd_verify)

    p_gold = sub.add_parser("golden", help="Dump PyTorch BF16 golden parity tile intermediates")
    p_gold.add_argument("--source", default=UPSTREAM_MODEL_REPO)
    p_gold.add_argument("--revision", default="main")
    p_gold.add_argument("--image", required=True)
    p_gold.add_argument("--scale", type=int, choices=[2, 4], default=4)
    p_gold.add_argument("--creativity", type=int, choices=list(range(9)), default=4)
    p_gold.add_argument("--device", choices=["mps", "cpu"], default="mps")
    p_gold.add_argument("--out-dir", required=True)
    p_gold.set_defaults(func=cmd_golden)

    parsed = parser.parse_args(argv)
    return int(parsed.func(parsed))


if __name__ == "__main__":
    sys.exit(main())
