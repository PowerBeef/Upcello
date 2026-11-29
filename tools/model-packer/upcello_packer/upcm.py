"""UPCM v1 `.upcello` binary container writer, reader, verifier, and streaming packer.

Binary Layout (little-endian, 16 KiB page-aligned slabs for zero-copy mmap):
  [0 .. 64)                      64-byte UPCMHeader:
                                   0..8   : magic = b"UPCM\\0\\0\\0\\x01"
                                   8..12  : uint32 format_version (= 1)
                                   12..16 : uint32 tier_id (1=Compact, 2=Studio, 3=Reference)
                                   16..24 : uint64 total_file_bytes
                                   24..32 : uint64 manifest_offset
                                   32..40 : uint64 manifest_length
                                   40..48 : uint64 chunk_table_offset
                                   48..52 : uint32 chunk_count (16 MiB chunks)
                                   52..56 : uint32 chunk_size (= 16 MiB)
                                   56..64 : uint64 payload_start_offset (16 KiB aligned)
  [64 .. 64 + 32*chunk_count)    ChunkSHA256Table: 32 bytes per chunk covering entire payload
                                 from `payload_start_offset .. total_file_bytes`.
  [manifest_offset .. +len)      UTF-8 canonical JSON manifest:
                                   - `format_version`, `tier_id`, `catalog_id`, `upstream_repo`,
                                     `upstream_revision`, `num_blocks`, `baked_timesteps`
                                   - `slabs`: list of `{group_id, offset, length}` (all 16 KiB aligned)
                                   - `tensors`: list of `{name, dtype, shape, strides, group_id,
                                     data_offset, data_bytes, scale_offset, scale_bytes,
                                     scale_block_k, fine_scale_offset, fine_scale_bytes}`
  [payload_start_offset .. EOF]  16 KiB-aligned slabs containing 128 B-aligned tensor planes!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np
import torch

from .prebake import (
    build_static_rope_tables,
    conv_oihw_to_hwio,
    fuse_qkv,
    prebake_block_conditioning,
    prebake_block_conditioning_from_table,
    prebake_out_conditioning,
    prune_vae_encoder_conv_out,
)
from .quantize import (
    quantize_w4_dual_scale_ue8m0,
    quantize_w4_hadamard_per_channel,
    quantize_w8a8_per_channel,
    tensor_to_bf16_bytes,
)
from .spec import (
    BAKED_TIMESTEPS,
    BLOCK_GROUP_SHARED,
    BLOCK_GROUP_VAE,
    CHUNK_HASH_SIZE,
    COMPACT_BOUNDARY_BLOCKS,
    HOSTED_MODELS_REPO,
    MTLTensorDataType,
    NUM_VISUAL_BLOCKS,
    PAGE_ALIGN,
    TENSOR_ALIGN,
    TIER_CATALOG_IDS,
    TierID,
    UPCM_FORMAT_VERSION,
    UPCM_HEADER_SIZE,
    UPCM_MAGIC,
    UPSTREAM_MODEL_REPO,
    align_up,
)

HEADER_STRUCT = struct.Struct("<8sIIQQQQIIQ")
assert HEADER_STRUCT.size == UPCM_HEADER_SIZE


@dataclass
class UPCMTensorEntry:
    name: str
    dtype: int
    shape: list[int]          # Metal dim order: innermost dim first (dim 0 = K or C)
    strides: list[int]        # Metal element strides (strides[0] == 1)
    group_id: int
    data_offset: int          # Absolute file byte offset (128 B aligned)
    data_bytes: int
    scale_offset: int = 0     # Optional UE8M0 scale plane offset (128 B aligned)
    scale_bytes: int = 0
    scale_block_k: int = 0    # 32 when UE8M0 present, else 0
    fine_scale_offset: int = 0
    fine_scale_bytes: int = 0


@dataclass
class UPCMSlabEntry:
    group_id: int
    offset: int               # 16 KiB aligned
    length: int               # 16 KiB aligned


@dataclass
class _PendingTensor:
    name: str
    dtype: MTLTensorDataType
    shape: list[int]
    strides: list[int]
    group_id: int
    data: bytes
    scale_data: bytes = b""
    scale_block_k: int = 0
    fine_scale_data: bytes = b""


class UPCMWriter:
    """Two-phase slab-streaming UPCM v1 `.upcello` file builder.

    Supports both in-memory small builds (unit tests) and low-RAM streaming builds
    where each 16 KiB-aligned slab is flushed to a temporary payload file immediately
    so packing a 5B model never exceeds ~2 GB host RAM.
    """

    def __init__(
        self,
        output_path: Path,
        tier: TierID,
        upstream_revision: str = "main",
        num_blocks: int = NUM_VISUAL_BLOCKS,
        baked_timesteps: list[float] | tuple[float, ...] = BAKED_TIMESTEPS,
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.tier = tier
        self.upstream_revision = upstream_revision
        self.num_blocks = num_blocks
        self.baked_timesteps = [float(t) for t in baked_timesteps]
        self.extra_metadata = extra_metadata or {}

        self._tmp_payload_path = self.output_path.with_suffix(".upcello.payload.tmp")
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._payload_fh = open(self._tmp_payload_path, "wb")
        self._payload_cursor = 0  # Relative to payload_start_offset
        self._slabs: list[UPCMSlabEntry] = []
        self._tensors_rel: list[UPCMTensorEntry] = []
        self._finalized = False

    def __enter__(self) -> UPCMWriter:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close(cleanup_temp=not self._finalized)

    def close(self, cleanup_temp: bool = False) -> None:
        if not self._payload_fh.closed:
            self._payload_fh.close()
        if cleanup_temp:
            self._tmp_payload_path.unlink(missing_ok=True)

    def add_slab(self, group_id: int, tensors: list[_PendingTensor]) -> None:
        """Write one 16 KiB-aligned slab (e.g., Shared, VAE, or DiT block `i`)."""
        slab_start = align_up(self._payload_cursor, PAGE_ALIGN)
        if slab_start > self._payload_cursor:
            self._payload_fh.write(b"\x00" * (slab_start - self._payload_cursor))
            self._payload_cursor = slab_start

        for item in tensors:
            # All INT4 tensors align data_offset to 16 KiB (vm.pagesize) so Metal 4.1 can
            # bind a zero-copy `bytesNoCopy` buffer with data plane offset == 0 (immune to the
            # macOS 27.2 MTLTensorBufferAttachments / Int4 non-zero offset bug).
            data_align = PAGE_ALIGN if (item.dtype == MTLTensorDataType.INT4 or len(item.scale_data) > 0) else TENSOR_ALIGN
            data_off = align_up(self._payload_cursor, data_align)
            if data_off > self._payload_cursor:
                self._payload_fh.write(b"\x00" * (data_off - self._payload_cursor))
                self._payload_cursor = data_off
            self._payload_fh.write(item.data)
            self._payload_cursor += len(item.data)

            scale_off = 0
            scale_len = len(item.scale_data)
            if scale_len > 0:
                scale_off = align_up(self._payload_cursor, TENSOR_ALIGN)
                if scale_off > self._payload_cursor:
                    self._payload_fh.write(b"\x00" * (scale_off - self._payload_cursor))
                    self._payload_cursor = scale_off
                self._payload_fh.write(item.scale_data)
                self._payload_cursor += scale_len

            fine_off = 0
            fine_len = len(item.fine_scale_data)
            if fine_len > 0:
                fine_off = align_up(self._payload_cursor, TENSOR_ALIGN)
                if fine_off > self._payload_cursor:
                    self._payload_fh.write(b"\x00" * (fine_off - self._payload_cursor))
                    self._payload_cursor = fine_off
                self._payload_fh.write(item.fine_scale_data)
                self._payload_cursor += fine_len

            self._tensors_rel.append(
                UPCMTensorEntry(
                    name=item.name,
                    dtype=int(item.dtype),
                    shape=list(item.shape),
                    strides=list(item.strides),
                    group_id=group_id,
                    data_offset=data_off,
                    data_bytes=len(item.data),
                    scale_offset=scale_off,
                    scale_bytes=scale_len,
                    scale_block_k=item.scale_block_k,
                    fine_scale_offset=fine_off,
                    fine_scale_bytes=fine_len,
                )
            )

        slab_end = align_up(self._payload_cursor, PAGE_ALIGN)
        if slab_end > self._payload_cursor:
            self._payload_fh.write(b"\x00" * (slab_end - self._payload_cursor))
            self._payload_cursor = slab_end

        self._slabs.append(UPCMSlabEntry(group_id=group_id, offset=slab_start, length=slab_end - slab_start))

    def finalize(self) -> dict[str, Any]:
        """Compute chunk SHA-256 table, prepend header + JSON manifest, and atomically publish."""
        self._payload_fh.flush()
        self._payload_fh.close()

        payload_bytes = self._payload_cursor
        chunk_count = max(1, (payload_bytes + CHUNK_HASH_SIZE - 1) // CHUNK_HASH_SIZE)
        chunk_table_offset = UPCM_HEADER_SIZE
        chunk_table_bytes = chunk_count * 32
        manifest_offset = align_up(chunk_table_offset + chunk_table_bytes, 64)

        # Resolve final payload_start_offset until exact convergence
        payload_start = align_up(manifest_offset + 65_536, PAGE_ALIGN)
        converged = False
        manifest_bytes = b""
        for _ in range(16):
            abs_slabs = [
                UPCMSlabEntry(group_id=s.group_id, offset=s.offset + payload_start, length=s.length)
                for s in self._slabs
            ]
            abs_tensors = [
                UPCMTensorEntry(
                    name=t.name,
                    dtype=t.dtype,
                    shape=t.shape,
                    strides=t.strides,
                    group_id=t.group_id,
                    data_offset=t.data_offset + payload_start,
                    data_bytes=t.data_bytes,
                    scale_offset=(t.scale_offset + payload_start) if t.scale_bytes > 0 else 0,
                    scale_bytes=t.scale_bytes,
                    scale_block_k=t.scale_block_k,
                    fine_scale_offset=(t.fine_scale_offset + payload_start) if t.fine_scale_bytes > 0 else 0,
                    fine_scale_bytes=t.fine_scale_bytes,
                )
                for t in self._tensors_rel
            ]
            manifest_obj: dict[str, Any] = {
                "format_version": UPCM_FORMAT_VERSION,
                "tier_id": int(self.tier),
                "catalog_id": TIER_CATALOG_IDS[self.tier],
                "upstream_repo": UPSTREAM_MODEL_REPO,
                "upstream_revision": self.upstream_revision,
                "hosted_repo": HOSTED_MODELS_REPO,
                "num_blocks": self.num_blocks,
                "baked_timesteps": list(self.baked_timesteps),
                "metadata": self.extra_metadata,
                "slabs": [asdict(s) for s in abs_slabs],
                "tensors": [asdict(t) for t in abs_tensors],
            }
            manifest_bytes = json.dumps(manifest_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
            needed = align_up(manifest_offset + len(manifest_bytes), PAGE_ALIGN)
            if needed == payload_start:
                converged = True
                break
            payload_start = needed
        if not converged:
            raise RuntimeError("UPCMWriter failed to converge payload_start_offset.")

        # Hash payload in 16 MiB chunks
        chunk_hashes = bytearray()
        with open(self._tmp_payload_path, "rb") as pf:
            if payload_bytes == 0:
                chunk_hashes.extend(hashlib.sha256(b"").digest())
            else:
                remaining = payload_bytes
                while remaining > 0:
                    to_read = min(CHUNK_HASH_SIZE, remaining)
                    buf = pf.read(to_read)
                    if len(buf) != to_read:
                        raise IOError("Unexpected EOF reading UPCM temporary payload")
                    chunk_hashes.extend(hashlib.sha256(buf).digest())
                    remaining -= to_read

        total_file_bytes = payload_start + payload_bytes
        header_bytes = HEADER_STRUCT.pack(
            UPCM_MAGIC,
            UPCM_FORMAT_VERSION,
            int(self.tier),
            total_file_bytes,
            manifest_offset,
            len(manifest_bytes),
            chunk_table_offset,
            chunk_count,
            CHUNK_HASH_SIZE,
            payload_start,
        )

        tmp_final = self.output_path.with_suffix(".upcello.final.tmp")
        full_sha = hashlib.sha256()
        with open(tmp_final, "wb") as out_fh:
            out_fh.write(header_bytes)
            full_sha.update(header_bytes)

            out_fh.write(chunk_hashes)
            full_sha.update(chunk_hashes)

            pad1 = manifest_offset - (UPCM_HEADER_SIZE + len(chunk_hashes))
            if pad1 > 0:
                z1 = b"\x00" * pad1
                out_fh.write(z1)
                full_sha.update(z1)

            out_fh.write(manifest_bytes)
            full_sha.update(manifest_bytes)

            pad2 = payload_start - (manifest_offset + len(manifest_bytes))
            if pad2 > 0:
                z2 = b"\x00" * pad2
                out_fh.write(z2)
                full_sha.update(z2)

            with open(self._tmp_payload_path, "rb") as pf:
                while True:
                    block = pf.read(4 * 1024 * 1024)
                    if not block:
                        break
                    out_fh.write(block)
                    full_sha.update(block)

        self._tmp_payload_path.unlink(missing_ok=True)
        tmp_final.replace(self.output_path)
        self._finalized = True

        return {
            "path": str(self.output_path),
            "catalog_id": TIER_CATALOG_IDS[self.tier],
            "tier_id": int(self.tier),
            "size_bytes": total_file_bytes,
            "sha256": full_sha.hexdigest(),
            "chunk_count": chunk_count,
            "tensor_count": len(self._tensors_rel),
            "slab_count": len(self._slabs),
        }


def verify_upcm_file(path: Path) -> dict[str, Any]:
    """Verify magic, alignment invariants (16 KiB slabs / 128 B tensors), and all chunk SHA-256s."""
    file_path = Path(path)
    actual_size = file_path.stat().st_size
    if actual_size < UPCM_HEADER_SIZE:
        raise ValueError(f"File too small for UPCM header: {actual_size} bytes")

    with open(file_path, "rb") as fh:
        raw_header = fh.read(UPCM_HEADER_SIZE)
        (
            magic,
            format_version,
            tier_id,
            total_bytes,
            manifest_offset,
            manifest_len,
            chunk_table_offset,
            chunk_count,
            chunk_size,
            payload_start,
        ) = HEADER_STRUCT.unpack(raw_header)

        if magic != UPCM_MAGIC:
            raise ValueError(f"Invalid UPCM magic: {magic!r}")
        if format_version != UPCM_FORMAT_VERSION:
            raise ValueError(f"Unsupported UPCM format version: {format_version}")
        if total_bytes != actual_size:
            raise ValueError(f"Header total_bytes ({total_bytes}) != actual size ({actual_size})")
        if payload_start < UPCM_HEADER_SIZE or payload_start > total_bytes or payload_start % PAGE_ALIGN != 0:
            raise ValueError(f"payload_start ({payload_start}) is invalid or not 16 KiB aligned")
        if chunk_size == 0:
            raise ValueError("Invalid UPCM chunk_size == 0")
        payload_bytes = total_bytes - payload_start
        expected_chunks = 1 if payload_bytes == 0 else (payload_bytes + chunk_size - 1) // chunk_size
        if chunk_count != expected_chunks:
            raise ValueError(f"UPCM chunk_count ({chunk_count}) != expected ({expected_chunks})")
        if chunk_table_offset < UPCM_HEADER_SIZE or chunk_table_offset + chunk_count * 32 > payload_start:
            raise ValueError("UPCM chunk table exceeds header/manifest region")
        if manifest_len == 0 or manifest_offset < UPCM_HEADER_SIZE or manifest_offset + manifest_len > payload_start:
            raise ValueError("UPCM manifest exceeds header/manifest region")

        fh.seek(chunk_table_offset)
        expected_hashes = [fh.read(32) for _ in range(chunk_count)]

        fh.seek(manifest_offset)
        manifest = json.loads(fh.read(manifest_len).decode("utf-8"))

        for slab in manifest["slabs"]:
            if slab["offset"] % PAGE_ALIGN != 0 or slab["length"] % PAGE_ALIGN != 0:
                raise ValueError(f"Unaligned slab: {slab}")
            if slab["offset"] < payload_start or slab["offset"] + slab["length"] > total_bytes:
                raise ValueError(f"Slab outside payload bounds: {slab}")

        for tensor in manifest["tensors"]:
            if tensor["data_offset"] % TENSOR_ALIGN != 0:
                raise ValueError(f"Tensor {tensor['name']} data_offset not 128 B aligned")
            if tensor["data_offset"] < payload_start or tensor["data_offset"] + tensor["data_bytes"] > total_bytes:
                raise ValueError(f"Tensor {tensor['name']} data span exceeds EOF")
            if tensor["dtype"] == int(MTLTensorDataType.INT4) or tensor["scale_bytes"] > 0:
                if tensor["data_offset"] % PAGE_ALIGN != 0:
                    raise ValueError(f"INT4 tensor {tensor['name']} data_offset not 16 KiB aligned")
            if tensor["scale_bytes"] > 0:
                if tensor["scale_offset"] % TENSOR_ALIGN != 0:
                    raise ValueError(f"Tensor {tensor['name']} scale_offset not 128 B aligned")
                if tensor["scale_offset"] < payload_start or tensor["scale_offset"] + tensor["scale_bytes"] > total_bytes:
                    raise ValueError(f"Tensor {tensor['name']} scale span exceeds EOF")
            if tensor["fine_scale_bytes"] > 0:
                if tensor["fine_scale_offset"] % TENSOR_ALIGN != 0:
                    raise ValueError(f"Tensor {tensor['name']} fine_scale_offset not 128 B aligned")
                if tensor["fine_scale_offset"] < payload_start or tensor["fine_scale_offset"] + tensor["fine_scale_bytes"] > total_bytes:
                    raise ValueError(f"Tensor {tensor['name']} fine_scale span exceeds EOF")

        fh.seek(payload_start)
        payload_remaining = total_bytes - payload_start
        for idx in range(chunk_count):
            to_read = min(chunk_size, payload_remaining) if payload_remaining > 0 else 0
            data = fh.read(to_read)
            digest = hashlib.sha256(data).digest()
            if digest != expected_hashes[idx]:
                raise ValueError(f"Chunk {idx} SHA-256 mismatch!")
            payload_remaining -= to_read

    return {
        "valid": True,
        "catalog_id": manifest["catalog_id"],
        "tier_id": tier_id,
        "size_bytes": actual_size,
        "chunk_count": chunk_count,
        "slab_count": len(manifest["slabs"]),
        "tensor_count": len(manifest["tensors"]),
        "manifest": manifest,
    }


def _pending_fp32(name: str, arr: np.ndarray, group_id: int) -> _PendingTensor:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    shape_metal = list(reversed(a.shape))
    strides = [1]
    for dim in shape_metal[:-1]:
        strides.append(strides[-1] * dim)
    return _PendingTensor(
        name=name,
        dtype=MTLTensorDataType.FLOAT32,
        shape=shape_metal,
        strides=strides,
        group_id=group_id,
        data=a.tobytes(),
    )


def _pending_bf16(name: str, tensor: torch.Tensor, group_id: int) -> _PendingTensor:
    shape_metal = list(reversed(tuple(tensor.shape)))
    strides = [1]
    for dim in shape_metal[:-1]:
        strides.append(strides[-1] * dim)
    return _PendingTensor(
        name=name,
        dtype=MTLTensorDataType.BFLOAT16,
        shape=shape_metal,
        strides=strides,
        group_id=group_id,
        data=tensor_to_bf16_bytes(tensor),
    )


def _pending_linear_weight(
    name: str,
    weight: torch.Tensor,
    tier: TierID,
    block_idx: int,
    act_absmax: torch.Tensor | None = None,
    device: str | torch.device = "cpu",
    is_attention: bool = False,
) -> list[_PendingTensor]:
    """Pack a DiT 2D linear weight `[N, K]` (Metal shape `[K, N]`, `transpose_right=true`).

    Verified tier recipes:
      - `REFERENCE`: Lossless BF16.
      - `STUDIO`: All 50 blocks SmoothQuant `W8A8` (`int8 x int8 -> int32`).
      - `COMPACT`: All 50 Attention projections (`qkv`, `out`) + boundary FFNs (`0..2, 47..49`)
        in SmoothQuant `W8A8`; bulk FFNs (`3..46`) in Clip-Optimized `FWHT-128` `W4A8`
        (`int8 x int4 -> int32`, 25.7 TOPS, 37.20 dB PSNR / 0.9793 SSIM, 2.88 GB).
    """
    n, k = int(weight.shape[0]), int(weight.shape[1])

    if tier == TierID.REFERENCE:
        return [_pending_bf16(name, weight, group_id=block_idx)]

    use_w8a8 = (tier == TierID.STUDIO) or is_attention or (block_idx in COMPACT_BOUNDARY_BLOCKS)
    if use_w8a8:
        q8 = quantize_w8a8_per_channel(weight, act_absmax=act_absmax)
        items = [
            _PendingTensor(
                name=name,
                dtype=MTLTensorDataType.INT8,
                shape=[k, n],
                strides=[1, k],
                group_id=block_idx,
                data=q8.data_i8.tobytes(),
                fine_scale_data=q8.ch_scale.tobytes(),
            ),
            _pending_fp32(f"{name}.smooth_scale", q8.smooth_scale, group_id=block_idx),
        ]
        return items

    # Compact bulk FFN block (3..46): Clip-Optimized FWHT-128 W4A8 (`int8 x int4 -> int32`, zero UE8M0)
    fwht_blk = 128 if (k % 128 == 0) else 64
    packed_i4, ch_scale = quantize_w4_hadamard_per_channel(weight, block_size=fwht_blk, device=device)
    return [
        _PendingTensor(
            name=name,
            dtype=MTLTensorDataType.INT4,
            shape=[k, n],
            strides=[1, k],
            group_id=block_idx,
            data=packed_i4.tobytes(),
            scale_data=b"",
            scale_block_k=0,
            fine_scale_data=ch_scale.tobytes(),
        )
    ]


class _ShardedSafetensorsReader:
    """Low-RAM lazy reader over a Hugging Face safetensors directory (sharded or single)."""

    def __init__(self, subdir: Path) -> None:
        from safetensors import safe_open

        self._handles: dict[Path, Any] = {}
        self._key_to_file: dict[str, Path] = {}

        index_path = subdir / "diffusion_pytorch_model.safetensors.index.json"
        single_path = subdir / "diffusion_pytorch_model.safetensors"
        if index_path.exists():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map: dict[str, str] = index["weight_map"]
            for key, shard_name in weight_map.items():
                shard_path = subdir / shard_name
                self._key_to_file[key] = shard_path
                if shard_path not in self._handles:
                    self._handles[shard_path] = safe_open(str(shard_path), framework="pt", device="cpu")
        elif single_path.exists():
            h = safe_open(str(single_path), framework="pt", device="cpu")
            self._handles[single_path] = h
            for key in h.keys():
                self._key_to_file[key] = single_path
        else:
            raise FileNotFoundError(f"No safetensors model found in {subdir}")

    def keys(self) -> list[str]:
        return sorted(self._key_to_file.keys())

    def has(self, key: str) -> bool:
        return key in self._key_to_file

    def get(self, key: str) -> torch.Tensor:
        shard_path = self._key_to_file[key]
        return self._handles[shard_path].get_tensor(key)

    def close(self) -> None:
        self._handles.clear()


def pack_kandinsky_checkpoint(
    source_dir: Path,
    output_path: Path,
    tier: TierID,
    upstream_revision: str = "main",
    calibration_absmax: dict[str, torch.Tensor] | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Streamingly pre-bake, quantize, and pack a Kandinsky-ImageSR-2.0 directory into UPCM v1."""
    source_dir = Path(source_dir)
    tr_config = json.loads((source_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
    num_blocks = int(tr_config["num_visual_blocks"])
    baked_timesteps = [float(t) for t in tr_config.get("baked_timesteps", BAKED_TIMESTEPS)]

    tr_reader = _ShardedSafetensorsReader(source_dir / "transformer")
    vae_reader = _ShardedSafetensorsReader(source_dir / "vae")
    cal = calibration_absmax or {}

    writer: UPCMWriter | None = None
    try:
        writer = UPCMWriter(
            output_path=output_path,
            tier=tier,
            upstream_revision=upstream_revision,
            num_blocks=num_blocks,
            baked_timesteps=baked_timesteps,
            extra_metadata={
                "model_dim": int(tr_config["model_dim"]),
                "ff_dim": int(tr_config["ff_dim"]),
                "axes_dims": list(tr_config["axes_dims"]),
                "baked_latent_size": int(tr_config.get("baked_latent_size", 128)),
                "baked_visual_modulation": bool(tr_config.get("baked_visual_modulation", False)),
                "calibrated_smoothquant": bool(len(cal) > 0),
                "compact_quant_scheme": "hybrid_attn8_ffn4_fwht128_w4a8",
                "fwht_block_size": 128 if int(tr_config["model_dim"]) % 128 == 0 else 64,
                "vae_scaling_factor": 0.3611,
                "vae_ignore_shift_factor": True,
            },
        )

        # --- Region 1: Shared pre-baked tables, static RoPE, patchify & unpatchify ---
        time_embed_table = tr_reader.get("time_embed_table")
        out_cond = prebake_out_conditioning(
            time_embed_table,
            tr_reader.get("out_layer.modulation.out_layer.weight"),
            tr_reader.get("out_layer.modulation.out_layer.bias"),
        )
        shared_tensors: list[_PendingTensor] = [
            _pending_fp32("baked_timesteps", np.asarray(baked_timesteps, dtype=np.float32), BLOCK_GROUP_SHARED),
            _pending_fp32("out_cond_table", out_cond.numpy(), BLOCK_GROUP_SHARED),
            _pending_bf16("visual_embeddings.in_layer.weight", tr_reader.get("visual_embeddings.in_layer.weight"), BLOCK_GROUP_SHARED),
            _pending_bf16("visual_embeddings.in_layer.bias", tr_reader.get("visual_embeddings.in_layer.bias"), BLOCK_GROUP_SHARED),
            _pending_bf16("out_layer.out_layer.weight", tr_reader.get("out_layer.out_layer.weight"), BLOCK_GROUP_SHARED),
            _pending_bf16("out_layer.out_layer.bias", tr_reader.get("out_layer.out_layer.bias"), BLOCK_GROUP_SHARED),
        ]
        baked_latent = int(tr_config.get("baked_latent_size", 128))
        grid_dim = max(1, baked_latent // 2)
        axes_dims = tuple(int(v) for v in tr_config["axes_dims"])
        for rope_name, rope_arr in build_static_rope_tables(
            grid_h=grid_dim,
            grid_w=grid_dim,
            axes_dims=(axes_dims[0], axes_dims[1], axes_dims[2]),
        ).items():
            shared_tensors.append(_pending_fp32(rope_name, rope_arr, BLOCK_GROUP_SHARED))

        # Pre-bake all block conditioning tables into the shared region (`[num_blocks, T, 7, D]` FP32)
        all_block_cond = []
        for i in range(num_blocks):
            p = f"visual_transformer_blocks.{i}"
            if tr_reader.has(f"{p}.visual_modulation_table"):
                bc = prebake_block_conditioning_from_table(
                    tr_reader.get(f"{p}.visual_modulation_table"),
                    tr_reader.get(f"{p}.xattn_bias_table"),
                )
            else:
                bc = prebake_block_conditioning(
                    time_embed_table,
                    tr_reader.get(f"{p}.visual_modulation.out_layer.weight"),
                    tr_reader.get(f"{p}.visual_modulation.out_layer.bias"),
                    tr_reader.get(f"{p}.xattn_bias_table"),
                )
            all_block_cond.append(bc)
        block_cond_stack = torch.stack(all_block_cond, dim=0)  # [num_blocks, T, 7, D]
        shared_tensors.append(_pending_fp32("block_cond_table", block_cond_stack.numpy(), BLOCK_GROUP_SHARED))
        del all_block_cond, block_cond_stack
        writer.add_slab(BLOCK_GROUP_SHARED, shared_tensors)
        del shared_tensors

        # --- Region 2: FLUX.1-schnell VAE (100% BF16, HWIO convs, pruned logvar, fused mid QKV) ---
        vae_tensors: list[_PendingTensor] = []
        vae_keys = set(vae_reader.keys())
        consumed_vae: set[str] = set()

        for side in ("encoder", "decoder"):
            mid_prefix = f"{side}.mid_block.attentions.0"
            if f"{mid_prefix}.to_q.weight" in vae_keys:
                w_qkv, b_qkv = fuse_qkv(
                    vae_reader.get(f"{mid_prefix}.to_q.weight"),
                    vae_reader.get(f"{mid_prefix}.to_k.weight"),
                    vae_reader.get(f"{mid_prefix}.to_v.weight"),
                    vae_reader.get(f"{mid_prefix}.to_q.bias"),
                    vae_reader.get(f"{mid_prefix}.to_k.bias"),
                    vae_reader.get(f"{mid_prefix}.to_v.bias"),
                )
                vae_tensors.append(_pending_bf16(f"vae.{mid_prefix}.to_qkv.weight", w_qkv, BLOCK_GROUP_VAE))
                vae_tensors.append(_pending_bf16(f"vae.{mid_prefix}.to_qkv.bias", b_qkv, BLOCK_GROUP_VAE))
                consumed_vae.update(
                    {
                        f"{mid_prefix}.to_q.weight", f"{mid_prefix}.to_k.weight", f"{mid_prefix}.to_v.weight",
                        f"{mid_prefix}.to_q.bias", f"{mid_prefix}.to_k.bias", f"{mid_prefix}.to_v.bias",
                    }
                )

        if "encoder.conv_out.weight" in vae_keys and "encoder.conv_out.bias" in vae_keys:
            w_out, b_out = prune_vae_encoder_conv_out(
                vae_reader.get("encoder.conv_out.weight"),
                vae_reader.get("encoder.conv_out.bias"),
            )
            vae_tensors.append(_pending_bf16("vae.encoder.conv_out.weight_hwio", conv_oihw_to_hwio(w_out), BLOCK_GROUP_VAE))
            vae_tensors.append(_pending_bf16("vae.encoder.conv_out.bias", b_out, BLOCK_GROUP_VAE))
            consumed_vae.update({"encoder.conv_out.weight", "encoder.conv_out.bias"})

        for key in sorted(vae_keys):
            if key in consumed_vae:
                continue
            t = vae_reader.get(key)
            if t.ndim == 4:
                vae_tensors.append(_pending_bf16(f"vae.{key}_hwio", conv_oihw_to_hwio(t), BLOCK_GROUP_VAE))
            else:
                vae_tensors.append(_pending_bf16(f"vae.{key}", t, BLOCK_GROUP_VAE))

        writer.add_slab(BLOCK_GROUP_VAE, vae_tensors)
        del vae_tensors

        # --- Region 3: 50 independent 16 KiB-aligned DiT block slabs (streamed one block at a time!) ---
        for i in range(num_blocks):
            p = f"visual_transformer_blocks.{i}"
            block_tensors: list[_PendingTensor] = []

            w_qkv, b_qkv = fuse_qkv(
                tr_reader.get(f"{p}.self_attention.to_query.weight"),
                tr_reader.get(f"{p}.self_attention.to_key.weight"),
                tr_reader.get(f"{p}.self_attention.to_value.weight"),
                tr_reader.get(f"{p}.self_attention.to_query.bias"),
                tr_reader.get(f"{p}.self_attention.to_key.bias"),
                tr_reader.get(f"{p}.self_attention.to_value.bias"),
            )
            block_tensors.extend(_pending_linear_weight(f"blk.{i}.attn.qkv.weight", w_qkv, tier, i, cal.get(f"blk.{i}.attn.in"), device=device, is_attention=True))
            block_tensors.append(_pending_bf16(f"blk.{i}.attn.qkv.bias", b_qkv, i))
            block_tensors.append(_pending_bf16(f"blk.{i}.attn.query_norm.weight", tr_reader.get(f"{p}.self_attention.query_norm.weight"), i))
            block_tensors.append(_pending_bf16(f"blk.{i}.attn.key_norm.weight", tr_reader.get(f"{p}.self_attention.key_norm.weight"), i))

            w_o = tr_reader.get(f"{p}.self_attention.out_layer.weight")
            b_o = tr_reader.get(f"{p}.self_attention.out_layer.bias")
            block_tensors.extend(_pending_linear_weight(f"blk.{i}.attn.out.weight", w_o, tier, i, cal.get(f"blk.{i}.attn.out_in"), device=device, is_attention=True))
            block_tensors.append(_pending_bf16(f"blk.{i}.attn.out.bias", b_o, i))

            w_ff_in = tr_reader.get(f"{p}.feed_forward.in_layer.weight")
            w_ff_out = tr_reader.get(f"{p}.feed_forward.out_layer.weight")
            block_tensors.extend(_pending_linear_weight(f"blk.{i}.ff.in.weight", w_ff_in, tier, i, cal.get(f"blk.{i}.ff.in"), device=device, is_attention=False))
            block_tensors.extend(_pending_linear_weight(f"blk.{i}.ff.out.weight", w_ff_out, tier, i, cal.get(f"blk.{i}.ff.out_in"), device=device, is_attention=False))

            writer.add_slab(i, block_tensors)
            del block_tensors, w_qkv, b_qkv, w_o, b_o, w_ff_in, w_ff_out

        return writer.finalize()
    finally:
        if writer is not None and not writer._finalized:
            writer.close(cleanup_temp=True)
        tr_reader.close()
        vae_reader.close()
