"""Canonical UPCM v1 binary format and Kandinsky-ImageSR-2.0 constants.

All Metal tensor data type codes and alignment rules match Xcode 27.2
`MTLTensor.h` and live Apple Silicon (M6 / macOS 27.2, MTL_DEBUG_LAYER=1)
verification:
- File header, regions, and every DiT block slab: 16 KiB aligned (`vm.pagesize`).
- Tensor data plane & UE8M0 scale plane offsets: 128 B aligned.
- Multi-plane W4(UE8M0 blk-32) scale rows: tightly packed `K / 32` bytes per row
  (verified bit-exact on Apple M6 at `K=2560 -> 80 B/row` and `K=10240 -> 320 B/row`).
- NEVER pair `UE8M0` blockwise scales with `int32` matmul accumulation or `int8` weights.
"""

from __future__ import annotations

from enum import IntEnum

UPCM_MAGIC = b"UPCM\x00\x00\x00\x01"
UPCM_FORMAT_VERSION = 1
UPCM_HEADER_SIZE = 64

PAGE_ALIGN = 16_384          # Apple Silicon vm.pagesize (16 KiB)
TENSOR_ALIGN = 128           # MTLTensorBufferAttachments mandatory alignment
CHUNK_HASH_SIZE = 16 * 1024 * 1024  # 16 MiB resumable SHA-256 verification chunks

UPSTREAM_MODEL_REPO = "kandinskylab/Kandinsky-ImageSR-2.0"
HOSTED_MODELS_REPO = "PowerBeef02/Upcello-Models"


class MTLTensorDataType(IntEnum):
    """Exact numeric values from Xcode 27.2 Metal/MTLTensor.h."""

    NONE = 0
    FLOAT32 = 3
    FLOAT16 = 16
    INT8 = 45
    UINT8 = 49
    INT32 = 29
    BFLOAT16 = 121
    INT4 = 143
    UINT4 = 144
    METAL_FLOAT8_UE8M0 = 145


class TierID(IntEnum):
    COMPACT = 1    # kandinsky-sr2-compact: blks 3..46 Dual-Scale W4A16-BF16(UE8M0), 0..2 & 47..49 W8A8
    STUDIO = 2     # kandinsky-sr2-studio: all 50 blks unscaled W8A8 (int8 x int8 -> int32)
    REFERENCE = 3  # kandinsky-sr2-reference: all 50 blks pre-baked lossless BF16


TIER_CATALOG_IDS: dict[TierID, str] = {
    TierID.COMPACT: "kandinsky-sr2-compact",
    TierID.STUDIO: "kandinsky-sr2-studio",
    TierID.REFERENCE: "kandinsky-sr2-reference",
}

TIER_FROM_NAME: dict[str, TierID] = {
    "compact": TierID.COMPACT,
    "studio": TierID.STUDIO,
    "reference": TierID.REFERENCE,
}

# Kandinsky-ImageSR-2.0 exact mathematical constants (verified from safetensors & pipeline.py)
NUM_VISUAL_BLOCKS = 50
MODEL_DIM = 2560
FF_DIM = 10_240
NUM_HEADS = 20
HEAD_DIM = 128
AXES_DIMS = (32, 48, 48)
ROPE_MAX_PERIOD = 10_000.0
PATCH_SIZE = (1, 2, 2)
LATENT_CHANNELS = 16
BAKED_LATENT_SIZE = 128
HR_TILE_SIZE = 1024
TILE_OVERLAP = 0.25
MAX_OUTPUT_SIDE = 8192

# FLUX.1-schnell VAE scaling factor — STRICTLY IGNORE vae/config.json shift_factor (0.1159)!
VAE_SCALING_FACTOR = 0.3611

# All 26 baked timesteps in upstream Kandinsky-ImageSR-2.0 (supports x1, x2, and x4)
BAKED_TIMESTEPS: tuple[float, ...] = (
    0.0050, 0.0100, 0.0150, 0.0200, 0.0250, 0.0350, 0.0500,
    0.0700, 0.0860, 0.1000, 0.1180, 0.1340, 0.1500, 0.1700,
    0.1800, 0.1885, 0.2070, 0.2100, 0.2255, 0.2440, 0.2700,
    0.2780, 0.3000, 0.3120, 0.3460, 0.3800,
)

CREATIVITY_TO_TIMESTEP_X1: tuple[float, ...] = (
    0.0050, 0.0150, 0.0250, 0.0350, 0.0500, 0.0700, 0.0860, 0.1000, 0.1180,
)
CREATIVITY_TO_TIMESTEP_X2: tuple[float, ...] = (
    0.0700, 0.0860, 0.1180, 0.1340, 0.1500, 0.1800, 0.2100, 0.2700, 0.3000,
)
CREATIVITY_TO_TIMESTEP_X4: tuple[float, ...] = (
    0.1700, 0.1885, 0.2070, 0.2255, 0.2440, 0.2780, 0.3120, 0.3460, 0.3800,
)

# Boundary DiT blocks kept in W8A8 under the Compact tier (0..2 and 47..49)
COMPACT_BOUNDARY_BLOCKS: frozenset[int] = frozenset({0, 1, 2, 47, 48, 49})

# Block group identifiers in UPCM tensor directory
BLOCK_GROUP_SHARED = 255
BLOCK_GROUP_VAE = 254


def align_up(value: int, alignment: int) -> int:
    """Round `value` up to the next multiple of `alignment` (power of 2)."""
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)
