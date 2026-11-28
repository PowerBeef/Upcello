# Upcello Offline Model Packer (`tools/model-packer`)

Reproducibly converts a pinned revision of [`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) into page-aligned, chunk-SHA-256-verified **`UPCM` v1 `.upcello`** containers for Upcello's custom Metal 4.1 runtime (`Packages/UpcelloRuntime`).

## What It Does

1. **Bit-Exact AdaLN & Zero-Text Pre-Baking (`-2.316 GB`, `0.000000` error):** Evaluates all 50 `visual_modulation` layers and `out_layer.modulation` row-by-row across the 19 fixed `baked_timesteps`, discards the 197M dead cross-attention modulation parameters, bakes `scale + 1.0`, and writes `block_cond_table [50, 19, 7, 2560]` + `out_cond_table [19, 2, 2560]` in FP32 (`68.49 MB`).
2. **FLUX.1 VAE Structural Optimization:** Prunes dead `encoder.conv_out` `logvar` channels `16..31`, fuses mid-block Q/K/V into `[1536, 512]`, and pre-transposes all Conv2d weights from `OIHW` to Metal MPP `HWIO` (`[kH, kW, C_in, C_out]`).
3. **Hardware-Verified Quantization Tiers (Live Apple Silicon Tested):**
   - **`reference` (`8.10 GB`):** Pre-baked BF16 lossless.
   - **`studio` (`4.18 GB`):** All 50 DiT blocks in unscaled `W8A8` (`int8_t × int8_t → int32_t` + SmoothQuant + FP32 per-channel scales; `2.10×` faster than BF16, `2.87×` faster than MXFP8).
   - **`compact` (`2.56 GB`):** Boundary blocks `0..2, 47..49` in `W8A8` + bulk blocks `3..46` in **Dual-Scale `W4A16-BF16(UE8M0 blk-32)`** (`int4b_format` low-nibble-even two's complement, tightly packed `K / 32` B/row `UE8M0` scales, per-channel FP32 fine mantissa scale in `[1.0, 2.0)`).
4. **Zero-Copy `mmap` Alignment (`UPCM` v1):** Every slab is `16 KiB` (`vm.pagesize`) aligned; every multi-plane `Int4(UE8M0)` tensor's `data_offset` is `16 KiB` aligned (enabling zero-copy `offset == 0` binding immune to the macOS 27.2 `MTLTensorBufferAttachments` non-zero `Int4` offset bug); all other tensors and scale planes are `128 B` aligned.

## Usage

```sh
# 1. Install environment (Python 3.12 via uv)
uv sync --directory tools/model-packer --extra dev --python 3.12

# 2. Run unit tests
tools/model-packer/.venv/bin/pytest -v tools/model-packer/tests

# 3. Pack containers from Hugging Face (streams block-by-block; fits in 16 GB RAM)
tools/model-packer/.venv/bin/upcello-pack pack \
  --source kandinskylab/Kandinsky-ImageSR-2.0 \
  --tier studio \
  --out-dir ./Models

# 4. Verify container integrity & live Metal 4.1 zero-copy GPU roundtrip
tools/model-packer/.venv/bin/upcello-pack verify ./Models/kandinsky-sr2-studio.upcello
./build/DerivedData/Build/Products/Release/upcello verify-upcm \
  ./Models/kandinsky-sr2-studio.upcello \
  --w8 blk.0.ff.in.weight

# 5. Dump PyTorch BF16 golden parity tile intermediates (requires --extra oracle for diffusers)
uv sync --directory tools/model-packer --extra oracle --python 3.12
tools/model-packer/.venv/bin/upcello-pack golden \
  --source kandinskylab/Kandinsky-ImageSR-2.0 \
  --image ./sample.png --scale 4 --creativity 4 --out-dir ./golden-dumps
```
