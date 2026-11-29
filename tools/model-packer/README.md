# Upcello Offline Model Packer (`tools/model-packer`)

Reproducibly converts a pinned revision of [`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) into page-aligned, chunk-SHA-256-verified **`UPCM` v1 `.upcello`** containers for Upcello's custom Metal 4.1 runtime (`Packages/UpcelloRuntime`).

## What It Does

1. **Bit-Exact AdaLN & Zero-Text Pre-Baking (`0.000000` error):** Supports both legacy unbaked (`visual_modulation`) and upstream pre-baked (`visual_modulation_table`, `26` baked timesteps spanning `×1`, `×2`, and `×4`) checkpoints; collapses all 50 blocks + `out_layer.modulation` + `xattn_bias_table` with `scale + 1.0` folded into `block_cond_table [50, T, 7, 2560]` + `out_cond_table [T, 2, 2560]` in FP32.
2. **FLUX.1 VAE Structural Optimization:** Prunes dead `encoder.conv_out` `logvar` channels `16..31`, fuses mid-block Q/K/V into `[1536, 512]`, and pre-transposes all Conv2d weights from `OIHW` to Metal MPP `HWIO` (`[kH, kW, C_in, C_out]`).
3. **Hardware-Verified Quantization Tiers (Live Apple M6 Silicon + Real `Kandinsky-ImageSR-2.0` Measured):**
   - **`reference` (`8.128 GB`):** Pre-baked BF16 lossless (`26` baked timesteps supporting `×1`, `×2`, `×4`).
   - **`studio` (`4.204 GB`):** All 50 DiT blocks in SmoothQuant unscaled `W8A8` (`int8_t × int8_t → int32_t` + FP32 per-channel scales; **`46.19 dB` PSNR / `0.9965` SSIM**, `2.10×` faster than BF16).
   - **`compact` (`3.049 GB`):** Hybrid Attention `W8A8` (all 50 blocks) + Boundary FFNs `W8A8` (`0..2, 47..49`) + Bulk FFNs (`3..46`) in **Clip-Optimized `FWHT-128` `W4A8`** (`int8_t × int4b_format → int32_t`, full `[-8, 7]` low-nibble-even two's complement, zero `UE8M0` scale plane; **`37.20 dB` PSNR / `0.9793` SSIM**, **`20.6–26.0 TOPS`**, `2.5×` faster than `UE8M0` `W4A16-BF16`).
4. **Zero-Copy `mmap` Alignment (`UPCM` v1):** Every slab is `16 KiB` (`vm.pagesize`) aligned; every multi-plane `Int4(UE8M0)` tensor's `data_offset` is `16 KiB` aligned (enabling zero-copy `offset == 0` binding immune to the macOS 27.2 `MTLTensorBufferAttachments` non-zero `Int4` offset bug); all other tensors and scale planes are `128 B` aligned.

## Usage

```sh
# 1. Install environment (Python 3.12 via uv)
uv sync --directory tools/model-packer --extra dev --python 3.12

# 2. Run unit tests
tools/model-packer/.venv/bin/pytest -v tools/model-packer/tests

# 3. Calibrate SmoothQuant scales, dump BF16 golden parity fixtures & evaluate quantization PSNR/SSIM
tools/model-packer/.venv/bin/upcello-pack eval \
  --source kandinskylab/Kandinsky-ImageSR-2.0 \
  --image ./sample.png \
  --device mps \
  --out-dir ./golden-dumps

# 4. Pack containers from Hugging Face (streams block-by-block; fits in 16 GB RAM)
tools/model-packer/.venv/bin/upcello-pack pack \
  --source kandinskylab/Kandinsky-ImageSR-2.0 \
  --calibration ./golden-dumps/smoothquant_absmax.pt \
  --tier all \
  --device mps \
  --out-dir ./Models

# 5. Verify container integrity & live Metal 4.1 zero-copy GPU roundtrip
tools/model-packer/.venv/bin/upcello-pack verify ./Models/kandinsky-sr2-studio.upcello
./build/DerivedData/Build/Products/Release/upcello verify-upcm \
  ./Models/kandinsky-sr2-studio.upcello \
  --w8 blk.0.ff.in.weight

# 6. Dump standalone PyTorch BF16 golden parity tile intermediates (zero diffusers dependency)
tools/model-packer/.venv/bin/upcello-pack golden \
  --source kandinskylab/Kandinsky-ImageSR-2.0 \
  --image ./sample.png --scale 4 --creativity 4 --device mps --out-dir ./golden-dumps
```
