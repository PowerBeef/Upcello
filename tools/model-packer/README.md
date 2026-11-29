# Upcello Offline Model Packer (`tools/model-packer`)

Reproducibly converts a pinned revision of [`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) into page-aligned, chunk-SHA-256-verified **`UPCM` v1 `.upcello`** containers for Upcello's custom Metal 4.1 runtime (`Packages/UpcelloRuntime`).

## What It Does

1. **Bit-Exact AdaLN & Zero-Text Pre-Baking (`0.000000` error):** Supports both legacy unbaked (`visual_modulation`) and upstream pre-baked (`visual_modulation_table`, `26` baked timesteps spanning `×1`, `×2`, and `×4`) checkpoints; collapses all 50 blocks + `out_layer.modulation` + `xattn_bias_table` with `scale + 1.0` folded into `block_cond_table [50, T, 7, 2560]` + `out_cond_table [T, 2, 2560]` in FP32.
2. **FLUX.1 VAE Structural Optimization:** Prunes dead `encoder.conv_out` `logvar` channels `16..31`, fuses mid-block Q/K/V into `[1536, 512]`, and pre-transposes all Conv2d weights from `OIHW` to Metal MPP `HWIO` (`[kH, kW, C_in, C_out]`).
3. **Hardware-Verified Quantization Tiers (Live Apple10+ Silicon + Real `Kandinsky-ImageSR-2.0` Measured):**
   - **`studio` (`4.204 GB`, universal default):** All 50 DiT blocks in SmoothQuant unscaled `W8A8` (`int8_t × int8_t → int32_t` + FP32 per-channel scales; **`43.90–43.98 dB` PSNR / `0.993–0.994` SSIM / `0.57` Mean ΔE₀₀**, `1.53×` faster than BF16; runs with `512 MiB` bit-exact strip-tiled heap on 12 GB iOS/iPadOS and `768 MiB` full-res heap on 16 GB+ Macs/iPads).
   - **`reference` (`8.128 GB`, optional archival):** Pre-baked BF16 lossless (`26` baked timesteps supporting `×1`, `×2`, `×4`; **`48.15 dB` PSNR / `0.997` SSIM**).
4. **Zero-Copy `mmap` Alignment (`UPCM` v1):** Every slab is `16 KiB` (`vm.pagesize`) aligned; all tensor payloads and scale vectors are `128 B` aligned for zero-copy Metal 4.1 `MTLBuffer` binding.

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
