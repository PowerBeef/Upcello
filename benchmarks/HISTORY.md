# Upcello Real-Silicon Benchmark Ledger (`benchmarks/HISTORY.md`)

All measurements below were captured directly on live Apple Silicon hardware using signed Release builds (`-O`, `wholemodule`, `SWIFT_STRICT_MEMORY_SAFETY = YES`, `MTLLanguageVersion4_1`). No extrapolated or simulated entries are recorded here.

---

## v1.0.1 iOS / iPadOS Verification - Physical iPhone 17 Pro (`Apple A19 Pro`, `12 GB`, `iOS 27.2.1`, `Xcode 27.2`)

- **Date:** 2026-11-29
- **Device & Build:** Physical `iPhone 17 Pro` (`iPhone18,1`, `Apple A19 Pro GPU`, `11.45 GiB` physical memory, `8.00 GiB` Metal recommended working set, `5.97 GiB` `os_proc_available_memory`, `iOS 27.2.1` build `24B156`), signed Release `UpcelloiOS` (`1.0.1`, build `101`).
- **Default Tier Architecture:** **`Studio` (`kandinsky-sr2-studio`, `4.20 GB` SmoothQuant `W8A8`)** is the universal default across macOS, iOS, and iPadOS. On 12 GB iPhones and iPads, `Studio` runs over the bit-exact **`512 MiB` strip-tiled placement heap** (`stripVsFullMaxAbsDiff = 0.0`), keeping dirty memory (`phys_footprint`) at **`613.7 MiB`** (`5.40 GiB` free headroom) while delivering **`43.98 dB` PSNR** and **`0.569` Mean ΔE₀₀** against PyTorch BF16.
- **Saved Regression Baseline:** [`benchmarks/baselines/iphone17pro-studio-1.0.1.json`](baselines/iphone17pro-studio-1.0.1.json)
- **Upstream & Cross-Silicon Quality Proof:** [`benchmarks/QUALITY_REPORT.md`](QUALITY_REPORT.md)

### 1. End-to-End `1024 × 1024` Tile Latency, Memory & Parity (`kandinsky-sr2-studio`)

| Hardware & Heap Mode | Disk Size | Activation Heap | Warm `MTL4Archive` PSO | VAE Enc (ms) | 50-Blk DiT (ms) | VAE Dec (ms) | Mean Total (ms) | Best Total (ms) | Eff. TFLOPS | Peak Dirty RAM | PSNR vs. BF16 | MS-SSIM | Mean ΔE₀₀ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **iPhone 17 Pro (`A19 Pro`) · `Studio` (Default)** | `4.20 GB` | `512 MiB` (Strip) | **`3.76 ms`** (`18.25 ms` init) | `1,901.87` | `5,507.98` | `4,105.81` | **`11,515.66`** | **`10,886.88`** | `4.89` (`5.17` best) | **`613.7 MiB`** (`5.40 GiB` free) | **`43.98 dB`** | **`0.99728`** | **`0.569`** |
| **iPhone 17 Pro (`A19 Pro`) · `Studio` (Full Heap)** | `4.20 GB` | `768 MiB` (Full) | **`3.65 ms`** (`8.91 ms` init) | `1,866.66` | `6,033.17` | `4,316.82` | `12,216.65` | `11,923.42` | `4.61` (`4.72` best) | `888.5 MiB` (`5.14 GiB` free) | **`43.98 dB`** | **`0.99728`** | **`0.569`** |

- **Bit-Exact `512 MiB` Strip vs. `768 MiB` Full-Res Equivalence:** `max_abs_diff = 0.0` (`100.00%` identical FP32 output across all `3,145,728` RGB values), while saving `274.8 MiB` of dirty RAM on 12 GB iOS devices.
- **Hardware Metal 4.1 Smoke (`UpcelloiOSTests`):** `W8A8` (`int8 × int8 -> int32`) = **`12.16 TOPS`** (`4.41 ms`, `maxErr = 0.0`); `W4A16-BF16(UE8M0)` = **`4.05 TFLOPS`** (`13.27 ms`, `maxErr = 0.0`); exact `erf` GELU verified (`1,853.9 ms` cold PSO compile vs. `3.65 - 3.76 ms` warm `MTL4Archive`).
- **Cross-Silicon Parity (iPhone 17 Pro `Apple10` vs. Apple M6 Mac `Apple11` on `Studio`):** `1024²` oracle tile = **`44.83 dB` PSNR**, **`0.99794` MS-SSIM**, **`0.467` Mean ΔE₀₀** (`89.7% < 1.0` JND, `98.0% < 2.0`, `99.7%` sharpness parity).

### 2. Ranked `MTL4CounterHeap` Kernel Hotspot Profile on `Apple A19 Pro` (`Studio` `512 MiB` Strip, `12,056.3 ms` GPU / `12,073.8 ms` Wall, `613.7 MiB` Dirty Footprint, `15` CBs)

| Kernel Bucket | Stage | Dispatches | GPU Time (ms) | Share | Effective Throughput |
|---|---|---:|---:|---:|---:|
| `vae_dec.conv3x3` | VAE Dec | `204` | `3,226.2` | `26.8%` | Native BF16 `MPPTensorOpsConvolution2d` (512 MiB strip) |
| `dit.flash_attn` | DiT | `50` | `1,598.3` | `13.3%` | Direct `MTLTensor` `Bk=64` FlashAttention |
| `dit.ff_out_w8_bf16` | DiT | `50` | `1,550.1` | `12.9%` | **`6.93 TOPS`** (SmoothQuant `int8 × int8 -> int32`) |
| `dit.ff_in_w8_bf16` | DiT | `50` | `1,197.9` | `9.9%` | **`8.96 TOPS`** (SmoothQuant `int8 × int8 -> int32`) |
| `vae_enc.conv3x3` | VAE Enc | `115` | `1,123.1` | `9.3%` | Native BF16 `MPPTensorOpsConvolution2d` |
| `dit.qkv_linear` | DiT | `50` | `825.1` | `6.8%` | **`9.76 TOPS`** (SmoothQuant `int8 × int8 -> int32`) |
| `vae_enc.mid_attn` | VAE Enc | `4` | `533.7` | `4.4%` | Direct `MTLTensor` `D=512` FlashAttention |
| `vae_dec.mid_attn` | VAE Dec | `4` | `525.6` | `4.4%` | Direct `MTLTensor` `D=512` FlashAttention |
| `vae_dec.groupnorm_silu` | VAE Dec | `257` | `396.9` | `3.3%` | Two-stage parallel Chan's GroupNorm |
| `dit.attn_out_linear` | DiT | `50` | `289.2` | `2.4%` | **`9.28 TOPS`** (SmoothQuant `int8 × int8 -> int32`) |
| `vae_enc.groupnorm_silu` | VAE Enc | `188` | `234.1` | `1.9%` | Two-stage parallel Chan's GroupNorm |
| Remaining 11 buckets | Mixed | `472` | `556.1` | `4.6%` | Quant, RoPE, Upsample, Strip Gather, Patchify, RGB I/O |

### 3. Real Photo Pipeline & Sustained 4K (`25`-Tile) Soak (`Studio` on Physical iPhone 17 Pro)

| Physical iPhone 17 Pro Test (`UpcelloiOSTests`) | Measured Receipt |
|---|---|
| **Real Display P3 Photo (`wildlife_384x256.png -> 1536×1024`, `×4`, 2 tiles)** | **`24.61 s`** GPU · GPS stripped (`true`) · Display P3 ICC & IPTC `DigitalSourceType` preserved · **`39.16 dB` PSNR / `0.99561` MS-SSIM / `0.660` Mean ΔE₀₀** (`83.6% < 1.0` JND, `99.9%` sharpness parity, `1.006×` seam ratio) vs. Apple M6 Mac `Studio` |
| **Forced `.critical` Thermal Pause & Per-Tile Checkpoint Resume** | Paused cleanly after Tile 1, persisted Hann ring + tile state to backup-excluded checkpoint, reloaded and resumed only Tile 2: **`max_abs_diff = 0.0` (`PSNR = inf`, `SSIM = 1.00000`, 100% bit-exact)** |
| **Sustained 4K Soak (`1024² -> 4096×4096`, `×4`, `5×5 = 25` tiles)** | **`338.56 s`** GPU (`340.53 s` wall, **`13.54 s/tile`** mean) · `1,258.3 MiB` (`1.23 GiB`) peak `phys_footprint` on `768 MiB` heap (`971.4 MiB` on `512 MiB` strip heap) · `4.83 - 5.15 GiB` `os_proc_available_memory` flat headroom across all 25 tiles · thermal `nominal` tiles 1..19, `fair` tiles 20..25 (never `.serious`/`.critical`, zero timeouts/Jetsam) · `1.037×` mean seam continuity across 28 boundaries |

---

## v1.0.0 / v1.0.1 macOS Release - Apple M6 (`macOS 27.2.1`, `16 GiB`, `Xcode 27.2`, `MetalToolchain 27B47`)

- **Date:** 2026-11-29
- **Release Binary:** Signed & notarized `Upcello.app/Contents/Helpers/upcello` (`1.0.0` / `1.0.1`)
- **Key Engine Optimization:** Replaced manual threadgroup scalar `K`/`V` copy loops and cross-SIMD barriers in `dit_flash_attention_d128` (`UpcelloDiTKernels.metal`) and `vae_mid_flash_attention_d512` (`UpcelloVAEKernels.metal`) with direct hardware `MTLTensor` slices (`Bk = 64`), cutting DiT FlashAttention latency in half (`1,450 ms -> 768 ms`) and reducing total Studio `1024²` tile latency by **`-18.9%`** (single-tile) / **`-15.9%`** (multi-run mean).
- **Saved Regression Baselines:** [`benchmarks/baselines/m6-studio-1.0.json`](baselines/m6-studio-1.0.json), [`benchmarks/baselines/m6-reference-1.0.json`](baselines/m6-reference-1.0.json)
- **Upstream Quality Proof:** [`benchmarks/QUALITY_REPORT.md`](QUALITY_REPORT.md)

### 1. End-to-End `1024 × 1024` Tile Latency & Upstream BF16 Parity (`56.279 TFLOPs/tile`)

| Tier (`UPCM` v1) | Disk Size | Activation Heap | Warm `MTL4Archive` PSO | VAE Enc (ms) | 50-Blk DiT (ms) | VAE Dec (ms) | Mean Total (ms) | Best Total (ms) | Eff. TFLOPS | PSNR vs. BF16 | MS-SSIM | Mean ΔE₀₀ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`kandinsky-sr2-studio`** *(Default)* | `4.20 GB` | `768 MiB` (Full) | `3.76 ms` (`8.93 ms` init) | `715.78` | `2,291.54` | `1,706.48` | **`4,713.79`** | **`4,527.73`** | **`11.94`** | **`43.90 dB`** | **`0.99732`** | **`0.566`** |
| **`kandinsky-sr2-reference`** *(Optional)* | `8.13 GB` | `768 MiB` (Full) | `2.44 ms` (`5.01 ms` init) | `772.63` | `4,831.86` | `1,596.95` | **`7,201.43`** | **`6,814.42`** | `7.81` | **`48.15 dB`** | **`0.99857`** | **`0.424`** |

### 2. Ranked `MTL4CounterHeap` Kernel Hotspot Profile (`Studio` W8A8, `4,537.4 ms` GPU / `4,544.0 ms` Wall, `848.7 MiB` / `0.83 GiB` Dirty RSS, `13` CBs)

Captured via `upcello bench --model Models/packed/kandinsky-sr2-studio.upcello --profile --warmup 1 --runs 3`:

| Kernel Bucket | Stage | Dispatches | GPU Time (ms) | Share | Effective Throughput |
|---|---|---:|---:|---:|---:|
| `vae_dec.conv3x3` | VAE Dec | `112` | `1,009.6` | `22.3%` | Native BF16 `MPPTensorOpsConvolution2d` |
| `dit.flash_attn` | DiT | `50` | `768.2` | `16.9%` | Direct `MTLTensor` `Bk=64` FlashAttention (2× faster vs. M2) |
| `dit.ff_out_w8_bf16` | DiT | `50` | `528.5` | `11.6%` | `20.32 TOPS` (`10.74 TFLOPs`) |
| `dit.ff_in_w8_bf16` | DiT | `50` | `391.9` | `8.6%` | **`27.40 TOPS`** (`10.74 TFLOPs`) |
| `vae_enc.conv3x3` | VAE Enc | `23` | `348.0` | `7.7%` | Native BF16 `MPPTensorOpsConvolution2d` |
| `dit.qkv_linear` | DiT | `50` | `294.0` | `6.5%` | **`27.39 TOPS`** (`8.05 TFLOPs`) |
| `vae_enc.mid_attn` | VAE Enc | `4` | `277.8` | `6.1%` | Direct `MTLTensor` `D=512` FlashAttention |
| `vae_dec.mid_attn` | VAE Dec | `4` | `274.2` | `6.0%` | Direct `MTLTensor` `D=512` FlashAttention |
| `vae_dec.groupnorm_silu` | VAE Dec | `135` | `200.3` | `4.4%` | Two-stage parallel Chan's GroupNorm |
| `vae_enc.groupnorm_silu` | VAE Enc | `66` | `139.7` | `3.1%` | Two-stage parallel Chan's GroupNorm |
| `dit.attn_out_linear` | DiT | `50` | `99.9` | `2.2%` | **`26.88 TOPS`** (`2.68 TFLOPs`) |
| Remaining 11 buckets | Mixed | `344` | `205.5` | `4.5%` | Quant/RoPE/Upsample/Patchify/RGB I/O |

### 3. Same-Model & Popular Alternatives Comparison on Apple M6 (`16 GiB`, `macOS 27.2.1`)

All entries below were measured sequentially on the same **Apple M6 (`16 GiB`, `macOS 27.2.1`)** host with no concurrent GPU workloads:

#### A. Same Model (`kandinskylab/Kandinsky-ImageSR-2.0` 4.6B + `FLUX.1` VAE) Across Runtimes (`256² -> 1024²` `×4` Tile)

| Runtime / Project on Apple M6 (`16 GiB`) | Precision & Memory Strategy | Mean Tile Time | Best Tile Time | Speedup vs. Stage-Offload | Memory Footprint on `16 GiB` Mac |
|---|---|---:|---:|---:|---|
| **Upcello `1.0.1` (`Studio`)** | Native Metal 4.1 SmoothQuant `W8A8` + zero-copy `UPCM` v1 | **`4.71 s`** | **`4.53 s`** | **`12.9×`** | **`5.03 GB` (`4.68 GiB` Metal working set; `0.83 GiB` dirty RSS)** |
| **Upcello `1.0.1` (`Reference`)** | Native Metal 4.1 lossless pre-baked `BF16` | **`7.20 s`** | **`6.81 s`** | **`8.4×`** | **`8.95 GB` (`8.34 GiB` Metal working set; `0.82 GiB` dirty RSS)** |
| **Block-Streaming PyTorch `2.15` MPS** | Per-block `BF16` streaming (`oracle.py`) | `34.19 s` | `29.99 s` | `1.8×` | `8.96 GiB` (`7.70 GiB` MPS driver + `1.27 GiB` RSS) |
| **ComfyUI / Diffusers Stage-Offload (`kandinsky-image-sr 1.1.1`\*)** | MPS-patched `BF16` + `enable_model_cpu_offload("mps")` | `60.67 s` | `47.06 s` | `1.0×` | `9.55 GiB` MPS driver + `8.10 GB` host weights |
| **Official `kandinsky-image-sr 1.1.1` Resident (`pipe.to("mps")`\*)** | Full resident `BF16` DiT + `FLUX.1` VAE | **`> 100 s` (stalls)** | N/A | Swap-bound | **`> 16 GB`** (exceeds physical RAM; crashes unpatched) |

*\*Unmodified upstream `kandinsky-image-sr 1.1.1` raises `ValueError: The baked modulation bundle requires BF16 CUDA autocast` on macOS; timings above include the MPS BF16 autocast patch used by Mac ComfyUI/Diffusers wrappers.*

#### B. Popular Local Super-Resolution Alternatives (`256² -> 1024²` Speed & 3-Sample `384×256 -> 1536×1024` Fidelity)

Evaluated across three diverse ground-truth `1536 × 1024` masters (editorial portrait, wildlife macro, and ink-and-gouache illustration downsampled `4×` to `384 × 256`):

| Engine / Model on Apple M6 (`16 GiB`) | Architecture & Params | `1024²` Tile Time | Peak Memory | 3-Sample Mean PSNR | 3-Sample Mean MS-SSIM | 3-Sample Mean ΔE₀₀ | Notes on `16 GiB` Mac |
|---|---|---:|---:|---:|---:|---:|---|
| **Upcello `1.0.1` (`Studio`, `c=0` Faithful)** | 1-step Flow DiT + `FLUX.1` VAE (`4.6B` / `4.0B` active) | **`4.71 s`** | `5.03 GB` | **`25.93 dB`** | **`0.8864`** | **`3.44`** | Highest generative fidelity & color accuracy |
| **Upcello `1.0.1` (`Reference`, `c=0` Faithful)** | 1-step Flow DiT `BF16` (`4.6B` / `4.0B` active) | `7.20 s` | `8.95 GB` | **`25.98 dB`** | **`0.8870`** | **`3.43`** | Lossless `BF16` reference ceiling |
| **`Stable Diffusion ×4 Upscaler`** (`Diffusers 0.43`\*\*) | 20-step Diffusion UNet + VAE (`1.3B`) | `11.12 s` | `7.75 GiB` | `24.53 dB` | `0.8496` | `4.14` | `2.4×` slower; color drift; OOMs without slicing |
| **`Swin2SR RealWorld ×4`** (`Transformers 5.24`) | Regression Swin Transformer (`12.0M`) | `1.39 s` | `3.37 GiB` | `27.57 dB` | `0.9092` | `2.84` | Non-generative regression (`+0.23 dB` vs. Lanczos) |
| **`Real-ESRGAN ×4plus`** (Upscayl default GAN) | `RRDBNet-23B` GAN (`16.7M`) | `0.34 s` | `1.07 GiB` | `25.47 dB` | `0.8736` | `3.64` | Fast 2021 GAN; waxy skin & `-1.77 dB` on feathers |
| **Apple Lanczos (`CoreImage` / Pillow)** | Non-AI resampling | `< 0.01 s` | `< 0.1 GiB` | `27.34 dB` | `0.8905` | `2.59` | Blurry interpolation; zero high-frequency synthesis |

*\*\*Default `StableDiffusionUpscalePipeline` on MPS raises `RuntimeError: Invalid buffer size: 16.00 GiB` during `1024²` VAE mid-block attention unless `vae.enable_tiling()` and `enable_attention_slicing("max")` are enabled.*

---

## M2 Exit Gate (Pre-Optimization Baseline) - Apple M6 (`macOS 27.2.1`, `16 GiB`, `Xcode 27.2`, `MetalToolchain 27B47`)

- **Date:** 2026-11-28
- **Upstream Model:** `kandinskylab/Kandinsky-ImageSR-2.0` (`rev 7b97cf49816622f60b1b5282dab0e1d24b553171`, 26 baked timesteps) + `black-forest-labs/FLUX.1-schnell` VAE
- **Workload per Tile:** `1024 × 1024` RGB (`56.279 TFLOPs`: VAE Enc `4.883T` + 50-Block DiT `40.924T` + VAE Dec `10.472T`)

### 1. End-to-End `1024 × 1024` Tile Latency & Parity (`upcello bench --runs 2` + `golden_tile_arch_x4_c4.npz`)

| Tier (`UPCM` v1) | Disk Size | Activation Heap | Warm Init (`MTL4Archive`) | VAE Enc (ms) | 50-Blk DiT (ms) | VAE Dec (ms) | Mean Total (ms) | Best Total (ms) | Eff. TFLOPS | E2E PSNR (dB) | E2E SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`kandinsky-sr2-studio`** | `4.20 GB` | `768 MiB` (Full) | `5.0 ms` (`2.2 ms` PSOs) | `885.77` | `3,046.48` | `1,671.12` | `5,603.38` | `5,592.48` | `10.04` | `44.08` | `0.99449` |
| **`kandinsky-sr2-reference`** | `8.13 GB` | `768 MiB` (Full) | `5.1 ms` (`2.3 ms` PSOs) | `893.07` | `5,755.31` | `1,655.17` | `8,303.55` | `8,229.36` | `6.78` | `48.42` | `0.99704` |

### 2. Component Parity & Startup Receipts (`MTL_DEBUG_LAYER=1` = `0` Validation Errors)

| Check | Measured Result |
|---|---|
| **Cold vs. Warm `MTL4Archive` PSO Load (`36` Engine PSOs)** | Cold `258.9 ms` (`315.8 ms` total init on M6; `1,853.9 ms` on A19 Pro) -> Warm **`2.2 - 3.8 ms`** (`5.0 - 8.9 ms` total init) |
| **Standalone FLUX.1 VAE Decoder vs. PyTorch BF16** | `vae_dec_mid_attn cos = 0.999999` · `tile_rgb` **`63.89 dB` PSNR · `0.99981` SSIM** |
| **Standalone FLUX.1 VAE Encoder vs. PyTorch BF16** | `vae_enc_mid_attn cos = 0.999855` · `z_lq cos = 0.999845` |
| **`768 MiB` Full-Res vs. `512 MiB` Strip-Tiled VAE** | **`max_diff = 0.00000000`** (`100.00%` bit-exact across `z_lq` and `tile_rgb`, zero seams) |
| **Standalone `MPPTensorOpsConvolution2d` (`512²×256` 3×3 BF16)** | **`15.99 ms` · `19.34 TFLOPS`** |
| **Multi-Tile `upcello upscale` (`400×300 -> 1600×1200`, `×4`, `2×2` tiles, `Studio`)** | `22,339.3 ms` GPU (M2; `~18.8 s` on v1.0.1) · `2.7 ms` total K7 tiling · `25.0 MiB` ring · `0` seams |
| **Multi-Tile `upcello upscale` (`600×400 -> 1200×800`, `×2`, `2×1` tiles, 16-bit PNG, `Studio`)** | `11,052.9 ms` GPU (M2) · `1.1 ms` K7 tiling · `18.8 MiB` ring · `0` seams |
