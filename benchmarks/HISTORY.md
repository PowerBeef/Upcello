# Upcello — Real-Silicon Benchmark Ledger (`benchmarks/HISTORY.md`)

All measurements below were captured directly on live Apple Silicon hardware using signed Release builds (`-O`, `wholemodule`, `SWIFT_STRICT_MEMORY_SAFETY = YES`, `MTLLanguageVersion4_1`). No extrapolated or simulated entries are recorded here.

---

## v1.0.0 macOS Release — Apple M6 (`macOS 27.2.1`, `16 GiB`, `Xcode 27.2`, `MetalToolchain 27B47`)

- **Date:** 2026-11-29
- **Release Binary:** Signed & notarized `Upcello.app/Contents/Helpers/upcello` (`1.0.0`)
- **Key Engine Optimization:** Replaced manual threadgroup scalar `K`/`V` copy loops and cross-SIMD barriers in `dit_flash_attention_d128` (`UpcelloDiTKernels.metal`) and `vae_mid_flash_attention_d512` (`UpcelloVAEKernels.metal`) with direct hardware `MTLTensor` slices (`Bk = 64`), cutting DiT FlashAttention latency in half (`1,450 ms → 768 ms`) and reducing total Studio `1024²` tile latency by **`−18.9%`** (single-tile) / **`−15.9%`** (multi-run mean).
- **Saved Regression Baselines:** [`benchmarks/baselines/m6-compact-1.0.json`](baselines/m6-compact-1.0.json), [`benchmarks/baselines/m6-studio-1.0.json`](baselines/m6-studio-1.0.json), [`benchmarks/baselines/m6-reference-1.0.json`](baselines/m6-reference-1.0.json)
- **Upstream Quality Proof:** [`benchmarks/QUALITY_REPORT.md`](QUALITY_REPORT.md)

### 1. v1.0.0 End-to-End `1024 × 1024` Tile Latency & Upstream BF16 Parity (`56.279 TFLOPs/tile`)

| Tier (`UPCM` v1) | Disk Size | Activation Heap | VAE Enc (ms) | 50-Blk DiT (ms) | VAE Dec (ms) | Mean Total (ms) | Best Total (ms) | Eff. TFLOPS | PSNR vs. BF16 | MS-SSIM | Mean ΔE₀₀ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`kandinsky-sr2-compact`** | `3.05 GB` | `512 MiB` (Strip) | `997.98` | `2,424.18` | `1,750.70` | **`5,172.85`** | `5,100.54` (`4,996.9` 1-run) | `10.88` | `36.14 dB` | `0.98660` | `1.133` |
| **`kandinsky-sr2-studio`** | `4.20 GB` | `768 MiB` (Full) | `715.78` | `2,291.54` | `1,706.48` | **`4,713.79`** | **`4,527.73`** | **`11.94`** | **`43.90 dB`** | **`0.99732`** | **`0.566`** |
| **`kandinsky-sr2-reference`** | `8.13 GB` | `768 MiB` (Full) | `772.63` | `4,831.86` | `1,596.95` | **`7,201.43`** | **`6,814.42`** | `7.81` | **`48.15 dB`** | **`0.99857`** | **`0.424`** |

### 2. Ranked `MTL4CounterHeap` Kernel Hotspot Profile (`Studio` W8A8, `4,537.4 ms` GPU / `4,544.0 ms` Wall, `848.7 MiB` Peak RSS)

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
| Remaining 11 buckets | Mixed | `280` | `205.5` | `4.5%` | Quant/RoPE/Upsample/Patchify/RGB I/O |

---

## M2 Exit Gate (Pre-Optimization Baseline) — Apple M6 (`macOS 27.2.1`, `16 GiB`, `Xcode 27.2`, `MetalToolchain 27B47`)

- **Date:** 2026-11-28
- **Upstream Model:** `kandinskylab/Kandinsky-ImageSR-2.0` (`rev 7b97cf49816622f60b1b5282dab0e1d24b553171`, 26 baked timesteps) + `black-forest-labs/FLUX.1-schnell` VAE
- **Workload per Tile:** `1024 × 1024` RGB (`56.279 TFLOPs`: VAE Enc `4.883T` + 50-Block DiT `40.924T` + VAE Dec `10.472T`)

### 1. End-to-End `1024 × 1024` Tile Latency & Parity (`upcello bench --runs 2` + `golden_tile_arch_x4_c4.npz`)

| Tier (`UPCM` v1) | Disk Size | Activation Heap | Warm Init (`MTL4Archive`) | VAE Enc (ms) | 50-Blk DiT (ms) | VAE Dec (ms) | Mean Total (ms) | Best Total (ms) | Eff. TFLOPS | E2E PSNR (dB) | E2E SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`kandinsky-sr2-compact`** | `3.05 GB` | `512 MiB` (Strip) | `7.0 ms` (`3.2 ms` PSOs) | `938.43` | `3,031.15` | `1,695.08` | `5,664.66` | `5,652.43` | `9.94` | `36.13` | `0.97371` |
| **`kandinsky-sr2-studio`** | `4.20 GB` | `768 MiB` (Full) | `5.0 ms` (`2.2 ms` PSOs) | `885.77` | `3,046.48` | `1,671.12` | `5,603.38` | `5,592.48` | `10.04` | `44.08` | `0.99449` |
| **`kandinsky-sr2-reference`** | `8.13 GB` | `768 MiB` (Full) | `5.1 ms` (`2.3 ms` PSOs) | `893.07` | `5,755.31` | `1,655.17` | `8,303.55` | `8,229.36` | `6.78` | `48.42` | `0.99704` |

### 2. Component Parity & Startup Receipts (`MTL_DEBUG_LAYER=1` = `0` Validation Errors)

| Check | Measured Result |
|---|---|
| **Cold vs. Warm `MTL4Archive` PSO Load (`34` PSOs)** | Cold `258.9 ms` (`315.8 ms` total init) → Warm **`2.2–2.4 ms`** (`5.0 ms` total init, **81× faster**) |
| **Standalone FLUX.1 VAE Decoder vs. PyTorch BF16** | `vae_dec_mid_attn cos = 0.999999` · `tile_rgb` **`63.89 dB` PSNR · `0.99981` SSIM** |
| **Standalone FLUX.1 VAE Encoder vs. PyTorch BF16** | `vae_enc_mid_attn cos = 0.999855` · `z_lq cos = 0.999845` |
| **`768 MiB` Full-Res vs. `512 MiB` Strip-Tiled VAE** | **`max_diff = 0.00000000`** (`100.00%` bit-exact across `z_lq` and `tile_rgb`, zero seams) |
| **Standalone `MPPTensorOpsConvolution2d` (`512²×256` 3×3 BF16)** | **`15.99 ms` · `19.34 TFLOPS`** |
| **Multi-Tile `upcello upscale` (`400×300 → 1600×1200`, `×4`, `2×2` tiles, `Studio`)** | `22,339.3 ms` GPU (M2; `~18.8 s` on v1.0) · `2.7 ms` total K7 tiling · `25.0 MiB` ring · `0` seams |
| **Multi-Tile `upcello upscale` (`600×400 → 1200×800`, `×2`, `2×1` tiles, 16-bit PNG, `Studio`)** | `11,052.9 ms` GPU (M2) · `1.1 ms` K7 tiling · `18.8 MiB` ring · `0` seams |
| **Single-Tile `×1` Enhancement (`512×512 → 512×512`, `Compact` `512 MiB`)** | `5,609.3 ms` GPU (M2) · `0.2 ms` K7 · `0.0 MiB` ring · `2.4 ms` PSO HIT |
