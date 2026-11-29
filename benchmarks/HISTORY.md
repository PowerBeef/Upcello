# Upcello — Real-Silicon Benchmark Ledger (`benchmarks/HISTORY.md`)

All measurements below were captured directly on live Apple Silicon hardware using Release builds (`-O`, `SWIFT_STRICT_MEMORY_SAFETY = YES`, `MTLLanguageVersion4_1`). No extrapolated or simulated entries are recorded here.

---

## M2 Exit Gate — Apple M6 (`macOS 27.2.1`, `16 GiB`, `Xcode 27.2`, `MetalToolchain 27B47`)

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
| **Cold vs. Warm `MTL4Archive` PSO Load (`34` PSOs)** | Cold `258.9 ms` (`315.8 ms` total init) → Warm **`2.2–3.2 ms`** (`5.0–7.0 ms` total init, **81× faster**) |
| **Standalone FLUX.1 VAE Decoder vs. PyTorch BF16** | `vae_dec_mid_attn cos = 0.999999` · `tile_rgb` **`63.89 dB` PSNR · `0.99981` SSIM** |
| **Standalone FLUX.1 VAE Encoder vs. PyTorch BF16** | `vae_enc_mid_attn cos = 0.999855` · `z_lq cos = 0.999845` |
| **`768 MiB` Full-Res vs. `512 MiB` Strip-Tiled VAE** | **`max_diff = 0.00000000`** (`100.00%` bit-exact across `z_lq` and `tile_rgb`, zero seams) |
| **Standalone `MPPTensorOpsConvolution2d` (`512²×256` 3×3 BF16)** | **`15.99 ms` · `19.34 TFLOPS`** |
| **Multi-Tile `upcello upscale` (`400×300 → 1600×1200`, `×4`, `2×2` tiles, `Studio`)** | `22,339.3 ms` GPU (`2.7 ms` total K7 bicubic + Hann blend + row finalize; `25.0 MiB` ring; `0` seams) |
| **Multi-Tile `upcello upscale` (`600×400 → 1200×800`, `×2`, `2×1` tiles, 16-bit PNG, `Studio`)** | `11,052.9 ms` GPU (`1.1 ms` K7 tiling; `18.8 MiB` ring; `0` seams) |
| **Single-Tile `×1` Enhancement (`512×512 → 512×512`, `Compact` `512 MiB`)** | `5,609.3 ms` GPU (`0.2 ms` K7; `0.0 MiB` ring; `2.4 ms` PSO HIT) |
