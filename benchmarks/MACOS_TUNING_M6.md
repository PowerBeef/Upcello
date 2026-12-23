# macOS inference tuning on Apple M6

22 December 2026 · Apple M6 · 16 GiB · macOS 27.3 · Xcode 27.3 (27C47) · Release

## What changed

Reference spends much of each tile in the last feed-forward projection of its 50 transformer blocks. On Apple11 Macs running macOS 27.3 or later, the engine now dispatches all 64 token-row tiles for one 256-column panel together. Adjacent threadgroups can reuse the same 5 MiB weight panel. The ten panels cover the original 2,560 output channels. The change preserves each 64 × 256 matrix tile, K = 10,240 accumulation, BF16 weights, residual and rounding. Studio and the other Reference projections retain their original dispatch order.

The shared FP16 Q/K attention kernel previously allowed simultaneous writes to one rescale flag. Each of its four SIMD groups now publishes a separate flag. The kernel combines them after synchronization, then waits for all reads of the last set of row multipliers before reusing that storage. This also applies to other platforms that run the same kernel. These measurements cover the M6 only.

The tuning experiments included grouped and ungrouped dispatches, different matrix tile sizes and different attention workgroup sizes. Broadly applying the new order slowed other projections. For example, a trial with grouped scheduling across the Reference projections measured 574 ms in the feed-forward input projection, compared with 527 ms in the first control profile. The selected change keeps the optimization local to the expensive output projection.

## Measurement protocol

The control includes the [Studio FP16 change](STUDIO_FP16_M6.md) and [Reference heap fix](REFERENCE_HEAP_M6.md). Both unsigned Release builds used the working tree based on `81f377e`. Each CLI had its own matching Metal library. The benchmark harness verified the catalog size and SHA-256 of both models. All runs were serial on the same Mac.

Two groups per build and case each used one warm-up and four timed 1024 × 1024 tiles. The second comparison reversed the order of the builds for each heap. All [64 GPU samples](macos-tuning-m6.csv) count. The timing excludes initialization, I/O, Metal validation and the separate counter pass. The input is the CLI gradient at timestep 0.244, baked index 19. Negative changes indicate lower latency.

| Build | CLI SHA-256 | Bundled Metal library SHA-256 |
|---|---|---|
| Control | `7ecb243fdd3be1457684fcfa7305d18f85f4be8b4d643569215b7e4dfdd0199e` | `d25f0a522a4c38feac7af0344c1a60b9efe5ca85557ba7703bfcdf6cc145ad13` |
| Tuned | `9ba8d9ffffa80169ef820d42c70c8556bb80a74984c643a2c2e82d41129b8d83` | `176052fce3372544079e37a580713d8f301eb41e2621e1fddf9306c85e05cbef` |

## Results

| Tier and heap | Control mean | Tuned mean | Change | Tuned median | Tuned range | Tuned CV |
|---|---:|---:|---:|---:|---:|---:|
| Reference 768 MiB | 3,618.87 ms | **3,504.28 ms** | **−3.17%** | 3,502.74 ms | 3,486.95–3,520.74 | 0.36% |
| Studio 768 MiB | 2,470.80 ms | **2,425.85 ms** | **−1.82%** | 2,427.18 ms | 2,416.59–2,435.95 | 0.26% |
| Reference 512 MiB | 3,665.74 ms | 3,666.09 ms | +0.01% | 3,659.41 ms | 3,599.15–3,724.72 | 1.11% |
| Studio 512 MiB | 2,469.78 ms | 2,484.59 ms | +0.60% | 2,482.55 ms | 2,459.51–2,518.88 | 0.76% |

Both 768 MiB comparisons improved in each group. The Reference changes were −3.13% and −3.20%. Studio changed by −1.28% and −2.35%. Every tuned desktop sample finished faster than the best matching control sample in this session. Studio's smaller difference includes variability in unchanged kernels, so the entire gain cannot be attributed to attention.

The 512 MiB measurements changed direction between groups. Reference measured −1.32% then +1.35%, Studio +1.51% then −0.30%. The combined means show a small Studio slowdown and essentially flat Reference performance. There is no consistent speedup at this heap size. Keep 768 MiB as the default on the tested Mac.

For historical context, the tuned desktop means were 6.03% below [Reference v1.1.0](baselines/m6-reference-1.1.0.json) and 2.69% below [Studio v1.1.0](baselines/m6-studio-1.1.0.json). Those baselines used macOS 27.2.1 and Xcode 27.2. Use the paired controls above to evaluate this change.

### Where the time went

The transformer values are timed stage means. Individual kernels are averages of two separate counter passes per build and case. All profiles reported nominal thermal state. Profiling overhead and differences in input mean kernel times need not sum to the stage mean.

| Tier and heap | Transformer, ms | Feed-forward output, ms | Attention, ms | VAE decoder, ms |
|---|---:|---:|---:|---:|
| Reference 768 MiB | 2,738.94 → 2,632.62 | 904.06 → 808.64 | 650.90 → 639.39 | 549.07 → 541.81 |
| Studio 768 MiB | 1,723.08 → 1,684.35 | 411.67 → 400.35 | 652.94 → 631.35 | 415.47 → 410.58 |
| Reference 512 MiB | 2,710.43 → 2,681.93 | 905.73 → 797.59 | 637.68 → 666.14 | 622.83 → 649.72 |
| Studio 512 MiB | 1,701.06 → 1,713.47 | 414.14 → 420.43 | 635.64 → 649.96 | 439.16 → 439.69 |

The largest repeatable kernel saving was in Reference's output projection. On the smaller heap, time increased elsewhere, including the unchanged VAE decoder. A useful follow-up is to isolate the strip decoder and attention in short, interleaved runs controlling GPU load. For desktop Studio, attention remains the largest single kernel at about 631 ms per tile.

The engine used 13 command buffers at 768 MiB and 15 at 512 MiB. In the warm pipeline-cache profiles the tuned process footprints were 884.6 and 628.1 MiB for Reference and 928.7 and 673.2 MiB for Studio, respectively. The first tuned profiles recompiled pipelines and reached 891.0 and 632.9 MiB for Reference and 939.4 and 683.4 MiB for Studio. These are observations of process memory, separate from placement heap sizes.

## Image quality

The new `attention --require-exact` gate rendered 56 tiles across eight scenes. It checked both Studio heaps against their respective controls and both Reference heaps against the previous desktop Reference output. Each of the 32 candidate tensors contained 3,145,728 float32 RGB samples. All 100,663,296 samples were bit-identical to their targets. Direct file comparisons also matched the saved tensors from the two previous studies.

The set covered architecture, a color chart, text, wildlife, portrait and illustration at ×1, ×2 and ×4, including creativity 0 and 8. The wildlife source is a repository demonstration composite that includes a comparison slider. We inspected its detail crop and 10× change panel. Only the architecture fixture has an independent PyTorch BF16 target. These scores matched the controls.

| Architecture ×4, creativity 4 | RGB PSNR | MS-SSIM | Mean ΔE₀₀ |
|---|---:|---:|---:|
| Reference, either heap | 48.824 dB | 0.99879 | 0.3348 |
| Studio, 768 MiB | 44.426 dB | 0.99757 | 0.5111 |
| Studio, 512 MiB | 44.689 dB | 0.99765 | 0.5041 |

Separate runs with Metal API validation enabled also matched all four control tensors. Bit equality between heaps is a Reference requirement. Studio's two heap sizes retain their existing numerical differences.

### Multi-tile Reference exports on the 768 MiB heap

Both Display P3 PNGs matched the complete files from the [previous study](REFERENCE_HEAP_M6.md), including their metadata. GPS was absent. The seam checks reproduced the prior results at all 3 and 24 sampled boundaries, respectively.

| Output | Previous GPU / wall | Tuned GPU / wall | Bytes changed |
|---|---:|---:|---:|
| 1536 × 1024, 2 tiles, 16-bit | 7.84 / 11.05 s | 7.57 / 10.70 s | 0 |
| 4096 × 4096, 25 tiles, 8-bit | 93.10 / 96.39 s | 92.80 / 96.01 s | 0 |

These are single exports. The 25-tile wall time improved by only 0.40%. The single-tile gain should not be projected onto a long job. The [follow-up study](M6_SUSTAINED_EXPORTS.md) measures startup and per-tile latency over repeated exports.

## Reproduction

See [development setup and comparison commands](../docs/DEVELOPMENT.md#compare-studio-attention-builds-and-check-lossless-optimizations) to save the previous CLI and shader bundle. With the control directory in `$control`, run the following commands serially. The benchmark and QC commands run inference.

```sh
./scripts/dev.sh quick
./scripts/dev.sh lint
./scripts/dev.sh mac-check
./scripts/dev.sh live-test
./scripts/dev.sh bench --runs 4 --warmup 1 --profile --cases studio reference reference-strip studio-strip
./scripts/quality_eval.sh attention --control-cli "$control/upcello" --require-exact --out-dir golden-dumps/mac-exact
```

For the four-sample timing groups, use `tools/model-packer/.venv/bin/python tools/quality-harness/benchmark.py --cli "$control/upcello"` with the same flags to collect the original build. Repeat with the build order reversed. The actual run order was control desktop, tuned desktop, tuned all cases, control all cases, control strip, tuned strip. Each pair also reversed the order of its cases. Raw tensors, proofs and machine-local receipts stay in ignored directories.
