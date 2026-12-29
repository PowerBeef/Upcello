# Studio FP16 attention and Reference heap parity on Apple M6

Measured 22 December 2026 on one 16 GiB M6, macOS 27.3, Xcode 27.3 (27C47), Release, AC power. The local working tree was based on `81f377e`. Both executables identified as 1.1.0. The [Studio](baselines/m6-studio-1.1.0.json) and [Reference](baselines/m6-reference-1.1.0.json) baselines used macOS 27.2.1 and Xcode 27.2. These are separate measurements. The archived results remain unchanged.

**Recommendation.** Keep Studio's FP16 DiT queries and keys on Apple11 Macs running macOS 27.3 or later. The measured M6 recovered the full tile-time regression. Average agreement with Reference improved on both heaps, with small losses on some images. Keep production Reference comparisons on one heap until its VAE schedules agree.

## What changed

The engine selects the fused QKV projection, Q/K tensor format, scale bindings and FlashAttention pipeline together. The archive key and `bench` output include the selected precision. Studio retains W8A8 projections, the Apple11 group-512 feed-forward kernels, BF16 V and P×V, the same weights and the same VAE. Apple10 continues to use FP16 Q/K. Apple11 mobile devices and earlier Apple11 Mac systems retain INT8 Q/K. Reference's numerical path is unchanged.

## Timing

Each measurement uses a 1024 × 1024 synthetic gradient tile, timestep 0.244 and baked index 19. All model processes ran serially. Both model files passed catalog size and SHA-256 checks. Each invocation discarded one warm-up. The control had two groups of three samples. The candidate had three samples in the original order and six in reverse case order. Means weight every measured tile equally. CV uses sample standard deviation. Times exclude setup, I/O, validation and counter collection.

| Model and heap | v1.1.0 mean ms | Control mean ms | FP16 build mean ms | vs control | vs v1.1.0 | FP16 build range ms | CV |
|---|---:|---:|---:|---:|---:|---:|---:|
| Studio 768 MiB | 2,492.96 | 4,357.64 | **2,433.50** | −44.16% | −2.39% | 2,415.23–2,460.42 | 0.49% |
| Studio 512 MiB | 2,512.15 | 4,385.57 | **2,462.39** | −43.85% | −1.98% | 2,450.11–2,478.36 | 0.39% |
| Reference 768 MiB | 3,729.27 | 3,626.98 | **3,619.23** | −0.21% | −2.95% | 3,605.97–3,635.49 | 0.27% |

Using just the first three candidate samples to match the historical schedule gives 2,426.67, 2,473.89 and 3,614.77 ms respectively. The small Reference difference is within run variability.

| GPU stage, ms | Studio 768 MiB, before → after | Studio 512 MiB, before → after |
|---|---:|---:|
| VAE encoder | 331.44 → 332.16 | 330.34 → 330.59 |
| Transformer, 50 blocks | 3,614.35 → 1,689.82 | 3,617.70 → 1,694.38 |
| VAE decoder | 411.85 → 411.52 | 437.53 → 437.42 |
| DiT FlashAttention alone, separate profile | 2,490.98 → 632.33 | 2,482.66 → 642.57 |

The separate gray-tile profiles used Metal GPU counters and reported nominal thermal state. Studio process footprint in those profiles went from 928.2 to 928.6 MiB and 672.7 to 673.0 MiB respectively. These are process measurements, distinct from placement heap sizes. The earlier receipt commit `99eb979` rebuilt on the current toolchain also took 2,494.07 ms for Studio attention. The measurements isolate a slow dispatch path on this setup. They cannot distinguish a compiler change from an OS or GPU driver change.

The current 768 MiB attention bucket remains above the historical 558.10 ms. Feed-forward output and input now take 407.86 and 304.03 ms. Profile those alongside attention on future toolchains before changing the dispatch boundary. Recheck on physical mobile hardware before changing mobile policy.

## Image quality

Higher RGB PSNR and MS-SSIM and lower mean CIEDE2000 (ΔE₀₀) indicate closer agreement with the stated target. The saved PyTorch BF16 oracle covers one architecture tile at ×4, creativity 4. The other comparisons use a common 768 MiB Reference output. Similarity to Reference cannot establish ground truth for reconstructed detail.

| Target and Studio heap | PSNR dB, INT8 → FP16 | MS-SSIM | Mean ΔE₀₀ |
|---|---:|---:|---:|
| Float oracle, 768 MiB | 44.354 → 44.426 | 0.99755 → 0.99757 | 0.5100 → 0.5111 |
| Float oracle, 512 MiB | 44.152 → 44.689 | 0.99735 → 0.99765 | 0.5237 → 0.5041 |
| Eight-scene mean vs Reference, 768 MiB | 43.650 → 43.832 | 0.99614 → 0.99634 | 0.6029 → 0.5902 |
| Eight-scene mean vs Reference, 512 MiB | 43.519 → 43.777 | 0.99603 → 0.99635 | 0.6138 → 0.5970 |

The historical oracle PNG was unavailable. Rounding the saved golden values to the nearest 8-bit level approximates the earlier method. With that approximation, Studio scored 44.332 dB and 44.578 dB against the published 44.259 and 44.184 dB. Reference scored 48.468 dB against 48.525 dB. Use the direct float results above for repeatable comparisons. Studio strip versus full on the architecture tile improved from 45.345 to 45.712 dB.

### Scene checks

This matrix used 48 tile renders. Each Studio pair shares the same input and full-heap Reference target. Columns give PSNR in dB. The last column compares the two production Reference heaps to each other.

| Scene, scale and creativity | Studio 768 MiB | Studio 512 MiB | Reference across heaps |
|---|---:|---:|---:|
| Architecture ×4, 4 | 45.029 → 45.245 | 44.932 → 45.699 | 53.652 |
| Chart ×4, 6 | 47.668 → 48.047 | 47.714 → 47.750 | 56.452 |
| Type ×4, 4 | 50.339 → 50.317 | 49.993 → 50.063 | 57.523 |
| Wildlife ×4, 8 | 33.692 → 34.125 | 33.651 → 34.163 | 43.697 |
| Portrait ×4, 0 | 44.040 → 44.176 | 43.751 → 44.000 | 51.551 |
| Illustration ×2, 4 | 42.586 → 42.685 | 42.522 → 42.726 | 50.566 |
| Portrait ×2, 8 | 36.439 → 36.667 | 36.388 → 36.647 | 45.245 |
| Wildlife ×1, 4 | 49.403 → 49.391 | 49.197 → 49.167 | 56.622 |

PSNR improved in 13 of 16 Studio comparisons. The largest loss was 0.030 dB. At 512 MiB the type sample lost 0.00001 MS-SSIM and mean ΔE₀₀ increased from 0.2708 to 0.2741. The suite uses two generated targets and crops of repository examples alongside the oracle. Several scenes reuse imagery.

### Multi-tile PNG exports

One run per build per image on the 768 MiB heap, ×4 at creativity 4. Both inputs came from the repository wildlife composite, which includes labels and a split view. Metrics use ICC-aware conversion to 8-bit sRGB. The 4K PNG retained its Display P3 profile and EXIF and contained no GPS entry.

| Output | Studio GPU seconds | PSNR dB vs Reference | MS-SSIM | Mean ΔE₀₀ | Mean boundary ratio |
|---|---:|---:|---:|---:|---:|
| 1536 × 1024, 2 tiles | 8.85 → 4.95 | 41.065 → 40.939 | 0.99659 → 0.99654 | 0.6866 → 0.6862 | 1.0451 → 1.0428 |
| 4096 × 4096, 25 tiles | 110.80 → 60.92 | 40.670 → 40.869 | 0.99517 → 0.99530 | 0.6556 → 0.6481 | 1.0495 → 1.0485 |

4K wall time fell from 112.67 to 62.80 seconds. Reference took 93.84 seconds GPU and 97.32 seconds wall time. All three outputs had their largest boundary ratio at x = 3072 across 24 sampled lines. The ratios were 2.266, 2.242 and 2.244 for control, candidate and Reference. The line intersects an embedded label. Inspection showed no obvious new seam.

At 4K, 581 of 1,024 non-overlapping 128 × 128 blocks had lower squared error against Reference. The block with the largest error increase, starting at (3584, 3072), fell from 33.93 to 32.09 dB. Fine feather strokes shifted locally. The largest single-channel error rose from 0.478 to 0.510 on a 0–1 scale. The whole-image gains do not guarantee unchanged local texture.

## Reference heap investigation

> These findings describe the build before the [Reference heap correction](REFERENCE_HEAP_M6.md). The follow-up preserved the original 768 MiB output.

**Production Reference still differs across heaps on all eight scenes.** On the architecture tile, 1,438,108 of 3,145,728 RGB values differ, with mean absolute error 0.001070, maximum 0.086914 and MS-SSIM 0.99964. Each heap individually matched its pre-change output byte for byte. The two-tile Reference PNG also matched the previous decoded pixels. This rules out the Studio precision change as the cause of the observed differences.

Archived VAE builds tested on the same M6 matched exactly at `5d641c3`. The next VAE change, `1658ed6`, introduced differences in the encoder and decoder, which persisted at `3cd54c4`. Older CLIs forced strip execution inside the larger allocation. The current CLI uses a 512 MiB heap for the strip case.

To isolate the two halves of the VAE, the encoder received identical RGB and the decoder received the same saved high-resolution latent in each run. The counts below compare raw values between heaps under these fixed inputs. End-to-end inference also propagates encoder differences through the transformer.

| Cumulative experimental change | Encoder latent values differing / 262,144 | Decoder RGB values differing / 3,145,728 |
|---|---:|---:|
| Current VAE schedules | 19,099 | 450,832 |
| Use four split-KV chunks on both heaps for Reference | 0 | 450,832 |
| Match the final folded 2×2 upsampler and its GroupNorm statistics | 0 | 72,365 |
| Match the final two residual blocks and output GroupNorm reduction order | 0 | 0 |

The strip path normally uses eight split-KV chunks and the larger heap uses four. The decoder also evaluates upsampling and normalization in different orders. Matching those operations in an isolated build restored byte identity across heaps on **8 of 8** end-to-end scenes. That build changed the production 768 MiB output slightly (75.725–82.826 dB against production). The architecture oracle scores remained 48.824 dB, 0.99879 MS-SSIM and 0.3348 mean ΔE₀₀ at report precision.

**The Reference experiment remains separate.** To preserve the existing desktop output, try reproducing the desktop fused GroupNorm reduction order in strip mode. Before adopting a change, verify both heap sizes against fixed desktop hashes, benchmark it separately and test memory pressure on physical mobile hardware. Keep one heap per Reference comparison in the meantime.

## Reproduction and checks

Follow [Compare Studio attention builds](../docs/DEVELOPMENT.md#compare-studio-attention-builds-and-check-lossless-optimizations) to preserve a matched control executable and shaders. The candidate timing commands used here were `./scripts/dev.sh bench --compare <control-directory>` and `./scripts/dev.sh bench --profile --runs 6 --cases reference studio-strip studio`. Use `--reference-strip` with the attention QC workflow. Its `summary.md` links per-scene proof sheets and reports cross-heap failures even when the run completes.

| Local Release executable | SHA-256 |
|---|---|
| Control | `fc22695d129d89e414eeed13a1bb712c20f86f55ee6c3333b9a34eb79c8dd7e2` |
| FP16 | `a26fa2952a6906e1fa261806d0f1591e25fdda6349f8dc3231830c266a4d15fc` |

The quick suite, lint, offline Metal build, ten runtime tests, 54 macOS tests, generic iOS build, CLI doctor and Metal smoke checks passed. The two opt-in Studio tests passed separately for streaming PNG export and checkpoint resume. A separate Metal API validation run reproduced the 768 MiB Studio architecture tile byte for byte. Physical iOS/iPadOS devices and earlier macOS toolchains were outside this test matrix.
