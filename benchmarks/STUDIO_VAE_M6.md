# Studio VAE encoder and decoder on Apple M6

Measured on 23 December 2026. **The combined VAE took 3.31% less GPU time, saving 626 ms per 4096 × 4096 export.** Both encoder and decoder improved in all eight adjacent pairs. Wall time fell by 483 ms on average (0.82%). All 16 PNGs and all 32 raw image comparisons matched their controls exactly.

The encoder delivered most of the gain. Both stages benefited from faster attention. The decoder's 3×3 convolution timings varied by heap. Keep the schedule restricted to Studio on Apple11 Macs running macOS 27.3 or later.

## Kernel selection

The control is [`670f6e6`](https://github.com/PowerBeef/Upcello/commit/670f6e6622a29d9c3f45991cfa301a54501ff330), which includes the paired feed-forward input reduction. Studio and offline Reference each had their own saved executable, default Metal library and Swift package bundle. All measurements used the same 16 GiB Apple M6 on AC power with macOS 27.3 and Xcode 27.3. The deployment floor remained macOS 27.0. Model processes ran sequentially. No model weights or activation heap sizes changed.

On Apple11 Macs running macOS 27.3 or later, Studio uses these 3×3 convolution tiles. The host uses one selection for pipeline constants, cache names and the dispatch grid.

| Operation | Channels × width × height | SIMD groups | Reason |
|---|---:|---:|---|
| BF16 without fused normalization statistics | 128 × 16 × 4 | 4 | Halve the height processed together. |
| BF16 with statistics | 128 × 16 × 8 | 8 | Keep the original 128 spatial samples in each partial. |
| INT8 decoder | 64 × 16 × 8 | 4 | Divide the output channels at a whole normalization group boundary. |

The 64-channel INT8 tile uses 16 active lanes to read four BF16 channels each. It preserves the shifted sums, pairwise merge order and spatial coverage of each GroupNorm partial. The filters still use compile-time source width and height, the same centered offsets, border compensation, bias and BF16 residual rounding.

The mid-block attention kernel still processes 16,384 tokens with 512 channels, eight SIMD groups and 128 keys per iteration. Each of four SIMD groups working on the same queries now combines the same row maxima locally. They exchange Q/K scales within a SIMD group when all lanes participate, with direct reads for partially populated tensors. This removes a threadgroup synchronization per key block. The first group alone updates the shared denominator. Score scaling, the rescaling threshold, BF16 probabilities and FP32 output accumulation stay in place. Four split-KV chunks serve the 768 MiB heap and eight serve the 512 MiB heap.

### Screening and rejected variants

The probes compared convolution tile dimensions, SIMD group counts, spatial order, normalization work distribution, attention blocking and scale exchange. Widening the convolution tile benefited some shapes and slowed others. Redistributing the decoder's channel statistics changed the raw image. Increasing the number of workgroups computing SiLU maxima showed no consistent benefit.

Compiling the unchanged VAE for a 27.3 deployment target made attention faster but changed 1,934,746 of 3,145,728 RGB values on the architecture tile. Compiling only the INT8 attention function for that target reproduced the changed image. An early local-scale implementation also failed the normal-input probe. The final version uses a SIMD-wide validity check before shuffling scales. Re-run the equality tests after compiler or SDK changes. The measurements alone do not explain the compiler's numerical differences.

## Sustained exports

The [export timings](m6-vae-exports.csv) cover 16 fresh Release CLI processes and 400 tiles. Each run produced a 4096 × 4096 PNG of the Display P3 wildlife fixture at 4×, creativity 4, on the 768 MiB heap. All runs hit their pipeline archives. Model verification preceded each round, which may warm the file cache. The historical wildlife input contains a split-view handle and divider. Timing conclusions are limited to one Mac and this workload.

| Mean | Control | Candidate | Change |
|---|---:|---:|---:|
| Export wall time | 58.693 s | 58.210 s | −0.823% |
| GPU per export | 58.414 s | 57.930 s | −0.829% |
| Transformer | 39.490 s | 39.632 s | +0.360% |
| VAE encoder | 8.437 s | 7.954 s | −5.721% |
| VAE decoder | 10.472 s | 10.329 s | −1.371% |
| Combined VAE | 18.909 s | 18.283 s | −3.312% |
| GPU per tile after tile 1 | 2337.15 ms | 2317.87 ms | −0.825% |

The combined VAE saved 599 to 650 ms across the eight pairs. The unchanged transformer averaged 142 ms longer and increased in six of the eight pairs. This offset part of the VAE savings. These runs do not establish a cause for the transformer variation.

Each round ran two adjacent pairs, with the same build first and last. Negative changes indicate lower latency for the candidate. The model-free summary checked the event logs, build identities, fixture and output hashes, and request IDs.

| Round | First | Wall time | GPU after tile 1 | Transformer | Combined VAE |
|---:|---|---:|---:|---:|---:|
| 1 | Control | −0.455% | −0.402% | +0.949% | −3.32% |
| 2 | Candidate | −0.946% | −0.946% | +0.144% | −3.28% |
| 3 | Candidate | −1.058% | −1.109% | −0.052% | −3.26% |
| 4 | Control | −0.832% | −0.841% | +0.401% | −3.39% |

The candidate finished sooner in 8 of 8 adjacent pairs. The difference in wall time (candidate minus control) averaged −482.8 ms. The median was −487.2 ms, with a sample standard deviation of 185.6 ms. Tiles within an export share the same process and thermal conditions.

All PNGs were byte-identical with SHA-256 `25f27d6eb7acb3ceeb71752829fb9d74be71b8a0bb4c4d477654bf8145fa14ec`, matching the [previous feed-forward export](STUDIO_FF_IN_M6.md).

## Timing individual tiles

Each build ran one warm-up and six measured tiles per heap in each round. The first round ran the control first and used 768 MiB before 512 MiB. The second reversed both orders. All eight runs hit their pipeline archives. All separate profiles recorded nominal thermal state. See the [48 tile samples](m6-vae-tiles.csv) and [stage means and profiles](m6-vae-profiles.csv).

These are unprofiled GPU milliseconds per 1024 × 1024 tile. Negative changes indicate lower latency.

| Heap | Stage | Control | Candidate | Change |
|---|---|---:|---:|---:|
| 768 MiB | VAE encoder | 336.82 | 319.36 | −5.18% |
| 768 MiB | Transformer | 1602.11 | 1602.25 | +0.01% |
| 768 MiB | VAE decoder | 421.14 | 415.73 | −1.28% |
| 768 MiB | Tile mean | 2360.07 | 2337.33 | −0.96% |
| 768 MiB | Tile median | 2357.69 | 2348.14 | −0.40% |
| 512 MiB | VAE encoder | 337.56 | 317.58 | −5.92% |
| 512 MiB | Transformer | 1597.57 | 1596.88 | −0.04% |
| 512 MiB | VAE decoder | 445.56 | 440.93 | −1.04% |
| 512 MiB | Tile mean | 2380.68 | 2355.39 | −1.06% |
| 512 MiB | Tile median | 2372.41 | 2353.52 | −0.80% |

Both VAE stages were faster in all four comparisons. Overall tile time improved in three. In the first 512 MiB comparison the transformer took 29.22 ms longer and the whole tile went from 2341.12 to 2348.62 ms. The reverse comparison went from 2420.24 to 2362.16 ms. Changes in the control itself caution against treating a single run as a stable baseline.

### Separate GPU profiles

The entries below are means of two profiles per build and heap in milliseconds, shown as control → candidate. These include profiling overhead. Strip processing here counts the separate upsample strip bucket. Convolutions and normalization on strips are charged to their own buckets.

| Operation | 768 MiB | 512 MiB |
|---|---:|---:|
| Encoder 3×3 convolution | 229.84 → 220.29 (−4.15%) | 230.39 → 221.67 (−3.79%) |
| Encoder mid-block attention | 44.76 → 39.46 (−11.85%) | 44.96 → 39.73 (−11.64%) |
| Encoder GroupNorm and SiLU | 46.22 → 46.32 (+0.21%) | 45.92 → 47.48 (+3.39%) |
| Decoder 3×3 convolution | 288.27 → 286.23 (−0.71%) | 290.99 → 294.91 (+1.35%) |
| Decoder mid-block attention | 47.57 → 40.11 (−15.68%) | 50.63 → 44.31 (−12.49%) |
| Decoder GroupNorm and SiLU | 73.19 → 72.81 (−0.52%) | 96.95 → 99.06 (+2.18%) |
| Decoder upsample strips | N/A | 10.35 → 10.73 (+3.69%) |

### Follow-up on the strip heap

The first two 512 MiB profiles showed a slower decoder convolution bucket. To check that result, six [additional pairs](m6-vae-pairs.csv) used the same 512 MiB workload. Each launch ran one warm-up, two timed tiles and one separate profile. Each build ran first in three pairs.

| Measure | Control | Candidate | Change | Faster pairs |
|---|---:|---:|---:|---:|
| Mean tile | 2344.10 ms | 2307.74 ms | −1.55% | 6/6 |
| Encoder | 334.41 ms | 316.73 ms | −5.29% | 6/6 |
| Decoder | 443.52 ms | 438.64 ms | −1.10% | 5/6 |
| Transformer | 1566.17 ms | 1552.38 ms | −0.88% | 6/6 |
| Encoder 3×3 | 230.68 ms | 219.54 ms | −4.83% | 6/6 |
| Decoder 3×3 | 292.21 ms | 288.65 ms | −1.22% | 6/6 |
| Encoder attention | 44.71 ms | 38.72 ms | −13.41% | 6/6 |
| Decoder attention | 50.18 ms | 42.17 ms | −15.97% | 6/6 |
| Decoder GroupNorm and SiLU | 97.66 ms | 95.99 ms | −1.70% | 6/6 |
| Decoder upsample strips | 10.42 ms | 10.08 ms | −3.19% | 6/6 |

The initial decoder convolution slowdown did not repeat. In the follow-up, measured decoder time increased by 0.30% in pair 3 and improved in the other five. The transformer was also faster in every follow-up pair, so the full 1.55% improvement cannot be attributed to the VAE. A separate comparison with attention held fixed would help isolate the INT8 channel change.

## Isolated attention test

The [384 timings](m6-vae-attention.csv) come from 192 alternating pairs on identical synthetic INT8 Q/K and BF16 V tensors. Each pair compares the full set of four or eight dispatches, timed using Metal command buffer feedback. Each case warmed both pipelines once. Inputs covered tied scores, a normal distribution and larger key scales in the final 128 keys of each chunk to force late rescaling. Each case compared all 8,388,608 BF16 outputs after its timed loop. All six comparisons passed with zero nonfinite values and zero bit mismatches.

| Chunks | Input | Control ms | Candidate ms | Change | Faster pairs |
|---:|---|---:|---:|---:|---:|
| 4 | Uniform | 44.939 | 38.095 | −15.23% | 32/32 |
| 4 | Normal | 45.415 | 38.169 | −15.96% | 32/32 |
| 4 | Late | 46.564 | 39.436 | −15.31% | 32/32 |
| 8 | Uniform | 45.024 | 38.849 | −13.72% | 32/32 |
| 8 | Normal | 44.366 | 37.891 | −14.59% | 32/32 |
| 8 | Late | 46.508 | 39.333 | −15.43% | 32/32 |

Mean latency fell 15.50% with four chunks and 14.59% with eight. The in-engine attention bucket also includes Q/K quantization.

## Image quality

The [exact suite](../docs/DEVELOPMENT.md#compare-studio-attention-builds-and-check-lossless-optimizations) completed 56 serial renders covering architecture, a chart, small type, portraits, wildlife and illustration at 1×, 2× and 4×. All 32 comparisons matched byte for byte, covering 100,663,296 FP32 RGB values. Studio matched its own control in all eight scenes on each heap. The two Studio heaps still yield different images. The [existing QC ledger](m6-studio-only-qc.csv) matched all 32 output hashes and recorded scores. Both rebuilt Reference heaps matched the saved 768 MiB Reference control on every scene.

Only the architecture fixture at 4× and creativity 4 has a stored PyTorch BF16 oracle. These scores were identical to the control.

| Build | Heap | RGB PSNR | MS-SSIM | Mean ΔE₀₀ |
|---|---:|---:|---:|---:|
| Studio | 768 MiB | 44.426 dB | 0.99757 | 0.5111 |
| Studio | 512 MiB | 44.689 dB | 0.99765 | 0.5041 |
| Offline Reference | Both | 48.824 dB | 0.99879 | 0.3348 |

I checked magnified window frames, beard hairs, small type and feather detail on four of the 16 proof sheets. All four amplified difference panels were black. The historic portrait and wildlife fixtures include comparison overlays in the input. The other scenes use offline Reference for scoring. Separate Metal API validation renders of the architecture image passed on both heaps for both models.

## Reproduction

Use the [development workflow](../docs/DEVELOPMENT.md#compare-studio-attention-builds-and-check-lossless-optimizations) to save the control at `670f6e6` before rebuilding. Keep both package bundles. The shell variables below follow that workflow. Run the commands from the repository root on an eligible Apple11 Mac with no active inference lease.

1. Run `./scripts/dev.sh doctor` and verify the two catalogs and prepared fixtures. Capture the initial control with `./scripts/dev.sh bench --cases studio studio-strip --runs 6 --warmup 1 --profile`.
2. Rebuild with `./scripts/dev.sh cli` and `./scripts/build_offline_qc.sh`. Run the same matrix with the new build. Repeat with `--cases studio-strip studio` in the opposite build order. For the saved control run `tools/model-packer/.venv/bin/python tools/quality-harness/benchmark.py --cli "$control/upcello"` with the same case and sampling options.
3. For the image suite, run `./scripts/quality_eval.sh attention --control-cli "$control/upcello" --reference-control-cli "$control/reference/upcello-reference-qc" --out-dir "$run/suite" --require-exact`. Run the four validation renders separately with `MTL_DEBUG_LAYER=1`.
4. To isolate attention, compile the [standalone probe](experiments/vae-attention-probe.mm). It loads the same Release libraries, bypasses model loading and measures the complete series of attention dispatches for one split count per command buffer.

```sh
src=Packages/UpcelloRuntime/Sources/CUpcelloMetal4
lib=UpcelloRuntime_UpcelloKernels.bundle/Contents/Resources/UpcelloKernels.metallib
xcrun clang++ -std=c++20 -O2 -Werror -fobjc-arc -I "$src" -I "$src/include" \
  -framework Foundation -framework Metal benchmarks/experiments/vae-attention-probe.mm \
  -o build/vae-attention-probe
for chunks in 4 8; do
  build/vae-attention-probe "$control/$lib" "$products/$lib" "$chunks" 32 \
    > "$run/attention-$chunks.csv" || exit 1
done
```

5. Follow [sustained exports](../docs/DEVELOPMENT.md#measure-sustained-exports) using the same Studio control and a fresh directory for each round. Alternate the starting build across the experiment and pass all round directories in execution order to `sustained-summary`. Keep profiling and Metal validation off during timing.

## Build identities

| Build | CLI SHA-256 | Loaded Metal library SHA-256 |
|---|---|---|
| Studio control | `2618d88d83aa8b8714f4f52ac1f360d02f1de9b4c72b6a8a57af847be4e4f432` | `2e3947586dbf26f6eaa4880a285c06f8185252fcceadeb541eecd6f64b541fc0` |
| Studio VAE | `bad8b59d8c54f988e06d28be0973848b48814ef2d2de2e5fee0ccfde6a59a722` | `d2848002c3aac79cf0d974ec36ac9aeb8ae0875f736e832d4bf0cb725eb1eb7d` |
| Reference control | `393736c0eaa99f113178345ee1aaa486b35f1b63ec76a45ee66c72f68103ba4c` | `bbded1413621293ef74def9bf7eaab5b002aa08bde8c15a369d7f090217c54cc` |
| Reference rebuilt | `dc74971e027dcd459d5e7e511f69ff691aaa0d677c90f096944f511934e50c52` | `47fe47e723b7469ec616a665de5c6202b6a3cbb1602b54797f397a42714f4cb8` |

Studio used `3540ab6a5a4cec18378ab08ed8103f7269172633f9063967d51d670dcec4edee` and Reference used `fd9c87a57433bde5f2b1a76348f3ac6f80732a2b7c9409e98f87be655eb5f67e`. The models were verified against the production and offline catalogs.

## Scope and next comparison

Only the M6 ran this schedule. The 512 MiB results describe the strip path on the same Mac. They do not measure performance, memory pressure or sustained thermals on an iPhone or iPad. The 400-tile export result covers one input and the 768 MiB heap. A generic iOS build checks compilation only.

The decoder 3×3 bucket is the largest remaining VAE cost. Compare 64 and 128 output channels with the same attention pipeline on both heaps before changing the decoder again. Keep the image checks per heap and preserve the GroupNorm reduction order.

## Verification

- `./scripts/dev.sh lint` passed. `./scripts/dev.sh verify` passed with 77 Python tests, 10 SwiftPM tests, 54 Mac tests, offline Metal 4.1 compilation, a generic iOS app build, CLI doctor and kernel smoke.
- The two live tests skipped by default both passed separately under `./scripts/dev.sh live-test`. They cover streaming PNG parity and multi-tile checkpoint resume.
- `./scripts/dev.sh ios-test-build` compiled the generic iOS test products. Xcode logged nonblocking launch diagnostics and missing OS metadata for the generic iOS placeholder. No physical mobile device was tested.
- The release product check accepted the matching library and rejected the saved pre-optimization library when paired with the new executable. The post-verification CLI, default Metal library and package library matched the files used for timing byte for byte.
- An additional M6 check selected the original Studio attention entry point from both libraries. All six synthetic cases matched. This checks the retained kernel on M6 only.
