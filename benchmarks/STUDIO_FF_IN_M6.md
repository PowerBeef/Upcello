# Studio W8A8 feed-forward input on Apple M6

Measured 22–23 December 2026 on a 16 GiB Apple M6 with macOS 27.3 (26C62), Xcode 27.3 (27C47) and Release builds. Studio and offline Reference ran sequentially. Metal validation, kernel profiling and export timing used separate runs.

**Mean 4096 × 4096 export time fell from 59.455 s to 59.063 s (0.66%) across 400 tiles.** The paired kernel reduced mean projection and quantization latency by 2.32% in the two-heap matrix and by 1.45% in the six desktop follow-up pairs. It was faster in all ten matched profiles. The isolated kernel averaged 1.38% less GPU time across five synthetic inputs. All 16 PNG exports and 32 raw comparisons matched their controls.

The candidate finished sooner in six of eight adjacent pairs and had lower mean latency in all four rounds. The mean saving was 392 ms per export. The short desktop results were mixed. The 768 MiB single-tile median rose 0.53% in the initial matrix, and the follow-up mean rose 0.35%. The sustained results support keeping the new schedule on the tested Mac path. The size of the benefit depends on the workload and run conditions.

## What changed

The Studio transformer projects each token from 2,560 channels to 10,240. On Apple11, each threadgroup handles 64 tokens and 512 output channels using two 64 × 256 matrix products. Each row needs one maximum over **both** panels to set the scale of the 512 quantized activations. The original kernel published partial row maxima to threadgroup memory for each panel separately.

The new specialization keeps the smoothed FP32 values already needed for quantization. After the second product it compares the absolute values of corresponding channels in the two panels. It tracks four row maxima per thread and publishes a maximum when the row changes or the loop finishes. Only the highest magnitude matters, so this reordering needs no new rounding step.

In the measured M6 layout, four adjacent entries belong to one row. Two rows alternate for the first 32 entries and another two alternate for the next 32. This reduces the number of atomic maximum updates per thread from 32 to four for that layout. The slot choice is a reuse hint. Each slot tracks the actual row from the cooperative tensor, so a different mapping causes a flush on a row change. The kernel uses the same index of the same integer accumulator for both products.

The host selects this specialization only for Studio on Apple11 Macs running macOS 27.3 or later. Other Apple11 devices retain separate reductions. Apple10 keeps its 256-channel groups. Offline Reference continues to use BF16 projections. The grid, 256 threads, 4,608 bytes of threadgroup storage, activation heap and padded output stride are unchanged. The new code preserves the INT32 dot products, FP32 dequantization order, BF16 rounding before erf GELU, inverse smoothing, scale floor, reciprocal, nearest-even rounding and saturation to [−127, 127].

### Screening

We tried changes to matrix shape, workgroup order, direct scale reads, vector packing, register reuse and reduction timing. The first synthetic screen ran 144 comparisons, including controls and related schedules. It rejected 56 on differing output bytes or scales. Some matrix variants changed only one INT8 value out of 41,943,040, enough to exclude them. The largest improvements from small timing samples often failed to repeat. Four candidates advanced to full Studio profiles. The four-row schedule improved in all four additional 32-pair tests with fresh inputs before it advanced to Release testing.

## Sustained exports

The [export timings](m6-ff-in-exports.csv) cover 16 fresh Release CLI processes and 400 tiles. Each run produced a 4096 × 4096 PNG of the Display P3 wildlife fixture at 4×, creativity 4, on the 768 MiB heap. All runs hit their pipeline archives. Model verification preceded each round, which may warm the file cache. The historical wildlife input contains a split-view handle and divider. Timing conclusions are limited to one Mac and this workload.

| Mean | Control | Candidate | Change |
|---|---:|---:|---:|
| Export wall time | 59.455 s | 59.063 s | −0.659% |
| GPU per export | 59.166 s | 58.784 s | −0.645% |
| Transformer | 40.157 s | 39.814 s | −0.854% |
| VAE encoder | 8.462 s | 8.450 s | −0.141% |
| VAE decoder | 10.531 s | 10.504 s | −0.251% |
| GPU per tile after tile 1 | 2367.38 ms | 2352.32 ms | −0.636% |

Each round ran two adjacent pairs, with the same build first and last. Negative changes indicate lower latency for the candidate. The model-free summary checked the event logs, build identities, fixture and output hashes, and request IDs.

| Round | First | Wall time | GPU after tile 1 | Transformer |
|---:|---|---:|---:|---:|
| 1 | Control | −0.473% | −0.442% | −0.468% |
| 2 | Candidate | −0.359% | −0.304% | −0.549% |
| 3 | Candidate | −1.752% | −1.777% | −2.331% |
| 4 | Control | −0.030% | +0.001% | −0.035% |

The mean saving was 391.7 ms and the median was 212.4 ms. The sample standard deviation of the paired differences was 539.8 ms. The fourth round was effectively tied. Tiles within an export share the same process and thermal conditions.

All PNGs were byte-identical with SHA-256 `25f27d6eb7acb3ceeb71752829fb9d74be71b8a0bb4c4d477654bf8145fa14ec`, matching the [previous FlashAttention export](STUDIO_FLASHATTENTION_M6.md).

## Sensitivity to run order

The initial series began with the control and the confirmation series began with the candidate. Each used both orders. All timings are included.

| Series | Mean wall time change | Mean transformer change | Median time saved per adjacent pair |
|---|---:|---:|---:|
| First 200 tiles | −0.417% | −0.508% | +212.4 ms |
| Second 200 tiles | −0.900% | −1.200% | +326.3 ms |
| All 400 tiles | −0.659% | −0.854% | +212.4 ms |

The first pair in the confirmation series favored the candidate by 1538 ms. Leaving out each pair in turn puts the mean wall time change between −0.780% and −0.385%. This range describes sensitivity to individual pairs.

## Individual tiles

Both Studio builds ran one warm-up, six measured 1024 × 1024 tiles and one separate profile on each heap. The second round reversed the build and heap order. All eight profiles reported nominal thermal state and all runs hit their pipeline archives. See [48 tile samples](m6-ff-in-tiles.csv) and [eight kernel profiles](m6-ff-in-profiles.csv). Lower latency is better.

| Heap | First build | Control, ms | Candidate, ms | Change | Input projection with quantization, control → candidate |
|---|---|---:|---:|---:|---:|
| 768 MiB | Control | 2326.77 | 2327.01 | +0.01% | 312.11 → 303.84 ms |
| 768 MiB | Candidate | 2390.93 | 2379.11 | −0.49% | 323.60 → 320.99 ms |
| 768 MiB | Pooled | 2358.85 | 2353.06 | −0.25% | 317.86 → 312.42 ms |
| 512 MiB | Control | 2347.47 | 2334.61 | −0.55% | 311.31 → 303.83 ms |
| 512 MiB | Candidate | 2392.83 | 2348.52 | −1.85% | 319.28 → 308.33 ms |
| 512 MiB | Pooled | 2370.15 | 2341.57 | −1.21% | 315.30 → 306.08 ms |

The projection and quantization time summed over all 50 blocks fell in each matched profile. The mean across both heaps fell from 316.58 to 309.25 ms (2.32%). Other operations also moved. The unchanged output projection fell by 2.09% and attention output quantization rose by 4.33%. Isolated comparisons help distinguish kernel changes from timing variability.

Median 768 MiB tile latency rose from 2350.03 to 2362.38 ms (+0.53%), while the 512 MiB median fell from 2364.02 to 2343.62 ms (−0.86%). The control itself moved by 64 ms between the two 768 MiB rounds. The desktop mean difference of 5.79 ms is small relative to this variation.

### Paired desktop follow-up

The [six additional pairs](m6-ff-in-pairs.csv) used the 768 MiB heap. Each launch used one warm-up, two measured tiles and one separately profiled tile. The control went first in pairs 1, 4 and 5.

| Measurement | Control mean | Candidate mean | Change | Faster pairs |
|---|---:|---:|---:|---:|
| GPU per tile | 2309.14 ms | 2317.23 ms | +0.350% | 2/6 |
| Transformer | 1555.46 ms | 1566.65 ms | +0.720% | 1/6 |
| Input and quantization profile | 308.26 ms | 303.80 ms | −1.446% | 6/6 |

The projection was faster in every additional pair. The rest of the transformer more than offset the savings in these short tests. Full desktop tiles took 8.09 ms longer on average. All twelve profiles reported nominal thermal state. This result motivated a second series of sustained exports with the opposite starting order.

## Isolated projection and quantization

The [Metal probe](experiments/ff-in-probe.mm) uses the two Release libraries with synthetic INT8 tensors of the production dimensions. It includes zero rows, checks both halves of every group and verifies that the 128 padding bytes after each token remain untouched. Each of five seeds exercises 41,943,040 INT8 activations and 81,920 FP32 scales. All matched bit for bit before and after timing. A separate run with Metal API validation passed.

The [160 pairs](m6-ff-in-dispatches.csv) alternate the first pipeline after one warm-up each per seed. Each time comes from Metal feedback for one dispatch. This measures the fused operation with shared buffers, excluding initialization, other layers and image processing.

| Seed | Control mean | Candidate mean | Change | Faster pairs |
|---|---:|---:|---:|---:|
| 2996 | 6.3209 ms | 6.1935 ms | −2.016% | 21/32 |
| 777 | 6.4217 ms | 6.3973 ms | −0.379% | 16/32 |
| 127 | 6.1981 ms | 6.1699 ms | −0.455% | 21/32 |
| 2026 | 6.2244 ms | 6.1347 ms | −1.441% | 21/32 |
| 3456 | 6.3394 ms | 6.1751 ms | −2.592% | 22/32 |
| Pooled | 6.3009 ms | 6.2141 ms | −1.377% | 101/160 |

## Image quality

The exact comparison suite used eight scenes at 1×, 2× and 4× with creativity levels ranging from 0 through 8. The 56 renders produced 32 raw comparisons. All **100,663,296 FP32 values matched byte for byte**. Each Studio heap matched its previous output. Both rebuilt offline Reference heaps matched the old 768 MiB Reference output. This comparison preserves existing differences between the two Studio heap sizes.

All input and result hashes and recorded scores also matched the [Studio migration table](m6-studio-only-qc.csv). Four additional architecture renders under Metal API validation matched their controls. Visual checks of two of the 16 proof sheets showed no changes in letter edges at 768 MiB or individual feather details at 512 MiB in the 10× difference images.

The architecture case at 4× and creativity 4 is the only fixture with an upstream PyTorch BF16 oracle. Its scores stayed unchanged.

| Output | RGB PSNR | MS-SSIM | Mean ΔE₀₀ |
|---|---:|---:|---:|
| Studio 768 MiB | 44.426 dB | 0.99757 | 0.5111 |
| Studio 512 MiB | 44.689 dB | 0.99765 | 0.5041 |
| Reference on both heaps | 48.824 dB | 0.99879 | 0.3348 |

## Reproduction

Use the [Studio control workflow](../docs/DEVELOPMENT.md#compare-studio-attention-builds-and-check-lossless-optimizations). Save both control products from [the FlashAttention revision](https://github.com/PowerBeef/Upcello/commit/0f3d28d9d6ec6d2eeb068fe870d158c4f61b719b) before rebuilding. Keep the Swift package shader bundle and adjacent library with each CLI. Rebuild Studio and offline Reference separately.

1. For individual tiles, pass `--cases studio studio-strip --runs 6 --warmup 1 --profile` to `./scripts/dev.sh bench`. Use `--cli "$control/upcello"` for the control. Reverse build order and use `--cases studio-strip studio` for the second round.
2. Run `./scripts/quality_eval.sh attention` with `--require-exact`, the saved `--control-cli` and `--reference-control-cli`, and a fresh output directory. Keep Metal API validation separate from timing.
3. Run the [sustained export check](../docs/DEVELOPMENT.md#measure-sustained-exports) with Studio, alternating which executable runs first. Pass all output directories to `./scripts/quality_eval.sh sustained-summary` before pruning the PNGs and logs.

To isolate the projection on an Apple11 Mac, use the same `control` and `products` variables. This program loads only the two Metal libraries and synthetic inputs. It checks both panels, the scale buffer and the untouched padding. A nonzero exit invalidates the CSV.

```sh
src=Packages/UpcelloRuntime/Sources/CUpcelloMetal4
lib=UpcelloRuntime_UpcelloKernels.bundle/Contents/Resources/UpcelloKernels.metallib
xcrun clang++ -std=c++20 -O2 -Werror -fobjc-arc -I "$src" -I "$src/include" \
  -framework Foundation -framework Metal benchmarks/experiments/ff-in-probe.mm \
  -o build/ff-in-probe
build/ff-in-probe "$control/$lib" "$products/$lib" > build/ff-in-dispatches.csv
```

## Build identities

| Build | CLI SHA-256 | Loaded Metal library SHA-256 |
|---|---|---|
| Studio control | `c2dcda75c5779418bd3bd68b82346d1fd5d9d86db03e0b0e211cf26dd638a0ab` | `94d76e242150891c59daf7fdeb452fd06a83ffcf2d18f69d39698dbcf4837920` |
| Studio paired panels | `2618d88d83aa8b8714f4f52ac1f360d02f1de9b4c72b6a8a57af847be4e4f432` | `2e3947586dbf26f6eaa4880a285c06f8185252fcceadeb541eecd6f64b541fc0` |
| Reference control | `393736c0eaa99f113178345ee1aaa486b35f1b63ec76a45ee66c72f68103ba4c` | `384cfc5696cb7d271fa9554fd9a30d3351dfeca415ff7639d84c0518407223cf` |
| Reference rebuilt | `393736c0eaa99f113178345ee1aaa486b35f1b63ec76a45ee66c72f68103ba4c` | `bbded1413621293ef74def9bf7eaab5b002aa08bde8c15a369d7f090217c54cc` |

Studio used `3540ab6a5a4cec18378ab08ed8103f7269172633f9063967d51d670dcec4edee` and Reference used `fd9c87a57433bde5f2b1a76348f3ac6f80732a2b7c9409e98f87be655eb5f67e`. The models were verified against the production and offline catalogs.

## Scope and safeguards

The build check accepted the matching executable and shader libraries. Pairing the new host with the prior main library or Swift package bundle was rejected. This prevents an incremental build from passing with a missing paired kernel.

In the macOS and iOS compiler output, the 256-channel input and direct-scale output kernel bodies matched the control after normalizing metadata identifiers. The separate-panel 512-channel kernel now shares a helper with the new specialization. Its compiler output changed. We ran this fallback explicitly on the M6 and verified both activations and scales against the control for all five seeds. Physical iPhone, iPad and Apple10 Mac performance remains untested. The 512 MiB results measure the M6 strip layout.

## Integration checks

`./scripts/dev.sh lint`, `verify`, `live-test` and `ios-test-build` passed. The checks covered 77 Python tests, 10 runtime tests, 54 ordinary Mac tests, the two live Studio streaming PNG and checkpoint tests, offline shader compilation, Metal smoke and generic iOS builds. Xcode emitted test-launch diagnostics and generic iOS destination warnings. The two live tests ran separately without skips.

The rebuilt CLI and both the main and bundled shader libraries matched the timed candidate byte for byte. The test suite ran between the first two sustained rounds and the two confirmation rounds. No other model process, profiler or Metal validator ran during export timing.
