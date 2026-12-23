# Studio W8A8 feed-forward projection on the M6

Measured 22 December 2026 on a 16 GiB Apple M6, macOS 27.3, Xcode 27.3 (27C47), Release. The control was the clean [Studio-only commit](https://github.com/PowerBeef/Upcello/commit/d3bcd58e179997b50fa3bcc10442fcd4e7b14c84). The candidate added the host selection and the Metal specialization in this change. No models ran concurrently.

## What changed

The feed-forward input projection writes a scale per token for each group of 512 channels. The output projection used to copy 20 × 64 FP32 scales into each threadgroup before multiplying. On Apple11 Macs with macOS 27.3 or later, the kernel now reads the scales from the existing device buffer as each group is processed. The channel scales and gates stay in threadgroup memory. The two kernels share their implementation, with the scale read selected at compile time.

Compiling both pipelines from the candidate's bundled Metal library with the engine's Metal 4 descriptors showed 7,168 bytes of static threadgroup memory for the staged kernel and 2,048 bytes for direct reads. Both reported a thread execution width of 32. This saves 5 KiB per threadgroup. Process memory and the activation heap are different measurements.

The INT8 quantizer, weights, grouping, 64 × 256 tile, 256 threads, FP32 multiplication and FMA order, and BF16 rounding are unchanged. There is no additional dispatch or placement heap allocation. Other Apple11 configurations retain staged scales. Apple10 retains 256-channel groups. Offline Reference uses a separate BF16 projection.

Exploratory runs screened changes to the shape of the matrix tile, group loop unrolling, channel loads, activation packing and reductions. A 128 × 128 output tile and full group loop unrolling increased output projection time. Changes to quantization and synchronization gave inconsistent results. Only the direct scale read advanced to the Release comparison.

## Single-tile results

The first round ran control then candidate, each at 768 then 512 MiB. The second ran candidate then control, each at 512 then 768 MiB. Each case used one warm-up and six timed 1024 × 1024 tiles followed by a separate profile. The [48 individual samples](m6-w8a8-tiles.csv) exclude profiling and validation. Negative changes mean less time.

| Heap | Round | Control mean, ms | Candidate mean, ms | Change |
|---|---|---:|---:|---:|
| 768 MiB | Control first | 2416.54 | 2390.89 | −1.06% |
| 768 MiB | Candidate first | 2412.06 | 2346.42 | −2.72% |
| **768 MiB** | **Pooled** | **2414.30** | **2368.65** | **−1.89%** |
| 512 MiB | Control first | 2433.88 | 2399.62 | −1.41% |
| 512 MiB | Candidate first | 2433.73 | 2353.94 | −3.28% |
| **512 MiB** | **Pooled** | **2433.81** | **2376.78** | **−2.34%** |

Median latency fell from 2413.87 to 2360.16 ms at 768 MiB and from 2435.90 to 2382.41 ms at 512 MiB. The transformer mean fell 3.14% and 3.89% respectively. The unchanged VAE stages took 0.62% to 1.13% longer in these short samples. The first 768 MiB candidate run had 1.89% variation, larger than its 1.06% advantage. Reversing the order and measuring full exports help separate small changes from run-to-run variation.

### Kernel profiles

Means below are over [four profiles per build](m6-w8a8-profiles.csv) covering both heaps. All eight reported nominal thermal state. The table sums each operation over the 50 transformer blocks. These instrumented measurements are separate from the timed tile samples.

| Operation | Control, ms | Candidate, ms | Change |
|---|---:|---:|---:|
| **Feed-forward output** | **457.64** | **397.54** | **−13.13%** |
| Feed-forward input and grouped quantization | 314.94 | 310.94 | −1.27% |
| AdaLN and quantization | 27.04 | 27.75 | +2.60% |
| Attention output quantization | 10.72 | 11.12 | +3.74% |
| QKV projection | 225.51 | 225.47 | −0.02% |
| Attention output projection | 86.79 | 85.58 | −1.39% |
| FlashAttention | 525.06 | 525.59 | +0.10% |

The two standalone quantizer buckets together increased by 1.10 ms. Their code did not change. The feed-forward output improved in every profile pairing. FlashAttention remains the largest individual transformer operation.

## Sustained 4096 × 4096 exports

The [100 tile timings](m6-w8a8-exports.csv) cover four separate CLI processes, each enlarging the same Display P3 wildlife image 4× at creativity 4 on the 768 MiB heap. All four hit their pipeline archive. The model integrity check preceded timing, so this is a warm workload. The steady-state GPU mean excludes tile 1 of each export.

| Measurement | Control | Direct reads | Change |
|---|---:|---:|---:|
| **Mean wall time** | **61.239 s** | **59.684 s** | **−2.54%** |
| Total GPU per export | 60.921 s | 59.401 s | −2.50% |
| Transformer per export | 41.775 s | 40.406 s | −3.28% |
| Encoder per export | 8.519 s | 8.442 s | −0.91% |
| Decoder per export | 10.611 s | 10.537 s | −0.70% |
| Steady GPU per tile | 2433.89 ms | 2376.33 ms | −2.37% |

In execution order the wall times were 61.115 s (control), 59.839 s, 59.529 s and 61.363 s (control). All four PNGs had SHA-256 `25f27d6eb7acb3ceeb71752829fb9d74be71b8a0bb4c4d477654bf8145fa14ec`. Both candidate exports finished faster than either control. The small VAE increases from the short tests did not recur. These are two observations per build on one Mac and one image.

## Image quality

The exact suite ran 56 renders across eight cases at 1×, 2× and 4×. All 32 raw RGB comparisons passed, covering 100,663,296 FP32 values. Each Studio heap matched its own control in all eight cases. Both offline Reference heaps matched the saved 768 MiB Reference control. Studio's two heaps retain their existing differences. Each fresh input hash, target hash and score also matched the [previously recorded comparison table](m6-studio-only-qc.csv).

Four additional architecture renders with Metal API validation enabled matched the corresponding raw controls. The 16 comparison sheets include 10× difference maps. Visual checks of the typography and wildlife crops showed no changes. The wildlife sample contains a comparison divider and handle from the source image. It exercises fine detail and graphics together. Use it for regression checks. A separate clean source would be needed to assess photographic quality in isolation.

The architecture fixture at 4× and creativity 4 is the only case with a saved PyTorch BF16 result. Scores against that oracle remained unchanged.

| Output | RGB PSNR, dB | MS-SSIM | Mean ΔE₀₀ |
|---|---:|---:|---:|
| Studio 768 MiB | 44.426 | 0.99757 | 0.5111 |
| Studio 512 MiB | 44.689 | 0.99765 | 0.5041 |
| Offline Reference, either heap | 48.824 | 0.99879 | 0.3348 |

## Reproduction and scope

Use the [development workflow](../docs/DEVELOPMENT.md#studio-performance-changes) with separate Studio and offline controls. Save the executable, adjacent Metal library and complete Swift package bundle for each. Build both targets again for the candidate. The offline executable was unchanged because its host code uses the separate BF16 path. Its bundled library was rebuilt.

- Run the benchmark matrix with `--cases studio studio-strip --runs 6 --warmup 1 --profile`. Reverse build order and pass `--cases studio-strip studio` for the repeat. The first candidate processes compiled their pipelines. The second round and all export processes had archive hits.
- Run the [sustained check](../docs/DEVELOPMENT.md#measure-sustained-exports) with `--tier studio` and the saved production control.
- Run [exact image verification](../docs/DEVELOPMENT.md#compare-studio-attention-builds-and-check-lossless-optimizations) with `--require-exact` and both saved controls. Run Metal validation separately from timing.

| Build | Executable SHA-256 | Loaded Metal library SHA-256 |
|---|---|---|
| Studio control | `255fef1d13c3a623aa45f170f2baec819d07e2106537df55160ded6350b04f38` | `a6f589598de69b07229df3cd45ac63eb1afe4d530f0c7ab2944de7f46dcb8a7d` |
| Studio direct reads | `c2dcda75c5779418bd3bd68b82346d1fd5d9d86db03e0b0e211cf26dd638a0ab` | `cf9dc81fc6eb19a398beca43281e5c99ff7ff41b7278770570c399d60aa7ce4a` |
| Reference control | `393736c0eaa99f113178345ee1aaa486b35f1b63ec76a45ee66c72f68103ba4c` | `d42e9b2eb61416fd123013431690b646619e71282b744712af09f2c7b9b0ed96` |
| Reference rebuilt | `393736c0eaa99f113178345ee1aaa486b35f1b63ec76a45ee66c72f68103ba4c` | `3db47dc9f53a9c4aae6276c4ba92a48b62f023a2bcd8b328bb2416eaa396c6b8` |

The verified Studio model hash was `3540ab6a5a4cec18378ab08ed8103f7269172633f9063967d51d670dcec4edee`. Offline Reference used `fd9c87a57433bde5f2b1a76348f3ac6f80732a2b7c9409e98f87be655eb5f67e`. The hashed libraries correspond to the benchmark and image runs. The [release measurements](HISTORY.md) used different software and sampling.

Only the M6 ran inference here. The 512 MiB strip test used the same Mac. Apple10, earlier macOS versions and physical iOS or iPadOS devices still need separate qualification.

## Build and integration checks

`./scripts/dev.sh lint`, `verify`, `live-test` and `ios-test-build` passed. The checks covered 60 Python tests, 10 runtime tests, 54 ordinary Mac tests, and the two live Studio export and checkpoint tests run separately. Offline shader compilation and Metal smoke passed. The iOS app and test targets compiled for a generic device. Xcode emitted a test-launch diagnostics warning and a generic iOS placeholder message. Neither blocked the checks.

The Studio build check accepted the matching production products and rejected the optimized host paired with either a stale main Metal library or a stale package bundle. The final CLI and bundled library hashes matched the timed build.
