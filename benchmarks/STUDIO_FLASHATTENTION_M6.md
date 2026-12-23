# Studio FlashAttention on the Apple M6

Measured on 22 December 2026 with a 16 GiB Apple M6, macOS 27.3 (26C62) and Xcode 27.3 (27C47). All inference ran serially. Timed builds used Release, with Metal validation off.

**Keep the Studio change for Apple11 Macs running macOS 27.3 or later.** Attention latency fell 1.72% across six paired profiles at 512 MiB. Transformer time fell in all four rounds of 4096 × 4096 exports on the 768 MiB heap. All 32 raw comparisons and 16 exported PNGs matched their controls.

Mean export time fell by 193 ms, from 59.480 s to 59.287 s (0.32%). Five of eight adjacent pairs favored the new schedule. The variation between pairs was larger than the average gain. The evidence for lower kernel latency is stronger than the evidence for a repeatable change in full export time. The short 768 MiB test was 0.16% slower.

## How the candidate works

The control was the clean [Studio W8A8 checkout](https://github.com/PowerBeef/Upcello/commit/8b5570ee4d376503a54c26ef19adf79b113c4ead). The candidate specializes Studio's head-grouped FlashAttention on Apple11 Macs running macOS 27.3 or later. Both use 128 threads per threadgroup and process 64 queries against 32 consecutive blocks of 128 keys. The weights, tensor layouts, FP16 Q/K scores, BF16 probabilities and values, FP32 output accumulation and final BF16 conversion stay the same.

The first key block starts with no previous contributions. Its maximum and probability sum can initialize each row directly. Processing that block separately eliminates a test for the initial state inside the remaining row updates. The shader requests loop unrolling by eight rows and two key blocks at a time. The 31 remaining blocks still accumulate in the same order, including the final unpaired block. The threshold for updating the maximum remains 2.0.

The exploratory runs screened 68 alternatives in 79 profiles including controls and repeats. They tested reuse of query data, tile sizes, synchronization, score storage and softmax scheduling. Caching queries in a cooperative input tensor required one SIMD group per operation. It increased latency. Processing 128 queries together required reusing space in the 32 KiB threadgroup buffer and additional barriers. That also increased latency. Screening profiles determined which schedule advanced to full testing. They are separate from the Release results.

## Single-tile timing

Each build and heap combination ran one warm-up, six timed 1024 × 1024 tiles and one separate kernel profile. The second round reversed the order of both builds and heaps. See the [48 tile samples](m6-flash-tiles.csv) and [stage timings and eight profiles](m6-flash-profiles.csv). Negative percentages mean lower latency.

| Heap | Run order | Control, ms | Candidate, ms | Change |
|---|---|---:|---:|---:|
| 768 MiB | Control first | 2336.90 | 2337.09 | +0.01% |
| 768 MiB | Candidate first | 2513.89 | 2521.51 | +0.30% |
| 768 MiB | Pooled | 2425.40 | 2429.30 | +0.16% |
| 512 MiB | Control first | 2355.43 | 2391.53 | +1.53% |
| 512 MiB | Candidate first | 2456.22 | 2413.52 | −1.74% |
| 512 MiB | Pooled | 2405.82 | 2402.52 | −0.14% |

The control itself moved from 2336.90 to 2513.89 ms on the 768 MiB heap. The profiles all reported nominal thermal state. The data do not establish what caused this drift. Mean transformer time fell 0.26% at 768 MiB and 0.22% at 512 MiB. Mean profiled attention time across all four cases per build was 541.70 ms for control and 539.25 ms for the candidate (−0.45%). These short tests alone do not establish an end-to-end improvement.

### Short paired runs on the strip heap

To reduce the gap between comparable runs, we also ran [six adjacent pairs](m6-flash-pairs.csv) at 512 MiB. Each launch used one warm-up, two measured tiles and one separately instrumented tile. The control went first in pairs 1, 4 and 5. All twelve profiles reported nominal thermal state.

| Mean per tile | Control | Candidate | Change | Pairs with lower candidate latency |
|---|---:|---:|---:|---:|
| GPU | 2373.91 ms | 2356.37 ms | −0.74% | 5 of 6 |
| Transformer | 1588.70 ms | 1578.01 ms | −0.67% | 4 of 6 |
| FlashAttention profile, 50 dispatches | 524.25 ms | 515.21 ms | −1.72% | 6 of 6 |

The candidate's measured decoder time also fell 1.75% on this run, even though that code was unchanged. This limits how much of the full-tile difference we can attribute to attention.

### Isolated GPU dispatches

The [standalone probe](experiments/flash-probe.mm) compares the two Release Metal libraries on the same synthetic tensors with 20 heads, 4,096 tokens and 128 channels per head. It covers tied scores, Gaussian inputs and a final 128-key block with keys multiplied by six to exercise late changes in the maximum. Each case warms both pipelines once, then alternates the first pipeline in 32 pairs. The [192 measurements](m6-flash-dispatches.csv) use Metal command buffer feedback. Each buffer contains one dispatch.

| Input | Control mean | Candidate mean | Mean change | Median paired change |
|---|---:|---:|---:|---:|
| Uniform scores | 10.4829 ms | 10.2472 ms | −2.25% | −2.01% |
| Gaussian | 10.6319 ms | 10.4430 ms | −1.78% | −1.55% |
| Larger final block | 10.6457 ms | 10.4992 ms | −1.38% | −1.87% |

All three final output tensors matched bit for bit, with 31,457,280 finite BF16 elements in total. This test isolates one operation using synthetic input. It excludes surrounding work, production allocation patterns and other layers.

## Sustained exports

Sixteen separate Studio Release CLI processes enlarged the same Display P3 wildlife fixture 4× at creativity 4, using the 768 MiB heap. Each 4096 × 4096 PNG required 25 tiles. All runs hit their pipeline archives. Verifying the model before timing may warm the file cache. Profiling and Metal validation ran separately. See the [16 exports and 400 tile timings](m6-flash-exports.csv).

| Mean measurement | Control | Candidate | Change |
|---|---:|---:|---:|
| Wall time per export | 59.480 s | 59.287 s | −0.324% |
| GPU per export | 59.192 s | 59.004 s | −0.316% |
| Transformer per export | 40.212 s | 40.003 s | −0.520% |
| VAE encoder per export | 8.448 s | 8.466 s | +0.206% |
| VAE decoder per export | 10.516 s | 10.520 s | +0.042% |
| GPU per tile, tiles 2–25 | 2368.76 ms | 2361.11 ms | −0.323% |

Each round used two adjacent pairs. The build that started a round also finished it. The first eight exports gave the candidate a mean advantage of 37 ms. The second set of eight repeated the experiment with the starting order reversed.

| Round | First build | Wall time change | Steady GPU change | Transformer change |
|---:|---|---:|---:|---:|
| 1 | Control | −0.127% | −0.096% | −0.172% |
| 2 | Candidate | +0.002% | ≈0.00% | −0.189% |
| 3 | Candidate | −0.549% | −0.542% | −0.938% |
| 4 | Control | −0.618% | −0.651% | −0.774% |

The candidate finished sooner in five of eight adjacent pairs. The mean saving was 192.6 ms and the median was 221.7 ms. The sample standard deviation of the paired differences was 421.5 ms. Each export counts once. Tiles within the same image share startup, memory and thermal conditions.

The GPU total includes an initial ring clear outside the 25 tile intervals. An auxiliary CSV check initially assumed this gap would be under 1 ms. One export had a 1.211 ms gap. The event logs and stage totals passed the harness check, which bounds the gap by measured tiling time. All 16 exports are included.

All 16 PNGs were byte-identical with SHA-256 `25f27d6eb7acb3ceeb71752829fb9d74be71b8a0bb4c4d477654bf8145fa14ec`, matching the [W8A8 export](STUDIO_W8A8_M6.md). The historical wildlife input contains a comparison divider and handle. Conclusions about sustained latency are limited to this workload on one Mac.

## Image quality

The [exact suite](../docs/DEVELOPMENT.md#compare-studio-attention-builds-and-check-lossless-optimizations) ran 56 renders. All 32 raw RGB comparisons passed byte for byte, covering 100,663,296 FP32 values. The eight scenes include architecture, a generated chart and type, wildlife, illustration and portraits at 1×, 2× and 4×. Each Studio heap matched its own control in all eight scenes. The two Studio heap sizes still produce distinct outputs. Both offline Reference heaps matched the original 768 MiB Reference output.

A separate check compared all raw files with the [existing input, output and quality records](m6-studio-only-qc.csv). Every SHA-256, PSNR, MS-SSIM and mean ΔE₀₀ matched. Four additional architecture renders with Metal API validation enabled matched the appropriate control. The suite generated 16 comparison sheets. Visual inspection of the architecture detail at 768 MiB and portrait hair at 512 MiB showed black 10× difference maps.

Only the architecture fixture at 4× and creativity 4 has a saved PyTorch BF16 oracle. Its scores were unchanged.

| Output | RGB PSNR, dB | MS-SSIM | Mean ΔE₀₀ |
|---|---:|---:|---:|
| Studio 768 MiB | 44.426 | 0.99757 | 0.5111 |
| Studio 512 MiB | 44.689 | 0.99765 | 0.5041 |
| Offline Reference, both heaps | 48.824 | 0.99879 | 0.3348 |

## Reproduction

1. Save both Release control products following [the development workflow](../docs/DEVELOPMENT.md#compare-studio-attention-builds-and-check-lossless-optimizations). The commands below use its `control` and `products` variables. Keep the Swift package bundles with their matching executables.
2. Build the candidate using `./scripts/dev.sh cli` and `./scripts/build_offline_qc.sh`. Run the Studio benchmark matrix with `--cases studio studio-strip --runs 6 --warmup 1 --profile` on each build. Repeat with build order reversed and `--cases studio-strip studio`. For the shorter pairs use `--cases studio-strip --runs 2 --warmup 1 --profile`.
3. Run the [sustained checks](../docs/DEVELOPMENT.md#measure-sustained-exports) in four fresh directories. Start with the control in rounds 1 and 4. Use `--candidate-first` in rounds 2 and 3. Supply all four directories to `./scripts/quality_eval.sh sustained-summary`.
4. Run `./scripts/quality_eval.sh attention` with `--require-exact`, `--control-cli`, `--reference-control-cli` and a fresh output directory. Keep the two models serial. Run Metal API validation separately.

For the synthetic comparison, use the Apple11 Mac and the saved and rebuilt Studio libraries. The probe uses the runtime smoke helpers in a standalone executable. It never loads a model. Both libraries must implement the 128-thread, 64-query, head-grouped kernel with the same tensor interface. Check the exit status before using the CSV.

```sh
src=Packages/UpcelloRuntime/Sources/CUpcelloMetal4
lib=UpcelloRuntime_UpcelloKernels.bundle/Contents/Resources/UpcelloKernels.metallib
xcrun clang++ -std=c++20 -O2 -Werror -fobjc-arc -I "$src" -I "$src/include" \
  -framework Foundation -framework Metal benchmarks/experiments/flash-probe.mm \
  -o build/flash-probe
build/flash-probe "$control/$lib" "$products/$lib" > build/flash-dispatches.csv
```

## Build identities

The Studio and offline controls came from the preceding [W8A8 test](STUDIO_W8A8_M6.md). Only the shader sources changed between builds. The hashes refer to the Metal libraries in the Swift package bundles.

| Build | Executable SHA-256 | Loaded Metal library SHA-256 |
|---|---|---|
| Studio control | `c2dcda75c5779418bd3bd68b82346d1fd5d9d86db03e0b0e211cf26dd638a0ab` | `cf9dc81fc6eb19a398beca43281e5c99ff7ff41b7278770570c399d60aa7ce4a` |
| Studio candidate | `c2dcda75c5779418bd3bd68b82346d1fd5d9d86db03e0b0e211cf26dd638a0ab` | `94d76e242150891c59daf7fdeb452fd06a83ffcf2d18f69d39698dbcf4837920` |
| Reference control | `393736c0eaa99f113178345ee1aaa486b35f1b63ec76a45ee66c72f68103ba4c` | `3db47dc9f53a9c4aae6276c4ba92a48b62f023a2bcd8b328bb2416eaa396c6b8` |
| Reference rebuilt | `393736c0eaa99f113178345ee1aaa486b35f1b63ec76a45ee66c72f68103ba4c` | `384cfc5696cb7d271fa9554fd9a30d3351dfeca415ff7639d84c0518407223cf` |

Verified model digests were `3540ab6a5a4cec18378ab08ed8103f7269172633f9063967d51d670dcec4edee` for Studio and `fd9c87a57433bde5f2b1a76348f3ac6f80732a2b7c9409e98f87be655eb5f67e` for offline Reference.

## Scope checks

The existing host code selects the head-grouped kernel only on Apple11 Macs running macOS 27.3 or later. The offline build sets `UPCELLO_OFFLINE_QC` at shader compile time. It keeps the original loop. Comparing compiler output with `metal -std=metal4.1 -S -emit-llvm` showed matching bodies for the 2D FP16 and hybrid INT8 kernels with the macOS and iOS SDKs and for all three attention kernels in the offline build, ignoring metadata identifiers. The head-grouped specialization also compiles into the iOS library, where the host does not select it.

No physical iPhone, iPad or Apple10 Mac was tested. The M6 strip heap exercises the 512 MiB memory layout. It cannot establish mobile speed, memory pressure or thermal behavior.

## Integration checks

`./scripts/dev.sh lint`, `verify`, `live-test` and `ios-test-build` passed. The runs covered 77 Python tests, 10 runtime tests, 54 ordinary Mac tests, both opt-in Studio tests, offline shader compilation, GPU smoke and generic iOS builds. Xcode emitted test-launch diagnostics and generic destination warnings. The two live tests ran separately and passed without skips.

The rebuilt CLI, its main library and its bundled library matched the benchmarked candidate byte for byte. A separate run of the synthetic probe with Metal API validation also passed all three cases. The model-free `sustained-summary` audit verified the original event logs and PNGs across all four rounds.
