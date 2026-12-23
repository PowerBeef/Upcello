# Studio as the production model on Apple M6

Measured 22 December 2026 on an Apple M6 with 16 GiB, macOS 27.3 and Xcode 27.3 (27C47). All inference ran serially in Release. The control is the tuned two-model working tree saved immediately before the split, including the [M6 transformer improvements](M6_DIT_KERNELS.md). The comparison is against that executable. The [v1.1.0 receipt](baselines/m6-studio-1.1.0.json) predates those optimizations and uses different sampling.

**Image quality.** All 16 Studio scene and heap outputs matched their corresponding control byte for byte. The offline Reference build matched the previous desktop Reference output on both heaps for all eight scenes. All eight 4096 × 4096 Studio PNG exports were identical across the preliminary and final comparisons.

**Performance.** The sustained difference was +0.08% wall time and +0.09% steady GPU time. An initial 768 MiB tile slowdown of 1.20% did not recur in six shorter matched pairs. The measurements support practical parity on this Mac. They do not establish a speedup.

## Export timing

The [sustained export harness](../docs/DEVELOPMENT.md#measure-sustained-exports) used a 1024 × 1024 Display P3 fixture, 4× output and 25 overlapping tiles at 768 MiB. Each launch started a fresh process. Wall times come from the CLI. Steady GPU time is the mean of tiles 2 through 25. The order was control, Studio, Studio, control.

| Final comparison | Control | Studio | Change |
|---|---:|---:|---:|
| Mean 4096 × 4096 wall time | 60.633 s | 60.680 s | +0.08% |
| Steady GPU time per tile | 2414.183 ms | 2416.302 ms | +0.09% |
| Transformer per tile | 1656.192 ms | 1657.077 ms | +0.05% |

The preliminary 100-tile comparison, before stricter scale validation and checkpoint handling, measured 60.608 s vs 60.790 s (+0.30%). It is separate from the final timing. The [export samples](m6-studio-only-exports.csv) identify both matrices and include the PNG digests.

## Tile timing

Each case used one warm-up and six measured 1024 × 1024 tiles. Profiling followed timing. The second pass reversed build and heap order. These [48 measurements](m6-studio-only-timing.csv) give 12 samples per build and heap. Negative changes indicate lower latency.

| Heap | Control mean | Studio mean | Change | Control median | Studio median |
|---|---:|---:|---:|---:|---:|
| 768 MiB | 2415.64 ms | 2444.72 ms | +1.20% | 2417.54 ms | 2433.79 ms |
| 512 MiB | 2468.23 ms | 2458.00 ms | −0.41% | 2468.68 ms | 2454.32 ms |

The first 768 MiB comparison rose from 2415.34 to 2461.69 ms. With reversed order the means were 2415.94 and 2427.75 ms. The transformer accounted for 24.59 ms of the 29.08 ms pooled difference. On 512 MiB, the first comparison dropped from 2497.30 to 2475.99 ms and the reverse comparison went from 2439.16 to 2440.01 ms.

A [follow-up on 768 MiB](m6-studio-only-pairs.csv) shortened the time between comparisons. Six pairs ran with one warm-up and three timed tiles per process, alternating which build led across three control-first and three Studio-first pairs. Profiling was off. The means were 2412.85 ms for the control and 2405.61 ms for Studio (-0.30%). The median paired change was -0.17%, ranging from -0.98% to +0.14%.

## Image verification

The [exact suite](../docs/DEVELOPMENT.md#compare-studio-attention-builds-and-check-lossless-optimizations) rendered 56 tiles across architecture, a chart, text, wildlife, portraits and illustration at 1×, 2× and 4×. Each of 32 comparisons checked all 3,145,728 float32 values directly and by SHA-256. The [per-scene data](m6-studio-only-qc.csv) records the input and output hashes, baked indices and scores. The Studio strip cache has its own rounding and therefore its own control.

Only the architecture tile at 4× and creativity 4 has a saved PyTorch BF16 oracle. The other fixtures provide relative checks against the control and offline Reference. One scene's score does not establish perceptual equivalence on every input.

| Output | PSNR vs PyTorch | MS-SSIM | Mean ΔE₀₀ |
|---|---:|---:|---:|
| Studio 768 MiB | 44.426 dB | 0.99757 | 0.5111 |
| Studio 512 MiB | 44.689 dB | 0.99765 | 0.5041 |
| Reference 768 and 512 MiB | 48.824 dB | 0.99879 | 0.3348 |

Across all eight scenes, average Studio agreement with offline Reference was 43.832 dB / 0.99634 MS-SSIM / 0.5902 ΔE₀₀ at 768 MiB and 43.777 dB / 0.99635 / 0.5970 at 512 MiB. These values were identical before and after the split. The lowest PSNR was the high-creativity 4× wildlife crop, 34.125 dB on 768 MiB. This existing difference from BF16 is worth retaining in future QC.

## Build and test evidence

- The production Metal library went from 1,028,316 to 905,308 bytes (−12.0%). The CLI, Mac app and generic iOS app contain the Studio projection kernels. The standalone QC binary and shader library each failed the production guard as expected.
- Each engine rejected the other real container by explicit path. Catalog and MCP tests cover the public model list. An incompatible checkpoint cannot restore any cached pixels. Legacy history and files stay in place.
- Metal API validation ran separately on all four model and heap combinations. All four outputs matched the expected raw bytes. The paired oracle command independently reproduced both desktop outputs.
- The integrated check passed ten SwiftPM runtime tests and 54 macOS tests. The two opt-in live cases passed separately. The final quick suite passed 60 Python tests. ShellCheck, Ruff and offline Metal compilation passed.
- The Mac UI test confirmed Studio and the absence of Reference in Settings. The unsigned runner exited before connection. The local ad hoc runner passed, but all three window captures were 1200 × 690, leaving smaller layouts unverified.
- One runtime smoke run measured 8.30 W8A8 TOPS against the existing 10 TOPS floor. Three isolated CLI repeats measured 13.80, 10.96 and 25.25 TOPS. The unchanged integrated rerun passed with 18.44 TOPS in CLI smoke. This short kernel check remains variable.
- The iOS app and test bundles compiled for a generic device. A 512 MiB run on M6 verifies the strip path only. Physical iPhone and iPad performance, memory pressure and thermals remain unverified for this revision.

## Reproduction

Follow the [development guide](../docs/DEVELOPMENT.md#verify-reference-heap-parity) to build the two tools and preserve control shader bundles. For this migration the same pre-split binary supplied both controls. On subsequent runs save the two matching executables independently. The working tree was based on `81f377e` with local changes. The hashes below identify the actual tested products.

| Build | Executable SHA-256 | Metal library SHA-256 |
|---|---|---|
| Tuned control | `8cad0693827beea9716305e0efb29bce045d2e3a094d82e8e1b68b5734c379fb` | `7b53113bc596cb34cbdd4c6a196c29ab52a0586e04cd53304df40a81c76da5c2` |
| Studio | `255fef1d13c3a623aa45f170f2baec819d07e2106537df55160ded6350b04f38` | `a6f589598de69b07229df3cd45ac63eb1afe4d530f0c7ab2944de7f46dcb8a7d` |
| Offline Reference | `393736c0eaa99f113178345ee1aaa486b35f1b63ec76a45ee66c72f68103ba4c` | `d42e9b2eb61416fd123013431690b646619e71282b744712af09f2c7b9b0ed96` |

The tracked [Studio catalog](../config/model-catalog.json) and [offline Reference descriptor](../tools/quality-harness/reference-model.json) pin the weight hashes. Raw tensors, photos, proof sheets, test bundles and full receipts stay local.
