# Reference heap parity on Apple M6

22 December 2026 · Apple M6 · 16 GiB · macOS 27.3 · Xcode 27.3 (27C47) · Release

The 512 MiB Reference path now follows the original 768 MiB numerical order. The earlier [diagnostic experiment](STUDIO_FP16_M6.md#reference-heap-investigation) changed the desktop result slightly. This implementation keeps the desktop result as the control and checks each new output against it.

## Runtime changes

- Reference uses four split-KV chunks for VAE attention on both heaps. Studio keeps its existing selection.
- Both Reference heaps use the same folded 2×2 upsampling phases. The strip pass retains the convolution halo and emits partial GroupNorm statistics by absolute spatial block.
- The last two high-resolution residual blocks use the desktop 16 × 8 reduction order. Before computing the tail, the decoder moves 3.71875 MiB of live statistics into retired activation storage. The final 72 rows append their partials there. This fits the existing 512 MiB heap and preserves the original 15 command buffers. [Runtime details](../docs/RUNTIME_ENGINE.md#reference-numerical-order)

## Timing and memory

The control was the pre-fix local Release CLI with the Studio FP16 changes. Both binaries were built from the working tree based on `81f377e`. The CLI verified the actual heap selected at load time. The harness verified the Reference container's size and SHA-256 from the catalog. Both builds ran on AC power with one inference process at a time.

Each build ran two groups in opposite heap order. Each group used one warm-up followed by five timed 1024 × 1024 tiles per heap. All 40 measured GPU times are included. These use the deterministic CLI gradient at timestep 0.244, baked index 19. Setup, file I/O, validation and the extra kernel counter pass are outside the timed measurements. Lower times are better.

| Heap | Control mean | Fixed mean | Change | Fixed median | Fixed range | Fixed CV |
|---|---:|---:|---:|---:|---:|---:|
| 768 MiB | 3,598.53 ms | **3,583.54 ms** | −0.42% | 3,583.26 ms | 3,568.96–3,604.57 ms | 0.32% |
| 512 MiB | 3,808.45 ms | **3,662.43 ms** | −3.83% | 3,664.16 ms | 3,631.16–3,687.05 ms | 0.53% |

The 512 MiB path improved in both groups (−4.03% and −3.64%). It still took 2.20% longer than the larger heap. Treat the small desktop change as run variability. For context, the [historical v1.1.0 desktop mean](baselines/m6-reference-1.1.0.json) was 3,729.27 ms on an older OS and compiler. The paired local measurements are the regression check.

| Stage or resource | 768 MiB before → after | 512 MiB before → after |
|---|---:|---:|
| VAE encoder, mean ms | 330.95 → 330.44 | 329.56 → 332.35 |
| Transformer, mean ms | 2,728.07 → 2,713.59 | 2,733.39 → 2,714.30 |
| VAE decoder, mean ms | 539.52 → 539.51 | **745.51 → 615.79** |
| Profiled process footprint, MiB | 884.5 → 884.5 | 628.0 → 628.0 |
| Command buffers | 13 → 13 | 15 → 15 |

The 512 MiB decoder saved 129.72 ms per tile. Its encoder took 2.79 ms more. In the separate gray-tile profile, decoder 3×3 convolution fell from 595.85 to 491.29 ms and GroupNorm/SiLU from 70.78 to 59.93 ms. Both profiles used Metal counters at nominal thermal state. Process footprint is a single observation per profiled case, separate from reserved heap capacity. All timing groups hit the pipeline cache.

## Image quality

### Previously failing scenes

The saved pre-fix strip tensors and desktop tensors came from the [Studio study](STUDIO_FP16_M6.md). The input, CLI, model and oracle digests matched the current controls. Each tile has 3,145,728 float32 RGB samples. A difference counts unequal bit patterns, including signed zeros. It does not measure visible severity.

| Scene, scale and creativity | Original cross-heap PSNR | Original different samples | New different samples |
|---|---:|---:|---:|
| Architecture ×4, 4 | 53.652 dB | 1,438,108 | 0 |
| Color chart ×4, 6 | 56.452 dB | 1,907,756 | 0 |
| Type ×4, 4 | 57.523 dB | 670,144 | 0 |
| Wildlife ×4, 8 | 43.697 dB | 2,460,163 | 0 |
| Portrait ×4, 0 | 51.551 dB | 2,173,785 | 0 |
| Illustration ×2, 4 | 50.566 dB | 2,454,886 | 0 |
| Portrait ×2, 8 | 45.245 dB | 2,243,045 | 0 |
| Wildlife ×1, 4 | 56.622 dB | 1,251,367 | 0 |
| **Total** | | **14,599,254** | **0** |

### Direct comparison with PyTorch BF16

Only the ×4 architecture tile at creativity 4 has an independent saved float oracle. Other scenes test numerical consistency and preservation of existing desktop output. The older 8-bit quality report uses a different reference encoding.

| Output | RGB PSNR | MS-SSIM | Mean ΔE₀₀ | Pixels below ΔE₀₀ 2 |
|---|---:|---:|---:|---:|
| Original 512 MiB | 48.735 dB | 0.99878 | 0.3350 | 99.45% |
| Original 768 MiB | 48.824 dB | 0.99879 | 0.3348 | 99.47% |
| Both fixed heaps | **48.824 dB** | **0.99879** | **0.3348** | **99.47%** |

Separate Metal API validation runs at both heap sizes produced the original desktop bytes for the architecture tile. The same check passed with validation disabled.

### Exhaustive conditioning check

The strict comparison ran **90 separate Reference renders** across 30 cases. Each case rendered once on each new heap and once on the old desktop build. The suite included every scale × creativity pair (3 × 9), a second ×4 creativity-4 scene, and baked indices 1 and 3 at 0.010 and 0.020, which the UI does not select. It exercised 26 distinct baked indices. The suite reuses inputs across settings.

All 30 output triplets matched exactly. A second file comparison verified all 94,371,840 raw float32 values per comparison. The 30 cases had 30 distinct output hashes. The maximum absolute difference was zero. This verifies numerical equivalence for the tested inputs on this M6.

With a fixed RGB input and a separate fixed high-resolution latent, `bench-vae --diag` also matched both new heaps to the saved desktop bytes for the encoder mid-attention output, low-resolution latent, decoder mid-attention output and decoded RGB. The Studio architecture output on each heap matched its own pre-fix output byte for byte. This last check guards the shared BF16 encoder scratch layout.

### Multi-tile PNGs

The export checks use Display P3 wildlife fixtures derived from a repository composite, ×4, creativity 4, with GPS stripping. Each size ran once per heap. Export times include different work from the single-tile benchmark. PNG checks compare headers, full-depth decompressed scanlines and ICC bytes. Whole-file comparisons cover metadata and compressed data as well.

| Output | 768 MiB GPU / wall | 512 MiB GPU / wall | Whole-file comparison |
|---|---:|---:|---|
| 1536 × 1024, two tiles, 16-bit RGB | 7.84 / 11.05 s | 8.05 / 11.28 s | Identical across heaps |
| 4096 × 4096, 25 tiles, 8-bit RGB | 93.10 / 96.39 s | 92.87 / 96.19 s | Identical across heaps and to the saved desktop PNG |

The files retained Display P3, EXIF and XMP. No GPS entries remained. The 4K output had the same mean boundary ratio (1.04859 over 24 sampled lines) and peak (2.24357) as the control. The single export per configuration is a functional check. Use the repeated tile timings for performance comparisons.

## Reproduction

Follow the [Reference verification workflow](../docs/DEVELOPMENT.md#verify-reference-heap-parity). Before changing the runtime, copy the Release control CLI and matching shader bundle as described there. Run the benchmark in both orders on the control, then on the new build with `--compare` pointing at the corresponding control matrix. Disable Metal validation during timing. The final command runs the strict image checks separately.

```sh
./scripts/dev.sh bench --cases reference reference-strip --runs 5 --warmup 1 --profile
./scripts/dev.sh bench --cases reference-strip reference --runs 5 --warmup 1
./scripts/quality_eval.sh reference --all-timesteps --control-cli "$control/upcello" --out-dir "$control/reference-qc"
```

For export checks, prepare the repository wildlife fixtures, then run the Release CLI's `upscale` with the packed Reference model, `--scale 4 --creativity 4 --format png --strip-gps`, with and without `--strip-512`. Use `--bit-depth 16` on the 384 × 256 input and `--bit-depth 8` on the 1024 × 1024 input. Check the returned heap size and compare separate outputs with `cmp`.

| Artifact | SHA-256 |
|---|---|
| Control CLI | `a26fa2952a6906e1fa261806d0f1591e25fdda6349f8dc3231830c266a4d15fc` |
| Fixed CLI | `7ecb243fdd3be1457684fcfa7305d18f85f4be8b4d643569215b7e4dfdd0199e` |
| Architecture RGB tensor | `142c9fa5d7a9095ebba5fecb5b6b678fd4ac2a0525e0a06e0e1bd129326e5055` |
| Two-tile PNG | `82c7068bc74b2d332114c20679b06bc29633390a6a9f2234681daeb0951503db` |
| 25-tile PNG | `4ca5da156499409f954b287d84a777f0f1ab98be21e551d9ae019fd8c984af1a` |

The integrated Release check passed 36 Python tests, four offline shader compilations, ten runtime tests, 54 macOS tests, the generic iOS build, CLI doctor and Metal smoke. Both opt-in Studio tests passed separately for streaming PNG and checkpoint resume. ShellCheck, Ruff and the whitespace check passed.

The results cover this M6 and toolchain. Recheck numerical parity on other GPU families and OS versions before relying on it there. These measurements do not qualify a physical iPhone or iPad.
