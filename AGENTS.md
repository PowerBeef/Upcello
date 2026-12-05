# Upcello Engineering Guardrails & Agent Playbook (`AGENTS.md`)

**Upcello** is a local-first AI image super-resolution studio powered by `kandinskylab/Kandinsky-ImageSR-2.0` (`MIT`) + `black-forest-labs/FLUX.1-schnell` VAE (`Apache-2.0`), built natively for **macOS 27.0+**, **iOS/iPadOS 27.0+**, and the **`upcello` CLI / MCP**. It belongs to the **`-ello` family** alongside [`PowerBeef/Vocello`](https://github.com/PowerBeef/Vocello) and [`PowerBeef/Agello`](https://github.com/PowerBeef/Agello), sharing their visual DNA, Swift 6 strictness, and zero-telemetry local-first ethos.

**Single Source of Truth for Product Facts:** `config/public-product-facts.json` (never contradict it in code, docs, README, or metadata).

---

## 1. Repository & Module Map

```text
Upcello/
├── project.yml                         # XcodeGen source of truth (NEVER hand-edit Upcello.xcodeproj)
├── config/
│   ├── public-product-facts.json       # Canonical bundle IDs, tiers, tokens, hardware floors
│   └── model-catalog.json              # Canonical UPCM v1 SHA-256 digests, sizes & HF URLs
├── docs/                               # ARCHITECTURE, MODEL_SPEC, RUNTIME_ENGINE, DESIGN_SYSTEM, ROADMAP, APP_STORE_REVIEW_NOTES
├── benchmarks/                         # HISTORY.md, QUALITY_REPORT.md, baselines/*.json
├── scripts/
│   ├── regenerate_project.sh           # Runs xcodegen generate
│   ├── dev.sh                          # regenerate | metal-check | runtime-test | build | test | smoke | check
│   ├── release_macos.sh                # Developer ID sign + asc notarize + App & CLI DMGs
│   ├── release_ios.sh                  # Release archive + signed App Store IPA + conformance audit
│   ├── verify_ios_release_artifacts.py # Strict App Store / Mach-O / PrivacyInfo / SSOT gate
│   ├── ios_device_verify.sh            # Physical iPhone/iPad XCTest + XCUITest + quality suite
│   ├── quality_eval.sh                 # Deterministic oracle / photo / compare parity runner
│   ├── generate_readme_art.py          # Deterministic README SVG & zero-em-dash generator (--check)
│   ├── generate_app_icons.py           # Sculpted 3D satin 'U' icon generator
│   └── create_dmg.sh                   # Compressed UDZO DMG builder
├── Packages/UpcelloRuntime/            # Standalone SwiftPM Metal 4.1 runtime
│   └── Sources/
│       ├── UpcelloKernels/             # MSL 4.1 shaders (Smoke, DiT, VAE, Tiling)
│       ├── CUpcelloMetal4/             # ObjC++ Metal 4.1 engine, UPCM v1 zero-copy loader, C ABI
│       └── UpcelloEngine/              # Swift 6 actor wrapper, hardware profile, UPCM manifest types
├── Sources/
│   ├── UpcelloPolicies/                # Pure Swift 6 domain/hardware/thermal/storage policies & TileGridPlanner
│   ├── UpcelloCore/                    # Cross-platform ImageIO/HDR pipeline, downloads, history, checkpoints
│   ├── UpcelloUI/                      # Shared -ello tokens, GatedGlassModifier, darkroom Metal viewport
│   ├── UpcelloDesktopCore/             # macOS-only EngineHostLease, batch queue, folder watcher, MCP config
│   ├── UpcelloCLICore/ & UpcelloCLI/   # `upcello` CLI (upscale, preview, batch, models, doctor, bench, mcp, capabilities, completions, smoke, verify-upcm, bench-dit, bench-vae, bench-tile, version)
│   ├── UpcelloMac/                     # macOS 27 app (Direct Developer ID notarized DMG)
│   ├── UpcelloiOS/                     # iOS/iPadOS 27 app (App Store + TestFlight)
│   ├── UpcelloShare/                   # iOS Share Extension (< 120 MB streaming -> App Group Inbox/)
│   ├── UpcelloWidgets/                 # iOS Home/Lock Screen widgets & Dynamic Island Live Activity
│   └── Resources/                      # PrivacyInfo.xcprivacy & Assets.xcassets
├── Tests/                              # UpcelloCoreTests, UpcelloMacUITests, UpcelloiOSTests, UpcelloiOSUITests
├── tools/
│   ├── model-packer/                   # Python 3.12 (`uv` `.venv`): PyTorch oracle, SmoothQuant calibrator, UPCM v1 packer
│   └── quality-harness/                # Deterministic PSNR, SSIM, MS-SSIM, CIEDE2000 & contact-sheet harness
├── Models/                             # Gitignored local weights (`upstream/` and `packed/*.upcello`)
└── golden-dumps/                       # Gitignored PyTorch BF16 golden dumps & Metal parity readbacks
```

---

## 2. Antigravity MCP Servers, Plugins & Skills Playbook

Always prefer the specialized MCP servers and skills configured in Antigravity over ad-hoc shell probing or guesswork:

| Task / Phase | Tool / Skill to Use | How to Apply It in Upcello |
|---|---|---|
| **Apple Platform & OS 27 Guidance** | **`axiom` MCP** (`axiom_search_skills` -> `axiom_read_skill` with `sections` filter) | Consult before writing Swift 6 concurrency (`axiom-concurrency--swift-concurrency`), strict memory safety (`apple-diag-strict-memory-safety`), Metal 4 (`axiom-graphics--metal-migration-ref`), HDR/EDR (`axiom-graphics--hdr-color-ref`), iOS background GPU tasks (`axiom-integration--background-processing-ref`), storage backup exclusion (`axiom-data--storage-management-ref`), and macOS/iOS Liquid Glass (`axiom-design--liquid-glass`, `apple-guide-swiftui-implementing-liquid-glass-design`, `axiom-macos--*`). |
| **Authoritative Apple Docs & WWDC** | **`sosumi` MCP** (`searchAppleDocumentation`, `fetchAppleDocumentation`, `fetchAppleVideoTranscript`) | Verify Metal 4 / `MTL4Archive` / `MPPTensorOps*`, ImageIO Gain Maps, `BGContinuedProcessingTaskRequest`, and SwiftUI 27 APIs directly against Apple docs. Cross-check conformance conditions in SDK headers/`.swiftinterface` when exact types matter. |
| **Xcode Build, Test & Simulator** | **`mobilebuildmcp` MCP** (`session_show_defaults`, `session_set_defaults`, `build_sim`, `test_sim`, `snapshot_ui`, `screenshot`, `manage-workflows`) | Use instead of raw `xcodebuild`/`simctl` for iOS Simulator runs, UI snapshots, screenshots, and macOS/SwiftPM workflows. Always call `session_show_defaults` first. |
| **Memory, Leaks & Performance Profiling** | **`memorydetective` MCP** + **`axiom` `xcprof`/`xclog`/`xcsym`** | Verify the strict **512 MiB iOS Unified Heap** ceiling (`analyzeMemoryFootprint`, `analyzeAllocations`), zero retain cycles (`findCycles`), launch latency (`analyzeAppLaunch`), UI frame pacing (`analyzeAnimationHitches`), Instruments traces (`axiom_xcprof_record`/`analyze`/`compare`), and crash symbolication (`axiom_xcsym_*`). |
| **Native macOS GUI Verification** | **`cua-driver` MCP** + `cua-driver` skill | Launch and drive `UpcelloMac` via accessibility tokens (`list_windows`, `get_window_state`, `run_steps`, `verify_state`) to verify darkroom canvas, loupe, batch queue, and settings UI. |
| **UI Craft, Polish & Accessibility** | **`impeccable` skill** + **`axiom` audit agents** (`liquid-glass-auditor`, `accessibility-auditor`, `swiftui-performance-analyzer`, `concurrency-auditor`, `security-privacy-scanner`) | Run `impeccable` craft checks (honoring Upcello's pinned `-ello` tokens - never override brand palette) and Axiom specialized auditors before milestone sign-off. |
| **App Store Conformance & Shipping** | **`ios-app-store-conformance` skill** + **`scripts/verify_ios_release_artifacts.py`** + **`asc` plugin** (`/opt/homebrew/bin/asc`) | Run both `scripts/verify_ios_release_artifacts.py --ipa ... --check-toolchain` (via `./scripts/release_ios.sh`) and `audit_ios_release_bundle.py` on compiled Release `.app`/`.xcarchive`/`.ipa` before every TestFlight or App Store upload (`0` blocking findings). Use `asc` for notarization (`asc-notarization`), TestFlight (`asc-testflight-orchestration`), metadata (`asc-metadata-sync`), and review health (`asc-submission-health`). Always confirm explicitly with the user before `asc publish`/`submit`/`release` or destructive ASC mutations. |
| **Model Hosting (`PowerBeef02/Upcello-Models`)** | **`huggingface` MCP** (`hf_whoami`, `hub_repo_details`, `hf_fs`) | Inspect and publish verified `.upcello` containers only after end-to-end parity gates pass and user confirms upload. |

---

## 3. Non-Negotiable Architecture, Build & Safety Invariants

1. **Strict Hardware Floor (`MTLGPUFamilyApple10` Only):**
   - **macOS 27.0+:** `device.supportsFamily(.apple10) && physicalMemory >= 16 GiB` (Apple M5+ Macs).
   - **iOS / iPadOS 27.0+:** `device.supportsFamily(.apple10) && physicalMemory >= 12 GiB` (iPhone 17 Pro/Max/Air, M5+ iPad Pro).
   - **Zero `Apple9` (M4/A18) fallback shader paths.** Unsupported devices must route cleanly to `UnsupportedDeviceView` with clear messaging and zero crashes.
2. **XcodeGen & Single Shippable `Release` Configuration:**
   - Never hand-edit `Upcello.xcodeproj`. Edit `project.yml` and run `./scripts/regenerate_project.sh`.
   - Ship only a single **`Release`** configuration (`SWIFT_VERSION = 6`, `SWIFT_TREAT_WARNINGS_AS_ERRORS = YES`, `SWIFT_STRICT_MEMORY_SAFETY = YES`, `SWIFT_UPCOMING_FEATURE_MEMBER_IMPORT_VISIBILITY = YES`, `SWIFT_UPCOMING_FEATURE_NONISOLATED_NONSENDING_BY_DEFAULT = YES`, `SWIFT_UPCOMING_FEATURE_INFER_ISOLATED_CONFORMANCES = YES`).
   - Fast local dev/test builds override `UPCELLO_OWNED_*` flags via `./scripts/dev.sh test` without adding a `Debug` Xcode config.
3. **Zero Hidden Debug Hooks in Shipping Binaries (`Guideline 2.5.19`):**
   - Zero hidden developer toggles, mock engines, bypass flags, or env-var hooks in distribution binaries (including inside `Packages/UpcelloRuntime`!).
   - Gate any internal diagnostics strictly behind `#if UPCELLO_INTERNAL_DIAGNOSTICS` (unset in Release builds).
   - Zero private `_ANEClient` APIs (`Guideline 2.5.1`); zero `_dlopen` (`Guideline 2.5.2`).
4. **Host Memory Discipline During Testing:**
   - On a `16 GiB` dev Mac, **never run two multi-GB `.upcello` inference processes concurrently** (e.g., `Reference` `8.13 GB` + `Studio` `4.20 GB` simultaneously exceeds working set limits). Always run model benchmarks/parity sweeps sequentially.
   - Use `tools/model-packer/.venv/bin/python` (not system `python3`) for PyTorch/NumPy oracle, packing, and parity scripts; prefer `torch.device("mps")` over CPU for PyTorch BF16 VAE validation (~40× faster).

---

## 4. Verified Metal 4.1 / MSL 4.1 & Apple10/Apple11 Hardware Traps

Every item below was **empirically verified on live Apple M6 & Apple A19 Pro silicon (`macOS 27.2.1` / `iOS 27.2.1`, `Xcode 27.2`, `MetalToolchain 27B47`)**. Never regress any of these:

1. **NEVER Attach `UE8M0` Block Scales to `int32_t` Matmuls or `int8_t` Weights:**
   - `tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>` on `int8_t × int4b_format -> int32_t` **silently drops the scale plane**.
   - `tensor_blockwise` on `int8_t` weights **hangs the GPU**.
   - Always use **unscaled `int8_t × int8_t -> int32_t`** (SmoothQuant `W8A8`) with FP32 per-token (`actScale[m]`) × per-channel (`chScale[n]`) dequantization in the register epilogue, or native **`bfloat × bfloat -> float`** (`Reference`).
2. **Exact Zero-Copy `INT4` Buffer Slicing & Residency Sizing (`macOS 27.2`, Smoke & `verify-upcm`):**
   - Although shipping DiT tiers (`Studio` and `Reference`) use `INT8` and `BF16` exclusively, `UpcelloSmokeKernels` and `UPCMContainer.mm` (`verify-upcm --w4`) exercise `Int4` tensors: `MTLTensorBufferAttachments` **doubles non-zero `offset`** on `MTLTensorPlaneTypeData` for `Int4` tensors.
   - Therefore, any `Int4` tensor must align `data_offset` to **16 KiB (`vm.pagesize`)** and bind a zero-copy `[device newBufferWithBytesNoCopy:(mapped + data_offset) length:subLen ...]` at **`offset = 0`** with `subLen = alignUp(K * N / 2, 16384)` (never `fileSize - dataOff`, which inflates `MTLResidencySet` virtual bytes and fails with `MTL4CommandQueueErrorDomain error 1`).
3. **`reduce_rows` Cooperative Tensor Is RANK 1 (`midx[0]`, NEVER `midx[1]`):**
   - `op.get_row_reduction_destination_cooperative_tensor<...>()` produces a **rank-1** cooperative tensor (`Extents::rank() == 1`, verified in `MPPTensorOpsMatMul2dImpl.h`).
   - `mTile.get_multidimensional_index(i)` returns `metal::array<int, 1>` where `midx[0]` is the row index (`0..15`). Indexing `midx[1]` compiles silently without bounds checks, reads garbage stack/register memory, and hangs/corrupts the GPU!
   - Always pass explicit identities: `reduce_rows(sT, mTile, reduction_operation::max, reduction_operation_identity<float>::max_identity)`.
4. **FlashAttention `P × V` Staging & Direct `MTLTensor` Slices (`Bk = 64`):**
   - Do not assume `opQK`'s `float` and `bfloat` destination cooperative tensors share identical element indexing or that `pBf` is directly compatible as `opPV`'s left input without checking `is_compatible_as_left_input`.
   - Staging `P` (`bfloat`) into per-SIMD threadgroup memory `threadgroup bfloat tgP[4][16 * 64]` (`8 KiB` + `768 B` row stats = `8.75 KiB` total TG memory) while slicing `K` and `V` directly from device `MTLTensor` (`opPV.run(tP_tg, vSlice, oAcc)`) is 100% layout-agnostic, halves DiT attention latency, and is verified to `0.999963` cosine across 50 DiT blocks.
5. **Required MSL 4.1 & Metal 4 API Syntax:**
   - Explicit `tensor_handle` as 3rd template param on `tensor_blockwise` types; `device metal_fp8_ue8m0_format`; `.slice<...>` (not `.static_slice`); `#pragma clang loop unroll(full)`; `cT.is_valid_element(i)` (not `get_mask`).
   - `MTL4ComputeCommandEncoder`: `[enc setArgumentTable:argTable]` (no `atStages:`). Metal snapshots `MTL4ArgumentTable` at every `dispatchThreadgroups:` call, so one table per encoder can be safely updated between dispatches.
   - `MPPTensorOpsConvolution2d`: supports native `bfloat × bfloat -> float/bfloat` cooperative destination with `NHWC` activations `[C, W, H, N]` and `HWIO` weights `[O, C, kW, kH]` (matching `UPCM` v1 `conv_oihw_to_hwio`, measured **`19.34 TFLOPS` BF16** on M6), `groups = 1`.
     - **Centered `set_offsets`:** evaluates `iy = y_off + stride * y_local + ky - 1`, `ix = x_off + stride * x_local + kx - 1` -> use `set_offsets(int2(x0, y0))` for `Conv3x3(s=1, pad=1)` and `set_offsets(int2(2*x0 + 1, 2*y0 + 1))` for asymmetric `Downsample2D(pad=(0,1,0,1), s=2)`.
     - **CRITICAL Compile-Time `(SRC_W, SRC_H)` Bounds Rule:** NEVER set `source_dimensions.y` (W) or `.z` (H) to `dynamic_extent`! Dynamic `W` skips right-edge zero-clipping; dynamic `H` skips bottom-edge zero-clipping and reads stale heap memory (including `NaN`s that poison GroupNorm!). Always instantiate compile-time `source_dimensions = int4(static_cast<int>(dynamic_extent), SRC_W, SRC_H, 1)` (`10` variants cover all full + fixed-height strip VAE convs with `0.000000` border error).
   - **Metal 4 Blit/Compute Barriers:** `MTL4ComputeCommandEncoder` unifies compute and blit copies, so `encodeBarrier` MUST specify `MTLStageDispatch | MTLStageBlit`.
   - Chunk GPU work across command buffers (`13` DiT blocks per CB = `4` DiT CBs; `13` total CBs per tile on `768 MiB` heap, `15` CBs per tile on `512 MiB` strip heap) so no single CB approaches the GPU watchdog timeout.

---

## 5. Kandinsky-ImageSR-2.0 & FLUX.1 VAE Mathematical Invariants

1. **Ignore `vae.config.shift_factor` (`0.1159`):** Strictly use `scaling_factor = 0.3611` (`z_lq = mean * 0.3611`, `dec_in = z_hr / 0.3611`).
2. **26 Pre-Baked Timesteps (`×1`, `×2`, `×4`):** Upstream `Kandinsky-ImageSR-2.0` (`rev 7b97cf49816622f60b1b5282dab0e1d24b553171`) ships `baked_visual_modulation: true` with 26 fixed timesteps covering native `×1` enhancement/restoration alongside `×2` and `×4`, creativity `0..8` (default `4`).
3. **Asymmetric Patchify vs. Unpatchify:**
   - Patchify (`in_layer`): `(pT=1, pH=2, pW=2, C=16)` -> `idx = (dy * 2 + dx) * 16 + c`.
   - Unpatchify (`out_layer`): **`(C=16, pT=1, pH=2, pW=2)`** -> `idx = c * 4 + dy * 2 + dx`.
4. **Exact Pre-Baked Conditioning & Rounding:**
   - `block_cond_table` (`[50, 26, 7, 2560]` FP32, `93.72 MB` with `out_cond_table`): `[sa_shift, sa_scale+1, sa_gate, xattn_bias, ff_shift, ff_scale+1, ff_gate]`; static 3D RoPE tables = `24 KiB` (`4 × [64, 24]` FP32).
   - Match PyTorch BF16 rounding boundaries: RMSNorm returns BF16 before FP32 RoPE (`eps = finfo(f32).eps = 1.1920929e-7`); Attention residual rounds to BF16 before adding `xattn_bias`; FFN `in_layer` rounds to BF16 before exact `erf` GELU (Abramowitz-Stegun 7.1.26, NOT tanh).
5. **FLUX.1 VAE Precision, Padding, Attention & `512 MiB` Strip-Tiling:**
   - Run entire VAE in **BF16** (never uncalibrated FP16). `encoder.conv_out` logvar channels `[16..31]` are pruned offline in `UPCM` v1.
   - Asymmetric `Downsample2D`: explicit zero-pad `(left=0, right=1, top=0, bottom=1)` + `Conv3x3(stride=2, pad=0)`.
   - Mid-block Attention (`H=1, D=512, S=16,384`): FlashAttention mandatory (never materialize `512 MiB` score matrix).
   - **iOS Unified Placement Heap = `512 MiB`:** Strip-tiles high-memory `1024²` / upsample stages (`16 × 64`-row 2-pass ResNets on `encoder.down_blocks.0.res0..1` and `decoder.up_blocks.3.res1..2`, `4 × 128`-row upsample on `up_blocks.1.up`, and exact 3-pass `16 × 64`-row strip-tiling on `up_blocks.2.up + up_blocks.3.res0` with a `0.5 MiB` 2-row save buffer), peaking at **`496.0 MiB`** placement heap with **`0.000000` seam error** vs. the `768 MiB` desktop heap on lossless `Reference` (BF16) and `45.38 dB` (M6) / `46.03 dB` (iPhone 17 Pro) via zero-recompute group-64 `INT8` strip caching on `v1.1.0` `Studio`.
6. **Tiling & Blending:** `1024 × 1024` tiles, `25%` overlap (`stride = 768`; `T_lq = 1024 / 512 / 256` for `×1 / ×2 / ×4`), max output side `8192 px`, Keys Bicubic (`a = -0.75`, `align_corners = false`, replicate-pad inputs `< T_lq`), boundary-aware periodic Hann row-streaming FP32 ring (`<= 128 MiB`).

---

## 6. Two-Tier `UPCM` v1 Contract & Measured Baselines

Never fabricate or extrapolate benchmarks in `README.md`, docs, or `benchmarks/HISTORY.md` - publish only measured real-silicon numbers.

| Tier (`UPCM` v1, `v1.1.0`) | Disk Size | Quantization Scheme | Activation Heap | Verified End-to-End `1024²` Tile (`VAE Enc + 50-Blk DiT + VAE Dec`, vs. Golden BF16) |
|---|---:|---|---:|---|
| **`kandinsky-sr2-studio`** *(Universal Default)* | `4.20 GB` | All 50 blocks SmoothQuant `W8A8` (`i8 × i8 -> i32`) + Hybrid `INT8` SageAttention; asymmetric 255-level `INT8` `up1..3` VAE Dec (rest lossless BF16) | `512 MiB` (12 GB iOS) / `768 MiB` (16 GB+) | **Mac M6 (`768M`):** `2,493 ms` mean (`2,485 ms` best, `22.58` TF) · `44.26 dB` PSNR · `0.9974` MS-SSIM · `0.567` ΔE₀₀ · **Mac M6 (`512M` strip):** `2,512 ms` mean (`2,509 ms` best) · `44.18 dB` (`45.38 dB` vs 768M) · **iPhone 17 Pro (`512M` strip):** `6,828 ms` mean (`6,549 ms` best, `8.59` TF best) · `44.63 dB` PSNR · `0.9975` MS-SSIM · `0.563` ΔE₀₀ · `670.7 MiB` dirty RAM (`46.03 dB` vs 768M, `219.7 ms` cold / `2.37 ms` warm PSO) |
| **`kandinsky-sr2-reference`** *(Optional)* | `8.13 GB` | Lossless pre-baked `BF16` (`26` baked timesteps); lossless BF16 VAE | `768 MiB` | **Mac M6:** `3,729 ms` mean (`3,718 ms` best, `15.09` TF) · `48.53 dB` PSNR · `0.9986` MS-SSIM · `0.414` ΔE₀₀ (`0.000000` bit-exact `512M` vs `768M`) |

---

## 7. iOS 27 Background Execution, Storage Hygiene & App Store Conformance

1. **Background GPU Inference (iOS 27):**
   - Use `BGContinuedProcessingTaskRequest` with `requiredResources = .gpu` **ONLY** (`.inference` does not exist in `Resources` and is ANE-only) and `strategy = .queue`.
   - Submit via `try await BGTaskScheduler.shared.submitTaskRequest(request)` **off the main thread**, update `task.progress` after every tile, and persist tile checkpoints atomically so interrupted runs resume cleanly.
2. **iCloud Backup Exclusion (`Guideline 2.23`):**
   - Enforce `URLResourceValues.isExcludedFromBackup = true` on `Models/`, `MTL4Archive` PSO caches, and intermediate checkpoints **at creation AND on every app launch**.
3. **Pre-Release Conformance Gate (`verify_ios_release_artifacts.py` + `ios-app-store-conformance`):**
   - Before any TestFlight/App Store build, run `./scripts/release_ios.sh` (which runs `scripts/verify_ios_release_artifacts.py --ipa build/ios-release/export/Upcello.ipa --check-toolchain`) AND `audit_ios_release_bundle.py --ipa build/ios-release/export/Upcello.ipa --deny-prefix UPCELLO_DEBUG_ --deny-prefix UPCELLO_TEST_ --check-toolchain`, confirming **0 blocking findings** (no `/Users/` paths, no `_dlopen`, no leaked debug flags, valid `PrivacyInfo.xcprivacy`, valid entitlements without `get-task-allow`, non-beta GA Xcode toolchain).
   - On-device ML downloads: display exact upfront download size (`4.20 GB` / `8.13 GB`, `Guideline 4.2.3(ii)`), pause/resume, cellular confirmation, and SHA-256 verification.

---

## 8. `-ello` Visual Design & Color-Accurate Darkroom Guardrails

- **Exact Surface Palette:** Canvas `#161823` -> `#0A0B0E`, Stage `#1C1E26`, Card `#0D0E12`.
- **Typography & Accent:** Primary text warm ivory **`#F2F0EB`** (never stark `#FFFFFF`); secondary `#C7C2B8`; tertiary `#9E998C`; primary accent **`Brand.prism` (`#7AC4BA`)**; tabular numerals for timings, resolutions, and zoom percentages.
- **Color-Accurate Darkroom Rule:** Zero ambient tint, zero colored glow, and zero glass overlap behind active photographs on the canvas/loupe/split-wipe stage so color grading remains neutral and trustworthy.
- **`GatedGlassModifier` During Inference:** Suspend expensive backdrop blur/Liquid Glass animations while Metal 4.1 GPU work is executing (`.upcelloGatedGlass`) to keep GPU compute at 100% and UI hitches at 0.
- **Color & HDR Preservation:** Preserve source ICC profiles (Display P3 / sRGB / Adobe RGB), 16-bit depth when requested on PNG/TIFF, EXIF/IPTC metadata (with optional Strip GPS toggle), and ISO 21496-1 HDR Gain Maps (bicubic-upscaled & re-attached on export).

---

## 9. Essential Commands & Quality Gates

Before committing or marking any milestone complete, verify all applicable gates:

```sh
# 1. Regenerate Xcode project after any project.yml change
./scripts/regenerate_project.sh

# 2. Verify MSL 4.1 shaders compile cleanly with -Werror
./scripts/dev.sh metal-check

# 3. Run SwiftPM Metal 4.1 runtime tests (real Apple10 GPU)
./scripts/dev.sh runtime-test

# 4. Run full Release build + macOS tests + iOS generic arm64 build + CLI smoke
./scripts/dev.sh check

# 5. Run Python model-packer test suite & README deterministic SVG / zero-em-dash check
tools/model-packer/.venv/bin/pytest tools/model-packer/tests
python3 scripts/generate_readme_art.py --check

# 6. Verify real UPCM containers with Metal Debug Layer enabled
MTL_DEBUG_LAYER=1 ./build/DerivedData/Build/Products/Release/upcello verify-upcm Models/packed/kandinsky-sr2-studio.upcello --w8 blk.0.ff.in.weight

# 7. Build & audit signed iOS App Store IPA (or notarized macOS DMGs)
./scripts/release_ios.sh
./scripts/release_macos.sh --skip-notarize
```

---

## 10. Reference Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) - System architecture, module dependency graph & data flow
- [`docs/MODEL_SPEC.md`](docs/MODEL_SPEC.md) - Exact `Kandinsky-ImageSR-2.0` + FLUX.1 VAE specification
- [`docs/RUNTIME_ENGINE.md`](docs/RUNTIME_ENGINE.md) - Metal 4.1 runtime, live M6/A19 Pro truth matrix, kernels & `UPCM` v1 container
- [`docs/DESIGN_SYSTEM.md`](docs/DESIGN_SYSTEM.md) - `-ello` design tokens, darkroom UX flows, HDR pipeline & CLI/MCP contract
- [`docs/ROADMAP.md`](docs/ROADMAP.md) - Phased milestones `M0-M6` and exit criteria
- [`docs/APP_STORE_REVIEW_NOTES.md`](docs/APP_STORE_REVIEW_NOTES.md) - Pasteable App Store Review Notes packet (`< 4,000` bytes)
