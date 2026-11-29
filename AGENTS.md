# Upcello — Engineering Guardrails (`AGENTS.md`)

Upcello is a local-first AI image super-resolution studio for **macOS 27**, **iOS/iPadOS 27**, and the **`upcello` CLI / MCP**, built in the same `-ello` family as `PowerBeef/Vocello` and `PowerBeef/Agello`.

## Non-Negotiable Architecture Invariants

1. **Strict Hardware Floor (`MTLGPUFamilyApple10`):**
   - **macOS 27.0+:** `device.supportsFamily(.apple10) && physicalMemory >= 16 GiB` (M5+ Macs).
   - **iOS / iPadOS 27.0+:** `device.supportsFamily(.apple10) && physicalMemory >= 12 GiB` (iPhone 17 Pro/Max/Air, M5+ iPad Pro).
   - Zero `Apple9` (M4/A18) fallback shader paths. Unsupported devices land cleanly on `UnsupportedDeviceView`.
2. **Build & Swift 6 Strictness:**
   - Single shippable **`Release`** Xcode configuration in `project.yml` (generated via XcodeGen; never hand-edit `.xcodeproj`).
   - `SWIFT_VERSION = 6`, `SWIFT_TREAT_WARNINGS_AS_ERRORS = YES`, `SWIFT_STRICT_MEMORY_SAFETY = YES`.
   - Zero hidden developer toggles, mock engines, or env-var hooks in distribution binaries (`Guideline 2.5.19`); gate internal tools strictly behind `#if UPCELLO_INTERNAL_DIAGNOSTICS`.
3. **MSL 4.1 & Apple10 Hardware Traps (Verified on Live Apple Silicon):**
   - **NEVER** attach `tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>` to `int32_t`-accumulating matmuls (`i8 × i4(UE8M0) → i32` silently drops the scale plane!) or `int8_t` weights (`i8(UE8M0)` hangs the GPU!).
   - Use **unscaled `int8_t × int8_t → int32_t`** (SmoothQuant + FP32 per-token/per-channel epilogue) for Desktop `Studio` (all 50 blocks, `46.19 dB` / `0.9965` SSIM) & Mobile Attention (all 50 blocks) + boundary FFNs (`0..2, 47..49`), and **unscaled `int8_t × int4b_format → int32_t`** (Clip-Optimized `FWHT-128` `W4A8`, `25.7–26.0 TOPS`, `37.20 dB` / `0.9793` SSIM, `3.05 GB`) for Mobile `Compact` bulk FFNs (`3..46`).
   - Required MSL 4.1 syntax: `tensor_handle` 3rd param, `device metal_fp8_ue8m0_format`, `.slice<...>`, `#pragma clang loop unroll(full)`, `cT.is_valid_element(i)`, `reduce_rows(..., reduction_operation_identity<float>::max_identity)`, `remove_addrspace_t<decltype(pLeft)>`, and `MTL4ComputeCommandEncoder.setArgumentTable:` (no `atStages:`).
   - **`Int4` Buffer Offset Alignment (`macOS 27.2`):** `MTLTensorBufferAttachments` doubles non-zero `offset` on `MTLTensorPlaneTypeData` for `Int4` tensors; always align every `Int4` tensor's `data_offset` to **16 KiB (`vm.pagesize`)** in `UPCM` v1 and bind a zero-copy `newBufferWithBytesNoCopy:(mapped + data_offset)` slice at **`offset = 0`** (and if auxiliary `UE8M0` scales are present, bind `MTLTensorPlaneTypeScales` tightly packed `K / 32` B/row at `offset = scale_offset - data_offset`).
   - Zero private `_ANEClient` APIs (`Guideline 2.5.1`); zero `_dlopen` (`Guideline 2.5.2`).
4. **Kandinsky-ImageSR-2.0 Mathematical Invariants:**
   - **IGNORE `vae.config.shift_factor` (`0.1159`)** — strictly use `scaling_factor = 0.3611`.
   - **Asymmetric Patchify/Unpatchify:** patchify `(pT=1, pH=2, pW=2, C=16)`, unpatchify **`(C=16, pT=1, pH=2, pW=2)`**.
   - **Asymmetric VAE `Downsample2D`:** explicit zero-pad `(left=0, right=1, top=0, bottom=1)` + `Conv3x3(stride=2, pad=0)`.
   - **FLUX.1 VAE Mid-Block Attention (`H=1, D=512, S=16,384`):** FlashAttention mandatory; never materialize `512 MiB` scores; run VAE in BF16 (never uncalibrated FP16).
   - **iOS Unified Activation Heap = `512 MiB`** (`up_blocks.2.up + up_blocks.3.res0` 3-pass exact strip-tiling only; peak `480.5 MiB`, `+4.43%` recompute, `0.000000` seam error).
5. **iOS 27 Background & App Store Invariants:**
   - `BGContinuedProcessingTaskRequest.requiredResources = .gpu` ONLY (`.inference` does not exist in `Resources` and is ANE-only); submit via `try await BGTaskScheduler.shared.submitTaskRequest(request)` off main thread; update `task.progress` every tile.
   - `URLResourceValues.isExcludedFromBackup = true` (`Guideline 2.23`) enforced on `Models/`, `MTL4Archive` cache, and checkpoints at creation AND every launch.
   - Never fabricate or extrapolate benchmarks in `README.md` or `benchmarks/HISTORY.md` — publish only real-silicon measurements.
6. **`-ello` Visual Design Invariants:**
   - Preserve exact dark surfaces (`#161823`, `#0A0B0E`, `#1C1E26`, `#0D0E12`), warm ivory text (`#F2F0EB` — never `#FFFFFF`), `Brand.prism` (`#7AC4BA`) primary accent, **`GatedGlass`** during inference, and the **Color-Accurate Darkroom Rule** (zero ambient tint behind active photographs).

## Reference Docs

- `docs/ARCHITECTURE.md` — System architecture & module graph
- `docs/MODEL_SPEC.md` — Exact `Kandinsky-ImageSR-2.0` + FLUX.1 VAE specification
- `docs/RUNTIME_ENGINE.md` — Metal 4.1 runtime, live M6 truth matrix, kernels & `UPCM` v1 container
- `docs/DESIGN_SYSTEM.md` — `-ello` design tokens, UX flows, HDR/color pipeline & CLI/MCP contract
- `docs/ROADMAP.md` — Phased milestones `M0–M6`
