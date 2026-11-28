# Upcello — Engineering Roadmap (`M0 → M6`)

Each milestone ends in a deterministic, real-silicon verification gate. No milestone merges unverified performance claims or simulator-only approximations.

---

## M0 — Repository, Toolchain & XcodeGen Scaffolding
- [x] Complete model reverse-engineering (`docs/MODEL_SPEC.md`)
- [x] Complete Metal 4.1 + ANE runtime architecture & live Apple M6 MSL 4.1 verification (`docs/RUNTIME_ENGINE.md`)
- [x] Complete `-ello` family DNA audit & UI/UX blueprint (`docs/DESIGN_SYSTEM.md`)
- [x] Create `PowerBeef/Upcello` repository with Apache-2.0 `LICENSE`, `NOTICE`, `AGENTS.md`, `config/public-product-facts.json`, and `docs/`
- [x] Install Metal 4.1 compiler toolchain on dev Mac (`xcodebuild -downloadComponent MetalToolchain` → `27B47`)
- [x] Author `project.yml` (XcodeGen, single `Release` config, Swift 6 strict memory safety) + `Packages/UpcelloRuntime/Package.swift` + `scripts/dev.sh`
- **Exit Gate (Passed):** `xcodegen generate` succeeds cleanly; `UpcelloMac`, `UpcelloCLI`, and `UpcelloiOS` (`generic/platform=iOS`) compile in Swift 6 `Release` with `-Werror` and `SWIFT_STRICT_MEMORY_SAFETY = YES`; offline `metal -std=metal4.1` builds `UpcelloSmokeKernels.metallib`; live Apple M6 GPU tests verify bit-exact `W8A8`, Dual-Scale `W4A16-BF16(UE8M0 blk-32)`, and exact `erf` GELU.

## M1 — Offline Model Packer (`tools/model-packer/`) & Golden Parity Oracle
- [x] Build reproducible Python packer (`tools/model-packer/`) ingesting a pinned commit of `kandinskylab/Kandinsky-ImageSR-2.0`
- [x] Implement bit-exact offline AdaLN + `xattn_bias_table` pre-baking (`-2.316 GB`, `68.49 MB` FP32 tables, `0.0` diff verified) & prune dead `encoder.conv_out[16..31]`
- [x] Implement `UPCM` v1 `.upcello` streaming serializer (`16 KiB` slab & multi-plane `Int4` alignment, `128 B` tensor/scale alignment, `HWIO` VAE weights, fused QKV, `16 MiB` chunk SHA-256 table) + Swift/ObjC++ zero-copy `mmap` reader (`UPCMModelContainer`)
- [x] Verify cross-language Python → `.upcello` → zero-copy `mmap` → `MTLTensorBufferAttachments` → live Apple M6 GPU matmul parity (`maxErr = 0.0` for both `W8A8` and Dual-Scale `W4A16-BF16(UE8M0)` under `MTL_DEBUG_LAYER=1`)
- [ ] Run packer on full `10.42 GB` upstream `kandinskylab/Kandinsky-ImageSR-2.0` checkpoint, export PyTorch BF16 golden tile dumps, and verify real-weight PSNR/SSIM gates (`Studio W8A8 ≥ 49 dB`, `Compact ≥ 44 dB`, plus Hadamard `W4A8` eval)
- [ ] Publish verified containers + pinned `config/model-catalog.json` to `huggingface.co/PowerBeef02/Upcello-Models`
- **Exit Gate:** Pre-baked PyTorch matches raw HF with `0.000000` max error; `Studio W8A8 ≥ 49 dB PSNR / ≥ 0.995 SSIM`; `Compact ≥ 44 dB PSNR / ≥ 0.985 SSIM` across diverse SR torture patches (hair, skin, typography, architecture, HDR highlights).

## M2 — Custom Metal 4.1 Inference Engine (`Packages/UpcelloRuntime`)
- [ ] Implement `CUpcelloMetal4` thin ObjC++/C shim (`MTL4CommandQueue`, `MTL4CommandAllocator`, `MTL4ArgumentTable`, `MTLTensorBufferAttachments`, `MTLResidencySet`, `mmap`/`madvise`, `os_proc_available_memory`)
- [ ] Implement and unit-test all 7 fused MSL 4.1 kernels (`K1–K7`):
  - `K1` AdaLN + SmoothQuant dynamic per-token `int8_t`
  - `K2` `matmul2d` (`W8A8`, Dual-Scale `W4A16-BF16`, `BF16`, optional Hadamard `W4A8`) with 4 fused epilogues (exact erf GELU, fused `xattn_bias`)
  - `K3` In-place QK-RMSNorm (`eps=1.192e-7`) + interleaved 3D RoPE (`0..31` identity)
  - `K4` `execution_simdgroup` FlashAttention for both `D=128` (DiT) and `D=512` (VAE mid-block)
  - `K5` Asymmetric Patchify `(pT,pH,pW,C)` & Unpatchify `(C,pT,pH,pW)` + 1-step flow (no `shift_factor`)
  - `K6` Native `bfloat` MPP `convolution2d` + asymmetric `Downsample2D` `(0,1,0,1)` + fused `Upsample2D` + 3-pass strip-tiled `up2.up + up3.res0` (`512 MiB` iOS heap)
  - `K7` Keys Bicubic (`a=-0.75`) + boundary-aware periodic Hann row-streaming ring (`≤ 128 MiB`) → zero-copy `IOSurface`
- [ ] Implement `GraphPlanner`, `UPCMModelContainer` (including sliding 4-block `MTLResidencySet` fallback), `MTL4Archive` disk cache, and `UpcelloInferenceEngine` actor (`AsyncThrowingStream<UpscaleEvent>`)
- **Exit Gate:** `Reference BF16` engine matches PyTorch golden tiles at **`PSNR > 55 dB`** with zero horizontal strip seams; `MTL_DEBUG_LAYER=1` passes with zero validation warnings (including scale-plane stride check); chunked CB submission completes reliably without watchdog timeouts.

## M3 — Image Pipeline, `UpcelloCore`, `UpcelloPolicies` & `upcello` CLI
- [ ] Implement `UpcelloPolicies` (`DeviceProfile`, `ThermalPolicy`, `TileGridPlanner`, `DownloadAdmissionPolicy`, `StorageProtectionPolicy`) with 100% host unit-test coverage
- [ ] Implement `UpcelloCore` imaging: `ImageDecoder` (`CGImageSource` + `CIRAWFilter` ProRAW/DNG + EXIF orientation), `ColorPipeline` (Display P3 / sRGB), `GainMapUpscaler` (ISO 21496-1 HDR Gain Map extract/scale/re-embed), `MetadataPreserver` (EXIF/IPTC/GPS/ICC + optional `DigitalSourceType`), `ParallelPNGEncoder` (multi-slab deflate + algebraic Adler-32), `AtomicImageExporter`
- [ ] Implement `ModelStore` (background `URLSession`, `.partial` staging, chunk/full SHA-256 verification, `>200 MB` cellular consent, `Guideline 2.23` backup exclusion) & `UpcelloSchemaV1` (SwiftData)
- [ ] Implement `UpcelloDesktopCore` (`EngineHostLease`, `BatchQueueCoordinator`, `FolderWatcher`) & `UpcelloCLICore` / `UpcelloCLI` (`upcello upscale / batch / preview / models / doctor / bench / mcp`)
- **Exit Gate:** `UpcelloCoreTests` 100% green; `upcello upscale` 1K→4K & 8K end-to-end verified on Apple Silicon; exported HEIC retains HDR Gain Map in Apple Photos; 8K lossless PNG exports in `< 1 s`; CLI v1 JSON/NDJSON & MCP schema tests green.

## M4 — `UpcelloUI` & macOS 27 Studio Workstation
- [ ] Build shared `UpcelloUI` matching exact `-ello` tokens (`UpcelloThemeTokens`, `Brand.prism #7AC4BA`, `AmbientBackdrop`, `GatedGlass`, `LitButtonStyle`, `CreativityDetentDial`, `ScaleCapsuleSelector`)
- [ ] Build 120 Hz zero-copy `MetalViewportView` (`CAMetalLayer` / `CAMetalDisplayLink` EDR-capable): Split-Curtain Wipe, 1:1 / 200% / 400% Synchronized Loupe, Hold-to-Compare (`Space`), Flicker A/B (`\`), Live Row-Major Progressive Tile Reveal, Tile Grid (`G`)
- [ ] Build `UpcelloMac` (4-destination SplitView: Studio, Batch Filmstrip + Watch Folder, History, Settings; transparent toolbar; floating `GatedGlass` dock; full keyboard shortcuts) + `UpcelloQuickAction` (Finder Quick Action)
- [ ] Design sculpted 3D satin folded `"U"` AppIcon (Default / Dark / Tinted) & `UpcelloHeaderMark`
- **Exit Gate:** 120 Hz interaction verified during pan/zoom/wipe; `GatedGlass` telemetry confirms zero Liquid Glass throughput drag during tile execution; Developer ID notarized `.dmg` (Sparkle 2.10.0) + signed `upcello` CLI `.pkg` verified on clean macOS 27 machine.

## M5 — iOS / iPadOS 27 Pocket Studio & Physical Device Hardening
- [ ] Build `UpcelloiOS` (`Apple10` + 12 GB `DeviceProfile` floor → `UnsupportedDeviceView` below floor; canvas-first + concentric slide-over drawer on iPhone; adaptive split view + Apple Pencil hover on M5 iPad Pro)
- [ ] Build single-screen transparent model onboarding (`4.2.3(ii)`), `IOSBottomEdgeSheet` export (`ShareLink` / Save to Photos / Save to Files), Taptic Engine `Haptics`, and `AppIntents` / Shortcuts
- [ ] Build `UpcelloShare` (`CGImageSource` streaming under 120 MB cap), `UpcelloWidgets`, and `BackgroundWork` (`BGContinuedProcessingTaskRequest`, `requiredResources = .gpu`, `try await submitTaskRequest`, `task.progress` per tile)
- [ ] Implement per-tile disk checkpointing + `ThermalPolicy` `.serious` pacing & `.critical` auto-pause/resume
- **Exit Gate:** Physical **iPhone 17 Pro (`A19 Pro 12 GB`, iOS 27)** Instruments soak on an `8192 × 8192` (`121`-tile) job proves: peak dirty memory `≤ 3.35 GiB`, zero `MTL4CommandQueueErrorTimeout`, clean background drain & resume from tile checkpoint, zero Jetsam terminations.

## M6 — App Store Conformance, Benchmark Ledger & v1.0 Launch (+ v1.1 ANE Track)
- [ ] Implement `scripts/verify_ios_release_artifacts.py` (`2.5.19` zero debug/mock strings, `2.5.2` zero `_dlopen`, `2.23` backup exclusion, `PrivacyInfo.xcprivacy` completeness, zero `get-task-allow` in Release archive, filtered iOS attributions omitting Sparkle)
- [ ] Record real-silicon benchmark receipts on M5/M6 Macs & iPhone 17 Pro into `benchmarks/HISTORY.md` and implement `scripts/generate_readme_art.py` (`--check` in CI) for deterministic dual-width `docs/readme/*.svg` cards
- [ ] Ship `Upcello 1.0` Mac notarized DMG + CLI `.pkg` and submit `UpcelloiOS 1.0` to TestFlight / App Store with single-author IP review notes & physical-device E2E review video
- [ ] *(v1.1 Post-Launch)* Offline FP16 range-calibration research for FLUX.1 VAE; if torture suite passes `PSNR ≥ 48 dB`, ship optional `UpcelloANEBridge` (public Core ML + zero-copy `IOSurface` `outputBackings`) overlapping ANE VAE behind Metal 4.1 DiT on M5 Base/Pro Macs (`~22%` multi-tile speedup).
