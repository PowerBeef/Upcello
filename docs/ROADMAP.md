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
- [x] Run packer on full upstream `kandinskylab/Kandinsky-ImageSR-2.0` (`rev 7b97cf49`, 26 baked timesteps: `×1/×2/×4`), export PyTorch BF16 golden tile dumps (`golden-dumps/`), calibrate 200-layer SmoothQuant scales, verify real-weight PSNR/SSIM (`Studio W8A8 46.19 dB / 0.9965 SSIM`; `Compact` Hybrid Attn `W8A8` + Bulk FFN `FWHT-128` Clip-`W4A8` `37.20 dB / 0.9793 SSIM`, `20.6–26.0 TOPS`, `3.049 GB`), and verify all 3 packed `.upcello` containers (`3.049 GB`, `4.204 GB`, `8.128 GB`) bit-exact (`maxErr = 0.0`) on Apple M6 under `MTL_DEBUG_LAYER=1`
- [x] Publish verified containers + pinned `config/model-catalog.json` to [`huggingface.co/PowerBeef02/Upcello-Models`](https://huggingface.co/PowerBeef02/Upcello-Models) *(All 3 containers + catalog + Model Card live and SHA-256 verified)*
- **Exit Gate (Passed):** Pre-baked PyTorch matches raw HF with `0.000000` error; `Studio W8A8` = `46.19 dB` / `0.9965` SSIM; `Compact` Hybrid `FWHT-W4A8` = `37.20 dB` / `0.9793` SSIM (`+10.70 dB` over baseline RTN `UE8M0` and `2.5×` faster on Apple10/11); all 3 real containers verified bit-exact on M6 GPU and published to `PowerBeef02/Upcello-Models`.

## M2 — Custom Metal 4.1 Inference Engine (`Packages/UpcelloRuntime`) *(Complete — Verified on Live Apple M6)*
- [x] Verify Xcode 27.2 `MPPTensorOpsConvolution2d.h`, `MPPTensorOpsMatMul2d.h`, and `MTL4ArgumentTable.h` headers
- [x] Implement & compile DiT MSL 4.1 kernel suite (`UpcelloDiTKernels.metal`: `K1` AdaLN + SmoothQuant / SIMD-shuffle `FWHT-128` quantizer, `K1b`, `K2` `W8A8`/`W4A8`/`BF16` with 4 fused epilogues, `K3` QK-RMSNorm + static 3D RoPE, `K4` FlashAttention `D=128`, `K5a` Patchify, `K5b` Asymmetric Unpatchify + 1-step flow) — zero errors/warnings under `metal -std=metal4.1 -Werror`
- [x] Implement `UpcelloMetal4Engine.mm` (zero-copy `UPCM` handle, `MTL4Archive` PSO disk cache hitting in `2.2–3.2 ms`, `512/768 MiB` unified placement `MTLHeap`, 50-block DiT dispatch) and verify `patch_out`, `blk_0/25/49_out`, `pred`, `z_hr` against `golden-dumps/golden_tile_arch_x4_c4.npz` across all 3 tiers (`Reference` `53.88 dB / 0.99929`, `Studio` `45.12 dB / 0.99655`, `Compact` `36.25 dB / 0.97928`)
- [x] Implement `K6` FLUX.1 VAE MSL 4.1 kernels (`UpcelloVAEKernels.metal`: deterministic Chan's `NHWC` BF16 GroupNorm + SiLU, `MPPTensorOpsConvolution2d` `19.34 TFLOPS` BF16 with compile-time `(SRC_W, SRC_H)` zero-clipping, asymmetric `Downsample2D` `(0,1,0,1)`, fused `Upsample2D`, FlashAttention `D=512`, exact 3-pass `512 MiB` strip-tiled `up2.up + up3.res0` + 2-pass `1024×128` ResNet) and verify against `vae_enc_mid_attn`, `z_lq` (`cos = 0.999845`), `vae_dec_mid_attn` (`cos = 0.999999`), `tile_rgb` (**`63.89 dB` PSNR / `0.99981` SSIM**) with **`0.00000000` max diff (`100.00%` bit-exact)** between `512 MiB` strip-tiled and `768 MiB` full-res VAE
- [x] Implement `K7` Keys Bicubic (`a=-0.75`, `align_corners=false`) + boundary-aware periodic Hann row-streaming ring (`≤ 128 MiB`) + cross-platform `UpcelloImageIO` (ICC/16-bit/alpha/EXIF/ISO Gain Map) + `UpcelloInferenceEngine` actor & `upcello upscale` / `upcello bench` CLI commands
- **Exit Gate (Passed on Live Apple M6):** Pure Metal 4.1 standalone VAE Decoder hits **`63.89 dB` PSNR / `0.99981` SSIM**; end-to-end `1024²` tile (`VAE Enc + 50-Blk DiT + VAE Dec`) matches PyTorch BF16 golden at **`Reference 48.42 dB / 0.99704`**, **`Studio 44.08 dB / 0.99449`**, and **`Compact (512 MiB) 36.13 dB / 0.97371`** with **`0.00000000` strip seam diff**; `MTL_DEBUG_LAYER=1` passes with zero validation warnings; warm `MTL4Archive` PSO load hits in `2.2–3.2 ms` (`5–7 ms` total init); multi-tile `×1/×2/×4` `upcello upscale` verified visually with zero tile seams.

## M3 — Image Pipeline, `UpcelloCore`, `UpcelloPolicies` & `upcello` CLI *(Complete — Verified on Live Apple M6)*
- [x] Implement `UpcelloPolicies` (`DeviceProfile`, `ThermalPolicy`, `TileGridPlanner`, `DownloadAdmissionPolicy`, `StorageProtectionPolicy`, `MetadataPrivacyPolicy`) with full Swift Testing coverage
- [x] Implement `UpcelloCore` imaging: `UpcelloImageIO` (`CGImageSource` + `CIRAWFilter` ProRAW/DNG + EXIF orientation + `.wideGamutPreserve`/`.sRGBReference`), ISO 21496-1 HDR Gain Map extract/scale/re-embed, `MetadataExportPolicy` (Strip GPS + IPTC `DigitalSourceType`), `ParallelPNGEncoder` (multi-slab raw deflate + algebraic `adler32_combine`, 8/16-bit RGB/RGBA + Display P3 ICC, 8K lossless verified), atomic write-then-replace export, and `UpcelloImagePipeline.previewCrop`
- [x] Implement `ModelStore` (resumable HTTP `Range` `.partial` staging, 4 MiB streaming `CryptoKit.SHA256` verification, `DownloadAdmissionPolicy` `>200 MB` cellular consent & Low Data Mode, recursive `Guideline 2.23` `isExcludedFromBackup = true`) & `UpcelloSchemaV1` (`VersionedSchema` + `UpcelloHistoryStore` actor)
- [x] Implement `UpcelloDesktopCore` (`EngineHostLease` exclusive `flock`, `BatchQueueCoordinator`, `FolderWatcher` settle-checked `DispatchSource`) & `UpcelloCLICore` / `UpcelloCLI` (`upcello upscale / preview / batch / models / capabilities / completions / doctor / bench / mcp` with v1 JSON/NDJSON envelopes, BSD exit codes, and fail-closed symlink-resolved `MCPDirectoryAllowlist`)
- **Exit Gate (Passed on Live Apple M6):** `UpcelloCoreTests` **18/18 green** + `UpcelloRuntimeTests` **3/3 green** + `pytest` **9/9 green** + `UpcelloiOS` (`generic/platform=iOS`) Release build green; `upcello preview --crop`, `upcello batch --ndjson --strip-gps`, `upcello capabilities --json`, `upcello completions`, and stdio `upcello mcp --allow-dir` JSON-RPC 2.0 verified live on Apple M6; all 3 `.upcello` tiers published and verified on [`PowerBeef02/Upcello-Models`](https://huggingface.co/PowerBeef02/Upcello-Models).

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
