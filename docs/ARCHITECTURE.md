# Upcello — System Architecture

> **Platforms:** macOS 27.0+, iOS 27.0+, iPadOS 27.0+ (`arm64` Apple Silicon only)
> **Hardware Floor:** Apple Silicon **M5 / A19 Pro (`MTLGPUFamilyApple10`)** · **12 GB RAM** (iOS/iPadOS) / **16 GB RAM** (macOS)
> **Model:** [`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) (MIT) + `FLUX.1-schnell` VAE (Apache-2.0)
> **License:** Apache-2.0

---

## 1. Architectural Thesis

Upcello completes the local-first Apple Silicon `-ello` AI trilogy alongside [**Vocello**](https://github.com/PowerBeef/Vocello) (Audio) and [**Agello**](https://github.com/PowerBeef/Agello) (Language).

Rather than wrapping a generic Python/PyTorch stack or carrying compatibility fallbacks for older GPU generations, Upcello locks its floor to **`MTLGPUFamilyApple10` (M5 / A19 Pro)** and **macOS 27 / iOS 27**, allowing a clean, single-process Swift 6 + **Metal 4.1 (`MTLLanguageVersion4_1`)** architecture:

1. **In-Process Actor Runtime (Zero XPC, Zero Python):** One Swift 6 actor (`UpcelloInferenceEngine`) inside `Packages/UpcelloRuntime` powers `UpcelloMac`, `UpcelloiOS`, and the `upcello` CLI/MCP binary identically.
2. **Pre-Baked, Page-Aligned `.upcello` (`UPCM` v1) Containers:** Offline pre-baking collapses 596M FP32 AdaLN modulation parameters across the model's 26 fixed timesteps (`×1`, `×2`, `×4`) into a `93.7 MB` FP32 table (**`-2.29 GB`** with **`0.000000` error**), prunes dead VAE `logvar` channels, pre-transposes weights for `MetalPerformancePrimitives`, and aligns every DiT block slab and `INT4` tensor to `16 KiB` (`vm.pagesize`) for zero-copy `mmap` → `MTLDevice.makeBuffer(bytesNoCopy:)`.
3. **Unified Metal 4.1 Compute Pipeline (v1) + Gated Hybrid ANE VAE Overlap (v1.1):** All 56.28 TFLOPs/tile execute on Apple10 GPU Neural Accelerators in overflow-free `W8A8` / `W4A16-BF16` / `BF16` with a single aliased placement `MTLHeap` (`512 MiB` on iOS 27 via exact 3-pass strip-tiling of `up_blocks.2.up + up_blocks.3.res0`, `768 MiB` full-res on macOS 27) and a `128 MiB` row-streaming FP32 Hanning ring buffer. Zero private `_ANEClient` APIs.
4. **Zero-Copy 120 Hz Darkroom Viewport:** The Metal tile-flush kernel writes finalized rows directly into an `IOSurface`-backed `MTLTexture` consumed by SwiftUI's `CAMetalLayer` via `MTLSharedEvent` — zero CPU readback during progressive reveal, split-curtain wipe, or 1:1 physical-pixel loupe inspection.

---

## 2. End-to-End Dataflow

```mermaid
flowchart LR
    In["Input Photo / Batch / Share / CLI\n(HEIC · PNG · JPEG · TIFF · ProRAW/DNG)"] --> Dec["UpcelloCore Imaging\nCGImageSource / CIRAWFilter\nEXIF Orient · Metadata · HDR Gain Map"]
    Dec --> Color["ColorPipeline\nDisplay P3 / sRGB · MAX_OUTPUT_SIDE 8192"]
    Color --> Grid["TileGridPlanner\nT_lq = 512 (2x) or 256 (4x)\n25% Overlap · Replicate Edge Pad"]
    Grid --> Bic["Metal 4.1 K7a\nKeys Bicubic (a = -0.75) -> 1024^2 BF16"]
    Bic --> Eng["UpcelloInferenceEngine (Metal 4.1)\nFLUX.1 VAE Enc -> 50-Blk DiT (1-NFE) ->\nFlow (no shift_factor) -> Strip-Tiled VAE Dec"]
    Eng --> Ring["Metal 4.1 K7b\nRow-Streaming FP32 Hann Ring (<= 128 MiB)"]
    Ring --> View["Zero-Copy IOSurface MTLTexture\n120 Hz Darkroom Viewport (GatedGlass)"]
    Ring --> Exp["AtomicImageExporter\nRe-embed Upscaled HDR Gain Map +\nEXIF/IPTC/GPS/ICC + Parallel Multi-Slab PNG"]
    Exp --> Out["HEIC · PNG (8/16-bit) · JPEG · TIFF 16-bit"]
```

---

## 3. Unified Module & Target Dependency Graph

Generated exclusively by **XcodeGen (`project.yml`)** with a **single `Release` configuration**, `SWIFT_VERSION = 6`, `SWIFT_TREAT_WARNINGS_AS_ERRORS = YES`, and `SWIFT_STRICT_MEMORY_SAFETY = YES`:

```mermaid
graph TD
    classDef app fill:#1C1E26,stroke:#7AC4BA,stroke-width:2px,color:#F2F0EB;
    classDef ext fill:#1C1E26,stroke:#EDCC8A,stroke-width:1.5px,color:#F2F0EB;
    classDef fw fill:#161823,stroke:#8AB0C8,stroke-width:1.5px,color:#F2F0EB;
    classDef macfw fill:#161823,stroke:#BFAADC,stroke-width:1.5px,color:#F2F0EB;

    UpcelloMac["UpcelloMac\n(macOS 27 · Direct DMG + Sparkle)"]:::app
    UpcelloiOS["UpcelloiOS\n(iOS/iPadOS 27 · App Store)"]:::app
    UpcelloCLI["UpcelloCLI\n(upcello + MCP · macOS 27)"]:::app
    UpcelloShare["UpcelloShare\n(iOS Share Extension)"]:::ext
    UpcelloWidgets["UpcelloWidgets\n(Widgets & Activities · iOS)"]:::ext
    UpcelloQuickAction["UpcelloQuickAction\n(Finder Quick Action · macOS)"]:::ext

    UpcelloEngine["Packages/UpcelloRuntime\n(CUpcelloMetal4 · UpcelloKernels · UpcelloEngine)"]:::fw
    UpcelloCore["UpcelloCore\n(Imaging · Color/GainMap · ModelStore · SwiftData · EngineStore)"]:::fw
    UpcelloUI["UpcelloUI\n(UpcelloTheme · GatedGlass · MetalViewport · Controls)"]:::fw
    UpcelloPolicies["UpcelloPolicies\n(DeviceProfile · ThermalPolicy · TileGridPlanner · StoragePolicy)"]:::fw
    UpcelloDesktopCore["UpcelloDesktopCore\n(EngineHostLease · BatchQueue · FolderWatcher)"]:::macfw
    UpcelloCLICore["UpcelloCLICore\n(CommandTree · v1 JSON/NDJSON · MCP)"]:::macfw

    UpcelloMac --> UpcelloUI & UpcelloCore & UpcelloDesktopCore & UpcelloPolicies
    UpcelloiOS --> UpcelloUI & UpcelloCore & UpcelloPolicies
    UpcelloCLI --> UpcelloCLICore & UpcelloDesktopCore & UpcelloCore
    UpcelloCLICore --> UpcelloDesktopCore & UpcelloCore
    UpcelloDesktopCore --> UpcelloCore & UpcelloPolicies
    UpcelloUI --> UpcelloCore & UpcelloPolicies
    UpcelloCore --> UpcelloEngine & UpcelloPolicies
    UpcelloShare --> UpcelloPolicies
    UpcelloWidgets --> UpcelloPolicies
    UpcelloQuickAction --> UpcelloPolicies
```

### Target & Bundle Identifier Table

| Target | Type | Platform | Bundle Identifier | Notes |
|---|---|---|---|---|
| `UpcelloMac` | `application` | macOS 27.0+ | `com.patricedery.upcello.mac` | Developer ID notarized `.dmg` + Sparkle 2.10.0 (`arm64`, XPC stripped) |
| `UpcelloiOS` | `application` | iOS/iPadOS 27.0+ | `com.patricedery.upcello` | `TARGETED_DEVICE_FAMILY = "1,2"`, App Group `group.com.patricedery.upcello` |
| `UpcelloShare` | `app-extension` | iOS 27.0+ | `com.patricedery.upcello.share` | Streaming `CGImageSource` metadata reader → App Group `ShareInbox` (`< 120 MB`) |
| `UpcelloWidgets` | `app-extension` | iOS 27.0+ | `com.patricedery.upcello.widgets` | Control Center / Home / Lock Screen widgets & optional Live Activity |
| `UpcelloQuickAction` | `app-extension` | macOS 27.0+ | `com.patricedery.upcello.quickaction` | Finder Quick Action ("Upscale with Upcello") handing URLs to `Upcello.app` |
| `UpcelloCLI` | `tool` | macOS 27.0+ | `com.patricedery.upcello.cli` | Signed notarized `.pkg` & `.dmg`; shares models & `EngineHostLease` with Mac app |
| `Packages/UpcelloRuntime` | Local SwiftPM | iOS + macOS | `UpcelloEngine` (`CUpcelloMetal4` + `UpcelloKernels`) | Custom Metal 4.1 / MSL 4.1 inference runtime; imported exclusively by `UpcelloCore` |
| `UpcelloPolicies` | `framework.static` | iOS + macOS | `com.patricedery.upcello.policies` | Pure value-type policies (100% deterministic macOS host unit tests) |
| `UpcelloCore` | `framework.static` | iOS + macOS | `com.patricedery.upcello.core` | Imaging, HDR Gain Map, Parallel PNG, `ModelStore`, SwiftData `UpcelloSchemaV1` |
| `UpcelloUI` | `framework.static` | iOS + macOS | `com.patricedery.upcello.ui` | `-ello` design tokens, `GatedGlass`, `AmbientBackdrop`, 120 Hz Metal viewport |
| `UpcelloDesktopCore` | `framework.static` | macOS | `com.patricedery.upcello.desktop-core` | Cross-process `EngineHostLease`, Batch Queue, Watch Folder |
| `UpcelloCLICore` | `framework.static` | macOS | `com.patricedery.upcello.cli-core` | Declarative `UpcelloCommandTree`, v1 JSON/NDJSON contract, MCP server |

---

## 4. Hardware Floor & Model Delivery Policy

### Strict Hardware Floor (`UpcelloPolicies/DeviceProfile.swift`)
- **macOS 27.0+:** `device.supportsFamily(.apple10) && physicalMemory >= 16 GiB` (M5, M5 Pro, M5 Max, M6+).
- **iOS / iPadOS 27.0+:** `device.supportsFamily(.apple10) && physicalMemory >= 12 GiB` (iPhone 17 Pro, iPhone 17 Pro Max, iPhone Air, M5+ iPad Pro).
- Devices below the floor (`Apple9` / M4 / A18 Pro or `< 12 GB` RAM) present `UnsupportedDeviceView` immediately without loading shaders or downloading models.

### Canonical Pre-Baked Model Catalog (`huggingface.co/PowerBeef02/Upcello-Models`)

Reproducible offline packaging via `tools/model-packer/` turns a pinned upstream commit of `kandinskylab/Kandinsky-ImageSR-2.0` (`10.42 GB` raw) into 2 immutable, chunk-SHA-256-verified `.upcello` (`UPCM` v1) containers:

| Catalog ID | UI Name | Auto-Selected On | Download Size | Activation Heap | Peak App RAM / Dirty RAM | Quality Gate |
|---|---|---|---:|---:|---:|---|
| `kandinsky-sr2-studio` | **Studio** *(Default)* | All supported Macs (`16 GB+`), iPhones (`12 GB`) & iPads (`12 GB+`) | **`4.20 GB`** (`3.91 GiB`) | `512 MiB` (12 GB iOS) / `768 MiB` (16 GB+) | **`5.12 GiB`** Mac / **`0.60 GiB`** dirty iOS | `43.90 - 43.98 dB PSNR` / `0.9973 MS-SSIM` (`0.57` ΔE₀₀) |
| `kandinsky-sr2-reference` | **Reference** *(Optional)* | Optional Pro Mac / 16 GB+ iPad (`≥ 24 GB` rec.) | **`8.13 GB`** (`7.57 GiB`) | `768 MiB` | **`8.81 GiB`** | `48.15 dB PSNR` / `0.9986 MS-SSIM` (`0.42` ΔE₀₀, BF16) |

---

## 5. Distribution & App Store Conformance Pillars

- **`UpcelloMac` (Direct Distribution):** Developer ID notarized `.dmg` + Sparkle 2.10.0 (`arm64`-only, XPC stripped, signed appcast) + notarized `upcello` CLI `.pkg`/`.dmg`. Non-sandboxed to support `upcello` CLI, arbitrary folder batch/Watch Folder workflows, and `~/Library/Caches/com.patricedery.upcello/engine-hosts/` `EngineHostLease`.
- **`UpcelloiOS` (TestFlight → App Store):**
  - **Guideline 2.5.19 / 5.6:** Single `Release`-only config; zero dormant developer switches, mock engines, or env-var hooks in distribution binaries (CI `strings -a` scanner across app + frameworks + extensions must return `0`).
  - **Guideline 2.5.1 & 2.5.2:** Zero `_ANEClient` private APIs; zero `_dlopen` undefined symbols (`nm -u` CI gate); downloaded `.upcello` containers are immutable static tensor weights + JSON manifests verified by byte size + SHA-256 before activation.
  - **Guideline 2.23:** `URLResourceValues.isExcludedFromBackup = true` enforced on `Models/`, `MTL4Archive` cache, and tile checkpoints on creation **and** recursively on every launch.
  - **Guideline 4.2.3(ii):** Upfront consent naming exact byte size, compiled cache headroom, storage sufficiency (`size + cache + 500 MB`), and metered/cellular `.alert` confirmation (`Download now` / `Wait for Wi-Fi`).
  - **Entitlements (`UpcelloiOSRelease.entitlements`, zero `get-task-allow`):** `application-groups`, `increased-memory-limit`, `extended-virtual-addressing`, `background-tasks.continued-processing.gpu` *(omit `.inference` in v1)*.
  - **Privacy & Attribution:** Complete `PrivacyInfo.xcprivacy` (`NSPrivacyTracking = false`, Required Reason APIs `CA92.1`, `35F9.1`, `C617.1`, `3B52.1`, `E174.1`), `ITSAppUsesNonExemptEncryption = false`, `PHPickerViewController` (no broad Photos read prompt) + `NSPhotoLibraryAddUsageDescription` only, single-author IP review notes (`4.1/5.2`), platform-filtered license viewer (omitting macOS Sparkle on iOS), and China Mainland generative-AI territory check.
