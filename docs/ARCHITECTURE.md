# Upcello System Architecture

> **Platforms:** macOS 27.0+, iOS 27.0+, iPadOS 27.0+ (`arm64` Apple Silicon only)
> **Hardware Floor:** Apple Silicon **M5 / A19 Pro (`MTLGPUFamilyApple10`)** · **12 GB RAM** (iOS/iPadOS) / **16 GB RAM** (macOS)
> **Model:** [`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) (MIT) + `FLUX.1-schnell` VAE (Apache-2.0)
> **License:** Apache-2.0

---

## 1. Architectural Thesis

Upcello completes the local-first Apple Silicon `-ello` AI trilogy alongside [**Vocello**](https://github.com/PowerBeef/Vocello) (Audio) and [**Agello**](https://github.com/PowerBeef/Agello) (Language).

Rather than wrapping a generic Python/PyTorch stack or carrying compatibility fallbacks for older GPU generations, Upcello locks its floor to **`MTLGPUFamilyApple10` (M5 / A19 Pro)** and **macOS 27 / iOS 27**, allowing a clean, single-process Swift 6 + **Metal 4.1 (`MTLLanguageVersion4_1`)** architecture:

1. **In-Process Actor Runtime (Zero XPC, Zero Python):** One Swift 6 actor (`UpcelloInferenceEngine`) inside `Packages/UpcelloRuntime` powers `UpcelloMac`, `UpcelloiOS`, and the `upcello` CLI/MCP binary identically.
2. **Pre-Baked, Page-Aligned `.upcello` (`UPCM` v1) Containers:** Offline pre-baking collapses 596M FP32 AdaLN modulation parameters across the model's 26 fixed timesteps (`×1`, `×2`, `×4`) into a `93.72 MB` FP32 table (**`-2.29 GB`** vs. unbaked AdaLN with **`0.000000` error**), prunes dead VAE `logvar` channels, pre-transposes Conv2d weights to `HWIO` for `MetalPerformancePrimitives`, and aligns every region and DiT block slab to `16 KiB` (`vm.pagesize`, `128 B` per tensor) for zero-copy `mmap` -> `MTLDevice.makeBuffer(bytesNoCopy:)`.
3. **Unified Metal 4.1 Compute Pipeline (v1) + Gated Hybrid ANE VAE Research Track (v1.1):** All 56.28 TFLOPs/tile execute on Apple10 GPU Neural Accelerators using Studio with SmoothQuant `W8A8` projections inside a single aliased placement `MTLHeap` (`512 MiB` on 12 GB iOS/iPadOS via `16 × 64`-row strip-tiling peaking at `496.0 MiB`, `768 MiB` on 16 GB+ macOS/iPadOS) and a `<= 128 MiB` row-streaming FP32 Hann ring buffer. Zero private `_ANEClient` APIs.
4. **Color-Neutral GPU Darkroom Viewport:** `MetalViewportView` (`MTKView` / `CAMetalLayer` in Display P3 on a strictly neutral `#0D0E12` surround with `GatedGlassModifier` suspending backdrop blur during GPU compute) renders real-time GPU Keys Bicubic (`a = -0.75`) / Nearest before-and-after Split-Curtain Wipe, 1:1 physical Retina pixel / 200% / 400% zoom, and live `Brand.gold` active tile progress brackets.

---

## 2. End-to-End Dataflow

```mermaid
flowchart LR
    In["Input Photo / Batch / Share / CLI\n(HEIC · PNG · JPEG · TIFF · ProRAW/DNG)"] --> Dec["UpcelloCore Imaging\nCGImageSource / CIRAWFilter\nEXIF Orient · Metadata · HDR Gain Map"]
    Dec --> Color["ColorPipeline\nDisplay P3 / sRGB · MAX_OUTPUT_SIDE 8192"]
    Color --> Grid["TileGridPlanner\nT_lq = 1024 (1x) / 512 (2x) / 256 (4x)\n25% Overlap · Replicate Edge Pad"]
    Grid --> Bic["Metal 4.1 K7a\nKeys Bicubic (a = -0.75) -> 1024^2 FP32/BF16"]
    Bic --> Eng["UpcelloInferenceEngine (Metal 4.1)\nFLUX.1 VAE Enc -> 50-Blk DiT (1-NFE) ->\nFlow (no shift_factor) -> Strip-Tiled VAE Dec"]
    Eng --> Ring["Metal 4.1 K7b\nRow-Streaming FP32 Hann Ring (<= 128 MiB)"]
    Ring --> View["MetalViewportView (MTKView / CAMetalLayer)\nDisplay P3 Split-Wipe & 1:1 Loupe (GatedGlass)"]
    Ring --> Exp["AtomicImageExporter\nRe-embed Upscaled HDR Gain Map +\nEXIF/IPTC/GPS/ICC + Parallel Multi-Slab PNG"]
    Exp --> Out["HEIC · PNG (8/16-bit) · JPEG · TIFF (8/16-bit)"]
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

    UpcelloMac["UpcelloMac\n(macOS 27 · Direct Notarized DMG)"]:::app
    UpcelloiOS["UpcelloiOS\n(iOS/iPadOS 27 · App Store)"]:::app
    UpcelloCLI["UpcelloCLI\n(upcello + MCP · macOS 27)"]:::app
    UpcelloShare["UpcelloShare\n(iOS Share Extension)"]:::ext
    UpcelloWidgets["UpcelloWidgets\n(Widgets & Live Activity · iOS)"]:::ext

    UpcelloEngine["Packages/UpcelloRuntime\n(CUpcelloMetal4 · UpcelloKernels · UpcelloEngine)"]:::fw
    UpcelloCore["UpcelloCore\n(Imaging · Color/GainMap · ModelStore · SwiftData · EngineStore)"]:::fw
    UpcelloUI["UpcelloUI\n(UpcelloTheme · GatedGlass · MetalViewport · Controls)"]:::fw
    UpcelloPolicies["UpcelloPolicies\n(DeviceProfile · ThermalPolicy · TileGridPlanner · StoragePolicy)"]:::fw
    UpcelloDesktopCore["UpcelloDesktopCore\n(EngineHostLease · BatchQueue · FolderWatcher · MCPConfig)"]:::macfw
    UpcelloCLICore["UpcelloCLICore\n(CommandTree · Runner · v1 JSON/NDJSON · MCP)"]:::macfw

    UpcelloMac --> UpcelloUI & UpcelloCore & UpcelloDesktopCore & UpcelloPolicies & UpcelloEngine
    UpcelloiOS --> UpcelloUI & UpcelloCore & UpcelloPolicies & UpcelloEngine
    UpcelloiOS -. embeds .-> UpcelloShare & UpcelloWidgets
    UpcelloCLI --> UpcelloCLICore & UpcelloDesktopCore & UpcelloCore & UpcelloPolicies & UpcelloEngine
    UpcelloCLICore --> UpcelloDesktopCore & UpcelloCore & UpcelloPolicies & UpcelloEngine
    UpcelloDesktopCore --> UpcelloCore & UpcelloPolicies & UpcelloEngine
    UpcelloUI --> UpcelloCore & UpcelloPolicies & UpcelloEngine
    UpcelloCore --> UpcelloEngine & UpcelloPolicies
    UpcelloShare --> UpcelloCore & UpcelloPolicies & UpcelloEngine
    UpcelloWidgets --> UpcelloCore & UpcelloPolicies & UpcelloEngine
```

### Target & Bundle Identifier Table

| Target | Type | Platform | Bundle Identifier | Notes |
|---|---|---|---|---|
| `UpcelloMac` | `application` | macOS 27.0+ | `com.patricedery.upcello.mac` | Developer ID notarized `.dmg` (`Contents/Helpers/upcello` bundled; Finder Open With `CFBundleDocumentTypes`) |
| `UpcelloiOS` | `application` | iOS/iPadOS 27.0+ | `com.patricedery.upcello` | `TARGETED_DEVICE_FAMILY = "1,2"`, App Group `group.com.patricedery.upcello` |
| `UpcelloShare` | `app-extension` | iOS 27.0+ | `com.patricedery.upcello.share` | Streaming `CGImageSource` metadata reader -> App Group `Inbox/` (`< 120 MB` cap) |
| `UpcelloWidgets` | `app-extension` | iOS 27.0+ | `com.patricedery.upcello.widgets` | Home Screen / Lock Screen widgets & Dynamic Island Live Activity |
| `UpcelloCLI` | `tool` | macOS 27.0+ | `com.patricedery.upcello.cli` | Signed notarized `.dmg` (`install.sh`); shares models, `MTL4Archive` PSO cache & `EngineHostLease` with Mac app |
| `Packages/UpcelloRuntime` | Local SwiftPM | iOS + macOS | `UpcelloEngine` (`CUpcelloMetal4` + `UpcelloKernels`) | Custom Metal 4.1 / MSL 4.1 inference runtime + `UpcelloRuntimeTests` |
| `UpcelloPolicies` | `framework.static` | iOS + macOS | `com.patricedery.upcello.policies` | Pure value-type policies & `TileGridPlanner` |
| `UpcelloCore` | `framework.static` | iOS + macOS | `com.patricedery.upcello.core` | Imaging, HDR Gain Map, Parallel PNG, `ModelStore`, `UpcelloTileCheckpointStore`, SwiftData `UpcelloSchemaV1` |
| `UpcelloUI` | `framework.static` | iOS + macOS | `com.patricedery.upcello.ui` | `-ello` design tokens, `GatedGlassModifier`, `AmbientBackdrop`, Display P3 Metal viewport |
| `UpcelloDesktopCore` | `framework.static` | macOS | `com.patricedery.upcello.desktop-core` | Cross-process `EngineHostLease` (`flock`, also keeps the Mac from idle sleeping while held), Batch Queue, Watch Folder, MCP client config |
| `UpcelloCLICore` | `framework.static` | macOS | `com.patricedery.upcello.cli-core` | Declarative `UpcelloCommandTree`, `UpcelloCLIRunner`, v1 JSON/NDJSON contract, stdio MCP server |
| `UpcelloCoreTests` / `UpcelloMacUITests` / `UpcelloiOSTests` / `UpcelloiOSUITests` | `bundle.unit-test` / `bundle.ui-testing` | macOS + iOS | `com.patricedery.upcello.{core.tests,mac.uitests,ios.tests,ios.uitests}` | macOS unit/integration tests, macOS XCUITests, physical iPhone hardware/4K soak suite, iOS XCUITests |

---

## 4. Hardware Floor & Model Delivery Policy

### Strict Hardware Floor (`UpcelloPolicies/DeviceProfile.swift`)
- **macOS 27.0+:** `device.supportsFamily(.apple10) && physicalMemory >= 16 GiB` (M5, M5 Pro, M5 Max, M6+).
- **iOS / iPadOS 27.0+:** `device.supportsFamily(.apple10) && physicalMemory >= 12 GiB` (iPhone 17 Pro, iPhone 17 Pro Max, iPhone Air, M5+ iPad Pro).
- Devices below the floor (`Apple9` / M4 / A18 Pro or `< 12 GB` RAM) present `UnsupportedDeviceView` immediately without loading shaders or downloading models.

### Canonical Pre-Baked Model Catalog (`huggingface.co/PowerBeef02/Upcello-Models`)

Reproducible offline packaging via `tools/model-packer/` turns a pinned upstream commit of `kandinskylab/Kandinsky-ImageSR-2.0` (`rev 7b97cf49816622f60b1b5282dab0e1d24b553171`) into the production Studio container and a separate offline BF16 control. Only Studio appears in the product catalog.

| Catalog ID | UI Name | Supported Devices | Download Size | Activation Heap | Metal Working Set / Dirty RAM | Verified Parity vs. PyTorch BF16 |
|---|---|---|---:|---:|---:|---|
| `kandinsky-sr2-studio` | **Studio** | All supported Macs (`16 GB+`), iPhones (`12 GB`) & iPads (`12 GB+`) | **`4.20 GB`** (`3.91 GiB`) | `512 MiB` (12 GB iOS) / `768 MiB` (16 GB+) | **`4.68 GiB`** Metal (`0.83 GiB` RSS Mac / **`613.7 MiB`** dirty iOS) | `43.90 - 43.98 dB PSNR` / `0.9973 MS-SSIM` (`0.57` ΔE₀₀) |

The Mac and mobile apps, CLI and MCP all use Studio. The native loader checks the UPCM header, catalog identity, 50 blocks, 26 timesteps and every transformer projection before use, including files passed by path. Saved model preferences no longer select an engine. Old history stays readable, and a Reference checkpoint cannot be resumed with different weights.

The Mac app runs one engine job at a time: an upscale, a preview, a batch or a watch folder image. A cancelled job stays active until the engine has let go, so the next job can start at once and a stopped batch still records its finished images in History. Opening or closing a photo cancels only work on that photo. Files opened from Finder use the window that is already open. A watch folder image waits while another Upcello process has the engine. Quitting asks first if work would be lost, then waits for the job to stop and for a running export to finish.

The [offline QC build](DEVELOPMENT.md#verify-reference-heap-parity) accepts only Reference. Its BF16 transformer kernels live outside the production shader resources. The two executables share the image pipeline and use separate compiled shader libraries.

---

## 5. Distribution & App Store Conformance Pillars

- **`UpcelloMac` (Direct Distribution):** Developer ID signed & Apple notarized App `.dmg` (bundling `Contents/Helpers/upcello` and `LICENSE`/`NOTICE`) + standalone `upcello` CLI `.dmg` via `scripts/release_macos.sh`. Non-sandboxed (`com.apple.security.app-sandbox = false`) to support `upcello` CLI, arbitrary folder Batch/Watch Folder workflows, and `~/Library/Caches/com.patricedery.upcello/engine-hosts/` `EngineHostLease`.
- **`UpcelloiOS` (TestFlight -> App Store):**
  - **Guideline 2.5.19 / 5.6:** Single `Release`-only config; zero dormant developer switches, mock engines, or env-var hooks in distribution binaries (`scripts/verify_ios_release_artifacts.py` Mach-O scanner across app + extensions must return `0`).
  - **Guideline 2.5.1 & 2.5.2:** Zero `_ANEClient` private APIs; zero `_dlopen` undefined symbols; downloaded `.upcello` containers are immutable static tensor weights + UTF-8 JSON manifests verified by byte size + SHA-256 before activation.
  - **Guideline 2.23:** `URLResourceValues.isExcludedFromBackup = true` enforced on `Models/`, `MTL4Archive` cache, and tile checkpoints on creation **and** recursively on every launch.
  - **Guideline 4.2.3(ii):** Upfront consent naming exact byte size, active GPU heap (`512 MiB` on 12 GB iOS / `768 MiB` on 16 GB+), storage sufficiency (`size + cache + 500 MB`), and metered/cellular `.alert` confirmation (`"Download Anyway"` / `"Wait for Wi-Fi"`).
  - **Entitlements (`UpcelloiOSRelease.entitlements`, zero `get-task-allow`):** `application-groups`, `increased-memory-limit`, `extended-virtual-addressing`, `background-tasks.continued-processing.gpu` *(omit `.inference`)*.
  - **Privacy & Attribution:** Complete `PrivacyInfo.xcprivacy` (`NSPrivacyTracking = false`, Required Reason APIs `CA92.1`, `35F9.1`, `C617.1`, `3B52.1`, `E174.1`), `ITSAppUsesNonExemptEncryption = false`, `PHPickerViewController` (no broad Photos read prompt) + `NSPhotoLibraryAddUsageDescription` only, bundled `LICENSE`/`NOTICE` + in-app Open-Source Licenses section on both macOS and iOS, and single-author IP review notes (`docs/APP_STORE_REVIEW_NOTES.md`).
