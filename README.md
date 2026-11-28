# Upcello

Private AI image super-resolution for your Mac, iPhone, and iPad — powered natively on Apple Silicon by [Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) and a ground-up **Metal 4.1** runtime engine.

Part of the local-first `-ello` Apple Silicon AI family alongside [Vocello](https://github.com/PowerBeef/Vocello) (Audio) and [Agello](https://github.com/PowerBeef/Agello) (Language).

> [!NOTE]
> **Status: Architecture & Engineering Blueprint Complete.** Upcello is currently in pre-implementation bring-up. All model math, Metal 4.1 / MSL 4.1 kernel contracts, memory layouts, and design tokens in `docs/` have been verified against upstream weights, Xcode 27.2 SDK headers, and live Apple Silicon hardware.

---

## What is Upcello?

Upcello upscales photographs, artwork, scans, and graphics **2× or 4×** entirely on your own Apple Silicon — with zero cloud uploads, zero accounts, zero credits, and zero Python runtime.

It runs [`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0), a deterministic single-step (1-NFE) Rectified Flow super-resolution transformer paired with the FLUX.1-schnell VAE, through a bespoke Swift 6 and Metal 4.1 inference engine designed from the ground up for Apple Silicon's per-core GPU Neural Accelerators.

### Planned Capabilities

- **True 1-Step Local Super-Resolution (`2×` & `4×`).** No prompt engineering, no random seeds, no multi-step denoising knobs. Pick `2×` or `4×` and dial **Creativity (`0` Faithful → `4` Balanced → `8` Reimagined)** across the model's exact 19 pre-baked timesteps.
- **Instant 1-Tile Preview Crop.** Preview a `1024 × 1024` crop over eyes, fabric, or typography before committing to a full 4K (`25` tiles) or 8K (`121` tiles) render.
- **120 Hz Zero-Copy Darkroom Viewport.** Split-curtain wipe against exact Keys bicubic (`a = -0.75`), synchronized `1:1` physical-pixel / `200%` / `400%` loupe, hold-to-compare, flicker A/B, and live row-major progressive tile reveal on a color-accurate neutral matte surround.
- **True Photographic Fidelity.** Display P3 wide-gamut preservation, ProRAW/DNG decoding via `CIRAWFilter`, **ISO 21496-1 HDR Gain Map** upscaling and re-embedding for Apple Photos, full EXIF/IPTC/GPS/ICC preservation (with one-tap GPS strip), and native parallel multi-slab PNG export.
- **Built for Apple Platforms & Automation.** macOS 27 Studio Workstation with Batch Queue, Watch Folder, Finder Quick Action, and a first-class **`upcello` CLI + MCP server**; iOS & iPadOS 27 Pocket Studio with Share Extension, `BGContinuedProcessingTask` (`.gpu`), thermal tile-checkpoint resume, and Apple Pencil hover on M5 iPad Pro.

---

## Requirements (Hardware Floor)

Upcello intentionally sets **Apple Silicon M5 / A19 Pro (`MTLGPUFamilyApple10`)** and **macOS 27 / iOS 27** as its hardware floor so the runtime can target Metal 4.1 (`MTLLanguageVersion4_1`) and per-core GPU Neural Accelerators directly without legacy compatibility compromises.

| Platform | Minimum OS | Hardware Floor | Default Model Tier |
| --- | --- | --- | --- |
| **Mac** (`Upcello.app` & `upcello` CLI) | macOS 27.0+ | Apple Silicon **M5 or newer** (`Apple10+`), **16 GB+** unified memory | **Studio (`W8A8`, `4.18 GB`)** · optional **Reference (`BF16`, `8.10 GB`)** |
| **iPhone** | iOS 27.0+ | **A19 Pro or newer** (`Apple10+`), **12 GB+** memory (iPhone 17 Pro, iPhone 17 Pro Max, iPhone Air, or newer) | **Compact (`W4A16-BF16 / W8A8`, `2.56 GB`)** |
| **iPad** | iPadOS 27.0+ | **M5 or newer** (`Apple10+`), **12 GB+** memory (M5 iPad Pro or newer) | **Compact (`2.56 GB`)** on 12 GB · **Studio (`4.18 GB`)** on 16 GB+ |

Models are never bundled in the app. Pre-baked, SHA-256-verified `.upcello` (`UPCM` v1) containers download once on demand and stay on your device.

---

## Under the Hood

- **Bit-Exact `-2.316 GB` Pre-Baking:** Collapses 596M FP32 AdaLN modulation parameters (including 788 MB of dead zero-text cross-attention modulation weights) across the model's 19 fixed timesteps into a `68.49 MB` FP32 table with `0.000000` error.
- **Live-Silicon-Verified Metal 4.1 Runtime (`Packages/UpcelloRuntime`):** Custom `MTL4CommandQueue` + `MTL4ArgumentTable` + `MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d` & `convolution2d`) engine running native `int8_t × int8_t → int32_t` (`W8A8`, measured **2.10× faster than BF16 and 2.87× faster than MXFP8** on Apple M6) on desktop and hardware block-32 `UE8M0` `bfloat × int4b_format → float` on mobile — completely immune to FP16 overflow in both DiT and FLUX.1 VAE.
- **Bounded 8K Memory (`3.31 GiB` Peak on iPhone):** A single **`512 MiB` aliased placement `MTLHeap`** (using a 3-pass bit-exact strip-tiled `up_blocks.2.up + up_blocks.3.res0` stage at only `+4.43%` tile compute) paired with a **`128 MiB` row-streaming FP32 Hanning ring buffer** fits even `8192 × 8192` (`121`-tile) upscales comfortably inside iOS 27's Jetsam ceiling.

---

## Documentation

| Document | Contents |
| --- | --- |
| [Architecture Overview](docs/ARCHITECTURE.md) | End-to-end system architecture, unified module graph, hardware floor policy, distribution & App Store conformance |
| [Model & Math Specification](docs/MODEL_SPEC.md) | Complete reverse-engineering of `Kandinsky-ImageSR-2.0` + FLUX.1-schnell VAE, 5 correctness traps, FLOPs & quantization sensitivity |
| [Custom Metal 4.1 Runtime Engine](docs/RUNTIME_ENGINE.md) | Live-silicon MSL 4.1 truth matrix, verified kernels `K1–K7`, `512 MiB` strip-VAE algorithm, `.upcello` (`UPCM` v1) format, optional v1.1 ANE VAE overlap |
| [Family DNA & Design System](docs/DESIGN_SYSTEM.md) | Shared `-ello` palette & tokens (`Brand.prism #7AC4BA`), `GatedGlass`, Darkroom viewport, macOS/iOS UX, HDR Gain Maps, CLI/MCP contract |
| [Engineering Roadmap](docs/ROADMAP.md) | Phased M0–M6 implementation plan with real-silicon verification gates |

---

## Attributions & License

Upcello is licensed under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

- Super-resolution transformer & pipeline math: [`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) (MIT License)
- Autoencoder VAE: [`black-forest-labs/FLUX.1-schnell`](https://huggingface.co/black-forest-labs/FLUX.1-schnell) (Apache License 2.0)
