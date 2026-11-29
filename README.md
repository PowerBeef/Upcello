<div align="center">

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/hero-narrow.svg">
  <img src="docs/readme/hero.svg" width="100%" alt="Upcello: private AI image super-resolution, built natively for Apple Silicon. Upscale photographs and artwork 1x, 2x, or 4x right on your Mac, iPhone, and iPad with Kandinsky-ImageSR-2.0 and a ground-up Metal 4.1 runtime. Early Dev — M3 CLI and MCP Live.">
</picture>

<br>

**[What it is](#what-is-upcello)** &nbsp;·&nbsp; **[What it does](#what-it-does)** &nbsp;·&nbsp; **[Benchmarks](#engineering-and-benchmarks)** &nbsp;·&nbsp; **[Roadmap](#development-status)** &nbsp;·&nbsp; **[Build from source](#build-from-source)**

</div>

---

## What is Upcello?

Upcello is a private AI image super-resolution studio built natively for **macOS 27**, **iOS 27**, and **iPadOS 27** — part of the local-first **`-ello`** Apple Silicon AI family alongside [Vocello](https://github.com/PowerBeef/Vocello) (Audio) and [Agello](https://github.com/PowerBeef/Agello) (Language).

It runs [`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) (a deterministic, single-step Rectified Flow transformer) paired with the [`FLUX.1-schnell`](https://huggingface.co/black-forest-labs/FLUX.1-schnell) VAE through a custom Swift 6 and **Metal 4.1 (`MTLLanguageVersion4_1`)** inference engine written from the ground up for Apple Silicon's per-core GPU Neural Accelerators.

There is no account, no cloud upload, no credit meter, and no Python at runtime. Your photographs stay on your own device from decode to export.

<img src="docs/images/m6-4x-before-after.png" width="100%" alt="Real Apple M6 Metal 4.1 super-resolution comparison: left shows a 4x bicubic input from a 400x300 architectural night crop; right shows Upcello Metal 4.1 Studio W8A8 output at 1600x1200 across 4 seamless Hann-blended tiles with crisp glass mullions and zero seams.">
<p align="center"><sub><b>Real Apple M6 output (<code>upcello upscale --scale 4 --creativity 4</code>)</b> · <code>400×300 → 1600×1200</code> · 4 seamless Hann-blended tiles · <code>Studio W8A8</code></sub></p>

> [!NOTE]
> **Early development — M3 runtime, core imaging, CLI & MCP verified; desktop & iOS Studio UI in progress.**
> Upcello is **not** available as a signed DMG, CLI installer, or App Store / TestFlight build yet. Today, the complete **Metal 4.1 inference engine** (`Packages/UpcelloRuntime`), **all 3 verified `.upcello` containers** live on [`PowerBeef02/Upcello-Models`](https://huggingface.co/PowerBeef02/Upcello-Models), the **cross-platform imaging & storage core** (`UpcelloImageIO` with ProRAW/DNG, Display P3/16-bit/HDR Gain Map, parallel multi-slab PNG encoder, resumable SHA-256 `ModelStore`, SwiftData history), and the full **`upcello` CLI & stdio MCP server** (`upscale`, `preview`, `batch`, `models`, `capabilities`, `completions`, `mcp`, `bench`, `doctor`, `smoke`) build and pass live on Apple Silicon M5/M6 Macs. The 120 Hz macOS 27 Darkroom Studio app and iOS 27 Pocket Studio are up next across [Milestones M4–M6](#development-status).

---

## What it does

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/modes-narrow.svg">
  <img src="docs/readme/modes.svg" width="100%" alt="Three scales and a Creativity dial, one deterministic 1-step model: x1 Enhance for native-resolution restoration, x2 Upscale from 512x512 crops, x4 Upscale up to 8192x8192 from 256x256 crops, and Creativity 0 to 8 across 26 pre-baked timesteps.">
</picture>

- **True 1-Step Super-Resolution (`×1`, `×2`, `×4`).** No prompt engineering, no random seeds, and no multi-step denoising sliders. Choose `×1` native enhancement, `×2` upscaling, or `×4` upscaling (up to `8192 × 8192`) and dial **Creativity** from **`0` (Faithful)** through **`4` (Balanced)** to **`8` (Reimagined)** across the model's 26 pre-baked timesteps.
- **Color-Accurate Photographic Pipeline.** Preserves source ICC color profiles (Display P3, sRGB, Adobe RGB), 16-bit PNG/TIFF output depth, alpha transparency, upright EXIF orientation & EXIF/IPTC/TIFF metadata, and **ISO 21496-1 / HDR Gain Maps** (GPU bicubic-upscaled and re-attached on export).
- **One Engine Across Mac, iPhone, iPad, and Terminal.** Every host shares the same Swift 6 `UpcelloInferenceEngine` actor and zero-copy `.upcello` (`UPCM` v1) containers — verified live on macOS 27 today and compiled cleanly for `generic/platform=iOS` (`iOS 27.0`).

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/features-narrow.svg">
  <img src="docs/readme/features.svg" width="100%" alt="Eight capability cards labeled LIVE (Metal 4.1 engine, 8K Hann tiling, Color & HDR I/O, upcello CLI, Batch & MCP), M4 (120 Hz Darkroom), M5 (iOS 27 Studio), and ALWAYS (100% local-first privacy).">
</picture>

---

## Engineering and benchmarks

Most local super-resolution tools wrap Python, PyTorch, or generic diffusion runners and stall on unified memory. Upcello is engineered directly against **Metal 4.1 (`MTL4CommandQueue`, `MTL4ArgumentTable`, `MTL4Archive`, `MTLResidencySet`)** and **`MetalPerformancePrimitives`** (`mpp::tensor_ops::matmul2d` & `convolution2d`), with every kernel verified against a standalone PyTorch BF16 golden oracle (`golden_tile_arch_x4_c4.npz`) and `MTL_DEBUG_LAYER=1` (`0` validation errors).

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/performance-narrow.svg">
  <img src="docs/readme/performance.svg" width="100%" alt="Measured Apple M6 Metal 4.1 performance (macOS 27.2.1, Xcode 27.2, Release): 5.60 s per 1024x1024 full tile (Studio W8A8, 10.04 effective TFLOPS), 2.2 ms warm MTL4Archive PSO load (81x faster than cold), and 63.89 dB standalone Metal VAE Decoder PSNR with 0.000000 strip seam difference on the 512 MiB iOS heap.">
</picture>

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/tiers-by-model-narrow.svg">
  <img src="docs/readme/tiers-by-model.svg" width="100%" alt="Stacked bar chart of mean end-to-end 1024x1024 GPU latency on Apple M6 across all three UPCM v1 tiers: Compact (3.05 GB, 512 MiB heap) 5.66 s at 36.13 dB / 0.974 SSIM, Studio (4.20 GB, 768 MiB heap) 5.60 s at 44.08 dB / 0.994 SSIM, Reference (8.13 GB, 768 MiB heap) 8.30 s at 48.42 dB / 0.997 SSIM.">
</picture>

All numbers above are real-silicon Release measurements on an **Apple M6 (16 GB, `macOS 27.2.1`, `Xcode 27.2`)** with zero extrapolations; the SVG cards are regenerated deterministically from the same figures (`python3 scripts/generate_readme_art.py --check`). → [Benchmark ledger](benchmarks/HISTORY.md) · [Runtime specification](docs/RUNTIME_ENGINE.md)

<details>
<summary><b>Full Apple M6 benchmark ledger &amp; parity receipts</b></summary>

<br>

Measured in Release (`-O`, `SWIFT_STRICT_MEMORY_SAFETY = YES`, `MTLLanguageVersion4_1`) via `upcello bench --runs 2` and `upcello bench-tile` on **Apple M6 (`16 GiB`, `macOS 27.2.1`)** across `56.279 TFLOPs` per `1024 × 1024` tile (`4.883T` VAE Enc + `40.924T` 50-Block DiT + `10.472T` VAE Dec):

| Tier (`UPCM` v1) | Disk Size | Activation Heap | Warm Init (`MTL4Archive`) | VAE Enc | 50-Blk DiT | VAE Dec | Mean Total | Eff. TFLOPS | E2E PSNR | E2E SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`kandinsky-sr2-compact`** | `3.05 GB` | `512 MiB` (Strip) | `7.0 ms` (`3.2 ms` PSOs) | `938.4 ms` | `3,031.2 ms` | `1,695.1 ms` | **`5,664.7 ms`** | `9.94` | `36.13 dB` | `0.97371` |
| **`kandinsky-sr2-studio`** | `4.20 GB` | `768 MiB` (Full) | `5.0 ms` (`2.2 ms` PSOs) | `885.8 ms` | `3,046.5 ms` | `1,671.1 ms` | **`5,603.4 ms`** | `10.04` | `44.08 dB` | `0.99449` |
| **`kandinsky-sr2-reference`** | `8.13 GB` | `768 MiB` (Full) | `5.1 ms` (`2.3 ms` PSOs) | `893.1 ms` | `5,755.3 ms` | `1,655.2 ms` | **`8,303.6 ms`** | `6.78` | `48.42 dB` | `0.99704` |

| Subsystem Verification (`MTL_DEBUG_LAYER=1` = `0` errors) | Measured Result |
| --- | --- |
| Cold → Warm `MTL4Archive` PSO load (`34` MSL 4.1 PSOs) | `258.9 ms` → **`2.2–3.2 ms`** (**81× faster**; backup-excluded) |
| Standalone FLUX.1 VAE Decoder vs. PyTorch BF16 golden | **`63.89 dB` PSNR · `0.99981` SSIM** (`vae_dec_mid_attn cos = 0.999999`) |
| `768 MiB` full-res vs. `512 MiB` strip-tiled VAE diff | **`0.00000000` max diff (`100.00%` bit-exact)** across `z_lq` & `tile_rgb` |
| Native `MPPTensorOpsConvolution2d` (`512²×256` 3×3 BF16) | `15.99 ms` · **`19.34 TFLOPS`** |
| Multi-tile `×4` (`400×300 → 1600×1200`, `4` tiles, `Studio`) | `22.34 s` GPU · **`2.7 ms` total K7 tiling** · `25.0 MiB` ring · `0` seams |

</details>

---

## Under the hood

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/architecture-narrow.svg">
  <img src="docs/readme/architecture.svg" width="100%" alt="Ground-up Metal 4.1 inference architecture: ImageIO and K7 Keys Bicubic tile prep, K6 FLUX.1 BF16 VAE Encoder, K1 to K5 50-block DiT with 1-step flow, and K6 Strip-Tiled VAE Decoder plus K7 Periodic Hann ring over zero-copy UPCM v1 mmap, 512/768 MiB placement MTLHeap, and MTL4Archive PSO disk cache.">
</picture>

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/numbers-narrow.svg">
  <img src="docs/readme/numbers.svg" width="100%" alt="Upcello by the numbers: 56.3 TFLOPs per 1024x1024 tile, 2.2 ms warm PSO load, 512 MiB iOS activation heap with 0.000000 seam diff, minus 2.32 GB offline AdaLN pre-baking, 19.3 TFLOPS BF16 MPP Conv2D, and zero Python at runtime.">
</picture>

### Six hard systems problems we solved in M1–M2

<table>
<tr>
<td width="56" valign="top"><img src="docs/readme/icons/metal4.svg" width="40" height="40" alt=""></td>
<td><b>Native Apple10+ Neural Accelerator matmuls &amp; convolutions.</b> Live M6 profiling showed unscaled <code>int8_t × int8_t → int32_t</code> (<code>24.8 TOPS</code>) and <code>FWHT-128</code> rotated <code>int8_t × int4b_format → int32_t</code> (<code>26.0 TOPS</code>) run <b>2.1–2.2× faster than BF16</b> and <b>2.9× faster than MXFP8</b> while avoiding Metal 4.1 driver bugs on block-scaled integer matmuls. FLUX.1 VAE 3×3 convolutions run natively through <code>MPPTensorOpsConvolution2d</code> at <b>19.34 TFLOPS BF16</b> with compile-time <code>(SRC_W, SRC_H)</code> border zero-clipping.</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/prebake.svg" width="40" height="40" alt=""></td>
<td><b>Bit-exact <code>−2.32 GB</code> offline AdaLN &amp; cross-attention pre-baking.</b> Upstream <code>Kandinsky-ImageSR-2.0</code> carries 596M FP32 modulation parameters (including 788 MB of dead zero-text cross-attention weights) across 26 fixed timesteps. Pre-evaluating all 50 visual blocks offline collapses <code>2.38 GB</code> into a <code>68.5 MB</code> FP32 lookup table with <code>0.000000</code> error, while pruning dead VAE encoder <code>logvar</code> channels <code>16..31</code>.</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/heap.svg" width="40" height="40" alt=""></td>
<td><b>Bit-exact <code>512 MiB</code> iOS activation heap with <code>0.000000</code> seam error.</b> FLUX.1 VAE's <code>1024² × 256</code> stage normally peaks at <code>1,280 MiB</code>. Upcello aliases the entire DiT and VAE inside a single <code>512 MiB</code> placement <code>MTLHeap</code> using deterministic two-stage parallel Chan's GroupNorm and a 3-pass fixed-height strip-tiled <code>up_blocks.2.up + up_blocks.3.res0</code> pass that matches the <code>768 MiB</code> full-res Mac heap to <code>0.00000000</code> max diff across all 3.15M output floats.</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/tiling.svg" width="40" height="40" alt=""></td>
<td><b>Zero-seam 8K tiling in a bounded <code>≤ 128 MiB</code> ring buffer.</b> GPU Keys Bicubic (<code>a = −0.75</code>, <code>align_corners = false</code>) feeds the VAE in place with zero redundant 12 MiB host copies, and boundary-aware periodic Hann weights accumulate into a modulo-1024 row-streaming FP32 ring (<code>25 MiB</code> at 1600 px, <code>128 MiB</code> ceiling even at <code>8192 × 8192</code>) — completing all 4 tiles of a <code>1600 × 1200</code> render in <code>2.7 ms</code> of tiling GPU time.</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/color.svg" width="40" height="40" alt=""></td>
<td><b>Zero-copy <code>UPCM</code> v1 weights &amp; <code>2.2 ms</code> warm <code>MTL4Archive</code> startup.</b> Every <code>Int4</code> tensor is <code>16 KiB</code> page-aligned in the container and bound via exact-sized <code>newBufferWithBytesNoCopy</code> slices at <code>offset = 0</code> (preventing residency inflation and <code>MTLTensorBufferAttachments</code> offset doubling). All 34 MSL 4.1 PSOs are harvested via <code>MTL4PipelineDataSetSerializer</code> into a backup-excluded <code>MTL4Archive</code>, cutting startup from <code>258.9 ms</code> to <b><code>2.2–3.2 ms</code></b>.</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/proof.svg" width="40" height="40" alt=""></td>
<td><b>Verified on real silicon before every push.</b> Every milestone ships a single Swift 6 <code>Release</code> config with <code>-Werror</code> and <code>SWIFT_STRICT_MEMORY_SAFETY = YES</code>, offline <code>metal -std=metal4.1 -Werror</code> across all 4 shaders, cross-platform <code>UpcelloiOS</code> arm64 builds, <code>MTL_DEBUG_LAYER=1</code> validation sweeps, and zero hidden debug hooks or private APIs.</td>
</tr>
</table>

---

## Development status

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/roadmap-narrow.svg">
  <img src="docs/readme/roadmap.svg" width="100%" alt="Development status across Milestones M0 through M6: M0 Foundation, M1 Model Packer, M2 Metal 4.1 Engine, and M3 Core and CLI/MCP are DONE; M4 macOS Studio is NEXT; M5 iOS/iPadOS Pocket Studio and M6 v1.0 Launch are PLANNED.">
</picture>

- **Working today (`M0–M3`):** Offline Python packer (`tools/model-packer/`), all 3 verified `.upcello` containers live on [`PowerBeef02/Upcello-Models`](https://huggingface.co/PowerBeef02/Upcello-Models), complete Metal 4.1 DiT + FLUX.1 VAE + K7 tiling engine (`Packages/UpcelloRuntime`), `UpcelloPolicies` + `UpcelloCore` (ProRAW/DNG, Display P3/16-bit/HDR Gain Map, parallel multi-slab PNG encoder, resumable SHA-256 `ModelStore`, SwiftData history), `UpcelloDesktopCore` (exclusive `flock` GPU lease, `BatchQueueCoordinator`, `FolderWatcher`), and the `upcello` CLI & stdio MCP server (`upscale`, `preview`, `batch`, `models`, `capabilities`, `completions`, `mcp`, `bench`, `doctor`, `smoke`, `verify-upcm`).
- **In progress next (`M4–M6`):** 120 Hz macOS 27 Darkroom Studio app with zero-copy `CAMetalLayer` wipe/loupe (`M4`); iOS/iPadOS 27 Pocket Studio with `BGContinuedProcessingTask` `.gpu` and physical iPhone 17 Pro 8K soak testing (`M5`); signed DMG/CLI `.pkg` & App Store conformance (`M6`). → [Full Roadmap](docs/ROADMAP.md)

---

## Build from source

### Hardware floor

Upcello intentionally targets **Apple Silicon M5 / A19 Pro (`MTLGPUFamilyApple10`)** and **macOS 27 / iOS 27** as its strict hardware floor so the runtime compiles directly for Metal 4.1 and per-core GPU Neural Accelerators without legacy fallback shaders.

| Platform | Minimum OS | Hardware Floor | Default Model Tier |
| --- | --- | --- | --- |
| **Mac** (`upcello` CLI · `Upcello.app` in M4) | macOS 27.0+ | Apple Silicon **M5 or newer** (`Apple10+`), **16 GB+** unified memory | **Studio (`W8A8`, `4.20 GB`)** · optional **Reference (`BF16`, `8.13 GB`)** |
| **iPhone** (`UpcelloiOS` in M5) | iOS 27.0+ | **A19 Pro or newer** (`Apple10+`), **12 GB+** memory (iPhone 17 Pro / Pro Max / Air or newer) | **Compact (`FWHT-W4A8 / W8A8`, `3.05 GB`)** |
| **iPad** (`UpcelloiOS` in M5) | iPadOS 27.0+ | **M5 or newer** (`Apple10+`), **12 GB+** memory (M5 iPad Pro or newer) | **Compact (`3.05 GB`)** on 12 GB · **Studio (`4.20 GB`)** on 16 GB+ |

### Build & run the CLI today

You need **Xcode 27.2+** (with the Metal 4.1 Toolchain component) and **`xcodegen`** on an Apple Silicon M5/M6 Mac running macOS 27:

```sh
git clone https://github.com/PowerBeef/Upcello.git
cd Upcello
./scripts/dev.sh check          # XcodeGen + 4 MSL 4.1 shaders (-Werror) + Release macOS/iOS builds + tests + GPU smoke
```

Install a verified `.upcello` container directly from [`PowerBeef02/Upcello-Models`](https://huggingface.co/PowerBeef02/Upcello-Models) with resumable downloads and streaming SHA-256 verification (or pack locally with [`tools/model-packer/`](tools/model-packer/README.md)), then upscale, preview, batch, or connect via MCP:

```sh
./build/DerivedData/Build/Products/Release/upcello doctor
./build/DerivedData/Build/Products/Release/upcello models install studio
./build/DerivedData/Build/Products/Release/upcello preview input.png -o preview.png --crop 100,20 --scale 4 --creativity 6
./build/DerivedData/Build/Products/Release/upcello upscale input.png -o output_4x.png --scale 4 --creativity 4 --strip-gps
./build/DerivedData/Build/Products/Release/upcello batch ./photos --out-dir ./upscaled --scale 2 --ndjson
./build/DerivedData/Build/Products/Release/upcello mcp --allow-dir ~/Pictures/Upcello
```

Documentation: [Architecture](docs/ARCHITECTURE.md) · [Model & Math Spec](docs/MODEL_SPEC.md) · [Runtime Engine](docs/RUNTIME_ENGINE.md) · [Design System](docs/DESIGN_SYSTEM.md) · [Benchmarks](benchmarks/HISTORY.md) · [Roadmap](docs/ROADMAP.md) · [Agent Playbook](AGENTS.md)

---

## Attributions and licenses

Upcello is licensed under the **[Apache License 2.0](LICENSE)** (see [NOTICE](NOTICE)). Third-party models retain their own upstream licenses:

- **Super-resolution transformer & pipeline math:** [`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) (MIT License)
- **Autoencoder VAE:** [`black-forest-labs/FLUX.1-schnell`](https://huggingface.co/black-forest-labs/FLUX.1-schnell) (Apache License 2.0)
- **Pre-packed `UPCM` v1 model containers:** [`PowerBeef02/Upcello-Models`](https://huggingface.co/PowerBeef02/Upcello-Models)

<br>

<div align="center">
<img src="docs/readme/icon.svg" width="56" alt="Upcello satin prism U emblem">
<br>
<sub>Upcello · private AI image super-resolution for Apple Silicon · part of the <a href="https://github.com/PowerBeef/Vocello">Vocello</a> &amp; <a href="https://github.com/PowerBeef/Agello">Agello</a> family</sub>
</div>
