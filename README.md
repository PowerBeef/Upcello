<div align="center">

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/hero-narrow.svg">
  <img src="docs/readme/hero.svg" width="100%" alt="Upcello: private AI image super-resolution, built natively for Apple Silicon. Upscale photographs and artwork 1x, 2x, or 4x right on your Mac, iPhone, and iPad with Kandinsky-ImageSR-2.0 and a ground-up Metal 4.1 runtime. macOS 1.0 Signed & Notarized.">
</picture>

<br>

**[What it is](#what-is-upcello)** &nbsp;·&nbsp; **[Quality Proof](#upstream-quality-proof)** &nbsp;·&nbsp; **[Benchmarks](#engineering-and-benchmarks)** &nbsp;·&nbsp; **[Roadmap](#development-status)** &nbsp;·&nbsp; **[Install & Build](#install-and-build)**

</div>

---

## What is Upcello?

Upcello is a private AI image super-resolution studio built natively for **macOS 27**, **iOS 27**, and **iPadOS 27** — part of the local-first **`-ello`** Apple Silicon AI family alongside [Vocello](https://github.com/PowerBeef/Vocello) (Audio) and [Agello](https://github.com/PowerBeef/Agello) (Language).

It runs [`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) (a deterministic, single-step Rectified Flow transformer) paired with the [`FLUX.1-schnell`](https://huggingface.co/black-forest-labs/FLUX.1-schnell) VAE through a custom Swift 6 and **Metal 4.1 (`MTLLanguageVersion4_1`)** inference engine written from the ground up for Apple Silicon's per-core GPU Neural Accelerators.

There is no account, no cloud upload, no credit meter, and no Python at runtime. Your photographs stay on your own device from decode to export.

<img src="docs/images/m6-4x-before-after.png" width="100%" alt="Real Apple M6 Metal 4.1 super-resolution comparison: left shows a 4x bicubic input from a 400x300 architectural night crop; right shows Upcello Metal 4.1 Studio W8A8 output at 1600x1200 across 4 seamless Hann-blended tiles with crisp glass mullions and zero seams.">
<p align="center"><sub><b>Real Apple M6 output (<code>upcello upscale --scale 4 --creativity 4</code>)</b> · <code>400×300 → 1600×1200</code> · 4 seamless Hann-blended tiles · <code>Studio W8A8</code></sub></p>

> [!TIP]
> **macOS `1.0.0` Ready — Developer ID Signed & Apple Notarized (App + Bundled CLI + MCP); iOS/iPadOS 27 Next.**
> **Upcello `1.0.0` for macOS 27** (`Upcello.app` + embedded `upcello` CLI & stdio MCP server, plus the standalone CLI DMG) is Developer ID signed, hardened-runtime sealed, Apple notarized, and stapled for offline Gatekeeper approval. It ships the 120 Hz Metal darkroom viewport (Split-Curtain Wipe, 1:1/200%/400% loupe, Tile Grid, draggable 1-Tile Preview Crop, adaptive `GatedGlass` dock), Batch Queue + live Watch Folder, SwiftData History, a fast 4-stream resumable Model Manager over [`PowerBeef02/Upcello-Models`](https://huggingface.co/PowerBeef02/Upcello-Models), and automated macOS XCUITests. The iOS/iPadOS 27 Pocket Studio (`M5`) follows next.

---

## What it does

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/modes-narrow.svg">
  <img src="docs/readme/modes.svg" width="100%" alt="Three scales and a Creativity dial, one deterministic 1-step model: x1 Enhance for native-resolution restoration, x2 Upscale from 512x512 crops, x4 Upscale up to 8192x8192 from 256x256 crops, and Creativity 0 to 8 across 26 pre-baked timesteps.">
</picture>

- **True 1-Step Super-Resolution (`×1`, `×2`, `×4`).** No prompt engineering, no random seeds, and no multi-step denoising sliders. Choose `×1` native enhancement, `×2` upscaling, or `×4` upscaling (up to `8192 × 8192`) and dial **Creativity** from **`0` (Faithful)** through **`4` (Balanced)** to **`8` (Reimagined)** across the model's 26 pre-baked timesteps.
- **Color-Accurate Photographic Pipeline.** Preserves source ICC color profiles (Display P3, sRGB, Adobe RGB), 16-bit PNG/TIFF output depth, alpha transparency, upright EXIF orientation & EXIF/IPTC/TIFF metadata, and **ISO 21496-1 / HDR Gain Maps** (GPU bicubic-upscaled and re-attached on export).
- **One Engine Across Mac, Terminal, AI Agents, and Upcoming iOS.** `Upcello.app`, the `upcello` CLI, and the sandboxed `upcello mcp` stdio server share the exact same Swift 6 `UpcelloInferenceEngine` actor, exclusive `flock` GPU lease, and zero-copy `.upcello` (`UPCM` v1) containers.

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/features-narrow.svg">
  <img src="docs/readme/features.svg" width="100%" alt="Eight capability cards labeled LIVE (Metal 4.1 engine, 8K Hann tiling, Color & HDR I/O, upcello CLI, Batch & MCP, 120 Hz Darkroom), M5 (iOS 27 Studio), and ALWAYS (100% local-first privacy).">
</picture>

---

## Upstream quality proof

Most tools trying to run `Kandinsky-ImageSR-2.0` + `FLUX.1` VAE struggle even on 24 GB desktop GPUs. To make Upcello's speed on a `16 GiB` Apple M6 independently verifiable — not a "trust us" claim — Upcello ships an open-source **Image Quality & Upstream Parity Harness** (`./scripts/quality_eval.sh`) that compares every Metal 4.1 tier pixel-for-pixel against the upstream PyTorch BF16 reference oracle:

<img src="docs/images/quality-proof-m6-1.0.png" width="100%" alt="Upcello v1.0.0 Upstream Parity Proof Sheet: 4x Bicubic input vs PyTorch BF16 golden oracle vs Upcello Compact (36.14 dB, 0.987 MS-SSIM), Studio (43.90 dB, 0.997 MS-SSIM, 0.566 Delta E 2000), and Reference (48.15 dB, 0.999 MS-SSIM, 0.424 Delta E 2000) with 2x zoom crops and 10x error maps.">
<p align="center"><sub><b>Reproducible Upstream Parity Proof (<code>./scripts/quality_eval.sh oracle</code>)</b> · Studio W8A8 hits <b><code>43.90 dB</code> PSNR</b>, <b><code>0.9973</code> MS-SSIM</b>, and <b><code>0.566</code> mean ΔE₀₀</b> (below human JND) in <b><code>4.54 s</code></b> on Apple M6. → <a href="benchmarks/QUALITY_REPORT.md">Full Quality Report</a></sub></p>

| Candidate vs. Upstream PyTorch BF16 Oracle | Disk Size | Heap | Single-Tile GPU | RGB PSNR | SSIM | MS-SSIM | Mean ΔE₀₀ | Pixels `< 2.0` ΔE₀₀ | Detail Gain vs. Bicubic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Keys Bicubic (`a = −0.75`)** | — | — | — | `25.02 dB` | `0.75051` | `0.85613` | `3.626` | `48.1%` | `1.00×` |
| **Upcello Compact (`FWHT-W4A8 / W8A8`)** | `3.05 GB` | `512 MiB` | `5.00 s` | **`36.14 dB`** | `0.96974` | `0.98660` | `1.133` | `85.4%` | `1.78×` |
| **Upcello Studio (`SmoothQuant W8A8`)** | `4.20 GB` | `768 MiB` | **`4.54 s`** | **`43.90 dB`** | **`0.99296`** | **`0.99732`** | **`0.566`** | **`97.5%`** | **`1.81×`** |
| **Upcello Reference (`Lossless BF16`)** | `8.13 GB` | `768 MiB` | `7.21 s` | **`48.15 dB`** | **`0.99597`** | **`0.99857`** | **`0.424`** | **`99.3%`** | `1.79×` |

---

## Engineering and benchmarks

Upcello is engineered directly against **Metal 4.1 (`MTL4CommandQueue`, `MTL4ArgumentTable`, `MTL4Archive`, `MTL4CounterHeap`, `MTLResidencySet`)** and **`MetalPerformancePrimitives`** (`mpp::tensor_ops::matmul2d` & `convolution2d`), with hardware per-kernel profiling (`upcello bench --profile --save-baseline --compare`) and `MTL_DEBUG_LAYER=1` (`0` validation errors).

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/performance-narrow.svg">
  <img src="docs/readme/performance.svg" width="100%" alt="Measured Apple M6 Metal 4.1 performance (v1.0.0 Release): 4.71 s mean (4.53 s best) per 1024x1024 full tile on Studio W8A8 (11.94 effective TFLOPS), 2.2 ms warm MTL4Archive PSO load, and 63.89 dB standalone Metal VAE Decoder PSNR with 0.000000 strip seam difference on the 512 MiB iOS heap.">
</picture>

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/tiers-by-model-narrow.svg">
  <img src="docs/readme/tiers-by-model.svg" width="100%" alt="Stacked bar chart of mean end-to-end 1024x1024 GPU latency on Apple M6 across all three UPCM v1 tiers in v1.0.0: Compact (3.05 GB, 512 MiB heap) 5.17 s, Studio (4.20 GB, 768 MiB heap) 4.71 s (4.53 s best), Reference (8.13 GB, 768 MiB heap) 7.20 s.">
</picture>

All numbers above are real-silicon Release measurements on an **Apple M6 (16 GB, `macOS 27.2.1`, `Xcode 27.2`)** captured directly on the signed `v1.0.0` binary; the SVG cards are regenerated deterministically from the same figures (`python3 scripts/generate_readme_art.py --check`). → [Benchmark ledger](benchmarks/HISTORY.md) · [Quality report](benchmarks/QUALITY_REPORT.md) · [Runtime specification](docs/RUNTIME_ENGINE.md)

<details>
<summary><b>Full v1.0.0 Apple M6 benchmark ledger &amp; MTL4CounterHeap kernel breakdown</b></summary>

<br>

Measured in Release (`-O`, `wholemodule`, `SWIFT_STRICT_MEMORY_SAFETY = YES`, `MTLLanguageVersion4_1`) via `upcello bench --warmup 1 --runs 2..3 --profile` on **Apple M6 (`16 GiB`, `macOS 27.2.1`)** across `56.279 TFLOPs` per `1024 × 1024` tile (`4.883T` VAE Enc + `40.924T` 50-Block DiT + `10.472T` VAE Dec):

| Tier (`UPCM` v1) | Disk Size | Activation Heap | VAE Enc | 50-Blk DiT | VAE Dec | Mean Total | Best Total | Eff. TFLOPS | PSNR vs. BF16 | MS-SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`kandinsky-sr2-compact`** | `3.05 GB` | `512 MiB` (Strip) | `998.0 ms` | `2,424.2 ms` | `1,750.7 ms` | **`5,172.9 ms`** | `5,100.5 ms` | `10.88` | `36.14 dB` | `0.98660` |
| **`kandinsky-sr2-studio`** | `4.20 GB` | `768 MiB` (Full) | `715.8 ms` | `2,291.5 ms` | `1,706.5 ms` | **`4,713.8 ms`** | **`4,527.7 ms`** | **`11.94`** | **`43.90 dB`** | **`0.99732`** |
| **`kandinsky-sr2-reference`** | `8.13 GB` | `768 MiB` (Full) | `772.6 ms` | `4,831.9 ms` | `1,597.0 ms` | **`7,201.4 ms`** | **`6,814.4 ms`** | `7.81` | **`48.15 dB`** | **`0.99857`** |

| Subsystem Verification (`MTL_DEBUG_LAYER=1` = `0` errors) | Measured Result |
| --- | --- |
| Direct-`MTLTensor` FlashAttention optimization (`v1.0.0`) | `dit.flash_attn`: `1,450 ms → 768 ms` (**2× faster**); Studio total **`−18.9%`** |
| Peak W8A8 Neural Accelerator matmul throughput (`MTL4CounterHeap`) | `dit.ff_in_w8_bf16`: **`27.40 TOPS`** · `dit.qkv_linear`: **`27.39 TOPS`** |
| Cold → Warm `MTL4Archive` PSO load (`34` MSL 4.1 PSOs) | `258.9 ms` → **`2.2–2.4 ms`** (**81× faster**; backup-excluded) |
| Standalone FLUX.1 VAE Decoder vs. PyTorch BF16 golden | **`63.89 dB` PSNR · `0.99981` SSIM** (`vae_dec_mid_attn cos = 0.999999`) |
| `768 MiB` full-res vs. `512 MiB` strip-tiled VAE diff | **`0.00000000` max diff (`100.00%` bit-exact)** across `z_lq` & `tile_rgb` |
| Native `MPPTensorOpsConvolution2d` (`512²×256` 3×3 BF16) | `15.99 ms` · **`19.34 TFLOPS`** |

</details>

---

## Under the hood

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/architecture-narrow.svg">
  <img src="docs/readme/architecture.svg" width="100%" alt="Ground-up Metal 4.1 inference architecture: ImageIO and K7 Keys Bicubic tile prep, K6 FLUX.1 BF16 VAE Encoder, K1 to K5 50-block DiT with 1-step flow, and K6 Strip-Tiled VAE Decoder plus K7 Periodic Hann ring over zero-copy UPCM v1 mmap, 512/768 MiB placement MTLHeap, and MTL4Archive PSO disk cache.">
</picture>

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/numbers-narrow.svg">
  <img src="docs/readme/numbers.svg" width="100%" alt="Upcello by the numbers: 56.3 TFLOPs per 1024x1024 tile, 2.2 ms warm PSO load, 512 MiB iOS activation heap with 0.000000 seam diff, minus 2.29 GB offline AdaLN pre-baking, 19.3 TFLOPS BF16 MPP Conv2D, and zero Python at runtime.">
</picture>

### Six hard systems problems solved in Upcello 1.0

<table>
<tr>
<td width="56" valign="top"><img src="docs/readme/icons/metal4.svg" width="40" height="40" alt=""></td>
<td><b>Native Apple10+ Neural Accelerator matmuls, direct-tensor FlashAttention &amp; Conv2D.</b> Unscaled <code>int8_t × int8_t → int32_t</code> reaches <b><code>27.40 TOPS</code></b> on live Apple M6 silicon and <code>FWHT-128</code> rotated <code>int8_t × int4b_format → int32_t</code> reaches <code>26.0 TOPS</code>. Direct <code>MTLTensor</code> slicing inside <code>dit_flash_attention_d128</code> and <code>vae_mid_flash_attention_d512</code> cuts DiT attention in half, while FLUX.1 VAE 3×3 convolutions run natively through <code>MPPTensorOpsConvolution2d</code> at <b>19.34 TFLOPS BF16</b>.</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/prebake.svg" width="40" height="40" alt=""></td>
<td><b>Bit-exact <code>−2.29 GB</code> offline AdaLN &amp; cross-attention pre-baking.</b> Upstream <code>Kandinsky-ImageSR-2.0</code> carries 596M FP32 modulation parameters (including 788 MB of dead zero-text cross-attention weights) across 26 fixed timesteps. Pre-evaluating all 50 visual blocks offline collapses <code>2.38 GB</code> into a <code>93.7 MB</code> FP32 lookup table with <code>0.000000</code> error, while pruning dead VAE encoder <code>logvar</code> channels <code>16..31</code>.</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/heap.svg" width="40" height="40" alt=""></td>
<td><b>Bit-exact <code>512 MiB</code> iOS activation heap with <code>0.000000</code> seam error.</b> FLUX.1 VAE's <code>1024² × 256</code> stage normally peaks at <code>1,280 MiB</code>. Upcello aliases the entire DiT and VAE inside a single <code>512 MiB</code> placement <code>MTLHeap</code> using deterministic two-stage parallel Chan's GroupNorm and a 3-pass fixed-height strip-tiled <code>up_blocks.2.up + up_blocks.3.res0</code> pass that matches the <code>768 MiB</code> full-res Mac heap to <code>0.00000000</code> max diff across all 3.15M output floats.</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/tiling.svg" width="40" height="40" alt=""></td>
<td><b>Zero-seam 8K tiling in a bounded <code>≤ 128 MiB</code> ring buffer.</b> GPU Keys Bicubic (<code>a = −0.75</code>, <code>align_corners = false</code>) feeds the VAE in place with zero redundant 12 MiB host copies, and boundary-aware periodic Hann weights accumulate into a modulo-1024 row-streaming FP32 ring (<code>25 MiB</code> at 1600 px, <code>128 MiB</code> ceiling even at <code>8192 × 8192</code>).</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/color.svg" width="40" height="40" alt=""></td>
<td><b>Zero-copy <code>UPCM</code> v1 weights, 4-stream downloads &amp; <code>2.2 ms</code> warm <code>MTL4Archive</code> startup.</b> Every <code>Int4</code> tensor is <code>16 KiB</code> page-aligned in the container and bound via exact-sized <code>newBufferWithBytesNoCopy</code> slices at <code>offset = 0</code>. The in-app and CLI <code>ModelStore</code> downloads models over 4 parallel HTTP Range streams with crash-safe resume, live ETA, and streaming SHA-256 verification; all 34 MSL 4.1 PSOs load from a backup-excluded <code>MTL4Archive</code> in <b><code>2.2–2.4 ms</code></b>.</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/proof.svg" width="40" height="40" alt=""></td>
<td><b>Hardware-profiled, XCUITest-verified &amp; Apple notarized.</b> Ships from a single Swift 6 <code>Release</code> config with <code>-Werror</code> and <code>SWIFT_STRICT_MEMORY_SAFETY = YES</code>, offline <code>metal -std=metal4.1 -Werror</code>, <code>MTL4CounterHeap</code> regression baselines, automated macOS XCUITests, zero hidden debug hooks or private APIs, and full Developer ID signing + Apple Notarization.</td>
</tr>
</table>

---

## Development status

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/roadmap-narrow.svg">
  <img src="docs/readme/roadmap.svg" width="100%" alt="Release roadmap: M0 Foundation, M1 Model Packer, M2 Metal 4.1 Engine, M3 Core and CLI/MCP, M4 macOS Studio, and v1.0 macOS Ship (Signed and Notarized App + CLI) are DONE/LIVE; M5 iOS/iPadOS Pocket Studio is NEXT.">
</picture>

- **Shipped (`macOS 1.0.0`):** Developer ID signed, Apple notarized & stapled `Upcello.app` (with embedded `upcello` CLI & MCP server), standalone `Upcello CLI` DMG, all 3 verified `.upcello` containers on [`PowerBeef02/Upcello-Models`](https://huggingface.co/PowerBeef02/Upcello-Models), `MTL4CounterHeap` telemetry & regression bench harness, open-source Upstream Quality Proof harness, 4-stream resumable Model Manager, categorized `-ello` Settings, and automated macOS XCUITests.
- **Next (`M5` iOS / iPadOS 27):** iPhone 17 Pro / M5 iPad Pro Pocket Studio with `BGContinuedProcessingTask` `.gpu`, Share Extension, AppIntents, physical-device 8K soak testing, and App Store conformance. → [Full Roadmap](docs/ROADMAP.md)

---

## Install and build

### Hardware floor

Upcello intentionally targets **Apple Silicon M5 / A19 Pro (`MTLGPUFamilyApple10`)** and **macOS 27 / iOS 27** as its strict hardware floor so the runtime compiles directly for Metal 4.1 and per-core GPU Neural Accelerators without legacy fallback shaders.

| Platform | Minimum OS | Hardware Floor | Default Model Tier |
| --- | --- | --- | --- |
| **Mac** (`Upcello.app` · `upcello` CLI/MCP) | macOS 27.0+ | Apple Silicon **M5 or newer** (`Apple10+`), **16 GB+** unified memory | **Studio (`W8A8`, `4.20 GB`)** · optional **Reference (`BF16`, `8.13 GB`)** |
| **iPhone** (`UpcelloiOS`, M5 next) | iOS 27.0+ | **A19 Pro or newer** (`Apple10+`), **12 GB+** memory (iPhone 17 Pro / Pro Max / Air or newer) | **Compact (`FWHT-W4A8 / W8A8`, `3.05 GB`)** |
| **iPad** (`UpcelloiOS`, M5 next) | iPadOS 27.0+ | **M5 or newer** (`Apple10+`), **12 GB+** memory (M5 iPad Pro or newer) | **Compact (`3.05 GB`)** on 12 GB · **Studio (`4.20 GB`)** on 16 GB+ |

### Install macOS `1.0.0` (App + CLI + MCP)

1. Open **`Upcello-1.0.0-macos27.dmg`** and drag **Upcello.app** into `/Applications`.
2. Launch **Upcello**, open **Settings → Models & Storage**, and click **Download Studio (`4.20 GB`)** (4-stream resumable download with streaming SHA-256 verification).
3. To enable the `upcello` CLI & MCP server from inside the app, open **Settings → CLI & MCP** and click **Install CLI** (or install headless from **`Upcello-1.0.0-macos27-cli.dmg`** via `./install.sh`).

### Build & verify from source

Requires **Xcode 27.2+** (with the Metal 4.1 Toolchain component) and **`xcodegen`** on an Apple Silicon M5/M6 Mac running macOS 27:

```sh
git clone https://github.com/PowerBeef/Upcello.git
cd Upcello
./scripts/dev.sh check          # XcodeGen + 4 MSL 4.1 shaders (-Werror) + Release macOS/iOS builds + tests + GPU smoke
./scripts/release_macos.sh      # Build, Developer ID sign, Apple notarize & staple macOS App + CLI DMGs
```

Run upscaling, hardware GPU profiling, quality verification, or MCP from the terminal:

```sh
upcello doctor
upcello models install studio
upcello preview input.png -o preview.png --crop 100,20 --scale 4 --creativity 6
upcello upscale input.png -o output_4x.png --scale 4 --creativity 4 --strip-gps
upcello batch ./photos --out-dir ./upscaled --scale 2 --ndjson
upcello bench --model studio --profile --compare benchmarks/baselines/m6-studio-1.0.json
./scripts/quality_eval.sh pair input.png output_4x.png --scale 4
upcello mcp --allow-dir ~/Pictures
```

Documentation: [Architecture](docs/ARCHITECTURE.md) · [Model & Math Spec](docs/MODEL_SPEC.md) · [Runtime Engine](docs/RUNTIME_ENGINE.md) · [Design System](docs/DESIGN_SYSTEM.md) · [Benchmarks](benchmarks/HISTORY.md) · [Quality Report](benchmarks/QUALITY_REPORT.md) · [Roadmap](docs/ROADMAP.md) · [Agent Playbook](AGENTS.md)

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
