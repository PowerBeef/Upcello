<div align="center">

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/hero-narrow.svg">
  <img src="docs/readme/hero.svg" width="100%" alt="Upcello: private AI super-resolution, built natively for Apple Silicon. Turn low-res photos, crops, and illustrations into crisp 1x, 2x, or 4x images up to 8K right on your Mac with Metal 4.1. macOS 1.0 Signed and Notarized.">
</picture>

<br>

<a href="https://github.com/PowerBeef/Upcello/releases/download/v1.0.0/Upcello-1.0.0-macos27.dmg"><img src="docs/readme/download-mac.svg" width="248" height="56" alt="Download Upcello 1.0.0 for macOS 27 or newer"></a>
&nbsp;&nbsp;
<a href="https://github.com/PowerBeef/Upcello/releases/download/v1.0.0/Upcello-1.0.0-macos27-cli.dmg"><img src="docs/readme/install-cli.svg" width="248" height="56" alt="Install the upcello 1.0.0 CLI and MCP server for macOS 27 or newer"></a>

<br><br>

**[Live demo](#what-is-upcello)** &nbsp;·&nbsp; **[Samples](#see-it-in-action)** &nbsp;·&nbsp; **[What it does](#what-it-does)** &nbsp;·&nbsp; **[Performance](#how-it-performs)** &nbsp;·&nbsp; **[Install](#install-and-requirements)** &nbsp;·&nbsp; **[Under the hood](#under-the-hood)**

</div>

---

## What is Upcello?

Upcello is a private AI image super-resolution studio built natively for **Apple Silicon**. Drop in a soft crop, old photograph, or detailed illustration, choose **×1 Enhance**, **×2**, or **×4** (up to **8192 × 8192**), and get crisp, natural detail in seconds — right on your Mac.

Underneath sits [`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) and the [`FLUX.1-schnell`](https://huggingface.co/black-forest-labs/FLUX.1-schnell) VAE running through a ground-up Swift 6 and **Metal 4.1** engine built specifically for Apple Silicon's GPU Neural Accelerators. There is no account, no cloud upload, no credit meter, and no Python runtime. Upcello is part of the local-first **`-ello`** family alongside [Vocello](https://github.com/PowerBeef/Vocello) (Audio) and [Agello](https://github.com/PowerBeef/Agello) (Language).

<a href="https://github.com/PowerBeef/Upcello/releases/download/v1.0.0/Upcello-1.0.0-realtime-demo.mp4">
  <img src="docs/images/upcello-realtime-4x.webp" width="100%" alt="Unedited real-time screen recording of Upcello 1.0.0 running a 4x Studio W8A8 upscale on an Apple M6 16 GB Mac: two seamless 1024x1024 tiles complete in 9.77 seconds GPU time, followed by smooth Split-Curtain Wipe inspection across the kingfisher feathers.">
</a>
<p align="center"><sub><b>Unedited real-time capture (1× speed, zero cuts) on Apple M6 (16 GB)</b> · <code>384×256 → 1536×1024</code> (<code>×4</code>, Studio <code>W8A8</code>, 2 seamless Hann tiles) in <b><code>9.77 s</code> GPU</b> + live Split-Curtain Wipe · <a href="https://github.com/PowerBeef/Upcello/releases/download/v1.0.0/Upcello-1.0.0-realtime-demo.mp4">Watch full 60 fps MP4</a></sub></p>

---

## See it in action

Every sample below was upscaled **4×** (`384 × 256 → 1536 × 1024`) natively inside Upcello on a **16 GB Apple M6** using the default **Studio (`W8A8`)** model at **Creativity 4 (Balanced)** — zero post-processing, zero external sharpening.

### Editorial portrait — skin texture, hair & engraved brass

<img src="docs/images/sample-portrait-4x.png" width="100%" alt="Before and after 4x super-resolution of a master watchmaker editorial portrait with 2x zoom loupe insets showing natural skin pores, fine beard hairs, tweed weave, and engraved brass details.">
<p align="center"><sub><code>384×256 → 1536×1024</code> · Studio <code>W8A8</code> · <code>×4</code> · Creativity 4 · Natural pores, whiskers, tweed weave, and engraved brass without waxiness</sub></p>

### Wildlife macro — iridescent feathers & fine moss

<img src="docs/images/sample-wildlife-4x.png" width="100%" alt="Before and after 4x super-resolution of an iridescent Eurasian kingfisher macro photograph with 2x zoom loupe insets showing individual teal feather barbs and wet moss detail.">
<p align="center"><sub><code>384×256 → 1536×1024</code> · Studio <code>W8A8</code> · <code>×4</code> · Creativity 4 · Crisp feather barbs, micro-droplets, and clean optical bokeh with zero ringing</sub></p>

### Illustration & architecture — ink linework & gouache shading

<img src="docs/images/sample-illustration-4x.png" width="100%" alt="Before and after 4x super-resolution of a cliffside fjord observatory ink-and-gouache illustration with 2x zoom loupe insets showing sharp ink contours and painterly brushwork.">
<p align="center"><sub><code>384×256 → 1536×1024</code> · Studio <code>W8A8</code> · <code>×4</code> · Creativity 4 · Razor-sharp ink linework, warm illuminated windows, and preserved painterly texture</sub></p>

### Independently verifiable quality vs. upstream PyTorch BF16

Most tools attempting to run `Kandinsky-ImageSR-2.0` + `FLUX.1` VAE struggle even on 24 GB desktop GPUs. So you never have to take speed claims on faith, Upcello ships an open-source **Image Quality & Upstream Parity Harness** (`./scripts/quality_eval.sh`) that compares every Metal 4.1 model tier pixel-for-pixel against the upstream PyTorch BF16 reference oracle:

<img src="docs/images/quality-proof-m6-1.0.png" width="100%" alt="Upcello 1.0.0 Upstream Parity Proof Sheet comparing 4x Bicubic input, upstream PyTorch BF16 golden oracle, and Upcello Compact (36.14 dB), Studio (43.90 dB, 0.9973 MS-SSIM, 0.566 Delta E 2000), and Reference (48.15 dB) with 2x zoom crops and 10x amplified error maps.">
<p align="center"><sub><b>Reproducible Parity Proof (<code>./scripts/quality_eval.sh oracle</code>)</b> · Studio <code>W8A8</code> reaches <b><code>43.90 dB</code> PSNR</b>, <b><code>0.9973</code> MS-SSIM</b>, and <b><code>0.566</code> mean ΔE₀₀</b> (below human JND) in <b><code>4.54 s</code></b> on Apple M6 · <a href="benchmarks/QUALITY_REPORT.md">Read Full Quality Report</a></sub></p>

| Candidate vs. Upstream PyTorch BF16 Oracle | Disk Size | Activation Heap | Single-Tile GPU | RGB PSNR | MS-SSIM | Mean ΔE₀₀ | Pixels `< 2.0` ΔE₀₀ | Detail Gain vs. Bicubic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Keys Bicubic (`a = −0.75`)** | — | — | — | `25.02 dB` | `0.85613` | `3.626` | `48.1%` | `1.00×` |
| **Upcello Compact (`FWHT-W4A8 / W8A8`)** | `3.05 GB` | `512 MiB` | `5.00 s` | **`36.14 dB`** | `0.98660` | `1.133` | `85.4%` | `1.78×` |
| **Upcello Studio (`SmoothQuant W8A8`)** | `4.20 GB` | `768 MiB` | **`4.54 s`** | **`43.90 dB`** | **`0.99732`** | **`0.566`** | **`97.5%`** | **`1.81×`** |
| **Upcello Reference (`Lossless BF16`)** | `8.13 GB` | `768 MiB` | `7.21 s` | **`48.15 dB`** | **`0.99857`** | **`0.424`** | **`99.3%`** | `1.79×` |

---

## What it does

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/modes-narrow.svg">
  <img src="docs/readme/modes.svg" width="100%" alt="Three scales and a Creativity dial, one deterministic 1-step model: x1 Enhance, x2 Upscale, x4 Upscale up to 8192x8192, and Creativity 0 to 8 across 26 pre-baked timesteps.">
</picture>

- **One Deterministic Step — Zero Prompt Engineering.** Pick **×1 Enhance** for native restoration, **×2** for balanced enlargement, or **×4** up to **8K** (`8192 × 8192`), then slide **Creativity** from **`0` (Faithful)** through **`4` (Balanced)** to **`8` (Reimagined)** across the model's 26 pre-baked timesteps.
- **Color-Accurate Darkroom & HDR Pipeline.** A neutral darkroom stage (zero ambient tint behind active photographs) preserves source ICC profiles (Display P3, sRGB, Adobe RGB), 16-bit PNG/TIFF output depth, alpha transparency, upright EXIF orientation & metadata (with optional GPS stripping and IPTC disclosure), and **ISO 21496-1 / HDR Gain Maps**.
- **Built for Interactive Craft, Folders, Terminal & AI Agents.** Inspect pixels with Split-Curtain Wipe, instant A/B flicker (`\`), `1:1 / 200% / 400%` loupe, Hann Tile Grid (`G`), and draggable 1-Tile Preview Crop (`P`). Queue folders or set a live **Watch Folder**, or drive the exact same Metal 4.1 engine from the `upcello` CLI and sandboxed `upcello mcp` stdio server.

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/features-narrow.svg">
  <img src="docs/readme/features.svg" width="100%" alt="Eight capability cards: Metal 4.1 engine, 8K Hann tiling, Color & HDR I/O, upcello CLI, Batch & MCP, 120 Hz Darkroom, upcoming iOS 27 Studio, and 100% local-first privacy.">
</picture>

### Inside Upcello for Mac

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/screenshots/upcello-studio-loupe.png" width="100%" alt="Upcello Studio Darkroom at 200 percent zoom with Split-Curtain Wipe and Hann Tile Grid overlay inspecting a 4x upscaled editorial portrait.">
<br>
<sub><b>120 Hz Darkroom, 200% Loupe &amp; Tile Grid</b> — Compare pixels cleanly with Split-Curtain Wipe, A/B flicker, and adaptive <code>GatedGlass</code> that suspends blur while GPU tiles render.</sub>
</td>
<td width="50%" valign="top">
<img src="docs/screenshots/upcello-batch-watch.png" width="100%" alt="Upcello Batch Queue and Watch Folder screen supporting PNG, JPEG, HEIC, TIFF, and Apple ProRAW DNG files.">
<br>
<sub><b>Batch Queue &amp; Live Watch Folder</b> — Drop folders or point Upcello at a macOS watch folder to upscale PNG, JPEG, HEIC, TIFF, and Apple ProRAW / DNG files sequentially under one loaded model.</sub>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/screenshots/upcello-settings-overview.png" width="100%" alt="Upcello Settings overview showing Models & Storage, Export & Color, Privacy & Metadata, CLI & MCP, and Performance & Diagnostics.">
<br>
<sub><b>Clean Categorized Settings</b> — Manage models, 8/16-bit &amp; ICC/HDR color defaults, GPS/IPTC privacy, one-click CLI/MCP setup, and live hardware telemetry.</sub>
</td>
<td width="50%" valign="top">
<img src="docs/screenshots/upcello-settings-diagnostics.png" width="100%" alt="Upcello Performance & Diagnostics showing Apple M6 Metal 4.1 self-check TOPS and live MTL4CounterHeap per-kernel GPU bucket timings.">
<br>
<sub><b>Built-In Metal 4.1 Diagnostics &amp; Counter Heap</b> — Run a live bit-exact Neural Accelerator self-check and inspect per-kernel <code>MTL4CounterHeap</code> GPU timestamps directly inside the app.</sub>
</td>
</tr>
</table>

---

## How it performs

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/performance-narrow.svg">
  <img src="docs/readme/performance.svg" width="100%" alt="Measured Apple M6 Metal 4.1 performance in v1.0.0 Release: 4.71 s mean per 1024x1024 full tile on Studio W8A8 (11.94 effective TFLOPS), 2.2 ms warm MTL4Archive PSO load, and 63.89 dB standalone Metal VAE Decoder PSNR with 0.000000 strip seam diff on the 512 MiB heap.">
</picture>

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/tiers-by-model-narrow.svg">
  <img src="docs/readme/tiers-by-model.svg" width="100%" alt="Stacked bar chart of mean end-to-end 1024x1024 GPU latency on Apple M6 across all three UPCM v1 tiers in v1.0.0: Compact 5.17 s (36.14 dB), Studio 4.71 s (43.90 dB), Reference 7.20 s (48.15 dB).">
</picture>

A single `1024 × 1024` tile executes **56.28 TFLOPs** across FLUX.1 VAE Encode, 50 Kandinsky-ImageSR-2.0 DiT blocks, and FLUX.1 VAE Decode — finishing in **4.5–4.7 seconds** on a **16 GB Apple M6** (`Studio W8A8`) with **`2.2 ms`** warm shader startup from `MTL4Archive`. All figures are measured directly on the signed `v1.0.0` Release binary (`python3 scripts/generate_readme_art.py --check`). → [Benchmark ledger](benchmarks/HISTORY.md) · [Quality report](benchmarks/QUALITY_REPORT.md)

<details>
<summary><b>Full v1.0.0 Apple M6 benchmark ledger &amp; MTL4CounterHeap breakdown</b></summary>

<br>

Measured in Release (`-O`, `wholemodule`, `SWIFT_STRICT_MEMORY_SAFETY = YES`, `MTLLanguageVersion4_1`) via `upcello bench --warmup 1 --runs 2..3 --profile` on **Apple M6 (`16 GiB`, `macOS 27.2.1`, `Xcode 27.2`)** across `56.279 TFLOPs` per `1024 × 1024` tile (`4.883T` VAE Enc + `40.924T` 50-Block DiT + `10.472T` VAE Dec):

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

## Install and requirements

### Mac (`Upcello.app` + embedded CLI & MCP)

1. Download **[Upcello-1.0.0-macos27.dmg](https://github.com/PowerBeef/Upcello/releases/download/v1.0.0/Upcello-1.0.0-macos27.dmg)** (Developer ID signed, Apple notarized & stapled) and drag **Upcello.app** into `/Applications`.
2. Open **Settings → Models & Storage** and click **Download** on **Studio (`4.20 GB`)** — Upcello's 4-stream HTTP Range downloader supports pause/resume, live speed & ETA, streaming SHA-256 verification, and automatic iCloud/Time Machine backup exclusion.
3. Optional: open **Settings → CLI & MCP** and click **Install CLI** (or copy the ready-to-paste stdio MCP config for Claude Desktop, Cursor, or Antigravity).

<img src="docs/screenshots/upcello-settings-models.png" width="100%" alt="Upcello Models & Storage manager showing Compact (3.05 GB), Studio Recommended (4.2 GB), and Reference (8.13 GB) models with 4-stream resumable HTTP Range downloader, SHA-256 verification, and automatic iCloud backup exclusion.">
<p align="center"><sub><b>Built-in 4-Stream Model Manager</b> · Switch cleanly between Compact (<code>3.05 GB</code>), Studio (<code>4.20 GB</code>), and Reference (<code>8.13 GB</code>) hosted on <a href="https://huggingface.co/PowerBeef02/Upcello-Models">PowerBeef02/Upcello-Models</a></sub></p>

### Terminal CLI & MCP (Standalone or via App)

Prefer a headless install? Grab **[Upcello-1.0.0-macos27-cli.dmg](https://github.com/PowerBeef/Upcello/releases/download/v1.0.0/Upcello-1.0.0-macos27-cli.dmg)** and run `./install.sh`, then upscale, batch-process, profile, or expose Upcello to AI agents over stdio MCP:

```sh
upcello doctor
upcello models install studio
upcello preview photo.png -o preview.png --crop 100,20 --scale 4 --creativity 6
upcello upscale photo.png -o photo_4x.png --scale 4 --creativity 4 --strip-gps
upcello batch ./photos --out-dir ./upscaled --scale 2 --ndjson
upcello bench --model studio --profile --compare benchmarks/baselines/m6-studio-1.0.json
upcello mcp --allow-dir ~/Pictures
```

### iPhone & iPad (Next — Milestone M5)

The shared `512 MiB` strip-tiled Metal 4.1 engine and `Compact` (`3.05 GB`) model are already built and verified bit-exact; the dedicated iOS / iPadOS 27 Pocket Studio (`BGContinuedProcessingTask` `.gpu`, Share Extension, AppIntents, and App Store release) comes next. → [Full Roadmap](docs/ROADMAP.md)

### Hardware requirements

Upcello intentionally sets **Apple Silicon M5 / A19 Pro (`MTLGPUFamilyApple10`)** and **OS 27** as its strict hardware floor so every shader compiles directly for Metal 4.1 and per-core GPU Neural Accelerators with zero legacy fallback paths.

| Platform | Minimum OS | Hardware Floor | Default Model Tier |
| --- | --- | --- | --- |
| **Mac** (`Upcello.app` · `upcello` CLI/MCP) | macOS 27.0+ | Apple Silicon **M5 or newer** (`Apple10+`), **16 GB+** unified memory | **Studio (`W8A8`, `4.20 GB`)** · optional **Reference (`BF16`, `8.13 GB`)** |
| **iPhone** (`UpcelloiOS`, M5 next) | iOS 27.0+ | **A19 Pro or newer** (`Apple10+`), **12 GB+** memory (iPhone 17 Pro / Pro Max / Air or newer) | **Compact (`FWHT-W4A8 / W8A8`, `3.05 GB`)** |
| **iPad** (`UpcelloiOS`, M5 next) | iPadOS 27.0+ | **M5 or newer** (`Apple10+`), **12 GB+** memory (M5 iPad Pro or newer) | **Compact (`3.05 GB`)** on 12 GB · **Studio (`4.20 GB`)** on 16 GB+ |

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

<table>
<tr>
<td width="56" valign="top"><img src="docs/readme/icons/metal4.svg" width="40" height="40" alt=""></td>
<td><b>Native Apple10+ Neural Accelerator matmuls, direct-tensor FlashAttention &amp; Conv2D.</b> Unscaled <code>int8_t × int8_t → int32_t</code> reaches <b><code>27.40 TOPS</code></b> on live Apple M6 silicon and <code>FWHT-128</code> rotated <code>int8_t × int4b_format → int32_t</code> reaches <code>26.0 TOPS</code>. Direct <code>MTLTensor</code> slicing inside <code>dit_flash_attention_d128</code> cuts DiT attention in half, while FLUX.1 VAE 3×3 convolutions run natively through <code>MPPTensorOpsConvolution2d</code> at <b>19.34 TFLOPS BF16</b>.</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/prebake.svg" width="40" height="40" alt=""></td>
<td><b>Bit-exact <code>−2.29 GB</code> offline AdaLN &amp; cross-attention pre-baking.</b> Upstream <code>Kandinsky-ImageSR-2.0</code> carries 596M FP32 modulation parameters (including 788 MB of dead zero-text cross-attention weights) across 26 fixed timesteps. Pre-evaluating all 50 visual blocks offline collapses <code>2.38 GB</code> into a <code>93.7 MB</code> FP32 lookup table with <code>0.000000</code> error, while pruning dead VAE encoder <code>logvar</code> channels <code>16..31</code>.</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/heap.svg" width="40" height="40" alt=""></td>
<td><b>Bit-exact <code>512 MiB</code> iOS activation heap with <code>0.000000</code> seam error.</b> FLUX.1 VAE's <code>1024² × 256</code> stage normally peaks at <code>1,280 MiB</code>. Upcello aliases the entire DiT and VAE inside a single <code>512 MiB</code> placement <code>MTLHeap</code> using deterministic two-stage parallel Chan's GroupNorm and a 3-pass fixed-height strip-tiled decoder pass that matches the <code>768 MiB</code> Mac heap to <code>0.00000000</code> max diff across all 3.15M output floats.</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/tiling.svg" width="40" height="40" alt=""></td>
<td><b>Zero-seam 8K tiling in a bounded <code>≤ 128 MiB</code> ring buffer.</b> GPU Keys Bicubic (<code>a = −0.75</code>, <code>align_corners = false</code>) feeds the VAE in place with zero redundant host copies, and boundary-aware periodic Hann weights accumulate into a modulo-1024 row-streaming FP32 ring capped at <code>128 MiB</code> even at <code>8192 × 8192</code>.</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/color.svg" width="40" height="40" alt=""></td>
<td><b>Zero-copy <code>UPCM</code> v1 weights, 4-stream downloads &amp; <code>2.2 ms</code> warm <code>MTL4Archive</code> startup.</b> Every <code>Int4</code> tensor is <code>16 KiB</code> page-aligned in the container and bound via exact-sized <code>newBufferWithBytesNoCopy</code> slices at <code>offset = 0</code>; all 34 MSL 4.1 PSOs load from a backup-excluded <code>MTL4Archive</code> in <b><code>2.2–2.4 ms</code></b>.</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/proof.svg" width="40" height="40" alt=""></td>
<td><b>Hardware-profiled, XCUITest-verified &amp; Apple notarized.</b> Built from a single Swift 6 <code>Release</code> config with <code>-Werror</code> and <code>SWIFT_STRICT_MEMORY_SAFETY = YES</code>, offline <code>metal -std=metal4.1 -Werror</code>, <code>MTL4CounterHeap</code> regression baselines, automated macOS XCUITests, zero hidden debug hooks or private APIs, and Developer ID signing + Apple Notarization.</td>
</tr>
</table>

### Build from source

Requires **Xcode 27.2+** (with the Metal 4.1 Toolchain component) and **`xcodegen`** on an Apple Silicon M5/M6 Mac running macOS 27:

```sh
git clone https://github.com/PowerBeef/Upcello.git
cd Upcello
./scripts/dev.sh check          # XcodeGen + 4 MSL 4.1 shaders (-Werror) + Release builds + tests + GPU smoke
./scripts/release_macos.sh      # Build, Developer ID sign, Apple notarize & staple macOS App + CLI DMGs
```

Documentation: [Architecture](docs/ARCHITECTURE.md) · [Model & Math Spec](docs/MODEL_SPEC.md) · [Runtime Engine](docs/RUNTIME_ENGINE.md) · [Design System](docs/DESIGN_SYSTEM.md) · [Benchmarks](benchmarks/HISTORY.md) · [Quality Report](benchmarks/QUALITY_REPORT.md) · [Roadmap](docs/ROADMAP.md) · [Agent Playbook](AGENTS.md)

---

## License and acknowledgements

Upcello is licensed under the **[Apache License 2.0](LICENSE)** (see [NOTICE](NOTICE)). Third-party models retain their own upstream licenses:

- **Super-resolution transformer & pipeline math:** [`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) (MIT License)
- **Autoencoder VAE:** [`black-forest-labs/FLUX.1-schnell`](https://huggingface.co/black-forest-labs/FLUX.1-schnell) (Apache License 2.0)
- **Pre-packed `UPCM` v1 model containers:** [`PowerBeef02/Upcello-Models`](https://huggingface.co/PowerBeef02/Upcello-Models)

<br>

<div align="center">
<img src="docs/readme/icon.png" width="64" height="64" alt="Upcello sculpted satin U app icon">
<br>
<sub>Upcello · private AI super-resolution for Apple Silicon · part of the <a href="https://github.com/PowerBeef/Vocello">Vocello</a> &amp; <a href="https://github.com/PowerBeef/Agello">Agello</a> family</sub>
</div>
