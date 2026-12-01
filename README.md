<div align="center">

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/hero-narrow.svg">
  <img src="docs/readme/hero.svg" width="100%" alt="Upcello: private image super-resolution for your Mac, iPhone and iPad. Turn soft photos, tight crops and illustrations into crisp 1x, 2x or 4x images up to 8K, right on your own Apple Silicon. Three scales: x1 Enhance, x2 Upscale and x4 Upscale.">
</picture>

<br><br>

<a href="https://github.com/PowerBeef/Upcello/releases/download/v1.0.1/Upcello-1.0.1-macos27.dmg"><img src="docs/readme/download-mac.svg" height="56" alt="Download Upcello 1.0.1 for macOS 27 or newer"></a>&nbsp;&nbsp;<a href="https://github.com/PowerBeef/Upcello/releases/download/v1.0.1/Upcello-1.0.1-macos27-cli.dmg"><img src="docs/readme/install-cli.svg" height="56" alt="Install the upcello 1.0.1 command line and MCP server for macOS 27 or newer"></a>

<br>

**[What it does](#what-it-does)** · **[How it performs](#how-it-performs)** · **[Install](#install-and-requirements)** · **[Under the hood](#under-the-hood)**

</div>

## What is Upcello

Upcello is an image super-resolution studio for your Mac, iPhone and iPad. Drop in a soft photograph, a tight crop or an illustration, pick a scale, and Upcello rebuilds crisp, natural detail in seconds with [Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) and the [FLUX.1](https://huggingface.co/black-forest-labs/FLUX.1-schnell) autoencoder running on your own Apple Silicon.

There is no account, no credits and no cloud. Your photographs, RAW files, color profiles and exports stay on your device unless you share them. Upcello belongs to the local-first `-ello` family alongside [Vocello](https://github.com/PowerBeef/Vocello) for voice and [Agello](https://github.com/PowerBeef/Agello) for language.

<a href="https://github.com/PowerBeef/Upcello/releases/download/v1.0.0/Upcello-1.0.0-realtime-demo.mp4">
  <img src="docs/images/upcello-realtime-4x.webp" width="100%" alt="Unedited real-time capture of Upcello on a 16 GB Apple M6 Mac: a 384x256 kingfisher photograph upscales 4x to 1536x1024 across two seamless tiles in 9.77 seconds GPU time, followed by a live Split-Curtain Wipe across the feathers.">
</a>
<p align="center"><sub><b>Unedited 1× real-time capture on a 16 GB Apple M6</b> · <code>384×256</code> to <code>1536×1024</code> (<code>×4</code>, Studio <code>W8A8</code>, 2 tiles) in <code>9.77 s</code> GPU, followed by live Split-Curtain inspection · <a href="https://github.com/PowerBeef/Upcello/releases/download/v1.0.0/Upcello-1.0.0-realtime-demo.mp4">Watch full 60 fps MP4</a></sub></p>

## What it does

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/modes-narrow.svg">
  <img src="docs/readme/modes.svg" width="100%" alt="Three scales from one single-step model: x1 Enhance for native-resolution restoration, x2 Upscale for 4x the pixels, and x4 Upscale up to 8192x8192.">
</picture>

- **×1 Enhance.** Clean up JPEG blocks, mild lens softness and high-ISO grain at native size when you want a cleaner master without changing dimensions.
- **×2 Upscale.** Double width and height (`4×` total pixels) for portraits, product photography and web assets.
- **×4 Upscale.** Quadruple width and height (`16×` total pixels, up to `8192 × 8192`) for large prints, tight wildlife crops and detailed artwork.
- **Creativity 0 to 8.** Slide from `0` (Faithful) when small lettering and geometry must stay strict, through `4` (Balanced) for natural texture, up to `8` (Reimagined) when a tiny source needs richer fine detail. No text prompts or random seeds are needed.

Every sample below was upscaled `4×` (`384 × 256` to `1536 × 1024`) on a 16 GB Apple M6 using the default **Studio** model at **Creativity 4**, with no external sharpening or retouching:

<img src="docs/images/sample-portrait-4x.png" width="100%" alt="Before and after 4x super-resolution of a watchmaker portrait, with 2x loupe insets showing natural skin texture, beard hair, tweed weave and engraved brass.">
<p align="center"><sub><b>Portrait &amp; fine craft</b> · Natural skin pores, individual whiskers, tweed weave and engraved brass without plastic smoothing</sub></p>

<img src="docs/images/sample-wildlife-4x.png" width="100%" alt="Before and after 4x super-resolution of a Eurasian kingfisher macro photograph, with 2x loupe insets showing iridescent teal feather barbs and wet moss.">
<p align="center"><sub><b>Wildlife macro</b> · Crisp feather barbs, tiny water droplets and clean background bokeh with zero edge ringing</sub></p>

<img src="docs/images/sample-illustration-4x.png" width="100%" alt="Before and after 4x super-resolution of a cliffside observatory ink-and-gouache illustration, with 2x loupe insets showing sharp ink linework and painterly brushwork.">
<p align="center"><sub><b>Illustration &amp; linework</b> · Clean ink contours, warm window light and preserved gouache paper grain</sub></p>

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/features-narrow.svg">
  <img src="docs/readme/features.svg" width="100%" alt="Made for real darkroom workflows: Split-curtain wipe, Creativity 0 to 8, Color and HDR I/O, up to 8K output, Batch and watch folders, searchable History, CLI and MCP server, and notarized local-only privacy.">
</picture>

Upcello treats your photographs like a real darkroom should. The inspection canvas stays strictly color-neutral with zero ambient tint behind active images, preserves Display P3, sRGB and Adobe RGB ICC profiles, exports 8-bit or 16-bit PNG and TIFF alongside HEIC and JPEG, decodes Apple ProRAW and DNG files, and carries **ISO 21496-1 HDR Gain Maps** cleanly into the upscaled file. You can test a draggable `1024 × 1024` preview crop before committing to an 8K render, or drop whole folders into Batch and Watch Folder mode.

<table>
<tr>
<td width="50%"><img src="docs/screenshots/upcello-studio-loupe.png" alt="Upcello Studio at 200 percent zoom with Split-Curtain Wipe and Hann Tile Grid overlay inspecting a 4x upscaled portrait."></td>
<td width="50%"><img src="docs/screenshots/upcello-batch-watch.png" alt="Upcello Batch Queue and Watch Folder screen supporting PNG, JPEG, HEIC, TIFF and Apple ProRAW files."></td>
</tr>
<tr>
<td><img src="docs/screenshots/upcello-settings-overview.png" alt="Upcello Settings overview showing Models & Storage, Export & Color, Privacy & Metadata, CLI & MCP, Performance & Diagnostics, and Open-Source Licenses."></td>
<td><img src="docs/screenshots/upcello-settings-diagnostics.png" alt="Upcello Performance & Diagnostics showing Apple M6 Metal 4.1 self-check throughput and live MTL4CounterHeap kernel timings."></td>
</tr>
</table>

## How it performs

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/performance-narrow.svg">
  <img src="docs/readme/performance.svg" width="100%" alt="Upcello 1.0.1 on an Apple M6, 16 GB: 4.5 seconds to upscale a 1024x1024 tile (4.71 s mean on Studio W8A8), 12.9x faster than Python MPS on the same 4.6B model, and 43.9 dB fidelity vs the upstream BF16 oracle.">
</picture>

Running a 4.6-billion-parameter diffusion transformer alongside the FLUX.1 autoencoder (`4.0B` active parameters after offline AdaLN pre-baking) normally calls for a 24 GB desktop graphics card. On a 16 GB Mac, standard Python pipelines either shuttle weights back and forth from system memory or spill into SSD swap. Because Upcello runs a custom Metal 4.1 engine over zero-copy memory-mapped weights, the published **`v1.0.1`** release finishes a full `1024 × 1024` tile in **4.5 to 4.7 seconds** on a **16 GB Apple M6**, using a **5.0 GB** Metal working set (`0.83 GiB` dirty RSS) with zero swap (and the in-development `main` branch below pushes the exact same models down to **2.49 s** on M6 and **6.91 s best** on iPhone 17 Pro).

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/same-model-comparison-narrow.svg">
  <img src="docs/readme/same-model-comparison.svg" width="100%" alt="Same 4.6B Kandinsky-ImageSR-2.0 model across runtimes on Apple M6 16 GB: Upcello Studio 4.71 s (5.0 GB), Upcello Reference 7.20 s (9.0 GB), Block-Streaming PyTorch MPS 34.19 s, ComfyUI/Diffusers stage-offload 60.67 s, and resident Diffusers stalling in swap past 100 s.">
</picture>

Above is the exact same `Kandinsky-ImageSR-2.0` + `FLUX.1` VAE workload measured sequentially on the same 16 GB Apple M6. Unmodified upstream `kandinsky-image-sr` (`v1.1.1`) refuses to run on macOS (`requires BF16 CUDA autocast`); with the MPS `bfloat16` patch used by Mac ComfyUI and Diffusers wrappers, stage-offload mode averages **60.67 seconds** per tile (**12.9× slower** than Upcello Studio), while keeping the pipeline resident (`pipe.to("mps")`) exceeds 16 GB and stalls in swap past 100 seconds. For context, published ComfyUI benchmarks on a desktop 24 GB RTX 4090 report roughly 9.2 seconds for a `1024²` pass.

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/alternatives-comparison-narrow.svg">
  <img src="docs/readme/alternatives-comparison.svg" width="100%" alt="Upcello vs popular local super-resolution models on Apple M6 16 GB: comparing tile speed, memory, MS-SSIM, PSNR and CIEDE2000 color accuracy across Upcello Studio, Upcello Reference, Stable Diffusion x4 Upscaler, Swin2SR RealWorld x4, and Real-ESRGAN x4plus.">
</picture>

Compared against other local upscalers on the same 16 GB Mac, Upcello hits a sweet spot that used to require choosing between speed and realism. Multi-step `Stable Diffusion ×4` takes **11.12 seconds** (`2.4×` slower), shifts colors (`4.14 ΔE₀₀`), and crashes at `1024²` unless attention slicing is enabled. Lightweight `Real-ESRGAN ×4plus` (the default GAN inside Upscayl) finishes in `0.34 s`, yet scores lower on structural fidelity and color accuracy (`0.874` vs. `0.886` MS-SSIM) while leaving waxy skin and feather ringing. Non-generative `Swin2SR` (`1.39 s`) averages pixels safely like Lanczos (`+0.2 dB`) without reconstructing missing micro-texture.

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/tiers-by-model-narrow.svg">
  <img src="docs/readme/tiers-by-model.svg" width="100%" alt="Stage breakdown by Upcello model tier on Apple M6 and iPhone 17 Pro: Mac M6 Studio 4.71 s (43.90 dB), Reference 7.20 s (48.15 dB), and physical iPhone 17 Pro A19 Pro Studio 11.52 s mean / 10.89 s best (43.98 dB, 512 MiB strip).">
</picture>

On a physical **iPhone 17 Pro (`Apple A19 Pro`, 12 GB, iOS 27.2.1)** running the published **`v1.0.1`** engine with the full **Studio (`4.20 GB`, SmoothQuant `W8A8`)** container over Upcello's bit-exact `512 MiB` strip-tiled placement heap, a `1024 × 1024` tile finishes in **10.89 s best (`11.52 s` 3-run mean)** with just **614 MiB** peak dirty memory (`5.40 GiB` free headroom) and **3.76 ms** warm `MTL4Archive` shader startup. Quality matches upstream PyTorch `BF16` to **43.98 dB PSNR / 0.9973 MS-SSIM (`0.569` ΔE₀₀, `86.2%` below human 1.0 JND)** and desktop Mac M6 Studio to **44.83 dB PSNR (`0.467` ΔE₀₀)** with **0.0 max float error** between `512 MiB` strip and `768 MiB` full-res heaps, while a sustained 25-tile **4K (`4096 × 4096`)** soak completes in **338.6 s** (`nominal` to `fair` thermal, zero timeouts).

### In-development performance (`main` branch, upcoming `v1.1`)

> [!IMPORTANT]
> **In-development build notice:** The numbers in the table below are measured on the **unreleased `main` branch** (build from source, targeting upcoming `v1.1`), **not** the currently published **`v1.0.1`** DMG or TestFlight release shown in the charts above. All optimizations stay **100% compatible with existing `UPCM` v1 `.upcello` model containers** (no model re-download required).

| Device & Tier (`1024 × 1024` Tile) | Published `v1.0.1` (Mean / Best) | In-Dev `main` (Mean / Best) | Speedup vs `v1.0.1` | PSNR vs PyTorch BF16 | MS-SSIM | Mean ΔE₀₀ | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Apple M6 (16 GB)** · Studio `768 MiB` | `4,714` / `4,528 ms` | **`2,493` / `2,485 ms`** | **`1.89×`** (`-47.1%`) | **`44.26 dB`** (`+0.36 dB`) | `0.9974` | `0.567` | Phase 3 `main`, `22.6` eff. TFLOPS, `1.54 ms` host overhead |
| **Apple M6 (16 GB)** · Studio `512 MiB` strip | *(new in `main`)* | **`2,512` / `2,509 ms`** | **`1.88×`** | **`44.18 dB`** | `0.9974` | `0.571` | Phase 3 `main`, `+19 ms` vs `768 MiB`, `45.38 dB` vs `768M` |
| **Apple M6 (16 GB)** · Reference `768 MiB` (`BF16`) | `7,201` / `6,814 ms` | **`3,729` / `3,718 ms`** | **`1.93×`** (`-48.2%`) | **`48.53 dB`** (`+0.38 dB`) | `0.9986` | `0.414` | Phase 3 `main`, 100% lossless BF16 (faster than `v1.0.1` Studio) |
| **iPhone 17 Pro (`A19 Pro`, 12 GB)** · Studio `512 MiB` | `11,516` / `10,887 ms` | **`7,193` / `6,913 ms`** | **`1.60×`** (`-37.5%`) | **`44.77 dB`** (`+0.79 dB`) | `0.9976` | `0.543` | Phase 2 verified (`645 MiB` dirty RAM, 4K 25-tile soak `223.7 s` GPU / `-115 s`); Phase 3 on-device run pending |

What changed on `main` since `v1.0.1`: static-`K` wide DiT GEMMs, Studio-only Hybrid `INT8` SageAttention (`Q@K^T` `int8 × int8 -> int32`, lossless `BF16` `P@V`, `8.75 KiB` TG with zero inner threadgroup barriers), fused `QKV + RMSNorm + 3D RoPE` and `G=512` FFN, algebraically folded `2×2` VAE upsamplers (`5/9` fewer upsampler MACs), 8-SIMD-group Split-KV VAE FlashAttention, Studio-only asymmetric 255-level SiLU `INT8` `MPPTensorOpsConvolution2d` on `up1..3` (keeping `Reference`, `conv_in`, `conv_out`, and all encoder/upsampler layers 100% lossless `BF16`), 2-slot double-buffered Metal 4.1 command buffers, zero-copy GPU streaming PNG export (`-192 MiB` at 4K / `-768 MiB` at 8K), and active-band async tile checkpoints. Across all 4 oracle scenes (`arch`, `chart`, `road`, `text`), Phase 3 `main` Studio averages **`46.04 dB` PSNR** and **`0.437` mean ΔE₀₀** (`98.75% < 2.0`) against lossless `Reference`.

Every SVG chart above is generated deterministically from tracked `v1.0.1` silicon measurements (`python3 scripts/generate_readme_art.py --check`), and Upcello ships an open-source parity harness (`./scripts/quality_eval.sh`) so anyone can check its output pixel-for-pixel against the upstream PyTorch `BF16` oracle. → [Benchmark history](benchmarks/HISTORY.md) · [Quality report](benchmarks/QUALITY_REPORT.md)

<details>
<summary><b>Visual &amp; numerical parity proof vs. upstream PyTorch BF16</b></summary>

<br>

<img src="docs/images/quality-proof-m6-1.0.png" width="100%" alt="Upcello Upstream Parity Proof Sheet comparing 4x Bicubic input, Upcello Studio (43.90 dB, 0.9973 MS-SSIM, 0.566 Delta E 2000), Upcello Reference (48.15 dB), and upstream PyTorch BF16 golden oracle with pixel-accurate ROI zooms.">

In CIE colorimetry, a CIEDE2000 color difference below `1.0` is imperceptible to the human eye. Upcello's default **Studio (`W8A8`)** tier reaches **`0.566` mean ΔE₀₀** on Mac (`0.569` on iPhone 17 Pro, `97.5%` of pixels below `2.0`), **`0.9973` MS-SSIM**, and **`43.90 - 43.98 dB` PSNR** against the unquantized PyTorch `BF16` oracle, while **Reference (`BF16`)** reaches **`48.15 dB` PSNR** and **`0.424` mean ΔE₀₀**. Reproduce the full audit locally with `./scripts/quality_eval.sh oracle`.

</details>

## Install and requirements

**On a Mac.** [Download Upcello 1.0.1](https://github.com/PowerBeef/Upcello/releases/download/v1.0.1/Upcello-1.0.1-macos27.dmg), drag **Upcello** to **Applications** and open it. Then open **Settings > Models & Storage** and click **Download** next to **Studio (`4.20 GB`)**.

**In Terminal.** Open **Settings > CLI & MCP** inside the Mac app and click **Install CLI**, or install the signed standalone [command-line disk image](https://github.com/PowerBeef/Upcello/releases/download/v1.0.1/Upcello-1.0.1-macos27-cli.dmg). From a new Terminal window, verify your hardware, download the Studio model and upscale a photo:

```sh
upcello doctor
upcello models install studio
upcello upscale photo.png -o photo_4x.png --scale 4 --creativity 4
```

`upcello` shares the Mac app's installed models, compiled `MTL4Archive` shader cache and exclusive `EngineHostLease`, and supports `--json` and `--ndjson` for scripts. To connect Claude Code, Cursor or Antigravity to Upcello's sandboxed MCP server (use `~/.local/bin/upcello` if installed with `--prefix ~/.local`):

```sh
claude mcp add --scope user upcello -- /usr/local/bin/upcello mcp --allow-dir ~/Pictures
```

**On iPhone and iPad.** The native iOS and iPadOS 27 Pocket Studio (`UpcelloiOS`, Share Extension, Widgets & Live Activities, GPU background tasks, and bit-exact per-tile thermal checkpoints) is complete and verified on physical iPhone 17 Pro (`A19 Pro`), with TestFlight and App Store submission next. → [Roadmap](docs/ROADMAP.md) · [All releases](https://github.com/PowerBeef/Upcello/releases)

| Platform | Requirements | Models |
| --- | --- | --- |
| Mac | macOS 27.0 or newer, Apple Silicon M5 or newer (`Apple10+`), 16 GB of memory | **Studio (`4.20 GB`)** default; **Reference (`8.13 GB`)** optional |
| Command line & MCP | macOS 27.0 or newer, Apple Silicon M5 or newer (`Apple10+`), 16 GB of memory | Shared with the Mac app |
| iPhone & iPad *(TestFlight next)* | iOS / iPadOS 27.0 or newer, A19 Pro or M5 (`Apple10+`), 12 GB+ of memory | **Studio (`4.20 GB`)** default (`512 MiB` strip heap on 12 GB); **Reference (`8.13 GB`)** optional on 16 GB+ |

Models are never bundled inside the app download. Each `.upcello` container downloads once from [`PowerBeef02/Upcello-Models`](https://huggingface.co/PowerBeef02/Upcello-Models) over 4 parallel HTTP Range streams with pause/resume, SHA-256 verification, and automatic exclusion from iCloud and Time Machine backups.

<img src="docs/screenshots/upcello-settings-models.png" width="100%" alt="Upcello Settings, Models & Storage showing 2 of 2 models installed (Studio Recommended 4.20 GB and Reference 8.13 GB), SHA-256 verification and iCloud/Time Machine backup exclusion.">

> [!NOTE]
> Generative super-resolution reconstructs fine texture from the visual cues left in a low-resolution source. On tiny faces, dense small typography or scanned documents where strict literal fidelity matters most, slide **Creativity** down toward `0` (Faithful) and inspect a 1-Tile Preview (`P`) before exporting.

## Under the hood

Upcello runs a 50-block, 4.6-billion-parameter Rectified Flow transformer and the FLUX.1 autoencoder (`4.0B` active parameters post-bake) natively on Apple Silicon: Swift 6 with strict memory safety, custom Metal 4.1 (`MTLLanguageVersion4_1`) compute kernels, and tile blending with bounded memory. There is no Python, no local web server and no separate worker daemon.

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/architecture-narrow.svg">
  <img src="docs/readme/architecture.svg" width="100%" alt="How Upcello works: the Mac app, the iPhone and iPad app, and the upcello CLI/MCP server host the same engine in-process. EngineHostLease arbitrates cross-process GPU access on Mac while EngineStore drives UI telemetry; UpcelloInferenceEngine runs FLUX.1 VAE Encode, 50-Block Kandinsky DiT, and Strip-Tiled VAE Decode on Metal 4.1; tiles blend through a bounded Hann ring, ICC and HDR Gain Map preservation, parallel PNG encoding, and privacy checks before atomic export and History.">
</picture>

One engine serves every host. `EngineHostLease` coordinates exclusive GPU access across the Mac app, CLI and MCP server so two processes never fight over unified memory. Inside `UpcelloInferenceEngine`, each `1024 × 1024` tile encodes into a `128 × 128 × 16` latent, steps once through all 50 visual transformer blocks, decodes back to RGB, and streams row by row into a bounded Hann blend ring before color profiles, HDR Gain Maps and privacy rules are applied. → [Architecture](docs/ARCHITECTURE.md) · [Model & Math Spec](docs/MODEL_SPEC.md) · [Runtime Engine](docs/RUNTIME_ENGINE.md)

<picture>
  <source media="(max-width: 700px)" srcset="docs/readme/numbers-narrow.svg">
  <img src="docs/readme/numbers.svg" width="100%" alt="Upcello by the numbers: 4.6B parameters, 56.3T FLOPs per 1024x1024 tile, 512 MiB mobile placement heap with 0.000000 seam difference, 2.4 ms warm shader startup (36 Metal 4.1 kernels cached), Swift 6 strict memory safety, and zero lines of Python at runtime.">
</picture>

<table>
<tr>
<td width="56" valign="top"><img src="docs/readme/icons/metal4.svg" width="40" height="40" alt=""></td>
<td><b>Written directly for Apple10+ GPU Neural Accelerators.</b> Custom Metal 4.1 kernels drive unscaled SmoothQuant <code>int8 × int8</code> matmuls at <code>27.40 TOPS</code>, lossless <code>BF16</code> matmuls, native <code>MPPTensorOpsConvolution2d</code> 3×3 convolutions at <code>19.34 TFLOPS BF16</code>, and direct-tensor <code>Bk=64</code> FlashAttention that cut DiT attention time in half.</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/prebake.svg" width="40" height="40" alt=""></td>
<td><b><code>2.29 GB</code> trimmed offline with zero math loss.</b> Unbaked <code>Kandinsky-ImageSR-2.0</code> carries 596M FP32 modulation parameters (including 788 MB of unused zero-text cross-attention weights) across 26 fixed timesteps. Evaluating all 50 blocks offline collapses <code>2.38 GB</code> into a <code>93.7 MB</code> lookup table with <code>0.000000</code> error, and prunes unused VAE encoder <code>logvar</code> channels.</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/heap.svg" width="40" height="40" alt=""></td>
<td><b><code>512 MiB</code> placement heap for mobile silicon.</b> Decoding a <code>1024²</code> FLUX.1 VAE tile normally peaks at <code>1,280 MiB</code>. Upcello aliases both DiT and VAE buffers inside one <code>512 MiB</code> placement <code>MTLHeap</code> (peaking at <code>496 MiB</code>) using parallel Chan's GroupNorm and strip-tiled kernels (<code>0.00000000</code> bit-exact vs <code>768 MiB</code> on <code>v1.0.1</code> and lossless <code>Reference</code> BF16; zero-recompute group-64 INT8 strip caching at <code>45.38 - 46.05 dB</code> vs <code>768 MiB</code> on <code>main</code> Studio).</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/tiling.svg" width="40" height="40" alt=""></td>
<td><b>Seamless 8K tiling in a bounded <code>≤ 128 MiB</code> ring.</b> GPU Keys Bicubic (<code>a = −0.75</code>) prepares tiles directly in device memory, and boundary-aware periodic Hann weights accumulate into a row-streaming FP32 ring buffer that stays under <code>128 MiB</code> even at <code>8192 × 8192</code>, paired with an multi-slab parallel deflate PNG encoder.</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/color.svg" width="40" height="40" alt=""></td>
<td><b>Zero-copy <code>UPCM</code> v1 containers and <code>2.4 ms</code> warm startup.</b> Every region and DiT block slab in a <code>.upcello</code> file is <code>16 KiB</code> page-aligned (<code>128 B</code> per tensor) for zero-copy <code>mmap</code> binding into Metal residency sets, and all 36 engine Metal 4.1 pipeline states cache into a backup-excluded <code>MTL4Archive</code> that loads in <code>2.4 ms</code> (`>100×` faster than cold compile).</td>
</tr>
<tr>
<td valign="top"><img src="docs/readme/icons/proof.svg" width="40" height="40" alt=""></td>
<td><b>Hardware-profiled, UI-tested and Apple notarized.</b> Built from a single Swift 6 <code>Release</code> configuration with <code>-Werror</code> and strict memory safety, verified with <code>MTL4CounterHeap</code> kernel regression baselines, <code>MTL_DEBUG_LAYER=1</code> (`0` errors), automated macOS and physical iPhone 17 Pro XCUITests, and full Developer ID signing + Apple Notarization.</td>
</tr>
</table>

### Build from source

You need **Xcode 27.2 or newer** (with the Metal 4.1 Toolchain) and `xcodegen` on an Apple Silicon M5 or M6 Mac running macOS 27:

```sh
git clone https://github.com/PowerBeef/Upcello.git
cd Upcello
./scripts/dev.sh check
./scripts/release_macos.sh
```

`project.yml` is the single source of truth for the Xcode project, `./scripts/dev.sh check` compiles all four Metal 4.1 shader libraries with `-Werror`, builds macOS and iOS targets in Release, and runs the test and GPU smoke suites.

→ [Architecture](docs/ARCHITECTURE.md) · [Model Spec](docs/MODEL_SPEC.md) · [Runtime Engine](docs/RUNTIME_ENGINE.md) · [Design System](docs/DESIGN_SYSTEM.md) · [Benchmarks](benchmarks/HISTORY.md) · [Quality Report](benchmarks/QUALITY_REPORT.md) · [Roadmap](docs/ROADMAP.md)

## License and acknowledgements

Upcello is available under the [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)). It builds on [Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) (MIT License) and the [FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) VAE (Apache License 2.0); pre-packed `.upcello` model containers are hosted at [PowerBeef02/Upcello-Models](https://huggingface.co/PowerBeef02/Upcello-Models).

<br>

<div align="center">
<img src="docs/readme/icon.png" width="56" alt="The Upcello app icon">
<br>
<sub>Upcello · private image super-resolution for your Mac, iPhone and iPad</sub>
</div>
