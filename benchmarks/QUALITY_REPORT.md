# Upcello v1.1.0 Image Quality & Upstream Parity Report

**Date:** 2026-12-05  
**Hardware:** Apple M6 (`16 GiB`, `macOS 27.2.1`) & Physical iPhone 17 Pro (`Apple A19 Pro`, `12 GB`, `iOS 27.2.1`), signed Release `-O`  
**Upstream Reference Oracle:** `kandinskylab/Kandinsky-ImageSR-2.0` (`rev 7b97cf49816622f60b1b5282dab0e1d24b553171`) + `black-forest-labs/FLUX.1-schnell` VAE running in PyTorch BF16 (`golden_tile_arch_x4_c4.npz`, `×4`, Creativity `4`, `1024 × 1024` architectural tile).

This report exists so anyone can verify numerically and visually that Upcello's fast Metal 4.1 inference is running the full 50-block Kandinsky-ImageSR-2.0 transformer and FLUX.1 VAE without quality shortcuts, color drift, or tile seams across Mac, iPhone, and iPad.

---

> The [Studio-only migration](STUDIO_ONLY_M6.md) covers the current engine. Reference is now an offline QC control. The measurements below describe the historical release. See [Studio FP16 attention and Reference heap parity](STUDIO_FP16_M6.md) for the subsequent M6 checks on macOS 27.3. Reference differed between heap sizes in those tests. The [subsequent fix](REFERENCE_HEAP_M6.md) preserves the original desktop output. The [macOS tuning study](MACOS_TUNING_M6.md) compares later scheduling and synchronization changes with that fix.
>
> The [M6 FlashAttention and transformer study](M6_DIT_KERNELS.md) covers sustained exports and output comparisons for the newer Mac kernels.

## 1. Visual Proof Sheet (Mac M6: Input vs. Studio & Reference vs. Upstream PyTorch BF16)

![Upcello Upstream Parity Proof Sheet](../docs/images/quality-proof-m6-1.0.png)

*Historical v1.0 proof sheet. Left to right: `4×` Keys Bicubic input baseline (`25.02 dB` PSNR vs. oracle), Upcello `Studio` (`4.20 GB` SmoothQuant `W8A8`, `43.90 dB` PSNR, `0.566` Mean ΔE₀₀), Upcello `Reference` (`8.13 GB` lossless `BF16`, `48.15 dB` PSNR, `0.424` Mean ΔE₀₀), and upstream PyTorch BF16 golden output, with pixel-accurate ROI zooms below.*

---

## 2. Full Objective Metrics vs. Upstream PyTorch BF16 Oracle (Apple M6, `16 GiB`, `v1.1.0`)

| Candidate (`v1.1.0` on Apple M6) | Disk Size | Activation Heap | GPU Time (`upcello bench` Mean / Best) | RGB PSNR | MS-SSIM | Mean ΔE₀₀ | Pixels `< 1.0` / `< 2.0` ΔE₀₀ | Sharpness Ratio | Mean / Max Seam |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Keys Bicubic (`a = -0.75`)** | N/A | N/A | N/A | `25.02 dB` | `0.8561` | `3.626` | `—` / `48.1%` | `0.55×` | N/A |
| **Upcello Studio (`SmoothQuant W8A8`, Default)** | `4.20 GB` | `768 MiB` | **`2,493.0` / `2,484.6 ms`** | **`44.26 dB`** (`+0.36 vs v1.0.1`) | **`0.9974`** | **`0.567`** | `86.2%` / **`97.6%`** | **`1.003×`** | `0.949× / 0.985×` |
| **Upcello Studio (`512 MiB` Strip Heap)** | `4.20 GB` | `512 MiB` | **`2,512.2` / `2,508.9 ms`** | **`44.18 dB`** | **`0.9974`** | **`0.571`** | `86.2%` / **`97.6%`** | **`1.002×`** | `0.950× / 0.997×` |
| **Upcello Reference (`Lossless BF16`, Optional)** | `8.13 GB` | `768 MiB` | **`3,729.3` / `3,718.4 ms`** | **`48.53 dB`** (`+0.38 vs v1.0.1`) | **`0.9986`** | **`0.414`** | `94.8%` / **`99.4%`** | **`0.998×`** | `0.942× / 0.980×` |

### 4-Scene Studio vs. Reference & Real-Photo Parity (`v1.1.0`, Apple M6)

| Scene (`v1.1.0` Studio vs. Lossless Reference) | RGB PSNR | MS-SSIM | Mean ΔE₀₀ | Pixels `< 1.0` / `< 2.0` ΔE₀₀ | Sharpness Ratio |
|---|---:|---:|---:|---:|---:|
| `arch_x4_c4` (`1024²`) | `45.42 dB` | `0.9981` | `0.456` | `90.4%` / `98.4%` | `1.006×` |
| `chart_x4_c6` (`1024²`) | `47.71 dB` | `0.9986` | `0.382` | `94.5%` / `99.3%` | `1.000×` |
| `road_x2_c4` (`1024²`) | `48.09 dB` | `0.9986` | `0.366` | `96.9%` / `99.7%` | `1.002×` |
| `text_x4_c4` (`1024²`) | `42.95 dB` | `0.9948` | `0.544` | `88.1%` / `97.5%` | `1.003×` |
| **4-Scene Mean** | **`46.04 dB`** | **`0.9975`** | **`0.437`** | **`92.5%`** / **`98.8%`** | **`1.003×`** |
| **Real Photo `wildlife` (`1536×1024`, 2 tiles)** | **`41.66 dB`** | **`0.9968`** | **`0.609`** | `84.1%` / `95.6%` | **`1.002×`** |

### Key Takeaways

- **Perceptually Indistinguishable from PyTorch BF16 (`Studio`):** In CIE colorimetry, a CIEDE2000 $\Delta E_{00} < 1.0$ is below the human Just-Noticeable Difference (JND) threshold. Upcello `v1.1.0`'s universal default **`Studio` (`W8A8`, `4.20 GB`)** achieves **`0.567` mean $\Delta E_{00}$** (`97.6%` of pixels `< 2.0`, **`0.9974` MS-SSIM**, **`44.26 dB` PSNR**) in **`2.48 s` best (`2.49 s` mean)** on a `16 GiB` Apple M6, while lossless **`Reference` (`BF16`)** hits **`48.53 dB` PSNR** and **`0.414` mean $\Delta E_{00}$** (`99.4% < 2.0`) in **`3.73 s`**.
- **Exact Detail Reconstruction:** Across all 4 oracle scenes (`arch`, `chart`, `road`, `text`), `v1.1.0` Studio matches lossless `Reference` at **`46.04 dB` PSNR** and **`1.003×` sharpness**.
- **Seamless `512 MiB` Strip Heap:** Lossless `Reference` (`BF16`) maintains **`0.00000000` bit-exact** equivalence between `768 MiB` full-res and `512 MiB` strip-tiled heaps, while `v1.1.0` `Studio` uses zero-recompute group-64 `INT8` strip caching (`45.38 dB` on M6 / `46.03 dB` on iPhone 17 Pro vs. `768 MiB`, `0.95 - 1.01×` seam continuity).

---

## 3. Physical iPhone 17 Pro (`Apple A19 Pro`, `12 GB`, `iOS 27.2.1`) Verification & Cross-Silicon Parity (`v1.1.0`)

Every mobile receipt below was executed directly on a physical **iPhone 17 Pro (`iPhone18,1`, `Apple A19 Pro GPU`, `11.45 GiB` unified memory, `iOS 27.2.1`)** running signed Release `UpcelloiOS 1.1.0` (`484bc06`) with **`Studio` (`kandinsky-sr2-studio`, `4.20 GB`)** over the **`512 MiB` strip-tiled placement heap**.

![Upcello Physical iPhone 17 Pro Studio Upstream Parity Proof Sheet](../docs/images/quality-proof-iphone17pro-1.0.1.png)

*Historical v1.0.1 physical iPhone 17 Pro proof sheet (`43.98 dB` PSNR); v1.1.0 Phase 3C raises physical iPhone 17 Pro Studio parity further to **`44.63 dB` PSNR (`+0.65 dB`)**, `0.9975` MS-SSIM, and `0.563` Mean ΔE₀₀ (`97.8% < 2.0`) while cutting tile time from `11.52 s` to `6.83 s` mean / `6.55 s` best.*

| Comparison (`UpcelloiOS 1.1.0` on Physical iPhone 17 Pro) | RGB PSNR | SSIM (11×11) | MS-SSIM | Mean ΔE₀₀ | Pixels `< 1.0` / `< 2.0` ΔE₀₀ | Sharpness Ratio | Seam Continuity |
|---|---:|---:|---:|---:|---:|---:|---:|
| **iPhone 17 Pro `Studio` (`512 MiB` Strip) vs. PyTorch BF16 Oracle (`1024²`)** | **`44.63 dB`** | **`0.99331`** | **`0.99750`** | **`0.563`** | **`86.6%`** / **`97.8%`** | `1.005×` | `0.981×` max |
| **iPhone 17 Pro `Studio` `512 MiB` Strip vs. `768 MiB` Full Heap (`1024²`)** | **`46.03 dB`** | `—` | `—` | `—` | `—` | `—` | `1.014×` |
| **iPhone 17 Pro `Studio` (`Apple10`) vs. Mac M6 `Studio` `512M` (`Apple11`, `1024²`)** | **`45.33 dB`** | `—` | **`0.99802`** | **`0.479`** | **`89.6%`** / **`98.3%`** | `—` | `—` |
| **Multi-Tile Checkpoint Resume vs. Uninterrupted PNG (`test03`, 2 tiles)** | **`inf` (`0.0` diff)** | **`1.00000`** | **`1.00000`** | **`0.000`** | **`100.0%`** / **`100.0%`** | **`1.000×`** | `0.932×` |

- **Desktop-Class Studio Fidelity on iPhone:** Running the exact same `4.20 GB` `kandinsky-sr2-studio.upcello` container over the `512 MiB` strip-tiled Metal 4.1 heap on `Apple A19 Pro` finishes in **`6.55 s` best (`6.83 s` mean)** and delivers **`44.63 dB` PSNR (`0.563` ΔE₀₀, `97.8% < 2.0`)** against PyTorch BF16 (matching desktop Apple M6 `Studio 512M` to **`45.33 dB` PSNR** and **`0.479` ΔE₀₀**) while keeping peak dirty RAM at **`670.7 MiB`** (`5.34 GiB` free headroom) and cold PSO compile at **`219.7 ms`** (`2.37 ms` warm).
- **Sustained 4K (`4096×4096`, `25` Tiles) Soak:** Completes in **`242.34 s` GPU / `247.65 s` wall** (`5.31 s` total non-GPU overhead across 25 tiles + 4K Display P3 PNG encode; **`-96.2 s` / `1.40×`** vs. v1.0.1 `338.56 s`), **`953.2 MiB`** peak dirty RAM (`5.08 GiB` free), thermal `nominal` -> `fair` (zero `.serious`/`.critical`, zero Jetsam), and `1.038×` mean seam ratio across 28 boundaries.

---

## 4. Reproducing This Audit Independently

Use the [development guide](../docs/DEVELOPMENT.md) to build the Release CLI and stage verified weights and the original `golden_tile_arch_x4_c4.npz` fixture. Current runs compare float32 tensors directly. The earlier script used a PNG reference and sampled fixed stride positions even in single tiles. New seam reports use actual overlaps, so a single tile has no seam score. Keep these results separate from historical receipts. Repeated timings come from `./scripts/dev.sh bench`, and mobile telemetry comes from the device suite.

```sh
# Validate and extract the stored fixture without inference
./scripts/quality_eval.sh prepare
```

```sh
# 1. Full Studio & Reference parity audit against the PyTorch BF16 golden oracle + proof contact sheet
./scripts/quality_eval.sh oracle golden-dumps/quality-audit-1.1.0

# 2. Compare rendered photos across tiers (8-bit sRGB metrics, detail gain, seams, proof sheet)
./scripts/quality_eval.sh photo input.png ./audit-photo 4 4

# 3. Compare two already-rendered images directly (PSNR, SSIM, MS-SSIM, CIEDE2000, Sobel sharpness)
./scripts/quality_eval.sh compare --candidate output_4x.png --reference reference_4x.png --contact-sheet ./compare.png --out-json ./compare.json
```
