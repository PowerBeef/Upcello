# Upcello v1.0.1 Image Quality & Upstream Parity Report

**Date:** 2026-11-29  
**Hardware:** Apple M6 (`16 GiB`, `macOS 27.2.1`) & Physical iPhone 17 Pro (`Apple A19 Pro`, `12 GB`, `iOS 27.2.1`), signed Release `-O`  
**Upstream Reference Oracle:** `kandinskylab/Kandinsky-ImageSR-2.0` (`rev 7b97cf49816622f60b1b5282dab0e1d24b553171`) + `black-forest-labs/FLUX.1-schnell` VAE running in PyTorch BF16 (`golden_tile_arch_x4_c4.npz`, `×4`, Creativity `4`, `1024 × 1024` architectural tile).

This report exists so anyone can verify numerically and visually that Upcello's fast Metal 4.1 inference is running the full 50-block Kandinsky-ImageSR-2.0 transformer and FLUX.1 VAE without quality shortcuts, color drift, or tile seams across Mac, iPhone, and iPad.

---

## 1. Visual Proof Sheet (Mac M6: Input vs. Studio & Reference vs. Upstream PyTorch BF16)

![Upcello Upstream Parity Proof Sheet](../docs/images/quality-proof-m6-1.0.png)

*Left to right: `4×` Keys Bicubic input baseline (`25.02 dB` PSNR vs. oracle), Upcello `Studio` (`4.20 GB` SmoothQuant `W8A8`, `43.90 dB` PSNR, `0.566` Mean ΔE₀₀), Upcello `Reference` (`8.13 GB` lossless `BF16`, `48.15 dB` PSNR, `0.424` Mean ΔE₀₀), and upstream PyTorch BF16 golden output, with pixel-accurate ROI zooms below.*

---

## 2. Full Objective Metrics vs. Upstream PyTorch BF16 Oracle (Apple M6, `16 GiB`)

| Candidate | Disk Size | Activation Heap | GPU Time (`upcello bench` Best / Cold-Page Single Pass) | RGB PSNR | Y-PSNR (BT.709) | SSIM (11×11) | MS-SSIM | Mean ΔE₀₀ | p95 ΔE₀₀ | Pixels `< 2.0` ΔE₀₀ | Sobel Detail Gain vs. Bicubic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Keys Bicubic (`a = -0.75`)** | N/A | N/A | N/A | `25.02 dB` | `25.03 dB` | `0.75051` | `0.85613` | `3.626` | `11.90` | `48.1%` | `1.00×` |
| **Upcello Studio (`SmoothQuant W8A8`, Default)** | `4.20 GB` | `768 MiB` | **`4,527.7 ms`** (`5,444.3 ms` cold-page) | **`43.90 dB`** | `44.27 dB` | **`0.99296`** | **`0.99732`** | **`0.566`** | `1.55` | **`97.5%`** | **`1.81×`** |
| **Upcello Reference (`Lossless BF16`, Optional)** | `8.13 GB` | `768 MiB` | **`6,814.4 ms`** (`7,750.4 ms` cold-page) | **`48.15 dB`** | `48.68 dB` | **`0.99597`** | **`0.99857`** | **`0.424`** | `1.06` | **`99.3%`** | **`1.79×`** |

### Key Takeaways

- **Perceptually Indistinguishable from PyTorch BF16 (`Studio`):** In CIE colorimetry, a CIEDE2000 $\Delta E_{00} < 1.0$ is below the human Just-Noticeable Difference (JND) threshold. Upcello's universal default **`Studio` (`W8A8`, `4.20 GB`)** achieves **`0.566` mean $\Delta E_{00}$** (`97.5%` of pixels `< 2.0`, **`0.99732` MS-SSIM**, **`43.90 dB` PSNR**) in **`4.53 s` best (`4.71 s` warmed mean)** on a `16 GiB` Apple M6.
- **Exact Detail Reconstruction:** Both tiers match upstream PyTorch BF16's Sobel edge gradient energy within `0.994× - 1.006×` (`1.79× - 1.81×` sharpness gain over bicubic interpolation).
- **Zero Tile Seams (`0.93 - 1.04` Continuity Ratio):** Across the `512 MiB` strip-tiled VAE boundary and 25% Hann overlap multi-tile seams, boundary gradient continuity stays smooth with **`0.00000000` max float difference** between `768 MiB` full-res and `512 MiB` strip-tiled VAE.

---

## 3. Physical iPhone 17 Pro (`Apple A19 Pro`, `12 GB`, `iOS 27.2.1`) Verification & Cross-Silicon Parity

Every mobile receipt below was executed directly on a physical **iPhone 17 Pro (`iPhone18,1`, `Apple A19 Pro GPU`, `11.45 GiB` unified memory, `iOS 27.2.1`)** running signed Release `UpcelloiOS 1.0.1` with **`Studio` (`kandinsky-sr2-studio`, `4.20 GB`)** over the bit-exact **`512 MiB` strip-tiled placement heap**.

![Upcello v1.0.1 Physical iPhone 17 Pro Studio Upstream Parity Proof Sheet](../docs/images/quality-proof-iphone17pro-1.0.1.png)

*Left to right: `4×` Keys Bicubic input (`25.02 dB`), physical iPhone 17 Pro `Studio (512M Strip)` (`43.98 dB` PSNR, `0.99728` MS-SSIM, `0.569` Mean ΔE₀₀, `86.2% < 1.0` JND, `0.937×` seam ratio), upstream PyTorch BF16 golden oracle, and 10× error heatmap (nearly pitch black) with pixel-accurate ROI zooms below.*

| Comparison (`UpcelloiOS 1.0.1` on Physical iPhone 17 Pro) | RGB PSNR | Y-PSNR (BT.709) | SSIM (11×11) | MS-SSIM | Mean ΔE₀₀ | Pixels `< 1.0` / `< 2.0` ΔE₀₀ | Sharpness Ratio | Seam Continuity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **iPhone 17 Pro `Studio` (`512 MiB` Strip) vs. PyTorch BF16 Oracle (`1024²`)** | **`43.98 dB`** | `44.36 dB` | **`0.99286`** | **`0.99728`** | **`0.569`** | **`86.2%`** / **`97.5%`** | `1.003×` (`1.80×` vs. Bicubic) | `0.937×` |
| **iPhone 17 Pro `Studio` `512 MiB` Strip vs. `768 MiB` Full Heap (`1024²`)** | **`inf` (`0.0` diff)** | **`inf`** | **`1.00000`** | **`1.00000`** | **`0.000`** | **`100.0%`** / **`100.0%`** | **`1.000×`** | `0.937×` |
| **iPhone 17 Pro `Studio` (`Apple10`) vs. Mac M6 `Studio` (`Apple11`, `1024²`)** | **`44.83 dB`** | `45.19 dB` | **`0.99466`** | **`0.99794`** | **`0.467`** | **`89.7%`** / **`98.0%`** | **`0.997×`** | `0.937×` |
| **iPhone 17 Pro `Studio` vs. Mac M6 `Studio` (Display P3 Wildlife `1536×1024`, 2 tiles)** | **`39.16 dB`** | `39.39 dB` | **`0.98812`** | **`0.99561`** | **`0.660`** | **`83.6%`** / `93.6%` | **`0.999×`** | `1.006×` |

- **Desktop-Class Studio Fidelity on iPhone:** Running the exact same `4.20 GB` `kandinsky-sr2-studio.upcello` container over the `512 MiB` strip-tiled Metal 4.1 heap on `Apple A19 Pro` delivers **`43.98 dB` PSNR (`0.569` ΔE₀₀, `86.2% < 1.0` JND)** against PyTorch BF16 (matching desktop Apple M6 `Studio` to **`44.83 dB` PSNR** and **`0.467` ΔE₀₀**) while keeping peak dirty RAM at just **`613.7 MiB`** (`5.40 GiB` free headroom).
- **Sustained 4K (`4096×4096`, `25` Tiles) Soak:** Completes in **`338.6 s` GPU** (`13.54 s/tile` mean; `1,258.3 MiB` peak `phys_footprint` on `768 MiB` heap / `971.4 MiB` on `512 MiB` strip heap, `4.83 - 5.15 GiB` flat `os_proc_available_memory`, thermal `nominal` tiles 1..19 and `fair` tiles 20..25, zero timeouts/Jetsam, `1.037×` mean seam ratio across 28 boundaries).

---

## 4. Reproducing This Audit Independently

Every metric and visual contact sheet above is generated deterministically by Upcello's open-source quality harness ([`tools/quality-harness/upcello_quality_eval.py`](../tools/quality-harness/upcello_quality_eval.py)):

```sh
# 1. Full Studio & Reference parity audit against the PyTorch BF16 golden oracle + proof contact sheet
./scripts/quality_eval.sh oracle golden-dumps/quality-audit-1.0.1

# 2. Evaluate any real photograph across tiers (EXIF/ICC/HDR audit + detail gain + seam continuity + zoom sheet)
./scripts/quality_eval.sh photo input.png ./audit-photo 4 4

# 3. Compare two already-rendered images directly (PSNR, SSIM, MS-SSIM, CIEDE2000, Sobel sharpness)
./scripts/quality_eval.sh compare --candidate output_4x.png --reference reference_4x.png --contact-sheet ./compare.png --out-json ./compare.json
```
