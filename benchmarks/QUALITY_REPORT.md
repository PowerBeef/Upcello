# Upcello v1.0.0 — Image Quality & Upstream Parity Report

**Date:** 2026-11-29  
**Hardware:** Apple M6 (`16 GiB`, `macOS 27.2.1`, `Xcode 27.2`, `MetalToolchain 27B47`, Release `-O`)  
**Upstream Reference Oracle:** `kandinskylab/Kandinsky-ImageSR-2.0` (`rev 7b97cf49816622f60b1b5282dab0e1d24b553171`) + `black-forest-labs/FLUX.1-schnell` VAE running in PyTorch BF16 (`golden_tile_arch_x4_c4.npz`, `×4`, Creativity `4`, `1024 × 1024` architectural tile).

This report exists so anyone can verify — numerically and visually — that Upcello's fast Metal 4.1 inference is running the full 50-block Kandinsky-ImageSR-2.0 transformer and FLUX.1 VAE without quality shortcuts, color drift, or tile seams.

---

## 1. Visual Proof Sheet (Input vs. PyTorch BF16 vs. All 3 Upcello Metal 4.1 Tiers)

![Upcello v1.0.0 Upstream Parity Proof Sheet](../docs/images/quality-proof-m6-1.0.png)

*Left to right: `4×` Keys Bicubic input baseline (`25.02 dB` PSNR vs. oracle), upstream PyTorch BF16 golden output, Upcello `Compact` (`3.05 GB`, `512 MiB` heap), Upcello `Studio` (`4.20 GB`, `768 MiB` heap), and Upcello `Reference` (`8.13 GB`, `768 MiB` heap), with 2× zoom crops and 10× amplified error maps below.*

---

## 2. Full Objective Metrics vs. Upstream PyTorch BF16 Oracle

| Candidate | Disk Size | Activation Heap | Single-Tile GPU | RGB PSNR | Y-PSNR (BT.709) | SSIM (11×11) | MS-SSIM | Mean ΔE₀₀ | p95 ΔE₀₀ | Pixels `< 2.0` ΔE₀₀ | Sobel Detail Gain vs. Bicubic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Keys Bicubic (`a = −0.75`)** | — | — | — | `25.02 dB` | `25.03 dB` | `0.75051` | `0.85613` | `3.626` | `11.90` | `48.1%` | `1.00×` |
| **Upcello Compact (`FWHT-W4A8 / W8A8`)** | `3.05 GB` | `512 MiB` (Strip) | `4,996.9 ms` | **`36.14 dB`** | `36.38 dB` | **`0.96974`** | **`0.98660`** | **`1.133`** | `3.34` | `85.4%` | **`1.78×`** |
| **Upcello Studio (`SmoothQuant W8A8`)** | `4.20 GB` | `768 MiB` | **`4,544.4 ms`** | **`43.90 dB`** | `44.27 dB` | **`0.99296`** | **`0.99732`** | **`0.566`** | `1.55` | **`97.5%`** | **`1.81×`** |
| **Upcello Reference (`Lossless BF16`)** | `8.13 GB` | `768 MiB` | `7,207.4 ms` | **`48.15 dB`** | `48.68 dB` | **`0.99597`** | **`0.99857`** | **`0.424`** | `1.06` | **`99.3%`** | **`1.79×`** |

### Key Takeaways

- **Perceptually Indistinguishable from PyTorch BF16 (`Studio`):** In CIE colorimetry, a CIEDE2000 $\Delta E_{00} < 1.0$ is below the human Just-Noticeable Difference (JND) threshold. Upcello's default **`Studio` (`W8A8`, `4.20 GB`)** achieves **`0.566` mean $\Delta E_{00}$** (`97.5%` of pixels `< 2.0`, **`0.99732` MS-SSIM**, **`43.90 dB` PSNR**) in **`4.54 s`** on a `16 GiB` Apple M6.
- **Exact Detail Reconstruction:** All three tiers match upstream PyTorch BF16's Sobel edge gradient energy within `0.991× – 1.006×` (`1.78× – 1.81×` sharpness gain over bicubic interpolation).
- **Zero Tile Seams (`0.93 – 0.99` Continuity Ratio):** Across the 512 MiB strip-tiled VAE boundary and 25% Hann overlap multi-tile seams, boundary gradient continuity stays below `1.05` (with `0.00000000` max float difference between `768 MiB` full-res and `512 MiB` strip-tiled VAE).

---

## 3. Reproducing This Audit Independently

Every metric and visual contact sheet above is generated deterministically by Upcello's open-source quality harness ([`tools/quality-harness/upcello_quality_eval.py`](../tools/quality-harness/upcello_quality_eval.py)):

```sh
# 1. Full 3-tier parity audit against the PyTorch BF16 golden oracle + proof contact sheet
./scripts/quality_eval.sh oracle golden-dumps/quality-audit-1.0

# 2. Evaluate any real photograph across tiers (EXIF/ICC/HDR audit + detail gain + seam continuity + zoom sheet)
./scripts/quality_eval.sh photo input.png ./audit-photo 4 4

# 3. Compare two already-rendered images directly (PSNR, SSIM, MS-SSIM, CIEDE2000, Sobel sharpness)
./scripts/quality_eval.sh compare --candidate output_4x.png --reference reference_4x.png --contact-sheet ./compare.png --out-json ./compare.json
```
