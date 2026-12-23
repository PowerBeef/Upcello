# FlashAttention and transformer projections on the M6

22 December 2026 · Apple M6 · 16 GiB · macOS 27.3 · Xcode 27.3 (27C47) · Release · AC power

## Experiment

The control is the [previous Mac build](M6_SUSTAINED_EXPORTS.md), including FP16 Q/K, the Reference heap fix, single-panel Reference scheduling and shared read-only model mappings. Both builds used the working tree based on `81f377e`. The comparison isolates changes since that build. The [v1.1.0 measurements](HISTORY.md) used a different OS and runtime.

On Apple11 Macs with macOS 27.3 or later, the engine groups the FP16 attention queries by head. Consecutive threadgroups can read the same K and V data. The softmax loop unrolls four rows at a time while keeping the same reductions and rounding. The QKV projection processes four adjacent weight panels at a time for both Studio W8A8 and Reference BF16.

Reference also doubles the height of each feed-forward output tile to 128 tokens. A group of 512 threads now computes 128 × 256 outputs, reusing the 256 gate values. The grid traverses pairs of weight panels. The accumulating dimension remains 10,240. Studio keeps the existing grouped INT8 feed-forward kernels.

The exploratory runs ruled out several superficially similar changes. Larger Studio feed-forward tiles increased latency. Grouping the Reference feed-forward **input** projection also lost time, even when the output projection improved. Only the selected build and its matched control contribute to the tables below.

## Sustained 4096 × 4096 exports

One fresh CLI process per image, in control, candidate, candidate, control order for each tier. The Display P3 wildlife fixture was enlarged 4× at creativity 4 on the 768 MiB heap with GPS stripped. Each 8-bit PNG required 25 overlapping tiles. The [200 tile measurements](m6-dit-tiles.csv) include the first tile. Steady GPU means use tiles 2–25 to reduce startup effects. Wall time includes model initialization and PNG export. A negative percentage indicates lower latency. Counters and validation ran separately.

| Tier | Mean wall, s | Total GPU, s | Transformer GPU, s | Steady GPU per tile, ms |
|---|---:|---:|---:|---:|
| Studio | 61.810 → 59.397 (−3.90%) | 61.395 → 59.126 (−3.70%) | 42.673 → 40.427 (−5.26%) | 2,455.40 → 2,365.30 (−3.67%) |
| Reference | 89.359 → 82.362 (−7.83%) | 89.020 → 82.065 (−7.81%) | 66.710 → 59.823 (−10.32%) | 3,563.10 → 3,282.98 (−7.86%) |

Both candidate runs beat both controls for each tier. Transformer work accounted for 2.25 s of the 2.41 s saved on Studio and 6.89 s of the 7.00 s saved on Reference. The remaining differences include startup variation. Each tier has two exports per build on one machine. The 25 tiles share a process and are correlated observations.

| Tier | Order | Build | Wall, s | GPU, s | Transformer, s | First / last five tiles, mean GPU ms |
|---|---:|---|---:|---:|---:|---:|
| Reference | 1 | Control | 89.819 | 89.445 | 67.051 | 3,503.9 / 3,599.1 |
| Reference | 2 | Candidate | 82.695 | 82.395 | 60.106 | 3,313.8 / 3,281.8 |
| Reference | 3 | Candidate | 82.029 | 81.734 | 59.541 | 3,272.8 / 3,266.1 |
| Reference | 4 | Control | 88.899 | 88.596 | 66.370 | 3,530.3 / 3,549.8 |
| Studio | 1 | Control | 62.093 | 61.523 | 42.781 | 2,458.4 / 2,463.2 |
| Studio | 2 | Candidate | 59.488 | 59.212 | 40.505 | 2,365.4 / 2,364.8 |
| Studio | 3 | Candidate | 59.306 | 59.040 | 40.350 | 2,361.2 / 2,358.5 |
| Studio | 4 | Control | 61.528 | 61.266 | 42.565 | 2,448.0 / 2,454.0 |

The mean GPU time of the last five tiles stayed below that of the first five in every candidate export. All eight processes hit the pipeline archive. The system reported no recorded thermal or performance warning after either sequence. Replaying all eight NDJSON logs through the updated harness reproduced the wall times and verified that encoder, transformer, decoder and tiling times summed to each job's GPU total.

## Image quality

All four PNGs within each tier were byte-identical. Both tiers also matched their [earlier sustained exports](M6_SUSTAINED_EXPORTS.md), including metadata and blended overlap regions. A separate two-tile 1536 × 1024 Reference export matched the prior 16-bit PNG byte for byte.

The eight-scene suite rendered 56 tiles. It covered architecture, a color chart, fine type, wildlife, portraits and illustration at 1×, 2× and 4×, with creativity settings 0, 4, 6 and 8 across the suite. All 32 candidate RGB arrays matched their targets bit for bit before display conversion. That covers 100,663,296 float32 values. Both Reference heaps matched the 768 MiB control. Studio matched the original output of each respective heap. The existing differences between Studio heaps remain. Four additional architecture renders under Metal API validation also matched.

| Model and heap | PSNR vs PyTorch, dB | SSIM | MS-SSIM | Mean ΔE₀₀ |
|---|---:|---:|---:|---:|
| Studio 768 MiB | 44.426 | 0.99366 | 0.99757 | 0.5111 |
| Studio 512 MiB | 44.689 | 0.99384 | 0.99765 | 0.5041 |
| Reference 768 and 512 MiB | 48.824 | 0.99683 | 0.99879 | 0.3348 |

Only the 4× architecture fixture at creativity 4 has an independent PyTorch BF16 target. The other seven cases measure preservation of the previous output. The repository photo samples are demonstration composites. The visible split control in the wildlife crop comes from the input. The 10× absolute difference views of the architecture and wildlife details were black, consistent with the raw comparisons.

## Reproducing the comparison

Both CLIs kept their matching Metal libraries and kernel bundles. The benchmark and QC tools verified the model sizes and SHA-256 digests from the catalog. The [development guide](../docs/DEVELOPMENT.md#compare-studio-attention-builds-and-check-lossless-optimizations) describes saving the control and running the workflows. Use a fresh output directory for each command. Run everything serially with an idle GPU.

```sh
./scripts/quality_eval.sh sustained --tier reference --control-cli "$control/upcello" --out-dir "$out/reference-grid"
./scripts/quality_eval.sh sustained --tier studio --control-cli "$control/upcello" --out-dir "$out/studio-grid"
./scripts/quality_eval.sh attention --require-exact --control-cli "$control/upcello" --out-dir "$out/suite"
```

| Build | CLI SHA-256 | Metal library SHA-256 |
|---|---|---|
| Control | `b9acff2017009245f52e0c8af05ec3a880ffb8322178f5bb838bc0e2538430af` | `176052fce3372544079e37a580713d8f301eb41e2621e1fddf9306c85e05cbef` |
| Candidate | `8cad0693827beea9716305e0efb29bce045d2e3a094d82e8e1b68b5734c379fb` | `7b53113bc596cb34cbdd4c6a196c29ab52a0586e04cd53304df40a81c76da5c2` |
