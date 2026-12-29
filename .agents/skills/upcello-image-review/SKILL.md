---
name: upcello-image-review
description: Inspect Upcello outputs visually and numerically. Finds and explains the regions with the highest color error, seams, halos, texture drift or color shifts in tiles and exports. Use after a parity, photo or study run, when an exact check fails, or to compare two existing images. Runs no model.
---

Metrics find where to look. Your eyes decide what the difference is. Use existing outputs only. Generating new ones needs inference approval.

1. **Start with numbers.** Read `results.json`, `quality_report.json` or run `./scripts/quality_eval.sh compare --candidate A --reference B --out-json FILE`. Note PSNR, MS-SSIM, mean and p95 ΔE₀₀. A mean hides local damage.
2. **Crop the worst regions.** Run `./scripts/quality_eval.sh inspect --candidate A --reference B --out-dir NEW_DIR --top 6`. Each `region-NN.png` shows candidate, reference and a 10x error map at whole-pixel zoom, small enough to view without resampling. `inspection.json` has the coordinates and scores.
3. **Look at each crop.** Open every region file. Then open the full proof sheet once for context. Large exports are downsampled when viewed whole, so judge detail only from crops.
4. **Name the artifact.** Separate edge ringing or halos, lost or invented texture, flat-area noise or banding, hue shift, blocking on an 8 or 16 px lattice, and seams at tile boundaries (1024 px tiles, 768 px stride). Lattice-aligned or boundary-aligned error points to a kernel or strip bug, not to quantization.
5. **Check seams on multi-tile exports** with `./scripts/quality_eval.sh seams --candidate FILE`. Inspect any ratio well above its neighbours at that coordinate.
6. **Compare with a control.** An error that is equally present in the control is not a regression. Repeat `inspect` with the control as the reference to isolate what the change did.
7. **Report** the scene, heap, coordinates, scores, what you saw, and your confidence. Say when a difference is measurable but not visible at 4x zoom. Never call an output better than the oracle on sharpness alone, since creativity can invent detail.

These metrics decode to 8-bit sRGB. They do not qualify 16-bit, alpha, HDR gain maps or metadata. The native ImageIO tests cover those. Keep private photos and raw outputs in ignored folders and never upload them.
