# Upcello Custom Runtime Engine (`Packages/UpcelloRuntime`)

> **Target SDKs:** macOS 27.0+ & iOS/iPadOS 27.0+ (`MacOSX27.2.sdk` / `iPhoneOS27.2.sdk`, Swift 6, `MTLLanguageVersion4_1`)
> **Hardware Floor:** Apple Silicon **M5 / A19 Pro (`MTLGPUFamilyApple10`)**, forward-optimized for **M6 / A20 Pro (`MTLGPUFamilyApple11`)**
> **Verification Baseline:** Every API symbol verified against Xcode 27.2 SDK headers (`100%` macOS 27 / iOS 27 header parity for `MTLTensor.h`, `MTL4ComputePipeline.h`, `MPPTensorOpsMatMul2d.h`, `MPPTensorOpsConvolution2d.h`); all MSL 4.1 precision paths compiled, numerically validated, and benchmarked live on **Apple M6 (`macOS 27.2.1`)** and **Apple A19 Pro (`iOS 27.2.1`)**.

---

## 1. Execution Partitioning Decision: Unified Metal 4.1 Engine (v1) + Gated ANE Research Track (v1.1)

1. **Default Unified Metal 4.1 GPU Engine (`MTL4ComputeCommandEncoder` + `MetalPerformancePrimitives`):**
   - Runs **Keys Bicubic -> FLUX.1 VAE Encoder -> 50-Block DiT -> 1-Step Flow -> Strip-Tiled FLUX.1 VAE Decoder -> Periodic Hann Blend** entirely on Apple10 GPU Neural Accelerators.
   - **Why NOT Core ML ANE by default:** FLUX.1-schnell VAE sets `force_upcast: true` and overflows ANE's FP16 pipeline; VAE mid-block attention is `H = 1, D = 512, S = 16,384` (`512 MiB` naive scores); `1024² × 256` conv tensors (`512 MiB`) exceed ANE's ~32 MiB on-chip SRAM cliff by 16×; and concurrent ANE + GPU execution cannot share the unified activation heap on A19 Pro (`+700-900 MiB` RAM penalty).
   - **Why NOT `MTL4MachineLearningCommandEncoder`:** `MTLTensor.h:280` explicitly forbids `MTLTensorUsageMachineLearning` on multi-plane block-scaled tensors, and our fused RoPE/AdaLN/FlashAttention/strip-VAE require custom MSL 4.1 compute kernels.
   - **Zero Private APIs:** Strictly zero `_ANEClient` / `AppleNeuralEngine.framework` usage (App Store Guideline 2.5.1 compliant).
2. **Post-Launch v1.1 Hybrid ANE VAE Research Track (macOS 27 M5 Base/Pro >= 16 GB only):**
   - Planned optional overlap of public Core ML ANE VAE Decode(`Tile N-1`) + Encode(`Tile N+1`) behind Metal 4.1 DiT(`Tile N`) using `IOSurface`-backed `CVPixelBuffer`s (`MLPredictionOptions.outputBackings`), gated strictly on offline range-calibrated VAE clearing `PSNR >= 48 dB` on HDR torture tests and `MLComputePlan` confirming `>= 90%` ANE dispatch.

---

## 2. Live-Silicon MSL 4.1 Precision & Throughput Truth Matrix

Compiled with `MTLCompileOptions.languageVersion = .version4_1`, lowered via `MTL4Compiler` (`requiredThreadsPerThreadgroup = (128, 1, 1)`), and benchmarked on a live **Apple M6 (`macOS 27.2.1`)** for Kandinsky's exact `[4096, 2560] × [2560, 2560]` DiT projection (`53.687 GFLOPs/GEMM`):

| Left (`A`) | Right (`B`, `transpose_right=true`) | Acc (`cT`) | `UE8M0` blk-32 Applied? | Live M6 Runtime Behavior | Measured M6 Latency & Throughput | Upcello Verdict |
|---|---|---|---|---|---:|---|
| **`int8_t`** | **`int8_t` (unscaled)** | **`int32_t`** | No *(per-tok/ch FP32 epilogue)* | **BIT-EXACT** | **`2.16 ms` · `24.82 TOPS`** (**2.10× BF16!**) | **PRIMARY Universal `Studio` (all 50 blocks across Mac, iPhone & iPad: `43.90 - 43.98 dB` PSNR / `0.9973` MS-SSIM / `0.57` ΔE₀₀)** |
| **`bfloat`** | **`bfloat`** | **`float`** | N/A | **BIT-EXACT** | **`4.55 ms` · `11.80 TFLOPS`** | **`Reference` lossless tier (`48.15 dB` PSNR) + FlashAttn + VAE** |
| `int8_t` | `int4b_format` (unscaled) | `int32_t` | No | BIT-EXACT | `2.06 ms` · `26.00 TOPS` | **Removed Tier** (`36.1 dB` / `1.13 ΔE₀₀` fell short of Studio; 12 GB iPhone runs `Studio W8A8` smoothly at `613.7 MiB` dirty RAM) |
| `bfloat` | `int4b_format` + `UE8M0` | `float` | YES | BIT-EXACT | `5.26 ms` · `10.21 TFLOPS` | **Hardware Smoke Probe Only** (`UpcelloSmokeKernels.metal` / `verify-upcm --w4`) |
| `half` | `metal_fp8_e4m3_format` + `UE8M0` | `float` | YES | Exact | `5.04 ms` · `10.65 TFLOPS` | **Rejected** (`2.33×` slower than `i8×i8`, FP16 overflow risk) |
| `fp8_e4m3`+`UE8M0` | `fp8_e4m3` + `UE8M0` | `float` | YES | Exact | `6.21 ms` · `8.65 TFLOPS` | **Rejected** (`2.87×` slower than `i8×i8` even on M6 Apple11) |
| `half` / `fp4` | `metal_fp4_e2m1_format` + `UE8M0` | `float` | YES | Exact | `5.40-7.83 ms` · `6.86-9.94 TFLOPS` | **Rejected** (slower & lower precision) |
| ~~`int8_t`~~ | ~~`int4b_format` + `UE8M0`~~ | ~~`int32_t`~~ | **SILENTLY DROPPED!** | Returns unscaled `1024` on all rows! | *(Invalid)* | **FORBIDDEN - Silent corruption!** |
| ~~`int8_t` / `bfloat`~~ | ~~`int8_t` + `UE8M0`~~ | ~~`int32_t` / `float`~~ | **GPU HANG!** | Command buffer timeout on macOS 27.2 | *(Hangs)* | **FORBIDDEN - GPU fault/hang!** |

---

## 3. Verified Metal 4.1 Host Infrastructure & MSL 4.1 Kernels (`K1-K7`)

### 3.1 Host APIs (`CUpcelloMetal4`)
- `MTL4CommandQueue`, reusable `MTL4CommandAllocator` + `MTL4CommandBuffer` (`commitAndWaitEngine` + `[allocator reset]`), `MTL4ComputeCommandEncoder` (using `setArgumentTable:` - *no* `atStages:`), `MTL4ArgumentTable` (`setAddress:atIndex:`, `setResource:atBufferIndex:` for `MTLTensor.gpuResourceID`), `MTLResidencySet`, `MTL4Compiler` + persistent `MTL4Archive` disk cache (`36` engine PSOs hitting in `2.4 - 3.8 ms` warm), `MTL4CounterHeap` per-kernel GPU timestamps (`25` buckets), and `MTL4ComputePipelineDescriptor.requiredThreadsPerThreadgroup` (mandatory for `cooperative_tensor`).
- **Aliased Heap & Unified Compute/Blit Barriers:** `barrierAfterEncoderStages:MTLStageDispatch | MTLStageBlit beforeEncoderStages:MTLStageDispatch | MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias`.
- **Watchdog-Safe Chunking:** Production 50-block DiT splits across **4 CBs (`13` blocks/CB: `0..12`, `13..25`, `26..38`, `39..49`)**; a full `1024²` tile submits **`13` CBs** on the `768 MiB` heap (`3` VAE Enc + `4` DiT + `6` VAE Dec) and **`15` CBs** on the `512 MiB` strip heap (`4` VAE Enc + `4` DiT + `7` VAE Dec), keeping every CB well below iOS/macOS GPU watchdog limits.
- **Hardware Note on `Int4` Offset Doubling (`UPCMContainer.mm` / `smoke`):** Although shipping DiT tiers use `INT8` and `BF16` exclusively, `verify-upcm --w4` and `UpcelloSmokeKernels` test `Int4(UE8M0)` where `MTLTensorBufferAttachments` doubles non-zero `offset` on `MTLTensorPlaneTypeData`; binding `newBufferWithBytesNoCopy:` at a `16 KiB`-aligned `offset = 0` with exact tensor byte length avoids both offset doubling and `MTLResidencySet` over-sizing.

### 3.2 Live-Compiled & Numerically Validated MSL 4.1 `dit_matmul_w8a8` Contract (`K2`)

```metal
// UpcelloDiTKernels.metal: Universal Studio SmoothQuant W8A8 Projection + 4 Fused Epilogues
kernel void dit_matmul_w8a8(
    tensor<device int8_t, dextents<int32_t, 2>, tensor_handle> A_i8      [[buffer(0)]], // [K, M=4096]
    tensor<device int8_t, dextents<int32_t, 2>, tensor_handle> B_i8      [[buffer(1)]], // [K, N], UNSCALED!
    device bfloat*                                             C_raw     [[buffer(2)]], // [M, N] row-major
    device const float*                                        actScale  [[buffer(3)]], // [M] FP32
    device const float*                                        chScale   [[buffer(4)]], // [N] FP32
    device const bfloat*                                       bias      [[buffer(5)]], // [N] BF16 (optional)
    device const bfloat*                                       residual  [[buffer(6)]], // [M, N] BF16 (modes 1,3)
    device const float*                                        condSlice [[buffer(7)]], // [7, 2560] FP32
    constant DiTMatmulParams&                                  p         [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op; // requiredThreadsPerThreadgroup = (128, 1, 1)

    auto tA = A_i8.slice<dynamic_extent, 64>(0, int(tgid.y * 64));
    auto tB = B_i8.slice<dynamic_extent, 64>(0, int(tgid.x * 64));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    op.run(tA, tB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint n = tgid.x * 64 + uint(idx[0]);
            uint m = tgid.y * 64 + uint(idx[1]);
            if (n < p.N && m < p.M) {
                float val = float(cT[i]) * actScale[m] * chScale[n];
                C_raw[m * p.N + n] = apply_k2_epilogue(val, m, n, bias, residual, condSlice, p);
            }
        }
    }
}
```

### 3.3 Full Fused Kernel Suite (`K1-K7`, `36` Engine PSOs)

- **`K1` (`dit_adaln_quant`) & `K1b` (`dit_quantize_tokens`):** `K1` runs fused FP32 `LayerNorm(eps=1e-5)` + pre-baked `AdaLN` `(scale + 1, shift)` + SmoothQuant `/ smoothScale[d]` + dynamic per-token `absmax / 127` `int8_t` quantization (`actScale[4096]`). `K1b` quantizes intermediate BF16 tokens before `attn.out` and `ff.out`.
- **`K2` (`dit_matmul_w8a8` & `dit_matmul_bf16`, 4 Epilogues):** `mode 0` linear (+ bias for fused `QKV [4096, 7680]`), `mode 1` `attn.out` (fusing `out_bias`, `sa_gate * attn_out + residual` rounded to `bfloat`, then `+ xattn_bias_table[t_idx]` rounded to `bfloat` - saving `2.0 GB` DRAM traffic per tile), `mode 2` `ff.in` (rounding linear output to `bfloat` before exact Abramowitz-Stegun `erf` GELU), `mode 3` `ff.out` (`ff_gate * ff_out + residual`).
- **`K3` (`dit_qk_rmsnorm_rope_split`):** Reads fused `QKV [4096, 7680]`, applies per-head FP32 RMSNorm (`eps = 1.1920929e-7`, rounded to `bfloat`) + interleaved FP32 3D RoPE (`dims 0..31` identity, `32..79` Y, `80..127` X from the `24 KiB` table), and writes head-major `Q_hm`, `K_hm`, `V_hm` `[20, 4096, 128]`.
- **`K4` (`dit_flash_attention_d128` & `vae_mid_flash_attention_d512`):** 4 SIMD groups/TG (`128` threads, `execution_simdgroup`, **`Bq = 16, Bk = 64`**), rank-1 `reduce_rows` (`midx[0]`) with explicit `max_identity`, direct device `MTLTensor` slices (`K_all.slice` / `V_all.slice`), and **`8.75 KiB` TG memory** (`tgP[4][16 * 64]` = `8 KiB` + `768 B` row stats). For VAE `D = 512` (`S = 16,384`), splits `D` across `4 × 128` sub-slices with zero `512 MiB` score matrix.
- **`K5` (`dit_patchify_in_layer` & `dit_out_unpatchify_flow`):** `K5a` packs `(pT=1, pH=2, pW=2, C=16)` + `in_layer`; final `AdaLN` runs via `K1` (`mode 0`) followed by `K5b`, which runs `out_layer`, unpacks **`(C=16, pT=1, pH=2, pW=2)`**, and fuses `(z_lq - t * pred) / 0.3611` (**no `shift_factor`**).
- **`K6` (`23` FLUX.1 VAE BF16 Kernels):** Native `bfloat` `mpp::tensor_ops::convolution2d` (`NHWC`/`HWIO`, **`19.34 TFLOPS` BF16** on Apple M6) with compile-time `(SRC_W, SRC_H)` zero-clipping (`10` instantiations), centered `set_offsets` (`(x0, y0)` for S1 `pad=1`, `(2*x0+1, 2*y0+1)` for asymmetric `Downsample2D` `(0,1,0,1)`), deterministic two-stage parallel Chan's `GroupNorm(32, eps=1e-6)`, FlashAttention `D=512`, and bit-exact `16 × 64`-row strip-tiling (`0.00000000` diff between `512 MiB` and `768 MiB` heaps).
- **`K7` (`5` Tiling & Bicubic Kernels):** Keys Bicubic (`a = -0.75`, `align_corners = false`, 1:1 bypass at `×1`) + periodic Hann row-streaming circular `1024 × W_out × 4 × FP32` ring (`<= 128 MiB` at 8K), finalizing and clearing completed rows in `<= 256`-row chunks. Also runs GPU Keys Bicubic for oversized input caps, alpha planes, and ISO 21496-1 HDR Gain Maps.

---

## 4. Exact `512 MiB` iOS Activation Heap & Bit-Accurate Strip-Tiled VAE

All DiT and VAE activations share a single aliased placement `MTLHeap` (`MTLStorageModePrivate`, `MTLHeapTypePlacement`):

- **`512 MiB` Strip-Tiled Mode (12 GB iPhone / iPad Default, Peak `496.0 MiB`):**
  1. `encoder.down_blocks.0.resnets.{0,1}` (`1024² × 128`): 2-pass `16 × 64`-row strip ResNet (exact global Chan's GroupNorm stats in Pass 1, haloed `1024 × 66`/`68` convs in Pass 2).
  2. `decoder.up_blocks.1.up` (`256² -> 512² × 512`): `4 × 128`-row strip upsample + conv.
  3. `decoder.up_blocks.2.up + up_blocks.3.resnets.0` (`512² × 256 -> 1024² × 128`): exact 3-pass `16 × 64`-row strip-tiling with a `0.5 MiB` 2-row boundary save buffer (`bufStripBoundary`), peaking at offset **`496.0 MiB`** (`16.0 MiB` slack under `512 MiB`).
  4. `decoder.up_blocks.3.resnets.{1,2}` (`1024² × 128`): 2-pass `16 × 64`-row strip ResNet.
- **`768 MiB` Desktop / 16 GB+ Mode:** Runs `encoder.down_blocks.0.resnets.{0,1}` and `decoder.up_blocks.3.resnets.{1,2}` in single-pass full `1024²` resolution while keeping the compact `up1.up` and `up2.up + up3.res0` strip fusion, matching `512 MiB` mode to **`max_abs_diff = 0.0` (`100.00%` bit-exact)** across all `3,145,728` output floats.

---

## 5. Custom `.upcello` (`UPCM` v1) Container Format & Memory Budgets

### 5.1 Container Layout (`16 KiB` Region/Block Slabs, `128 B` Tensor Alignment)

- **Header (`0x0000`, `64 B`):** Magic `"UPCM\0\0\0\1"`, format version `1`, `tier_id` (`2` Studio, `3` Reference), `total_bytes`, UTF-8 JSON manifest `(offset, length)`, `16 MiB` `ChunkSHA256Table` `(chunk_size, chunk_count, table_offset)`, and `16 KiB`-aligned `payload_start_offset`. Every tensor entry records `dtype` (`MTLTensorDataType`), `shape`, `strides`, `128 B`-aligned `data_offset` / `ch_scale_offset` / `smooth_scale_offset`, and `group_id`.
- **Region 1 (`16 KiB` aligned, `~94 MB`):** `baked_timesteps[26]`, `24 KiB` static RoPE tables (`4 × [64, 24]` FP32), `block_cond_table[50][26,7,2560]` FP32, `out_cond_table[26,2,2560]` FP32, `in_layer` & `out_layer` BF16.
- **Region 2 (`16 KiB` aligned, `167.5 MB`):** Pre-transposed `HWIO` FLUX.1 VAE weights (dead `logvar` `16..31` pruned, fused mid-block QKV).
- **Region 3 (`50` `16 KiB`-aligned DiT block slabs):** Each block's fused `[7680, 2560]` QKV, `attn_out`, `ff_in`, `ff_out` (`K` innermost, `transpose_right = true`) + FP32 SmoothQuant / per-channel scales, mapped zero-copy via whole-file `mmap` -> `newBufferWithBytesNoCopy:` into `weightResidencySet`.

### 5.2 Canonical Memory Budgets & Measured Real-Silicon Baselines

See [`benchmarks/HISTORY.md`](../benchmarks/HISTORY.md) for full real-silicon receipts (`Apple M6 16 GB` & `iPhone 17 Pro 12 GB`):

| Tier (`UPCM` v1) | Weights (`mmap`) | Activation Heap | Metal Working Set & Dirty Footprint | **Measured `1024²` Tile (Mean / Best)** | E2E PSNR / MS-SSIM vs. BF16 |
|---|---:|---:|---:|---:|---:|
| **`kandinsky-sr2-studio`** *(iPhone 17 Pro 12 GB, Default)* | `3.91 GiB` (`4.20 GB`, clean mmap) | `512 MiB` (Strip) | `4.43 GiB` Metal · **`613.7 MiB`** dirty (`5.40 GiB` free) | **`11.52 s`** / **`10.89 s`** (`4.89 TFLOPS`) | **`43.98 dB`** · `0.99728` (`0.569` ΔE₀₀) |
| **`kandinsky-sr2-studio`** *(Mac M6 16 GB, Default)* | `3.91 GiB` (`4.20 GB`, clean mmap) | `768 MiB` (Full) | `4.68 GiB` Metal (`5.03 GB`) · **`848.7 MiB` (`0.83 GiB`)** dirty RSS | **`4.71 s`** / **`4.53 s`** (`11.94 TFLOPS`) | **`43.90 dB`** · `0.99732` (`0.566` ΔE₀₀) |
| **`kandinsky-sr2-reference`** *(Mac M6 16 GB, Optional)* | `7.57 GiB` (`8.13 GB`, clean mmap) | `768 MiB` (Full) | `8.34 GiB` Metal (`8.95 GB`) · **`839.1 MiB` (`0.82 GiB`)** dirty RSS | **`7.20 s`** / **`6.81 s`** (`7.81 TFLOPS`) | **`48.15 dB`** · `0.99857` (`0.424` ΔE₀₀) |

---

## 6. iOS 27 Background GPU Continuation & Thermal Governor (`iPhoneOS27.2.sdk` Verified)

- **`BackgroundTasks.framework` Contract (`IOSBackgroundWork.swift`):**
  - `BGContinuedProcessingTaskRequest.Resources` contains **only `.default` and `.gpu`** (no `.inference`). Guard with `BGTaskScheduler.supportedResources.contains(.gpu)` and set `request.requiredResources = .gpu` + `request.strategy = .queue`.
  - Entitlement: include **`com.apple.developer.background-tasks.continued-processing.gpu`** only (omit ANE-only `.inference`).
  - Submission: call **`try await BGTaskScheduler.shared.submitTaskRequest(request)`** off the main thread and update `task.progress` + `task.updateTitle(_:subtitle:)` on every tile.
  - Expiration: cooperative `Task` cancellation halts cleanly at the active tile boundary while atomic per-tile checkpoints (`UpcelloTileCheckpointStore`) preserve completed tiles + Hann blend ring state on disk (`0.0` float diff on resume).
- **Thermal Governor (`ThermalPolicy.swift`):** `.nominal`/`.fair` run at full speed; `.serious` inserts a deterministic `140 ms` cooldown pause at each tile boundary; `.critical` persists the atomic tile checkpoint and pauses cleanly (`UpcelloEngineError.pausedForThermal`) until thermal recovery.
