# Upcello Custom Runtime Engine (`Packages/UpcelloRuntime`)

> **Target SDKs:** macOS 27.0+ & iOS/iPadOS 27.0+ (`MacOSX27.2.sdk` / `iPhoneOS27.2.sdk`, Swift 6, `MTLLanguageVersion4_1`)
> **Hardware Floor:** Apple Silicon **M5 / A19 Pro (`MTLGPUFamilyApple10`)**, forward-optimized for **M6 / A20 Pro (`MTLGPUFamilyApple11`)**
> **Verification Baseline:** Every API symbol verified against Xcode 27.2 SDK headers (`100%` macOS 27 / iOS 27 header parity for `MTLTensor.h`, `MTL4ComputePipeline.h`, `MPPTensorOpsMatMul2d.h`, `MPPTensorOpsConvolution2d.h`); all MSL 4.1 precision paths compiled, numerically validated, and benchmarked live on **Apple M6 (`macOS 27.2.1`)** and **Apple A19 Pro (`iOS 27.2.1`)**.

---

## Studio production build and offline Reference control

The runtime compiles for one UPCM layout at a time. The normal build requires Studio (tier 2) and binds four W8A8 projections per block with FP32 channel scales and SmoothQuant input scales. Device capabilities still determine the query/key precision and grid geometry. Heap selection remains independent of the model, with both 512 and 768 MiB paths supported. Compare each Studio output with its own heap baseline because the strip cache changes rounding.

`./scripts/build_offline_qc.sh` sets `UPCELLO_OFFLINE_QC` for Swift, Objective-C++ and Metal in a separate macOS build directory. That tool accepts tier 3 only. Its BF16 projection header is excluded from the production Swift package resources. Use [these verification commands](DEVELOPMENT.md#verify-reference-heap-parity) for all Reference measurements. Historical tables describe the measured build at the time.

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
| **`int8_t`** | **`int8_t` (unscaled)** | **`int32_t`** | No *(per-tok/ch FP32 epilogue)* | **BIT-EXACT** | **`2.16 ms` · `24.82 TOPS`** (up to **`32.00 TOPS`** static-`K` QKV in `v1.1.0`) | **PRIMARY Universal `Studio` (all 50 blocks across Mac, iPhone & iPad: `44.26 - 44.63 dB` PSNR / `0.9974 - 0.9975` MS-SSIM / `0.56 - 0.57` ΔE₀₀)** |
| **`bfloat`** | **`bfloat`** | **`float`** | N/A | **BIT-EXACT** | **`4.55 ms` · `11.80 TFLOPS`** | **`Reference` offline QC (`48.53 dB` PSNR) + FlashAttn + VAE** |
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
- `MTL4CommandQueue`, 2-slot double-buffered `MTL4CommandAllocator` + `MTL4CommandBuffer` (`1.54 ms` host overhead on M6), `MTL4ComputeCommandEncoder` (using `setArgumentTable:` - *no* `atStages:`), `MTL4ArgumentTable` (`setAddress:atIndex:`, `setResource:atBufferIndex:` for `MTLTensor.gpuResourceID`), `MTLResidencySet`, `MTL4Compiler` + mode-filtered persistent `MTL4Archive` (`upcello-mtl4archive-v3`, `115.5 ms` cold / `7.2 ms` warm on M6 Studio `768M`; `219.7 ms` cold / `2.37 ms` warm on iPhone 17 Pro `512M`), `MTL4CounterHeap` per-kernel GPU timestamps, and `MTL4ComputePipelineDescriptor.requiredThreadsPerThreadgroup` (mandatory for `cooperative_tensor`).
- **Aliased Heap & Unified Compute/Blit Barriers:** `barrierAfterEncoderStages:MTLStageDispatch | MTLStageBlit beforeEncoderStages:MTLStageDispatch | MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias`.
- **Watchdog-Safe Chunking:** Production 50-block DiT splits across **4 CBs (`13` blocks/CB: `0..12`, `13..25`, `26..38`, `39..49`)**; a full `1024²` tile submits **`13` CBs** on the `768 MiB` heap (`3` VAE Enc + `4` DiT + `6` VAE Dec) and **`15` CBs** on the `512 MiB` strip heap (`4` VAE Enc + `4` DiT + `7` VAE Dec), keeping every CB well below iOS/macOS GPU watchdog limits.
- **Hardware Note on `Int4` Offset Doubling (`UPCMContainer.mm` / `smoke`):** Although Studio uses INT8 projection weights and the offline control uses BF16, `verify-upcm --w4` and `UpcelloSmokeKernels` test `Int4(UE8M0)` where `MTLTensorBufferAttachments` doubles non-zero `offset` on `MTLTensorPlaneTypeData`; binding `newBufferWithBytesNoCopy:` at a `16 KiB`-aligned `offset = 0` with exact tensor byte length avoids both offset doubling and `MTLResidencySet` over-sizing.

#### First submission on macOS

The queue's weight residency set covers the entire UPCM container. Even a first command that only clears the tiling ring can wait for those pages. On Apple11 Macs running macOS 27.3 or later, the engine requests a read-only `MAP_SHARED` mapping for the immutable weight file. The descriptor stays `O_RDONLY`, the mapping stays `PROT_READ`, and the model store installs new files by replacement. Never modify a mapped model in place.

The first synchronous or overlapping submission starts one sequential `F_RDADVISE` pass on the existing background queue. It uses 32 MiB requests and checks cancellation between requests. The engine suppresses the individual slab hints in this mode. If the shared mapping fails, the engine retains the private mapping and sliding-window advice used on other systems. The Metal allocation, residency set, tile order and shader arithmetic stay the same.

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

On Apple11 Macs running macOS 27.3 or later, the FP16 Q/K path uses three dispatch changes. The engine selects them together at model load. See the [M6 measurements](../benchmarks/M6_DIT_KERNELS.md).

| Stage | Mac dispatch | Work per threadgroup |
|---|---|---|
| Studio and Reference fused QKV | 3,840 × 1, four adjacent head projections per token tile | 64 tokens × 128 channels, 128 threads |
| Studio and Reference FlashAttention | 1,280 × 1, all 64 query tiles of one head together | 64 queries × 128 keys per iteration, 128 threads |
| Reference BF16 `ff.out` | 320 × 1, two adjacent 256-column panels per token tile | 128 tokens × 256 channels, 512 threads |

The fused QKV kernels distinguish flat and 2D grids with `threadgroups_per_grid`. [Studio FlashAttention](../benchmarks/STUDIO_FLASHATTENTION_M6.md) initializes the row maximum, sum and accumulated output from the first block of 128 keys. The remaining 31 blocks use the same rescaling threshold and accumulation order. The Studio specialization requests loop unrolling by eight softmax rows and two key blocks. Offline Reference keeps the four-row loop and processes all 32 key blocks in one loop.

Reference selects the 16-SIMD-group matrix kernel and sets function constant 3 to mode 2. Only the first 256 threads load the gate, and all 512 threads participate in the barrier. The K dimension remains 10,240. Studio retains its grouped INT8 feed-forward projections.

Other devices keep the 60 × 64 QKV grid, 64 × 20 attention grid and 10 × 64 Reference output grid. The INT8 Q/K kernels are independent of the new schedule.

The FP16 Q/K DiT attention kernel shares a tile across four SIMD groups. Each group publishes its own rescale flag before the threadgroup barrier. All four flags inform the rescale decision. A final barrier protects the transition from row rescale factors to inverse normalization sums.

- **K1 and K1b.** Studio fuses FP32 LayerNorm (ε = 1e-5), baked AdaLN and SmoothQuant with per-token INT8 quantization. Each row has a scale of `absmax / 127`. After attention, `dit_quantize_tokens_2560` quantizes the BF16 output for the attention projection. The feed-forward input kernel produces its own grouped INT8 activations and FP32 scales after GELU.
- **K2 projections.** The fused QKV projection includes bias. The attention output projection rounds the gated residual to BF16 before adding the cross-attention bias and rounding again. The feed-forward input rounds to BF16 before the erf GELU. The output multiplies by the channel scale, rounds to BF16, applies the gate and adds the residual.
- **Studio feed-forward input.** Apple10 uses 256-channel groups. Apple11 computes 20 groups of 512 channels, each with one FP32 scale per token. On Apple11 Macs running macOS 27.3 or later, the [paired reduction](../benchmarks/STUDIO_FF_IN_M6.md) combines the two 256-channel panels after GELU and inverse smoothing. Each thread tracks four row maxima. It publishes a maximum whenever its slot changes rows and at the end of the loop. The actual cooperative tensor index determines the row. Other Apple11 paths still reduce each panel separately.
- **Studio feed-forward output.** On Apple11 Macs with macOS 27.3 or later, the [M6 schedule](../benchmarks/STUDIO_W8A8_M6.md) reads these scales directly from `actScaleGrp[group * 4096 + token]`. Other Apple11 paths stage all 20 × 64 scales in threadgroup memory. Both specializations share a 64 × 256 output tile and read the channel scales and gates from threadgroup memory. They multiply group zero first, then accumulate groups 1 through 19 in order with FP32 FMA.
- **`K3` (`dit_qk_rmsnorm_rope_split`):** Fused `QKV + RMSNorm + 3D RoPE` (`eps = 1.1920929e-7`, rounded to `bfloat`, interleaved FP32 3D RoPE from the `24 KiB` table), writing head-major `Q_hm`, `K_hm`, `V_hm` `[20, 4096, 128]`.
- **`K4` (DiT and VAE FlashAttention).** Studio uses FP16 queries and keys for DiT on Apple10 and on Apple11 Macs running macOS 27.3 or later. Earlier Apple11 Macs and Apple11 mobile devices retain hybrid INT8 Q/K. The fused projection, tensor views, attention kernel and scale bindings share one selection in `upcello_dit_uses_int8_qk`. The archive key includes the selected precision. Studio still uses W8A8 projection weights and the Apple11 G=512 feed-forward kernels. Reference uses the BF16 projection and writes FP16 Q/K. Both paths retain BF16 V and BF16 P×V. VAE attention uses eight SIMD groups. Reference uses four split-KV chunks on either heap. Studio uses eight chunks in strip mode and four on the larger heap.
- **`K5` (`dit_patchify_in_layer` & `dit_out_unpatchify_flow`):** `K5a` packs `(pT=1, pH=2, pW=2, C=16)` + `in_layer`; final `AdaLN` runs via `K1` (`mode 0`) followed by `K5b`, which runs `out_layer`, unpacks **`(C=16, pT=1, pH=2, pW=2)`**, and fuses `(z_lq - t * pred) / 0.3611` (**no `shift_factor`**).
- **`K6` (FLUX.1 VAE Kernels):** Native `bfloat` `mpp::tensor_ops::convolution2d` (`NHWC`/`HWIO`, **`19.34 TFLOPS` BF16** on Apple M6) with compile-time `(SRC_W, SRC_H)` zero-clipping, algebraically folded `2×2` VAE upsamplers (`5/9` fewer upsampler MACs), Studio-only asymmetric 255-level SiLU `INT8` `MPPTensorOpsConvolution2d` on `up1..3` (keeping `Reference`, `conv_in`, `conv_out`, and all encoder/upsampler layers 100% lossless `BF16`), centered `set_offsets` (`(x0, y0)` for S1 `pad=1`, `(2*x0+1, 2*y0+1)` for asymmetric `Downsample2D` `(0,1,0,1)`), deterministic two-stage parallel Chan's `GroupNorm(32, eps=1e-6)`, Split-KV FlashAttention `D=512`, and `16 × 64`-row strip-tiling with zero-recompute group-64 `INT8` strip caching for Studio. See [the M6 parity results](../benchmarks/REFERENCE_HEAP_M6.md) for Reference checks.
- **[Studio VAE on Apple11 Macs](../benchmarks/STUDIO_VAE_M6.md).** On macOS 27.3 or later, BF16 3×3 convolutions without fused GroupNorm use 128 channels × 16 columns × 4 rows. The INT8 decoder uses 64 channels × 16 columns × 8 rows. Both use four SIMD groups. BF16 convolutions emitting GroupNorm partials retain eight groups and the original 16 × 8 spatial partition. The attention kernel keeps the Q/K scales and running maximum local to each SIMD group. Its first group still updates the shared denominator in FP32. Earlier macOS versions, Apple10, mobile devices and offline Reference retain their existing schedules.
- **`K7` (`5` Tiling & Bicubic Kernels):** Keys Bicubic (`a = -0.75`, `align_corners = false`, 1:1 bypass at `×1`) + periodic Hann row-streaming circular `1024 × W_out × 4 × FP32` ring (`<= 128 MiB` at 8K), finalizing and clearing completed rows in `<= 256`-row chunks. Also runs GPU Keys Bicubic for oversized input caps, alpha planes, and ISO 21496-1 HDR Gain Maps.

---

## 4. `512 MiB` iOS Activation Heap and Strip-Tiled VAE

All DiT and VAE activations share a single aliased placement `MTLHeap` (`MTLStorageModePrivate`, `MTLHeapTypePlacement`):

- **512 MiB strip mode.** The strict BF16 high-resolution blocks cache 960 rows in 240 MiB. The remaining 64 rows are recomputed after their global statistics have been collected. Reference uses a three-pass, 16-strip schedule for the final upsampler and first 1024² decoder ResNet. Studio uses a separate group-64 INT8 strip cache. The placement capacity and process footprint are distinct measurements.
- **768 MiB desktop mode.** The last upsampler can write a full 512 MiB tensor. High-resolution ResNets use alternating scratch buffers. This schedule defines the target Reference bytes.

### Reference numerical order

Both heaps use the same four-way split-KV reduction and folded 2×2 upsampling phases. For a 64-row output strip, the middle upsampling pass generates 68 rows and selects the central 66 for the convolution halo. The final decoder convolutions emit GroupNorm partials in absolute 16 × 8 tile order. This preserves reduction order even when one heap crosses a strip boundary or recomputes the tail.

The 512 MiB decoder places 8,192 blocks × 32 groups × 16 bytes of partials at [506, 510) MiB. A 16-row temporary uses [501, 505) MiB after the 34-row activation retires. Before rows 960–1023 overwrite the partials, the engine copies the first 952 output rows' statistics to the retired cache at [384, 388) MiB. The last 72 output rows append to the same sequence. Alias barriers cover both dispatch and blit stages. No additional placement heap is needed.

Run [Reference heap parity](DEVELOPMENT.md#verify-reference-heap-parity) to check the raw outputs on target hardware. Studio's lossy strip cache has a separate quality standard.

---

## 5. Custom `.upcello` (`UPCM` v1) Container Format & Memory Budgets

### 5.1 Container Layout (`16 KiB` Region/Block Slabs, `128 B` Tensor Alignment)

- **Header (`0x0000`, `64 B`):** Magic `"UPCM\0\0\0\1"`, format version `1`, `tier_id` (`2` Studio, `3` Reference), `total_bytes`, UTF-8 JSON manifest `(offset, length)`, `16 MiB` `ChunkSHA256Table` `(chunk_size, chunk_count, table_offset)`, and `16 KiB`-aligned `payload_start_offset`. Every tensor entry records `dtype` (`MTLTensorDataType`), `shape`, `strides`, `128 B`-aligned `data_offset` / `ch_scale_offset` / `smooth_scale_offset`, and `group_id`.
- **Region 1 (`16 KiB` aligned, `~94 MB`):** `baked_timesteps[26]`, `24 KiB` static RoPE tables (`4 × [64, 24]` FP32), `block_cond_table[50][26,7,2560]` FP32, `out_cond_table[26,2,2560]` FP32, `in_layer` & `out_layer` BF16.
- **Region 2 (`16 KiB` aligned, `167.5 MB`):** Pre-transposed `HWIO` FLUX.1 VAE weights (dead `logvar` `16..31` pruned, fused mid-block QKV).
- **Region 3 (`50` `16 KiB`-aligned DiT block slabs):** Each block's fused `[7680, 2560]` QKV, `attn_out`, `ff_in`, `ff_out` (`K` innermost, `transpose_right = true`) + FP32 SmoothQuant / per-channel scales, mapped zero-copy via whole-file `mmap` -> `newBufferWithBytesNoCopy:` into `weightResidencySet`.

### 5.2 Canonical Memory Budgets & Measured Real-Silicon Baselines

See [`benchmarks/HISTORY.md`](../benchmarks/HISTORY.md) for full real-silicon receipts (`Apple M6 16 GB` & `iPhone 17 Pro 12 GB`):

| Tier (`UPCM` v1, `v1.1.0`) | Weights (`mmap`) | Activation Heap | Metal Working Set & Dirty Footprint | **Measured `1024²` Tile (Mean / Best)** | E2E PSNR / MS-SSIM vs. BF16 |
|---|---:|---:|---:|---:|---:|
| **`kandinsky-sr2-studio`** *(iPhone 17 Pro 12 GB, Default)* | `3.91 GiB` (`4.20 GB`, clean mmap) | `512 MiB` (Strip) | **`670.7 MiB`** dirty (`5.34 GiB` free) | **`6.83 s`** / **`6.55 s`** (`8.24` / `8.59 TF`) | **`44.63 dB`** · `0.9975` (`0.563` ΔE₀₀) |
| **`kandinsky-sr2-studio`** *(Mac M6 16 GB, Default)* | `3.91 GiB` (`4.20 GB`, clean mmap) | `768 MiB` (Full) | `5.1 GB` working set · **`935.6 MiB`** dirty RSS | **`2.49 s`** / **`2.48 s`** (`22.58` / `22.65 TF`) | **`44.26 dB`** · `0.9974` (`0.567` ΔE₀₀) |
| **`kandinsky-sr2-studio`** *(Mac M6 16 GB, Strip)* | `3.91 GiB` (`4.20 GB`, clean mmap) | `512 MiB` (Strip) | **`934.2 MiB`** dirty RSS (`+19 ms` vs 768M) | **`2.51 s`** / **`2.51 s`** (`22.40 TF`) | **`44.18 dB`** · `0.9974` (`0.571` ΔE₀₀) |
| **`kandinsky-sr2-reference`** *(Mac M6 16 GB, Offline QC)* | `7.57 GiB` (`8.13 GB`, clean mmap) | `768 MiB` (Full) | `9.0 GB` working set · **`887.9 MiB`** dirty RSS | **`3.73 s`** / **`3.72 s`** (`15.09 TF`) | **`48.53 dB`** · `0.9986` (`0.414` ΔE₀₀) |

---

## 6. iOS 27 Background GPU Continuation & Thermal Governor (`iPhoneOS27.2.sdk` Verified)

- **`BackgroundTasks.framework` Contract (`IOSBackgroundWork.swift`):**
  - `BGContinuedProcessingTaskRequest.Resources` contains **only `.default` and `.gpu`** (no `.inference`). Guard with `BGTaskScheduler.supportedResources.contains(.gpu)` and set `request.requiredResources = .gpu` + `request.strategy = .queue`.
  - Entitlement: include **`com.apple.developer.background-tasks.continued-processing.gpu`** only (omit ANE-only `.inference`).
  - Submission: call **`try await BGTaskScheduler.shared.submitTaskRequest(request)`** off the main thread and update `task.progress` + `task.updateTitle(_:subtitle:)` on every tile.
  - Expiration: cooperative `Task` cancellation halts cleanly at the active tile boundary while atomic per-tile checkpoints (`UpcelloTileCheckpointStore`) preserve completed tiles + Hann blend ring state on disk (`0.0` float diff on resume).
- **Thermal Governor (`ThermalPolicy.swift`):** `.nominal`/`.fair` run at full speed; `.serious` inserts a deterministic `140 ms` cooldown pause at each tile boundary; `.critical` persists the atomic tile checkpoint and pauses cleanly (`UpcelloEngineError.pausedForThermal`) until thermal recovery.
