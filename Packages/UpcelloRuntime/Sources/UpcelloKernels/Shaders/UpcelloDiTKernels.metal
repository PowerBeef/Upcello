#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Shared Exact Math Helpers (Kandinsky-ImageSR-2.0 Mathematical Invariants)
// ============================================================================

// Abramowitz & Stegun 7.1.26 minimax rational erf(x): max error < 1.5e-7 across R.
static inline float dit_exact_erf(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * exp(-ax * ax);
    return sign * y;
}

static inline float dit_exact_gelu(float x) {
    return 0.5f * x * (1.0f + dit_exact_erf(x * 0.7071067811865475244f));
}

// ============================================================================
// Phase 1C Specialization Function Constants (MTL4SpecializedFunctionDescriptor)
// ============================================================================
constant uint32_t kDitEpilogueMode [[function_constant(0)]]; // 0=store, 1=gelu, 2=res+xattn, 3=res
constant bool     kDitHasBias      [[function_constant(1)]]; // true for QKV & AttnOut
constant uint32_t kDitStaticK      [[function_constant(2)]]; // 2560 or 10240 (0=dynamic fallback)
constant uint32_t kDitSwizzleMode  [[function_constant(3)]]; // 0=2D_lin, 1=1D_Ngrp4

// ============================================================================
// K5a: Asymmetric Patchify (pT=1, pH=2, pW=2, C=16) + visual_embeddings.in_layer
//      Vectorized 16-token-per-TG bfloat4 weight-cached implementation (D6)
// ============================================================================
// Input:  z_lq [16, 128, 128] FP32 (NCHW)
// Output: x_res [4096, 2560] BF16 (row-major [S=4096, D=2560])
// Grid:   threadgroups = (40, 256, 1), threadsPerThreadgroup = (64, 1, 1)
//         (each TG handles 16 tokens [tg.y*16 .. +16) and 64 output channels [tg.x*64 .. +64),
//          loading each weight row once into registers and reusing across all 16 tokens)
kernel void dit_patchify_in_layer(
    device const float*  z_lq   [[buffer(0)]], // [16, 128, 128] FP32
    device const bfloat* w_in   [[buffer(1)]], // [2560, 64] BF16 (64 innermost, 128B aligned)
    device const bfloat* b_in   [[buffer(2)]], // [2560] BF16
    device bfloat*       x_res  [[buffer(3)]], // [4096, 2560] BF16
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float4 patch4[16][16]; // 16 tokens x 64 floats = 4 KiB
    const uint sBase = tgid.y * 16u;

    // Pack in exact (pT=1, pH=2, pW=2, C=16) order: idx = (dy*2 + dx)*16 + c
    const uint dy = (tid >> 5) & 1u;
    const uint dx = (tid >> 4) & 1u;
    const uint c  = tid & 15u;
    for (uint ts = 0u; ts < 16u; ++ts) {
        const uint s = sBase + ts;
        const uint py = s >> 6;
        const uint px = s & 63u;
        const uint latIdx = c * 16384u + (py * 2u + dy) * 128u + (px * 2u + dx);
        reinterpret_cast<threadgroup float*>(patch4[ts])[tid] = float(bfloat(z_lq[latIdx]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n = tgid.x * 64u + tid;
    device const bfloat4* wRow4 = reinterpret_cast<device const bfloat4*>(w_in + n * 64u);
    const float bVal = float(b_in[n]);
    float4 wCache[16];
    #pragma clang loop unroll(full)
    for (uint k4 = 0u; k4 < 16u; ++k4) {
        wCache[k4] = float4(wRow4[k4]);
    }
    for (uint ts = 0u; ts < 16u; ++ts) {
        float acc = bVal;
        #pragma clang loop unroll(full)
        for (uint k4 = 0u; k4 < 16u; ++k4) {
            const float4 p4 = patch4[ts][k4];
            const float4 w4 = wCache[k4];
            acc += p4.x * w4.x;
            acc += p4.y * w4.y;
            acc += p4.z * w4.z;
            acc += p4.w * w4.w;
        }
        x_res[(sBase + ts) * 2560u + n] = bfloat(acc);
    }
}

// ============================================================================
// K1: Fused FP32 LayerNorm(eps=1e-5, no affine) + Pre-Baked AdaLN
//     + Optional SmoothQuant W8A8 Dynamic Per-Token Quantizer
// ============================================================================
// mode == 0: BF16 output only (Reference tier -> out_bf16)
// mode == 1: SmoothQuant dynamic per-token int8 (Studio tier -> out_i8 + act_scale[s])
// Grid: threadgroups = (4096, 1, 1), threadsPerThreadgroup = (256, 1, 1) (8 SIMD groups)
struct K1Params {
    uint32_t dim;       // 2560 or 10240
    uint32_t mode;      // 0=BF16, 1=SmoothQuant i8
    uint32_t inStride;  // row stride of in_bf16 (2560 or 10368)
    uint32_t outStride; // row stride of out_i8 (2560 or 10368)
};

kernel void dit_adaln_quant(
    device const bfloat* x_res        [[buffer(0)]], // [4096, 2560] BF16
    device const float*  shift_vec    [[buffer(1)]], // [2560] FP32
    device const float*  scale1_vec   [[buffer(2)]], // [2560] FP32 (scale + 1.0 pre-baked!)
    device const float*  smooth_scale [[buffer(3)]], // [2560] FP32 (used when mode == 1)
    device bfloat*       out_bf16     [[buffer(4)]], // [4096, 2560] BF16 (mode == 0)
    device int8_t*       out_i8       [[buffer(5)]], // [4096, 2560] int8 (mode == 1)
    device float*        act_scale    [[buffer(6)]], // [4096] FP32 (mode == 1)
    constant K1Params&   params       [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_scratch[2560];
    threadgroup float sg_sum[8];
    threadgroup float sg_sq[8];
    threadgroup float sg_max[8];

    const uint s = tgid;
    device const bfloat* xRow = x_res + s * 2560u;

    // Pass 1: Read x[s, 0..2559] into TG scratch & compute FP32 mean/var
    float local_sum = 0.0f;
    float local_sq  = 0.0f;
    for (uint d = tid; d < 2560u; d += 256u) {
        float v = float(xRow[d]);
        tg_scratch[d] = v;
        local_sum += v;
        local_sq  += v * v;
    }
    local_sum = simd_sum(local_sum);
    local_sq  = simd_sum(local_sq);
    if (lane == 0u) {
        sg_sum[sg] = local_sum;
        sg_sq[sg]  = local_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = 0.0f;
    float var  = 0.0f;
    if (sg == 0u) {
        float s_val = (lane < 8u) ? sg_sum[lane] : 0.0f;
        float q_val = (lane < 8u) ? sg_sq[lane]  : 0.0f;
        mean = simd_sum(s_val) / 2560.0f;
        float ex2 = simd_sum(q_val) / 2560.0f;
        var = max(ex2 - mean * mean, 0.0f);
        if (lane == 0u) {
            sg_sum[0] = mean;
            sg_sq[0]  = rsqrt(var + 1e-5f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mean = sg_sum[0];
    const float inv_std = sg_sq[0];

    if (params.mode == 0u) {
        // Reference BF16 output
        device bfloat* oRow = out_bf16 + s * 2560u;
        for (uint d = tid; d < 2560u; d += 256u) {
            float normed = (tg_scratch[d] - mean) * inv_std;
            oRow[d] = bfloat(normed * scale1_vec[d] + shift_vec[d]);
        }
        return;
    }

    // mode == 1: SmoothQuant W8A8 dynamic per-token quantization
    float local_max = 0.0f;
    for (uint d = tid; d < 2560u; d += 256u) {
        float normed = (tg_scratch[d] - mean) * inv_std;
        float h_bf = float(bfloat(normed * scale1_vec[d] + shift_vec[d]));
        float v_s = h_bf / smooth_scale[d];
        tg_scratch[d] = v_s;
        local_max = max(local_max, fabs(v_s));
    }
    local_max = simd_max(local_max);
    if (lane == 0u) sg_max[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m = (lane < 8u) ? sg_max[lane] : 0.0f;
        float row_max = simd_max(m);
        if (lane == 0u) {
            float sc = max(row_max, 1e-8f) / 127.0f;
            sg_max[0] = sc;
            act_scale[s] = sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = 1.0f / sg_max[0];
    device int8_t* qRow = out_i8 + s * 2560u;
    for (uint d = tid; d < 2560u; d += 256u) {
        float qf = clamp(rint(tg_scratch[d] * inv_sc), -127.0f, 127.0f);
        qRow[d] = int8_t(qf);
    }
}

// ============================================================================
// K1b: Standalone Per-Token Dynamic Quantizer (SmoothQuant W8A8)
//      Used before `attn.out` (K=2560, stride=2560) and `ff.out` (K=10240, stride=10368)
//      Vectorized bfloat4/float4/char4 loads & stores with de-aliased row strides (D1)
// ============================================================================
// Grid: threadgroups = (4096, 1, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void dit_quantize_tokens(
    device const bfloat* in_bf16      [[buffer(0)]], // [4096, inStride] BF16
    device const float*  smooth_scale [[buffer(1)]], // [K] FP32
    device int8_t*       out_i8       [[buffer(2)]], // [4096, outStride] int8
    device float*        act_scale    [[buffer(3)]], // [4096] FP32
    constant K1Params&   params       [[buffer(4)]], // dim=2560/10240, inStride/outStride=2560/10368
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_max[8];
    const uint s = tgid;
    const uint K = params.dim;
    device const bfloat* inRow  = in_bf16 + s * params.inStride;
    device int8_t*       outRow = out_i8 + s * params.outStride;

    // Pass 1: find absmax of x / smooth_scale
    float local_max = 0.0f;
    for (uint d = tid; d < K; d += 256u) {
        float v = float(inRow[d]) / smooth_scale[d];
        local_max = max(local_max, fabs(v));
    }
    local_max = simd_max(local_max);
    if (lane == 0u) sg_max[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m = (lane < 8u) ? sg_max[lane] : 0.0f;
        float row_max = simd_max(m);
        if (lane == 0u) {
            float sc = max(row_max, 1e-8f) / 127.0f;
            sg_max[0] = sc;
            act_scale[s] = sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = 1.0f / sg_max[0];
    for (uint d = tid; d < K; d += 256u) {
        float v = float(inRow[d]) / smooth_scale[d];
        outRow[d] = int8_t(clamp(rint(v * inv_sc), -127.0f, 127.0f));
    }
}

// ============================================================================
// K2: Specialized Apple10/11 Neural Accelerator `matmul2d` Projections (D1 + D6)
//     - Static K extents (`2560`, `10240`) for OS 27.0 `_v2` specialization
//     - Wide `32x256 4sg` / `64x128 4sg` / `64x256 8sg` tiles + de-aliased `10368` stride
//     - Function-constant epilogue specialization (zero runtime branches / dead GELU elim)
//     - Cooperative `cBf.store(tC)` for write-only projections (`QKV`, `FF_In`)
//     - Minimal TG-cached scales/gates for `FF_Out` (`W8A8` 2.1 KiB, `BF16` 1.0 KiB)
//     - 1D N-group=4 L2/SLC tile swizzle for `W8A8 FF_In`, native 2D raster for others
// ============================================================================
struct K2Params {
    uint32_t N;
    uint32_t M;
    uint32_t outStride;
    uint32_t reserved;
};

template <uint32_t MT, uint32_t NT>
static inline uint2 dit_compute_tile_mn(uint2 tgid, uint32_t N, uint32_t M) {
    if (kDitSwizzleMode == 0u) {
        return tgid;
    }
    // 1D N-group=4 schedule (grid = (tilesN * tilesM, 1, 1)): keeps 4xNT weight columns hot in L2/SLC
    constexpr uint32_t kGroupN = 4u;
    const uint32_t tilesN = N / NT;
    const uint32_t tilesM = M / MT;
    const uint32_t linear = tgid.x;
    const uint32_t groupSize = kGroupN * tilesM;
    const uint32_t groupIdx = linear / groupSize;
    const uint32_t inGroup = linear % groupSize;
    const uint32_t firstN = groupIdx * kGroupN;
    const uint32_t widthN = min(kGroupN, tilesN - firstN);
    return uint2(firstN + (inGroup % widthN), inGroup / widthN);
}

// ---- W8A8 Write-Only Projections (`QKV`: ep0+bias, `FF_In`: ep1 GELU) ----
template <int MT, int NT, int NSG, size_t KEXT>
static inline void dit_w8a8_store_core(
    tensor<device int8_t, dextents<int32_t, 2>> A_i8,
    tensor<device int8_t, dextents<int32_t, 2>> B_i8,
    tensor<device bfloat, dextents<int32_t, 2>> C_ten,
    device const float* actScale,
    device const float* chScale,
    device const bfloat* bias,
    constant K2Params& params,
    uint2 tgid)
{
    const uint2 tm = dit_compute_tile_mn<uint32_t(MT), uint32_t(NT)>(tgid, params.N, params.M);
    const uint32_t mBase = tm.y * uint32_t(MT);
    const uint32_t nBase = tm.x * uint32_t(NT);

    constexpr auto desc = matmul2d_descriptor(
        MT, NT, static_cast<int>(KEXT),
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA = A_i8.slice<KEXT, MT>(0, static_cast<int32_t>(mBase));
    auto tB = B_i8.slice<KEXT, NT>(0, static_cast<int32_t>(nBase));
    auto tC = C_ten.slice<NT, MT>(static_cast<int32_t>(nBase), static_cast<int32_t>(mBase));

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    op.run(tA, tB, cT);

    auto cBf = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint32_t n = nBase + uint32_t(idx[0]);
            const uint32_t m = mBase + uint32_t(idx[1]);
            float v = float(cT[i]) * actScale[m] * chScale[n];
            if (kDitHasBias) {
                v += float(bias[n]);
            }
            if (kDitEpilogueMode == 1u) {
                cBf[i] = bfloat(dit_exact_gelu(float(bfloat(v))));
            } else {
                cBf[i] = bfloat(v);
            }
        }
    }
    cBf.store(tC);
}

kernel void dit_matmul_w8a8_32x256_store(
    tensor<device int8_t, dextents<int32_t, 2>> A_i8     [[buffer(0)]],
    tensor<device int8_t, dextents<int32_t, 2>> B_i8     [[buffer(1)]],
    tensor<device bfloat, dextents<int32_t, 2>> C_ten    [[buffer(2)]],
    device const float*                         actScale [[buffer(3)]],
    device const float*                         chScale  [[buffer(4)]],
    device const bfloat*                        bias     [[buffer(5)]],
    constant K2Params&                          params   [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (kDitStaticK == 2560u) {
        dit_w8a8_store_core<32, 256, 4, 2560>(A_i8, B_i8, C_ten, actScale, chScale, bias, params, tgid);
    } else if (kDitStaticK == 10240u) {
        dit_w8a8_store_core<32, 256, 4, 10240>(A_i8, B_i8, C_ten, actScale, chScale, bias, params, tgid);
    } else {
        dit_w8a8_store_core<32, 256, 4, dynamic_extent>(A_i8, B_i8, C_ten, actScale, chScale, bias, params, tgid);
    }
}

// ---- W8A8 Residual Projection (`AttnOut`: 64x128 4sg, ep2 bias+gate+xattn, 0B TG) ----
template <int MT, int NT, int NSG, size_t KEXT>
static inline void dit_w8a8_res_core(
    tensor<device int8_t, dextents<int32_t, 2>> A_i8,
    tensor<device int8_t, dextents<int32_t, 2>> B_i8,
    device bfloat* C_raw,
    device const float* actScale,
    device const float* chScale,
    device const bfloat* bias,
    device const float* gate,
    device const float* xattnBias,
    constant K2Params& params,
    uint2 tgid)
{
    const uint2 tm = dit_compute_tile_mn<uint32_t(MT), uint32_t(NT)>(tgid, params.N, params.M);
    const uint32_t mBase = tm.y * uint32_t(MT);
    const uint32_t nBase = tm.x * uint32_t(NT);

    constexpr auto desc = matmul2d_descriptor(
        MT, NT, static_cast<int>(KEXT),
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA = A_i8.slice<KEXT, MT>(0, static_cast<int32_t>(mBase));
    auto tB = B_i8.slice<KEXT, NT>(0, static_cast<int32_t>(nBase));

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    op.run(tA, tB, cT);

    const uint32_t outStride = params.outStride;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint32_t n = nBase + uint32_t(idx[0]);
            const uint32_t m = mBase + uint32_t(idx[1]);
            float v = float(cT[i]) * actScale[m] * chScale[n];
            if (kDitHasBias) {
                v += float(bias[n]);
            }
            const float x0 = float(C_raw[m * outStride + n]);
            const bfloat x1 = bfloat(x0 + gate[n] * float(bfloat(v)));
            if (kDitEpilogueMode == 2u) {
                // Exact PyTorch BF16 rounding between residual and xattn_bias!
                C_raw[m * outStride + n] = bfloat(float(x1) + xattnBias[n]);
            } else {
                C_raw[m * outStride + n] = x1;
            }
        }
    }
}

kernel void dit_matmul_w8a8_64x128_res(
    tensor<device int8_t, dextents<int32_t, 2>> A_i8      [[buffer(0)]],
    tensor<device int8_t, dextents<int32_t, 2>> B_i8      [[buffer(1)]],
    device bfloat*                              C_raw     [[buffer(2)]],
    device const float*                         actScale  [[buffer(3)]],
    device const float*                         chScale   [[buffer(4)]],
    device const bfloat*                        bias      [[buffer(5)]],
    device const float*                         gate      [[buffer(6)]],
    device const float*                         xattnBias [[buffer(7)]],
    constant K2Params&                          params    [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (kDitStaticK == 2560u) {
        dit_w8a8_res_core<64, 128, 4, 2560>(A_i8, B_i8, C_raw, actScale, chScale, bias, gate, xattnBias, params, tgid);
    } else if (kDitStaticK == 10240u) {
        dit_w8a8_res_core<64, 128, 4, 10240>(A_i8, B_i8, C_raw, actScale, chScale, bias, gate, xattnBias, params, tgid);
    } else {
        dit_w8a8_res_core<64, 128, 4, dynamic_extent>(A_i8, B_i8, C_raw, actScale, chScale, bias, gate, xattnBias, params, tgid);
    }
}

// ---- W8A8 Residual Projection with TG-Cached Scales/Gate (`FF_Out`: 32x256 4sg, ep3, 2.1 KiB TG) ----
template <size_t KEXT>
static inline void dit_w8a8_ffout_tg_core(
    tensor<device int8_t, dextents<int32_t, 2>> A_i8,
    tensor<device int8_t, dextents<int32_t, 2>> B_i8,
    device bfloat* C_raw,
    device const float* actScale,
    device const float* chScale,
    device const float* gate,
    constant K2Params& params,
    uint2 tgid,
    uint tid,
    threadgroup float* tgAct,
    threadgroup float* tgCh,
    threadgroup float* tgGate)
{
    const uint2 tm = dit_compute_tile_mn<32u, 256u>(tgid, params.N, params.M);
    const uint32_t mBase = tm.y * 32u;
    const uint32_t nBase = tm.x * 256u;

    constexpr auto desc = matmul2d_descriptor(
        32, 256, static_cast<int>(KEXT),
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = A_i8.slice<KEXT, 32>(0, static_cast<int32_t>(mBase));
    auto tB = B_i8.slice<KEXT, 256>(0, static_cast<int32_t>(nBase));

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    op.run(tA, tB, cT);

    // Cooperatively cache actScale[32], chScale[256], gate[256] (2,176 B total TG memory)
    if (tid < 32u) {
        tgAct[tid] = actScale[mBase + tid];
    }
    tgCh[tid] = chScale[nBase + tid];
    tgCh[tid + 128u] = chScale[nBase + tid + 128u];
    tgGate[tid] = gate[nBase + tid];
    tgGate[tid + 128u] = gate[nBase + tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t outStride = params.outStride;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint32_t ln = uint32_t(idx[0]);
            const uint32_t lm = uint32_t(idx[1]);
            const float v = float(cT[i]) * tgAct[lm] * tgCh[ln];
            const uint32_t off = (mBase + lm) * outStride + (nBase + ln);
            const float x0 = float(C_raw[off]);
            C_raw[off] = bfloat(x0 + tgGate[ln] * float(bfloat(v)));
        }
    }
}

kernel void dit_matmul_w8a8_32x256_res_tg(
    tensor<device int8_t, dextents<int32_t, 2>> A_i8     [[buffer(0)]],
    tensor<device int8_t, dextents<int32_t, 2>> B_i8     [[buffer(1)]],
    device bfloat*                              C_raw    [[buffer(2)]],
    device const float*                         actScale [[buffer(3)]],
    device const float*                         chScale  [[buffer(4)]],
    device const float*                         gate     [[buffer(5)]],
    constant K2Params&                          params   [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float tgAct[32];
    threadgroup float tgCh[256];
    threadgroup float tgGate[256];
    if (kDitStaticK == 10240u) {
        dit_w8a8_ffout_tg_core<10240>(A_i8, B_i8, C_raw, actScale, chScale, gate, params, tgid, tid, tgAct, tgCh, tgGate);
    } else if (kDitStaticK == 2560u) {
        dit_w8a8_ffout_tg_core<2560>(A_i8, B_i8, C_raw, actScale, chScale, gate, params, tgid, tid, tgAct, tgCh, tgGate);
    } else {
        dit_w8a8_ffout_tg_core<dynamic_extent>(A_i8, B_i8, C_raw, actScale, chScale, gate, params, tgid, tid, tgAct, tgCh, tgGate);
    }
}

// ---- BF16 Write-Only Projections (`QKV`: ep0+bias, `FF_In`: ep1 GELU, 32x256 4sg) ----
template <int MT, int NT, int NSG, size_t KEXT>
static inline void dit_bf16_store_core(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16,
    tensor<device bfloat, dextents<int32_t, 2>> B_bf16,
    tensor<device bfloat, dextents<int32_t, 2>> C_ten,
    device const bfloat* bias,
    constant K2Params& params,
    uint2 tgid)
{
    const uint2 tm = dit_compute_tile_mn<uint32_t(MT), uint32_t(NT)>(tgid, params.N, params.M);
    const uint32_t mBase = tm.y * uint32_t(MT);
    const uint32_t nBase = tm.x * uint32_t(NT);

    constexpr auto desc = matmul2d_descriptor(
        MT, NT, static_cast<int>(KEXT),
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA = A_bf16.slice<KEXT, MT>(0, static_cast<int32_t>(mBase));
    auto tB = B_bf16.slice<KEXT, NT>(0, static_cast<int32_t>(nBase));
    auto tC = C_ten.slice<NT, MT>(static_cast<int32_t>(nBase), static_cast<int32_t>(mBase));

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);

    auto cBf = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint32_t n = nBase + uint32_t(idx[0]);
            float v = cT[i];
            if (kDitHasBias) {
                v += float(bias[n]);
            }
            if (kDitEpilogueMode == 1u) {
                cBf[i] = bfloat(dit_exact_gelu(float(bfloat(v))));
            } else {
                cBf[i] = bfloat(v);
            }
        }
    }
    cBf.store(tC);
}

kernel void dit_matmul_bf16_32x256_store(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16 [[buffer(0)]],
    tensor<device bfloat, dextents<int32_t, 2>> B_bf16 [[buffer(1)]],
    tensor<device bfloat, dextents<int32_t, 2>> C_ten  [[buffer(2)]],
    device const bfloat*                        bias   [[buffer(3)]],
    constant K2Params&                          params [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (kDitStaticK == 2560u) {
        dit_bf16_store_core<32, 256, 4, 2560>(A_bf16, B_bf16, C_ten, bias, params, tgid);
    } else if (kDitStaticK == 10240u) {
        dit_bf16_store_core<32, 256, 4, 10240>(A_bf16, B_bf16, C_ten, bias, params, tgid);
    } else {
        dit_bf16_store_core<32, 256, 4, dynamic_extent>(A_bf16, B_bf16, C_ten, bias, params, tgid);
    }
}

// ---- BF16 Residual Projection (`AttnOut`: 32x256 4sg, ep2 bias+gate+xattn, 0B TG) ----
template <int MT, int NT, int NSG, size_t KEXT>
static inline void dit_bf16_res_core(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16,
    tensor<device bfloat, dextents<int32_t, 2>> B_bf16,
    device bfloat* C_raw,
    device const bfloat* bias,
    device const float* gate,
    device const float* xattnBias,
    constant K2Params& params,
    uint2 tgid)
{
    const uint2 tm = dit_compute_tile_mn<uint32_t(MT), uint32_t(NT)>(tgid, params.N, params.M);
    const uint32_t mBase = tm.y * uint32_t(MT);
    const uint32_t nBase = tm.x * uint32_t(NT);

    constexpr auto desc = matmul2d_descriptor(
        MT, NT, static_cast<int>(KEXT),
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA = A_bf16.slice<KEXT, MT>(0, static_cast<int32_t>(mBase));
    auto tB = B_bf16.slice<KEXT, NT>(0, static_cast<int32_t>(nBase));

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);

    const uint32_t outStride = params.outStride;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint32_t n = nBase + uint32_t(idx[0]);
            const uint32_t m = mBase + uint32_t(idx[1]);
            float v = cT[i];
            if (kDitHasBias) {
                v += float(bias[n]);
            }
            const float x0 = float(C_raw[m * outStride + n]);
            const bfloat x1 = bfloat(x0 + gate[n] * float(bfloat(v)));
            if (kDitEpilogueMode == 2u) {
                C_raw[m * outStride + n] = bfloat(float(x1) + xattnBias[n]);
            } else {
                C_raw[m * outStride + n] = x1;
            }
        }
    }
}

kernel void dit_matmul_bf16_32x256_res(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16    [[buffer(0)]],
    tensor<device bfloat, dextents<int32_t, 2>> B_bf16    [[buffer(1)]],
    device bfloat*                              C_raw     [[buffer(2)]],
    device const bfloat*                        bias      [[buffer(3)]],
    device const float*                         gate      [[buffer(4)]],
    device const float*                         xattnBias [[buffer(5)]],
    constant K2Params&                          params    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (kDitStaticK == 2560u) {
        dit_bf16_res_core<32, 256, 4, 2560>(A_bf16, B_bf16, C_raw, bias, gate, xattnBias, params, tgid);
    } else if (kDitStaticK == 10240u) {
        dit_bf16_res_core<32, 256, 4, 10240>(A_bf16, B_bf16, C_raw, bias, gate, xattnBias, params, tgid);
    } else {
        dit_bf16_res_core<32, 256, 4, dynamic_extent>(A_bf16, B_bf16, C_raw, bias, gate, xattnBias, params, tgid);
    }
}

// ---- BF16 Residual Projection with TG-Cached Gate (`FF_Out`: 64x256 8sg, ep3, 1.0 KiB TG) ----
template <size_t KEXT>
static inline void dit_bf16_ffout_tg_core(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16,
    tensor<device bfloat, dextents<int32_t, 2>> B_bf16,
    device bfloat* C_raw,
    device const float* gate,
    constant K2Params& params,
    uint2 tgid,
    uint tid,
    threadgroup float* tgGate)
{
    const uint2 tm = dit_compute_tile_mn<64u, 256u>(tgid, params.N, params.M);
    const uint32_t mBase = tm.y * 64u;
    const uint32_t nBase = tm.x * 256u;

    constexpr auto desc = matmul2d_descriptor(
        64, 256, static_cast<int>(KEXT),
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tA = A_bf16.slice<KEXT, 64>(0, static_cast<int32_t>(mBase));
    auto tB = B_bf16.slice<KEXT, 256>(0, static_cast<int32_t>(nBase));

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);

    // 256 threads load 256 gate floats in 1 coalesced vector transaction (1,024 B TG memory)
    tgGate[tid] = gate[nBase + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t outStride = params.outStride;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint32_t ln = uint32_t(idx[0]);
            const uint32_t lm = uint32_t(idx[1]);
            const uint32_t off = (mBase + lm) * outStride + (nBase + ln);
            const float x0 = float(C_raw[off]);
            C_raw[off] = bfloat(x0 + tgGate[ln] * float(bfloat(cT[i])));
        }
    }
}

kernel void dit_matmul_bf16_64x256_res_tg(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16 [[buffer(0)]],
    tensor<device bfloat, dextents<int32_t, 2>> B_bf16 [[buffer(1)]],
    device bfloat*                              C_raw  [[buffer(2)]],
    device const float*                         gate   [[buffer(3)]],
    constant K2Params&                          params [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float tgGate[256];
    if (kDitStaticK == 10240u) {
        dit_bf16_ffout_tg_core<10240>(A_bf16, B_bf16, C_raw, gate, params, tgid, tid, tgGate);
    } else if (kDitStaticK == 2560u) {
        dit_bf16_ffout_tg_core<2560>(A_bf16, B_bf16, C_raw, gate, params, tgid, tid, tgGate);
    } else {
        dit_bf16_ffout_tg_core<dynamic_extent>(A_bf16, B_bf16, C_raw, gate, params, tgid, tid, tgGate);
    }
}

// ============================================================================
// K3: Fused QKV Head-Major Split + Per-Head FP32 QK-RMSNorm (eps=finfo(f32).eps)
//     + Static 3D Interleaved RoPE (axes_dims=[32,48,48], T=0 identity)
// ============================================================================
// Input:  qkv [4096, 7680] BF16 (Q=[0..2560), K=[2560..5120), V=[5120..7680))
// Output: Q_hm, K_hm, V_hm each [20, 4096, 128] BF16 (head-major!)
// Grid:   threadgroups = (20, 4096, 1), threadsPerThreadgroup = (32, 1, 1) (1 SIMD group per (head, token))
kernel void dit_qk_rmsnorm_rope_split(
    device const bfloat* qkv         [[buffer(0)]], // [4096, 7680] BF16
    device const bfloat* q_norm_w    [[buffer(1)]], // [128] BF16
    device const bfloat* k_norm_w    [[buffer(2)]], // [128] BF16
    device const float*  rope_cos_h  [[buffer(3)]], // [64, 24] FP32
    device const float*  rope_sin_h  [[buffer(4)]], // [64, 24] FP32
    device const float*  rope_cos_w  [[buffer(5)]], // [64, 24] FP32
    device const float*  rope_sin_w  [[buffer(6)]], // [64, 24] FP32
    device bfloat*       Q_hm        [[buffer(7)]], // [20, 4096, 128] BF16
    device bfloat*       K_hm        [[buffer(8)]], // [20, 4096, 128] BF16
    device bfloat*       V_hm        [[buffer(9)]], // [20, 4096, 128] BF16
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;        // 0..19
    const uint s = tgid.y;        // 0..4095
    const uint py = s >> 6;       // 0..63
    const uint px = s & 63u;      // 0..63

    device const bfloat* qSrc = qkv + s * 7680u + h * 128u;
    device const bfloat* kSrc = qSrc + 2560u;
    device const bfloat* vSrc = qSrc + 5120u;

    const uint dstOff = (h * 4096u + s) * 128u;
    device bfloat* qDst = Q_hm + dstOff;
    device bfloat* kDst = K_hm + dstOff;
    device bfloat* vDst = V_hm + dstOff;

    // Each lane handles 2 adjacent pairs (4 consecutive elements: d0 = lane*4 + 0..3)
    const uint d0 = lane * 4u;
    float qv[4], kv[4];
    float q_sq = 0.0f, k_sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        uint d = d0 + j;
        qv[j] = float(qSrc[d]);
        kv[j] = float(kSrc[d]);
        q_sq += qv[j] * qv[j];
        k_sq += kv[j] * kv[j];
        // V has no norm and no RoPE — copy straight to head-major V_hm
        vDst[d] = vSrc[d];
    }

    constexpr float kF32Eps = 1.1920928955078125e-7f; // torch.finfo(torch.float32).eps
    const float q_inv = rsqrt(simd_sum(q_sq) * (1.0f / 128.0f) + kF32Eps);
    const float k_inv = rsqrt(simd_sum(k_sq) * (1.0f / 128.0f) + kF32Eps);

    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        uint d = d0 + j;
        // Match PyTorch: rmsnorm returns BF16 before RoPE casts to FP32
        qv[j] = float(bfloat(qv[j] * q_inv * float(q_norm_w[d])));
        kv[j] = float(bfloat(kv[j] * k_inv * float(k_norm_w[d])));
    }

    // Apply interleaved 3D RoPE in FP32 to the 2 pairs owned by this lane:
    //   lanes 0..7   -> dims 0..31   (T=0: identity!)
    //   lanes 8..19  -> dims 32..79  (H: pairs 0..23 -> pairIdx = (d0 - 32)/2 + p)
    //   lanes 20..31 -> dims 80..127 (W: pairs 0..23 -> pairIdx = (d0 - 80)/2 + p)
    if (d0 >= 32u && d0 < 80u) {
        const uint pBase = (d0 - 32u) >> 1;
        #pragma clang loop unroll(full)
        for (uint p = 0; p < 2u; ++p) {
            float c = rope_cos_h[py * 24u + pBase + p];
            float sn = rope_sin_h[py * 24u + pBase + p];
            float qe = qv[2u * p], qo = qv[2u * p + 1u];
            qv[2u * p]      = qe * c - qo * sn;
            qv[2u * p + 1u] = qe * sn + qo * c;
            float ke = kv[2u * p], ko = kv[2u * p + 1u];
            kv[2u * p]      = ke * c - ko * sn;
            kv[2u * p + 1u] = ke * sn + ko * c;
        }
    } else if (d0 >= 80u) {
        const uint pBase = (d0 - 80u) >> 1;
        #pragma clang loop unroll(full)
        for (uint p = 0; p < 2u; ++p) {
            float c = rope_cos_w[px * 24u + pBase + p];
            float sn = rope_sin_w[px * 24u + pBase + p];
            float qe = qv[2u * p], qo = qv[2u * p + 1u];
            qv[2u * p]      = qe * c - qo * sn;
            qv[2u * p + 1u] = qe * sn + qo * c;
            float ke = kv[2u * p], ko = kv[2u * p + 1u];
            kv[2u * p]      = ke * c - ko * sn;
            kv[2u * p + 1u] = ke * sn + ko * c;
        }
    }

    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        qDst[d0 + j] = bfloat(qv[j]);
        kDst[d0 + j] = bfloat(kv[j]);
    }
}

// ============================================================================
// K4: Single-SIMD-Group Metal 4.1 FlashAttention (D = 128, S = 4096, H = 20)
// ============================================================================
// Verified MSL 4.1 contract:
//   - 4 SIMD groups per TG (128 threads, requiredThreadsPerThreadgroup = (128, 1, 1))
//   - Each SIMD group handles 16 query rows (`Bq = 16`, 64 query rows per TG)
//   - Direct hardware-accelerated MTLTensor slices (`Bk = 64`, 64 iterations for S=4096)
//     with zero manual TG copy loops and zero cross-SIMD threadgroup barriers!
//   - Only `8.3 KiB` TG memory (`tgP[4][16 * 64]`) -> high core occupancy
//   - `reduce_rows` with explicit `reduction_operation_identity<float>::max_identity`!
//   - Writes directly to token-major `O_out [4096, 2560]` BF16 (fusing head concat!)
// Grid: threadgroups = (S / 64 = 64, H = 20, 1), threadsPerThreadgroup = (128, 1, 1)
kernel void dit_flash_attention_d128(
    tensor<device bfloat, dextents<int32_t, 2>> Q_all [[buffer(0)]], // [128, H*S]
    tensor<device bfloat, dextents<int32_t, 2>> K_all [[buffer(1)]], // [128, H*S]
    tensor<device bfloat, dextents<int32_t, 2>> V_all [[buffer(2)]], // [128, H*S]
    device bfloat*                              O_out [[buffer(3)]], // [S, 2560] token-major BF16!
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    constexpr int32_t S = 4096;
    constexpr int32_t Bk = 64;
    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f; // (1/sqrt(128)) * log2(e)

    const int32_t head = int32_t(tgid.y);
    const int32_t qBase = head * S + int32_t(tgid.x) * 64 + int32_t(sg) * 16;
    const int32_t kvHeadBase = head * S;

    // Per-SIMD-group P staging tile: 4 x [16, 64] BF16 = 8 KiB total TG memory (layout-agnostic for opPV)
    threadgroup bfloat tgP[4][16 * Bk];
    auto tP_tg = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(tgP[sg], dextents<int32_t, 2>(Bk, 16));

    constexpr auto descQK = matmul2d_descriptor(
        16, Bk, 128,
        /*transpose_left=*/false, /*transpose_right=*/true,
        /*relaxed_precision=*/false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<descQK, execution_simdgroup> opQK;

    constexpr auto descPV = matmul2d_descriptor(
        16, 128, Bk,
        /*transpose_left=*/false, /*transpose_right=*/false,
        /*relaxed_precision=*/false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<descPV, execution_simdgroup> opPV;

    auto tQ = Q_all.slice<128, 16>(0, qBase);
    auto kSlice0 = K_all.slice<128, Bk>(0, kvHeadBase);
    auto vSlice0 = V_all.slice<128, Bk>(0, kvHeadBase);

    // Cooperative tensors for online softmax state & output accumulator
    auto sT  = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), float>();
    auto mTile = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), float>();
    auto lTile = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), float>();

    auto mRunning = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), float>();
    auto lRunning = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), float>();
    auto scaleRow = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), float>();

    auto oAcc = opPV.get_destination_cooperative_tensor<decltype(tP_tg), decltype(vSlice0), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < mRunning.get_capacity(); ++i) {
        if (mRunning.is_valid_element(i)) {
            mRunning[i] = -INFINITY;
            lRunning[i] = 0.0f;
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
        if (oAcc.is_valid_element(i)) {
            oAcc[i] = 0.0f;
        }
    }

    // Small per-SIMD TG arrays (16 floats/SIMD = 256 B total) for row-wise online softmax stats.
    // IMPORTANT: row_reduction_destination_cooperative_tensor has RANK == 1 (`midx[0]`, NOT `midx[1]`)!
    threadgroup float tgRowScale[4][16];
    threadgroup float tgRowMax[4][16];
    threadgroup float tgRowInvL[4][16];

    for (int32_t kStart = 0; kStart < S; kStart += Bk) {
        auto kSlice = K_all.slice<128, Bk>(0, kvHeadBase + kStart);
        auto vSlice = V_all.slice<128, Bk>(0, kvHeadBase + kStart);

        // 1. S = Q * K^T -> [16, 64] FP32 (direct hardware tensor DMA from L1/L2)
        opQK.run(tQ, kSlice, sT);

        // 2. Row max in FP32 with explicit -INFINITY/lowest identity!
        reduce_rows(sT, mTile, reduction_operation::max, reduction_operation_identity<float>::max_identity);

        // 3. Update running max & publish per-row rescale factor into tgRowScale[sg][row]
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < mTile.get_capacity(); ++i) {
            if (mTile.is_valid_element(i)) {
                auto midx = mTile.get_multidimensional_index(i);
                int32_t row = midx[0];
                float mNew = max(mRunning[i], mTile[i] * kScaleLog2E);
                float alpha = (mRunning[i] == -INFINITY) ? 0.0f : exp2(mRunning[i] - mNew);
                mRunning[i] = mNew;
                scaleRow[i] = alpha;
                tgRowMax[sg][row] = mNew;
                tgRowScale[sg][row] = alpha;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Rescale existing O_acc by alpha[row]
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
            if (oAcc.is_valid_element(i)) {
                auto oidx = oAcc.get_multidimensional_index(i);
                oAcc[i] *= tgRowScale[sg][oidx[1]];
            }
        }

        // 5. P = exp2(S * scale_log2e - mNew) -> FP32 (for sum) & BF16 into tgP[sg][row*Bk + col]
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) {
                auto sidx = sT.get_multidimensional_index(i);
                float rowMax = tgRowMax[sg][sidx[1]];
                float p = (rowMax == -INFINITY) ? 0.0f : exp2(sT[i] * kScaleLog2E - rowMax);
                sT[i] = p;
                tgP[sg][uint32_t(sidx[1]) * uint32_t(Bk) + uint32_t(sidx[0])] = bfloat(p);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 6. Row sum of P and update lRunning
        reduce_rows(sT, lTile, reduction_operation::sum, reduction_operation_identity<float>::sum_identity);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < lTile.get_capacity(); ++i) {
            if (lTile.is_valid_element(i)) {
                lRunning[i] = lRunning[i] * scaleRow[i] + lTile[i];
            }
        }

        // 7. O_acc += P_tg * V_dev (direct hardware tensor DMA from L1/L2)
        opPV.run(tP_tg, vSlice, oAcc);
    }

    // Publish 1 / lRunning[row] for final normalization
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < lRunning.get_capacity(); ++i) {
        if (lRunning.is_valid_element(i)) {
            auto lidx = lRunning.get_multidimensional_index(i);
            tgRowInvL[sg][lidx[0]] = 1.0f / max(lRunning[i], 1e-20f);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Normalize & store directly into token-major O_out [4096, 2560] BF16!
    const uint32_t qTokenBase = tgid.x * 64u + sg * 16u;
    const uint32_t headChanBase = tgid.y * 128u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
        if (oAcc.is_valid_element(i)) {
            auto oidx = oAcc.get_multidimensional_index(i);
            uint32_t token = qTokenBase + uint32_t(oidx[1]);
            uint32_t chan = headChanBase + uint32_t(oidx[0]);
            O_out[token * 2560u + chan] = bfloat(oAcc[i] * tgRowInvL[sg][oidx[1]]);
        }
    }
}

// ============================================================================
// K5b: Final out_layer Linear [4096, 2560] -> [4096, 64]
//      + CRITICAL ASYMMETRIC UNPATCHIFY (C=16, pT=1, pH=2, pW=2)
//      + 1-Step Rectified Flow Update (NO shift_factor! ONLY scaling_factor=0.3611!)
//      Vectorized 256-thread TG-cached bfloat4 + simd_sum implementation (D6)
// ============================================================================
// Grid: threadgroups = (4096, 1, 1), threadsPerThreadgroup = (256, 1, 1) (8 SIMD groups)
//       Each SIMD group reduces 8 output channels across K=2560 via coalesced bfloat4 + simd_sum
struct K5bParams {
    float timestep;
    float invScalingFactor; // 1.0f / 0.3611f
};

kernel void dit_out_unpatchify_flow(
    device const bfloat* h_out       [[buffer(0)]], // [4096, 2560] BF16 (post final AdaLN)
    device const bfloat* w_out       [[buffer(1)]], // [64, 2560] BF16 (128B aligned)
    device const bfloat* b_out       [[buffer(2)]], // [64] BF16
    device const float*  z_lq        [[buffer(3)]], // [16, 128, 128] FP32 (NCHW)
    device float*        pred_nchw   [[buffer(4)]], // [16, 128, 128] FP32 (for parity / diagnostics)
    device float*        z_hr_nchw   [[buffer(5)]], // [16, 128, 128] FP32
    device bfloat*       dec_in_nhwc [[buffer(6)]], // [128, 128, 16] BF16 (ready for VAE Decoder!)
    constant K5bParams&  params      [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat4 tgH4[640]; // 2560 BF16 = 5 KiB
    const uint s = tgid;           // 0..4095

    device const bfloat4* hRow4 = reinterpret_cast<device const bfloat4*>(h_out + s * 2560u);
    for (uint i = tid; i < 640u; i += 256u) {
        tgH4[i] = hRow4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint py = s >> 6;
    const uint px = s & 63u;
    for (uint j = 0u; j < 8u; ++j) {
        const uint ch = sg * 8u + j;
        device const bfloat4* wRow4 = reinterpret_cast<device const bfloat4*>(w_out + ch * 2560u);
        float4 acc4 = float4(0.0f);
        for (uint k4 = lane; k4 < 640u; k4 += 32u) {
            acc4 = fma(float4(tgH4[k4]), float4(wRow4[k4]), acc4);
        }
        const float sum = simd_sum((acc4.x + acc4.y) + (acc4.z + acc4.w));
        if (lane == 0u) {
            const float predVal = float(bfloat(float(b_out[ch]) + sum));

            // ASYMMETRIC UNPATCHIFY: (C=16, pT=1, pH=2, pW=2) -> ch = c*4 + dy*2 + dx!
            const uint c  = ch >> 2;
            const uint dy = (ch >> 1) & 1u;
            const uint dx = ch & 1u;
            const uint ly = py * 2u + dy;
            const uint lx = px * 2u + dx;

            const uint nchwIdx = c * 16384u + ly * 128u + lx;
            const float zhr = z_lq[nchwIdx] - params.timestep * predVal;

            pred_nchw[nchwIdx] = predVal;
            z_hr_nchw[nchwIdx] = zhr;
            dec_in_nhwc[(ly * 128u + lx) * 16u + c] = bfloat(zhr * params.invScalingFactor);
        }
    }
}
