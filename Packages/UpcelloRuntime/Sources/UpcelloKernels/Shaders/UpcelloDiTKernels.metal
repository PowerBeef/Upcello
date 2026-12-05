#include <metal_stdlib>
#include <metal_packed_numeric>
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
// Phase 1C + Phase 2 Specialization Function Constants
// ============================================================================
constant uint32_t kDitEpilogueMode [[function_constant(0)]]; // 0=store, 1=gelu, 2=res+xattn, 3=res
constant bool     kDitHasBias      [[function_constant(1)]]; // true for QKV & AttnOut
constant uint32_t kDitStaticK      [[function_constant(2)]]; // 2560 or 10240 (0=dynamic fallback)
constant uint32_t kDitSwizzleMode  [[function_constant(3)]]; // 0=2D_lin, 1=1D_Ngrp4, 2=1D_Ngrp2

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
// K1 (D5): Register-Resident FP32 LayerNorm(eps=1e-5, no affine) + Pre-Baked AdaLN
//          + Optional SmoothQuant W8A8 Dynamic Per-Token Quantizer
//          - 160 threads (5 SIMD groups) x 4 bfloat4 = 2560 elements exact!
//          - 60 B TG memory (down from 10.3 KiB -> 172x reduction, max occupancy!)
//          - Pre-inverted inv_smooth_scale (FP64->FP32) + hardware metal::pack<char>
// ============================================================================
// mode == 0: BF16 output only (Reference tier -> out_bf16)
// mode == 1: SmoothQuant dynamic per-token int8 (Studio tier -> out_i8 + act_scale[s])
// Grid: threadgroups = (4096, 1, 1), threadsPerThreadgroup = (160, 1, 1) (5 SIMD groups)
struct K1Params {
    uint32_t dim;       // 2560 or 10240
    uint32_t mode;      // 0=BF16, 1=SmoothQuant i8
    uint32_t inStride;  // row stride of in_bf16 (2560 or 10368)
    uint32_t outStride; // row stride of out_i8 (2560 or 10368)
};

kernel void dit_adaln_quant(
    device const bfloat* x_res            [[buffer(0)]], // [4096, 2560] BF16
    device const float*  shift_vec        [[buffer(1)]], // [2560] FP32
    device const float*  scale1_vec       [[buffer(2)]], // [2560] FP32 (scale + 1.0 pre-baked!)
    device const float*  inv_smooth_scale [[buffer(3)]], // [2560] FP32 (1.0 / smooth_scale, mode == 1)
    device bfloat*       out_bf16         [[buffer(4)]], // [4096, 2560] BF16 (mode == 0)
    device int8_t*       out_i8           [[buffer(5)]], // [4096, 2560] int8 (mode == 1)
    device float*        act_scale        [[buffer(6)]], // [4096] FP32 (mode == 1)
    constant K1Params&   params           [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sum[5];
    threadgroup float sg_sq[5];
    threadgroup float sg_max[5];

    const uint s = tgid;
    device const bfloat4* xRow4 = reinterpret_cast<device const bfloat4*>(x_res + s * 2560u);

    // Pass 1: Read x[s, 0..2559] into 16 registers (4 x float4) & compute FP32 mean/var
    float4 x4[4];
    float local_sum = 0.0f;
    float local_sq  = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const float4 v = float4(xRow4[tid + k * 160u]);
        x4[k] = v;
        local_sum += (v.x + v.y) + (v.z + v.w);
        local_sq  += dot(v, v);
    }
    local_sum = simd_sum(local_sum);
    local_sq  = simd_sum(local_sq);
    if (lane == 0u) {
        sg_sum[sg] = local_sum;
        sg_sq[sg]  = local_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float s_val = (lane < 5u) ? sg_sum[lane] : 0.0f;
        const float q_val = (lane < 5u) ? sg_sq[lane]  : 0.0f;
        const float mean = simd_sum(s_val) * (1.0f / 2560.0f);
        const float ex2  = simd_sum(q_val) * (1.0f / 2560.0f);
        const float var  = max(ex2 - mean * mean, 0.0f);
        if (lane == 0u) {
            sg_sum[0] = mean;
            sg_sq[0]  = rsqrt(var + 1e-5f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean    = sg_sum[0];
    const float inv_std = sg_sq[0];

    device const packed_float4* scale1_4 = reinterpret_cast<device const packed_float4*>(scale1_vec);
    device const packed_float4* shift_4  = reinterpret_cast<device const packed_float4*>(shift_vec);

    if (params.mode == 0u) {
        // Reference BF16 output
        device bfloat4* oRow4 = reinterpret_cast<device bfloat4*>(out_bf16 + s * 2560u);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint d4 = tid + k * 160u;
            const float4 normed = (x4[k] - mean) * inv_std;
            oRow4[d4] = bfloat4(fma(normed, float4(scale1_4[d4]), float4(shift_4[d4])));
        }
        return;
    }

    // mode == 1: SmoothQuant W8A8 dynamic per-token quantization (register-resident)
    device const packed_float4* invSq_4 = reinterpret_cast<device const packed_float4*>(inv_smooth_scale);
    float local_max = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const uint d4 = tid + k * 160u;
        const float4 normed = (x4[k] - mean) * inv_std;
        const float4 h_bf = float4(bfloat4(fma(normed, float4(scale1_4[d4]), float4(shift_4[d4]))));
        const float4 v_s = h_bf * float4(invSq_4[d4]);
        x4[k] = v_s;
        const float4 av = fabs(v_s);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    }
    local_max = simd_max(local_max);
    if (lane == 0u) sg_max[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float m = (lane < 5u) ? sg_max[lane] : 0.0f;
        const float row_max = simd_max(m);
        if (lane == 0u) {
            const float sc = max(row_max, 1e-8f) * (1.0f / 127.0f);
            sg_max[0] = 1.0f / sc;
            act_scale[s] = sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = sg_max[0];
    device packed_char4* qRow4 = reinterpret_cast<device packed_char4*>(out_i8 + s * 2560u);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const uint d4 = tid + k * 160u;
        qRow4[d4] = metal::pack<char, rounding_mode::to_nearest_even, saturation_mode::symmetric_saturate>(x4[k] * inv_sc).as_storage_type();
    }
}

// ============================================================================
// K1b-2560 (D5): Single-Pass Register-Resident Dynamic Quantizer for attn.out (K=2560)
//                Reads bufOBF16 ONCE into registers (halves DRAM reads vs 2-pass K1b!)
//                Grid: (4096, 1, 1), threadsPerThreadgroup = (160, 1, 1) (5 SIMD groups)
// ============================================================================
kernel void dit_quantize_tokens_2560(
    device const bfloat* in_bf16          [[buffer(0)]], // [4096, 2560] BF16
    device const float*  inv_smooth_scale [[buffer(1)]], // [2560] FP32 (1.0 / smooth_scale)
    device int8_t*       out_i8           [[buffer(2)]], // [4096, 2560] int8
    device float*        act_scale        [[buffer(3)]], // [4096] FP32
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_max[5];
    const uint s = tgid;
    device const bfloat4*       inRow4  = reinterpret_cast<device const bfloat4*>(in_bf16 + s * 2560u);
    device const packed_float4* invSq_4 = reinterpret_cast<device const packed_float4*>(inv_smooth_scale);

    float4 v4[4];
    float local_max = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const uint d4 = tid + k * 160u;
        const float4 vs = float4(inRow4[d4]) * float4(invSq_4[d4]);
        v4[k] = vs;
        const float4 av = fabs(vs);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    }
    local_max = simd_max(local_max);
    if (lane == 0u) sg_max[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float m = (lane < 5u) ? sg_max[lane] : 0.0f;
        const float row_max = simd_max(m);
        if (lane == 0u) {
            const float sc = max(row_max, 1e-8f) * (1.0f / 127.0f);
            sg_max[0] = 1.0f / sc;
            act_scale[s] = sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = sg_max[0];
    device packed_char4* outRow4 = reinterpret_cast<device packed_char4*>(out_i8 + s * 2560u);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const uint d4 = tid + k * 160u;
        outRow4[d4] = metal::pack<char, rounding_mode::to_nearest_even, saturation_mode::symmetric_saturate>(v4[k] * inv_sc).as_storage_type();
    }
}

// ============================================================================
// K1b: Standalone Per-Token Dynamic Quantizer (SmoothQuant W8A8, general K)
//      Vectorized bfloat4 + pre-inverted inv_smooth_scale + metal::pack<char>
// ============================================================================
// Grid: threadgroups = (4096, 1, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void dit_quantize_tokens(
    device const bfloat* in_bf16          [[buffer(0)]], // [4096, inStride] BF16
    device const float*  inv_smooth_scale [[buffer(1)]], // [K] FP32 (1.0 / smooth_scale)
    device int8_t*       out_i8           [[buffer(2)]], // [4096, outStride] int8
    device float*        act_scale        [[buffer(3)]], // [4096] FP32
    constant K1Params&   params           [[buffer(4)]], // dim=2560/10240, inStride/outStride=2560/10368
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_max[8];
    const uint s = tgid;
    const uint K4 = params.dim >> 2;
    device const bfloat4*       inRow4  = reinterpret_cast<device const bfloat4*>(in_bf16 + s * params.inStride);
    device const packed_float4* invSq_4 = reinterpret_cast<device const packed_float4*>(inv_smooth_scale);
    device packed_char4*        outRow4 = reinterpret_cast<device packed_char4*>(out_i8 + s * params.outStride);

    float local_max = 0.0f;
    for (uint d4 = tid; d4 < K4; d4 += 256u) {
        const float4 vs = float4(inRow4[d4]) * float4(invSq_4[d4]);
        const float4 av = fabs(vs);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    }
    local_max = simd_max(local_max);
    if (lane == 0u) sg_max[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float m = (lane < 8u) ? sg_max[lane] : 0.0f;
        const float row_max = simd_max(m);
        if (lane == 0u) {
            const float sc = max(row_max, 1e-8f) * (1.0f / 127.0f);
            sg_max[0] = 1.0f / sc;
            act_scale[s] = sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = sg_max[0];
    for (uint d4 = tid; d4 < K4; d4 += 256u) {
        const float4 vs = float4(inRow4[d4]) * float4(invSq_4[d4]);
        outRow4[d4] = metal::pack<char, rounding_mode::to_nearest_even, saturation_mode::symmetric_saturate>(vs * inv_sc).as_storage_type();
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
    // 1D N-group L2/SLC schedule (grid = (tilesN * tilesM, 1, 1)):
    // swz1 -> kGroupN=4, swz2 -> kGroupN=2
    const uint32_t kGroupN = (kDitSwizzleMode == 2u) ? 2u : 4u;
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
// Phase 2C (D2): Fused Studio W8A8 ff_in -> exact erf GELU -> G=256 Dynamic INT8
//                + Grouped G=256 Studio W8A8 ff_out (32x128 4-SG swz1, Apple10 fast path!)
// ============================================================================
kernel void dit_matmul_w8a8_ff_in_g256(
    tensor<device int8_t, dextents<int32_t, 2>> A_i8           [[buffer(0)]],
    tensor<device int8_t, dextents<int32_t, 2>> B_i8           [[buffer(1)]],
    device int8_t*                              out_i8         [[buffer(2)]],
    device float*                               actScaleGrp    [[buffer(3)]],
    device const float*                         actScale       [[buffer(4)]],
    device const float*                         chScale        [[buffer(5)]],
    device const float*                         invSmoothScale [[buffer(6)]],
    constant K2Params&                          params         [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float tgAct[64];
    threadgroup float tgCh[256];
    threadgroup float tgInvSq[256];
    threadgroup atomic_uint tgRowMaxBits[64];

    const uint2 tm = dit_compute_tile_mn<64u, 256u>(tgid, params.N, params.M);
    const uint32_t mBase = tm.y * 64u;
    const uint32_t nBase = tm.x * 256u;

    constexpr auto desc = matmul2d_descriptor(
        64, 256, 2560,
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tA = A_i8.slice<2560, 64>(0, static_cast<int32_t>(mBase));
    auto tB = B_i8.slice<2560, 256>(0, static_cast<int32_t>(nBase));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    op.run(tA, tB, cT);

    if (tid < 64u) {
        tgAct[tid] = actScale[mBase + tid];
        atomic_store_explicit(&tgRowMaxBits[tid], 0u, memory_order_relaxed);
    }
    tgCh[tid] = chScale[nBase + tid];
    tgInvSq[tid] = invSmoothScale[nBase + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t lastLm = 0xFFFFFFFFu;
    uint32_t curBits = 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint32_t ln = uint32_t(idx[0]);
            const uint32_t lm = uint32_t(idx[1]);
            const float v = float(cT[i]) * tgAct[lm] * tgCh[ln];
            const float g = dit_exact_gelu(float(bfloat(v)));
            const float vSmooth = g * tgInvSq[ln];
            cT[i] = as_type<int32_t>(vSmooth);
            const uint32_t bits = as_type<uint32_t>(fabs(vSmooth));
            if (lm == lastLm) {
                curBits = max(curBits, bits);
            } else {
                if (lastLm != 0xFFFFFFFFu) {
                    atomic_fetch_max_explicit(&tgRowMaxBits[lastLm], curBits, memory_order_relaxed);
                }
                lastLm = lm;
                curBits = bits;
            }
        }
    }
    if (lastLm != 0xFFFFFFFFu) {
        atomic_fetch_max_explicit(&tgRowMaxBits[lastLm], curBits, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const float rowMax = as_type<float>(atomic_load_explicit(&tgRowMaxBits[tid], memory_order_relaxed));
        const float sc = max(rowMax, 1e-8f) * (1.0f / 127.0f);
        actScaleGrp[tm.x * 4096u + (mBase + tid)] = sc;
        tgAct[tid] = 1.0f / sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t outStride = params.outStride;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint32_t ln = uint32_t(idx[0]);
            const uint32_t lm = uint32_t(idx[1]);
            const float vSmooth = as_type<float>(cT[i]);
            out_i8[(mBase + lm) * outStride + (nBase + ln)] =
                int8_t(clamp(rint(vSmooth * tgAct[lm]), -127.0f, 127.0f));
        }
    }
}

kernel void dit_matmul_w8a8_ff_out_g256_32x128(
    tensor<device int8_t, dextents<int32_t, 2>> A_i8        [[buffer(0)]],
    tensor<device int8_t, dextents<int32_t, 2>> B_i8        [[buffer(1)]],
    device bfloat*                              C_raw       [[buffer(2)]],
    device const float*                         actScaleGrp [[buffer(3)]],
    device const float*                         chScale     [[buffer(4)]],
    device const float*                         gate        [[buffer(5)]],
    constant K2Params&                          params      [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float tgActAll[40][32]; // 5.0 KiB (non-aliasing 2D array for LLVM hoisting!)
    threadgroup float tgCh[128];        // 0.5 KiB
    threadgroup float tgGate[128];      // 0.5 KiB -> 6.0 KiB total TG (3 TGs/core!)

    const uint2 tm = dit_compute_tile_mn<32u, 128u>(tgid, params.N, params.M);
    const uint32_t mBase = tm.y * 32u;
    const uint32_t nBase = tm.x * 128u;

    for (uint32_t idx = tid; idx < 40u * 32u; idx += 128u) {
        const uint32_t g  = idx >> 5;
        const uint32_t lm = idx & 31u;
        tgActAll[g][lm] = actScaleGrp[g * 4096u + (mBase + lm)];
    }
    tgCh[tid] = chScale[nBase + tid];
    tgGate[tid] = gate[nBase + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        32, 128, 256,
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = A_i8.slice<256, 32>(0, static_cast<int32_t>(mBase));
    auto tB0 = B_i8.slice<256, 128>(0, static_cast<int32_t>(nBase));
    auto cI32 = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), int32_t>();
    auto cAcc = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();

    op.run(tA0, tB0, cI32);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cI32.get_capacity(); ++i) {
        if (cI32.is_valid_element(i)) {
            auto idx = cI32.get_multidimensional_index(i);
            cAcc[i] = float(cI32[i]) * tgActAll[0][uint32_t(idx[1])];
        }
    }

    for (uint32_t g = 1u; g < 40u; ++g) {
        auto tA = A_i8.slice<256, 32>(static_cast<int32_t>(g * 256u), static_cast<int32_t>(mBase));
        auto tB = B_i8.slice<256, 128>(static_cast<int32_t>(g * 256u), static_cast<int32_t>(nBase));
        op.run(tA, tB, cI32);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cI32.get_capacity(); ++i) {
            if (cI32.is_valid_element(i)) {
                auto idx = cI32.get_multidimensional_index(i);
                cAcc[i] = fma(float(cI32[i]), tgActAll[g][uint32_t(idx[1])], cAcc[i]);
            }
        }
    }

    const uint32_t outStride = params.outStride;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) {
            auto idx = cAcc.get_multidimensional_index(i);
            const uint32_t ln = uint32_t(idx[0]);
            const uint32_t lm = uint32_t(idx[1]);
            const float v = cAcc[i] * tgCh[ln];
            const uint32_t off = (mBase + lm) * outStride + (nBase + ln);
            const float x0 = float(C_raw[off]);
            C_raw[off] = bfloat(x0 + tgGate[ln] * float(bfloat(v)));
        }
    }
}

// ============================================================================
// Phase 3B (Target 2): Fused Studio W8A8 ff_in -> exact erf GELU -> G=512 Dynamic INT8
//                      + Grouped G=512 Studio W8A8 ff_out (64x256 8-SG swz2, 20 groups!)
//   - ff_in (64x512 = 2x(64x256) 8-SG swz2, 1,280 TGs, 4.5 KiB TG, 64 regs/thr):
//     2x input A reuse + BM=64 2x weight B reuse; writes 40.5 MiB INT8 to bufHBF16[0..40.5M)
//     + 320 KiB actScaleGrp[20, 4096] at +44M (0 B extra heap).
//   - ff_out (64x256 8-SG swz2, 640 TGs = 8 exact waves on 40-core M5 Max, 7.0 KiB TG):
//     BM=64 BN=256 doubles both weight B and activation A reuse (AI 102.4 vs 51.2 OPS/B
//     for 62 GB/s A19 Pro!) and halves K-groups from 40 (G=256) to 20 (G=512), beating
//     Phase 2 32x128 on Apple M6 while keeping isolated Studio PSNR within -0.045 dB!
// ============================================================================
kernel void dit_matmul_w8a8_ff_in_g512(
    tensor<device int8_t, dextents<int32_t, 2>> A_i8           [[buffer(0)]],
    tensor<device int8_t, dextents<int32_t, 2>> B_i8           [[buffer(1)]],
    device int8_t*                              out_i8         [[buffer(2)]],
    device float*                               actScaleGrp    [[buffer(3)]],
    device const float*                         actScale       [[buffer(4)]],
    device const float*                         chScale        [[buffer(5)]],
    device const float*                         invSmoothScale [[buffer(6)]],
    constant K2Params&                          params         [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float tgAct[64];
    threadgroup float tgCh[512];
    threadgroup float tgInvSq[512];
    threadgroup atomic_uint tgRowMaxBits[64];

    const uint2 tm = dit_compute_tile_mn<64u, 512u>(tgid, params.N, params.M);
    const uint32_t mBase = tm.y * 64u;
    const uint32_t nBase = tm.x * 512u;

    constexpr auto desc = matmul2d_descriptor(
        64, 256, 2560,
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tA  = A_i8.slice<2560, 64>(0, static_cast<int32_t>(mBase));
    auto tB0 = B_i8.slice<2560, 256>(0, static_cast<int32_t>(nBase));
    auto tB1 = B_i8.slice<2560, 256>(0, static_cast<int32_t>(nBase + 256u));

    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB0), int32_t>();
    auto c0 = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
    op.run(tA, tB0, cT);

    if (tid < 64u) {
        tgAct[tid] = actScale[mBase + tid];
        atomic_store_explicit(&tgRowMaxBits[tid], 0u, memory_order_relaxed);
    }
    tgCh[tid] = chScale[nBase + tid];
    tgCh[tid + 256u] = chScale[nBase + 256u + tid];
    tgInvSq[tid] = invSmoothScale[nBase + tid];
    tgInvSq[tid + 256u] = invSmoothScale[nBase + 256u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t lastLm = 0xFFFFFFFFu;
    uint32_t curBits = 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint32_t ln = uint32_t(idx[0]);
            const uint32_t lm = uint32_t(idx[1]);
            const float v = float(cT[i]) * tgAct[lm] * tgCh[ln];
            const float g = dit_exact_gelu(float(bfloat(v)));
            const float vSmooth = g * tgInvSq[ln];
            c0[i] = vSmooth;
            const uint32_t bits = as_type<uint32_t>(fabs(vSmooth));
            if (lm == lastLm) {
                curBits = max(curBits, bits);
            } else {
                if (lastLm != 0xFFFFFFFFu) {
                    atomic_fetch_max_explicit(&tgRowMaxBits[lastLm], curBits, memory_order_relaxed);
                }
                lastLm = lm;
                curBits = bits;
            }
        }
    }
    if (lastLm != 0xFFFFFFFFu) {
        atomic_fetch_max_explicit(&tgRowMaxBits[lastLm], curBits, memory_order_relaxed);
    }

    op.run(tA, tB1, cT);

    lastLm = 0xFFFFFFFFu;
    curBits = 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint32_t ln = uint32_t(idx[0]);
            const uint32_t lm = uint32_t(idx[1]);
            const float v = float(cT[i]) * tgAct[lm] * tgCh[256u + ln];
            const float g = dit_exact_gelu(float(bfloat(v)));
            const float vSmooth = g * tgInvSq[256u + ln];
            cT[i] = as_type<int32_t>(vSmooth);
            const uint32_t bits = as_type<uint32_t>(fabs(vSmooth));
            if (lm == lastLm) {
                curBits = max(curBits, bits);
            } else {
                if (lastLm != 0xFFFFFFFFu) {
                    atomic_fetch_max_explicit(&tgRowMaxBits[lastLm], curBits, memory_order_relaxed);
                }
                lastLm = lm;
                curBits = bits;
            }
        }
    }
    if (lastLm != 0xFFFFFFFFu) {
        atomic_fetch_max_explicit(&tgRowMaxBits[lastLm], curBits, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const float rowMax = as_type<float>(atomic_load_explicit(&tgRowMaxBits[tid], memory_order_relaxed));
        const float sc = max(rowMax, 1e-8f) * (1.0f / 127.0f);
        actScaleGrp[tm.x * 4096u + (mBase + tid)] = sc;
        tgAct[tid] = 1.0f / sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t outStride = params.outStride;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            const uint32_t ln = uint32_t(idx[0]);
            const uint32_t lm = uint32_t(idx[1]);
            out_i8[(mBase + lm) * outStride + (nBase + ln)] =
                int8_t(clamp(rint(c0[i] * tgAct[lm]), -127.0f, 127.0f));
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint32_t ln = uint32_t(idx[0]);
            const uint32_t lm = uint32_t(idx[1]);
            const float vSmooth = as_type<float>(cT[i]);
            out_i8[(mBase + lm) * outStride + (nBase + 256u + ln)] =
                int8_t(clamp(rint(vSmooth * tgAct[lm]), -127.0f, 127.0f));
        }
    }
}

kernel void dit_matmul_w8a8_ff_out_g512_64x256_8sg(
    tensor<device int8_t, dextents<int32_t, 2>> A_i8        [[buffer(0)]],
    tensor<device int8_t, dextents<int32_t, 2>> B_i8        [[buffer(1)]],
    device bfloat*                              C_raw       [[buffer(2)]],
    device const float*                         actScaleGrp [[buffer(3)]],
    device const float*                         chScale     [[buffer(4)]],
    device const float*                         gate        [[buffer(5)]],
    constant K2Params&                          params      [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float tgActAll[20][64]; // 5.0 KiB (local non-aliasing 2D array for LLVM hoisting!)
    threadgroup float tgCh[256];        // 1.0 KiB
    threadgroup float tgGate[256];      // 1.0 KiB -> 7.0 KiB total TG!

    const uint2 tm = dit_compute_tile_mn<64u, 256u>(tgid, params.N, params.M);
    const uint32_t mBase = tm.y * 64u;
    const uint32_t nBase = tm.x * 256u;

    for (uint32_t idx = tid; idx < 20u * 64u; idx += 256u) {
        const uint32_t g  = idx >> 6;
        const uint32_t lm = idx & 63u;
        tgActAll[g][lm] = actScaleGrp[g * 4096u + (mBase + lm)];
    }
    tgCh[tid] = chScale[nBase + tid];
    tgGate[tid] = gate[nBase + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        64, 256, 512,
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tA0 = A_i8.slice<512, 64>(0, static_cast<int32_t>(mBase));
    auto tB0 = B_i8.slice<512, 256>(0, static_cast<int32_t>(nBase));
    auto cI32 = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), int32_t>();
    auto cAcc = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();

    op.run(tA0, tB0, cI32);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cI32.get_capacity(); ++i) {
        if (cI32.is_valid_element(i)) {
            auto idx = cI32.get_multidimensional_index(i);
            cAcc[i] = float(cI32[i]) * tgActAll[0][uint32_t(idx[1])];
        }
    }

    for (uint32_t g = 1u; g < 20u; ++g) {
        auto tA = A_i8.slice<512, 64>(static_cast<int32_t>(g * 512u), static_cast<int32_t>(mBase));
        auto tB = B_i8.slice<512, 256>(static_cast<int32_t>(g * 512u), static_cast<int32_t>(nBase));
        op.run(tA, tB, cI32);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cI32.get_capacity(); ++i) {
            if (cI32.is_valid_element(i)) {
                auto idx = cI32.get_multidimensional_index(i);
                cAcc[i] = fma(float(cI32[i]), tgActAll[g][uint32_t(idx[1])], cAcc[i]);
            }
        }
    }

    const uint32_t outStride = params.outStride;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) {
            auto idx = cAcc.get_multidimensional_index(i);
            const uint32_t ln = uint32_t(idx[0]);
            const uint32_t lm = uint32_t(idx[1]);
            const float v = cAcc[i] * tgCh[ln];
            const uint32_t off = (mBase + lm) * outStride + (nBase + ln);
            const float x0 = float(C_raw[off]);
            C_raw[off] = bfloat(x0 + tgGate[ln] * float(bfloat(v)));
        }
    }
}

// ============================================================================
// Phase 2C (D3/A4): Fused QKV Linear (64x128, 4-SG) + K3 RMSNorm + 3D RoPE + Head-Major Split
//   - Grid: (60, 64, 1) = 3,840 TGs (exact 1 head/TG: 0..19=Q, 20..39=K, 40..59=V!)
//   - BM=64 (2x weight reuse vs Phase 1 32x256 on both Apple10 A19 Pro/M5 & Apple11 M6!)
//   - V heads (40..59): direct cooperative cBf.store(tV_out) into head-major V_hm (BF16)
//   - Q/K heads (0..39): 2 x 32-row passes through bank-conflict-free 8.5 KiB tgHead[32][136]
//     -> FP32 RMSNorm + BF16 round + FP32 3D RoPE + pre-scale Q -> FP16 Q_hm/K_hm (10-bit!)
//   - Eliminates 6.0 GB/tile bufHBF16[4096,7680] traffic + 50 K3 dispatches & barriers!
// ============================================================================
static inline void dit_qkv_fused_qk_epilogue_4sg(
    threadgroup bfloat*  tgHead,
    device const bfloat* normW,
    device const float*  ropeCosH,
    device const float*  ropeSinH,
    device const float*  ropeCosW,
    device const float*  ropeSinW,
    device half*         dstBase, // head-major Q_hm or K_hm (FP16: 10-bit mantissa > BF16!)
    uint32_t head,
    uint32_t mBase,
    uint32_t lmLo,
    bool     isQ,
    uint     sg,
    uint     lane)
{
    constexpr float kF32Eps = 1.1920928955078125e-7f;
    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f;
    constexpr uint32_t kStrideH = 136u;

    const uint32_t d0 = lane * 4u;
    const float4 w4 = float4(reinterpret_cast<device const bfloat4*>(normW)[lane]);

    #pragma clang loop unroll(full)
    for (uint32_t rr = 0u; rr < 8u; ++rr) {
        const uint32_t r = sg * 8u + rr;
        const uint32_t s = mBase + lmLo + r;
        const float4 xIn = float4(reinterpret_cast<threadgroup const bfloat4*>(tgHead + r * kStrideH)[lane]);
        const float inv = rsqrt(simd_sum(dot(xIn, xIn)) * (1.0f / 128.0f) + kF32Eps);
        // Match PyTorch: RMSNorm rounds to BF16 before FP32 RoPE!
        float4 v = float4(bfloat4(xIn * inv * w4));

        if (d0 >= 32u && d0 < 80u) {
            const uint32_t py = s >> 6;
            const uint32_t pBase = (d0 - 32u) >> 1;
            const float c0 = ropeCosH[py * 24u + pBase];
            const float s0 = ropeSinH[py * 24u + pBase];
            const float c1 = ropeCosH[py * 24u + pBase + 1u];
            const float s1 = ropeSinH[py * 24u + pBase + 1u];
            v = float4(v.x * c0 - v.y * s0, v.x * s0 + v.y * c0,
                       v.z * c1 - v.w * s1, v.z * s1 + v.w * c1);
        } else if (d0 >= 80u) {
            const uint32_t px = s & 63u;
            const uint32_t pBase = (d0 - 80u) >> 1;
            const float c0 = ropeCosW[px * 24u + pBase];
            const float s0 = ropeSinW[px * 24u + pBase];
            const float c1 = ropeCosW[px * 24u + pBase + 1u];
            const float s1 = ropeSinW[px * 24u + pBase + 1u];
            v = float4(v.x * c0 - v.y * s0, v.x * s0 + v.y * c0,
                       v.z * c1 - v.w * s1, v.z * s1 + v.w * c1);
        }

        if (isQ) {
            v *= kScaleLog2E;
        }
        device half* rowDst = dstBase + (head * 4096u + s) * 128u;
        reinterpret_cast<device half4*>(rowDst)[lane] = half4(v);
    }
}

// ============================================================================
// Phase 3B (A3a): Fused Studio W8A8 QKV + RMSNorm + 3D RoPE + Per-Token INT8 Q/K
//   - Writes INT8 Q_hm / K_hm [20, 4096, 128] (10 MiB each, halving Q/K DRAM traffic!)
//     into bufQ[0..10M) / bufK[0..10M) and FP32 qScale/kScale (320 KiB each, with
//     kScaleLog2E folded into qScale) at bufQ+16M / bufK+16M -> 0 B extra heap!
//   - V heads (40..59) write lossless BF16 head-major V_hm directly via cooperative cBf.store.
// ============================================================================
static inline void dit_qkv_fused_qk_epilogue_a3a_4sg(
    threadgroup bfloat*  tgHead,
    device const bfloat* normW,
    device const float*  ropeCosH,
    device const float*  ropeSinH,
    device const float*  ropeCosW,
    device const float*  ropeSinW,
    device int8_t*       dstI8,
    device float*        dstScale,
    uint32_t head,
    uint32_t mBase,
    uint32_t lmLo,
    bool     isQ,
    uint     sg,
    uint     lane)
{
    constexpr float kF32Eps = 1.1920928955078125e-7f;
    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f;
    constexpr uint32_t kStrideH = 136u;

    const uint32_t d0 = lane * 4u;
    const float4 w4 = float4(reinterpret_cast<device const bfloat4*>(normW)[lane]);

    #pragma clang loop unroll(full)
    for (uint32_t rr = 0u; rr < 8u; ++rr) {
        const uint32_t r = sg * 8u + rr;
        const uint32_t s = mBase + lmLo + r;
        const float4 xIn = float4(reinterpret_cast<threadgroup const bfloat4*>(tgHead + r * kStrideH)[lane]);
        const float inv = rsqrt(simd_sum(dot(xIn, xIn)) * (1.0f / 128.0f) + kF32Eps);
        // Match PyTorch: RMSNorm rounds to BF16 before FP32 RoPE!
        float4 v = float4(bfloat4(xIn * inv * w4));

        if (d0 >= 32u && d0 < 80u) {
            const uint32_t py = s >> 6;
            const uint32_t pBase = (d0 - 32u) >> 1;
            const float c0 = ropeCosH[py * 24u + pBase];
            const float s0 = ropeSinH[py * 24u + pBase];
            const float c1 = ropeCosH[py * 24u + pBase + 1u];
            const float s1 = ropeSinH[py * 24u + pBase + 1u];
            v = float4(v.x * c0 - v.y * s0, v.x * s0 + v.y * c0,
                       v.z * c1 - v.w * s1, v.z * s1 + v.w * c1);
        } else if (d0 >= 80u) {
            const uint32_t px = s & 63u;
            const uint32_t pBase = (d0 - 80u) >> 1;
            const float c0 = ropeCosW[px * 24u + pBase];
            const float s0 = ropeSinW[px * 24u + pBase];
            const float c1 = ropeCosW[px * 24u + pBase + 1u];
            const float s1 = ropeSinW[px * 24u + pBase + 1u];
            v = float4(v.x * c0 - v.y * s0, v.x * s0 + v.y * c0,
                       v.z * c1 - v.w * s1, v.z * s1 + v.w * c1);
        }

        const float4 av = fabs(v);
        const float tokMax = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
        const float sc = max(tokMax, 1e-8f) * (1.0f / 127.0f);
        const float invSc = 1.0f / sc;
        device packed_char4* rowDst4 = reinterpret_cast<device packed_char4*>(dstI8 + (head * 4096u + s) * 128u);
        rowDst4[lane] = metal::pack<char, rounding_mode::to_nearest_even, saturation_mode::symmetric_saturate>(v * invSc).as_storage_type();
        if (lane == 0u) {
            dstScale[head * 4096u + s] = isQ ? (sc * kScaleLog2E) : sc;
        }
    }
}

kernel void dit_matmul_w8a8_qkv_fused_a3a(
    tensor<device int8_t, dextents<int32_t, 2>> A_i8     [[buffer(0)]],
    tensor<device int8_t, dextents<int32_t, 2>> B_i8     [[buffer(1)]],
    tensor<device bfloat, dextents<int32_t, 2>> V_hm_ten [[buffer(2)]],
    device int8_t*                              Q_raw    [[buffer(3)]], // [0..10M) int8 Q_hm, [+16M..) float qScale
    device int8_t*                              K_raw    [[buffer(4)]], // [0..10M) int8 K_hm, [+16M..) float kScale
    device const float*                         actScale [[buffer(5)]],
    device const float*                         chScale  [[buffer(6)]],
    device const bfloat*                        bias     [[buffer(7)]],
    device const bfloat*                        qNormW   [[buffer(8)]],
    device const bfloat*                        kNormW   [[buffer(9)]],
    device const float*                         ropeTab  [[buffer(10)]],
    constant uint64_t*                          ropeOffs [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint32_t kStrideH = 136u;
    constexpr uint64_t kQKScaleByteOff = 16ull * 1024ull * 1024ull;
    threadgroup bfloat tgHead[32 * 136]; // 8.5 KiB
    threadgroup float  tgAct[64];
    threadgroup float  tgCh[128];
    threadgroup float  tgBias[128];

    const uint32_t mBase = tgid.y * 64u;
    const uint32_t nBase = tgid.x * 128u;

    constexpr auto desc = matmul2d_descriptor(
        64, 128, 2560,
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = A_i8.slice<2560, 64>(0, static_cast<int32_t>(mBase));
    auto tB = B_i8.slice<2560, 128>(0, static_cast<int32_t>(nBase));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    op.run(tA, tB, cT);

    if (tid < 64u) {
        tgAct[tid] = actScale[mBase + tid];
    }
    tgCh[tid] = chScale[nBase + tid];
    tgBias[tid] = float(bias[nBase + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tgid.x >= 40u) {
        const uint32_t head = tgid.x - 40u;
        auto tV_out = V_hm_ten.slice<128, 64>(0, static_cast<int32_t>(head * 4096u + mBase));
        auto cBf = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint32_t ln = uint32_t(idx[0]);
                const uint32_t lm = uint32_t(idx[1]);
                cBf[i] = bfloat(fma(float(cT[i]) * tgAct[lm], tgCh[ln], tgBias[ln]));
            }
        }
        cBf.store(tV_out);
        return;
    }

    device const uint8_t* ropeBase = reinterpret_cast<device const uint8_t*>(ropeTab);
    device const float* ropeCosH = reinterpret_cast<device const float*>(ropeBase + ropeOffs[0]);
    device const float* ropeSinH = reinterpret_cast<device const float*>(ropeBase + ropeOffs[1]);
    device const float* ropeCosW = reinterpret_cast<device const float*>(ropeBase + ropeOffs[2]);
    device const float* ropeSinW = reinterpret_cast<device const float*>(ropeBase + ropeOffs[3]);

    const bool isQ = (tgid.x < 20u);
    const uint32_t head = isQ ? tgid.x : (tgid.x - 20u);
    device const bfloat* normW = isQ ? qNormW : kNormW;
    device int8_t* dstI8 = isQ ? Q_raw : K_raw;
    device float* dstScale = reinterpret_cast<device float*>(dstI8 + kQKScaleByteOff);

    #pragma clang loop unroll(full)
    for (uint32_t hb = 0u; hb < 2u; ++hb) {
        const uint32_t lmLo = hb * 32u;
        const uint32_t lmHi = lmLo + 32u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint32_t lm = uint32_t(idx[1]);
                if (lm >= lmLo && lm < lmHi) {
                    const uint32_t ln = uint32_t(idx[0]);
                    tgHead[(lm - lmLo) * kStrideH + ln] =
                        bfloat(fma(float(cT[i]) * tgAct[lm], tgCh[ln], tgBias[ln]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dit_qkv_fused_qk_epilogue_a3a_4sg(
            tgHead, normW, ropeCosH, ropeSinH, ropeCosW, ropeSinW,
            dstI8, dstScale, head, mBase, lmLo, isQ, sg, lane
        );
        if (hb == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void dit_matmul_w8a8_qkv_fused(
    tensor<device int8_t, dextents<int32_t, 2>> A_i8     [[buffer(0)]],
    tensor<device int8_t, dextents<int32_t, 2>> B_i8     [[buffer(1)]],
    tensor<device bfloat, dextents<int32_t, 2>> V_hm_ten [[buffer(2)]],
    device half*                                Q_hm     [[buffer(3)]],
    device half*                                K_hm     [[buffer(4)]],
    device const float*                         actScale [[buffer(5)]],
    device const float*                         chScale  [[buffer(6)]],
    device const bfloat*                        bias     [[buffer(7)]],
    device const bfloat*                        qNormW   [[buffer(8)]],
    device const bfloat*                        kNormW   [[buffer(9)]],
    device const float*                         ropeTab  [[buffer(10)]],
    constant uint64_t*                          ropeOffs [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint32_t kStrideH = 136u;
    threadgroup bfloat tgHead[32 * 136]; // 8,704 B (8.5 KiB)
    threadgroup float  tgAct[64];
    threadgroup float  tgCh[128];
    threadgroup float  tgBias[128];

    const uint32_t mBase = tgid.y * 64u;
    const uint32_t nBase = tgid.x * 128u;

    constexpr auto desc = matmul2d_descriptor(
        64, 128, 2560,
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = A_i8.slice<2560, 64>(0, static_cast<int32_t>(mBase));
    auto tB = B_i8.slice<2560, 128>(0, static_cast<int32_t>(nBase));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    op.run(tA, tB, cT);

    if (tid < 64u) {
        tgAct[tid] = actScale[mBase + tid];
    }
    tgCh[tid] = chScale[nBase + tid];
    tgBias[tid] = float(bias[nBase + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tgid.x >= 40u) {
        const uint32_t head = tgid.x - 40u;
        auto tV_out = V_hm_ten.slice<128, 64>(0, static_cast<int32_t>(head * 4096u + mBase));
        auto cBf = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint32_t ln = uint32_t(idx[0]);
                const uint32_t lm = uint32_t(idx[1]);
                cBf[i] = bfloat(fma(float(cT[i]) * tgAct[lm], tgCh[ln], tgBias[ln]));
            }
        }
        cBf.store(tV_out);
        return;
    }

    device const uint8_t* ropeBase = reinterpret_cast<device const uint8_t*>(ropeTab);
    device const float* ropeCosH = reinterpret_cast<device const float*>(ropeBase + ropeOffs[0]);
    device const float* ropeSinH = reinterpret_cast<device const float*>(ropeBase + ropeOffs[1]);
    device const float* ropeCosW = reinterpret_cast<device const float*>(ropeBase + ropeOffs[2]);
    device const float* ropeSinW = reinterpret_cast<device const float*>(ropeBase + ropeOffs[3]);

    const bool isQ = (tgid.x < 20u);
    const uint32_t head = isQ ? tgid.x : (tgid.x - 20u);
    device const bfloat* normW = isQ ? qNormW : kNormW;
    device half* dstBase = isQ ? Q_hm : K_hm;

    #pragma clang loop unroll(full)
    for (uint32_t hb = 0u; hb < 2u; ++hb) {
        const uint32_t lmLo = hb * 32u;
        const uint32_t lmHi = lmLo + 32u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint32_t lm = uint32_t(idx[1]);
                if (lm >= lmLo && lm < lmHi) {
                    const uint32_t ln = uint32_t(idx[0]);
                    tgHead[(lm - lmLo) * kStrideH + ln] =
                        bfloat(fma(float(cT[i]) * tgAct[lm], tgCh[ln], tgBias[ln]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dit_qkv_fused_qk_epilogue_4sg(
            tgHead, normW, ropeCosH, ropeSinH, ropeCosW, ropeSinW,
            dstBase, head, mBase, lmLo, isQ, sg, lane
        );
        if (hb == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void dit_matmul_bf16_qkv_fused(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16   [[buffer(0)]],
    tensor<device bfloat, dextents<int32_t, 2>> B_bf16   [[buffer(1)]],
    tensor<device bfloat, dextents<int32_t, 2>> V_hm_ten [[buffer(2)]],
    device half*                                Q_hm     [[buffer(3)]],
    device half*                                K_hm     [[buffer(4)]],
    device const bfloat*                        bias     [[buffer(5)]],
    device const bfloat*                        qNormW   [[buffer(6)]],
    device const bfloat*                        kNormW   [[buffer(7)]],
    device const float*                         ropeTab  [[buffer(8)]],
    constant uint64_t*                          ropeOffs [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint32_t kStrideH = 136u;
    threadgroup bfloat tgHead[32 * 136]; // 8.5 KiB
    threadgroup float  tgBias[128];

    const uint32_t mBase = tgid.y * 64u;
    const uint32_t nBase = tgid.x * 128u;

    constexpr auto desc = matmul2d_descriptor(
        64, 128, 2560,
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = A_bf16.slice<2560, 64>(0, static_cast<int32_t>(mBase));
    auto tB = B_bf16.slice<2560, 128>(0, static_cast<int32_t>(nBase));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);

    tgBias[tid] = float(bias[nBase + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tgid.x >= 40u) {
        const uint32_t head = tgid.x - 40u;
        auto tV_out = V_hm_ten.slice<128, 64>(0, static_cast<int32_t>(head * 4096u + mBase));
        auto cBf = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                cBf[i] = bfloat(cT[i] + tgBias[uint32_t(idx[0])]);
            }
        }
        cBf.store(tV_out);
        return;
    }

    device const uint8_t* ropeBase = reinterpret_cast<device const uint8_t*>(ropeTab);
    device const float* ropeCosH = reinterpret_cast<device const float*>(ropeBase + ropeOffs[0]);
    device const float* ropeSinH = reinterpret_cast<device const float*>(ropeBase + ropeOffs[1]);
    device const float* ropeCosW = reinterpret_cast<device const float*>(ropeBase + ropeOffs[2]);
    device const float* ropeSinW = reinterpret_cast<device const float*>(ropeBase + ropeOffs[3]);

    const bool isQ = (tgid.x < 20u);
    const uint32_t head = isQ ? tgid.x : (tgid.x - 20u);
    device const bfloat* normW = isQ ? qNormW : kNormW;
    device half* dstBase = isQ ? Q_hm : K_hm;

    #pragma clang loop unroll(full)
    for (uint32_t hb = 0u; hb < 2u; ++hb) {
        const uint32_t lmLo = hb * 32u;
        const uint32_t lmHi = lmLo + 32u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint32_t lm = uint32_t(idx[1]);
                if (lm >= lmLo && lm < lmHi) {
                    const uint32_t ln = uint32_t(idx[0]);
                    tgHead[(lm - lmLo) * kStrideH + ln] = bfloat(cT[i] + tgBias[ln]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dit_qkv_fused_qk_epilogue_4sg(
            tgHead, normW, ropeCosH, ropeSinH, ropeCosW, ropeSinW,
            dstBase, head, mBase, lmLo, isQ, sg, lane
        );
        if (hb == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// K4 (Phase 2A / A2): Cooperative 64x128 4-SG FlashAttention (Bk=128, FP16 QK -> BF16 P -> FP32 O)
//   - 32 iterations (Bk=128, 2x fewer than Bk=64!) + 4-SG shared K/V DMA + vectorized half4/bfloat4 softmax
//   - Homogeneous half*half->half opQK (10-bit scores, |S*scale*log2e| <= 117.7 << 65,504)
//     and homogeneous bfloat*bfloat->float opPV (Apple10 & Apple11 safe; Reference 48.52 dB!)
//   - Aliases single 16 KiB threadgroup uint16_t tgBufRaw[64*128] for half S -> bfloat P in-place
//   - Grid: (S / 64 = 64, H = 20, 1) = 1,280 TGs, threadsPerThreadgroup = (128, 1, 1)
// ============================================================================
kernel void dit_flash_attention_d128(
    tensor<device half,   dextents<int32_t, 2>> Q_all [[buffer(0)]], // [128, H*S] FP16 pre-scaled by scale*log2(e)
    tensor<device half,   dextents<int32_t, 2>> K_all [[buffer(1)]], // [128, H*S] FP16
    tensor<device bfloat, dextents<int32_t, 2>> V_all [[buffer(2)]], // [128, H*S] BF16
    tensor<device bfloat, dextents<int32_t, 2>> O_ten [[buffer(3)]], // [2560, S] token-major BF16
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr int32_t S = 4096;
    constexpr int32_t Bq = 64;
    constexpr int32_t Bk = 128;
    constexpr float kLazyThresh = 2.0f;

    const int32_t head = int32_t(tgid.y);
    const int32_t qTokBase = int32_t(tgid.x) * Bq;
    const int32_t qBase = head * S + qTokBase;
    const int32_t kvHeadBase = head * S;

    threadgroup uint16_t tgBufRaw[Bq * Bk]; // 16,384 B: half S -> in-place bfloat P
    threadgroup float    tgA[Bq];           //    256 B: per-row rescale alpha / final invL
    threadgroup uint32_t tgFlag[1];         //      4 B: any-row rescale flag

    threadgroup half*   tgS = reinterpret_cast<threadgroup half*>(tgBufRaw);
    threadgroup bfloat* tgP = reinterpret_cast<threadgroup bfloat*>(tgBufRaw);
    auto tS_tg = tensor<threadgroup half,   dextents<int32_t, 2>, tensor_inline>(tgS, dextents<int32_t, 2>(Bk, Bq));
    auto tP_tg = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(tgP, dextents<int32_t, 2>(Bk, Bq));

    constexpr auto descQK = matmul2d_descriptor(
        Bq, Bk, 128,
        /*transpose_left=*/false, /*transpose_right=*/true,
        /*relaxed_precision=*/false, matmul2d_descriptor::mode::multiply
    );
    constexpr auto descPV = matmul2d_descriptor(
        Bq, 128, Bk,
        /*transpose_left=*/false, /*transpose_right=*/false,
        /*relaxed_precision=*/false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto tQ      = Q_all.slice<128, Bq>(0, qBase);
    auto kSlice0 = K_all.slice<128, Bk>(0, kvHeadBase);
    auto vSlice0 = V_all.slice<128, Bk>(0, kvHeadBase);

    auto sT   = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), half>();
    auto oAcc = opPV.get_destination_cooperative_tensor<decltype(tP_tg), decltype(vSlice0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
        if (oAcc.is_valid_element(i)) {
            oAcc[i] = 0.0f;
        }
    }

    float mRow = -INFINITY;
    float lRow = 0.0f;

    for (int32_t kStart = 0; kStart < S; kStart += Bk) {
        auto kSlice = K_all.slice<128, Bk>(0, kvHeadBase + kStart);
        auto vSlice = V_all.slice<128, Bk>(0, kvHeadBase + kStart);

        opQK.run(tQ, kSlice, sT);
        if (kStart > 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        sT.store(tS_tg);
        if (tid == 0u) {
            tgFlag[0] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool sgAny = false;
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 16u; ++rr) {
            const uint r = sg * 16u + rr;
            const float4 v = float4(reinterpret_cast<threadgroup const half4*>(tgS + r * 128u)[lane]);
            const float rmax = simd_max(max(max(v.x, v.y), max(v.z, v.w)));
            const float mOld = simd_broadcast(mRow, rr);
            float mUse = mOld;
            float alpha = 1.0f;
            if (kStart == 0 || rmax > mOld + kLazyThresh) {
                mUse = max(mOld, rmax);
                alpha = (kStart == 0) ? 0.0f : exp2(mOld - mUse);
                if (kStart > 0) {
                    sgAny = true;
                }
            }
            if (lane == rr) {
                mRow = mUse;
                tgA[r] = alpha;
            }
            const float4 p = exp2(v - mUse);
            reinterpret_cast<threadgroup bfloat4*>(tgP + r * 128u)[lane] = bfloat4(p);
            const float lsum = simd_sum((p.x + p.y) + (p.z + p.w));
            if (lane == rr) {
                lRow = lRow * alpha + lsum;
            }
        }
        if (lane == 0u && sgAny) {
            tgFlag[0] = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tgFlag[0] != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
                if (oAcc.is_valid_element(i)) {
                    oAcc[i] *= tgA[oAcc.get_multidimensional_index(i)[1]];
                }
            }
        }

        opPV.run(tP_tg, vSlice, oAcc);
    }

    if (lane < 16u) {
        tgA[sg * 16u + lane] = 1.0f / max(lRow, 1e-20f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tO  = O_ten.slice<128, Bq>(head * 128, qTokBase);
    auto oBf = opPV.get_destination_cooperative_tensor<decltype(tP_tg), decltype(vSlice0), bfloat>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
        if (oAcc.is_valid_element(i)) {
            oBf[i] = bfloat(oAcc[i] * tgA[oAcc.get_multidimensional_index(i)[1]]);
        }
    }
    oBf.store(tO);
}

// ============================================================================
// Phase 3B (A3a): Studio-Only Hybrid INT8 SageAttention (4 x 1-SG 16x64, 0 TG Barriers!)
//   - Q_i8 @ K_i8^T -> int32_t (2x INT8 Neural Accelerator TOPS, 2x smaller Q/K DRAM)
//     followed by exact FP32 per-token dequant + in-register rank-1 reduce_rows softmax
//     + direct bfloat tgP staging + lossless BF16 P @ V -> FP32 O accumulation.
//   - Strictly 8,960 B (8.75 KiB <= 16 KiB TG occupancy ceiling on Apple10 & Apple11!),
//     ZERO threadgroup_barriers in the 64-iteration K/V loop (simdgroup_barrier only!),
//     Grid: (S / 64 = 64, H = 20, 1) = 1,280 TGs, threadsPerThreadgroup = (128, 1, 1).
// ============================================================================
kernel void dit_flash_attention_d128_a3a(
    tensor<device int8_t, dextents<int32_t, 2>> Q_i8   [[buffer(0)]], // [128, H*S] INT8
    tensor<device int8_t, dextents<int32_t, 2>> K_i8   [[buffer(1)]], // [128, H*S] INT8
    tensor<device bfloat, dextents<int32_t, 2>> V_bf   [[buffer(2)]], // [128, H*S] BF16
    tensor<device bfloat, dextents<int32_t, 2>> O_ten  [[buffer(3)]], // [2560, S] token-major BF16
    device const float*                         qScale [[buffer(4)]], // [H*S] FP32 (pre-multiplied by scale*log2(e))
    device const float*                         kScale [[buffer(5)]], // [H*S] FP32
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr int32_t S = 4096;
    constexpr int32_t BqSG = 16;
    constexpr int32_t Bk = 64;
    constexpr float kLazyThresh = 2.0f;

    const int32_t head = int32_t(tgid.y);
    const int32_t qTokBase = int32_t(tgid.x) * 64 + int32_t(sg) * BqSG;
    const int32_t qBase = head * S + qTokBase;
    const int32_t kvHeadBase = head * S;

    threadgroup bfloat tgP[4][BqSG * Bk]; // 8,192 B
    threadgroup float  tgQScale[4][BqSG]; //   256 B
    threadgroup float  tgM[4][BqSG];      //   256 B
    threadgroup float  tgA[4][BqSG];      //   256 B -> 8,960 B (8.75 KiB <= 16 KiB!)

    if (lane < uint(BqSG)) {
        tgQScale[sg][lane] = qScale[qBase + int32_t(lane)];
    }

    auto tP_sg = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(&tgP[sg][0], dextents<int32_t, 2>(Bk, BqSG));

    constexpr auto descQK = matmul2d_descriptor(
        BqSG, Bk, 128,
        /*transpose_left=*/false, /*transpose_right=*/true,
        /*relaxed_precision=*/false, matmul2d_descriptor::mode::multiply
    );
    constexpr auto descPV = matmul2d_descriptor(
        BqSG, 128, Bk,
        /*transpose_left=*/false, /*transpose_right=*/false,
        /*relaxed_precision=*/false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<descQK, execution_simdgroup> opQK;
    matmul2d<descPV, execution_simdgroup> opPV;

    auto tQ      = Q_i8.slice<128, BqSG>(0, qBase);
    auto kSlice0 = K_i8.slice<128, Bk>(0, kvHeadBase);
    auto vSlice0 = V_bf.slice<128, Bk>(0, kvHeadBase);

    auto sI32  = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), int32_t>();
    auto sF    = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), float>();
    auto mTile = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), float>();
    auto lTile = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), float>();
    auto mRun  = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), float>();
    auto lRun  = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), float>();
    auto oAcc  = opPV.get_destination_cooperative_tensor<decltype(tP_sg), decltype(vSlice0), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
        if (oAcc.is_valid_element(i)) {
            oAcc[i] = 0.0f;
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < mRun.get_capacity(); ++i) {
        if (mRun.is_valid_element(i)) {
            mRun[i] = -INFINITY;
            lRun[i] = 0.0f;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (int32_t kStart = 0; kStart < S; kStart += Bk) {
        auto kSlice = K_i8.slice<128, Bk>(0, kvHeadBase + kStart);
        auto vSlice = V_bf.slice<128, Bk>(0, kvHeadBase + kStart);

        opQK.run(tQ, kSlice, sI32);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < sI32.get_capacity(); ++i) {
            if (sI32.is_valid_element(i)) {
                auto idx = sI32.get_multidimensional_index(i);
                sF[i] = float(sI32[i]) * tgQScale[sg][uint32_t(idx[1])] * kScale[kvHeadBase + kStart + int32_t(idx[0])];
            }
        }
        reduce_rows(sF, mTile, reduction_operation::max, reduction_operation_identity<float>::max_identity);

        bool anyRescale = false;
        #pragma clang loop unroll(full)
        for (uint16_t j = 0; j < mTile.get_capacity(); ++j) {
            if (mTile.is_valid_element(j)) {
                // AGENTS.md §4 #3: reduce_rows destination is RANK-1 (midx[0], NEVER midx[1]!)
                const uint32_t r = uint32_t(mTile.get_multidimensional_index(j)[0]);
                const float mOld = mRun[j];
                const float rmax = mTile[j];
                float mUse = mOld;
                float alpha = 1.0f;
                if (kStart == 0 || rmax > mOld + kLazyThresh) {
                    mUse = max(mOld, rmax);
                    alpha = (kStart == 0) ? 0.0f : exp2(mOld - mUse);
                    if (kStart > 0) {
                        anyRescale = true;
                    }
                }
                mRun[j] = mUse;
                tgM[sg][r] = mUse;
                tgA[sg][r] = alpha;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_any(anyRescale)) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
                if (oAcc.is_valid_element(i)) {
                    oAcc[i] *= tgA[sg][oAcc.get_multidimensional_index(i)[1]];
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < sF.get_capacity(); ++i) {
            if (sF.is_valid_element(i)) {
                auto idx = sF.get_multidimensional_index(i);
                const uint32_t ln = uint32_t(idx[0]);
                const uint32_t lm = uint32_t(idx[1]);
                const float p = exp2(sF[i] - tgM[sg][lm]);
                sF[i] = p;
                tgP[sg][lm * 64u + ln] = bfloat(p);
            }
        }
        reduce_rows(sF, lTile, reduction_operation::sum, reduction_operation_identity<float>::sum_identity);
        #pragma clang loop unroll(full)
        for (uint16_t j = 0; j < lTile.get_capacity(); ++j) {
            if (lTile.is_valid_element(j)) {
                const uint32_t r = uint32_t(lTile.get_multidimensional_index(j)[0]);
                lRun[j] = lRun[j] * tgA[sg][r] + lTile[j];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        opPV.run(tP_sg, vSlice, oAcc);
    }

    #pragma clang loop unroll(full)
    for (uint16_t j = 0; j < lRun.get_capacity(); ++j) {
        if (lRun.is_valid_element(j)) {
            tgA[sg][uint32_t(lRun.get_multidimensional_index(j)[0])] = 1.0f / max(lRun[j], 1e-20f);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    auto tO  = O_ten.slice<128, BqSG>(head * 128, qTokBase);
    auto oBf = opPV.get_destination_cooperative_tensor<decltype(tP_sg), decltype(vSlice0), bfloat>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
        if (oAcc.is_valid_element(i)) {
            oBf[i] = bfloat(oAcc[i] * tgA[sg][oAcc.get_multidimensional_index(i)[1]]);
        }
    }
    oBf.store(tO);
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
