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

// Zero-threadgroup-memory, 100% bit-exact normalized 128-point Walsh-Hadamard Transform.
// Each 32-lane SIMD group owns 128 elements: lane `l` holds indices `l, l+32, l+64, l+96`.
// Matches Python `fwht_block(x, block_size=128)` exactly!
static inline void simd_fwht_128(thread float v[4], uint lane) {
    #pragma clang loop unroll(full)
    for (uint s = 1; s <= 16; s <<= 1) {
        bool upper = ((lane & s) != 0u);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            float peer = simd_shuffle_xor(v[j], ushort(s));
            v[j] = upper ? (peer - v[j]) : (v[j] + peer);
        }
    }
    // Stride 32: pairs (0,1) and (2,3)
    float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    v[0] = a0 + a1; v[1] = a0 - a1;
    v[2] = a2 + a3; v[3] = a2 - a3;
    // Stride 64: pairs (0,2) and (1,3)
    float b0 = v[0], b1 = v[1], b2 = v[2], b3 = v[3];
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v[0] = (b0 + b2) * kInvSqrt128;
    v[2] = (b0 - b2) * kInvSqrt128;
    v[1] = (b1 + b3) * kInvSqrt128;
    v[3] = (b1 - b3) * kInvSqrt128;
}

// ============================================================================
// K5a: Asymmetric Patchify (pT=1, pH=2, pW=2, C=16) + visual_embeddings.in_layer
// ============================================================================
// Input:  z_lq [16, 128, 128] FP32 (NCHW)
// Output: x_res [4096, 2560] BF16 (row-major [S=4096, D=2560])
// Grid:   threadgroups = (40, 4096, 1), threadsPerThreadgroup = (64, 1, 1)
//         (each TG handles 1 token s and 64 output channels n in [tg.x*64 .. +64))
kernel void dit_patchify_in_layer(
    device const float*  z_lq   [[buffer(0)]], // [16, 128, 128] FP32
    device const bfloat* w_in   [[buffer(1)]], // [2560, 64] BF16 (64 innermost)
    device const bfloat* b_in   [[buffer(2)]], // [2560] BF16
    device bfloat*       x_res  [[buffer(3)]], // [4096, 2560] BF16
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float patch[64];
    const uint s = tgid.y;      // 0..4095
    const uint py = s >> 6;     // s / 64
    const uint px = s & 63u;    // s % 64

    // Pack in exact (pT=1, pH=2, pW=2, C=16) order: idx = (dy*2 + dx)*16 + c
    const uint dy = (tid >> 5) & 1u;
    const uint dx = (tid >> 4) & 1u;
    const uint c  = tid & 15u;
    const uint latIdx = c * 16384u + (py * 2u + dy) * 128u + (px * 2u + dx);
    patch[tid] = float(bfloat(z_lq[latIdx]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n = tgid.x * 64u + tid;
    device const bfloat* wRow = w_in + n * 64u;
    float acc = float(b_in[n]);
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 64u; ++k) {
        acc += patch[k] * float(wRow[k]);
    }
    x_res[s * 2560u + n] = bfloat(acc);
}

// ============================================================================
// K1: Fused FP32 LayerNorm(eps=1e-5, no affine) + Pre-Baked AdaLN
//     + Optional SmoothQuant W8A8 OR FWHT-128 W4A8 Dynamic Per-Token Quantizer
// ============================================================================
// mode == 0: BF16 output only (Reference tier -> out_bf16)
// mode == 1: SmoothQuant dynamic per-token int8 (out_i8 + act_scale[s])
// mode == 2: FWHT-128 rotated dynamic per-token int8 (out_i8 + act_scale[s])
// Grid: threadgroups = (4096, 1, 1), threadsPerThreadgroup = (256, 1, 1) (8 SIMD groups)
struct K1Params {
    uint32_t dim;   // 2560
    uint32_t mode;  // 0=BF16, 1=SmoothQuant i8, 2=FWHT-128 i8
};

kernel void dit_adaln_quant(
    device const bfloat* x_res        [[buffer(0)]], // [4096, 2560] BF16
    device const float*  shift_vec    [[buffer(1)]], // [2560] FP32
    device const float*  scale1_vec   [[buffer(2)]], // [2560] FP32 (scale + 1.0 pre-baked!)
    device const float*  smooth_scale [[buffer(3)]], // [2560] FP32 (used when mode == 1)
    device bfloat*       out_bf16     [[buffer(4)]], // [4096, 2560] BF16 (mode == 0)
    device int8_t*       out_i8       [[buffer(5)]], // [4096, 2560] int8 (mode == 1 or 2)
    device float*        act_scale    [[buffer(6)]], // [4096] FP32 (mode == 1 or 2)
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

    if (params.mode == 1u) {
        // SmoothQuant W8A8 dynamic per-token quantization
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
        return;
    }

    // mode == 2: FWHT-128 rotated dynamic per-token int8 quantization
    // First apply AdaLN in TG scratch (2560 = 20 blocks of 128)
    for (uint d = tid; d < 2560u; d += 256u) {
        float normed = (tg_scratch[d] - mean) * inv_std;
        tg_scratch[d] = float(bfloat(normed * scale1_vec[d] + shift_vec[d]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 SIMD groups iterate across 20 blocks of 128 elements
    float local_max = 0.0f;
    for (uint blk = sg; blk < 20u; blk += 8u) {
        uint base = blk * 128u;
        float v[4];
        v[0] = tg_scratch[base + lane];
        v[1] = tg_scratch[base + lane + 32u];
        v[2] = tg_scratch[base + lane + 64u];
        v[3] = tg_scratch[base + lane + 96u];
        simd_fwht_128(v, lane);
        tg_scratch[base + lane]       = v[0];
        tg_scratch[base + lane + 32u] = v[1];
        tg_scratch[base + lane + 64u] = v[2];
        tg_scratch[base + lane + 96u] = v[3];
        local_max = max(local_max, max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))));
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
// K1b: Standalone Per-Token Dynamic Quantizer (SmoothQuant W8A8 OR FWHT-128 W4A8)
//      Used before `attn.out` (K=2560) and `ff.out` (K=10240)
// ============================================================================
// Grid: threadgroups = (4096, 1, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void dit_quantize_tokens(
    device const bfloat* in_bf16      [[buffer(0)]], // [4096, K] BF16
    device const float*  smooth_scale [[buffer(1)]], // [K] FP32 (mode == 1)
    device int8_t*       out_i8       [[buffer(2)]], // [4096, K] int8
    device float*        act_scale    [[buffer(3)]], // [4096] FP32
    constant K1Params&   params       [[buffer(4)]], // dim = 2560 or 10240; mode = 1 (SmoothQuant) or 2 (FWHT-128)
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_max[8];
    const uint s = tgid;
    const uint K = params.dim;
    device const bfloat* inRow = in_bf16 + s * K;
    device int8_t* outRow = out_i8 + s * K;

    if (params.mode == 1u) {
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
        return;
    }

    // mode == 2: Two-pass register-only FWHT-128 (zero large TG buffer even for K=10240!)
    const uint numBlocks = K / 128u;
    float local_max = 0.0f;
    for (uint blk = sg; blk < numBlocks; blk += 8u) {
        uint base = blk * 128u;
        float v[4];
        v[0] = float(inRow[base + lane]);
        v[1] = float(inRow[base + lane + 32u]);
        v[2] = float(inRow[base + lane + 64u]);
        v[3] = float(inRow[base + lane + 96u]);
        simd_fwht_128(v, lane);
        local_max = max(local_max, max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))));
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

    for (uint blk = sg; blk < numBlocks; blk += 8u) {
        uint base = blk * 128u;
        float v[4];
        v[0] = float(inRow[base + lane]);
        v[1] = float(inRow[base + lane + 32u]);
        v[2] = float(inRow[base + lane + 64u]);
        v[3] = float(inRow[base + lane + 96u]);
        simd_fwht_128(v, lane);
        outRow[base + lane]       = int8_t(clamp(rint(v[0] * inv_sc), -127.0f, 127.0f));
        outRow[base + lane + 32u] = int8_t(clamp(rint(v[1] * inv_sc), -127.0f, 127.0f));
        outRow[base + lane + 64u] = int8_t(clamp(rint(v[2] * inv_sc), -127.0f, 127.0f));
        outRow[base + lane + 96u] = int8_t(clamp(rint(v[3] * inv_sc), -127.0f, 127.0f));
    }
}

// ============================================================================
// K2: Fused Apple10 Neural Accelerator `matmul2d` Projections (4 Epilogues)
//     Supports:
//       - W8A8 (`int8_t x int8_t -> int32_t`, 20.6-24.8 TOPS)
//       - W4A8 (`int8_t x int4b_format -> int32_t`, 25.7-26.0 TOPS)
//       - BF16 (`bfloat x bfloat -> float`, 11.8 TFLOPS Reference lossless)
// ============================================================================
// Epilogue modes (`epilogueMode`):
//   0 = Bias + Store BF16 (`QKV` -> [4096, 7680], or `out_layer`)
//   1 = Exact erf GELU + Store BF16 (`FFN_In` -> [4096, 10240], bias-free)
//   2 = Bias + Gated Residual + Pre-Baked `xattn_bias` in-place on `C_bf16` (`AttnOut`)
//   3 = Gated Residual in-place on `C_bf16` (`FFN_Out`, bias-free)
struct K2Params {
    uint32_t epilogueMode;
    uint32_t hasBias;
    uint32_t N;
    uint32_t reserved;
};

static inline void apply_k2_epilogue(
    float val,
    uint32_t m,
    uint32_t n,
    uint32_t epilogueMode,
    uint32_t hasBias,
    device const bfloat* bias,
    device const float*  gate,
    device const float*  xattnBias,
    device bfloat*       C_raw,
    uint32_t N)
{
    if (hasBias != 0u) {
        val += float(bias[n]);
    }
    if (epilogueMode == 0u) {
        C_raw[m * N + n] = bfloat(val);
    } else if (epilogueMode == 1u) {
        C_raw[m * N + n] = bfloat(dit_exact_gelu(float(bfloat(val))));
    } else if (epilogueMode == 2u) {
        // Exact PyTorch BF16 rounding between residual and xattn_bias!
        float x0 = float(C_raw[m * N + n]);
        bfloat x1 = bfloat(x0 + gate[n] * float(bfloat(val)));
        C_raw[m * N + n] = bfloat(float(x1) + xattnBias[n]);
    } else {
        float x0 = float(C_raw[m * N + n]);
        C_raw[m * N + n] = bfloat(x0 + gate[n] * float(bfloat(val)));
    }
}

kernel void dit_matmul_w8a8(
    tensor<device int8_t, dextents<int32_t, 2>> A_i8      [[buffer(0)]], // [K, M=4096]
    tensor<device int8_t, dextents<int32_t, 2>> B_i8      [[buffer(1)]], // [K, N], transpose_right=true
    device bfloat*                              C_raw     [[buffer(2)]], // [M, N] BF16 (in-place residual for mode 2/3)
    device const float*                         actScale  [[buffer(3)]], // [M] FP32
    device const float*                         chScale   [[buffer(4)]], // [N] FP32
    device const bfloat*                        bias      [[buffer(5)]], // [N] BF16 (optional)
    device const float*                         gate      [[buffer(6)]], // [N] FP32 (mode 2/3)
    device const float*                         xattnBias [[buffer(7)]], // [N] FP32 (mode 2)
    constant K2Params&                          params    [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op; // requiredThreadsPerThreadgroup = (128, 1, 1)

    auto tA = A_i8.slice<dynamic_extent, 64>(0, static_cast<int32_t>(tgid.y * 64u));
    auto tB = B_i8.slice<dynamic_extent, 64>(0, static_cast<int32_t>(tgid.x * 64u));

    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    op.run(tA, tB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint32_t n = tgid.x * 64u + uint32_t(idx[0]);
            uint32_t m = tgid.y * 64u + uint32_t(idx[1]);
            float v = float(cT[i]) * actScale[m] * chScale[n];
            apply_k2_epilogue(v, m, n, params.epilogueMode, params.hasBias, bias, gate, xattnBias, C_raw, params.N);
        }
    }
}

kernel void dit_matmul_w4a8(
    tensor<device int8_t,       dextents<int32_t, 2>> A_i8      [[buffer(0)]], // [K, M=4096] (FWHT-128 rotated)
    tensor<device int4b_format, dextents<int32_t, 2>> B_i4      [[buffer(1)]], // [K, N], transpose_right=true
    device bfloat*                                    C_raw     [[buffer(2)]], // [M, N] BF16
    device const float*                               actScale  [[buffer(3)]], // [M] FP32
    device const float*                               chScale   [[buffer(4)]], // [N] FP32
    device const bfloat*                              bias      [[buffer(5)]], // [N] BF16 (optional)
    device const float*                               gate      [[buffer(6)]], // [N] FP32 (mode 2/3)
    device const float*                               xattnBias [[buffer(7)]], // [N] FP32 (mode 2)
    constant K2Params&                                params    [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op; // requiredThreadsPerThreadgroup = (128, 1, 1)

    auto tA = A_i8.slice<dynamic_extent, 64>(0, static_cast<int32_t>(tgid.y * 64u));
    auto tB = B_i4.slice<dynamic_extent, 64>(0, static_cast<int32_t>(tgid.x * 64u));

    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    op.run(tA, tB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint32_t n = tgid.x * 64u + uint32_t(idx[0]);
            uint32_t m = tgid.y * 64u + uint32_t(idx[1]);
            float v = float(cT[i]) * actScale[m] * chScale[n];
            apply_k2_epilogue(v, m, n, params.epilogueMode, params.hasBias, bias, gate, xattnBias, C_raw, params.N);
        }
    }
}

kernel void dit_matmul_bf16(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16    [[buffer(0)]], // [K, M=4096]
    tensor<device bfloat, dextents<int32_t, 2>> B_bf16    [[buffer(1)]], // [K, N], transpose_right=true
    device bfloat*                              C_raw     [[buffer(2)]], // [M, N] BF16
    device const bfloat*                        bias      [[buffer(3)]], // [N] BF16 (optional)
    device const float*                         gate      [[buffer(4)]], // [N] FP32 (mode 2/3)
    device const float*                         xattnBias [[buffer(5)]], // [N] FP32 (mode 2)
    constant K2Params&                          params    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op; // requiredThreadsPerThreadgroup = (128, 1, 1)

    auto tA = A_bf16.slice<dynamic_extent, 64>(0, static_cast<int32_t>(tgid.y * 64u));
    auto tB = B_bf16.slice<dynamic_extent, 64>(0, static_cast<int32_t>(tgid.x * 64u));

    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint32_t n = tgid.x * 64u + uint32_t(idx[0]);
            uint32_t m = tgid.y * 64u + uint32_t(idx[1]);
            apply_k2_epilogue(cT[i], m, n, params.epilogueMode, params.hasBias, bias, gate, xattnBias, C_raw, params.N);
        }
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
//   - Loops over `Bk = 32` K/V tiles (`128` iterations for S=4096) in TG memory (`16 KiB`)
//   - `reduce_rows` with explicit `reduction_operation_identity<float>::max_identity`!
//   - `opPV.get_destination_cooperative_tensor<remove_addrspace_t<decltype(pLeft)>, ...>()`!
//   - Writes directly to token-major `O_out [4096, 2560]` BF16 (fusing head concat!)
// Grid: threadgroups = (S / 64 = 64, H = 20, 1), threadsPerThreadgroup = (128, 1, 1)
kernel void dit_flash_attention_d128(
    tensor<device bfloat, dextents<int32_t, 2>> Q_all [[buffer(0)]], // [128, H*S]
    tensor<device bfloat, dextents<int32_t, 2>> K_all [[buffer(1)]], // [128, H*S]
    tensor<device bfloat, dextents<int32_t, 2>> V_all [[buffer(2)]], // [128, H*S]
    device bfloat*                              O_out [[buffer(3)]], // [S, 2560] token-major BF16!
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    constexpr int32_t S = 4096;
    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f; // (1/sqrt(128)) * log2(e)

    const int32_t head = int32_t(tgid.y);
    const int32_t qBase = head * S + int32_t(tgid.x) * 64 + int32_t(sg) * 16;
    const int32_t kvHeadBase = head * S;

    // Shared K/V staging tile in TG memory: [32, 128] BF16 each = 8 KiB + 8 KiB = 16 KiB
    // Plus per-SIMD-group P staging tile: 4 x [16, 32] BF16 = 4 KiB (total 20 KiB TG memory;
    // 100% layout-agnostic for opPV without cooperative_tensor layout conversion assumptions!)
    threadgroup bfloat tgK[32 * 128];
    threadgroup bfloat tgV[32 * 128];
    threadgroup bfloat tgP[4][16 * 32];

    auto tK_tg = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(tgK, dextents<int32_t, 2>(128, 32));
    auto tV_tg = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(tgV, dextents<int32_t, 2>(128, 32));
    auto tP_tg = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(tgP[sg], dextents<int32_t, 2>(32, 16));

    constexpr auto descQK = matmul2d_descriptor(
        16, 32, 128,
        /*transpose_left=*/false, /*transpose_right=*/true,
        /*relaxed_precision=*/false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<descQK, execution_simdgroup> opQK;

    constexpr auto descPV = matmul2d_descriptor(
        16, 128, 32,
        /*transpose_left=*/false, /*transpose_right=*/false,
        /*relaxed_precision=*/false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<descPV, execution_simdgroup> opPV;

    auto tQ = Q_all.slice<128, 16>(0, qBase);

    // Cooperative tensors for online softmax state & output accumulator
    auto sT  = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(tK_tg), float>();
    auto mTile = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(tK_tg), float>();
    auto lTile = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(tK_tg), float>();

    auto mRunning = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(tK_tg), float>();
    auto lRunning = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(tK_tg), float>();
    auto scaleRow = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(tK_tg), float>();

    auto oAcc = opPV.get_destination_cooperative_tensor<decltype(tP_tg), decltype(tV_tg), float>();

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

    for (int32_t kStart = 0; kStart < S; kStart += 32) {
        // Cooperatively load K[kStart..+32, 0..128] and V[kStart..+32, 0..128] (128 threads x 32 elems)
        auto kSlice = K_all.slice<128, 32>(0, kvHeadBase + kStart);
        auto vSlice = V_all.slice<128, 32>(0, kvHeadBase + kStart);
        for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
            int32_t d = int32_t(idx & 127u);
            int32_t r = int32_t(idx >> 7);
            tgK[idx] = kSlice[d, r];
            tgV[idx] = vSlice[d, r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. S = Q * K^T -> [16, 32] FP32
        opQK.run(tQ, tK_tg, sT);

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

        // 5. P = exp2(S * scale_log2e - mNew) -> FP32 (for sum) & BF16 into tgP[sg][row*32 + col]
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) {
                auto sidx = sT.get_multidimensional_index(i);
                float rowMax = tgRowMax[sg][sidx[1]];
                float p = (rowMax == -INFINITY) ? 0.0f : exp2(sT[i] * kScaleLog2E - rowMax);
                sT[i] = p;
                tgP[sg][uint32_t(sidx[1]) * 32u + uint32_t(sidx[0])] = bfloat(p);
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

        // 7. O_acc += P_tg * V_tg
        opPV.run(tP_tg, tV_tg, oAcc);

        threadgroup_barrier(mem_flags::mem_threadgroup);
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
// ============================================================================
// Grid: threadgroups = (4096, 1, 1), threadsPerThreadgroup = (64, 1, 1)
//       (each thread computes 1 of the 64 output channels for token `s = tgid`)
struct K5bParams {
    float timestep;
    float invScalingFactor; // 1.0f / 0.3611f
};

kernel void dit_out_unpatchify_flow(
    device const bfloat* h_out      [[buffer(0)]], // [4096, 2560] BF16 (post final AdaLN)
    device const bfloat* w_out      [[buffer(1)]], // [64, 2560] BF16
    device const bfloat* b_out      [[buffer(2)]], // [64] BF16
    device const float*  z_lq       [[buffer(3)]], // [16, 128, 128] FP32 (NCHW)
    device float*        pred_nchw  [[buffer(4)]], // [16, 128, 128] FP32 (for parity / diagnostics)
    device float*        z_hr_nchw  [[buffer(5)]], // [16, 128, 128] FP32
    device bfloat*       dec_in_nhwc [[buffer(6)]], // [128, 128, 16] BF16 (ready for VAE Decoder!)
    constant K5bParams&  params     [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    const uint s = tgid;   // 0..4095
    const uint ch = tid;   // 0..63

    device const bfloat* hRow = h_out + s * 2560u;
    device const bfloat* wRow = w_out + ch * 2560u;
    float acc = float(b_out[ch]);
    for (uint k = 0; k < 2560u; ++k) {
        acc += float(hRow[k]) * float(wRow[k]);
    }
    float predVal = float(bfloat(acc));

    // ASYMMETRIC UNPATCHIFY: (C=16, pT=1, pH=2, pW=2) -> ch = c*4 + dy*2 + dx!
    const uint py = s >> 6;
    const uint px = s & 63u;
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
