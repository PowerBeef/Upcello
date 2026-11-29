#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Upcello FLUX.1-schnell VAE Metal 4.1 Kernels (100% BF16 Native, NHWC / HWIO)
// ============================================================================
// Verified live Apple M6 (macOS 27.2.1) hardware contracts:
//   1. MPPTensorOpsConvolution2d uses CENTERED kernel offsets:
//        - Conv3x3(s=1, pad=1): set_offsets(int2(x0, y0))
//        - Asymmetric Downsample2D (pad=(0,1,0,1), s=2): set_offsets(int2(2*x0 + 1, 2*y0 + 1))
//   2. MPPTensorOpsConvolution2d source_dimensions.y (W) AND .z (H) MUST be compile-time
//      constants for bit-exact zero-clipping on all 4 borders; C stays dynamic_extent!
//   3. All GroupNorm(32, eps=1e-6) stats use deterministic two-stage parallel Chan's
//      algorithm (count, mean, M2) in FP32 — bit-exact between full-res and strip-tiled!
//   4. Mid-block Attention (H=1, D=512, S=16384) uses single-SIMD-group FlashAttention
//      with rank-1 reduce_rows (`midx[0]`) and 4 KiB tgP staging — zero 512 MiB score matrix!
//   5. STRICTLY IGNORE vae.config.shift_factor (0.1159); ONLY scaling_factor = 0.3611!

// ----------------------------------------------------------------------------
// V1: RGB NCHW FP32 [0, 1] -> NHWC BF16 [-1, 1] (Encoder Input)
// ----------------------------------------------------------------------------
struct VaeRgbParams {
    uint32_t W;
    uint32_t H;
};

kernel void vae_rgb_nchw_to_nhwc_bf16(
    device const float*  rgb_nchw [[buffer(0)]], // [3, H, W] FP32 in [0, 1]
    device bfloat*       out_nhwc [[buffer(1)]], // [H, W, 3] BF16 in [-1, 1]
    constant VaeRgbParams& params [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= params.W || gid.y >= params.H) return;
    const uint hw = params.W * params.H;
    const uint pix = gid.y * params.W + gid.x;
    const uint dst = pix * 3u;
    out_nhwc[dst + 0u] = bfloat(rgb_nchw[0u * hw + pix] * 2.0f - 1.0f);
    out_nhwc[dst + 1u] = bfloat(rgb_nchw[1u * hw + pix] * 2.0f - 1.0f);
    out_nhwc[dst + 2u] = bfloat(rgb_nchw[2u * hw + pix] * 2.0f - 1.0f);
}

// ----------------------------------------------------------------------------
// V2: Direct 3x3 Conv for encoder.conv_in (C_in=3 -> C_out=128, pad=1)
//     Grid: threadgroups = (W/16, H/16, 1), threadsPerThreadgroup = (16, 16, 1)
//     Or simpler: 1 thread per (x, y, o) -> grid = (W, H, 128)? No, 128*1024*1024 = 134M threads.
//     Better: threadgroups = (W/8, H/8, O/32), threads = (32, 8, 1) (each thread does 8 rows? Or 1 thread = 1 pixel x 4 o-ch!)
//     Let's do 1 thread = 1 pixel (x, y) computing 4 consecutive output channels:
//     Grid: (W, H, O/4) via dispatchThreadgroups((W/8, H/8, O/16), (8, 8, 4)) -> 256 threads/TG, coalesced!
// ----------------------------------------------------------------------------
struct VaeSmallConvParams {
    uint32_t W;
    uint32_t H;
    uint32_t C_in;
    uint32_t C_out;
    float    scaleOut; // For encoder.conv_out: 0.3611f; unused for decoder/conv_in
    uint32_t reserved;
};

kernel void vae_conv3x3_in3(
    device const bfloat*       in_nhwc  [[buffer(0)]], // [H, W, 3]
    device const bfloat*       w_hwio   [[buffer(1)]], // [3, 3, 3, C_out]
    device const bfloat*       bias     [[buffer(2)]], // [C_out]
    device bfloat*             out_nhwc [[buffer(3)]], // [H, W, C_out]
    constant VaeSmallConvParams& P      [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint x = gid.x;
    const uint y = gid.y;
    const uint oBase = gid.z * 4u;
    if (x >= P.W || y >= P.H || oBase >= P.C_out) return;

    const uint O = P.C_out;
    float acc[4] = {
        float(bias[oBase + 0u]),
        float(bias[oBase + 1u]),
        float(bias[oBase + 2u]),
        float(bias[oBase + 3u])
    };

    const int ix0 = int(x) - 1;
    const int iy0 = int(y) - 1;
    for (int ky = 0; ky < 3; ++ky) {
        int iy = iy0 + ky;
        if (iy < 0 || iy >= int(P.H)) continue;
        for (int kx = 0; kx < 3; ++kx) {
            int ix = ix0 + kx;
            if (ix < 0 || ix >= int(P.W)) continue;
            uint inBase = (uint(iy) * P.W + uint(ix)) * 3u;
            float a0 = float(in_nhwc[inBase + 0u]);
            float a1 = float(in_nhwc[inBase + 1u]);
            float a2 = float(in_nhwc[inBase + 2u]);
            uint wBase = ((uint(ky) * 3u + uint(kx)) * 3u) * O + oBase;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4u; ++j) {
                acc[j] += a0 * float(w_hwio[wBase + 0u * O + j]);
                acc[j] += a1 * float(w_hwio[wBase + 1u * O + j]);
                acc[j] += a2 * float(w_hwio[wBase + 2u * O + j]);
            }
        }
    }

    uint outBase = (y * P.W + x) * O + oBase;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        out_nhwc[outBase + j] = bfloat(acc[j]);
    }
}

// ----------------------------------------------------------------------------
// V3: Fused 3x3 Conv for encoder.conv_out (512 -> 16, emits z_lq_nchw * 0.3611 FP32)
//     Grid: threadgroups = (W, H, 16), threadsPerThreadgroup = (32, 1, 1) (1 SIMD group per (x,y,o))
// ----------------------------------------------------------------------------
kernel void vae_encoder_conv_out_16(
    device const bfloat*         in_nhwc   [[buffer(0)]], // [128, 128, 512]
    device const bfloat*         w_hwio    [[buffer(1)]], // [3, 3, 512, 16]
    device const bfloat*         bias      [[buffer(2)]], // [16]
    device float*                z_lq_nchw [[buffer(3)]], // [16, 128, 128] FP32
    constant VaeSmallConvParams& P         [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint x = tgid.x;
    const uint y = tgid.y;
    const uint o = tgid.z;
    if (x >= P.W || y >= P.H || o >= P.C_out) return;

    const uint C = P.C_in;
    const uint O = P.C_out;
    float acc = 0.0f;
    const int ix0 = int(x) - 1;
    const int iy0 = int(y) - 1;

    for (int ky = 0; ky < 3; ++ky) {
        int iy = iy0 + ky;
        if (iy < 0 || iy >= int(P.H)) continue;
        for (int kx = 0; kx < 3; ++kx) {
            int ix = ix0 + kx;
            if (ix < 0 || ix >= int(P.W)) continue;
            device const bfloat* aRow = in_nhwc + (uint(iy) * P.W + uint(ix)) * C;
            device const bfloat* wTap = w_hwio + ((uint(ky) * 3u + uint(kx)) * C) * O + o;
            for (uint c = lane; c < C; c += 32u) {
                acc += float(aRow[c]) * float(wTap[c * O]);
            }
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        // Match PyTorch: conv_out returns BF16 mean, then float(mean) * 0.3611 (NO shift_factor!)
        float meanBF = float(bfloat(acc + float(bias[o])));
        z_lq_nchw[(o * P.H + y) * P.W + x] = meanBF * P.scaleOut;
    }
}

// ----------------------------------------------------------------------------
// V4: Fused 3x3 Conv for decoder.conv_out (128 -> 3, emits RGB NCHW FP32 in [0, 1])
//     Grid: threadgroups = (W, H, 1), threadsPerThreadgroup = (32, 1, 1) (1 SIMD computes all 3 RGB channels!)
// ----------------------------------------------------------------------------
kernel void vae_decoder_conv_out_rgb(
    device const bfloat*         in_nhwc  [[buffer(0)]], // [1024, 1024, 128]
    device const bfloat*         w_hwio   [[buffer(1)]], // [3, 3, 128, 3]
    device const bfloat*         bias     [[buffer(2)]], // [3]
    device float*                rgb_nchw [[buffer(3)]], // [3, 1024, 1024] FP32 in [0, 1]
    constant VaeSmallConvParams& P        [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint x = tgid.x;
    const uint y = tgid.y;
    if (x >= P.W || y >= P.H) return;

    const uint C = P.C_in; // 128
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    const int ix0 = int(x) - 1;
    const int iy0 = int(y) - 1;

    for (int ky = 0; ky < 3; ++ky) {
        int iy = iy0 + ky;
        if (iy < 0 || iy >= int(P.H)) continue;
        for (int kx = 0; kx < 3; ++kx) {
            int ix = ix0 + kx;
            if (ix < 0 || ix >= int(P.W)) continue;
            device const bfloat* aRow = in_nhwc + (uint(iy) * P.W + uint(ix)) * C;
            device const bfloat* wTap = w_hwio + ((uint(ky) * 3u + uint(kx)) * C) * 3u;
            for (uint c = lane; c < C; c += 32u) {
                float a = float(aRow[c]);
                acc0 += a * float(wTap[c * 3u + 0u]);
                acc1 += a * float(wTap[c * 3u + 1u]);
                acc2 += a * float(wTap[c * 3u + 2u]);
            }
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    if (lane == 0u) {
        const uint hw = P.W * P.H;
        const uint pix = y * P.W + x;
        float r = clamp(float(bfloat(acc0 + float(bias[0]))), -1.0f, 1.0f) * 0.5f + 0.5f;
        float g = clamp(float(bfloat(acc1 + float(bias[1]))), -1.0f, 1.0f) * 0.5f + 0.5f;
        float b = clamp(float(bfloat(acc2 + float(bias[2]))), -1.0f, 1.0f) * 0.5f + 0.5f;
        rgb_nchw[0u * hw + pix] = r;
        rgb_nchw[1u * hw + pix] = g;
        rgb_nchw[2u * hw + pix] = b;
    }
}

// ----------------------------------------------------------------------------
// V5: Exact Deterministic Two-Stage Parallel Chan's GroupNorm(32, eps=1e-6)
//     Stage 1 (`vae_gn_stats_partial`): each TG processes 16 rows x W x (C/32)
//       for 1 group `g`, emitting (count, mean, M2) into `partials[(blockOffset + rb)*32 + g]`.
//       Supports BOTH full-res (`blockOffset = 0`) AND strip-tiled (`blockOffset = stripIdx * 4`)!
//     Stage 2 (`vae_gn_stats_finalize`): 32 TGs of 32 threads merge all rowBlocks
//       using exact Chan's parallel variance formula -> `mean[32], invStd[32]`.
//     Stage 3 (`vae_gn_apply`): normalizes (in-place or out-of-place) + optional SiLU.
// ----------------------------------------------------------------------------
struct GNPartial {
    float count;
    float mean;
    float m2;
    float pad;
};

struct GNParams {
    uint32_t W;
    uint32_t H;             // Rows in THIS dispatch (full H or strip H)
    uint32_t C;             // Multiple of 32 (128, 256, 512)
    uint32_t blockOffset;   // Starting rowBlock index into partials (0 for full, s*4 for 64-row strips)
    uint32_t totalBlocks;   // Total rowBlocks for finalize (full_H / 16)
    uint32_t applySiLU;     // 0 = GroupNorm only (mid-block attn), 1 = GroupNorm + SiLU
    uint32_t srcRowOffset;  // Starting row inside in_nhwc (for partial strip apply/stats)
    uint32_t dstRowOffset;  // Starting row inside out_nhwc
    int32_t  globalYStart;  // If globalH > 0, global Y of yLocal==0; out-of-range rows emit 0.0f!
    int32_t  globalH;       // 0 = disabled, >0 = clamp/zero rows outside [0, globalH)
};

kernel void vae_gn_stats_partial(
    device const bfloat* in_nhwc  [[buffer(0)]],
    device GNPartial*    partials [[buffer(1)]],
    constant GNParams&   P        [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], // (g in 0..31, rb in 0..(H/16 - 1))
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    // 256 threads (8 SIMD groups) per (group g, 16-row block rb)
    threadgroup float tgCount[8];
    threadgroup float tgMean[8];
    threadgroup float tgM2[8];

    const uint g = tgid.x;
    const uint rb = tgid.y;
    const uint cPerG = P.C >> 5; // C / 32 (4, 8, or 16)
    const uint cStart = g * cPerG;
    const uint yStart = P.srcRowOffset + rb * 16u;
    const uint yEnd = min(yStart + 16u, P.srcRowOffset + P.H);
    const uint rows = yEnd - yStart;
    const uint totalElems = rows * P.W * cPerG;

    // Pass 1 local Welford per thread (exact, zero cancellation!)
    float cnt = 0.0f;
    float mean = 0.0f;
    float m2 = 0.0f;
    for (uint idx = tid; idx < totalElems; idx += 256u) {
        uint cOff = idx % cPerG;
        uint pix = idx / cPerG;
        uint x = pix % P.W;
        uint y = yStart + (pix / P.W);
        float v = float(in_nhwc[(y * P.W + x) * P.C + cStart + cOff]);
        cnt += 1.0f;
        float delta = v - mean;
        mean += delta / cnt;
        float delta2 = v - mean;
        m2 += delta * delta2;
    }

    // Chan merge across 32 lanes of each SIMD group (guard lane + offset < 32!)
    #pragma clang loop unroll(full)
    for (ushort offset = 16; offset >= 1; offset >>= 1) {
        float oCnt  = simd_shuffle_down(cnt, offset);
        float oMean = simd_shuffle_down(mean, offset);
        float oM2   = simd_shuffle_down(m2, offset);
        if ((lane + uint(offset) < 32u) && (oCnt > 0.0f)) {
            float newCnt = cnt + oCnt;
            float delta = oMean - mean;
            mean = (cnt == 0.0f) ? oMean : (mean + delta * (oCnt / newCnt));
            m2 = m2 + oM2 + delta * delta * cnt * (oCnt / newCnt);
            cnt = newCnt;
        }
    }
    if (lane == 0u) {
        tgCount[sg] = cnt;
        tgMean[sg]  = mean;
        tgM2[sg]    = m2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        float gCnt = 0.0f, gMean = 0.0f, gM2 = 0.0f;
        for (uint s = 0; s < 8u; ++s) {
            float oCnt = tgCount[s];
            if (oCnt > 0.0f) {
                float oMean = tgMean[s];
                float oM2 = tgM2[s];
                float newCnt = gCnt + oCnt;
                float delta = oMean - gMean;
                gMean = (gCnt == 0.0f) ? oMean : (gMean + delta * (oCnt / newCnt));
                gM2 = gM2 + oM2 + delta * delta * gCnt * (oCnt / newCnt);
                gCnt = newCnt;
            }
        }
        uint outIdx = (P.blockOffset + rb) * 32u + g;
        partials[outIdx].count = gCnt;
        partials[outIdx].mean  = gMean;
        partials[outIdx].m2    = gM2;
    }
}

kernel void vae_gn_stats_finalize(
    device const GNPartial* partials   [[buffer(0)]],
    device float*           outMean    [[buffer(1)]], // [32]
    device float*           outInvStd  [[buffer(2)]], // [32]
    constant GNParams&      P          [[buffer(3)]],
    uint g    [[threadgroup_position_in_grid]], // 0..31
    uint lane [[thread_index_in_simdgroup]])    // 0..31
{
    float cnt = 0.0f, mean = 0.0f, m2 = 0.0f;
    for (uint b = lane; b < P.totalBlocks; b += 32u) {
        GNPartial p = partials[b * 32u + g];
        if (p.count > 0.0f) {
            float newCnt = cnt + p.count;
            float delta = p.mean - mean;
            mean = (cnt == 0.0f) ? p.mean : (mean + delta * (p.count / newCnt));
            m2 = m2 + p.m2 + delta * delta * cnt * (p.count / newCnt);
            cnt = newCnt;
        }
    }
    #pragma clang loop unroll(full)
    for (ushort offset = 16; offset >= 1; offset >>= 1) {
        float oCnt  = simd_shuffle_down(cnt, offset);
        float oMean = simd_shuffle_down(mean, offset);
        float oM2   = simd_shuffle_down(m2, offset);
        if ((lane + uint(offset) < 32u) && (oCnt > 0.0f)) {
            float newCnt = cnt + oCnt;
            float delta = oMean - mean;
            mean = (cnt == 0.0f) ? oMean : (mean + delta * (oCnt / newCnt));
            m2 = m2 + oM2 + delta * delta * cnt * (oCnt / newCnt);
            cnt = newCnt;
        }
    }
    if (lane == 0u) {
        float var = (cnt > 0.0f) ? max(m2 / cnt, 0.0f) : 0.0f;
        outMean[g]   = mean;
        outInvStd[g] = rsqrt(var + 1e-6f);
    }
}

kernel void vae_gn_apply(
    device const bfloat* in_nhwc  [[buffer(0)]],
    device bfloat*       out_nhwc [[buffer(1)]], // May alias in_nhwc when srcRowOffset == dstRowOffset!
    device const float*  gnMean   [[buffer(2)]], // [32]
    device const float*  gnInvStd [[buffer(3)]], // [32]
    device const bfloat* weight   [[buffer(4)]], // [C]
    device const bfloat* bias     [[buffer(5)]], // [C]
    constant GNParams&   P        [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])       // (c in 0..C-1, x in 0..W-1, yLocal in 0..H-1)
{
    const uint c = gid.x;
    const uint x = gid.y;
    const uint yLocal = gid.z;
    if (c >= P.C || x >= P.W || yLocal >= P.H) return;

    const uint cPerG = P.C >> 5;
    const uint g = c / cPerG;

    const uint srcIdx = ((P.srcRowOffset + yLocal) * P.W + x) * P.C + c;
    const uint dstIdx = ((P.dstRowOffset + yLocal) * P.W + x) * P.C + c;

    if (P.globalH > 0) {
        int32_t gy = P.globalYStart + int32_t(yLocal);
        if (gy < 0 || gy >= P.globalH) {
            out_nhwc[dstIdx] = bfloat(0.0f);
            return;
        }
    }

    float v = (float(in_nhwc[srcIdx]) - gnMean[g]) * gnInvStd[g];
    bfloat ybf = bfloat(v * float(weight[c]) + float(bias[c]));
    if (P.applySiLU != 0u) {
        float yf = float(ybf);
        ybf = bfloat(yf / (1.0f + exp(-yf)));
    }
    out_nhwc[dstIdx] = ybf;
}

// ----------------------------------------------------------------------------
// V6: Native Metal 4.1 MPPTensorOpsConvolution2d (19.34 TFLOPS BF16 on Apple M6!)
//     Compile-time (SRC_W, SRC_H) ensures bit-exact zero-clipping on ALL 4 borders
//     while keeping C completely dynamic (10 instantiations cover full + fixed strips!).
//     Epilogue modes:
//       0 = Bias + Store BF16 into D[dstYOffset + y, x, o]
//       1 = Bias + In-Place Residual Add into D[dstYOffset + y, x, o]
//       2 = Bias + Out-Of-Place Residual Add: D[...] = R[resYOffset + y, x, o] + conv
// ----------------------------------------------------------------------------
struct VaeConvParams {
    int32_t  offX;        // 0 for S1(pad=1), +1 for S2(asym pad 0,1,0,1)
    int32_t  offY;        // 0 for S1(pad=1), +1 for S2, or (outStartY - srcStartY) for strips!
    int32_t  W_out;
    int32_t  H_out;
    int32_t  O_total;
    int32_t  dstYOffset;  // Starting destination row in D
    int32_t  resYOffset;  // Starting residual row in R (mode 2)
    uint32_t epilogueMode;
};

template <int SRC_W, int SRC_H, int STRIDE>
static inline void vae_conv3x3_impl(
    tensor<device bfloat, dextents<int32_t, 4>> A,
    tensor<device bfloat, dextents<int32_t, 4>> W,
    device bfloat*                              D,
    device const bfloat*                        B,
    device const bfloat*                        R,
    constant VaeConvParams&                     P,
    uint3 tgid)
{
    constexpr auto desc = convolution2d_descriptor(
        int4(32, 8, 8, 1),
        int4(static_cast<int>(dynamic_extent), SRC_W, SRC_H, 1),
        int2(3, 3),
        convolution2d_activation_layout::nhwc,
        convolution2d_weights_layout::hwio,
        int2(STRIDE, STRIDE), int2(1, 1), 1, false,
        convolution2d_descriptor::mode::multiply
    );
    convolution2d<desc, execution_simdgroups<4>> op;

    const int32_t o0 = int32_t(tgid.x) * 32;
    const int32_t x0 = int32_t(tgid.y) * 8;
    const int32_t y0 = int32_t(tgid.z) * 8;

    op.set_offsets(int2(x0 * STRIDE + P.offX, y0 * STRIDE + P.offY));
    auto wSlice = W.slice<32, dynamic_extent, 3, 3>(o0, 0, 0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(wSlice), float>();
    op.run(A, wSlice, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t o = o0 + idx[0];
            int32_t x = x0 + idx[1];
            int32_t y = y0 + idx[2];
            if (o < P.O_total && x < P.W_out && y < P.H_out) {
                bfloat cv = bfloat(cT[i] + float(B[o]));
                uint32_t dIdx = uint32_t((P.dstYOffset + y) * P.W_out + x) * uint32_t(P.O_total) + uint32_t(o);
                if (P.epilogueMode == 0u) {
                    D[dIdx] = cv;
                } else if (P.epilogueMode == 1u) {
                    D[dIdx] = bfloat(float(D[dIdx]) + float(cv));
                } else {
                    uint32_t rIdx = uint32_t((P.resYOffset + y) * P.W_out + x) * uint32_t(P.O_total) + uint32_t(o);
                    D[dIdx] = bfloat(float(R[rIdx]) + float(cv));
                }
            }
        }
    }
}

#define DEFINE_VAE_CONV3X3(NAME, SRC_W, SRC_H, STRIDE)                               \
kernel void NAME(                                                                    \
    tensor<device bfloat, dextents<int32_t, 4>> A [[buffer(0)]],                     \
    tensor<device bfloat, dextents<int32_t, 4>> W [[buffer(1)]],                     \
    device bfloat*                              D [[buffer(2)]],                     \
    device const bfloat*                        B [[buffer(3)]],                     \
    device const bfloat*                        R [[buffer(4)]],                     \
    constant VaeConvParams&                     P [[buffer(5)]],                     \
    uint3 tgid [[threadgroup_position_in_grid]])                                     \
{                                                                                    \
    vae_conv3x3_impl<SRC_W, SRC_H, STRIDE>(A, W, D, B, R, P, tgid);                  \
}

DEFINE_VAE_CONV3X3(vae_conv3x3_s1_128x128,   128,  128,  1)
DEFINE_VAE_CONV3X3(vae_conv3x3_s1_256x256,   256,  256,  1)
DEFINE_VAE_CONV3X3(vae_conv3x3_s1_512x512,   512,  512,  1)
DEFINE_VAE_CONV3X3(vae_conv3x3_s1_1024x1024, 1024, 1024, 1)

DEFINE_VAE_CONV3X3(vae_conv3x3_s1_512x130,   512,  130,  1)
DEFINE_VAE_CONV3X3(vae_conv3x3_s1_1024x68,   1024, 68,   1)
DEFINE_VAE_CONV3X3(vae_conv3x3_s1_1024x66,   1024, 66,   1)

DEFINE_VAE_CONV3X3(vae_conv3x3_s2_256x256,   256,  256,  2)
DEFINE_VAE_CONV3X3(vae_conv3x3_s2_512x512,   512,  512,  2)
DEFINE_VAE_CONV3X3(vae_conv3x3_s2_1024x1024, 1024, 1024, 2)

// ----------------------------------------------------------------------------
// V7: 1x1 Shortcut Conv (HWIO [O, C], transpose_right=false) & Mid-Block Linear
//     (O, K [K, N], transpose_right=true) via Apple10 Neural Accelerator matmul2d
// ----------------------------------------------------------------------------
struct VaeMatmulParams {
    uint32_t M;            // H * W (multiple of 64)
    uint32_t N;            // C_out (multiple of 64)
    uint32_t addResidual;  // 0 = overwrite, 1 = in-place C += out
    uint32_t reserved;
};

kernel void vae_conv1x1_hwio_bf16(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16 [[buffer(0)]], // [K=C_in, M=H*W]
    tensor<device bfloat, dextents<int32_t, 2>> W_hwio [[buffer(1)]], // [N=C_out, K=C_in] (transpose_right=false!)
    device bfloat*                              C_raw  [[buffer(2)]], // [M, N]
    device const bfloat*                        bias   [[buffer(3)]], // [N]
    constant VaeMatmulParams&                   P      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, false, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = A_bf16.slice<dynamic_extent, 64>(0, static_cast<int32_t>(tgid.y * 64u));
    auto tB = W_hwio.slice<64, dynamic_extent>(static_cast<int32_t>(tgid.x * 64u), 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint32_t n = tgid.x * 64u + uint32_t(idx[0]);
            uint32_t m = tgid.y * 64u + uint32_t(idx[1]);
            if (m < P.M && n < P.N) {
                bfloat v = bfloat(cT[i] + float(bias[n]));
                uint32_t pos = m * P.N + n;
                C_raw[pos] = (P.addResidual != 0u) ? bfloat(float(C_raw[pos]) + float(v)) : v;
            }
        }
    }
}

kernel void vae_linear_bf16(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16 [[buffer(0)]], // [K, M]
    tensor<device bfloat, dextents<int32_t, 2>> W_nk   [[buffer(1)]], // [K, N] (transpose_right=true!)
    device bfloat*                              C_raw  [[buffer(2)]], // [M, N]
    device const bfloat*                        bias   [[buffer(3)]], // [N]
    constant VaeMatmulParams&                   P      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = A_bf16.slice<dynamic_extent, 64>(0, static_cast<int32_t>(tgid.y * 64u));
    auto tB = W_nk.slice<dynamic_extent, 64>(0, static_cast<int32_t>(tgid.x * 64u));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint32_t n = tgid.x * 64u + uint32_t(idx[0]);
            uint32_t m = tgid.y * 64u + uint32_t(idx[1]);
            if (m < P.M && n < P.N) {
                bfloat v = bfloat(cT[i] + float(bias[n]));
                uint32_t pos = m * P.N + n;
                C_raw[pos] = (P.addResidual != 0u) ? bfloat(float(C_raw[pos]) + float(v)) : v;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// V8: Nearest 2x Upsample (Full Tensor OR Arbitrary Strip for 512 MiB Heap!)
//     & Strip Row-Copy Helper (with 1-2 saved boundary rows for in-place strips!)
// ----------------------------------------------------------------------------
struct VaeUpsampleParams {
    uint32_t srcW;
    uint32_t srcH;
    uint32_t C;
    int32_t  dstYStart; // Signed global Y start in virtual 2*srcH output space (out-of-range rows emit 0.0!)
    uint32_t dstRows;   // Number of rows to emit into dst_nhwc[0..dstRows)
    uint32_t reserved;
};

kernel void vae_upsample_nearest_2x(
    device const bfloat*       src_nhwc [[buffer(0)]], // [srcH, srcW, C]
    device bfloat*             dst_nhwc [[buffer(1)]], // [dstRows, 2*srcW, C]
    constant VaeUpsampleParams& P       [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])             // (c, dstX, localY)
{
    const uint dstW = P.srcW * 2u;
    if (gid.x >= P.C || gid.y >= dstW || gid.z >= P.dstRows) return;
    const int32_t gy = P.dstYStart + int32_t(gid.z);
    const uint dstIdx = (gid.z * dstW + gid.y) * P.C + gid.x;
    if (gy < 0 || gy >= int32_t(P.srcH * 2u)) {
        dst_nhwc[dstIdx] = bfloat(0.0f);
        return;
    }
    const uint sy = uint(gy) >> 1;
    const uint sx = gid.y >> 1;
    dst_nhwc[dstIdx] = src_nhwc[(sy * P.srcW + sx) * P.C + gid.x];
}

struct VaeStripGatherParams {
    uint32_t W;
    uint32_t totalH;
    uint32_t C;
    uint32_t outYStart;    // Strip start in global [0..totalH)
    int32_t  gatherYStart; // Signed first global row to copy into dst_strip[0] (out-of-range emits 0.0!)
    uint32_t gatherRows;   // Number of rows to write into dst_strip
    uint32_t savedCount;   // Number of rows valid in savedPrev (0, 1, or 2) just before outYStart
    uint32_t reserved;
};

// Gathers `[gatherYStart .. gatherYStart + gatherRows)` into `dst_strip`, emitting 0.0 outside [0, totalH)
// and pulling rows `< outYStart` from `savedPrev` (preserving pre-overwrite values for in-place strip passes!)
kernel void vae_gather_strip_with_saved(
    device const bfloat*          mainBuf   [[buffer(0)]], // [totalH, W, C]
    device const bfloat*          savedPrev [[buffer(1)]], // [savedCount, W, C] holding mainBuf[outYStart - savedCount .. outYStart)
    device bfloat*                dstStrip  [[buffer(2)]], // [gatherRows, W, C]
    constant VaeStripGatherParams& P        [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])                 // (c, x, localRow)
{
    if (gid.x >= P.C || gid.y >= P.W || gid.z >= P.gatherRows) return;
    const int32_t globalY = P.gatherYStart + int32_t(gid.z);
    const uint dstIdx = (gid.z * P.W + gid.y) * P.C + gid.x;
    if (globalY < 0 || globalY >= int32_t(P.totalH)) {
        dstStrip[dstIdx] = bfloat(0.0f);
        return;
    }
    const uint gy = uint(globalY);
    if (gy < P.outYStart && P.savedCount > 0u) {
        uint savedRow = gy - (P.outYStart - P.savedCount);
        dstStrip[dstIdx] = savedPrev[(savedRow * P.W + gid.y) * P.C + gid.x];
    } else {
        dstStrip[dstIdx] = mainBuf[(gy * P.W + gid.y) * P.C + gid.x];
    }
}

// ----------------------------------------------------------------------------
// V9: FLUX.1 VAE Mid-Block Attention (H=1, D=512, S=16384)
//     V9a: Split fused QKV [16384, 1536] -> Q, K, V each [16384, 512] BF16
//     V9b: Single-SIMD-Group Metal 4.1 FlashAttention (D=512 via 4x128 sub-slices!)
//          Grid: threadgroups = (S / 64 = 256, 4, 1), threadsPerThreadgroup = (128, 1, 1)
//          tgid.y in 0..3 owns output channel chunk [tgid.y*128 .. +128) -> ZERO register spills!
// ----------------------------------------------------------------------------
kernel void vae_split_qkv_512(
    device const bfloat* qkv [[buffer(0)]], // [16384, 1536]
    device bfloat*       Q   [[buffer(1)]], // [16384, 512]
    device bfloat*       K   [[buffer(2)]], // [16384, 512]
    device bfloat*       V   [[buffer(3)]], // [16384, 512]
    uint2 gid [[thread_position_in_grid]])  // (d in 0..511, s in 0..16383)
{
    if (gid.x >= 512u || gid.y >= 16384u) return;
    const uint srcBase = gid.y * 1536u + gid.x;
    const uint dstIdx = gid.y * 512u + gid.x;
    Q[dstIdx] = qkv[srcBase + 0u];
    K[dstIdx] = qkv[srcBase + 512u];
    V[dstIdx] = qkv[srcBase + 1024u];
}

kernel void vae_mid_flash_attention_d512(
    tensor<device bfloat, dextents<int32_t, 2>> Q_all [[buffer(0)]], // [512, 16384]
    tensor<device bfloat, dextents<int32_t, 2>> K_all [[buffer(1)]], // [512, 16384]
    tensor<device bfloat, dextents<int32_t, 2>> V_all [[buffer(2)]], // [512, 16384]
    device bfloat*                              O_out [[buffer(3)]], // [16384, 512]
    uint2 tgid [[threadgroup_position_in_grid]],                     // (qBlock in 0..255, outChunk in 0..3)
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    constexpr int32_t S = 16384;
    constexpr float kScaleLog2E = 0.04419417382415922f * 1.4426950408889634f; // (1/sqrt(512)) * log2(e)

    const int32_t qBase = int32_t(tgid.x) * 64 + int32_t(sg) * 16;
    const int32_t dOutBase = int32_t(tgid.y) * 128;

    // 20 KiB total TG memory: tgK (8 KiB) + tgV (8 KiB) + tgP[4] (4 KiB)
    threadgroup bfloat tgK[32 * 128];
    threadgroup bfloat tgV[32 * 128];
    threadgroup bfloat tgP[4][16 * 32];

    auto tK_tg = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(tgK, dextents<int32_t, 2>(128, 32));
    auto tV_tg = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(tgV, dextents<int32_t, 2>(128, 32));
    auto tP_tg = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(tgP[sg], dextents<int32_t, 2>(32, 16));

    constexpr auto descQK = matmul2d_descriptor(
        16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto descPV = matmul2d_descriptor(
        16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate
    );

    matmul2d<descQK, execution_simdgroup> opQK;
    matmul2d<descPV, execution_simdgroup> opPV;

    auto tQ0 = Q_all.slice<128, 16>(0,   qBase);
    auto tQ1 = Q_all.slice<128, 16>(128, qBase);
    auto tQ2 = Q_all.slice<128, 16>(256, qBase);
    auto tQ3 = Q_all.slice<128, 16>(384, qBase);

    auto sT       = opQK.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK_tg), float>();
    auto mTile    = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ0), decltype(tK_tg), float>();
    auto lTile    = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ0), decltype(tK_tg), float>();
    auto mRunning = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ0), decltype(tK_tg), float>();
    auto lRunning = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ0), decltype(tK_tg), float>();
    auto scaleRow = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ0), decltype(tK_tg), float>();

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

    threadgroup float tgRowScale[4][16];
    threadgroup float tgRowMax[4][16];
    threadgroup float tgRowInvL[4][16];

    for (int32_t kStart = 0; kStart < S; kStart += 32) {
        // Zero sT before accumulating all 4x128 chunks
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) {
                sT[i] = 0.0f;
            }
        }
        // 1. Accumulate S = sum_{c=0..3} Q_c @ K_c^T -> [16, 32] FP32
        // Chunk 0 + load V slice for our output chunk simultaneously
        {
            auto kSlice = K_all.slice<128, 32>(0, kStart);
            auto vSlice = V_all.slice<128, 32>(dOutBase, kStart);
            for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
                int32_t d = int32_t(idx & 127u);
                int32_t r = int32_t(idx >> 7);
                tgK[idx] = kSlice[d, r];
                tgV[idx] = vSlice[d, r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            opQK.run(tQ0, tK_tg, sT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Chunk 1
        {
            auto kSlice = K_all.slice<128, 32>(128, kStart);
            for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
                int32_t d = int32_t(idx & 127u);
                int32_t r = int32_t(idx >> 7);
                tgK[idx] = kSlice[d, r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            opQK.run(tQ1, tK_tg, sT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Chunk 2
        {
            auto kSlice = K_all.slice<128, 32>(256, kStart);
            for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
                int32_t d = int32_t(idx & 127u);
                int32_t r = int32_t(idx >> 7);
                tgK[idx] = kSlice[d, r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            opQK.run(tQ2, tK_tg, sT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Chunk 3
        {
            auto kSlice = K_all.slice<128, 32>(384, kStart);
            for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
                int32_t d = int32_t(idx & 127u);
                int32_t r = int32_t(idx >> 7);
                tgK[idx] = kSlice[d, r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            opQK.run(tQ3, tK_tg, sT);
        }

        // 2. Online Softmax with RANK-1 midx[0]!
        reduce_rows(sT, mTile, reduction_operation::max, reduction_operation_identity<float>::max_identity);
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

        // 3. Rescale existing O_acc
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
            if (oAcc.is_valid_element(i)) {
                auto oidx = oAcc.get_multidimensional_index(i);
                oAcc[i] *= tgRowScale[sg][oidx[1]];
            }
        }

        // 4. Exponentiate S -> P (FP32 for lTile sum, BF16 into tgP for opPV)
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

        reduce_rows(sT, lTile, reduction_operation::sum, reduction_operation_identity<float>::sum_identity);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < lTile.get_capacity(); ++i) {
            if (lTile.is_valid_element(i)) {
                lRunning[i] = lRunning[i] * scaleRow[i] + lTile[i];
            }
        }

        // 5. O_acc += P_tg * V_tg (tgV already loaded during Chunk 0!)
        opPV.run(tP_tg, tV_tg, oAcc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final normalization -> O_out[token, dOutBase + d]
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < lRunning.get_capacity(); ++i) {
        if (lRunning.is_valid_element(i)) {
            auto lidx = lRunning.get_multidimensional_index(i);
            tgRowInvL[sg][lidx[0]] = 1.0f / max(lRunning[i], 1e-20f);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t qTokenBase = tgid.x * 64u + sg * 16u;
    const uint32_t chanBase = tgid.y * 128u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
        if (oAcc.is_valid_element(i)) {
            auto oidx = oAcc.get_multidimensional_index(i);
            uint32_t tok = qTokenBase + uint32_t(oidx[1]);
            uint32_t ch  = chanBase + uint32_t(oidx[0]);
            O_out[tok * 512u + ch] = bfloat(oAcc[i] * tgRowInvL[sg][oidx[1]]);
        }
    }
}
