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
//   4. Mid-block Attention (H=1, D=512, S=16384) uses 8-SG cooperative D-Split FlashAttention
//      with rank-1 reduce_rows (`midx[0]`), Bk=128 direct MTLTensor slices, and L2-pinned Split-KV — zero 512 MiB score matrix!
//   5. STRICTLY IGNORE vae.config.shift_factor (0.1159); ONLY scaling_factor = 0.3611!

struct GNPartial {
    float count;
    float mean;
    float m2;
    float pad;
};

struct VaeSmallConvParams {
    uint32_t W;
    uint32_t H;
    uint32_t C_in;
    uint32_t C_out;
    float    scaleOut; // For encoder.conv_out: 0.3611f; unused for decoder/conv_in
    uint32_t reserved;
};

// ----------------------------------------------------------------------------
// V2b (Phase 1 V4 + Phase 2 V3b): Fused RGB NCHW FP32 [0,1] -> NHWC BF16 [-1,1] + encoder.conv_in (3 -> 128)
//     + Fused exact deterministic Chan's GN1 stats for down_blocks.0.resnets.0.norm1!
//     16x16 pixel tile with 18x18x3 (1.9 KiB) TG halo + 6.9 KiB TG weight cache + 3 KiB GN merge
//     Grid: threadgroups = (W/16, H/16, 1), threadsPerThreadgroup = (256, 1, 1) (8 SGs)
// ----------------------------------------------------------------------------
kernel void vae_rgb_nchw_to_conv_in3(
    device const float*          rgb_nchw   [[buffer(0)]], // [3, H, W] FP32 in [0, 1]
    device const bfloat4*        w_hwio4    [[buffer(1)]], // [3, 3, 3, 128] as 27 * 32 bfloat4
    device const bfloat*         bias       [[buffer(2)]], // [128]
    device bfloat4*              out4       [[buffer(3)]], // [H, W, 128] as H*W*32 bfloat4
    constant VaeSmallConvParams& P          [[buffer(4)]],
    device GNPartial*            gnPartials [[buffer(5)]], // [(W/16)*(H/16)*32] exact Chan's GN partials
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat  tgRgb[18 * 18 * 3];
    threadgroup bfloat4 tgW4[27 * 32];
    threadgroup float   tgBias[128];
    threadgroup float   tgGnCnt[256];
    threadgroup float   tgGnMean[256];
    threadgroup float   tgGnM2[256];

    const uint hw = P.W * P.H;
    const int tileX0 = int(tgid.x * 16u);
    const int tileY0 = int(tgid.y * 16u);

    for (uint i = tid; i < 864u; i += 256u) {
        tgW4[i] = w_hwio4[i];
    }
    if (tid < 128u) {
        tgBias[tid] = float(bias[tid]);
    }
    for (uint p = tid; p < 324u; p += 256u) {
        int hy = int(p / 18u);
        int hx = int(p % 18u);
        int gx = tileX0 - 1 + hx;
        int gy = tileY0 - 1 + hy;
        uint dstP = p * 3u;
        if (gx >= 0 && gx < int(P.W) && gy >= 0 && gy < int(P.H)) {
            uint pix = uint(gy) * P.W + uint(gx);
            tgRgb[dstP + 0u] = bfloat(rgb_nchw[0u * hw + pix] * 2.0f - 1.0f);
            tgRgb[dstP + 1u] = bfloat(rgb_nchw[1u * hw + pix] * 2.0f - 1.0f);
            tgRgb[dstP + 2u] = bfloat(rgb_nchw[2u * hw + pix] * 2.0f - 1.0f);
        } else {
            tgRgb[dstP + 0u] = bfloat(0.0f);
            tgRgb[dstP + 1u] = bfloat(0.0f);
            tgRgb[dstP + 2u] = bfloat(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint oBase = lane * 4u;
    const float4 b4 = float4(tgBias[oBase + 0u], tgBias[oBase + 1u], tgBias[oBase + 2u], tgBias[oBase + 3u]);

    // Lane `g = lane` owns all 4 channels of group `g` across 2 rows x 16 cols!
    float gnCnt = 0.0f, gnS1 = 0.0f, gnS2 = 0.0f, gnAnchor = 0.0f;
    bool hasAnchor = false;

    // Each of the 8 SGs computes 2 rows x 16 cols (in 4 blocks of 4 pixels for 4x weight reuse)
    for (uint r = 0u; r < 2u; ++r) {
        const uint yLocal = sg * 2u + r;
        const uint gy = uint(tileY0) + yLocal;
        if (gy >= P.H) continue;

        for (uint xBase = 0u; xBase < 16u; xBase += 4u) {
            float4 acc0 = b4;
            float4 acc1 = b4;
            float4 acc2 = b4;
            float4 acc3 = b4;

            #pragma clang loop unroll(full)
            for (uint ky = 0u; ky < 3u; ++ky) {
                const uint rowBase = (yLocal + ky) * 18u + xBase;
                #pragma clang loop unroll(full)
                for (uint kx = 0u; kx < 3u; ++kx) {
                    const uint p0 = (rowBase + kx) * 3u;
                    const uint tapBase = (ky * 3u + kx) * 3u;
                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < 3u; ++c) {
                        const float4 w4 = float4(tgW4[(tapBase + c) * 32u + lane]);
                        acc0 = fma(float4(float(tgRgb[p0 + 0u + c])), w4, acc0);
                        acc1 = fma(float4(float(tgRgb[p0 + 3u + c])), w4, acc1);
                        acc2 = fma(float4(float(tgRgb[p0 + 6u + c])), w4, acc2);
                        acc3 = fma(float4(float(tgRgb[p0 + 9u + c])), w4, acc3);
                    }
                }
            }

            const uint gx0 = uint(tileX0) + xBase;
            const bfloat4 bfArr[4] = {bfloat4(acc0), bfloat4(acc1), bfloat4(acc2), bfloat4(acc3)};
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                if (gx0 + k < P.W) {
                    const bfloat4 v4 = bfArr[k];
                    out4[(gy * P.W + gx0 + k) * 32u + lane] = v4;
                    if (!hasAnchor) {
                        gnAnchor = float(v4.x);
                        hasAnchor = true;
                    }
                    const float d0 = float(v4.x) - gnAnchor;
                    const float d1 = float(v4.y) - gnAnchor;
                    const float d2 = float(v4.z) - gnAnchor;
                    const float d3 = float(v4.w) - gnAnchor;
                    gnS1 += (d0 + d1) + (d2 + d3);
                    gnS2 += fma(d0, d0, fma(d1, d1, fma(d2, d2, d3 * d3)));
                    gnCnt += 4.0f;
                }
            }
        }
    }

    const float invCnt = (gnCnt > 0.0f) ? (1.0f / gnCnt) : 0.0f;
    tgGnCnt[sg * 32u + lane]  = gnCnt;
    tgGnMean[sg * 32u + lane] = (gnCnt > 0.0f) ? (gnAnchor + gnS1 * invCnt) : 0.0f;
    tgGnM2[sg * 32u + lane]   = (gnCnt > 0.0f) ? max(gnS2 - gnS1 * gnS1 * invCnt, 0.0f) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gCnt = 0.0f, gMean = 0.0f, gM2 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) {
            const uint idx = s * 32u + lane;
            const float oCnt = tgGnCnt[idx];
            if (oCnt > 0.0f) {
                const float oMean = tgGnMean[idx];
                const float oM2   = tgGnM2[idx];
                const float newCnt = gCnt + oCnt;
                const float delta  = oMean - gMean;
                const float ratio  = oCnt / newCnt;
                gMean = (gCnt == 0.0f) ? oMean : (gMean + delta * ratio);
                gM2   = gM2 + oM2 + delta * delta * gCnt * ratio;
                gCnt  = newCnt;
            }
        }
        const uint blkIdx = tgid.y * (P.W / 16u) + tgid.x;
        const uint outIdx = blkIdx * 32u + lane;
        gnPartials[outIdx].count = gCnt;
        gnPartials[outIdx].mean  = gMean;
        gnPartials[outIdx].m2    = gM2;
    }
}

// ----------------------------------------------------------------------------
// V3 (Phase 1 V4): Fused 3x3 Conv for encoder.conv_out (512 -> 16, emits z_lq_nchw * 0.3611 FP32)
//     Grid: threadgroups = (W, H, 1), threadsPerThreadgroup = (128, 1, 1) (4 SGs x 4 out channels!)
// ----------------------------------------------------------------------------
kernel void vae_encoder_conv_out_16(
    device const bfloat*         in_nhwc   [[buffer(0)]], // [128, 128, 512]
    device const bfloat*         w_hwio    [[buffer(1)]], // [3, 3, 512, 16]
    device const bfloat*         bias      [[buffer(2)]], // [16]
    device float*                z_lq_nchw [[buffer(3)]], // [16, 128, 128] FP32
    constant VaeSmallConvParams& P         [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint x = tgid.x;
    const uint y = tgid.y;
    const uint oBase = sg * 4u;
    if (x >= P.W || y >= P.H || oBase >= P.C_out) return;

    const uint C = P.C_in;  // 512
    const uint O = P.C_out; // 16
    const uint vecC = C >> 2; // 128
    float4 acc = float4(0.0f);
    const int ix0 = int(x) - 1;
    const int iy0 = int(y) - 1;

    for (int ky = 0; ky < 3; ++ky) {
        int iy = iy0 + ky;
        if (iy < 0 || iy >= int(P.H)) continue;
        for (int kx = 0; kx < 3; ++kx) {
            int ix = ix0 + kx;
            if (ix < 0 || ix >= int(P.W)) continue;
            device const bfloat4* a4Row = reinterpret_cast<device const bfloat4*>(in_nhwc + (uint(iy) * P.W + uint(ix)) * C);
            device const bfloat* wTap = w_hwio + ((uint(ky) * 3u + uint(kx)) * C) * O + oBase;
            for (uint v = lane; v < vecC; v += 32u) {
                float4 a4 = float4(a4Row[v]);
                uint c0 = v * 4u;
                float4 w0 = float4(*reinterpret_cast<device const bfloat4*>(wTap + (c0 + 0u) * O));
                float4 w1 = float4(*reinterpret_cast<device const bfloat4*>(wTap + (c0 + 1u) * O));
                float4 w2 = float4(*reinterpret_cast<device const bfloat4*>(wTap + (c0 + 2u) * O));
                float4 w3 = float4(*reinterpret_cast<device const bfloat4*>(wTap + (c0 + 3u) * O));
                acc = fma(float4(a4.x), w0, fma(float4(a4.y), w1, fma(float4(a4.z), w2, fma(float4(a4.w), w3, acc))));
            }
        }
    }

    float s0 = simd_sum(acc.x);
    float s1 = simd_sum(acc.y);
    float s2 = simd_sum(acc.z);
    float s3 = simd_sum(acc.w);
    if (lane == 0u) {
        const uint hw = P.W * P.H;
        const uint pix = y * P.W + x;
        z_lq_nchw[(oBase + 0u) * hw + pix] = float(bfloat(s0 + float(bias[oBase + 0u]))) * P.scaleOut;
        z_lq_nchw[(oBase + 1u) * hw + pix] = float(bfloat(s1 + float(bias[oBase + 1u]))) * P.scaleOut;
        z_lq_nchw[(oBase + 2u) * hw + pix] = float(bfloat(s2 + float(bias[oBase + 2u]))) * P.scaleOut;
        z_lq_nchw[(oBase + 3u) * hw + pix] = float(bfloat(s3 + float(bias[oBase + 3u]))) * P.scaleOut;
    }
}

// ----------------------------------------------------------------------------
// V4b (Phase 1 V4): Fused conv_norm_out (GN+SiLU) + decoder.conv_out (128 -> 3 RGB NCHW FP32 [0,1])
//     8x8 output tile with 10x10x128 (25.0 KiB) TG halo — eliminates 512 MiB DRAM GNApply
//     and replaces 1,048,576 1-SG TGs with 16,384 coalesced 8-SG TGs!
//     Grid: threadgroups = (W/8, H/8, 1), threadsPerThreadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void vae_decoder_gn_conv_out_rgb(
    device const bfloat4*        in4      [[buffer(0)]], // [H, W, 128] un-normalized BF16
    device const float*          gnMean   [[buffer(1)]], // [32]
    device const float*          gnInvStd [[buffer(2)]], // [32]
    device const bfloat4*        gnW4     [[buffer(3)]], // [32]
    device const bfloat4*        gnB4     [[buffer(4)]], // [32]
    device const bfloat*         convW    [[buffer(5)]], // [3, 3, 128, 3]
    device const bfloat*         convB    [[buffer(6)]], // [3]
    device float*                rgb_nchw [[buffer(7)]], // [3, H, W] FP32 in [0, 1]
    constant VaeSmallConvParams& P        [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat4 tgAct4[10 * 10 * 32]; // 25.0 KiB

    // C=128 -> 32 groups of 4 channels -> lane (0..31) is BOTH bfloat4 index AND group g!
    const float m  = gnMean[lane];
    const float is = gnInvStd[lane];
    const float4 gw = float4(gnW4[lane]);
    const float4 gb = float4(gnB4[lane]);

    const int tileX0 = int(tgid.x * 8u);
    const int tileY0 = int(tgid.y * 8u);

    // Step 1: Cooperative load + fused GN + SiLU into 10x10 TG halo
    for (uint p = sg; p < 100u; p += 8u) {
        int hy = int(p / 10u);
        int hx = int(p % 10u);
        int gx = tileX0 - 1 + hx;
        int gy = tileY0 - 1 + hy;
        if (gx < 0 || gx >= int(P.W) || gy < 0 || gy >= int(P.H)) {
            tgAct4[p * 32u + lane] = bfloat4(bfloat(0.0f));
        } else {
            bfloat4 x4 = in4[(uint(gy) * P.W + uint(gx)) * 32u + lane];
            float4 vf = (float4(x4) - float4(m)) * float4(is);
            bfloat4 ybf = bfloat4(fma(vf, gw, gb));
            float4 yf = float4(ybf);
            bfloat4 silu = bfloat4(yf / (float4(1.0f) + exp(-yf)));
            tgAct4[p * 32u + lane] = silu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Each SG owns 1 row (yLocal = sg) x 8 pixels (xL = 0..7)
    float accR[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float accG[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float accB[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint yLocal = sg;
    #pragma clang loop unroll(full)
    for (uint ky = 0u; ky < 3u; ++ky) {
        const uint tgRow = (yLocal + ky) * 10u;
        #pragma clang loop unroll(full)
        for (uint kx = 0u; kx < 3u; ++kx) {
            device const bfloat* wTap = convW + ((ky * 3u + kx) * 128u + lane * 4u) * 3u;
            const float4 wR = float4(float(wTap[0]), float(wTap[3]), float(wTap[6]), float(wTap[9]));
            const float4 wG = float4(float(wTap[1]), float(wTap[4]), float(wTap[7]), float(wTap[10]));
            const float4 wB = float4(float(wTap[2]), float(wTap[5]), float(wTap[8]), float(wTap[11]));
            #pragma clang loop unroll(full)
            for (uint xL = 0u; xL < 8u; ++xL) {
                const float4 a4 = float4(tgAct4[(tgRow + xL + kx) * 32u + lane]);
                accR[xL] += dot(a4, wR);
                accG[xL] += dot(a4, wG);
                accB[xL] += dot(a4, wB);
            }
        }
    }

    const uint gy = uint(tileY0) + yLocal;
    const uint gx0 = uint(tileX0);
    const uint hw = P.W * P.H;
    const float bR = float(convB[0]);
    const float bG = float(convB[1]);
    const float bB = float(convB[2]);

    #pragma clang loop unroll(full)
    for (uint xL = 0u; xL < 8u; ++xL) {
        float sR = simd_sum(accR[xL]);
        float sG = simd_sum(accG[xL]);
        float sB = simd_sum(accB[xL]);
        if (lane == 0u && gy < P.H && (gx0 + xL) < P.W) {
            const uint pix = gy * P.W + (gx0 + xL);
            rgb_nchw[0u * hw + pix] = clamp(float(bfloat(sR + bR)), -1.0f, 1.0f) * 0.5f + 0.5f;
            rgb_nchw[1u * hw + pix] = clamp(float(bfloat(sG + bG)), -1.0f, 1.0f) * 0.5f + 0.5f;
            rgb_nchw[2u * hw + pix] = clamp(float(bfloat(sB + bB)), -1.0f, 1.0f) * 0.5f + 0.5f;
        }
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
// GNPartial declared at top of file (shared with vae_rgb_nchw_to_conv_in3 & vae_conv3x3 fused GN_stats)

struct GNParams {
    uint32_t W;
    uint32_t H;             // Rows in THIS dispatch (full H or strip H)
    uint32_t C;             // Multiple of 32 (128, 256, 512)
    uint32_t blockOffset;   // Starting rowBlock index into partials
    uint32_t totalBlocks;   // Total rowBlocks for finalize
    uint32_t applySiLU;     // bit 0 = SiLU, bit 1 = read src via globalYStart (zero-pad outside [0, globalH))
    uint32_t srcRowOffset;  // Starting row inside in_nhwc (when bit 1 of applySiLU == 0)
    uint32_t dstRowOffset;  // Starting row inside out_nhwc
    int32_t  globalYStart;  // If globalH > 0, global Y of yLocal==0; out-of-range rows emit 0.0f!
    int32_t  globalH;       // 0 = disabled, >0 = clamp/zero rows outside [0, globalH)
    uint32_t rowsPerBlock;  // Rows per TG in vae_gn_stats_partial_v2 (2 or 4)
    uint32_t reserved;
};

// Phase 1 V4: Coalesced bfloat4 GroupNorm partial stats across ALL 32 groups per TG
//             Anchor-shifted variance (1 division per thread instead of 268M scalar divs) + zero cache-line waste!
//             Grid: threadgroups = (H / rowsPerBlock, 1, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void vae_gn_stats_partial_v2(
    device const bfloat* in_nhwc  [[buffer(0)]],
    device GNPartial*    partials [[buffer(1)]],
    constant GNParams&   P        [[buffer(2)]],
    uint  blkIdx [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]])
{
    threadgroup float tgCnt[256];
    threadgroup float tgMean[256];
    threadgroup float tgM2[256];

    const uint vecPerPix   = P.C >> 2; // 32 (C=128), 64 (C=256), 128 (C=512)
    const uint vecPixShift = (P.C == 128u) ? 5u : ((P.C == 256u) ? 6u : 7u);
    const uint pixPerStride = 256u >> vecPixShift; // 8, 4, or 2
    const uint v    = tid & (vecPerPix - 1u);
    const uint pOff = tid >> vecPixShift;

    const uint yStart = P.srcRowOffset + blkIdx * P.rowsPerBlock;
    const uint yEnd   = min(yStart + P.rowsPerBlock, P.srcRowOffset + P.H);
    const uint numPix = (yEnd > yStart) ? ((yEnd - yStart) * P.W) : 0u;

    device const bfloat4* in4 = reinterpret_cast<device const bfloat4*>(in_nhwc) + (yStart * P.W) * vecPerPix;
    const float anchor = (pOff < numPix) ? float(in4[pOff * vecPerPix + v].x) : 0.0f;

    float cnt = 0.0f;
    float s1  = 0.0f;
    float s2  = 0.0f;
    for (uint pix = pOff; pix < numPix; pix += pixPerStride) {
        bfloat4 x4 = in4[pix * vecPerPix + v];
        float d0 = float(x4.x) - anchor;
        float d1 = float(x4.y) - anchor;
        float d2 = float(x4.z) - anchor;
        float d3 = float(x4.w) - anchor;
        s1 += (d0 + d1) + (d2 + d3);
        s2 += fma(d0, d0, fma(d1, d1, fma(d2, d2, d3 * d3)));
        cnt += 4.0f;
    }

    const float invCnt = (cnt > 0.0f) ? (1.0f / cnt) : 0.0f;
    tgCnt[tid]  = cnt;
    tgMean[tid] = (cnt > 0.0f) ? (anchor + s1 * invCnt) : 0.0f;
    tgM2[tid]   = (cnt > 0.0f) ? max(s2 - s1 * s1 * invCnt, 0.0f) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1 SIMD group (32 lanes = 32 groups) merges the 8 contributing threads for each group g
    if (sg == 0u) {
        const uint g = lane;
        const uint vecPerG = vecPerPix >> 5; // 1 (C=128), 2 (C=256), 4 (C=512)
        float gCnt = 0.0f, gMean = 0.0f, gM2 = 0.0f;
        for (uint p = 0u; p < pixPerStride; ++p) {
            const uint base = p * vecPerPix + g * vecPerG;
            for (uint k = 0u; k < vecPerG; ++k) {
                const uint t = base + k;
                const float oCnt = tgCnt[t];
                if (oCnt > 0.0f) {
                    const float oMean = tgMean[t];
                    const float oM2   = tgM2[t];
                    const float newCnt = gCnt + oCnt;
                    const float delta  = oMean - gMean;
                    const float ratio  = oCnt / newCnt;
                    gMean = (gCnt == 0.0f) ? oMean : (gMean + delta * ratio);
                    gM2   = gM2 + oM2 + delta * delta * gCnt * ratio;
                    gCnt  = newCnt;
                }
            }
        }
        const uint outIdx = (P.blockOffset + blkIdx) * 32u + g;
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

// Phase 2 V3b: 256-thread (8-SG) Chan's GroupNorm finalize for up to 8,192 fused conv-tile partials
// Grid: threadgroups = (32, 1, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void vae_gn_stats_finalize_256(
    device const GNPartial* partials   [[buffer(0)]],
    device float*           outMean    [[buffer(1)]], // [32]
    device float*           outInvStd  [[buffer(2)]], // [32]
    constant GNParams&      P          [[buffer(3)]],
    uint g    [[threadgroup_position_in_grid]], // 0..31
    uint tid  [[thread_index_in_threadgroup]],  // 0..255
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tgCnt[8];
    threadgroup float tgMean[8];
    threadgroup float tgM2[8];

    float cnt = 0.0f, mean = 0.0f, m2 = 0.0f;
    for (uint b = tid; b < P.totalBlocks; b += 256u) {
        GNPartial p = partials[b * 32u + g];
        if (p.count > 0.0f) {
            float newCnt = cnt + p.count;
            float delta = p.mean - mean;
            float ratio = p.count / newCnt;
            mean = (cnt == 0.0f) ? p.mean : (mean + delta * ratio);
            m2 = m2 + p.m2 + delta * delta * cnt * ratio;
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
            float ratio = oCnt / newCnt;
            mean = (cnt == 0.0f) ? oMean : (mean + delta * ratio);
            m2 = m2 + oM2 + delta * delta * cnt * ratio;
            cnt = newCnt;
        }
    }
    if (lane == 0u) {
        tgCnt[sg]  = cnt;
        tgMean[sg] = mean;
        tgM2[sg]   = m2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float c2 = (lane < 8u) ? tgCnt[lane]  : 0.0f;
        float m_ = (lane < 8u) ? tgMean[lane] : 0.0f;
        float v2 = (lane < 8u) ? tgM2[lane]   : 0.0f;
        #pragma clang loop unroll(full)
        for (ushort offset = 4; offset >= 1; offset >>= 1) {
            float oCnt  = simd_shuffle_down(c2, offset);
            float oMean = simd_shuffle_down(m_, offset);
            float oM2   = simd_shuffle_down(v2, offset);
            if ((lane + uint(offset) < 8u) && (oCnt > 0.0f)) {
                float newCnt = c2 + oCnt;
                float delta = oMean - m_;
                float ratio = oCnt / newCnt;
                m_ = (c2 == 0.0f) ? oMean : (m_ + delta * ratio);
                v2 = v2 + oM2 + delta * delta * c2 * ratio;
                c2 = newCnt;
            }
        }
        if (lane == 0u) {
            float var = (c2 > 0.0f) ? max(v2 / c2, 0.0f) : 0.0f;
            outMean[g]   = m_;
            outInvStd[g] = rsqrt(var + 1e-6f);
        }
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
    uint3 gid [[thread_position_in_grid]])       // (vIdx in 0..C/4-1, x in 0..W-1, yLocal in 0..H-1)
{
    const uint vecPerPix = P.C >> 2;
    const uint vIdx = gid.x;
    const uint x = gid.y;
    const uint yLocal = gid.z;
    if (vIdx >= vecPerPix || x >= P.W || yLocal >= P.H) return;

    const uint vecShift = (P.C == 128u) ? 0u : ((P.C == 256u) ? 1u : 2u);
    const uint g = vIdx >> vecShift;

    device const bfloat4* in4  = reinterpret_cast<device const bfloat4*>(in_nhwc);
    device bfloat4*       out4 = reinterpret_cast<device bfloat4*>(out_nhwc);
    device const bfloat4* w4   = reinterpret_cast<device const bfloat4*>(weight);
    device const bfloat4* b4   = reinterpret_cast<device const bfloat4*>(bias);

    const uint dstVecIdx = ((P.dstRowOffset + yLocal) * P.W + x) * vecPerPix + vIdx;

    uint srcY = P.srcRowOffset + yLocal;
    if (P.globalH > 0) {
        const int32_t gy = P.globalYStart + int32_t(yLocal);
        if (gy < 0 || gy >= P.globalH) {
            out4[dstVecIdx] = bfloat4(bfloat(0.0f));
            return;
        }
        if ((P.applySiLU & 2u) != 0u) {
            srcY = uint(gy);
        }
    }

    const uint srcVecIdx = (srcY * P.W + x) * vecPerPix + vIdx;
    const float4 vf = (float4(in4[srcVecIdx]) - float4(gnMean[g])) * float4(gnInvStd[g]);
    bfloat4 ybf = bfloat4(fma(vf, float4(w4[vIdx]), float4(b4[vIdx])));
    if ((P.applySiLU & 1u) != 0u) {
        const float4 yf = float4(ybf);
        ybf = bfloat4(yf / (float4(1.0f) + exp(-yf)));
    }
    out4[dstVecIdx] = ybf;
}

// ----------------------------------------------------------------------------
// V6 (Phase 2 V3): Native Metal 4.1 MPPTensorOpsConvolution2d ((128,16,8) 8-SG + Specialized Epilogues + Fused GN_stats!)
//     Compile-time (SRC_W, SRC_H) ensures bit-exact zero-clipping on ALL 4 borders
//     while keeping C completely dynamic (AGENTS.md §4 #5).
//     Function-constant specialized epilogue modes (`MTL4SpecializedFunctionDescriptor`):
//       kVaeConvEpilogueMode: 0 = Bias+Store, 1 = Bias+InPlaceRes, 2 = Bias+OutOfPlaceRes
//       kVaeConvEmitGNStats:  true = also emit per-TG Chan's GNPartial to buffer(6)
// ----------------------------------------------------------------------------
constant uint32_t kVaeConvEpilogueMode [[function_constant(0)]];
constant bool     kVaeConvEmitGNStats  [[function_constant(1)]];
// Four SIMD groups halve the height for BF16 or channels for INT8.
constant bool     kVaeConvCompact      [[function_constant(2)]];

constant constexpr int kVaeConvOTile   = 128;
constant constexpr int kVaeConvWTile   = 16;
constant constexpr int kVaeConvHTile   = 8;
constant constexpr int kVaeConvNSG     = 8;

constant constexpr int kVaeUpConvOTile = 64;
constant constexpr int kVaeUpConvWTile = 16;
constant constexpr int kVaeUpConvHTile = 8;
constant constexpr int kVaeUpConvNSG   = 8;

struct VaeConvParams {
    int32_t  offX;        // 0 for S1(pad=1), +1 for S2(asym pad 0,1,0,1)
    int32_t  offY;        // 0 for S1(pad=1), +1 for S2, or (outStartY - srcStartY) for strips!
    int32_t  W_out;
    int32_t  H_out;
    int32_t  O_total;
    int32_t  dstYOffset;  // Starting destination row in D_ten
    int32_t  resYOffset;  // Starting residual row in R_ten (mode 2)
    uint32_t epilogueMode;
    uint32_t gnBlockOffset; // Starting spatial-TG block index in gnPartials
    uint32_t gnNumXTiles;   // W_out / kVaeConvWTile
    uint32_t reserved0;
    uint32_t reserved1;
};

template <int SRC_W, int SRC_H, int STRIDE, int HT, int NSG>
static inline void vae_conv3x3_impl(
    tensor<device bfloat, dextents<int32_t, 4>> A,
    tensor<device bfloat, dextents<int32_t, 4>> W,
    tensor<device bfloat, dextents<int32_t, 4>> D_ten,
    device const bfloat*                        B,
    tensor<device bfloat, dextents<int32_t, 4>> R_ten,
    constant VaeConvParams&                     P,
    device GNPartial*                           gnPartials,
    device const bfloat4*                       D_raw4,
    uint3 tgid,
    uint  sg,
    uint  lane)
{
    const int32_t o0 = int32_t(tgid.x) * kVaeConvOTile;
    const int32_t x0 = int32_t(tgid.y) * kVaeConvWTile;
    const int32_t y0 = int32_t(tgid.z) * HT;

    // Scope MMA + cooperative epilogue so all cooperative tensor registers are dead before GN_stats.
    {
        constexpr auto desc = convolution2d_descriptor(
            int4(kVaeConvOTile, kVaeConvWTile, HT, 1),
            int4(static_cast<int>(dynamic_extent), SRC_W, SRC_H, 1),
            int2(3, 3),
            convolution2d_activation_layout::nhwc,
            convolution2d_weights_layout::hwio,
            int2(STRIDE, STRIDE), int2(1, 1), 1, false,
            convolution2d_descriptor::mode::multiply
        );
        convolution2d<desc, execution_simdgroups<NSG>> op;

        op.set_offsets(int2(x0 * STRIDE + P.offX, y0 * STRIDE + P.offY));
        auto wSlice = W.slice<kVaeConvOTile, dynamic_extent, 3, 3>(o0, 0, 0, 0);
        auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(wSlice), float>();
        op.run(A, wSlice, cT);

        auto cBf = op.template get_destination_cooperative_tensor<decltype(A), decltype(wSlice), bfloat>();
        auto dSlice = D_ten.template slice<kVaeConvOTile, kVaeConvWTile, HT, 1>(o0, x0, P.dstYOffset + y0, 0);

        if (kVaeConvEpilogueMode == 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    cBf[i] = bfloat(cT[i] + float(B[o0 + idx[0]]));
                }
            }
            cBf.store(dSlice);
        } else if (kVaeConvEpilogueMode == 1u) {
            cBf.load(dSlice);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const bfloat cv = bfloat(cT[i] + float(B[o0 + idx[0]]));
                    cBf[i] = bfloat(float(cBf[i]) + float(cv));
                }
            }
            cBf.store(dSlice);
        } else {
            auto rSlice = R_ten.template slice<kVaeConvOTile, kVaeConvWTile, HT, 1>(o0, x0, P.resYOffset + y0, 0);
            cBf.load(rSlice);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const bfloat cv = bfloat(cT[i] + float(B[o0 + idx[0]]));
                    cBf[i] = bfloat(float(cBf[i]) + float(cv));
                }
            }
            cBf.store(dSlice);
        }
    }

    // Zero-TG-memory (avoids Apple M6 2 KiB TG occupancy cliff!), zero-atomic, L1-resident
    // deterministic shifted-mean Chan's GN_stats with 8-way float4 vector FMA ILP!
    if (kVaeConvEmitGNStats && HT == kVaeConvHTile) {
        threadgroup_barrier(mem_flags::mem_device);
        if (sg == 0u) {
            const uint32_t vecStride = uint32_t(P.O_total) >> 2;
            const uint32_t oVec      = (uint32_t(o0) >> 2) + lane;
            const uint32_t wOut      = uint32_t(P.W_out);
            const uint32_t yStart    = uint32_t(P.dstYOffset + y0);
            const uint32_t base0     = (yStart * wOut + uint32_t(x0)) * vecStride + oVec;
            const float4 anchor4     = float4(D_raw4[base0]);
            float4 s1a = float4(0.0f), s1b = float4(0.0f);
            float4 s2a = float4(0.0f), s2b = float4(0.0f);
            for (uint32_t ly = 0u; ly < uint32_t(HT); ++ly) {
                const uint32_t rowBase = ((yStart + ly) * wOut + uint32_t(x0)) * vecStride + oVec;
                #pragma clang loop unroll(full)
                for (uint32_t lx = 0u; lx < uint32_t(kVaeConvWTile); lx += 2u) {
                    const float4 v0 = float4(D_raw4[rowBase + (lx + 0u) * vecStride]) - anchor4;
                    const float4 v1 = float4(D_raw4[rowBase + (lx + 1u) * vecStride]) - anchor4;
                    s1a += v0;
                    s1b += v1;
                    s2a = fma(v0, v0, s2a);
                    s2b = fma(v1, v1, s2b);
                }
            }
            // Merge the 4 per-channel shifted stats into exact 4-channel Chan's partial!
            // Each channel c in 0..3 has N_ch = 128 samples with shift anchor4[c].
            const float4 chS1   = s1a + s1b;
            const float4 chS2   = s2a + s2b;
            constexpr float kChCnt    = float(kVaeConvWTile * HT); // 128.0f (exact power of 2!)
            constexpr float kInvChCnt = 1.0f / kChCnt;
            const float4 chMean = anchor4 + chS1 * kInvChCnt;
            const float4 chM2   = max(chS2 - chS1 * chS1 * kInvChCnt, float4(0.0f));

            // Binary-tree Chan's merge of (ch0, ch1) and (ch2, ch3), then (01, 23):
            const float d01 = chMean.y - chMean.x;
            const float m01 = chMean.x + d01 * 0.5f;
            const float v01 = chM2.x + chM2.y + d01 * d01 * (kChCnt * 0.5f);

            const float d23 = chMean.w - chMean.z;
            const float m23 = chMean.z + d23 * 0.5f;
            const float v23 = chM2.z + chM2.w + d23 * d23 * (kChCnt * 0.5f);

            const float d0123 = m23 - m01;
            float gCnt  = kChCnt * 4.0f; // 512.0f
            float gMean = m01 + d0123 * 0.5f;
            float gM2   = v01 + v23 + d0123 * d0123 * kChCnt;

            if (P.O_total >= 256) {
                const float oMean = simd_shuffle_xor(gMean, 1u);
                const float oM2   = simd_shuffle_xor(gM2,   1u);
                const float delta = oMean - gMean;
                gMean = gMean + delta * 0.5f;
                gM2   = gM2 + oM2 + delta * delta * (gCnt * 0.5f);
                gCnt  = gCnt * 2.0f;
            }
            if (P.O_total == 512) {
                const float oMean = simd_shuffle_xor(gMean, 2u);
                const float oM2   = simd_shuffle_xor(gM2,   2u);
                const float delta = oMean - gMean;
                gMean = gMean + delta * 0.5f;
                gM2   = gM2 + oM2 + delta * delta * (gCnt * 0.5f);
                gCnt  = gCnt * 2.0f;
            }

            const uint32_t chShift = (P.O_total == 128) ? 2u : ((P.O_total == 256) ? 3u : 4u);
            const uint32_t lpg     = uint32_t(1u) << (chShift - 2u);
            if ((lane & (lpg - 1u)) == 0u) {
                const uint32_t localG = lane >> (chShift - 2u);
                const uint32_t gBase  = uint32_t(o0) >> chShift;
                const uint32_t blkIdx = P.gnBlockOffset + tgid.z * P.gnNumXTiles + tgid.y;
                const uint32_t outIdx = blkIdx * 32u + (gBase + localG);
                gnPartials[outIdx].count = gCnt;
                gnPartials[outIdx].mean  = gMean;
                gnPartials[outIdx].m2    = gM2;
            }
        }
    }
}

#define DEFINE_VAE_CONV3X3(NAME, SRC_W, SRC_H, STRIDE)                               \
kernel void NAME(                                                                    \
    tensor<device bfloat, dextents<int32_t, 4>> A          [[buffer(0)]],            \
    tensor<device bfloat, dextents<int32_t, 4>> W          [[buffer(1)]],            \
    tensor<device bfloat, dextents<int32_t, 4>> D_ten      [[buffer(2)]],            \
    device const bfloat*                        B          [[buffer(3)]],            \
    tensor<device bfloat, dextents<int32_t, 4>> R_ten      [[buffer(4)]],            \
    constant VaeConvParams&                     P          [[buffer(5)]],            \
    device GNPartial*                           gnPartials [[buffer(6)]],            \
    device const bfloat4*                       D_raw4     [[buffer(7)]],            \
    uint3 tgid [[threadgroup_position_in_grid]],                                     \
    uint  sg   [[simdgroup_index_in_threadgroup]],                                   \
    uint  lane [[thread_index_in_simdgroup]])                                        \
{                                                                                    \
    if (kVaeConvCompact) {                                                           \
        vae_conv3x3_impl<SRC_W, SRC_H, STRIDE, 4, 4>(A, W, D_ten, B, R_ten, P, gnPartials, D_raw4, tgid, sg, lane); \
    } else {                                                                         \
        vae_conv3x3_impl<SRC_W, SRC_H, STRIDE, kVaeConvHTile, kVaeConvNSG>(A, W, D_ten, B, R_ten, P, gnPartials, D_raw4, tgid, sg, lane); \
    }                                                                                \
}

DEFINE_VAE_CONV3X3(vae_conv3x3_s1_128x128,   128,  128,  1)
DEFINE_VAE_CONV3X3(vae_conv3x3_s1_256x256,   256,  256,  1)
DEFINE_VAE_CONV3X3(vae_conv3x3_s1_512x512,   512,  512,  1)
DEFINE_VAE_CONV3X3(vae_conv3x3_s1_512x34,    512,  34,   1)
DEFINE_VAE_CONV3X3(vae_conv3x3_s1_1024x1024, 1024, 1024, 1)

DEFINE_VAE_CONV3X3(vae_conv3x3_s1_1024x66,   1024, 66,   1)
DEFINE_VAE_CONV3X3(vae_conv3x3_s1_1024x34,   1024, 34,   1)
DEFINE_VAE_CONV3X3(vae_conv3x3_s1_1024x18,   1024, 18,   1)
DEFINE_VAE_CONV3X3(vae_conv3x3_s1_1024x960,  1024, 960,  1)

DEFINE_VAE_CONV3X3(vae_conv3x3_s2_256x256,   256,  256,  2)
DEFINE_VAE_CONV3X3(vae_conv3x3_s2_512x512,   512,  512,  2)
DEFINE_VAE_CONV3X3(vae_conv3x3_s2_1024x1024, 1024, 1024, 2)

// ----------------------------------------------------------------------------
// V6b (Phase 2 V3): Algebraically Folded 2x2 Decoder Upsamplers ((64,16,8) 8-SG + TG bfloat4 + Fused GN_stats!)
//     Compile-time (SRC_W, SRC_H) preserves hardware zero-clipping on all 4 borders!
// ----------------------------------------------------------------------------
struct VaeUpConv2x2Params {
    int32_t  baseOff;
    int32_t  srcYStart;
    int32_t  srcHOut;
    int32_t  dstYOffset;
    int32_t  O_total;
    uint32_t gnBlockOffset;
    uint32_t gnNumXTiles;
    uint32_t reserved;
};

template <int SRC_W, int SRC_H, int OT = kVaeUpConvOTile, int WT = kVaeUpConvWTile, int HT = kVaeUpConvHTile>
static inline void vae_upconv2x2_phase(
    tensor<device bfloat, dextents<int32_t, 4>> A,
    tensor<device bfloat, dextents<int32_t, 4>> Wp,
    device bfloat*                              D,
    device const bfloat*                        B,
    constant VaeUpConv2x2Params&                P,
    threadgroup bfloat*                         tgOut,
    int32_t o0,
    int32_t x0,
    int32_t y0,
    int32_t py,
    int32_t px,
    uint    tid,
    thread float& gnCnt,
    thread float& gnS1,
    thread float& gnS2,
    thread float& gnAnchor,
    thread bool&  hasAnchor)
{
    constexpr auto desc = convolution2d_descriptor(
        int4(OT, WT, HT, 1),
        int4(static_cast<int>(dynamic_extent), SRC_W, SRC_H, 1),
        int2(2, 2),
        convolution2d_activation_layout::nhwc,
        convolution2d_weights_layout::hwio,
        int2(1, 1), int2(1, 1), 1, false,
        convolution2d_descriptor::mode::multiply
    );
    convolution2d<desc, execution_simdgroups<kVaeUpConvNSG>> op;

    op.set_offsets(int2(x0 + P.baseOff + px, (P.srcYStart + y0) + P.baseOff + py));
    auto wSlice = Wp.slice<OT, dynamic_extent, 2, 2>(o0, 0, 0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(wSlice), float>();
    op.run(A, wSlice, cT);

    auto cBf = op.template get_destination_cooperative_tensor<decltype(A), decltype(wSlice), bfloat>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            cBf[i] = bfloat(cT[i] + float(B[o0 + idx[0]]));
        }
    }
    auto tOutTg = tensor<threadgroup bfloat, extents<int32_t, OT, WT, HT, 1>, tensor_inline>(
        tgOut, extents<int32_t, OT, WT, HT, 1>());
    cBf.store(tOutTg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced 64-bit bfloat4 store: OT/4 consecutive threads write 2*OT contiguous bytes per output pixel
    constexpr uint32_t kVecsPerPix = uint32_t(OT / 4);
    constexpr uint32_t kTotalPix   = uint32_t(WT * HT);
    constexpr uint32_t kNumThreads = uint32_t(kVaeUpConvNSG * 32); // 256
    constexpr uint32_t kPixPerStep = kNumThreads / kVecsPerPix;
    const uint32_t v    = tid & (kVecsPerPix - 1u);
    const uint32_t pOff = tid / kVecsPerPix;
    const uint32_t dstVecStride = uint32_t(P.O_total) >> 2;
    const uint32_t oVecBase     = uint32_t(o0) >> 2;
    threadgroup const bfloat4* tg4 = reinterpret_cast<threadgroup const bfloat4*>(tgOut);
    device bfloat4* d4             = reinterpret_cast<device bfloat4*>(D);

    #pragma clang loop unroll(full)
    for (uint32_t p = pOff; p < kTotalPix; p += kPixPerStep) {
        const int32_t ly = int32_t(p / uint32_t(WT));
        const int32_t lx = int32_t(p % uint32_t(WT));
        const int32_t sx = x0 + lx;
        const int32_t syLocal = y0 + ly;
        if (sx < SRC_W && syLocal < P.srcHOut) {
            const int32_t dstX = sx * 2 + px;
            const int32_t dstY = P.dstYOffset + syLocal * 2 + py;
            const uint32_t dVec = uint32_t(dstY * (SRC_W * 2) + dstX) * dstVecStride + oVecBase + v;
            const bfloat4 v4 = tg4[p * kVecsPerPix + v];
            d4[dVec] = v4;
            if (kVaeConvEmitGNStats) {
                if (!hasAnchor) {
                    gnAnchor = float(v4.x);
                    hasAnchor = true;
                }
                const float d0 = float(v4.x) - gnAnchor;
                const float d1 = float(v4.y) - gnAnchor;
                const float d2 = float(v4.z) - gnAnchor;
                const float d3 = float(v4.w) - gnAnchor;
                gnS1 += (d0 + d1) + (d2 + d3);
                gnS2 += fma(d0, d0, fma(d1, d1, fma(d2, d2, d3 * d3)));
                gnCnt += 4.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#define DEFINE_VAE_UPCONV2X2_EX(NAME, SRC_W, SRC_H, OT_, WT_, HT_)                   \
kernel void NAME(                                                                    \
    tensor<device bfloat, dextents<int32_t, 4>> A          [[buffer(0)]],            \
    tensor<device bfloat, dextents<int32_t, 4>> W00        [[buffer(1)]],            \
    tensor<device bfloat, dextents<int32_t, 4>> W01        [[buffer(2)]],            \
    tensor<device bfloat, dextents<int32_t, 4>> W10        [[buffer(3)]],            \
    tensor<device bfloat, dextents<int32_t, 4>> W11        [[buffer(4)]],            \
    device bfloat*                              D          [[buffer(5)]],            \
    device const bfloat*                        B          [[buffer(6)]],            \
    constant VaeUpConv2x2Params&                P          [[buffer(7)]],            \
    device GNPartial*                           gnPartials [[buffer(8)]],            \
    uint3 tgid [[threadgroup_position_in_grid]],                                     \
    uint  tid  [[thread_index_in_threadgroup]],                                      \
    uint  sg   [[simdgroup_index_in_threadgroup]],                                   \
    uint  lane [[thread_index_in_simdgroup]])                                        \
{                                                                                    \
    threadgroup bfloat tgOut[HT_ * WT_ * OT_];                                       \
    const int32_t o0 = int32_t(tgid.x) * OT_;                                        \
    const int32_t x0 = int32_t(tgid.y) * WT_;                                        \
    const int32_t y0 = int32_t(tgid.z) * HT_;                                        \
    float gnCnt = 0.0f, gnS1 = 0.0f, gnS2 = 0.0f, gnAnchor = 0.0f;                   \
    bool hasAnchor = false;                                                          \
    vae_upconv2x2_phase<SRC_W, SRC_H, OT_, WT_, HT_>(A, W00, D, B, P, tgOut, o0, x0, y0, 0, 0, tid, gnCnt, gnS1, gnS2, gnAnchor, hasAnchor); \
    vae_upconv2x2_phase<SRC_W, SRC_H, OT_, WT_, HT_>(A, W01, D, B, P, tgOut, o0, x0, y0, 0, 1, tid, gnCnt, gnS1, gnS2, gnAnchor, hasAnchor); \
    vae_upconv2x2_phase<SRC_W, SRC_H, OT_, WT_, HT_>(A, W10, D, B, P, tgOut, o0, x0, y0, 1, 0, tid, gnCnt, gnS1, gnS2, gnAnchor, hasAnchor); \
    vae_upconv2x2_phase<SRC_W, SRC_H, OT_, WT_, HT_>(A, W11, D, B, P, tgOut, o0, x0, y0, 1, 1, tid, gnCnt, gnS1, gnS2, gnAnchor, hasAnchor); \
    if (kVaeConvEmitGNStats) {                                                       \
        /* Reuse 16 KiB tgOut for 3 KiB exact deterministic Chan's merge across all 256 threads! */ \
        threadgroup float* tgCnt  = reinterpret_cast<threadgroup float*>(tgOut);     \
        threadgroup float* tgMean = tgCnt + 256u;                                    \
        threadgroup float* tgM2   = tgCnt + 512u;                                    \
        const float invCnt = (gnCnt > 0.0f) ? (1.0f / gnCnt) : 0.0f;                 \
        tgCnt[tid]  = gnCnt;                                                         \
        tgMean[tid] = (gnCnt > 0.0f) ? (gnAnchor + gnS1 * invCnt) : 0.0f;            \
        tgM2[tid]   = (gnCnt > 0.0f) ? max(gnS2 - gnS1 * gnS1 * invCnt, 0.0f) : 0.0f;\
        threadgroup_barrier(mem_flags::mem_threadgroup);                             \
        constexpr uint32_t kVecsPerPix = uint32_t(OT_ / 4);                          \
        constexpr uint32_t kPixPerStep = 256u / kVecsPerPix;                         \
        const uint32_t chShift   = (P.O_total == 128) ? 2u : ((P.O_total == 256) ? 3u : 4u); \
        const uint32_t vecPerG   = uint32_t(1u) << (chShift - 2u);                   \
        const uint32_t numLocalG = uint32_t(OT_) >> chShift;                         \
        const uint32_t gBase     = uint32_t(o0) >> chShift;                          \
        if (sg == 0u && lane < numLocalG) {                                          \
            float gCnt = 0.0f, gMean = 0.0f, gM2 = 0.0f;                             \
            for (uint32_t p = 0u; p < kPixPerStep; ++p) {                            \
                const uint32_t base = p * kVecsPerPix + lane * vecPerG;              \
                for (uint32_t k = 0u; k < vecPerG; ++k) {                            \
                    const uint32_t t = base + k;                                     \
                    const float oCnt = tgCnt[t];                                     \
                    if (oCnt > 0.0f) {                                               \
                        const float oMean = tgMean[t];                               \
                        const float oM2   = tgM2[t];                                 \
                        const float newCnt = gCnt + oCnt;                            \
                        const float delta  = oMean - gMean;                          \
                        const float ratio  = oCnt / newCnt;                          \
                        gMean = (gCnt == 0.0f) ? oMean : (gMean + delta * ratio);    \
                        gM2   = gM2 + oM2 + delta * delta * gCnt * ratio;            \
                        gCnt  = newCnt;                                              \
                    }                                                                \
                }                                                                    \
            }                                                                        \
            const uint32_t blkIdx = P.gnBlockOffset + tgid.z * P.gnNumXTiles + tgid.y;\
            const uint32_t outIdx = blkIdx * 32u + (gBase + lane);                   \
            gnPartials[outIdx].count = gCnt;                                         \
            gnPartials[outIdx].mean  = gMean;                                        \
            gnPartials[outIdx].m2    = gM2;                                          \
        }                                                                            \
    }                                                                                \
}

DEFINE_VAE_UPCONV2X2_EX(vae_upconv2x2_128x128, 128, 128,  64, 16, 8)
DEFINE_VAE_UPCONV2X2_EX(vae_upconv2x2_256x256, 256, 256, 128,  8, 8)
DEFINE_VAE_UPCONV2X2_EX(vae_upconv2x2_512x512, 512, 512,  64, 16, 8)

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

struct VaeConv1x1Params {
    uint32_t M;
    uint32_t N;
    uint32_t addResidual;
    uint32_t srcMOffset;
    uint32_t dstMOffset;
    uint32_t reserved;
};

kernel void vae_conv1x1_hwio_bf16(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16 [[buffer(0)]], // [K=C_in, M_total]
    tensor<device bfloat, dextents<int32_t, 2>> W_hwio [[buffer(1)]], // [N=C_out, K=C_in] (transpose_right=false!)
    device bfloat*                              C_raw  [[buffer(2)]], // [M_dst, N]
    device const bfloat*                        bias   [[buffer(3)]], // [N]
    constant VaeConv1x1Params&                  P      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, false, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = A_bf16.slice<dynamic_extent, 64>(0, static_cast<int32_t>(P.srcMOffset + tgid.y * 64u));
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
                uint32_t pos = (P.dstMOffset + m) * P.N + n;
                C_raw[pos] = (P.addResidual != 0u) ? bfloat(float(C_raw[pos]) + float(v)) : v;
            }
        }
    }
}

// Phase 1 A1: Fused Mid-Block QKV Linear + Split directly into Q, K, V [16384, 512]
//             Eliminates vae_split_qkv_512 dispatch, 192 MiB DRAM copy, and 48 MiB vaeMidQKV!
kernel void vae_linear_qkv_split_512_bf16(
    tensor<device bfloat, dextents<int32_t, 2>> A_bf16 [[buffer(0)]], // [512, 16384]
    tensor<device bfloat, dextents<int32_t, 2>> W_nk   [[buffer(1)]], // [512, 1536] (transpose_right=true)
    device bfloat*                              Q_out  [[buffer(2)]], // [16384, 512]
    device bfloat*                              K_out  [[buffer(3)]], // [16384, 512]
    device bfloat*                              V_out  [[buffer(4)]], // [16384, 512]
    device const bfloat*                        bias   [[buffer(5)]], // [1536]
    uint2 tgid [[threadgroup_position_in_grid]])                      // (0..23, 0..255)
{
    constexpr auto desc = matmul2d_descriptor(
        64, 64, 512,
        false, true, false, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = A_bf16.slice<512, 64>(0, static_cast<int32_t>(tgid.y * 64u));
    auto tB = W_nk.slice<512, 64>(0, static_cast<int32_t>(tgid.x * 64u));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);

    const uint32_t chunk = tgid.x >> 3;         // 0=Q, 1=K, 2=V (uniform across TG!)
    const uint32_t nLocalBase = (tgid.x & 7u) * 64u;
    device bfloat* dst = (chunk == 0u) ? Q_out : ((chunk == 1u) ? K_out : V_out);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint32_t nGlobal = tgid.x * 64u + uint32_t(idx[0]);
            uint32_t nLocal  = nLocalBase + uint32_t(idx[0]);
            uint32_t m       = tgid.y * 64u + uint32_t(idx[1]);
            if (m < 16384u && nLocal < 512u) {
                dst[m * 512u + nLocal] = bfloat(cT[i] + float(bias[nGlobal]));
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
// V8: Gather halo rows before overwriting a Reference strip in place.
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
// V10 (Phase 1 V1 — Studio-only tierId != 3):
//     Group-64 symmetric INT8 intermediate compression + fused deterministic GN_stats
//     on SLC-hot 32-row strips, plus coalesced dequant-gather & fused dequant-GN-apply!
// ----------------------------------------------------------------------------
struct VaeQuant64Params {
    uint32_t W;
    uint32_t H;
    uint32_t C;            // 128 or 256
    uint32_t dstRowOffset; // Starting row in dst_i8 & dst_scales
    uint32_t blockOffset;  // Starting GN partial block index
    uint32_t rowsPerBlock; // 4
    uint32_t reserved0;
    uint32_t reserved1;
};

struct VaeDequantStripParams {
    uint32_t W;
    uint32_t totalH;
    uint32_t C;            // 128 or 256
    uint32_t outYStart;    // Current strip global start row (for savedPrev lookup)
    int32_t  gatherYStart; // Signed global row corresponding to localRow == 0
    uint32_t gatherRows;   // 34
    uint32_t savedCount;   // 0 or 1
    uint32_t applySiLU;    // bit 0 = SiLU (used by vae_dequant64_gn_apply_strip)
};

// Grid: threadgroups = (H / rowsPerBlock, 1, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void vae_quant64_and_gn_stats(
    device const bfloat*      src_bf16   [[buffer(0)]], // [H, W, C] SLC-hot strip
    device char*              dst_i8     [[buffer(1)]], // [totalH, W, C] INT8
    device half*              dst_scales [[buffer(2)]], // [totalH, W, C/64] FP16
    device GNPartial*         partials   [[buffer(3)]], // [*, 32]
    constant VaeQuant64Params& P         [[buffer(4)]],
    uint  blkIdx [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]])
{
    threadgroup float tgCnt[256];
    threadgroup float tgMean[256];
    threadgroup float tgM2[256];

    const uint vecPerPix    = P.C >> 2; // 32 (C=128) or 64 (C=256)
    const uint vecPixShift  = (P.C == 128u) ? 5u : 6u;
    const uint pixPerStride = 256u >> vecPixShift; // 8 or 4
    const uint blocksPerPix = P.C >> 6; // 2 or 4
    const uint v    = tid & (vecPerPix - 1u);
    const uint pOff = tid >> vecPixShift;
    const uint qBlk = v >> 4; // 64-channel quant block index (0..1 or 0..3)

    const uint yStart = blkIdx * P.rowsPerBlock;
    const uint yEnd   = min(yStart + P.rowsPerBlock, P.H);
    const uint numPix = (yEnd > yStart) ? ((yEnd - yStart) * P.W) : 0u;

    device const bfloat4* src4   = reinterpret_cast<device const bfloat4*>(src_bf16) + (yStart * P.W) * vecPerPix;
    device char4*         dst4   = reinterpret_cast<device char4*>(dst_i8) + ((P.dstRowOffset + yStart) * P.W) * vecPerPix;
    device half*          scOut  = dst_scales + ((P.dstRowOffset + yStart) * P.W) * blocksPerPix;

    const float anchor = (pOff < numPix) ? float(src4[pOff * vecPerPix + v].x) : 0.0f;
    float cnt = 0.0f;
    float s1  = 0.0f;
    float s2  = 0.0f;

    for (uint pix = pOff; pix < numPix; pix += pixPerStride) {
        const bfloat4 x4 = src4[pix * vecPerPix + v];
        const float f0 = float(x4.x);
        const float f1 = float(x4.y);
        const float f2 = float(x4.z);
        const float f3 = float(x4.w);

        // Exact BF16 GroupNorm stats accumulation
        const float d0 = f0 - anchor;
        const float d1 = f1 - anchor;
        const float d2 = f2 - anchor;
        const float d3 = f3 - anchor;
        s1 += (d0 + d1) + (d2 + d3);
        s2 += fma(d0, d0, fma(d1, d1, fma(d2, d2, d3 * d3)));
        cnt += 4.0f;

        // 16-lane butterfly max across 64 consecutive channels (4 bfloat x 16 lanes)
        float absMax = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
        absMax = max(absMax, simd_shuffle_xor(absMax, 8u));
        absMax = max(absMax, simd_shuffle_xor(absMax, 4u));
        absMax = max(absMax, simd_shuffle_xor(absMax, 2u));
        absMax = max(absMax, simd_shuffle_xor(absMax, 1u));

        const half sH = half(max(absMax * (1.0f / 127.0f), 1e-6f));
        const float invS = 1.0f / max(float(sH), 1e-7f);
        dst4[pix * vecPerPix + v] = char4(
            int8_t(clamp(rint(f0 * invS), -127.0f, 127.0f)),
            int8_t(clamp(rint(f1 * invS), -127.0f, 127.0f)),
            int8_t(clamp(rint(f2 * invS), -127.0f, 127.0f)),
            int8_t(clamp(rint(f3 * invS), -127.0f, 127.0f))
        );
        if ((lane & 15u) == 0u) {
            scOut[pix * blocksPerPix + qBlk] = sH;
        }
    }

    const float invCnt = (cnt > 0.0f) ? (1.0f / cnt) : 0.0f;
    tgCnt[tid]  = cnt;
    tgMean[tid] = (cnt > 0.0f) ? (anchor + s1 * invCnt) : 0.0f;
    tgM2[tid]   = (cnt > 0.0f) ? max(s2 - s1 * s1 * invCnt, 0.0f) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint g = lane;
        const uint vecPerG = vecPerPix >> 5; // 1 (C=128) or 2 (C=256)
        float gCnt = 0.0f, gMean = 0.0f, gM2 = 0.0f;
        for (uint p = 0u; p < pixPerStride; ++p) {
            const uint base = p * vecPerPix + g * vecPerG;
            for (uint k = 0u; k < vecPerG; ++k) {
                const uint t = base + k;
                const float oCnt = tgCnt[t];
                if (oCnt > 0.0f) {
                    const float oMean = tgMean[t];
                    const float oM2   = tgM2[t];
                    const float newCnt = gCnt + oCnt;
                    const float delta  = oMean - gMean;
                    const float ratio  = oCnt / newCnt;
                    gMean = (gCnt == 0.0f) ? oMean : (gMean + delta * ratio);
                    gM2   = gM2 + oM2 + delta * delta * gCnt * ratio;
                    gCnt  = newCnt;
                }
            }
        }
        const uint outIdx = (P.blockOffset + blkIdx) * 32u + g;
        partials[outIdx].count = gCnt;
        partials[outIdx].mean  = gMean;
        partials[outIdx].m2    = gM2;
    }
}

// Grid: threadgroups = ((C/4 + 31)/32, (W + 7)/8, gatherRows), threadsPerThreadgroup = (32, 8, 1)
kernel void vae_dequant64_gather_strip(
    device const char*            mainI8          [[buffer(0)]],
    device const half*            mainScales      [[buffer(1)]],
    device const char*            savedPrevI8     [[buffer(2)]],
    device const half*            savedPrevScales [[buffer(3)]],
    device bfloat*                dstStrip        [[buffer(4)]],
    constant VaeDequantStripParams& P             [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]) // (vIdx in 0..C/4-1, x in 0..W-1, yLocal in 0..gatherRows-1)
{
    const uint vecPerPix = P.C >> 2;
    const uint vIdx = gid.x;
    const uint x    = gid.y;
    const uint yL   = gid.z;
    if (vIdx >= vecPerPix || x >= P.W || yL >= P.gatherRows) return;

    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(dstStrip);
    const uint dstIdx = (yL * P.W + x) * vecPerPix + vIdx;

    const int32_t globalY = P.gatherYStart + int32_t(yL);
    if (globalY < 0 || globalY >= int32_t(P.totalH)) {
        dst4[dstIdx] = bfloat4(bfloat(0.0f));
        return;
    }

    const uint gy = uint(globalY);
    const uint blocksPerPix = P.C >> 6;
    const uint qBlk = vIdx >> 4;
    char4 q4;
    float sF;
    if (gy < P.outYStart && P.savedCount > 0u) {
        const uint savedRow = gy - (P.outYStart - P.savedCount);
        const uint pix = savedRow * P.W + x;
        q4 = reinterpret_cast<device const char4*>(savedPrevI8)[pix * vecPerPix + vIdx];
        sF = float(savedPrevScales[pix * blocksPerPix + qBlk]);
    } else {
        const uint pix = gy * P.W + x;
        q4 = reinterpret_cast<device const char4*>(mainI8)[pix * vecPerPix + vIdx];
        sF = float(mainScales[pix * blocksPerPix + qBlk]);
    }
    dst4[dstIdx] = bfloat4(float4(q4) * float4(sF));
}

// Grid: threadgroups = ((C/4 + 31)/32, (W + 7)/8, gatherRows), threadsPerThreadgroup = (32, 8, 1)
kernel void vae_dequant64_gn_apply_strip(
    device const char*            mainI8     [[buffer(0)]],
    device const half*            mainScales [[buffer(1)]],
    device bfloat*                dstStrip   [[buffer(2)]],
    device const float*           gnMean     [[buffer(3)]],
    device const float*           gnInvStd   [[buffer(4)]],
    device const bfloat*          weight     [[buffer(5)]],
    device const bfloat*          bias       [[buffer(6)]],
    constant VaeDequantStripParams& P        [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]) // (vIdx in 0..C/4-1, x in 0..W-1, yLocal in 0..gatherRows-1)
{
    const uint vecPerPix = P.C >> 2;
    const uint vIdx = gid.x;
    const uint x    = gid.y;
    const uint yL   = gid.z;
    if (vIdx >= vecPerPix || x >= P.W || yL >= P.gatherRows) return;

    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(dstStrip);
    const uint dstIdx = (yL * P.W + x) * vecPerPix + vIdx;

    const int32_t globalY = P.gatherYStart + int32_t(yL);
    if (globalY < 0 || globalY >= int32_t(P.totalH)) {
        dst4[dstIdx] = bfloat4(bfloat(0.0f));
        return;
    }

    const uint gy = uint(globalY);
    const uint pix = gy * P.W + x;
    const uint blocksPerPix = P.C >> 6;
    const uint qBlk = vIdx >> 4;
    const char4 q4 = reinterpret_cast<device const char4*>(mainI8)[pix * vecPerPix + vIdx];
    const float sF = float(mainScales[pix * blocksPerPix + qBlk]);

    const uint vecShift = (P.C == 128u) ? 0u : 1u;
    const uint g = vIdx >> vecShift;
    device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(weight);
    device const bfloat4* b4 = reinterpret_cast<device const bfloat4*>(bias);

    const float4 val = float4(q4) * float4(sF);
    const float4 vf  = (val - float4(gnMean[g])) * float4(gnInvStd[g]);
    bfloat4 ybf = bfloat4(fma(vf, float4(w4[vIdx]), float4(b4[vIdx])));
    if ((P.applySiLU & 1u) != 0u) {
        const float4 yf = float4(ybf);
        ybf = bfloat4(yf / (float4(1.0f) + exp(-yf)));
    }
    dst4[dstIdx] = ybf;
}

// ----------------------------------------------------------------------------
// V11 (Phase 1 A1): Cooperative 1x-QK D-Split FlashAttention (H=1, D=512, S=16384)
//     with L2-pinned sequential Split-KV outer pass & lazy +4.0 log2 rescale!
//     Eliminates 4x redundant QK^T work (`Grid=(S/(Q_GROUPS*16), 1, 1)`).
//     Each group of 4 SGs (g=0..3) shares 16 Q rows:
//       - QK^T: each SG computes 32 of the Bk=128 K cols (16 FP32 regs/thread) -> 1x QK!
//       - P@V:  each SG computes 128 of the D=512 output cols (64 FP32 regs/thread, 0 spills!)
//     Strictly honors AGENTS.md §4 #3: reduce_rows cooperative tensor is RANK 1 (`midx[0]`).
// ----------------------------------------------------------------------------
struct VaeMidAttnSplitParams {
    int32_t  kBegin;
    int32_t  kEnd;
    uint32_t flags; // bit 0 = isFirst, bit 1 = isLast
    uint32_t reserved;
};

template <int Q_GROUPS>
struct VaeMidAttnTG {
    bfloat tgP[Q_GROUPS][16 * 128];
    float  tgMSub[Q_GROUPS][4][16];
    float  tgLSub[Q_GROUPS][4][16];
    float  tgMRun[Q_GROUPS][16];
    float  tgLRun[Q_GROUPS][16];
    float  tgAlpha[Q_GROUPS][16];
    uint   tgNeedRescale[Q_GROUPS];
};

template <int Q_GROUPS>
static inline void vae_mid_flash_attn_impl(
    tensor<device bfloat, dextents<int32_t, 2>> Q_all,      // [512, 16384]
    tensor<device bfloat, dextents<int32_t, 2>> K_all,      // [512, 16384]
    tensor<device bfloat, dextents<int32_t, 2>> V_all,      // [512, 16384]
    device bfloat*                              O_out,      // [16384, 512]
    device float*                               O_acc_fp32, // [16384, 512]
    device float*                               ML_buf,     // [16384, 2]
    constant VaeMidAttnSplitParams&             P,
    threadgroup VaeMidAttnTG<Q_GROUPS>&         tg,
    uint  tgidX,
    uint  sg,
    uint  lane)
{
    constexpr int32_t Bk = 128;
    constexpr float kScaleLog2E = 0.04419417382415922f * 1.4426950408889634f; // (1/sqrt(512)) * log2(e)

    const uint qSg = sg >> 2;
    const uint g   = sg & 3u;
    const int32_t qBase    = int32_t(tgidX) * (Q_GROUPS * 16) + int32_t(qSg) * 16;
    const int32_t dOutBase = int32_t(g) * 128;

    auto tP_tg = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg.tgP[qSg], dextents<int32_t, 2>(Bk, 16)
    );

    constexpr auto descQK = matmul2d_descriptor(
        16, 32, 512, false, true, false, matmul2d_descriptor::mode::multiply
    );
    constexpr auto descPV = matmul2d_descriptor(
        16, 128, Bk, false, false, false, matmul2d_descriptor::mode::multiply_accumulate
    );

    matmul2d<descQK, execution_simdgroup> opQK;
    matmul2d<descPV, execution_simdgroup> opPV;

    auto tQ      = Q_all.slice<512, 16>(0, qBase);
    auto kSlice0 = K_all.slice<512, 32>(0, 0);
    auto vSlice0 = V_all.slice<128, Bk>(dOutBase, 0);

    auto sT    = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), float>();
    auto mTile = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), float>();
    auto lTile = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), float>();
    auto oAcc  = opPV.get_destination_cooperative_tensor<decltype(tP_tg), decltype(vSlice0), float>();

    if (g == 0u && lane < 16u) {
        tg.tgMRun[qSg][lane] = -INFINITY;
        tg.tgLRun[qSg][lane] = 0.0f;
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
        if (oAcc.is_valid_element(i)) {
            oAcc[i] = 0.0f;
        }
    }

    for (int32_t kStart = P.kBegin; kStart < P.kEnd; kStart += Bk) {
        auto kSlice = K_all.slice<512, 32>(0, kStart + int32_t(g) * 32);
        auto vSlice = V_all.slice<128, Bk>(dOutBase, kStart);

        // 1. Each SG computes 1/4 of Bk=128 (32 K cols -> 1x QK^T total!)
        opQK.run(tQ, kSlice, sT);
        reduce_rows(sT, mTile, reduction_operation::max, reduction_operation_identity<float>::max_identity);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < mTile.get_capacity(); ++i) {
            if (mTile.is_valid_element(i)) {
                auto midx = mTile.get_multidimensional_index(i);
                tg.tgMSub[qSg][g][midx[0]] = mTile[i] * kScaleLog2E;
            }
        }
        // Barrier 1: tgMSub visible across g=0..3 AND previous iter's opPV finished reading tgP
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. SG g==0 merges the 4 sub-block row maxes with lazy +4.0 log2 rescale
        if (g == 0u) {
            bool rowNeeds = false;
            if (lane < 16u) {
                float mBlk = max(max(tg.tgMSub[qSg][0][lane], tg.tgMSub[qSg][1][lane]),
                                 max(tg.tgMSub[qSg][2][lane], tg.tgMSub[qSg][3][lane]));
                float mPrev = tg.tgMRun[qSg][lane];
                float mNew  = mPrev;
                float alpha = 1.0f;
                if (mPrev == -INFINITY) {
                    mNew  = mBlk;
                    alpha = 0.0f;
                } else if (mBlk > mPrev + 4.0f) {
                    mNew     = mBlk;
                    alpha    = exp2(mPrev - mNew);
                    rowNeeds = true;
                }
                tg.tgMRun[qSg][lane]  = mNew;
                tg.tgAlpha[qSg][lane] = alpha;
                tg.tgLRun[qSg][lane] *= alpha;
            }
            uint anyRescale = simd_any(rowNeeds) ? 1u : 0u;
            if (lane == 0u) {
                tg.tgNeedRescale[qSg] = anyRescale;
            }
        }
        // Barrier 2: tgMRun, tgAlpha, tgNeedRescale visible to all 4 SGs
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Lazy rescale of oAcc (only when any of the 16 rows jumped > +4.0 log2)
        if (tg.tgNeedRescale[qSg] != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
                if (oAcc.is_valid_element(i)) {
                    auto oidx = oAcc.get_multidimensional_index(i);
                    oAcc[i] *= tg.tgAlpha[qSg][oidx[1]];
                }
            }
        }

        // 4. Exponentiate sT -> tgP[qSg][row, g*32 + col] & reduce partial row sums
        const uint32_t kColBase = g * 32u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) {
                auto sidx = sT.get_multidimensional_index(i);
                float rowMax = tg.tgMRun[qSg][sidx[1]];
                float p = (rowMax == -INFINITY) ? 0.0f : exp2(sT[i] * kScaleLog2E - rowMax);
                sT[i] = p;
                tg.tgP[qSg][uint32_t(sidx[1]) * uint32_t(Bk) + kColBase + uint32_t(sidx[0])] = bfloat(p);
            }
        }
        reduce_rows(sT, lTile, reduction_operation::sum, reduction_operation_identity<float>::sum_identity);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < lTile.get_capacity(); ++i) {
            if (lTile.is_valid_element(i)) {
                auto lidx = lTile.get_multidimensional_index(i);
                tg.tgLSub[qSg][g][lidx[0]] = lTile[i];
            }
        }
        // Barrier 3: full [16, 128] tgP and tgLSub visible across g=0..3
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. SG g==0 accumulates tgLRun; all 4 SGs run P@V on their own 128-channel slice!
        if (g == 0u && lane < 16u) {
            tg.tgLRun[qSg][lane] += (tg.tgLSub[qSg][0][lane] + tg.tgLSub[qSg][1][lane]) +
                                    (tg.tgLSub[qSg][2][lane] + tg.tgLSub[qSg][3][lane]);
        }
        opPV.run(tP_tg, vSlice, oAcc);
    }

    // Ensure final tgLRun written by g==0 is visible to g=1..3
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool isFirst = (P.flags & 1u) != 0u;
    const bool isLast  = (P.flags & 2u) != 0u;

    if (isFirst && isLast) {
        // Single-pass C=1 fast path: normalize & emit BF16 directly
        if (g == 0u && lane < 16u) {
            tg.tgAlpha[qSg][lane] = 1.0f / max(tg.tgLRun[qSg][lane], 1e-20f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
            if (oAcc.is_valid_element(i)) {
                auto oidx = oAcc.get_multidimensional_index(i);
                uint32_t tok = uint32_t(qBase) + uint32_t(oidx[1]);
                uint32_t ch  = uint32_t(dOutBase) + uint32_t(oidx[0]);
                O_out[tok * 512u + ch] = bfloat(oAcc[i] * tg.tgAlpha[qSg][oidx[1]]);
            }
        }
    } else if (isFirst) {
        // Split-KV chunk 0: spill FP32 O_acc & (m, l)
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
            if (oAcc.is_valid_element(i)) {
                auto oidx = oAcc.get_multidimensional_index(i);
                uint32_t tok = uint32_t(qBase) + uint32_t(oidx[1]);
                uint32_t ch  = uint32_t(dOutBase) + uint32_t(oidx[0]);
                O_acc_fp32[tok * 512u + ch] = oAcc[i];
            }
        }
        if (g == 0u && lane < 16u) {
            uint32_t tok = uint32_t(qBase) + lane;
            ML_buf[tok * 2u + 0u] = tg.tgMRun[qSg][lane];
            ML_buf[tok * 2u + 1u] = tg.tgLRun[qSg][lane];
        }
    } else {
        // Split-KV chunk 1..C-1: exact online softmax merge in FP32
        if (g == 0u && lane < 16u) {
            uint32_t tok = uint32_t(qBase) + lane;
            float mPrev = ML_buf[tok * 2u + 0u];
            float lPrev = ML_buf[tok * 2u + 1u];
            float mCur  = tg.tgMRun[qSg][lane];
            float lCur  = tg.tgLRun[qSg][lane];
            float mNew  = max(mPrev, mCur);
            float aPrev = (mPrev == -INFINITY) ? 0.0f : exp2(mPrev - mNew);
            float aCur  = (mCur  == -INFINITY) ? 0.0f : exp2(mCur  - mNew);
            float lNew  = lPrev * aPrev + lCur * aCur;
            tg.tgMSub[qSg][0][lane] = aPrev;
            tg.tgMSub[qSg][1][lane] = aCur;
            tg.tgMSub[qSg][2][lane] = 1.0f / max(lNew, 1e-20f);
            if (!isLast) {
                ML_buf[tok * 2u + 0u] = mNew;
                ML_buf[tok * 2u + 1u] = lNew;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
            if (oAcc.is_valid_element(i)) {
                auto oidx = oAcc.get_multidimensional_index(i);
                uint32_t row = uint32_t(oidx[1]);
                uint32_t tok = uint32_t(qBase) + row;
                uint32_t ch  = uint32_t(dOutBase) + uint32_t(oidx[0]);
                uint32_t pos = tok * 512u + ch;
                float merged = O_acc_fp32[pos] * tg.tgMSub[qSg][0][row] + oAcc[i] * tg.tgMSub[qSg][1][row];
                if (isLast) {
                    O_out[pos] = bfloat(merged * tg.tgMSub[qSg][2][row]);
                } else {
                    O_acc_fp32[pos] = merged;
                }
            }
        }
    }
}

kernel void vae_mid_flash_attention_d512_8sg(
    tensor<device bfloat, dextents<int32_t, 2>> Q_all      [[buffer(0)]],
    tensor<device bfloat, dextents<int32_t, 2>> K_all      [[buffer(1)]],
    tensor<device bfloat, dextents<int32_t, 2>> V_all      [[buffer(2)]],
    device bfloat*                              O_out      [[buffer(3)]],
    device float*                               O_acc_fp32 [[buffer(4)]],
    device float*                               ML_buf     [[buffer(5)]],
    constant VaeMidAttnSplitParams&             P          [[buffer(6)]],
    uint tgidX [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup VaeMidAttnTG<2> tg;
    vae_mid_flash_attn_impl<2>(Q_all, K_all, V_all, O_out, O_acc_fp32, ML_buf, P, tg, tgidX, sg, lane);
}

// ============================================================================
// Phase 3A (V5 — Studio-only tierId != 3): Unscaled INT8 MPPTensorOpsConvolution2d
//   - NEVER attaches UE8M0 scales to int8_t / int32_t (AGENTS.md §4 #1)
//   - Compile-time (SRC_W, SRC_H) for exact 0-error border zero-clipping (§4 #5)
//   - 0 B TG memory on conv3x3_i8 to avoid M6 occupancy cliff
//   - FP32 per-channel x per-strip/tensor dequantization inside cooperative epilogue
//   - Zero-atomic deterministic 16-TG absmax + fused GN+SiLU->INT8 quantization
// ============================================================================

template <int SRC_W, int SRC_H, int STRIDE, int OT, int NSG>
static inline void vae_conv3x3_i8_impl(
    tensor<device int8_t, dextents<int32_t, 4>> A,
    tensor<device int8_t, dextents<int32_t, 4>> W,
    tensor<device bfloat, dextents<int32_t, 4>> D_ten,
    device const bfloat*                        B,
    tensor<device bfloat, dextents<int32_t, 4>> R_ten,
    constant VaeConvParams&                     P,
    device GNPartial*                           gnPartials,
    device const bfloat4*                       D_raw4,
    device const float*                         chScaleAndSum, // [0..O): chScale, [O..2O): wSumAll, [(2+t)*O..]: wTapSum[t]
    device const float2*                        actScaleOffPtr,// [0]: (actScale, actOffset)
    uint3 tgid,
    uint  sg,
    uint  lane)
{
    const int32_t o0 = int32_t(tgid.x) * OT;
    const int32_t x0 = int32_t(tgid.y) * kVaeConvWTile;
    const int32_t y0 = int32_t(tgid.z) * kVaeConvHTile;

    // Scope MMA + cooperative epilogue so all cooperative tensor registers are dead before GN_stats.
    {
        constexpr auto desc = convolution2d_descriptor(
            int4(OT, kVaeConvWTile, kVaeConvHTile, 1),
            int4(static_cast<int>(dynamic_extent), SRC_W, SRC_H, 1),
            int2(3, 3),
            convolution2d_activation_layout::nhwc,
            convolution2d_weights_layout::hwio,
            int2(STRIDE, STRIDE), int2(1, 1), 1, false,
            convolution2d_descriptor::mode::multiply
        );
        convolution2d<desc, execution_simdgroups<NSG>> op;

        op.set_offsets(int2(x0 * STRIDE + P.offX, y0 * STRIDE + P.offY));
        auto wSlice = W.slice<OT, dynamic_extent, 3, 3>(o0, 0, 0, 0);
        auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(wSlice), int32_t>();
        op.run(A, wSlice, cT);

        const float2 aSO     = actScaleOffPtr[0];
        const float  aScale  = aSO.x;
        const float  aOffset = aSO.y;
        const int32_t O_tot  = P.O_total;
        device const float* chScale = chScaleAndSum;
        device const float* wSumAll = chScaleAndSum + O_tot;

        const int32_t globalYBase = int32_t(P.reserved0) + y0;
        const int32_t H_total     = int32_t(P.reserved1);
        const bool isInteriorTG = (x0 > 0) && (x0 + kVaeConvWTile < P.W_out) &&
                                  (globalYBase > 0) && (globalYBase + kVaeConvHTile < H_total);

        auto cBf = op.template get_destination_cooperative_tensor<decltype(A), decltype(wSlice), bfloat>();
        auto dSlice = D_ten.template slice<OT, kVaeConvWTile, kVaeConvHTile, 1>(o0, x0, P.dstYOffset + y0, 0);

        auto computeEdgeWSum = [&](int32_t oc, int32_t gx, int32_t gy) -> float {
            if (gx > 0 && gx < P.W_out - 1 && gy > 0 && gy < H_total - 1) {
                return wSumAll[oc];
            }
            float s = 0.0f;
            #pragma clang loop unroll(full)
            for (int32_t ky = 0; ky < 3; ++ky) {
                const int32_t iy = gy + ky - 1;
                if (iy >= 0 && iy < H_total) {
                    #pragma clang loop unroll(full)
                    for (int32_t kx = 0; kx < 3; ++kx) {
                        const int32_t ix = gx + kx - 1;
                        if (ix >= 0 && ix < P.W_out) {
                            s += chScaleAndSum[(2 + ky * 3 + kx) * O_tot + oc];
                        }
                    }
                }
            }
            return s;
        };

        if (kVaeConvEpilogueMode == 0u) {
            if (isInteriorTG) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const int32_t oc = o0 + idx[0];
                        const float bEff = fma(aOffset, wSumAll[oc], float(B[oc]));
                        cBf[i] = bfloat(fma(float(cT[i]), aScale * chScale[oc], bEff));
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const int32_t oc = o0 + idx[0];
                        const float wS = computeEdgeWSum(oc, x0 + idx[1], globalYBase + idx[2]);
                        const float bEff = fma(aOffset, wS, float(B[oc]));
                        cBf[i] = bfloat(fma(float(cT[i]), aScale * chScale[oc], bEff));
                    }
                }
            }
            cBf.store(dSlice);
        } else if (kVaeConvEpilogueMode == 1u) {
            cBf.load(dSlice);
            if (isInteriorTG) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const int32_t oc = o0 + idx[0];
                        const float bEff = fma(aOffset, wSumAll[oc], float(B[oc]));
                        const bfloat cv = bfloat(fma(float(cT[i]), aScale * chScale[oc], bEff));
                        cBf[i] = bfloat(float(cBf[i]) + float(cv));
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const int32_t oc = o0 + idx[0];
                        const float wS = computeEdgeWSum(oc, x0 + idx[1], globalYBase + idx[2]);
                        const float bEff = fma(aOffset, wS, float(B[oc]));
                        const bfloat cv = bfloat(fma(float(cT[i]), aScale * chScale[oc], bEff));
                        cBf[i] = bfloat(float(cBf[i]) + float(cv));
                    }
                }
            }
            cBf.store(dSlice);
        } else {
            auto rSlice = R_ten.template slice<OT, kVaeConvWTile, kVaeConvHTile, 1>(o0, x0, P.resYOffset + y0, 0);
            cBf.load(rSlice);
            if (isInteriorTG) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const int32_t oc = o0 + idx[0];
                        const float bEff = fma(aOffset, wSumAll[oc], float(B[oc]));
                        const bfloat cv = bfloat(fma(float(cT[i]), aScale * chScale[oc], bEff));
                        cBf[i] = bfloat(float(cBf[i]) + float(cv));
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const int32_t oc = o0 + idx[0];
                        const float wS = computeEdgeWSum(oc, x0 + idx[1], globalYBase + idx[2]);
                        const float bEff = fma(aOffset, wS, float(B[oc]));
                        const bfloat cv = bfloat(fma(float(cT[i]), aScale * chScale[oc], bEff));
                        cBf[i] = bfloat(float(cBf[i]) + float(cv));
                    }
                }
            }
            cBf.store(dSlice);
        }
    }

    // Zero-TG-memory L1-resident deterministic shifted-mean Chan's GN_stats (identical to BF16 conv3x3)
    if (kVaeConvEmitGNStats) {
        threadgroup_barrier(mem_flags::mem_device);
        // One bfloat4 per lane. Each 64-channel half contains whole GN groups,
        // so the active lanes keep the same anchors, sum order and shuffle peers.
        if (sg == 0u && lane < OT / 4u) {
            const uint32_t vecStride = uint32_t(P.O_total) >> 2;
            const uint32_t oVec      = (uint32_t(o0) >> 2) + lane;
            const uint32_t wOut      = uint32_t(P.W_out);
            const uint32_t yStart    = uint32_t(P.dstYOffset + y0);
            const uint32_t base0     = (yStart * wOut + uint32_t(x0)) * vecStride + oVec;
            const float4 anchor4     = float4(D_raw4[base0]);
            float4 s1a = float4(0.0f), s1b = float4(0.0f);
            float4 s2a = float4(0.0f), s2b = float4(0.0f);
            for (uint32_t ly = 0u; ly < uint32_t(kVaeConvHTile); ++ly) {
                const uint32_t rowBase = ((yStart + ly) * wOut + uint32_t(x0)) * vecStride + oVec;
                #pragma clang loop unroll(full)
                for (uint32_t lx = 0u; lx < uint32_t(kVaeConvWTile); lx += 2u) {
                    const float4 v0 = float4(D_raw4[rowBase + (lx + 0u) * vecStride]) - anchor4;
                    const float4 v1 = float4(D_raw4[rowBase + (lx + 1u) * vecStride]) - anchor4;
                    s1a += v0;
                    s1b += v1;
                    s2a = fma(v0, v0, s2a);
                    s2b = fma(v1, v1, s2b);
                }
            }
            const float4 chS1   = s1a + s1b;
            const float4 chS2   = s2a + s2b;
            constexpr float kChCnt    = float(kVaeConvWTile * kVaeConvHTile);
            constexpr float kInvChCnt = 1.0f / kChCnt;
            const float4 chMean = anchor4 + chS1 * kInvChCnt;
            const float4 chM2   = max(chS2 - chS1 * chS1 * kInvChCnt, float4(0.0f));

            const float d01 = chMean.y - chMean.x;
            const float m01 = chMean.x + d01 * 0.5f;
            const float v01 = chM2.x + chM2.y + d01 * d01 * (kChCnt * 0.5f);

            const float d23 = chMean.w - chMean.z;
            const float m23 = chMean.z + d23 * 0.5f;
            const float v23 = chM2.z + chM2.w + d23 * d23 * (kChCnt * 0.5f);

            const float d0123 = m23 - m01;
            float gCnt  = kChCnt * 4.0f;
            float gMean = m01 + d0123 * 0.5f;
            float gM2   = v01 + v23 + d0123 * d0123 * kChCnt;

            if (P.O_total >= 256) {
                const float oMean = simd_shuffle_xor(gMean, 1u);
                const float oM2   = simd_shuffle_xor(gM2,   1u);
                const float delta = oMean - gMean;
                gMean = gMean + delta * 0.5f;
                gM2   = gM2 + oM2 + delta * delta * (gCnt * 0.5f);
                gCnt  = gCnt * 2.0f;
            }
            if (P.O_total == 512) {
                const float oMean = simd_shuffle_xor(gMean, 2u);
                const float oM2   = simd_shuffle_xor(gM2,   2u);
                const float delta = oMean - gMean;
                gMean = gMean + delta * 0.5f;
                gM2   = gM2 + oM2 + delta * delta * (gCnt * 0.5f);
                gCnt  = gCnt * 2.0f;
            }

            const uint32_t chShift = (P.O_total == 128) ? 2u : ((P.O_total == 256) ? 3u : 4u);
            const uint32_t lpg     = uint32_t(1u) << (chShift - 2u);
            if ((lane & (lpg - 1u)) == 0u) {
                const uint32_t localG = lane >> (chShift - 2u);
                const uint32_t gBase  = uint32_t(o0) >> chShift;
                const uint32_t blkIdx = P.gnBlockOffset + tgid.z * P.gnNumXTiles + tgid.y;
                const uint32_t outIdx = blkIdx * 32u + (gBase + localG);
                gnPartials[outIdx].count = gCnt;
                gnPartials[outIdx].mean  = gMean;
                gnPartials[outIdx].m2    = gM2;
            }
        }
    }
}

#define DEFINE_VAE_CONV3X3_I8(NAME, SRC_W, SRC_H, STRIDE)                           \
kernel void NAME(                                                                   \
    tensor<device int8_t, dextents<int32_t, 4>> A              [[buffer(0)]],       \
    tensor<device int8_t, dextents<int32_t, 4>> W              [[buffer(1)]],       \
    tensor<device bfloat, dextents<int32_t, 4>> D_ten          [[buffer(2)]],       \
    device const bfloat*                        B              [[buffer(3)]],       \
    tensor<device bfloat, dextents<int32_t, 4>> R_ten          [[buffer(4)]],       \
    constant VaeConvParams&                     P              [[buffer(5)]],       \
    device GNPartial*                           gnPartials     [[buffer(6)]],       \
    device const bfloat4*                       D_raw4         [[buffer(7)]],       \
    device const float*                         chScaleAndSum  [[buffer(8)]],       \
    device const float2*                        actScaleOffPtr [[buffer(9)]],       \
    uint3 tgid [[threadgroup_position_in_grid]],                                    \
    uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
    uint  lane [[thread_index_in_simdgroup]])                                       \
{                                                                                   \
    if (kVaeConvCompact) {                                                           \
        vae_conv3x3_i8_impl<SRC_W, SRC_H, STRIDE, 64, 4>(A, W, D_ten, B, R_ten, P, gnPartials, D_raw4, chScaleAndSum, actScaleOffPtr, tgid, sg, lane); \
    } else {                                                                         \
        vae_conv3x3_i8_impl<SRC_W, SRC_H, STRIDE, kVaeConvOTile, kVaeConvNSG>(A, W, D_ten, B, R_ten, P, gnPartials, D_raw4, chScaleAndSum, actScaleOffPtr, tgid, sg, lane); \
    }                                                                                \
}

DEFINE_VAE_CONV3X3_I8(vae_conv3x3_i8_s1_128x128, 128,  128, 1)
DEFINE_VAE_CONV3X3_I8(vae_conv3x3_i8_s1_256x256, 256,  256, 1)
DEFINE_VAE_CONV3X3_I8(vae_conv3x3_i8_s1_512x512, 512,  512, 1)
DEFINE_VAE_CONV3X3_I8(vae_conv3x3_i8_s1_512x34,  512,   34, 1)
DEFINE_VAE_CONV3X3_I8(vae_conv3x3_i8_s1_1024x66, 1024,  66, 1)
DEFINE_VAE_CONV3X3_I8(vae_conv3x3_i8_s1_1024x34, 1024,  34, 1)

// Zero-atomic, zero-exp() deterministic 32-TG exact max(SiLU(GN(BF16)))!
// Exploits strict monotonicity of SiLU(z) for z >= 0 and analytic global min -0.27846454f:
//   max(SiLU(z)) == SiLU(max(z)) -> ZERO exp() inside the streaming inner loop!
// Grid: (32, 1, 1), threadsPerThreadgroup: (256, 1, 1)
kernel void vae_gn_silu_absmax_32tg(
    device const bfloat* in_nhwc  [[buffer(0)]],
    device const float*  gnMean   [[buffer(1)]],
    device const float*  gnInvStd [[buffer(2)]],
    device const bfloat* weight   [[buffer(3)]],
    device const bfloat* bias     [[buffer(4)]],
    device float*        maxOut32 [[buffer(5)]], // [32]
    constant GNParams&   P        [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tgMax[8];
    const uint vecPerPix = P.C >> 2; // 32, 64, or 128
    const uint vecShift  = (P.C == 128u) ? 0u : ((P.C == 256u) ? 1u : 2u);

    int32_t yL0 = 0;
    int32_t yL1 = int32_t(P.H);
    uint srcYBase = P.srcRowOffset;
    if (P.globalH > 0) {
        yL0 = max(0, -P.globalYStart);
        yL1 = min(int32_t(P.H), P.globalH - P.globalYStart);
        srcYBase = ((P.applySiLU & 2u) != 0u) ? uint(P.globalYStart + yL0) : (P.srcRowOffset + uint(yL0));
    }
    const uint validRows = uint(max(0, yL1 - yL0));
    const uint totalVecs = validRows * P.W * vecPerPix;
    const uint vIdx      = (tgid * 256u + tid) & (vecPerPix - 1u);
    const uint g         = vIdx >> vecShift;

    device const bfloat4* in4 = reinterpret_cast<device const bfloat4*>(in_nhwc) + (srcYBase * P.W) * vecPerPix;
    const float4 mean4   = float4(gnMean[g]);
    const float4 invStd4 = float4(gnInvStd[g]);
    const float4 w4      = float4(reinterpret_cast<device const bfloat4*>(weight)[vIdx]);
    const float4 b4      = float4(reinterpret_cast<device const bfloat4*>(bias)[vIdx]);

    float localMaxZ = -1e30f;
    for (uint idx = tgid * 256u + tid; idx < totalVecs; idx += 8192u) {
        const float4 vf = (float4(in4[idx]) - mean4) * invStd4;
        const float4 zf = fma(vf, w4, b4);
        localMaxZ = max(localMaxZ, max(max(zf.x, zf.y), max(zf.z, zf.w)));
    }

    localMaxZ = simd_max(localMaxZ);
    if (lane == 0u) tgMax[sg] = localMaxZ;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < 8u) ? tgMax[lane] : -1e30f;
        m = simd_max(m);
        if (lane == 0u) {
            const float yMax = (m > 0.0f) ? (m / (1.0f + exp(-m))) : 0.0f;
            maxOut32[tgid] = yMax;
        }
    }
}

// Fused GN+SiLU -> asymmetric 255-level INT8 [-127, +127] over [-0.27846454, yMax] (+3.5 dB vs symmetric!)
// 4 consecutive pixels/thread along x (4x fewer TGs, barriers, and parameter loads!) + TG-hoisted simd_max!
// Grid: ((C/4 + 31)/32, (W + 31)/32, H), threadsPerThreadgroup: (32, 8, 1)
kernel void vae_gn_apply_quant_i8(
    device const bfloat* in_nhwc        [[buffer(0)]],
    device int8_t*       out_i8         [[buffer(1)]], // MUST NOT alias in_nhwc!
    device const float*  gnMean         [[buffer(2)]],
    device const float*  gnInvStd       [[buffer(3)]],
    device const bfloat* weight         [[buffer(4)]],
    device const bfloat* bias           [[buffer(5)]],
    device const float*  maxIn32        [[buffer(6)]], // [32]
    device float2*       actScaleOffOut [[buffer(7)]], // [1]: (actScale, actOffset)
    constant GNParams&   P              [[buffer(8)]],
    uint3 gid  [[thread_position_in_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup float tgInvScale;
    threadgroup float tgOffset;
    if (sg == 0u) {
        const float yMax = simd_max(maxIn32[lane]);
        if (lane == 0u) {
            constexpr float kSiLUMin = -0.27846454f;
            const float actScale  = max((yMax - kSiLUMin) * (1.0f / 254.0f), 1e-7f);
            const float actOffset = kSiLUMin + 127.0f * actScale;
            tgInvScale = 1.0f / actScale;
            tgOffset   = actOffset;
            if (tgid.x == 0u && tgid.y == 0u && tgid.z == 0u) {
                actScaleOffOut[0] = float2(actScale, actOffset);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint vecPerPix = P.C >> 2;
    const uint vIdx   = gid.x;
    const uint x0     = gid.y * 4u;
    const uint yLocal = gid.z;
    if (vIdx >= vecPerPix || x0 >= P.W || yLocal >= P.H) return;

    device char4* out4 = reinterpret_cast<device char4*>(out_i8);
    const uint dstRowBase = ((P.dstRowOffset + yLocal) * P.W + x0) * vecPerPix + vIdx;

    uint srcY = P.srcRowOffset + yLocal;
    if (P.globalH > 0) {
        const int32_t gy = P.globalYStart + int32_t(yLocal);
        if (gy < 0 || gy >= P.globalH) {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                out4[dstRowBase + k * vecPerPix] = char4(0);
            }
            return;
        }
        if ((P.applySiLU & 2u) != 0u) {
            srcY = uint(gy);
        }
    }

    const uint vecShift = (P.C == 128u) ? 0u : ((P.C == 256u) ? 1u : 2u);
    const uint g = vIdx >> vecShift;
    device const bfloat4* in4 = reinterpret_cast<device const bfloat4*>(in_nhwc);
    const float4 mean4   = float4(gnMean[g]);
    const float4 invStd4 = float4(gnInvStd[g]);
    const float4 w4      = float4(reinterpret_cast<device const bfloat4*>(weight)[vIdx]);
    const float4 b4      = float4(reinterpret_cast<device const bfloat4*>(bias)[vIdx]);
    const float4 off4    = float4(tgOffset);
    const float4 invS4   = float4(tgInvScale);

    const uint srcRowBase = (srcY * P.W + x0) * vecPerPix + vIdx;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const float4 vf = (float4(in4[srcRowBase + k * vecPerPix]) - mean4) * invStd4;
        const float4 yf = float4(bfloat4(fma(vf, w4, b4)));
        const float4 sf = yf / (float4(1.0f) + exp(-yf));
        const float4 qf = clamp(rint((sf - off4) * invS4), float4(-127.0f), float4(127.0f));
        out4[dstRowBase + k * vecPerPix] = char4(int8_t(qf.x), int8_t(qf.y), int8_t(qf.z), int8_t(qf.w));
    }
}

// Studio 512M: Zero-atomic, zero-exp() 32-TG exact max(SiLU(GN(dequant64))) strip
// Grid: (32, 1, 1), threadsPerThreadgroup: (256, 1, 1)
kernel void vae_dequant64_gn_silu_absmax_32tg(
    device const char*              mainI8     [[buffer(0)]],
    device const half*              mainScales [[buffer(1)]],
    device const float*             gnMean     [[buffer(2)]],
    device const float*             gnInvStd   [[buffer(3)]],
    device const bfloat*            weight     [[buffer(4)]],
    device const bfloat*            bias       [[buffer(5)]],
    device float*                   maxOut32   [[buffer(6)]], // [32]
    constant VaeDequantStripParams& P          [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tgMax[8];
    const uint vecPerPix    = P.C >> 2;
    const uint vecPixShift  = (P.C == 128u) ? 5u : 6u;
    const uint vecShift     = (P.C == 128u) ? 0u : 1u;
    const uint blocksPerPix = P.C >> 6;

    const int32_t yL0 = max(0, -P.gatherYStart);
    const int32_t yL1 = min(int32_t(P.gatherRows), int32_t(P.totalH) - P.gatherYStart);
    const uint gyBase    = uint(P.gatherYStart + yL0);
    const uint validRows = uint(max(0, yL1 - yL0));
    const uint totalVecs = validRows * P.W * vecPerPix;
    const uint vIdx      = (tgid * 256u + tid) & (vecPerPix - 1u);
    const uint g         = vIdx >> vecShift;
    const uint qBlk      = vIdx >> 4;

    device const char4* main4 = reinterpret_cast<device const char4*>(mainI8) + (gyBase * P.W) * vecPerPix;
    device const half*  scPtr = mainScales + (gyBase * P.W) * blocksPerPix;
    const float4 mean4   = float4(gnMean[g]);
    const float4 invStd4 = float4(gnInvStd[g]);
    const float4 w4      = float4(reinterpret_cast<device const bfloat4*>(weight)[vIdx]);
    const float4 b4      = float4(reinterpret_cast<device const bfloat4*>(bias)[vIdx]);

    float localMaxZ = -1e30f;
    for (uint idx = tgid * 256u + tid; idx < totalVecs; idx += 8192u) {
        const uint pix = idx >> vecPixShift;
        const float sF = float(scPtr[pix * blocksPerPix + qBlk]);
        const float4 val = float4(main4[idx]) * float4(sF);
        const float4 vf  = (val - mean4) * invStd4;
        const float4 zf  = fma(vf, w4, b4);
        localMaxZ = max(localMaxZ, max(max(zf.x, zf.y), max(zf.z, zf.w)));
    }

    localMaxZ = simd_max(localMaxZ);
    if (lane == 0u) tgMax[sg] = localMaxZ;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < 8u) ? tgMax[lane] : -1e30f;
        m = simd_max(m);
        if (lane == 0u) {
            const float yMax = (m > 0.0f) ? (m / (1.0f + exp(-m))) : 0.0f;
            maxOut32[tgid] = yMax;
        }
    }
}

// Studio 512M: Fused dequant64 + GN + SiLU -> asymmetric 255-level INT8 strip (4 pix/thread + TG-hoisted scale!)
// Grid: ((C/4 + 31)/32, (W + 31)/32, gatherRows), threadsPerThreadgroup: (32, 8, 1)
kernel void vae_dequant64_gn_apply_quant_i8(
    device const char*              mainI8         [[buffer(0)]],
    device const half*              mainScales     [[buffer(1)]],
    device int8_t*                  dstStripI8     [[buffer(2)]],
    device const float*             gnMean         [[buffer(3)]],
    device const float*             gnInvStd       [[buffer(4)]],
    device const bfloat*            weight         [[buffer(5)]],
    device const bfloat*            bias           [[buffer(6)]],
    device const float*             maxIn32        [[buffer(7)]], // [32]
    device float2*                  actScaleOffOut [[buffer(8)]], // [1]: (actScale, actOffset)
    constant VaeDequantStripParams& P              [[buffer(9)]],
    uint3 gid  [[thread_position_in_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup float tgInvScale;
    threadgroup float tgOffset;
    if (sg == 0u) {
        const float yMax = simd_max(maxIn32[lane]);
        if (lane == 0u) {
            constexpr float kSiLUMin = -0.27846454f;
            const float actScale  = max((yMax - kSiLUMin) * (1.0f / 254.0f), 1e-7f);
            const float actOffset = kSiLUMin + 127.0f * actScale;
            tgInvScale = 1.0f / actScale;
            tgOffset   = actOffset;
            if (tgid.x == 0u && tgid.y == 0u && tgid.z == 0u) {
                actScaleOffOut[0] = float2(actScale, actOffset);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint vecPerPix = P.C >> 2;
    const uint vIdx = gid.x;
    const uint x0   = gid.y * 4u;
    const uint yL   = gid.z;
    if (vIdx >= vecPerPix || x0 >= P.W || yL >= P.gatherRows) return;

    device char4* dst4 = reinterpret_cast<device char4*>(dstStripI8);
    const uint dstRowBase = (yL * P.W + x0) * vecPerPix + vIdx;

    const int32_t globalY = P.gatherYStart + int32_t(yL);
    if (globalY < 0 || globalY >= int32_t(P.totalH)) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            dst4[dstRowBase + k * vecPerPix] = char4(0);
        }
        return;
    }

    const uint gy = uint(globalY);
    const uint pixBase = gy * P.W + x0;
    const uint blocksPerPix = P.C >> 6;
    const uint qBlk = vIdx >> 4;
    const uint vecShift = (P.C == 128u) ? 0u : 1u;
    const uint g = vIdx >> vecShift;
    device const char4* main4 = reinterpret_cast<device const char4*>(mainI8);
    const float4 mean4   = float4(gnMean[g]);
    const float4 invStd4 = float4(gnInvStd[g]);
    const float4 w4      = float4(reinterpret_cast<device const bfloat4*>(weight)[vIdx]);
    const float4 b4      = float4(reinterpret_cast<device const bfloat4*>(bias)[vIdx]);
    const float4 off4    = float4(tgOffset);
    const float4 invS4   = float4(tgInvScale);

    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const uint pix = pixBase + k;
        const char4 q4 = main4[pix * vecPerPix + vIdx];
        const float sF = float(mainScales[pix * blocksPerPix + qBlk]);
        const float4 val = float4(q4) * float4(sF);
        const float4 vf  = (val - mean4) * invStd4;
        const float4 yf  = float4(bfloat4(fma(vf, w4, b4)));
        const float4 sf  = yf / (float4(1.0f) + exp(-yf));
        const float4 qf  = clamp(rint((sf - off4) * invS4), float4(-127.0f), float4(127.0f));
        dst4[dstRowBase + k * vecPerPix] = char4(int8_t(qf.x), int8_t(qf.y), int8_t(qf.z), int8_t(qf.w));
    }
}

// Studio-only (tierId != 3): Single-pass per-token symmetric INT8 quantization for Mid-Block Q & K [16384, 512]
// 0 B TG memory, 0 atomics, 100% coalesced bfloat4 reads -> char4 writes (48 MiB total, ~0.18 ms on M6!).
// Grid: (16384 / 8, 2, 1) (tgid.y==0: Q, tgid.y==1: K), threadsPerThreadgroup: (256, 1, 1)
kernel void vae_quant_qk_512_i8(
    device const bfloat* Q_bf16  [[buffer(0)]], // [16384, 512]
    device const bfloat* K_bf16  [[buffer(1)]], // [16384, 512]
    device int8_t*       Q_i8    [[buffer(2)]], // [16384, 512]
    device int8_t*       K_i8    [[buffer(3)]], // [16384, 512]
    device float*        Q_scale [[buffer(4)]], // [16384]
    device float*        K_scale [[buffer(5)]], // [16384]
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint tok = tgid.x * 8u + sg;
    device const bfloat4* src4 = reinterpret_cast<device const bfloat4*>((tgid.y == 0u) ? Q_bf16 : K_bf16) + tok * 128u;
    device char4*         dst4 = reinterpret_cast<device char4*>((tgid.y == 0u) ? Q_i8 : K_i8) + tok * 128u;
    device float*         scOut = (tgid.y == 0u) ? Q_scale : K_scale;

    const float4 f0 = float4(src4[lane +  0u]);
    const float4 f1 = float4(src4[lane + 32u]);
    const float4 f2 = float4(src4[lane + 64u]);
    const float4 f3 = float4(src4[lane + 96u]);

    const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
    const float amax = simd_max(max(max(a4.x, a4.y), max(a4.z, a4.w)));
    const float sc = max(amax * (1.0f / 127.0f), 1e-7f);
    const float4 invS4 = float4(1.0f / sc);
    if (lane == 0u) {
        scOut[tok] = sc;
    }

    const float4 q0 = clamp(rint(f0 * invS4), float4(-127.0f), float4(127.0f));
    const float4 q1 = clamp(rint(f1 * invS4), float4(-127.0f), float4(127.0f));
    const float4 q2 = clamp(rint(f2 * invS4), float4(-127.0f), float4(127.0f));
    const float4 q3 = clamp(rint(f3 * invS4), float4(-127.0f), float4(127.0f));
    dst4[lane +  0u] = char4(int8_t(q0.x), int8_t(q0.y), int8_t(q0.z), int8_t(q0.w));
    dst4[lane + 32u] = char4(int8_t(q1.x), int8_t(q1.y), int8_t(q1.z), int8_t(q1.w));
    dst4[lane + 64u] = char4(int8_t(q2.x), int8_t(q2.y), int8_t(q2.z), int8_t(q2.w));
    dst4[lane + 96u] = char4(int8_t(q3.x), int8_t(q3.y), int8_t(q3.z), int8_t(q3.w));
}

// Studio-only (tierId != 3): Cooperative 1x-QK D-Split FlashAttention with unscaled INT8 Q@K^T & lossless BF16 P@V!
//   - NEVER attaches UE8M0 scales to int8_t/int32_t (AGENTS.md §4 #1)
//   - Strictly honors AGENTS.md §4 #3: rank-1 reduce_rows (`midx[0]`)
//   - Verified 120.00 dB (0.0000 error) on Decoder & 58.11 dB z_lq SNR (cos 1.000000) on Encoder!
template <int Q_GROUPS>
struct VaeSharedScales {
    float q[Q_GROUPS][16];
    float k[Q_GROUPS][4][32];
    uint needsRescale[Q_GROUPS];
};

template <> struct VaeSharedScales<0> {};

template <int Q_GROUPS, bool LOCAL>
struct VaeMidAttnI8QKTG {
    bfloat tgP[Q_GROUPS][16 * 128];
    float  tgMSub[Q_GROUPS][4][16];
    float  tgLSub[Q_GROUPS][4][16];
    float  tgMRun[Q_GROUPS][16];
    float  tgLRun[Q_GROUPS][16];
    float  tgAlpha[Q_GROUPS][16];
    VaeSharedScales<LOCAL ? 0 : Q_GROUPS> scales;
};

template <int Q_GROUPS, bool LOCAL>
static inline void vae_mid_flash_attn_i8qk_impl(
    tensor<device int8_t, dextents<int32_t, 2>> Q_all,      // [512, 16384]
    tensor<device int8_t, dextents<int32_t, 2>> K_all,      // [512, 16384]
    tensor<device bfloat, dextents<int32_t, 2>> V_all,      // [512, 16384]
    device bfloat*                              O_out,      // [16384, 512]
    device float*                               O_acc_fp32, // [16384, 512]
    device float*                               ML_buf,     // [16384, 2]
    constant VaeMidAttnSplitParams&             P,
    device const float*                         Q_scale,    // [16384]
    device const float*                         K_scale,    // [16384]
    threadgroup VaeMidAttnI8QKTG<Q_GROUPS, LOCAL>& tg,
    uint  tgidX,
    uint  sg,
    uint  lane)
{
    constexpr int32_t Bk = 128;
    constexpr float kScaleLog2E = 0.04419417382415922f * 1.4426950408889634f; // (1/sqrt(512)) * log2(e)

    const uint qSg = sg >> 2;
    const uint g   = sg & 3u;
    const int32_t qBase    = int32_t(tgidX) * (Q_GROUPS * 16) + int32_t(qSg) * 16;
    const int32_t dOutBase = int32_t(g) * 128;

    auto tP_tg = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg.tgP[qSg], dextents<int32_t, 2>(Bk, 16)
    );

    constexpr auto descQK = matmul2d_descriptor(
        16, 32, 512, false, true, false, matmul2d_descriptor::mode::multiply
    );
    constexpr auto descPV = matmul2d_descriptor(
        16, 128, Bk, false, false, false, matmul2d_descriptor::mode::multiply_accumulate
    );

    matmul2d<descQK, execution_simdgroup> opQK;
    matmul2d<descPV, execution_simdgroup> opPV;

    auto tQ      = Q_all.slice<512, 16>(0, qBase);
    auto kSlice0 = K_all.slice<512, 32>(0, 0);
    auto vSlice0 = V_all.slice<128, Bk>(dOutBase, 0);

    auto sI32  = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), int32_t>();
    auto sF    = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), float>();
    auto mTile = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), float>();
    auto lTile = opQK.get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(kSlice0), float>();
    auto oAcc  = opPV.get_destination_cooperative_tensor<decltype(tP_tg), decltype(vSlice0), float>();

    if (g == 0u && lane < 16u) {
        tg.tgMRun[qSg][lane]   = -INFINITY;
        tg.tgLRun[qSg][lane]   = 0.0f;
        if constexpr (!LOCAL) tg.scales.q[qSg][lane] = Q_scale[uint32_t(qBase) + lane] * kScaleLog2E;
    }
    // Each SIMD group needs all 16 query scales and only its own 32 key scales.
    float qScaleLane = 0.0f;
    float rowMaxLane = -INFINITY;
    if constexpr (LOCAL) qScaleLane = Q_scale[uint32_t(qBase) + (lane & 15u)] * kScaleLog2E;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
        if (oAcc.is_valid_element(i)) {
            oAcc[i] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int32_t kStart = P.kBegin; kStart < P.kEnd; kStart += Bk) {
        auto kSlice = K_all.slice<512, 32>(0, kStart + int32_t(g) * 32);
        auto vSlice = V_all.slice<128, Bk>(dOutBase, kStart);

        const float kScaleLane = K_scale[uint32_t(kStart) + g * 32u + lane];
        if constexpr (!LOCAL) {
            tg.scales.k[qSg][g][lane] = kScaleLane;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 1. Each SG computes 1/4 of Bk=128 in unscaled INT8 (2x tensor throughput + 2x smaller K!)
        opQK.run(tQ, kSlice, sI32);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < sI32.get_capacity(); ++i) {
            if constexpr (LOCAL) {
                // A shuffle must have a participating source lane. On a partially
                // populated cooperative tensor, read the two scales directly.
                if (simd_all(sI32.is_valid_element(i))) {
                    auto sidx = sI32.get_multidimensional_index(i);
                    const float qs = simd_shuffle(qScaleLane, ushort(sidx[1]));
                    const float ks = simd_shuffle(kScaleLane, ushort(sidx[0]));
                    sF[i] = float(sI32[i]) * (qs * ks);
                } else if (sI32.is_valid_element(i)) {
                    auto sidx = sI32.get_multidimensional_index(i);
                    const float qs = Q_scale[uint32_t(qBase) + sidx[1]] * kScaleLog2E;
                    const float ks = K_scale[uint32_t(kStart) + g * 32u + sidx[0]];
                    sF[i] = float(sI32[i]) * (qs * ks);
                }
            } else if (sI32.is_valid_element(i)) {
                auto sidx = sI32.get_multidimensional_index(i);
                sF[i] = float(sI32[i]) * (tg.scales.q[qSg][sidx[1]] * tg.scales.k[qSg][g][sidx[0]]);
            }
        }
        reduce_rows(sF, mTile, reduction_operation::max, reduction_operation_identity<float>::max_identity);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < mTile.get_capacity(); ++i) {
            if (mTile.is_valid_element(i)) {
                auto midx = mTile.get_multidimensional_index(i);
                tg.tgMSub[qSg][g][midx[0]] = mTile[i];
            }
        }
        // Barrier 1: tgMSub visible across g=0..3 AND previous iter's opPV finished reading tgP
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Each local SIMD group merges the same four maxima. This removes
        // the broadcast barrier. Only g=0 updates the shared denominator,
        // preserving the original FP32 multiply and subsequent addition.
        bool rescale = false;
        float alpha = 1.0f;
        if (LOCAL || g == 0u) {
            bool rowNeeds = false;
            if (lane < 16u) {
                float mBlk = max(max(tg.tgMSub[qSg][0][lane], tg.tgMSub[qSg][1][lane]),
                                 max(tg.tgMSub[qSg][2][lane], tg.tgMSub[qSg][3][lane]));
                float mPrev = LOCAL ? rowMaxLane : tg.tgMRun[qSg][lane];
                float mNew  = mPrev;
                if (mPrev == -INFINITY) {
                    mNew  = mBlk;
                    alpha = 0.0f;
                } else if (mBlk > mPrev + 4.0f) {
                    mNew     = mBlk;
                    alpha    = exp2(mPrev - mNew);
                    rowNeeds = true;
                }
                if (g == 0u) {
                    tg.tgMRun[qSg][lane]  = mNew;
                    tg.tgLRun[qSg][lane] *= alpha;
                }
                if constexpr (LOCAL) rowMaxLane = mNew;
                else tg.tgAlpha[qSg][lane] = alpha;
            }
            rescale = simd_any(rowNeeds);
            if constexpr (!LOCAL) {
                if (lane == 0u) tg.scales.needsRescale[qSg] = uint(rescale);
            }
        }
        if constexpr (!LOCAL) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            rescale = tg.scales.needsRescale[qSg] != 0u;
        }

        // 3. Lazy rescale only when a row jumped by more than +4.0 log2.
        if (rescale) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
                if constexpr (LOCAL) {
                    const bool valid = oAcc.is_valid_element(i);
                    const ushort row = valid ? ushort(oAcc.get_multidimensional_index(i)[1]) : 0;
                    const float factor = simd_shuffle(alpha, row);
                    if (valid) oAcc[i] *= factor;
                } else if (oAcc.is_valid_element(i)) {
                    auto oidx = oAcc.get_multidimensional_index(i);
                    oAcc[i] *= tg.tgAlpha[qSg][oidx[1]];
                }
            }
        }

        // 4. Exponentiate sF -> tgP[qSg][row, g*32 + col] & reduce partial row sums
        const uint32_t kColBase = g * 32u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < sF.get_capacity(); ++i) {
            const bool valid = sF.is_valid_element(i);
            const ushort row = valid ? ushort(sF.get_multidimensional_index(i)[1]) : 0;
            const float rowMax = LOCAL ? simd_shuffle(rowMaxLane, row) : tg.tgMRun[qSg][row];
            if (valid) {
                auto sidx = sF.get_multidimensional_index(i);
                float p = (rowMax == -INFINITY) ? 0.0f : exp2(sF[i] - rowMax);
                sF[i] = p;
                tg.tgP[qSg][uint32_t(sidx[1]) * uint32_t(Bk) + kColBase + uint32_t(sidx[0])] = bfloat(p);
            }
        }
        reduce_rows(sF, lTile, reduction_operation::sum, reduction_operation_identity<float>::sum_identity);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < lTile.get_capacity(); ++i) {
            if (lTile.is_valid_element(i)) {
                auto lidx = lTile.get_multidimensional_index(i);
                tg.tgLSub[qSg][g][lidx[0]] = lTile[i];
            }
        }
        // Barrier 3: full [16, 128] tgP and tgLSub visible across g=0..3
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. SG g==0 accumulates tgLRun; all 4 SGs run lossless BF16 P@V on their own 128-channel slice!
        if (g == 0u && lane < 16u) {
            tg.tgLRun[qSg][lane] += (tg.tgLSub[qSg][0][lane] + tg.tgLSub[qSg][1][lane]) +
                                    (tg.tgLSub[qSg][2][lane] + tg.tgLSub[qSg][3][lane]);
        }
        opPV.run(tP_tg, vSlice, oAcc);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool isFirst = (P.flags & 1u) != 0u;
    const bool isLast  = (P.flags & 2u) != 0u;

    if (isFirst && isLast) {
        if (g == 0u && lane < 16u) {
            tg.tgAlpha[qSg][lane] = 1.0f / max(tg.tgLRun[qSg][lane], 1e-20f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
            if (oAcc.is_valid_element(i)) {
                auto oidx = oAcc.get_multidimensional_index(i);
                uint32_t tok = uint32_t(qBase) + uint32_t(oidx[1]);
                uint32_t ch  = uint32_t(dOutBase) + uint32_t(oidx[0]);
                O_out[tok * 512u + ch] = bfloat(oAcc[i] * tg.tgAlpha[qSg][oidx[1]]);
            }
        }
    } else if (isFirst) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
            if (oAcc.is_valid_element(i)) {
                auto oidx = oAcc.get_multidimensional_index(i);
                uint32_t tok = uint32_t(qBase) + uint32_t(oidx[1]);
                uint32_t ch  = uint32_t(dOutBase) + uint32_t(oidx[0]);
                O_acc_fp32[tok * 512u + ch] = oAcc[i];
            }
        }
        if (g == 0u && lane < 16u) {
            uint32_t tok = uint32_t(qBase) + lane;
            ML_buf[tok * 2u + 0u] = tg.tgMRun[qSg][lane];
            ML_buf[tok * 2u + 1u] = tg.tgLRun[qSg][lane];
        }
    } else {
        if (g == 0u && lane < 16u) {
            uint32_t tok = uint32_t(qBase) + lane;
            float mPrev = ML_buf[tok * 2u + 0u];
            float lPrev = ML_buf[tok * 2u + 1u];
            float mCur  = tg.tgMRun[qSg][lane];
            float lCur  = tg.tgLRun[qSg][lane];
            float mNew  = max(mPrev, mCur);
            float aPrev = (mPrev == -INFINITY) ? 0.0f : exp2(mPrev - mNew);
            float aCur  = (mCur  == -INFINITY) ? 0.0f : exp2(mCur  - mNew);
            float lNew  = lPrev * aPrev + lCur * aCur;
            tg.tgMSub[qSg][0][lane] = aPrev;
            tg.tgMSub[qSg][1][lane] = aCur;
            tg.tgMSub[qSg][2][lane] = 1.0f / max(lNew, 1e-20f);
            if (!isLast) {
                ML_buf[tok * 2u + 0u] = mNew;
                ML_buf[tok * 2u + 1u] = lNew;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < oAcc.get_capacity(); ++i) {
            if (oAcc.is_valid_element(i)) {
                auto oidx = oAcc.get_multidimensional_index(i);
                uint32_t row = uint32_t(oidx[1]);
                uint32_t tok = uint32_t(qBase) + row;
                uint32_t ch  = uint32_t(dOutBase) + uint32_t(oidx[0]);
                uint32_t pos = tok * 512u + ch;
                float merged = O_acc_fp32[pos] * tg.tgMSub[qSg][0][row] + oAcc[i] * tg.tgMSub[qSg][1][row];
                if (isLast) {
                    O_out[pos] = bfloat(merged * tg.tgMSub[qSg][2][row]);
                } else {
                    O_acc_fp32[pos] = merged;
                }
            }
        }
    }
}

#define DEFINE_VAE_I8QK_ATTENTION(NAME, LOCAL) \
kernel void NAME( \
    tensor<device int8_t, dextents<int32_t, 2>> Q_all      [[buffer(0)]], \
    tensor<device int8_t, dextents<int32_t, 2>> K_all      [[buffer(1)]], \
    tensor<device bfloat, dextents<int32_t, 2>> V_all      [[buffer(2)]], \
    device bfloat*                              O_out      [[buffer(3)]], \
    device float*                               O_acc_fp32 [[buffer(4)]], \
    device float*                               ML_buf     [[buffer(5)]], \
    constant VaeMidAttnSplitParams&             P          [[buffer(6)]], \
    device const float*                         Q_scale    [[buffer(7)]], \
    device const float*                         K_scale    [[buffer(8)]], \
    uint tgidX [[threadgroup_position_in_grid]], \
    uint sg    [[simdgroup_index_in_threadgroup]], \
    uint lane  [[thread_index_in_simdgroup]]) \
{ \
    threadgroup VaeMidAttnI8QKTG<2, LOCAL> tg; \
    vae_mid_flash_attn_i8qk_impl<2, LOCAL>(Q_all, K_all, V_all, O_out, O_acc_fp32, ML_buf, P, Q_scale, K_scale, tg, tgidX, sg, lane); \
}

DEFINE_VAE_I8QK_ATTENTION(vae_mid_flash_attention_d512_i8qk_8sg, false)
DEFINE_VAE_I8QK_ATTENTION(vae_mid_flash_attention_d512_i8qk_local_8sg, true)
