#include <metal_stdlib>

using namespace metal;

// ============================================================================
// Upcello K7: Tiling, Keys Bicubic (a = -0.75, align_corners = false),
//             Boundary-Aware Periodic Hann Blending & Row-Streaming FP32 Ring
// ============================================================================
// Matches upstream `kandinsky-image-sr` (`tiling.py`) and PyTorch
// `F.interpolate(..., mode="bicubic", align_corners=False).clamp(0, 1)`.

inline float keys_cubic_weight(float d) {
    constexpr float A = -0.75f;
    float x = fabs(d);
    if (x < 1.0f) {
        return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
    } else if (x < 2.0f) {
        return (((A * x - 5.0f * A) * x) + 8.0f * A) * x - 4.0f * A;
    }
    return 0.0f;
}

// ----------------------------------------------------------------------------
// K7a: Keys Bicubic (a = -0.75, align_corners = false) LQ Crop [lqH, lqW, 3]
//      -> HR Tile NCHW [3, dstH, dstW] clamped to [0, 1] (directly into bufRgbShared!)
// ----------------------------------------------------------------------------
struct TilingBicubicParams {
    uint32_t srcW;
    uint32_t srcH;
    uint32_t dstW;
    uint32_t dstH;
    uint32_t channels; // 1..4 (3 for RGB tile)
    uint32_t clamp01;  // 1 = clamp to [0, 1]
    uint32_t reserved0;
    uint32_t reserved1;
};

kernel void tiling_bicubic_tile_hwc_to_nchw(
    device const float*           srcHWC  [[buffer(0)]], // [srcH, srcW, 3] FP32
    device float*                 dstNCHW [[buffer(1)]], // [3, dstH, dstW] FP32
    constant TilingBicubicParams& P       [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])               // (x in 0..dstW-1, y in 0..dstH-1)
{
    if (gid.x >= P.dstW || gid.y >= P.dstH) return;
    const uint hw = P.dstW * P.dstH;
    const uint pix = gid.y * P.dstW + gid.x;

    // Exact 1x identity fast-path (avoids unnecessary 4x4 tap sampling when scale == 1)
    if (P.srcW == P.dstW && P.srcH == P.dstH) {
        const uint srcIdx = pix * 3u;
        float r = srcHWC[srcIdx + 0u];
        float g = srcHWC[srcIdx + 1u];
        float b = srcHWC[srcIdx + 2u];
        if (P.clamp01 != 0u) {
            r = clamp(r, 0.0f, 1.0f);
            g = clamp(g, 0.0f, 1.0f);
            b = clamp(b, 0.0f, 1.0f);
        }
        dstNCHW[0u * hw + pix] = r;
        dstNCHW[1u * hw + pix] = g;
        dstNCHW[2u * hw + pix] = b;
        return;
    }

    const float scaleX = float(P.srcW) / float(P.dstW);
    const float scaleY = float(P.srcH) / float(P.dstH);
    const float sx = (float(gid.x) + 0.5f) * scaleX - 0.5f;
    const float sy = (float(gid.y) + 0.5f) * scaleY - 0.5f;

    const int ix = int(floor(sx));
    const int iy = int(floor(sy));
    const float fx = sx - float(ix);
    const float fy = sy - float(iy);

    float wx[4];
    float wy[4];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        wx[i] = keys_cubic_weight(fx - float(i - 1));
        wy[i] = keys_cubic_weight(fy - float(i - 1));
    }

    const int maxX = int(P.srcW) - 1;
    const int maxY = int(P.srcH) - 1;

    float accR = 0.0f;
    float accG = 0.0f;
    float accB = 0.0f;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const uint py = uint(clamp(iy + (j - 1), 0, maxY));
        const float wj = wy[j];
        float rowR = 0.0f, rowG = 0.0f, rowB = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const uint px = uint(clamp(ix + (i - 1), 0, maxX));
            const uint idx = (py * P.srcW + px) * 3u;
            const float wi = wx[i];
            rowR += wi * srcHWC[idx + 0u];
            rowG += wi * srcHWC[idx + 1u];
            rowB += wi * srcHWC[idx + 2u];
        }
        accR += wj * rowR;
        accG += wj * rowG;
        accB += wj * rowB;
    }

    if (P.clamp01 != 0u) {
        accR = clamp(accR, 0.0f, 1.0f);
        accG = clamp(accG, 0.0f, 1.0f);
        accB = clamp(accB, 0.0f, 1.0f);
    }
    dstNCHW[0u * hw + pix] = accR;
    dstNCHW[1u * hw + pix] = accG;
    dstNCHW[2u * hw + pix] = accB;
}

// ----------------------------------------------------------------------------
// K7b: Generic Keys Bicubic Resize [srcH, srcW, C] -> [dstH, dstW, C] (C in 1..4)
//      Used for oversized input cap downscaling, alpha channel, and HDR Gain Maps!
// ----------------------------------------------------------------------------
kernel void tiling_bicubic_resize_hwc(
    device const float*           srcHWC [[buffer(0)]],
    device float*                 dstHWC [[buffer(1)]],
    constant TilingBicubicParams& P      [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= P.dstW || gid.y >= P.dstH) return;
    const uint C = P.channels;

    const float scaleX = float(P.srcW) / float(P.dstW);
    const float scaleY = float(P.srcH) / float(P.dstH);
    const float sx = (float(gid.x) + 0.5f) * scaleX - 0.5f;
    const float sy = (float(gid.y) + 0.5f) * scaleY - 0.5f;

    const int maxX = int(P.srcW) - 1;
    const int maxY = int(P.srcH) - 1;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (scaleX <= 1.0f && scaleY <= 1.0f) {
        // Fast exact 4x4 Keys Bicubic upsampling / 1:1 path
        const int ix = int(floor(sx));
        const int iy = int(floor(sy));
        const float fx = sx - float(ix);
        const float fy = sy - float(iy);

        float wx[4];
        float wy[4];
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            wx[i] = keys_cubic_weight(fx - float(i - 1));
            wy[i] = keys_cubic_weight(fy - float(i - 1));
        }

        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const ulong py = ulong(clamp(iy + (j - 1), 0, maxY));
            const float wj = wy[j];
            float row[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const ulong px = ulong(clamp(ix + (i - 1), 0, maxX));
                const ulong idx = (py * ulong(P.srcW) + px) * ulong(C);
                const float wi = wx[i];
                for (uint c = 0; c < C; ++c) {
                    row[c] += wi * srcHWC[idx + ulong(c)];
                }
            }
            for (uint c = 0; c < C; ++c) {
                acc[c] += wj * row[c];
            }
        }
    } else {
        // Anti-aliased widened Keys Bicubic filter when downscaling oversized (> 8192 px) inputs
        const float supX = max(1.0f, scaleX);
        const float supY = max(1.0f, scaleY);
        const float invSupX = 1.0f / supX;
        const float invSupY = 1.0f / supY;
        const int xMin = int(ceil(sx - 2.0f * supX));
        const int xMax = int(floor(sx + 2.0f * supX));
        const int yMin = int(ceil(sy - 2.0f * supY));
        const int yMax = int(floor(sy + 2.0f * supY));

        float wSumY = 0.0f;
        for (int syi = yMin; syi <= yMax; ++syi) {
            const float wj = keys_cubic_weight((float(syi) - sy) * invSupY);
            if (wj == 0.0f) continue;
            const ulong py = ulong(clamp(syi, 0, maxY));
            float row[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float wSumX = 0.0f;
            for (int sxi = xMin; sxi <= xMax; ++sxi) {
                const float wi = keys_cubic_weight((float(sxi) - sx) * invSupX);
                if (wi == 0.0f) continue;
                const ulong px = ulong(clamp(sxi, 0, maxX));
                const ulong idx = (py * ulong(P.srcW) + px) * ulong(C);
                for (uint c = 0; c < C; ++c) {
                    row[c] += wi * srcHWC[idx + ulong(c)];
                }
                wSumX += wi;
            }
            const float invWX = (fabs(wSumX) > 1e-6f) ? (1.0f / wSumX) : 0.0f;
            for (uint c = 0; c < C; ++c) {
                acc[c] += wj * (row[c] * invWX);
            }
            wSumY += wj;
        }
        const float invWY = (fabs(wSumY) > 1e-6f) ? (1.0f / wSumY) : 0.0f;
        for (uint c = 0; c < C; ++c) {
            acc[c] *= invWY;
        }
    }

    const ulong dstIdx = (ulong(gid.y) * ulong(P.dstW) + ulong(gid.x)) * ulong(C);
    for (uint c = 0; c < C; ++c) {
        float v = acc[c];
        if (P.clamp01 != 0u) v = clamp(v, 0.0f, 1.0f);
        dstHWC[dstIdx + ulong(c)] = v;
    }
}

// ----------------------------------------------------------------------------
// K7c: Boundary-Aware Periodic Hann Overlap-Add into Row-Streaming FP32 Ring
//      Ring layout: [1024, outW, 4] FP32 (accR, accG, accB, accW), <= 128 MiB at 8K!
//      Matches `tiling.py:29-49` periodic Hann (denominator 1024, outer halves = 1.0).
// ----------------------------------------------------------------------------
struct TilingHannParams {
    uint32_t outW;
    uint32_t outH;
    uint32_t hrOriginX;
    uint32_t hrOriginY;
    uint32_t clampTop;
    uint32_t clampBottom;
    uint32_t clampLeft;
    uint32_t clampRight;
};

kernel void tiling_accumulate_hann_tile(
    device const float*        tileNCHW [[buffer(0)]], // [3, 1024, 1024] FP32
    device float4*             ringRGBA [[buffer(1)]], // [1024, outW] float4
    constant TilingHannParams& P        [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])             // (lx in 0..1023, ly in 0..1023)
{
    if (gid.x >= 1024u || gid.y >= 1024u) return;
    const uint gx = P.hrOriginX + gid.x;
    const uint gy = P.hrOriginY + gid.y;
    if (gx >= P.outW || gy >= P.outH) return;

    constexpr float kTwoPiOver1024 = 6.2831853071795864769f / 1024.0f;
    float wy = 0.5f - 0.5f * cos(kTwoPiOver1024 * float(gid.y));
    float wx = 0.5f - 0.5f * cos(kTwoPiOver1024 * float(gid.x));
    if (P.clampTop != 0u && gid.y < 512u)     wy = 1.0f;
    if (P.clampBottom != 0u && gid.y >= 512u) wy = 1.0f;
    if (P.clampLeft != 0u && gid.x < 512u)    wx = 1.0f;
    if (P.clampRight != 0u && gid.x >= 512u)  wx = 1.0f;
    const float w = wy * wx;

    const uint pix = gid.y * 1024u + gid.x;
    constexpr uint kTileHW = 1024u * 1024u;
    const float r = tileNCHW[0u * kTileHW + pix];
    const float g = tileNCHW[1u * kTileHW + pix];
    const float b = tileNCHW[2u * kTileHW + pix];

    const uint ringRow = gy & 1023u;
    const uint rIdx = ringRow * P.outW + gx;
    float4 cur = ringRGBA[rIdx];
    cur.x += r * w;
    cur.y += g * w;
    cur.z += b * w;
    cur.w += w;
    ringRGBA[rIdx] = cur;
}

// ----------------------------------------------------------------------------
// K7d: Finalize Completed Global Rows [startY .. startY + rowCount) from Ring
//      into [rowCount, outW, 3] FP32 HWC AND Clear Ring Rows Back to Zero!
// ----------------------------------------------------------------------------
struct TilingFinalizeParams {
    uint32_t outW;
    uint32_t startY;
    uint32_t rowCount;
    uint32_t reserved;
};

kernel void tiling_finalize_and_clear_rows(
    device float4*                 ringRGBA   [[buffer(0)]], // [1024, outW] float4
    device float*                  outStrip   [[buffer(1)]], // [rowCount, outW, 3] FP32
    constant TilingFinalizeParams& P          [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])                   // (x in 0..outW-1, localY in 0..rowCount-1)
{
    if (gid.x >= P.outW || gid.y >= P.rowCount) return;
    const uint gy = P.startY + gid.y;
    const uint ringRow = gy & 1023u;
    const uint rIdx = ringRow * P.outW + gid.x;

    const float4 acc = ringRGBA[rIdx];
    const float invW = (acc.w > 1e-6f) ? (1.0f / acc.w) : 0.0f;

    const uint dstIdx = (gid.y * P.outW + gid.x) * 3u;
    outStrip[dstIdx + 0u] = clamp(acc.x * invW, 0.0f, 1.0f);
    outStrip[dstIdx + 1u] = clamp(acc.y * invW, 0.0f, 1.0f);
    outStrip[dstIdx + 2u] = clamp(acc.z * invW, 0.0f, 1.0f);

    // Clear ring slot immediately so next tile row reuses this modulo slot cleanly!
    ringRGBA[rIdx] = float4(0.0f);
}

// ----------------------------------------------------------------------------
// K7e: Zero-Initialize Ring Buffer on GPU (fast private-memory clear)
// ----------------------------------------------------------------------------
kernel void tiling_clear_ring(
    device float4* ringRGBA [[buffer(0)]],
    constant uint32_t& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= count) return;
    ringRGBA[gid] = float4(0.0f);
}

// ----------------------------------------------------------------------------
// K7f: GPU Row-Streaming Packed Finalize (`RGB8` / `RGBA8` / `RGB16` / `RGBA16`)
//      Eliminates full-frame FP32 `outRGB` allocation (`-192 MiB` 4K / `-768 MiB` 8K)
//      and offloads float -> uint8/uint16 quantization + big-endian packing to GPU!
// ----------------------------------------------------------------------------
struct TilingFinalizePackedParams {
    uint32_t outW;
    uint32_t startY;
    uint32_t rowCount;
    uint32_t channels;         // 3 (packed RGB) or 4 (packed RGBA)
    uint32_t hasAlpha;         // 0 = alpha 1.0, 1 = sample alphaStrip[localY * outW + x]
    uint32_t premultiplyAlpha; // 0 = straight (PNG), 1 = premultiplied (CGImage)
    uint32_t bigEndian16;      // 0 = native LE uint16 (CGImage), 1 = PNG big-endian byte pairs
    uint32_t srcTileStride;    // 1024 for single-tile NCHW source (unused by ring kernels)
};

inline float tiling_sanitize_unit(float v) {
    return isfinite(v) ? clamp(v, 0.0f, 1.0f) : 0.0f;
}

inline uint8_t tiling_quantize_u8(float v) {
    return static_cast<uint8_t>(clamp(round(v * 255.0f), 0.0f, 255.0f));
}

inline uint16_t tiling_quantize_u16(float v) {
    return static_cast<uint16_t>(clamp(round(v * 65535.0f), 0.0f, 65535.0f));
}

inline void tiling_store_u16_bytes(device uint8_t* dst, uint16_t v, bool bigEndian) {
    if (bigEndian) {
        dst[0] = static_cast<uint8_t>(v >> 8u);
        dst[1] = static_cast<uint8_t>(v & 0xFFu);
    } else {
        dst[0] = static_cast<uint8_t>(v & 0xFFu);
        dst[1] = static_cast<uint8_t>(v >> 8u);
    }
}

kernel void tiling_finalize_rows_to_rgba8(
    device float4*                       ringRGBA   [[buffer(0)]],
    device uint8_t*                      outStrip   [[buffer(1)]],
    constant TilingFinalizePackedParams& P          [[buffer(2)]],
    device const float*                  alphaStrip [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= P.outW || gid.y >= P.rowCount) return;
    const uint gy = P.startY + gid.y;
    const uint ringRow = gy & 1023u;
    const uint rIdx = ringRow * P.outW + gid.x;

    const float4 acc = ringRGBA[rIdx];
    const float invW = (acc.w > 1e-6f) ? (1.0f / acc.w) : 0.0f;
    float r = tiling_sanitize_unit(acc.x * invW);
    float g = tiling_sanitize_unit(acc.y * invW);
    float b = tiling_sanitize_unit(acc.z * invW);
    ringRGBA[rIdx] = float4(0.0f);

    const uint pix = gid.y * P.outW + gid.x;
    float a = 1.0f;
    if (P.hasAlpha != 0u) {
        a = tiling_sanitize_unit(alphaStrip[pix]);
        if (P.premultiplyAlpha != 0u) {
            r *= a;
            g *= a;
            b *= a;
        }
    }

    const uint stride = (P.channels == 4u) ? 4u : 3u;
    const uint dstOff = pix * stride;
    outStrip[dstOff + 0u] = tiling_quantize_u8(r);
    outStrip[dstOff + 1u] = tiling_quantize_u8(g);
    outStrip[dstOff + 2u] = tiling_quantize_u8(b);
    if (stride == 4u) {
        outStrip[dstOff + 3u] = tiling_quantize_u8(a);
    }
}

kernel void tiling_finalize_rows_to_rgba16(
    device float4*                       ringRGBA   [[buffer(0)]],
    device uint8_t*                      outStrip   [[buffer(1)]],
    constant TilingFinalizePackedParams& P          [[buffer(2)]],
    device const float*                  alphaStrip [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= P.outW || gid.y >= P.rowCount) return;
    const uint gy = P.startY + gid.y;
    const uint ringRow = gy & 1023u;
    const uint rIdx = ringRow * P.outW + gid.x;

    const float4 acc = ringRGBA[rIdx];
    const float invW = (acc.w > 1e-6f) ? (1.0f / acc.w) : 0.0f;
    float r = tiling_sanitize_unit(acc.x * invW);
    float g = tiling_sanitize_unit(acc.y * invW);
    float b = tiling_sanitize_unit(acc.z * invW);
    ringRGBA[rIdx] = float4(0.0f);

    const uint pix = gid.y * P.outW + gid.x;
    float a = 1.0f;
    if (P.hasAlpha != 0u) {
        a = tiling_sanitize_unit(alphaStrip[pix]);
        if (P.premultiplyAlpha != 0u) {
            r *= a;
            g *= a;
            b *= a;
        }
    }

    const uint strideBytes = (P.channels == 4u) ? 8u : 6u;
    const uint dstOff = pix * strideBytes;
    const bool be = (P.bigEndian16 != 0u);
    tiling_store_u16_bytes(outStrip + dstOff + 0u, tiling_quantize_u16(r), be);
    tiling_store_u16_bytes(outStrip + dstOff + 2u, tiling_quantize_u16(g), be);
    tiling_store_u16_bytes(outStrip + dstOff + 4u, tiling_quantize_u16(b), be);
    if (strideBytes == 8u) {
        tiling_store_u16_bytes(outStrip + dstOff + 6u, tiling_quantize_u16(a), be);
    }
}

kernel void tiling_tile_nchw_to_rgba8(
    device const float*                  tileNCHW   [[buffer(0)]],
    device uint8_t*                      outStrip   [[buffer(1)]],
    constant TilingFinalizePackedParams& P          [[buffer(2)]],
    device const float*                  alphaStrip [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= P.outW || gid.y >= P.rowCount) return;
    const uint tileStride = P.srcTileStride;
    const uint tileHW = tileStride * tileStride;
    const uint srcPix = (P.startY + gid.y) * tileStride + gid.x;

    float r = tiling_sanitize_unit(tileNCHW[0u * tileHW + srcPix]);
    float g = tiling_sanitize_unit(tileNCHW[1u * tileHW + srcPix]);
    float b = tiling_sanitize_unit(tileNCHW[2u * tileHW + srcPix]);

    const uint pix = gid.y * P.outW + gid.x;
    float a = 1.0f;
    if (P.hasAlpha != 0u) {
        a = tiling_sanitize_unit(alphaStrip[pix]);
        if (P.premultiplyAlpha != 0u) {
            r *= a;
            g *= a;
            b *= a;
        }
    }

    const uint stride = (P.channels == 4u) ? 4u : 3u;
    const uint dstOff = pix * stride;
    outStrip[dstOff + 0u] = tiling_quantize_u8(r);
    outStrip[dstOff + 1u] = tiling_quantize_u8(g);
    outStrip[dstOff + 2u] = tiling_quantize_u8(b);
    if (stride == 4u) {
        outStrip[dstOff + 3u] = tiling_quantize_u8(a);
    }
}

kernel void tiling_tile_nchw_to_rgba16(
    device const float*                  tileNCHW   [[buffer(0)]],
    device uint8_t*                      outStrip   [[buffer(1)]],
    constant TilingFinalizePackedParams& P          [[buffer(2)]],
    device const float*                  alphaStrip [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= P.outW || gid.y >= P.rowCount) return;
    const uint tileStride = P.srcTileStride;
    const uint tileHW = tileStride * tileStride;
    const uint srcPix = (P.startY + gid.y) * tileStride + gid.x;

    float r = tiling_sanitize_unit(tileNCHW[0u * tileHW + srcPix]);
    float g = tiling_sanitize_unit(tileNCHW[1u * tileHW + srcPix]);
    float b = tiling_sanitize_unit(tileNCHW[2u * tileHW + srcPix]);

    const uint pix = gid.y * P.outW + gid.x;
    float a = 1.0f;
    if (P.hasAlpha != 0u) {
        a = tiling_sanitize_unit(alphaStrip[pix]);
        if (P.premultiplyAlpha != 0u) {
            r *= a;
            g *= a;
            b *= a;
        }
    }

    const uint strideBytes = (P.channels == 4u) ? 8u : 6u;
    const uint dstOff = pix * strideBytes;
    const bool be = (P.bigEndian16 != 0u);
    tiling_store_u16_bytes(outStrip + dstOff + 0u, tiling_quantize_u16(r), be);
    tiling_store_u16_bytes(outStrip + dstOff + 2u, tiling_quantize_u16(g), be);
    tiling_store_u16_bytes(outStrip + dstOff + 4u, tiling_quantize_u16(b), be);
    if (strideBytes == 8u) {
        tiling_store_u16_bytes(outStrip + dstOff + 6u, tiling_quantize_u16(a), be);
    }
}
