#import "UpcelloMetal4EngineInternal.h"

#if !TARGET_OS_SIMULATOR

using namespace upcello;

namespace {

std::vector<uint32_t> computeTilePositions(uint32_t length, uint32_t tileSize, uint32_t stride) {
    if (length <= tileSize) {
        return {0u};
    }
    const uint32_t safeStride = std::max<uint32_t>(1u, stride);
    std::vector<uint32_t> positions;
    uint32_t cursor = 0u;
    while (cursor < length - tileSize) {
        positions.push_back(cursor);
        cursor += safeStride;
    }
    if (positions.empty() || positions.back() + tileSize < length) {
        positions.push_back(length - tileSize);
    }
    return positions;
}

template <typename T>
uint64_t pushTilingParam(UpcelloMetal4EngineOpaque *eng, const T &val) {
    static_assert(sizeof(T) <= 256u, "Tiling param struct exceeds 256-byte slot");
    uint64_t off = eng->vaeParamCursor;
    if (off + 256u > eng->bufVAEParams.length) {
        __builtin_trap();
    }
    eng->vaeParamCursor += 256u;
    std::memcpy(static_cast<uint8_t *>(eng->bufVAEParams.contents) + off, &val, sizeof(T));
    return eng->bufVAEParams.gpuAddress + off;
}

} // namespace

namespace upcello {

void collectTilingPSOs(
    UpcelloMetal4EngineOpaque *eng,
    id<MTLLibrary> tilingLib,
    std::vector<PSOBatchItem> &outBatch
) {
    auto add = [&](NSString *fnName, __strong id<MTLComputePipelineState> *slot) {
        outBatch.push_back(PSOBatchItem{tilingLib, fnName, 0, true, slot});
    };

    add(@"tiling_bicubic_tile_hwc_to_nchw", &eng->psoTilingBicubicTile);
    add(@"tiling_bicubic_resize_hwc",       &eng->psoTilingBicubicResize);
    add(@"tiling_accumulate_hann_tile",     &eng->psoTilingAccumHann);
    add(@"tiling_finalize_and_clear_rows",  &eng->psoTilingFinalizeRows);
    add(@"tiling_clear_ring",               &eng->psoTilingClearRing);
}

} // namespace upcello

bool upcello_engine_bicubic_resize_hwc(
    UpcelloEngineRef engine,
    const float *srcHWC,
    uint32_t srcWidth,
    uint32_t srcHeight,
    uint32_t channels,
    uint32_t dstWidth,
    uint32_t dstHeight,
    bool clamp01,
    float *dstHWC,
    char errorMessageOut[512]
) {
    if (errorMessageOut) errorMessageOut[0] = '\0';
    if (!engine || !engine->hasTiling || !srcHWC || !dstHWC) {
        copyErr(errorMessageOut, @"Engine tiling kernels not initialized or null buffer.");
        return false;
    }
    if (engine->poisonedByTimeout) {
        copyErr(errorMessageOut, @"Metal 4.1 engine was retired after a GPU timeout; reload the model.");
        return false;
    }
    if (srcWidth == 0 || srcHeight == 0 || dstWidth == 0 || dstHeight == 0 || channels < 1 || channels > 4 ||
        srcWidth > 32768u || srcHeight > 32768u || dstWidth > 32768u || dstHeight > 32768u) {
        copyErr(errorMessageOut, @"Invalid dimensions or channel count (must be 1..4, <= 32768 px) for bicubic resize.");
        return false;
    }

    @autoreleasepool {
        const NSUInteger srcBytes = static_cast<NSUInteger>(srcWidth) * srcHeight * channels * sizeof(float);
        const NSUInteger dstBytes = static_cast<NSUInteger>(dstWidth) * dstHeight * channels * sizeof(float);
        id<MTLBuffer> srcBuf = [engine->device newBufferWithBytes:srcHWC length:srcBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> dstBuf = [engine->device newBufferWithLength:dstBytes options:MTLResourceStorageModeShared];
        if (!srcBuf || !dstBuf) {
            copyErr(errorMessageOut, @"Failed allocating shared buffers for GPU bicubic resize.");
            return false;
        }

        NSError *err = nil;
        MTLResidencySetDescriptor *rd = [[MTLResidencySetDescriptor alloc] init];
        rd.initialCapacity = 2;
        id<MTLResidencySet> tmpRS = [engine->device newResidencySetWithDescriptor:rd error:&err];
        if (!tmpRS) {
            copyErr(errorMessageOut, [NSString stringWithFormat:@"Bicubic residency set failed: %@", err.localizedDescription]);
            return false;
        }
        [tmpRS addAllocation:srcBuf];
        [tmpRS addAllocation:dstBuf];
        [tmpRS commit];

        engine->vaeParamCursor = 0u;
        TilingBicubicParams p{srcWidth, srcHeight, dstWidth, dstHeight, channels, clamp01 ? 1u : 0u, 0u, 0u};
        const uint64_t pGPU = pushTilingParam(engine, p);

        [engine->allocator reset];
        [engine->cmdBuf beginCommandBufferWithAllocator:engine->allocator];
        [engine->cmdBuf useResidencySet:tmpRS];
        id<MTL4ComputeCommandEncoder> enc = [engine->cmdBuf computeCommandEncoder];
        [enc setArgumentTable:engine->argTable];
        [engine->argTable setAddress:srcBuf.gpuAddress atIndex:0];
        [engine->argTable setAddress:dstBuf.gpuAddress atIndex:1];
        [engine->argTable setAddress:pGPU atIndex:2];
        [enc setComputePipelineState:engine->psoTilingBicubicResize];
        [enc dispatchThreadgroups:MTLSizeMake((dstWidth + 15u) / 16u, (dstHeight + 15u) / 16u, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        [enc endEncoding];
        [engine->cmdBuf endCommandBuffer];

        NSString *errText = nil;
        if (!commitAndWaitEngine(engine, nullptr, &errText, tmpRS)) {
            copyErr(errorMessageOut, [NSString stringWithFormat:@"GPU bicubic resize failed: %@", errText]);
            return false;
        }
        std::memcpy(dstHWC, dstBuf.contents, dstBytes);
        return true;
    }
}

UpcelloImageUpscaleReport upcello_engine_upscale_rgb_image(
    UpcelloEngineRef engine,
    const float *srcRGBHWC,
    uint32_t srcWidth,
    uint32_t srcHeight,
    uint32_t scale,
    float timestep,
    uint32_t bakedTimestepIndex,
    bool forceStrip512MiB,
    float *outRGBHWC,
    UpcelloTileProgressCallback progressCallback,
    UpcelloCancelCheckCallback cancelCheckCallback,
    void *callbackUserData
) {
    return upcello_engine_upscale_rgb_image_resumable(
        engine,
        srcRGBHWC,
        srcWidth,
        srcHeight,
        scale,
        timestep,
        bakedTimestepIndex,
        forceStrip512MiB,
        outRGBHWC,
        progressCallback,
        cancelCheckCallback,
        callbackUserData,
        nullptr
    );
}

UpcelloImageUpscaleReport upcello_engine_upscale_rgb_image_resumable(
    UpcelloEngineRef engine,
    const float *srcRGBHWC,
    uint32_t srcWidth,
    uint32_t srcHeight,
    uint32_t scale,
    float timestep,
    uint32_t bakedTimestepIndex,
    bool forceStrip512MiB,
    float *outRGBHWC,
    UpcelloTileProgressCallback progressCallback,
    UpcelloCancelCheckCallback cancelCheckCallback,
    void *callbackUserData,
    const UpcelloTileResumeConfig *resumeConfig
) {
    UpcelloImageUpscaleReport rep{};
    if (!engine || !engine->hasVAE || !engine->hasTiling || !srcRGBHWC || !outRGBHWC) {
        copyErr(rep.errorMessage, @"Engine VAE/tiling not initialized or null image buffer.");
        return rep;
    }
    if (engine->poisonedByTimeout) {
        copyErr(rep.errorMessage, @"Metal 4.1 engine was retired after a GPU timeout; reload the model.");
        return rep;
    }
    if (srcWidth == 0 || srcHeight == 0 || srcWidth > 8192u || srcHeight > 8192u) {
        copyErr(rep.errorMessage, @"Source image dimensions must be in 1..8192 px.");
        return rep;
    }
    const uint32_t clampedScale = (scale == 1u || scale == 2u) ? scale : 4u;
    const uint32_t outW = srcWidth * clampedScale;
    const uint32_t outH = srcHeight * clampedScale;
    if (outW > 8192u || outH > 8192u) {
        copyErr(rep.errorMessage, [NSString stringWithFormat:@"Output size %ux%u exceeds 8192 px cap (pre-downscale input first).", outW, outH]);
        return rep;
    }

    @autoreleasepool {
        const uint32_t lqTileSize = 1024u / clampedScale; // 1024, 512, or 256
        const uint32_t lqStride = std::max<uint32_t>(1u, (lqTileSize * 3u) / 4u);
        const uint32_t paddedW = std::max<uint32_t>(srcWidth, lqTileSize);
        const uint32_t paddedH = std::max<uint32_t>(srcHeight, lqTileSize);

        const std::vector<uint32_t> ys = computeTilePositions(paddedH, lqTileSize, lqStride);
        const std::vector<uint32_t> xs = computeTilePositions(paddedW, lqTileSize, lqStride);

        const uint32_t rows = static_cast<uint32_t>(ys.size());
        const uint32_t cols = static_cast<uint32_t>(xs.size());
        const uint32_t totalTiles = rows * cols;
        const bool multiTile = (totalTiles > 1u);

        rep.outputWidth = outW;
        rep.outputHeight = outH;
        rep.tileRows = rows;
        rep.tileColumns = cols;
        rep.totalTiles = totalTiles;
        rep.heapSizeBytes = engine->heapSizeBytes;

        const uint32_t resumeCompleted = resumeConfig ? resumeConfig->resumeCompletedTiles : 0u;
        if (resumeCompleted >= totalTiles) {
            rep.succeeded = true;
            rep.completedTiles = totalTiles;
            rep.emittedRows = outH;
            return rep;
        }

        // Transient GPU buffers for this upscale job (released immediately upon completion!)
        const NSUInteger lqCropBytes = static_cast<NSUInteger>(lqTileSize) * lqTileSize * 3u * sizeof(float);
        id<MTLBuffer> bufLQTile = [engine->device newBufferWithLength:lqCropBytes options:MTLResourceStorageModeShared];
        if (!bufLQTile) {
            copyErr(rep.errorMessage, @"Failed allocating shared LQ tile crop buffer.");
            return rep;
        }

        id<MTLBuffer> bufRing = nil;
        id<MTLBuffer> bufEmitStrip = nil;
        NSUInteger ringBytes = 0u;
        constexpr uint32_t kMaxEmitChunkRows = 256u;
        const uint32_t emitChunkRows = std::min<uint32_t>(kMaxEmitChunkRows, outH);
        if (multiTile) {
            ringBytes = 1024u * static_cast<NSUInteger>(outW) * 4u * sizeof(float); // <= 128 MiB at 8K!
            const NSUInteger stripBytes = static_cast<NSUInteger>(emitChunkRows) * outW * 3u * sizeof(float); // <= 24 MiB!
            // Shared storage on unified Apple Silicon memory enables zero-copy CPU checkpointing of the Hann ring.
            bufRing = [engine->device newBufferWithLength:ringBytes options:MTLResourceStorageModeShared];
            bufEmitStrip = [engine->device newBufferWithLength:stripBytes options:MTLResourceStorageModeShared];
            if (!bufRing || !bufEmitStrip) {
                copyErr(rep.errorMessage, @"Failed allocating row-streaming Hann ring accumulator.");
                return rep;
            }
            rep.ringBufferBytes = ringBytes;
        }

        const bool hasValidRingResume =
            multiTile &&
            resumeConfig != nullptr &&
            resumeCompleted > 0u &&
            resumeConfig->resumeRingBytes != nullptr &&
            resumeConfig->resumeRingLength == ringBytes;
        if (resumeCompleted > 0u && multiTile && !hasValidRingResume) {
            copyErr(rep.errorMessage, @"Invalid tile checkpoint ring buffer length for resumable upscale.");
            return rep;
        }

        NSError *err = nil;
        MTLResidencySetDescriptor *rd = [[MTLResidencySetDescriptor alloc] init];
        rd.initialCapacity = 4;
        id<MTLResidencySet> jobRS = [engine->device newResidencySetWithDescriptor:rd error:&err];
        if (!jobRS) {
            copyErr(rep.errorMessage, [NSString stringWithFormat:@"Job residency set failed: %@", err.localizedDescription]);
            return rep;
        }
        [jobRS addAllocation:bufLQTile];
        if (bufRing) [jobRS addAllocation:bufRing];
        if (bufEmitStrip) [jobRS addAllocation:bufEmitStrip];
        [jobRS commit];

        // Scope-guard draining any in-flight async zero-copy checkpoint reads BEFORE bufRing or outRGBHWC can be released!
        bool pendingRingDrain = false;
        struct RingDrainGuard {
            bool &pending;
            UpcelloBeforeRingAccumulateCallback fn;
            uint32_t totalTiles;
            void *ctx;
            void drainIfNeeded(uint32_t nextTileIdx) {
                if (pending && fn) {
                    fn(nextTileIdx, totalTiles, ctx);
                    pending = false;
                }
            }
            ~RingDrainGuard() {
                drainIfNeeded(UINT32_MAX);
            }
        } ringDrainGuard{
            pendingRingDrain,
            resumeConfig ? resumeConfig->beforeRingAccumulateCallback : nullptr,
            totalTiles,
            resumeConfig ? resumeConfig->rawCallbackUserData : nullptr
        };

        // Scope-guard active CB-level cancellation hooks on engine
        struct CancelScopeGuard {
            UpcelloMetal4EngineOpaque *eng;
            CancelScopeGuard(UpcelloMetal4EngineOpaque *e, UpcelloCancelCheckCallback fn, void *ctx) : eng(e) {
                eng->activeCancelFn = fn;
                eng->activeCancelCtx = ctx;
                eng->activeCancelled = false;
            }
            ~CancelScopeGuard() {
                eng->activeCancelFn = nullptr;
                eng->activeCancelCtx = nullptr;
                eng->activeCancelled = false;
            }
        } cancelGuard(engine, cancelCheckCallback, callbackUserData);

        ProfileSessionScope profileSession(engine, "Upscale_RGB_Image");
        NSString *errText = nil;
        auto runTilingCB = [&](void (^work)(id<MTL4ComputeCommandEncoder>)) -> bool {
            if (checkEngineCancelled(engine)) {
                errText = @"Cancelled";
                return false;
            }
            engine->vaeParamCursor = 0u;
            [engine->allocator reset];
            [engine->cmdBuf beginCommandBufferWithAllocator:engine->allocator];
            [engine->cmdBuf useResidencySet:jobRS];
            id<MTL4ComputeCommandEncoder> enc = [engine->cmdBuf computeCommandEncoder];
            [enc setArgumentTable:engine->argTable];
            beginCBProfile(engine, enc);
            work(enc);
            endCBProfile(engine, enc);
            [enc endEncoding];
            [engine->cmdBuf endCommandBuffer];
            double ms = 0.0;
            if (!commitAndWaitEngine(engine, &ms, &errText, jobRS)) return false;
            resolveCBProfile(engine, ms);
            rep.tilingGpuMilliseconds += ms;
            return true;
        };

        uint32_t emittedY = 0u;
        uint32_t completedTiles = 0u;

        // Restore Hann ring from disk checkpoint OR zero-initialize ring once before first tile
        if (multiTile) {
            if (hasValidRingResume) {
                std::memcpy(bufRing.contents, resumeConfig->resumeRingBytes, ringBytes);
                emittedY = std::min<uint32_t>(resumeConfig->resumeEmittedRows, outH);
            } else {
                const uint32_t ringElems = 1024u * outW;
                if (!runTilingCB(^(id<MTL4ComputeCommandEncoder> enc) {
                    uint64_t pGPU = pushTilingParam(engine, ringElems);
                    [engine->argTable setAddress:bufRing.gpuAddress atIndex:0];
                    [engine->argTable setAddress:pGPU atIndex:1];
                    [enc setComputePipelineState:engine->psoTilingClearRing];
                    [enc dispatchThreadgroups:MTLSizeMake((ringElems + 255u) / 256u, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                })) {
                    copyErr(rep.errorMessage, [NSString stringWithFormat:@"Ring clear failed: %@", errText]);
                    return rep;
                }
            }
        }

        for (uint32_t r = 0u; r < rows; ++r) {
            const uint32_t lqY0 = ys[r];
            const uint32_t hrY0 = lqY0 * clampedScale;

            for (uint32_t c = 0u; c < cols; ++c) {
                const uint32_t tileLinearIdx = r * cols + c;
                if (tileLinearIdx < resumeCompleted) {
                    completedTiles = tileLinearIdx + 1u;
                    continue;
                }

                if (cancelCheckCallback && cancelCheckCallback(callbackUserData)) {
                    rep.cancelled = true;
                    rep.completedTiles = completedTiles;
                    rep.emittedRows = emittedY;
                    return rep;
                }

                const uint32_t lqX0 = xs[c];
                const uint32_t hrX0 = lqX0 * clampedScale;

                // 1. Extract LQ crop with exact edge replicate padding (if src < lqTileSize)
                float *cropDst = static_cast<float *>(bufLQTile.contents);
                for (uint32_t ly = 0u; ly < lqTileSize; ++ly) {
                    const uint32_t sy = std::min<uint32_t>(lqY0 + ly, srcHeight - 1u);
                    const float *srcRow = srcRGBHWC + static_cast<size_t>(sy) * srcWidth * 3u;
                    float *dstRow = cropDst + static_cast<size_t>(ly) * lqTileSize * 3u;
                    const uint32_t availX = (lqX0 < srcWidth) ? std::min<uint32_t>(lqTileSize, srcWidth - lqX0) : 0u;
                    if (availX > 0u) {
                        std::memcpy(dstRow, srcRow + static_cast<size_t>(lqX0) * 3u, static_cast<size_t>(availX) * 3u * sizeof(float));
                    }
                    // Replicate rightmost pixel if padded beyond srcWidth
                    if (availX < lqTileSize) {
                        const float *edgePx = srcRow + static_cast<size_t>(srcWidth - 1u) * 3u;
                        for (uint32_t lx = availX; lx < lqTileSize; ++lx) {
                            dstRow[lx * 3u + 0u] = edgePx[0];
                            dstRow[lx * 3u + 1u] = edgePx[1];
                            dstRow[lx * 3u + 2u] = edgePx[2];
                        }
                    }
                }

                // 2. GPU Keys Bicubic (a = -0.75, align_corners = false) -> engine->bufRgbShared [3, 1024, 1024]
                const double tBefore = rep.tilingGpuMilliseconds;
                if (!runTilingCB(^(id<MTL4ComputeCommandEncoder> enc) {
                    ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_TILING_BICUBIC, BarrierKind::None);
                    TilingBicubicParams p{lqTileSize, lqTileSize, 1024u, 1024u, 3u, 1u, 0u, 0u};
                    uint64_t pGPU = pushTilingParam(engine, p);
                    [engine->argTable setAddress:bufLQTile.gpuAddress atIndex:0];
                    [engine->argTable setAddress:engine->bufRgbShared.gpuAddress atIndex:1];
                    [engine->argTable setAddress:pGPU atIndex:2];
                    [enc setComputePipelineState:engine->psoTilingBicubicTile];
                    [enc dispatchThreadgroups:MTLSizeMake(1024u / 16u, 1024u / 16u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
                })) {
                    if (engine->activeCancelled) {
                        rep.cancelled = true;
                        rep.completedTiles = completedTiles;
                        rep.emittedRows = emittedY;
                        return rep;
                    }
                    copyErr(rep.errorMessage, [NSString stringWithFormat:@"Tile (%u,%u) bicubic failed: %@", r, c, errText]);
                    return rep;
                }

                // 3. Full GPU Tile Inference IN-PLACE on engine->bufRgbShared (zero host copy!)
                UpcelloEngineRunReport tileRep = upcello_engine_run_full_tile(
                    engine,
                    nullptr, // read directly from engine->bufRgbShared!
                    timestep,
                    bakedTimestepIndex,
                    forceStrip512MiB,
                    nullptr  // leave decoded RGB in engine->bufRgbShared!
                );
                if (engine->activeCancelled) {
                    rep.cancelled = true;
                    rep.completedTiles = completedTiles;
                    rep.emittedRows = emittedY;
                    return rep;
                }
                if (!tileRep.succeeded) {
                    std::snprintf(rep.errorMessage, 512, "Tile (%u,%u) inference failed: %s", r, c, tileRep.errorMessage);
                    return rep;
                }
                rep.vaeEncGpuMilliseconds += tileRep.vaeEncGpuMilliseconds;
                rep.ditGpuMilliseconds    += tileRep.ditGpuMilliseconds;
                rep.vaeDecGpuMilliseconds += tileRep.vaeDecGpuMilliseconds;

                uint32_t newlyEmittedStartRow = emittedY;
                uint32_t newlyEmittedRowCount = 0u;

                // 4. Accumulate into row-streaming Hann ring (multi-tile) OR direct crop-out (single-tile)
                if (multiTile) {
                    // Drain any async zero-copy checkpoint reader from tile N right before tile N+1 mutates bufRing!
                    ringDrainGuard.drainIfNeeded(tileLinearIdx);

                    const uint32_t clampTop    = (r == 0u) ? 1u : 0u;
                    const uint32_t clampBottom = (r + 1u == rows) ? 1u : 0u;
                    const uint32_t clampLeft   = (c == 0u) ? 1u : 0u;
                    const uint32_t clampRight  = (c + 1u == cols) ? 1u : 0u;
                    if (!runTilingCB(^(id<MTL4ComputeCommandEncoder> enc) {
                        ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_TILING_HANN_BLEND, BarrierKind::None);
                        TilingHannParams p{outW, outH, hrX0, hrY0, clampTop, clampBottom, clampLeft, clampRight};
                        uint64_t pGPU = pushTilingParam(engine, p);
                        [engine->argTable setAddress:engine->bufRgbShared.gpuAddress atIndex:0];
                        [engine->argTable setAddress:bufRing.gpuAddress atIndex:1];
                        [engine->argTable setAddress:pGPU atIndex:2];
                        [enc setComputePipelineState:engine->psoTilingAccumHann];
                        [enc dispatchThreadgroups:MTLSizeMake(1024u / 16u, 1024u / 16u, 1u)
                            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
                    })) {
                        if (engine->activeCancelled) {
                            rep.cancelled = true;
                            rep.completedTiles = completedTiles;
                            rep.emittedRows = emittedY;
                            return rep;
                        }
                        copyErr(rep.errorMessage, [NSString stringWithFormat:@"Tile (%u,%u) Hann blend failed: %@", r, c, errText]);
                        return rep;
                    }

                    // 5. Row-streaming flush at end of tile row `r` BEFORE checkpoint boundary callback!
                    if (c + 1u == cols) {
                        const uint32_t emitEndY = (r + 1u < rows)
                            ? std::min<uint32_t>(ys[r + 1u] * clampedScale, outH)
                            : outH;
                        while (emittedY < emitEndY) {
                            const uint32_t chunkRows = std::min<uint32_t>(emitChunkRows, emitEndY - emittedY);
                            const uint32_t startY = emittedY;
                            if (!runTilingCB(^(id<MTL4ComputeCommandEncoder> enc) {
                                ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_TILING_ROW_FINALIZE, BarrierKind::None);
                                TilingFinalizeParams p{outW, startY, chunkRows, 0u};
                                uint64_t pGPU = pushTilingParam(engine, p);
                                [engine->argTable setAddress:bufRing.gpuAddress atIndex:0];
                                [engine->argTable setAddress:bufEmitStrip.gpuAddress atIndex:1];
                                [engine->argTable setAddress:pGPU atIndex:2];
                                [enc setComputePipelineState:engine->psoTilingFinalizeRows];
                                [enc dispatchThreadgroups:MTLSizeMake((outW + 15u) / 16u, (chunkRows + 15u) / 16u, 1u)
                                    threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
                            })) {
                                if (engine->activeCancelled) {
                                    rep.cancelled = true;
                                    rep.completedTiles = completedTiles;
                                    rep.emittedRows = emittedY;
                                    return rep;
                                }
                                copyErr(rep.errorMessage, [NSString stringWithFormat:@"Ring row finalize [%u..%u) failed: %@", startY, startY + chunkRows, errText]);
                                return rep;
                            }
                            std::memcpy(
                                outRGBHWC + static_cast<size_t>(startY) * outW * 3u,
                                bufEmitStrip.contents,
                                static_cast<size_t>(chunkRows) * outW * 3u * sizeof(float)
                            );
                            emittedY += chunkRows;
                        }
                        newlyEmittedRowCount = emittedY - newlyEmittedStartRow;
                    }
                } else {
                    // Single tile: directly copy top-left [outH, outW] NCHW -> HWC!
                    const float *tileNCHW = static_cast<const float *>(engine->bufRgbShared.contents);
                    constexpr size_t kTileHW = 1024u * 1024u;
                    for (uint32_t y = 0u; y < outH; ++y) {
                        float *dstRow = outRGBHWC + static_cast<size_t>(y) * outW * 3u;
                        for (uint32_t x = 0u; x < outW; ++x) {
                            const size_t pix = static_cast<size_t>(y) * 1024u + x;
                            dstRow[x * 3u + 0u] = std::clamp(tileNCHW[0u * kTileHW + pix], 0.0f, 1.0f);
                            dstRow[x * 3u + 1u] = std::clamp(tileNCHW[1u * kTileHW + pix], 0.0f, 1.0f);
                            dstRow[x * 3u + 2u] = std::clamp(tileNCHW[2u * kTileHW + pix], 0.0f, 1.0f);
                        }
                    }
                    newlyEmittedStartRow = 0u;
                    newlyEmittedRowCount = outH;
                    emittedY = outH;
                }

                completedTiles += 1u;
                const double tileTotalMs = tileRep.totalGpuMilliseconds + (rep.tilingGpuMilliseconds - tBefore);
                if (progressCallback) {
                    progressCallback(completedTiles, totalTiles, tileTotalMs, callbackUserData);
                }

                // 6. Per-tile checkpoint & thermal pacing/pause boundary hooks (zero-copy raw + legacy)
                if (resumeConfig && (resumeConfig->boundaryRawCallback || resumeConfig->boundaryCallback)) {
                    UpcelloTileBoundaryAction action = UPCELLO_TILE_ACTION_CONTINUE;
                    if (resumeConfig->boundaryRawCallback) {
                        uint32_t activeRingRowStart = 0u;
                        uint32_t activeRingRowCount = 0u;
                        const uint32_t ringRowStrideBytes = multiTile ? (outW * 4u * static_cast<uint32_t>(sizeof(float))) : 0u;
                        if (multiTile) {
                            const uint32_t maxTouchedGlobalY = std::min<uint32_t>(hrY0 + 1024u, outH);
                            if (emittedY < maxTouchedGlobalY) {
                                activeRingRowStart = emittedY & 1023u;
                                activeRingRowCount = std::min<uint32_t>(1024u, maxTouchedGlobalY - emittedY);
                            }
                        }
                        action = resumeConfig->boundaryRawCallback(
                            completedTiles,
                            totalTiles,
                            emittedY,
                            newlyEmittedStartRow,
                            newlyEmittedRowCount,
                            bufRing ? bufRing.contents : nullptr,
                            static_cast<uint64_t>(ringBytes),
                            activeRingRowStart,
                            activeRingRowCount,
                            ringRowStrideBytes,
                            tileTotalMs,
                            resumeConfig->rawCallbackUserData
                        );
                        pendingRingDrain = true;
                    }
                    if (action == UPCELLO_TILE_ACTION_CONTINUE && resumeConfig->boundaryCallback) {
                        action = resumeConfig->boundaryCallback(
                            completedTiles,
                            totalTiles,
                            emittedY,
                            newlyEmittedStartRow,
                            newlyEmittedRowCount,
                            bufRing ? bufRing.contents : nullptr,
                            static_cast<uint64_t>(ringBytes),
                            tileTotalMs,
                            resumeConfig->boundaryUserData
                        );
                    }
                    if (action == UPCELLO_TILE_ACTION_PAUSE_THERMAL) {
                        rep.pausedForThermal = true;
                        rep.completedTiles = completedTiles;
                        rep.emittedRows = emittedY;
                        rep.totalGpuMilliseconds = rep.vaeEncGpuMilliseconds + rep.ditGpuMilliseconds + rep.vaeDecGpuMilliseconds + rep.tilingGpuMilliseconds;
                        return rep;
                    }
                    if (action == UPCELLO_TILE_ACTION_CANCEL) {
                        rep.cancelled = true;
                        rep.completedTiles = completedTiles;
                        rep.emittedRows = emittedY;
                        rep.totalGpuMilliseconds = rep.vaeEncGpuMilliseconds + rep.ditGpuMilliseconds + rep.vaeDecGpuMilliseconds + rep.tilingGpuMilliseconds;
                        return rep;
                    }
                }
            }
        }

        rep.succeeded = true;
        rep.completedTiles = completedTiles;
        rep.emittedRows = emittedY;
        rep.totalGpuMilliseconds = rep.vaeEncGpuMilliseconds + rep.ditGpuMilliseconds + rep.vaeDecGpuMilliseconds + rep.tilingGpuMilliseconds;
        return rep;
    }
}

#else /* TARGET_OS_SIMULATOR */

#include <cstdio>

UpcelloImageUpscaleReport upcello_engine_upscale_rgb_image(
    UpcelloEngineRef /* engine */,
    const float * /* srcRGBHWC */,
    uint32_t /* srcWidth */,
    uint32_t /* srcHeight */,
    uint32_t /* scale */,
    float /* timestep */,
    uint32_t /* bakedTimestepIndex */,
    bool /* forceStrip512MiB */,
    float * /* outRGBHWC */,
    UpcelloTileProgressCallback /* progressCallback */,
    UpcelloCancelCheckCallback /* cancelCheckCallback */,
    void * /* callbackUserData */
) {
    UpcelloImageUpscaleReport report{};
    std::snprintf(
        report.errorMessage,
        sizeof(report.errorMessage),
        "Metal 4.1 Apple10 GPU hardware is unavailable in the iOS Simulator."
    );
    return report;
}

UpcelloImageUpscaleReport upcello_engine_upscale_rgb_image_resumable(
    UpcelloEngineRef /* engine */,
    const float * /* srcRGBHWC */,
    uint32_t /* srcWidth */,
    uint32_t /* srcHeight */,
    uint32_t /* scale */,
    float /* timestep */,
    uint32_t /* bakedTimestepIndex */,
    bool /* forceStrip512MiB */,
    float * /* outRGBHWC */,
    UpcelloTileProgressCallback /* progressCallback */,
    UpcelloCancelCheckCallback /* cancelCheckCallback */,
    void * /* callbackUserData */,
    const UpcelloTileResumeConfig * /* resumeConfig */
) {
    UpcelloImageUpscaleReport report{};
    std::snprintf(
        report.errorMessage,
        sizeof(report.errorMessage),
        "Metal 4.1 Apple10 GPU hardware is unavailable in the iOS Simulator."
    );
    return report;
}

bool upcello_engine_bicubic_resize_hwc(
    UpcelloEngineRef /* engine */,
    const float * /* srcHWC */,
    uint32_t /* srcWidth */,
    uint32_t /* srcHeight */,
    uint32_t /* channels */,
    uint32_t /* dstWidth */,
    uint32_t /* dstHeight */,
    bool /* clamp01 */,
    float * /* dstHWC */,
    char errorMessageOut[512]
) {
    if (errorMessageOut != nullptr) {
        std::snprintf(
            errorMessageOut,
            512,
            "Metal 4.1 Apple10 GPU hardware is unavailable in the iOS Simulator."
        );
    }
    return false;
}

#endif /* !TARGET_OS_SIMULATOR */
