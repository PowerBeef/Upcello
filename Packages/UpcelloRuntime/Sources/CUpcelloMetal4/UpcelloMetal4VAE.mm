#import "UpcelloMetal4EngineInternal.h"

#if !TARGET_OS_SIMULATOR

using namespace upcello;

namespace {

id<MTLTensor> getOrRegisterTensor4D(
    UpcelloMetal4EngineOpaque *eng,
    id<MTLBuffer> buf,
    uint32_t C,
    uint32_t W,
    uint32_t H,
    NSError **outError
) {
    if (!buf) return nil;
    VaeTensorKey key{(__bridge const void *)buf, 4u, C, W, H};
    auto it = eng->vaeTensorCache.find(key);
    if (it != eng->vaeTensorCache.end()) {
        return it->second;
    }
    MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
    td.dataType = MTLTensorDataTypeBFloat16;
    td.dimensions = makeExtents4D(C, W, H, 1);
    td.strides = makeExtents4D(1, C, static_cast<NSInteger>(C) * W, static_cast<NSInteger>(C) * W * H);
    td.usage = MTLTensorUsageCompute;
    td.storageMode = MTLStorageModePrivate;
    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    id<MTLTensor> t = [buf newTensorWithDescriptor:td offset:0 error:outError];
    if (!t) return nil;
    eng->vaeTensorCache[key] = t;
    [eng->vaeAuxAllocations addObject:t];
    if (eng->arenaResidencySet != nil) {
        [eng->arenaResidencySet addAllocation:t];
        [eng->arenaResidencySet commit];
    }
    return t;
}

id<MTLTensor> getOrRegisterTensor2D(
    UpcelloMetal4EngineOpaque *eng,
    id<MTLBuffer> buf,
    uint32_t d0,
    uint32_t d1,
    NSError **outError
) {
    if (!buf) return nil;
    VaeTensorKey key{(__bridge const void *)buf, 2u, d0, d1, 0u};
    auto it = eng->vaeTensorCache.find(key);
    if (it != eng->vaeTensorCache.end()) {
        return it->second;
    }
    MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
    td.dataType = MTLTensorDataTypeBFloat16;
    td.dimensions = makeExtents2D(d0, d1);
    td.strides = makeExtents2D(1, d0);
    td.usage = MTLTensorUsageCompute;
    td.storageMode = MTLStorageModePrivate;
    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    id<MTLTensor> t = [buf newTensorWithDescriptor:td offset:0 error:outError];
    if (!t) return nil;
    eng->vaeTensorCache[key] = t;
    [eng->vaeAuxAllocations addObject:t];
    if (eng->arenaResidencySet != nil) {
        [eng->arenaResidencySet addAllocation:t];
        [eng->arenaResidencySet commit];
    }
    return t;
}

bool bindNorm(
    UpcelloMetal4EngineOpaque *eng,
    NSDictionary<NSString *, NSDictionary *> *map,
    NSString *prefix,
    VaeNormBinding &outNorm,
    NSError **outError
) {
    NSDictionary *w = map[[prefix stringByAppendingString:@".weight"]];
    NSDictionary *b = map[[prefix stringByAppendingString:@".bias"]];
    if (![w isKindOfClass:[NSDictionary class]] || ![b isKindOfClass:[NSDictionary class]]) {
        if (outError) {
            *outError = [NSError errorWithDomain:@"UpcelloVAE" code:1
                                        userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Missing VAE GroupNorm '%@'.", prefix]}];
        }
        return false;
    }
    id rawShape = w[@"shape"];
    if (![rawShape isKindOfClass:[NSArray class]] || [(NSArray *)rawShape count] < 1) {
        if (outError) {
            *outError = [NSError errorWithDomain:@"UpcelloVAE" code:11
                                        userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Invalid shape for VAE GroupNorm '%@'.", prefix]}];
        }
        return false;
    }
    const uint32_t ch = [(NSArray<NSNumber *> *)rawShape objectAtIndex:0].unsignedIntValue;
    const uint64_t wOff = [w[@"data_offset"] unsignedLongLongValue];
    const uint64_t bOff = [b[@"data_offset"] unsignedLongLongValue];
    const uint64_t paramBytes = static_cast<uint64_t>(ch) * sizeof(uint16_t);
    if (ch == 0u || (ch % 32u) != 0u || !checkSpan(wOff, paramBytes, eng->fileSize) || !checkSpan(bOff, paramBytes, eng->fileSize)) {
        if (outError) {
            *outError = [NSError errorWithDomain:@"UpcelloVAE" code:12
                                        userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"VAE GroupNorm '%@' out of UPCM bounds.", prefix]}];
        }
        return false;
    }
    outNorm.weightOffset = wOff;
    outNorm.biasOffset = bOff;
    outNorm.channels = ch;
    return true;
}

bool bindConv3x3(
    UpcelloMetal4EngineOpaque *eng,
    NSDictionary<NSString *, NSDictionary *> *map,
    NSString *prefix,
    bool createMPPTensor,
    VaeConv3x3Binding &outConv,
    NSError **outError
) {
    NSDictionary *w = map[[prefix stringByAppendingString:@".weight_hwio"]];
    NSDictionary *b = map[[prefix stringByAppendingString:@".bias"]];
    if (![w isKindOfClass:[NSDictionary class]] || ![b isKindOfClass:[NSDictionary class]]) {
        if (outError) {
            *outError = [NSError errorWithDomain:@"UpcelloVAE" code:2
                                        userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Missing VAE Conv3x3 '%@'.", prefix]}];
        }
        return false;
    }
    id rawShape = w[@"shape"]; // [O, C, 3, 3]
    if (![rawShape isKindOfClass:[NSArray class]] || [(NSArray *)rawShape count] != 4) {
        if (outError) {
            *outError = [NSError errorWithDomain:@"UpcelloVAE" code:13
                                        userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Invalid shape rank for VAE Conv3x3 '%@'.", prefix]}];
        }
        return false;
    }
    NSArray<NSNumber *> *shape = rawShape;
    outConv.outCh = shape[0].unsignedIntValue;
    outConv.inCh  = shape[1].unsignedIntValue;
    outConv.weightOffset = [w[@"data_offset"] unsignedLongLongValue];
    outConv.biasOffset   = [b[@"data_offset"] unsignedLongLongValue];
    outConv.weightTensor = nil;

    const uint64_t wBytes = static_cast<uint64_t>(outConv.outCh) * outConv.inCh * 9ull * sizeof(uint16_t);
    const uint64_t bBytes = static_cast<uint64_t>(outConv.outCh) * sizeof(uint16_t);
    if (outConv.outCh == 0u || outConv.inCh == 0u ||
        !checkSpan(outConv.weightOffset, wBytes, eng->fileSize) ||
        !checkSpan(outConv.biasOffset, bBytes, eng->fileSize)) {
        if (outError) {
            *outError = [NSError errorWithDomain:@"UpcelloVAE" code:14
                                        userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"VAE Conv3x3 '%@' exceeds UPCM bounds.", prefix]}];
        }
        return false;
    }

    if (createMPPTensor) {
        MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
        td.dataType = MTLTensorDataTypeBFloat16;
        td.dimensions = makeExtents4D(outConv.outCh, outConv.inCh, 3, 3);
        td.strides = makeExtents4D(1, outConv.outCh,
                                   static_cast<NSInteger>(outConv.outCh) * outConv.inCh,
                                   static_cast<NSInteger>(outConv.outCh) * outConv.inCh * 3);
        td.usage = MTLTensorUsageCompute;
        td.storageMode = MTLStorageModeShared;
        outConv.weightTensor = [eng->mmapBuf newTensorWithDescriptor:td offset:static_cast<NSUInteger>(outConv.weightOffset) error:outError];
        if (!outConv.weightTensor) return false;
        [eng->weightAllocations addObject:outConv.weightTensor];
    }
    return true;
}

bool bindConv1x1(
    UpcelloMetal4EngineOpaque *eng,
    NSDictionary<NSString *, NSDictionary *> *map,
    NSString *prefix,
    VaeConv1x1Binding &outSC,
    NSError **outError
) {
    NSDictionary *w = map[[prefix stringByAppendingString:@".weight_hwio"]];
    if (!w) {
        outSC.present = false;
        return true;
    }
    NSDictionary *b = map[[prefix stringByAppendingString:@".bias"]];
    if (![w isKindOfClass:[NSDictionary class]] || ![b isKindOfClass:[NSDictionary class]]) {
        if (outError) {
            *outError = [NSError errorWithDomain:@"UpcelloVAE" code:3
                                        userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Missing VAE Conv1x1 bias '%@'.", prefix]}];
        }
        return false;
    }
    id rawShape = w[@"shape"]; // [O, C, 1, 1]
    if (![rawShape isKindOfClass:[NSArray class]] || [(NSArray *)rawShape count] < 2) {
        if (outError) {
            *outError = [NSError errorWithDomain:@"UpcelloVAE" code:15
                                        userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Invalid shape for VAE Conv1x1 '%@'.", prefix]}];
        }
        return false;
    }
    NSArray<NSNumber *> *shape = rawShape;
    outSC.outCh = shape[0].unsignedIntValue;
    outSC.inCh  = shape[1].unsignedIntValue;
    outSC.biasOffset = [b[@"data_offset"] unsignedLongLongValue];
    outSC.present = true;

    const uint64_t dataOff = [w[@"data_offset"] unsignedLongLongValue];
    const uint64_t wBytes = static_cast<uint64_t>(outSC.outCh) * outSC.inCh * sizeof(uint16_t);
    const uint64_t bBytes = static_cast<uint64_t>(outSC.outCh) * sizeof(uint16_t);
    if (outSC.outCh == 0u || outSC.inCh == 0u ||
        !checkSpan(dataOff, wBytes, eng->fileSize) ||
        !checkSpan(outSC.biasOffset, bBytes, eng->fileSize)) {
        if (outError) {
            *outError = [NSError errorWithDomain:@"UpcelloVAE" code:16
                                        userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"VAE Conv1x1 '%@' exceeds UPCM bounds.", prefix]}];
        }
        return false;
    }
    MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
    td.dataType = MTLTensorDataTypeBFloat16;
    td.dimensions = makeExtents2D(outSC.outCh, outSC.inCh);
    td.strides = makeExtents2D(1, outSC.outCh);
    td.usage = MTLTensorUsageCompute;
    td.storageMode = MTLStorageModeShared;
    outSC.weightTensor = [eng->mmapBuf newTensorWithDescriptor:td offset:static_cast<NSUInteger>(dataOff) error:outError];
    if (!outSC.weightTensor) return false;
    [eng->weightAllocations addObject:outSC.weightTensor];
    return true;
}

bool bindResnet(
    UpcelloMetal4EngineOpaque *eng,
    NSDictionary<NSString *, NSDictionary *> *map,
    NSString *prefix,
    VaeResnetBinding &outRes,
    NSError **outError
) {
    return bindNorm(eng, map, [prefix stringByAppendingString:@".norm1"], outRes.norm1, outError) &&
           bindConv3x3(eng, map, [prefix stringByAppendingString:@".conv1"], true, outRes.conv1, outError) &&
           bindNorm(eng, map, [prefix stringByAppendingString:@".norm2"], outRes.norm2, outError) &&
           bindConv3x3(eng, map, [prefix stringByAppendingString:@".conv2"], true, outRes.conv2, outError) &&
           bindConv1x1(eng, map, [prefix stringByAppendingString:@".conv_shortcut"], outRes.shortcut, outError);
}

bool bindMidAttn(
    UpcelloMetal4EngineOpaque *eng,
    NSDictionary<NSString *, NSDictionary *> *map,
    NSString *prefix,
    VaeMidAttnBinding &outAttn,
    NSError **outError
) {
    if (!bindNorm(eng, map, [prefix stringByAppendingString:@".group_norm"], outAttn.groupNorm, outError)) {
        return false;
    }
    auto bindLin = [&](NSString *wKey, NSString *bKey, __strong id<MTLTensor> &outTen, uint64_t &outBias) -> bool {
        NSDictionary *w = map[wKey];
        NSDictionary *b = map[bKey];
        if (![w isKindOfClass:[NSDictionary class]] || ![b isKindOfClass:[NSDictionary class]]) {
            if (outError) {
                *outError = [NSError errorWithDomain:@"UpcelloVAE" code:4
                                            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Missing VAE mid-attn tensor '%@'.", wKey]}];
            }
            return false;
        }
        id rawShape = w[@"shape"]; // [K, N]
        if (![rawShape isKindOfClass:[NSArray class]] || [(NSArray *)rawShape count] != 2) {
            if (outError) {
                *outError = [NSError errorWithDomain:@"UpcelloVAE" code:17
                                            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Invalid shape for VAE mid-attn '%@'.", wKey]}];
            }
            return false;
        }
        NSArray<NSNumber *> *shape = rawShape;
        const uint32_t K = shape[0].unsignedIntValue;
        const uint32_t N = shape[1].unsignedIntValue;
        const uint64_t dataOff = [w[@"data_offset"] unsignedLongLongValue];
        outBias = [b[@"data_offset"] unsignedLongLongValue];
        const uint64_t wBytes = static_cast<uint64_t>(K) * N * sizeof(uint16_t);
        const uint64_t bBytes = static_cast<uint64_t>(N) * sizeof(uint16_t);
        if (K == 0u || N == 0u || !checkSpan(dataOff, wBytes, eng->fileSize) || !checkSpan(outBias, bBytes, eng->fileSize)) {
            if (outError) {
                *outError = [NSError errorWithDomain:@"UpcelloVAE" code:18
                                            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"VAE mid-attn '%@' exceeds UPCM bounds.", wKey]}];
            }
            return false;
        }
        MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
        td.dataType = MTLTensorDataTypeBFloat16;
        td.dimensions = makeExtents2D(K, N);
        td.strides = makeExtents2D(1, K);
        td.usage = MTLTensorUsageCompute;
        td.storageMode = MTLStorageModeShared;
        outTen = [eng->mmapBuf newTensorWithDescriptor:td offset:static_cast<NSUInteger>(dataOff) error:outError];
        if (!outTen) return false;
        [eng->weightAllocations addObject:outTen];
        return true;
    };
    return bindLin([prefix stringByAppendingString:@".to_qkv.weight"],
                   [prefix stringByAppendingString:@".to_qkv.bias"],
                   outAttn.qkvWeight, outAttn.qkvBiasOffset) &&
           bindLin([prefix stringByAppendingString:@".to_out.0.weight"],
                   [prefix stringByAppendingString:@".to_out.0.bias"],
                   outAttn.outWeight, outAttn.outBiasOffset);
}

// Allocate an immutable 256-byte param slot in bufVAEParams for the active CB (bounds-checked!)
template <typename T>
uint64_t pushVaeParam(UpcelloMetal4EngineOpaque *eng, const T &val) {
    static_assert(sizeof(T) <= 256u, "VAE param struct exceeds 256-byte slot");
    uint64_t off = eng->vaeParamCursor;
    if (off + 256u > eng->bufVAEParams.length) {
        __builtin_trap();
    }
    eng->vaeParamCursor += 256u;
    std::memcpy(static_cast<uint8_t *>(eng->bufVAEParams.contents) + off, &val, sizeof(T));
    return eng->bufVAEParams.gpuAddress + off;
}

id<MTLComputePipelineState> conv3x3PSOFor(UpcelloMetal4EngineOpaque *eng, uint32_t srcW, uint32_t srcH, uint32_t stride) {
    if (stride == 1u) {
        if (srcW == 128u  && srcH == 128u)  return eng->psoVaeConvS1_128;
        if (srcW == 256u  && srcH == 256u)  return eng->psoVaeConvS1_256;
        if (srcW == 512u  && srcH == 512u)  return eng->psoVaeConvS1_512;
        if (srcW == 1024u && srcH == 1024u) return eng->psoVaeConvS1_1024;
        if (srcW == 512u  && srcH == 130u)  return eng->psoVaeConvS1_512x130;
        if (srcW == 1024u && srcH == 68u)   return eng->psoVaeConvS1_1024x68;
        if (srcW == 1024u && srcH == 66u)   return eng->psoVaeConvS1_1024x66;
        return nil;
    } else if (stride == 2u) {
        if (srcW == 256u  && srcH == 256u)  return eng->psoVaeConvS2_256;
        if (srcW == 512u  && srcH == 512u)  return eng->psoVaeConvS2_512;
        if (srcW == 1024u && srcH == 1024u) return eng->psoVaeConvS2_1024;
        return nil;
    }
    return nil;
}

inline uint32_t vaeBucket(const UpcelloMetal4EngineOpaque *eng, uint32_t encBucket, uint32_t decBucket) {
    return (eng && eng->activeVaeStage == 1u) ? decBucket : encBucket;
}

void encodeGNStatsPartial(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> inBuf,
    uint32_t W,
    uint32_t H,
    uint32_t C,
    uint32_t srcRowOffset,
    uint32_t blockOffset,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    ScopedGpuProfile _prof(eng, enc, vaeBucket(eng, UPCELLO_PROF_VAE_ENC_GROUPNORM, UPCELLO_PROF_VAE_DEC_GROUPNORM), trailingBarrier);
    GNParams p{W, H, C, blockOffset, 0u, 0u, srcRowOffset, 0u, 0, 0};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setAddress:inBuf.gpuAddress atIndex:0];
    [eng->argTable setAddress:eng->vaeBufGNPartials.gpuAddress atIndex:1];
    [eng->argTable setAddress:pGPU atIndex:2];
    [enc setComputePipelineState:eng->psoVaeGNPartial];
    [enc dispatchThreadgroups:MTLSizeMake(32u, H / 16u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

void encodeGNStatsFinalize(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> meanBuf,
    id<MTLBuffer> invStdBuf,
    uint32_t totalBlocks,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    ScopedGpuProfile _prof(eng, enc, vaeBucket(eng, UPCELLO_PROF_VAE_ENC_GROUPNORM, UPCELLO_PROF_VAE_DEC_GROUPNORM), trailingBarrier);
    GNParams p{0u, 0u, 0u, 0u, totalBlocks, 0u, 0u, 0u, 0, 0};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setAddress:eng->vaeBufGNPartials.gpuAddress atIndex:0];
    [eng->argTable setAddress:meanBuf.gpuAddress atIndex:1];
    [eng->argTable setAddress:invStdBuf.gpuAddress atIndex:2];
    [eng->argTable setAddress:pGPU atIndex:3];
    [enc setComputePipelineState:eng->psoVaeGNFinalize];
    [enc dispatchThreadgroups:MTLSizeMake(32u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

void encodeGNApply(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> inBuf,
    id<MTLBuffer> outBuf,
    id<MTLBuffer> meanBuf,
    id<MTLBuffer> invStdBuf,
    const VaeNormBinding &norm,
    uint32_t W,
    uint32_t H,
    uint32_t applySiLU,
    uint32_t srcRowOffset = 0u,
    uint32_t dstRowOffset = 0u,
    int32_t globalYStart = 0,
    int32_t globalH = 0,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    ScopedGpuProfile _prof(eng, enc, vaeBucket(eng, UPCELLO_PROF_VAE_ENC_GROUPNORM, UPCELLO_PROF_VAE_DEC_GROUPNORM), trailingBarrier);
    const uint64_t mmapGPU = eng->mmapBuf.gpuAddress;
    GNParams p{W, H, norm.channels, 0u, 0u, applySiLU, srcRowOffset, dstRowOffset, globalYStart, globalH};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setAddress:inBuf.gpuAddress atIndex:0];
    [eng->argTable setAddress:outBuf.gpuAddress atIndex:1];
    [eng->argTable setAddress:meanBuf.gpuAddress atIndex:2];
    [eng->argTable setAddress:invStdBuf.gpuAddress atIndex:3];
    [eng->argTable setAddress:(mmapGPU + norm.weightOffset) atIndex:4];
    [eng->argTable setAddress:(mmapGPU + norm.biasOffset) atIndex:5];
    [eng->argTable setAddress:pGPU atIndex:6];
    [enc setComputePipelineState:eng->psoVaeGNApply];
    [enc dispatchThreadgroups:MTLSizeMake((norm.channels + 31u) / 32u, (W + 7u) / 8u, H)
        threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
}

void encodeGNFull(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> inBuf,
    id<MTLBuffer> outBuf,
    const VaeNormBinding &norm,
    uint32_t W,
    uint32_t H,
    uint32_t applySiLU,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    encodeGNStatsPartial(eng, enc, inBuf, W, H, norm.channels, 0u, 0u, BarrierKind::Compute);
    encodeGNStatsFinalize(eng, enc, eng->vaeBufGNMean, eng->vaeBufGNInvStd, H / 16u, BarrierKind::Compute);
    encodeGNApply(eng, enc, inBuf, outBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, norm, W, H, applySiLU, 0u, 0u, 0, 0, trailingBarrier);
}

void encodeConv3x3(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> inBuf,
    id<MTLBuffer> outBuf,
    id<MTLBuffer> resBuf,
    const VaeConv3x3Binding &conv,
    uint32_t srcW,
    uint32_t srcH,
    uint32_t dstW,
    uint32_t dstH,
    uint32_t stride,
    int32_t offX,
    int32_t offY,
    int32_t dstYOffset,
    int32_t resYOffset,
    uint32_t epilogueMode,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    NSError *err = nil;
    id<MTLTensor> tIn = getOrRegisterTensor4D(eng, inBuf, conv.inCh, srcW, srcH, &err);
    const uint64_t mmapGPU = eng->mmapBuf.gpuAddress;
    VaeConvParams p{
        offX, offY,
        static_cast<int32_t>(dstW),
        static_cast<int32_t>(dstH),
        static_cast<int32_t>(conv.outCh),
        dstYOffset, resYOffset, epilogueMode
    };
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setResource:tIn.gpuResourceID atBufferIndex:0];
    [eng->argTable setResource:conv.weightTensor.gpuResourceID atBufferIndex:1];
    [eng->argTable setAddress:outBuf.gpuAddress atIndex:2];
    [eng->argTable setAddress:(mmapGPU + conv.biasOffset) atIndex:3];
    [eng->argTable setAddress:(resBuf ? resBuf.gpuAddress : eng->bufDummy.gpuAddress) atIndex:4];
    [eng->argTable setAddress:pGPU atIndex:5];
    id<MTLComputePipelineState> convPSO = conv3x3PSOFor(eng, srcW, srcH, stride);
    if (!convPSO) {
        __builtin_trap();
    }
    ScopedGpuProfile _prof(eng, enc, vaeBucket(eng, UPCELLO_PROF_VAE_ENC_CONV3X3, UPCELLO_PROF_VAE_DEC_CONV3X3), trailingBarrier);
    [enc setComputePipelineState:convPSO];
    [enc dispatchThreadgroups:MTLSizeMake((conv.outCh + 31u) / 32u, (dstW + 7u) / 8u, (dstH + 7u) / 8u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

void encodeConv1x1(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> inBuf,
    id<MTLBuffer> outBuf,
    const VaeConv1x1Binding &sc,
    uint32_t numPixels,
    uint32_t addResidual,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    NSError *err = nil;
    id<MTLTensor> tIn = getOrRegisterTensor2D(eng, inBuf, sc.inCh, numPixels, &err);
    VaeMatmulParams p{numPixels, sc.outCh, addResidual, 0u};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setResource:tIn.gpuResourceID atBufferIndex:0];
    [eng->argTable setResource:sc.weightTensor.gpuResourceID atBufferIndex:1];
    [eng->argTable setAddress:outBuf.gpuAddress atIndex:2];
    [eng->argTable setAddress:(eng->mmapBuf.gpuAddress + sc.biasOffset) atIndex:3];
    [eng->argTable setAddress:pGPU atIndex:4];
    ScopedGpuProfile _prof(eng, enc, vaeBucket(eng, UPCELLO_PROF_VAE_ENC_CONV1X1, UPCELLO_PROF_VAE_DEC_CONV1X1), trailingBarrier);
    [enc setComputePipelineState:eng->psoVaeConv1x1];
    [enc dispatchThreadgroups:MTLSizeMake((sc.outCh + 63u) / 64u, (numPixels + 63u) / 64u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

void encodeUpsample2x(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> srcBuf,
    id<MTLBuffer> dstBuf,
    uint32_t srcW,
    uint32_t srcH,
    uint32_t C,
    int32_t dstYStart,
    uint32_t dstRows,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    VaeUpsampleParams p{srcW, srcH, C, dstYStart, dstRows, 0u};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setAddress:srcBuf.gpuAddress atIndex:0];
    [eng->argTable setAddress:dstBuf.gpuAddress atIndex:1];
    [eng->argTable setAddress:pGPU atIndex:2];
    ScopedGpuProfile _prof(eng, enc, UPCELLO_PROF_VAE_DEC_UPSAMPLE_STRIP, trailingBarrier);
    [enc setComputePipelineState:eng->psoVaeUpsample2x];
    [enc dispatchThreadgroups:MTLSizeMake((C + 31u) / 32u, (srcW * 2u + 7u) / 8u, dstRows)
        threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
}

void encodeGatherStrip(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> mainBuf,
    id<MTLBuffer> savedPrev,
    id<MTLBuffer> dstStrip,
    uint32_t W,
    uint32_t totalH,
    uint32_t C,
    uint32_t outYStart,
    int32_t gatherYStart,
    uint32_t gatherRows,
    uint32_t savedCount,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    VaeStripGatherParams p{W, totalH, C, outYStart, gatherYStart, gatherRows, savedCount, 0u};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setAddress:mainBuf.gpuAddress atIndex:0];
    [eng->argTable setAddress:savedPrev.gpuAddress atIndex:1];
    [eng->argTable setAddress:dstStrip.gpuAddress atIndex:2];
    [eng->argTable setAddress:pGPU atIndex:3];
    ScopedGpuProfile _prof(eng, enc, vaeBucket(eng, UPCELLO_PROF_VAE_ENC_IO_RGB, UPCELLO_PROF_VAE_DEC_UPSAMPLE_STRIP), trailingBarrier);
    [enc setComputePipelineState:eng->psoVaeGatherStrip];
    [enc dispatchThreadgroups:MTLSizeMake((C + 31u) / 32u, (W + 7u) / 8u, gatherRows)
        threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
}

// Standard full-res ResNet block where inCh == outCh (`xBuf` updated in-place; `hAct` & `hConv` non-overlapping)
void encodeResnetSameChFull(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> xBuf,
    id<MTLBuffer> hActBuf,
    id<MTLBuffer> hConvBuf,
    const VaeResnetBinding &res,
    uint32_t W,
    uint32_t H,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    encodeGNFull(eng, enc, xBuf, hActBuf, res.norm1, W, H, 1u, BarrierKind::Compute);
    encodeConv3x3(eng, enc, hActBuf, hConvBuf, nil, res.conv1, W, H, W, H, 1u, 0, 0, 0, 0, 0u, BarrierKind::Compute);
    encodeGNFull(eng, enc, hConvBuf, hConvBuf, res.norm2, W, H, 1u, BarrierKind::Compute);
    encodeConv3x3(eng, enc, hConvBuf, xBuf, nil, res.conv2, W, H, W, H, 1u, 0, 0, 0, 0, 1u, trailingBarrier);
}

// Channel-changing ResNet block with 1x1 shortcut (`xBuf` may be overwritten after shortcut!)
void encodeResnetShortcutFull(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> xBuf,
    id<MTLBuffer> outResBuf,
    id<MTLBuffer> hConvBuf,
    const VaeResnetBinding &res,
    uint32_t W,
    uint32_t H,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    // conv1x1 (reads xBuf -> writes outResBuf) and GNStatsPartial (reads xBuf -> writes vaeBufGNPartials)
    // are write-disjoint and read-only on xBuf; overlap them and drain both with one Compute barrier!
    encodeConv1x1(eng, enc, xBuf, outResBuf, res.shortcut, W * H, 0u, BarrierKind::None);
    encodeGNStatsPartial(eng, enc, xBuf, W, H, res.norm1.channels, 0u, 0u, BarrierKind::Compute);
    encodeGNStatsFinalize(eng, enc, eng->vaeBufGNMean, eng->vaeBufGNInvStd, H / 16u, BarrierKind::Compute);
    encodeGNApply(eng, enc, xBuf, xBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1, W, H, 1u, 0u, 0u, 0, 0, BarrierKind::Compute); // safe in-place: shortcut already consumed xBuf!
    encodeConv3x3(eng, enc, xBuf, hConvBuf, nil, res.conv1, W, H, W, H, 1u, 0, 0, 0, 0, 0u, BarrierKind::Compute);
    encodeGNFull(eng, enc, hConvBuf, hConvBuf, res.norm2, W, H, 1u, BarrierKind::Compute);
    encodeConv3x3(eng, enc, hConvBuf, outResBuf, nil, res.conv2, W, H, W, H, 1u, 0, 0, 0, 0, 1u, trailingBarrier);
}

// 512 MiB exact 2-pass strip-tiled 1024x1024x128 same-channel ResNet (peak 316 MiB, 0.000000 seam error!)
void encodeResnet1024StripPass1(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> xBuf,
    const VaeResnetBinding &res,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    // 1. Exact global GN1 stats on xBuf -> vaeBufGNMean / vaeBufGNInvStd
    encodeGNStatsPartial(eng, enc, xBuf, 1024u, 1024u, 128u, 0u, 0u, BarrierKind::Compute);
    encodeGNStatsFinalize(eng, enc, eng->vaeBufGNMean, eng->vaeBufGNInvStd, 64u, BarrierKind::Compute);

    // 2. 16 x 64-row fixed-height (66-row zero-padded halo) strips -> exact global GN2 stats
    for (uint32_t s = 0; s < 16u; ++s) {
        const uint32_t y0 = s * 64u;
        const int32_t gY0 = static_cast<int32_t>(y0) - 1;
        encodeGatherStrip(eng, enc, xBuf, eng->vaeBufSave2Rows, eng->vaeResStripA,
                          1024u, 1024u, 128u, y0, gY0, 66u, 0u, BarrierKind::Compute);
        encodeGNApply(eng, enc, eng->vaeResStripA, eng->vaeResStripA,
                      eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                      1024u, 66u, 1u, 0u, 0u, gY0, 1024, BarrierKind::Compute);
        encodeConv3x3(eng, enc, eng->vaeResStripA, eng->vaeResStripB, nil, res.conv1,
                      1024u, 66u, 1024u, 64u, 1u, 0, 1, 0, 0, 0u, BarrierKind::Compute);
        encodeGNStatsPartial(eng, enc, eng->vaeResStripB, 1024u, 64u, 128u, 0u, s * 4u, BarrierKind::Compute);
    }
    encodeGNStatsFinalize(eng, enc, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, 64u, trailingBarrier);
}

void encodeResnet1024StripPass2(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> xBuf,
    const VaeResnetBinding &res,
    BarrierKind trailingBarrier = BarrierKind::Blit
) {
    const NSUInteger rowBytes = 1024u * 128u * sizeof(uint16_t);
    for (uint32_t s = 0; s < 16u; ++s) {
        const uint32_t y0 = s * 64u;
        const uint32_t y1 = y0 + 64u;
        const int32_t h1Y0 = static_cast<int32_t>(y0) - 1;
        const int32_t xY0  = static_cast<int32_t>(y0) - 2;

        // Gather fixed 68-row zero-padded halo x[y0-2..y1+2) preserving 2 pre-overwrite rows from vaeBufSave2Rows
        encodeGatherStrip(eng, enc, xBuf, eng->vaeBufSave2Rows, eng->vaeResStripA,
                          1024u, 1024u, 128u, y0, xY0, 68u, (s > 0u) ? 2u : 0u,
                          (s < 15u) ? BarrierKind::Blit : BarrierKind::Compute);

        // Overlap saving original x[y1 - 2 .. y1 - 1] with GN1 -> conv1 -> GN2 -> conv2!
        // Safe because gatherStrip already consumed vaeBufSave2Rows, and xBuf[y1-2..y1-1]
        // stays read-only until copyStrip overwrites xBuf[y0..y1) after conv2's Blit barrier.
        if (s < 15u) {
            [enc copyFromBuffer:xBuf sourceOffset:(static_cast<NSUInteger>(y1 - 2u) * rowBytes)
                       toBuffer:eng->vaeBufSave2Rows destinationOffset:0 size:(2u * rowBytes)];
        }

        encodeGNApply(eng, enc, eng->vaeResStripA, eng->vaeResStripA,
                      eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                      1024u, 68u, 1u, 0u, 0u, xY0, 1024, BarrierKind::Compute);
        encodeConv3x3(eng, enc, eng->vaeResStripA, eng->vaeResStripB, nil, res.conv1,
                      1024u, 68u, 1024u, 66u, 1u, 0, 1, 0, 0, 0u, BarrierKind::Compute);
        encodeGNApply(eng, enc, eng->vaeResStripB, eng->vaeResStripB,
                      eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                      1024u, 66u, 1u, 0u, 0u, h1Y0, 1024, BarrierKind::Compute);
        // conv2 + residual xBuf[y0..y1] -> vaeResStripC[0..64); Blit barrier drains BOTH conv2 & save2Rows!
        encodeConv3x3(eng, enc, eng->vaeResStripB, eng->vaeResStripC, xBuf, res.conv2,
                      1024u, 66u, 1024u, 64u, 1u, 0, 1, 0, static_cast<int32_t>(y0), 2u, BarrierKind::Blit);

        [enc copyFromBuffer:eng->vaeResStripC sourceOffset:0
                   toBuffer:xBuf destinationOffset:(static_cast<NSUInteger>(y0) * rowBytes)
                       size:(64u * rowBytes)];
        eng->cbNeedsEndTimestamp = true;
        if (s < 15u) {
            encodeBlitBarrier(enc);
        } else {
            encodeBarrierKind(enc, trailingBarrier);
        }
    }
}

void encodeMidAttention(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> xBuf,
    const VaeMidAttnBinding &attn,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    NSError *err = nil;
    // 1. GroupNorm (no SiLU!) xBuf [0..16] -> vaeMidNorm [16..32]
    encodeGNFull(eng, enc, xBuf, eng->vaeMidNorm, attn.groupNorm, 128u, 128u, 0u, BarrierKind::Compute);

    // 2. Fused QKV Linear [16384, 512] x [1536, 512]^T -> vaeMidQKV [32..80]
    const uint32_t midLinearBucket = vaeBucket(eng, UPCELLO_PROF_VAE_ENC_MID_LINEAR, UPCELLO_PROF_VAE_DEC_MID_LINEAR);
    const uint32_t midFlashBucket  = vaeBucket(eng, UPCELLO_PROF_VAE_ENC_MID_FLASH_ATTN, UPCELLO_PROF_VAE_DEC_MID_FLASH_ATTN);
    id<MTLTensor> tNorm = getOrRegisterTensor2D(eng, eng->vaeMidNorm, 512u, 16384u, &err);
    {
        ScopedGpuProfile _prof(eng, enc, midLinearBucket, BarrierKind::Compute);
        VaeMatmulParams p{16384u, 1536u, 0u, 0u};
        uint64_t pGPU = pushVaeParam(eng, p);
        [eng->argTable setResource:tNorm.gpuResourceID atBufferIndex:0];
        [eng->argTable setResource:attn.qkvWeight.gpuResourceID atBufferIndex:1];
        [eng->argTable setAddress:eng->vaeMidQKV.gpuAddress atIndex:2];
        [eng->argTable setAddress:(eng->mmapBuf.gpuAddress + attn.qkvBiasOffset) atIndex:3];
        [eng->argTable setAddress:pGPU atIndex:4];
        [enc setComputePipelineState:eng->psoVaeLinear];
        [enc dispatchThreadgroups:MTLSizeMake(1536u / 64u, 16384u / 64u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    // 3. Split QKV -> Q [80..96], K [96..112], V [112..128]
    {
        ScopedGpuProfile _prof(eng, enc, midLinearBucket, BarrierKind::Compute);
        [eng->argTable setAddress:eng->vaeMidQKV.gpuAddress atIndex:0];
        [eng->argTable setAddress:eng->vaeMidQ.gpuAddress atIndex:1];
        [eng->argTable setAddress:eng->vaeMidK.gpuAddress atIndex:2];
        [eng->argTable setAddress:eng->vaeMidV.gpuAddress atIndex:3];
        [enc setComputePipelineState:eng->psoVaeSplitQKV512];
        [enc dispatchThreadgroups:MTLSizeMake(512u / 32u, 16384u / 8u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
    }

    // 4. FlashAttention (H=1, D=512, S=16384) -> vaeMidOut [128..144]
    {
        ScopedGpuProfile _prof(eng, enc, midFlashBucket, BarrierKind::Compute);
        id<MTLTensor> tQ = getOrRegisterTensor2D(eng, eng->vaeMidQ, 512u, 16384u, &err);
        id<MTLTensor> tK = getOrRegisterTensor2D(eng, eng->vaeMidK, 512u, 16384u, &err);
        id<MTLTensor> tV = getOrRegisterTensor2D(eng, eng->vaeMidV, 512u, 16384u, &err);
        [eng->argTable setResource:tQ.gpuResourceID atBufferIndex:0];
        [eng->argTable setResource:tK.gpuResourceID atBufferIndex:1];
        [eng->argTable setResource:tV.gpuResourceID atBufferIndex:2];
        [eng->argTable setAddress:eng->vaeMidOut.gpuAddress atIndex:3];
        [enc setComputePipelineState:eng->psoVaeMidFlashAttn];
        [enc dispatchThreadgroups:MTLSizeMake(16384u / 64u, 4u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    // 5. to_out.0 Linear + In-Place Residual Add into xBuf [0..16]
    {
        ScopedGpuProfile _prof(eng, enc, midLinearBucket, trailingBarrier);
        id<MTLTensor> tOut = getOrRegisterTensor2D(eng, eng->vaeMidOut, 512u, 16384u, &err);
        VaeMatmulParams p{16384u, 512u, 1u, 0u};
        uint64_t pGPU = pushVaeParam(eng, p);
        [eng->argTable setResource:tOut.gpuResourceID atBufferIndex:0];
        [eng->argTable setResource:attn.outWeight.gpuResourceID atBufferIndex:1];
        [eng->argTable setAddress:xBuf.gpuAddress atIndex:2];
        [eng->argTable setAddress:(eng->mmapBuf.gpuAddress + attn.outBiasOffset) atIndex:3];
        [eng->argTable setAddress:pGPU atIndex:4];
        [enc setComputePipelineState:eng->psoVaeLinear];
        [enc dispatchThreadgroups:MTLSizeMake(512u / 64u, 16384u / 64u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
}

bool snapshotMid128x512NCHW(UpcelloMetal4EngineOpaque *eng, id<MTLBuffer> nhwcBuf, float *dstNCHW, NSString **outErr) {
    if (!dstNCHW) return true;
    const NSUInteger bytes = 128u * 128u * 512u * sizeof(uint16_t); // 16 MiB
    if (!eng->bufDiagShared || eng->bufDiagShared.length < bytes) {
        id<MTLBuffer> oldDiag = eng->bufDiagShared;
        id<MTLBuffer> nextDiag = [eng->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!nextDiag) {
            if (outErr) *outErr = @"Failed allocating VAE mid-block readback buffer.";
            return false;
        }
        if (oldDiag) {
            [eng->arenaResidencySet removeAllocation:oldDiag];
        }
        eng->bufDiagShared = nextDiag;
        [eng->arenaResidencySet addAllocation:eng->bufDiagShared];
        [eng->arenaResidencySet commit];
    }
    [eng->allocator reset];
    [eng->cmdBuf beginCommandBufferWithAllocator:eng->allocator];
    id<MTL4ComputeCommandEncoder> enc = [eng->cmdBuf computeCommandEncoder];
    [enc copyFromBuffer:nhwcBuf sourceOffset:0 toBuffer:eng->bufDiagShared destinationOffset:0 size:bytes];
    [enc endEncoding];
    [eng->cmdBuf endCommandBuffer];
    if (!commitAndWaitEngine(eng, nullptr, outErr)) return false;

    // Transpose NHWC [128, 128, 512] BF16 -> NCHW [512, 128, 128] FP32
    const uint16_t *src = static_cast<const uint16_t *>(eng->bufDiagShared.contents);
    for (uint32_t y = 0; y < 128u; ++y) {
        for (uint32_t x = 0; x < 128u; ++x) {
            const uint32_t pix = y * 128u + x;
            const uint16_t *row = src + pix * 512u;
            for (uint32_t c = 0; c < 512u; ++c) {
                dstNCHW[c * 16384u + pix] = bf16ToFloat(row[c]);
            }
        }
    }
    return true;
}

} // namespace

namespace upcello {

void collectVAEPSOs(
    UpcelloMetal4EngineOpaque *eng,
    id<MTLLibrary> vaeLib,
    std::vector<PSOBatchItem> &outBatch
) {
    auto add = [&](NSString *fnName, NSUInteger reqThreads, __strong id<MTLComputePipelineState> *slot) {
        outBatch.push_back(PSOBatchItem{vaeLib, fnName, reqThreads, true, slot});
    };

    add(@"vae_rgb_nchw_to_nhwc_bf16",    0,   &eng->psoVaeRgbToNhwc);
    add(@"vae_conv3x3_in3",              0,   &eng->psoVaeConv3x3In3);
    add(@"vae_encoder_conv_out_16",      0,   &eng->psoVaeEncConvOut16);
    add(@"vae_decoder_conv_out_rgb",     0,   &eng->psoVaeDecConvOutRgb);
    add(@"vae_gn_stats_partial",         0,   &eng->psoVaeGNPartial);
    add(@"vae_gn_stats_finalize",        0,   &eng->psoVaeGNFinalize);
    add(@"vae_gn_apply",                 0,   &eng->psoVaeGNApply);
    add(@"vae_conv3x3_s1_128x128",       128, &eng->psoVaeConvS1_128);
    add(@"vae_conv3x3_s1_256x256",       128, &eng->psoVaeConvS1_256);
    add(@"vae_conv3x3_s1_512x512",       128, &eng->psoVaeConvS1_512);
    add(@"vae_conv3x3_s1_1024x1024",     128, &eng->psoVaeConvS1_1024);
    add(@"vae_conv3x3_s1_512x130",       128, &eng->psoVaeConvS1_512x130);
    add(@"vae_conv3x3_s1_1024x68",       128, &eng->psoVaeConvS1_1024x68);
    add(@"vae_conv3x3_s1_1024x66",       128, &eng->psoVaeConvS1_1024x66);
    add(@"vae_conv3x3_s2_256x256",       128, &eng->psoVaeConvS2_256);
    add(@"vae_conv3x3_s2_512x512",       128, &eng->psoVaeConvS2_512);
    add(@"vae_conv3x3_s2_1024x1024",     128, &eng->psoVaeConvS2_1024);
    add(@"vae_conv1x1_hwio_bf16",        128, &eng->psoVaeConv1x1);
    add(@"vae_linear_bf16",              128, &eng->psoVaeLinear);
    add(@"vae_upsample_nearest_2x",      0,   &eng->psoVaeUpsample2x);
    add(@"vae_gather_strip_with_saved",  0,   &eng->psoVaeGatherStrip);
    add(@"vae_split_qkv_512",            0,   &eng->psoVaeSplitQKV512);
    add(@"vae_mid_flash_attention_d512", 128, &eng->psoVaeMidFlashAttn);
}

bool initVAEWeightsAndHeap(
    UpcelloMetal4EngineOpaque *eng,
    NSDictionary<NSString *, NSDictionary *> *tensorMap,
    NSError **outError
) {
    // 1. Bind all Encoder & Decoder weights zero-copy from UPCM mmapBuf
    if (!bindConv3x3(eng, tensorMap, @"vae.encoder.conv_in", false, eng->vaeEnc.convIn, outError)) return false;
    for (int d = 0; d < 4; ++d) {
        for (int r = 0; r < 2; ++r) {
            NSString *p = [NSString stringWithFormat:@"vae.encoder.down_blocks.%d.resnets.%d", d, r];
            if (!bindResnet(eng, tensorMap, p, eng->vaeEnc.downRes[d][r], outError)) return false;
        }
        if (d < 3) {
            NSString *dp = [NSString stringWithFormat:@"vae.encoder.down_blocks.%d.downsamplers.0.conv", d];
            if (!bindConv3x3(eng, tensorMap, dp, true, eng->vaeEnc.downSamplers[d], outError)) return false;
        }
    }
    if (!bindResnet(eng, tensorMap, @"vae.encoder.mid_block.resnets.0", eng->vaeEnc.midRes[0], outError) ||
        !bindMidAttn(eng, tensorMap, @"vae.encoder.mid_block.attentions.0", eng->vaeEnc.midAttn, outError) ||
        !bindResnet(eng, tensorMap, @"vae.encoder.mid_block.resnets.1", eng->vaeEnc.midRes[1], outError) ||
        !bindNorm(eng, tensorMap, @"vae.encoder.conv_norm_out", eng->vaeEnc.convNormOut, outError) ||
        !bindConv3x3(eng, tensorMap, @"vae.encoder.conv_out", false, eng->vaeEnc.convOut, outError)) {
        return false;
    }

    if (!bindConv3x3(eng, tensorMap, @"vae.decoder.conv_in", true, eng->vaeDec.convIn, outError) ||
        !bindResnet(eng, tensorMap, @"vae.decoder.mid_block.resnets.0", eng->vaeDec.midRes[0], outError) ||
        !bindMidAttn(eng, tensorMap, @"vae.decoder.mid_block.attentions.0", eng->vaeDec.midAttn, outError) ||
        !bindResnet(eng, tensorMap, @"vae.decoder.mid_block.resnets.1", eng->vaeDec.midRes[1], outError)) {
        return false;
    }
    for (int u = 0; u < 4; ++u) {
        for (int r = 0; r < 3; ++r) {
            NSString *p = [NSString stringWithFormat:@"vae.decoder.up_blocks.%d.resnets.%d", u, r];
            if (!bindResnet(eng, tensorMap, p, eng->vaeDec.upRes[u][r], outError)) return false;
        }
        if (u < 3) {
            NSString *up = [NSString stringWithFormat:@"vae.decoder.up_blocks.%d.upsamplers.0.conv", u];
            if (!bindConv3x3(eng, tensorMap, up, true, eng->vaeDec.upSamplers[u], outError)) return false;
        }
    }
    if (!bindNorm(eng, tensorMap, @"vae.decoder.conv_norm_out", eng->vaeDec.convNormOut, outError) ||
        !bindConv3x3(eng, tensorMap, @"vae.decoder.conv_out", false, eng->vaeDec.convOut, outError)) {
        return false;
    }

    // 3. Sub-allocate aliased VAE activation buffers inside the unified placement activationHeap!
    const MTLResourceOptions privOpts = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
    constexpr NSUInteger MiB = 1024u * 1024u;
    auto placeAt = [&](NSUInteger offsetMiB, NSUInteger lenMiB) -> id<MTLBuffer> {
        const NSUInteger offBytes = offsetMiB * MiB;
        const NSUInteger lenBytes = lenMiB * MiB;
        MTLSizeAndAlign sa = [eng->device heapBufferSizeAndAlignWithLength:lenBytes options:privOpts];
        if ((offBytes % sa.align) != 0u || offBytes > eng->heapSizeBytes || sa.size > (eng->heapSizeBytes - offBytes)) {
            return nil;
        }
        id<MTLBuffer> b = [eng->activationHeap newBufferWithLength:lenBytes options:privOpts offset:offBytes];
        if (b) [eng->vaeAuxAllocations addObject:b];
        return b;
    };

    eng->vaeBuf0_256M       = placeAt(0,   256);
    eng->vaeBuf0_128M       = placeAt(0,   128);
    eng->vaeBuf0_64M        = placeAt(0,    64);
    eng->vaeBuf0_16M        = placeAt(0,    16);
    eng->vaeBuf1_256M       = placeAt(256, 256);
    eng->vaeBuf1_128M       = placeAt(128, 128);
    eng->vaeBuf1_256M_off128 = placeAt(128, 256);
    eng->vaeBuf2_128M       = placeAt(256, 128);
    eng->vaeBuf2_64M        = placeAt(64,   64);
    eng->vaeBuf3_64M        = placeAt(128,  64);
    if (eng->heapSizeBytes >= 768ull * MiB) {
        eng->vaeBuf2_256M_768 = placeAt(512, 256);
    }

    eng->vaeMidNorm = placeAt(16,  16);
    eng->vaeMidQKV  = placeAt(32,  48);
    eng->vaeMidQ    = placeAt(80,  16);
    eng->vaeMidK    = placeAt(96,  16);
    eng->vaeMidV    = placeAt(112, 16);
    eng->vaeMidOut  = placeAt(128, 16);

    eng->vaeUp1Strip  = placeAt(64,  136);
    eng->vaeStrip384  = placeAt(384,  36);
    eng->vaeStrip420  = placeAt(420,  36);
    eng->vaeStrip456  = placeAt(456,  20);
    eng->vaeStrip476  = placeAt(476,  20);
    eng->vaeResStripA = placeAt(256,  20);
    eng->vaeResStripB = placeAt(276,  20);
    eng->vaeResStripC = placeAt(296,  20);

    // Small dedicated private aux buffers (< 1.1 MiB total)
    auto makePrivAux = [&](NSUInteger bytes) -> id<MTLBuffer> {
        id<MTLBuffer> b = [eng->device newBufferWithLength:alignUp(bytes, 256u)
                                                   options:(MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked)];
        if (b) [eng->vaeAuxAllocations addObject:b];
        return b;
    };
    eng->vaeBufGNPartials = makePrivAux(64u * 32u * 16u);
    eng->vaeBufGNMean     = makePrivAux(32u * sizeof(float));
    eng->vaeBufGNInvStd   = makePrivAux(32u * sizeof(float));
    eng->vaeBufGNMean2    = makePrivAux(32u * sizeof(float));
    eng->vaeBufGNInvStd2  = makePrivAux(32u * sizeof(float));
    eng->vaeBufSave2Rows  = makePrivAux(2u * 1024u * 128u * sizeof(uint16_t));
    eng->vaeBufDecIn      = makePrivAux(128u * 128u * 16u * sizeof(uint16_t));

    if (!eng->vaeBuf0_256M || !eng->vaeBuf0_128M || !eng->vaeBuf0_64M || !eng->vaeBuf0_16M ||
        !eng->vaeBuf1_256M || !eng->vaeBuf1_128M || !eng->vaeBuf1_256M_off128 ||
        !eng->vaeBuf2_128M || !eng->vaeBuf2_64M || !eng->vaeBuf3_64M ||
        !eng->vaeMidNorm || !eng->vaeMidQKV || !eng->vaeMidQ || !eng->vaeMidK || !eng->vaeMidV || !eng->vaeMidOut ||
        !eng->vaeUp1Strip || !eng->vaeStrip384 || !eng->vaeStrip420 || !eng->vaeStrip456 || !eng->vaeStrip476 ||
        !eng->vaeResStripA || !eng->vaeResStripB || !eng->vaeResStripC ||
        !eng->vaeBufGNPartials || !eng->vaeBufGNMean || !eng->vaeBufGNInvStd ||
        !eng->vaeBufGNMean2 || !eng->vaeBufGNInvStd2 || !eng->vaeBufSave2Rows || !eng->vaeBufDecIn) {
        if (outError) {
            *outError = [NSError errorWithDomain:@"UpcelloVAE" code:5
                                        userInfo:@{NSLocalizedDescriptionKey: @"Failed sub-allocating VAE placement heap or auxiliary buffers."}];
        }
        return false;
    }

    // 4. Pre-register EVERY MTLTensor view used by VAE Encoder & Decoder (immutable arenaResidencySet!)
    auto pre4D = [&](id<MTLBuffer> b, uint32_t C, uint32_t W, uint32_t H) -> bool {
        if (!b) return false;
        return getOrRegisterTensor4D(eng, b, C, W, H, outError) != nil;
    };
    auto pre2D = [&](id<MTLBuffer> b, uint32_t d0, uint32_t d1) -> bool {
        if (!b) return false;
        return getOrRegisterTensor2D(eng, b, d0, d1, outError) != nil;
    };

    // Full-res 4D conv views
    if (!pre4D(eng->vaeBufDecIn, 16, 128, 128) ||
        !pre4D(eng->vaeBuf0_256M, 128, 1024, 1024) ||
        !pre4D(eng->vaeBuf1_256M, 128, 1024, 1024) ||
        (eng->vaeBuf2_256M_768 != nil && !pre4D(eng->vaeBuf2_256M_768, 128, 1024, 1024)) ||
        !pre4D(eng->vaeBuf1_256M, 512, 512, 512) ||
        !pre4D(eng->vaeBuf0_128M, 256, 512, 512) ||
        !pre4D(eng->vaeBuf1_128M, 256, 512, 512) ||
        !pre4D(eng->vaeBuf2_128M, 128, 512, 512) ||
        !pre4D(eng->vaeBuf2_128M, 256, 512, 512) ||
        !pre4D(eng->vaeBuf0_64M,  512, 256, 256) ||
        !pre4D(eng->vaeBuf2_64M,  512, 256, 256) ||
        !pre4D(eng->vaeBuf3_64M,  256, 256, 256) ||
        !pre4D(eng->vaeBuf3_64M,  512, 256, 256) ||
        !pre4D(eng->vaeBuf0_16M,  512, 128, 128) ||
        !pre4D(eng->vaeMidNorm,   512, 128, 128) ||
        !pre4D(eng->vaeMidOut,    512, 128, 128)) {
        return false;
    }

    // Fixed-height strip 4D conv views (up1 512x130, up2/up3.res0 & 1024x128 strip ResNet 1024x66 & 1024x68)
    if (!pre4D(eng->vaeUp1Strip,  512, 512, 130) ||
        !pre4D(eng->vaeStrip384,  256, 1024, 66) ||
        !pre4D(eng->vaeStrip384,  256, 1024, 68) ||
        !pre4D(eng->vaeStrip420,  256, 1024, 66) ||
        !pre4D(eng->vaeStrip456,  128, 1024, 66) ||
        !pre4D(eng->vaeResStripA, 128, 1024, 66) ||
        !pre4D(eng->vaeResStripA, 128, 1024, 68) ||
        !pre4D(eng->vaeResStripB, 128, 1024, 66)) {
        return false;
    }

    // 2D matmul views (shortcuts + mid-block attention)
    if (!pre2D(eng->vaeBuf2_128M, 128, 512u * 512u) ||
        !pre2D(eng->vaeBuf3_64M,  256, 256u * 256u) ||
        !pre2D(eng->vaeBuf1_256M, 512, 512u * 512u) ||
        !pre2D(eng->vaeStrip420,  256, 64u  * 1024u) ||
        !pre2D(eng->vaeMidNorm,   512, 16384u) ||
        !pre2D(eng->vaeMidQ,      512, 16384u) ||
        !pre2D(eng->vaeMidK,      512, 16384u) ||
        !pre2D(eng->vaeMidV,      512, 16384u) ||
        !pre2D(eng->vaeMidOut,    512, 16384u)) {
        return false;
    }

    eng->hasVAE = true;
    return true;
}

} // namespace upcello

UpcelloEngineRunReport upcello_engine_run_vae_encode_tile(
    UpcelloEngineRef engine,
    const float *rgbInNCHW,
    bool forceStrip512MiB,
    float *zLqOutNCHW,
    float *diagMidAttnOut
) {
    UpcelloEngineRunReport report{};
    if (!engine || !engine->hasVAE) {
        copyErr(report.errorMessage, @"VAE not initialized.");
        return report;
    }
    if (engine->poisonedByTimeout) {
        copyErr(report.errorMessage, @"Metal 4.1 engine was retired after a GPU timeout; reload the model.");
        return report;
    }

    @autoreleasepool {
        ProfileSessionScope profileSession(engine, "VAE_Encode");
        engine->activeVaeStage = 0u;
        report.tierId = engine->tierId;
        report.numBlocks = engine->numBlocks;
        report.heapSizeBytes = engine->heapSizeBytes;

        const size_t rgbBytes = 3u * 1024u * 1024u * sizeof(float);
        if (rgbInNCHW != nullptr && rgbInNCHW != static_cast<const float *>(engine->bufRgbShared.contents)) {
            std::memcpy(engine->bufRgbShared.contents, rgbInNCHW, rgbBytes);
        }

        const bool useStrip = forceStrip512MiB || (engine->vaeBuf2_256M_768 == nil);
        double totalMs = 0.0;
        NSString *errText = nil;

        auto runCB = [&](void (^work)(id<MTL4ComputeCommandEncoder>)) -> bool {
            if (checkEngineCancelled(engine)) {
                errText = @"Cancelled";
                return false;
            }
            engine->vaeParamCursor = 0u;
            [engine->allocator reset];
            [engine->cmdBuf beginCommandBufferWithAllocator:engine->allocator];
            id<MTL4ComputeCommandEncoder> enc = [engine->cmdBuf computeCommandEncoder];
            [enc setArgumentTable:engine->argTable];
            beginCBProfile(engine, enc);
            work(enc);
            endCBProfile(engine, enc);
            [enc endEncoding];
            [engine->cmdBuf endCommandBuffer];
            double ms = 0.0;
            if (!commitAndWaitEngine(engine, &ms, &errText)) return false;
            resolveCBProfile(engine, ms);
            totalMs += ms;
            return true;
        };

        // CB0: rgb_nchw -> nhwc_bf16 + conv_in (3->128) + down_blocks.0.res0
        if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
            // rgb -> vaeBuf2_128M [256..262 MiB]
            {
                ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_VAE_ENC_IO_RGB, BarrierKind::Compute);
                VaeRgbParams p{1024u, 1024u};
                uint64_t pGPU = pushVaeParam(engine, p);
                [engine->argTable setAddress:engine->bufRgbShared.gpuAddress atIndex:0];
                [engine->argTable setAddress:engine->vaeBuf2_128M.gpuAddress atIndex:1];
                [engine->argTable setAddress:pGPU atIndex:2];
                [enc setComputePipelineState:engine->psoVaeRgbToNhwc];
                [enc dispatchThreadgroups:MTLSizeMake(1024u / 16u, 1024u / 16u, 1u) threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            }
            // conv_in: vaeBuf2_128M -> vaeBuf0_256M [0..256 MiB]; alias transition for vaeBuf2_128M -> vaeBuf1_256M/vaeResStripA
            {
                ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_VAE_ENC_IO_RGB, BarrierKind::AliasCompute);
                VaeSmallConvParams p{1024u, 1024u, 3u, 128u, 1.0f, 0u};
                uint64_t pGPU = pushVaeParam(engine, p);
                [engine->argTable setAddress:engine->vaeBuf2_128M.gpuAddress atIndex:0];
                [engine->argTable setAddress:(engine->mmapBuf.gpuAddress + engine->vaeEnc.convIn.weightOffset) atIndex:1];
                [engine->argTable setAddress:(engine->mmapBuf.gpuAddress + engine->vaeEnc.convIn.biasOffset) atIndex:2];
                [engine->argTable setAddress:engine->vaeBuf0_256M.gpuAddress atIndex:3];
                [engine->argTable setAddress:pGPU atIndex:4];
                [enc setComputePipelineState:engine->psoVaeConv3x3In3];
                [enc dispatchThreadgroups:MTLSizeMake(1024u / 8u, 1024u / 8u, 128u / 16u) threadsPerThreadgroup:MTLSizeMake(8u, 8u, 4u)];
            }
            if (!useStrip) {
                encodeResnetSameChFull(engine, enc, engine->vaeBuf0_256M, engine->vaeBuf1_256M, engine->vaeBuf2_256M_768, engine->vaeEnc.downRes[0][0], 1024u, 1024u, BarrierKind::Compute);
                encodeResnetSameChFull(engine, enc, engine->vaeBuf0_256M, engine->vaeBuf1_256M, engine->vaeBuf2_256M_768, engine->vaeEnc.downRes[0][1], 1024u, 1024u, BarrierKind::None);
            } else {
                encodeResnet1024StripPass1(engine, enc, engine->vaeBuf0_256M, engine->vaeEnc.downRes[0][0], BarrierKind::Compute);
                encodeResnet1024StripPass2(engine, enc, engine->vaeBuf0_256M, engine->vaeEnc.downRes[0][0], BarrierKind::None);
            }
        })) {
            copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Enc CB0 failed: %@", errText]);
            return report;
        }

        if (useStrip) {
            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                encodeResnet1024StripPass1(engine, enc, engine->vaeBuf0_256M, engine->vaeEnc.downRes[0][1], BarrierKind::Compute);
                encodeResnet1024StripPass2(engine, enc, engine->vaeBuf0_256M, engine->vaeEnc.downRes[0][1], BarrierKind::None);
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Enc CB0b failed: %@", errText]);
                return report;
            }
        }

        // CB1: down0.ds -> down1 -> down2 -> down3 -> mid_block.res0 + mid_block.attn
        if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
            // down_blocks.0.downsamplers.0: 1024x1024x128 [0..256] -> 512x512x128 [256..320] (asym pad 0,1,0,1 -> off=+1,+1!)
            // Alias transition: vaeBuf0_256M [0..256) -> vaeBuf0_128M [0..128) & vaeBuf1_128M [128..256)
            encodeConv3x3(engine, enc, engine->vaeBuf0_256M, engine->vaeBuf2_128M, nil, engine->vaeEnc.downSamplers[0],
                          1024u, 1024u, 512u, 512u, 2u, 1, 1, 0, 0, 0u, BarrierKind::AliasCompute);

            // down_blocks.1: 512x512x128 [256..320] -> 512x512x256 [0..128]
            // Alias transition at end: vaeBuf1_128M [128..256) -> vaeBuf3_64M [128..192)
            encodeResnetShortcutFull(engine, enc, engine->vaeBuf2_128M, engine->vaeBuf0_128M, engine->vaeBuf1_128M, engine->vaeEnc.downRes[1][0], 512u, 512u, BarrierKind::Compute);
            encodeResnetSameChFull(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf1_128M, engine->vaeBuf2_128M, engine->vaeEnc.downRes[1][1], 512u, 512u, BarrierKind::AliasCompute);

            // down_blocks.1.downsamplers.0: 512x512x256 [0..128] -> 256x256x256 [128..160]
            // Alias transition: vaeBuf0_128M [0..128) -> vaeBuf0_64M [0..64) & vaeBuf2_64M [64..128)
            encodeConv3x3(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf3_64M, nil, engine->vaeEnc.downSamplers[1],
                          512u, 512u, 256u, 256u, 2u, 1, 1, 0, 0, 0u, BarrierKind::AliasCompute);

            // down_blocks.2: 256x256x256 [128..160] -> 256x256x512 [0..64]
            encodeResnetShortcutFull(engine, enc, engine->vaeBuf3_64M, engine->vaeBuf0_64M, engine->vaeBuf2_64M, engine->vaeEnc.downRes[2][0], 256u, 256u, BarrierKind::Compute);
            encodeResnetSameChFull(engine, enc, engine->vaeBuf0_64M, engine->vaeBuf2_64M, engine->vaeBuf3_64M, engine->vaeEnc.downRes[2][1], 256u, 256u, BarrierKind::Compute);

            // down_blocks.2.downsamplers.0: 256x256x512 [0..64] -> 128x128x512 [64..80], then blit to aliased vaeBuf0_16M [0..16]
            encodeConv3x3(engine, enc, engine->vaeBuf0_64M, engine->vaeBuf2_64M, nil, engine->vaeEnc.downSamplers[2],
                          256u, 256u, 128u, 128u, 2u, 1, 1, 0, 0, 0u, BarrierKind::AliasBlit);
            [enc copyFromBuffer:engine->vaeBuf2_64M sourceOffset:0 toBuffer:engine->vaeBuf0_16M destinationOffset:0 size:(16u * 1024u * 1024u)];
            encodeAliasBarrier(enc, true);

            // down_blocks.3: 128x128x512 [0..16]
            encodeResnetSameChFull(engine, enc, engine->vaeBuf0_16M, engine->vaeMidNorm, engine->vaeMidOut, engine->vaeEnc.downRes[3][0], 128u, 128u, BarrierKind::Compute);
            encodeResnetSameChFull(engine, enc, engine->vaeBuf0_16M, engine->vaeMidNorm, engine->vaeMidOut, engine->vaeEnc.downRes[3][1], 128u, 128u, BarrierKind::Compute);

            // mid_block.res0 + mid_block.attentions.0
            encodeResnetSameChFull(engine, enc, engine->vaeBuf0_16M, engine->vaeMidNorm, engine->vaeMidOut, engine->vaeEnc.midRes[0], 128u, 128u, BarrierKind::Compute);
            encodeMidAttention(engine, enc, engine->vaeBuf0_16M, engine->vaeEnc.midAttn, BarrierKind::None);
        })) {
            copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Enc CB1 failed: %@", errText]);
            return report;
        }

        if (diagMidAttnOut) {
            if (!snapshotMid128x512NCHW(engine, engine->vaeBuf0_16M, diagMidAttnOut, &errText)) {
                copyErr(report.errorMessage, errText);
                return report;
            }
        }

        // CB2: mid_block.res1 + conv_norm_out + conv_out (512->16 * 0.3611 -> bufZLqShared)
        if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
            encodeResnetSameChFull(engine, enc, engine->vaeBuf0_16M, engine->vaeMidNorm, engine->vaeMidOut, engine->vaeEnc.midRes[1], 128u, 128u, BarrierKind::Compute);
            encodeGNFull(engine, enc, engine->vaeBuf0_16M, engine->vaeBuf0_16M, engine->vaeEnc.convNormOut, 128u, 128u, 1u, BarrierKind::Compute);

            {
                ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_VAE_ENC_IO_RGB, BarrierKind::None);
                VaeSmallConvParams p{128u, 128u, 512u, 16u, kVAEScalingFactor, 0u};
                uint64_t pGPU = pushVaeParam(engine, p);
                [engine->argTable setAddress:engine->vaeBuf0_16M.gpuAddress atIndex:0];
                [engine->argTable setAddress:(engine->mmapBuf.gpuAddress + engine->vaeEnc.convOut.weightOffset) atIndex:1];
                [engine->argTable setAddress:(engine->mmapBuf.gpuAddress + engine->vaeEnc.convOut.biasOffset) atIndex:2];
                [engine->argTable setAddress:engine->bufZLqShared.gpuAddress atIndex:3];
                [engine->argTable setAddress:pGPU atIndex:4];
                [enc setComputePipelineState:engine->psoVaeEncConvOut16];
                [enc dispatchThreadgroups:MTLSizeMake(128u, 128u, 16u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            }
        })) {
            copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Enc CB2 failed: %@", errText]);
            return report;
        }

        if (zLqOutNCHW) {
            std::memcpy(zLqOutNCHW, engine->bufZLqShared.contents, 16u * 128u * 128u * sizeof(float));
        }

        report.succeeded = true;
        report.vaeEncGpuMilliseconds = totalMs;
        report.totalGpuMilliseconds = totalMs;
        return report;
    }
}

UpcelloEngineRunReport upcello_engine_run_vae_decode_tile(
    UpcelloEngineRef engine,
    const float *zHrInNCHW,
    bool forceStrip512MiB,
    float *rgbOutNCHW,
    float *diagMidAttnOut
) {
    UpcelloEngineRunReport report{};
    if (!engine || !engine->hasVAE) {
        copyErr(report.errorMessage, @"VAE not initialized.");
        return report;
    }
    if (engine->poisonedByTimeout) {
        copyErr(report.errorMessage, @"Metal 4.1 engine was retired after a GPU timeout; reload the model.");
        return report;
    }

    @autoreleasepool {
        ProfileSessionScope profileSession(engine, "VAE_Decode");
        engine->activeVaeStage = 1u;
        report.tierId = engine->tierId;
        report.numBlocks = engine->numBlocks;
        report.heapSizeBytes = engine->heapSizeBytes;

        const bool useStrip = forceStrip512MiB || (engine->vaeBuf2_256M_768 == nil);
        double totalMs = 0.0;
        NSString *errText = nil;

        // If caller supplied external zHrInNCHW (standalone decode test), convert to dec_in_nhwc BF16 -> vaeBufDecIn
        if (zHrInNCHW != nullptr) {
            const NSUInteger decInBytes = 128u * 128u * 16u * sizeof(uint16_t);
            id<MTLBuffer> tmpStage = [engine->device newBufferWithLength:decInBytes options:MTLResourceStorageModeShared];
            if (!tmpStage) {
                copyErr(report.errorMessage, @"Failed allocating VAE Dec stage buffer.");
                return report;
            }
            uint16_t *dst = static_cast<uint16_t *>(tmpStage.contents);
            const float invScale = 1.0f / kVAEScalingFactor;
            for (uint32_t y = 0; y < 128u; ++y) {
                for (uint32_t x = 0; x < 128u; ++x) {
                    const uint32_t pix = y * 128u + x;
                    for (uint32_t c = 0; c < 16u; ++c) {
                        dst[pix * 16u + c] = floatToBF16(zHrInNCHW[c * 16384u + pix] * invScale);
                    }
                }
            }
            MTLResidencySetDescriptor *rd = [[MTLResidencySetDescriptor alloc] init];
            rd.initialCapacity = 2;
            NSError *rErr = nil;
            id<MTLResidencySet> tmpRS = [engine->device newResidencySetWithDescriptor:rd error:&rErr];
            if (!tmpRS) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec stage residency set failed: %@", rErr.localizedDescription]);
                return report;
            }
            [tmpRS addAllocation:tmpStage];
            [tmpRS commit];
            [engine->allocator reset];
            [engine->cmdBuf beginCommandBufferWithAllocator:engine->allocator];
            [engine->cmdBuf useResidencySet:tmpRS];
            id<MTL4ComputeCommandEncoder> enc = [engine->cmdBuf computeCommandEncoder];
            [enc copyFromBuffer:tmpStage sourceOffset:0 toBuffer:engine->vaeBufDecIn destinationOffset:0 size:decInBytes];
            [enc endEncoding];
            [engine->cmdBuf endCommandBuffer];
            if (!commitAndWaitEngine(engine, nullptr, &errText, tmpRS)) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec stage upload failed: %@", errText]);
                return report;
            }
        }

        auto runCB = [&](void (^work)(id<MTL4ComputeCommandEncoder>)) -> bool {
            if (checkEngineCancelled(engine)) {
                errText = @"Cancelled";
                return false;
            }
            engine->vaeParamCursor = 0u;
            [engine->allocator reset];
            [engine->cmdBuf beginCommandBufferWithAllocator:engine->allocator];
            id<MTL4ComputeCommandEncoder> enc = [engine->cmdBuf computeCommandEncoder];
            [enc setArgumentTable:engine->argTable];
            beginCBProfile(engine, enc);
            work(enc);
            endCBProfile(engine, enc);
            [enc endEncoding];
            [engine->cmdBuf endCommandBuffer];
            double ms = 0.0;
            if (!commitAndWaitEngine(engine, &ms, &errText)) return false;
            resolveCBProfile(engine, ms);
            totalMs += ms;
            return true;
        };

        // CB0: conv_in (16->512) + mid_block.res0 + mid_block.attn
        if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
            encodeConv3x3(engine, enc, engine->vaeBufDecIn, engine->vaeBuf0_16M, nil, engine->vaeDec.convIn,
                          128u, 128u, 128u, 128u, 1u, 0, 0, 0, 0, 0u, BarrierKind::Compute);
            encodeResnetSameChFull(engine, enc, engine->vaeBuf0_16M, engine->vaeMidNorm, engine->vaeMidOut, engine->vaeDec.midRes[0], 128u, 128u, BarrierKind::Compute);
            encodeMidAttention(engine, enc, engine->vaeBuf0_16M, engine->vaeDec.midAttn, BarrierKind::None);
        })) {
            copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB0 failed: %@", errText]);
            return report;
        }

        if (diagMidAttnOut) {
            if (!snapshotMid128x512NCHW(engine, engine->vaeBuf0_16M, diagMidAttnOut, &errText)) {
                copyErr(report.errorMessage, errText);
                return report;
            }
        }

        // CB1: mid_block.res1 + up_blocks.0 + up_blocks.1 + up_blocks.2 (ends with Y_512 at vaeBuf0_128M [0..128 MiB])
        if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
            encodeResnetSameChFull(engine, enc, engine->vaeBuf0_16M, engine->vaeMidNorm, engine->vaeMidOut, engine->vaeDec.midRes[1], 128u, 128u, BarrierKind::Compute);

            // up_blocks.0: 3x 128x128x512 + upsample -> 256x256x512 [0..64]
            for (int r = 0; r < 3; ++r) {
                encodeResnetSameChFull(engine, enc, engine->vaeBuf0_16M, engine->vaeMidNorm, engine->vaeMidOut, engine->vaeDec.upRes[0][r], 128u, 128u,
                                       (r == 2) ? BarrierKind::AliasCompute : BarrierKind::Compute);
            }
            encodeUpsample2x(engine, enc, engine->vaeBuf0_16M, engine->vaeBuf2_64M, 128u, 128u, 512u, 0u, 256u, BarrierKind::AliasCompute);
            encodeConv3x3(engine, enc, engine->vaeBuf2_64M, engine->vaeBuf0_64M, nil, engine->vaeDec.upSamplers[0],
                          256u, 256u, 256u, 256u, 1u, 0, 0, 0, 0, 0u, BarrierKind::AliasCompute);

            // up_blocks.1: 3x 256x256x512 [0..64] + 4x128-row strip upsample -> 512x512x512 [256..512] (0% conv recompute!)
            for (int r = 0; r < 3; ++r) {
                encodeResnetSameChFull(engine, enc, engine->vaeBuf0_64M, engine->vaeBuf2_64M, engine->vaeBuf3_64M, engine->vaeDec.upRes[1][r], 256u, 256u,
                                       (r == 2) ? BarrierKind::AliasCompute : BarrierKind::Compute);
            }
            for (uint32_t s = 0; s < 4u; ++s) {
                const uint32_t y0 = s * 128u;
                const int32_t u0 = static_cast<int32_t>(y0) - 1;
                encodeUpsample2x(engine, enc, engine->vaeBuf0_64M, engine->vaeUp1Strip, 256u, 256u, 512u, u0, 130u, BarrierKind::Compute);
                encodeConv3x3(engine, enc, engine->vaeUp1Strip, engine->vaeBuf1_256M, nil, engine->vaeDec.upSamplers[1],
                              512u, 130u, 512u, 128u, 1u, 0, 1, static_cast<int32_t>(y0), 0, 0u,
                              (s == 3u) ? BarrierKind::AliasCompute : BarrierKind::Compute);
            }

            // up_blocks.2: res0 (512->256) [256..512] -> [0..128], then res1..2 (256->256) at [0..128]
            // Alias transition after res0: vaeBuf1_256M [256..512) -> vaeBuf2_128M [256..384)
            encodeResnetShortcutFull(engine, enc, engine->vaeBuf1_256M, engine->vaeBuf0_128M, engine->vaeBuf1_128M, engine->vaeDec.upRes[2][0], 512u, 512u, BarrierKind::AliasCompute);
            encodeResnetSameChFull(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf1_128M, engine->vaeBuf2_128M, engine->vaeDec.upRes[2][1], 512u, 512u, BarrierKind::Compute);
            encodeResnetSameChFull(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf1_128M, engine->vaeBuf2_128M, engine->vaeDec.upRes[2][2], 512u, 512u, BarrierKind::None);
        })) {
            copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB1 failed: %@", errText]);
            return report;
        }

        // CB2: Exact 3-pass 16x64-row strip-tiled up_blocks.2.up + up_blocks.3.res0 (Pass 1 + Pass 2)
        // Y_512 stays untouched in vaeBuf0_128M [0..128]; H0_1 is materialized in vaeBuf1_256M_off128 [128..384];
        // strips live in [384..496] (peak 496 MiB <= 512 MiB, 0.000000 seam error!)
        const VaeConv3x3Binding &up2Conv = engine->vaeDec.upSamplers[2];
        const VaeResnetBinding &up3Res0 = engine->vaeDec.upRes[3][0];

        if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
            // Pass 1: Exact global GN1 stats of virtual T0 [1024, 1024, 256] (fixed 66-row zero-padded halo)
            for (uint32_t s = 0; s < 16u; ++s) {
                const uint32_t y0 = s * 64u;
                const int32_t u0 = static_cast<int32_t>(y0) - 1;
                encodeUpsample2x(engine, enc, engine->vaeBuf0_128M, engine->vaeStrip384, 512u, 512u, 256u, u0, 66u, BarrierKind::Compute);
                encodeConv3x3(engine, enc, engine->vaeStrip384, engine->vaeStrip420, nil, up2Conv,
                              1024u, 66u, 1024u, 64u, 1u, 0, 1, 0, 0, 0u, BarrierKind::Compute);
                encodeGNStatsPartial(engine, enc, engine->vaeStrip420, 1024u, 64u, 256u, 0u, s * 4u, BarrierKind::Compute);
            }
            encodeGNStatsFinalize(engine, enc, engine->vaeBufGNMean, engine->vaeBufGNInvStd, 64u, BarrierKind::None);
        })) {
            copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB2a (up2/up3 Pass1) failed: %@", errText]);
            return report;
        }

        if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
            // Pass 2: Materialize H0_1 [1024, 1024, 128] in vaeBuf1_256M_off128, then compute exact global GN2 stats in ONE dispatch!
            for (uint32_t s = 0; s < 16u; ++s) {
                const uint32_t y0 = s * 64u;
                const int32_t t0 = static_cast<int32_t>(y0) - 1;
                const int32_t u0 = static_cast<int32_t>(y0) - 2;

                encodeUpsample2x(engine, enc, engine->vaeBuf0_128M, engine->vaeStrip384, 512u, 512u, 256u, u0, 68u, BarrierKind::Compute);
                encodeConv3x3(engine, enc, engine->vaeStrip384, engine->vaeStrip420, nil, up2Conv,
                              1024u, 68u, 1024u, 66u, 1u, 0, 1, 0, 0, 0u, BarrierKind::Compute);
                encodeGNApply(engine, enc, engine->vaeStrip420, engine->vaeStrip420,
                              engine->vaeBufGNMean, engine->vaeBufGNInvStd, up3Res0.norm1,
                              1024u, 66u, 1u, 0u, 0u, t0, 1024, BarrierKind::Compute);
                encodeConv3x3(engine, enc, engine->vaeStrip420, engine->vaeBuf1_256M_off128, nil, up3Res0.conv1,
                              1024u, 66u, 1024u, 64u, 1u, 0, 1, static_cast<int32_t>(y0), 0, 0u, BarrierKind::Compute);
            }
            // Bit-exact 1-dispatch full-tensor GN2 stats across all 1024 rows of H0_1 (replaces 16 serial 64-row dispatches!)
            encodeGNStatsPartial(engine, enc, engine->vaeBuf1_256M_off128, 1024u, 1024u, 128u, 0u, 0u, BarrierKind::Compute);
            encodeGNStatsFinalize(engine, enc, engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, 64u, BarrierKind::None);
        })) {
            copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB2b (up2/up3 Pass2) failed: %@", errText]);
            return report;
        }

        // CB3: Pass 3 of up2.up + up3.res0 -> T1 in-place over vaeBuf1_256M_off128, then move to vaeBuf0_256M [0..256]
        if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
            // Apply GN2 + SiLU in-place across all 1024 rows of H0_1
            encodeGNApply(engine, enc, engine->vaeBuf1_256M_off128, engine->vaeBuf1_256M_off128,
                          engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, up3Res0.norm2, 1024u, 1024u, 1u,
                          0u, 0u, 0, 0, BarrierKind::Compute);

            const NSUInteger rowBytes128 = 1024u * 128u * sizeof(uint16_t);
            for (uint32_t s = 0; s < 16u; ++s) {
                const uint32_t y0 = s * 64u;
                const uint32_t y1 = y0 + 64u;
                const int32_t u0 = static_cast<int32_t>(y0) - 1;

                // Disjoint paths: gatherStrip (H0_1 + save2Rows -> vaeStrip456) and upsample2x (Y_512 -> vaeStrip384)
                // run concurrently and drain together on one barrier!
                encodeGatherStrip(engine, enc, engine->vaeBuf1_256M_off128, engine->vaeBufSave2Rows, engine->vaeStrip456,
                                  1024u, 1024u, 128u, y0, u0, 66u, (s > 0u) ? 1u : 0u, BarrierKind::None);
                encodeUpsample2x(engine, enc, engine->vaeBuf0_128M, engine->vaeStrip384, 512u, 512u, 256u, u0, 66u,
                                 (s < 15u) ? BarrierKind::Blit : BarrierKind::Compute);

                // Overlap saving H0_1_act[y1 - 1] with up2Conv -> shortcut -> conv2!
                if (s < 15u) {
                    [enc copyFromBuffer:engine->vaeBuf1_256M_off128 sourceOffset:(static_cast<NSUInteger>(y1 - 1u) * rowBytes128)
                               toBuffer:engine->vaeBufSave2Rows destinationOffset:0 size:rowBytes128];
                }

                // Recompute T0[y0..y1] -> shortcut 1x1 into vaeStrip476 [64, 1024, 128], then conv2 (+ into vaeStrip476!)
                encodeConv3x3(engine, enc, engine->vaeStrip384, engine->vaeStrip420, nil, up2Conv,
                              1024u, 66u, 1024u, 64u, 1u, 0, 1, 0, 0, 0u, BarrierKind::Compute);
                encodeConv1x1(engine, enc, engine->vaeStrip420, engine->vaeStrip476, up3Res0.shortcut, 64u * 1024u, 0u, BarrierKind::Compute);
                // Blit barrier drains BOTH conv2 & save1Row before copyStrip overwrites H0_1[y0..y1)!
                encodeConv3x3(engine, enc, engine->vaeStrip456, engine->vaeStrip476, nil, up3Res0.conv2,
                              1024u, 66u, 1024u, 64u, 1u, 0, 1, 0, 0, 1u, BarrierKind::Blit);

                [enc copyFromBuffer:engine->vaeStrip476 sourceOffset:0
                           toBuffer:engine->vaeBuf1_256M_off128 destinationOffset:(static_cast<NSUInteger>(y0) * rowBytes128)
                               size:(64u * rowBytes128)];
                if (s < 15u) {
                    encodeBlitBarrier(enc);
                } else {
                    // Final strip done & Y_512 is now dead: alias transition for vaeBuf0_128M -> vaeBuf0_256M!
                    encodeAliasBarrier(enc, true);
                }
            }
            // Move T1 from [128..384] -> [0..256] safely in two non-overlapping 128 MiB blits!
            [enc copyFromBuffer:engine->vaeBuf1_256M_off128 sourceOffset:0
                       toBuffer:engine->vaeBuf0_256M destinationOffset:0
                           size:(128u * 1024u * 1024u)];
            encodeAliasBarrier(enc, true);
            [enc copyFromBuffer:engine->vaeBuf1_256M_off128 sourceOffset:(128u * 1024u * 1024u)
                       toBuffer:engine->vaeBuf0_256M destinationOffset:(128u * 1024u * 1024u)
                           size:(128u * 1024u * 1024u)];
            engine->cbNeedsEndTimestamp = true;
        })) {
            copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB3 (up2/up3 Pass3) failed: %@", errText]);
            return report;
        }

        // CB4: up_blocks.3.res1 + up_blocks.3.res2 + conv_norm_out + conv_out (128->3 -> bufRgbShared)
        if (!useStrip) {
            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                encodeResnetSameChFull(engine, enc, engine->vaeBuf0_256M, engine->vaeBuf1_256M, engine->vaeBuf2_256M_768, engine->vaeDec.upRes[3][1], 1024u, 1024u, BarrierKind::Compute);
                encodeResnetSameChFull(engine, enc, engine->vaeBuf0_256M, engine->vaeBuf1_256M, engine->vaeBuf2_256M_768, engine->vaeDec.upRes[3][2], 1024u, 1024u, BarrierKind::Compute);
                encodeGNFull(engine, enc, engine->vaeBuf0_256M, engine->vaeBuf0_256M, engine->vaeDec.convNormOut, 1024u, 1024u, 1u, BarrierKind::Compute);

                {
                    ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_VAE_DEC_IO_RGB, BarrierKind::None);
                    VaeSmallConvParams p{1024u, 1024u, 128u, 3u, 1.0f, 0u};
                    uint64_t pGPU = pushVaeParam(engine, p);
                    [engine->argTable setAddress:engine->vaeBuf0_256M.gpuAddress atIndex:0];
                    [engine->argTable setAddress:(engine->mmapBuf.gpuAddress + engine->vaeDec.convOut.weightOffset) atIndex:1];
                    [engine->argTable setAddress:(engine->mmapBuf.gpuAddress + engine->vaeDec.convOut.biasOffset) atIndex:2];
                    [engine->argTable setAddress:engine->bufRgbShared.gpuAddress atIndex:3];
                    [engine->argTable setAddress:pGPU atIndex:4];
                    [enc setComputePipelineState:engine->psoVaeDecConvOutRgb];
                    [enc dispatchThreadgroups:MTLSizeMake(1024u, 1024u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
                }
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB4 (768 MiB) failed: %@", errText]);
                return report;
            }
        } else {
            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                encodeResnet1024StripPass1(engine, enc, engine->vaeBuf0_256M, engine->vaeDec.upRes[3][1], BarrierKind::Compute);
                encodeResnet1024StripPass2(engine, enc, engine->vaeBuf0_256M, engine->vaeDec.upRes[3][1], BarrierKind::None);
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB4a (512 MiB res1) failed: %@", errText]);
                return report;
            }
            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                encodeResnet1024StripPass1(engine, enc, engine->vaeBuf0_256M, engine->vaeDec.upRes[3][2], BarrierKind::Compute);
                encodeResnet1024StripPass2(engine, enc, engine->vaeBuf0_256M, engine->vaeDec.upRes[3][2], BarrierKind::Blit);
                encodeGNFull(engine, enc, engine->vaeBuf0_256M, engine->vaeBuf0_256M, engine->vaeDec.convNormOut, 1024u, 1024u, 1u, BarrierKind::Compute);

                {
                    ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_VAE_DEC_IO_RGB, BarrierKind::None);
                    VaeSmallConvParams p{1024u, 1024u, 128u, 3u, 1.0f, 0u};
                    uint64_t pGPU = pushVaeParam(engine, p);
                    [engine->argTable setAddress:engine->vaeBuf0_256M.gpuAddress atIndex:0];
                    [engine->argTable setAddress:(engine->mmapBuf.gpuAddress + engine->vaeDec.convOut.weightOffset) atIndex:1];
                    [engine->argTable setAddress:(engine->mmapBuf.gpuAddress + engine->vaeDec.convOut.biasOffset) atIndex:2];
                    [engine->argTable setAddress:engine->bufRgbShared.gpuAddress atIndex:3];
                    [engine->argTable setAddress:pGPU atIndex:4];
                    [enc setComputePipelineState:engine->psoVaeDecConvOutRgb];
                    [enc dispatchThreadgroups:MTLSizeMake(1024u, 1024u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
                }
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB4b (512 MiB res2+out) failed: %@", errText]);
                return report;
            }
        }

        if (rgbOutNCHW) {
            std::memcpy(rgbOutNCHW, engine->bufRgbShared.contents, 3u * 1024u * 1024u * sizeof(float));
        }

        report.succeeded = true;
        report.vaeDecGpuMilliseconds = totalMs;
        report.totalGpuMilliseconds = totalMs;
        return report;
    }
}

UpcelloEngineRunReport upcello_engine_run_full_tile(
    UpcelloEngineRef engine,
    const float *rgbInNCHW,
    float timestep,
    uint32_t bakedTimestepIndex,
    bool forceStrip512MiB,
    float *rgbOutNCHW
) {
    UpcelloEngineRunReport report{};
    if (!engine || !engine->hasVAE) {
        copyErr(report.errorMessage, @"Engine/VAE not initialized.");
        return report;
    }
    if (engine->poisonedByTimeout) {
        copyErr(report.errorMessage, @"Metal 4.1 engine was retired after a GPU timeout; reload the model.");
        return report;
    }

    ProfileSessionScope profileSession(engine, "Full_Tile_E2E", true);

    // Stage 1: VAE Encoder -> writes z_lq directly into engine->bufZLqShared
    UpcelloEngineRunReport encRep = upcello_engine_run_vae_encode_tile(engine, rgbInNCHW, forceStrip512MiB, nullptr, nullptr);
    if (!encRep.succeeded) return encRep;

    // Stage 2: 50-Block DiT + 1-Step Rectified Flow -> reads bufZLqShared, writes dec_in_nhwc directly into engine->vaeBufDecIn!
    UpcelloEngineRunReport ditRep = upcello_engine_run_dit_tile(
        engine,
        static_cast<const float *>(engine->bufZLqShared.contents),
        timestep,
        bakedTimestepIndex,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr
    );
    if (!ditRep.succeeded) return ditRep;

    // Stage 3: VAE Decoder -> reads engine->vaeBufDecIn directly (zHrInNCHW == nullptr), writes rgb into bufRgbShared!
    UpcelloEngineRunReport decRep = upcello_engine_run_vae_decode_tile(engine, nullptr, forceStrip512MiB, rgbOutNCHW, nullptr);
    if (!decRep.succeeded) return decRep;

    report.succeeded = true;
    report.tierId = engine->tierId;
    report.numBlocks = engine->numBlocks;
    report.heapSizeBytes = engine->heapSizeBytes;
    report.vaeEncGpuMilliseconds = encRep.vaeEncGpuMilliseconds;
    report.ditGpuMilliseconds = ditRep.ditGpuMilliseconds;
    report.vaeDecGpuMilliseconds = decRep.vaeDecGpuMilliseconds;
    report.totalGpuMilliseconds = encRep.vaeEncGpuMilliseconds + ditRep.ditGpuMilliseconds + decRep.vaeDecGpuMilliseconds;
    return report;
}

#else /* TARGET_OS_SIMULATOR */

#include <cstdio>

UpcelloEngineRunReport upcello_engine_run_vae_encode_tile(
    UpcelloEngineRef /* engine */,
    const float * /* rgbInNCHW */,
    bool /* forceStrip512MiB */,
    float * /* zLqOutNCHW */,
    float * /* diagMidAttnOut */
) {
    UpcelloEngineRunReport report{};
    std::snprintf(
        report.errorMessage,
        sizeof(report.errorMessage),
        "Metal 4.1 Apple10 GPU hardware is unavailable in the iOS Simulator."
    );
    return report;
}

UpcelloEngineRunReport upcello_engine_run_vae_decode_tile(
    UpcelloEngineRef /* engine */,
    const float * /* zHrInNCHW */,
    bool /* forceStrip512MiB */,
    float * /* rgbOutNCHW */,
    float * /* diagMidAttnOut */
) {
    UpcelloEngineRunReport report{};
    std::snprintf(
        report.errorMessage,
        sizeof(report.errorMessage),
        "Metal 4.1 Apple10 GPU hardware is unavailable in the iOS Simulator."
    );
    return report;
}

UpcelloEngineRunReport upcello_engine_run_full_tile(
    UpcelloEngineRef /* engine */,
    const float * /* rgbInNCHW */,
    float /* timestep */,
    uint32_t /* bakedTimestepIndex */,
    bool /* forceStrip512MiB */,
    float * /* rgbOutNCHW */
) {
    UpcelloEngineRunReport report{};
    std::snprintf(
        report.errorMessage,
        sizeof(report.errorMessage),
        "Metal 4.1 Apple10 GPU hardware is unavailable in the iOS Simulator."
    );
    return report;
}

#endif /* !TARGET_OS_SIMULATOR */
