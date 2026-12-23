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

id<MTLTensor> getOrRegisterTensor4DI8(
    UpcelloMetal4EngineOpaque *eng,
    id<MTLBuffer> buf,
    uint32_t C,
    uint32_t W,
    uint32_t H,
    NSError **outError
) {
    if (!buf) return nil;
    // rank = 20u distinguishes INT8 4D views from BF16 4D (4u) & 2D (2u) in vaeTensorCache
    VaeTensorKey key{(__bridge const void *)buf, 20u, C, W, H};
    auto it = eng->vaeTensorCache.find(key);
    if (it != eng->vaeTensorCache.end()) {
        return it->second;
    }
    MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
    td.dataType = MTLTensorDataTypeInt8;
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

id<MTLTensor> getOrRegisterTensor2DI8(
    UpcelloMetal4EngineOpaque *eng,
    id<MTLBuffer> buf,
    uint32_t d0,
    uint32_t d1,
    NSError **outError
) {
    if (!buf) return nil;
    // rank = 22u distinguishes INT8 2D views from BF16 2D (2u), BF16 4D (4u), & INT8 4D (20u)
    VaeTensorKey key{(__bridge const void *)buf, 22u, d0, d1, 0u};
    auto it = eng->vaeTensorCache.find(key);
    if (it != eng->vaeTensorCache.end()) {
        return it->second;
    }
    MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
    td.dataType = MTLTensorDataTypeInt8;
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

// Phase 1/2 VAE configuration constants (empirically verified on live Apple M6)
constexpr uint32_t kVaeMidAttnSplitKV768  = 4u;    // A/B winner on M6: 8-SG C=4 (74.5 ms) beats C=1 (99.5 ms) & 16-SG (38.1 ms)
constexpr uint32_t kVaeMidAttnSplitKV512  = 8u;    // 512 MiB iOS L2-pinned Split-KV (4 MiB K+V/chunk)
constexpr int32_t  kVaeUpConv2x2BaseOff   = 0;     // Empirically verified on M6 (63.83 dB standalone / 48.47 dB Ref E2E, 0 border err)

constexpr uint32_t kVaeConvOTileHost      = 128u;
constexpr uint32_t kVaeConvWTileHost      = 16u;
constexpr uint32_t kVaeConvHTileHost      = 8u;
constexpr uint32_t kVaeConvThreadsHost    = 256u;  // 8 SGs * 32

constexpr uint32_t kVaeUpConvOTileHost    = 64u;
constexpr uint32_t kVaeUpConvWTileHost    = 16u;
constexpr uint32_t kVaeUpConvHTileHost    = 8u;
constexpr uint32_t kVaeUpConvThreadsHost  = 256u;  // 8 SGs * 32

// Keep the PSO specialization and dispatch grid in lockstep. The spatial
// partition of each fused GroupNorm partial must remain exactly 16 x 8.
struct VaeConvTile {
    uint32_t channels;
    uint32_t height;
    uint32_t threads;

    bool compact() const { return threads != kVaeConvThreadsHost; }
};

VaeConvTile vaeConvTile(const UpcelloMetal4EngineOpaque *eng, bool isInt8, bool emitGN) {
    if (eng->useMacVAESchedule) {
        if (isInt8) return {64u, kVaeConvHTileHost, 128u};
        if (!emitGN) return {kVaeConvOTileHost, 4u, 128u};
    }
    return {kVaeConvOTileHost, kVaeConvHTileHost, kVaeConvThreadsHost};
}

inline const UpcelloMetal4EngineOpaque::VaeInt8WeightEntry *lookupConvI8(
    const UpcelloMetal4EngineOpaque *eng,
    const VaeConv3x3Binding &conv
) {
    if (!eng || kOfflineReference || eng->vaeConvI8Map.empty()) return nullptr;
    auto it = eng->vaeConvI8Map.find(conv.weightOffset);
    return (it != eng->vaeConvI8Map.end()) ? &it->second : nullptr;
}

inline uint64_t absMax16GPU(const UpcelloMetal4EngineOpaque *eng, uint32_t slot) {
    return eng->vaeBufActScales.gpuAddress + static_cast<uint64_t>(slot % 3u) * 256u;
}

inline uint64_t actScaleGPU(const UpcelloMetal4EngineOpaque *eng, uint32_t slot) {
    return eng->vaeBufActScales.gpuAddress + static_cast<uint64_t>(3u + (slot & 1u)) * 256u;
}

// V3c SLC-resident ping-pong strip & V3b fused GN_stats knobs (A/B verified on live Apple M6)
// Decoder fused GN_stats eliminates 21 standalone GN_stats passes (-25 ms, <0.02 dB vs bit-exact BF16).
// Encoder stays on standalone row-block GN_stats so z_lq matches Phase 1 bit-for-bit (0.000000 diff,
// preserving Reference >= 48.45 dB & Studio >= 43.91 dB E2E through 50-block DiT).
constexpr bool kVaeUseStrip64On1024_768M  = true;
constexpr bool kVaeUseStrip32On512        = true;
constexpr bool kVaeUseFusedGNStatsEnc     = false;
constexpr bool kVaeUseFusedGNStatsDec     = true;

// Phase 2 V3b extended param structs (mirror UpcelloVAEKernels.metal without modifying shared header structs)
struct VaeConvParamsV3 {
    int32_t  offX;
    int32_t  offY;
    int32_t  W_out;
    int32_t  H_out;
    int32_t  O_total;
    int32_t  dstYOffset;
    int32_t  resYOffset;
    uint32_t epilogueMode;
    uint32_t gnBlockOffset;
    uint32_t gnNumXTiles;
    uint32_t reserved0;
    uint32_t reserved1;
};

struct VaeUpConv2x2ParamsV3 {
    int32_t  baseOff;
    int32_t  srcYStart;
    int32_t  srcHOut;
    int32_t  dstYOffset;
    int32_t  O_total;
    uint32_t gnBlockOffset;
    uint32_t gnNumXTiles;
    uint32_t reserved;
};

MTLFunctionConstantValues *makeVAEConvConstants(uint32_t epilogueMode, bool emitGN, bool compact) {
    MTLFunctionConstantValues *vals = [[MTLFunctionConstantValues alloc] init];
    [vals setConstantValue:&compact type:MTLDataTypeBool atIndex:2];
    [vals setConstantValue:&epilogueMode type:MTLDataTypeUInt atIndex:0];
    [vals setConstantValue:&emitGN type:MTLDataTypeBool atIndex:1];
    return vals;
}

MTLFunctionConstantValues *makeVAEUpConvConstants(bool emitGN) {
    MTLFunctionConstantValues *vals = [[MTLFunctionConstantValues alloc] init];
    [vals setConstantValue:&emitGN type:MTLDataTypeBool atIndex:1];
    return vals;
}

id<MTLComputePipelineState> conv3x3PSOFor(
    UpcelloMetal4EngineOpaque *eng,
    uint32_t srcW,
    uint32_t srcH,
    uint32_t stride,
    uint32_t epilogueMode,
    bool emitGN
) {
    const uint32_t gnIdx = emitGN ? 1u : 0u;
    if (stride == 1u) {
        if (srcW == 128u  && srcH == 128u  && epilogueMode < 2u) return eng->psoVaeConvS1_128_ep[epilogueMode][gnIdx];
        if (srcW == 256u  && srcH == 256u  && epilogueMode < 2u) return eng->psoVaeConvS1_256_ep[epilogueMode][gnIdx];
        if (srcW == 512u  && srcH == 512u  && epilogueMode < 3u) return eng->psoVaeConvS1_512_ep[epilogueMode][gnIdx];
        if (srcW == 512u  && srcH == 34u   && epilogueMode < 3u) return eng->psoVaeConvS1_512x34_ep[epilogueMode][gnIdx];
        if (srcW == 1024u && srcH == 1024u && epilogueMode < 2u) return eng->psoVaeConvS1_1024_ep[epilogueMode][gnIdx];
        if (srcW == 1024u && srcH == 66u   && epilogueMode < 2u) return eng->psoVaeConvS1_1024x66_ep[epilogueMode][gnIdx];
        if (srcW == 1024u && srcH == 34u   && epilogueMode < 2u) return eng->psoVaeConvS1_1024x34_ep[epilogueMode][gnIdx];
        if (srcW == 1024u && srcH == 18u   && epilogueMode < 1u) return eng->psoVaeConvS1_1024x18_ep[epilogueMode][gnIdx];
        if (srcW == 1024u && srcH == 960u  && epilogueMode < 2u) return eng->psoVaeConvS1_1024x960_ep[epilogueMode][gnIdx];
        return nil;
    } else if (stride == 2u && epilogueMode == 0u) {
        if (srcW == 256u  && srcH == 256u)  return eng->psoVaeConvS2_256_ep[0][gnIdx];
        if (srcW == 512u  && srcH == 512u)  return eng->psoVaeConvS2_512_ep[0][gnIdx];
        if (srcW == 1024u && srcH == 1024u) return eng->psoVaeConvS2_1024_ep[0][gnIdx];
        return nil;
    }
    return nil;
}

id<MTLComputePipelineState> conv3x3I8PSOFor(
    UpcelloMetal4EngineOpaque *eng,
    uint32_t srcW,
    uint32_t srcH,
    uint32_t epilogueMode,
    bool emitGN
) {
    const uint32_t gnIdx = emitGN ? 1u : 0u;
    if (srcW == 128u  && srcH == 128u && epilogueMode < 2u) return eng->psoVaeConvI8S1_128_ep[epilogueMode][gnIdx];
    if (srcW == 256u  && srcH == 256u && epilogueMode < 2u) return eng->psoVaeConvI8S1_256_ep[epilogueMode][gnIdx];
    if (srcW == 512u  && srcH == 512u && epilogueMode < 3u) return eng->psoVaeConvI8S1_512_ep[epilogueMode][gnIdx];
    if (srcW == 512u  && srcH == 34u  && epilogueMode < 3u) return eng->psoVaeConvI8S1_512x34_ep[epilogueMode][gnIdx];
    if (srcW == 1024u && srcH == 66u  && epilogueMode < 2u) return eng->psoVaeConvI8S1_1024x66_ep[epilogueMode][gnIdx];
    if (srcW == 1024u && srcH == 34u  && epilogueMode < 2u) return eng->psoVaeConvI8S1_1024x34_ep[epilogueMode][gnIdx];
    return nil;
}

inline uint32_t vaeBucket(const UpcelloMetal4EngineOpaque *eng, uint32_t encBucket, uint32_t decBucket) {
    return (eng && eng->activeVaeStage == 1u) ? decBucket : encBucket;
}

inline uint32_t gnRowsPerBlockFor(uint32_t W, uint32_t H) {
    return (W == 128u && H == 128u) ? 2u : 4u;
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
    const uint32_t rowsPerBlk = gnRowsPerBlockFor(W, H);
    const uint32_t numBlocks = (H + rowsPerBlk - 1u) / rowsPerBlk;
    GNParams p{W, H, C, blockOffset, 0u, 0u, srcRowOffset, 0u, 0, 0, rowsPerBlk, 0u};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setAddress:inBuf.gpuAddress atIndex:0];
    [eng->argTable setAddress:eng->vaeBufGNPartials.gpuAddress atIndex:1];
    [eng->argTable setAddress:pGPU atIndex:2];
    [enc setComputePipelineState:eng->psoVaeGNPartialV2];
    [enc dispatchThreadgroups:MTLSizeMake(numBlocks, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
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
    GNParams p{0u, 0u, 0u, 0u, totalBlocks, 0u, 0u, 0u, 0, 0, 0u, 0u};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setAddress:eng->vaeBufGNPartials.gpuAddress atIndex:0];
    [eng->argTable setAddress:meanBuf.gpuAddress atIndex:1];
    [eng->argTable setAddress:invStdBuf.gpuAddress atIndex:2];
    [eng->argTable setAddress:pGPU atIndex:3];
    [enc setComputePipelineState:eng->psoVaeGNFinalize];
    [enc dispatchThreadgroups:MTLSizeMake(32u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

void encodeGNStatsFinalize256(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> partialsBuf,
    id<MTLBuffer> meanBuf,
    id<MTLBuffer> invStdBuf,
    uint32_t totalBlocks,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    ScopedGpuProfile _prof(eng, enc, vaeBucket(eng, UPCELLO_PROF_VAE_ENC_GROUPNORM, UPCELLO_PROF_VAE_DEC_GROUPNORM), trailingBarrier);
    GNParams p{0u, 0u, 0u, 0u, totalBlocks, 0u, 0u, 0u, 0, 0, 0u, 0u};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setAddress:partialsBuf.gpuAddress atIndex:0];
    [eng->argTable setAddress:meanBuf.gpuAddress atIndex:1];
    [eng->argTable setAddress:invStdBuf.gpuAddress atIndex:2];
    [eng->argTable setAddress:pGPU atIndex:3];
    [enc setComputePipelineState:eng->psoVaeGNFinalize256];
    [enc dispatchThreadgroups:MTLSizeMake(32u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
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
    GNParams p{W, H, norm.channels, 0u, 0u, applySiLU, srcRowOffset, dstRowOffset, globalYStart, globalH, 0u, 0u};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setAddress:inBuf.gpuAddress atIndex:0];
    [eng->argTable setAddress:outBuf.gpuAddress atIndex:1];
    [eng->argTable setAddress:meanBuf.gpuAddress atIndex:2];
    [eng->argTable setAddress:invStdBuf.gpuAddress atIndex:3];
    [eng->argTable setAddress:(mmapGPU + norm.weightOffset) atIndex:4];
    [eng->argTable setAddress:(mmapGPU + norm.biasOffset) atIndex:5];
    [eng->argTable setAddress:pGPU atIndex:6];
    [enc setComputePipelineState:eng->psoVaeGNApply];
    const uint32_t vecPerPix = norm.channels >> 2;
    [enc dispatchThreadgroups:MTLSizeMake((vecPerPix + 31u) / 32u, (W + 7u) / 8u, H)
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
    const uint32_t rowsPerBlk = gnRowsPerBlockFor(W, H);
    const uint32_t totalBlocks = (H + rowsPerBlk - 1u) / rowsPerBlk;
    encodeGNStatsPartial(eng, enc, inBuf, W, H, norm.channels, 0u, 0u, BarrierKind::Compute);
    encodeGNStatsFinalize(eng, enc, eng->vaeBufGNMean, eng->vaeBufGNInvStd, totalBlocks, BarrierKind::Compute);
    encodeGNApply(eng, enc, inBuf, outBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, norm, W, H, applySiLU, 0u, 0u, 0, 0, trailingBarrier);
}

void encodeUpConv2x2(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> inBuf,
    id<MTLBuffer> outBuf,
    uint32_t upIdx,
    uint32_t srcW,
    uint32_t srcH,
    int32_t srcYStart,
    uint32_t srcHOut,
    int32_t dstYOffset,
    BarrierKind trailingBarrier = BarrierKind::Compute,
    id<MTLBuffer> gnPartialsBuf = nil,
    uint32_t gnBlockOffset = 0u
) {
    NSError *err = nil;
    const VaeConv3x3Binding &conv = eng->vaeDec.upSamplers[upIdx];
    id<MTLTensor> tIn = getOrRegisterTensor4D(eng, inBuf, conv.inCh, srcW, srcH, &err);
    const bool emitGN = (gnPartialsBuf != nil);
    const uint32_t oTile = (srcW == 256u) ? 128u : kVaeUpConvOTileHost;
    const uint32_t wTile = (srcW == 256u) ? 8u   : kVaeUpConvWTileHost;
    const uint32_t hTile = kVaeUpConvHTileHost;
    const uint32_t gnNumXTiles = (srcW + wTile - 1u) / wTile;
    VaeUpConv2x2ParamsV3 p{
        kVaeUpConv2x2BaseOff,
        srcYStart,
        static_cast<int32_t>(srcHOut),
        dstYOffset,
        static_cast<int32_t>(conv.outCh),
        gnBlockOffset,
        gnNumXTiles,
        0u
    };
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setResource:tIn.gpuResourceID atBufferIndex:0];
    [eng->argTable setResource:eng->vaeFoldedUpTensors[upIdx][0].gpuResourceID atBufferIndex:1];
    [eng->argTable setResource:eng->vaeFoldedUpTensors[upIdx][1].gpuResourceID atBufferIndex:2];
    [eng->argTable setResource:eng->vaeFoldedUpTensors[upIdx][2].gpuResourceID atBufferIndex:3];
    [eng->argTable setResource:eng->vaeFoldedUpTensors[upIdx][3].gpuResourceID atBufferIndex:4];
    [eng->argTable setAddress:outBuf.gpuAddress atIndex:5];
    [eng->argTable setAddress:(eng->mmapBuf.gpuAddress + conv.biasOffset) atIndex:6];
    [eng->argTable setAddress:pGPU atIndex:7];
    [eng->argTable setAddress:(emitGN ? gnPartialsBuf.gpuAddress : eng->vaeBufGNPartials.gpuAddress) atIndex:8];
    id<MTLComputePipelineState> pso = emitGN
        ? ((srcW == 128u) ? eng->psoVaeUpConv2x2_128_gn
                          : (srcW == 256u) ? eng->psoVaeUpConv2x2_256_gn
                                           : eng->psoVaeUpConv2x2_512_gn)
        : ((srcW == 128u) ? eng->psoVaeUpConv2x2_128
                          : (srcW == 256u) ? eng->psoVaeUpConv2x2_256
                                           : eng->psoVaeUpConv2x2_512);
    if (!pso) {
        __builtin_trap();
    }
    ScopedGpuProfile _prof(eng, enc, UPCELLO_PROF_VAE_DEC_CONV3X3, trailingBarrier);
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake((conv.outCh + oTile - 1u) / oTile,
                                          gnNumXTiles,
                                          (srcHOut + hTile - 1u) / hTile)
        threadsPerThreadgroup:MTLSizeMake(kVaeUpConvThreadsHost, 1u, 1u)];
}

void encodeQuant64AndGNStats(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> srcBF16,
    id<MTLBuffer> dstI8,
    id<MTLBuffer> dstScales,
    uint32_t W,
    uint32_t H,
    uint32_t C,
    uint32_t dstRowOffset,
    uint32_t blockOffset,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    ScopedGpuProfile _prof(eng, enc, vaeBucket(eng, UPCELLO_PROF_VAE_ENC_GROUPNORM, UPCELLO_PROF_VAE_DEC_GROUPNORM), trailingBarrier);
    const uint32_t rowsPerBlk = 4u;
    const uint32_t numBlocks = (H + rowsPerBlk - 1u) / rowsPerBlk;
    VaeQuant64Params p{W, H, C, dstRowOffset, blockOffset, rowsPerBlk, 0u, 0u};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setAddress:srcBF16.gpuAddress atIndex:0];
    [eng->argTable setAddress:dstI8.gpuAddress atIndex:1];
    [eng->argTable setAddress:dstScales.gpuAddress atIndex:2];
    [eng->argTable setAddress:eng->vaeBufGNPartials.gpuAddress atIndex:3];
    [eng->argTable setAddress:pGPU atIndex:4];
    [enc setComputePipelineState:eng->psoVaeQuant64AndGNStats];
    [enc dispatchThreadgroups:MTLSizeMake(numBlocks, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

void encodeDequant64GatherStrip(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> mainI8,
    id<MTLBuffer> mainScales,
    id<MTLBuffer> savedI8,
    id<MTLBuffer> savedScales,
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
    ScopedGpuProfile _prof(eng, enc, UPCELLO_PROF_VAE_DEC_UPSAMPLE_STRIP, trailingBarrier);
    VaeDequantStripParams p{W, totalH, C, outYStart, gatherYStart, gatherRows, savedCount, 0u};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setAddress:mainI8.gpuAddress atIndex:0];
    [eng->argTable setAddress:mainScales.gpuAddress atIndex:1];
    [eng->argTable setAddress:savedI8.gpuAddress atIndex:2];
    [eng->argTable setAddress:savedScales.gpuAddress atIndex:3];
    [eng->argTable setAddress:dstStrip.gpuAddress atIndex:4];
    [eng->argTable setAddress:pGPU atIndex:5];
    [enc setComputePipelineState:eng->psoVaeDequant64GatherStrip];
    const uint32_t vecPerPix = C >> 2;
    [enc dispatchThreadgroups:MTLSizeMake((vecPerPix + 31u) / 32u, (W + 7u) / 8u, gatherRows)
        threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
}

void encodeDequant64GNApplyStrip(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> mainI8,
    id<MTLBuffer> mainScales,
    id<MTLBuffer> dstStrip,
    id<MTLBuffer> meanBuf,
    id<MTLBuffer> invStdBuf,
    const VaeNormBinding &norm,
    uint32_t W,
    uint32_t totalH,
    int32_t gatherYStart,
    uint32_t gatherRows,
    uint32_t applySiLU,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    ScopedGpuProfile _prof(eng, enc, vaeBucket(eng, UPCELLO_PROF_VAE_ENC_GROUPNORM, UPCELLO_PROF_VAE_DEC_GROUPNORM), trailingBarrier);
    const uint64_t mmapGPU = eng->mmapBuf.gpuAddress;
    VaeDequantStripParams p{W, totalH, norm.channels, 0u, gatherYStart, gatherRows, 0u, applySiLU};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setAddress:mainI8.gpuAddress atIndex:0];
    [eng->argTable setAddress:mainScales.gpuAddress atIndex:1];
    [eng->argTable setAddress:dstStrip.gpuAddress atIndex:2];
    [eng->argTable setAddress:meanBuf.gpuAddress atIndex:3];
    [eng->argTable setAddress:invStdBuf.gpuAddress atIndex:4];
    [eng->argTable setAddress:(mmapGPU + norm.weightOffset) atIndex:5];
    [eng->argTable setAddress:(mmapGPU + norm.biasOffset) atIndex:6];
    [eng->argTable setAddress:pGPU atIndex:7];
    [enc setComputePipelineState:eng->psoVaeDequant64GNApplyStrip];
    const uint32_t vecPerPix = norm.channels >> 2;
    [enc dispatchThreadgroups:MTLSizeMake((vecPerPix + 31u) / 32u, (W + 7u) / 8u, gatherRows)
        threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
}

void encodeDecoderGNConvOutRgb(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> xBuf,
    BarrierKind trailingBarrier = BarrierKind::None,
    bool hasPrecomputedGN = false
) {
    // 1. Exact global GN stats on xBuf [1024, 1024, 128] (skipped when fused into up3.res2.conv2!)
    if (!hasPrecomputedGN) {
        encodeGNStatsPartial(eng, enc, xBuf, 1024u, 1024u, 128u, 0u, 0u, BarrierKind::Compute);
        encodeGNStatsFinalize(eng, enc, eng->vaeBufGNMean, eng->vaeBufGNInvStd, 256u, BarrierKind::Compute);
    }

    // 2. Fused GN+SiLU + 3x3 conv_out (128 -> 3 RGB NCHW FP32 [0,1]) with 8x8 TG halo sharing!
    ScopedGpuProfile _prof(eng, enc, UPCELLO_PROF_VAE_DEC_IO_RGB, trailingBarrier);
    const uint64_t mmapGPU = eng->mmapBuf.gpuAddress;
    VaeSmallConvParams p{1024u, 1024u, 128u, 3u, 1.0f, 0u};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setAddress:xBuf.gpuAddress atIndex:0];
    [eng->argTable setAddress:eng->vaeBufGNMean.gpuAddress atIndex:1];
    [eng->argTable setAddress:eng->vaeBufGNInvStd.gpuAddress atIndex:2];
    [eng->argTable setAddress:(mmapGPU + eng->vaeDec.convNormOut.weightOffset) atIndex:3];
    [eng->argTable setAddress:(mmapGPU + eng->vaeDec.convNormOut.biasOffset) atIndex:4];
    [eng->argTable setAddress:(mmapGPU + eng->vaeDec.convOut.weightOffset) atIndex:5];
    [eng->argTable setAddress:(mmapGPU + eng->vaeDec.convOut.biasOffset) atIndex:6];
    [eng->argTable setAddress:eng->bufRgbShared.gpuAddress atIndex:7];
    [eng->argTable setAddress:pGPU atIndex:8];
    [enc setComputePipelineState:eng->psoVaeDecGNConvOutRgb];
    [enc dispatchThreadgroups:MTLSizeMake(1024u / 8u, 1024u / 8u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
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
    BarrierKind trailingBarrier = BarrierKind::Compute,
    uint32_t totalDstH = 0u,
    uint32_t totalResH = 0u,
    id<MTLBuffer> gnPartialsBuf = nil,
    uint32_t gnBlockOffset = 0u
) {
    NSError *err = nil;
    const uint32_t dTenH = (totalDstH > 0u) ? totalDstH : dstH;
    const uint32_t rTenH = (totalResH > 0u) ? totalResH : dTenH;
    id<MTLTensor> tIn  = getOrRegisterTensor4D(eng, inBuf, conv.inCh, srcW, srcH, &err);
    id<MTLTensor> tOut = getOrRegisterTensor4D(eng, outBuf, conv.outCh, dstW, dTenH, &err);
    id<MTLTensor> tRes = (resBuf != nil)
        ? getOrRegisterTensor4D(eng, resBuf, conv.outCh, dstW, rTenH, &err)
        : tOut;
    const bool emitGN = (gnPartialsBuf != nil);
    const uint32_t gnNumXTiles = (dstW + kVaeConvWTileHost - 1u) / kVaeConvWTileHost;
    const uint64_t mmapGPU = eng->mmapBuf.gpuAddress;
    VaeConvParamsV3 p{
        offX, offY,
        static_cast<int32_t>(dstW),
        static_cast<int32_t>(dstH),
        static_cast<int32_t>(conv.outCh),
        dstYOffset, resYOffset, epilogueMode,
        gnBlockOffset, gnNumXTiles, 0u, 0u
    };
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setResource:tIn.gpuResourceID atBufferIndex:0];
    [eng->argTable setResource:conv.weightTensor.gpuResourceID atBufferIndex:1];
    [eng->argTable setResource:tOut.gpuResourceID atBufferIndex:2];
    [eng->argTable setAddress:(mmapGPU + conv.biasOffset) atIndex:3];
    [eng->argTable setResource:tRes.gpuResourceID atBufferIndex:4];
    [eng->argTable setAddress:pGPU atIndex:5];
    [eng->argTable setAddress:(emitGN ? gnPartialsBuf.gpuAddress : eng->vaeBufGNPartials.gpuAddress) atIndex:6];
    [eng->argTable setAddress:outBuf.gpuAddress atIndex:7];
    id<MTLComputePipelineState> convPSO = conv3x3PSOFor(eng, srcW, srcH, stride, epilogueMode, emitGN);
    if (!convPSO) {
        __builtin_trap();
    }
    ScopedGpuProfile _prof(eng, enc, vaeBucket(eng, UPCELLO_PROF_VAE_ENC_CONV3X3, UPCELLO_PROF_VAE_DEC_CONV3X3), trailingBarrier);
    [enc setComputePipelineState:convPSO];
    const auto tile = vaeConvTile(eng, /*isInt8=*/false, emitGN);
    [enc dispatchThreadgroups:MTLSizeMake((conv.outCh + tile.channels - 1u) / tile.channels,
                                          gnNumXTiles,
                                          (dstH + tile.height - 1u) / tile.height)
        threadsPerThreadgroup:MTLSizeMake(tile.threads, 1u, 1u)];
}

void encodeGNSiLUAbsMax16(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> inBuf,
    id<MTLBuffer> meanBuf,
    id<MTLBuffer> invStdBuf,
    const VaeNormBinding &norm,
    uint32_t W,
    uint32_t H,
    uint32_t applySiLU,
    uint32_t srcRowOffset,
    int32_t globalYStart,
    int32_t globalH,
    uint32_t absMaxSlot,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    ScopedGpuProfile _prof(eng, enc, vaeBucket(eng, UPCELLO_PROF_VAE_ENC_GROUPNORM, UPCELLO_PROF_VAE_DEC_GROUPNORM), trailingBarrier);
    const uint64_t mmapGPU = eng->mmapBuf.gpuAddress;
    GNParams p{W, H, norm.channels, 0u, 0u, applySiLU, srcRowOffset, 0u, globalYStart, globalH, 0u, 0u};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setAddress:inBuf.gpuAddress atIndex:0];
    [eng->argTable setAddress:meanBuf.gpuAddress atIndex:1];
    [eng->argTable setAddress:invStdBuf.gpuAddress atIndex:2];
    [eng->argTable setAddress:(mmapGPU + norm.weightOffset) atIndex:3];
    [eng->argTable setAddress:(mmapGPU + norm.biasOffset) atIndex:4];
    [eng->argTable setAddress:absMax16GPU(eng, absMaxSlot) atIndex:5];
    [eng->argTable setAddress:pGPU atIndex:6];
    [enc setComputePipelineState:eng->psoVaeGNSiLUAbsMax32];
    [enc dispatchThreadgroups:MTLSizeMake(32u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

void encodeGNApplyQuantI8(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> inBuf,
    id<MTLBuffer> outI8Buf,
    id<MTLBuffer> meanBuf,
    id<MTLBuffer> invStdBuf,
    const VaeNormBinding &norm,
    uint32_t W,
    uint32_t H,
    uint32_t applySiLU,
    uint32_t srcRowOffset,
    uint32_t dstRowOffset,
    int32_t globalYStart,
    int32_t globalH,
    uint32_t absMaxSlot,
    uint32_t actScaleSlot,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    ScopedGpuProfile _prof(eng, enc, vaeBucket(eng, UPCELLO_PROF_VAE_ENC_GROUPNORM, UPCELLO_PROF_VAE_DEC_GROUPNORM), trailingBarrier);
    const uint64_t mmapGPU = eng->mmapBuf.gpuAddress;
    GNParams p{W, H, norm.channels, 0u, 0u, applySiLU, srcRowOffset, dstRowOffset, globalYStart, globalH, 0u, 0u};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setAddress:inBuf.gpuAddress atIndex:0];
    [eng->argTable setAddress:outI8Buf.gpuAddress atIndex:1];
    [eng->argTable setAddress:meanBuf.gpuAddress atIndex:2];
    [eng->argTable setAddress:invStdBuf.gpuAddress atIndex:3];
    [eng->argTable setAddress:(mmapGPU + norm.weightOffset) atIndex:4];
    [eng->argTable setAddress:(mmapGPU + norm.biasOffset) atIndex:5];
    [eng->argTable setAddress:absMax16GPU(eng, absMaxSlot) atIndex:6];
    [eng->argTable setAddress:actScaleGPU(eng, actScaleSlot) atIndex:7];
    [eng->argTable setAddress:pGPU atIndex:8];
    [enc setComputePipelineState:eng->psoVaeGNApplyQuantI8];
    const uint32_t vecPerPix = norm.channels >> 2;
    [enc dispatchThreadgroups:MTLSizeMake((vecPerPix + 31u) / 32u, (W + 31u) / 32u, H)
        threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
}

void encodeDequant64GNSiLUAbsMax16(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> mainI8,
    id<MTLBuffer> mainScales,
    id<MTLBuffer> meanBuf,
    id<MTLBuffer> invStdBuf,
    const VaeNormBinding &norm,
    uint32_t W,
    uint32_t totalH,
    int32_t gatherYStart,
    uint32_t gatherRows,
    uint32_t applySiLU,
    uint32_t absMaxSlot,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    ScopedGpuProfile _prof(eng, enc, vaeBucket(eng, UPCELLO_PROF_VAE_ENC_GROUPNORM, UPCELLO_PROF_VAE_DEC_GROUPNORM), trailingBarrier);
    const uint64_t mmapGPU = eng->mmapBuf.gpuAddress;
    VaeDequantStripParams p{W, totalH, norm.channels, 0u, gatherYStart, gatherRows, 0u, applySiLU};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setAddress:mainI8.gpuAddress atIndex:0];
    [eng->argTable setAddress:mainScales.gpuAddress atIndex:1];
    [eng->argTable setAddress:meanBuf.gpuAddress atIndex:2];
    [eng->argTable setAddress:invStdBuf.gpuAddress atIndex:3];
    [eng->argTable setAddress:(mmapGPU + norm.weightOffset) atIndex:4];
    [eng->argTable setAddress:(mmapGPU + norm.biasOffset) atIndex:5];
    [eng->argTable setAddress:absMax16GPU(eng, absMaxSlot) atIndex:6];
    [eng->argTable setAddress:pGPU atIndex:7];
    [enc setComputePipelineState:eng->psoVaeDequant64GNSiLUAbsMax32];
    [enc dispatchThreadgroups:MTLSizeMake(32u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

void encodeDequant64GNApplyQuantI8(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> mainI8,
    id<MTLBuffer> mainScales,
    id<MTLBuffer> dstStripI8,
    id<MTLBuffer> meanBuf,
    id<MTLBuffer> invStdBuf,
    const VaeNormBinding &norm,
    uint32_t W,
    uint32_t totalH,
    int32_t gatherYStart,
    uint32_t gatherRows,
    uint32_t applySiLU,
    uint32_t absMaxSlot,
    uint32_t actScaleSlot,
    BarrierKind trailingBarrier = BarrierKind::Compute
) {
    ScopedGpuProfile _prof(eng, enc, vaeBucket(eng, UPCELLO_PROF_VAE_ENC_GROUPNORM, UPCELLO_PROF_VAE_DEC_GROUPNORM), trailingBarrier);
    const uint64_t mmapGPU = eng->mmapBuf.gpuAddress;
    VaeDequantStripParams p{W, totalH, norm.channels, 0u, gatherYStart, gatherRows, 0u, applySiLU};
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setAddress:mainI8.gpuAddress atIndex:0];
    [eng->argTable setAddress:mainScales.gpuAddress atIndex:1];
    [eng->argTable setAddress:dstStripI8.gpuAddress atIndex:2];
    [eng->argTable setAddress:meanBuf.gpuAddress atIndex:3];
    [eng->argTable setAddress:invStdBuf.gpuAddress atIndex:4];
    [eng->argTable setAddress:(mmapGPU + norm.weightOffset) atIndex:5];
    [eng->argTable setAddress:(mmapGPU + norm.biasOffset) atIndex:6];
    [eng->argTable setAddress:absMax16GPU(eng, absMaxSlot) atIndex:7];
    [eng->argTable setAddress:actScaleGPU(eng, actScaleSlot) atIndex:8];
    [eng->argTable setAddress:pGPU atIndex:9];
    [enc setComputePipelineState:eng->psoVaeDequant64GNApplyQuantI8];
    const uint32_t vecPerPix = norm.channels >> 2;
    [enc dispatchThreadgroups:MTLSizeMake((vecPerPix + 31u) / 32u, (W + 31u) / 32u, gatherRows)
        threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
}

void encodeConv3x3I8(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> inI8Buf,
    id<MTLBuffer> outBuf,
    id<MTLBuffer> resBuf,
    const VaeConv3x3Binding &conv,
    const UpcelloMetal4EngineOpaque::VaeInt8WeightEntry *i8Entry,
    uint32_t actScaleSlot,
    uint32_t srcW,
    uint32_t srcH,
    uint32_t dstW,
    uint32_t dstH,
    int32_t offX,
    int32_t offY,
    int32_t dstYOffset,
    int32_t resYOffset,
    uint32_t epilogueMode,
    BarrierKind trailingBarrier = BarrierKind::Compute,
    uint32_t totalDstH = 0u,
    uint32_t totalResH = 0u,
    id<MTLBuffer> gnPartialsBuf = nil,
    uint32_t gnBlockOffset = 0u,
    int32_t globalYOffset = -1,
    uint32_t globalTotalH = 0u
) {
    NSError *err = nil;
    const uint32_t dTenH = (totalDstH > 0u) ? totalDstH : dstH;
    const uint32_t rTenH = (totalResH > 0u) ? totalResH : dTenH;
    id<MTLTensor> tIn  = getOrRegisterTensor4DI8(eng, inI8Buf, conv.inCh, srcW, srcH, &err);
    id<MTLTensor> tOut = getOrRegisterTensor4D(eng, outBuf, conv.outCh, dstW, dTenH, &err);
    id<MTLTensor> tRes = (resBuf != nil)
        ? getOrRegisterTensor4D(eng, resBuf, conv.outCh, dstW, rTenH, &err)
        : tOut;
    const bool emitGN = (gnPartialsBuf != nil);
    const uint32_t gnNumXTiles = (dstW + kVaeConvWTileHost - 1u) / kVaeConvWTileHost;
    const uint64_t mmapGPU = eng->mmapBuf.gpuAddress;
    const uint32_t gYOff = static_cast<uint32_t>((globalYOffset >= 0) ? globalYOffset : dstYOffset);
    const uint32_t gTotH = (globalTotalH > 0u) ? globalTotalH : dTenH;
    VaeConvParamsV3 p{
        offX, offY,
        static_cast<int32_t>(dstW),
        static_cast<int32_t>(dstH),
        static_cast<int32_t>(conv.outCh),
        dstYOffset, resYOffset, epilogueMode,
        gnBlockOffset, gnNumXTiles, gYOff, gTotH
    };
    uint64_t pGPU = pushVaeParam(eng, p);
    [eng->argTable setResource:tIn.gpuResourceID atBufferIndex:0];
    [eng->argTable setResource:i8Entry->weightTensorI8.gpuResourceID atBufferIndex:1];
    [eng->argTable setResource:tOut.gpuResourceID atBufferIndex:2];
    [eng->argTable setAddress:(mmapGPU + conv.biasOffset) atIndex:3];
    [eng->argTable setResource:tRes.gpuResourceID atBufferIndex:4];
    [eng->argTable setAddress:pGPU atIndex:5];
    [eng->argTable setAddress:(emitGN ? gnPartialsBuf.gpuAddress : eng->vaeBufGNPartials.gpuAddress) atIndex:6];
    [eng->argTable setAddress:outBuf.gpuAddress atIndex:7];
    [eng->argTable setAddress:(eng->vaeBufInt8Scales.gpuAddress + i8Entry->chScaleOffset) atIndex:8];
    [eng->argTable setAddress:actScaleGPU(eng, actScaleSlot) atIndex:9];
    id<MTLComputePipelineState> convPSO = conv3x3I8PSOFor(eng, srcW, srcH, epilogueMode, emitGN);
    if (!convPSO) {
        __builtin_trap();
    }
    ScopedGpuProfile _prof(eng, enc, vaeBucket(eng, UPCELLO_PROF_VAE_ENC_CONV3X3, UPCELLO_PROF_VAE_DEC_CONV3X3), trailingBarrier);
    [enc setComputePipelineState:convPSO];
    const auto tile = vaeConvTile(eng, /*isInt8=*/true, emitGN);
    [enc dispatchThreadgroups:MTLSizeMake((conv.outCh + tile.channels - 1u) / tile.channels,
                                          gnNumXTiles,
                                          (dstH + tile.height - 1u) / tile.height)
        threadsPerThreadgroup:MTLSizeMake(tile.threads, 1u, 1u)];
}

void encodeConv1x1(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> inBuf,
    id<MTLBuffer> outBuf,
    const VaeConv1x1Binding &sc,
    uint32_t numPixels,
    uint32_t addResidual,
    BarrierKind trailingBarrier = BarrierKind::Compute,
    uint32_t totalInPixels = 0u,
    uint32_t srcMOffset = 0u,
    uint32_t dstMOffset = 0u
) {
    NSError *err = nil;
    const uint32_t tensorM = (totalInPixels > 0u) ? totalInPixels : numPixels;
    id<MTLTensor> tIn = getOrRegisterTensor2D(eng, inBuf, sc.inCh, tensorM, &err);
    VaeConv1x1Params p{numPixels, sc.outCh, addResidual, srcMOffset, dstMOffset, 0u};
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
// Supports Phase 2 V3b fused GN_stats (`hasPrecomputedGN1` skips GN1_stats; `conv1` emits GN2; `emitNextGN1` emits next GN1!)
void encodeResnetSameChFull(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> xBuf,
    id<MTLBuffer> hActBuf,
    id<MTLBuffer> hConvBuf,
    const VaeResnetBinding &res,
    uint32_t W,
    uint32_t H,
    BarrierKind trailingBarrier = BarrierKind::Compute,
    bool hasPrecomputedGN1 = false,
    bool emitNextGN1 = false,
    id<MTLBuffer> gnPartialsBuf = nil
) {
    const bool useFused = (gnPartialsBuf != nil);
    const uint32_t convBlocks = (W / kVaeConvWTileHost) * (H / kVaeConvHTileHost);
    const auto *conv1I8 = lookupConvI8(eng, res.conv1);
    const auto *conv2I8 = lookupConvI8(eng, res.conv2);

    if (!hasPrecomputedGN1) {
        const uint32_t rowsPerBlk = gnRowsPerBlockFor(W, H);
        const uint32_t totalBlocks = (H + rowsPerBlk - 1u) / rowsPerBlk;
        encodeGNStatsPartial(eng, enc, xBuf, W, H, res.norm1.channels, 0u, 0u, BarrierKind::Compute);
        encodeGNStatsFinalize(eng, enc, eng->vaeBufGNMean, eng->vaeBufGNInvStd, totalBlocks, BarrierKind::Compute);
    }
    if (conv1I8) {
        encodeGNSiLUAbsMax16(eng, enc, xBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1, W, H, 1u, 0u, 0, 0, 0u, BarrierKind::Compute);
        encodeGNApplyQuantI8(eng, enc, xBuf, hActBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1, W, H, 1u, 0u, 0u, 0, 0, 0u, 0u, BarrierKind::Compute);
        encodeConv3x3I8(eng, enc, hActBuf, hConvBuf, nil, res.conv1, conv1I8, 0u, W, H, W, H, 0, 0, 0, 0, 0u, BarrierKind::Compute,
                        0u, 0u, useFused ? gnPartialsBuf : nil, 0u);
    } else {
        encodeGNApply(eng, enc, xBuf, hActBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1, W, H, 1u, 0u, 0u, 0, 0, BarrierKind::Compute);
        encodeConv3x3(eng, enc, hActBuf, hConvBuf, nil, res.conv1, W, H, W, H, 1u, 0, 0, 0, 0, 0u, BarrierKind::Compute,
                      0u, 0u, useFused ? gnPartialsBuf : nil, 0u);
    }

    if (useFused) {
        encodeGNStatsFinalize256(eng, enc, gnPartialsBuf, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, convBlocks, BarrierKind::Compute);
    } else {
        const uint32_t rowsPerBlk = gnRowsPerBlockFor(W, H);
        const uint32_t totalBlocks = (H + rowsPerBlk - 1u) / rowsPerBlk;
        encodeGNStatsPartial(eng, enc, hConvBuf, W, H, res.norm2.channels, 0u, 0u, BarrierKind::Compute);
        encodeGNStatsFinalize(eng, enc, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, totalBlocks, BarrierKind::Compute);
    }
    const bool fuseConv2 = useFused && emitNextGN1;
    if (conv2I8) {
        encodeGNSiLUAbsMax16(eng, enc, hConvBuf, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2, W, H, 1u, 0u, 0, 0, 0u, BarrierKind::Compute);
        encodeGNApplyQuantI8(eng, enc, hConvBuf, hActBuf, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2, W, H, 1u, 0u, 0u, 0, 0, 0u, 0u, BarrierKind::Compute);
        encodeConv3x3I8(eng, enc, hActBuf, xBuf, nil, res.conv2, conv2I8, 0u, W, H, W, H, 0, 0, 0, 0, 1u,
                        fuseConv2 ? BarrierKind::Compute : trailingBarrier,
                        0u, 0u, fuseConv2 ? gnPartialsBuf : nil, 0u);
    } else {
        encodeGNApply(eng, enc, hConvBuf, hConvBuf, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2, W, H, 1u, 0u, 0u, 0, 0, BarrierKind::Compute);
        encodeConv3x3(eng, enc, hConvBuf, xBuf, nil, res.conv2, W, H, W, H, 1u, 0, 0, 0, 0, 1u,
                      fuseConv2 ? BarrierKind::Compute : trailingBarrier,
                      0u, 0u, fuseConv2 ? gnPartialsBuf : nil, 0u);
    }
    if (fuseConv2) {
        encodeGNStatsFinalize256(eng, enc, gnPartialsBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, convBlocks, trailingBarrier);
    }
}

// Phase 2 V3c + V3b + Phase 3A V5: SLC-resident ping-pong strip ResNet with fused GN_stats & optional INT8 Conv3x3
void encodeResnetSameChStripPP(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> xBuf,
    id<MTLBuffer> hConvBuf,
    id<MTLBuffer> stripActA,
    id<MTLBuffer> stripActB,
    id<MTLBuffer> outBuf,
    const VaeResnetBinding &res,
    uint32_t W,
    uint32_t H,
    uint32_t stripRows,
    BarrierKind trailingBarrier = BarrierKind::Compute,
    bool hasPrecomputedGN1 = false,
    bool emitNextGN1 = false,
    id<MTLBuffer> gnPartialsBuf = nil
) {
    const uint32_t rowsPerBlk = gnRowsPerBlockFor(W, H);
    const uint32_t totalBlocks = (H + rowsPerBlk - 1u) / rowsPerBlk;
    const uint32_t numStrips = H / stripRows;
    const uint32_t haloRows = stripRows + 2u;
    const bool inPlace = (outBuf == xBuf);
    const bool useFused = (gnPartialsBuf != nil);
    const uint32_t blksPerStrip = (W / kVaeConvWTileHost) * (stripRows / kVaeConvHTileHost);
    const uint32_t totalConvBlocks = numStrips * blksPerStrip;
    id<MTLBuffer> actBufs[2] = {stripActA, stripActB};
    const auto *conv1I8 = lookupConvI8(eng, res.conv1);
    const auto *conv2I8 = lookupConvI8(eng, res.conv2);

    // 1. Exact global GN1 stats on xBuf (skipped when fused into previous conv!)
    if (!hasPrecomputedGN1) {
        encodeGNStatsPartial(eng, enc, xBuf, W, H, res.norm1.channels, 0u, 0u, BarrierKind::Compute);
        encodeGNStatsFinalize(eng, enc, eng->vaeBufGNMean, eng->vaeBufGNInvStd, totalBlocks, BarrierKind::Compute);
    }

    // 2. Pass 1: Ping-pong GN1+SiLU -> conv1 (+ fused GN2 partials!) -> hConvBuf
    if (conv1I8) {
        encodeGNSiLUAbsMax16(eng, enc, xBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                             W, haloRows, 1u | 2u, 0u, -1, static_cast<int32_t>(H), 0u,
                             (numStrips > 1u) ? BarrierKind::None : BarrierKind::Compute);
        if (numStrips > 1u) {
            encodeGNSiLUAbsMax16(eng, enc, xBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                                 W, haloRows, 1u | 2u, 0u, static_cast<int32_t>(stripRows) - 1, static_cast<int32_t>(H), 1u,
                                 BarrierKind::Compute);
        }
        encodeGNApplyQuantI8(eng, enc, xBuf, actBufs[0], eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                             W, haloRows, 1u | 2u, 0u, 0u, -1, static_cast<int32_t>(H), 0u, 0u, BarrierKind::Compute);
        for (uint32_t s = 0; s < numStrips; ++s) {
            const uint32_t y0 = s * stripRows;
            const bool hasNext  = (s + 1u < numStrips);
            const bool hasNext2 = (s + 2u < numStrips);
            encodeConv3x3I8(eng, enc, actBufs[s & 1u], hConvBuf, nil, res.conv1, conv1I8, s & 1u,
                            W, haloRows, W, stripRows, 0, 1, static_cast<int32_t>(y0), 0, 0u,
                            (!hasNext && !hasNext2) ? BarrierKind::Compute : BarrierKind::None,
                            H, 0u, useFused ? gnPartialsBuf : nil, s * blksPerStrip);
            if (hasNext) {
                const int32_t nextGY0 = static_cast<int32_t>((s + 1u) * stripRows) - 1;
                encodeGNApplyQuantI8(eng, enc, xBuf, actBufs[(s + 1u) & 1u],
                                     eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                                     W, haloRows, 1u | 2u, 0u, 0u, nextGY0, static_cast<int32_t>(H),
                                     (s + 1u) % 3u, (s + 1u) & 1u,
                                     hasNext2 ? BarrierKind::None : BarrierKind::Compute);
            }
            if (hasNext2) {
                const int32_t next2GY0 = static_cast<int32_t>((s + 2u) * stripRows) - 1;
                encodeGNSiLUAbsMax16(eng, enc, xBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                                     W, haloRows, 1u | 2u, 0u, next2GY0, static_cast<int32_t>(H),
                                     (s + 2u) % 3u, BarrierKind::Compute);
            }
        }
    } else {
        encodeGNApply(eng, enc, xBuf, actBufs[0],
                      eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                      W, haloRows, 1u | 2u, 0u, 0u, -1, static_cast<int32_t>(H), BarrierKind::Compute);
        for (uint32_t s = 0; s < numStrips; ++s) {
            const uint32_t y0 = s * stripRows;
            if (s + 1u < numStrips) {
                const int32_t nextGY0 = static_cast<int32_t>((s + 1u) * stripRows) - 1;
                encodeConv3x3(eng, enc, actBufs[s & 1u], hConvBuf, nil, res.conv1,
                              W, haloRows, W, stripRows, 1u, 0, 1, static_cast<int32_t>(y0), 0, 0u,
                              BarrierKind::None, H, 0u, useFused ? gnPartialsBuf : nil, s * blksPerStrip);
                encodeGNApply(eng, enc, xBuf, actBufs[(s + 1u) & 1u],
                              eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                              W, haloRows, 1u | 2u, 0u, 0u, nextGY0, static_cast<int32_t>(H), BarrierKind::Compute);
            } else {
                encodeConv3x3(eng, enc, actBufs[s & 1u], hConvBuf, nil, res.conv1,
                              W, haloRows, W, stripRows, 1u, 0, 1, static_cast<int32_t>(y0), 0, 0u,
                              BarrierKind::Compute, H, 0u, useFused ? gnPartialsBuf : nil, s * blksPerStrip);
            }
        }
    }

    // 3. Exact global GN2 stats on hConvBuf (finalize fused conv1 partials directly — ZERO DRAM read!)
    if (useFused) {
        encodeGNStatsFinalize256(eng, enc, gnPartialsBuf, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, totalConvBlocks, BarrierKind::Compute);
    } else {
        encodeGNStatsPartial(eng, enc, hConvBuf, W, H, res.norm2.channels, 0u, 0u, BarrierKind::Compute);
        encodeGNStatsFinalize(eng, enc, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, totalBlocks, BarrierKind::Compute);
    }

    // 4. Pass 2: Ping-pong GN2+SiLU -> conv2 + residual (+ optional fused next GN1!) -> outBuf
    const bool fuseConv2 = useFused && emitNextGN1;
    if (conv2I8) {
        encodeGNSiLUAbsMax16(eng, enc, hConvBuf, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                             W, haloRows, 1u | 2u, 0u, -1, static_cast<int32_t>(H), 0u,
                             (numStrips > 1u) ? BarrierKind::None : BarrierKind::Compute);
        if (numStrips > 1u) {
            encodeGNSiLUAbsMax16(eng, enc, hConvBuf, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                                 W, haloRows, 1u | 2u, 0u, static_cast<int32_t>(stripRows) - 1, static_cast<int32_t>(H), 1u,
                                 BarrierKind::Compute);
        }
        encodeGNApplyQuantI8(eng, enc, hConvBuf, actBufs[0], eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                             W, haloRows, 1u | 2u, 0u, 0u, -1, static_cast<int32_t>(H), 0u, 0u, BarrierKind::Compute);
        for (uint32_t s = 0; s < numStrips; ++s) {
            const uint32_t y0 = s * stripRows;
            const bool hasNext  = (s + 1u < numStrips);
            const bool hasNext2 = (s + 2u < numStrips);
            encodeConv3x3I8(eng, enc, actBufs[s & 1u], outBuf, inPlace ? nil : xBuf, res.conv2, conv2I8, s & 1u,
                            W, haloRows, W, stripRows, 0, 1, static_cast<int32_t>(y0), static_cast<int32_t>(y0),
                            inPlace ? 1u : 2u,
                            (!hasNext && !hasNext2) ? (fuseConv2 ? BarrierKind::Compute : trailingBarrier) : BarrierKind::None,
                            H, H, fuseConv2 ? gnPartialsBuf : nil, s * blksPerStrip);
            if (hasNext) {
                const int32_t nextGY0 = static_cast<int32_t>((s + 1u) * stripRows) - 1;
                encodeGNApplyQuantI8(eng, enc, hConvBuf, actBufs[(s + 1u) & 1u],
                                     eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                                     W, haloRows, 1u | 2u, 0u, 0u, nextGY0, static_cast<int32_t>(H),
                                     (s + 1u) % 3u, (s + 1u) & 1u,
                                     hasNext2 ? BarrierKind::None : BarrierKind::Compute);
            }
            if (hasNext2) {
                const int32_t next2GY0 = static_cast<int32_t>((s + 2u) * stripRows) - 1;
                encodeGNSiLUAbsMax16(eng, enc, hConvBuf, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                                     W, haloRows, 1u | 2u, 0u, next2GY0, static_cast<int32_t>(H),
                                     (s + 2u) % 3u, BarrierKind::Compute);
            }
        }
    } else {
        encodeGNApply(eng, enc, hConvBuf, actBufs[0],
                      eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                      W, haloRows, 1u | 2u, 0u, 0u, -1, static_cast<int32_t>(H), BarrierKind::Compute);
        for (uint32_t s = 0; s < numStrips; ++s) {
            const uint32_t y0 = s * stripRows;
            if (s + 1u < numStrips) {
                const int32_t nextGY0 = static_cast<int32_t>((s + 1u) * stripRows) - 1;
                encodeConv3x3(eng, enc, actBufs[s & 1u], outBuf, inPlace ? nil : xBuf, res.conv2,
                              W, haloRows, W, stripRows, 1u, 0, 1, static_cast<int32_t>(y0), static_cast<int32_t>(y0),
                              inPlace ? 1u : 2u, BarrierKind::None, H, H,
                              fuseConv2 ? gnPartialsBuf : nil, s * blksPerStrip);
                encodeGNApply(eng, enc, hConvBuf, actBufs[(s + 1u) & 1u],
                              eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                              W, haloRows, 1u | 2u, 0u, 0u, nextGY0, static_cast<int32_t>(H), BarrierKind::Compute);
            } else {
                encodeConv3x3(eng, enc, actBufs[s & 1u], outBuf, inPlace ? nil : xBuf, res.conv2,
                              W, haloRows, W, stripRows, 1u, 0, 1, static_cast<int32_t>(y0), static_cast<int32_t>(y0),
                              inPlace ? 1u : 2u, fuseConv2 ? BarrierKind::Compute : trailingBarrier, H, H,
                              fuseConv2 ? gnPartialsBuf : nil, s * blksPerStrip);
            }
        }
    }
    if (fuseConv2) {
        encodeGNStatsFinalize256(eng, enc, gnPartialsBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, totalConvBlocks, trailingBarrier);
    }
}

// Phase 2 V3c + V3b + Phase 3A V5: SLC-resident ping-pong 32-row strip Shortcut ResNet for 512²
void encodeResnetShortcutStrip32PP(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> xBuf,
    id<MTLBuffer> outResBuf,
    id<MTLBuffer> hConvBuf,
    id<MTLBuffer> stripActA,
    id<MTLBuffer> stripActB,
    const VaeResnetBinding &res,
    uint32_t W,
    uint32_t H,
    bool stripPass1,
    BarrierKind trailingBarrier = BarrierKind::Compute,
    bool hasPrecomputedGN1 = false,
    bool emitNextGN1 = false,
    id<MTLBuffer> gnPartialsBuf = nil
) {
    const uint32_t rowsPerBlk = gnRowsPerBlockFor(W, H);
    const uint32_t totalBlocks = (H + rowsPerBlk - 1u) / rowsPerBlk;
    const uint32_t numStrips = H / 32u;
    const bool useFused = (gnPartialsBuf != nil);
    const uint32_t blksPerStrip = (W / kVaeConvWTileHost) * (32u / kVaeConvHTileHost);
    const uint32_t totalConvBlocks = numStrips * blksPerStrip;
    id<MTLBuffer> actBufs[2] = {stripActA, stripActB};
    const auto *conv1I8 = lookupConvI8(eng, res.conv1);
    const auto *conv2I8 = lookupConvI8(eng, res.conv2);

    if (hasPrecomputedGN1) {
        if (conv1I8 && !stripPass1) {
            // Overlap conv1x1(xBuf -> outResBuf) and absmax(xBuf) — both read-only on xBuf & write-disjoint!
            encodeConv1x1(eng, enc, xBuf, outResBuf, res.shortcut, W * H, 0u, BarrierKind::None);
            encodeGNSiLUAbsMax16(eng, enc, xBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                                 W, H, 1u, 0u, 0, 0, 0u, BarrierKind::Compute);
        } else {
            encodeConv1x1(eng, enc, xBuf, outResBuf, res.shortcut, W * H, 0u, BarrierKind::Compute);
        }
    } else {
        encodeConv1x1(eng, enc, xBuf, outResBuf, res.shortcut, W * H, 0u, BarrierKind::None);
        encodeGNStatsPartial(eng, enc, xBuf, W, H, res.norm1.channels, 0u, 0u, BarrierKind::Compute);
        encodeGNStatsFinalize(eng, enc, eng->vaeBufGNMean, eng->vaeBufGNInvStd, totalBlocks, BarrierKind::Compute);
        if (conv1I8 && !stripPass1) {
            encodeGNSiLUAbsMax16(eng, enc, xBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                                 W, H, 1u, 0u, 0, 0, 0u, BarrierKind::Compute);
        }
    }

    id<MTLBuffer> hConvActual = hConvBuf;
    if (stripPass1) {
        if (conv1I8) {
            encodeGNSiLUAbsMax16(eng, enc, xBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                                 W, 34u, 1u | 2u, 0u, -1, static_cast<int32_t>(H), 0u,
                                 (numStrips > 1u) ? BarrierKind::None : BarrierKind::Compute);
            if (numStrips > 1u) {
                encodeGNSiLUAbsMax16(eng, enc, xBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                                     W, 34u, 1u | 2u, 0u, 31, static_cast<int32_t>(H), 1u, BarrierKind::Compute);
            }
            encodeGNApplyQuantI8(eng, enc, xBuf, actBufs[0], eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                                 W, 34u, 1u | 2u, 0u, 0u, -1, static_cast<int32_t>(H), 0u, 0u, BarrierKind::Compute);
            for (uint32_t s = 0; s < numStrips; ++s) {
                const uint32_t y0 = s * 32u;
                const bool hasNext  = (s + 1u < numStrips);
                const bool hasNext2 = (s + 2u < numStrips);
                encodeConv3x3I8(eng, enc, actBufs[s & 1u], hConvBuf, nil, res.conv1, conv1I8, s & 1u,
                                W, 34u, W, 32u, 0, 1, static_cast<int32_t>(y0), 0, 0u,
                                (!hasNext && !hasNext2) ? BarrierKind::Compute : BarrierKind::None,
                                H, 0u, useFused ? gnPartialsBuf : nil, s * blksPerStrip);
                if (hasNext) {
                    const int32_t nextGY0 = static_cast<int32_t>((s + 1u) * 32u) - 1;
                    encodeGNApplyQuantI8(eng, enc, xBuf, actBufs[(s + 1u) & 1u],
                                         eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                                         W, 34u, 1u | 2u, 0u, 0u, nextGY0, static_cast<int32_t>(H),
                                         (s + 1u) % 3u, (s + 1u) & 1u,
                                         hasNext2 ? BarrierKind::None : BarrierKind::Compute);
                }
                if (hasNext2) {
                    const int32_t next2GY0 = static_cast<int32_t>((s + 2u) * 32u) - 1;
                    encodeGNSiLUAbsMax16(eng, enc, xBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                                         W, 34u, 1u | 2u, 0u, next2GY0, static_cast<int32_t>(H),
                                         (s + 2u) % 3u, BarrierKind::Compute);
                }
            }
        } else {
            encodeGNApply(eng, enc, xBuf, actBufs[0],
                          eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                          W, 34u, 1u | 2u, 0u, 0u, -1, static_cast<int32_t>(H), BarrierKind::Compute);
            for (uint32_t s = 0; s < numStrips; ++s) {
                const uint32_t y0 = s * 32u;
                if (s + 1u < numStrips) {
                    const int32_t nextGY0 = static_cast<int32_t>((s + 1u) * 32u) - 1;
                    encodeConv3x3(eng, enc, actBufs[s & 1u], hConvBuf, nil, res.conv1,
                                  W, 34u, W, 32u, 1u, 0, 1, static_cast<int32_t>(y0), 0, 0u,
                                  BarrierKind::None, H, 0u, useFused ? gnPartialsBuf : nil, s * blksPerStrip);
                    encodeGNApply(eng, enc, xBuf, actBufs[(s + 1u) & 1u],
                                  eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                                  W, 34u, 1u | 2u, 0u, 0u, nextGY0, static_cast<int32_t>(H), BarrierKind::Compute);
                } else {
                    encodeConv3x3(eng, enc, actBufs[s & 1u], hConvBuf, nil, res.conv1,
                                  W, 34u, W, 32u, 1u, 0, 1, static_cast<int32_t>(y0), 0, 0u,
                                  BarrierKind::Compute, H, 0u, useFused ? gnPartialsBuf : nil, s * blksPerStrip);
                }
            }
        }
    } else if (conv1I8) {
        // Zero-blit disjoint INT8 path for up2.res0 (512->256) inside 512 MiB heap:
        //   xBuf [256..512) -> hConvBuf [128..256) (128 MiB INT8) -> vaeBuf2_128M [256..384) (128 MiB BF16 hConv)
        //   outResBuf [0..128) & StripA/B [384..402) remain 100% disjoint!
        encodeGNApplyQuantI8(eng, enc, xBuf, hConvBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                             W, H, 1u, 0u, 0u, 0, 0, 0u, 0u, BarrierKind::AliasCompute);
        hConvActual = eng->vaeBuf2_128M;
        encodeConv3x3I8(eng, enc, hConvBuf, hConvActual, nil, res.conv1, conv1I8, 0u,
                        W, H, W, H, 0, 0, 0, 0, 0u, BarrierKind::Compute,
                        0u, 0u, useFused ? gnPartialsBuf : nil, 0u);
    } else {
        encodeGNApply(eng, enc, xBuf, xBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1, W, H, 1u, 0u, 0u, 0, 0, BarrierKind::Compute);
        encodeConv3x3(eng, enc, xBuf, hConvBuf, nil, res.conv1, W, H, W, H, 1u, 0, 0, 0, 0, 0u, BarrierKind::AliasCompute,
                      0u, 0u, useFused ? gnPartialsBuf : nil, 0u);
    }

    if (useFused) {
        encodeGNStatsFinalize256(eng, enc, gnPartialsBuf, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, totalConvBlocks, BarrierKind::Compute);
    } else {
        encodeGNStatsPartial(eng, enc, hConvActual, W, H, res.norm2.channels, 0u, 0u, BarrierKind::Compute);
        encodeGNStatsFinalize(eng, enc, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, totalBlocks, BarrierKind::Compute);
    }

    const bool fuseConv2 = useFused && emitNextGN1;
    if (conv2I8) {
        encodeGNSiLUAbsMax16(eng, enc, hConvActual, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                             W, 34u, 1u | 2u, 0u, -1, static_cast<int32_t>(H), 0u,
                             (numStrips > 1u) ? BarrierKind::None : BarrierKind::Compute);
        if (numStrips > 1u) {
            encodeGNSiLUAbsMax16(eng, enc, hConvActual, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                                 W, 34u, 1u | 2u, 0u, 31, static_cast<int32_t>(H), 1u, BarrierKind::Compute);
        }
        encodeGNApplyQuantI8(eng, enc, hConvActual, actBufs[0], eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                             W, 34u, 1u | 2u, 0u, 0u, -1, static_cast<int32_t>(H), 0u, 0u, BarrierKind::Compute);
        for (uint32_t s = 0; s < numStrips; ++s) {
            const uint32_t y0 = s * 32u;
            const bool hasNext  = (s + 1u < numStrips);
            const bool hasNext2 = (s + 2u < numStrips);
            encodeConv3x3I8(eng, enc, actBufs[s & 1u], outResBuf, nil, res.conv2, conv2I8, s & 1u,
                            W, 34u, W, 32u, 0, 1, static_cast<int32_t>(y0), 0, 1u,
                            (!hasNext && !hasNext2) ? (fuseConv2 ? BarrierKind::Compute : trailingBarrier) : BarrierKind::None,
                            H, 0u, fuseConv2 ? gnPartialsBuf : nil, s * blksPerStrip);
            if (hasNext) {
                const int32_t nextGY0 = static_cast<int32_t>((s + 1u) * 32u) - 1;
                encodeGNApplyQuantI8(eng, enc, hConvActual, actBufs[(s + 1u) & 1u],
                                     eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                                     W, 34u, 1u | 2u, 0u, 0u, nextGY0, static_cast<int32_t>(H),
                                     (s + 1u) % 3u, (s + 1u) & 1u,
                                     hasNext2 ? BarrierKind::None : BarrierKind::Compute);
            }
            if (hasNext2) {
                const int32_t next2GY0 = static_cast<int32_t>((s + 2u) * 32u) - 1;
                encodeGNSiLUAbsMax16(eng, enc, hConvActual, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                                     W, 34u, 1u | 2u, 0u, next2GY0, static_cast<int32_t>(H),
                                     (s + 2u) % 3u, BarrierKind::Compute);
            }
        }
    } else {
        encodeGNApply(eng, enc, hConvActual, actBufs[0],
                      eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                      W, 34u, 1u | 2u, 0u, 0u, -1, static_cast<int32_t>(H), BarrierKind::Compute);
        for (uint32_t s = 0; s < numStrips; ++s) {
            const uint32_t y0 = s * 32u;
            if (s + 1u < numStrips) {
                const int32_t nextGY0 = static_cast<int32_t>((s + 1u) * 32u) - 1;
                encodeConv3x3(eng, enc, actBufs[s & 1u], outResBuf, nil, res.conv2,
                              W, 34u, W, 32u, 1u, 0, 1, static_cast<int32_t>(y0), 0, 1u,
                              BarrierKind::None, H, 0u, fuseConv2 ? gnPartialsBuf : nil, s * blksPerStrip);
                encodeGNApply(eng, enc, hConvActual, actBufs[(s + 1u) & 1u],
                              eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                              W, 34u, 1u | 2u, 0u, 0u, nextGY0, static_cast<int32_t>(H), BarrierKind::Compute);
            } else {
                encodeConv3x3(eng, enc, actBufs[s & 1u], outResBuf, nil, res.conv2,
                              W, 34u, W, 32u, 1u, 0, 1, static_cast<int32_t>(y0), 0, 1u,
                              fuseConv2 ? BarrierKind::Compute : trailingBarrier, H, 0u,
                              fuseConv2 ? gnPartialsBuf : nil, s * blksPerStrip);
            }
        }
    }
    if (fuseConv2) {
        encodeGNStatsFinalize256(eng, enc, gnPartialsBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, totalConvBlocks, trailingBarrier);
    }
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
    BarrierKind trailingBarrier = BarrierKind::Compute,
    bool hasPrecomputedGN1 = false,
    bool emitNextGN1 = false,
    id<MTLBuffer> gnPartialsBuf = nil
) {
    const uint32_t rowsPerBlk = gnRowsPerBlockFor(W, H);
    const uint32_t totalBlocks = (H + rowsPerBlk - 1u) / rowsPerBlk;
    const bool useFused = (gnPartialsBuf != nil);
    const uint32_t convBlocks = (W / kVaeConvWTileHost) * (H / kVaeConvHTileHost);
    if (hasPrecomputedGN1) {
        encodeConv1x1(eng, enc, xBuf, outResBuf, res.shortcut, W * H, 0u, BarrierKind::Compute);
    } else {
        encodeConv1x1(eng, enc, xBuf, outResBuf, res.shortcut, W * H, 0u, BarrierKind::None);
        encodeGNStatsPartial(eng, enc, xBuf, W, H, res.norm1.channels, 0u, 0u, BarrierKind::Compute);
        encodeGNStatsFinalize(eng, enc, eng->vaeBufGNMean, eng->vaeBufGNInvStd, totalBlocks, BarrierKind::Compute);
    }
    encodeGNApply(eng, enc, xBuf, xBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1, W, H, 1u, 0u, 0u, 0, 0, BarrierKind::Compute); // safe in-place: shortcut already consumed xBuf!
    encodeConv3x3(eng, enc, xBuf, hConvBuf, nil, res.conv1, W, H, W, H, 1u, 0, 0, 0, 0, 0u, BarrierKind::Compute,
                  0u, 0u, useFused ? gnPartialsBuf : nil, 0u);
    if (useFused) {
        encodeGNStatsFinalize256(eng, enc, gnPartialsBuf, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, convBlocks, BarrierKind::Compute);
        encodeGNApply(eng, enc, hConvBuf, hConvBuf, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2, W, H, 1u, 0u, 0u, 0, 0, BarrierKind::Compute);
    } else {
        encodeGNFull(eng, enc, hConvBuf, hConvBuf, res.norm2, W, H, 1u, BarrierKind::Compute);
    }
    const bool fuseConv2 = useFused && emitNextGN1;
    encodeConv3x3(eng, enc, hConvBuf, outResBuf, nil, res.conv2, W, H, W, H, 1u, 0, 0, 0, 0, 1u,
                  fuseConv2 ? BarrierKind::Compute : trailingBarrier,
                  0u, 0u, fuseConv2 ? gnPartialsBuf : nil, 0u);
    if (fuseConv2) {
        encodeGNStatsFinalize256(eng, enc, gnPartialsBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, convBlocks, trailingBarrier);
    }
}

// The 768 MiB decoder reduces one GNPartial per 16x8 spatial tile and group.
// Index by absolute row so strip height and the recomputed tail cannot change this order.
constexpr uint32_t referenceGNBlocks(uint32_t rows) {
    return (1024u / kVaeConvWTileHost) * (rows / kVaeConvHTileHost);
}
constexpr NSUInteger kReferenceGNBlockBytes = 32u * 4u * sizeof(float);
static_assert(referenceGNBlocks(1024u) * kReferenceGNBlockBytes == 4u * 1024u * 1024u);
static_assert(952u % kVaeConvHTileHost == 0u);

// Strict-BF16 512 MiB 1024x1024x128 same-channel ResNet
//   Caches 960/1024 rows in BF16 [256..496) and recomputes ONLY a clean 64-row tail (93.75% recompute eliminated!).
//   Requires xBuf == eng->vaeBuf0_256M [0..256).
void encodeResnet1024StrictBF16_512(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> xBuf,
    const VaeResnetBinding &res,
    BarrierKind trailingBarrier = BarrierKind::Compute,
    bool hasPrecomputedGN1 = false,
    bool fuseDecoderStats = false
) {
    id<MTLBuffer> partials = fuseDecoderStats ? eng->vaeBufGNPartials_506 : nil;
    // 1. Exact global GN1 stats on xBuf [0..256) (skipped when fused into rgb_to_conv_in3!)
    if (!hasPrecomputedGN1) {
        encodeGNStatsPartial(eng, enc, xBuf, 1024u, 1024u, 128u, 0u, 0u, BarrierKind::Compute);
        encodeGNStatsFinalize(eng, enc, eng->vaeBufGNMean, eng->vaeBufGNInvStd, 256u, BarrierKind::Compute);
    }

    // 2. Pass 1a: 30 x 32-row strips -> cache hConv[0..959] in vaeBuf512_Down0Main [256..496)
    for (uint32_t s = 0; s < 30u; ++s) {
        const uint32_t y0 = s * 32u;
        const int32_t gY0 = static_cast<int32_t>(y0) - 1;
        encodeGNApply(eng, enc, xBuf, eng->vaeBuf512_Down0Act34,
                      eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                      1024u, 34u, 1u | 2u, 0u, 0u, gY0, 1024, BarrierKind::Compute);
        encodeConv3x3(eng, enc, eng->vaeBuf512_Down0Act34, eng->vaeBuf512_Down0Main, nil, res.conv1,
                      1024u, 34u, 1024u, 32u, 1u, 0, 1, static_cast<int32_t>(y0), 0, 0u,
                      (s == 29u) ? BarrierKind::AliasCompute : BarrierKind::Compute, 960u, 0u,
                      partials, referenceGNBlocks(y0));
    }

    // Exact GN2 stats across cached rows 0..959 (240 blocks at offset 0) in ONE dispatch
    if (!fuseDecoderStats) {
        encodeGNStatsPartial(eng, enc, eng->vaeBuf512_Down0Main, 1024u, 960u, 128u, 0u, 0u, BarrierKind::Compute);
    }

    // 3. Pass 1b: 4 x 16-row tail strips (rows 960..1023) -> remaining 16 GN2 blocks (240..255)
    for (uint32_t t = 0; t < 4u; ++t) {
        const uint32_t y0 = 960u + t * 16u;
        const int32_t gY0 = static_cast<int32_t>(y0) - 1;
        encodeGNApply(eng, enc, xBuf, eng->vaeBuf512_Down0Act18,
                      eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                      1024u, 18u, 1u | 2u, 0u, 0u, gY0, 1024, BarrierKind::Compute);
        encodeConv3x3(eng, enc, eng->vaeBuf512_Down0Act18, eng->vaeBuf512_Down0Tmp16, nil, res.conv1,
                      1024u, 18u, 1024u, 16u, 1u, 0, 1, 0, 0, 0u, BarrierKind::Compute, 0u, 0u,
                      partials, referenceGNBlocks(y0));
        if (!fuseDecoderStats) {
            encodeGNStatsPartial(eng, enc, eng->vaeBuf512_Down0Tmp16, 1024u, 16u, 128u, 0u, 240u + t * 4u,
                                 (t == 3u) ? BarrierKind::AliasCompute : BarrierKind::Compute);
        }
    }
    if (fuseDecoderStats) {
        encodeGNStatsFinalize256(eng, enc, partials, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2,
                                 referenceGNBlocks(1024u), BarrierKind::Compute);
    } else {
        encodeGNStatsFinalize(eng, enc, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, 256u, BarrierKind::Compute);
    }

    // 4. Pass 2a: GN2+SiLU in-place on cached 960 rows + ONE conv2 dispatch updating xBuf[0..951]
    //    (Leaves xBuf[952..1023] unmodified so rows 959..1023 remain pristine for the 64-row tail!)
    encodeGNApply(eng, enc, eng->vaeBuf512_Down0Main, eng->vaeBuf512_Down0Main,
                  eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                  1024u, 960u, 1u, 0u, 0u, 0, 0, BarrierKind::Compute);
    encodeConv3x3(eng, enc, eng->vaeBuf512_Down0Main, xBuf, nil, res.conv2,
                  1024u, 960u, 1024u, 952u, 1u, 0, 0, 0, 0, 1u,
                  fuseDecoderStats ? BarrierKind::AliasBlit : BarrierKind::AliasCompute, 1024u, 0u, partials);
    if (fuseDecoderStats) {
        // The tail will overwrite [496,512) MiB. Move completed statistics to retired
        // rows of the main cache at [384,388), below the first live row (951).
        [enc copyFromBuffer:partials sourceOffset:0 toBuffer:eng->vaeStrip384 destinationOffset:0
                       size:referenceGNBlocks(952u) * kReferenceGNBlockBytes];
        encodeAliasBarrier(enc, true);
    }

    // 5. Pass 2b: Recompute ONLY rows 960..1023 (2 x 32-row strips) using dead [256..265) scratch -> vaeBuf1_256M[960..1023]
    //    (Rows 951..959 stay intact at [493.75..496.0 MiB) inside vaeBuf1_256M!)
    for (uint32_t s = 30u; s < 32u; ++s) {
        const uint32_t y0 = s * 32u;
        const int32_t gY0 = static_cast<int32_t>(y0) - 1;
        encodeGNApply(eng, enc, xBuf, eng->vaeBuf512_Down0TailAct,
                      eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                      1024u, 34u, 1u | 2u, 0u, 0u, gY0, 1024, BarrierKind::Compute);
        encodeConv3x3(eng, enc, eng->vaeBuf512_Down0TailAct, eng->vaeBuf1_256M, nil, res.conv1,
                      1024u, 34u, 1024u, 32u, 1u, 0, 1, static_cast<int32_t>(y0), 0, 0u, BarrierKind::Compute, 1024u);
    }
    encodeGNApply(eng, enc, eng->vaeBuf1_256M, eng->vaeBuf1_256M,
                  eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                  1024u, 64u, 1u, 960u, 960u, 0, 0, BarrierKind::AliasCompute);
    // Final 72-row conv2 (rows 952..1023, reading GN2(hConv)[951..1023] + hardware zero-clip at 1024!)
    encodeConv3x3(eng, enc, eng->vaeBuf1_256M, xBuf, nil, res.conv2,
                  1024u, 1024u, 1024u, 72u, 1u, 0, 952, 952, 0, 1u,
                  fuseDecoderStats ? BarrierKind::Compute : trailingBarrier, 1024u, 0u,
                  fuseDecoderStats ? eng->vaeStrip384 : nil, referenceGNBlocks(952u));
    if (fuseDecoderStats) {
        encodeGNStatsFinalize256(eng, enc, eng->vaeStrip384, eng->vaeBufGNMean, eng->vaeBufGNInvStd,
                                 referenceGNBlocks(1024u), trailingBarrier);
    }
}

// Phase 1/2 V1+V3c (Studio only): 1.00x 3-stage/2-stage ping-pong 512 MiB 1024x1024x128 ResNet
//   xBuf stays in vaeBuf1_256M [256..512); hConv_i8 in vaeBuf0_128M [0..128) + scales [136..140).
//   Ping-pong ActA/B [140..158) + H1A/B [165..181) overlaps GN1_apply & quant64 behind conv1 (1 barrier/strip!)
//   and overlaps dequant64+GN2 behind conv2 (1 barrier/strip!).
void encodeResnet1024Studio512(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> xBuf,
    const VaeResnetBinding &res,
    BarrierKind trailingBarrier = BarrierKind::Compute,
    bool hasPrecomputedGN1 = false,
    bool emitNextGN1 = false
) {
    id<MTLBuffer> actBufs[2] = {eng->vaeBuf512_StripH1Act, eng->vaeBuf512_StripH1ActB};
    id<MTLBuffer> h1Bufs[2]  = {eng->vaeBuf512_StripH1,    eng->vaeBuf512_StripH1B};
    const bool fuseConv2 = emitNextGN1;
    const uint32_t blksPerStrip = (1024u / kVaeConvWTileHost) * (32u / kVaeConvHTileHost); // 256
    const uint32_t totalConvBlocks = 32u * blksPerStrip; // 8,192
    const auto *conv1I8 = lookupConvI8(eng, res.conv1);
    const auto *conv2I8 = lookupConvI8(eng, res.conv2);

    // 1. Exact global GN1 stats on xBuf [256..512) (skipped when fused into previous conv2!)
    if (!hasPrecomputedGN1) {
        encodeGNStatsPartial(eng, enc, xBuf, 1024u, 1024u, 128u, 0u, 0u, BarrierKind::Compute);
        encodeGNStatsFinalize(eng, enc, eng->vaeBufGNMean, eng->vaeBufGNInvStd, 256u, BarrierKind::Compute);
    }

    // 2. Pass 1 (pipelined): GN1_apply -> conv1 -> quant64_GN2 with ONE barrier per strip!
    if (conv1I8) {
        encodeGNSiLUAbsMax16(eng, enc, xBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                             1024u, 34u, 1u | 2u, 0u, -1, 1024, 0u, BarrierKind::None);
        encodeGNSiLUAbsMax16(eng, enc, xBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                             1024u, 34u, 1u | 2u, 0u, 31, 1024, 1u, BarrierKind::Compute);
        encodeGNApplyQuantI8(eng, enc, xBuf, actBufs[0], eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                             1024u, 34u, 1u | 2u, 0u, 0u, -1, 1024, 0u, 0u, BarrierKind::Compute);
        for (uint32_t s = 0; s < 32u; ++s) {
            const bool hasNext  = (s + 1u < 32u);
            const bool hasNext2 = (s + 2u < 32u);
            const bool hasPrev  = (s > 0u);
            encodeConv3x3I8(eng, enc, actBufs[s & 1u], h1Bufs[s & 1u], nil, res.conv1, conv1I8, s & 1u,
                            1024u, 34u, 1024u, 32u, 0, 1, 0, 0, 0u,
                            (!hasNext && !hasNext2 && !hasPrev) ? BarrierKind::Compute : BarrierKind::None,
                            0u, 0u, nil, 0u, static_cast<int32_t>(s * 32u), 1024u);
            if (hasNext) {
                const int32_t nextGY0 = static_cast<int32_t>((s + 1u) * 32u) - 1;
                encodeGNApplyQuantI8(eng, enc, xBuf, actBufs[(s + 1u) & 1u],
                                     eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                                     1024u, 34u, 1u | 2u, 0u, 0u, nextGY0, 1024,
                                     (s + 1u) % 3u, (s + 1u) & 1u,
                                     (!hasNext2 && !hasPrev) ? BarrierKind::Compute : BarrierKind::None);
            }
            if (hasNext2) {
                const int32_t next2GY0 = static_cast<int32_t>((s + 2u) * 32u) - 1;
                encodeGNSiLUAbsMax16(eng, enc, xBuf, eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                                     1024u, 34u, 1u | 2u, 0u, next2GY0, 1024,
                                     (s + 2u) % 3u,
                                     (!hasPrev) ? BarrierKind::Compute : BarrierKind::None);
            }
            if (hasPrev) {
                const uint32_t ps = s - 1u;
                encodeQuant64AndGNStats(eng, enc, h1Bufs[ps & 1u], eng->vaeBuf0_128M, eng->vaeBuf512_H01Scales,
                                        1024u, 32u, 128u, ps * 32u, ps * 8u, BarrierKind::Compute);
            }
        }
    } else {
        encodeGNApply(eng, enc, xBuf, actBufs[0],
                      eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                      1024u, 34u, 1u | 2u, 0u, 0u, -1, 1024, BarrierKind::Compute);
        for (uint32_t s = 0; s < 32u; ++s) {
            const bool hasNext = (s + 1u < 32u);
            const bool hasPrev = (s > 0u);
            encodeConv3x3(eng, enc, actBufs[s & 1u], h1Bufs[s & 1u], nil, res.conv1,
                          1024u, 34u, 1024u, 32u, 1u, 0, 1, 0, 0, 0u,
                          (!hasNext && !hasPrev) ? BarrierKind::Compute : BarrierKind::None);
            if (hasNext) {
                const int32_t nextGY0 = static_cast<int32_t>((s + 1u) * 32u) - 1;
                encodeGNApply(eng, enc, xBuf, actBufs[(s + 1u) & 1u],
                              eng->vaeBufGNMean, eng->vaeBufGNInvStd, res.norm1,
                              1024u, 34u, 1u | 2u, 0u, 0u, nextGY0, 1024,
                              hasPrev ? BarrierKind::None : BarrierKind::Compute);
            }
            if (hasPrev) {
                const uint32_t ps = s - 1u;
                encodeQuant64AndGNStats(eng, enc, h1Bufs[ps & 1u], eng->vaeBuf0_128M, eng->vaeBuf512_H01Scales,
                                        1024u, 32u, 128u, ps * 32u, ps * 8u, BarrierKind::Compute);
            }
        }
    }
    encodeQuant64AndGNStats(eng, enc, h1Bufs[31u & 1u], eng->vaeBuf0_128M, eng->vaeBuf512_H01Scales,
                            1024u, 32u, 128u, 31u * 32u, 31u * 8u, BarrierKind::Compute);
    encodeGNStatsFinalize(eng, enc, eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, 256u, BarrierKind::Compute);

    // 3. Pass 2 (pipelined): dequant64+GN2 -> conv2 (+ optional fused next GN1!)
    if (conv2I8) {
        encodeDequant64GNSiLUAbsMax16(eng, enc, eng->vaeBuf0_128M, eng->vaeBuf512_H01Scales,
                                      eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                                      1024u, 1024u, -1, 34u, 1u, 0u, BarrierKind::None);
        encodeDequant64GNSiLUAbsMax16(eng, enc, eng->vaeBuf0_128M, eng->vaeBuf512_H01Scales,
                                      eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                                      1024u, 1024u, 31, 34u, 1u, 1u, BarrierKind::Compute);
        encodeDequant64GNApplyQuantI8(eng, enc, eng->vaeBuf0_128M, eng->vaeBuf512_H01Scales,
                                      actBufs[0], eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                                      1024u, 1024u, -1, 34u, 1u, 0u, 0u, BarrierKind::Compute);
        for (uint32_t s = 0; s < 32u; ++s) {
            const uint32_t y0 = s * 32u;
            const bool hasNext  = (s + 1u < 32u);
            const bool hasNext2 = (s + 2u < 32u);
            encodeConv3x3I8(eng, enc, actBufs[s & 1u], xBuf, nil, res.conv2, conv2I8, s & 1u,
                            1024u, 34u, 1024u, 32u, 0, 1, static_cast<int32_t>(y0), 0, 1u,
                            (!hasNext && !hasNext2) ? (fuseConv2 ? BarrierKind::Compute : trailingBarrier) : BarrierKind::None,
                            1024u, 0u, fuseConv2 ? eng->vaeBufGNPartials_196 : nil, s * blksPerStrip);
            if (hasNext) {
                const int32_t nextGY0 = static_cast<int32_t>((s + 1u) * 32u) - 1;
                encodeDequant64GNApplyQuantI8(eng, enc, eng->vaeBuf0_128M, eng->vaeBuf512_H01Scales,
                                              actBufs[(s + 1u) & 1u], eng->vaeBufGNMean2, eng->vaeBufGNInvStd2,
                                              res.norm2, 1024u, 1024u, nextGY0, 34u, 1u,
                                              (s + 1u) % 3u, (s + 1u) & 1u,
                                              hasNext2 ? BarrierKind::None : BarrierKind::Compute);
            }
            if (hasNext2) {
                const int32_t next2GY0 = static_cast<int32_t>((s + 2u) * 32u) - 1;
                encodeDequant64GNSiLUAbsMax16(eng, enc, eng->vaeBuf0_128M, eng->vaeBuf512_H01Scales,
                                              eng->vaeBufGNMean2, eng->vaeBufGNInvStd2, res.norm2,
                                              1024u, 1024u, next2GY0, 34u, 1u,
                                              (s + 2u) % 3u, BarrierKind::Compute);
            }
        }
    } else {
        encodeDequant64GNApplyStrip(eng, enc, eng->vaeBuf0_128M, eng->vaeBuf512_H01Scales,
                                    actBufs[0], eng->vaeBufGNMean2, eng->vaeBufGNInvStd2,
                                    res.norm2, 1024u, 1024u, -1, 34u, 1u, BarrierKind::Compute);
        for (uint32_t s = 0; s < 32u; ++s) {
            const uint32_t y0 = s * 32u;
            if (s + 1u < 32u) {
                const int32_t nextGY0 = static_cast<int32_t>((s + 1u) * 32u) - 1;
                encodeConv3x3(eng, enc, actBufs[s & 1u], xBuf, nil, res.conv2,
                              1024u, 34u, 1024u, 32u, 1u, 0, 1, static_cast<int32_t>(y0), 0, 1u,
                              BarrierKind::None, 1024u, 0u,
                              fuseConv2 ? eng->vaeBufGNPartials_196 : nil, s * blksPerStrip);
                encodeDequant64GNApplyStrip(eng, enc, eng->vaeBuf0_128M, eng->vaeBuf512_H01Scales,
                                            actBufs[(s + 1u) & 1u], eng->vaeBufGNMean2, eng->vaeBufGNInvStd2,
                                            res.norm2, 1024u, 1024u, nextGY0, 34u, 1u, BarrierKind::Compute);
            } else {
                encodeConv3x3(eng, enc, actBufs[s & 1u], xBuf, nil, res.conv2,
                              1024u, 34u, 1024u, 32u, 1u, 0, 1, static_cast<int32_t>(y0), 0, 1u,
                              fuseConv2 ? BarrierKind::Compute : trailingBarrier, 1024u, 0u,
                              fuseConv2 ? eng->vaeBufGNPartials_196 : nil, s * blksPerStrip);
            }
        }
    }
    if (fuseConv2) {
        encodeGNStatsFinalize256(eng, enc, eng->vaeBufGNPartials_196, eng->vaeBufGNMean, eng->vaeBufGNInvStd, totalConvBlocks, trailingBarrier);
    }
}

void encodeMidAttention(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> xBuf,
    const VaeMidAttnBinding &attn,
    bool useStrip,
    BarrierKind trailingBarrier = BarrierKind::Compute,
    bool hasPrecomputedGN = false
) {
    NSError *err = nil;
    // 1. GroupNorm (no SiLU!) xBuf [0..16] -> vaeMidNorm [16..32]
    if (hasPrecomputedGN) {
        encodeGNApply(eng, enc, xBuf, eng->vaeMidNorm, eng->vaeBufGNMean, eng->vaeBufGNInvStd, attn.groupNorm, 128u, 128u, 0u, 0u, 0u, 0, 0, BarrierKind::Compute);
    } else {
        encodeGNFull(eng, enc, xBuf, eng->vaeMidNorm, attn.groupNorm, 128u, 128u, 0u, BarrierKind::Compute);
    }

    // 2. Phase 1 A1: Fused QKV Linear + Split directly into Q [80..96], K [96..112], V [112..128]
    //    (Eliminates vae_split_qkv_512 dispatch, 192 MiB DRAM copy, and 48 MiB vaeMidQKV!)
    const bool useI8QK = !kOfflineReference && (eng->psoVaeQuantQK512I8 != nil) && (eng->psoVaeMidFlashAttnI8QK8SG != nil);
    const uint32_t midLinearBucket = vaeBucket(eng, UPCELLO_PROF_VAE_ENC_MID_LINEAR, UPCELLO_PROF_VAE_DEC_MID_LINEAR);
    const uint32_t midFlashBucket  = vaeBucket(eng, UPCELLO_PROF_VAE_ENC_MID_FLASH_ATTN, UPCELLO_PROF_VAE_DEC_MID_FLASH_ATTN);
    id<MTLTensor> tNorm = getOrRegisterTensor2D(eng, eng->vaeMidNorm, 512u, 16384u, &err);
    {
        // When useI8QK, vaeMidQI8 [16..24) & vaeMidKI8 [24..32) alias dead vaeMidNorm [16..32), so emit AliasCompute!
        ScopedGpuProfile _prof(eng, enc, midLinearBucket, useI8QK ? BarrierKind::AliasCompute : BarrierKind::Compute);
        [eng->argTable setResource:tNorm.gpuResourceID atBufferIndex:0];
        [eng->argTable setResource:attn.qkvWeight.gpuResourceID atBufferIndex:1];
        [eng->argTable setAddress:eng->vaeMidQ.gpuAddress atIndex:2];
        [eng->argTable setAddress:eng->vaeMidK.gpuAddress atIndex:3];
        [eng->argTable setAddress:eng->vaeMidV.gpuAddress atIndex:4];
        [eng->argTable setAddress:(eng->mmapBuf.gpuAddress + attn.qkvBiasOffset) atIndex:5];
        [enc setComputePipelineState:eng->psoVaeLinearQKVSplit512];
        [enc dispatchThreadgroups:MTLSizeMake(1536u / 64u, 16384u / 64u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    // 3. Phase 1 A1 + Phase 3A (Studio-only INT8 Q@K^T, lossless BF16 P@V): Cooperative 1x-QK D-Split FlashAttention
    {
        id<MTLTensor> tV = getOrRegisterTensor2D(eng, eng->vaeMidV, 512u, 16384u, &err);
        // Split-KV changes the FP32 reduction tree. Use the desktop tree on both Reference heaps.
        const uint32_t numChunks = (useStrip && !kOfflineReference) ? kVaeMidAttnSplitKV512 : kVaeMidAttnSplitKV768;
        const uint32_t chunkLen = 16384u / numChunks;
        const MTLSize grid = MTLSizeMake(16384u / 32u, 1u, 1u);
        const MTLSize tg   = MTLSizeMake(256u, 1u, 1u);

        if (useI8QK) {
            const uint64_t qScaleGPU = eng->vaeMidQKScales.gpuAddress;
            const uint64_t kScaleGPU = eng->vaeMidQKScales.gpuAddress + 16384u * sizeof(float);
            {
                ScopedGpuProfile _prof(eng, enc, midFlashBucket, BarrierKind::Compute);
                [eng->argTable setAddress:eng->vaeMidQ.gpuAddress atIndex:0];
                [eng->argTable setAddress:eng->vaeMidK.gpuAddress atIndex:1];
                [eng->argTable setAddress:eng->vaeMidQI8.gpuAddress atIndex:2];
                [eng->argTable setAddress:eng->vaeMidKI8.gpuAddress atIndex:3];
                [eng->argTable setAddress:qScaleGPU atIndex:4];
                [eng->argTable setAddress:kScaleGPU atIndex:5];
                [enc setComputePipelineState:eng->psoVaeQuantQK512I8];
                [enc dispatchThreadgroups:MTLSizeMake(16384u / 8u, 2u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            id<MTLTensor> tQI8 = getOrRegisterTensor2DI8(eng, eng->vaeMidQI8, 512u, 16384u, &err);
            id<MTLTensor> tKI8 = getOrRegisterTensor2DI8(eng, eng->vaeMidKI8, 512u, 16384u, &err);
            for (uint32_t c = 0; c < numChunks; ++c) {
                ScopedGpuProfile _prof(eng, enc, midFlashBucket, BarrierKind::Compute);
                const uint32_t flags = ((c == 0u) ? 1u : 0u) | ((c + 1u == numChunks) ? 2u : 0u);
                VaeMidAttnSplitParams p{
                    static_cast<int32_t>(c * chunkLen),
                    static_cast<int32_t>((c + 1u) * chunkLen),
                    flags,
                    0u
                };
                uint64_t pGPU = pushVaeParam(eng, p);
                [eng->argTable setResource:tQI8.gpuResourceID atBufferIndex:0];
                [eng->argTable setResource:tKI8.gpuResourceID atBufferIndex:1];
                [eng->argTable setResource:tV.gpuResourceID atBufferIndex:2];
                [eng->argTable setAddress:eng->vaeMidOut.gpuAddress atIndex:3];
                [eng->argTable setAddress:eng->vaeMidOAccFP32.gpuAddress atIndex:4];
                [eng->argTable setAddress:eng->vaeMidML.gpuAddress atIndex:5];
                [eng->argTable setAddress:pGPU atIndex:6];
                [eng->argTable setAddress:qScaleGPU atIndex:7];
                [eng->argTable setAddress:kScaleGPU atIndex:8];
                [enc setComputePipelineState:eng->psoVaeMidFlashAttnI8QK8SG];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
        } else {
            id<MTLTensor> tQ = getOrRegisterTensor2D(eng, eng->vaeMidQ, 512u, 16384u, &err);
            id<MTLTensor> tK = getOrRegisterTensor2D(eng, eng->vaeMidK, 512u, 16384u, &err);
            id<MTLComputePipelineState> flashPSO = eng->psoVaeMidFlashAttn8SG;

            for (uint32_t c = 0; c < numChunks; ++c) {
                ScopedGpuProfile _prof(eng, enc, midFlashBucket, BarrierKind::Compute);
                const uint32_t flags = ((c == 0u) ? 1u : 0u) | ((c + 1u == numChunks) ? 2u : 0u);
                VaeMidAttnSplitParams p{
                    static_cast<int32_t>(c * chunkLen),
                    static_cast<int32_t>((c + 1u) * chunkLen),
                    flags,
                    0u
                };
                uint64_t pGPU = pushVaeParam(eng, p);
                [eng->argTable setResource:tQ.gpuResourceID atBufferIndex:0];
                [eng->argTable setResource:tK.gpuResourceID atBufferIndex:1];
                [eng->argTable setResource:tV.gpuResourceID atBufferIndex:2];
                [eng->argTable setAddress:eng->vaeMidOut.gpuAddress atIndex:3];
                [eng->argTable setAddress:eng->vaeMidOAccFP32.gpuAddress atIndex:4];
                [eng->argTable setAddress:eng->vaeMidML.gpuAddress atIndex:5];
                [eng->argTable setAddress:pGPU atIndex:6];
                [enc setComputePipelineState:flashPSO];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
        }
    }

    // 4. to_out.0 Linear + In-Place Residual Add into xBuf [0..16]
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
    if (!drainAllCBSlots(eng, outErr)) return false;
    selectActiveCBSlot(eng, 0u);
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
    bool forStrip512,
    bool includeCommon,
    std::vector<PSOBatchItem> &outBatch
) {
    auto add = [&](NSString *fnName, NSUInteger reqThreads, __strong id<MTLComputePipelineState> *slot) {
        if (*slot != nil) return;
        outBatch.push_back(PSOBatchItem{vaeLib, fnName, reqThreads, true, slot});
    };
    auto addConvSpec = [&](NSString *fnName, uint32_t epMode, bool emitGN, __strong id<MTLComputePipelineState> *slot) {
        if (*slot != nil) return;
        const auto tile = vaeConvTile(eng, /*isInt8=*/false, emitGN);
        NSString *specName = [NSString stringWithFormat:@"%@_o%u_w%u_h%u_t%u_ep%u_gn%u",
                              fnName, tile.channels, kVaeConvWTileHost, tile.height, tile.threads, epMode, emitGN ? 1u : 0u];
        outBatch.push_back(PSOBatchItem{
            vaeLib, fnName, tile.threads, true, slot,
            makeVAEConvConstants(epMode, emitGN, tile.compact()), specName
        });
    };
    auto addUpConvSpec = [&](NSString *fnName, uint32_t oTile, uint32_t wTile, bool emitGN, __strong id<MTLComputePipelineState> *slot) {
        if (*slot != nil) return;
        NSString *specName = [NSString stringWithFormat:@"%@_o%u_w%u_h%u_t%u_gn%u",
                              fnName, oTile, wTile, kVaeUpConvHTileHost, kVaeUpConvThreadsHost, emitGN ? 1u : 0u];
        outBatch.push_back(PSOBatchItem{
            vaeLib, fnName, kVaeUpConvThreadsHost, true, slot,
            makeVAEUpConvConstants(emitGN), specName
        });
    };
    auto addConvI8Spec = [&](NSString *fnName, uint32_t epMode, bool emitGN, __strong id<MTLComputePipelineState> *slot) {
        if (*slot != nil) return;
        const auto tile = vaeConvTile(eng, /*isInt8=*/true, emitGN);
        NSString *specName = [NSString stringWithFormat:@"%@_asym_o%u_w%u_h%u_t%u_ep%u_gn%u",
                              fnName, tile.channels, kVaeConvWTileHost, tile.height, tile.threads, epMode, emitGN ? 1u : 0u];
        outBatch.push_back(PSOBatchItem{
            vaeLib, fnName, tile.threads, true, slot,
            makeVAEConvConstants(epMode, emitGN, tile.compact()), specName
        });
    };

    constexpr bool isRef = kOfflineReference;

    // Note: reqThreads > 0 sets requiredThreadsPerThreadgroup = (reqThreads, 1, 1) (1D TGs ONLY!).
    // 2D TGs such as (32, 8, 1) MUST pass reqThreads = 0!
    if (includeCommon) {
        add(@"vae_rgb_nchw_to_conv_in3",          256, &eng->psoVaeRgbToConvIn3);
        add(@"vae_encoder_conv_out_16",           128, &eng->psoVaeEncConvOut16);
        add(@"vae_decoder_gn_conv_out_rgb",       256, &eng->psoVaeDecGNConvOutRgb);
        add(@"vae_gn_stats_partial_v2",           256, &eng->psoVaeGNPartialV2);
        add(@"vae_gn_stats_finalize",             32,  &eng->psoVaeGNFinalize);
        add(@"vae_gn_stats_finalize_256",         256, &eng->psoVaeGNFinalize256);
        add(@"vae_gn_apply",                      0,   &eng->psoVaeGNApply);
        add(@"vae_conv1x1_hwio_bf16",             128, &eng->psoVaeConv1x1);
        add(@"vae_linear_bf16",                   128, &eng->psoVaeLinear);
        add(@"vae_linear_qkv_split_512_bf16",     128, &eng->psoVaeLinearQKVSplit512);

        addConvSpec(@"vae_conv3x3_s1_128x128",   0u, false, &eng->psoVaeConvS1_128_ep[0][0]);
        addConvSpec(@"vae_conv3x3_s1_128x128",   0u, true,  &eng->psoVaeConvS1_128_ep[0][1]);
        addConvSpec(@"vae_conv3x3_s1_128x128",   1u, false, &eng->psoVaeConvS1_128_ep[1][0]);
        addConvSpec(@"vae_conv3x3_s1_128x128",   1u, true,  &eng->psoVaeConvS1_128_ep[1][1]);
        addConvSpec(@"vae_conv3x3_s1_256x256",   0u, false, &eng->psoVaeConvS1_256_ep[0][0]);
        addConvSpec(@"vae_conv3x3_s1_256x256",   1u, false, &eng->psoVaeConvS1_256_ep[1][0]);
        addConvSpec(@"vae_conv3x3_s1_512x34",    0u, false, &eng->psoVaeConvS1_512x34_ep[0][0]);
        addConvSpec(@"vae_conv3x3_s1_512x34",    1u, false, &eng->psoVaeConvS1_512x34_ep[1][0]);
        addConvSpec(@"vae_conv3x3_s2_256x256",   0u, false, &eng->psoVaeConvS2_256_ep[0][0]);
        addConvSpec(@"vae_conv3x3_s2_512x512",   0u, false, &eng->psoVaeConvS2_512_ep[0][0]);
        addConvSpec(@"vae_conv3x3_s2_1024x1024", 0u, false, &eng->psoVaeConvS2_1024_ep[0][0]);

        addUpConvSpec(@"vae_upconv2x2_128x128",  64u, 16u, true,  &eng->psoVaeUpConv2x2_128_gn);
        addUpConvSpec(@"vae_upconv2x2_256x256", 128u,  8u, true,  &eng->psoVaeUpConv2x2_256_gn);

        if (isRef) {
            // Reference (tierId == 3): 100% BF16 throughout (zero INT8 Conv3x3 / INT8-QK / quant PSOs!)
            addConvSpec(@"vae_conv3x3_s1_256x256", 0u, true,  &eng->psoVaeConvS1_256_ep[0][1]);
            addConvSpec(@"vae_conv3x3_s1_256x256", 1u, true,  &eng->psoVaeConvS1_256_ep[1][1]);
            addConvSpec(@"vae_conv3x3_s1_512x512", 0u, true,  &eng->psoVaeConvS1_512_ep[0][1]);
            addConvSpec(@"vae_conv3x3_s1_512x34",  0u, true,  &eng->psoVaeConvS1_512x34_ep[0][1]);
            addConvSpec(@"vae_conv3x3_s1_512x34",  1u, true,  &eng->psoVaeConvS1_512x34_ep[1][1]);
            addConvSpec(@"vae_conv3x3_s1_512x34",  2u, false, &eng->psoVaeConvS1_512x34_ep[2][0]);
            add(@"vae_mid_flash_attention_d512_8sg", 256, &eng->psoVaeMidFlashAttn8SG);
        } else {
            // Studio: Phase 3A INT8 Conv3x3 (up1..3) + INT8-QK Mid-Attn (both Apple10 & Apple11!)
            add(@"vae_quant_qk_512_i8",                   256, &eng->psoVaeQuantQK512I8);
            add(eng->useMacVAESchedule ? @"vae_mid_flash_attention_d512_i8qk_local_8sg"
                                       : @"vae_mid_flash_attention_d512_i8qk_8sg",
                256, &eng->psoVaeMidFlashAttnI8QK8SG);
            add(@"vae_gn_silu_absmax_32tg",               256, &eng->psoVaeGNSiLUAbsMax32);
            add(@"vae_gn_apply_quant_i8",                 0,   &eng->psoVaeGNApplyQuantI8);
            addConvI8Spec(@"vae_conv3x3_i8_s1_256x256", 0u, false, &eng->psoVaeConvI8S1_256_ep[0][0]);
            addConvI8Spec(@"vae_conv3x3_i8_s1_256x256", 0u, true,  &eng->psoVaeConvI8S1_256_ep[0][1]);
            addConvI8Spec(@"vae_conv3x3_i8_s1_256x256", 1u, false, &eng->psoVaeConvI8S1_256_ep[1][0]);
            addConvI8Spec(@"vae_conv3x3_i8_s1_256x256", 1u, true,  &eng->psoVaeConvI8S1_256_ep[1][1]);
            addConvI8Spec(@"vae_conv3x3_i8_s1_512x512", 0u, true,  &eng->psoVaeConvI8S1_512_ep[0][1]);
            addConvI8Spec(@"vae_conv3x3_i8_s1_512x34",  0u, false, &eng->psoVaeConvI8S1_512x34_ep[0][0]);
            addConvI8Spec(@"vae_conv3x3_i8_s1_512x34",  0u, true,  &eng->psoVaeConvI8S1_512x34_ep[0][1]);
            addConvI8Spec(@"vae_conv3x3_i8_s1_512x34",  1u, false, &eng->psoVaeConvI8S1_512x34_ep[1][0]);
            addConvI8Spec(@"vae_conv3x3_i8_s1_512x34",  1u, true,  &eng->psoVaeConvI8S1_512x34_ep[1][1]);
            addConvI8Spec(@"vae_conv3x3_i8_s1_512x34",  2u, false, &eng->psoVaeConvI8S1_512x34_ep[2][0]);
            addConvI8Spec(@"vae_conv3x3_i8_s1_1024x34", 0u, false, &eng->psoVaeConvI8S1_1024x34_ep[0][0]);
        }
    }

    // Heap-mode-specific PSOs (768 MiB full vs 512 MiB strip; alternate mode compiled lazily only if flipped at runtime)
    if (!forStrip512) {
        addUpConvSpec(@"vae_upconv2x2_512x512", 64u, 16u, true, &eng->psoVaeUpConv2x2_512_gn);
        addConvSpec(@"vae_conv3x3_s1_1024x66", 0u, false, &eng->psoVaeConvS1_1024x66_ep[0][0]);
        addConvSpec(@"vae_conv3x3_s1_1024x66", 1u, false, &eng->psoVaeConvS1_1024x66_ep[1][0]);
        if (isRef) {
            addConvSpec(@"vae_conv3x3_s1_1024x66", 0u, true,  &eng->psoVaeConvS1_1024x66_ep[0][1]);
            addConvSpec(@"vae_conv3x3_s1_1024x66", 1u, true,  &eng->psoVaeConvS1_1024x66_ep[1][1]);
            addConvSpec(@"vae_conv3x3_s1_1024x34", 0u, false, &eng->psoVaeConvS1_1024x34_ep[0][0]);
        } else {
            addConvI8Spec(@"vae_conv3x3_i8_s1_1024x66", 0u, false, &eng->psoVaeConvI8S1_1024x66_ep[0][0]);
            addConvI8Spec(@"vae_conv3x3_i8_s1_1024x66", 0u, true,  &eng->psoVaeConvI8S1_1024x66_ep[0][1]);
            addConvI8Spec(@"vae_conv3x3_i8_s1_1024x66", 1u, false, &eng->psoVaeConvI8S1_1024x66_ep[1][0]);
            addConvI8Spec(@"vae_conv3x3_i8_s1_1024x66", 1u, true,  &eng->psoVaeConvI8S1_1024x66_ep[1][1]);
        }
    } else {
        addConvSpec(@"vae_conv3x3_s1_1024x34",   0u, false, &eng->psoVaeConvS1_1024x34_ep[0][0]);
        addConvSpec(@"vae_conv3x3_s1_1024x18",   0u, false, &eng->psoVaeConvS1_1024x18_ep[0][0]);
        addConvSpec(@"vae_conv3x3_s1_1024x960",  1u, false, &eng->psoVaeConvS1_1024x960_ep[1][0]);
        addConvSpec(@"vae_conv3x3_s1_1024x1024", 1u, false, &eng->psoVaeConvS1_1024_ep[1][0]);
        if (isRef) {
            addUpConvSpec(@"vae_upconv2x2_512x512", 64u, 16u, true, &eng->psoVaeUpConv2x2_512_gn);
            addUpConvSpec(@"vae_upconv2x2_512x512", 64u, 16u, false, &eng->psoVaeUpConv2x2_512);
            add(@"vae_gather_strip_with_saved", 0, &eng->psoVaeGatherStrip);
            addConvSpec(@"vae_conv3x3_s1_1024x34",   0u, true, &eng->psoVaeConvS1_1024x34_ep[0][1]);
            addConvSpec(@"vae_conv3x3_s1_1024x18",   0u, true, &eng->psoVaeConvS1_1024x18_ep[0][1]);
            addConvSpec(@"vae_conv3x3_s1_1024x960",  1u, true, &eng->psoVaeConvS1_1024x960_ep[1][1]);
            addConvSpec(@"vae_conv3x3_s1_1024x1024", 1u, true, &eng->psoVaeConvS1_1024_ep[1][1]);
            addConvSpec(@"vae_conv3x3_s1_1024x66", 0u, false, &eng->psoVaeConvS1_1024x66_ep[0][0]);
            addConvSpec(@"vae_conv3x3_s1_1024x66", 1u, true,  &eng->psoVaeConvS1_1024x66_ep[1][1]);
        } else {
            addUpConvSpec(@"vae_upconv2x2_512x512", 64u, 16u, false, &eng->psoVaeUpConv2x2_512);
            add(@"vae_quant64_and_gn_stats",           256, &eng->psoVaeQuant64AndGNStats);
            add(@"vae_dequant64_gather_strip",         0,   &eng->psoVaeDequant64GatherStrip);
            add(@"vae_dequant64_gn_silu_absmax_32tg",  256, &eng->psoVaeDequant64GNSiLUAbsMax32);
            add(@"vae_dequant64_gn_apply_quant_i8",    0,   &eng->psoVaeDequant64GNApplyQuantI8);
            addConvI8Spec(@"vae_conv3x3_i8_s1_1024x34", 1u, false, &eng->psoVaeConvI8S1_1024x34_ep[1][0]);
            addConvI8Spec(@"vae_conv3x3_i8_s1_1024x34", 1u, true,  &eng->psoVaeConvI8S1_1024x34_ep[1][1]);
        }
    }
}

bool ensureVAEPSOsReady(
    UpcelloMetal4EngineOpaque *eng,
    bool forStrip512,
    NSString **outError
) {
    if (!eng || !eng->hasVAE) return true;
    if (forStrip512 ? eng->vaePSOs512Ready : eng->vaePSOs768Ready) {
        return true;
    }
    if (eng->vaeLib == nil || eng->compiler == nil) {
        if (outError) *outError = @"VAE library or compiler unavailable for lazy PSO compilation.";
        return false;
    }

    std::vector<PSOBatchItem> lazyBatch;
    lazyBatch.reserve(16);
    collectVAEPSOs(eng, eng->vaeLib, forStrip512, /*includeCommon=*/false, lazyBatch);
    if (lazyBatch.empty()) {
        if (forStrip512) eng->vaePSOs512Ready = true;
        else eng->vaePSOs768Ready = true;
        return true;
    }

    struct LazyPSOState {
        std::mutex mtx;
        NSError *firstErr = nil;
        bool anyFailed = false;
    };
    auto state = std::make_shared<LazyPSOState>();
    dispatch_group_t grp = dispatch_group_create();
    NSMutableArray<id<MTL4CompilerTask>> *tasks = [NSMutableArray arrayWithCapacity:lazyBatch.size()];
    NSMutableArray<MTL4ComputePipelineDescriptor *> *descs = [NSMutableArray arrayWithCapacity:lazyBatch.size()];

    for (const PSOBatchItem &item : lazyBatch) {
        MTL4LibraryFunctionDescriptor *fn = [[MTL4LibraryFunctionDescriptor alloc] init];
        fn.library = item.library;
        fn.name = item.fnName;
        MTL4ComputePipelineDescriptor *pd = [[MTL4ComputePipelineDescriptor alloc] init];
        if (item.constantValues != nil) {
            MTL4SpecializedFunctionDescriptor *specFn = [[MTL4SpecializedFunctionDescriptor alloc] init];
            specFn.functionDescriptor = fn;
            specFn.constantValues = item.constantValues;
            specFn.specializedName = item.specializedName ?: item.fnName;
            pd.computeFunctionDescriptor = specFn;
        } else {
            pd.computeFunctionDescriptor = fn;
        }
        pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = item.tgMultipleOf32 ? YES : NO;
        if (item.reqThreads > 0) {
            pd.requiredThreadsPerThreadgroup = MTLSizeMake(item.reqThreads, 1, 1);
        }

        if (eng->loadedArchive != nil) {
            NSError *archErr = nil;
            id<MTLComputePipelineState> cached = [eng->loadedArchive newComputePipelineStateWithDescriptor:pd error:&archErr];
            if (cached != nil) {
                *(item.targetSlot) = cached;
                continue;
            }
        }

        [descs addObject:pd];
        __strong id<MTLComputePipelineState> *slot = item.targetSlot;
        NSString *nameCopy = item.specializedName ?: item.fnName;
        dispatch_group_enter(grp);
        id<MTL4CompilerTask> task = [eng->compiler newComputePipelineStateWithDescriptor:pd
                                                                     compilerTaskOptions:eng->lookupTaskOpts
                                                                       completionHandler:^(id<MTLComputePipelineState> pso, NSError *err) {
            {
                std::lock_guard<std::mutex> lk(state->mtx);
                if (pso != nil) {
                    *slot = pso;
                } else {
                    state->anyFailed = true;
                    if (state->firstErr == nil) {
                        state->firstErr = err ?: [NSError errorWithDomain:@"UpcelloVAE" code:31
                                                                 userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Lazy VAE PSO compile failed for '%@'.", nameCopy]}];
                    }
                }
            }
            dispatch_group_leave(grp);
        }];
        if (task != nil) {
            [tasks addObject:task];
        }
    }

    for (id<MTL4CompilerTask> task in tasks) {
        [task waitUntilCompleted];
    }
    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    [tasks removeAllObjects];
    [descs removeAllObjects];

    if (state->anyFailed) {
        if (outError) *outError = state->firstErr.localizedDescription ?: @"Lazy VAE PSO compilation failed.";
        return false;
    }
    for (const PSOBatchItem &item : lazyBatch) {
        if (*(item.targetSlot) == nil) {
            if (outError) *outError = [NSString stringWithFormat:@"Missing lazily compiled VAE PSO '%@'.", item.specializedName ?: item.fnName];
            return false;
        }
    }

    if (forStrip512) eng->vaePSOs512Ready = true;
    else eng->vaePSOs768Ready = true;
    return true;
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

    // Record VAE encoder & decoder mmap byte spans for R6 sliding-window F_RDADVISE prefetch
    eng->vaeEncMmapRange = {};
    eng->vaeDecMmapRange = {};
    for (NSString *tName in tensorMap) {
        NSDictionary *meta = tensorMap[tName];
        if (![meta isKindOfClass:[NSDictionary class]]) continue;
        const uint64_t off = [meta[@"data_offset"] unsignedLongLongValue];
        const uint64_t bytes = [meta[@"data_bytes"] unsignedLongLongValue];
        if ([tName hasPrefix:@"vae.encoder."]) {
            eng->vaeEncMmapRange.include(off, bytes);
        } else if ([tName hasPrefix:@"vae.decoder."]) {
            eng->vaeDecMmapRange.include(off, bytes);
        }
    }

    // 2. Phase 1 V2 + Phase 3A V5: Fold up_blocks.{0,1,2}.upsamplers.0.conv (3x3 -> 4x 2x2 phases, 100% lossless BF16!)
    //    Reference (tierId == 3): 100% BF16 throughout (0 INT8 buffers).
    //    Studio   : All 3 upsamplers lossless BF16 (up1.up upgraded to 128x8x8 8-SG: -3.5 ms lossless on both!),
    //                             asymmetric 255-level SiLU INT8 on up1..3 conv3x3 (+18.3 MiB), & lossless INT8 Q@K^T mid-attn!
    constexpr bool enableStudioVaeI8 = !kOfflineReference;
    eng->vaeConvI8Map.clear();

    {
        NSUInteger totalFoldedBytes = 0u;
        for (int u = 0; u < 3; ++u) {
            const VaeConv3x3Binding &conv = eng->vaeDec.upSamplers[u];
            totalFoldedBytes += 4u * static_cast<NSUInteger>(conv.outCh) * conv.inCh * 4u * sizeof(uint16_t);
        }
        eng->vaeBufFoldedUpWeights = [eng->device newBufferWithLength:alignUp(std::max<NSUInteger>(totalFoldedBytes, kPageAlign), kPageAlign)
                                                              options:MTLResourceStorageModeShared];
        if (!eng->vaeBufFoldedUpWeights) {
            if (outError) {
                *outError = [NSError errorWithDomain:@"UpcelloVAE" code:19
                                            userInfo:@{NSLocalizedDescriptionKey: @"Failed allocating folded 2x2 upsampler weight buffer."}];
            }
            return false;
        }
        [eng->weightAllocations addObject:eng->vaeBufFoldedUpWeights];

        uint8_t *foldedBase = static_cast<uint8_t *>(eng->vaeBufFoldedUpWeights.contents);
        const uint8_t *mmapBase = static_cast<const uint8_t *>(eng->mmapBuf.contents);
        NSUInteger cursor = 0u;

        for (int u = 0; u < 3; ++u) {
            const VaeConv3x3Binding &conv = eng->vaeDec.upSamplers[u];
            const uint32_t O = conv.outCh;
            const uint32_t C = conv.inCh;
            const size_t planeOC = static_cast<size_t>(O) * C;
            const NSUInteger phaseBytes = static_cast<NSUInteger>(4u * planeOC * sizeof(uint16_t));
            const uint16_t *src = reinterpret_cast<const uint16_t *>(mmapBase + conv.weightOffset);

            for (int py = 0; py < 2; ++py) {
                for (int px = 0; px < 2; ++px) {
                    const int phase = py * 2 + px;
                    uint16_t *dst = reinterpret_cast<uint16_t *>(foldedBase + cursor);
                    for (int my = 0; my < 2; ++my) {
                        const int ky0 = (py == 0) ? (my == 0 ? 0 : 1) : (my == 0 ? 0 : 2);
                        const int ky1 = (py == 0) ? (my == 0 ? 0 : 2) : (my == 0 ? 1 : 2);
                        for (int mx = 0; mx < 2; ++mx) {
                            const int kx0 = (px == 0) ? (mx == 0 ? 0 : 1) : (mx == 0 ? 0 : 2);
                            const int kx1 = (px == 0) ? (mx == 0 ? 0 : 2) : (mx == 0 ? 1 : 2);
                            uint16_t *dstPlane = dst + static_cast<size_t>(my * 2 + mx) * planeOC;
                            for (size_t i = 0; i < planeOC; ++i) {
                                float sum = 0.0f;
                                for (int ky = ky0; ky <= ky1; ++ky) {
                                    for (int kx = kx0; kx <= kx1; ++kx) {
                                        sum += bf16ToFloat(src[static_cast<size_t>(ky * 3 + kx) * planeOC + i]);
                                    }
                                }
                                dstPlane[i] = floatToBF16(sum);
                            }
                        }
                    }

                    MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
                    td.dataType = MTLTensorDataTypeBFloat16;
                    td.dimensions = makeExtents4D(O, C, 2, 2);
                    td.strides = makeExtents4D(1, O,
                                               static_cast<NSInteger>(O) * C,
                                               static_cast<NSInteger>(O) * C * 2);
                    td.usage = MTLTensorUsageCompute;
                    td.storageMode = MTLStorageModeShared;
                    id<MTLTensor> tFold = [eng->vaeBufFoldedUpWeights newTensorWithDescriptor:td offset:cursor error:outError];
                    if (!tFold) return false;
                    eng->vaeFoldedUpTensors[u][phase] = tFold;
                    [eng->weightAllocations addObject:tFold];
                    cursor += phaseBytes;
                }
            }
        }
    }

    // 2b. Phase 3A V5 (Studio only): On-init per-output-channel symmetric INT8 weight quantization
    if (enableStudioVaeI8) {
        std::vector<const VaeConv3x3Binding *> convTargets;
        convTargets.reserve(18);
        for (int u = 1; u <= 3; ++u) {
            for (int r = 0; r < 3; ++r) {
                convTargets.push_back(&eng->vaeDec.upRes[u][r].conv1);
                convTargets.push_back(&eng->vaeDec.upRes[u][r].conv2);
            }
        }

        NSUInteger totalWBytes = 0u;
        NSUInteger totalSBytes = 0u;
        for (const VaeConv3x3Binding *c : convTargets) {
            totalWBytes += alignUp(static_cast<NSUInteger>(9u) * c->inCh * c->outCh, 256u);
            // Pack [chScale[O], wSumAll[O], wTapSum[9][O]] = 11 * O floats for exact asymmetric SiLU offset!
            totalSBytes += alignUp(static_cast<NSUInteger>(11u) * c->outCh * sizeof(float), 256u);
        }

        eng->vaeBufInt8Weights = [eng->device newBufferWithLength:alignUp(totalWBytes, kPageAlign)
                                                          options:MTLResourceStorageModeShared];
        eng->vaeBufInt8Scales  = [eng->device newBufferWithLength:alignUp(totalSBytes, kPageAlign)
                                                          options:MTLResourceStorageModeShared];
        if (!eng->vaeBufInt8Weights || !eng->vaeBufInt8Scales) {
            if (outError) {
                *outError = [NSError errorWithDomain:@"UpcelloVAE" code:20
                                            userInfo:@{NSLocalizedDescriptionKey: @"Failed allocating Studio INT8 VAE weight buffers."}];
            }
            return false;
        }
        [eng->weightAllocations addObject:eng->vaeBufInt8Weights];
        [eng->weightAllocations addObject:eng->vaeBufInt8Scales];

        uint8_t *wBase = static_cast<uint8_t *>(eng->vaeBufInt8Weights.contents);
        uint8_t *sBase = static_cast<uint8_t *>(eng->vaeBufInt8Scales.contents);
        const uint8_t *mmapBase = static_cast<const uint8_t *>(eng->mmapBuf.contents);
        NSUInteger wCursor = 0u;
        NSUInteger sCursor = 0u;
        std::vector<float> maxO;
        std::vector<float> invO;

        for (const VaeConv3x3Binding *c : convTargets) {
            const uint32_t O = c->outCh;
            const uint32_t C = c->inCh;
            const size_t rows = static_cast<size_t>(9u) * C;
            const uint16_t *src = reinterpret_cast<const uint16_t *>(mmapBase + c->weightOffset);
            int8_t *dstW = reinterpret_cast<int8_t *>(wBase + wCursor);
            float  *dstS = reinterpret_cast<float *>(sBase + sCursor);

            maxO.assign(O, 0.0f);
            for (size_t r = 0; r < rows; ++r) {
                const uint16_t *sRow = src + r * O;
                for (uint32_t o = 0; o < O; ++o) {
                    const float a = std::fabs(bf16ToFloat(sRow[o]));
                    if (a > maxO[o]) maxO[o] = a;
                }
            }
            invO.resize(O);
            for (uint32_t o = 0; o < O; ++o) {
                const float sc = std::max(maxO[o] * (1.0f / 127.0f), 1e-7f);
                dstS[o] = sc;
                invO[o] = 1.0f / sc;
            }
            for (size_t r = 0; r < rows; ++r) {
                const uint16_t *sRow = src + r * O;
                int8_t *dRow = dstW + r * O;
                for (uint32_t o = 0; o < O; ++o) {
                    const float q = std::clamp(std::nearbyintf(bf16ToFloat(sRow[o]) * invO[o]), -127.0f, 127.0f);
                    dRow[o] = static_cast<int8_t>(q);
                }
            }

            // Precompute exact per-tap & total quantized weight column sums for zero-overhead asymmetric SiLU offset:
            //   dstS[0..O): chScale[o]
            //   dstS[O..2O): wSumAll[o] = sum_{t=0..8} wTapSum[t][o]
            //   dstS[(2+t)*O..(3+t)*O): wTapSum[t][o] = chScale[o] * sum_{c=0..C-1} float(W_q[t, c, o])
            float *dstWSumAll = dstS + O;
            std::memset(dstWSumAll, 0, static_cast<size_t>(10u) * O * sizeof(float));
            for (uint32_t t = 0; t < 9u; ++t) {
                float *dstTap = dstS + static_cast<size_t>(2u + t) * O;
                for (uint32_t cIdx = 0; cIdx < C; ++cIdx) {
                    const int8_t *wRow = dstW + (static_cast<size_t>(t) * C + cIdx) * O;
                    for (uint32_t o = 0; o < O; ++o) {
                        dstTap[o] += static_cast<float>(wRow[o]);
                    }
                }
                for (uint32_t o = 0; o < O; ++o) {
                    dstTap[o] *= dstS[o];
                    dstWSumAll[o] += dstTap[o];
                }
            }

            MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
            td.dataType = MTLTensorDataTypeInt8;
            td.dimensions = makeExtents4D(O, C, 3, 3);
            td.strides = makeExtents4D(1, O,
                                       static_cast<NSInteger>(O) * C,
                                       static_cast<NSInteger>(O) * C * 3);
            td.usage = MTLTensorUsageCompute;
            td.storageMode = MTLStorageModeShared;
            id<MTLTensor> tW = [eng->vaeBufInt8Weights newTensorWithDescriptor:td offset:wCursor error:outError];
            if (!tW) return false;
            [eng->weightAllocations addObject:tW];

            UpcelloMetal4EngineOpaque::VaeInt8WeightEntry entry{};
            entry.weightTensorI8 = tW;
            entry.chScaleOffset  = static_cast<uint64_t>(sCursor);
            eng->vaeConvI8Map[c->weightOffset] = entry;

            wCursor += alignUp(static_cast<NSUInteger>(rows) * O, 256u);
            sCursor += alignUp(static_cast<NSUInteger>(11u) * O * sizeof(float), 256u);
        }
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
        eng->vaeBuf768_T0     = placeAt(0,   512);
        eng->vaeBuf768_Y512   = placeAt(640, 128);
        eng->vaeBuf768_StripA = placeAt(640,  17);
        eng->vaeBuf768_SC01   = placeAt(665,  16);
        eng->vaeBuf768_StripB = placeAt(200,  17);
        eng->vaeBuf768_StripC = placeAt(260,  17);
        eng->vaeBuf768_Res1024Act66A = placeAt(512, 17);
        eng->vaeBuf768_Res1024Act66B = placeAt(529, 17);
        eng->vaeBuf768_Up3Res0Act66A = placeAt(256, 17);
        eng->vaeBuf768_Up3Res0Act66B = placeAt(273, 17);
        eng->vaeBufGNPartials_768_292 = placeAt(292, 4);
        eng->vaeBufGNPartials_768_548 = placeAt(548, 4);
    }

    eng->vaeBufStrip512Act34  = placeAt(384,  9);
    eng->vaeBufStrip512Act34B = placeAt(393,  9);
    eng->vaeBuf512_StripT0B   = placeAt(176, 17);
    eng->vaeBuf512_StripH1ActB = placeAt(149, 9);
    eng->vaeBuf512_StripH1B   = placeAt(173,  8);
    eng->vaeBufGNPartials_196 = placeAt(196,  4);
    eng->vaeBufGNPartials_260 = placeAt(260,  4);

    eng->vaeMidNorm      = placeAt(16,  16);
    eng->vaeMidQI8       = placeAt(16,   8); // Aliases dead vaeMidNorm after QKV linear -> 0 MiB extra heap!
    eng->vaeMidKI8       = placeAt(24,   8); // Aliases dead vaeMidNorm after QKV linear -> 0 MiB extra heap!
    eng->vaeMidQKV       = placeAt(32,  48);
    eng->vaeMidOAccFP32  = placeAt(32,  32); // Reuses freed vaeMidQKV [32..64) -> 0 MiB extra heap!
    eng->vaeMidML        = placeAt(64,   1); // Reuses freed vaeMidQKV [64..65) -> 128 KiB used!
    eng->vaeMidQKScales  = placeAt(65,   1); // Reuses freed vaeMidQKV [65..66) -> 128 KiB used!
    eng->vaeMidQ         = placeAt(80,  16);
    eng->vaeMidK         = placeAt(96,  16);
    eng->vaeMidV         = placeAt(112, 16);
    eng->vaeMidOut       = placeAt(128, 16);

    eng->vaeStrip384  = placeAt(384,  36);
    eng->vaeStrip420  = placeAt(420,  36);
    eng->vaeStrip456  = placeAt(456,  20);
    eng->vaeStrip476  = placeAt(476,  20);

    // Phase 1 V1 512 MiB buffers (all strictly inside [0..512 MiB))
    eng->vaeBuf512_T0Scales     = placeAt(128,   8);
    eng->vaeBuf512_H01Scales    = placeAt(136,   4);
    eng->vaeBuf512_StripT0      = placeAt(140,  17);
    eng->vaeBuf512_StripH1Act   = placeAt(140,   9);
    eng->vaeBuf512_StripSC      = placeAt(157,   8);
    eng->vaeBuf512_StripH1      = placeAt(165,   8);
    eng->vaeBuf512_Down0Main    = placeAt(256, 240);
    eng->vaeBuf512_Down0Act34   = placeAt(496,   9);
    eng->vaeBuf512_Down0Act18   = placeAt(496,   5);
    eng->vaeBuf512_Down0Tmp16   = placeAt(501,   4); // reuses Act34 after the alias barrier
#if defined(UPCELLO_OFFLINE_QC)
    eng->vaeBufGNPartials_506   = placeAt(506,   4);
#endif
    eng->vaeBuf512_Down0TailAct = placeAt(256,   9);

    // Small dedicated private aux buffers (< 1.4 MiB total)
    auto makePrivAux = [&](NSUInteger bytes) -> id<MTLBuffer> {
        id<MTLBuffer> b = [eng->device newBufferWithLength:alignUp(bytes, 256u)
                                                   options:(MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked)];
        if (b) [eng->vaeAuxAllocations addObject:b];
        return b;
    };
    eng->vaeBufGNPartials = makePrivAux(2048u * 32u * 16u);
    eng->vaeBufGNMean     = makePrivAux(32u * sizeof(float));
    eng->vaeBufGNInvStd   = makePrivAux(32u * sizeof(float));
    eng->vaeBufGNMean2    = makePrivAux(32u * sizeof(float));
    eng->vaeBufGNInvStd2  = makePrivAux(32u * sizeof(float));
    eng->vaeBufSave2Rows  = makePrivAux(2u * 1024u * 128u * sizeof(uint16_t));
    eng->vaeBufSaveScales = makePrivAux(1024u * 4u * sizeof(uint16_t));
    eng->vaeBufDecIn      = makePrivAux(128u * 128u * 16u * sizeof(uint16_t));
    eng->vaeBufActScales  = makePrivAux(2048u);

    if (!eng->vaeBuf0_256M || !eng->vaeBuf0_128M || !eng->vaeBuf0_64M || !eng->vaeBuf0_16M ||
        !eng->vaeBuf1_256M || !eng->vaeBuf1_128M || !eng->vaeBuf1_256M_off128 ||
        !eng->vaeBuf2_128M || !eng->vaeBuf2_64M || !eng->vaeBuf3_64M ||
        !eng->vaeMidNorm || !eng->vaeMidQI8 || !eng->vaeMidKI8 || !eng->vaeMidQKScales ||
        !eng->vaeMidQKV || !eng->vaeMidOAccFP32 || !eng->vaeMidML ||
        !eng->vaeMidQ || !eng->vaeMidK || !eng->vaeMidV || !eng->vaeMidOut ||
        !eng->vaeStrip384 || !eng->vaeStrip420 || !eng->vaeStrip456 || !eng->vaeStrip476 ||
        !eng->vaeBuf512_T0Scales || !eng->vaeBuf512_H01Scales || !eng->vaeBuf512_StripT0 ||
        !eng->vaeBuf512_StripH1Act || !eng->vaeBuf512_StripSC || !eng->vaeBuf512_StripH1 ||
        !eng->vaeBuf512_Down0Main || !eng->vaeBuf512_Down0Act34 ||
        !eng->vaeBuf512_Down0Act18 || !eng->vaeBuf512_Down0Tmp16 || !eng->vaeBuf512_Down0TailAct ||
        !eng->vaeBufStrip512Act34 || !eng->vaeBufStrip512Act34B ||
        !eng->vaeBuf512_StripT0B ||
        !eng->vaeBuf512_StripH1ActB || !eng->vaeBuf512_StripH1B ||
        !eng->vaeBufGNPartials_196 || !eng->vaeBufGNPartials_260 || (kOfflineReference && !eng->vaeBufGNPartials_506) ||
        !eng->vaeBufGNPartials || !eng->vaeBufGNMean || !eng->vaeBufGNInvStd ||
        !eng->vaeBufGNMean2 || !eng->vaeBufGNInvStd2 || !eng->vaeBufSave2Rows ||
        !eng->vaeBufSaveScales || !eng->vaeBufDecIn || !eng->vaeBufActScales ||
        (eng->heapSizeBytes >= 768ull * MiB &&
         (!eng->vaeBuf2_256M_768 || !eng->vaeBuf768_T0 || !eng->vaeBuf768_Y512 ||
          !eng->vaeBuf768_StripA || !eng->vaeBuf768_SC01 || !eng->vaeBuf768_StripB || !eng->vaeBuf768_StripC ||
          !eng->vaeBuf768_Res1024Act66A || !eng->vaeBuf768_Res1024Act66B ||
          !eng->vaeBuf768_Up3Res0Act66A || !eng->vaeBuf768_Up3Res0Act66B ||
          !eng->vaeBufGNPartials_768_292 || !eng->vaeBufGNPartials_768_548))) {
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
        (eng->vaeBuf768_Y512 != nil && !pre4D(eng->vaeBuf768_Y512, 256, 512, 512)) ||
        (eng->vaeBuf768_StripA != nil && !pre4D(eng->vaeBuf768_StripA, 256, 1024, 34)) ||
        (eng->vaeBuf768_StripB != nil && !pre4D(eng->vaeBuf768_StripB, 256, 1024, 34)) ||
        (eng->vaeBuf768_StripC != nil && !pre4D(eng->vaeBuf768_StripC, 256, 1024, 34)) ||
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

    // Fixed-height strip 4D conv views (Phase 1 32/16-row + 960-row strict-BF16 + Reference 512M 64-row + V3 dest tensors)
    if (!pre4D(eng->vaeStrip420,           256, 1024, 64) ||
        !pre4D(eng->vaeStrip420,           256, 1024, 66) ||
        !pre4D(eng->vaeStrip456,           128, 1024, 66) ||
        !pre4D(eng->vaeStrip476,           128, 1024, 64) ||
        !pre4D(eng->vaeBuf1_256M_off128,   128, 1024, 1024) ||
        !pre4D(eng->vaeBuf2_64M,           512, 128,  128) ||
        !pre4D(eng->vaeBuf512_StripT0,     256, 1024, 34) ||
        !pre4D(eng->vaeBuf512_StripH1,     128, 1024, 32) ||
        !pre4D(eng->vaeBuf512_StripH1Act,  128, 1024, 34) ||
        !pre4D(eng->vaeBuf512_Down0Main,   128, 1024, 960) ||
        !pre4D(eng->vaeBuf512_Down0Act34,  128, 1024, 34) ||
        !pre4D(eng->vaeBuf512_Down0Act18,  128, 1024, 18) ||
        !pre4D(eng->vaeBuf512_Down0Tmp16,  128, 1024, 16) ||
        !pre4D(eng->vaeBuf512_Down0TailAct,128, 1024, 34) ||
        !pre4D(eng->vaeBufStrip512Act34,   128, 512,  34) ||
        !pre4D(eng->vaeBufStrip512Act34,   256, 512,  34) ||
        !pre4D(eng->vaeBufStrip512Act34B,  128, 512,  34) ||
        !pre4D(eng->vaeBufStrip512Act34B,  256, 512,  34) ||
        !pre4D(eng->vaeBuf512_StripH1ActB, 128, 1024, 34) ||
        !pre4D(eng->vaeBuf512_StripH1B,    128, 1024, 32) ||
        (eng->vaeBuf768_Res1024Act66A != nil && !pre4D(eng->vaeBuf768_Res1024Act66A, 128, 1024, 66)) ||
        (eng->vaeBuf768_Res1024Act66B != nil && !pre4D(eng->vaeBuf768_Res1024Act66B, 128, 1024, 66)) ||
        (eng->vaeBuf768_Up3Res0Act66A != nil && !pre4D(eng->vaeBuf768_Up3Res0Act66A, 128, 1024, 66)) ||
        (eng->vaeBuf768_Up3Res0Act66B != nil && !pre4D(eng->vaeBuf768_Up3Res0Act66B, 128, 1024, 66))) {
        return false;
    }

    // 2D matmul views (shortcuts + mid-block attention)
    if (!pre2D(eng->vaeBuf2_128M,      128, 512u * 512u) ||
        !pre2D(eng->vaeBuf3_64M,       256, 256u * 256u) ||
        !pre2D(eng->vaeBuf1_256M,      512, 512u * 512u) ||
        !pre2D(eng->vaeStrip420,       256, 64u  * 1024u) ||
        !pre2D(eng->vaeBuf512_StripT0, 256, 34u  * 1024u) ||
        (eng->vaeBuf768_T0 != nil && !pre2D(eng->vaeBuf768_T0, 256, 1024u * 1024u)) ||
        !pre2D(eng->vaeMidNorm,        512, 16384u) ||
        !pre2D(eng->vaeMidQ,           512, 16384u) ||
        !pre2D(eng->vaeMidK,           512, 16384u) ||
        !pre2D(eng->vaeMidV,           512, 16384u) ||
        !pre2D(eng->vaeMidOut,         512, 16384u)) {
        return false;
    }

    // Phase 3A V5: Pre-register all INT8 4D & 2D MTLTensor views (immutable arenaResidencySet!)
    if (enableStudioVaeI8) {
        auto pre4DI8 = [&](id<MTLBuffer> b, uint32_t C, uint32_t W, uint32_t H) -> bool {
            if (!b) return false;
            return getOrRegisterTensor4DI8(eng, b, C, W, H, outError) != nil;
        };
        auto pre2DI8 = [&](id<MTLBuffer> b, uint32_t d0, uint32_t d1) -> bool {
            if (!b) return false;
            return getOrRegisterTensor2DI8(eng, b, d0, d1, outError) != nil;
        };
        if (!pre2DI8(eng->vaeMidQI8,              512, 16384u) ||
            !pre2DI8(eng->vaeMidKI8,              512, 16384u) ||
            !pre4DI8(eng->vaeMidNorm,             512, 128,  128) ||
            !pre4DI8(eng->vaeBuf0_64M,            512, 256,  256) ||
            !pre4DI8(eng->vaeBuf1_128M,           512, 512,  512) ||
            !pre4DI8(eng->vaeBufStrip512Act34,    256, 512,   34) ||
            !pre4DI8(eng->vaeBufStrip512Act34B,   256, 512,   34) ||
            !pre4DI8(eng->vaeBufStrip512Act34,    128, 512,   34) ||
            !pre4DI8(eng->vaeBufStrip512Act34B,   128, 512,   34) ||
            !pre4DI8(eng->vaeBuf512_StripT0B,     256, 1024,  34) ||
            !pre4DI8(eng->vaeBuf512_StripH1Act,   128, 1024,  34) ||
            !pre4DI8(eng->vaeBuf512_StripH1ActB,  128, 1024,  34) ||
            (eng->vaeBuf768_StripA != nil        && !pre4DI8(eng->vaeBuf768_StripA,        256, 1024,  34)) ||
            (eng->vaeBuf768_StripB != nil        && !pre4DI8(eng->vaeBuf768_StripB,        256, 1024,  34)) ||
            (eng->vaeBuf768_StripC != nil        && !pre4DI8(eng->vaeBuf768_StripC,        256, 1024,  34)) ||
            (eng->vaeBuf768_Up3Res0Act66A != nil && !pre4DI8(eng->vaeBuf768_Up3Res0Act66A, 128, 1024,  66)) ||
            (eng->vaeBuf768_Up3Res0Act66B != nil && !pre4DI8(eng->vaeBuf768_Up3Res0Act66B, 128, 1024,  66)) ||
            (eng->vaeBuf768_Res1024Act66A != nil && !pre4DI8(eng->vaeBuf768_Res1024Act66A, 128, 1024,  66)) ||
            (eng->vaeBuf768_Res1024Act66B != nil && !pre4DI8(eng->vaeBuf768_Res1024Act66B, 128, 1024,  66))) {
            return false;
        }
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
        const bool needLocalDrain = !engine->deferStageDrain || (zLqOutNCHW != nullptr) || (diagMidAttnOut != nullptr);
        if (!engine->deferStageDrain) {
            engine->stageGpuMs[static_cast<size_t>(UpcelloMetal4EngineOpaque::CBStageKind::VAEEnc)] = 0.0;
        }
        NSString *errText = nil;
        if (!ensureVAEPSOsReady(engine, useStrip, &errText)) {
            copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Enc lazy PSO init failed: %@", errText]);
            return report;
        }

        auto runCB = [&](void (^work)(id<MTL4ComputeCommandEncoder>)) -> bool {
            return submitEngineCB(
                engine,
                diagMidAttnOut == nullptr,
                UpcelloMetal4EngineOpaque::CBStageKind::VAEEnc,
                &errText,
                nil,
                work
            );
        };

        // R6: First-pass UBC read-ahead for VAE Enc & DiT Chunk 0 (blocks 0..12) while GPU runs VAE Enc
        if (engine->vaeEncMmapRange.valid()) {
            prefetchMmapRangeOnceAsync(engine, 0u, engine->vaeEncMmapRange.start, engine->vaeEncMmapRange.end);
        }
        if (engine->numBlocks > 0u) {
            prefetchDiTBlockRangeOnceAsync(engine, 0u, 0u, std::min<uint32_t>(engine->numBlocks - 1u, 12u), UINT32_MAX);
        }

        // CB0: Fused rgb_nchw -> conv_in (3->128) + fused GN1 + down_blocks.0.res0
        if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
            // Phase 1 V4 + Phase 2 V3b: Fused RGB -> conv_in (3->128) + exact Chan's GN1 stats for down0.res0!
            {
                ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_VAE_ENC_IO_RGB,
                                       kVaeUseFusedGNStatsEnc ? BarrierKind::Compute : BarrierKind::AliasCompute);
                VaeSmallConvParams p{1024u, 1024u, 3u, 128u, 1.0f, 0u};
                uint64_t pGPU = pushVaeParam(engine, p);
                [engine->argTable setAddress:engine->bufRgbShared.gpuAddress atIndex:0];
                [engine->argTable setAddress:(engine->mmapBuf.gpuAddress + engine->vaeEnc.convIn.weightOffset) atIndex:1];
                [engine->argTable setAddress:(engine->mmapBuf.gpuAddress + engine->vaeEnc.convIn.biasOffset) atIndex:2];
                [engine->argTable setAddress:engine->vaeBuf0_256M.gpuAddress atIndex:3];
                [engine->argTable setAddress:pGPU atIndex:4];
                [engine->argTable setAddress:engine->vaeBufGNPartials_260.gpuAddress atIndex:5];
                [enc setComputePipelineState:engine->psoVaeRgbToConvIn3];
                [enc dispatchThreadgroups:MTLSizeMake(1024u / 16u, 1024u / 16u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            if (kVaeUseFusedGNStatsEnc) {
                // AliasCompute: vaeBufGNPartials_260 [260..264) will next be overwritten by vaeBuf1_256M / Down0Main [256..)!
                encodeGNStatsFinalize256(engine, enc, engine->vaeBufGNPartials_260, engine->vaeBufGNMean, engine->vaeBufGNInvStd, (1024u / 16u) * (1024u / 16u), BarrierKind::AliasCompute);
            }
            id<MTLBuffer> encGN768 = kVaeUseFusedGNStatsEnc ? engine->vaeBufGNPartials_768_548 : nil;
            if (!useStrip) {
                if (kVaeUseStrip64On1024_768M) {
                    encodeResnetSameChStripPP(engine, enc, engine->vaeBuf0_256M, engine->vaeBuf1_256M, engine->vaeBuf768_Res1024Act66A, engine->vaeBuf768_Res1024Act66B, engine->vaeBuf0_256M, engine->vaeEnc.downRes[0][0], 1024u, 1024u, 64u, BarrierKind::Compute, kVaeUseFusedGNStatsEnc, kVaeUseFusedGNStatsEnc, encGN768);
                    encodeResnetSameChStripPP(engine, enc, engine->vaeBuf0_256M, engine->vaeBuf1_256M, engine->vaeBuf768_Res1024Act66A, engine->vaeBuf768_Res1024Act66B, engine->vaeBuf0_256M, engine->vaeEnc.downRes[0][1], 1024u, 1024u, 64u, BarrierKind::None, kVaeUseFusedGNStatsEnc, false, encGN768);
                } else {
                    encodeResnetSameChFull(engine, enc, engine->vaeBuf0_256M, engine->vaeBuf1_256M, engine->vaeBuf2_256M_768, engine->vaeEnc.downRes[0][0], 1024u, 1024u, BarrierKind::Compute, kVaeUseFusedGNStatsEnc, false, nil);
                    encodeResnetSameChFull(engine, enc, engine->vaeBuf0_256M, engine->vaeBuf1_256M, engine->vaeBuf2_256M_768, engine->vaeEnc.downRes[0][1], 1024u, 1024u, BarrierKind::None, false, false, nil);
                }
            } else {
                encodeResnet1024StrictBF16_512(engine, enc, engine->vaeBuf0_256M, engine->vaeEnc.downRes[0][0], BarrierKind::None, kVaeUseFusedGNStatsEnc);
            }
        })) {
            copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Enc CB0 failed: %@", errText]);
            return report;
        }

        if (useStrip) {
            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                encodeResnet1024StrictBF16_512(engine, enc, engine->vaeBuf0_256M, engine->vaeEnc.downRes[0][1], BarrierKind::None, false);
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Enc CB0b failed: %@", errText]);
                return report;
            }
        }

        // CB1: down0.ds -> down1 -> down2 -> down3 -> mid_block.res0 + mid_block.attn
        if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
            id<MTLBuffer> encGN = kVaeUseFusedGNStatsEnc ? engine->vaeBufGNPartials : nil;
            // down_blocks.0.downsamplers.0: 1024x1024x128 [0..256] -> 512x512x128 [256..320]
            encodeConv3x3(engine, enc, engine->vaeBuf0_256M, engine->vaeBuf2_128M, nil, engine->vaeEnc.downSamplers[0],
                          1024u, 1024u, 512u, 512u, 2u, 1, 1, 0, 0, 0u, BarrierKind::AliasCompute,
                          0u, 0u, encGN, 0u);
            if (kVaeUseFusedGNStatsEnc) {
                encodeGNStatsFinalize256(engine, enc, engine->vaeBufGNPartials, engine->vaeBufGNMean, engine->vaeBufGNInvStd, (512u / kVaeConvWTileHost) * (512u / kVaeConvHTileHost), BarrierKind::Compute);
            }

            // down_blocks.1: 512x512x128 [256..320] -> 512x512x256 [0..128]
            if (kVaeUseStrip32On512) {
                encodeResnetShortcutStrip32PP(engine, enc, engine->vaeBuf2_128M, engine->vaeBuf0_128M, engine->vaeBuf1_128M, engine->vaeBufStrip512Act34, engine->vaeBufStrip512Act34B, engine->vaeEnc.downRes[1][0], 512u, 512u, true, BarrierKind::Compute, kVaeUseFusedGNStatsEnc, kVaeUseFusedGNStatsEnc, encGN);
                encodeResnetSameChStripPP(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf2_128M, engine->vaeBufStrip512Act34, engine->vaeBufStrip512Act34B, engine->vaeBuf0_128M, engine->vaeEnc.downRes[1][1], 512u, 512u, 32u, BarrierKind::AliasCompute, kVaeUseFusedGNStatsEnc, false, encGN);
            } else {
                encodeResnetShortcutFull(engine, enc, engine->vaeBuf2_128M, engine->vaeBuf0_128M, engine->vaeBuf1_128M, engine->vaeEnc.downRes[1][0], 512u, 512u, BarrierKind::Compute, kVaeUseFusedGNStatsEnc, kVaeUseFusedGNStatsEnc, encGN);
                encodeResnetSameChFull(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf1_128M, engine->vaeBuf2_128M, engine->vaeEnc.downRes[1][1], 512u, 512u, BarrierKind::AliasCompute, kVaeUseFusedGNStatsEnc, false, encGN);
            }

            // down_blocks.1.downsamplers.0: 512x512x256 [0..128] -> 256x256x256 [128..160]
            encodeConv3x3(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf3_64M, nil, engine->vaeEnc.downSamplers[1],
                          512u, 512u, 256u, 256u, 2u, 1, 1, 0, 0, 0u, BarrierKind::AliasCompute,
                          0u, 0u, encGN, 0u);
            if (kVaeUseFusedGNStatsEnc) {
                encodeGNStatsFinalize256(engine, enc, engine->vaeBufGNPartials, engine->vaeBufGNMean, engine->vaeBufGNInvStd, (256u / kVaeConvWTileHost) * (256u / kVaeConvHTileHost), BarrierKind::Compute);
            }

            // down_blocks.2: 256x256x256 [128..160] -> 256x256x512 [0..64]
            encodeResnetShortcutFull(engine, enc, engine->vaeBuf3_64M, engine->vaeBuf0_64M, engine->vaeBuf2_64M, engine->vaeEnc.downRes[2][0], 256u, 256u, BarrierKind::Compute, kVaeUseFusedGNStatsEnc, kVaeUseFusedGNStatsEnc, encGN);
            encodeResnetSameChFull(engine, enc, engine->vaeBuf0_64M, engine->vaeBuf2_64M, engine->vaeBuf3_64M, engine->vaeEnc.downRes[2][1], 256u, 256u, BarrierKind::Compute, kVaeUseFusedGNStatsEnc, false, encGN);

            // down_blocks.2.downsamplers.0: 256x256x512 [0..64] -> 128x128x512 [64..80]
            encodeConv3x3(engine, enc, engine->vaeBuf0_64M, engine->vaeBuf2_64M, nil, engine->vaeEnc.downSamplers[2],
                          256u, 256u, 128u, 128u, 2u, 1, 1, 0, 0, 0u, BarrierKind::AliasBlit,
                          0u, 0u, encGN, 0u);
            [enc copyFromBuffer:engine->vaeBuf2_64M sourceOffset:0 toBuffer:engine->vaeBuf0_16M destinationOffset:0 size:(16u * 1024u * 1024u)];
            if (kVaeUseFusedGNStatsEnc) {
                encodeGNStatsFinalize256(engine, enc, engine->vaeBufGNPartials, engine->vaeBufGNMean, engine->vaeBufGNInvStd, (128u / kVaeConvWTileHost) * (128u / kVaeConvHTileHost), BarrierKind::None);
            }
            encodeAliasBarrier(enc, true);

            // down_blocks.3: 128x128x512 [0..16]
            encodeResnetSameChFull(engine, enc, engine->vaeBuf0_16M, engine->vaeMidNorm, engine->vaeMidOut, engine->vaeEnc.downRes[3][0], 128u, 128u, BarrierKind::Compute, kVaeUseFusedGNStatsEnc, kVaeUseFusedGNStatsEnc, encGN);
            encodeResnetSameChFull(engine, enc, engine->vaeBuf0_16M, engine->vaeMidNorm, engine->vaeMidOut, engine->vaeEnc.downRes[3][1], 128u, 128u, BarrierKind::Compute, kVaeUseFusedGNStatsEnc, kVaeUseFusedGNStatsEnc, encGN);

            // mid_block.res0 + mid_block.attentions.0
            encodeResnetSameChFull(engine, enc, engine->vaeBuf0_16M, engine->vaeMidNorm, engine->vaeMidOut, engine->vaeEnc.midRes[0], 128u, 128u, BarrierKind::Compute, kVaeUseFusedGNStatsEnc, kVaeUseFusedGNStatsEnc, encGN);
            encodeMidAttention(engine, enc, engine->vaeBuf0_16M, engine->vaeEnc.midAttn, useStrip, BarrierKind::None, kVaeUseFusedGNStatsEnc);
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
            id<MTLBuffer> encGN = kVaeUseFusedGNStatsEnc ? engine->vaeBufGNPartials : nil;
            encodeResnetSameChFull(engine, enc, engine->vaeBuf0_16M, engine->vaeMidNorm, engine->vaeMidOut, engine->vaeEnc.midRes[1], 128u, 128u, BarrierKind::Compute, false, kVaeUseFusedGNStatsEnc, encGN);
            if (kVaeUseFusedGNStatsEnc) {
                encodeGNApply(engine, enc, engine->vaeBuf0_16M, engine->vaeBuf0_16M, engine->vaeBufGNMean, engine->vaeBufGNInvStd, engine->vaeEnc.convNormOut, 128u, 128u, 1u, 0u, 0u, 0, 0, BarrierKind::Compute);
            } else {
                encodeGNFull(engine, enc, engine->vaeBuf0_16M, engine->vaeBuf0_16M, engine->vaeEnc.convNormOut, 128u, 128u, 1u, BarrierKind::Compute);
            }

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
                [enc dispatchThreadgroups:MTLSizeMake(128u, 128u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
        })) {
            copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Enc CB2 failed: %@", errText]);
            return report;
        }

        if (needLocalDrain) {
            if (!drainAllCBSlots(engine, &errText)) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Enc drain failed: %@", errText]);
                return report;
            }
        }

        if (zLqOutNCHW) {
            std::memcpy(zLqOutNCHW, engine->bufZLqShared.contents, 16u * 128u * 128u * sizeof(float));
        }

        const double totalMs = engine->stageGpuMs[static_cast<size_t>(UpcelloMetal4EngineOpaque::CBStageKind::VAEEnc)];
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
        const bool needLocalDrain = !engine->deferStageDrain || (rgbOutNCHW != nullptr) || (diagMidAttnOut != nullptr);
        if (!engine->deferStageDrain) {
            engine->stageGpuMs[static_cast<size_t>(UpcelloMetal4EngineOpaque::CBStageKind::VAEDec)] = 0.0;
        }
        NSString *errText = nil;
        if (!ensureVAEPSOsReady(engine, useStrip, &errText)) {
            copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec lazy PSO init failed: %@", errText]);
            return report;
        }

        // If caller supplied external zHrInNCHW (standalone decode test), convert to dec_in_nhwc BF16 -> vaeBufDecIn
        if (zHrInNCHW != nullptr) {
            if (!drainAllCBSlots(engine, &errText)) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec pre-upload drain failed: %@", errText]);
                return report;
            }
            if (engine->vaeDecMmapRange.valid()) {
                prefetchMmapRangeOnceAsync(engine, 2u, engine->vaeDecMmapRange.start, engine->vaeDecMmapRange.end);
            }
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
            selectActiveCBSlot(engine, 0u);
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
            return submitEngineCB(
                engine,
                diagMidAttnOut == nullptr,
                UpcelloMetal4EngineOpaque::CBStageKind::VAEDec,
                &errText,
                nil,
                work
            );
        };

        // CB0: conv_in (16->512) + fused GN1 + mid_block.res0 + mid_block.attn
        if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
            id<MTLBuffer> decGN = kVaeUseFusedGNStatsDec ? engine->vaeBufGNPartials : nil;
            encodeConv3x3(engine, enc, engine->vaeBufDecIn, engine->vaeBuf0_16M, nil, engine->vaeDec.convIn,
                          128u, 128u, 128u, 128u, 1u, 0, 0, 0, 0, 0u, BarrierKind::Compute,
                          0u, 0u, decGN, 0u);
            if (kVaeUseFusedGNStatsDec) {
                encodeGNStatsFinalize256(engine, enc, engine->vaeBufGNPartials, engine->vaeBufGNMean, engine->vaeBufGNInvStd, (128u / kVaeConvWTileHost) * (128u / kVaeConvHTileHost), BarrierKind::Compute);
            }
            encodeResnetSameChFull(engine, enc, engine->vaeBuf0_16M, engine->vaeMidNorm, engine->vaeMidOut, engine->vaeDec.midRes[0], 128u, 128u, BarrierKind::Compute, kVaeUseFusedGNStatsDec, kVaeUseFusedGNStatsDec, decGN);
            encodeMidAttention(engine, enc, engine->vaeBuf0_16M, engine->vaeDec.midAttn, useStrip, BarrierKind::None, kVaeUseFusedGNStatsDec);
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

        // CB1: mid_block.res1 + up_blocks.0 + up_blocks.1 + up_blocks.2
        //      Ends with Y_512 at vaeBuf768_Y512 [640..768) (!useStrip) OR vaeBuf0_128M [0..128) (useStrip)
        if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
            id<MTLBuffer> decGN = kVaeUseFusedGNStatsDec ? engine->vaeBufGNPartials : nil;
            encodeResnetSameChFull(engine, enc, engine->vaeBuf0_16M, engine->vaeMidNorm, engine->vaeMidOut, engine->vaeDec.midRes[1], 128u, 128u, BarrierKind::Compute, false, kVaeUseFusedGNStatsDec, decGN);

            // up_blocks.0: 3x 128x128x512
            for (int r = 0; r < 3; ++r) {
                encodeResnetSameChFull(engine, enc, engine->vaeBuf0_16M, engine->vaeMidNorm, engine->vaeMidOut, engine->vaeDec.upRes[0][r], 128u, 128u,
                                       (r == 2) ? BarrierKind::AliasCompute : BarrierKind::Compute,
                                       kVaeUseFusedGNStatsDec, (r < 2) && kVaeUseFusedGNStatsDec, decGN);
            }

            // Folded 2x2 up0.up directly into vaeBuf2_64M [64..128) (+ fused GN1 for up1.res0!)
            encodeUpConv2x2(engine, enc, engine->vaeBuf0_16M, engine->vaeBuf2_64M, 0u, 128u, 128u, 0, 128u, 0, BarrierKind::AliasCompute,
                            decGN, 0u);
            if (kVaeUseFusedGNStatsDec) {
                encodeGNStatsFinalize256(engine, enc, engine->vaeBufGNPartials, engine->vaeBufGNMean, engine->vaeBufGNInvStd, (128u / kVaeUpConvWTileHost) * (128u / kVaeUpConvHTileHost), BarrierKind::Compute);
            }
            // up_blocks.1: 3x 256x256x512 on xBuf=vaeBuf2_64M, hAct=vaeBuf0_64M, hConv=vaeBuf3_64M
            for (int r = 0; r < 3; ++r) {
                encodeResnetSameChFull(engine, enc, engine->vaeBuf2_64M, engine->vaeBuf0_64M, engine->vaeBuf3_64M, engine->vaeDec.upRes[1][r], 256u, 256u, BarrierKind::Compute,
                                       kVaeUseFusedGNStatsDec, (r < 2) && kVaeUseFusedGNStatsDec, decGN);
            }
            // Folded 2x2 up1.up (128x8x8 8-SG lossless BF16!) in ONE dispatch -> vaeBuf1_256M [256..512) (+ fused GN1 for up2.res0!)
            encodeUpConv2x2(engine, enc, engine->vaeBuf2_64M, engine->vaeBuf1_256M, 1u, 256u, 256u, 0, 256u, 0, BarrierKind::AliasCompute,
                            decGN, 0u);
            if (kVaeUseFusedGNStatsDec) {
                encodeGNStatsFinalize256(engine, enc, engine->vaeBufGNPartials, engine->vaeBufGNMean, engine->vaeBufGNInvStd, (256u / 8u) * (256u / kVaeUpConvHTileHost), BarrierKind::Compute);
            }

            // up_blocks.2: res0 (512->256) [256..512] -> [0..128], then res1..2 (256->256)
            if (kVaeUseStrip32On512) {
                encodeResnetShortcutStrip32PP(engine, enc, engine->vaeBuf1_256M, engine->vaeBuf0_128M, engine->vaeBuf1_128M, engine->vaeBufStrip512Act34, engine->vaeBufStrip512Act34B, engine->vaeDec.upRes[2][0], 512u, 512u, false, BarrierKind::AliasCompute, kVaeUseFusedGNStatsDec, kVaeUseFusedGNStatsDec, decGN);
                encodeResnetSameChStripPP(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf2_128M, engine->vaeBufStrip512Act34, engine->vaeBufStrip512Act34B, engine->vaeBuf0_128M, engine->vaeDec.upRes[2][1], 512u, 512u, 32u, BarrierKind::Compute, kVaeUseFusedGNStatsDec, kVaeUseFusedGNStatsDec, decGN);
                encodeResnetSameChStripPP(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf2_128M, engine->vaeBufStrip512Act34, engine->vaeBufStrip512Act34B, (!useStrip ? engine->vaeBuf768_Y512 : engine->vaeBuf0_128M), engine->vaeDec.upRes[2][2], 512u, 512u, 32u, BarrierKind::None, kVaeUseFusedGNStatsDec, false, decGN);
            } else {
                encodeResnetShortcutFull(engine, enc, engine->vaeBuf1_256M, engine->vaeBuf0_128M, engine->vaeBuf1_128M, engine->vaeDec.upRes[2][0], 512u, 512u, BarrierKind::AliasCompute, kVaeUseFusedGNStatsDec, kVaeUseFusedGNStatsDec, decGN);
                encodeResnetSameChFull(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf1_128M, engine->vaeBuf2_128M, engine->vaeDec.upRes[2][1], 512u, 512u, BarrierKind::Compute, kVaeUseFusedGNStatsDec, kVaeUseFusedGNStatsDec, decGN);
                if (!useStrip) {
                    const VaeResnetBinding &up2Res2 = engine->vaeDec.upRes[2][2];
                    encodeGNApply(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf1_128M, engine->vaeBufGNMean, engine->vaeBufGNInvStd, up2Res2.norm1, 512u, 512u, 1u, 0u, 0u, 0, 0, BarrierKind::Compute);
                    encodeConv3x3(engine, enc, engine->vaeBuf1_128M, engine->vaeBuf2_128M, nil, up2Res2.conv1, 512u, 512u, 512u, 512u, 1u, 0, 0, 0, 0, 0u, BarrierKind::Compute, 0u, 0u, decGN, 0u);
                    if (kVaeUseFusedGNStatsDec) {
                        encodeGNStatsFinalize256(engine, enc, engine->vaeBufGNPartials, engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, (512u / kVaeConvWTileHost) * (512u / kVaeConvHTileHost), BarrierKind::Compute);
                        encodeGNApply(engine, enc, engine->vaeBuf2_128M, engine->vaeBuf2_128M, engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, up2Res2.norm2, 512u, 512u, 1u, 0u, 0u, 0, 0, BarrierKind::Compute);
                    } else {
                        encodeGNFull(engine, enc, engine->vaeBuf2_128M, engine->vaeBuf2_128M, up2Res2.norm2, 512u, 512u, 1u, BarrierKind::Compute);
                    }
                    encodeConv3x3(engine, enc, engine->vaeBuf2_128M, engine->vaeBuf768_Y512, engine->vaeBuf0_128M, up2Res2.conv2, 512u, 512u, 512u, 512u, 1u, 0, 0, 0, 0, 2u, BarrierKind::None);
                } else {
                    encodeResnetSameChFull(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf1_128M, engine->vaeBuf2_128M, engine->vaeDec.upRes[2][2], 512u, 512u, BarrierKind::None, kVaeUseFusedGNStatsDec, false, decGN);
                }
            }
        })) {
            copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB1 failed: %@", errText]);
            return report;
        }

        const VaeResnetBinding &up3Res0 = engine->vaeDec.upRes[3][0];

        if (!useStrip) {
            // =========================================================================
            // 768 MiB Path: Reference = strict BF16, Studio = Phase 3A INT8 up2.up & up3!
            // =========================================================================
            // CB2a: up2.up (lossless BF16, Y_512 [640..768) -> T0 [0..512)) + FUSED exact GN1 stats on T0 (eliminates 512 MiB DRAM read!)
            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                encodeUpConv2x2(engine, enc, engine->vaeBuf768_Y512, engine->vaeBuf768_T0, 2u, 512u, 512u, 0, 512u, 0, BarrierKind::Compute,
                                kVaeUseFusedGNStatsDec ? engine->vaeBufGNPartials : nil, 0u);
                if (kVaeUseFusedGNStatsDec) {
                    encodeGNStatsFinalize256(engine, enc, engine->vaeBufGNPartials, engine->vaeBufGNMean, engine->vaeBufGNInvStd, (512u / kVaeUpConvWTileHost) * (512u / kVaeUpConvHTileHost), BarrierKind::AliasCompute);
                } else {
                    encodeGNStatsPartial(engine, enc, engine->vaeBuf768_T0, 1024u, 1024u, 256u, 0u, 0u, BarrierKind::Compute);
                    encodeGNStatsFinalize(engine, enc, engine->vaeBufGNMean, engine->vaeBufGNInvStd, 256u, BarrierKind::AliasCompute);
                }
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB2a (768M up2.up) failed: %@", errText]);
                return report;
            }

            // CB2b: 32 x 32-row strips -> H0_1 [512..768) + SC [0..256)
            const auto *up3Res0Conv1I8 = lookupConvI8(engine, up3Res0.conv1);
            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                if (up3Res0Conv1I8) {
                    encodeGNSiLUAbsMax16(engine, enc, engine->vaeBuf768_T0,
                                         engine->vaeBufGNMean, engine->vaeBufGNInvStd, up3Res0.norm1,
                                         1024u, 34u, 1u | 2u, 0u, -1, 1024, 0u, BarrierKind::Compute);
                }
                for (uint32_t s = 0; s < 32u; ++s) {
                    const uint32_t y0 = s * 32u;
                    const int32_t gY0 = static_cast<int32_t>(y0) - 1;
                    id<MTLBuffer> stripBuf = (s < 16u) ? engine->vaeBuf768_StripA
                                           : (s < 24u) ? engine->vaeBuf768_StripB
                                                       : engine->vaeBuf768_StripC;
                    id<MTLBuffer> scDstBuf = (s < 2u) ? engine->vaeBuf768_SC01 : engine->vaeBuf0_256M;
                    const uint32_t scDstMOff = y0 * 1024u;
                    const BarrierKind convEnd = (s == 1u) ? BarrierKind::AliasBlit
                                              : (s == 31u) ? BarrierKind::None
                                              : BarrierKind::AliasCompute;

                    if (up3Res0Conv1I8) {
                        const bool hasNext = (s + 1u < 32u);
                        // Overlap conv1x1(s), apply_quant(s), and absmax(s+1) — all read-only on T0 & write-disjoint!
                        encodeConv1x1(engine, enc, engine->vaeBuf768_T0, scDstBuf, up3Res0.shortcut,
                                      32u * 1024u, 0u, BarrierKind::None, 1024u * 1024u, y0 * 1024u, scDstMOff);
                        encodeGNApplyQuantI8(engine, enc, engine->vaeBuf768_T0, stripBuf,
                                             engine->vaeBufGNMean, engine->vaeBufGNInvStd, up3Res0.norm1,
                                             1024u, 34u, 1u | 2u, 0u, 0u, gY0, 1024,
                                             s % 3u, s & 1u, hasNext ? BarrierKind::None : BarrierKind::Compute);
                        if (hasNext) {
                            const int32_t nextGY0 = static_cast<int32_t>((s + 1u) * 32u) - 1;
                            encodeGNSiLUAbsMax16(engine, enc, engine->vaeBuf768_T0,
                                                 engine->vaeBufGNMean, engine->vaeBufGNInvStd, up3Res0.norm1,
                                                 1024u, 34u, 1u | 2u, 0u, nextGY0, 1024,
                                                 (s + 1u) % 3u, BarrierKind::Compute);
                        }
                        encodeConv3x3I8(engine, enc, stripBuf, engine->vaeBuf2_256M_768, nil, up3Res0.conv1, up3Res0Conv1I8, s & 1u,
                                        1024u, 34u, 1024u, 32u, 0, 1, static_cast<int32_t>(y0), 0, 0u, convEnd, 1024u);
                    } else {
                        // Overlap conv1x1 (T0 -> SC) and GN1_apply (T0 -> stripBuf); both read-only on T0 & write-disjoint!
                        encodeConv1x1(engine, enc, engine->vaeBuf768_T0, scDstBuf, up3Res0.shortcut,
                                      32u * 1024u, 0u, BarrierKind::None, 1024u * 1024u, y0 * 1024u, scDstMOff);
                        encodeGNApply(engine, enc, engine->vaeBuf768_T0, stripBuf,
                                      engine->vaeBufGNMean, engine->vaeBufGNInvStd, up3Res0.norm1,
                                      1024u, 34u, 1u | 2u, 0u, 0u, gY0, 1024, BarrierKind::Compute);

                        // conv1 (stripBuf 1024x34 -> H0_1 [512..768))
                        encodeConv3x3(engine, enc, stripBuf, engine->vaeBuf2_256M_768, nil, up3Res0.conv1,
                                      1024u, 34u, 1024u, 32u, 1u, 0, 1, static_cast<int32_t>(y0), 0, 0u, convEnd, 1024u);
                    }

                    if (s == 1u) {
                        // T0[0..62] ([0..31.5 MiB)) is dead; move SC[0..1] (16 MiB) -> vaeBuf0_256M [0..16 MiB)
                        [enc copyFromBuffer:engine->vaeBuf768_SC01 sourceOffset:0
                                   toBuffer:engine->vaeBuf0_256M destinationOffset:0
                                       size:(16u * 1024u * 1024u)];
                        encodeAliasBarrier(enc, true);
                    }
                }
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB2b (768M up3.res0 conv1) failed: %@", errText]);
                return report;
            }

            // CB3: GN2 + up3.res0.conv2 directly into SC (vaeBuf0_256M [0..256)) + fused GN1 for up3.res1!
            const auto *up3Res0Conv2I8 = lookupConvI8(engine, up3Res0.conv2);
            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                if (kVaeUseStrip64On1024_768M) {
                    id<MTLBuffer> actBufs[2] = {engine->vaeBuf768_Up3Res0Act66A, engine->vaeBuf768_Up3Res0Act66B};
                    const uint32_t blksPerStrip = (1024u / kVaeConvWTileHost) * (64u / kVaeConvHTileHost); // 512
                    encodeGNStatsPartial(engine, enc, engine->vaeBuf2_256M_768, 1024u, 1024u, 128u, 0u, 0u, BarrierKind::Compute);
                    encodeGNStatsFinalize(engine, enc, engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, 256u, BarrierKind::Compute);
                    if (up3Res0Conv2I8) {
                        encodeGNSiLUAbsMax16(engine, enc, engine->vaeBuf2_256M_768,
                                             engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, up3Res0.norm2,
                                             1024u, 66u, 1u | 2u, 0u, -1, 1024, 0u, BarrierKind::None);
                        encodeGNSiLUAbsMax16(engine, enc, engine->vaeBuf2_256M_768,
                                             engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, up3Res0.norm2,
                                             1024u, 66u, 1u | 2u, 0u, 63, 1024, 1u, BarrierKind::Compute);
                        encodeGNApplyQuantI8(engine, enc, engine->vaeBuf2_256M_768, actBufs[0],
                                             engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, up3Res0.norm2,
                                             1024u, 66u, 1u | 2u, 0u, 0u, -1, 1024, 0u, 0u, BarrierKind::Compute);
                        for (uint32_t s = 0; s < 16u; ++s) {
                            const uint32_t y0 = s * 64u;
                            const bool hasNext  = (s + 1u < 16u);
                            const bool hasNext2 = (s + 2u < 16u);
                            encodeConv3x3I8(engine, enc, actBufs[s & 1u], engine->vaeBuf0_256M, nil, up3Res0.conv2, up3Res0Conv2I8, s & 1u,
                                            1024u, 66u, 1024u, 64u, 0, 1, static_cast<int32_t>(y0), 0, 1u,
                                            (!hasNext && !hasNext2) ? (kVaeUseFusedGNStatsDec ? BarrierKind::Compute : BarrierKind::None) : BarrierKind::None,
                                            1024u, 0u, kVaeUseFusedGNStatsDec ? engine->vaeBufGNPartials_768_292 : nil, s * blksPerStrip);
                            if (hasNext) {
                                const int32_t nextGY0 = static_cast<int32_t>((s + 1u) * 64u) - 1;
                                encodeGNApplyQuantI8(engine, enc, engine->vaeBuf2_256M_768, actBufs[(s + 1u) & 1u],
                                                     engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, up3Res0.norm2,
                                                     1024u, 66u, 1u | 2u, 0u, 0u, nextGY0, 1024,
                                                     (s + 1u) % 3u, (s + 1u) & 1u,
                                                     hasNext2 ? BarrierKind::None : BarrierKind::Compute);
                            }
                            if (hasNext2) {
                                const int32_t next2GY0 = static_cast<int32_t>((s + 2u) * 64u) - 1;
                                encodeGNSiLUAbsMax16(engine, enc, engine->vaeBuf2_256M_768,
                                                     engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, up3Res0.norm2,
                                                     1024u, 66u, 1u | 2u, 0u, next2GY0, 1024,
                                                     (s + 2u) % 3u, BarrierKind::Compute);
                            }
                        }
                    } else {
                        encodeGNApply(engine, enc, engine->vaeBuf2_256M_768, actBufs[0],
                                      engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, up3Res0.norm2,
                                      1024u, 66u, 1u | 2u, 0u, 0u, -1, 1024, BarrierKind::Compute);
                        for (uint32_t s = 0; s < 16u; ++s) {
                            const uint32_t y0 = s * 64u;
                            if (s + 1u < 16u) {
                                const int32_t nextGY0 = static_cast<int32_t>((s + 1u) * 64u) - 1;
                                encodeConv3x3(engine, enc, actBufs[s & 1u], engine->vaeBuf0_256M, nil, up3Res0.conv2,
                                              1024u, 66u, 1024u, 64u, 1u, 0, 1, static_cast<int32_t>(y0), 0, 1u,
                                              BarrierKind::None, 1024u, 0u,
                                              kVaeUseFusedGNStatsDec ? engine->vaeBufGNPartials_768_292 : nil, s * blksPerStrip);
                                encodeGNApply(engine, enc, engine->vaeBuf2_256M_768, actBufs[(s + 1u) & 1u],
                                              engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, up3Res0.norm2,
                                              1024u, 66u, 1u | 2u, 0u, 0u, nextGY0, 1024, BarrierKind::Compute);
                            } else {
                                encodeConv3x3(engine, enc, actBufs[s & 1u], engine->vaeBuf0_256M, nil, up3Res0.conv2,
                                              1024u, 66u, 1024u, 64u, 1u, 0, 1, static_cast<int32_t>(y0), 0, 1u,
                                              kVaeUseFusedGNStatsDec ? BarrierKind::Compute : BarrierKind::None, 1024u, 0u,
                                              kVaeUseFusedGNStatsDec ? engine->vaeBufGNPartials_768_292 : nil, s * blksPerStrip);
                            }
                        }
                    }
                    if (kVaeUseFusedGNStatsDec) {
                        encodeGNStatsFinalize256(engine, enc, engine->vaeBufGNPartials_768_292, engine->vaeBufGNMean, engine->vaeBufGNInvStd, 16u * blksPerStrip, BarrierKind::None);
                    }
                } else {
                    encodeGNFull(engine, enc, engine->vaeBuf2_256M_768, engine->vaeBuf2_256M_768, up3Res0.norm2, 1024u, 1024u, 1u, BarrierKind::Compute);
                    encodeConv3x3(engine, enc, engine->vaeBuf2_256M_768, engine->vaeBuf0_256M, nil, up3Res0.conv2,
                                  1024u, 1024u, 1024u, 1024u, 1u, 0, 0, 0, 0, 1u, BarrierKind::None);
                }
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB3 (768M up3.res0 conv2) failed: %@", errText]);
                return report;
            }

            // CB4: up3.res1 + up3.res2 + fused conv_norm_out/conv_out -> bufRgbShared (0 standalone 256 MiB GNStatsPartial!)
            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                id<MTLBuffer> decGN768 = kVaeUseFusedGNStatsDec ? engine->vaeBufGNPartials_768_548 : nil;
                if (kVaeUseStrip64On1024_768M) {
                    encodeResnetSameChStripPP(engine, enc, engine->vaeBuf0_256M, engine->vaeBuf1_256M, engine->vaeBuf768_Res1024Act66A, engine->vaeBuf768_Res1024Act66B, engine->vaeBuf0_256M, engine->vaeDec.upRes[3][1], 1024u, 1024u, 64u, BarrierKind::Compute, kVaeUseFusedGNStatsDec, kVaeUseFusedGNStatsDec, decGN768);
                    encodeResnetSameChStripPP(engine, enc, engine->vaeBuf0_256M, engine->vaeBuf1_256M, engine->vaeBuf768_Res1024Act66A, engine->vaeBuf768_Res1024Act66B, engine->vaeBuf0_256M, engine->vaeDec.upRes[3][2], 1024u, 1024u, 64u, BarrierKind::Compute, kVaeUseFusedGNStatsDec, kVaeUseFusedGNStatsDec, decGN768);
                    encodeDecoderGNConvOutRgb(engine, enc, engine->vaeBuf0_256M, BarrierKind::None, kVaeUseFusedGNStatsDec);
                } else {
                    encodeResnetSameChFull(engine, enc, engine->vaeBuf0_256M, engine->vaeBuf1_256M, engine->vaeBuf2_256M_768, engine->vaeDec.upRes[3][1], 1024u, 1024u, BarrierKind::Compute);
                    encodeResnetSameChFull(engine, enc, engine->vaeBuf0_256M, engine->vaeBuf1_256M, engine->vaeBuf2_256M_768, engine->vaeDec.upRes[3][2], 1024u, 1024u, BarrierKind::Compute);
                    encodeDecoderGNConvOutRgb(engine, enc, engine->vaeBuf0_256M, BarrierKind::None, false);
                }
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB4 (768 MiB) failed: %@", errText]);
                return report;
            }
        } else {
#if defined(UPCELLO_OFFLINE_QC)
            // =========================================================================
            // Reference 512 MiB follows the desktop folded upsampling and GN reduction order.
            // =========================================================================
            constexpr uint32_t upBlocks = (512u / kVaeUpConvWTileHost) * (32u / kVaeUpConvHTileHost);
            static_assert(16u * upBlocks == 2048u); // vaeBufGNPartials capacity
            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                for (uint32_t s = 0; s < 16u; ++s) {
                    const uint32_t y0 = s * 64u;
                    encodeUpConv2x2(engine, enc, engine->vaeBuf0_128M, engine->vaeStrip420, 2u,
                                    512u, 512u, y0 / 2, 32u, 0, BarrierKind::Compute, engine->vaeBufGNPartials, s * upBlocks);
                }
                encodeGNStatsFinalize256(engine, enc, engine->vaeBufGNPartials, engine->vaeBufGNMean, engine->vaeBufGNInvStd, 16u * upBlocks, BarrierKind::None);
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB2a (Ref 512M Pass1) failed: %@", errText]);
                return report;
            }

            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                for (uint32_t s = 0; s < 16u; ++s) {
                    const uint32_t y0 = s * 64u;
                    const int32_t t0 = static_cast<int32_t>(y0) - 1;
                    // Two extra rows above and below the 64-row strip, keep one on each side.
                    encodeUpConv2x2(engine, enc, engine->vaeBuf0_128M, engine->vaeStrip384,
                                    2u, 512u, 512u, static_cast<int32_t>(y0 / 2) - 1, 34u, 0, BarrierKind::Compute);
                    encodeGNApply(engine, enc, engine->vaeStrip384, engine->vaeStrip420,
                                  engine->vaeBufGNMean, engine->vaeBufGNInvStd, up3Res0.norm1,
                                  1024u, 66u, 1u, 1u, 0u, t0, 1024, BarrierKind::Compute);
                    encodeConv3x3(engine, enc, engine->vaeStrip420, engine->vaeBuf1_256M_off128, nil, up3Res0.conv1,
                                  1024u, 66u, 1024u, 64u, 1u, 0, 1, static_cast<int32_t>(y0), 0, 0u, BarrierKind::Compute, 1024u);
                }
                encodeGNStatsPartial(engine, enc, engine->vaeBuf1_256M_off128, 1024u, 1024u, 128u, 0u, 0u, BarrierKind::Compute);
                encodeGNStatsFinalize(engine, enc, engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, 256u, BarrierKind::None);
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB2b (Ref 512M Pass2) failed: %@", errText]);
                return report;
            }

            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                encodeGNApply(engine, enc, engine->vaeBuf1_256M_off128, engine->vaeBuf1_256M_off128,
                              engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, up3Res0.norm2, 1024u, 1024u, 1u,
                              0u, 0u, 0, 0, BarrierKind::Compute);

                const NSUInteger rowBytes128 = 1024u * 128u * sizeof(uint16_t);
                for (uint32_t s = 0; s < 16u; ++s) {
                    const uint32_t y0 = s * 64u;
                    const uint32_t y1 = y0 + 64u;
                    const int32_t u0 = static_cast<int32_t>(y0) - 1;
                    encodeGatherStrip(engine, enc, engine->vaeBuf1_256M_off128, engine->vaeBufSave2Rows, engine->vaeStrip456,
                                      1024u, 1024u, 128u, y0, u0, 66u, (s > 0u) ? 1u : 0u, BarrierKind::None);
                    encodeUpConv2x2(engine, enc, engine->vaeBuf0_128M, engine->vaeStrip420, 2u, 512u, 512u,
                                    y0 / 2, 32u, 0, (s < 15u) ? BarrierKind::Blit : BarrierKind::Compute);
                    if (s < 15u) {
                        [enc copyFromBuffer:engine->vaeBuf1_256M_off128 sourceOffset:(static_cast<NSUInteger>(y1 - 1u) * rowBytes128)
                                   toBuffer:engine->vaeBufSave2Rows destinationOffset:0 size:rowBytes128];
                    }
                    if (s < 15u) encodeBlitBarrier(enc);
                    encodeConv1x1(engine, enc, engine->vaeStrip420, engine->vaeStrip476, up3Res0.shortcut, 64u * 1024u, 0u, BarrierKind::Compute);
                    encodeConv3x3(engine, enc, engine->vaeStrip456, engine->vaeStrip476, nil, up3Res0.conv2,
                                  1024u, 66u, 1024u, 64u, 1u, 0, 1, 0, 0, 1u, BarrierKind::Blit,
                                  0u, 0u, engine->vaeBufGNPartials_506, referenceGNBlocks(y0));
                    [enc copyFromBuffer:engine->vaeStrip476 sourceOffset:0
                               toBuffer:engine->vaeBuf1_256M_off128 destinationOffset:(static_cast<NSUInteger>(y0) * rowBytes128)
                                   size:(64u * rowBytes128)];
                    if (s < 15u) {
                        encodeBlitBarrier(enc);
                    } else {
                        encodeAliasBarrier(enc, true);
                    }
                }
                [enc copyFromBuffer:engine->vaeBuf1_256M_off128 sourceOffset:0
                           toBuffer:engine->vaeBuf0_256M destinationOffset:0
                               size:(128u * 1024u * 1024u)];
                encodeAliasBarrier(enc, true);
                [enc copyFromBuffer:engine->vaeBuf1_256M_off128 sourceOffset:(128u * 1024u * 1024u)
                           toBuffer:engine->vaeBuf0_256M destinationOffset:(128u * 1024u * 1024u)
                               size:(128u * 1024u * 1024u)];
                encodeAliasBarrier(enc, true);
                encodeGNStatsFinalize256(engine, enc, engine->vaeBufGNPartials_506, engine->vaeBufGNMean,
                                         engine->vaeBufGNInvStd, referenceGNBlocks(1024u), BarrierKind::None);
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB3 (Ref 512M Pass3) failed: %@", errText]);
                return report;
            }

            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                encodeResnet1024StrictBF16_512(engine, enc, engine->vaeBuf0_256M, engine->vaeDec.upRes[3][1], BarrierKind::None,
                                               /*hasPrecomputedGN1=*/true, /*fuseDecoderStats=*/true);
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB4a (Ref 512M res1) failed: %@", errText]);
                return report;
            }
            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                encodeResnet1024StrictBF16_512(engine, enc, engine->vaeBuf0_256M, engine->vaeDec.upRes[3][2], BarrierKind::Compute,
                                               /*hasPrecomputedGN1=*/true, /*fuseDecoderStats=*/true);
                encodeDecoderGNConvOutRgb(engine, enc, engine->vaeBuf0_256M, BarrierKind::None, true);
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB4b (Ref 512M res2+out) failed: %@", errText]);
                return report;
            }
#else
            // =========================================================================
            // Studio 512 MiB Path: 1.00x single-pass INT8 up2.up + up3.res0..2!
            // Peak <= 496 MiB inside 512 MiB heap (all ranges strictly disjoint), ZERO 256 MiB blits!
            // =========================================================================
            // CB2a: 1.00x ping-pong folded up2.up (lossless BF16, 32 x 32-row strips) -> T0_i8 [256..512) + T0_scales [128..136) + exact BF16 GN1 stats
            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                id<MTLBuffer> t0Bufs[2] = {engine->vaeBuf512_StripT0, engine->vaeBuf512_StripT0B};
                encodeUpConv2x2(engine, enc, engine->vaeBuf0_128M, t0Bufs[0],
                                2u, 512u, 512u, 0, 16u, 0, BarrierKind::Compute);
                for (uint32_t s = 0; s < 32u; ++s) {
                    const uint32_t y0 = s * 32u;
                    if (s + 1u < 32u) {
                        encodeQuant64AndGNStats(engine, enc, t0Bufs[s & 1u], engine->vaeBuf1_256M, engine->vaeBuf512_T0Scales,
                                                1024u, 32u, 256u, y0, s * 8u, BarrierKind::None);
                        encodeUpConv2x2(engine, enc, engine->vaeBuf0_128M, t0Bufs[(s + 1u) & 1u],
                                        2u, 512u, 512u, static_cast<int32_t>((s + 1u) * 16u), 16u, 0, BarrierKind::Compute);
                    } else {
                        encodeQuant64AndGNStats(engine, enc, t0Bufs[s & 1u], engine->vaeBuf1_256M, engine->vaeBuf512_T0Scales,
                                                1024u, 32u, 256u, y0, s * 8u, BarrierKind::Compute);
                    }
                }
                encodeGNStatsFinalize(engine, enc, engine->vaeBufGNMean, engine->vaeBufGNInvStd, 256u, BarrierKind::None);
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB2a (Studio 512M up2.up) failed: %@", errText]);
                return report;
            }

            // CB2b: 1.00x up3.res0.conv1 + shortcut (32 x 32-row strips):
            //       T0_i8 [256..512) -> in-place SC [256..512) (1 saved row); H0_1_i8 -> [0..128) + scales [136..140)
            const auto *up3Res0Conv1I8 = lookupConvI8(engine, up3Res0.conv1);
            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                const NSUInteger rowBytes256I8 = 1024u * 256u; // 256 KiB == 1024 * 128 * 2 B (exact same stride as SC!)
                const NSUInteger rowBytesScales = 1024u * 4u * sizeof(uint16_t); // 8 KiB
                for (uint32_t s = 0; s < 32u; ++s) {
                    const uint32_t y0 = s * 32u;
                    const uint32_t y1 = y0 + 32u;
                    const int32_t gY0 = static_cast<int32_t>(y0) - 1;

                    encodeDequant64GatherStrip(engine, enc, engine->vaeBuf1_256M, engine->vaeBuf512_T0Scales,
                                               engine->vaeBufSave2Rows, engine->vaeBufSaveScales, engine->vaeBuf512_StripT0,
                                               1024u, 1024u, 256u, y0, gY0, 34u, (s > 0u) ? 1u : 0u,
                                               (s < 31u) ? BarrierKind::Blit : BarrierKind::Compute);

                    // Overlap saving row (y1 - 1) of T0_i8 & T0_scales with shortcut -> GN1 -> conv1 -> quant64!
                    if (s < 31u) {
                        [enc copyFromBuffer:engine->vaeBuf1_256M sourceOffset:(static_cast<NSUInteger>(y1 - 1u) * rowBytes256I8)
                                   toBuffer:engine->vaeBufSave2Rows destinationOffset:0 size:rowBytes256I8];
                        [enc copyFromBuffer:engine->vaeBuf512_T0Scales sourceOffset:(static_cast<NSUInteger>(y1 - 1u) * rowBytesScales)
                                   toBuffer:engine->vaeBufSaveScales destinationOffset:0 size:rowBytesScales];
                    }

                    if (up3Res0Conv1I8) {
                        // Overlap shortcut 1x1 (StripT0 -> StripSC) and absmax(StripT0) — both read-only on StripT0!
                        encodeConv1x1(engine, enc, engine->vaeBuf512_StripT0, engine->vaeBuf512_StripSC, up3Res0.shortcut,
                                      32u * 1024u, 0u, BarrierKind::None, 34u * 1024u, 1024u, 0u);
                        encodeGNSiLUAbsMax16(engine, enc, engine->vaeBuf512_StripT0,
                                             engine->vaeBufGNMean, engine->vaeBufGNInvStd, up3Res0.norm1,
                                             1024u, 34u, 1u, 0u, gY0, 1024, 0u, BarrierKind::Compute);
                        // Disjoint GN1+SiLU->INT8: StripT0 [140..157) -> StripT0B [176..184.5)
                        encodeGNApplyQuantI8(engine, enc, engine->vaeBuf512_StripT0, engine->vaeBuf512_StripT0B,
                                             engine->vaeBufGNMean, engine->vaeBufGNInvStd, up3Res0.norm1,
                                             1024u, 34u, 1u, 0u, 0u, gY0, 1024, 0u, 0u, BarrierKind::Compute);
                        // conv1_i8 (StripT0B -> StripH1 [165..173))
                        encodeConv3x3I8(engine, enc, engine->vaeBuf512_StripT0B, engine->vaeBuf512_StripH1, nil, up3Res0.conv1, up3Res0Conv1I8, 0u,
                                        1024u, 34u, 1024u, 32u, 0, 1, 0, 0, 0u, BarrierKind::Compute,
                                        0u, 0u, nil, 0u, static_cast<int32_t>(y0), 1024u);
                    } else {
                        // shortcut 1x1 on interior rows 1..32 of StripT0 (srcMOffset = 1024) -> StripSC [157..165)
                        encodeConv1x1(engine, enc, engine->vaeBuf512_StripT0, engine->vaeBuf512_StripSC, up3Res0.shortcut,
                                      32u * 1024u, 0u, BarrierKind::Compute, 34u * 1024u, 1024u, 0u);
                        // GN1 + SiLU in-place on StripT0 [140..157) (safe: shortcut already consumed StripT0!)
                        encodeGNApply(engine, enc, engine->vaeBuf512_StripT0, engine->vaeBuf512_StripT0,
                                      engine->vaeBufGNMean, engine->vaeBufGNInvStd, up3Res0.norm1,
                                      1024u, 34u, 1u, 0u, 0u, gY0, 1024, BarrierKind::Compute);
                        // conv1 -> StripH1 [165..173)
                        encodeConv3x3(engine, enc, engine->vaeBuf512_StripT0, engine->vaeBuf512_StripH1, nil, up3Res0.conv1,
                                      1024u, 34u, 1024u, 32u, 1u, 0, 1, 0, 0, 0u, BarrierKind::Compute);
                    }
                    // quant64 + exact BF16 GN2 stats -> H0_1_i8 [0..128) + H0_1_scales [136..140); Blit drains save1Row too!
                    encodeQuant64AndGNStats(engine, enc, engine->vaeBuf512_StripH1, engine->vaeBuf0_128M, engine->vaeBuf512_H01Scales,
                                            1024u, 32u, 128u, y0, s * 8u, BarrierKind::Blit);

                    // Overwrite consumed T0_i8[y0..y1) with SC[y0..y1) in vaeBuf1_256M [256..512)!
                    [enc copyFromBuffer:engine->vaeBuf512_StripSC sourceOffset:0
                               toBuffer:engine->vaeBuf1_256M destinationOffset:(static_cast<NSUInteger>(y0) * rowBytes256I8)
                                   size:(32u * rowBytes256I8)];
                    encodeBlitBarrier(enc);
                }
                encodeGNStatsFinalize(engine, enc, engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, 256u, BarrierKind::None);
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB2b (Studio 512M up3.res0 conv1) failed: %@", errText]);
                return report;
            }

            // CB3: 1.00x ping-pong up3.res0.conv2 (32 x 32-row strips) directly into SC (vaeBuf1_256M [256..512)) + fused GN1 for up3.res1!
            const auto *up3Res0Conv2I8 = lookupConvI8(engine, up3Res0.conv2);
            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                id<MTLBuffer> actBufs[2] = {engine->vaeBuf512_StripH1Act, engine->vaeBuf512_StripH1ActB};
                const uint32_t blksPerStrip = (1024u / kVaeConvWTileHost) * (32u / kVaeConvHTileHost); // 256
                if (up3Res0Conv2I8) {
                    encodeDequant64GNSiLUAbsMax16(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf512_H01Scales,
                                                  engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, up3Res0.norm2,
                                                  1024u, 1024u, -1, 34u, 1u, 0u, BarrierKind::None);
                    encodeDequant64GNSiLUAbsMax16(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf512_H01Scales,
                                                  engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, up3Res0.norm2,
                                                  1024u, 1024u, 31, 34u, 1u, 1u, BarrierKind::Compute);
                    encodeDequant64GNApplyQuantI8(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf512_H01Scales,
                                                  actBufs[0], engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, up3Res0.norm2,
                                                  1024u, 1024u, -1, 34u, 1u, 0u, 0u, BarrierKind::Compute);
                    for (uint32_t s = 0; s < 32u; ++s) {
                        const uint32_t y0 = s * 32u;
                        const bool hasNext  = (s + 1u < 32u);
                        const bool hasNext2 = (s + 2u < 32u);
                        encodeConv3x3I8(engine, enc, actBufs[s & 1u], engine->vaeBuf1_256M, nil, up3Res0.conv2, up3Res0Conv2I8, s & 1u,
                                        1024u, 34u, 1024u, 32u, 0, 1, static_cast<int32_t>(y0), 0, 1u,
                                        (!hasNext && !hasNext2) ? (kVaeUseFusedGNStatsDec ? BarrierKind::Compute : BarrierKind::None) : BarrierKind::None,
                                        1024u, 0u, kVaeUseFusedGNStatsDec ? engine->vaeBufGNPartials_196 : nil, s * blksPerStrip);
                        if (hasNext) {
                            const int32_t nextGY0 = static_cast<int32_t>((s + 1u) * 32u) - 1;
                            encodeDequant64GNApplyQuantI8(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf512_H01Scales,
                                                          actBufs[(s + 1u) & 1u], engine->vaeBufGNMean2, engine->vaeBufGNInvStd2,
                                                          up3Res0.norm2, 1024u, 1024u, nextGY0, 34u, 1u,
                                                          (s + 1u) % 3u, (s + 1u) & 1u,
                                                          hasNext2 ? BarrierKind::None : BarrierKind::Compute);
                        }
                        if (hasNext2) {
                            const int32_t next2GY0 = static_cast<int32_t>((s + 2u) * 32u) - 1;
                            encodeDequant64GNSiLUAbsMax16(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf512_H01Scales,
                                                          engine->vaeBufGNMean2, engine->vaeBufGNInvStd2, up3Res0.norm2,
                                                          1024u, 1024u, next2GY0, 34u, 1u,
                                                          (s + 2u) % 3u, BarrierKind::Compute);
                        }
                    }
                } else {
                    encodeDequant64GNApplyStrip(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf512_H01Scales,
                                                actBufs[0], engine->vaeBufGNMean2, engine->vaeBufGNInvStd2,
                                                up3Res0.norm2, 1024u, 1024u, -1, 34u, 1u, BarrierKind::Compute);
                    for (uint32_t s = 0; s < 32u; ++s) {
                        const uint32_t y0 = s * 32u;
                        if (s + 1u < 32u) {
                            const int32_t nextGY0 = static_cast<int32_t>((s + 1u) * 32u) - 1;
                            encodeConv3x3(engine, enc, actBufs[s & 1u], engine->vaeBuf1_256M, nil, up3Res0.conv2,
                                          1024u, 34u, 1024u, 32u, 1u, 0, 1, static_cast<int32_t>(y0), 0, 1u,
                                          BarrierKind::None, 1024u, 0u,
                                          kVaeUseFusedGNStatsDec ? engine->vaeBufGNPartials_196 : nil, s * blksPerStrip);
                            encodeDequant64GNApplyStrip(engine, enc, engine->vaeBuf0_128M, engine->vaeBuf512_H01Scales,
                                                        actBufs[(s + 1u) & 1u], engine->vaeBufGNMean2, engine->vaeBufGNInvStd2,
                                                        up3Res0.norm2, 1024u, 1024u, nextGY0, 34u, 1u, BarrierKind::Compute);
                        } else {
                            encodeConv3x3(engine, enc, actBufs[s & 1u], engine->vaeBuf1_256M, nil, up3Res0.conv2,
                                          1024u, 34u, 1024u, 32u, 1u, 0, 1, static_cast<int32_t>(y0), 0, 1u,
                                          kVaeUseFusedGNStatsDec ? BarrierKind::Compute : BarrierKind::None, 1024u, 0u,
                                          kVaeUseFusedGNStatsDec ? engine->vaeBufGNPartials_196 : nil, s * blksPerStrip);
                        }
                    }
                }
                if (kVaeUseFusedGNStatsDec) {
                    encodeGNStatsFinalize256(engine, enc, engine->vaeBufGNPartials_196, engine->vaeBufGNMean, engine->vaeBufGNInvStd, 32u * blksPerStrip, BarrierKind::None);
                }
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB3 (Studio 512M up3.res0 conv2) failed: %@", errText]);
                return report;
            }

            // CB4a: Studio 512M 1.00x up3.res1 (xBuf stays in vaeBuf1_256M [256..512), fused GN1 for up3.res2!)
            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                encodeResnet1024Studio512(engine, enc, engine->vaeBuf1_256M, engine->vaeDec.upRes[3][1], BarrierKind::None, kVaeUseFusedGNStatsDec, kVaeUseFusedGNStatsDec);
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB4a (Studio 512M res1) failed: %@", errText]);
                return report;
            }

            // CB4b: Studio 512M 1.00x up3.res2 + fused conv_norm_out/conv_out directly from vaeBuf1_256M!
            if (!runCB(^(id<MTL4ComputeCommandEncoder> enc) {
                encodeResnet1024Studio512(engine, enc, engine->vaeBuf1_256M, engine->vaeDec.upRes[3][2], BarrierKind::Compute, kVaeUseFusedGNStatsDec, kVaeUseFusedGNStatsDec);
                encodeDecoderGNConvOutRgb(engine, enc, engine->vaeBuf1_256M, BarrierKind::None, kVaeUseFusedGNStatsDec);
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec CB4b (Studio 512M res2+out) failed: %@", errText]);
                return report;
            }
#endif
        }

        if (needLocalDrain) {
            if (!drainAllCBSlots(engine, &errText)) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"VAE Dec drain failed: %@", errText]);
                return report;
            }
        }

        if (rgbOutNCHW) {
            std::memcpy(rgbOutNCHW, engine->bufRgbShared.contents, 3u * 1024u * 1024u * sizeof(float));
        }

        const double totalMs = engine->stageGpuMs[static_cast<size_t>(UpcelloMetal4EngineOpaque::CBStageKind::VAEDec)];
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

    // R7: Overlap ALL 13–15 CBs across VAE Enc -> DiT -> VAE Dec seamlessly (`inFlight <= 2`)
    // and drain once at full-tile exit (RAII guarantees drain on any early error/cancel!).
    engine->stageGpuMs[static_cast<size_t>(UpcelloMetal4EngineOpaque::CBStageKind::VAEEnc)] = 0.0;
    engine->stageGpuMs[static_cast<size_t>(UpcelloMetal4EngineOpaque::CBStageKind::DiT)] = 0.0;
    engine->stageGpuMs[static_cast<size_t>(UpcelloMetal4EngineOpaque::CBStageKind::VAEDec)] = 0.0;

    struct DeferStageDrainGuard {
        UpcelloMetal4EngineOpaque *eng;
        bool prev;
        explicit DeferStageDrainGuard(UpcelloMetal4EngineOpaque *e) : eng(e), prev(e->deferStageDrain) {
            eng->deferStageDrain = true;
        }
        ~DeferStageDrainGuard() {
            eng->deferStageDrain = prev;
            drainAllCBSlots(eng, nullptr);
        }
    } deferGuard(engine);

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
    UpcelloEngineRunReport decRep = upcello_engine_run_vae_decode_tile(engine, nullptr, forceStrip512MiB, nullptr, nullptr);
    if (!decRep.succeeded) return decRep;

    NSString *drainErr = nil;
    if (!drainAllCBSlots(engine, &drainErr)) {
        copyErr(report.errorMessage, [NSString stringWithFormat:@"Full tile GPU drain failed: %@", drainErr]);
        return report;
    }

    if (rgbOutNCHW) {
        std::memcpy(rgbOutNCHW, engine->bufRgbShared.contents, 3u * 1024u * 1024u * sizeof(float));
    }

    const double encMs = engine->stageGpuMs[static_cast<size_t>(UpcelloMetal4EngineOpaque::CBStageKind::VAEEnc)];
    const double ditMs = engine->stageGpuMs[static_cast<size_t>(UpcelloMetal4EngineOpaque::CBStageKind::DiT)];
    const double decMs = engine->stageGpuMs[static_cast<size_t>(UpcelloMetal4EngineOpaque::CBStageKind::VAEDec)];
    report.succeeded = true;
    report.tierId = engine->tierId;
    report.numBlocks = engine->numBlocks;
    report.heapSizeBytes = engine->heapSizeBytes;
    report.vaeEncGpuMilliseconds = encMs;
    report.ditGpuMilliseconds = ditMs;
    report.vaeDecGpuMilliseconds = decMs;
    report.totalGpuMilliseconds = encMs + ditMs + decMs;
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
