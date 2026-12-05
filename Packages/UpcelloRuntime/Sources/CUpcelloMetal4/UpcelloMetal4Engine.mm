#import "UpcelloMetal4EngineInternal.h"

#if !TARGET_OS_SIMULATOR

#import <CoreFoundation/CoreFoundation.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace upcello;

namespace {

#pragma pack(push, 1)
struct UPCMFileHeader {
    char magic[8];
    uint32_t formatVersion;
    uint32_t tierId;
    uint64_t totalFileBytes;
    uint64_t manifestOffset;
    uint64_t manifestLength;
    uint64_t chunkTableOffset;
    uint32_t chunkCount;
    uint32_t chunkSize;
    uint64_t payloadStartOffset;
};
#pragma pack(pop)

static_assert(sizeof(UPCMFileHeader) == 64, "UPCM header must be 64 bytes");

bool bindLinearWeight(
    UpcelloMetal4EngineOpaque *eng,
    NSDictionary<NSString *, NSDictionary *> *tensorMap,
    NSString *weightName,
    NSString *biasName,
    uint32_t expectedK,
    uint32_t expectedN,
    LinearWeightBinding &outBinding,
    UpcelloMetal4EngineOpaque::MmapByteRange *rangeOut,
    NSError **outError
) {
    NSDictionary *meta = tensorMap[weightName];
    if (![meta isKindOfClass:[NSDictionary class]]) {
        if (outError) {
            *outError = [NSError errorWithDomain:@"UpcelloEngine" code:1
                                        userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Missing weight tensor '%@' in UPCM manifest.", weightName]}];
        }
        return false;
    }

    const uint32_t dtype = [meta[@"dtype"] unsignedIntValue];
    id rawShape = meta[@"shape"];
    if (![rawShape isKindOfClass:[NSArray class]] || [(NSArray *)rawShape count] != 2) {
        if (outError) {
            *outError = [NSError errorWithDomain:@"UpcelloEngine" code:10
                                        userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Invalid shape rank for '%@'.", weightName]}];
        }
        return false;
    }
    NSArray<NSNumber *> *shape = rawShape; // [K, N]
    const uint32_t K = shape[0].unsignedIntValue;
    const uint32_t N = shape[1].unsignedIntValue;
    if (K != expectedK || N != expectedN || (K % 64u) != 0u || (N % 64u) != 0u) {
        if (outError) {
            *outError = [NSError errorWithDomain:@"UpcelloEngine" code:11
                                        userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Unexpected shape [%u, %u] for '%@' (expected [%u, %u]).", K, N, weightName, expectedK, expectedN]}];
        }
        return false;
    }
    const uint64_t dataOff = [meta[@"data_offset"] unsignedLongLongValue];
    const uint64_t fineOff = [meta[@"fine_scale_offset"] unsignedLongLongValue];
    if ((dataOff % 128ull) != 0ull) {
        if (outError) {
            *outError = [NSError errorWithDomain:@"UpcelloEngine" code:12
                                        userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Weight '%@' data_offset not 128-byte aligned.", weightName]}];
        }
        return false;
    }

    outBinding.dtype = dtype;
    outBinding.K = K;
    outBinding.N = N;
    outBinding.chScaleOffset = fineOff;
    outBinding.smoothScaleOffset = 0;
    outBinding.biasOffset = 0;
    outBinding.hasBias = false;

    if (biasName != nil) {
        NSDictionary *bMeta = tensorMap[biasName];
        if (![bMeta isKindOfClass:[NSDictionary class]]) {
            if (outError) {
                *outError = [NSError errorWithDomain:@"UpcelloEngine" code:2
                                            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Missing bias tensor '%@'.", biasName]}];
            }
            return false;
        }
        const uint64_t bOff = [bMeta[@"data_offset"] unsignedLongLongValue];
        if (!checkSpan(bOff, static_cast<uint64_t>(N) * sizeof(uint16_t), eng->fileSize)) {
            if (outError) {
                *outError = [NSError errorWithDomain:@"UpcelloEngine" code:13
                                            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Bias tensor '%@' exceeds UPCM file bounds.", biasName]}];
            }
            return false;
        }
        outBinding.biasOffset = bOff;
        outBinding.hasBias = true;
        if (rangeOut) rangeOut->include(bOff, static_cast<uint64_t>(N) * sizeof(uint16_t));
    }

    if (dtype == 45u) {
        const uint64_t weightBytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(N);
        if (!checkSpan(dataOff, weightBytes, eng->fileSize) ||
            !checkSpan(fineOff, static_cast<uint64_t>(N) * sizeof(float), eng->fileSize)) {
            if (outError) {
                *outError = [NSError errorWithDomain:@"UpcelloEngine" code:14
                                            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"W8A8 tensor '%@' or scale exceeds UPCM file bounds.", weightName]}];
            }
            return false;
        }
        NSString *sqName = [weightName stringByAppendingString:@".smooth_scale"];
        NSDictionary *sqMeta = tensorMap[sqName];
        if (![sqMeta isKindOfClass:[NSDictionary class]]) {
            if (outError) {
                *outError = [NSError errorWithDomain:@"UpcelloEngine" code:3
                                            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Missing SmoothQuant tensor '%@'.", sqName]}];
            }
            return false;
        }
        const uint64_t sqOff = [sqMeta[@"data_offset"] unsignedLongLongValue];
        if (!checkSpan(sqOff, static_cast<uint64_t>(K) * sizeof(float), eng->fileSize)) {
            if (outError) {
                *outError = [NSError errorWithDomain:@"UpcelloEngine" code:15
                                            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"SmoothQuant scale '%@' exceeds UPCM file bounds.", sqName]}];
            }
            return false;
        }
        outBinding.smoothScaleOffset = sqOff;
        if (rangeOut) {
            rangeOut->include(dataOff, weightBytes);
            rangeOut->include(fineOff, static_cast<uint64_t>(N) * sizeof(float));
            rangeOut->include(sqOff, static_cast<uint64_t>(K) * sizeof(float));
        }

        MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
        td.dataType = MTLTensorDataTypeInt8;
        td.dimensions = makeExtents2D(K, N);
        td.strides = makeExtents2D(1, K);
        td.usage = MTLTensorUsageCompute;
        td.storageMode = MTLStorageModeShared;
        outBinding.weightTensor = [eng->mmapBuf newTensorWithDescriptor:td offset:static_cast<NSUInteger>(dataOff) error:outError];
        if (!outBinding.weightTensor) return false;
        [eng->weightAllocations addObject:outBinding.weightTensor];
        return true;
    }

    if (dtype == 121u) {
        const uint64_t weightBytes = static_cast<uint64_t>(K) * static_cast<uint64_t>(N) * sizeof(uint16_t);
        if (!checkSpan(dataOff, weightBytes, eng->fileSize)) {
            if (outError) {
                *outError = [NSError errorWithDomain:@"UpcelloEngine" code:17
                                            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"BF16 tensor '%@' exceeds UPCM file bounds.", weightName]}];
            }
            return false;
        }
        if (rangeOut) {
            rangeOut->include(dataOff, weightBytes);
        }
        MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
        td.dataType = MTLTensorDataTypeBFloat16;
        td.dimensions = makeExtents2D(K, N);
        td.strides = makeExtents2D(1, K);
        td.usage = MTLTensorUsageCompute;
        td.storageMode = MTLStorageModeShared;
        outBinding.weightTensor = [eng->mmapBuf newTensorWithDescriptor:td offset:static_cast<NSUInteger>(dataOff) error:outError];
        if (!outBinding.weightTensor) return false;
        [eng->weightAllocations addObject:outBinding.weightTensor];
        return true;
    }

    if (outError) {
        *outError = [NSError errorWithDomain:@"UpcelloEngine" code:6
                                    userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Unsupported weight dtype %u for '%@'.", dtype, weightName]}];
    }
    return false;
}

enum class DiTProjKind : uint8_t {
    AttnOut = 1,
    FFIn = 2,
    FFOut = 3
};

constexpr uint64_t kSlotRopeOffs        = 8 * 256;
constexpr uint64_t kFFActScaleGrpOffset = 44ull * 1024ull * 1024ull; // Inside 81 MiB bufHBF16 after 40.5 MiB INT8
constexpr uint64_t kQKScaleByteOffset   = 16ull * 1024ull * 1024ull; // Inside 20 MiB bufQ/bufK after 10 MiB INT8

inline MTLFunctionConstantValues *makeDiTSpecConstants(
    uint32_t epilogueMode,
    bool hasBias,
    uint32_t staticK,
    uint32_t swizzleMode
) {
    MTLFunctionConstantValues *fcv = [[MTLFunctionConstantValues alloc] init];
    [fcv setConstantValue:&epilogueMode type:MTLDataTypeUInt atIndex:0];
    [fcv setConstantValue:&hasBias type:MTLDataTypeBool atIndex:1];
    [fcv setConstantValue:&staticK type:MTLDataTypeUInt atIndex:2];
    [fcv setConstantValue:&swizzleMode type:MTLDataTypeUInt atIndex:3];
    return fcv;
}

inline void encodeMatmulProjection(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    DiTProjKind kind,
    const LinearWeightBinding &wb,
    id<MTLTensor> actBF16,
    id<MTLTensor> actI8,
    id<MTLBuffer> outBuf,
    id<MTLTensor> outTensor,
    uint64_t gateOffset,
    uint64_t xattnBiasOffset,
    uint64_t k2ParamSlot
) {
    const uint64_t mmapGPU = eng->mmapBuf.gpuAddress;
    const uint64_t dummyGPU = eng->bufDummy.gpuAddress;
    const uint64_t biasGPU = wb.hasBias ? (mmapGPU + wb.biasOffset) : dummyGPU;
    const uint64_t gateGPU = (gateOffset != 0) ? (mmapGPU + gateOffset) : dummyGPU;
    const uint64_t xattnGPU = (xattnBiasOffset != 0) ? (mmapGPU + xattnBiasOffset) : dummyGPU;
    const uint64_t paramGPU = eng->bufParams.gpuAddress + k2ParamSlot;

    if (wb.dtype == 45u) {
        [eng->argTable setResource:actI8.gpuResourceID atBufferIndex:0];
        [eng->argTable setResource:wb.weightTensor.gpuResourceID atBufferIndex:1];
        switch (kind) {
            case DiTProjKind::FFIn: {
                [eng->argTable setResource:outTensor.gpuResourceID atBufferIndex:2];
                [eng->argTable setAddress:eng->bufActScale.gpuAddress atIndex:3];
                [eng->argTable setAddress:(mmapGPU + wb.chScaleOffset) atIndex:4];
                [eng->argTable setAddress:biasGPU atIndex:5];
                [eng->argTable setAddress:paramGPU atIndex:6];
                [enc setComputePipelineState:eng->psoW8A8FFIn];
                const MTLSize grid = MTLSizeMake((wb.N / 256u) * (kSeqLen / 32u), 1, 1); // 1D N-group=4 L2/SLC swizzle
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                break;
            }
            case DiTProjKind::AttnOut: {
                [eng->argTable setAddress:outBuf.gpuAddress atIndex:2];
                [eng->argTable setAddress:eng->bufActScale.gpuAddress atIndex:3];
                [eng->argTable setAddress:(mmapGPU + wb.chScaleOffset) atIndex:4];
                [eng->argTable setAddress:biasGPU atIndex:5];
                [eng->argTable setAddress:gateGPU atIndex:6];
                [eng->argTable setAddress:xattnGPU atIndex:7];
                [eng->argTable setAddress:paramGPU atIndex:8];
                [enc setComputePipelineState:eng->psoW8A8AttnOut];
                [enc dispatchThreadgroups:MTLSizeMake(wb.N / 128u, kSeqLen / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                break;
            }
            case DiTProjKind::FFOut: {
                [eng->argTable setAddress:outBuf.gpuAddress atIndex:2];
                [eng->argTable setAddress:eng->bufActScale.gpuAddress atIndex:3];
                [eng->argTable setAddress:(mmapGPU + wb.chScaleOffset) atIndex:4];
                [eng->argTable setAddress:gateGPU atIndex:5];
                [eng->argTable setAddress:paramGPU atIndex:6];
                [enc setComputePipelineState:eng->psoW8A8FFOut];
                [enc dispatchThreadgroups:MTLSizeMake(wb.N / 256u, kSeqLen / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                break;
            }
        }
    } else {
        [eng->argTable setResource:actBF16.gpuResourceID atBufferIndex:0];
        [eng->argTable setResource:wb.weightTensor.gpuResourceID atBufferIndex:1];
        switch (kind) {
            case DiTProjKind::FFIn: {
                [eng->argTable setResource:outTensor.gpuResourceID atBufferIndex:2];
                [eng->argTable setAddress:biasGPU atIndex:3];
                [eng->argTable setAddress:paramGPU atIndex:4];
                [enc setComputePipelineState:eng->psoBF16FFIn];
                [enc dispatchThreadgroups:MTLSizeMake(wb.N / 256u, kSeqLen / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                break;
            }
            case DiTProjKind::AttnOut: {
                [eng->argTable setAddress:outBuf.gpuAddress atIndex:2];
                [eng->argTable setAddress:biasGPU atIndex:3];
                [eng->argTable setAddress:gateGPU atIndex:4];
                [eng->argTable setAddress:xattnGPU atIndex:5];
                [eng->argTable setAddress:paramGPU atIndex:6];
                [enc setComputePipelineState:eng->psoBF16AttnOut];
                [enc dispatchThreadgroups:MTLSizeMake(wb.N / 256u, kSeqLen / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                break;
            }
            case DiTProjKind::FFOut: {
                [eng->argTable setAddress:outBuf.gpuAddress atIndex:2];
                [eng->argTable setAddress:gateGPU atIndex:3];
                [eng->argTable setAddress:paramGPU atIndex:4];
                [enc setComputePipelineState:eng->psoBF16FFOut];
                [enc dispatchThreadgroups:MTLSizeMake(wb.N / 256u, kSeqLen / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                break;
            }
        }
    }
}

bool snapshotXResToFloat(UpcelloMetal4EngineOpaque *eng, float *dstFloat, NSString **outErr) {
    if (!dstFloat) return true;
    const NSUInteger diagBytes = static_cast<NSUInteger>(kSeqLen * kModelDim * sizeof(uint16_t));
    if (!eng->bufDiagShared || eng->bufDiagShared.length < diagBytes) {
        id<MTLBuffer> oldDiag = eng->bufDiagShared;
        id<MTLBuffer> nextDiag = [eng->device newBufferWithLength:diagBytes options:MTLResourceStorageModeShared];
        if (!nextDiag) {
            if (outErr) *outErr = @"Failed allocating diagnostic readback buffer.";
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
    [enc copyFromBuffer:eng->bufXRes
           sourceOffset:0
               toBuffer:eng->bufDiagShared
      destinationOffset:0
                   size:diagBytes];
    [enc endEncoding];
    [eng->cmdBuf endCommandBuffer];

    if (!commitAndWaitEngine(eng, nullptr, outErr)) {
        return false;
    }
    const uint16_t *src = static_cast<const uint16_t *>(eng->bufDiagShared.contents);
    const size_t total = static_cast<size_t>(kSeqLen) * kModelDim;
    for (size_t i = 0; i < total; ++i) {
        dstFloat[i] = bf16ToFloat(src[i]);
    }
    return true;
}

} // namespace

UpcelloEngineRef upcello_engine_create(
    const char *upcmFilePathUTF8,
    const char *ditMslSourceUTF8,
    const char *vaeMslSourceUTF8,
    const char *tilingMslSourceUTF8,
    const char *psoArchivePathUTF8,
    uint64_t activationHeapMiB,
    char errorMessageOut[512]
) {
    return upcello_engine_create_with_metallib(
        upcmFilePathUTF8,
        nullptr,
        ditMslSourceUTF8,
        vaeMslSourceUTF8,
        tilingMslSourceUTF8,
        psoArchivePathUTF8,
        activationHeapMiB,
        errorMessageOut
    );
}

UpcelloEngineRef upcello_engine_create_with_metallib(
    const char *upcmFilePathUTF8,
    const char *metallibPathUTF8,
    const char *ditMslSourceUTF8,
    const char *vaeMslSourceUTF8,
    const char *tilingMslSourceUTF8,
    const char *psoArchivePathUTF8,
    uint64_t activationHeapMiB,
    char errorMessageOut[512]
) {
    @autoreleasepool {
      try { @try {
        const double initStart = CFAbsoluteTimeGetCurrent();
        if (errorMessageOut) errorMessageOut[0] = '\0';
        const bool hasMetallibPath = (metallibPathUTF8 != nullptr && metallibPathUTF8[0] != '\0');
        const bool hasDitSource = (ditMslSourceUTF8 != nullptr && ditMslSourceUTF8[0] != '\0');
        if (!upcmFilePathUTF8 || (!hasMetallibPath && !hasDitSource)) {
            copyErr(errorMessageOut, @"Missing UPCM path or Metal 4.1 shader library/source.");
            return nullptr;
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || ![device supportsFamily:MTLGPUFamilyApple10] || ![device supportsFamily:MTLGPUFamilyMetal4]) {
            copyErr(errorMessageOut, @"Apple10 + Metal 4 device required.");
            return nullptr;
        }
#if !TARGET_OS_IPHONE
        device.shouldMaximizeConcurrentCompilation = YES;
#endif

        int fd = open(upcmFilePathUTF8, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            copyErr(errorMessageOut, [NSString stringWithFormat:@"Failed to open UPCM file: %s", upcmFilePathUTF8]);
            return nullptr;
        }
        struct FdGuard {
            int fd;
            ~FdGuard() { if (fd >= 0) close(fd); }
            int release() { int out = fd; fd = -1; return out; }
        } fdGuard{fd};
        struct stat st{};
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(sizeof(UPCMFileHeader))) {
            copyErr(errorMessageOut, @"UPCM file must be a regular file at least 64 bytes long.");
            return nullptr;
        }
        const size_t fileSize = static_cast<size_t>(st.st_size);
        const size_t pageAlignedSize = alignUp(fileSize, kPageAlign);
        void *mapped = mmap(nullptr, pageAlignedSize, PROT_READ, MAP_PRIVATE | MAP_FILE, fd, 0);
        if (mapped == MAP_FAILED) {
            copyErr(errorMessageOut, @"mmap() failed on UPCM file.");
            return nullptr;
        }

        const uint8_t *bytes = static_cast<const uint8_t *>(mapped);
        UPCMFileHeader header{};
        std::memcpy(&header, bytes, sizeof(header));
        const char expectedMagic[8] = {'U', 'P', 'C', 'M', '\0', '\0', '\0', '\x01'};
        if (std::memcmp(header.magic, expectedMagic, 8) != 0 ||
            header.formatVersion != 1u ||
            header.totalFileBytes != fileSize ||
            header.payloadStartOffset < sizeof(UPCMFileHeader) ||
            header.payloadStartOffset > fileSize ||
            (header.payloadStartOffset % kPageAlign) != 0ull ||
            header.chunkSize == 0u ||
            header.chunkSize > (64u * 1024u * 1024u) ||
            header.chunkCount == 0u ||
            !checkSpan(header.chunkTableOffset, static_cast<uint64_t>(header.chunkCount) * 32ull, header.payloadStartOffset) ||
            header.manifestLength == 0ull ||
            header.manifestLength > (64ull * 1024ull * 1024ull) ||
            !checkSpan(header.manifestOffset, header.manifestLength, header.payloadStartOffset)) {
            munmap(mapped, pageAlignedSize);
            copyErr(errorMessageOut, @"Invalid or out-of-bounds UPCM v1 header.");
            return nullptr;
        }
        if (header.tierId != 2u && header.tierId != 3u) {
            munmap(mapped, pageAlignedSize);
            copyErr(errorMessageOut, [NSString stringWithFormat:@"Unsupported UPCM tier_id %u. Upcello supports Studio (2) and Reference (3) containers.", header.tierId]);
            return nullptr;
        }

        NSError *error = nil;
        NSData *manifestData = [NSData dataWithBytesNoCopy:const_cast<uint8_t *>(bytes + header.manifestOffset)
                                                    length:static_cast<NSUInteger>(header.manifestLength)
                                              freeWhenDone:NO];
        NSDictionary *manifest = [NSJSONSerialization JSONObjectWithData:manifestData options:0 error:&error];
        if (![manifest isKindOfClass:[NSDictionary class]]) {
            munmap(mapped, pageAlignedSize);
            copyErr(errorMessageOut, [NSString stringWithFormat:@"UPCM manifest JSON parse failed: %@", error.localizedDescription]);
            return nullptr;
        }

        const uint32_t parsedNumBlocks = [manifest[@"num_blocks"] isKindOfClass:[NSNumber class]]
            ? [manifest[@"num_blocks"] unsignedIntValue]
            : 0u;
        id rawTsArr = manifest[@"baked_timesteps"];
        if (parsedNumBlocks == 0u || parsedNumBlocks > 128u ||
            ![rawTsArr isKindOfClass:[NSArray class]] ||
            [(NSArray *)rawTsArr count] == 0u || [(NSArray *)rawTsArr count] > 256u) {
            munmap(mapped, pageAlignedSize);
            copyErr(errorMessageOut, @"UPCM manifest has invalid num_blocks or baked_timesteps.");
            return nullptr;
        }

        id<MTLBuffer> mmapBuf = [device newBufferWithBytesNoCopy:mapped
                                                          length:pageAlignedSize
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:^(void *ptr, NSUInteger len) {
                                                         munmap(ptr, len);
                                                     }];
        if (!mmapBuf) {
            munmap(mapped, pageAlignedSize);
            copyErr(errorMessageOut, @"Zero-copy newBufferWithBytesNoCopy failed on UPCM mmap.");
            return nullptr;
        }

        std::unique_ptr<UpcelloMetal4EngineOpaque> engOwner(new UpcelloMetal4EngineOpaque());
        UpcelloMetal4EngineOpaque *eng = engOwner.get();
        eng->device = device;
        eng->supportsApple11 = [device supportsFamily:MTLGPUFamilyApple11];
        eng->mmapBuf = mmapBuf;
        eng->fileSize = fileSize;
        eng->pageAlignedSize = pageAlignedSize;
        eng->tierId = header.tierId;
        eng->numBlocks = parsedNumBlocks;

        const uint64_t heapMiB = (activationHeapMiB > 0) ? activationHeapMiB : 768ull;
        if (heapMiB < 512ull || heapMiB > 4096ull) {
            copyErr(errorMessageOut, [NSString stringWithFormat:@"Invalid activationHeapMiB %llu (must be 512..4096 MiB).", heapMiB]);
            return nullptr;
        }
        eng->heapSizeBytes = heapMiB * 1024ull * 1024ull;
        eng->initialStrip512 = (heapMiB < 768ull);
        NSArray<NSNumber *> *tsArr = rawTsArr;
        eng->numBakedTimesteps = static_cast<uint32_t>(tsArr.count);
        eng->bakedTimesteps.reserve(tsArr.count);
        for (id item in tsArr) {
            if (![item isKindOfClass:[NSNumber class]]) {
                copyErr(errorMessageOut, @"UPCM manifest baked_timesteps contains non-numeric entry.");
                return nullptr;
            }
            eng->bakedTimesteps.push_back([(NSNumber *)item floatValue]);
        }

        // Index manifest tensors early so we know whether VAE weights are present before launching PSO batch
        id rawTensors = manifest[@"tensors"];
        if (![rawTensors isKindOfClass:[NSArray class]]) {
            copyErr(errorMessageOut, @"UPCM manifest missing tensors array.");
            return nullptr;
        }
        NSMutableDictionary<NSString *, NSDictionary *> *tensorMap = [NSMutableDictionary dictionary];
        for (id entry in (NSArray *)rawTensors) {
            if (![entry isKindOfClass:[NSDictionary class]]) continue;
            id name = ((NSDictionary *)entry)[@"name"];
            if ([name isKindOfClass:[NSString class]]) tensorMap[(NSString *)name] = (NSDictionary *)entry;
        }

        eng->queue = [device newMTL4CommandQueueWithDescriptor:[[MTL4CommandQueueDescriptor alloc] init] error:&error];
        for (uint32_t s = 0; s < UpcelloMetal4EngineOpaque::kCBSlotCount; ++s) {
            eng->allocators[s] = [device newCommandAllocatorWithDescriptor:[[MTL4CommandAllocatorDescriptor alloc] init] error:&error];
            eng->cmdBufs[s] = [device newCommandBuffer];
        }

        // Optional MTL4Archive PSO disk cache (Guideline 2.23 backup-excluded)
        NSURL *archiveURL = nil;
        id<MTL4PipelineDataSetSerializer> serializer = nil;
        if (psoArchivePathUTF8 && psoArchivePathUTF8[0] != '\0') {
            archiveURL = [NSURL fileURLWithPath:@(psoArchivePathUTF8)];
            if ([[NSFileManager defaultManager] fileExistsAtPath:archiveURL.path]) {
                NSError *archErr = nil;
                id<MTL4Archive> archive = [device newArchiveWithURL:archiveURL error:&archErr];
                if (archive != nil) {
                    eng->loadedArchive = archive;
                    eng->lookupTaskOpts = [[MTL4CompilerTaskOptions alloc] init];
                    eng->lookupTaskOpts.lookupArchives = @[archive];
                }
            }
            if (eng->loadedArchive == nil) {
                MTL4PipelineDataSetSerializerDescriptor *sd = [[MTL4PipelineDataSetSerializerDescriptor alloc] init];
                sd.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
                serializer = [device newPipelineDataSetSerializerWithDescriptor:sd];
            }
        }

        MTL4CompilerDescriptor *cd = [[MTL4CompilerDescriptor alloc] init];
        cd.label = @"UpcelloMetal4Compiler";
        // NOTE: Do NOT attach `pipelineDataSetSerializer` to the concurrent async compiler.
        // On macOS 27.2 (`Metal 383.1`), concurrent async `MTL4Compiler` tasks with an attached
        // `MTL4PipelineDataSetSerializer` race inside `MTLHashKey::getHashTools` / `_MTLBinaryArchive`
        // under cold XPC compilation (including `MTL_DEBUG_LAYER=1`). Instead, compile all PSOs in
        // parallel on `eng->compiler` (fast multi-core path), then record into a dedicated serial
        // `serializerCompiler` once Metal's device cache is warm.
        eng->compiler = [device newCompilerWithDescriptor:cd error:&error];
        MTL4ArgumentTableDescriptor *ad = [[MTL4ArgumentTableDescriptor alloc] init];
        ad.maxBufferBindCount = 12;
        ad.initializeBindings = YES;
        bool cbSlotsOk = true;
        for (uint32_t s = 0; s < UpcelloMetal4EngineOpaque::kCBSlotCount; ++s) {
            eng->argTables[s] = [device newArgumentTableWithDescriptor:ad error:&error];
            if (!eng->allocators[s] || !eng->cmdBufs[s] || !eng->argTables[s]) {
                cbSlotsOk = false;
            }
        }
        if (!eng->queue || !cbSlotsOk || !eng->compiler) {
            copyErr(errorMessageOut, [NSString stringWithFormat:@"Metal 4.1 queue/compiler init failed: %@", error.localizedDescription]);
            return nullptr;
        }

        // Load precompiled `.metallib` (fast path) OR compile `.metal` sources concurrently via MTL4Compiler
        const double psoStart = CFAbsoluteTimeGetCurrent();
        __strong id<MTLLibrary> ditLib = nil;
        __strong id<MTLLibrary> vaeLib = nil;
        __strong id<MTLLibrary> tilingLib = nil;
        bool wantVAE = (vaeMslSourceUTF8 != nullptr && vaeMslSourceUTF8[0] != '\0');
        bool wantTiling = (tilingMslSourceUTF8 != nullptr && tilingMslSourceUTF8[0] != '\0');

        if (hasMetallibPath) {
            NSError *libErr = nil;
            NSURL *libURL = [NSURL fileURLWithPath:@(metallibPathUTF8)];
            id<MTLLibrary> unifiedLib = [device newLibraryWithURL:libURL error:&libErr];
            if (unifiedLib != nil) {
                ditLib = unifiedLib;
                if (tensorMap[@"vae.encoder.conv_in.weight_hwio"] != nil) {
                    vaeLib = unifiedLib;
                    wantVAE = true;
                }
                tilingLib = unifiedLib;
                wantTiling = true;
            } else if (!hasDitSource) {
                copyErr(errorMessageOut, [NSString stringWithFormat:@"Failed loading precompiled metallib '%s': %@", metallibPathUTF8, libErr.localizedDescription]);
                return nullptr;
            }
        }

        if (ditLib == nil) {
            struct AsyncLibState {
                std::mutex mtx;
                NSError *firstErr = nil;
            };
            auto libState = std::make_shared<AsyncLibState>();
            dispatch_group_t libGroup = dispatch_group_create();
            NSMutableArray<id<MTL4CompilerTask>> *libTasks = [NSMutableArray arrayWithCapacity:3];
            NSMutableArray<MTL4LibraryDescriptor *> *libDescs = [NSMutableArray arrayWithCapacity:3];
            auto compileLibAsync = [&](const char *srcUTF8, NSString *libName, __strong id<MTLLibrary> *outLib) {
                if (!srcUTF8 || srcUTF8[0] == '\0') return;
                MTLCompileOptions *co = [[MTLCompileOptions alloc] init];
                co.languageVersion = MTLLanguageVersion4_1;
                MTL4LibraryDescriptor *ld = [[MTL4LibraryDescriptor alloc] init];
                ld.source = @(srcUTF8);
                ld.options = co;
                ld.name = libName;
                [libDescs addObject:ld];
                dispatch_group_enter(libGroup);
                id<MTL4CompilerTask> task = [eng->compiler newLibraryWithDescriptor:ld completionHandler:^(id<MTLLibrary> lib, NSError *err) {
                    {
                        std::lock_guard<std::mutex> lk(libState->mtx);
                        if (lib != nil) {
                            *outLib = lib;
                        } else if (libState->firstErr == nil) {
                            libState->firstErr = err ?: [NSError errorWithDomain:@"UpcelloEngine" code:21
                                                                        userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"MSL library compile failed for '%@'.", libName]}];
                        }
                    }
                    dispatch_group_leave(libGroup);
                }];
                if (task != nil) {
                    [libTasks addObject:task];
                }
            };

            compileLibAsync(ditMslSourceUTF8, @"UpcelloDiTKernels", &ditLib);
            if (wantVAE) {
                compileLibAsync(vaeMslSourceUTF8, @"UpcelloVAEKernels", &vaeLib);
            }
            if (wantTiling) {
                compileLibAsync(tilingMslSourceUTF8, @"UpcelloTilingKernels", &tilingLib);
            }
            for (id<MTL4CompilerTask> task in libTasks) {
                [task waitUntilCompleted];
            }
            dispatch_group_wait(libGroup, DISPATCH_TIME_FOREVER);
            [libTasks removeAllObjects];
            [libDescs removeAllObjects];

            if (!ditLib || (wantVAE && !vaeLib) || (wantTiling && !tilingLib)) {
                copyErr(errorMessageOut, [NSString stringWithFormat:@"MSL 4.1 library compilation failed: %@", libState->firstErr.localizedDescription]);
                return nullptr;
            }
        }

        // Assemble mode/tier/heap-filtered PSO batch (DiT + active-heap VAE + Tiling) —
        // all kernels dispatch exact multiples of 32 threads!
        eng->vaeLib = vaeLib;
        const bool isReference = (eng->tierId == 3u);
        std::vector<PSOBatchItem> psoBatch;
        psoBatch.reserve(64);
        psoBatch.push_back(PSOBatchItem{ditLib, @"dit_patchify_in_layer",       0,   true, &eng->psoPatchify});
        psoBatch.push_back(PSOBatchItem{ditLib, @"dit_adaln_quant",             160, true, &eng->psoAdaLNQuant});
        if (isReference) {
            // Reference (tierId == 3): lossless BF16 DiT ONLY (skip all W8A8/A3a/G256/G512 PSOs)
            psoBatch.push_back(PSOBatchItem{
                ditLib, @"dit_matmul_bf16_32x256_res",    128, true, &eng->psoBF16AttnOut,
                makeDiTSpecConstants(2u, true,  kModelDim, 0u), @"dit_bf16_attn_out"
            });
            psoBatch.push_back(PSOBatchItem{
                ditLib, @"dit_matmul_bf16_32x256_store",  128, true, &eng->psoBF16FFIn,
                makeDiTSpecConstants(1u, false, kModelDim, 0u), @"dit_bf16_ff_in"
            });
            psoBatch.push_back(PSOBatchItem{
                ditLib, @"dit_matmul_bf16_64x256_res_tg", 256, true, &eng->psoBF16FFOut,
                makeDiTSpecConstants(3u, false, kFFDim,    0u), @"dit_bf16_ff_out"
            });
            psoBatch.push_back(PSOBatchItem{ditLib, @"dit_matmul_bf16_qkv_fused", 128, true, &eng->psoBF16QKVFused});
            psoBatch.push_back(PSOBatchItem{ditLib, @"dit_flash_attention_d128",  128, true, &eng->psoFlashAttnD128});
        } else {
            // Studio (tierId != 3): W8A8 DiT filtered by Apple11 (Phase 3B A3a + G=512) vs Apple10 (Phase 2 FP16 + G=256)
            psoBatch.push_back(PSOBatchItem{ditLib, @"dit_quantize_tokens_2560", 160, true, &eng->psoQuantTokens2560});
            psoBatch.push_back(PSOBatchItem{
                ditLib, @"dit_matmul_w8a8_64x128_res",    128, true, &eng->psoW8A8AttnOut,
                makeDiTSpecConstants(2u, true,  kModelDim, 0u), @"dit_w8a8_attn_out"
            });
            if (eng->supportsApple11) {
                psoBatch.push_back(PSOBatchItem{
                    ditLib, @"dit_matmul_w8a8_ff_in_g512",    256, true, &eng->psoW8A8FFInG512,
                    makeDiTSpecConstants(1u, false, kModelDim, 2u), @"dit_w8a8_ff_in_g512_64x512_swz2"
                });
                psoBatch.push_back(PSOBatchItem{
                    ditLib, @"dit_matmul_w8a8_ff_out_g512_64x256_8sg", 256, true, &eng->psoW8A8FFOutG512,
                    makeDiTSpecConstants(3u, false, kFFDim,    2u), @"dit_w8a8_ff_out_g512_64x256_swz2"
                });
                psoBatch.push_back(PSOBatchItem{ditLib, @"dit_matmul_w8a8_qkv_fused_a3a", 128, true, &eng->psoW8A8QKVFusedA3a});
                psoBatch.push_back(PSOBatchItem{ditLib, @"dit_flash_attention_d128_a3a",  128, true, &eng->psoFlashAttnD128A3a});
            } else {
                psoBatch.push_back(PSOBatchItem{
                    ditLib, @"dit_matmul_w8a8_ff_in_g256",    256, true, &eng->psoW8A8FFInG256,
                    makeDiTSpecConstants(1u, false, kModelDim, 1u), @"dit_w8a8_ff_in_g256_64x256"
                });
                psoBatch.push_back(PSOBatchItem{
                    ditLib, @"dit_matmul_w8a8_ff_out_g256_32x128", 128, true, &eng->psoW8A8FFOutG256,
                    makeDiTSpecConstants(3u, false, kFFDim,    1u), @"dit_w8a8_ff_out_g256_32x128_swz1"
                });
                psoBatch.push_back(PSOBatchItem{ditLib, @"dit_matmul_w8a8_qkv_fused", 128, true, &eng->psoW8A8QKVFused});
                psoBatch.push_back(PSOBatchItem{ditLib, @"dit_flash_attention_d128",  128, true, &eng->psoFlashAttnD128});
            }
        }
        psoBatch.push_back(PSOBatchItem{ditLib, @"dit_out_unpatchify_flow",     0,   true, &eng->psoOutUnpatchFlow});
        if (wantVAE) {
            collectVAEPSOs(eng, vaeLib, eng->initialStrip512, /*includeCommon=*/true, psoBatch);
        }
        if (wantTiling) {
            collectTilingPSOs(eng, tilingLib, psoBatch);
        }

        // Launch warm MTL4Archive lookups synchronously and cold compiles in parallel via async MTL4Compiler!
        // Declared AFTER engOwner so RAII destroys psoWaitGuard BEFORE engOwner on any early error return.
        struct AsyncPSOState {
            std::mutex mtx;
            NSError *firstErr = nil;
            bool anyFailed = false;
        };
        auto psoState = std::make_shared<AsyncPSOState>();
        dispatch_group_t psoGroup = dispatch_group_create();
        NSMutableArray<id<MTL4CompilerTask>> *psoTasks = [NSMutableArray arrayWithCapacity:psoBatch.size()];
        NSMutableArray<MTL4ComputePipelineDescriptor *> *psoDescs = [NSMutableArray arrayWithCapacity:psoBatch.size()];
        struct GroupWaitGuard {
            dispatch_group_t group;
            NSMutableArray<id<MTL4CompilerTask>> *tasks;
            bool active = false;
            void waitNow() {
                if (active) {
                    for (id<MTL4CompilerTask> task in tasks) {
                        [task waitUntilCompleted];
                    }
                    dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
                    [tasks removeAllObjects];
                    active = false;
                }
            }
            ~GroupWaitGuard() { waitNow(); }
        } psoWaitGuard{psoGroup, psoTasks, false};

        for (const PSOBatchItem &item : psoBatch) {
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
                eng->psoArchiveHadMiss = true;
            } else {
                eng->psoArchiveHadMiss = true;
            }

            psoWaitGuard.active = true;
            [psoDescs addObject:pd];
            __strong id<MTLComputePipelineState> *slot = item.targetSlot;
            NSString *nameCopy = item.specializedName ?: item.fnName;
            dispatch_group_enter(psoGroup);
            id<MTL4CompilerTask> task = [eng->compiler newComputePipelineStateWithDescriptor:pd
                                                                         compilerTaskOptions:eng->lookupTaskOpts
                                                                           completionHandler:^(id<MTLComputePipelineState> pso, NSError *err) {
                {
                    std::lock_guard<std::mutex> lk(psoState->mtx);
                    if (pso != nil) {
                        *slot = pso;
                    } else {
                        psoState->anyFailed = true;
                        if (psoState->firstErr == nil) {
                            psoState->firstErr = err ?: [NSError errorWithDomain:@"UpcelloEngine" code:20
                                                                        userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Async PSO creation failed for '%@'.", nameCopy]}];
                        }
                    }
                }
                dispatch_group_leave(psoGroup);
            }];
            if (task != nil) {
                [psoTasks addObject:task];
            }
        }

        double psoElapsedMs = 0.0;
        if (!psoWaitGuard.active) {
            psoElapsedMs = (CFAbsoluteTimeGetCurrent() - psoStart) * 1000.0;
        }

        auto requireOffset = ^bool(NSString *name, uint64_t requiredBytes, uint64_t &outOff) {
            NSDictionary *m = tensorMap[name];
            if (!m) {
                copyErr(errorMessageOut, [NSString stringWithFormat:@"Missing required tensor '%@' in UPCM.", name]);
                return false;
            }
            const uint64_t off = [m[@"data_offset"] unsignedLongLongValue];
            if (!checkSpan(off, requiredBytes, eng->fileSize)) {
                copyErr(errorMessageOut, [NSString stringWithFormat:@"Tensor '%@' exceeds UPCM file bounds.", name]);
                return false;
            }
            outOff = off;
            return true;
        };

        const uint64_t blockCondBytes = static_cast<uint64_t>(eng->numBlocks) * eng->numBakedTimesteps * 7ull * kModelDim * sizeof(float);
        const uint64_t outCondBytes = static_cast<uint64_t>(eng->numBakedTimesteps) * 2ull * kModelDim * sizeof(float);
        const uint64_t inLayerWBytes = static_cast<uint64_t>(kModelDim) * 64ull * sizeof(uint16_t);
        const uint64_t inLayerBBytes = static_cast<uint64_t>(kModelDim) * sizeof(uint16_t);
        const uint64_t outLayerWBytes = 64ull * static_cast<uint64_t>(kModelDim) * sizeof(uint16_t);
        const uint64_t outLayerBBytes = 64ull * sizeof(uint16_t);
        const uint64_t ropeTableBytes = 64ull * 24ull * sizeof(float);

        if (!requireOffset(@"block_cond_table", blockCondBytes, eng->blockCondOffset) ||
            !requireOffset(@"out_cond_table", outCondBytes, eng->outCondOffset) ||
            !requireOffset(@"visual_embeddings.in_layer.weight", inLayerWBytes, eng->inLayerWeightOffset) ||
            !requireOffset(@"visual_embeddings.in_layer.bias", inLayerBBytes, eng->inLayerBiasOffset) ||
            !requireOffset(@"out_layer.out_layer.weight", outLayerWBytes, eng->outLayerWeightOffset) ||
            !requireOffset(@"out_layer.out_layer.bias", outLayerBBytes, eng->outLayerBiasOffset) ||
            !requireOffset(@"rope.cos_h", ropeTableBytes, eng->ropeCosHOffset) ||
            !requireOffset(@"rope.sin_h", ropeTableBytes, eng->ropeSinHOffset) ||
            !requireOffset(@"rope.cos_w", ropeTableBytes, eng->ropeCosWOffset) ||
            !requireOffset(@"rope.sin_w", ropeTableBytes, eng->ropeSinWOffset)) {
            return nullptr;
        }
        if ((eng->inLayerWeightOffset % 8ull) != 0ull || (eng->outLayerWeightOffset % 8ull) != 0ull) {
            copyErr(errorMessageOut, @"UPCM in_layer/out_layer weights must be at least 8-byte aligned for bfloat4 loads.");
            return nullptr;
        }

        // Bind all DiT blocks zero-copy (runs in parallel with async shader compilation!)
        eng->ditSharedMmapRange.include(eng->outCondOffset, outCondBytes);
        eng->ditSharedMmapRange.include(eng->inLayerWeightOffset, inLayerWBytes);
        eng->ditSharedMmapRange.include(eng->inLayerBiasOffset, inLayerBBytes);
        eng->ditSharedMmapRange.include(eng->outLayerWeightOffset, outLayerWBytes);
        eng->ditSharedMmapRange.include(eng->outLayerBiasOffset, outLayerBBytes);
        eng->ditSharedMmapRange.include(eng->ropeCosHOffset, ropeTableBytes);
        eng->ditSharedMmapRange.include(eng->ropeSinHOffset, ropeTableBytes);
        eng->ditSharedMmapRange.include(eng->ropeCosWOffset, ropeTableBytes);
        eng->ditSharedMmapRange.include(eng->ropeSinWOffset, ropeTableBytes);

        eng->weightAllocations = [NSMutableArray array];
        eng->vaeAuxAllocations = [NSMutableArray array];
        [eng->weightAllocations addObject:eng->mmapBuf];
        eng->blocks.resize(eng->numBlocks);
        eng->ditBlockMmapRanges.assign(eng->numBlocks, {});

        for (uint32_t i = 0; i < eng->numBlocks; ++i) {
            DiTBlockBinding &blk = eng->blocks[i];
            auto &blkRange = eng->ditBlockMmapRanges[i];
            if (!bindLinearWeight(eng, tensorMap,
                                  [NSString stringWithFormat:@"blk.%u.attn.qkv.weight", i],
                                  [NSString stringWithFormat:@"blk.%u.attn.qkv.bias", i],
                                  kModelDim, kQKVDim,
                                  blk.qkv, &blkRange, &error) ||
                !bindLinearWeight(eng, tensorMap,
                                  [NSString stringWithFormat:@"blk.%u.attn.out.weight", i],
                                  [NSString stringWithFormat:@"blk.%u.attn.out.bias", i],
                                  kModelDim, kModelDim,
                                  blk.attnOut, &blkRange, &error) ||
                !bindLinearWeight(eng, tensorMap,
                                  [NSString stringWithFormat:@"blk.%u.ff.in.weight", i],
                                  nil,
                                  kModelDim, kFFDim,
                                  blk.ffIn, &blkRange, &error) ||
                !bindLinearWeight(eng, tensorMap,
                                  [NSString stringWithFormat:@"blk.%u.ff.out.weight", i],
                                  nil,
                                  kFFDim, kModelDim,
                                  blk.ffOut, &blkRange, &error) ||
                !requireOffset([NSString stringWithFormat:@"blk.%u.attn.query_norm.weight", i], kHeadDim * sizeof(uint16_t), blk.qNormOffset) ||
                !requireOffset([NSString stringWithFormat:@"blk.%u.attn.key_norm.weight", i], kHeadDim * sizeof(uint16_t), blk.kNormOffset)) {
                if (error && errorMessageOut && errorMessageOut[0] == '\0') {
                    copyErr(errorMessageOut, error.localizedDescription);
                }
                return nullptr;
            }
            blkRange.include(blk.qNormOffset, kHeadDim * sizeof(uint16_t));
            blkRange.include(blk.kNormOffset, kHeadDim * sizeof(uint16_t));
        }

        // Phase 2 (D5/D2): Pre-invert SmoothQuant smooth_scale in FP64 -> FP32 at load time (~3.42 MiB for Studio)
        eng->invSmoothOffsets.assign(eng->numBlocks, {});
        {
            uint64_t invBytesNeeded = 0;
            for (uint32_t i = 0; i < eng->numBlocks; ++i) {
                const DiTBlockBinding &blk = eng->blocks[i];
                if (blk.qkv.dtype == 45u)     invBytesNeeded += static_cast<uint64_t>(blk.qkv.K) * sizeof(float);
                if (blk.attnOut.dtype == 45u) invBytesNeeded += static_cast<uint64_t>(blk.attnOut.K) * sizeof(float);
                if (blk.ffIn.dtype == 45u)    invBytesNeeded += static_cast<uint64_t>(blk.ffIn.K) * sizeof(float);
                if (blk.ffOut.dtype == 45u)   invBytesNeeded += static_cast<uint64_t>(blk.ffOut.K) * sizeof(float);
            }
            if (invBytesNeeded > 0) {
                const NSUInteger allocLen = alignUp(static_cast<NSUInteger>(invBytesNeeded), kPageAlign);
                eng->bufInvSmoothScales = [device newBufferWithLength:allocLen options:MTLResourceStorageModeShared];
                if (!eng->bufInvSmoothScales) {
                    copyErr(errorMessageOut, @"Failed allocating pre-inverted SmoothQuant scale buffer.");
                    return nullptr;
                }
                const uint8_t *mmapBytes = static_cast<const uint8_t *>(eng->mmapBuf.contents);
                uint8_t *dstBytes = static_cast<uint8_t *>(eng->bufInvSmoothScales.contents);
                uint64_t off = 0;
                auto fillInv = [&](const LinearWeightBinding &wb, uint64_t &outOff) {
                    if (wb.dtype != 45u || wb.smoothScaleOffset == 0) {
                        outOff = 0;
                        return;
                    }
                    outOff = off;
                    const float *src = reinterpret_cast<const float *>(mmapBytes + wb.smoothScaleOffset);
                    float *dst = reinterpret_cast<float *>(dstBytes + off);
                    for (uint32_t k = 0; k < wb.K; ++k) {
                        const double s = static_cast<double>(src[k]);
                        dst[k] = (s != 0.0) ? static_cast<float>(1.0 / s) : 0.0f;
                    }
                    off += static_cast<uint64_t>(wb.K) * sizeof(float);
                };
                for (uint32_t i = 0; i < eng->numBlocks; ++i) {
                    const DiTBlockBinding &blk = eng->blocks[i];
                    auto &io = eng->invSmoothOffsets[i];
                    fillInv(blk.qkv, io.qkv);
                    fillInv(blk.attnOut, io.attnOut);
                    fillInv(blk.ffIn, io.ffIn);
                    fillInv(blk.ffOut, io.ffOut);
                }
                [eng->weightAllocations addObject:eng->bufInvSmoothScales];
            }
        }

        // Allocate Unified Placement MTLHeap (512 MiB strip on 12 GB iOS / 768 MiB full-res default)
        MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
        hd.type = MTLHeapTypePlacement;
        hd.storageMode = MTLStorageModePrivate;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        hd.size = static_cast<NSUInteger>(eng->heapSizeBytes);
        eng->activationHeap = [device newHeapWithDescriptor:hd];
        if (!eng->activationHeap) {
            copyErr(errorMessageOut, @"Failed allocating unified placement MTLHeap.");
            return nullptr;
        }

        const MTLResourceOptions privOpts = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
        NSUInteger cursor = 0;
        auto placeBuf = [&](NSUInteger byteLen) -> id<MTLBuffer> {
            MTLSizeAndAlign sa = [device heapBufferSizeAndAlignWithLength:byteLen options:privOpts];
            NSUInteger align = std::max<NSUInteger>(kPageAlign, sa.align);
            cursor = alignUp(cursor, align);
            NSUInteger allocLen = alignUp(std::max<NSUInteger>(byteLen, sa.size), kPageAlign);
            if (cursor > eng->heapSizeBytes || allocLen > (eng->heapSizeBytes - cursor)) {
                return nil;
            }
            id<MTLBuffer> b = [eng->activationHeap newBufferWithLength:allocLen options:privOpts offset:cursor];
            cursor += allocLen;
            return b;
        };

        eng->bufXRes      = placeBuf(kSeqLen * kModelDim * sizeof(uint16_t));
        eng->bufHBF16     = placeBuf(kSeqLen * kFFStride * sizeof(uint16_t)); // 81.0 MiB (+1.0 MiB de-alias pad)
        eng->bufQ         = placeBuf(kNumHeads * kSeqLen * kHeadDim * sizeof(uint16_t));
        eng->bufK         = placeBuf(kNumHeads * kSeqLen * kHeadDim * sizeof(uint16_t));
        eng->bufV         = placeBuf(kNumHeads * kSeqLen * kHeadDim * sizeof(uint16_t));
        eng->bufOBF16     = placeBuf(kSeqLen * kModelDim * sizeof(uint16_t));
        eng->bufHI8       = placeBuf(kSeqLen * kFFStride * sizeof(int8_t));   // 40.5 MiB (+0.5 MiB de-alias pad)
        eng->bufActScale  = placeBuf(kSeqLen * sizeof(float));
        eng->bufDecInNHWC = placeBuf(128u * 128u * 16u * sizeof(uint16_t));

        if (!eng->bufXRes || !eng->bufHBF16 || !eng->bufQ || !eng->bufK || !eng->bufV ||
            !eng->bufOBF16 || !eng->bufHI8 || !eng->bufActScale || !eng->bufDecInNHWC) {
            copyErr(errorMessageOut, @"Failed sub-allocating DiT activation buffers inside placement heap.");
            return nullptr;
        }

        auto makePrivTensor2D = [&](id<MTLBuffer> buf, MTLTensorDataType dt, NSInteger d0, NSInteger d1, NSInteger stride1) -> id<MTLTensor> {
            MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
            td.dataType = dt;
            td.dimensions = makeExtents2D(d0, d1);
            td.strides = makeExtents2D(1, stride1);
            td.usage = MTLTensorUsageCompute;
            td.storageMode = MTLStorageModePrivate;
            td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
            return [buf newTensorWithDescriptor:td offset:0 error:&error];
        };

        eng->tenHBF16_2560  = makePrivTensor2D(eng->bufHBF16, MTLTensorDataTypeBFloat16, kModelDim, kSeqLen, kModelDim);
        eng->tenHBF16_7680  = makePrivTensor2D(eng->bufHBF16, MTLTensorDataTypeBFloat16, kQKVDim,   kSeqLen, kQKVDim);
        eng->tenHBF16_10240 = makePrivTensor2D(eng->bufHBF16, MTLTensorDataTypeBFloat16, kFFDim,    kSeqLen, kFFStride);
        eng->tenOBF16_2560  = makePrivTensor2D(eng->bufOBF16, MTLTensorDataTypeBFloat16, kModelDim, kSeqLen, kModelDim);
        eng->tenHI8_2560    = makePrivTensor2D(eng->bufHI8,   MTLTensorDataTypeInt8,     kModelDim, kSeqLen, kModelDim);
        eng->tenHI8_10240   = makePrivTensor2D(eng->bufHI8,   MTLTensorDataTypeInt8,     kFFDim,    kSeqLen, kFFStride);
        eng->tenQ           = makePrivTensor2D(eng->bufQ,     MTLTensorDataTypeFloat16,  kHeadDim,  kNumHeads * kSeqLen, kHeadDim);
        eng->tenK           = makePrivTensor2D(eng->bufK,     MTLTensorDataTypeFloat16,  kHeadDim,  kNumHeads * kSeqLen, kHeadDim);
        eng->tenV           = makePrivTensor2D(eng->bufV,     MTLTensorDataTypeBFloat16, kHeadDim,  kNumHeads * kSeqLen, kHeadDim);
        // Phase 2 zero-extra-heap tensor view aliasing bufHBF16[0..40.5 MiB) for D2 fused FF_In INT8 output
        eng->tenHI8_FF_10240 = makePrivTensor2D(eng->bufHBF16, MTLTensorDataTypeInt8,    kFFDim,    kSeqLen, kFFStride);
        // Phase 3B zero-extra-heap INT8 tensor views aliasing bufQ/bufK[0..10 MiB) (scales at +16 MiB)
        eng->tenQ_i8         = makePrivTensor2D(eng->bufQ,     MTLTensorDataTypeInt8,    kHeadDim,  kNumHeads * kSeqLen, kHeadDim);
        eng->tenK_i8         = makePrivTensor2D(eng->bufK,     MTLTensorDataTypeInt8,    kHeadDim,  kNumHeads * kSeqLen, kHeadDim);

        if (!eng->tenHBF16_2560 || !eng->tenHBF16_7680 || !eng->tenHBF16_10240 || !eng->tenOBF16_2560 ||
            !eng->tenHI8_2560 || !eng->tenHI8_10240 || !eng->tenQ || !eng->tenK || !eng->tenV ||
            !eng->tenHI8_FF_10240 || !eng->tenQ_i8 || !eng->tenK_i8) {
            copyErr(errorMessageOut, [NSString stringWithFormat:@"Activation MTLTensor bind failed: %@", error.localizedDescription]);
            return nullptr;
        }

        // Shared I/O staging & parameter tables
        const NSUInteger latentBytes = 16u * 128u * 128u * sizeof(float);
        const NSUInteger rgbBytes = 3u * 1024u * 1024u * sizeof(float);
        eng->bufZLqShared  = [device newBufferWithLength:latentBytes options:MTLResourceStorageModeShared];
        eng->bufPredShared = [device newBufferWithLength:latentBytes options:MTLResourceStorageModeShared];
        eng->bufZHrShared  = [device newBufferWithLength:latentBytes options:MTLResourceStorageModeShared];
        eng->bufRgbShared  = [device newBufferWithLength:rgbBytes options:MTLResourceStorageModeShared];
        eng->bufParams     = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        for (uint32_t s = 0; s < UpcelloMetal4EngineOpaque::kCBSlotCount; ++s) {
            eng->bufVAEParamsSlots[s] = [device newBufferWithLength:(512u * 1024u) options:MTLResourceStorageModeShared];
        }
        eng->bufDummy      = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        if (!eng->bufZLqShared || !eng->bufPredShared || !eng->bufZHrShared || !eng->bufRgbShared ||
            !eng->bufParams || !eng->bufVAEParamsSlots[0] || !eng->bufVAEParamsSlots[1] || !eng->bufDummy) {
            copyErr(errorMessageOut, @"Failed allocating Metal 4.1 shared staging/parameter buffers.");
            return nullptr;
        }
        std::memset(eng->bufParams.contents, 0, 4096);
        for (uint32_t s = 0; s < UpcelloMetal4EngineOpaque::kCBSlotCount; ++s) {
            std::memset(eng->bufVAEParamsSlots[s].contents, 0, 512u * 1024u);
        }
        std::memset(eng->bufDummy.contents, 0, 64);
        selectActiveCBSlot(eng, 0u);

        auto writeParam = ^(uint64_t slotOff, const void *src, size_t len) {
            std::memcpy(static_cast<uint8_t *>(eng->bufParams.contents) + slotOff, src, len);
        };
        const K1Params pK1BF16       = {kModelDim, 0u, kModelDim, kModelDim};
        const K1Params pK1SQ2560     = {kModelDim, 1u, kModelDim, kModelDim};
        const K1Params pK1SQ10240    = {kFFDim,    1u, kFFStride, kFFStride};
        const K2Params pK2QKV        = {kQKVDim,   kSeqLen, kQKVDim,   0u};
        const K2Params pK2AttnOut    = {kModelDim, kSeqLen, kModelDim, 0u};
        const K2Params pK2FFIn       = {kFFDim,    kSeqLen, kFFStride, 0u};
        const K2Params pK2FFOut      = {kModelDim, kSeqLen, kModelDim, 0u};
        const uint64_t ropeOffs[4]   = {eng->ropeCosHOffset, eng->ropeSinHOffset, eng->ropeCosWOffset, eng->ropeSinWOffset};
        writeParam(kSlotK1_BF16,       &pK1BF16,      sizeof(K1Params));
        writeParam(kSlotK1_SQ_2560,    &pK1SQ2560,    sizeof(K1Params));
        writeParam(kSlotK1_SQ_10240,   &pK1SQ10240,   sizeof(K1Params));
        writeParam(kSlotK2_QKV,        &pK2QKV,       sizeof(K2Params));
        writeParam(kSlotK2_AttnOut,    &pK2AttnOut,   sizeof(K2Params));
        writeParam(kSlotK2_FFIn,       &pK2FFIn,      sizeof(K2Params));
        writeParam(kSlotK2_FFOut,      &pK2FFOut,     sizeof(K2Params));
        writeParam(kSlotRopeOffs,      ropeOffs,      sizeof(ropeOffs));

        // Optional FLUX.1-schnell VAE weight & placement heap binding (runs in parallel with async shader compile!)
        if (wantVAE) {
            if (!initVAEWeightsAndHeap(eng, tensorMap, &error)) {
                copyErr(errorMessageOut, [NSString stringWithFormat:@"VAE init failed: %@", error.localizedDescription]);
                return nullptr;
            }
        }

        // Wait for all parallel async PSO compilations to finish before archive serialization & residency build
        if (psoWaitGuard.active) {
            psoWaitGuard.waitNow();
            psoElapsedMs = (CFAbsoluteTimeGetCurrent() - psoStart) * 1000.0;
        }
        if (psoState->anyFailed) {
            copyErr(errorMessageOut, [NSString stringWithFormat:@"Metal 4.1 PSO creation failed: %@", psoState->firstErr.localizedDescription]);
            return nullptr;
        }
        for (const PSOBatchItem &item : psoBatch) {
            if (*(item.targetSlot) == nil) {
                copyErr(errorMessageOut, [NSString stringWithFormat:@"Missing compiled Metal 4.1 PSO '%@'.", item.specializedName ?: item.fnName]);
                return nullptr;
            }
        }
        if (wantVAE) {
            eng->vaePSOs512Ready = eng->initialStrip512;
            eng->vaePSOs768Ready = !eng->initialStrip512;
        }
        if (wantTiling) {
            eng->hasTiling = true;
        }

        // Flush newly captured PSO binaries to disk MTL4Archive (backup-excluded per Guideline 2.23).
        // Record into `serializer` sequentially on a dedicated serializer-attached compiler after the
        // parallel compile has warmed Metal's shader cache (avoids concurrent MTL4PipelineDataSetSerializer
        // race in macOS 27.2 `MTLHashKey::getHashTools`), then flush atomically to disk.
        // If an existing archive missed any PSO (e.g., partial/stale driver cache), unlink it so the
        // next launch cleanly serializes a complete archive instead of cold-compiling forever.
        if (serializer != nil && archiveURL != nil && psoDescs.count > 0) {
            MTL4CompilerDescriptor *serCd = [[MTL4CompilerDescriptor alloc] init];
            serCd.label = @"UpcelloMetal4ArchiveSerializer";
            serCd.pipelineDataSetSerializer = serializer;
            NSError *serCompErr = nil;
            id<MTL4Compiler> serCompiler = [device newCompilerWithDescriptor:serCd error:&serCompErr];
            bool allCaptured = (serCompiler != nil);
            if (allCaptured) {
                for (MTL4ComputePipelineDescriptor *pd in psoDescs) {
                    NSError *capErr = nil;
                    id<MTLComputePipelineState> capPSO = [serCompiler newComputePipelineStateWithDescriptor:pd
                                                                                        compilerTaskOptions:nil
                                                                                                      error:&capErr];
                    if (capPSO == nil) {
                        allCaptured = false;
                        break;
                    }
                }
            }
            if (allCaptured) {
                NSURL *parentDir = [archiveURL URLByDeletingLastPathComponent];
                [[NSFileManager defaultManager] createDirectoryAtURL:parentDir withIntermediateDirectories:YES attributes:nil error:nil];
                [parentDir setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:nil];
                NSURL *tmpURL = [parentDir URLByAppendingPathComponent:[NSString stringWithFormat:@".%@.tmp-%u", archiveURL.lastPathComponent, arc4random()]];
                NSError *serErr = nil;
                if ([serializer serializeAsArchiveAndFlushToURL:tmpURL error:&serErr]) {
                    [[NSFileManager defaultManager] removeItemAtURL:archiveURL error:nil];
                    if ([[NSFileManager defaultManager] moveItemAtURL:tmpURL toURL:archiveURL error:nil]) {
                        [archiveURL setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:nil];
                    } else {
                        [[NSFileManager defaultManager] removeItemAtURL:tmpURL error:nil];
                    }
                } else {
                    [[NSFileManager defaultManager] removeItemAtURL:tmpURL error:nil];
                }
            }
        } else if (eng->loadedArchive != nil && eng->psoArchiveHadMiss && archiveURL != nil) {
            [[NSFileManager defaultManager] removeItemAtURL:archiveURL error:nil];
        }
        [psoDescs removeAllObjects];
        eng->psoArchiveHit = (eng->loadedArchive != nil && !eng->psoArchiveHadMiss);
        eng->psoCompileMilliseconds = psoElapsedMs;

        // Build Weight ResidencySet (DiT + VAE weights)
        MTLResidencySetDescriptor *wrd = [[MTLResidencySetDescriptor alloc] init];
        wrd.initialCapacity = eng->weightAllocations.count;
        eng->weightResidencySet = [device newResidencySetWithDescriptor:wrd error:&error];
        if (!eng->weightResidencySet) {
            copyErr(errorMessageOut, [NSString stringWithFormat:@"Weight residency set failed: %@", error.localizedDescription]);
            return nullptr;
        }
        std::vector<id<MTLAllocation>> rawWAllocs(eng->weightAllocations.count);
        for (NSUInteger idx = 0; idx < eng->weightAllocations.count; ++idx) {
            rawWAllocs[idx] = eng->weightAllocations[idx];
        }
        [eng->weightResidencySet addAllocations:rawWAllocs.data() count:rawWAllocs.size()];
        [eng->weightResidencySet commit];
        [eng->queue addResidencySet:eng->weightResidencySet];

        // Build Arena ResidencySet (Unified Heap + DiT views + VAE views + I/O staging)
        std::vector<id<MTLAllocation>> arenaList = {
            eng->activationHeap,
            eng->bufXRes, eng->bufHBF16, eng->bufQ, eng->bufK, eng->bufV,
            eng->bufOBF16, eng->bufHI8, eng->bufActScale, eng->bufDecInNHWC,
            eng->tenHBF16_2560, eng->tenHBF16_7680, eng->tenHBF16_10240, eng->tenOBF16_2560,
            eng->tenHI8_2560, eng->tenHI8_10240, eng->tenQ, eng->tenK, eng->tenV,
            eng->tenHI8_FF_10240, eng->tenQ_i8, eng->tenK_i8,
            eng->bufZLqShared, eng->bufPredShared, eng->bufZHrShared, eng->bufRgbShared,
            eng->bufParams, eng->bufVAEParamsSlots[0], eng->bufVAEParamsSlots[1], eng->bufDummy
        };
        for (id<MTLAllocation> a in eng->vaeAuxAllocations) {
            arenaList.push_back(a);
        }

        MTLResidencySetDescriptor *ard = [[MTLResidencySetDescriptor alloc] init];
        ard.initialCapacity = arenaList.size() + 8;
        eng->arenaResidencySet = [device newResidencySetWithDescriptor:ard error:&error];
        if (!eng->arenaResidencySet) {
            copyErr(errorMessageOut, [NSString stringWithFormat:@"Arena residency set failed: %@", error.localizedDescription]);
            return nullptr;
        }
        [eng->arenaResidencySet addAllocations:arenaList.data() count:arenaList.size()];
        [eng->arenaResidencySet commit];
        [eng->queue addResidencySet:eng->arenaResidencySet];
        eng->signpostLog = os_log_create("com.patricedery.upcello.engine", "Metal4");
        eng->upcmFd = fdGuard.release();
        dispatch_queue_attr_t prefetchAttr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0
        );
        eng->prefetchQueue = dispatch_queue_create("com.patricedery.upcello.upcm-prefetch", prefetchAttr);
        if (eng->vaeEncMmapRange.valid()) {
            prefetchMmapRangeOnceAsync(eng, 0u, eng->vaeEncMmapRange.start, eng->vaeEncMmapRange.end);
        }
        if (eng->ditSharedMmapRange.valid()) {
            prefetchMmapRangeOnceAsync(eng, 1u, eng->ditSharedMmapRange.start, eng->ditSharedMmapRange.end);
        }

        eng->totalInitMilliseconds = (CFAbsoluteTimeGetCurrent() - initStart) * 1000.0;
        return engOwner.release();
      } @catch (NSException *ex) {
        copyErr(errorMessageOut, [NSString stringWithFormat:@"Objective-C exception while initializing engine: %@ (%@)", ex.name, ex.reason]);
        return nullptr;
      } } catch (const std::exception &ex) {
        copyErr(errorMessageOut, [NSString stringWithFormat:@"C++ exception while initializing engine: %s", ex.what()]);
        return nullptr;
      } catch (...) {
        copyErr(errorMessageOut, @"Unknown C++ exception while initializing engine.");
        return nullptr;
      }
    }
}

void upcello_engine_destroy(UpcelloEngineRef engine) {
    if (!engine) return;
    @autoreleasepool {
        drainAllCBSlots(engine, nullptr);
        if (engine->prefetchCancelled) {
            engine->prefetchCancelled->store(true, std::memory_order_relaxed);
        }
        if (engine->prefetchQueue) {
            dispatch_sync(engine->prefetchQueue, ^{});
        }
        if (engine->upcmFd >= 0) {
            close(engine->upcmFd);
            engine->upcmFd = -1;
        }
        if (engine->queue && engine->weightResidencySet) {
            [engine->queue removeResidencySet:engine->weightResidencySet];
        }
        if (engine->queue && engine->arenaResidencySet) {
            [engine->queue removeResidencySet:engine->arenaResidencySet];
        }
        delete engine;
    }
}

uint32_t upcello_engine_tier_id(UpcelloEngineRef engine) {
    return engine ? engine->tierId : 0u;
}

uint32_t upcello_engine_num_blocks(UpcelloEngineRef engine) {
    return engine ? engine->numBlocks : 0u;
}

uint32_t upcello_engine_baked_timestep_count(UpcelloEngineRef engine) {
    return engine ? engine->numBakedTimesteps : 0u;
}

UpcelloEngineStats upcello_engine_get_stats(UpcelloEngineRef engine) {
    UpcelloEngineStats st{};
    if (!engine) return st;
    st.tierId = engine->tierId;
    st.numBlocks = engine->numBlocks;
    st.bakedTimestepCount = engine->numBakedTimesteps;
    st.heapSizeBytes = engine->heapSizeBytes;
    st.psoArchiveHit = engine->psoArchiveHit;
    st.psoCompileMilliseconds = engine->psoCompileMilliseconds;
    st.totalInitMilliseconds = engine->totalInitMilliseconds;
    return st;
}

void upcello_engine_set_profiling(UpcelloEngineRef engine, bool enabled) {
    if (!engine) return;
    engine->profilingEnabled = enabled;
    if (enabled) {
        ensureCounterHeap(engine);
    }
}

UpcelloKernelProfileReport upcello_engine_get_last_profile(UpcelloEngineRef engine) {
    UpcelloKernelProfileReport out{};
    if (!engine) return out;
    return engine->lastProfile;
}

void upcello_engine_set_command_buffer_overlap(UpcelloEngineRef engine, bool enabled) {
    if (!engine) return;
    engine->commandBufferOverlapEnabled.store(enabled, std::memory_order_relaxed);
}

bool upcello_engine_get_command_buffer_overlap(UpcelloEngineRef engine) {
    return engine ? engine->commandBufferOverlapEnabled.load(std::memory_order_relaxed) : false;
}

UpcelloEngineRunReport upcello_engine_run_dit_tile(
    UpcelloEngineRef engine,
    const float *zLqNCHW,
    float timestep,
    uint32_t bakedTimestepIndex,
    float *predOutNCHW,
    float *zHrOutNCHW,
    float *diagPatchOut,
    float *diagBlk0Out,
    float *diagBlk25Out,
    float *diagBlk49Out
) {
    UpcelloEngineRunReport report{};
    if (!engine || !zLqNCHW) {
        copyErr(report.errorMessage, @"Invalid engine handle or null zLqNCHW input.");
        return report;
    }
    if (engine->poisonedByTimeout) {
        copyErr(report.errorMessage, @"Metal 4.1 engine was retired after a GPU timeout; reload the model.");
        return report;
    }

    @autoreleasepool {
        ProfileSessionScope profileSession(engine, "DiT_Tile");
        NSString *tsErr = nil;
        uint32_t resolvedTimestepIndex = 0u;
        if (!resolveTimestepIndex(engine, timestep, bakedTimestepIndex, resolvedTimestepIndex, &tsErr)) {
            copyErr(report.errorMessage, tsErr);
            return report;
        }
        bakedTimestepIndex = resolvedTimestepIndex;

        report.tierId = engine->tierId;
        report.numBlocks = engine->numBlocks;
        report.heapSizeBytes = engine->heapSizeBytes;

        const size_t latentBytes = 16u * 128u * 128u * sizeof(float);
        if (zLqNCHW != static_cast<const float *>(engine->bufZLqShared.contents)) {
            std::memcpy(engine->bufZLqShared.contents, zLqNCHW, latentBytes);
        }

        const K5bParams flowParams = {timestep, 1.0f / kVAEScalingFactor};
        std::memcpy(static_cast<uint8_t *>(engine->bufParams.contents) + kSlotK5b_Flow, &flowParams, sizeof(K5bParams));

        const uint64_t mmapGPU = engine->mmapBuf.gpuAddress;
        const uint64_t dummyGPU = engine->bufDummy.gpuAddress;
        const uint64_t paramsGPU = engine->bufParams.gpuAddress;
        const uint32_t T = engine->numBakedTimesteps;
        id<MTLBuffer> decInTarget = engine->vaeBufDecIn ? engine->vaeBufDecIn : engine->bufDecInNHWC;

        auto blockCondSlotOffset = [&](uint32_t blkIdx, uint32_t slot) -> uint64_t {
            uint64_t elemIdx = ((static_cast<uint64_t>(blkIdx) * T + bakedTimestepIndex) * 7ull + slot) * kModelDim;
            return engine->blockCondOffset + elemIdx * sizeof(float);
        };
        auto outCondSlotOffset = [&](uint32_t slot) -> uint64_t {
            uint64_t elemIdx = (static_cast<uint64_t>(bakedTimestepIndex) * 2ull + slot) * kModelDim;
            return engine->outCondOffset + elemIdx * sizeof(float);
        };

        const uint64_t invSqBaseGPU = engine->bufInvSmoothScales ? engine->bufInvSmoothScales.gpuAddress : dummyGPU;

        auto encodeBlockSafe = [&](id<MTL4ComputeCommandEncoder> enc, uint32_t i, BarrierKind trailingBarrier) {
            const DiTBlockBinding &blk = engine->blocks[i];
            const auto &invOff = engine->invSmoothOffsets[i];
            const uint64_t k1QKVSlot = (blk.qkv.dtype == 45u) ? kSlotK1_SQ_2560 : kSlotK1_BF16;
            const uint64_t qkvInvSqGPU = (blk.qkv.dtype == 45u) ? (invSqBaseGPU + invOff.qkv) : dummyGPU;
            {
                ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_DIT_ADALN_QUANT, BarrierKind::Compute);
                [engine->argTable setAddress:engine->bufXRes.gpuAddress atIndex:0];
                [engine->argTable setAddress:(mmapGPU + blockCondSlotOffset(i, 0u)) atIndex:1];
                [engine->argTable setAddress:(mmapGPU + blockCondSlotOffset(i, 1u)) atIndex:2];
                [engine->argTable setAddress:qkvInvSqGPU atIndex:3];
                [engine->argTable setAddress:engine->bufOBF16.gpuAddress atIndex:4];
                [engine->argTable setAddress:engine->bufHI8.gpuAddress atIndex:5];
                [engine->argTable setAddress:engine->bufActScale.gpuAddress atIndex:6];
                [engine->argTable setAddress:(paramsGPU + k1QKVSlot) atIndex:7];
                [enc setComputePipelineState:engine->psoAdaLNQuant];
                [enc dispatchThreadgroups:MTLSizeMake(kSeqLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(160, 1, 1)];
            }

            // Phase 2C/3B/3C: Hybrid Apple11 (A3a INT8 SageAttention) vs Apple10 (FP16 QKV + 4-SG FlashAttn) & lossless BF16 Reference
            {
                ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_DIT_QKV_LINEAR, BarrierKind::Compute);
                if (blk.qkv.dtype == 45u) {
                    [engine->argTable setResource:engine->tenHI8_2560.gpuResourceID atBufferIndex:0];
                    [engine->argTable setResource:blk.qkv.weightTensor.gpuResourceID atBufferIndex:1];
                    [engine->argTable setResource:engine->tenV.gpuResourceID atBufferIndex:2];
                    [engine->argTable setAddress:engine->bufQ.gpuAddress atIndex:3];
                    [engine->argTable setAddress:engine->bufK.gpuAddress atIndex:4];
                    [engine->argTable setAddress:engine->bufActScale.gpuAddress atIndex:5];
                    [engine->argTable setAddress:(mmapGPU + blk.qkv.chScaleOffset) atIndex:6];
                    [engine->argTable setAddress:(mmapGPU + blk.qkv.biasOffset) atIndex:7];
                    [engine->argTable setAddress:(mmapGPU + blk.qNormOffset) atIndex:8];
                    [engine->argTable setAddress:(mmapGPU + blk.kNormOffset) atIndex:9];
                    [engine->argTable setAddress:mmapGPU atIndex:10];
                    [engine->argTable setAddress:(paramsGPU + kSlotRopeOffs) atIndex:11];
                    [enc setComputePipelineState:(engine->supportsApple11 ? engine->psoW8A8QKVFusedA3a : engine->psoW8A8QKVFused)];
                } else {
                    [engine->argTable setResource:engine->tenOBF16_2560.gpuResourceID atBufferIndex:0];
                    [engine->argTable setResource:blk.qkv.weightTensor.gpuResourceID atBufferIndex:1];
                    [engine->argTable setResource:engine->tenV.gpuResourceID atBufferIndex:2];
                    [engine->argTable setAddress:engine->bufQ.gpuAddress atIndex:3];
                    [engine->argTable setAddress:engine->bufK.gpuAddress atIndex:4];
                    [engine->argTable setAddress:(mmapGPU + blk.qkv.biasOffset) atIndex:5];
                    [engine->argTable setAddress:(mmapGPU + blk.qNormOffset) atIndex:6];
                    [engine->argTable setAddress:(mmapGPU + blk.kNormOffset) atIndex:7];
                    [engine->argTable setAddress:mmapGPU atIndex:8];
                    [engine->argTable setAddress:(paramsGPU + kSlotRopeOffs) atIndex:9];
                    [enc setComputePipelineState:engine->psoBF16QKVFused];
                }
                [enc dispatchThreadgroups:MTLSizeMake(kQKVDim / 128u, kSeqLen / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            {
                ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_DIT_FLASH_ATTN, BarrierKind::Compute);
                if (blk.qkv.dtype == 45u && engine->supportsApple11) {
                    [engine->argTable setResource:engine->tenQ_i8.gpuResourceID atBufferIndex:0];
                    [engine->argTable setResource:engine->tenK_i8.gpuResourceID atBufferIndex:1];
                    [engine->argTable setResource:engine->tenV.gpuResourceID atBufferIndex:2];
                    [engine->argTable setResource:engine->tenOBF16_2560.gpuResourceID atBufferIndex:3];
                    [engine->argTable setAddress:(engine->bufQ.gpuAddress + kQKScaleByteOffset) atIndex:4];
                    [engine->argTable setAddress:(engine->bufK.gpuAddress + kQKScaleByteOffset) atIndex:5];
                    [enc setComputePipelineState:engine->psoFlashAttnD128A3a];
                } else {
                    [engine->argTable setResource:engine->tenQ.gpuResourceID atBufferIndex:0];
                    [engine->argTable setResource:engine->tenK.gpuResourceID atBufferIndex:1];
                    [engine->argTable setResource:engine->tenV.gpuResourceID atBufferIndex:2];
                    [engine->argTable setResource:engine->tenOBF16_2560.gpuResourceID atBufferIndex:3];
                    [enc setComputePipelineState:engine->psoFlashAttnD128];
                }
                [enc dispatchThreadgroups:MTLSizeMake(kSeqLen / 64u, kNumHeads, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            if (blk.attnOut.dtype == 45u) {
                ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_DIT_ATTN_OUT_QUANT, BarrierKind::Compute);
                [engine->argTable setAddress:engine->bufOBF16.gpuAddress atIndex:0];
                [engine->argTable setAddress:(invSqBaseGPU + invOff.attnOut) atIndex:1];
                [engine->argTable setAddress:engine->bufHI8.gpuAddress atIndex:2];
                [engine->argTable setAddress:engine->bufActScale.gpuAddress atIndex:3];
                [enc setComputePipelineState:engine->psoQuantTokens2560];
                [enc dispatchThreadgroups:MTLSizeMake(kSeqLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(160, 1, 1)];
            }

            {
                ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_DIT_ATTN_OUT_LINEAR, BarrierKind::Compute);
                encodeMatmulProjection(
                    engine, enc, DiTProjKind::AttnOut, blk.attnOut,
                    engine->tenOBF16_2560, engine->tenHI8_2560,
                    engine->bufXRes, nil,
                    blockCondSlotOffset(i, 2u),
                    blockCondSlotOffset(i, 3u),
                    kSlotK2_AttnOut
                );
            }

            const uint64_t k1FFSlot = (blk.ffIn.dtype == 45u) ? kSlotK1_SQ_2560 : kSlotK1_BF16;
            const uint64_t ffInvSqGPU = (blk.ffIn.dtype == 45u) ? (invSqBaseGPU + invOff.ffIn) : dummyGPU;
            {
                ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_DIT_ADALN_QUANT, BarrierKind::Compute);
                [engine->argTable setAddress:engine->bufXRes.gpuAddress atIndex:0];
                [engine->argTable setAddress:(mmapGPU + blockCondSlotOffset(i, 4u)) atIndex:1];
                [engine->argTable setAddress:(mmapGPU + blockCondSlotOffset(i, 5u)) atIndex:2];
                [engine->argTable setAddress:ffInvSqGPU atIndex:3];
                [engine->argTable setAddress:engine->bufOBF16.gpuAddress atIndex:4];
                [engine->argTable setAddress:engine->bufHI8.gpuAddress atIndex:5];
                [engine->argTable setAddress:engine->bufActScale.gpuAddress atIndex:6];
                [engine->argTable setAddress:(paramsGPU + k1FFSlot) atIndex:7];
                [enc setComputePipelineState:engine->psoAdaLNQuant];
                [enc dispatchThreadgroups:MTLSizeMake(kSeqLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(160, 1, 1)];
            }

            if (blk.ffIn.dtype == 45u && blk.ffOut.dtype == 45u) {
                {
                    ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_DIT_FF_IN_W8_BF16, BarrierKind::Compute);
                    [engine->argTable setResource:engine->tenHI8_2560.gpuResourceID atBufferIndex:0];
                    [engine->argTable setResource:blk.ffIn.weightTensor.gpuResourceID atBufferIndex:1];
                    [engine->argTable setAddress:engine->bufHBF16.gpuAddress atIndex:2];
                    [engine->argTable setAddress:(engine->bufHBF16.gpuAddress + kFFActScaleGrpOffset) atIndex:3];
                    [engine->argTable setAddress:engine->bufActScale.gpuAddress atIndex:4];
                    [engine->argTable setAddress:(mmapGPU + blk.ffIn.chScaleOffset) atIndex:5];
                    [engine->argTable setAddress:(invSqBaseGPU + invOff.ffOut) atIndex:6];
                    [engine->argTable setAddress:(paramsGPU + kSlotK2_FFIn) atIndex:7];
                    if (engine->supportsApple11) {
                        [enc setComputePipelineState:engine->psoW8A8FFInG512];
                        [enc dispatchThreadgroups:MTLSizeMake((kFFDim / 512u) * (kSeqLen / 64u), 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
                    } else {
                        [enc setComputePipelineState:engine->psoW8A8FFInG256];
                        [enc dispatchThreadgroups:MTLSizeMake((kFFDim / 256u) * (kSeqLen / 64u), 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
                    }
                }
                {
                    ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_DIT_FF_OUT_W8_BF16, trailingBarrier);
                    [engine->argTable setResource:engine->tenHI8_FF_10240.gpuResourceID atBufferIndex:0];
                    [engine->argTable setResource:blk.ffOut.weightTensor.gpuResourceID atBufferIndex:1];
                    [engine->argTable setAddress:engine->bufXRes.gpuAddress atIndex:2];
                    [engine->argTable setAddress:(engine->bufHBF16.gpuAddress + kFFActScaleGrpOffset) atIndex:3];
                    [engine->argTable setAddress:(mmapGPU + blk.ffOut.chScaleOffset) atIndex:4];
                    [engine->argTable setAddress:(mmapGPU + blockCondSlotOffset(i, 6u)) atIndex:5];
                    [engine->argTable setAddress:(paramsGPU + kSlotK2_FFOut) atIndex:6];
                    if (engine->supportsApple11) {
                        [enc setComputePipelineState:engine->psoW8A8FFOutG512];
                        [enc dispatchThreadgroups:MTLSizeMake((kModelDim / 256u) * (kSeqLen / 64u), 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
                    } else {
                        [enc setComputePipelineState:engine->psoW8A8FFOutG256];
                        [enc dispatchThreadgroups:MTLSizeMake((kModelDim / 128u) * (kSeqLen / 32u), 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
                    }
                }
            } else {
                {
                    ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_DIT_FF_IN_W8_BF16, BarrierKind::Compute);
                    encodeMatmulProjection(
                        engine, enc, DiTProjKind::FFIn, blk.ffIn,
                        engine->tenOBF16_2560, engine->tenHI8_2560,
                        engine->bufHBF16, engine->tenHBF16_10240,
                        0, 0, kSlotK2_FFIn
                    );
                }

                if (blk.ffOut.dtype == 45u) {
                    ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_DIT_FF_OUT_QUANT, BarrierKind::Compute);
                    [engine->argTable setAddress:engine->bufHBF16.gpuAddress atIndex:0];
                    [engine->argTable setAddress:(invSqBaseGPU + invOff.ffOut) atIndex:1];
                    [engine->argTable setAddress:engine->bufHI8.gpuAddress atIndex:2];
                    [engine->argTable setAddress:engine->bufActScale.gpuAddress atIndex:3];
                    [engine->argTable setAddress:(paramsGPU + kSlotK1_SQ_10240) atIndex:4];
                    [enc setComputePipelineState:engine->psoQuantTokens];
                    [enc dispatchThreadgroups:MTLSizeMake(kSeqLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                {
                    ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_DIT_FF_OUT_W8_BF16, trailingBarrier);
                    encodeMatmulProjection(
                        engine, enc, DiTProjKind::FFOut, blk.ffOut,
                        engine->tenHBF16_10240, engine->tenHI8_10240,
                        engine->bufXRes, nil,
                        blockCondSlotOffset(i, 6u),
                        0,
                        kSlotK2_FFOut
                    );
                }
            }
        };

        const bool wantDiags = (diagPatchOut || diagBlk0Out || diagBlk25Out || diagBlk49Out);
        const bool needLocalDrain = !engine->deferStageDrain || wantDiags || (predOutNCHW != nullptr) || (zHrOutNCHW != nullptr);
        if (!engine->deferStageDrain) {
            engine->stageGpuMs[static_cast<size_t>(UpcelloMetal4EngineOpaque::CBStageKind::DiT)] = 0.0;
        }
        NSString *errText = nil;

        auto runChunk = [&](void (^encodeWork)(id<MTL4ComputeCommandEncoder>)) -> bool {
            return submitEngineCB(
                engine,
                !wantDiags,
                UpcelloMetal4EngineOpaque::CBStageKind::DiT,
                &errText,
                nil,
                encodeWork
            );
        };

        auto encodePatchify = ^(id<MTL4ComputeCommandEncoder> enc, BarrierKind trailingBarrier) {
            ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_DIT_PATCHIFY, trailingBarrier);
            [engine->argTable setAddress:engine->bufZLqShared.gpuAddress atIndex:0];
            [engine->argTable setAddress:(mmapGPU + engine->inLayerWeightOffset) atIndex:1];
            [engine->argTable setAddress:(mmapGPU + engine->inLayerBiasOffset) atIndex:2];
            [engine->argTable setAddress:engine->bufXRes.gpuAddress atIndex:3];
            [enc setComputePipelineState:engine->psoPatchify];
            [enc dispatchThreadgroups:MTLSizeMake(kModelDim / 64u, kSeqLen / 16u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        };

        auto encodeFinalOut = ^(id<MTL4ComputeCommandEncoder> enc) {
            ScopedGpuProfile _prof(engine, enc, UPCELLO_PROF_DIT_FINAL_OUT, BarrierKind::None);
            [engine->argTable setAddress:engine->bufXRes.gpuAddress atIndex:0];
            [engine->argTable setAddress:(mmapGPU + outCondSlotOffset(0u)) atIndex:1];
            [engine->argTable setAddress:(mmapGPU + outCondSlotOffset(1u)) atIndex:2];
            [engine->argTable setAddress:dummyGPU atIndex:3];
            [engine->argTable setAddress:engine->bufOBF16.gpuAddress atIndex:4];
            [engine->argTable setAddress:engine->bufHI8.gpuAddress atIndex:5];
            [engine->argTable setAddress:engine->bufActScale.gpuAddress atIndex:6];
            [engine->argTable setAddress:(paramsGPU + kSlotK1_BF16) atIndex:7];
            [enc setComputePipelineState:engine->psoAdaLNQuant];
            [enc dispatchThreadgroups:MTLSizeMake(kSeqLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(160, 1, 1)];
            encodeComputeBarrier(enc);

            [engine->argTable setAddress:engine->bufOBF16.gpuAddress atIndex:0];
            [engine->argTable setAddress:(mmapGPU + engine->outLayerWeightOffset) atIndex:1];
            [engine->argTable setAddress:(mmapGPU + engine->outLayerBiasOffset) atIndex:2];
            [engine->argTable setAddress:engine->bufZLqShared.gpuAddress atIndex:3];
            [engine->argTable setAddress:engine->bufPredShared.gpuAddress atIndex:4];
            [engine->argTable setAddress:engine->bufZHrShared.gpuAddress atIndex:5];
            [engine->argTable setAddress:decInTarget.gpuAddress atIndex:6];
            [engine->argTable setAddress:(paramsGPU + kSlotK5b_Flow) atIndex:7];
            [enc setComputePipelineState:engine->psoOutUnpatchFlow];
            [enc dispatchThreadgroups:MTLSizeMake(kSeqLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };

        if (wantDiags) {
            if (!runChunk(^(id<MTL4ComputeCommandEncoder> enc) {
                encodePatchify(enc, BarrierKind::None);
            })) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"Patchify CB failed: %@", errText]);
                return report;
            }
            if (!snapshotXResToFloat(engine, diagPatchOut, &errText)) {
                copyErr(report.errorMessage, errText);
                return report;
            }
            std::vector<uint32_t> splits;
            if (diagBlk0Out) splits.push_back(0u);
            if (diagBlk25Out && engine->numBlocks > 25u) splits.push_back(25u);
            if (diagBlk49Out && engine->numBlocks > 0u) splits.push_back(engine->numBlocks - 1u);
            if (splits.empty() || splits.back() != engine->numBlocks - 1u) {
                splits.push_back(engine->numBlocks - 1u);
            }
            uint32_t startBlk = 0u;
            for (uint32_t endBlk : splits) {
                while (startBlk <= endBlk) {
                    const uint32_t sB = startBlk;
                    const uint32_t eB = std::min(endBlk, startBlk + 15u);
                    if (!runChunk(^(id<MTL4ComputeCommandEncoder> enc) {
                        for (uint32_t b = sB; b <= eB; ++b) {
                            encodeBlockSafe(enc, b, (b < eB) ? BarrierKind::Compute : BarrierKind::None);
                        }
                    })) {
                        copyErr(report.errorMessage, [NSString stringWithFormat:@"DiT blocks %u..%u failed: %@", sB, eB, errText]);
                        return report;
                    }
                    startBlk = eB + 1u;
                }
                if (endBlk == 0u && diagBlk0Out) {
                    if (!snapshotXResToFloat(engine, diagBlk0Out, &errText)) { copyErr(report.errorMessage, errText); return report; }
                }
                if (endBlk == 25u && diagBlk25Out) {
                    if (!snapshotXResToFloat(engine, diagBlk25Out, &errText)) { copyErr(report.errorMessage, errText); return report; }
                }
                if (endBlk == engine->numBlocks - 1u && diagBlk49Out) {
                    if (!snapshotXResToFloat(engine, diagBlk49Out, &errText)) { copyErr(report.errorMessage, errText); return report; }
                }
            }
            if (!runChunk(encodeFinalOut)) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"Final out CB failed: %@", errText]);
                return report;
            }
        } else {
            // Production watchdog-safe chunking: 4 CBs (blocks 0..12, 13..25, 26..38, 39..49 + out)
            // R6: First-pass sliding-window F_RDADVISE prefetches each upcoming DiT chunk (and VAE Dec
            // on the final chunk) once per model load into UBC while the GPU executes the current chunk,
            // with zero phys_footprint growth and zero warm-tile syscall overhead.
            const uint32_t chunkSize = 13u;
            uint32_t sB = 0u;
            uint32_t chunkIdx = 0u;
            while (sB < engine->numBlocks) {
                const uint32_t eB = std::min(engine->numBlocks - 1u, sB + chunkSize - 1u);
                const bool isFirst = (sB == 0u);
                const bool isLast = (eB == engine->numBlocks - 1u);
                if (isFirst) {
                    prefetchDiTBlockRangeOnceAsync(engine, 0u, sB, eB, bakedTimestepIndex);
                }
                if (!isLast) {
                    const uint32_t nextSB = eB + 1u;
                    const uint32_t nextEB = std::min(engine->numBlocks - 1u, nextSB + chunkSize - 1u);
                    prefetchDiTBlockRangeOnceAsync(engine, chunkIdx + 1u, nextSB, nextEB, bakedTimestepIndex);
                } else if (engine->vaeDecMmapRange.valid()) {
                    prefetchMmapRangeOnceAsync(engine, 2u, engine->vaeDecMmapRange.start, engine->vaeDecMmapRange.end);
                }
                if (!runChunk(^(id<MTL4ComputeCommandEncoder> enc) {
                    if (isFirst) encodePatchify(enc, BarrierKind::Compute);
                    for (uint32_t b = sB; b <= eB; ++b) {
                        const BarrierKind tail = (b < eB || isLast) ? BarrierKind::Compute : BarrierKind::None;
                        encodeBlockSafe(enc, b, tail);
                    }
                    if (isLast) encodeFinalOut(enc);
                })) {
                    copyErr(report.errorMessage, [NSString stringWithFormat:@"DiT chunk %u..%u failed: %@", sB, eB, errText]);
                    return report;
                }
                sB = eB + 1u;
                chunkIdx += 1u;
            }
        }

        if (needLocalDrain) {
            if (!drainAllCBSlots(engine, &errText)) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"DiT drain failed: %@", errText]);
                return report;
            }
        }

        if (predOutNCHW) {
            std::memcpy(predOutNCHW, engine->bufPredShared.contents, latentBytes);
        }
        if (zHrOutNCHW) {
            std::memcpy(zHrOutNCHW, engine->bufZHrShared.contents, latentBytes);
        }

        const double totalDitMs = engine->stageGpuMs[static_cast<size_t>(UpcelloMetal4EngineOpaque::CBStageKind::DiT)];
        report.succeeded = true;
        report.ditGpuMilliseconds = totalDitMs;
        report.totalGpuMilliseconds = totalDitMs;
        return report;
    }
}

#else /* TARGET_OS_SIMULATOR */

#include <cstdio>

UpcelloEngineRef upcello_engine_create(
    const char * /* upcmFilePathUTF8 */,
    const char * /* ditMslSourceUTF8 */,
    const char * /* vaeMslSourceUTF8 */,
    const char * /* tilingMslSourceUTF8 */,
    const char * /* psoArchivePathUTF8 */,
    uint64_t /* activationHeapMiB */,
    char errorMessageOut[512]
) {
    if (errorMessageOut != nullptr) {
        std::snprintf(
            errorMessageOut,
            512,
            "Metal 4.1 Apple10 GPU hardware is unavailable in the iOS Simulator."
        );
    }
    return nullptr;
}

UpcelloEngineRef upcello_engine_create_with_metallib(
    const char * /* upcmFilePathUTF8 */,
    const char * /* metallibPathUTF8 */,
    const char * /* ditMslSourceUTF8 */,
    const char * /* vaeMslSourceUTF8 */,
    const char * /* tilingMslSourceUTF8 */,
    const char * /* psoArchivePathUTF8 */,
    uint64_t /* activationHeapMiB */,
    char errorMessageOut[512]
) {
    if (errorMessageOut != nullptr) {
        std::snprintf(
            errorMessageOut,
            512,
            "Metal 4.1 Apple10 GPU hardware is unavailable in the iOS Simulator."
        );
    }
    return nullptr;
}

void upcello_engine_destroy(UpcelloEngineRef /* engine */) {}
uint32_t upcello_engine_tier_id(UpcelloEngineRef /* engine */) { return 0; }
uint32_t upcello_engine_num_blocks(UpcelloEngineRef /* engine */) { return 0; }
uint32_t upcello_engine_baked_timestep_count(UpcelloEngineRef /* engine */) { return 0; }

UpcelloEngineStats upcello_engine_get_stats(UpcelloEngineRef /* engine */) {
    UpcelloEngineStats stats{};
    return stats;
}

void upcello_engine_set_profiling(UpcelloEngineRef /* engine */, bool /* enabled */) {}

UpcelloKernelProfileReport upcello_engine_get_last_profile(UpcelloEngineRef /* engine */) {
    UpcelloKernelProfileReport report{};
    return report;
}

void upcello_engine_set_command_buffer_overlap(UpcelloEngineRef /* engine */, bool /* enabled */) {}
bool upcello_engine_get_command_buffer_overlap(UpcelloEngineRef /* engine */) { return false; }

UpcelloEngineRunReport upcello_engine_run_dit_tile(
    UpcelloEngineRef /* engine */,
    const float * /* zLqNCHW */,
    float /* timestep */,
    uint32_t /* bakedTimestepIndex */,
    float * /* predOutNCHW */,
    float * /* zHrOutNCHW */,
    float * /* diagPatchOut */,
    float * /* diagBlk0Out */,
    float * /* diagBlk25Out */,
    float * /* diagBlk49Out */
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
