#import "UpcelloMetal4EngineInternal.h"

#import <CoreFoundation/CoreFoundation.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace upcello;

namespace upcello {

id<MTLComputePipelineState> compileCachedPSO(
    UpcelloMetal4EngineOpaque *eng,
    __strong id<MTLLibrary> &lazyLib,
    const char *mslSourceUTF8,
    NSString *fnName,
    NSUInteger reqThreads,
    NSError **outError
) {
    if (lazyLib == nil) {
        MTLCompileOptions *co = [[MTLCompileOptions alloc] init];
        co.languageVersion = MTLLanguageVersion4_1;
        lazyLib = [eng->device newLibraryWithSource:@(mslSourceUTF8) options:co error:outError];
        if (!lazyLib) return nil;
    }

    MTL4LibraryFunctionDescriptor *fn = [[MTL4LibraryFunctionDescriptor alloc] init];
    fn.library = lazyLib;
    fn.name = fnName;
    MTL4ComputePipelineDescriptor *pd = [[MTL4ComputePipelineDescriptor alloc] init];
    pd.computeFunctionDescriptor = fn;
    if (reqThreads > 0) {
        pd.requiredThreadsPerThreadgroup = MTLSizeMake(reqThreads, 1, 1);
    }

    // 1. Fast warm path: load directly from MTL4Archive when present on disk
    if (eng->loadedArchive != nil) {
        NSError *archErr = nil;
        id<MTLComputePipelineState> cached = [eng->loadedArchive newComputePipelineStateWithDescriptor:pd error:&archErr];
        if (cached != nil) {
            return cached;
        }
        eng->psoArchiveHadMiss = true;
    } else {
        eng->psoArchiveHadMiss = true;
    }

    // 2. Fallback / cold path: compile via MTL4Compiler (with lookupArchives if archive existed)
    return [eng->compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:eng->lookupTaskOpts error:outError];
}

} // namespace upcello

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
    LinearWeightBinding &outBinding,
    NSError **outError
) {
    NSDictionary *meta = tensorMap[weightName];
    if (!meta) {
        if (outError) {
            *outError = [NSError errorWithDomain:@"UpcelloEngine" code:1
                                        userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Missing weight tensor '%@' in UPCM manifest.", weightName]}];
        }
        return false;
    }

    const uint32_t dtype = [meta[@"dtype"] unsignedIntValue];
    NSArray<NSNumber *> *shape = meta[@"shape"]; // [K, N]
    const uint32_t K = shape[0].unsignedIntValue;
    const uint32_t N = shape[1].unsignedIntValue;
    const uint64_t dataOff = [meta[@"data_offset"] unsignedLongLongValue];
    const uint64_t fineOff = [meta[@"fine_scale_offset"] unsignedLongLongValue];

    outBinding.dtype = dtype;
    outBinding.K = K;
    outBinding.N = N;
    outBinding.chScaleOffset = fineOff;
    outBinding.smoothScaleOffset = 0;
    outBinding.biasOffset = 0;
    outBinding.hasBias = false;
    outBinding.sliceOwnerBuf = nil;

    if (biasName != nil) {
        NSDictionary *bMeta = tensorMap[biasName];
        if (!bMeta) {
            if (outError) {
                *outError = [NSError errorWithDomain:@"UpcelloEngine" code:2
                                            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Missing bias tensor '%@'.", biasName]}];
            }
            return false;
        }
        outBinding.biasOffset = [bMeta[@"data_offset"] unsignedLongLongValue];
        outBinding.hasBias = true;
    }

    if (dtype == 45u) {
        NSString *sqName = [weightName stringByAppendingString:@".smooth_scale"];
        NSDictionary *sqMeta = tensorMap[sqName];
        if (!sqMeta) {
            if (outError) {
                *outError = [NSError errorWithDomain:@"UpcelloEngine" code:3
                                            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Missing SmoothQuant tensor '%@'.", sqName]}];
            }
            return false;
        }
        outBinding.smoothScaleOffset = [sqMeta[@"data_offset"] unsignedLongLongValue];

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

    if (dtype == 143u) {
        // Single-plane INT4 (FWHT-128 W4A8): exact K*N/2 page-aligned zero-copy slice at offset == 0
        if ((dataOff % kPageAlign) != 0) {
            if (outError) {
                *outError = [NSError errorWithDomain:@"UpcelloEngine" code:4
                                            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"INT4 weight '%@' data_offset not 16 KiB aligned.", weightName]}];
            }
            return false;
        }
        const uint8_t *basePtr = static_cast<const uint8_t *>(eng->mmapBuf.contents);
        const NSUInteger rawTensorBytes = (static_cast<NSUInteger>(K) * static_cast<NSUInteger>(N)) / 2u;
        const NSUInteger subLen = alignUp(rawTensorBytes, kPageAlign);
        id<MTLBuffer> ownerRef = eng->mmapBuf;
        id<MTLBuffer> sliceBuf = [eng->device newBufferWithBytesNoCopy:const_cast<uint8_t *>(basePtr + dataOff)
                                                                length:subLen
                                                               options:MTLResourceStorageModeShared
                                                           deallocator:^(void *ptr, NSUInteger len) {
                                                               (void)ptr; (void)len; (void)ownerRef;
                                                           }];
        if (!sliceBuf) {
            if (outError) {
                *outError = [NSError errorWithDomain:@"UpcelloEngine" code:5
                                            userInfo:@{NSLocalizedDescriptionKey: @"Failed creating zero-copy INT4 slice buffer."}];
            }
            return false;
        }
        MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
        td.dataType = MTLTensorDataTypeInt4;
        td.dimensions = makeExtents2D(K, N);
        td.strides = makeExtents2D(1, K);
        td.usage = MTLTensorUsageCompute;
        td.storageMode = MTLStorageModeShared;
        id<MTLTensor> tensor = [sliceBuf newTensorWithDescriptor:td offset:0 error:outError];
        if (!tensor) return false;
        outBinding.sliceOwnerBuf = sliceBuf;
        outBinding.weightTensor = tensor;
        [eng->weightAllocations addObject:sliceBuf];
        [eng->weightAllocations addObject:tensor];
        return true;
    }

    if (dtype == 121u) {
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

inline void encodeMatmulProjection(
    UpcelloMetal4EngineOpaque *eng,
    id<MTL4ComputeCommandEncoder> enc,
    const LinearWeightBinding &wb,
    id<MTLTensor> actBF16,
    id<MTLTensor> actI8,
    id<MTLBuffer> outBuf,
    uint64_t gateOffset,
    uint64_t xattnBiasOffset,
    uint64_t k2ParamSlot
) {
    const uint64_t mmapGPU = eng->mmapBuf.gpuAddress;
    const uint64_t dummyGPU = eng->bufDummy.gpuAddress;
    const uint64_t biasGPU = wb.hasBias ? (mmapGPU + wb.biasOffset) : dummyGPU;
    const uint64_t gateGPU = (gateOffset != 0) ? (mmapGPU + gateOffset) : dummyGPU;
    const uint64_t xattnGPU = (xattnBiasOffset != 0) ? (mmapGPU + xattnBiasOffset) : dummyGPU;

    if (wb.dtype == 45u) {
        [eng->argTable setResource:actI8.gpuResourceID atBufferIndex:0];
        [eng->argTable setResource:wb.weightTensor.gpuResourceID atBufferIndex:1];
        [eng->argTable setAddress:outBuf.gpuAddress atIndex:2];
        [eng->argTable setAddress:eng->bufActScale.gpuAddress atIndex:3];
        [eng->argTable setAddress:(mmapGPU + wb.chScaleOffset) atIndex:4];
        [eng->argTable setAddress:biasGPU atIndex:5];
        [eng->argTable setAddress:gateGPU atIndex:6];
        [eng->argTable setAddress:xattnGPU atIndex:7];
        [eng->argTable setAddress:(eng->bufParams.gpuAddress + k2ParamSlot) atIndex:8];
        [enc setComputePipelineState:eng->psoMatmulW8A8];
    } else if (wb.dtype == 143u) {
        [eng->argTable setResource:actI8.gpuResourceID atBufferIndex:0];
        [eng->argTable setResource:wb.weightTensor.gpuResourceID atBufferIndex:1];
        [eng->argTable setAddress:outBuf.gpuAddress atIndex:2];
        [eng->argTable setAddress:eng->bufActScale.gpuAddress atIndex:3];
        [eng->argTable setAddress:(mmapGPU + wb.chScaleOffset) atIndex:4];
        [eng->argTable setAddress:biasGPU atIndex:5];
        [eng->argTable setAddress:gateGPU atIndex:6];
        [eng->argTable setAddress:xattnGPU atIndex:7];
        [eng->argTable setAddress:(eng->bufParams.gpuAddress + k2ParamSlot) atIndex:8];
        [enc setComputePipelineState:eng->psoMatmulW4A8];
    } else {
        [eng->argTable setResource:actBF16.gpuResourceID atBufferIndex:0];
        [eng->argTable setResource:wb.weightTensor.gpuResourceID atBufferIndex:1];
        [eng->argTable setAddress:outBuf.gpuAddress atIndex:2];
        [eng->argTable setAddress:biasGPU atIndex:3];
        [eng->argTable setAddress:gateGPU atIndex:4];
        [eng->argTable setAddress:xattnGPU atIndex:5];
        [eng->argTable setAddress:(eng->bufParams.gpuAddress + k2ParamSlot) atIndex:6];
        [enc setComputePipelineState:eng->psoMatmulBF16];
    }
    [enc setArgumentTable:eng->argTable];
    [enc dispatchThreadgroups:MTLSizeMake(wb.N / 64u, kSeqLen / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

bool snapshotXResToFloat(UpcelloMetal4EngineOpaque *eng, float *dstFloat, NSString **outErr) {
    if (!dstFloat) return true;
    const NSUInteger diagBytes = static_cast<NSUInteger>(kSeqLen * kModelDim * sizeof(uint16_t));
    if (!eng->bufDiagShared || eng->bufDiagShared.length < diagBytes) {
        eng->bufDiagShared = [eng->device newBufferWithLength:diagBytes options:MTLResourceStorageModeShared];
        if (!eng->bufDiagShared) {
            if (outErr) *outErr = @"Failed allocating diagnostic readback buffer.";
            return false;
        }
        [eng->arenaResidencySet addAllocation:eng->bufDiagShared];
        [eng->arenaResidencySet commit];
    }

    [eng->allocator reset];
    [eng->cmdBuf beginCommandBufferWithAllocator:eng->allocator];
    [eng->cmdBuf useResidencySet:eng->arenaResidencySet];
    id<MTL4ComputeCommandEncoder> enc = [eng->cmdBuf computeCommandEncoder];
    [enc copyFromBuffer:eng->bufXRes
           sourceOffset:0
               toBuffer:eng->bufDiagShared
      destinationOffset:0
                   size:diagBytes];
    [enc endEncoding];
    [eng->cmdBuf endCommandBuffer];

    if (!commitAndWaitSync(eng->queue, eng->cmdBuf, nullptr, outErr)) {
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
    @autoreleasepool {
        const double initStart = CFAbsoluteTimeGetCurrent();
        if (errorMessageOut) errorMessageOut[0] = '\0';
        if (!upcmFilePathUTF8 || !ditMslSourceUTF8) {
            copyErr(errorMessageOut, @"Missing UPCM path or DiT MSL 4.1 source.");
            return nullptr;
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || ![device supportsFamily:MTLGPUFamilyApple10] || ![device supportsFamily:MTLGPUFamilyMetal4]) {
            copyErr(errorMessageOut, @"Apple10 + Metal 4 device required.");
            return nullptr;
        }

        int fd = open(upcmFilePathUTF8, O_RDONLY);
        if (fd < 0) {
            copyErr(errorMessageOut, [NSString stringWithFormat:@"Failed to open UPCM file: %s", upcmFilePathUTF8]);
            return nullptr;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(UPCMFileHeader))) {
            close(fd);
            copyErr(errorMessageOut, @"UPCM file shorter than 64-byte header.");
            return nullptr;
        }
        const size_t fileSize = static_cast<size_t>(st.st_size);
        const size_t pageAlignedSize = alignUp(fileSize, kPageAlign);
        void *mapped = mmap(nullptr, pageAlignedSize, PROT_READ, MAP_PRIVATE | MAP_FILE, fd, 0);
        close(fd);
        if (mapped == MAP_FAILED) {
            copyErr(errorMessageOut, @"mmap() failed on UPCM file.");
            return nullptr;
        }

        const uint8_t *bytes = static_cast<const uint8_t *>(mapped);
        UPCMFileHeader header{};
        std::memcpy(&header, bytes, sizeof(header));
        const char expectedMagic[8] = {'U', 'P', 'C', 'M', '\0', '\0', '\0', '\x01'};
        if (std::memcmp(header.magic, expectedMagic, 8) != 0 || header.formatVersion != 1 || header.totalFileBytes != fileSize) {
            munmap(mapped, pageAlignedSize);
            copyErr(errorMessageOut, @"Invalid UPCM v1 header or file size mismatch.");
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

        UpcelloMetal4EngineOpaque *eng = new UpcelloMetal4EngineOpaque();
        eng->device = device;
        eng->mmapBuf = mmapBuf;
        eng->fileSize = fileSize;
        eng->tierId = header.tierId;
        eng->numBlocks = [manifest[@"num_blocks"] unsignedIntValue];
        NSArray<NSNumber *> *tsArr = manifest[@"baked_timesteps"];
        eng->numBakedTimesteps = static_cast<uint32_t>(tsArr.count);
        eng->bakedTimesteps.reserve(tsArr.count);
        for (NSNumber *n in tsArr) {
            eng->bakedTimesteps.push_back(n.floatValue);
        }

        eng->queue = [device newMTL4CommandQueueWithDescriptor:[[MTL4CommandQueueDescriptor alloc] init] error:&error];
        eng->allocator = [device newCommandAllocatorWithDescriptor:[[MTL4CommandAllocatorDescriptor alloc] init] error:&error];
        eng->cmdBuf = [device newCommandBuffer];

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
        if (serializer != nil) {
            cd.pipelineDataSetSerializer = serializer;
        }
        eng->compiler = [device newCompilerWithDescriptor:cd error:&error];
        MTL4ArgumentTableDescriptor *ad = [[MTL4ArgumentTableDescriptor alloc] init];
        ad.maxBufferBindCount = 12;
        ad.initializeBindings = YES;
        eng->argTable = [device newArgumentTableWithDescriptor:ad error:&error];
        if (!eng->queue || !eng->allocator || !eng->cmdBuf || !eng->compiler || !eng->argTable) {
            copyErr(errorMessageOut, [NSString stringWithFormat:@"Metal 4.1 queue/compiler init failed: %@", error.localizedDescription]);
            delete eng;
            return nullptr;
        }

        // Compile DiT PSOs (with MTL4Archive fast lookup!)
        const double psoStart = CFAbsoluteTimeGetCurrent();
        __strong id<MTLLibrary> ditLib = nil;
        auto makePSO = [&](NSString *fnName, NSUInteger reqThreads, NSError **outErr) -> id<MTLComputePipelineState> {
            return compileCachedPSO(eng, ditLib, ditMslSourceUTF8, fnName, reqThreads, outErr);
        };

        eng->psoPatchify       = makePSO(@"dit_patchify_in_layer", 0, &error);
        eng->psoAdaLNQuant     = makePSO(@"dit_adaln_quant", 0, &error);
        eng->psoQuantTokens    = makePSO(@"dit_quantize_tokens", 0, &error);
        eng->psoMatmulW8A8     = makePSO(@"dit_matmul_w8a8", 128, &error);
        eng->psoMatmulW4A8     = makePSO(@"dit_matmul_w4a8", 128, &error);
        eng->psoMatmulBF16     = makePSO(@"dit_matmul_bf16", 128, &error);
        eng->psoQKRopeSplit    = makePSO(@"dit_qk_rmsnorm_rope_split", 0, &error);
        eng->psoFlashAttnD128  = makePSO(@"dit_flash_attention_d128", 128, &error);
        eng->psoOutUnpatchFlow = makePSO(@"dit_out_unpatchify_flow", 0, &error);

        if (!eng->psoPatchify || !eng->psoAdaLNQuant || !eng->psoQuantTokens ||
            !eng->psoMatmulW8A8 || !eng->psoMatmulW4A8 || !eng->psoMatmulBF16 ||
            !eng->psoQKRopeSplit || !eng->psoFlashAttnD128 || !eng->psoOutUnpatchFlow) {
            copyErr(errorMessageOut, [NSString stringWithFormat:@"DiT PSO creation failed: %@", error.localizedDescription]);
            delete eng;
            return nullptr;
        }
        double psoElapsedMs = (CFAbsoluteTimeGetCurrent() - psoStart) * 1000.0;

        // Index manifest tensors
        NSMutableDictionary<NSString *, NSDictionary *> *tensorMap = [NSMutableDictionary dictionary];
        for (NSDictionary *entry in manifest[@"tensors"]) {
            NSString *name = entry[@"name"];
            if (name) tensorMap[name] = entry;
        }

        auto requireOffset = ^bool(NSString *name, uint64_t &outOff) {
            NSDictionary *m = tensorMap[name];
            if (!m) {
                copyErr(errorMessageOut, [NSString stringWithFormat:@"Missing required tensor '%@' in UPCM.", name]);
                return false;
            }
            outOff = [m[@"data_offset"] unsignedLongLongValue];
            return true;
        };

        if (!requireOffset(@"block_cond_table", eng->blockCondOffset) ||
            !requireOffset(@"out_cond_table", eng->outCondOffset) ||
            !requireOffset(@"visual_embeddings.in_layer.weight", eng->inLayerWeightOffset) ||
            !requireOffset(@"visual_embeddings.in_layer.bias", eng->inLayerBiasOffset) ||
            !requireOffset(@"out_layer.out_layer.weight", eng->outLayerWeightOffset) ||
            !requireOffset(@"out_layer.out_layer.bias", eng->outLayerBiasOffset) ||
            !requireOffset(@"rope.cos_h", eng->ropeCosHOffset) ||
            !requireOffset(@"rope.sin_h", eng->ropeSinHOffset) ||
            !requireOffset(@"rope.cos_w", eng->ropeCosWOffset) ||
            !requireOffset(@"rope.sin_w", eng->ropeSinWOffset)) {
            delete eng;
            return nullptr;
        }

        // Bind all 50 DiT blocks zero-copy
        eng->weightAllocations = [NSMutableArray array];
        eng->vaeAuxAllocations = [NSMutableArray array];
        [eng->weightAllocations addObject:eng->mmapBuf];
        eng->blocks.resize(eng->numBlocks);

        for (uint32_t i = 0; i < eng->numBlocks; ++i) {
            DiTBlockBinding &blk = eng->blocks[i];
            if (!bindLinearWeight(eng, tensorMap,
                                  [NSString stringWithFormat:@"blk.%u.attn.qkv.weight", i],
                                  [NSString stringWithFormat:@"blk.%u.attn.qkv.bias", i],
                                  blk.qkv, &error) ||
                !bindLinearWeight(eng, tensorMap,
                                  [NSString stringWithFormat:@"blk.%u.attn.out.weight", i],
                                  [NSString stringWithFormat:@"blk.%u.attn.out.bias", i],
                                  blk.attnOut, &error) ||
                !bindLinearWeight(eng, tensorMap,
                                  [NSString stringWithFormat:@"blk.%u.ff.in.weight", i],
                                  nil,
                                  blk.ffIn, &error) ||
                !bindLinearWeight(eng, tensorMap,
                                  [NSString stringWithFormat:@"blk.%u.ff.out.weight", i],
                                  nil,
                                  blk.ffOut, &error) ||
                !requireOffset([NSString stringWithFormat:@"blk.%u.attn.query_norm.weight", i], blk.qNormOffset) ||
                !requireOffset([NSString stringWithFormat:@"blk.%u.attn.key_norm.weight", i], blk.kNormOffset)) {
                if (error && errorMessageOut && errorMessageOut[0] == '\0') {
                    copyErr(errorMessageOut, error.localizedDescription);
                }
                delete eng;
                return nullptr;
            }
        }

        // Allocate Unified Placement MTLHeap (512 MiB for Compact, 768 MiB for Studio/Reference)
        const uint64_t heapMiB = (activationHeapMiB > 0) ? activationHeapMiB : ((eng->tierId == 1u) ? 512ull : 768ull);
        eng->heapSizeBytes = heapMiB * 1024ull * 1024ull;

        MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
        hd.type = MTLHeapTypePlacement;
        hd.storageMode = MTLStorageModePrivate;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        hd.size = static_cast<NSUInteger>(eng->heapSizeBytes);
        eng->activationHeap = [device newHeapWithDescriptor:hd];
        if (!eng->activationHeap) {
            copyErr(errorMessageOut, @"Failed allocating unified placement MTLHeap.");
            delete eng;
            return nullptr;
        }

        const MTLResourceOptions privOpts = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
        NSUInteger cursor = 0;
        auto placeBuf = [&](NSUInteger byteLen) -> id<MTLBuffer> {
            NSUInteger alignedLen = alignUp(byteLen, kPageAlign);
            id<MTLBuffer> b = [eng->activationHeap newBufferWithLength:alignedLen options:privOpts offset:cursor];
            cursor += alignedLen;
            return b;
        };

        eng->bufXRes      = placeBuf(kSeqLen * kModelDim * sizeof(uint16_t));
        eng->bufHBF16     = placeBuf(kSeqLen * kFFDim * sizeof(uint16_t));
        eng->bufQ         = placeBuf(kNumHeads * kSeqLen * kHeadDim * sizeof(uint16_t));
        eng->bufK         = placeBuf(kNumHeads * kSeqLen * kHeadDim * sizeof(uint16_t));
        eng->bufV         = placeBuf(kNumHeads * kSeqLen * kHeadDim * sizeof(uint16_t));
        eng->bufOBF16     = placeBuf(kSeqLen * kModelDim * sizeof(uint16_t));
        eng->bufHI8       = placeBuf(kSeqLen * kFFDim * sizeof(int8_t));
        eng->bufActScale  = placeBuf(kSeqLen * sizeof(float));
        eng->bufDecInNHWC = placeBuf(128u * 128u * 16u * sizeof(uint16_t));

        if (!eng->bufXRes || !eng->bufHBF16 || !eng->bufQ || !eng->bufK || !eng->bufV ||
            !eng->bufOBF16 || !eng->bufHI8 || !eng->bufActScale || !eng->bufDecInNHWC) {
            copyErr(errorMessageOut, @"Failed sub-allocating DiT activation buffers inside placement heap.");
            delete eng;
            return nullptr;
        }

        auto makePrivTensor2D = [&](id<MTLBuffer> buf, MTLTensorDataType dt, NSInteger d0, NSInteger d1) -> id<MTLTensor> {
            MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
            td.dataType = dt;
            td.dimensions = makeExtents2D(d0, d1);
            td.strides = makeExtents2D(1, d0);
            td.usage = MTLTensorUsageCompute;
            td.storageMode = MTLStorageModePrivate;
            td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
            return [buf newTensorWithDescriptor:td offset:0 error:&error];
        };

        eng->tenHBF16_2560  = makePrivTensor2D(eng->bufHBF16, MTLTensorDataTypeBFloat16, kModelDim, kSeqLen);
        eng->tenHBF16_10240 = makePrivTensor2D(eng->bufHBF16, MTLTensorDataTypeBFloat16, kFFDim, kSeqLen);
        eng->tenOBF16_2560  = makePrivTensor2D(eng->bufOBF16, MTLTensorDataTypeBFloat16, kModelDim, kSeqLen);
        eng->tenHI8_2560    = makePrivTensor2D(eng->bufHI8,   MTLTensorDataTypeInt8,     kModelDim, kSeqLen);
        eng->tenHI8_10240   = makePrivTensor2D(eng->bufHI8,   MTLTensorDataTypeInt8,     kFFDim, kSeqLen);
        eng->tenQ           = makePrivTensor2D(eng->bufQ,     MTLTensorDataTypeBFloat16, kHeadDim, kNumHeads * kSeqLen);
        eng->tenK           = makePrivTensor2D(eng->bufK,     MTLTensorDataTypeBFloat16, kHeadDim, kNumHeads * kSeqLen);
        eng->tenV           = makePrivTensor2D(eng->bufV,     MTLTensorDataTypeBFloat16, kHeadDim, kNumHeads * kSeqLen);

        if (!eng->tenHBF16_2560 || !eng->tenHBF16_10240 || !eng->tenOBF16_2560 ||
            !eng->tenHI8_2560 || !eng->tenHI8_10240 || !eng->tenQ || !eng->tenK || !eng->tenV) {
            copyErr(errorMessageOut, [NSString stringWithFormat:@"Activation MTLTensor bind failed: %@", error.localizedDescription]);
            delete eng;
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
        eng->bufVAEParams  = [device newBufferWithLength:(512u * 1024u) options:MTLResourceStorageModeShared];
        eng->bufDummy      = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        std::memset(eng->bufParams.contents, 0, 4096);
        std::memset(eng->bufVAEParams.contents, 0, 512u * 1024u);
        std::memset(eng->bufDummy.contents, 0, 64);

        auto writeParam = ^(uint64_t slotOff, const void *src, size_t len) {
            std::memcpy(static_cast<uint8_t *>(eng->bufParams.contents) + slotOff, src, len);
        };
        const K1Params pK1BF16       = {kModelDim, 0u};
        const K1Params pK1SQ2560     = {kModelDim, 1u};
        const K1Params pK1FWHT2560   = {kModelDim, 2u};
        const K1Params pK1SQ10240    = {kFFDim,    1u};
        const K1Params pK1FWHT10240  = {kFFDim,    2u};
        const K2Params pK2QKV        = {0u, 1u, kQKVDim,   0u};
        const K2Params pK2AttnOut    = {2u, 1u, kModelDim, 0u};
        const K2Params pK2FFIn       = {1u, 0u, kFFDim,    0u};
        const K2Params pK2FFOut      = {3u, 0u, kModelDim, 0u};
        writeParam(kSlotK1_BF16,       &pK1BF16,      sizeof(K1Params));
        writeParam(kSlotK1_SQ_2560,    &pK1SQ2560,    sizeof(K1Params));
        writeParam(kSlotK1_FWHT_2560,  &pK1FWHT2560,  sizeof(K1Params));
        writeParam(kSlotK1_SQ_10240,   &pK1SQ10240,   sizeof(K1Params));
        writeParam(kSlotK1_FWHT_10240, &pK1FWHT10240, sizeof(K1Params));
        writeParam(kSlotK2_QKV,        &pK2QKV,       sizeof(K2Params));
        writeParam(kSlotK2_AttnOut,    &pK2AttnOut,   sizeof(K2Params));
        writeParam(kSlotK2_FFIn,       &pK2FFIn,      sizeof(K2Params));
        writeParam(kSlotK2_FFOut,      &pK2FFOut,     sizeof(K2Params));

        // Optional FLUX.1-schnell VAE initialization (adds VAE weights to weightAllocations & VAE bufs to vaeAuxAllocations)
        if (vaeMslSourceUTF8 && vaeMslSourceUTF8[0] != '\0') {
            const double vaePsoStart = CFAbsoluteTimeGetCurrent();
            if (!initVAE(eng, vaeMslSourceUTF8, tensorMap, &error)) {
                copyErr(errorMessageOut, [NSString stringWithFormat:@"VAE init failed: %@", error.localizedDescription]);
                delete eng;
                return nullptr;
            }
            psoElapsedMs += (CFAbsoluteTimeGetCurrent() - vaePsoStart) * 1000.0;
        }

        // Optional K7 Tiling kernels initialization
        if (tilingMslSourceUTF8 && tilingMslSourceUTF8[0] != '\0') {
            const double tilPsoStart = CFAbsoluteTimeGetCurrent();
            if (!initTiling(eng, tilingMslSourceUTF8, &error)) {
                copyErr(errorMessageOut, [NSString stringWithFormat:@"Tiling init failed: %@", error.localizedDescription]);
                delete eng;
                return nullptr;
            }
            psoElapsedMs += (CFAbsoluteTimeGetCurrent() - tilPsoStart) * 1000.0;
        }

        // Flush newly captured PSO binaries to disk MTL4Archive (backup-excluded per Guideline 2.23)
        if (serializer != nil && archiveURL != nil) {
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
        eng->psoArchiveHit = (eng->loadedArchive != nil && !eng->psoArchiveHadMiss);
        eng->psoCompileMilliseconds = psoElapsedMs;

        // Build Weight ResidencySet (DiT + VAE weights)
        MTLResidencySetDescriptor *wrd = [[MTLResidencySetDescriptor alloc] init];
        wrd.initialCapacity = eng->weightAllocations.count;
        eng->weightResidencySet = [device newResidencySetWithDescriptor:wrd error:&error];
        if (!eng->weightResidencySet) {
            copyErr(errorMessageOut, [NSString stringWithFormat:@"Weight residency set failed: %@", error.localizedDescription]);
            delete eng;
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
            eng->tenHBF16_2560, eng->tenHBF16_10240, eng->tenOBF16_2560,
            eng->tenHI8_2560, eng->tenHI8_10240, eng->tenQ, eng->tenK, eng->tenV,
            eng->bufZLqShared, eng->bufPredShared, eng->bufZHrShared, eng->bufRgbShared,
            eng->bufParams, eng->bufVAEParams, eng->bufDummy
        };
        for (id<MTLAllocation> a in eng->vaeAuxAllocations) {
            arenaList.push_back(a);
        }

        MTLResidencySetDescriptor *ard = [[MTLResidencySetDescriptor alloc] init];
        ard.initialCapacity = arenaList.size() + 8;
        eng->arenaResidencySet = [device newResidencySetWithDescriptor:ard error:&error];
        if (!eng->arenaResidencySet) {
            copyErr(errorMessageOut, [NSString stringWithFormat:@"Arena residency set failed: %@", error.localizedDescription]);
            delete eng;
            return nullptr;
        }
        [eng->arenaResidencySet addAllocations:arenaList.data() count:arenaList.size()];
        [eng->arenaResidencySet commit];
        [eng->queue addResidencySet:eng->arenaResidencySet];

        eng->totalInitMilliseconds = (CFAbsoluteTimeGetCurrent() - initStart) * 1000.0;
        return eng;
    }
}

void upcello_engine_destroy(UpcelloEngineRef engine) {
    if (!engine) return;
    @autoreleasepool {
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
    if (bakedTimestepIndex >= engine->numBakedTimesteps) {
        copyErr(report.errorMessage, [NSString stringWithFormat:@"bakedTimestepIndex %u out of range (%u).", bakedTimestepIndex, engine->numBakedTimesteps]);
        return report;
    }

    @autoreleasepool {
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

        auto encodeBlockSafe = [&](id<MTL4ComputeCommandEncoder> enc, uint32_t i) {
            const DiTBlockBinding &blk = engine->blocks[i];
            const uint64_t k1QKVSlot = (blk.qkv.dtype == 45u) ? kSlotK1_SQ_2560
                                     : (blk.qkv.dtype == 143u) ? kSlotK1_FWHT_2560
                                     : kSlotK1_BF16;
            const uint64_t qkvSmoothGPU = (blk.qkv.smoothScaleOffset != 0) ? (mmapGPU + blk.qkv.smoothScaleOffset) : dummyGPU;
            [engine->argTable setAddress:engine->bufXRes.gpuAddress atIndex:0];
            [engine->argTable setAddress:(mmapGPU + blockCondSlotOffset(i, 0u)) atIndex:1];
            [engine->argTable setAddress:(mmapGPU + blockCondSlotOffset(i, 1u)) atIndex:2];
            [engine->argTable setAddress:qkvSmoothGPU atIndex:3];
            [engine->argTable setAddress:engine->bufOBF16.gpuAddress atIndex:4];
            [engine->argTable setAddress:engine->bufHI8.gpuAddress atIndex:5];
            [engine->argTable setAddress:engine->bufActScale.gpuAddress atIndex:6];
            [engine->argTable setAddress:(paramsGPU + k1QKVSlot) atIndex:7];
            [enc setComputePipelineState:engine->psoAdaLNQuant];
            [enc setArgumentTable:engine->argTable];
            [enc dispatchThreadgroups:MTLSizeMake(kSeqLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            encodeBarrier(enc);

            encodeMatmulProjection(engine, enc, blk.qkv, engine->tenOBF16_2560, engine->tenHI8_2560, engine->bufHBF16, 0, 0, kSlotK2_QKV);
            encodeBarrier(enc);

            [engine->argTable setAddress:engine->bufHBF16.gpuAddress atIndex:0];
            [engine->argTable setAddress:(mmapGPU + blk.qNormOffset) atIndex:1];
            [engine->argTable setAddress:(mmapGPU + blk.kNormOffset) atIndex:2];
            [engine->argTable setAddress:(mmapGPU + engine->ropeCosHOffset) atIndex:3];
            [engine->argTable setAddress:(mmapGPU + engine->ropeSinHOffset) atIndex:4];
            [engine->argTable setAddress:(mmapGPU + engine->ropeCosWOffset) atIndex:5];
            [engine->argTable setAddress:(mmapGPU + engine->ropeSinWOffset) atIndex:6];
            [engine->argTable setAddress:engine->bufQ.gpuAddress atIndex:7];
            [engine->argTable setAddress:engine->bufK.gpuAddress atIndex:8];
            [engine->argTable setAddress:engine->bufV.gpuAddress atIndex:9];
            [enc setComputePipelineState:engine->psoQKRopeSplit];
            [enc setArgumentTable:engine->argTable];
            [enc dispatchThreadgroups:MTLSizeMake(kNumHeads, kSeqLen, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            encodeBarrier(enc);

            [engine->argTable setResource:engine->tenQ.gpuResourceID atBufferIndex:0];
            [engine->argTable setResource:engine->tenK.gpuResourceID atBufferIndex:1];
            [engine->argTable setResource:engine->tenV.gpuResourceID atBufferIndex:2];
            [engine->argTable setAddress:engine->bufOBF16.gpuAddress atIndex:3];
            [enc setComputePipelineState:engine->psoFlashAttnD128];
            [enc setArgumentTable:engine->argTable];
            [enc dispatchThreadgroups:MTLSizeMake(kSeqLen / 64u, kNumHeads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            encodeBarrier(enc);

            if (blk.attnOut.dtype == 45u || blk.attnOut.dtype == 143u) {
                const uint64_t qSlot = (blk.attnOut.dtype == 45u) ? kSlotK1_SQ_2560 : kSlotK1_FWHT_2560;
                const uint64_t sqGPU = (blk.attnOut.smoothScaleOffset != 0) ? (mmapGPU + blk.attnOut.smoothScaleOffset) : dummyGPU;
                [engine->argTable setAddress:engine->bufOBF16.gpuAddress atIndex:0];
                [engine->argTable setAddress:sqGPU atIndex:1];
                [engine->argTable setAddress:engine->bufHI8.gpuAddress atIndex:2];
                [engine->argTable setAddress:engine->bufActScale.gpuAddress atIndex:3];
                [engine->argTable setAddress:(paramsGPU + qSlot) atIndex:4];
                [enc setComputePipelineState:engine->psoQuantTokens];
                [enc setArgumentTable:engine->argTable];
                [enc dispatchThreadgroups:MTLSizeMake(kSeqLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encodeBarrier(enc);
            }

            encodeMatmulProjection(
                engine, enc, blk.attnOut,
                engine->tenOBF16_2560, engine->tenHI8_2560,
                engine->bufXRes,
                blockCondSlotOffset(i, 2u),
                blockCondSlotOffset(i, 3u),
                kSlotK2_AttnOut
            );
            encodeBarrier(enc);

            const uint64_t k1FFSlot = (blk.ffIn.dtype == 45u) ? kSlotK1_SQ_2560
                                    : (blk.ffIn.dtype == 143u) ? kSlotK1_FWHT_2560
                                    : kSlotK1_BF16;
            const uint64_t ffSmoothGPU = (blk.ffIn.smoothScaleOffset != 0) ? (mmapGPU + blk.ffIn.smoothScaleOffset) : dummyGPU;
            [engine->argTable setAddress:engine->bufXRes.gpuAddress atIndex:0];
            [engine->argTable setAddress:(mmapGPU + blockCondSlotOffset(i, 4u)) atIndex:1];
            [engine->argTable setAddress:(mmapGPU + blockCondSlotOffset(i, 5u)) atIndex:2];
            [engine->argTable setAddress:ffSmoothGPU atIndex:3];
            [engine->argTable setAddress:engine->bufOBF16.gpuAddress atIndex:4];
            [engine->argTable setAddress:engine->bufHI8.gpuAddress atIndex:5];
            [engine->argTable setAddress:engine->bufActScale.gpuAddress atIndex:6];
            [engine->argTable setAddress:(paramsGPU + k1FFSlot) atIndex:7];
            [enc setComputePipelineState:engine->psoAdaLNQuant];
            [enc setArgumentTable:engine->argTable];
            [enc dispatchThreadgroups:MTLSizeMake(kSeqLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            encodeBarrier(enc);

            encodeMatmulProjection(engine, enc, blk.ffIn, engine->tenOBF16_2560, engine->tenHI8_2560, engine->bufHBF16, 0, 0, kSlotK2_FFIn);
            encodeBarrier(enc);

            if (blk.ffOut.dtype == 45u || blk.ffOut.dtype == 143u) {
                const uint64_t qSlot = (blk.ffOut.dtype == 45u) ? kSlotK1_SQ_10240 : kSlotK1_FWHT_10240;
                const uint64_t sqGPU = (blk.ffOut.smoothScaleOffset != 0) ? (mmapGPU + blk.ffOut.smoothScaleOffset) : dummyGPU;
                [engine->argTable setAddress:engine->bufHBF16.gpuAddress atIndex:0];
                [engine->argTable setAddress:sqGPU atIndex:1];
                [engine->argTable setAddress:engine->bufHI8.gpuAddress atIndex:2];
                [engine->argTable setAddress:engine->bufActScale.gpuAddress atIndex:3];
                [engine->argTable setAddress:(paramsGPU + qSlot) atIndex:4];
                [enc setComputePipelineState:engine->psoQuantTokens];
                [enc setArgumentTable:engine->argTable];
                [enc dispatchThreadgroups:MTLSizeMake(kSeqLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encodeBarrier(enc);
            }

            encodeMatmulProjection(
                engine, enc, blk.ffOut,
                engine->tenHBF16_10240, engine->tenHI8_10240,
                engine->bufXRes,
                blockCondSlotOffset(i, 6u),
                0,
                kSlotK2_FFOut
            );
            encodeBarrier(enc);
        };

        const bool wantDiags = (diagPatchOut || diagBlk0Out || diagBlk25Out || diagBlk49Out);
        double totalDitMs = 0.0;
        NSString *errText = nil;

        auto runChunk = [&](void (^encodeWork)(id<MTL4ComputeCommandEncoder>)) -> bool {
            [engine->allocator reset];
            [engine->cmdBuf beginCommandBufferWithAllocator:engine->allocator];
            [engine->cmdBuf useResidencySet:engine->weightResidencySet];
            [engine->cmdBuf useResidencySet:engine->arenaResidencySet];
            id<MTL4ComputeCommandEncoder> enc = [engine->cmdBuf computeCommandEncoder];
            encodeWork(enc);
            [enc endEncoding];
            [engine->cmdBuf endCommandBuffer];
            double ms = 0.0;
            if (!commitAndWaitSync(engine->queue, engine->cmdBuf, &ms, &errText)) {
                return false;
            }
            totalDitMs += ms;
            return true;
        };

        auto encodePatchify = ^(id<MTL4ComputeCommandEncoder> enc) {
            [engine->argTable setAddress:engine->bufZLqShared.gpuAddress atIndex:0];
            [engine->argTable setAddress:(mmapGPU + engine->inLayerWeightOffset) atIndex:1];
            [engine->argTable setAddress:(mmapGPU + engine->inLayerBiasOffset) atIndex:2];
            [engine->argTable setAddress:engine->bufXRes.gpuAddress atIndex:3];
            [enc setComputePipelineState:engine->psoPatchify];
            [enc setArgumentTable:engine->argTable];
            [enc dispatchThreadgroups:MTLSizeMake(kModelDim / 64u, kSeqLen, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            encodeBarrier(enc);
        };

        auto encodeFinalOut = ^(id<MTL4ComputeCommandEncoder> enc) {
            [engine->argTable setAddress:engine->bufXRes.gpuAddress atIndex:0];
            [engine->argTable setAddress:(mmapGPU + outCondSlotOffset(0u)) atIndex:1];
            [engine->argTable setAddress:(mmapGPU + outCondSlotOffset(1u)) atIndex:2];
            [engine->argTable setAddress:dummyGPU atIndex:3];
            [engine->argTable setAddress:engine->bufOBF16.gpuAddress atIndex:4];
            [engine->argTable setAddress:engine->bufHI8.gpuAddress atIndex:5];
            [engine->argTable setAddress:engine->bufActScale.gpuAddress atIndex:6];
            [engine->argTable setAddress:(paramsGPU + kSlotK1_BF16) atIndex:7];
            [enc setComputePipelineState:engine->psoAdaLNQuant];
            [enc setArgumentTable:engine->argTable];
            [enc dispatchThreadgroups:MTLSizeMake(kSeqLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            encodeBarrier(enc);

            [engine->argTable setAddress:engine->bufOBF16.gpuAddress atIndex:0];
            [engine->argTable setAddress:(mmapGPU + engine->outLayerWeightOffset) atIndex:1];
            [engine->argTable setAddress:(mmapGPU + engine->outLayerBiasOffset) atIndex:2];
            [engine->argTable setAddress:engine->bufZLqShared.gpuAddress atIndex:3];
            [engine->argTable setAddress:engine->bufPredShared.gpuAddress atIndex:4];
            [engine->argTable setAddress:engine->bufZHrShared.gpuAddress atIndex:5];
            [engine->argTable setAddress:decInTarget.gpuAddress atIndex:6];
            [engine->argTable setAddress:(paramsGPU + kSlotK5b_Flow) atIndex:7];
            [enc setComputePipelineState:engine->psoOutUnpatchFlow];
            [enc setArgumentTable:engine->argTable];
            [enc dispatchThreadgroups:MTLSizeMake(kSeqLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        };

        if (wantDiags) {
            if (!runChunk(encodePatchify)) {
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
                        for (uint32_t b = sB; b <= eB; ++b) encodeBlockSafe(enc, b);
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
            // Production watchdog-safe chunking: 4 CBs (blocks 0..12, 13..25, 26..37, 38..49 + out)
            const uint32_t chunkSize = 13u;
            uint32_t sB = 0u;
            while (sB < engine->numBlocks) {
                const uint32_t eB = std::min(engine->numBlocks - 1u, sB + chunkSize - 1u);
                const bool isFirst = (sB == 0u);
                const bool isLast = (eB == engine->numBlocks - 1u);
                if (!runChunk(^(id<MTL4ComputeCommandEncoder> enc) {
                    if (isFirst) encodePatchify(enc);
                    for (uint32_t b = sB; b <= eB; ++b) encodeBlockSafe(enc, b);
                    if (isLast) encodeFinalOut(enc);
                })) {
                    copyErr(report.errorMessage, [NSString stringWithFormat:@"DiT chunk %u..%u failed: %@", sB, eB, errText]);
                    return report;
                }
                sB = eB + 1u;
            }
        }

        if (predOutNCHW) {
            std::memcpy(predOutNCHW, engine->bufPredShared.contents, latentBytes);
        }
        if (zHrOutNCHW) {
            std::memcpy(zHrOutNCHW, engine->bufZHrShared.contents, latentBytes);
        }

        report.succeeded = true;
        report.ditGpuMilliseconds = totalDitMs;
        report.totalGpuMilliseconds = totalDitMs;
        return report;
    }
}
