#import "CUpcelloMetal4.h"
#import <TargetConditionals.h>

#if !TARGET_OS_SIMULATOR

#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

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

static_assert(sizeof(UPCMFileHeader) == 64, "UPCM header must be exactly 64 bytes");

inline uint16_t floatToBF16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC0u;
    }
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

inline bool checkSpan(uint64_t off, uint64_t len, uint64_t limit) {
    return off <= limit && len <= (limit - off);
}

inline float bf16ToFloat(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline MTLTensorExtents *makeExtents2D(NSInteger d0, NSInteger d1) {
    NSInteger v[2] = {d0, d1};
    return [[MTLTensorExtents alloc] initWithRank:2 values:v];
}

inline void copyErr(char dst[512], NSString *msg) {
    const char *cstr = msg ? msg.UTF8String : "Unknown UPCM error";
    std::snprintf(dst, 512, "%s", cstr ? cstr : "Unknown UPCM error");
}

inline bool commitAndWaitSync(id<MTL4CommandQueue> queue, id<MTL4CommandBuffer> cb, NSString **outErr) {
    __block bool ok = false;
    __block NSString *errText = nil;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        if (fb.error != nil) {
            ok = false;
            errText = fb.error.localizedDescription;
        } else {
            ok = true;
        }
        dispatch_semaphore_signal(sem);
    }];
    id<MTL4CommandBuffer> cbs[1] = {cb};
    [queue commit:cbs count:1 options:opts];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    if (!ok && outErr) *outErr = errText;
    return ok;
}

inline int8_t decodeInt4(uint8_t byteVal, int nibbleIndex) {
    uint8_t nib = (nibbleIndex == 0) ? (byteVal & 0x0Fu) : ((byteVal >> 4) & 0x0Fu);
    return (nib >= 8) ? static_cast<int8_t>(static_cast<int>(nib) - 16) : static_cast<int8_t>(nib);
}

} // namespace

UpcelloUPCMRoundtripReport upcello_verify_upcm_gpu_roundtrip(
    const char *upcmFilePathUTF8,
    const char *mslSourceUTF8,
    const char *w8a8TensorNameUTF8,
    const char *w4a16TensorNameUTF8
) {
    UpcelloUPCMRoundtripReport report{};
    @autoreleasepool {
        if (!upcmFilePathUTF8 || !mslSourceUTF8) {
            copyErr(report.errorMessage, @"Missing file path or MSL source.");
            return report;
        }

        int fd = open(upcmFilePathUTF8, O_RDONLY);
        if (fd < 0) {
            copyErr(report.errorMessage, [NSString stringWithFormat:@"open() failed for %s", upcmFilePathUTF8]);
            return report;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(UPCMFileHeader))) {
            close(fd);
            copyErr(report.errorMessage, @"UPCM file smaller than 64-byte header.");
            return report;
        }
        const size_t fileSize = static_cast<size_t>(st.st_size);
        const size_t pageAlignedSize = ((fileSize + 16383u) / 16384u) * 16384u;
        void *mapped = mmap(nullptr, pageAlignedSize, PROT_READ, MAP_PRIVATE | MAP_FILE, fd, 0);
        close(fd);
        if (mapped == MAP_FAILED) {
            copyErr(report.errorMessage, @"mmap() failed on UPCM file.");
            return report;
        }

        auto unmapNow = ^() {
            munmap(mapped, pageAlignedSize);
        };

        const uint8_t *bytes = static_cast<const uint8_t *>(mapped);
        UPCMFileHeader header{};
        std::memcpy(&header, bytes, sizeof(header));
        const char expectedMagic[8] = {'U', 'P', 'C', 'M', '\0', '\0', '\0', '\x01'};
        if (std::memcmp(header.magic, expectedMagic, 8) != 0 || header.formatVersion != 1) {
            unmapNow();
            copyErr(report.errorMessage, @"Invalid UPCM v1 magic or version.");
            return report;
        }
        if (header.totalFileBytes != fileSize ||
            header.payloadStartOffset < sizeof(UPCMFileHeader) ||
            header.payloadStartOffset > fileSize ||
            (header.payloadStartOffset % 16384u) != 0 ||
            header.chunkSize == 0u ||
            header.chunkSize > (64u * 1024u * 1024u) ||
            header.chunkCount == 0u ||
            !checkSpan(header.chunkTableOffset, static_cast<uint64_t>(header.chunkCount) * 32ull, header.payloadStartOffset) ||
            header.manifestLength == 0ull ||
            header.manifestLength > (64ull * 1024ull * 1024ull) ||
            !checkSpan(header.manifestOffset, header.manifestLength, header.payloadStartOffset)) {
            unmapNow();
            copyErr(report.errorMessage, @"UPCM header offsets, alignment, or chunk table bounds invalid.");
            return report;
        }

        // Verify chunk SHA-256 table covers the entire mapped payload exactly
        size_t payloadRemaining = fileSize - static_cast<size_t>(header.payloadStartOffset);
        const uint64_t expectedChunkCount = (payloadRemaining == 0)
            ? 1ull
            : ((static_cast<uint64_t>(payloadRemaining) + header.chunkSize - 1ull) / header.chunkSize);
        if (header.chunkCount != expectedChunkCount) {
            unmapNow();
            copyErr(report.errorMessage, [NSString stringWithFormat:@"UPCM chunkCount mismatch (header=%u, expected=%llu).", header.chunkCount, expectedChunkCount]);
            return report;
        }
        size_t payloadCursor = static_cast<size_t>(header.payloadStartOffset);
        for (uint32_t c = 0; c < header.chunkCount; ++c) {
            size_t len = std::min(static_cast<size_t>(header.chunkSize), payloadRemaining);
            uint8_t digest[CC_SHA256_DIGEST_LENGTH];
            CC_SHA256(bytes + payloadCursor, static_cast<CC_LONG>(len), digest);
            const uint8_t *expected = bytes + header.chunkTableOffset + static_cast<size_t>(c) * 32u;
            if (std::memcmp(digest, expected, 32u) != 0) {
                unmapNow();
                copyErr(report.errorMessage, [NSString stringWithFormat:@"Chunk %u SHA-256 verification failed.", c]);
                return report;
            }
            payloadCursor += len;
            payloadRemaining -= len;
        }
        if (payloadRemaining != 0) {
            unmapNow();
            copyErr(report.errorMessage, @"Trailing unverified bytes remain after UPCM chunk table.");
            return report;
        }

        // Parse JSON manifest
        NSData *manifestData = [NSData dataWithBytesNoCopy:const_cast<uint8_t *>(bytes + header.manifestOffset)
                                                    length:static_cast<NSUInteger>(header.manifestLength)
                                              freeWhenDone:NO];
        NSError *error = nil;
        NSDictionary *manifest = [NSJSONSerialization JSONObjectWithData:manifestData options:0 error:&error];
        if (![manifest isKindOfClass:[NSDictionary class]]) {
            unmapNow();
            copyErr(report.errorMessage, [NSString stringWithFormat:@"UPCM manifest JSON parse failed: %@", error.localizedDescription]);
            return report;
        }

        NSMutableDictionary<NSString *, NSDictionary *> *tensorMap = [NSMutableDictionary dictionary];
        for (NSDictionary *entry in manifest[@"tensors"]) {
            NSString *name = entry[@"name"];
            if (name) tensorMap[name] = entry;
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || ![device supportsFamily:MTLGPUFamilyApple10] || ![device supportsFamily:MTLGPUFamilyMetal4]) {
            unmapNow();
            copyErr(report.errorMessage, @"Apple10 + Metal 4 device unavailable.");
            return report;
        }

        // Zero-copy mmap -> MTLBuffer (transfers munmap ownership to MTLBuffer deallocator!)
        id<MTLBuffer> mmapBuf = [device newBufferWithBytesNoCopy:mapped
                                                          length:pageAlignedSize
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:^(void *ptr, NSUInteger len) {
                                                         munmap(ptr, len);
                                                     }];
        if (!mmapBuf) {
            unmapNow();
            copyErr(report.errorMessage, @"newBufferWithBytesNoCopy failed on UPCM mmap.");
            return report;
        }

        MTLCompileOptions *co = [[MTLCompileOptions alloc] init];
        co.languageVersion = MTLLanguageVersion4_1;
        id<MTLLibrary> lib = [device newLibraryWithSource:@(mslSourceUTF8) options:co error:&error];
        if (!lib) {
            copyErr(report.errorMessage, [NSString stringWithFormat:@"MSL 4.1 compile failed: %@", error.localizedDescription]);
            return report;
        }

        id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:[[MTL4CompilerDescriptor alloc] init] error:&error];
        auto makePSO = ^id<MTLComputePipelineState>(NSString *fnName, NSError **outErr) {
            MTL4LibraryFunctionDescriptor *fn = [[MTL4LibraryFunctionDescriptor alloc] init];
            fn.library = lib;
            fn.name = fnName;
            MTL4ComputePipelineDescriptor *pd = [[MTL4ComputePipelineDescriptor alloc] init];
            pd.computeFunctionDescriptor = fn;
            pd.requiredThreadsPerThreadgroup = MTLSizeMake(128, 1, 1);
            return [compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:outErr];
        };

        id<MTLComputePipelineState> psoW8 = makePSO(@"upcello_smoke_matmul_w8a8", &error);
        id<MTLComputePipelineState> psoW4 = makePSO(@"upcello_smoke_matmul_w4a16_bf16", &error);
        id<MTLComputePipelineState> psoW4A8 = makePSO(@"upcello_smoke_matmul_w4a8_i8xi4", &error);
        id<MTL4CommandQueue> queue = [device newMTL4CommandQueueWithDescriptor:[[MTL4CommandQueueDescriptor alloc] init] error:&error];
        id<MTL4CommandAllocator> allocator = [device newCommandAllocatorWithDescriptor:[[MTL4CommandAllocatorDescriptor alloc] init] error:&error];
        id<MTL4CommandBuffer> cb = [device newCommandBuffer];
        MTL4ArgumentTableDescriptor *ad = [[MTL4ArgumentTableDescriptor alloc] init];
        ad.maxBufferBindCount = 8;
        ad.initializeBindings = YES;
        id<MTL4ArgumentTable> argTable = [device newArgumentTableWithDescriptor:ad error:&error];

        if (!psoW8 || !psoW4 || !psoW4A8 || !queue || !allocator || !cb || !argTable) {
            copyErr(report.errorMessage, @"Failed to initialize Metal 4.1 objects.");
            return report;
        }

        bool testedAny = false;

        // ---------------------------------------------------------------------
        // Test A: Zero-copy W8A8 tensor directly out of UPCM mmap buffer
        // ---------------------------------------------------------------------
        if (w8a8TensorNameUTF8 && w8a8TensorNameUTF8[0] != '\0') {
            NSDictionary *meta = tensorMap[@(w8a8TensorNameUTF8)];
            if (!meta) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"Tensor '%s' not found in UPCM manifest.", w8a8TensorNameUTF8]);
                return report;
            }
            testedAny = true;
            id rawShape = meta[@"shape"]; // [K, N]
            if (![rawShape isKindOfClass:[NSArray class]] || [(NSArray *)rawShape count] != 2) {
                copyErr(report.errorMessage, @"Invalid W8A8 tensor shape in UPCM manifest.");
                return report;
            }
            NSArray<NSNumber *> *shape = rawShape;
            const NSInteger K = shape[0].integerValue;
            const NSInteger N = shape[1].integerValue;
            const NSInteger M = 64;
            const NSUInteger dataOff = [meta[@"data_offset"] unsignedLongValue];
            const NSUInteger fineOff = [meta[@"fine_scale_offset"] unsignedLongValue];
            if (K <= 0 || N <= 0 || (K % 64) != 0 || (N % 64) != 0 ||
                !checkSpan(dataOff, static_cast<uint64_t>(K) * static_cast<uint64_t>(N), fileSize) ||
                !checkSpan(fineOff, static_cast<uint64_t>(N) * sizeof(float), fileSize)) {
                copyErr(report.errorMessage, @"W8A8 tensor dimensions or offsets out of UPCM file bounds.");
                return report;
            }

            MTLTensorDescriptor *tdB = [[MTLTensorDescriptor alloc] init];
            tdB.dataType = MTLTensorDataTypeInt8;
            tdB.dimensions = makeExtents2D(K, N);
            tdB.strides = makeExtents2D(1, K);
            tdB.usage = MTLTensorUsageCompute;
            tdB.storageMode = MTLStorageModeShared;
            id<MTLTensor> tB = [mmapBuf newTensorWithDescriptor:tdB offset:dataOff error:&error];
            if (!tB) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"Zero-copy W8A8 tensor bind failed: %@", error.localizedDescription]);
                return report;
            }

            MTLTensorDescriptor *tdA = [[MTLTensorDescriptor alloc] init];
            tdA.dataType = MTLTensorDataTypeInt8;
            tdA.dimensions = makeExtents2D(K, M);
            tdA.usage = MTLTensorUsageCompute;
            tdA.storageMode = MTLStorageModeShared;
            id<MTLTensor> tA = [device newTensorWithDescriptor:tdA error:&error];

            std::vector<int8_t> hostA(static_cast<size_t>(M * K));
            for (NSInteger m = 0; m < M; ++m) {
                for (NSInteger k = 0; k < K; ++k) {
                    hostA[static_cast<size_t>(m * K + k)] = static_cast<int8_t>(((m * 7 + k * 3) % 11) - 5);
                }
            }
            [tA replaceSliceOrigin:makeExtents2D(0, 0) sliceDimensions:makeExtents2D(K, M) withBytes:hostA.data() strides:makeExtents2D(1, K)];

            MTLTensorDescriptor *tdC = [[MTLTensorDescriptor alloc] init];
            tdC.dataType = MTLTensorDataTypeBFloat16;
            tdC.dimensions = makeExtents2D(N, M);
            tdC.usage = MTLTensorUsageCompute;
            tdC.storageMode = MTLStorageModeShared;
            id<MTLTensor> tC = [device newTensorWithDescriptor:tdC error:&error];

            id<MTLBuffer> bufAct = [device newBufferWithLength:sizeof(float) * static_cast<size_t>(M) options:MTLResourceStorageModeShared];
            float *actPtr = static_cast<float *>(bufAct.contents);
            for (NSInteger m = 0; m < M; ++m) actPtr[m] = 0.05f * static_cast<float>((m % 5) + 1);
            id<MTLBuffer> bufGelu = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
            *static_cast<uint32_t *>(bufGelu.contents) = 0u;

            MTLResidencySetDescriptor *rd = [[MTLResidencySetDescriptor alloc] init];
            rd.initialCapacity = 8;
            id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rd error:&error];
            id<MTLAllocation> allocs[6] = {mmapBuf, tA, tB, tC, bufAct, bufGelu};
            [rs addAllocations:allocs count:6];
            [rs commit];
            [queue addResidencySet:rs];

            [argTable setResource:tA.gpuResourceID atBufferIndex:0];
            [argTable setResource:tB.gpuResourceID atBufferIndex:1];
            [argTable setResource:tC.gpuResourceID atBufferIndex:2];
            [argTable setAddress:bufAct.gpuAddress atIndex:3];
            [argTable setAddress:(mmapBuf.gpuAddress + fineOff) atIndex:4];
            [argTable setAddress:bufGelu.gpuAddress atIndex:5];

            [allocator reset];
            [cb beginCommandBufferWithAllocator:allocator];
            [cb useResidencySet:rs];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoW8];
            [enc setArgumentTable:argTable];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(N / 64), static_cast<NSUInteger>(M / 64), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb endCommandBuffer];

            NSString *dispatchErr = nil;
            bool ok = commitAndWaitSync(queue, cb, &dispatchErr);
            [queue removeResidencySet:rs];
            if (!ok) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"W8A8 UPCM GPU dispatch failed: %@", dispatchErr]);
                return report;
            }

            std::vector<uint16_t> hostC(static_cast<size_t>(M * N), 0);
            [tC getBytes:hostC.data() strides:makeExtents2D(1, N) fromSliceOrigin:makeExtents2D(0, 0) sliceDimensions:makeExtents2D(N, M)];

            const int8_t *wPtr = reinterpret_cast<const int8_t *>(bytes + dataOff);
            const float *chPtr = reinterpret_cast<const float *>(bytes + fineOff);
            const NSInteger sampleRows[] = {0, 1, 7, 15, 31, 47, 63};
            double maxErr = 0.0;
            for (NSInteger m : sampleRows) {
                for (NSInteger n = 0; n < N; ++n) {
                    int32_t acc = 0;
                    for (NSInteger k = 0; k < K; ++k) {
                        acc += static_cast<int32_t>(hostA[static_cast<size_t>(m * K + k)])
                             * static_cast<int32_t>(wPtr[static_cast<size_t>(n * K + k)]);
                    }
                    float expectedBF = bf16ToFloat(floatToBF16(static_cast<float>(acc) * actPtr[m] * chPtr[n]));
                    float observed = bf16ToFloat(hostC[static_cast<size_t>(m * N + n)]);
                    maxErr = std::max(maxErr, static_cast<double>(std::fabs(observed - expectedBF)));
                }
            }
            report.w8a8MaxAbsError = maxErr;
            report.w8a8Passed = (maxErr <= 1e-3);
        } else {
            report.w8a8Passed = true;
        }

        // ---------------------------------------------------------------------
        // Test B: Zero-copy INT4 out of UPCM mmap buffer:
        //   - scale_bytes == 0 -> Compact Hybrid FWHT-128 W4A8 (`int8 x int4 -> int32`, 25.7 TOPS)
        //   - scale_bytes  > 0 -> Dual-Scale W4A16-BF16(UE8M0 blk-32)
        // ---------------------------------------------------------------------
        if (w4a16TensorNameUTF8 && w4a16TensorNameUTF8[0] != '\0') {
            NSDictionary *meta = tensorMap[@(w4a16TensorNameUTF8)];
            if (!meta) {
                copyErr(report.errorMessage, [NSString stringWithFormat:@"Tensor '%s' not found in UPCM manifest.", w4a16TensorNameUTF8]);
                return report;
            }
            testedAny = true;
            id rawShape = meta[@"shape"]; // [K, N]
            if (![rawShape isKindOfClass:[NSArray class]] || [(NSArray *)rawShape count] != 2) {
                copyErr(report.errorMessage, @"Invalid INT4 tensor shape in UPCM manifest.");
                return report;
            }
            NSArray<NSNumber *> *shape = rawShape;
            const NSInteger K = shape[0].integerValue;
            const NSInteger N = shape[1].integerValue;
            const NSInteger M = 64;
            const NSUInteger dataOff = [meta[@"data_offset"] unsignedLongValue];
            const NSUInteger scaleOff = [meta[@"scale_offset"] unsignedLongValue];
            const NSUInteger scaleBytes = [meta[@"scale_bytes"] unsignedLongValue];
            const NSUInteger fineOff = [meta[@"fine_scale_offset"] unsignedLongValue];

            if (K <= 0 || N <= 0 || (K % 64) != 0 || (N % 64) != 0 || (dataOff % 16384u) != 0) {
                copyErr(report.errorMessage, @"INT4 tensor dimensions invalid or data_offset not 16 KiB aligned.");
                return report;
            }
            const NSUInteger rawTensorBytes = (static_cast<NSUInteger>(K) * static_cast<NSUInteger>(N)) / 2u;
            const NSUInteger subLen = ((rawTensorBytes + 16383u) / 16384u) * 16384u;
            const uint64_t reqScaleBytes = (scaleBytes > 0) ? (static_cast<uint64_t>(N) * static_cast<uint64_t>(K / 32)) : 0ull;
            if (!checkSpan(dataOff, subLen, pageAlignedSize) ||
                !checkSpan(dataOff, rawTensorBytes, fileSize) ||
                !checkSpan(fineOff, static_cast<uint64_t>(N) * sizeof(float), fileSize) ||
                (scaleBytes > 0 && (scaleOff < dataOff || !checkSpan(scaleOff, reqScaleBytes, fileSize) ||
                                    !checkSpan(scaleOff - dataOff, reqScaleBytes, subLen)))) {
                copyErr(report.errorMessage, @"INT4 tensor or scale offsets exceed UPCM bounds.");
                return report;
            }
            id<MTLBuffer> ownerRef = mmapBuf;
            id<MTLBuffer> w4SliceBuf = [device newBufferWithBytesNoCopy:const_cast<uint8_t *>(bytes + dataOff)
                                                                 length:subLen
                                                                options:MTLResourceStorageModeShared
                                                            deallocator:^(void *ptr, NSUInteger len) {
                                                                (void)ptr; (void)len; (void)ownerRef;
                                                            }];
            if (!w4SliceBuf) {
                copyErr(report.errorMessage, @"Zero-copy W4 slice MTLBuffer creation failed.");
                return report;
            }

            if (scaleBytes == 0) {
                // Single-plane unscaled INT4 (`int8_t x int4b_format -> int32_t`)
                MTLTensorDescriptor *tdB = [[MTLTensorDescriptor alloc] init];
                tdB.dataType = MTLTensorDataTypeInt4;
                tdB.dimensions = makeExtents2D(K, N);
                tdB.strides = makeExtents2D(1, K);
                tdB.usage = MTLTensorUsageCompute;
                tdB.storageMode = MTLStorageModeShared;
                id<MTLTensor> tB = [w4SliceBuf newTensorWithDescriptor:tdB offset:0 error:&error];
                if (!tB) {
                    copyErr(report.errorMessage, [NSString stringWithFormat:@"Zero-copy W4A8 tensor bind failed: %@", error.localizedDescription]);
                    return report;
                }

                MTLTensorDescriptor *tdA = [[MTLTensorDescriptor alloc] init];
                tdA.dataType = MTLTensorDataTypeInt8;
                tdA.dimensions = makeExtents2D(K, M);
                tdA.usage = MTLTensorUsageCompute;
                tdA.storageMode = MTLStorageModeShared;
                id<MTLTensor> tA = [device newTensorWithDescriptor:tdA error:&error];

                std::vector<int8_t> hostA(static_cast<size_t>(M * K));
                for (NSInteger m = 0; m < M; ++m) {
                    for (NSInteger k = 0; k < K; ++k) {
                        hostA[static_cast<size_t>(m * K + k)] = static_cast<int8_t>(((m * 7 + k * 3) % 11) - 5);
                    }
                }
                [tA replaceSliceOrigin:makeExtents2D(0, 0) sliceDimensions:makeExtents2D(K, M) withBytes:hostA.data() strides:makeExtents2D(1, K)];

                MTLTensorDescriptor *tdC = [[MTLTensorDescriptor alloc] init];
                tdC.dataType = MTLTensorDataTypeBFloat16;
                tdC.dimensions = makeExtents2D(N, M);
                tdC.usage = MTLTensorUsageCompute;
                tdC.storageMode = MTLStorageModeShared;
                id<MTLTensor> tC = [device newTensorWithDescriptor:tdC error:&error];

                id<MTLBuffer> bufAct = [device newBufferWithLength:sizeof(float) * static_cast<size_t>(M) options:MTLResourceStorageModeShared];
                float *actPtr = static_cast<float *>(bufAct.contents);
                for (NSInteger m = 0; m < M; ++m) actPtr[m] = 0.05f * static_cast<float>((m % 5) + 1);

                MTLResidencySetDescriptor *rd = [[MTLResidencySetDescriptor alloc] init];
                rd.initialCapacity = 8;
                id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rd error:&error];
                id<MTLAllocation> allocs[6] = {mmapBuf, w4SliceBuf, tA, tB, tC, bufAct};
                [rs addAllocations:allocs count:6];
                [rs commit];
                [queue addResidencySet:rs];

                [argTable setResource:tA.gpuResourceID atBufferIndex:0];
                [argTable setResource:tB.gpuResourceID atBufferIndex:1];
                [argTable setResource:tC.gpuResourceID atBufferIndex:2];
                [argTable setAddress:bufAct.gpuAddress atIndex:3];
                [argTable setAddress:(mmapBuf.gpuAddress + fineOff) atIndex:4];

                [allocator reset];
                [cb beginCommandBufferWithAllocator:allocator];
                [cb useResidencySet:rs];
                id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoW4A8];
                [enc setArgumentTable:argTable];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(N / 64), static_cast<NSUInteger>(M / 64), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb endCommandBuffer];

                NSString *dispatchErr = nil;
                bool ok = commitAndWaitSync(queue, cb, &dispatchErr);
                [queue removeResidencySet:rs];
                if (!ok) {
                    copyErr(report.errorMessage, [NSString stringWithFormat:@"W4A8 UPCM GPU dispatch failed: %@", dispatchErr]);
                    return report;
                }

                std::vector<uint16_t> hostC(static_cast<size_t>(M * N), 0);
                [tC getBytes:hostC.data() strides:makeExtents2D(1, N) fromSliceOrigin:makeExtents2D(0, 0) sliceDimensions:makeExtents2D(N, M)];

                const uint8_t *wPacked = bytes + dataOff;
                const float *chPtr = reinterpret_cast<const float *>(bytes + fineOff);
                const NSInteger sampleRows[] = {0, 1, 7, 15, 31, 47, 63};
                double maxErr = 0.0;
                for (NSInteger m : sampleRows) {
                    for (NSInteger n = 0; n < N; ++n) {
                        int32_t acc = 0;
                        for (NSInteger k = 0; k < K; ++k) {
                            uint8_t packedByte = wPacked[static_cast<size_t>(n * (K / 2) + (k / 2))];
                            int8_t q = decodeInt4(packedByte, static_cast<int>(k & 1));
                            acc += static_cast<int32_t>(hostA[static_cast<size_t>(m * K + k)]) * static_cast<int32_t>(q);
                        }
                        float expectedBF = bf16ToFloat(floatToBF16(static_cast<float>(acc) * actPtr[m] * chPtr[n]));
                        float observed = bf16ToFloat(hostC[static_cast<size_t>(m * N + n)]);
                        maxErr = std::max(maxErr, static_cast<double>(std::fabs(observed - expectedBF)));
                    }
                }
                report.w4a16MaxAbsError = maxErr;
                report.w4a16Passed = (maxErr <= 1e-3);
            } else {
                // Multi-plane Dual-Scale W4A16-BF16(UE8M0 blk-32)
                MTLTensorAuxiliaryPlaneDescriptor *sp = [[MTLTensorAuxiliaryPlaneDescriptor alloc] init];
                sp.dataType = MTLTensorDataTypeMetalFloat8UE8M0;
                sp.blockFactors = makeExtents2D(32, 1);
                MTLTensorAuxiliaryPlaneDescriptorMap *am = [[MTLTensorAuxiliaryPlaneDescriptorMap alloc] init];
                [am setDescriptor:sp forPlane:MTLTensorPlaneTypeScales];

                MTLTensorDescriptor *tdB = [[MTLTensorDescriptor alloc] init];
                tdB.dataType = MTLTensorDataTypeInt4;
                tdB.dimensions = makeExtents2D(K, N);
                tdB.strides = makeExtents2D(1, K);
                tdB.usage = MTLTensorUsageCompute;
                tdB.storageMode = MTLStorageModeShared;
                tdB.auxiliaryPlanes = am;

                MTLTensorBufferAttachments *att = [[MTLTensorBufferAttachments alloc] init];
                [att setBuffer:w4SliceBuf offset:0 forPlane:MTLTensorPlaneTypeData];
                [att setBuffer:w4SliceBuf offset:(scaleOff - dataOff) forPlane:MTLTensorPlaneTypeScales];
                id<MTLTensor> tB = [device newTensorWithDescriptor:tdB attachments:att error:&error];
                if (!tB) {
                    copyErr(report.errorMessage, [NSString stringWithFormat:@"Zero-copy W4A16(UE8M0) tensor bind failed: %@", error.localizedDescription]);
                    return report;
                }

                MTLTensorDescriptor *tdA = [[MTLTensorDescriptor alloc] init];
                tdA.dataType = MTLTensorDataTypeBFloat16;
                tdA.dimensions = makeExtents2D(K, M);
                tdA.usage = MTLTensorUsageCompute;
                tdA.storageMode = MTLStorageModeShared;
                id<MTLTensor> tA = [device newTensorWithDescriptor:tdA error:&error];

                std::vector<uint16_t> hostA(static_cast<size_t>(M * K));
                for (NSInteger m = 0; m < M; ++m) {
                    for (NSInteger k = 0; k < K; ++k) {
                        float val = static_cast<float>(((m * 5 + k * 3) % 9) - 4) * 0.25f;
                        hostA[static_cast<size_t>(m * K + k)] = floatToBF16(val);
                    }
                }
                [tA replaceSliceOrigin:makeExtents2D(0, 0) sliceDimensions:makeExtents2D(K, M) withBytes:hostA.data() strides:makeExtents2D(1, K)];

                MTLTensorDescriptor *tdC = [[MTLTensorDescriptor alloc] init];
                tdC.dataType = MTLTensorDataTypeBFloat16;
                tdC.dimensions = makeExtents2D(N, M);
                tdC.usage = MTLTensorUsageCompute;
                tdC.storageMode = MTLStorageModeShared;
                id<MTLTensor> tC = [device newTensorWithDescriptor:tdC error:&error];

                MTLResidencySetDescriptor *rd = [[MTLResidencySetDescriptor alloc] init];
                rd.initialCapacity = 8;
                id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rd error:&error];
                id<MTLAllocation> allocs[5] = {mmapBuf, w4SliceBuf, tA, tB, tC};
                [rs addAllocations:allocs count:5];
                [rs commit];
                [queue addResidencySet:rs];

                [argTable setResource:tA.gpuResourceID atBufferIndex:0];
                [argTable setResource:tB.gpuResourceID atBufferIndex:1];
                [argTable setResource:tC.gpuResourceID atBufferIndex:2];
                [argTable setAddress:(mmapBuf.gpuAddress + fineOff) atIndex:3];

                [allocator reset];
                [cb beginCommandBufferWithAllocator:allocator];
                [cb useResidencySet:rs];
                id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoW4];
                [enc setArgumentTable:argTable];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(N / 64), static_cast<NSUInteger>(M / 64), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb endCommandBuffer];

                NSString *dispatchErr = nil;
                bool ok = commitAndWaitSync(queue, cb, &dispatchErr);
                [queue removeResidencySet:rs];
                if (!ok) {
                    copyErr(report.errorMessage, [NSString stringWithFormat:@"W4A16 UPCM GPU dispatch failed: %@", dispatchErr]);
                    return report;
                }

                std::vector<uint16_t> hostC(static_cast<size_t>(M * N), 0);
                [tC getBytes:hostC.data() strides:makeExtents2D(1, N) fromSliceOrigin:makeExtents2D(0, 0) sliceDimensions:makeExtents2D(N, M)];

                const uint8_t *wPacked = bytes + dataOff;
                const uint8_t *wScales = bytes + scaleOff;
                const float *chPtr = reinterpret_cast<const float *>(bytes + fineOff);
                const NSInteger scaleCols = K / 32;
                const NSInteger sampleRows[] = {0, 1, 7, 15, 31, 47, 63};
                double maxErr = 0.0;
                for (NSInteger m : sampleRows) {
                    for (NSInteger n = 0; n < N; ++n) {
                        float acc = 0.0f;
                        for (NSInteger k = 0; k < K; ++k) {
                            float aVal = bf16ToFloat(hostA[static_cast<size_t>(m * K + k)]);
                            uint8_t packedByte = wPacked[static_cast<size_t>(n * (K / 2) + (k / 2))];
                            int8_t q = decodeInt4(packedByte, static_cast<int>(k & 1));
                            uint8_t expByte = wScales[static_cast<size_t>(n * scaleCols + (k / 32))];
                            float s = std::ldexp(1.0f, static_cast<int>(expByte) - 127);
                            acc += aVal * (static_cast<float>(q) * s);
                        }
                        float expected = bf16ToFloat(floatToBF16(acc * chPtr[n]));
                        float observed = bf16ToFloat(hostC[static_cast<size_t>(m * N + n)]);
                        maxErr = std::max(maxErr, static_cast<double>(std::fabs(observed - expected)));
                    }
                }
                report.w4a16MaxAbsError = maxErr;
                report.w4a16Passed = (maxErr <= 1e-2);
            }
        } else {
            report.w4a16Passed = true;
        }

        report.succeeded = testedAny && report.w8a8Passed && report.w4a16Passed;
        if (!report.succeeded && report.errorMessage[0] == '\0') {
            copyErr(
                report.errorMessage,
                [NSString stringWithFormat:@"UPCM GPU parity failed (w8=%d err=%.5f, w4=%d err=%.5f)",
                 report.w8a8Passed, report.w8a8MaxAbsError, report.w4a16Passed, report.w4a16MaxAbsError]
            );
        }
    }
    return report;
}

#else /* TARGET_OS_SIMULATOR */

#include <cstdio>

UpcelloUPCMRoundtripReport upcello_verify_upcm_gpu_roundtrip(
    const char * /* upcmFilePathUTF8 */,
    const char * /* mslSourceUTF8 */,
    const char * /* w8a8TensorNameUTF8 */,
    const char * /* w4a16TensorNameUTF8 */
) {
    UpcelloUPCMRoundtripReport report{};
    std::snprintf(
        report.errorMessage,
        sizeof(report.errorMessage),
        "Metal 4.1 Apple10 GPU hardware is unavailable in the iOS Simulator."
    );
    return report;
}

#endif /* !TARGET_OS_SIMULATOR */
