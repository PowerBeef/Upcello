#import "CUpcelloMetal4.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <TargetConditionals.h>

#if !TARGET_OS_SIMULATOR

#if TARGET_OS_IPHONE
#import <os/proc.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

inline uint16_t floatToBF16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC0u;
    }
    // Round to nearest even
    uint32_t roundingBias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + roundingBias) >> 16);
}

inline float bf16ToFloat(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline void copyError(char dst[512], NSString *msg) {
    const char *cstr = msg ? msg.UTF8String : "Unknown Metal 4 error";
    if (!cstr) {
        cstr = "Unknown Metal 4 error";
    }
    std::snprintf(dst, 512, "%s", cstr);
}

inline MTLTensorExtents *makeExtents2D(NSInteger d0, NSInteger d1) {
    NSInteger vals[2] = {d0, d1};
    return [[MTLTensorExtents alloc] initWithRank:2 values:vals];
}

struct DispatchFeedback {
    bool ok = false;
    double gpuSeconds = 0.0;
    NSString *errorText = nil;
};

DispatchFeedback commitAndWait(
    id<MTL4CommandQueue> queue,
    id<MTL4CommandBuffer> commandBuffer
) {
    __block DispatchFeedback out;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
        if (feedback.error != nil) {
            out.ok = false;
            out.errorText = feedback.error.localizedDescription;
        } else {
            out.ok = true;
            out.gpuSeconds = feedback.GPUEndTime - feedback.GPUStartTime;
        }
        dispatch_semaphore_signal(sem);
    }];
    id<MTL4CommandBuffer> cbs[1] = {commandBuffer};
    [queue commit:cbs count:1 options:opts];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    return out;
}

} // namespace

UpcelloHardwareProbeResult upcello_probe_hardware(void) {
    UpcelloHardwareProbeResult result{};
    @autoreleasepool {
        result.physicalMemoryBytes = [NSProcessInfo processInfo].physicalMemory;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            return result;
        }
        result.hasDefaultDevice = true;
        result.supportsApple10 = [device supportsFamily:MTLGPUFamilyApple10];
        result.supportsApple11 = [device supportsFamily:MTLGPUFamilyApple11];
        result.supportsMetal4 = [device supportsFamily:MTLGPUFamilyMetal4];
        result.recommendedMaxWorkingSetBytes = device.recommendedMaxWorkingSetSize;
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
        result.availableProcMemoryBytes = static_cast<uint64_t>(os_proc_available_memory());
#else
        result.availableProcMemoryBytes = device.recommendedMaxWorkingSetSize;
#endif
        const char *name = device.name.UTF8String;
        if (name) {
            std::snprintf(result.deviceName, sizeof(result.deviceName), "%s", name);
        }
    }
    return result;
}

UpcelloMetal4SmokeReport upcello_run_metal4_smoke(
    const char *mslSourceUTF8,
    bool runBenchmarks
) {
    UpcelloMetal4SmokeReport report{};
    @autoreleasepool {
        if (!mslSourceUTF8 || mslSourceUTF8[0] == '\0') {
            copyError(report.errorMessage, @"MSL source was empty.");
            return report;
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            copyError(report.errorMessage, @"MTLCreateSystemDefaultDevice returned nil.");
            return report;
        }
        if (![device supportsFamily:MTLGPUFamilyApple10] || ![device supportsFamily:MTLGPUFamilyMetal4]) {
            copyError(report.errorMessage, @"Device does not meet Apple10 + Metal 4 hardware floor.");
            return report;
        }

        NSError *error = nil;
        MTLCompileOptions *compileOptions = [[MTLCompileOptions alloc] init];
        compileOptions.languageVersion = MTLLanguageVersion4_1;

        NSString *source = [NSString stringWithUTF8String:mslSourceUTF8];
        id<MTLLibrary> library = [device newLibraryWithSource:source options:compileOptions error:&error];
        if (!library) {
            copyError(report.errorMessage, [NSString stringWithFormat:@"MSL 4.1 compile failed: %@", error.localizedDescription]);
            return report;
        }

        MTL4CompilerDescriptor *compilerDesc = [[MTL4CompilerDescriptor alloc] init];
        compilerDesc.label = @"UpcelloSmokeCompiler";
        id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:compilerDesc error:&error];
        if (!compiler) {
            copyError(report.errorMessage, [NSString stringWithFormat:@"MTL4Compiler creation failed: %@", error.localizedDescription]);
            return report;
        }

        auto makePipeline = ^id<MTLComputePipelineState>(NSString *fnName, NSError **outErr) {
            MTL4LibraryFunctionDescriptor *fnDesc = [[MTL4LibraryFunctionDescriptor alloc] init];
            fnDesc.library = library;
            fnDesc.name = fnName;
            MTL4ComputePipelineDescriptor *pipeDesc = [[MTL4ComputePipelineDescriptor alloc] init];
            pipeDesc.computeFunctionDescriptor = fnDesc;
            pipeDesc.requiredThreadsPerThreadgroup = MTLSizeMake(128, 1, 1);
            return [compiler newComputePipelineStateWithDescriptor:pipeDesc compilerTaskOptions:nil error:outErr];
        };

        id<MTLComputePipelineState> psoW8A8 = makePipeline(@"upcello_smoke_matmul_w8a8", &error);
        if (!psoW8A8) {
            copyError(report.errorMessage, [NSString stringWithFormat:@"W8A8 PSO failed: %@", error.localizedDescription]);
            return report;
        }

        id<MTLComputePipelineState> psoW4A16 = makePipeline(@"upcello_smoke_matmul_w4a16_bf16", &error);
        if (!psoW4A16) {
            copyError(report.errorMessage, [NSString stringWithFormat:@"W4A16 PSO failed: %@", error.localizedDescription]);
            return report;
        }

        MTL4CommandQueueDescriptor *queueDesc = [[MTL4CommandQueueDescriptor alloc] init];
        queueDesc.label = @"UpcelloSmokeQueue";
        id<MTL4CommandQueue> queue = [device newMTL4CommandQueueWithDescriptor:queueDesc error:&error];
        if (!queue) {
            copyError(report.errorMessage, [NSString stringWithFormat:@"MTL4CommandQueue failed: %@", error.localizedDescription]);
            return report;
        }

        MTL4CommandAllocatorDescriptor *allocDesc = [[MTL4CommandAllocatorDescriptor alloc] init];
        allocDesc.label = @"UpcelloSmokeAllocator";
        id<MTL4CommandAllocator> allocator = [device newCommandAllocatorWithDescriptor:allocDesc error:&error];
        if (!allocator) {
            copyError(report.errorMessage, [NSString stringWithFormat:@"MTL4CommandAllocator failed: %@", error.localizedDescription]);
            return report;
        }

        MTL4ArgumentTableDescriptor *argDesc = [[MTL4ArgumentTableDescriptor alloc] init];
        argDesc.maxBufferBindCount = 8;
        argDesc.initializeBindings = YES;
        argDesc.label = @"UpcelloSmokeArgTable";
        id<MTL4ArgumentTable> argTable = [device newArgumentTableWithDescriptor:argDesc error:&error];
        if (!argTable) {
            copyError(report.errorMessage, [NSString stringWithFormat:@"MTL4ArgumentTable failed: %@", error.localizedDescription]);
            return report;
        }

        id<MTL4CommandBuffer> commandBuffer = [device newCommandBuffer];
        if (!commandBuffer) {
            copyError(report.errorMessage, @"newCommandBuffer returned nil.");
            return report;
        }

        // ---------------------------------------------------------------------
        // 1. Numerical Verification: W8A8 (int8 x int8 -> int32) + Non-uniform Scales + Exact GELU
        // ---------------------------------------------------------------------
        {
            const NSInteger M = 64, N = 64, K = 256;

            auto makeTensor = ^id<MTLTensor>(MTLTensorDataType dt, NSInteger d0, NSInteger d1, NSError **outErr) {
                MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
                td.dataType = dt;
                td.dimensions = makeExtents2D(d0, d1);
                td.usage = MTLTensorUsageCompute;
                td.storageMode = MTLStorageModeShared;
                return [device newTensorWithDescriptor:td error:outErr];
            };

            id<MTLTensor> tA = makeTensor(MTLTensorDataTypeInt8, K, M, &error);
            id<MTLTensor> tB = makeTensor(MTLTensorDataTypeInt8, K, N, &error);
            id<MTLTensor> tC = makeTensor(MTLTensorDataTypeBFloat16, N, M, &error);
            if (!tA || !tB || !tC) {
                copyError(report.errorMessage, [NSString stringWithFormat:@"W8A8 tensor creation failed: %@", error.localizedDescription]);
                return report;
            }

            std::vector<int8_t> hostA(static_cast<size_t>(M * K));
            std::vector<int8_t> hostB(static_cast<size_t>(N * K), 1);
            for (NSInteger m = 0; m < M; ++m) {
                for (NSInteger k = 0; k < K; ++k) {
                    hostA[static_cast<size_t>(m * K + k)] = (k % 2 == 0) ? 1 : 2;
                }
            }
            [tA replaceSliceOrigin:makeExtents2D(0, 0)
                   sliceDimensions:makeExtents2D(K, M)
                         withBytes:hostA.data()
                           strides:makeExtents2D(1, K)];
            [tB replaceSliceOrigin:makeExtents2D(0, 0)
                   sliceDimensions:makeExtents2D(K, N)
                         withBytes:hostB.data()
                           strides:makeExtents2D(1, K)];

            id<MTLBuffer> bufActScale = [device newBufferWithLength:sizeof(float) * M options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufChScale = [device newBufferWithLength:sizeof(float) * N options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufApplyGelu = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
            float *actPtr = static_cast<float *>(bufActScale.contents);
            float *chPtr = static_cast<float *>(bufChScale.contents);
            for (NSInteger m = 0; m < M; ++m) actPtr[m] = 0.01f * static_cast<float>(m + 1);
            for (NSInteger n = 0; n < N; ++n) chPtr[n] = 0.02f * static_cast<float>(n + 1);
            *static_cast<uint32_t *>(bufApplyGelu.contents) = 0u;

            MTLResidencySetDescriptor *resDesc = [[MTLResidencySetDescriptor alloc] init];
            resDesc.initialCapacity = 8;
            id<MTLResidencySet> resSet = [device newResidencySetWithDescriptor:resDesc error:&error];
            id<MTLAllocation> allocs[6] = {tA, tB, tC, bufActScale, bufChScale, bufApplyGelu};
            [resSet addAllocations:allocs count:6];
            [resSet commit];
            [queue addResidencySet:resSet];

            [argTable setResource:tA.gpuResourceID atBufferIndex:0];
            [argTable setResource:tB.gpuResourceID atBufferIndex:1];
            [argTable setResource:tC.gpuResourceID atBufferIndex:2];
            [argTable setAddress:bufActScale.gpuAddress atIndex:3];
            [argTable setAddress:bufChScale.gpuAddress atIndex:4];
            [argTable setAddress:bufApplyGelu.gpuAddress atIndex:5];

            [allocator reset];
            [commandBuffer beginCommandBufferWithAllocator:allocator];
            [commandBuffer useResidencySet:resSet];
            id<MTL4ComputeCommandEncoder> enc = [commandBuffer computeCommandEncoder];
            [enc setComputePipelineState:psoW8A8];
            [enc setArgumentTable:argTable];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [commandBuffer endCommandBuffer];

            DispatchFeedback fb = commitAndWait(queue, commandBuffer);
            if (!fb.ok) {
                copyError(report.errorMessage, [NSString stringWithFormat:@"W8A8 dispatch failed: %@", fb.errorText]);
                [queue removeResidencySet:resSet];
                return report;
            }

            std::vector<uint16_t> hostC(static_cast<size_t>(M * N), 0);
            [tC getBytes:hostC.data()
                 strides:makeExtents2D(1, N)
         fromSliceOrigin:makeExtents2D(0, 0)
         sliceDimensions:makeExtents2D(N, M)];

            double maxErr = 0.0;
            for (NSInteger m = 0; m < M; ++m) {
                for (NSInteger n = 0; n < N; ++n) {
                    float expectedF = 384.0f * actPtr[m] * chPtr[n];
                    float expectedBF = bf16ToFloat(floatToBF16(expectedF));
                    float observed = bf16ToFloat(hostC[static_cast<size_t>(m * N + n)]);
                    maxErr = std::max(maxErr, static_cast<double>(std::fabs(observed - expectedBF)));
                }
            }
            report.w8a8MaxAbsError = maxErr;
            report.w8a8BitExact = (maxErr <= 0.0625);

            // Second pass: Exact erf GELU check across negative/zero/positive inputs
            std::fill(hostA.begin(), hostA.end(), 1);
            [tA replaceSliceOrigin:makeExtents2D(0, 0)
                   sliceDimensions:makeExtents2D(K, M)
                         withBytes:hostA.data()
                           strides:makeExtents2D(1, K)];
            for (NSInteger m = 0; m < M; ++m) actPtr[m] = 1.0f / static_cast<float>(K);
            const float probeVals[8] = {-3.0f, -2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.5f};
            for (NSInteger n = 0; n < N; ++n) chPtr[n] = probeVals[n % 8];
            *static_cast<uint32_t *>(bufApplyGelu.contents) = 1u;

            [allocator reset];
            [commandBuffer beginCommandBufferWithAllocator:allocator];
            [commandBuffer useResidencySet:resSet];
            enc = [commandBuffer computeCommandEncoder];
            [enc setComputePipelineState:psoW8A8];
            [enc setArgumentTable:argTable];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [commandBuffer endCommandBuffer];

            fb = commitAndWait(queue, commandBuffer);
            [queue removeResidencySet:resSet];
            if (!fb.ok) {
                copyError(report.errorMessage, [NSString stringWithFormat:@"GELU dispatch failed: %@", fb.errorText]);
                return report;
            }

            [tC getBytes:hostC.data()
                 strides:makeExtents2D(1, N)
         fromSliceOrigin:makeExtents2D(0, 0)
         sliceDimensions:makeExtents2D(N, M)];

            bool geluOk = true;
            for (NSInteger n = 0; n < 8; ++n) {
                float x = probeVals[n];
                float ref = 0.5f * x * (1.0f + std::erf(x * 0.7071067811865475244f));
                float expectedBF = bf16ToFloat(floatToBF16(ref));
                float observed = bf16ToFloat(hostC[static_cast<size_t>(n)]);
                if (std::fabs(observed - expectedBF) > 0.02f) {
                    geluOk = false;
                }
            }
            report.erfGeluExact = geluOk;
        }

        // ---------------------------------------------------------------------
        // 2. Numerical Verification: Dual-Scale W4A16-BF16 (UE8M0 blk-32 across 7 scale rows!)
        // ---------------------------------------------------------------------
        {
            const NSInteger M = 64, N = 64, K = 256;
            const NSInteger scaleCols = K / 32; // 8

            MTLTensorDescriptor *tdA = [[MTLTensorDescriptor alloc] init];
            tdA.dataType = MTLTensorDataTypeBFloat16;
            tdA.dimensions = makeExtents2D(K, M);
            tdA.usage = MTLTensorUsageCompute;
            tdA.storageMode = MTLStorageModeShared;
            id<MTLTensor> tA = [device newTensorWithDescriptor:tdA error:&error];

            MTLTensorAuxiliaryPlaneDescriptor *scalePlane = [[MTLTensorAuxiliaryPlaneDescriptor alloc] init];
            scalePlane.dataType = MTLTensorDataTypeMetalFloat8UE8M0;
            scalePlane.blockFactors = makeExtents2D(32, 1);

            MTLTensorAuxiliaryPlaneDescriptorMap *auxMap = [[MTLTensorAuxiliaryPlaneDescriptorMap alloc] init];
            [auxMap setDescriptor:scalePlane forPlane:MTLTensorPlaneTypeScales];

            MTLTensorDescriptor *tdB = [[MTLTensorDescriptor alloc] init];
            tdB.dataType = MTLTensorDataTypeInt4;
            tdB.dimensions = makeExtents2D(K, N);
            tdB.usage = MTLTensorUsageCompute;
            tdB.storageMode = MTLStorageModeShared;
            tdB.auxiliaryPlanes = auxMap;
            id<MTLTensor> tB = [device newTensorWithDescriptor:tdB error:&error];

            MTLTensorDescriptor *tdC = [[MTLTensorDescriptor alloc] init];
            tdC.dataType = MTLTensorDataTypeBFloat16;
            tdC.dimensions = makeExtents2D(N, M);
            tdC.usage = MTLTensorUsageCompute;
            tdC.storageMode = MTLStorageModeShared;
            id<MTLTensor> tC = [device newTensorWithDescriptor:tdC error:&error];

            if (!tA || !tB || !tC) {
                copyError(report.errorMessage, [NSString stringWithFormat:@"W4A16 tensor creation failed: %@", error.localizedDescription]);
                return report;
            }

            std::vector<uint16_t> hostA(static_cast<size_t>(M * K), floatToBF16(2.0f));
            [tA replaceSliceOrigin:makeExtents2D(0, 0)
                   sliceDimensions:makeExtents2D(K, M)
                         withBytes:hostA.data()
                           strides:makeExtents2D(1, K)];

            // Int4 packed: 2 signed 4-bit elements (+2, +2) per byte = 0x22.
            std::vector<uint8_t> hostBData(static_cast<size_t>(N * (K / 2)), 0x22);
            [tB replaceSliceOrigin:makeExtents2D(0, 0)
                   sliceDimensions:makeExtents2D(K, N)
                             plane:MTLTensorPlaneTypeData
                         withBytes:hostBData.data()
                           strides:makeExtents2D(1, K)];

            // 7 distinct UE8M0 scale rows proving hardware block-32 scale application!
            std::vector<uint8_t> hostBScales(static_cast<size_t>(N * scaleCols), 127);
            const uint8_t rowExps[7] = {127, 128, 126, 125, 127, 120, 115};
            for (NSInteger r = 0; r < 7; ++r) {
                for (NSInteger c = 0; c < scaleCols; ++c) {
                    if (r == 4) {
                        const uint8_t mixed[4] = {127, 128, 126, 125};
                        hostBScales[static_cast<size_t>(r * scaleCols + c)] = mixed[c % 4];
                    } else {
                        hostBScales[static_cast<size_t>(r * scaleCols + c)] = rowExps[r];
                    }
                }
            }
            [tB replaceSliceOrigin:makeExtents2D(0, 0)
                   sliceDimensions:makeExtents2D(scaleCols, N)
                             plane:MTLTensorPlaneTypeScales
                         withBytes:hostBScales.data()
                           strides:makeExtents2D(1, scaleCols)];

            id<MTLBuffer> bufChScale = [device newBufferWithLength:sizeof(float) * N options:MTLResourceStorageModeShared];
            float *chPtr = static_cast<float *>(bufChScale.contents);
            for (NSInteger n = 0; n < N; ++n) chPtr[n] = 1.5f;

            MTLResidencySetDescriptor *resDesc = [[MTLResidencySetDescriptor alloc] init];
            resDesc.initialCapacity = 6;
            id<MTLResidencySet> resSet = [device newResidencySetWithDescriptor:resDesc error:&error];
            id<MTLAllocation> allocs[4] = {tA, tB, tC, bufChScale};
            [resSet addAllocations:allocs count:4];
            [resSet commit];
            [queue addResidencySet:resSet];

            [argTable setResource:tA.gpuResourceID atBufferIndex:0];
            [argTable setResource:tB.gpuResourceID atBufferIndex:1];
            [argTable setResource:tC.gpuResourceID atBufferIndex:2];
            [argTable setAddress:bufChScale.gpuAddress atIndex:3];

            [allocator reset];
            [commandBuffer beginCommandBufferWithAllocator:allocator];
            [commandBuffer useResidencySet:resSet];
            id<MTL4ComputeCommandEncoder> enc = [commandBuffer computeCommandEncoder];
            [enc setComputePipelineState:psoW4A16];
            [enc setArgumentTable:argTable];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [commandBuffer endCommandBuffer];

            DispatchFeedback fb = commitAndWait(queue, commandBuffer);
            [queue removeResidencySet:resSet];
            if (!fb.ok) {
                copyError(report.errorMessage, [NSString stringWithFormat:@"W4A16 dispatch failed: %@", fb.errorText]);
                return report;
            }

            std::vector<uint16_t> hostC(static_cast<size_t>(M * N), 0);
            [tC getBytes:hostC.data()
                 strides:makeExtents2D(1, N)
         fromSliceOrigin:makeExtents2D(0, 0)
         sliceDimensions:makeExtents2D(N, M)];

            // Expected for dot(2.0, +2) over K=256 = 1024 * scale * 1.5
            const float expectedRows[7] = {1536.0f, 3072.0f, 768.0f, 384.0f, 1440.0f, 12.0f, 0.375f};
            double maxErr = 0.0;
            for (NSInteger r = 0; r < 7; ++r) {
                float observed = bf16ToFloat(hostC[static_cast<size_t>(r)]);
                maxErr = std::max(maxErr, static_cast<double>(std::fabs(observed - expectedRows[r])));
            }
            report.w4a16MaxAbsError = maxErr;
            report.w4a16UE8M0BitExact = (maxErr <= 1e-3);
        }

        // ---------------------------------------------------------------------
        // 3. Optional Full Kandinsky DiT Shape Benchmark (M=4096, N=2560, K=2560 = 53.687 GFLOPs)
        // ---------------------------------------------------------------------
        if (runBenchmarks) {
            const NSInteger M = 4096, N = 2560, K = 2560;
            const double ops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);

            // Benchmark W8A8
            {
                auto makePrivateTensor = ^id<MTLTensor>(MTLTensorDataType dt, NSInteger d0, NSInteger d1) {
                    MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
                    td.dataType = dt;
                    td.dimensions = makeExtents2D(d0, d1);
                    td.usage = MTLTensorUsageCompute;
                    td.storageMode = MTLStorageModePrivate;
                    return [device newTensorWithDescriptor:td error:nil];
                };
                id<MTLTensor> tA = makePrivateTensor(MTLTensorDataTypeInt8, K, M);
                id<MTLTensor> tB = makePrivateTensor(MTLTensorDataTypeInt8, K, N);
                id<MTLTensor> tC = makePrivateTensor(MTLTensorDataTypeBFloat16, N, M);
                id<MTLBuffer> bufAct = [device newBufferWithLength:sizeof(float) * M options:MTLResourceStorageModeShared];
                id<MTLBuffer> bufCh = [device newBufferWithLength:sizeof(float) * N options:MTLResourceStorageModeShared];
                id<MTLBuffer> bufGelu = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                *static_cast<uint32_t *>(bufGelu.contents) = 0u;

                MTLResidencySetDescriptor *rd = [[MTLResidencySetDescriptor alloc] init];
                rd.initialCapacity = 8;
                id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rd error:nil];
                id<MTLAllocation> allocs[6] = {tA, tB, tC, bufAct, bufCh, bufGelu};
                [rs addAllocations:allocs count:6];
                [rs commit];
                [queue addResidencySet:rs];

                [argTable setResource:tA.gpuResourceID atBufferIndex:0];
                [argTable setResource:tB.gpuResourceID atBufferIndex:1];
                [argTable setResource:tC.gpuResourceID atBufferIndex:2];
                [argTable setAddress:bufAct.gpuAddress atIndex:3];
                [argTable setAddress:bufCh.gpuAddress atIndex:4];
                [argTable setAddress:bufGelu.gpuAddress atIndex:5];

                double bestSec = 1e9;
                for (int iter = 0; iter < 4; ++iter) {
                    [allocator reset];
                    [commandBuffer beginCommandBufferWithAllocator:allocator];
                    [commandBuffer useResidencySet:rs];
                    id<MTL4ComputeCommandEncoder> enc = [commandBuffer computeCommandEncoder];
                    [enc setComputePipelineState:psoW8A8];
                    [enc setArgumentTable:argTable];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(N / 64), static_cast<NSUInteger>(M / 64), 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding];
                    [commandBuffer endCommandBuffer];
                    DispatchFeedback fb = commitAndWait(queue, commandBuffer);
                    if (!fb.ok) {
                        copyError(report.errorMessage, [NSString stringWithFormat:@"W8A8 benchmark dispatch failed: %@", fb.errorText]);
                        break;
                    }
                    if (iter > 0 && fb.gpuSeconds > 0.0) {
                        bestSec = std::min(bestSec, fb.gpuSeconds);
                    }
                }
                [queue removeResidencySet:rs];
                if (bestSec < 1e8) {
                    report.w8a8GpuMilliseconds = bestSec * 1000.0;
                    report.w8a8BenchTOPS = (ops / bestSec) / 1e12;
                }
            }

            // Benchmark Dual-Scale W4A16-BF16(UE8M0)
            {
                MTLTensorDescriptor *tdA = [[MTLTensorDescriptor alloc] init];
                tdA.dataType = MTLTensorDataTypeBFloat16;
                tdA.dimensions = makeExtents2D(K, M);
                tdA.usage = MTLTensorUsageCompute;
                tdA.storageMode = MTLStorageModePrivate;
                id<MTLTensor> tA = [device newTensorWithDescriptor:tdA error:nil];

                MTLTensorAuxiliaryPlaneDescriptor *sp = [[MTLTensorAuxiliaryPlaneDescriptor alloc] init];
                sp.dataType = MTLTensorDataTypeMetalFloat8UE8M0;
                sp.blockFactors = makeExtents2D(32, 1);
                MTLTensorAuxiliaryPlaneDescriptorMap *am = [[MTLTensorAuxiliaryPlaneDescriptorMap alloc] init];
                [am setDescriptor:sp forPlane:MTLTensorPlaneTypeScales];

                MTLTensorDescriptor *tdB = [[MTLTensorDescriptor alloc] init];
                tdB.dataType = MTLTensorDataTypeInt4;
                tdB.dimensions = makeExtents2D(K, N);
                tdB.usage = MTLTensorUsageCompute;
                tdB.storageMode = MTLStorageModePrivate;
                tdB.auxiliaryPlanes = am;
                id<MTLTensor> tB = [device newTensorWithDescriptor:tdB error:nil];

                MTLTensorDescriptor *tdC = [[MTLTensorDescriptor alloc] init];
                tdC.dataType = MTLTensorDataTypeBFloat16;
                tdC.dimensions = makeExtents2D(N, M);
                tdC.usage = MTLTensorUsageCompute;
                tdC.storageMode = MTLStorageModePrivate;
                id<MTLTensor> tC = [device newTensorWithDescriptor:tdC error:nil];

                id<MTLBuffer> bufCh = [device newBufferWithLength:sizeof(float) * N options:MTLResourceStorageModeShared];

                MTLResidencySetDescriptor *rd = [[MTLResidencySetDescriptor alloc] init];
                rd.initialCapacity = 6;
                id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rd error:nil];
                id<MTLAllocation> allocs[4] = {tA, tB, tC, bufCh};
                [rs addAllocations:allocs count:4];
                [rs commit];
                [queue addResidencySet:rs];

                [argTable setResource:tA.gpuResourceID atBufferIndex:0];
                [argTable setResource:tB.gpuResourceID atBufferIndex:1];
                [argTable setResource:tC.gpuResourceID atBufferIndex:2];
                [argTable setAddress:bufCh.gpuAddress atIndex:3];

                double bestSec = 1e9;
                for (int iter = 0; iter < 4; ++iter) {
                    [allocator reset];
                    [commandBuffer beginCommandBufferWithAllocator:allocator];
                    [commandBuffer useResidencySet:rs];
                    id<MTL4ComputeCommandEncoder> enc = [commandBuffer computeCommandEncoder];
                    [enc setComputePipelineState:psoW4A16];
                    [enc setArgumentTable:argTable];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(N / 64), static_cast<NSUInteger>(M / 64), 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding];
                    [commandBuffer endCommandBuffer];
                    DispatchFeedback fb = commitAndWait(queue, commandBuffer);
                    if (!fb.ok) {
                        copyError(report.errorMessage, [NSString stringWithFormat:@"W4A16 benchmark dispatch failed: %@", fb.errorText]);
                        break;
                    }
                    if (iter > 0 && fb.gpuSeconds > 0.0) {
                        bestSec = std::min(bestSec, fb.gpuSeconds);
                    }
                }
                [queue removeResidencySet:rs];
                if (bestSec < 1e8) {
                    report.w4a16GpuMilliseconds = bestSec * 1000.0;
                    report.w4a16BenchTFLOPS = (ops / bestSec) / 1e12;
                }
            }
        }

        report.succeeded = report.w8a8BitExact && report.w4a16UE8M0BitExact && report.erfGeluExact && (report.errorMessage[0] == '\0');
        if (!report.succeeded && report.errorMessage[0] == '\0') {
            copyError(
                report.errorMessage,
                [NSString stringWithFormat:@"Numerical parity check failed (w8a8=%d maxErr=%.4f, w4a16=%d maxErr=%.4f, gelu=%d).",
                 report.w8a8BitExact, report.w8a8MaxAbsError, report.w4a16UE8M0BitExact, report.w4a16MaxAbsError, report.erfGeluExact]
            );
        }
    }
    return report;
}

#else /* TARGET_OS_SIMULATOR */

#include <cstdio>

UpcelloHardwareProbeResult upcello_probe_hardware(void) {
    UpcelloHardwareProbeResult result{};
    @autoreleasepool {
        result.physicalMemoryBytes = [NSProcessInfo processInfo].physicalMemory;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device != nil) {
            result.hasDefaultDevice = true;
            result.recommendedMaxWorkingSetBytes = device.recommendedMaxWorkingSetSize;
            result.availableProcMemoryBytes = device.recommendedMaxWorkingSetSize;
            const char *name = device.name.UTF8String;
            if (name != nullptr) {
                std::snprintf(result.deviceName, sizeof(result.deviceName), "%s", name);
            }
        } else {
            std::snprintf(result.deviceName, sizeof(result.deviceName), "iOS Simulator");
        }
        // iOS Simulator does not expose Metal 4.1 or Apple10 GPU hardware.
        result.supportsApple10 = false;
        result.supportsApple11 = false;
        result.supportsMetal4 = false;
    }
    return result;
}

UpcelloMetal4SmokeReport upcello_run_metal4_smoke(
    const char * /* mslSourceUTF8 */,
    bool /* runBenchmarks */
) {
    UpcelloMetal4SmokeReport report{};
    std::snprintf(
        report.errorMessage,
        sizeof(report.errorMessage),
        "Metal 4.1 Apple10 GPU hardware is unavailable in the iOS Simulator."
    );
    return report;
}

#endif /* !TARGET_OS_SIMULATOR */
