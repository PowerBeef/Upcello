// Compare two independently compiled Studio pipelines on identical full-sized tensors.
// This file is a standalone executable, outside the app and package targets.
// Import the smoke harness in this translation unit for the same BF16 rounding,
// tensor extents and synchronous Metal 4 feedback as the kernel tests.
#import "UpcelloMetal4Smoke.mm"
#include <random>

constexpr int D = 128, H = 20, S = 4096, M = D * H * S;

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc != 3) {
            fprintf(stderr, "usage: flash-probe CONTROL.metallib CANDIDATE.metallib\n");
            return 2;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (![dev supportsFamily:MTLGPUFamilyApple11]) {
            fprintf(stderr, "This probe requires an Apple11 GPU.\n");
            return 3;
        }
        NSError *err = nil;
        auto compiler = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        auto queue = [dev newMTL4CommandQueueWithDescriptor:[MTL4CommandQueueDescriptor new] error:&err];
        auto allocator = [dev newCommandAllocatorWithDescriptor:[MTL4CommandAllocatorDescriptor new]
                                                          error:&err];
        auto descriptor = [MTL4ArgumentTableDescriptor new];
        descriptor.maxBufferBindCount = 4;
        descriptor.initializeBindings = YES;
        auto args = [dev newArgumentTableWithDescriptor:descriptor error:&err];
        auto rs = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
        if (!compiler || !queue || !allocator || !args || !rs) {
            NSLog(@"%@", err);
            return 4;
        }
        id<MTLComputePipelineState> state[2];
        for (int i = 0; i < 2; ++i) {
            auto fn = [MTL4LibraryFunctionDescriptor new];
            fn.library = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1 + i])] error:&err];
            fn.name = @"dit_flash_attention_d128_linear";
            if (!fn.library) {
                NSLog(@"%@", err);
                return 5;
            }
            auto desc = [MTL4ComputePipelineDescriptor new];
            desc.computeFunctionDescriptor = fn;
            desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            desc.requiredThreadsPerThreadgroup = MTLSizeMake(128, 1, 1);
            state[i] = [compiler newComputePipelineStateWithDescriptor:desc
                                                   compilerTaskOptions:nil
                                                                 error:&err];
            if (!state[i]) {
                NSLog(@"%@", err);
                return 6;
            }
        }
        id<MTLTensor> tensors[5];
        for (int i = 0; i < 5; ++i) {
            auto td = [MTLTensorDescriptor new];
            td.storageMode = MTLStorageModeShared;
            td.usage = MTLTensorUsageCompute;
            td.dataType = i < 2 ? MTLTensorDataTypeFloat16 : MTLTensorDataTypeBFloat16;
            td.dimensions = i < 3 ? makeExtents2D(D, S * H) : makeExtents2D(D * H, S);
            tensors[i] = [dev newTensorWithDescriptor:td error:&err];
            if (!tensors[i]) {
                NSLog(@"%@", err);
                return 7;
            }
            [rs addAllocation:tensors[i]];
            if (i < 3)
                [args setResource:tensors[i].gpuResourceID atBufferIndex:i];
        }
        [rs commit];
        [queue addResidencySet:rs];
        std::vector<_Float16> q(M), k(M);
        std::vector<uint16_t> v(M), first(M), second(M);
        std::mt19937 gen(42301);
        std::normal_distribution<float> normal(0.f, 1.f);
        for (int i = 0; i < M; ++i) {
            k[i] = normal(gen);
            v[i] = floatToBF16(normal(gen));
        }
        fprintf(stderr, "Device: %s\n", dev.name.UTF8String);
        printf("scenario,round,sequence,build,gpu_ms\n");
        // Query scaling includes log2(e) for exp2. Exercise ties, normal
        // scores, then a larger final key block that can trigger rescaling.
        for (int test = 0; test < 3; ++test) {
            for (int i = 0; i < M; ++i) {
                q[i] = test == 0 ? 0.f : normal(gen) * 0.12751743f;
                if (test == 2 && (i / D) % S >= S - 128)
                    k[i] *= 6;
            }
            auto write = [&](int i, const void *bytes) {
                [tensors[i] replaceSliceOrigin:makeExtents2D(0, 0)
                               sliceDimensions:makeExtents2D(D, S * H)
                                     withBytes:bytes
                                       strides:makeExtents2D(1, D)];
            };
            write(0, q.data());
            write(1, k.data());
            write(2, v.data());
            // Different NaN sentinels expose unwritten output elements.
            for (int b = 0; b < 2; b++) {
                auto &out = b ? second : first;
                std::fill(out.begin(), out.end(), uint16_t(0x7fc1 + b));
                [tensors[3 + b] replaceSliceOrigin:makeExtents2D(0, 0)
                                   sliceDimensions:makeExtents2D(D * H, S)
                                         withBytes:out.data()
                                           strides:makeExtents2D(1, D * H)];
            }
            // Warm each PSO once. Alternate which build runs first per pair.
            for (int n = -1; n < 32; n++) {
                for (int j = 0; j < 2; j++)
                    @autoreleasepool {
                        const int b = (n & 1) ^ j;
                        [args setResource:tensors[3 + b].gpuResourceID atBufferIndex:3];
                        [allocator reset];
                        auto cb = [dev newCommandBuffer];
                        [cb beginCommandBufferWithAllocator:allocator];
                        [cb useResidencySet:rs];
                        auto enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:state[b]];
                        [enc setArgumentTable:args];
                        [enc dispatchThreadgroups:MTLSizeMake(S / 64 * H, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding];
                        [cb endCommandBuffer];
                        auto feedback = commitAndWait(queue, cb);
                        if (!feedback.ok || !(feedback.gpuSeconds > 0) ||
                            !std::isfinite(feedback.gpuSeconds)) {
                            NSLog(@"%@", feedback.errorText);
                            return 8;
                        }
                        if (n >= 0)
                            printf("%s,%d,%d,%s,%.7f\n",
                                   test == 0   ? "uniform"
                                   : test == 1 ? "normal"
                                               : "late",
                                   n + 1, j + 1, b ? "candidate" : "control", feedback.gpuSeconds * 1000.);
                    }
            }
            auto read = [&](int i, void *bytes) {
                [tensors[i] getBytes:bytes
                             strides:makeExtents2D(1, D * H)
                     fromSliceOrigin:makeExtents2D(0, 0)
                     sliceDimensions:makeExtents2D(D * H, S)];
            };
            read(3, first.data());
            read(4, second.data());
            int mismatches = 0, nonfinite = 0, nonzero = 0;
            for (int i = 0; i < M; ++i) {
                mismatches += first[i] != second[i];
                nonfinite += !std::isfinite(bf16ToFloat(first[i]));
                nonzero += bf16ToFloat(first[i]) != 0;
            }
            fprintf(stderr, "Case %d: %d BF16 outputs, %d mismatches, %d nonfinite, %d nonzero\n", test, M,
                    mismatches, nonfinite, nonzero);
            if (mismatches || nonfinite || !nonzero)
                return 9;
        }
        [queue removeResidencySet:rs];
    }
    return 0;
}
