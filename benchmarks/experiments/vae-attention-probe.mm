// Compare two independently compiled Studio pipelines on identical full-sized tensors.
// This file is a standalone executable, outside the app and package targets.
// Import the smoke harness in this translation unit for the same BF16 rounding,
// tensor extents and synchronous Metal 4 feedback as the kernel tests.
#import "UpcelloMetal4Smoke.mm"
#include <algorithm>
#include <charconv>
#include <random>

constexpr int D = 512, S = 16384, M = D * S;
constexpr int threads = 256, queriesPerGroup = 32;
constexpr size_t slotStride = 256;

// Mirror the split-KV parameters consumed by the Studio VAE attention kernel.
struct Params {
    int32_t begin, end;
    uint32_t flags, reserved;
};
static_assert(sizeof(Params) == 16);

static int parsePositive(const char *str) {
    int value = 0;
    const char *end = str + strlen(str);
    auto result = std::from_chars(str, end, value);
    return result.ec == std::errc{} && result.ptr == end && value > 0 ? value : 0;
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        const int chunks = argc == 5 ? parsePositive(argv[3]) : 0;
        const int pairs = argc == 5 ? parsePositive(argv[4]) : 0;
        if ((chunks != 4 && chunks != 8) || !pairs) {
            fprintf(stderr, "usage: vae-attention-probe CONTROL.metallib CANDIDATE.metallib {4|8} PAIRS\n");
            return 2;
        }
        if (@available(macOS 27.3, *)) {
            // The app only selects the candidate on this OS and GPU family.
        } else {
            fprintf(stderr, "This probe requires macOS 27.3 or newer.\n");
            return 3;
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
        descriptor.maxBufferBindCount = 9;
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
            fn.name = i ? @"vae_mid_flash_attention_d512_i8qk_local_8sg"
                        : @"vae_mid_flash_attention_d512_i8qk_8sg";
            if (!fn.library) {
                NSLog(@"%@", err);
                return 5;
            }
            auto desc = [MTL4ComputePipelineDescriptor new];
            desc.computeFunctionDescriptor = fn;
            desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            desc.requiredThreadsPerThreadgroup = MTLSizeMake(threads, 1, 1);
            state[i] = [compiler newComputePipelineStateWithDescriptor:desc
                                                   compilerTaskOptions:nil
                                                                 error:&err];
            if (!state[i]) {
                NSLog(@"%@", err);
                return 6;
            }
        }
        id<MTLTensor> tensors[3];
        for (int i = 0; i < 3; ++i) {
            auto td = [MTLTensorDescriptor new];
            td.storageMode = MTLStorageModeShared;
            td.usage = MTLTensorUsageCompute;
            td.dataType = i < 2 ? MTLTensorDataTypeInt8 : MTLTensorDataTypeBFloat16;
            td.dimensions = makeExtents2D(D, S);
            tensors[i] = [dev newTensorWithDescriptor:td error:&err];
            if (!tensors[i]) {
                NSLog(@"%@", err);
                return 7;
            }
            [rs addAllocation:tensors[i]];
            [args setResource:tensors[i].gpuResourceID atBufferIndex:i];
        }
        auto buffer = [&](size_t len) {
            id<MTLBuffer> b = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
            if (!b) {
                fprintf(stderr, "Buffer allocation failed (%zu bytes)\n", len);
                exit(7);
            }
            [rs addAllocation:b];
            return b;
        };
        // Use disjoint scratch buffers and preserve dispatch order within each build.
        auto params = buffer(chunks * slotStride);
        for (int c = 0; c < chunks; c++) {
            Params p{c * S / chunks, (c + 1) * S / chunks, (c == 0 ? 1u : 0u) | (c + 1 == chunks ? 2u : 0u),
                     0};
            memcpy(static_cast<char *>(params.contents) + c * slotStride, &p, sizeof(p));
        }
        id<MTLBuffer> out[2] = {buffer(M * sizeof(uint16_t)), buffer(M * sizeof(uint16_t))};
        id<MTLBuffer> acc[2] = {buffer(M * sizeof(float)), buffer(M * sizeof(float))};
        id<MTLBuffer> ml[2] = {buffer(2 * S * sizeof(float)), buffer(2 * S * sizeof(float))};
        auto scales = buffer(2 * S * sizeof(float));
        [args setAddress:scales.gpuAddress atIndex:7];
        [args setAddress:scales.gpuAddress + S * sizeof(float) atIndex:8];
        [rs commit];
        [queue addResidencySet:rs];
        std::vector<int8_t> q(M), k(M);
        std::vector<uint16_t> v(M);
        std::mt19937 gen(42301);
        std::normal_distribution<float> normal(0.f, 1.f);
        auto quant = [&] { return int8_t(std::clamp(roundf(normal(gen) * 32.f), -127.f, 127.f)); };
        for (int i = 0; i < M; ++i) {
            k[i] = quant();
            q[i] = quant();
            v[i] = floatToBF16(normal(gen));
        }
        auto write = [&](int i, const void *bytes) {
            [tensors[i] replaceSliceOrigin:makeExtents2D(0, 0)
                           sliceDimensions:makeExtents2D(D, S)
                                 withBytes:bytes
                                   strides:makeExtents2D(1, D)];
        };
        write(0, q.data());
        write(1, k.data());
        write(2, v.data());
        printf("chunks,scenario,round,sequence,build,gpu_ms\n");
        // Three workloads: all scores tied, normal scores, and elevated
        // scores in the last 128 keys of every chunk to exercise rescaling.
        for (int test = 0; test < 3; ++test) {
            auto s = static_cast<float *>(scales.contents);
            for (int i = 0; i < S; i++) {
                s[i] = test == 0 ? 0.f : (1.f + 0.1f * normal(gen)) / 32.f;
                s[i + S] = (1.f + 0.1f * normal(gen)) / 32.f;
                if (test == 2 && (i % (S / chunks)) >= S / chunks - 128)
                    s[i + S] *= 6;
            }
            // Different NaN sentinels catch missing output stores.
            for (int b = 0; b < 2; b++)
                std::fill_n(static_cast<uint16_t *>(out[b].contents), M, uint16_t(0x7fc1 + b));
            // Warm both pipelines, then alternate which one runs first.
            for (int n = -1; n < pairs; n++) {
                for (int j = 0; j < 2; j++)
                    @autoreleasepool {
                        const int b = (n & 1) ^ j;
                        [args setAddress:out[b].gpuAddress atIndex:3];
                        [args setAddress:acc[b].gpuAddress atIndex:4];
                        [args setAddress:ml[b].gpuAddress atIndex:5];
                        [allocator reset];
                        auto cb = [dev newCommandBuffer];
                        [cb beginCommandBufferWithAllocator:allocator];
                        [cb useResidencySet:rs];
                        auto enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:state[b]];
                        [enc setArgumentTable:args];
                        for (int c = 0; c < chunks; c++) {
                            if (c)
                                [enc barrierAfterEncoderStages:MTLStageDispatch
                                           beforeEncoderStages:MTLStageDispatch
                                             visibilityOptions:MTL4VisibilityOptionDevice];
                            [args setAddress:params.gpuAddress + c * slotStride atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(S / queriesPerGroup, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                        }
                        [enc endEncoding];
                        [cb endCommandBuffer];
                        auto feedback = commitAndWait(queue, cb);
                        if (!feedback.ok || !(feedback.gpuSeconds > 0) ||
                            !std::isfinite(feedback.gpuSeconds)) {
                            NSLog(@"%@", feedback.errorText);
                            return 8;
                        }
                        if (n >= 0)
                            printf("%d,%s,%d,%d,%s,%.7f\n", chunks,
                                   test == 0   ? "uniform"
                                   : test == 1 ? "normal"
                                               : "late",
                                   n + 1, j + 1, b ? "candidate" : "control", feedback.gpuSeconds * 1000.);
                    }
            }
            auto first = static_cast<uint16_t *>(out[0].contents);
            auto second = static_cast<uint16_t *>(out[1].contents);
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
