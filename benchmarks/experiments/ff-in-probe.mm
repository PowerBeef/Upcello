// Standalone Apple11 Studio probe, outside the app and Swift package targets.
// Reuse the smoke test's tensor helpers and synchronous Metal 4 commit feedback.
#import "UpcelloMetal4Smoke.mm"
#include <random>

namespace {
constexpr unsigned tokens = 4096, inputs = 2560, channels = 10240;
constexpr unsigned stride = 10368, groups = channels / 512;
constexpr size_t activationBytes = stride * tokens;
constexpr size_t scaleBytes = groups * tokens * sizeof(float);

id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTL4Compiler> compiler, const char *path,
                                     bool paired) {
    NSError *error = nil;
    auto fn = [MTL4LibraryFunctionDescriptor new];
    fn.library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(path)] error:&error];
    if (!fn.library) {
        NSLog(@"%@", error);
        return nil;
    }
    fn.name = paired ? @"dit_matmul_w8a8_ff_in_g512_paired" : @"dit_matmul_w8a8_ff_in_g512";
    auto values = [MTLFunctionConstantValues new];
    uint32_t epilogue = 1, k = inputs, swizzle = 2;
    bool bias = false;
    [values setConstantValue:&epilogue type:MTLDataTypeUInt atIndex:0];
    [values setConstantValue:&bias type:MTLDataTypeBool atIndex:1];
    [values setConstantValue:&k type:MTLDataTypeUInt atIndex:2];
    [values setConstantValue:&swizzle type:MTLDataTypeUInt atIndex:3];
    auto spec = [MTL4SpecializedFunctionDescriptor new];
    spec.functionDescriptor = fn;
    spec.constantValues = values;
    spec.specializedName =
        paired ? @"dit_w8a8_ff_in_g512_64x512_paired" : @"dit_w8a8_ff_in_g512_64x512_swz2";
    auto desc = [MTL4ComputePipelineDescriptor new];
    desc.computeFunctionDescriptor = spec;
    desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    desc.requiredThreadsPerThreadgroup = MTLSizeMake(256, 1, 1);
    auto state = [compiler newComputePipelineStateWithDescriptor:desc compilerTaskOptions:nil error:&error];
    if (!state)
        NSLog(@"%@", error);
    return state;
}

bool check(id<MTLBuffer> __strong bytes[2], id<MTLBuffer> __strong scales[2]) {
    if (memcmp(scales[0].contents, scales[1].contents, scaleBytes)) {
        fprintf(stderr, "Group scales differ\n");
        return false;
    }
    auto factors = static_cast<const float *>(scales[0].contents);
    for (unsigned i = 0; i < tokens * groups; i++) {
        if (!std::isfinite(factors[i]) || factors[i] <= 0.f)
            return false;
    }
    // Each pipeline starts with a different byte in every position.
    // Compare live channels and check both padding regions independently.
    for (unsigned i = 0; i < tokens; i++) {
        auto a = static_cast<const uint8_t *>(bytes[0].contents) + i * stride;
        auto b = static_cast<const uint8_t *>(bytes[1].contents) + i * stride;
        if (memcmp(a, b, channels)) {
            fprintf(stderr, "Activation mismatch at token %u\n", i);
            return false;
        }
        for (unsigned n = channels; n < stride; n++) {
            if (a[n] != 0xa5 || b[n] != 0x5a)
                return false;
        }
    }
    return true;
}
} // namespace

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc != 3) {
            fprintf(stderr, "usage: ff-in-probe CONTROL.metallib CANDIDATE.metallib\n");
            return 2;
        }
        auto dev = MTLCreateSystemDefaultDevice();
        if (![dev supportsFamily:MTLGPUFamilyApple11])
            return 3;
        NSError *error = nil;
        auto compiler = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
        auto queue = [dev newMTL4CommandQueueWithDescriptor:[MTL4CommandQueueDescriptor new] error:&error];
        auto allocator = [dev newCommandAllocatorWithDescriptor:[MTL4CommandAllocatorDescriptor new]
                                                          error:&error];
        auto table = [MTL4ArgumentTableDescriptor new];
        table.maxBufferBindCount = 8;
        table.initializeBindings = YES;
        auto args = [dev newArgumentTableWithDescriptor:table error:&error];
        auto residency = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
        if (!residency || !args || !allocator || !queue || !compiler) {
            NSLog(@"%@", error);
            return 4;
        }
        id<MTLComputePipelineState> state[2] = {pipeline(dev, compiler, argv[1], false),
                                                pipeline(dev, compiler, argv[2], true)};
        if (!state[0] || !state[1])
            return 5;

        id<MTLTensor> tensors[2];
        for (unsigned i = 0; i < 2; i++) {
            auto td = [MTLTensorDescriptor new];
            td.storageMode = MTLStorageModeShared;
            td.usage = MTLTensorUsageCompute;
            td.dataType = MTLTensorDataTypeInt8;
            td.dimensions = makeExtents2D(inputs, i ? channels : tokens);
            tensors[i] = [dev newTensorWithDescriptor:td error:&error];
            if (!tensors[i]) {
                NSLog(@"%@", error);
                return 6;
            }
            [residency addAllocation:tensors[i]];
            [args setResource:tensors[i].gpuResourceID atBufferIndex:i];
        }
        auto allocate = [&](size_t size) {
            auto buffer = [dev newBufferWithLength:size options:MTLResourceStorageModeShared];
            if (!buffer)
                std::exit(7);
            [residency addAllocation:buffer];
            return buffer;
        };
        id<MTLBuffer> outputs[2], scales[2], parameters[4];
        for (unsigned i = 0; i < 2; i++) {
            outputs[i] = allocate(activationBytes);
            scales[i] = allocate(scaleBytes);
        }
        // Per-token scales, per-channel scales, inverse smoothing and K2Params.
        for (unsigned i = 0; i < 4; i++) {
            parameters[i] = allocate(i == 3 ? 16 : channels * sizeof(float));
            [args setAddress:parameters[i].gpuAddress atIndex:4 + i];
        }
        const uint32_t shape[] = {channels, tokens, stride, 0};
        memcpy(parameters[3].contents, shape, sizeof(shape));
        [residency commit];
        [queue addResidencySet:residency];

        auto dispatch = [&](int build) {
            @autoreleasepool {
                [args setAddress:outputs[build].gpuAddress atIndex:2];
                [args setAddress:scales[build].gpuAddress atIndex:3];
                [allocator reset];
                auto cb = [dev newCommandBuffer];
                [cb beginCommandBufferWithAllocator:allocator];
                [cb useResidencySet:residency];
                auto enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:state[build]];
                [enc setArgumentTable:args];
                [enc dispatchThreadgroups:MTLSizeMake(groups * (tokens / 64), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb endCommandBuffer];
                auto fb = commitAndWait(queue, cb);
                if (!fb.ok || !(fb.gpuSeconds > 0) || !std::isfinite(fb.gpuSeconds)) {
                    NSLog(@"%@", fb.errorText);
                    std::exit(8);
                }
                return fb.gpuSeconds * 1000.;
            }
        };
        std::vector<int8_t> data(inputs * channels);
        printf("seed,pair,first,control_ms,candidate_ms\n");
        for (unsigned seed : {2996u, 777u, 127u, 2026u, 3456u}) {
            std::mt19937 rng(seed);
            std::uniform_real_distribution<float> unit(.2f, 1.f);
            for (unsigned i = 0; i < 2; i++) {
                // Include all-zero rows to exercise the floor for a zero maximum.
                unsigned rows = i ? channels : tokens;
                for (unsigned j = 0; j < rows * inputs; j++)
                    data[j] = j < 2 * inputs ? 0 : int(rng() % 255) - 127;
                [tensors[i] replaceSliceOrigin:makeExtents2D(0, 0)
                               sliceDimensions:makeExtents2D(inputs, rows)
                                     withBytes:data.data()
                                       strides:makeExtents2D(1, inputs)];
                memset(outputs[i].contents, i ? 0x5a : 0xa5, activationBytes);
                memset(scales[i].contents, 0xff, scaleBytes);
            }
            for (int j = 0; j < 3; ++j) {
                auto f = static_cast<float *>(parameters[j].contents);
                for (unsigned i = 0; i < channels; ++i)
                    f[i] = unit(rng) * (j == 2 ? 3.5f : 0.004f);
            }
            dispatch(0);
            dispatch(1);
            if (!check(outputs, scales))
                return 9;
            for (int n = 0; n < 32; n++) {
                int first = n & 1;
                double ms[2];
                ms[first] = dispatch(first);
                ms[1 - first] = dispatch(1 - first);
                printf("%u,%d,%s,%.7f,%.7f\n", seed, n + 1, first ? "candidate" : "control", ms[0], ms[1]);
            }
            if (!check(outputs, scales))
                return 9;
            fprintf(stderr, "Seed %u matches, including all scales and padding\n", seed);
        }
        [queue removeResidencySet:residency];
    }
    return 0;
}
