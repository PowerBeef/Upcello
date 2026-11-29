#pragma once

#import "CUpcelloMetal4.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace upcello {

constexpr NSUInteger kPageAlign = 16384u;
constexpr uint32_t kModelDim = 2560u;
constexpr uint32_t kFFDim = 10240u;
constexpr uint32_t kQKVDim = 7680u;
constexpr uint32_t kSeqLen = 4096u;
constexpr uint32_t kNumHeads = 20u;
constexpr uint32_t kHeadDim = 128u;
constexpr float kVAEScalingFactor = 0.3611f;

// Mirror MSL structs in UpcelloDiTKernels.metal
struct K1Params {
    uint32_t dim;
    uint32_t mode; // 0=BF16, 1=SmoothQuant i8, 2=FWHT-128 i8
};

struct K2Params {
    uint32_t epilogueMode;
    uint32_t hasBias;
    uint32_t N;
    uint32_t reserved;
};

struct K5bParams {
    float timestep;
    float invScalingFactor;
};

// Mirror MSL structs in UpcelloVAEKernels.metal
struct VaeRgbParams {
    uint32_t W;
    uint32_t H;
};

struct VaeSmallConvParams {
    uint32_t W;
    uint32_t H;
    uint32_t C_in;
    uint32_t C_out;
    float    scaleOut;
    uint32_t reserved;
};

struct GNParams {
    uint32_t W;
    uint32_t H;
    uint32_t C;
    uint32_t blockOffset;
    uint32_t totalBlocks;
    uint32_t applySiLU;
    uint32_t srcRowOffset;
    uint32_t dstRowOffset;
    int32_t  globalYStart;
    int32_t  globalH;
};

struct VaeConvParams {
    int32_t  offX;
    int32_t  offY;
    int32_t  W_out;
    int32_t  H_out;
    int32_t  O_total;
    int32_t  dstYOffset;
    int32_t  resYOffset;
    uint32_t epilogueMode;
};

struct VaeMatmulParams {
    uint32_t M;
    uint32_t N;
    uint32_t addResidual;
    uint32_t reserved;
};

struct VaeUpsampleParams {
    uint32_t srcW;
    uint32_t srcH;
    uint32_t C;
    int32_t  dstYStart;
    uint32_t dstRows;
    uint32_t reserved;
};

struct VaeStripGatherParams {
    uint32_t W;
    uint32_t totalH;
    uint32_t C;
    uint32_t outYStart;
    int32_t  gatherYStart;
    uint32_t gatherRows;
    uint32_t savedCount;
    uint32_t reserved;
};

// Mirror MSL structs in UpcelloTilingKernels.metal
struct TilingBicubicParams {
    uint32_t srcW;
    uint32_t srcH;
    uint32_t dstW;
    uint32_t dstH;
    uint32_t channels;
    uint32_t clamp01;
    uint32_t reserved0;
    uint32_t reserved1;
};

struct TilingHannParams {
    uint32_t outW;
    uint32_t outH;
    uint32_t hrOriginX;
    uint32_t hrOriginY;
    uint32_t clampTop;
    uint32_t clampBottom;
    uint32_t clampLeft;
    uint32_t clampRight;
};

struct TilingFinalizeParams {
    uint32_t outW;
    uint32_t startY;
    uint32_t rowCount;
    uint32_t reserved;
};

// Fixed 256-byte slots inside `engine->bufParams` (DiT)
constexpr uint64_t kSlotK1_BF16       = 0 * 256;
constexpr uint64_t kSlotK1_SQ_2560    = 1 * 256;
constexpr uint64_t kSlotK1_FWHT_2560  = 2 * 256;
constexpr uint64_t kSlotK1_SQ_10240   = 3 * 256;
constexpr uint64_t kSlotK1_FWHT_10240 = 4 * 256;
constexpr uint64_t kSlotK2_QKV        = 5 * 256;
constexpr uint64_t kSlotK2_AttnOut    = 6 * 256;
constexpr uint64_t kSlotK2_FFIn       = 7 * 256;
constexpr uint64_t kSlotK2_FFOut      = 8 * 256;
constexpr uint64_t kSlotK5b_Flow      = 9 * 256;

inline NSUInteger alignUp(NSUInteger v, NSUInteger a) {
    NSUInteger r = v % a;
    return (r == 0) ? v : (v + (a - r));
}

inline bool checkSpan(uint64_t off, uint64_t len, uint64_t limit) {
    return off <= limit && len <= (limit - off);
}

inline void copyErr(char dst[512], NSString *msg) {
    if (!dst) return;
    const char *cstr = msg ? msg.UTF8String : "Unknown Metal 4.1 engine error";
    std::snprintf(dst, 512, "%s", cstr ? cstr : "Unknown Metal 4.1 engine error");
}

inline MTLTensorExtents *makeExtents2D(NSInteger d0, NSInteger d1) {
    NSInteger v[2] = {d0, d1};
    return [[MTLTensorExtents alloc] initWithRank:2 values:v];
}

inline MTLTensorExtents *makeExtents4D(NSInteger d0, NSInteger d1, NSInteger d2, NSInteger d3) {
    NSInteger v[4] = {d0, d1, d2, d3};
    return [[MTLTensorExtents alloc] initWithRank:4 values:v];
}

inline float bf16ToFloat(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t floatToBF16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC0u; // Preserve canonical quiet NaN without overflowing into ±0
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

struct VaeTensorKey {
    const void *bufPtr;
    uint32_t rankTag;
    uint32_t d0;
    uint32_t d1;
    uint32_t d2;

    bool operator==(const VaeTensorKey &other) const = default;
};

struct VaeTensorKeyHash {
    size_t operator()(const VaeTensorKey &k) const noexcept {
        size_t h = reinterpret_cast<uintptr_t>(k.bufPtr) * 0x9E3779B97F4A7C15ull;
        h ^= (static_cast<size_t>(k.rankTag) << 56)
           ^ (static_cast<size_t>(k.d0) << 32)
           ^ (static_cast<size_t>(k.d1) << 16)
           ^ static_cast<size_t>(k.d2);
        return h;
    }
};

struct CommitSyncState {
    std::mutex mtx;
    bool timedOut = false;
    bool ok = false;
    double gpuMs = 0.0;
    NSString *errText = nil;
};

inline void encodeBarrier(id<MTL4ComputeCommandEncoder> enc, bool alias = false) {
    MTL4VisibilityOptions vis = alias
        ? (MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias)
        : MTL4VisibilityOptionDevice;
    const MTLStages stages = MTLStageDispatch | MTLStageBlit;
    [enc barrierAfterEncoderStages:stages
               beforeEncoderStages:stages
                 visibilityOptions:vis];
}

struct LinearWeightBinding {
    uint32_t dtype;
    uint32_t K;
    uint32_t N;
    id<MTLTensor> weightTensor;
    id<MTLBuffer> sliceOwnerBuf;
    uint64_t chScaleOffset;
    uint64_t smoothScaleOffset;
    uint64_t biasOffset;
    bool hasBias;
};

struct DiTBlockBinding {
    LinearWeightBinding qkv;
    LinearWeightBinding attnOut;
    LinearWeightBinding ffIn;
    LinearWeightBinding ffOut;
    uint64_t qNormOffset;
    uint64_t kNormOffset;
};

struct VaeNormBinding {
    uint64_t weightOffset = 0;
    uint64_t biasOffset = 0;
    uint32_t channels = 0;
};

struct VaeConv3x3Binding {
    id<MTLTensor> weightTensor = nil; // [O, C, 3, 3] HWIO (for MPP conv2d)
    uint64_t weightOffset = 0;        // Raw offset (for small in3/out16/out3 kernels)
    uint64_t biasOffset = 0;
    uint32_t inCh = 0;
    uint32_t outCh = 0;
};

struct VaeConv1x1Binding {
    id<MTLTensor> weightTensor = nil; // [O, C] (HWIO 1x1, transpose_right=false)
    uint64_t biasOffset = 0;
    uint32_t inCh = 0;
    uint32_t outCh = 0;
    bool present = false;
};

struct VaeResnetBinding {
    VaeNormBinding norm1;
    VaeConv3x3Binding conv1;
    VaeNormBinding norm2;
    VaeConv3x3Binding conv2;
    VaeConv1x1Binding shortcut;
};

struct VaeMidAttnBinding {
    VaeNormBinding groupNorm;
    id<MTLTensor> qkvWeight = nil; // [512, 1536] (transpose_right=true)
    uint64_t qkvBiasOffset = 0;
    id<MTLTensor> outWeight = nil; // [512, 512] (transpose_right=true)
    uint64_t outBiasOffset = 0;
};

struct VaeEncoderBindings {
    VaeConv3x3Binding convIn;            // 3 -> 128
    VaeResnetBinding downRes[4][2];      // 4 down blocks x 2 resnets
    VaeConv3x3Binding downSamplers[3];   // down blocks 0, 1, 2
    VaeResnetBinding midRes[2];
    VaeMidAttnBinding midAttn;
    VaeNormBinding convNormOut;          // 512
    VaeConv3x3Binding convOut;           // 512 -> 16 (pruned!)
};

struct VaeDecoderBindings {
    VaeConv3x3Binding convIn;            // 16 -> 512
    VaeResnetBinding midRes[2];
    VaeMidAttnBinding midAttn;
    VaeResnetBinding upRes[4][3];        // 4 up blocks x 3 resnets
    VaeConv3x3Binding upSamplers[3];     // up blocks 0, 1, 2
    VaeNormBinding convNormOut;          // 128
    VaeConv3x3Binding convOut;           // 128 -> 3
};

} // namespace upcello

struct UpcelloMetal4EngineOpaque {
    id<MTLDevice> device = nil;
    id<MTL4CommandQueue> queue = nil;
    id<MTL4CommandAllocator> allocator = nil;
    id<MTL4CommandBuffer> cmdBuf = nil;
    id<MTL4ArgumentTable> argTable = nil;
    id<MTL4Compiler> compiler = nil;
    id<MTL4Archive> loadedArchive = nil;
    MTL4CompilerTaskOptions *lookupTaskOpts = nil;
    bool psoArchiveHit = false;
    bool psoArchiveHadMiss = false;
    double psoCompileMilliseconds = 0.0;
    double totalInitMilliseconds = 0.0;

    // UPCM zero-copy mmap container
    id<MTLBuffer> mmapBuf = nil;
    size_t fileSize = 0;
    size_t pageAlignedSize = 0;
    uint32_t tierId = 0;
    uint32_t numBlocks = 0;
    uint32_t numBakedTimesteps = 0;
    std::vector<float> bakedTimesteps;

    // Timeout retirement & sub-second CB cancellation state
    bool poisonedByTimeout = false;
    UpcelloCancelCheckCallback activeCancelFn = nullptr;
    void *activeCancelCtx = nullptr;
    bool activeCancelled = false;

    // Shared DiT table byte offsets in mmapBuf
    uint64_t blockCondOffset = 0;
    uint64_t outCondOffset = 0;
    uint64_t inLayerWeightOffset = 0;
    uint64_t inLayerBiasOffset = 0;
    uint64_t outLayerWeightOffset = 0;
    uint64_t outLayerBiasOffset = 0;
    uint64_t ropeCosHOffset = 0;
    uint64_t ropeSinHOffset = 0;
    uint64_t ropeCosWOffset = 0;
    uint64_t ropeSinWOffset = 0;

    std::vector<upcello::DiTBlockBinding> blocks;
    upcello::VaeEncoderBindings vaeEnc{};
    upcello::VaeDecoderBindings vaeDec{};
    bool hasVAE = false;

    NSMutableArray<id<MTLAllocation>> *weightAllocations = nil;
    id<MTLResidencySet> weightResidencySet = nil;

    // Unified Private Placement Activation Heap (512 MiB Compact / 768 MiB Studio & Reference)
    uint64_t heapSizeBytes = 0;
    id<MTLHeap> activationHeap = nil;
    id<MTLResidencySet> arenaResidencySet = nil;

    // Phase-2 DiT buffers placed in activationHeap
    id<MTLBuffer> bufXRes = nil;
    id<MTLBuffer> bufHBF16 = nil;
    id<MTLBuffer> bufQ = nil;
    id<MTLBuffer> bufK = nil;
    id<MTLBuffer> bufV = nil;
    id<MTLBuffer> bufOBF16 = nil;
    id<MTLBuffer> bufHI8 = nil;
    id<MTLBuffer> bufActScale = nil;
    id<MTLBuffer> bufDecInNHWC = nil;

    id<MTLTensor> tenHBF16_2560 = nil;
    id<MTLTensor> tenHBF16_10240 = nil;
    id<MTLTensor> tenOBF16_2560 = nil;
    id<MTLTensor> tenHI8_2560 = nil;
    id<MTLTensor> tenHI8_10240 = nil;
    id<MTLTensor> tenQ = nil;
    id<MTLTensor> tenK = nil;
    id<MTLTensor> tenV = nil;

    // Phase-1 / Phase-3 VAE aliased buffers placed inside THE SAME activationHeap!
    // Base full/large slots:
    id<MTLBuffer> vaeBuf0_256M = nil;       // [0   .. 256 MiB)
    id<MTLBuffer> vaeBuf0_128M = nil;       // [0   .. 128 MiB) (aliases start of vaeBuf0_256M)
    id<MTLBuffer> vaeBuf0_64M  = nil;       // [0   ..  64 MiB)
    id<MTLBuffer> vaeBuf0_16M  = nil;       // [0   ..  16 MiB)
    id<MTLBuffer> vaeBuf1_256M = nil;       // [256 .. 512 MiB)
    id<MTLBuffer> vaeBuf1_128M = nil;       // [128 .. 256 MiB)
    id<MTLBuffer> vaeBuf1_256M_off128 = nil;// [128 .. 384 MiB) (H0_1 for 512 MiB strip up3.res0!)
    id<MTLBuffer> vaeBuf2_128M = nil;       // [256 .. 384 MiB)
    id<MTLBuffer> vaeBuf2_64M  = nil;       // [64  .. 128 MiB)
    id<MTLBuffer> vaeBuf3_64M  = nil;       // [128 .. 192 MiB)
    id<MTLBuffer> vaeBuf2_256M_768 = nil;   // [512 .. 768 MiB) (non-nil iff heap >= 768 MiB!)

    // Mid-block 128x128x512 sub-buffers (16 MiB each, non-overlapping inside [0..144 MiB))
    id<MTLBuffer> vaeMidNorm = nil;         // [16  ..  32 MiB)
    id<MTLBuffer> vaeMidQKV  = nil;         // [32  ..  80 MiB) (48 MiB)
    id<MTLBuffer> vaeMidQ    = nil;         // [80  ..  96 MiB)
    id<MTLBuffer> vaeMidK    = nil;         // [96  .. 112 MiB)
    id<MTLBuffer> vaeMidV    = nil;         // [112 .. 128 MiB)
    id<MTLBuffer> vaeMidOut  = nil;         // [128 .. 144 MiB)

    // Strip-tiling buffers inside [256..512 MiB) & [384..496 MiB)
    id<MTLBuffer> vaeUp1Strip = nil;        // [64  .. 200 MiB) (136 MiB: 130 rows x 512 x 512 BF16)
    id<MTLBuffer> vaeStrip384 = nil;        // [384 .. 420 MiB) (36 MiB: sUpIn)
    id<MTLBuffer> vaeStrip420 = nil;        // [420 .. 456 MiB) (36 MiB: sT0)
    id<MTLBuffer> vaeStrip456 = nil;        // [456 .. 476 MiB) (20 MiB: sH1)
    id<MTLBuffer> vaeStrip476 = nil;        // [476 .. 496 MiB) (20 MiB: sOut)

    id<MTLBuffer> vaeResStripA = nil;       // [256 .. 276 MiB) (20 MiB: 68 rows x 1024 x 128)
    id<MTLBuffer> vaeResStripB = nil;       // [276 .. 296 MiB) (20 MiB: 66 rows x 1024 x 128)
    id<MTLBuffer> vaeResStripC = nil;       // [296 .. 316 MiB) (20 MiB: 64 rows x 1024 x 128)

    // Small dedicated private VAE aux buffers (< 1.5 MiB total)
    id<MTLBuffer> vaeBufGNPartials = nil;   // 64 * 32 * 16 B = 32 KiB
    id<MTLBuffer> vaeBufGNMean     = nil;   // 128 B
    id<MTLBuffer> vaeBufGNInvStd   = nil;   // 128 B
    id<MTLBuffer> vaeBufGNMean2    = nil;   // 128 B (for 2-pass strip ResNet)
    id<MTLBuffer> vaeBufGNInvStd2  = nil;   // 128 B
    id<MTLBuffer> vaeBufSave2Rows  = nil;   // 2 * 1024 * 128 * 2 B = 512 KiB
    id<MTLBuffer> vaeBufDecIn      = nil;   // 128 * 128 * 16 * 2 B = 512 KiB

    // Cached dynamic MTLTensor views for VAE activation buffers (exact lossless key!)
    std::unordered_map<upcello::VaeTensorKey, id<MTLTensor>, upcello::VaeTensorKeyHash> vaeTensorCache;
    NSMutableArray<id<MTLAllocation>> *vaeAuxAllocations = nil;

    // Shared host-visible I/O staging & parameter buffers
    id<MTLBuffer> bufZLqShared = nil;       // [16, 128, 128] FP32 (1 MiB)
    id<MTLBuffer> bufPredShared = nil;      // [16, 128, 128] FP32 (1 MiB)
    id<MTLBuffer> bufZHrShared = nil;       // [16, 128, 128] FP32 (1 MiB)
    id<MTLBuffer> bufRgbShared = nil;       // [3, 1024, 1024] FP32 (12 MiB)
    id<MTLBuffer> bufDiagShared = nil;      // Lazy readback buffer
    id<MTLBuffer> bufParams = nil;          // 4 KiB immutable DiT constant slots
    id<MTLBuffer> bufVAEParams = nil;       // 512 KiB bump-allocated per-CB VAE param slots
    uint64_t vaeParamCursor = 0;
    id<MTLBuffer> bufDummy = nil;

    // Compiled DiT Metal 4.1 PSOs
    id<MTLComputePipelineState> psoPatchify = nil;
    id<MTLComputePipelineState> psoAdaLNQuant = nil;
    id<MTLComputePipelineState> psoQuantTokens = nil;
    id<MTLComputePipelineState> psoMatmulW8A8 = nil;
    id<MTLComputePipelineState> psoMatmulW4A8 = nil;
    id<MTLComputePipelineState> psoMatmulBF16 = nil;
    id<MTLComputePipelineState> psoQKRopeSplit = nil;
    id<MTLComputePipelineState> psoFlashAttnD128 = nil;
    id<MTLComputePipelineState> psoOutUnpatchFlow = nil;

    // Compiled VAE Metal 4.1 PSOs
    id<MTLComputePipelineState> psoVaeRgbToNhwc = nil;
    id<MTLComputePipelineState> psoVaeConv3x3In3 = nil;
    id<MTLComputePipelineState> psoVaeEncConvOut16 = nil;
    id<MTLComputePipelineState> psoVaeDecConvOutRgb = nil;
    id<MTLComputePipelineState> psoVaeGNPartial = nil;
    id<MTLComputePipelineState> psoVaeGNFinalize = nil;
    id<MTLComputePipelineState> psoVaeGNApply = nil;
    id<MTLComputePipelineState> psoVaeConvS1_128 = nil;
    id<MTLComputePipelineState> psoVaeConvS1_256 = nil;
    id<MTLComputePipelineState> psoVaeConvS1_512 = nil;
    id<MTLComputePipelineState> psoVaeConvS1_1024 = nil;
    id<MTLComputePipelineState> psoVaeConvS1_512x130 = nil;
    id<MTLComputePipelineState> psoVaeConvS1_1024x68 = nil;
    id<MTLComputePipelineState> psoVaeConvS1_1024x66 = nil;
    id<MTLComputePipelineState> psoVaeConvS2_256 = nil;
    id<MTLComputePipelineState> psoVaeConvS2_512 = nil;
    id<MTLComputePipelineState> psoVaeConvS2_1024 = nil;
    id<MTLComputePipelineState> psoVaeConv1x1 = nil;
    id<MTLComputePipelineState> psoVaeLinear = nil;
    id<MTLComputePipelineState> psoVaeUpsample2x = nil;
    id<MTLComputePipelineState> psoVaeGatherStrip = nil;
    id<MTLComputePipelineState> psoVaeSplitQKV512 = nil;
    id<MTLComputePipelineState> psoVaeMidFlashAttn = nil;

    // Compiled Tiling Metal 4.1 PSOs (K7)
    id<MTLComputePipelineState> psoTilingBicubicTile = nil;
    id<MTLComputePipelineState> psoTilingBicubicResize = nil;
    id<MTLComputePipelineState> psoTilingAccumHann = nil;
    id<MTLComputePipelineState> psoTilingFinalizeRows = nil;
    id<MTLComputePipelineState> psoTilingClearRing = nil;
    bool hasTiling = false;
};

namespace upcello {

inline bool checkEngineCancelled(UpcelloMetal4EngineOpaque *eng) {
    if (eng && eng->activeCancelFn && eng->activeCancelFn(eng->activeCancelCtx)) {
        eng->activeCancelled = true;
        return true;
    }
    return eng ? eng->activeCancelled : false;
}

/// Safe Metal 4.1 synchronous commit with heap-owned feedback state and GPU resource retention
/// on host timeout (eliminating allocator reset & mmap UAF if a CB exceeds 30 s).
inline bool commitAndWaitEngine(
    UpcelloMetal4EngineOpaque *eng,
    double *outGpuMs,
    NSString **outErr,
    id<MTLResidencySet> extraResidencySet = nil
) {
    if (!eng || eng->poisonedByTimeout) {
        if (outErr) *outErr = @"Metal 4.1 engine was retired after a previous GPU timeout; reload the model.";
        return false;
    }
    auto state = std::make_shared<CommitSyncState>();
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);

    // Strongly retain all GPU resources referenced by this CB until Metal's feedback handler runs.
    id<MTL4CommandAllocator> keepAlloc = eng->allocator;
    id<MTL4CommandBuffer> keepCB = eng->cmdBuf;
    id<MTLHeap> keepHeap = eng->activationHeap;
    id<MTLBuffer> keepMmap = eng->mmapBuf;
    id<MTLResidencySet> keepW = eng->weightResidencySet;
    id<MTLResidencySet> keepA = eng->arenaResidencySet;
    id<MTLResidencySet> keepExtra = extraResidencySet;

    MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        (void)keepAlloc;
        (void)keepCB;
        (void)keepHeap;
        (void)keepMmap;
        (void)keepW;
        (void)keepA;
        (void)keepExtra;
        std::lock_guard<std::mutex> lock(state->mtx);
        if (fb.error != nil) {
            state->ok = false;
            state->errText = fb.error.localizedDescription;
        } else {
            state->ok = true;
            state->gpuMs = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
        }
        dispatch_semaphore_signal(sem);
    }];
    id<MTL4CommandBuffer> cbs[1] = {eng->cmdBuf};
    [eng->queue commit:cbs count:1 options:opts];
    long timedOut = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 30LL * NSEC_PER_SEC));
    if (timedOut != 0) {
        {
            std::lock_guard<std::mutex> lock(state->mtx);
            state->timedOut = true;
        }
        eng->poisonedByTimeout = true;
        if (outErr) *outErr = @"MTL4 commit timed out after 30s; engine retired safely to prevent GPU UAF.";
        return false;
    }
    std::lock_guard<std::mutex> lock(state->mtx);
    if (outGpuMs) *outGpuMs = state->gpuMs;
    if (!state->ok && outErr) *outErr = state->errText;
    return state->ok;
}

inline bool resolveTimestepIndex(
    const UpcelloMetal4EngineOpaque *eng,
    float timestep,
    uint32_t requestedIdx,
    uint32_t &outIdx,
    NSString **outErr
) {
    if (!eng || eng->bakedTimesteps.empty()) {
        if (outErr) *outErr = @"UPCM container has no baked timesteps.";
        return false;
    }
    if (requestedIdx < eng->bakedTimesteps.size() &&
        std::fabs(eng->bakedTimesteps[requestedIdx] - timestep) <= 1e-3f) {
        outIdx = requestedIdx;
        return true;
    }
    uint32_t bestIdx = 0u;
    float bestDist = 1e30f;
    for (uint32_t i = 0; i < static_cast<uint32_t>(eng->bakedTimesteps.size()); ++i) {
        float d = std::fabs(eng->bakedTimesteps[i] - timestep);
        if (d < bestDist) {
            bestDist = d;
            bestIdx = i;
        }
    }
    if (bestDist <= 1e-3f) {
        outIdx = bestIdx;
        return true;
    }
    if (requestedIdx < eng->bakedTimesteps.size()) {
        outIdx = requestedIdx;
        return true;
    }
    if (outErr) {
        *outErr = [NSString stringWithFormat:@"Timestep %.4f / index %u not found in loaded UPCM (%u baked timesteps).",
                   timestep, requestedIdx, eng->numBakedTimesteps];
    }
    return false;
}

id<MTLComputePipelineState> compileCachedPSO(
    UpcelloMetal4EngineOpaque *eng,
    __strong id<MTLLibrary> &lazyLib,
    const char *mslSourceUTF8,
    NSString *fnName,
    NSUInteger reqThreads,
    NSError **outError
);

bool initVAE(
    UpcelloMetal4EngineOpaque *eng,
    const char *vaeMslSourceUTF8,
    NSDictionary<NSString *, NSDictionary *> *tensorMap,
    NSError **outError
);

bool initTiling(
    UpcelloMetal4EngineOpaque *eng,
    const char *tilingMslSourceUTF8,
    NSError **outError
);

} // namespace upcello
