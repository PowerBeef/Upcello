#pragma once

#import "CUpcelloMetal4.h"
#import <TargetConditionals.h>

#if !TARGET_OS_SIMULATOR

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach/mach.h>
#import <mach/mach_time.h>
#import <os/signpost.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace upcello {

// Each binary accepts exactly one layout. Reference is built only by the
// local macOS quality harness, never selected from a file or preference.
#if defined(UPCELLO_OFFLINE_QC)
#if !TARGET_OS_OSX
#error "The offline quality tool requires macOS"
#endif
constexpr bool kOfflineReference = true;
#else
constexpr bool kOfflineReference = false;
#endif
constexpr uint32_t kRequiredTier = kOfflineReference ? 3u : 2u;
constexpr uint32_t kProjectionDType = kOfflineReference ? 121u : 45u;

constexpr NSUInteger kPageAlign = 16384u;
constexpr uint32_t kModelDim = 2560u;
constexpr uint32_t kFFDim = 10240u;
constexpr uint32_t kFFStride = 10368u; // +128B (INT8) / +256B (BF16) L1 set de-aliasing stride (128B aligned)
constexpr uint32_t kQKVDim = 7680u;
constexpr uint32_t kSeqLen = 4096u;
constexpr uint32_t kNumHeads = 20u;
constexpr uint32_t kHeadDim = 128u;
constexpr float kVAEScalingFactor = 0.3611f;

// Mirror MSL structs in UpcelloDiTKernels.metal
struct K1Params {
    uint32_t dim;
    uint32_t mode; // 0=BF16, 1=SmoothQuant i8
    uint32_t inStride;
    uint32_t outStride;
};

struct K2Params {
    uint32_t N;
    uint32_t M;
    uint32_t outStride;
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
    uint32_t applySiLU;     // bit 0 = SiLU, bit 1 = read src via globalYStart (zero-pad outside [0, globalH))
    uint32_t srcRowOffset;
    uint32_t dstRowOffset;
    int32_t  globalYStart;
    int32_t  globalH;
    uint32_t rowsPerBlock;
    uint32_t reserved;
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

// Phase 1 VAE structs (mirror UpcelloVAEKernels.metal)
struct VaeConv1x1Params {
    uint32_t M;
    uint32_t N;
    uint32_t addResidual;
    uint32_t srcMOffset;
    uint32_t dstMOffset;
    uint32_t reserved;
};

struct VaeMidAttnSplitParams {
    int32_t  kBegin;
    int32_t  kEnd;
    uint32_t flags; // bit 0 = isFirst, bit 1 = isLast
    uint32_t reserved;
};

struct VaeUpConv2x2Params {
    int32_t  baseOff;
    int32_t  srcYStart;
    int32_t  srcHOut;
    int32_t  dstYOffset;
    int32_t  O_total;
    int32_t  reserved;
};

struct VaeQuant64Params {
    uint32_t W;
    uint32_t H;
    uint32_t C;
    uint32_t dstRowOffset;
    uint32_t blockOffset;
    uint32_t rowsPerBlock;
    uint32_t reserved0;
    uint32_t reserved1;
};

struct VaeDequantStripParams {
    uint32_t W;
    uint32_t totalH;
    uint32_t C;
    uint32_t outYStart;
    int32_t  gatherYStart;
    uint32_t gatherRows;
    uint32_t savedCount;
    uint32_t applySiLU;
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
constexpr uint64_t kSlotK1_SQ_10240   = 2 * 256;
constexpr uint64_t kSlotK2_QKV        = 3 * 256;
constexpr uint64_t kSlotK2_AttnOut    = 4 * 256;
constexpr uint64_t kSlotK2_FFIn       = 5 * 256;
constexpr uint64_t kSlotK2_FFOut      = 6 * 256;
constexpr uint64_t kSlotK5b_Flow      = 7 * 256;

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

enum class BarrierKind : uint8_t {
    None = 0,
    Compute = 1,
    Blit = 2,
    AliasCompute = 3,
    AliasBlit = 4,
};

inline void encodeComputeBarrier(id<MTL4ComputeCommandEncoder> enc) {
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];
}

inline void encodeBlitBarrier(id<MTL4ComputeCommandEncoder> enc) {
    const MTLStages stages = MTLStageDispatch | MTLStageBlit;
    [enc barrierAfterEncoderStages:stages
               beforeEncoderStages:stages
                 visibilityOptions:MTL4VisibilityOptionDevice];
}

inline void encodeAliasBarrier(id<MTL4ComputeCommandEncoder> enc, bool hasBlit = false) {
    const MTLStages stages = hasBlit ? (MTLStageDispatch | MTLStageBlit) : MTLStageDispatch;
    [enc barrierAfterEncoderStages:stages
               beforeEncoderStages:stages
                 visibilityOptions:(MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias)];
}

inline void encodeBarrierKind(id<MTL4ComputeCommandEncoder> enc, BarrierKind kind) {
    switch (kind) {
        case BarrierKind::None:
            break;
        case BarrierKind::Compute:
            encodeComputeBarrier(enc);
            break;
        case BarrierKind::Blit:
            encodeBlitBarrier(enc);
            break;
        case BarrierKind::AliasCompute:
            encodeAliasBarrier(enc, false);
            break;
        case BarrierKind::AliasBlit:
            encodeAliasBarrier(enc, true);
            break;
    }
}

struct LinearWeightBinding {
    uint32_t K;
    uint32_t N;
    id<MTLTensor> weightTensor;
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
    static constexpr uint32_t kCBSlotCount = 2u;

    enum class CBStageKind : uint8_t {
        None = 0,
        VAEEnc = 1,
        DiT = 2,
        VAEDec = 3,
        Tiling = 4,
    };

    struct ProfileSpan {
        uint32_t bucket;
        uint32_t startSlot;
        uint32_t endSlot;
    };

    struct CBProfileSlot {
        id<MTL4CounterHeap> counterHeap = nil;
        uint32_t nextCounterSlot = 0;
        uint32_t lastTimestampSlot = 0;
        uint32_t cbStartSlot = 0;
        uint32_t cbEndSlot = 0;
        bool cbProfileActive = false;
        bool cbNeedsEndTimestamp = false;
        std::vector<ProfileSpan> cbSpans;
    };

    struct InFlightCBSlot {
        bool inFlight = false;
        std::shared_ptr<upcello::CommitSyncState> syncState;
        dispatch_semaphore_t sem = nil;
        CBStageKind stageKind = CBStageKind::None;
        uint64_t submitOrder = 0;
    };

    id<MTLDevice> device = nil;
    id<MTL4CommandQueue> queue = nil;
    // R7: 2-slot double-buffered command encoding rings (`inFlight <= 2`, watchdog-safe)
    id<MTL4CommandAllocator> allocators[kCBSlotCount] = {nil, nil};
    id<MTL4CommandBuffer> cmdBufs[kCBSlotCount] = {nil, nil};
    id<MTL4ArgumentTable> argTables[kCBSlotCount] = {nil, nil};
    id<MTLBuffer> bufVAEParamsSlots[kCBSlotCount] = {nil, nil};
    std::atomic<bool> commandBufferOverlapEnabled{true};
    bool deferStageDrain = false;
    uint32_t activeCBSlot = 0;
    uint32_t nextCBSlot = 0;
    uint64_t nextCBSubmitOrder = 1;
    InFlightCBSlot inFlightSlots[kCBSlotCount];
    double stageGpuMs[5] = {0.0, 0.0, 0.0, 0.0, 0.0};

    // Active-slot aliases (always mirror slot `activeCBSlot` during CB encoding)
    id<MTL4CommandAllocator> allocator = nil;
    id<MTL4CommandBuffer> cmdBuf = nil;
    id<MTL4ArgumentTable> argTable = nil;
    id<MTL4Compiler> compiler = nil;
    id<MTLLibrary> vaeLib = nil;
    id<MTL4Archive> loadedArchive = nil;
    MTL4CompilerTaskOptions *lookupTaskOpts = nil;
    bool supportsApple11 = false;
    bool useInt8QK = false;
    bool useMacDiTSchedule = false;
    bool useMacVAESchedule = false;
    bool initialStrip512 = false;
    bool vaePSOs768Ready = false;
    bool vaePSOs512Ready = false;
    bool psoArchiveHit = false;
    bool psoArchiveHadMiss = false;
    double psoCompileMilliseconds = 0.0;
    double totalInitMilliseconds = 0.0;

    // UPCM zero-copy mmap container
    id<MTLBuffer> mmapBuf = nil;
    int upcmFd = -1;
    size_t fileSize = 0;
    uint64_t payloadStart = 0;
    size_t pageAlignedSize = 0;
    static constexpr uint32_t tierId = upcello::kRequiredTier;
    uint32_t numBlocks = 0;
    uint32_t numBakedTimesteps = 0;
    std::vector<float> bakedTimesteps;

    // R6: Sliding-window mmap slab prefetch spans & background Darwin F_RDADVISE queue
    struct MmapByteRange {
        uint64_t start = UINT64_MAX;
        uint64_t end = 0;
        void include(uint64_t off, uint64_t len) {
            if (len == 0) return;
            start = std::min(start, off);
            end = std::max(end, off + len);
        }
        void merge(const MmapByteRange &other) {
            if (!other.valid()) return;
            start = std::min(start, other.start);
            end = std::max(end, other.end);
        }
        bool valid() const { return start < end; }
    };
    std::vector<MmapByteRange> ditBlockMmapRanges;
    MmapByteRange ditSharedMmapRange{};
    MmapByteRange vaeEncMmapRange{};
    MmapByteRange vaeDecMmapRange{};
    dispatch_queue_t prefetchQueue = nil;
    std::shared_ptr<std::atomic<bool>> prefetchCancelled = std::make_shared<std::atomic<bool>>(false);
    uint64_t prefetchedSlabsMask = 0ull; // Bitmask: 0=vaeEnc, 1=ditShared, 2=vaeDec, 8+chunkIdx=DiT chunk
    bool prefetchAllOnSubmit = false;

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

    // Unified Private Placement Activation Heap (512 MiB strip on 12 GB iOS / 768 MiB full-res on 16 GB+)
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
    id<MTLBuffer> vaeStrip384 = nil;        // [384 .. 420 MiB) (36 MiB: folded upsample or final GN scratch)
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
    id<MTLComputePipelineState> psoMatmulW8A8 = nil;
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
    id<MTLComputePipelineState> psoVaeConvS1_1024x66 = nil;
    id<MTLComputePipelineState> psoVaeConvS2_256 = nil;
    id<MTLComputePipelineState> psoVaeConvS2_512 = nil;
    id<MTLComputePipelineState> psoVaeConvS2_1024 = nil;
    id<MTLComputePipelineState> psoVaeConv1x1 = nil;
    id<MTLComputePipelineState> psoVaeLinear = nil;
    id<MTLComputePipelineState> psoVaeGatherStrip = nil;
    id<MTLComputePipelineState> psoVaeSplitQKV512 = nil;
    id<MTLComputePipelineState> psoVaeMidFlashAttn = nil;

    // Compiled Tiling Metal 4.1 PSOs (K7)
    id<MTLComputePipelineState> psoTilingBicubicTile = nil;
    id<MTLComputePipelineState> psoTilingBicubicResize = nil;
    id<MTLComputePipelineState> psoTilingAccumHann = nil;
    id<MTLComputePipelineState> psoTilingFinalizeRows = nil;
    id<MTLComputePipelineState> psoTilingClearRing = nil;
    id<MTLComputePipelineState> psoTilingFinalizeRGBA8 = nil;
    id<MTLComputePipelineState> psoTilingFinalizeRGBA16 = nil;
    id<MTLComputePipelineState> psoTilingTileNCHWToRGBA8 = nil;
    id<MTLComputePipelineState> psoTilingTileNCHWToRGBA16 = nil;
    bool hasTiling = false;

    // Hardware GPU Timestamp Telemetry (2-slot MTL4CounterHeap + os_signpost)
    bool profilingEnabled = false;
    uint8_t activeVaeStage = 0; // 0 = encoder, 1 = decoder
    uint32_t profileNestDepth = 0;
    double profileSessionStartWall = 0.0;
    CBProfileSlot profileSlots[kCBSlotCount];
    UpcelloKernelProfileReport lastProfile{};
    os_log_t signpostLog = nil;

    // === Phase 1C DiT fields ===
    id<MTLComputePipelineState> psoW8A8AttnOut = nil;
#if defined(UPCELLO_OFFLINE_QC)
    id<MTLComputePipelineState> psoBF16AttnOut = nil;
    id<MTLComputePipelineState> psoBF16FFIn = nil;
    id<MTLComputePipelineState> psoBF16FFOut = nil;
#endif

    // === Phase 2 DiT/Attn fields ===
    struct BlockInvSmoothOffsets {
        uint64_t qkv = 0;
        uint64_t attnOut = 0;
        uint64_t ffIn = 0;
        uint64_t ffOut = 0;
    };
    id<MTLBuffer> bufInvSmoothScales = nil;
    std::vector<BlockInvSmoothOffsets> invSmoothOffsets;
    id<MTLTensor> tenHI8_FF_10240 = nil;
    id<MTLComputePipelineState> psoQuantTokens2560 = nil;
    id<MTLComputePipelineState> psoW8A8QKVFused = nil;
#if defined(UPCELLO_OFFLINE_QC)
    id<MTLComputePipelineState> psoBF16QKVFused = nil;
#endif
    id<MTLComputePipelineState> psoW8A8FFInG256 = nil;
    id<MTLComputePipelineState> psoW8A8FFOutG256 = nil;

    // === Phase 3 DiT/Attn fields ===
    id<MTLComputePipelineState> psoW8A8FFInG512 = nil;
    id<MTLComputePipelineState> psoW8A8FFOutG512 = nil;

    // === Phase 1 VAE fields ===
    // A1: Mid-block Split-KV accumulators (reusing freed vaeMidQKV [32..80 MiB) -> 0 MiB extra heap!)
    id<MTLBuffer> vaeMidOAccFP32 = nil;          // [32 .. 64 MiB) (16384 * 512 * 4 B = 32 MiB)
    id<MTLBuffer> vaeMidML = nil;                // [64 .. 65 MiB) (16384 * 2 * 4 B = 128 KiB)

    // V2: CPU-folded 2x2 upsampler weights (18 MiB shared, resident in weightResidencySet)
    id<MTLBuffer> vaeBufFoldedUpWeights = nil;   // up0 (8M) + up1 (8M) + up2 (2M) = 18 MiB
    id<MTLTensor> vaeFoldedUpTensors[3][4] = {}; // [upIdx 0..2][phase py*2+px 0..3]

    // V1: 512 MiB Studio single-pass up2.up + up3.res0..2 buffers (all strictly inside [0..512 MiB))
    id<MTLBuffer> vaeBuf512_T0Scales = nil;      // [128 .. 136 MiB) (8 MiB: 1024x1024x4 FP16)
    id<MTLBuffer> vaeBuf512_H01Scales = nil;     // [136 .. 140 MiB) (4 MiB: 1024x1024x2 FP16)
    id<MTLBuffer> vaeBuf512_StripT0 = nil;       // [140 .. 157 MiB) (17 MiB: 34x1024x256 BF16)
    id<MTLBuffer> vaeBuf512_StripH1Act = nil;    // [140 .. 149 MiB) (9 MiB: 34x1024x128 BF16)
    id<MTLBuffer> vaeBuf512_StripSC = nil;       // [157 .. 165 MiB) (8 MiB: 32x1024x128 BF16)
    id<MTLBuffer> vaeBuf512_StripH1 = nil;       // [165 .. 173 MiB) (8 MiB: 32x1024x128 BF16)
    id<MTLBuffer> vaeBufSaveScales = nil;        // 16 KiB private aux (1 row of T0_scales = 8 KiB)

    // V1: 512 MiB strict-BF16 down0.res0..1 (and strict-BF16 up3) buffers (exact 512.0 MiB, 64-row tail)
    id<MTLBuffer> vaeBuf512_Down0Main = nil;     // [256 .. 496 MiB) (240 MiB: 960x1024x128 BF16)
    id<MTLBuffer> vaeBuf512_Down0Act34 = nil;    // [496 .. 505 MiB) (9 MiB: 34x1024x128 BF16)
    id<MTLBuffer> vaeBuf512_Down0Act18 = nil;    // [496 .. 501 MiB) (5 MiB: 18x1024x128 BF16)
    id<MTLBuffer> vaeBuf512_Down0Tmp16 = nil;    // [501 .. 505 MiB) (4 MiB: 16x1024x128 BF16)
    id<MTLBuffer> vaeBufGNPartials_506 = nil;    // [506 .. 510 MiB) Reference strip decoder only
    id<MTLBuffer> vaeBuf512_Down0TailAct = nil;  // [256 .. 265 MiB) (9 MiB: 34x1024x128 BF16)

    // V1: 768 MiB strict-BF16 1.00x up2.up + up3.res0 buffers (non-nil iff heap >= 768 MiB)
    id<MTLBuffer> vaeBuf768_T0 = nil;            // [0   .. 512 MiB) (512 MiB: 1024x1024x256 BF16)
    id<MTLBuffer> vaeBuf768_Y512 = nil;          // [640 .. 768 MiB) (128 MiB: 512x512x256 BF16)
    id<MTLBuffer> vaeBuf768_StripA = nil;        // [640 .. 657 MiB) (17 MiB: s=0..15)
    id<MTLBuffer> vaeBuf768_SC01 = nil;          // [665 .. 681 MiB) (16 MiB: SC[0..1] held until s=2)
    id<MTLBuffer> vaeBuf768_StripB = nil;        // [200 .. 217 MiB) (17 MiB: s=16..23)
    id<MTLBuffer> vaeBuf768_StripC = nil;        // [260 .. 277 MiB) (17 MiB: s=24..31)

    // Phase 1 VAE PSOs
    id<MTLComputePipelineState> psoVaeLinearQKVSplit512 = nil;
    id<MTLComputePipelineState> psoVaeMidFlashAttn8SG = nil;
    id<MTLComputePipelineState> psoVaeRgbToConvIn3 = nil;
    id<MTLComputePipelineState> psoVaeDecGNConvOutRgb = nil;
    id<MTLComputePipelineState> psoVaeGNPartialV2 = nil;
    id<MTLComputePipelineState> psoVaeQuant64AndGNStats = nil;
    id<MTLComputePipelineState> psoVaeDequant64GatherStrip = nil;
    id<MTLComputePipelineState> psoVaeDequant64GNApplyStrip = nil;
    id<MTLComputePipelineState> psoVaeConvS1_1024x34 = nil;
    id<MTLComputePipelineState> psoVaeConvS1_1024x18 = nil;
    id<MTLComputePipelineState> psoVaeConvS1_1024x960 = nil;
    id<MTLComputePipelineState> psoVaeUpConv2x2_128 = nil;
    id<MTLComputePipelineState> psoVaeUpConv2x2_256 = nil;
    id<MTLComputePipelineState> psoVaeUpConv2x2_512 = nil;

    // === Phase 2 VAE fields ===
    // V3: Compile-time specialized conv3x3 PSOs [epilogueMode: 0=store, 1=resInPlace, 2=resOutOfPlace][emitGN: 0=no, 1=yes]
    id<MTLComputePipelineState> psoVaeConvS1_128_ep[2][2] = {};
    id<MTLComputePipelineState> psoVaeConvS1_256_ep[2][2] = {};
    id<MTLComputePipelineState> psoVaeConvS1_512_ep[3][2] = {};
    id<MTLComputePipelineState> psoVaeConvS1_512x34_ep[3][2] = {};
    id<MTLComputePipelineState> psoVaeConvS1_1024_ep[2][2] = {};
    id<MTLComputePipelineState> psoVaeConvS1_1024x66_ep[2][2] = {};
    id<MTLComputePipelineState> psoVaeConvS1_1024x34_ep[2][2] = {};
    id<MTLComputePipelineState> psoVaeConvS1_1024x18_ep[1][2] = {};
    id<MTLComputePipelineState> psoVaeConvS1_1024x960_ep[2][2] = {};
    id<MTLComputePipelineState> psoVaeConvS2_256_ep[1][2] = {};
    id<MTLComputePipelineState> psoVaeConvS2_512_ep[1][2] = {};
    id<MTLComputePipelineState> psoVaeConvS2_1024_ep[1][2] = {};
    id<MTLComputePipelineState> psoVaeUpConv2x2_128_gn = nil;
    id<MTLComputePipelineState> psoVaeUpConv2x2_256_gn = nil;
    id<MTLComputePipelineState> psoVaeUpConv2x2_512_gn = nil;
    id<MTLComputePipelineState> psoVaeGNFinalize256 = nil;

    // V3c: SLC-resident ping-pong strip buffers (0 MiB extra heap!)
    id<MTLBuffer> vaeBufStrip512Act34 = nil;     // [384 .. 393 MiB) (9 MiB: 34x512x256/128 BF16, 512M & 768M!)
    id<MTLBuffer> vaeBufStrip512Act34B = nil;    // [393 .. 402 MiB) (9 MiB: ping-pong partner for 512²!)
    id<MTLBuffer> vaeBuf512_StripT0B = nil;      // [176 .. 193 MiB) (17 MiB: ping-pong partner for Studio 512M up2.up!)
    id<MTLBuffer> vaeBuf512_StripH1ActB = nil;   // [149 .. 158 MiB) (9 MiB: ping-pong partner for Studio 512M up3!)
    id<MTLBuffer> vaeBuf512_StripH1B = nil;      // [173 .. 181 MiB) (8 MiB: ping-pong partner for Studio 512M up3 conv1!)
    id<MTLBuffer> vaeBuf768_Res1024Act66A = nil; // [512 .. 529 MiB) (17 MiB: 66x1024x128 BF16, 768M down0/up3.res1..2)
    id<MTLBuffer> vaeBuf768_Res1024Act66B = nil; // [529 .. 546 MiB) (17 MiB: ping-pong partner!)
    id<MTLBuffer> vaeBuf768_Up3Res0Act66A = nil; // [256 .. 273 MiB) (17 MiB: 66x1024x128 BF16, 768M up3.res0.conv2)
    id<MTLBuffer> vaeBuf768_Up3Res0Act66B = nil; // [273 .. 290 MiB) (17 MiB: ping-pong partner!)

    // V3b: Aliased 4 MiB fused GNPartial buffers for 1024² (8,192 blocks = 4 MiB, 0 MiB extra heap!)
    id<MTLBuffer> vaeBufGNPartials_196 = nil;    // [196 .. 200 MiB) (Studio 512M up3 conv2)
    id<MTLBuffer> vaeBufGNPartials_260 = nil;    // [260 .. 264 MiB) (Enc CB0 rgb_to_conv_in3, 512M & 768M)
    id<MTLBuffer> vaeBufGNPartials_768_292 = nil;// [292 .. 296 MiB) (768M up3.res0.conv2)
    id<MTLBuffer> vaeBufGNPartials_768_548 = nil;// [548 .. 552 MiB) (768M down0 & up3.res1..2)

    // === Phase 3 VAE fields ===
    // V5 (Studio only): On-init per-output-channel symmetric INT8 VAE Conv3x3 (asymmetric 255-level SiLU)
    // + Studio-only per-token INT8 Q@K^T Mid-Block FlashAttention (lossless BF16 P@V, 0 extra heap bytes!)
    struct VaeInt8WeightEntry {
        id<MTLTensor> weightTensorI8 = nil;
        uint64_t chScaleOffset = 0; // byte offset in vaeBufInt8Scales ([chScale, wSumAll, wTapSum[9]])
    };
    id<MTLBuffer> vaeBufInt8Weights = nil;        // Shared buffer holding quantized INT8 Conv3x3 weights
    id<MTLBuffer> vaeBufInt8Scales = nil;         // Shared buffer holding FP32 per-channel scales & tap sums
    id<MTLBuffer> vaeBufActScales = nil;          // Private 2 KiB aux buffer: 3x maxOut32 (768B) + 2x actScaleOff (512B)
    id<MTLBuffer> vaeMidQI8 = nil;                // [16 .. 24 MiB) (8 MiB: aliases dead vaeMidNorm after QKV linear)
    id<MTLBuffer> vaeMidKI8 = nil;                // [24 .. 32 MiB) (8 MiB: aliases dead vaeMidNorm after QKV linear)
    id<MTLBuffer> vaeMidQKScales = nil;           // [65 .. 66 MiB) (128 KiB used: Q_scale[16384] + K_scale[16384])
    std::unordered_map<uint64_t, VaeInt8WeightEntry> vaeConvI8Map; // Keyed by VaeConv3x3Binding::weightOffset

    // V5 PSOs: Asymmetric INT8 Conv3x3 [epilogueMode][emitGN], 32-TG quant, and INT8-QK Mid-Block FlashAttention
    id<MTLComputePipelineState> psoVaeConvI8S1_128_ep[2][2] = {};
    id<MTLComputePipelineState> psoVaeConvI8S1_256_ep[2][2] = {};
    id<MTLComputePipelineState> psoVaeConvI8S1_512_ep[3][2] = {};
    id<MTLComputePipelineState> psoVaeConvI8S1_512x34_ep[3][2] = {};
    id<MTLComputePipelineState> psoVaeConvI8S1_1024x66_ep[2][2] = {};
    id<MTLComputePipelineState> psoVaeConvI8S1_1024x34_ep[2][2] = {};
    id<MTLComputePipelineState> psoVaeGNSiLUAbsMax32 = nil;
    id<MTLComputePipelineState> psoVaeGNApplyQuantI8 = nil;
    id<MTLComputePipelineState> psoVaeDequant64GNSiLUAbsMax32 = nil;
    id<MTLComputePipelineState> psoVaeDequant64GNApplyQuantI8 = nil;
    id<MTLComputePipelineState> psoVaeQuantQK512I8 = nil;
    id<MTLComputePipelineState> psoVaeMidFlashAttnI8QK8SG = nil;
};

namespace upcello {

inline uint64_t queryProcessFootprintBytes() {
    task_vm_info_data_t vmInfo{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    kern_return_t kr = task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vmInfo), &count);
    if (kr == KERN_SUCCESS) {
        return static_cast<uint64_t>(vmInfo.phys_footprint);
    }
    return 0ull;
}

inline void ensureCounterHeap(UpcelloMetal4EngineOpaque *eng) {
    if (!eng || !eng->profilingEnabled || !eng->device) return;
    for (uint32_t s = 0; s < UpcelloMetal4EngineOpaque::kCBSlotCount; ++s) {
        if (eng->profileSlots[s].counterHeap != nil) continue;
        MTL4CounterHeapDescriptor *desc = [[MTL4CounterHeapDescriptor alloc] init];
        desc.type = MTL4CounterHeapTypeTimestamp;
        desc.count = 2048u;
        NSError *err = nil;
        eng->profileSlots[s].counterHeap = [eng->device newCounterHeapWithDescriptor:desc error:&err];
        if (eng->profileSlots[s].counterHeap) {
            eng->profileSlots[s].counterHeap.label = [NSString stringWithFormat:@"UpcelloMetal4TimestampHeap_%u", s];
        }
    }
}

inline void sampleEngineFootprint(UpcelloMetal4EngineOpaque *eng) {
    if (!eng) return;
    const uint64_t fp = queryProcessFootprintBytes();
    if (fp > eng->lastProfile.peakFootprintBytes) {
        eng->lastProfile.peakFootprintBytes = fp;
    }
    if (eng->device) {
        const uint64_t alloc = static_cast<uint64_t>(eng->device.currentAllocatedSize);
        if (alloc > eng->lastProfile.metalAllocatedBytes) {
            eng->lastProfile.metalAllocatedBytes = alloc;
        }
    }
}

struct ProfileSessionScope {
    UpcelloMetal4EngineOpaque *eng = nullptr;
    os_signpost_id_t spid = OS_SIGNPOST_ID_INVALID;
    const char *stageLabel = nullptr;
    bool sampleFootprintOnExit = false;

    ProfileSessionScope(UpcelloMetal4EngineOpaque *e, const char *label, bool sampleOnExit = false)
        : eng(e), stageLabel(label), sampleFootprintOnExit(sampleOnExit) {
        if (!eng) return;
        if (eng->profileNestDepth == 0u) {
            std::memset(&eng->lastProfile, 0, sizeof(eng->lastProfile));
            eng->lastProfile.profilingEnabled = eng->profilingEnabled;
            eng->profileSessionStartWall = CFAbsoluteTimeGetCurrent();
            ensureCounterHeap(eng);
            eng->lastProfile.counterHeapUsed = (eng->profilingEnabled && eng->profileSlots[0].counterHeap != nil);
        }
        eng->profileNestDepth += 1u;
        if (eng->signpostLog) {
            spid = os_signpost_id_generate(eng->signpostLog);
            os_signpost_interval_begin(eng->signpostLog, spid, "UpcelloStage", "%{public}s", stageLabel ? stageLabel : "stage");
        }
    }

    ~ProfileSessionScope() {
        if (!eng) return;
        if (eng->signpostLog && spid != OS_SIGNPOST_ID_INVALID) {
            os_signpost_interval_end(eng->signpostLog, spid, "UpcelloStage", "%{public}s", stageLabel ? stageLabel : "stage");
        }
        if (eng->profileNestDepth > 0u) {
            eng->profileNestDepth -= 1u;
        }
        if (eng->profileNestDepth == 0u) {
            eng->lastProfile.totalWallMilliseconds = (CFAbsoluteTimeGetCurrent() - eng->profileSessionStartWall) * 1000.0;
            sampleEngineFootprint(eng);
        } else if (sampleFootprintOnExit && !eng->profilingEnabled) {
            sampleEngineFootprint(eng);
        }
    }
};

inline void markCBNeedsEndTimestamp(UpcelloMetal4EngineOpaque *eng) {
    if (!eng) return;
    eng->profileSlots[eng->activeCBSlot].cbNeedsEndTimestamp = true;
}

inline void beginCBProfile(UpcelloMetal4EngineOpaque *eng, id<MTL4ComputeCommandEncoder> enc) {
    if (!eng) return;
    auto &ps = eng->profileSlots[eng->activeCBSlot];
    ps.cbSpans.clear();
    ps.nextCounterSlot = 0u;
    ps.lastTimestampSlot = 0u;
    ps.cbStartSlot = 0u;
    ps.cbEndSlot = 0u;
    ps.cbProfileActive = false;
    ps.cbNeedsEndTimestamp = false;
    if (!eng->profilingEnabled) return;
    ensureCounterHeap(eng);
    if (!ps.counterHeap || ps.counterHeap.count < 4u) return;
    [ps.counterHeap invalidateCounterRange:NSMakeRange(0, ps.counterHeap.count)];
    ps.cbStartSlot = ps.nextCounterSlot++;
    ps.lastTimestampSlot = ps.cbStartSlot;
    [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ps.counterHeap atIndex:ps.cbStartSlot];
    ps.cbProfileActive = true;
}

inline void endCBProfile(UpcelloMetal4EngineOpaque *eng, id<MTL4ComputeCommandEncoder> enc) {
    if (!eng) return;
    auto &ps = eng->profileSlots[eng->activeCBSlot];
    if (!ps.cbProfileActive || !ps.counterHeap) return;
    if (!ps.cbNeedsEndTimestamp) {
        ps.cbEndSlot = ps.lastTimestampSlot;
        return;
    }
    if (ps.nextCounterSlot < ps.counterHeap.count) {
        encodeBlitBarrier(enc);
        ps.cbEndSlot = ps.nextCounterSlot++;
        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ps.counterHeap atIndex:ps.cbEndSlot];
        ps.lastTimestampSlot = ps.cbEndSlot;
        ps.cbNeedsEndTimestamp = false;
    } else {
        ps.cbProfileActive = false;
    }
}

inline void resolveCBProfileForSlot(UpcelloMetal4EngineOpaque *eng, uint32_t slot, double cbGpuMs) {
    if (!eng || slot >= UpcelloMetal4EngineOpaque::kCBSlotCount) return;
    auto &ps = eng->profileSlots[slot];
    eng->lastProfile.commandBufferCount += 1u;
    eng->lastProfile.totalGpuMilliseconds += cbGpuMs;
    if (!eng->profilingEnabled) {
        ps.cbProfileActive = false;
        ps.cbSpans.clear();
        return;
    }
    sampleEngineFootprint(eng);
    if (!ps.cbProfileActive || !ps.counterHeap || ps.nextCounterSlot < 2u) {
        ps.cbProfileActive = false;
        ps.cbSpans.clear();
        return;
    }
    NSData *resolved = [ps.counterHeap resolveCounterRange:NSMakeRange(0, ps.nextCounterSlot)];
    if (resolved && resolved.length >= static_cast<NSUInteger>(ps.nextCounterSlot) * sizeof(MTL4TimestampHeapEntry)) {
        const auto *entries = static_cast<const MTL4TimestampHeapEntry *>(resolved.bytes);

        // Query exact GPU timestamp frequency from Metal 4 (falling back to Apple Silicon Mach timebase).
        double hardwareMsPerTick = 0.0;
        if (eng->device) {
            const uint64_t freqHz = [eng->device queryTimestampFrequency];
            if (freqHz > 0ull) {
                hardwareMsPerTick = 1000.0 / static_cast<double>(freqHz);
            }
        }
        if (hardwareMsPerTick <= 0.0) {
            mach_timebase_info_data_t tb{};
            mach_timebase_info(&tb);
            hardwareMsPerTick = (tb.denom > 0u)
                ? ((static_cast<double>(tb.numer) / static_cast<double>(tb.denom)) * 1e-6)
                : 1e-6;
        }

        // Inspect spans first so we know whether slot 0 (or any span start) resolved to 0.
        uint32_t zeroStartSpanIdx = UINT32_MAX;
        uint32_t zeroStartCount = 0u;
        uint64_t spanTickSum = 0ull;
        for (uint32_t idx = 0u; idx < static_cast<uint32_t>(ps.cbSpans.size()); ++idx) {
            const auto &span = ps.cbSpans[idx];
            const uint64_t t0 = entries[span.startSlot].timestamp;
            const uint64_t t1 = entries[span.endSlot].timestamp;
            if (t1 > t0 && t0 != 0ull) {
                spanTickSum += (t1 - t0);
            } else if (t0 == 0ull && t1 != 0ull) {
                zeroStartSpanIdx = idx;
                zeroStartCount += 1u;
            }
        }

        uint64_t firstTs = 0ull;
        uint64_t lastTs = 0ull;
        for (uint32_t s = 0u; s < ps.nextCounterSlot; ++s) {
            const uint64_t ts = entries[s].timestamp;
            if (ts != 0ull) {
                if (firstTs == 0ull) firstTs = ts;
                lastTs = ts;
            }
        }

        const bool startSlotValid = (ps.cbStartSlot < ps.nextCounterSlot) &&
                                    (entries[ps.cbStartSlot].timestamp != 0ull);
        double msPerTick = hardwareMsPerTick;
        if (startSlotValid && zeroStartCount == 0u && lastTs > firstTs && cbGpuMs > 0.0) {
            const uint64_t denomTicks = std::max(lastTs - firstTs, spanTickSum);
            if (denomTicks > 0ull) {
                msPerTick = cbGpuMs / static_cast<double>(denomTicks);
            }
        }

        eng->lastProfile.counterHeapUsed = true;
        double accountedMs = 0.0;
        for (uint32_t idx = 0u; idx < static_cast<uint32_t>(ps.cbSpans.size()); ++idx) {
            const auto &span = ps.cbSpans[idx];
            if (span.bucket >= UPCELLO_PROFILE_BUCKET_COUNT) continue;
            eng->lastProfile.bucketDispatchCount[span.bucket] += 1u;
            const uint64_t t0 = entries[span.startSlot].timestamp;
            const uint64_t t1 = entries[span.endSlot].timestamp;
            if (t1 > t0 && t0 != 0ull) {
                const double ms = static_cast<double>(t1 - t0) * msPerTick;
                eng->lastProfile.bucketGpuMilliseconds[span.bucket] += ms;
                accountedMs += ms;
            }
        }
        if (zeroStartCount == 1u && zeroStartSpanIdx < ps.cbSpans.size() && cbGpuMs > accountedMs) {
            const uint32_t b = ps.cbSpans[zeroStartSpanIdx].bucket;
            if (b < UPCELLO_PROFILE_BUCKET_COUNT) {
                eng->lastProfile.bucketGpuMilliseconds[b] += (cbGpuMs - accountedMs);
            }
        }
    }
    ps.cbProfileActive = false;
    ps.cbSpans.clear();
}

inline void resolveCBProfile(UpcelloMetal4EngineOpaque *eng, double cbGpuMs) {
    if (!eng) return;
    resolveCBProfileForSlot(eng, eng->activeCBSlot, cbGpuMs);
}

struct ScopedGpuProfile {
    UpcelloMetal4EngineOpaque *eng = nullptr;
    id<MTL4ComputeCommandEncoder> enc = nil;
    uint32_t slot = 0;
    uint32_t bucket = 0;
    uint32_t startSlot = 0;
    BarrierKind trailingBarrier = BarrierKind::None;
    bool active = false;

    ScopedGpuProfile(
        UpcelloMetal4EngineOpaque *e,
        id<MTL4ComputeCommandEncoder> encoder,
        uint32_t b,
        BarrierKind barrier = BarrierKind::None
    ) : eng(e), enc(encoder), slot(e ? e->activeCBSlot : 0u), bucket(b), trailingBarrier(barrier) {
        if (!eng || !enc) return;
        auto &ps = eng->profileSlots[slot];
        if (!ps.cbProfileActive || !ps.counterHeap) return;
        // Reserve 1 trailing slot for cbEndSlot
        if (ps.nextCounterSlot + 2u <= ps.counterHeap.count) {
            startSlot = ps.lastTimestampSlot;
            active = true;
        }
    }

    ~ScopedGpuProfile() {
        if (active) {
            auto &ps = eng->profileSlots[slot];
            // Drain the just-dispatched kernel using at least Compute visibility before stamping its
            // end timestamp, reusing the caller's trailing barrier so we NEVER double-barrier!
            const BarrierKind drainKind = (trailingBarrier == BarrierKind::None)
                ? BarrierKind::Compute
                : trailingBarrier;
            encodeBarrierKind(enc, drainKind);
            const uint32_t endSlot = ps.nextCounterSlot++;
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ps.counterHeap atIndex:endSlot];
            ps.lastTimestampSlot = endSlot;
            ps.cbSpans.push_back({bucket, startSlot, endSlot});
            ps.cbNeedsEndTimestamp = false;
        } else if (trailingBarrier != BarrierKind::None) {
            encodeBarrierKind(enc, trailingBarrier);
        }
    }
};

inline bool checkEngineCancelled(UpcelloMetal4EngineOpaque *eng) {
    if (eng && eng->activeCancelFn && eng->activeCancelFn(eng->activeCancelCtx)) {
        eng->activeCancelled = true;
        return true;
    }
    return eng ? eng->activeCancelled : false;
}

/// R6: Asynchronously advises Darwin's Unified Buffer Cache (UBC) to read-ahead `[startOffset, endOffset)`
/// via `fcntl(fd, F_RDADVISE, &ra)` on `eng->prefetchQueue`. Unlike `madvise(MADV_WILLNEED)` on
/// `MAP_PRIVATE` (which faults PTEs into `phys_footprint` -> +4..8 GiB Jetsam hazard on iOS), `F_RDADVISE`
/// populates clean OS file cache pages with ZERO `phys_footprint` growth while overlapping NVMe/flash I/O
/// with active GPU compute.
inline void prefetchMmapRangeAsync(
    UpcelloMetal4EngineOpaque *eng,
    uint64_t startOffset,
    uint64_t endOffset
) {
    if (!eng || eng->upcmFd < 0 || !eng->prefetchQueue || startOffset >= endOffset) return;
    const uint64_t alignedStart = (startOffset / kPageAlign) * kPageAlign;
    const uint64_t clampedEnd = std::min<uint64_t>(endOffset, static_cast<uint64_t>(eng->fileSize));
    if (alignedStart >= clampedEnd) return;

    const int fd = eng->upcmFd;
    std::shared_ptr<std::atomic<bool>> cancelFlag = eng->prefetchCancelled;
    dispatch_async(eng->prefetchQueue, ^{
        if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) return;
        constexpr uint64_t kAdviseChunkBytes = 32ull * 1024ull * 1024ull;
        uint64_t cursor = alignedStart;
        while (cursor < clampedEnd) {
            if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) return;
            const uint64_t len = std::min<uint64_t>(kAdviseChunkBytes, clampedEnd - cursor);
            struct radvisory ra{};
            ra.ra_offset = static_cast<off_t>(cursor);
            ra.ra_count = static_cast<int>(len);
            (void)fcntl(fd, F_RDADVISE, &ra);
            cursor += len;
        }
    });
}

// Called on the engine's serial submission path. Defer file-wide advice until
// actual GPU use. The existing queue checks cancellation every 32 MiB.
inline void prefetchWeightsForFirstCommit(UpcelloMetal4EngineOpaque *eng) {
    if (!eng->prefetchAllOnSubmit) return;
    eng->prefetchAllOnSubmit = false;
    prefetchMmapRangeAsync(eng, 0u, eng->fileSize);
}

inline void prefetchDiTBlockRangeAsync(
    UpcelloMetal4EngineOpaque *eng,
    uint32_t startBlk,
    uint32_t endBlkInclusive,
    uint32_t bakedTimestepIndex
) {
    if (!eng || eng->ditBlockMmapRanges.empty() || startBlk > endBlkInclusive) return;
    const uint32_t maxBlk = std::min<uint32_t>(
        endBlkInclusive,
        static_cast<uint32_t>(eng->ditBlockMmapRanges.size()) - 1u
    );
    UpcelloMetal4EngineOpaque::MmapByteRange span{};
    for (uint32_t b = startBlk; b <= maxBlk; ++b) {
        span.merge(eng->ditBlockMmapRanges[b]);
    }
    if (span.valid()) {
        prefetchMmapRangeAsync(eng, span.start, span.end);
    }
    if (eng->numBakedTimesteps > 0u && bakedTimestepIndex < eng->numBakedTimesteps) {
        const uint64_t T = eng->numBakedTimesteps;
        const uint64_t c0 = eng->blockCondOffset +
            ((static_cast<uint64_t>(startBlk) * T + bakedTimestepIndex) * 7ull) * kModelDim * sizeof(float);
        const uint64_t c1 = eng->blockCondOffset +
            (((static_cast<uint64_t>(maxBlk) * T + bakedTimestepIndex) * 7ull) + 7ull) * kModelDim * sizeof(float);
        prefetchMmapRangeAsync(eng, c0, c1);
    }
}

inline void prefetchMmapRangeOnceAsync(
    UpcelloMetal4EngineOpaque *eng,
    uint32_t slabBit,
    uint64_t startOffset,
    uint64_t endOffset
) {
    if (!eng || slabBit >= 64u) return;
    const uint64_t mask = (1ull << slabBit);
    if ((eng->prefetchedSlabsMask & mask) != 0ull) return;
    eng->prefetchedSlabsMask |= mask;
    prefetchMmapRangeAsync(eng, startOffset, endOffset);
}

inline void prefetchDiTBlockRangeOnceAsync(
    UpcelloMetal4EngineOpaque *eng,
    uint32_t chunkIdx,
    uint32_t startBlk,
    uint32_t endBlkInclusive,
    uint32_t bakedTimestepIndex
) {
    if (!eng || eng->ditBlockMmapRanges.empty() || startBlk > endBlkInclusive) return;
    const uint32_t slabBit = 8u + chunkIdx;
    if (slabBit >= 64u) return;
    const uint64_t mask = (1ull << slabBit);
    if ((eng->prefetchedSlabsMask & mask) != 0ull) return;
    eng->prefetchedSlabsMask |= mask;
    prefetchDiTBlockRangeAsync(eng, startBlk, endBlkInclusive, bakedTimestepIndex);
}

inline void selectActiveCBSlot(UpcelloMetal4EngineOpaque *eng, uint32_t slot) {
    if (!eng || slot >= UpcelloMetal4EngineOpaque::kCBSlotCount) return;
    eng->activeCBSlot = slot;
    eng->allocator = eng->allocators[slot];
    eng->cmdBuf = eng->cmdBufs[slot];
    eng->argTable = eng->argTables[slot];
    eng->bufVAEParams = eng->bufVAEParamsSlots[slot];
    eng->vaeParamCursor = 0u;
}

/// Waits for in-flight command buffer slot `slot` to finish on GPU, resolves its per-slot
/// counter heap & stage timing, and retires the engine safely on 30 s watchdog timeout.
inline bool drainCBSlot(
    UpcelloMetal4EngineOpaque *eng,
    uint32_t slot,
    NSString **outErr
) {
    if (!eng || slot >= UpcelloMetal4EngineOpaque::kCBSlotCount) return true;
    auto &st = eng->inFlightSlots[slot];
    if (!st.inFlight) return true;

    dispatch_semaphore_t sem = st.sem;
    std::shared_ptr<CommitSyncState> sync = st.syncState;
    const auto stageKind = st.stageKind;

    st.inFlight = false;
    st.sem = nil;
    st.syncState.reset();
    st.stageKind = UpcelloMetal4EngineOpaque::CBStageKind::None;
    st.submitOrder = 0;

    if (!sem || !sync) return true;
    long timedOut = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 30LL * NSEC_PER_SEC));
    if (timedOut != 0) {
        {
            std::lock_guard<std::mutex> lock(sync->mtx);
            sync->timedOut = true;
        }
        eng->poisonedByTimeout = true;
        if (outErr) *outErr = @"MTL4 commit timed out after 30s; engine retired safely to prevent GPU UAF.";
        return false;
    }

    bool ok = false;
    double gpuMs = 0.0;
    NSString *errText = nil;
    {
        std::lock_guard<std::mutex> lock(sync->mtx);
        ok = sync->ok;
        gpuMs = sync->gpuMs;
        errText = sync->errText;
    }
    const size_t stageIdx = static_cast<size_t>(stageKind);
    if (ok && stageIdx < 5u) {
        eng->stageGpuMs[stageIdx] += gpuMs;
    }
    resolveCBProfileForSlot(eng, slot, gpuMs);
    if (!ok) {
        if (outErr && *outErr == nil) *outErr = errText;
        return false;
    }
    return true;
}

/// Drains all in-flight command buffer slots in chronological submission order.
inline bool drainAllCBSlots(
    UpcelloMetal4EngineOpaque *eng,
    NSString **outErr
) {
    if (!eng) return true;
    const bool in0 = eng->inFlightSlots[0].inFlight;
    const bool in1 = eng->inFlightSlots[1].inFlight;
    if (!in0 && !in1) return true;
    if (in0 && !in1) return drainCBSlot(eng, 0u, outErr);
    if (!in0 && in1) return drainCBSlot(eng, 1u, outErr);
    const uint32_t first = (eng->inFlightSlots[0].submitOrder <= eng->inFlightSlots[1].submitOrder) ? 0u : 1u;
    const uint32_t second = 1u - first;
    const bool ok0 = drainCBSlot(eng, first, outErr);
    const bool ok1 = drainCBSlot(eng, second, outErr);
    return ok0 && ok1;
}

/// R7: Encodes and commits a command buffer using the 2-slot double-buffered allocator/CB/param ring
/// (`inFlight <= 2` watchdog-safe). When `allowAsyncOverlap && eng->commandBufferOverlapEnabled`,
/// CPU encodes CB `k+1` into the idle slot while GPU executes CB `k`, emitting a producer queue
/// barrier (`MTLStageDispatch | MTLStageBlit`, `Device | ResourceAlias`) so CB `k+1` launches
/// back-to-back with zero host bubble. When overlap is disabled (e.g., thermal `.serious`/`.critical`/LPM),
/// degenerates cleanly to 1-in-flight synchronous commits.
inline bool submitEngineCB(
    UpcelloMetal4EngineOpaque *eng,
    bool allowAsyncOverlap,
    UpcelloMetal4EngineOpaque::CBStageKind stageKind,
    NSString **outErr,
    id<MTLResidencySet> extraResidencySet,
    void (^encodeWork)(id<MTL4ComputeCommandEncoder>)
) {
    if (!eng || eng->poisonedByTimeout) {
        if (outErr) *outErr = @"Metal 4.1 engine was retired after a previous GPU timeout; reload the model.";
        return false;
    }

    const bool doOverlap = allowAsyncOverlap &&
                           eng->commandBufferOverlapEnabled.load(std::memory_order_relaxed);
    uint32_t slot = 0u;
    if (!doOverlap) {
        if (!drainAllCBSlots(eng, outErr)) return false;
        slot = 0u;
    } else {
        slot = eng->nextCBSlot & 1u;
        // Wait ONLY for the older slot we are about to reuse, leaving the other slot executing on GPU!
        if (!drainCBSlot(eng, slot, outErr)) {
            drainAllCBSlots(eng, nullptr);
            return false;
        }
    }

    if (checkEngineCancelled(eng)) {
        drainAllCBSlots(eng, nullptr);
        if (outErr) *outErr = @"Cancelled";
        return false;
    }

    selectActiveCBSlot(eng, slot);
    [eng->allocator reset];
    [eng->cmdBuf beginCommandBufferWithAllocator:eng->allocator];
    if (extraResidencySet != nil) {
        [eng->cmdBuf useResidencySet:extraResidencySet];
    }
    id<MTL4ComputeCommandEncoder> enc = [eng->cmdBuf computeCommandEncoder];
    [enc setArgumentTable:eng->argTable];
    beginCBProfile(eng, enc);
    encodeWork(enc);
    endCBProfile(eng, enc);
    if (doOverlap) {
        // Producer queue barrier orders subsequent CBs on `eng->queue` with full placement-heap alias visibility.
        const MTLStages allStages = MTLStageDispatch | MTLStageBlit;
        [enc barrierAfterStages:allStages
              beforeQueueStages:allStages
              visibilityOptions:(MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias)];
    }
    [enc endEncoding];
    [eng->cmdBuf endCommandBuffer];

    auto state = std::make_shared<CommitSyncState>();
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);

    // Strongly retain all GPU resources referenced by this slot until Metal's feedback handler runs.
    id<MTL4CommandAllocator> keepAlloc = eng->allocators[slot];
    id<MTL4CommandBuffer> keepCB = eng->cmdBufs[slot];
    id<MTL4ArgumentTable> keepArg = eng->argTables[slot];
    id<MTLBuffer> keepParams = eng->bufVAEParamsSlots[slot];
    id<MTLHeap> keepHeap = eng->activationHeap;
    id<MTLBuffer> keepMmap = eng->mmapBuf;
    id<MTLResidencySet> keepW = eng->weightResidencySet;
    id<MTLResidencySet> keepA = eng->arenaResidencySet;
    id<MTLResidencySet> keepExtra = extraResidencySet;
    id<MTL4CounterHeap> keepCounters = eng->profileSlots[slot].counterHeap;

    MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        (void)keepAlloc;
        (void)keepCB;
        (void)keepArg;
        (void)keepParams;
        (void)keepHeap;
        (void)keepMmap;
        (void)keepW;
        (void)keepA;
        (void)keepExtra;
        (void)keepCounters;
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

    id<MTL4CommandBuffer> cbs[1] = {eng->cmdBufs[slot]};
    prefetchWeightsForFirstCommit(eng);
    [eng->queue commit:cbs count:1 options:opts];

    auto &inflight = eng->inFlightSlots[slot];
    inflight.inFlight = true;
    inflight.syncState = state;
    inflight.sem = sem;
    inflight.stageKind = stageKind;
    inflight.submitOrder = eng->nextCBSubmitOrder++;
    eng->nextCBSlot = (slot + 1u) & 1u;

    if (!doOverlap) {
        return drainCBSlot(eng, slot, outErr);
    }
    return true;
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
    const uint32_t slot = eng->activeCBSlot;
    auto state = std::make_shared<CommitSyncState>();
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);

    // Strongly retain all GPU resources referenced by this CB until Metal's feedback handler runs.
    id<MTL4CommandAllocator> keepAlloc = eng->allocator;
    id<MTL4CommandBuffer> keepCB = eng->cmdBuf;
    id<MTL4ArgumentTable> keepArg = eng->argTable;
    id<MTLBuffer> keepParams = eng->bufVAEParams;
    id<MTLHeap> keepHeap = eng->activationHeap;
    id<MTLBuffer> keepMmap = eng->mmapBuf;
    id<MTLResidencySet> keepW = eng->weightResidencySet;
    id<MTLResidencySet> keepA = eng->arenaResidencySet;
    id<MTLResidencySet> keepExtra = extraResidencySet;
    id<MTL4CounterHeap> keepCounters = eng->profileSlots[slot].counterHeap;

    MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        (void)keepAlloc;
        (void)keepCB;
        (void)keepArg;
        (void)keepParams;
        (void)keepHeap;
        (void)keepMmap;
        (void)keepW;
        (void)keepA;
        (void)keepExtra;
        (void)keepCounters;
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
    prefetchWeightsForFirstCommit(eng);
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

struct PSOBatchItem {
    id<MTLLibrary> library = nil;
    NSString *fnName = nil;
    NSUInteger reqThreads = 0;
    bool tgMultipleOf32 = true;
    __strong id<MTLComputePipelineState> *targetSlot = nullptr;
    MTLFunctionConstantValues *constantValues = nil;
    NSString *specializedName = nil;
};

void collectVAEPSOs(
    UpcelloMetal4EngineOpaque *eng,
    id<MTLLibrary> vaeLib,
    bool forStrip512,
    bool includeCommon,
    std::vector<PSOBatchItem> &outBatch
);

bool ensureVAEPSOsReady(
    UpcelloMetal4EngineOpaque *eng,
    bool forStrip512,
    NSString **outError
);

bool initVAEWeightsAndHeap(
    UpcelloMetal4EngineOpaque *eng,
    NSDictionary<NSString *, NSDictionary *> *tensorMap,
    NSError **outError
);

void collectTilingPSOs(
    UpcelloMetal4EngineOpaque *eng,
    id<MTLLibrary> tilingLib,
    std::vector<PSOBatchItem> &outBatch
);

} // namespace upcello

#endif /* !TARGET_OS_SIMULATOR */
