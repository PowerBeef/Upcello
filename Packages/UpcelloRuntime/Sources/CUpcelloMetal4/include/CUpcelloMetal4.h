#ifndef CUPCELLO_METAL4_H
#define CUPCELLO_METAL4_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    bool hasDefaultDevice;
    bool supportsApple10;
    bool supportsApple11;
    bool supportsMetal4;
    uint64_t physicalMemoryBytes;
    uint64_t recommendedMaxWorkingSetBytes;
    uint64_t availableProcMemoryBytes;
    char deviceName[128];
} UpcelloHardwareProbeResult;

typedef struct {
    bool succeeded;
    bool w8a8BitExact;
    bool w4a16UE8M0BitExact;
    bool erfGeluExact;
    double w8a8MaxAbsError;
    double w4a16MaxAbsError;
    double w8a8BenchTOPS;
    double w4a16BenchTFLOPS;
    double w8a8GpuMilliseconds;
    double w4a16GpuMilliseconds;
    char errorMessage[512];
} UpcelloMetal4SmokeReport;

typedef struct {
    bool succeeded;
    bool w8a8Passed;
    bool w4a16Passed;
    double w8a8MaxAbsError;
    double w4a16MaxAbsError;
    char errorMessage[512];
} UpcelloUPCMRoundtripReport;

UpcelloHardwareProbeResult upcello_probe_hardware(void);

/// Shared by pipeline selection, tensor bindings, the archive key and benchmark receipts.
bool upcello_dit_uses_int8_qk(uint32_t tierId, bool supportsApple11);

UpcelloMetal4SmokeReport upcello_run_metal4_smoke(
    const char *mslSourceUTF8,
    bool runBenchmarks
);

/// Verifies zero-copy mmap -> MTLDevice.newBufferWithBytesNoCopy -> MTLTensorBufferAttachments
/// directly against a Python-packed UPCM v1 `.upcello` file on the live Metal 4.1 GPU.
UpcelloUPCMRoundtripReport upcello_verify_upcm_gpu_roundtrip(
    const char *upcmFilePathUTF8,
    const char *mslSourceUTF8,
    const char *w8a8TensorNameUTF8,
    const char *w4a16TensorNameUTF8
);

// ============================================================================
// M2: Full Custom Metal 4.1 Inference Engine Handle (DiT + FLUX.1 VAE + Tiling)
// ============================================================================

typedef struct UpcelloMetal4EngineOpaque *UpcelloEngineRef;

typedef struct {
    bool succeeded;
    double ditGpuMilliseconds;
    double vaeEncGpuMilliseconds;
    double vaeDecGpuMilliseconds;
    double totalGpuMilliseconds;
    uint32_t tierId;
    uint32_t numBlocks;
    uint64_t heapSizeBytes;
    char errorMessage[512];
} UpcelloEngineRunReport;

typedef struct {
    uint32_t tierId;
    uint32_t numBlocks;
    uint32_t bakedTimestepCount;
    uint64_t heapSizeBytes;
    bool psoArchiveHit;
    double psoCompileMilliseconds;
    double totalInitMilliseconds;
} UpcelloEngineStats;

#define UPCELLO_PROFILE_BUCKET_COUNT 27

typedef enum {
    UPCELLO_PROF_DIT_PATCHIFY = 0,
    UPCELLO_PROF_DIT_ADALN_QUANT = 1,
    UPCELLO_PROF_DIT_QKV_LINEAR = 2,
    UPCELLO_PROF_DIT_QK_ROPE_SPLIT = 3,
    UPCELLO_PROF_DIT_FLASH_ATTN = 4,
    UPCELLO_PROF_DIT_ATTN_OUT_QUANT = 5,
    UPCELLO_PROF_DIT_ATTN_OUT_LINEAR = 6,
    UPCELLO_PROF_DIT_FF_IN_W8_BF16 = 7,
    UPCELLO_PROF_DIT_FF_OUT_QUANT = 8,
    UPCELLO_PROF_DIT_FF_OUT_W8_BF16 = 9,
    UPCELLO_PROF_DIT_FINAL_OUT = 10,
    UPCELLO_PROF_VAE_ENC_IO_RGB = 11,
    UPCELLO_PROF_VAE_ENC_CONV3X3 = 12,
    UPCELLO_PROF_VAE_ENC_CONV1X1 = 13,
    UPCELLO_PROF_VAE_ENC_GROUPNORM = 14,
    UPCELLO_PROF_VAE_ENC_MID_FLASH_ATTN = 15,
    UPCELLO_PROF_VAE_ENC_MID_LINEAR = 16,
    UPCELLO_PROF_VAE_DEC_IO_RGB = 17,
    UPCELLO_PROF_VAE_DEC_CONV3X3 = 18,
    UPCELLO_PROF_VAE_DEC_CONV1X1 = 19,
    UPCELLO_PROF_VAE_DEC_GROUPNORM = 20,
    UPCELLO_PROF_VAE_DEC_MID_FLASH_ATTN = 21,
    UPCELLO_PROF_VAE_DEC_MID_LINEAR = 22,
    UPCELLO_PROF_VAE_DEC_UPSAMPLE_STRIP = 23,
    UPCELLO_PROF_TILING_BICUBIC = 24,
    UPCELLO_PROF_TILING_HANN_BLEND = 25,
    UPCELLO_PROF_TILING_ROW_FINALIZE = 26
} UpcelloProfileBucket;

typedef struct {
    bool profilingEnabled;
    bool counterHeapUsed;
    uint32_t commandBufferCount;
    double totalGpuMilliseconds;
    double totalWallMilliseconds;
    uint64_t peakFootprintBytes;
    uint64_t metalAllocatedBytes;
    double bucketGpuMilliseconds[UPCELLO_PROFILE_BUCKET_COUNT];
    uint32_t bucketDispatchCount[UPCELLO_PROFILE_BUCKET_COUNT];
} UpcelloKernelProfileReport;

typedef void (*UpcelloTileProgressCallback)(
    uint32_t completedTiles,
    uint32_t totalTiles,
    double tileGpuMilliseconds,
    void *userData
);

typedef bool (*UpcelloCancelCheckCallback)(void *userData);

typedef enum {
    UPCELLO_TILE_ACTION_CONTINUE = 0,
    UPCELLO_TILE_ACTION_PAUSE_THERMAL = 1,
    UPCELLO_TILE_ACTION_CANCEL = 2
} UpcelloTileBoundaryAction;

typedef UpcelloTileBoundaryAction (*UpcelloTileBoundaryCallback)(
    uint32_t completedTiles,
    uint32_t totalTiles,
    uint32_t emittedRows,
    uint32_t newlyEmittedStartRow,
    uint32_t newlyEmittedRowCount,
    const void *ringBufferBytes,
    uint64_t ringBufferLength,
    double tileGpuMilliseconds,
    void *userData
);

typedef UpcelloTileBoundaryAction (*UpcelloTileBoundaryRawCallback)(
    uint32_t completedTiles,
    uint32_t totalTiles,
    uint32_t emittedRows,
    uint32_t newlyEmittedStartRow,
    uint32_t newlyEmittedRowCount,
    const void *ringBufferBytes,
    uint64_t ringBufferLength,
    uint32_t activeRingRowStart,
    uint32_t activeRingRowCount,
    uint32_t ringRowStrideBytes,
    double tileGpuMilliseconds,
    void *userData
);

typedef void (*UpcelloBeforeRingAccumulateCallback)(
    uint32_t nextTileIndex,
    uint32_t totalTiles,
    void *userData
);

typedef struct {
    uint32_t resumeCompletedTiles;
    uint32_t resumeEmittedRows;
    const void *resumeRingBytes;
    uint64_t resumeRingLength;
    UpcelloTileBoundaryCallback boundaryCallback;
    void *boundaryUserData;
    UpcelloTileBoundaryRawCallback boundaryRawCallback;
    UpcelloBeforeRingAccumulateCallback beforeRingAccumulateCallback;
    void *rawCallbackUserData;
} UpcelloTileResumeConfig;

typedef struct {
    bool succeeded;
    bool cancelled;
    bool pausedForThermal;
    uint32_t outputWidth;
    uint32_t outputHeight;
    uint32_t tileRows;
    uint32_t tileColumns;
    uint32_t totalTiles;
    uint32_t completedTiles;
    uint32_t emittedRows;
    double vaeEncGpuMilliseconds;
    double ditGpuMilliseconds;
    double vaeDecGpuMilliseconds;
    double tilingGpuMilliseconds;
    double totalGpuMilliseconds;
    uint64_t heapSizeBytes;
    uint64_t ringBufferBytes;
    char errorMessage[512];
} UpcelloImageUpscaleReport;

UpcelloEngineRef upcello_engine_create(
    const char *upcmFilePathUTF8,
    const char *ditMslSourceUTF8,
    const char *vaeMslSourceUTF8,
    const char *tilingMslSourceUTF8,
    const char *psoArchivePathUTF8,
    uint64_t activationHeapMiB,
    char errorMessageOut[512]
);

/// Creates a Metal 4.1 engine using an optional precompiled `.metallib` (skipping runtime MSL
/// source parsing on warm/cold launch) with clean fallback to UTF-8 `.metal` sources when nil.
UpcelloEngineRef upcello_engine_create_with_metallib(
    const char *upcmFilePathUTF8,
    const char *metallibPathUTF8,
    const char *ditMslSourceUTF8,
    const char *vaeMslSourceUTF8,
    const char *tilingMslSourceUTF8,
    const char *psoArchivePathUTF8,
    uint64_t activationHeapMiB,
    char errorMessageOut[512]
);

void upcello_engine_destroy(UpcelloEngineRef engine);

uint32_t upcello_engine_tier_id(UpcelloEngineRef engine);
uint32_t upcello_engine_num_blocks(UpcelloEngineRef engine);
uint32_t upcello_engine_baked_timestep_count(UpcelloEngineRef engine);
UpcelloEngineStats upcello_engine_get_stats(UpcelloEngineRef engine);
void upcello_engine_set_profiling(UpcelloEngineRef engine, bool enabled);
UpcelloKernelProfileReport upcello_engine_get_last_profile(UpcelloEngineRef engine);

/// Controls 2-slot double-buffered command buffer overlap (`R7`, `inFlight <= 2`), gated by
/// `ThermalPolicy.allowCommandBufferOverlap` (true on `.nominal`/`.fair`, false on `.serious`/`.critical`/LPM).
void upcello_engine_set_command_buffer_overlap(UpcelloEngineRef engine, bool enabled);
bool upcello_engine_get_command_buffer_overlap(UpcelloEngineRef engine);

/// Executes the 50-block Kandinsky-ImageSR-2.0 DiT + 1-step Rectified Flow on `zLqNCHW [16, 128, 128]` FP32.
/// Optional diagnostic buffers (`[4096 * 2560]` FP32 each) may be NULL in normal execution.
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
);

/// Executes the FLUX.1-schnell VAE Encoder on `rgbInNCHW [3, 1024, 1024]` FP32 in [0, 1],
/// producing `zLqOutNCHW [16, 128, 128]` FP32 (scaled by 0.3611, NO shift_factor).
/// Optional `diagMidAttnOut` (`[512, 128, 128]` FP32 NCHW) may be NULL.
UpcelloEngineRunReport upcello_engine_run_vae_encode_tile(
    UpcelloEngineRef engine,
    const float *rgbInNCHW,
    bool forceStrip512MiB,
    float *zLqOutNCHW,
    float *diagMidAttnOut
);

/// Executes the FLUX.1-schnell VAE Decoder on `zHrInNCHW [16, 128, 128]` FP32 (divided by 0.3611),
/// producing `rgbOutNCHW [3, 1024, 1024]` FP32 in [0, 1].
/// Optional `diagMidAttnOut` (`[512, 128, 128]` FP32 NCHW) may be NULL.
UpcelloEngineRunReport upcello_engine_run_vae_decode_tile(
    UpcelloEngineRef engine,
    const float *zHrInNCHW,
    bool forceStrip512MiB,
    float *rgbOutNCHW,
    float *diagMidAttnOut
);

/// Executes the full end-to-end tile pipeline inside the unified placement MTLHeap:
///   FLUX.1 VAE Encoder -> 50-Block DiT -> 1-Step Rectified Flow -> FLUX.1 VAE Decoder.
UpcelloEngineRunReport upcello_engine_run_full_tile(
    UpcelloEngineRef engine,
    const float *rgbInNCHW,
    float timestep,
    uint32_t bakedTimestepIndex,
    bool forceStrip512MiB,
    float *rgbOutNCHW
);

/// Executes full multi-tile Keys-Bicubic + Kandinsky-ImageSR-2.0 + Boundary-Aware Periodic Hann
/// row-streaming super-resolution on an interleaved FP32 RGB image `[srcH, srcW, 3]` in `[0, 1]`.
/// `outRGBHWC` must have capacity `(srcW * scale) * (srcH * scale) * 3` floats.
UpcelloImageUpscaleReport upcello_engine_upscale_rgb_image(
    UpcelloEngineRef engine,
    const float *srcRGBHWC,
    uint32_t srcWidth,
    uint32_t srcHeight,
    uint32_t scale,
    float timestep,
    uint32_t bakedTimestepIndex,
    bool forceStrip512MiB,
    float *outRGBHWC,
    UpcelloTileProgressCallback progressCallback,
    UpcelloCancelCheckCallback cancelCheckCallback,
    void *callbackUserData
);

/// Resumable variant supporting bit-exact per-tile Hann ring checkpointing and per-tile thermal pacing/pause.
UpcelloImageUpscaleReport upcello_engine_upscale_rgb_image_resumable(
    UpcelloEngineRef engine,
    const float *srcRGBHWC,
    uint32_t srcWidth,
    uint32_t srcHeight,
    uint32_t scale,
    float timestep,
    uint32_t bakedTimestepIndex,
    bool forceStrip512MiB,
    float *outRGBHWC,
    UpcelloTileProgressCallback progressCallback,
    UpcelloCancelCheckCallback cancelCheckCallback,
    void *callbackUserData,
    const UpcelloTileResumeConfig *resumeConfig
);

/// Pixel format emitted per finalized horizontal row band by `upcello_engine_upscale_rgb_image_streaming`.
typedef enum {
    UPCELLO_STREAM_PIXEL_RGB_F32 = 0,       ///< Interleaved FP32 RGB [rowCount, outW, 3] (12 B/px)
    UPCELLO_STREAM_PIXEL_RGB8 = 1,          ///< Packed 8-bit RGB [rowCount, outW, 3] (3 B/px, PNG-ready)
    UPCELLO_STREAM_PIXEL_RGBA8 = 2,         ///< Packed 8-bit RGBA [rowCount, outW, 4] (4 B/px, PNG/CGImage-ready)
    UPCELLO_STREAM_PIXEL_RGB16_BE = 3,      ///< Packed 16-bit big-endian RGB [rowCount, outW, 6] (6 B/px, PNG-ready)
    UPCELLO_STREAM_PIXEL_RGBA16_BE = 4,     ///< Packed 16-bit big-endian RGBA [rowCount, outW, 8] (8 B/px, PNG-ready)
    UPCELLO_STREAM_PIXEL_RGBA16_LE = 5      ///< Packed 16-bit little-endian RGBA [rowCount, outW, 8] (8 B/px, CGImage-ready)
} UpcelloStreamPixelFormat;

/// Synchronous callback delivering each finalized contiguous horizontal row band `[startRow .. startRow + rowCount)`.
/// `bandBytes` points into the shared GPU emit buffer and is valid ONLY for the duration of this callback.
/// Return `false` to abort streaming cleanly (`report.cancelled = true`).
typedef bool (*UpcelloRowBandCallback)(
    uint32_t startRow,
    uint32_t rowCount,
    uint32_t outputWidth,
    UpcelloStreamPixelFormat pixelFormat,
    const void *bandBytes,
    uint64_t bandByteLength,
    void *userData
);

typedef struct {
    UpcelloStreamPixelFormat pixelFormat;
    const float *alphaPlaneHWC;      ///< Optional [outH, outW] FP32 alpha plane (may be NULL when opaque)
    uint64_t alphaPlaneFloatCount;   ///< Element count of `alphaPlaneHWC` (must be >= outW * outH when non-NULL)
    bool premultiplyAlpha;           ///< false = straight alpha (PNG), true = premultiplied alpha (CGImage)
    UpcelloRowBandCallback bandCallback;
    void *bandUserData;
} UpcelloStreamOutputConfig;

/// Row-streaming super-resolution entry point that emits finalized tile-row bands directly from the GPU
/// (FP32 RGB or GPU-quantized RGB8/RGBA8/RGB16/RGBA16) via `streamConfig->bandCallback` without allocating
/// a full-frame `outRGBHWC` buffer (`-192 MiB` at 4K, `-768 MiB` at 8K).
UpcelloImageUpscaleReport upcello_engine_upscale_rgb_image_streaming(
    UpcelloEngineRef engine,
    const float *srcRGBHWC,
    uint32_t srcWidth,
    uint32_t srcHeight,
    uint32_t scale,
    float timestep,
    uint32_t bakedTimestepIndex,
    bool forceStrip512MiB,
    const UpcelloStreamOutputConfig *streamConfig,
    UpcelloTileProgressCallback progressCallback,
    UpcelloCancelCheckCallback cancelCheckCallback,
    void *callbackUserData,
    const UpcelloTileResumeConfig *resumeConfig
);

/// GPU Keys Bicubic (`a = -0.75`, `align_corners = false`) resize for `[srcH, srcW, C]` -> `[dstH, dstW, C]` (`C in 1..4`).
/// Used for oversized input downscaling (> 8192 cap), alpha channels, and ISO 21496-1 HDR Gain Maps.
bool upcello_engine_bicubic_resize_hwc(
    UpcelloEngineRef engine,
    const float *srcHWC,
    uint32_t srcWidth,
    uint32_t srcHeight,
    uint32_t channels,
    uint32_t dstWidth,
    uint32_t dstHeight,
    bool clamp01,
    float *dstHWC,
    char errorMessageOut[512]
);

#ifdef __cplusplus
}
#endif

#endif /* CUPCELLO_METAL4_H */
