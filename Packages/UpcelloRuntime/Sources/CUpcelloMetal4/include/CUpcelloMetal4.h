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

typedef void (*UpcelloTileProgressCallback)(
    uint32_t completedTiles,
    uint32_t totalTiles,
    double tileGpuMilliseconds,
    void *userData
);

typedef bool (*UpcelloCancelCheckCallback)(void *userData);

typedef struct {
    bool succeeded;
    bool cancelled;
    uint32_t outputWidth;
    uint32_t outputHeight;
    uint32_t tileRows;
    uint32_t tileColumns;
    uint32_t totalTiles;
    uint32_t completedTiles;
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

void upcello_engine_destroy(UpcelloEngineRef engine);

uint32_t upcello_engine_tier_id(UpcelloEngineRef engine);
uint32_t upcello_engine_num_blocks(UpcelloEngineRef engine);
uint32_t upcello_engine_baked_timestep_count(UpcelloEngineRef engine);
UpcelloEngineStats upcello_engine_get_stats(UpcelloEngineRef engine);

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
