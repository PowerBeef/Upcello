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

#ifdef __cplusplus
}
#endif

#endif /* CUPCELLO_METAL4_H */
