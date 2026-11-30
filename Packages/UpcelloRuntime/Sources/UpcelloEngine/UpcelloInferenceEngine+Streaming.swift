import CUpcelloMetal4
import Foundation

/// Output pixel layout emitted per finalized contiguous row band by
/// `UpcelloInferenceEngine.upscaleRGBImageStreaming`.
public enum StreamPixelFormat: UInt32, Sendable, Equatable {
    case rgbF32 = 0
    case rgb8 = 1
    case rgba8 = 2
    case rgb16BE = 3
    case rgba16BE = 4
    case rgba16LE = 5

    public var bytesPerPixel: Int {
        switch self {
        case .rgbF32: 12
        case .rgb8: 3
        case .rgba8: 4
        case .rgb16BE: 6
        case .rgba16BE, .rgba16LE: 8
        }
    }

    public var isPackedGPU: Bool {
        self != .rgbF32
    }

    internal var cValue: UpcelloStreamPixelFormat {
        switch self {
        case .rgbF32: UPCELLO_STREAM_PIXEL_RGB_F32
        case .rgb8: UPCELLO_STREAM_PIXEL_RGB8
        case .rgba8: UPCELLO_STREAM_PIXEL_RGBA8
        case .rgb16BE: UPCELLO_STREAM_PIXEL_RGB16_BE
        case .rgba16BE: UPCELLO_STREAM_PIXEL_RGBA16_BE
        case .rgba16LE: UPCELLO_STREAM_PIXEL_RGBA16_LE
        }
    }

    internal static func fromC(_ raw: UpcelloStreamPixelFormat) -> StreamPixelFormat {
        switch raw {
        case UPCELLO_STREAM_PIXEL_RGB8: .rgb8
        case UPCELLO_STREAM_PIXEL_RGBA8: .rgba8
        case UPCELLO_STREAM_PIXEL_RGB16_BE: .rgb16BE
        case UPCELLO_STREAM_PIXEL_RGBA16_BE: .rgba16BE
        case UPCELLO_STREAM_PIXEL_RGBA16_LE: .rgba16LE
        default: .rgbF32
        }
    }
}

/// Lightweight completion telemetry returned by row-streaming super-resolution
/// (carries zero full-frame `rgbHWC: [Float]` allocation).
public struct StreamingImageUpscaleOutput: Sendable {
    public let outputWidth: Int
    public let outputHeight: Int
    public let tileRows: Int
    public let tileColumns: Int
    public let totalTiles: Int
    public let completedTiles: Int
    public let emittedRows: Int
    public let vaeEncGpuMilliseconds: Double
    public let ditGpuMilliseconds: Double
    public let vaeDecGpuMilliseconds: Double
    public let tilingGpuMilliseconds: Double
    public let totalGpuMilliseconds: Double
    public let heapSizeBytes: UInt64
    public let ringBufferBytes: UInt64
}

@safe
private final class StreamingCallbackBridge: @unchecked Sendable {
    let onBand: @Sendable (Int, Int, Int, StreamPixelFormat, UnsafeRawBufferPointer) -> Bool
    let onProgress: (@Sendable (Int, Int, Double) -> Void)?
    let shouldCancel: (@Sendable () -> Bool)?
    let onBoundaryRaw: (@Sendable (TileBoundaryRawSnapshot) -> TileBoundaryAction)?
    let beforeRingAccumulate: (@Sendable () -> Void)?

    @unsafe
    init(
        onBand: @escaping @Sendable (Int, Int, Int, StreamPixelFormat, UnsafeRawBufferPointer) -> Bool,
        onProgress: (@Sendable (Int, Int, Double) -> Void)?,
        shouldCancel: (@Sendable () -> Bool)?,
        onBoundaryRaw: (@Sendable (TileBoundaryRawSnapshot) -> TileBoundaryAction)?,
        beforeRingAccumulate: (@Sendable () -> Void)?
    ) {
        unsafe self.onBand = unsafe onBand
        self.onProgress = onProgress
        self.shouldCancel = shouldCancel
        unsafe self.onBoundaryRaw = unsafe onBoundaryRaw
        self.beforeRingAccumulate = beforeRingAccumulate
    }
}

extension UpcelloInferenceEngine {
    /// Row-streaming super-resolution emitting finalized contiguous horizontal row bands directly
    /// from the GPU (`RGB8`/`RGBA8`/`RGB16BE`/`RGBA16BE`/`RGBA16LE` or `RGB_F32`) via `onBand`
    /// without allocating a full-frame `outRGB: [Float]` array (`-192 MiB` at 4K, `-768 MiB` at 8K).
    ///
    /// Lifetime invariant: the `UnsafeRawBufferPointer` passed to `onBand` points into the shared
    /// GPU emit buffer and is valid ONLY for the duration of that synchronous callback invocation.
    /// Return `false` from `onBand` to cancel streaming cleanly (`UpcelloEngineError.cancelled`).
    @unsafe
    public func upscaleRGBImageStreaming(
        srcRGBHWC: [Float],
        srcWidth: Int,
        srcHeight: Int,
        scale: UpscaleFactor,
        creativity: CreativityLevel = .balanced,
        forceStrip512MiB: Bool = false,
        pixelFormat: StreamPixelFormat,
        alphaPlane: [Float]? = nil,
        premultiplyAlpha: Bool = false,
        resumeState: TileResumeState? = nil,
        onTileProgress: (@Sendable (Int, Int, Double) -> Void)? = nil,
        onTileBoundaryRaw: (@Sendable (TileBoundaryRawSnapshot) -> TileBoundaryAction)? = nil,
        beforeRingAccumulate: (@Sendable () -> Void)? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil,
        onBand: @escaping @Sendable (
            _ startRow: Int,
            _ rowCount: Int,
            _ outputWidth: Int,
            _ pixelFormat: StreamPixelFormat,
            _ bandBytes: UnsafeRawBufferPointer
        ) -> Bool
    ) throws -> StreamingImageUpscaleOutput {
        guard let h = unsafe handleBox?.raw else { throw UpcelloEngineError.modelNotLoaded }
        guard srcWidth > 0, srcHeight > 0 else {
            throw UpcelloEngineError.invalidInputShape("Source dimensions must be positive.")
        }
        let (outW, ovW) = srcWidth.multipliedReportingOverflow(by: scale.rawValue)
        let (outH, ovH) = srcHeight.multipliedReportingOverflow(by: scale.rawValue)
        guard !ovW, !ovH, outW <= 8192, outH <= 8192 else {
            throw UpcelloEngineError.invalidInputShape("Output size \(outW)x\(outH) exceeds 8192 px cap (pre-downscale input first).")
        }
        let expectedIn = srcWidth * srcHeight * 3
        guard srcRGBHWC.count == expectedIn else {
            throw UpcelloEngineError.invalidInputShape("Expected \(expectedIn) FP32 RGB elements, got \(srcRGBHWC.count).")
        }
        let expectedAlpha = outW * outH
        if let alpha = alphaPlane, alpha.count < expectedAlpha {
            throw UpcelloEngineError.invalidInputShape("Streaming alpha plane has \(alpha.count) elements, expected at least \(expectedAlpha).")
        }

        let timestep = creativity.timestep(for: scale)
        let tIdx = UInt32(creativity.bakedIndex(for: scale))

        let bridge = unsafe StreamingCallbackBridge(
            onBand: onBand,
            onProgress: onTileProgress,
            shouldCancel: shouldCancel,
            onBoundaryRaw: onTileBoundaryRaw,
            beforeRingAccumulate: beforeRingAccumulate
        )
        let unmanaged = unsafe Unmanaged.passRetained(bridge)
        defer { unsafe unmanaged.release() }
        let userData = unsafe unmanaged.toOpaque()

        let bandFn: UpcelloRowBandCallback = { startRow, rowCount, width, rawFmt, bytesPtr, byteLen, ctx in
            guard let ctx = unsafe ctx, let bytesPtr = unsafe bytesPtr else { return false }
            let b = unsafe Unmanaged<StreamingCallbackBridge>.fromOpaque(ctx).takeUnretainedValue()
            let view = unsafe UnsafeRawBufferPointer(start: bytesPtr, count: Int(byteLen))
            return unsafe b.onBand(Int(startRow), Int(rowCount), Int(width), StreamPixelFormat.fromC(rawFmt), view)
        }
        let progressFn: UpcelloTileProgressCallback = { completed, total, ms, ctx in
            guard let ctx = unsafe ctx else { return }
            let b = unsafe Unmanaged<StreamingCallbackBridge>.fromOpaque(ctx).takeUnretainedValue()
            b.onProgress?(Int(completed), Int(total), ms)
        }
        let cancelFn: UpcelloCancelCheckCallback = { ctx in
            guard let ctx = unsafe ctx else { return false }
            let b = unsafe Unmanaged<StreamingCallbackBridge>.fromOpaque(ctx).takeUnretainedValue()
            return b.shouldCancel?() ?? false
        }
        let boundaryRawFn: UpcelloTileBoundaryRawCallback = { completed, total, emittedRows, newStart, newCount, ringPtr, ringLen, activeRowStart, activeRowCount, ringRowStrideBytes, tileMs, ctx in
            guard let ctx = unsafe ctx else { return UPCELLO_TILE_ACTION_CONTINUE }
            let b = unsafe Unmanaged<StreamingCallbackBridge>.fromOpaque(ctx).takeUnretainedValue()
            guard let handler = unsafe b.onBoundaryRaw else { return UPCELLO_TILE_ACTION_CONTINUE }
            var ringView: UnsafeRawBufferPointer? = nil
            if let ringPtr = unsafe ringPtr, ringLen > 0 {
                unsafe ringView = unsafe UnsafeRawBufferPointer(start: ringPtr, count: Int(ringLen))
            }
            let snap = unsafe TileBoundaryRawSnapshot(
                completedTiles: Int(completed),
                totalTiles: Int(total),
                emittedRows: Int(emittedRows),
                newlyEmittedStartRow: Int(newStart),
                newlyEmittedRowCount: Int(newCount),
                newlyEmittedRGBBytes: nil,
                ringBufferBytes: ringView,
                activeRingRowStart: Int(activeRowStart),
                activeRingRowCount: Int(activeRowCount),
                ringRowStrideBytes: Int(ringRowStrideBytes),
                tileGpuMilliseconds: tileMs
            )
            switch unsafe handler(snap) {
            case .continueRunning: return UPCELLO_TILE_ACTION_CONTINUE
            case .pauseThermal: return UPCELLO_TILE_ACTION_PAUSE_THERMAL
            case .cancel: return UPCELLO_TILE_ACTION_CANCEL
            }
        }
        let beforeRingAccumFn: UpcelloBeforeRingAccumulateCallback = { _, _, ctx in
            guard let ctx = unsafe ctx else { return }
            let b = unsafe Unmanaged<StreamingCallbackBridge>.fromOpaque(ctx).takeUnretainedValue()
            b.beforeRingAccumulate?()
        }

        let hasRawBoundary = unsafe (onTileBoundaryRaw != nil)
        let needsResumeConfig = (resumeState != nil || hasRawBoundary || beforeRingAccumulate != nil)

        func invokeWithAlpha(
            inBase: UnsafePointer<Float>?,
            alphaBase: UnsafePointer<Float>?,
            alphaCount: UInt64
        ) -> UpcelloImageUpscaleReport {
            var streamCfg = unsafe UpcelloStreamOutputConfig(
                pixelFormat: pixelFormat.cValue,
                alphaPlaneHWC: alphaBase,
                alphaPlaneFloatCount: alphaCount,
                premultiplyAlpha: premultiplyAlpha,
                bandCallback: bandFn,
                bandUserData: userData
            )
            return withUnsafePointer(to: &streamCfg) { streamPtr in
                if let resumeState {
                    return unsafe resumeState.ringBufferData.withUnsafeBytes { ringBuf in
                        var resumeCfg = unsafe UpcelloTileResumeConfig(
                            resumeCompletedTiles: UInt32(max(0, resumeState.completedTiles)),
                            resumeEmittedRows: UInt32(max(0, resumeState.emittedRows)),
                            resumeRingBytes: ringBuf.baseAddress,
                            resumeRingLength: UInt64(resumeState.ringBufferData.count),
                            boundaryCallback: nil,
                            boundaryUserData: nil,
                            boundaryRawCallback: hasRawBoundary ? boundaryRawFn : nil,
                            beforeRingAccumulateCallback: beforeRingAccumulate != nil ? beforeRingAccumFn : nil,
                            rawCallbackUserData: userData
                        )
                        return withUnsafePointer(to: &resumeCfg) { resumePtr in
                            unsafe upcello_engine_upscale_rgb_image_streaming(
                                h,
                                inBase,
                                UInt32(srcWidth),
                                UInt32(srcHeight),
                                UInt32(scale.rawValue),
                                timestep,
                                tIdx,
                                forceStrip512MiB,
                                streamPtr,
                                progressFn,
                                cancelFn,
                                userData,
                                resumePtr
                            )
                        }
                    }
                } else if needsResumeConfig {
                    var resumeCfg = unsafe UpcelloTileResumeConfig(
                        resumeCompletedTiles: 0,
                        resumeEmittedRows: 0,
                        resumeRingBytes: nil,
                        resumeRingLength: 0,
                        boundaryCallback: nil,
                        boundaryUserData: nil,
                        boundaryRawCallback: hasRawBoundary ? boundaryRawFn : nil,
                        beforeRingAccumulateCallback: beforeRingAccumulate != nil ? beforeRingAccumFn : nil,
                        rawCallbackUserData: userData
                    )
                    return withUnsafePointer(to: &resumeCfg) { resumePtr in
                        unsafe upcello_engine_upscale_rgb_image_streaming(
                            h,
                            inBase,
                            UInt32(srcWidth),
                            UInt32(srcHeight),
                            UInt32(scale.rawValue),
                            timestep,
                            tIdx,
                            forceStrip512MiB,
                            streamPtr,
                            progressFn,
                            cancelFn,
                            userData,
                            resumePtr
                        )
                    }
                } else {
                    return unsafe upcello_engine_upscale_rgb_image_streaming(
                        h,
                        inBase,
                        UInt32(srcWidth),
                        UInt32(srcHeight),
                        UInt32(scale.rawValue),
                        timestep,
                        tIdx,
                        forceStrip512MiB,
                        streamPtr,
                        progressFn,
                        cancelFn,
                        userData,
                        nil
                    )
                }
            }
        }

        let raw: UpcelloImageUpscaleReport = srcRGBHWC.withUnsafeBufferPointer { inPtr in
            if let alpha = alphaPlane {
                return alpha.withUnsafeBufferPointer { alphaPtr in
                    unsafe invokeWithAlpha(
                        inBase: inPtr.baseAddress,
                        alphaBase: alphaPtr.baseAddress,
                        alphaCount: UInt64(alpha.count)
                    )
                }
            } else {
                return unsafe invokeWithAlpha(
                    inBase: inPtr.baseAddress,
                    alphaBase: nil,
                    alphaCount: 0
                )
            }
        }

        if raw.pausedForThermal {
            throw UpcelloEngineError.pausedForThermal(
                completedTiles: Int(raw.completedTiles),
                totalTiles: Int(raw.totalTiles)
            )
        }
        if raw.cancelled {
            throw UpcelloEngineError.cancelled
        }
        if !raw.succeeded {
            let err = withUnsafePointer(to: raw.errorMessage) { ptr in
                unsafe ptr.withMemoryRebound(to: CChar.self, capacity: 512) { unsafe String(cString: $0) }
            }
            if err.localizedCaseInsensitiveContains("retired") {
                unloadModel()
            }
            throw UpcelloEngineError.executionFailed(err)
        }

        return StreamingImageUpscaleOutput(
            outputWidth: Int(raw.outputWidth),
            outputHeight: Int(raw.outputHeight),
            tileRows: Int(raw.tileRows),
            tileColumns: Int(raw.tileColumns),
            totalTiles: Int(raw.totalTiles),
            completedTiles: Int(raw.completedTiles),
            emittedRows: Int(raw.emittedRows),
            vaeEncGpuMilliseconds: raw.vaeEncGpuMilliseconds,
            ditGpuMilliseconds: raw.ditGpuMilliseconds,
            vaeDecGpuMilliseconds: raw.vaeDecGpuMilliseconds,
            tilingGpuMilliseconds: raw.tilingGpuMilliseconds,
            totalGpuMilliseconds: raw.totalGpuMilliseconds,
            heapSizeBytes: raw.heapSizeBytes,
            ringBufferBytes: raw.ringBufferBytes
        )
    }

    /// Runs model loading, optional pre-cap downscaling, optional alpha bicubic upscaling, and
    /// GPU row-streaming super-resolution in a single atomic actor turn (zero full-frame `outRGB: [Float]`).
    @unsafe
    public func runCompleteStreamingUpscaleTurn(
        modelURL: URL,
        activationHeapMiB: UInt64 = 0,
        srcRGBHWC: [Float],
        srcWidth: Int,
        srcHeight: Int,
        workingWidth: Int,
        workingHeight: Int,
        wasDownscaledForOutputCap: Bool,
        alphaPlane: [Float]?,
        scale: UpscaleFactor,
        creativity: CreativityLevel = .balanced,
        forceStrip512MiB: Bool = false,
        pixelFormat: StreamPixelFormat,
        premultiplyAlpha: Bool = false,
        resumeState: TileResumeState? = nil,
        onTileProgress: (@Sendable (Int, Int, Double) -> Void)? = nil,
        onTileBoundaryRaw: (@Sendable (TileBoundaryRawSnapshot) -> TileBoundaryAction)? = nil,
        beforeRingAccumulate: (@Sendable () -> Void)? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil,
        onBand: @escaping @Sendable (
            _ startRow: Int,
            _ rowCount: Int,
            _ outputWidth: Int,
            _ pixelFormat: StreamPixelFormat,
            _ bandBytes: UnsafeRawBufferPointer
        ) -> Bool
    ) throws -> (loadStats: EngineLoadStats, upscaled: StreamingImageUpscaleOutput, hadAlpha: Bool) {
        let effectiveHeapMiB: UInt64 = (activationHeapMiB > 0) ? activationHeapMiB : (forceStrip512MiB ? 512 : 0)
        let loadStats = try loadModel(at: modelURL, activationHeapMiB: effectiveHeapMiB)

        let workingRGB: [Float]
        let workingAlpha: [Float]?
        if wasDownscaledForOutputCap {
            workingRGB = try bicubicResizeHWC(
                srcHWC: srcRGBHWC,
                srcWidth: srcWidth,
                srcHeight: srcHeight,
                channels: 3,
                dstWidth: workingWidth,
                dstHeight: workingHeight,
                clamp01: true
            )
            if let alpha = alphaPlane {
                workingAlpha = try bicubicResizeHWC(
                    srcHWC: alpha,
                    srcWidth: srcWidth,
                    srcHeight: srcHeight,
                    channels: 1,
                    dstWidth: workingWidth,
                    dstHeight: workingHeight,
                    clamp01: true
                )
            } else {
                workingAlpha = nil
            }
        } else {
            workingRGB = srcRGBHWC
            workingAlpha = alphaPlane
        }

        let targetOutW = workingWidth * scale.rawValue
        let targetOutH = workingHeight * scale.rawValue
        let outputAlpha: [Float]?
        if let alpha = workingAlpha {
            if scale == .x1 {
                outputAlpha = alpha
            } else {
                outputAlpha = try bicubicResizeHWC(
                    srcHWC: alpha,
                    srcWidth: workingWidth,
                    srcHeight: workingHeight,
                    channels: 1,
                    dstWidth: targetOutW,
                    dstHeight: targetOutH,
                    clamp01: true
                )
            }
        } else {
            outputAlpha = nil
        }

        let upscaled = try unsafe upscaleRGBImageStreaming(
            srcRGBHWC: workingRGB,
            srcWidth: workingWidth,
            srcHeight: workingHeight,
            scale: scale,
            creativity: creativity,
            forceStrip512MiB: forceStrip512MiB,
            pixelFormat: pixelFormat,
            alphaPlane: outputAlpha,
            premultiplyAlpha: premultiplyAlpha,
            resumeState: resumeState,
            onTileProgress: onTileProgress,
            onTileBoundaryRaw: onTileBoundaryRaw,
            beforeRingAccumulate: beforeRingAccumulate,
            shouldCancel: shouldCancel,
            onBand: onBand
        )

        if shouldCancel?() == true {
            throw UpcelloEngineError.cancelled
        }

        return (loadStats, upscaled, outputAlpha != nil)
    }
}
