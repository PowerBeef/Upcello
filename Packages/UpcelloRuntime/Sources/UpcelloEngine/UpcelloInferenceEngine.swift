import CryptoKit
import CUpcelloMetal4
import Foundation
import UpcelloKernels

public enum UpcelloEngineError: Error, LocalizedError, Sendable {
    case modelNotLoaded
    case initializationFailed(String)
    case executionFailed(String)
    case invalidInputShape(String)
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .modelNotLoaded: "No UPCM v1 model is loaded in UpcelloInferenceEngine."
        case .initializationFailed(let msg): "Metal 4.1 engine initialization failed: \(msg)"
        case .executionFailed(let msg): "Metal 4.1 inference execution failed: \(msg)"
        case .invalidInputShape(let msg): "Invalid tensor input shape: \(msg)"
        case .cancelled: "Upscale operation was cancelled."
        }
    }
}

public struct EngineLoadStats: Codable, Sendable {
    public let tierID: UInt32
    public let numBlocks: UInt32
    public let bakedTimestepCount: UInt32
    public let heapSizeBytes: UInt64
    public let psoArchiveHit: Bool
    public let psoCompileMilliseconds: Double
    public let totalInitMilliseconds: Double
    public let psoArchivePath: String?
}

public struct ImageUpscaleOutput: Sendable {
    public let outputWidth: Int
    public let outputHeight: Int
    public let tileRows: Int
    public let tileColumns: Int
    public let totalTiles: Int
    public let vaeEncGpuMilliseconds: Double
    public let ditGpuMilliseconds: Double
    public let vaeDecGpuMilliseconds: Double
    public let tilingGpuMilliseconds: Double
    public let totalGpuMilliseconds: Double
    public let heapSizeBytes: UInt64
    public let ringBufferBytes: UInt64
    public let rgbHWC: [Float]
}

public struct DiTTileOutput: Sendable {
    public let tierID: UInt32
    public let numBlocks: UInt32
    public let heapSizeBytes: UInt64
    public let ditGpuMilliseconds: Double
    public let predNCHW: [Float]
    public let zHrNCHW: [Float]
    public let diagPatchOut: [Float]?
    public let diagBlk0Out: [Float]?
    public let diagBlk25Out: [Float]?
    public let diagBlk49Out: [Float]?
}

public struct VAEEncodeOutput: Sendable {
    public let heapSizeBytes: UInt64
    public let vaeEncGpuMilliseconds: Double
    public let zLqNCHW: [Float]
    public let diagMidAttnNCHW: [Float]?
}

public struct VAEDecodeOutput: Sendable {
    public let heapSizeBytes: UInt64
    public let vaeDecGpuMilliseconds: Double
    public let rgbNCHW: [Float]
    public let diagMidAttnNCHW: [Float]?
}

public struct FullTileOutput: Sendable {
    public let tierID: UInt32
    public let numBlocks: UInt32
    public let heapSizeBytes: UInt64
    public let vaeEncGpuMilliseconds: Double
    public let ditGpuMilliseconds: Double
    public let vaeDecGpuMilliseconds: Double
    public let totalGpuMilliseconds: Double
    public let rgbNCHW: [Float]
}

public enum UpcelloTensorIO {
    public static func readFloat32File(at url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url)
        let count = data.count / MemoryLayout<Float>.stride
        var out = [Float](repeating: 0, count: count)
        _ = out.withUnsafeMutableBytes { dst in
            data.copyBytes(to: dst, count: count * MemoryLayout<Float>.stride)
        }
        return out
    }

    public static func writeFloat32File(_ values: [Float], to url: URL) throws {
        let data = values.withUnsafeBytes { Data($0) }
        try data.write(to: url, options: .atomic)
    }
}

private final class EngineHandleBox: @unchecked Sendable {
    let raw: UpcelloEngineRef
    init(_ raw: UpcelloEngineRef) { self.raw = raw }
    deinit { upcello_engine_destroy(raw) }
}

private final class UpscaleCallbackBridge: @unchecked Sendable {
    let onProgress: (@Sendable (Int, Int, Double) -> Void)?
    let shouldCancel: (@Sendable () -> Bool)?

    init(
        onProgress: (@Sendable (Int, Int, Double) -> Void)?,
        shouldCancel: (@Sendable () -> Bool)?
    ) {
        self.onProgress = onProgress
        self.shouldCancel = shouldCancel
    }
}

public actor UpcelloInferenceEngine {
    public static let shared = UpcelloInferenceEngine()

    private var handleBox: EngineHandleBox?
    private var loadedModelURL: URL?
    private var loadedArchivePath: String?

    public init() {}

    public func probeHardware() -> HardwareProfile {
        HardwareProfile.current()
    }

    public func unloadModel() {
        handleBox = nil
        loadedModelURL = nil
        loadedArchivePath = nil
    }

    public static func defaultPSOArchiveDirectory() -> URL? {
        guard let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first else {
            return nil
        }
        return caches
            .appendingPathComponent("com.patricedery.upcello", isDirectory: true)
            .appendingPathComponent("pso-archives", isDirectory: true)
    }

    private static func computePSOArchiveURL(
        directory: URL?,
        ditSource: String,
        vaeSource: String,
        tilingSource: String
    ) -> URL? {
        guard let dir = directory else { return nil }
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            var mutableDir = dir
            try? mutableDir.setResourceValues(values)
        } catch {
            return nil
        }

        let hw = HardwareProfile.current()
        let osVer = ProcessInfo.processInfo.operatingSystemVersionString
        var hasher = SHA256()
        hasher.update(data: Data("upcello-mtl4archive-v1|".utf8))
        hasher.update(data: Data(hw.deviceName.utf8))
        hasher.update(data: Data("|".utf8))
        hasher.update(data: Data(osVer.utf8))
        hasher.update(data: Data("|".utf8))
        hasher.update(data: Data(ditSource.utf8))
        hasher.update(data: Data("|".utf8))
        hasher.update(data: Data(vaeSource.utf8))
        hasher.update(data: Data("|".utf8))
        hasher.update(data: Data(tilingSource.utf8))
        let digest = hasher.finalize()
        let hex = digest.prefix(12).map { String(format: "%02x", $0) }.joined()
        return dir.appendingPathComponent("upcello-pso-\(hex).mtl4archive", isDirectory: false)
    }

    @discardableResult
    public func loadModel(
        at url: URL,
        activationHeapMiB: UInt64 = 0,
        psoArchiveDirectory: URL? = UpcelloInferenceEngine.defaultPSOArchiveDirectory(),
        usePSOArchiveCache: Bool = true
    ) throws -> EngineLoadStats {
        if loadedModelURL == url, let existing = handleBox?.raw {
            return Self.makeStats(from: existing, archivePath: loadedArchivePath)
        }
        unloadModel()

        let ditSource = try UpcelloKernelLibrary.loadDiTShaderSource()
        let vaeSource = try UpcelloKernelLibrary.loadVAEShaderSource()
        let tilingSource = try UpcelloKernelLibrary.loadTilingShaderSource()

        let archiveURL = usePSOArchiveCache
            ? Self.computePSOArchiveURL(
                directory: psoArchiveDirectory,
                ditSource: ditSource,
                vaeSource: vaeSource,
                tilingSource: tilingSource
            )
            : nil
        let archivePath = archiveURL?.path

        var errBuf = [CChar](repeating: 0, count: 512)
        let ref: UpcelloEngineRef? = url.path.withCString { pathC in
            ditSource.withCString { ditC in
                vaeSource.withCString { vaeC in
                    tilingSource.withCString { tilingC in
                        errBuf.withUnsafeMutableBufferPointer { errPtr in
                            if let archivePath {
                                return archivePath.withCString { archC in
                                    upcello_engine_create(pathC, ditC, vaeC, tilingC, archC, activationHeapMiB, errPtr.baseAddress)
                                }
                            } else {
                                return upcello_engine_create(pathC, ditC, vaeC, tilingC, nil, activationHeapMiB, errPtr.baseAddress)
                            }
                        }
                    }
                }
            }
        }
        guard let validRef = ref else {
            let msg = errBuf.withUnsafeBufferPointer { ptr in
                ptr.baseAddress.map { String(cString: $0) } ?? "Unknown error"
            }
            throw UpcelloEngineError.initializationFailed(msg)
        }
        handleBox = EngineHandleBox(validRef)
        loadedModelURL = url
        loadedArchivePath = archivePath
        return Self.makeStats(from: validRef, archivePath: archivePath)
    }

    public func currentLoadStats() -> EngineLoadStats? {
        guard let raw = handleBox?.raw else { return nil }
        return Self.makeStats(from: raw, archivePath: loadedArchivePath)
    }

    private static func makeStats(from raw: UpcelloEngineRef, archivePath: String?) -> EngineLoadStats {
        let st = upcello_engine_get_stats(raw)
        return EngineLoadStats(
            tierID: st.tierId,
            numBlocks: st.numBlocks,
            bakedTimestepCount: st.bakedTimestepCount,
            heapSizeBytes: st.heapSizeBytes,
            psoArchiveHit: st.psoArchiveHit,
            psoCompileMilliseconds: st.psoCompileMilliseconds,
            totalInitMilliseconds: st.totalInitMilliseconds,
            psoArchivePath: archivePath
        )
    }

    public func bicubicResizeHWC(
        srcHWC: [Float],
        srcWidth: Int,
        srcHeight: Int,
        channels: Int,
        dstWidth: Int,
        dstHeight: Int,
        clamp01: Bool = true
    ) throws -> [Float] {
        guard let h = handleBox?.raw else { throw UpcelloEngineError.modelNotLoaded }
        guard srcWidth > 0, srcHeight > 0, dstWidth > 0, dstHeight > 0, (1...4).contains(channels) else {
            throw UpcelloEngineError.invalidInputShape("Invalid dimensions or channels for bicubic resize.")
        }
        let expectedIn = srcWidth * srcHeight * channels
        guard srcHWC.count == expectedIn else {
            throw UpcelloEngineError.invalidInputShape("Expected \(expectedIn) FP32 elements, got \(srcHWC.count).")
        }
        var out = [Float](repeating: 0, count: dstWidth * dstHeight * channels)
        var errBuf = [CChar](repeating: 0, count: 512)
        let ok: Bool = srcHWC.withUnsafeBufferPointer { srcPtr in
            out.withUnsafeMutableBufferPointer { dstPtr in
                errBuf.withUnsafeMutableBufferPointer { errPtr in
                    upcello_engine_bicubic_resize_hwc(
                        h,
                        srcPtr.baseAddress,
                        UInt32(srcWidth),
                        UInt32(srcHeight),
                        UInt32(channels),
                        UInt32(dstWidth),
                        UInt32(dstHeight),
                        clamp01,
                        dstPtr.baseAddress,
                        errPtr.baseAddress
                    )
                }
            }
        }
        if !ok {
            let msg = errBuf.withUnsafeBufferPointer { ptr in
                ptr.baseAddress.map { String(cString: $0) } ?? "Unknown bicubic resize error"
            }
            throw UpcelloEngineError.executionFailed(msg)
        }
        return out
    }

    public func upscaleRGBImage(
        srcRGBHWC: [Float],
        srcWidth: Int,
        srcHeight: Int,
        scale: UpscaleFactor,
        creativity: CreativityLevel = .balanced,
        forceStrip512MiB: Bool = false,
        onTileProgress: (@Sendable (Int, Int, Double) -> Void)? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) throws -> ImageUpscaleOutput {
        guard let h = handleBox?.raw else { throw UpcelloEngineError.modelNotLoaded }
        guard srcWidth > 0, srcHeight > 0 else {
            throw UpcelloEngineError.invalidInputShape("Source dimensions must be positive.")
        }
        let expectedIn = srcWidth * srcHeight * 3
        guard srcRGBHWC.count == expectedIn else {
            throw UpcelloEngineError.invalidInputShape("Expected \(expectedIn) FP32 RGB elements, got \(srcRGBHWC.count).")
        }
        let outW = srcWidth * scale.rawValue
        let outH = srcHeight * scale.rawValue
        var outRGB = [Float](repeating: 0, count: outW * outH * 3)

        let timestep = creativity.timestep(for: scale)
        let tIdx = UInt32(creativity.bakedIndex(for: scale))

        let bridge = UpscaleCallbackBridge(onProgress: onTileProgress, shouldCancel: shouldCancel)
        let unmanaged = Unmanaged.passRetained(bridge)
        defer { unmanaged.release() }
        let userData = unmanaged.toOpaque()

        let progressFn: UpcelloTileProgressCallback = { completed, total, ms, ctx in
            guard let ctx else { return }
            let b = Unmanaged<UpscaleCallbackBridge>.fromOpaque(ctx).takeUnretainedValue()
            b.onProgress?(Int(completed), Int(total), ms)
        }
        let cancelFn: UpcelloCancelCheckCallback = { ctx in
            guard let ctx else { return false }
            let b = Unmanaged<UpscaleCallbackBridge>.fromOpaque(ctx).takeUnretainedValue()
            return b.shouldCancel?() ?? false
        }

        let raw: UpcelloImageUpscaleReport = srcRGBHWC.withUnsafeBufferPointer { inPtr in
            outRGB.withUnsafeMutableBufferPointer { outPtr in
                upcello_engine_upscale_rgb_image(
                    h,
                    inPtr.baseAddress,
                    UInt32(srcWidth),
                    UInt32(srcHeight),
                    UInt32(scale.rawValue),
                    timestep,
                    tIdx,
                    forceStrip512MiB,
                    outPtr.baseAddress,
                    progressFn,
                    cancelFn,
                    userData
                )
            }
        }
        if raw.cancelled {
            throw UpcelloEngineError.cancelled
        }
        if !raw.succeeded {
            let err = withUnsafePointer(to: raw.errorMessage) { ptr in
                ptr.withMemoryRebound(to: CChar.self, capacity: 512) { String(cString: $0) }
            }
            throw UpcelloEngineError.executionFailed(err)
        }
        return ImageUpscaleOutput(
            outputWidth: Int(raw.outputWidth),
            outputHeight: Int(raw.outputHeight),
            tileRows: Int(raw.tileRows),
            tileColumns: Int(raw.tileColumns),
            totalTiles: Int(raw.totalTiles),
            vaeEncGpuMilliseconds: raw.vaeEncGpuMilliseconds,
            ditGpuMilliseconds: raw.ditGpuMilliseconds,
            vaeDecGpuMilliseconds: raw.vaeDecGpuMilliseconds,
            tilingGpuMilliseconds: raw.tilingGpuMilliseconds,
            totalGpuMilliseconds: raw.totalGpuMilliseconds,
            heapSizeBytes: raw.heapSizeBytes,
            ringBufferBytes: raw.ringBufferBytes,
            rgbHWC: outRGB
        )
    }

    public func runVAEEncodeTile(
        rgbInNCHW: [Float],
        forceStrip512MiB: Bool = false,
        captureMidAttn: Bool = false
    ) throws -> VAEEncodeOutput {
        guard let h = handleBox?.raw else { throw UpcelloEngineError.modelNotLoaded }
        let rgbCount = 3 * 1024 * 1024
        guard rgbInNCHW.count == rgbCount else {
            throw UpcelloEngineError.invalidInputShape("Expected \(rgbCount) FP32 elements for rgbInNCHW, got \(rgbInNCHW.count).")
        }
        var zLq = [Float](repeating: 0, count: 16 * 128 * 128)
        var midDiag: [Float]? = captureMidAttn ? [Float](repeating: 0, count: 512 * 128 * 128) : nil

        let raw: UpcelloEngineRunReport = rgbInNCHW.withUnsafeBufferPointer { rgbPtr in
            zLq.withUnsafeMutableBufferPointer { zPtr in
                if captureMidAttn {
                    return midDiag!.withUnsafeMutableBufferPointer { mPtr in
                        upcello_engine_run_vae_encode_tile(h, rgbPtr.baseAddress, forceStrip512MiB, zPtr.baseAddress, mPtr.baseAddress)
                    }
                } else {
                    return upcello_engine_run_vae_encode_tile(h, rgbPtr.baseAddress, forceStrip512MiB, zPtr.baseAddress, nil)
                }
            }
        }
        if !raw.succeeded {
            let err = withUnsafePointer(to: raw.errorMessage) { ptr in
                ptr.withMemoryRebound(to: CChar.self, capacity: 512) { String(cString: $0) }
            }
            throw UpcelloEngineError.executionFailed(err)
        }
        return VAEEncodeOutput(
            heapSizeBytes: raw.heapSizeBytes,
            vaeEncGpuMilliseconds: raw.vaeEncGpuMilliseconds,
            zLqNCHW: zLq,
            diagMidAttnNCHW: midDiag
        )
    }

    public func runVAEDecodeTile(
        zHrInNCHW: [Float],
        forceStrip512MiB: Bool = false,
        captureMidAttn: Bool = false
    ) throws -> VAEDecodeOutput {
        guard let h = handleBox?.raw else { throw UpcelloEngineError.modelNotLoaded }
        let latentCount = 16 * 128 * 128
        guard zHrInNCHW.count == latentCount else {
            throw UpcelloEngineError.invalidInputShape("Expected \(latentCount) FP32 elements for zHrInNCHW, got \(zHrInNCHW.count).")
        }
        var rgbOut = [Float](repeating: 0, count: 3 * 1024 * 1024)
        var midDiag: [Float]? = captureMidAttn ? [Float](repeating: 0, count: 512 * 128 * 128) : nil

        let raw: UpcelloEngineRunReport = zHrInNCHW.withUnsafeBufferPointer { zPtr in
            rgbOut.withUnsafeMutableBufferPointer { rgbPtr in
                if captureMidAttn {
                    return midDiag!.withUnsafeMutableBufferPointer { mPtr in
                        upcello_engine_run_vae_decode_tile(h, zPtr.baseAddress, forceStrip512MiB, rgbPtr.baseAddress, mPtr.baseAddress)
                    }
                } else {
                    return upcello_engine_run_vae_decode_tile(h, zPtr.baseAddress, forceStrip512MiB, rgbPtr.baseAddress, nil)
                }
            }
        }
        if !raw.succeeded {
            let err = withUnsafePointer(to: raw.errorMessage) { ptr in
                ptr.withMemoryRebound(to: CChar.self, capacity: 512) { String(cString: $0) }
            }
            throw UpcelloEngineError.executionFailed(err)
        }
        return VAEDecodeOutput(
            heapSizeBytes: raw.heapSizeBytes,
            vaeDecGpuMilliseconds: raw.vaeDecGpuMilliseconds,
            rgbNCHW: rgbOut,
            diagMidAttnNCHW: midDiag
        )
    }

    public func runFullTile(
        rgbInNCHW: [Float],
        timestep: Float,
        bakedTimestepIndex: UInt32,
        forceStrip512MiB: Bool = false
    ) throws -> FullTileOutput {
        guard let h = handleBox?.raw else { throw UpcelloEngineError.modelNotLoaded }
        let rgbCount = 3 * 1024 * 1024
        guard rgbInNCHW.count == rgbCount else {
            throw UpcelloEngineError.invalidInputShape("Expected \(rgbCount) FP32 elements for rgbInNCHW, got \(rgbInNCHW.count).")
        }
        var rgbOut = [Float](repeating: 0, count: rgbCount)
        let raw: UpcelloEngineRunReport = rgbInNCHW.withUnsafeBufferPointer { inPtr in
            rgbOut.withUnsafeMutableBufferPointer { outPtr in
                upcello_engine_run_full_tile(h, inPtr.baseAddress, timestep, bakedTimestepIndex, forceStrip512MiB, outPtr.baseAddress)
            }
        }
        if !raw.succeeded {
            let err = withUnsafePointer(to: raw.errorMessage) { ptr in
                ptr.withMemoryRebound(to: CChar.self, capacity: 512) { String(cString: $0) }
            }
            throw UpcelloEngineError.executionFailed(err)
        }
        return FullTileOutput(
            tierID: raw.tierId,
            numBlocks: raw.numBlocks,
            heapSizeBytes: raw.heapSizeBytes,
            vaeEncGpuMilliseconds: raw.vaeEncGpuMilliseconds,
            ditGpuMilliseconds: raw.ditGpuMilliseconds,
            vaeDecGpuMilliseconds: raw.vaeDecGpuMilliseconds,
            totalGpuMilliseconds: raw.totalGpuMilliseconds,
            rgbNCHW: rgbOut
        )
    }

    public func runDiTTile(
        zLqNCHW: [Float],
        timestep: Float,
        bakedTimestepIndex: UInt32,
        captureDiagnostics: Bool = false
    ) throws -> DiTTileOutput {
        guard let h = handleBox?.raw else { throw UpcelloEngineError.modelNotLoaded }
        let latentCount = 16 * 128 * 128
        guard zLqNCHW.count == latentCount else {
            throw UpcelloEngineError.invalidInputShape("Expected \(latentCount) FP32 elements for zLqNCHW, got \(zLqNCHW.count).")
        }

        var pred = [Float](repeating: 0, count: latentCount)
        var zHr = [Float](repeating: 0, count: latentCount)
        let diagCount = 4096 * 2560
        var dPatch: [Float]? = captureDiagnostics ? [Float](repeating: 0, count: diagCount) : nil
        var dBlk0: [Float]? = captureDiagnostics ? [Float](repeating: 0, count: diagCount) : nil
        var dBlk25: [Float]? = captureDiagnostics ? [Float](repeating: 0, count: diagCount) : nil
        var dBlk49: [Float]? = captureDiagnostics ? [Float](repeating: 0, count: diagCount) : nil

        let raw: UpcelloEngineRunReport = zLqNCHW.withUnsafeBufferPointer { zPtr in
            pred.withUnsafeMutableBufferPointer { predPtr in
                zHr.withUnsafeMutableBufferPointer { zHrPtr in
                    if captureDiagnostics {
                        return dPatch!.withUnsafeMutableBufferPointer { p0 in
                            dBlk0!.withUnsafeMutableBufferPointer { p1 in
                                dBlk25!.withUnsafeMutableBufferPointer { p2 in
                                    dBlk49!.withUnsafeMutableBufferPointer { p3 in
                                        upcello_engine_run_dit_tile(
                                            h, zPtr.baseAddress, timestep, bakedTimestepIndex,
                                            predPtr.baseAddress, zHrPtr.baseAddress,
                                            p0.baseAddress, p1.baseAddress, p2.baseAddress, p3.baseAddress
                                        )
                                    }
                                }
                            }
                        }
                    } else {
                        return upcello_engine_run_dit_tile(
                            h, zPtr.baseAddress, timestep, bakedTimestepIndex,
                            predPtr.baseAddress, zHrPtr.baseAddress,
                            nil, nil, nil, nil
                        )
                    }
                }
            }
        }

        if !raw.succeeded {
            let err = withUnsafePointer(to: raw.errorMessage) { ptr in
                ptr.withMemoryRebound(to: CChar.self, capacity: 512) { String(cString: $0) }
            }
            throw UpcelloEngineError.executionFailed(err)
        }

        return DiTTileOutput(
            tierID: raw.tierId,
            numBlocks: raw.numBlocks,
            heapSizeBytes: raw.heapSizeBytes,
            ditGpuMilliseconds: raw.ditGpuMilliseconds,
            predNCHW: pred,
            zHrNCHW: zHr,
            diagPatchOut: dPatch,
            diagBlk0Out: dBlk0,
            diagBlk25Out: dBlk25,
            diagBlk49Out: dBlk49
        )
    }

    public func runMetal4SmokeCheck(runBenchmarks: Bool = false) throws -> Metal4SmokeResult {
        let source = try UpcelloKernelLibrary.loadSmokeShaderSource()
        let raw = source.withCString { cstr in
            upcello_run_metal4_smoke(cstr, runBenchmarks)
        }
        let err: String? = withUnsafePointer(to: raw.errorMessage) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: 512) { cstr in
                let text = String(cString: cstr)
                return text.isEmpty ? nil : text
            }
        }
        return Metal4SmokeResult(
            succeeded: raw.succeeded,
            w8a8BitExact: raw.w8a8BitExact,
            w4a16UE8M0BitExact: raw.w4a16UE8M0BitExact,
            erfGeluExact: raw.erfGeluExact,
            w8a8MaxAbsError: raw.w8a8MaxAbsError,
            w4a16MaxAbsError: raw.w4a16MaxAbsError,
            w8a8BenchTOPS: raw.w8a8BenchTOPS,
            w4a16BenchTFLOPS: raw.w4a16BenchTFLOPS,
            w8a8GpuMilliseconds: raw.w8a8GpuMilliseconds,
            w4a16GpuMilliseconds: raw.w4a16GpuMilliseconds,
            errorMessage: err
        )
    }
}
