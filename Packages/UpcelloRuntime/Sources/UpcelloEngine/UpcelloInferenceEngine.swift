import CryptoKit
import CUpcelloMetal4
import Dispatch
import Foundation
import os
import UpcelloKernels

public enum UpcelloEngineError: Error, LocalizedError, Sendable {
    case modelNotLoaded
    case initializationFailed(String)
    case executionFailed(String)
    case invalidInputShape(String)
    case cancelled
    case pausedForThermal(completedTiles: Int, totalTiles: Int)

    public var errorDescription: String? {
        switch self {
        case .modelNotLoaded: "No UPCM v1 model is loaded in UpcelloInferenceEngine."
        case .initializationFailed(let msg): "Metal 4.1 engine initialization failed: \(msg)"
        case .executionFailed(let msg): "Metal 4.1 inference execution failed: \(msg)"
        case .invalidInputShape(let msg): "Invalid tensor input shape: \(msg)"
        case .cancelled: "Upscale operation was cancelled."
        case .pausedForThermal(let done, let total):
            "Paused due to high device temperature (\(done) of \(total) tiles saved). Resume once cooled down."
        }
    }
}

public enum TileBoundaryAction: Sendable {
    case continueRunning
    case pauseThermal
    case cancel
}

public struct TileBoundarySnapshot: Sendable {
    public let completedTiles: Int
    public let totalTiles: Int
    public let emittedRows: Int
    public let newlyEmittedStartRow: Int
    public let newlyEmittedRowCount: Int
    public let newlyEmittedRGBData: Data?
    public let ringBufferData: Data?
    public let tileGpuMilliseconds: Double

    public init(
        completedTiles: Int,
        totalTiles: Int,
        emittedRows: Int,
        newlyEmittedStartRow: Int,
        newlyEmittedRowCount: Int,
        newlyEmittedRGBData: Data?,
        ringBufferData: Data?,
        tileGpuMilliseconds: Double
    ) {
        self.completedTiles = completedTiles
        self.totalTiles = totalTiles
        self.emittedRows = emittedRows
        self.newlyEmittedStartRow = newlyEmittedStartRow
        self.newlyEmittedRowCount = newlyEmittedRowCount
        self.newlyEmittedRGBData = newlyEmittedRGBData
        self.ringBufferData = ringBufferData
        self.tileGpuMilliseconds = tileGpuMilliseconds
    }
}

/// Zero-copy boundary snapshot pointing directly into `outRGB` and unified-memory `bufRing`.
///
/// Lifetime invariant: `newlyEmittedRGBBytes` and `ringBufferBytes` remain valid without copying
/// during the `onTileBoundaryRaw` callback and across the next tile's GPU inference (VAE Enc ->
/// DiT -> VAE Dec) until `beforeRingAccumulate` is invoked (right before the next tile's Hann
/// accumulation mutates `bufRing`, and automatically in a scope guard before `upscaleRGBImage`
/// returns on completion, pause, cancel, or error). Callers launching async disk I/O against these
/// views MUST drain all in-flight reads inside `beforeRingAccumulate`.
@unsafe
public struct TileBoundaryRawSnapshot: @unchecked Sendable {
    public let completedTiles: Int
    public let totalTiles: Int
    public let emittedRows: Int
    public let newlyEmittedStartRow: Int
    public let newlyEmittedRowCount: Int
    public let newlyEmittedRGBBytes: UnsafeRawBufferPointer?
    public let ringBufferBytes: UnsafeRawBufferPointer?
    /// Starting modulo-1024 row index (`0..<1024`) of the live non-zero band in `ringBufferBytes`.
    public let activeRingRowStart: Int
    /// Number of live non-zero modulo-1024 rows (`0...1024`) starting at `activeRingRowStart`
    /// (wrapping modulo 1024 if `activeRingRowStart + activeRingRowCount > 1024`).
    public let activeRingRowCount: Int
    /// Byte stride of a single row in `ringBufferBytes` (`outputWidth * 4 * MemoryLayout<Float>.stride`).
    public let ringRowStrideBytes: Int
    public let tileGpuMilliseconds: Double

    public init(
        completedTiles: Int,
        totalTiles: Int,
        emittedRows: Int,
        newlyEmittedStartRow: Int,
        newlyEmittedRowCount: Int,
        newlyEmittedRGBBytes: UnsafeRawBufferPointer?,
        ringBufferBytes: UnsafeRawBufferPointer?,
        activeRingRowStart: Int,
        activeRingRowCount: Int,
        ringRowStrideBytes: Int,
        tileGpuMilliseconds: Double
    ) {
        unsafe self.completedTiles = completedTiles
        unsafe self.totalTiles = totalTiles
        unsafe self.emittedRows = emittedRows
        unsafe self.newlyEmittedStartRow = newlyEmittedStartRow
        unsafe self.newlyEmittedRowCount = newlyEmittedRowCount
        unsafe self.newlyEmittedRGBBytes = unsafe newlyEmittedRGBBytes
        unsafe self.ringBufferBytes = unsafe ringBufferBytes
        unsafe self.activeRingRowStart = activeRingRowStart
        unsafe self.activeRingRowCount = activeRingRowCount
        unsafe self.ringRowStrideBytes = ringRowStrideBytes
        unsafe self.tileGpuMilliseconds = tileGpuMilliseconds
    }
}

public struct TileResumeState: Sendable {
    public let completedTiles: Int
    public let emittedRows: Int
    public let emittedRGBData: Data
    public let ringBufferData: Data

    public init(
        completedTiles: Int,
        emittedRows: Int,
        emittedRGBData: Data,
        ringBufferData: Data
    ) {
        self.completedTiles = completedTiles
        self.emittedRows = emittedRows
        self.emittedRGBData = emittedRGBData
        self.ringBufferData = ringBufferData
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

public struct KernelProfileBucket: Codable, Equatable, Sendable, Identifiable {
    public let id: String
    public let stage: String
    public let gpuMilliseconds: Double
    public let dispatchCount: Int
    public let sharePercent: Double
    public let estimatedGFLOPs: Double?
    public let effectiveTFLOPS: Double?

    public init(
        id: String,
        stage: String,
        gpuMilliseconds: Double,
        dispatchCount: Int,
        sharePercent: Double,
        estimatedGFLOPs: Double? = nil,
        effectiveTFLOPS: Double? = nil
    ) {
        self.id = id
        self.stage = stage
        self.gpuMilliseconds = gpuMilliseconds
        self.dispatchCount = dispatchCount
        self.sharePercent = sharePercent
        self.estimatedGFLOPs = estimatedGFLOPs
        self.effectiveTFLOPS = effectiveTFLOPS
    }
}

public struct EngineKernelProfile: Codable, Equatable, Sendable {
    public let profilingEnabled: Bool
    public let counterHeapUsed: Bool
    public let commandBufferCount: Int
    public let totalGpuMilliseconds: Double
    public let totalWallMilliseconds: Double
    public let peakFootprintMiB: Double
    public let metalAllocatedMiB: Double
    public let thermalState: String
    public let buckets: [KernelProfileBucket]

    public var hostOverheadMilliseconds: Double {
        max(0, totalWallMilliseconds - totalGpuMilliseconds)
    }

    public init(
        profilingEnabled: Bool,
        counterHeapUsed: Bool,
        commandBufferCount: Int,
        totalGpuMilliseconds: Double,
        totalWallMilliseconds: Double,
        peakFootprintMiB: Double,
        metalAllocatedMiB: Double,
        thermalState: String,
        buckets: [KernelProfileBucket]
    ) {
        self.profilingEnabled = profilingEnabled
        self.counterHeapUsed = counterHeapUsed
        self.commandBufferCount = commandBufferCount
        self.totalGpuMilliseconds = totalGpuMilliseconds
        self.totalWallMilliseconds = totalWallMilliseconds
        self.peakFootprintMiB = peakFootprintMiB
        self.metalAllocatedMiB = metalAllocatedMiB
        self.thermalState = thermalState
        self.buckets = buckets
    }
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
            unsafe data.copyBytes(to: dst, count: count * MemoryLayout<Float>.stride)
        }
        return out
    }

    public static func writeFloat32File(_ values: [Float], to url: URL) throws {
        let data = values.withUnsafeBytes { unsafe Data($0) }
        try data.write(to: url, options: .atomic)
    }
}

@safe
internal final class EngineHandleBox: @unchecked Sendable {
    let raw: UpcelloEngineRef
    init(_ raw: UpcelloEngineRef) { unsafe self.raw = unsafe raw }
    deinit { unsafe upcello_engine_destroy(raw) }
}

@safe
private final class UpscaleCallbackBridge: @unchecked Sendable {
    let onProgress: (@Sendable (Int, Int, Double) -> Void)?
    let shouldCancel: (@Sendable () -> Bool)?
    let onBoundary: (@Sendable (TileBoundarySnapshot) -> TileBoundaryAction)?
    let onBoundaryRaw: (@Sendable (TileBoundaryRawSnapshot) -> TileBoundaryAction)?
    let beforeRingAccumulate: (@Sendable () -> Void)?
    let outWidth: Int
    var outRGBBase: UnsafePointer<Float>?

    init(
        onProgress: (@Sendable (Int, Int, Double) -> Void)?,
        shouldCancel: (@Sendable () -> Bool)?,
        onBoundary: (@Sendable (TileBoundarySnapshot) -> TileBoundaryAction)? = nil,
        onBoundaryRaw: (@Sendable (TileBoundaryRawSnapshot) -> TileBoundaryAction)? = nil,
        beforeRingAccumulate: (@Sendable () -> Void)? = nil,
        outWidth: Int = 0
    ) {
        self.onProgress = onProgress
        self.shouldCancel = shouldCancel
        self.onBoundary = onBoundary
        unsafe self.onBoundaryRaw = unsafe onBoundaryRaw
        self.beforeRingAccumulate = beforeRingAccumulate
        self.outWidth = outWidth
    }
}

private struct LoadedModelFingerprint: Equatable, Sendable {
    let url: URL
    let requestedHeapMiB: UInt64
    let fileSize: UInt64
    let modificationDate: Date?
}

public actor UpcelloInferenceEngine {
    public static let shared = UpcelloInferenceEngine()

    /// Dedicated serial GCD executor so synchronous Metal 4.1 command-buffer waits
    /// never block or starve Swift's cooperative thread pool (critical on 6-core A19 Pro).
    private let executorQueue = DispatchSerialQueue(
        label: "com.patricedery.upcello.metal4-engine",
        qos: .userInitiated
    )

    public nonisolated var unownedExecutor: UnownedSerialExecutor {
        unsafe executorQueue.asUnownedSerialExecutor()
    }

    private struct LiveControlState: Sendable {
        var handleBox: EngineHandleBox? = nil
        var desiredCommandBufferOverlap: Bool = true
    }

    internal var handleBox: EngineHandleBox?
    private nonisolated let liveControlLock = OSAllocatedUnfairLock<LiveControlState>(
        initialState: LiveControlState()
    )
    private var loadedFingerprint: LoadedModelFingerprint?
    private var loadedArchivePath: String?
    private var desiredProfilingEnabled = false

    public init() {}

    public func probeHardware() -> HardwareProfile {
        HardwareProfile.current()
    }

    public func unloadModel() {
        liveControlLock.withLock { $0.handleBox = nil }
        handleBox = nil
        loadedFingerprint = nil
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

    private static func preparePSOArchiveDirectory(_ directory: URL?) -> URL? {
        guard let dir = directory else { return nil }
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            var mutableDir = dir
            try? mutableDir.setResourceValues(values)
            return dir
        } catch {
            return nil
        }
    }

    private static func peekUPCMTierID(at url: URL) -> UInt32 {
        guard let fh = try? FileHandle(forReadingFrom: url) else { return 0 }
        defer { try? fh.close() }
        guard let hdr = try? fh.read(upToCount: 16), hdr.count >= 16 else { return 0 }
        let b0 = UInt32(hdr[12])
        let b1 = UInt32(hdr[13]) << 8
        let b2 = UInt32(hdr[14]) << 16
        let b3 = UInt32(hdr[15]) << 24
        return b0 | b1 | b2 | b3
    }

    private static func makePSOArchiveURL(
        in dir: URL,
        payloadTag: String,
        tierID: UInt32,
        initialStrip512: Bool,
        updateHasher: (inout SHA256) -> Void
    ) -> URL {
        let hw = HardwareProfile.current()
        let osVer = ProcessInfo.processInfo.operatingSystemVersionString
        var hasher = SHA256()
        hasher.update(data: Data("upcello-mtl4archive-v3|".utf8))
        hasher.update(data: Data(payloadTag.utf8))
        hasher.update(data: Data("|".utf8))
        hasher.update(data: Data(hw.deviceName.utf8))
        hasher.update(data: Data("|a11=".utf8))
        hasher.update(data: Data((hw.supportsApple11 ? "1" : "0").utf8))
        hasher.update(data: Data("|tier=".utf8))
        hasher.update(data: Data(String(tierID).utf8))
        hasher.update(data: Data("|qk=\(hw.ditQKPrecision(tierID: tierID))".utf8))
        hasher.update(data: Data("|strip512=".utf8))
        hasher.update(data: Data((initialStrip512 ? "1" : "0").utf8))
        hasher.update(data: Data("|".utf8))
        hasher.update(data: Data(osVer.utf8))
        hasher.update(data: Data("|".utf8))
        updateHasher(&hasher)
        let digest = hasher.finalize()
        let hexChars: [Character] = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "a", "b", "c", "d", "e", "f"]
        var hex = String()
        hex.reserveCapacity(24)
        for byte in digest.prefix(12) {
            hex.append(hexChars[Int(byte >> 4)])
            hex.append(hexChars[Int(byte & 0x0F)])
        }
        return dir.appendingPathComponent("upcello-pso-\(hex).mtl4archive", isDirectory: false)
    }

    private static func computePSOArchiveURL(
        directory: URL?,
        tierID: UInt32,
        initialStrip512: Bool,
        metallibData: Data
    ) -> URL? {
        guard let dir = preparePSOArchiveDirectory(directory) else { return nil }
        return makePSOArchiveURL(in: dir, payloadTag: "metallib", tierID: tierID, initialStrip512: initialStrip512) { hasher in
            hasher.update(data: metallibData)
        }
    }

    private static func computePSOArchiveURL(
        directory: URL?,
        tierID: UInt32,
        initialStrip512: Bool,
        ditSource: String,
        vaeSource: String,
        tilingSource: String
    ) -> URL? {
        guard let dir = preparePSOArchiveDirectory(directory) else { return nil }
        return makePSOArchiveURL(in: dir, payloadTag: "source", tierID: tierID, initialStrip512: initialStrip512) { hasher in
            hasher.update(data: Data(ditSource.utf8))
            hasher.update(data: Data("|".utf8))
            hasher.update(data: Data(vaeSource.utf8))
            hasher.update(data: Data("|".utf8))
            hasher.update(data: Data(tilingSource.utf8))
        }
    }

    /// Normalizes the requested activation heap size to match the C++ engine default (`0` -> `768 MiB`),
    /// preventing spurious reloads when callers alternate between `0` (default) and explicit `768`.
    public static func normalizedActivationHeapMiB(_ requestedMiB: UInt64) -> UInt64 {
        requestedMiB == 0 ? 768 : requestedMiB
    }

    private static func fingerprint(for url: URL, activationHeapMiB: UInt64) -> LoadedModelFingerprint {
        let std = url.standardizedFileURL
        let attrs = try? FileManager.default.attributesOfItem(atPath: std.path)
        let size = (attrs?[.size] as? UInt64) ?? 0
        let modDate = attrs?[.modificationDate] as? Date
        return LoadedModelFingerprint(
            url: std,
            requestedHeapMiB: normalizedActivationHeapMiB(activationHeapMiB),
            fileSize: size,
            modificationDate: modDate
        )
    }

    @discardableResult
    public func loadModel(
        at url: URL,
        activationHeapMiB: UInt64 = 0,
        psoArchiveDirectory: URL? = UpcelloInferenceEngine.defaultPSOArchiveDirectory(),
        usePSOArchiveCache: Bool = true
    ) throws -> EngineLoadStats {
        let nextFP = Self.fingerprint(for: url, activationHeapMiB: activationHeapMiB)
        if loadedFingerprint == nextFP, let existingBox = handleBox {
            let existing = unsafe existingBox.raw
            unsafe upcello_engine_set_profiling(existing, desiredProfilingEnabled)
            let desiredOverlap = liveControlLock.withLock { state -> Bool in
                state.handleBox = existingBox
                return state.desiredCommandBufferOverlap
            }
            unsafe upcello_engine_set_command_buffer_overlap(existing, desiredOverlap)
            return unsafe Self.makeStats(from: existing, archivePath: loadedArchivePath)
        }
        unloadModel()

        var errBuf = [CChar](repeating: 0, count: 512)
        var createdRef: UpcelloEngineRef?
        var usedArchivePath: String?
        let archiveTierID = Self.peekUPCMTierID(at: url)
        let archiveInitialStrip512 = Self.normalizedActivationHeapMiB(activationHeapMiB) < 768

        // 1. Fast precompiled `.metallib` path (skips reading & reparsing `.metal` UTF-8 strings)
        if let metallibURL = UpcelloKernelLibrary.precompiledMetallibURL(),
           let metallibData = try? Data(contentsOf: metallibURL, options: .mappedIfSafe) {
            let archiveURL = usePSOArchiveCache
                ? Self.computePSOArchiveURL(
                    directory: psoArchiveDirectory,
                    tierID: archiveTierID,
                    initialStrip512: archiveInitialStrip512,
                    metallibData: metallibData
                )
                : nil
            let archivePath = archiveURL?.path
            let ref: UpcelloEngineRef? = url.path.withCString { pathC in
                metallibURL.path.withCString { libC in
                    errBuf.withUnsafeMutableBufferPointer { errPtr in
                        if let archivePath {
                            return archivePath.withCString { archC in
                                unsafe upcello_engine_create_with_metallib(pathC, libC, nil, nil, nil, archC, activationHeapMiB, errPtr.baseAddress)
                            }
                        } else {
                            return unsafe upcello_engine_create_with_metallib(pathC, libC, nil, nil, nil, nil, activationHeapMiB, errPtr.baseAddress)
                        }
                    }
                }
            }
            if let validRef = unsafe ref {
                unsafe createdRef = unsafe validRef
                usedArchivePath = archivePath
            }
        }

        // 2. Clean runtime `.metal` source fallback (used by SwiftPM tests or if `.metallib` is absent/incompatible)
        if unsafe createdRef == nil {
            let ditSource = try UpcelloKernelLibrary.loadDiTShaderSource()
            let vaeSource = try UpcelloKernelLibrary.loadVAEShaderSource()
            let tilingSource = try UpcelloKernelLibrary.loadTilingShaderSource()

            let archiveURL = usePSOArchiveCache
                ? Self.computePSOArchiveURL(
                    directory: psoArchiveDirectory,
                    tierID: archiveTierID,
                    initialStrip512: archiveInitialStrip512,
                    ditSource: ditSource,
                    vaeSource: vaeSource,
                    tilingSource: tilingSource
                )
                : nil
            let archivePath = archiveURL?.path
            usedArchivePath = archivePath

            let ref: UpcelloEngineRef? = url.path.withCString { pathC in
                ditSource.withCString { ditC in
                    vaeSource.withCString { vaeC in
                        tilingSource.withCString { tilingC in
                            errBuf.withUnsafeMutableBufferPointer { errPtr in
                                if let archivePath {
                                    return archivePath.withCString { archC in
                                        unsafe upcello_engine_create_with_metallib(pathC, nil, ditC, vaeC, tilingC, archC, activationHeapMiB, errPtr.baseAddress)
                                    }
                                } else {
                                    return unsafe upcello_engine_create_with_metallib(pathC, nil, ditC, vaeC, tilingC, nil, activationHeapMiB, errPtr.baseAddress)
                                }
                            }
                        }
                    }
                }
            }
            unsafe createdRef = unsafe ref
        }

        guard let validRef = unsafe createdRef else {
            let msg = errBuf.withUnsafeBufferPointer { ptr in
                unsafe ptr.baseAddress.map { unsafe String(cString: $0) } ?? "Unknown error"
            }
            throw UpcelloEngineError.initializationFailed(msg)
        }
        let createdBox = unsafe EngineHandleBox(validRef)
        handleBox = createdBox
        let desiredOverlap = liveControlLock.withLock { state -> Bool in
            state.handleBox = createdBox
            return state.desiredCommandBufferOverlap
        }
        loadedFingerprint = nextFP
        loadedArchivePath = usedArchivePath
        unsafe upcello_engine_set_command_buffer_overlap(validRef, desiredOverlap)
        if desiredProfilingEnabled {
            unsafe upcello_engine_set_profiling(validRef, true)
        }
        return unsafe Self.makeStats(from: validRef, archivePath: usedArchivePath)
    }

    public func currentLoadStats() -> EngineLoadStats? {
        guard let raw = unsafe handleBox?.raw else { return nil }
        return unsafe Self.makeStats(from: raw, archivePath: loadedArchivePath)
    }

    private static func makeStats(from raw: UpcelloEngineRef, archivePath: String?) -> EngineLoadStats {
        let st = unsafe upcello_engine_get_stats(raw)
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
        guard let h = unsafe handleBox?.raw else { throw UpcelloEngineError.modelNotLoaded }
        guard srcWidth > 0, srcHeight > 0, dstWidth > 0, dstHeight > 0,
              srcWidth <= 32_768, srcHeight <= 32_768, dstWidth <= 32_768, dstHeight <= 32_768,
              (1...4).contains(channels)
        else {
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
                    unsafe upcello_engine_bicubic_resize_hwc(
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
                unsafe ptr.baseAddress.map { unsafe String(cString: $0) } ?? "Unknown bicubic resize error"
            }
            if msg.localizedCaseInsensitiveContains("retired") {
                unloadModel()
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
        resumeState: TileResumeState? = nil,
        onTileProgress: (@Sendable (Int, Int, Double) -> Void)? = nil,
        onTileBoundary: (@Sendable (TileBoundarySnapshot) -> TileBoundaryAction)? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) throws -> ImageUpscaleOutput {
        try unsafe upscaleRGBImageImpl(
            srcRGBHWC: srcRGBHWC,
            srcWidth: srcWidth,
            srcHeight: srcHeight,
            scale: scale,
            creativity: creativity,
            forceStrip512MiB: forceStrip512MiB,
            resumeState: resumeState,
            onTileProgress: onTileProgress,
            onTileBoundary: onTileBoundary,
            onTileBoundaryRaw: nil,
            beforeRingAccumulate: nil,
            shouldCancel: shouldCancel
        )
    }

    /// Zero-copy resumable upscale overload delivering direct `UnsafeRawBufferPointer` views into
    /// `bufRing` (with exact modulo-1024 active-band bounds) and newly finalized `outRGB` rows.
    /// `beforeRingAccumulate` is invoked right before tile `N+1` mutates `bufRing` and again in a
    /// scope guard before this call returns (on completion, pause, cancel, or error).
    @unsafe
    public func upscaleRGBImage(
        srcRGBHWC: [Float],
        srcWidth: Int,
        srcHeight: Int,
        scale: UpscaleFactor,
        creativity: CreativityLevel = .balanced,
        forceStrip512MiB: Bool = false,
        resumeState: TileResumeState? = nil,
        onTileProgress: (@Sendable (Int, Int, Double) -> Void)? = nil,
        onTileBoundaryRaw: @escaping @Sendable (TileBoundaryRawSnapshot) -> TileBoundaryAction,
        beforeRingAccumulate: (@Sendable () -> Void)? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) throws -> ImageUpscaleOutput {
        try unsafe upscaleRGBImageImpl(
            srcRGBHWC: srcRGBHWC,
            srcWidth: srcWidth,
            srcHeight: srcHeight,
            scale: scale,
            creativity: creativity,
            forceStrip512MiB: forceStrip512MiB,
            resumeState: resumeState,
            onTileProgress: onTileProgress,
            onTileBoundary: nil,
            onTileBoundaryRaw: onTileBoundaryRaw,
            beforeRingAccumulate: beforeRingAccumulate,
            shouldCancel: shouldCancel
        )
    }

    @unsafe
    private func upscaleRGBImageImpl(
        srcRGBHWC: [Float],
        srcWidth: Int,
        srcHeight: Int,
        scale: UpscaleFactor,
        creativity: CreativityLevel,
        forceStrip512MiB: Bool,
        resumeState: TileResumeState?,
        onTileProgress: (@Sendable (Int, Int, Double) -> Void)?,
        onTileBoundary: (@Sendable (TileBoundarySnapshot) -> TileBoundaryAction)?,
        onTileBoundaryRaw: (@Sendable (TileBoundaryRawSnapshot) -> TileBoundaryAction)?,
        beforeRingAccumulate: (@Sendable () -> Void)?,
        shouldCancel: (@Sendable () -> Bool)?
    ) throws -> ImageUpscaleOutput {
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
        var outRGB = [Float](repeating: 0, count: outW * outH * 3)
        if let resumeState, resumeState.emittedRows > 0 {
            let clampedRows = min(resumeState.emittedRows, outH)
            let copyBytes = clampedRows * outW * 3 * MemoryLayout<Float>.stride
            guard resumeState.emittedRGBData.count >= copyBytes else {
                throw UpcelloEngineError.invalidInputShape("Checkpoint output row data truncated (\(resumeState.emittedRGBData.count) < \(copyBytes) bytes).")
            }
            _ = outRGB.withUnsafeMutableBytes { dst in
                unsafe resumeState.emittedRGBData.copyBytes(to: dst, count: copyBytes)
            }
        }

        let timestep = creativity.timestep(for: scale)
        let tIdx = UInt32(creativity.bakedIndex(for: scale))

        let bridge = unsafe UpscaleCallbackBridge(
            onProgress: onTileProgress,
            shouldCancel: shouldCancel,
            onBoundary: onTileBoundary,
            onBoundaryRaw: onTileBoundaryRaw,
            beforeRingAccumulate: beforeRingAccumulate,
            outWidth: outW
        )
        let unmanaged = unsafe Unmanaged.passRetained(bridge)
        defer { unsafe unmanaged.release() }
        let userData = unsafe unmanaged.toOpaque()

        let progressFn: UpcelloTileProgressCallback = { completed, total, ms, ctx in
            guard let ctx = unsafe ctx else { return }
            let b = unsafe Unmanaged<UpscaleCallbackBridge>.fromOpaque(ctx).takeUnretainedValue()
            b.onProgress?(Int(completed), Int(total), ms)
        }
        let cancelFn: UpcelloCancelCheckCallback = { ctx in
            guard let ctx = unsafe ctx else { return false }
            let b = unsafe Unmanaged<UpscaleCallbackBridge>.fromOpaque(ctx).takeUnretainedValue()
            return b.shouldCancel?() ?? false
        }
        let boundaryFn: UpcelloTileBoundaryCallback = { completed, total, emittedRows, newStart, newCount, ringPtr, ringLen, tileMs, ctx in
            guard let ctx = unsafe ctx else { return UPCELLO_TILE_ACTION_CONTINUE }
            let b = unsafe Unmanaged<UpscaleCallbackBridge>.fromOpaque(ctx).takeUnretainedValue()
            guard let handler = b.onBoundary else { return UPCELLO_TILE_ACTION_CONTINUE }
            var newlyData: Data? = nil
            if newCount > 0, let base = unsafe b.outRGBBase {
                let startElem = Int(newStart) * b.outWidth * 3
                let byteCount = Int(newCount) * b.outWidth * 3 * MemoryLayout<Float>.stride
                newlyData = unsafe Data(bytes: base.advanced(by: startElem), count: byteCount)
            }
            var ringData: Data? = nil
            if let ringPtr = unsafe ringPtr, ringLen > 0 {
                ringData = unsafe Data(bytes: ringPtr, count: Int(ringLen))
            }
            let snap = TileBoundarySnapshot(
                completedTiles: Int(completed),
                totalTiles: Int(total),
                emittedRows: Int(emittedRows),
                newlyEmittedStartRow: Int(newStart),
                newlyEmittedRowCount: Int(newCount),
                newlyEmittedRGBData: newlyData,
                ringBufferData: ringData,
                tileGpuMilliseconds: tileMs
            )
            switch handler(snap) {
            case .continueRunning: return UPCELLO_TILE_ACTION_CONTINUE
            case .pauseThermal: return UPCELLO_TILE_ACTION_PAUSE_THERMAL
            case .cancel: return UPCELLO_TILE_ACTION_CANCEL
            }
        }
        let boundaryRawFn: UpcelloTileBoundaryRawCallback = { completed, total, emittedRows, newStart, newCount, ringPtr, ringLen, activeRowStart, activeRowCount, ringRowStrideBytes, tileMs, ctx in
            guard let ctx = unsafe ctx else { return UPCELLO_TILE_ACTION_CONTINUE }
            let b = unsafe Unmanaged<UpscaleCallbackBridge>.fromOpaque(ctx).takeUnretainedValue()
            guard let handler = unsafe b.onBoundaryRaw else { return UPCELLO_TILE_ACTION_CONTINUE }
            var newlyView: UnsafeRawBufferPointer? = nil
            if newCount > 0, let base = unsafe b.outRGBBase {
                let startElem = Int(newStart) * b.outWidth * 3
                let byteCount = Int(newCount) * b.outWidth * 3 * MemoryLayout<Float>.stride
                unsafe newlyView = unsafe UnsafeRawBufferPointer(start: UnsafeRawPointer(base.advanced(by: startElem)), count: byteCount)
            }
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
                newlyEmittedRGBBytes: newlyView,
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
            let b = unsafe Unmanaged<UpscaleCallbackBridge>.fromOpaque(ctx).takeUnretainedValue()
            b.beforeRingAccumulate?()
        }

        let hasRawBoundary = unsafe (onTileBoundaryRaw != nil)
        let needsResumeConfig = (resumeState != nil || onTileBoundary != nil || hasRawBoundary || beforeRingAccumulate != nil)
        let raw: UpcelloImageUpscaleReport = srcRGBHWC.withUnsafeBufferPointer { inPtr in
            outRGB.withUnsafeMutableBufferPointer { outPtr in
                unsafe bridge.outRGBBase = UnsafePointer(outPtr.baseAddress)
                defer { unsafe bridge.outRGBBase = nil }

                if let resumeState {
                    return unsafe resumeState.ringBufferData.withUnsafeBytes { ringBuf in
                        var cfg = unsafe UpcelloTileResumeConfig(
                            resumeCompletedTiles: UInt32(max(0, resumeState.completedTiles)),
                            resumeEmittedRows: UInt32(max(0, resumeState.emittedRows)),
                            resumeRingBytes: ringBuf.baseAddress,
                            resumeRingLength: UInt64(resumeState.ringBufferData.count),
                            boundaryCallback: onTileBoundary != nil ? boundaryFn : nil,
                            boundaryUserData: userData,
                            boundaryRawCallback: hasRawBoundary ? boundaryRawFn : nil,
                            beforeRingAccumulateCallback: beforeRingAccumulate != nil ? beforeRingAccumFn : nil,
                            rawCallbackUserData: userData
                        )
                        return withUnsafePointer(to: &cfg) { cfgPtr in
                            unsafe upcello_engine_upscale_rgb_image_resumable(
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
                                userData,
                                cfgPtr
                            )
                        }
                    }
                } else if needsResumeConfig {
                    var cfg = unsafe UpcelloTileResumeConfig(
                        resumeCompletedTiles: 0,
                        resumeEmittedRows: 0,
                        resumeRingBytes: nil,
                        resumeRingLength: 0,
                        boundaryCallback: onTileBoundary != nil ? boundaryFn : nil,
                        boundaryUserData: userData,
                        boundaryRawCallback: hasRawBoundary ? boundaryRawFn : nil,
                        beforeRingAccumulateCallback: beforeRingAccumulate != nil ? beforeRingAccumFn : nil,
                        rawCallbackUserData: userData
                    )
                    return withUnsafePointer(to: &cfg) { cfgPtr in
                        unsafe upcello_engine_upscale_rgb_image_resumable(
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
                            userData,
                            cfgPtr
                        )
                    }
                } else {
                    return unsafe upcello_engine_upscale_rgb_image(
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

    /// Runs model loading, optional pre-cap downscaling, super-resolution, and optional
    /// alpha / HDR Gain Map resizing in a single atomic actor turn (preventing `.shared` interleaving).
    public func runCompleteUpscaleTurn(
        modelURL: URL,
        activationHeapMiB: UInt64 = 0,
        srcRGBHWC: [Float],
        srcWidth: Int,
        srcHeight: Int,
        workingWidth: Int,
        workingHeight: Int,
        wasDownscaledForOutputCap: Bool,
        alphaPlane: [Float]?,
        gainMapPlane: [Float]?,
        gainMapWidth: Int,
        gainMapHeight: Int,
        gainMapChannels: Int,
        scale: UpscaleFactor,
        creativity: CreativityLevel = .balanced,
        forceStrip512MiB: Bool = false,
        resumeState: TileResumeState? = nil,
        onTileProgress: (@Sendable (Int, Int, Double) -> Void)? = nil,
        onTileBoundary: (@Sendable (TileBoundarySnapshot) -> TileBoundaryAction)? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) throws -> (loadStats: EngineLoadStats, upscaled: ImageUpscaleOutput, outputAlpha: [Float]?, outputGainMap: (plane: [Float], width: Int, height: Int)?) {
        try unsafe runCompleteUpscaleTurnImpl(
            modelURL: modelURL,
            activationHeapMiB: activationHeapMiB,
            srcRGBHWC: srcRGBHWC,
            srcWidth: srcWidth,
            srcHeight: srcHeight,
            workingWidth: workingWidth,
            workingHeight: workingHeight,
            wasDownscaledForOutputCap: wasDownscaledForOutputCap,
            alphaPlane: alphaPlane,
            gainMapPlane: gainMapPlane,
            gainMapWidth: gainMapWidth,
            gainMapHeight: gainMapHeight,
            gainMapChannels: gainMapChannels,
            scale: scale,
            creativity: creativity,
            forceStrip512MiB: forceStrip512MiB,
            resumeState: resumeState,
            onTileProgress: onTileProgress,
            onTileBoundary: onTileBoundary,
            onTileBoundaryRaw: nil,
            beforeRingAccumulate: nil,
            shouldCancel: shouldCancel
        )
    }

    /// Zero-copy atomic upscale turn overload passing `TileBoundaryRawSnapshot` views directly into
    /// `bufRing` and `outRGB` with `beforeRingAccumulate` draining before ring mutation or exit.
    @unsafe
    public func runCompleteUpscaleTurn(
        modelURL: URL,
        activationHeapMiB: UInt64 = 0,
        srcRGBHWC: [Float],
        srcWidth: Int,
        srcHeight: Int,
        workingWidth: Int,
        workingHeight: Int,
        wasDownscaledForOutputCap: Bool,
        alphaPlane: [Float]?,
        gainMapPlane: [Float]?,
        gainMapWidth: Int,
        gainMapHeight: Int,
        gainMapChannels: Int,
        scale: UpscaleFactor,
        creativity: CreativityLevel = .balanced,
        forceStrip512MiB: Bool = false,
        resumeState: TileResumeState? = nil,
        onTileProgress: (@Sendable (Int, Int, Double) -> Void)? = nil,
        onTileBoundaryRaw: @escaping @Sendable (TileBoundaryRawSnapshot) -> TileBoundaryAction,
        beforeRingAccumulate: (@Sendable () -> Void)? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) throws -> (loadStats: EngineLoadStats, upscaled: ImageUpscaleOutput, outputAlpha: [Float]?, outputGainMap: (plane: [Float], width: Int, height: Int)?) {
        try unsafe runCompleteUpscaleTurnImpl(
            modelURL: modelURL,
            activationHeapMiB: activationHeapMiB,
            srcRGBHWC: srcRGBHWC,
            srcWidth: srcWidth,
            srcHeight: srcHeight,
            workingWidth: workingWidth,
            workingHeight: workingHeight,
            wasDownscaledForOutputCap: wasDownscaledForOutputCap,
            alphaPlane: alphaPlane,
            gainMapPlane: gainMapPlane,
            gainMapWidth: gainMapWidth,
            gainMapHeight: gainMapHeight,
            gainMapChannels: gainMapChannels,
            scale: scale,
            creativity: creativity,
            forceStrip512MiB: forceStrip512MiB,
            resumeState: resumeState,
            onTileProgress: onTileProgress,
            onTileBoundary: nil,
            onTileBoundaryRaw: onTileBoundaryRaw,
            beforeRingAccumulate: beforeRingAccumulate,
            shouldCancel: shouldCancel
        )
    }

    @unsafe
    private func runCompleteUpscaleTurnImpl(
        modelURL: URL,
        activationHeapMiB: UInt64,
        srcRGBHWC: [Float],
        srcWidth: Int,
        srcHeight: Int,
        workingWidth: Int,
        workingHeight: Int,
        wasDownscaledForOutputCap: Bool,
        alphaPlane: [Float]?,
        gainMapPlane: [Float]?,
        gainMapWidth: Int,
        gainMapHeight: Int,
        gainMapChannels: Int,
        scale: UpscaleFactor,
        creativity: CreativityLevel,
        forceStrip512MiB: Bool,
        resumeState: TileResumeState?,
        onTileProgress: (@Sendable (Int, Int, Double) -> Void)?,
        onTileBoundary: (@Sendable (TileBoundarySnapshot) -> TileBoundaryAction)?,
        onTileBoundaryRaw: (@Sendable (TileBoundaryRawSnapshot) -> TileBoundaryAction)?,
        beforeRingAccumulate: (@Sendable () -> Void)?,
        shouldCancel: (@Sendable () -> Bool)?
    ) throws -> (loadStats: EngineLoadStats, upscaled: ImageUpscaleOutput, outputAlpha: [Float]?, outputGainMap: (plane: [Float], width: Int, height: Int)?) {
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

        let upscaled = try unsafe upscaleRGBImageImpl(
            srcRGBHWC: workingRGB,
            srcWidth: workingWidth,
            srcHeight: workingHeight,
            scale: scale,
            creativity: creativity,
            forceStrip512MiB: forceStrip512MiB,
            resumeState: resumeState,
            onTileProgress: onTileProgress,
            onTileBoundary: onTileBoundary,
            onTileBoundaryRaw: onTileBoundaryRaw,
            beforeRingAccumulate: beforeRingAccumulate,
            shouldCancel: shouldCancel
        )

        if shouldCancel?() == true {
            throw UpcelloEngineError.cancelled
        }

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
                    dstWidth: upscaled.outputWidth,
                    dstHeight: upscaled.outputHeight,
                    clamp01: true
                )
            }
        } else {
            outputAlpha = nil
        }

        let outputGainMap: (plane: [Float], width: Int, height: Int)?
        if let gmPlane = gainMapPlane, gainMapWidth > 0, gainMapHeight > 0, (1...4).contains(gainMapChannels) {
            let ratioW = Double(upscaled.outputWidth) / Double(max(1, srcWidth))
            let ratioH = Double(upscaled.outputHeight) / Double(max(1, srcHeight))
            let gmOutW = max(1, Int((Double(gainMapWidth) * ratioW).rounded()))
            let gmOutH = max(1, Int((Double(gainMapHeight) * ratioH).rounded()))
            let resizedGM = try bicubicResizeHWC(
                srcHWC: gmPlane,
                srcWidth: gainMapWidth,
                srcHeight: gainMapHeight,
                channels: gainMapChannels,
                dstWidth: gmOutW,
                dstHeight: gmOutH,
                clamp01: true
            )
            outputGainMap = (resizedGM, gmOutW, gmOutH)
        } else {
            outputGainMap = nil
        }

        return (loadStats, upscaled, outputAlpha, outputGainMap)
    }

    public func runVAEEncodeTile(
        rgbInNCHW: [Float],
        forceStrip512MiB: Bool = false,
        captureMidAttn: Bool = false
    ) throws -> VAEEncodeOutput {
        guard let h = unsafe handleBox?.raw else { throw UpcelloEngineError.modelNotLoaded }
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
                        unsafe upcello_engine_run_vae_encode_tile(h, rgbPtr.baseAddress, forceStrip512MiB, zPtr.baseAddress, mPtr.baseAddress)
                    }
                } else {
                    return unsafe upcello_engine_run_vae_encode_tile(h, rgbPtr.baseAddress, forceStrip512MiB, zPtr.baseAddress, nil)
                }
            }
        }
        if !raw.succeeded {
            let err = withUnsafePointer(to: raw.errorMessage) { ptr in
                unsafe ptr.withMemoryRebound(to: CChar.self, capacity: 512) { unsafe String(cString: $0) }
            }
            if err.localizedCaseInsensitiveContains("retired") { unloadModel() }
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
        guard let h = unsafe handleBox?.raw else { throw UpcelloEngineError.modelNotLoaded }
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
                        unsafe upcello_engine_run_vae_decode_tile(h, zPtr.baseAddress, forceStrip512MiB, rgbPtr.baseAddress, mPtr.baseAddress)
                    }
                } else {
                    return unsafe upcello_engine_run_vae_decode_tile(h, zPtr.baseAddress, forceStrip512MiB, rgbPtr.baseAddress, nil)
                }
            }
        }
        if !raw.succeeded {
            let err = withUnsafePointer(to: raw.errorMessage) { ptr in
                unsafe ptr.withMemoryRebound(to: CChar.self, capacity: 512) { unsafe String(cString: $0) }
            }
            if err.localizedCaseInsensitiveContains("retired") { unloadModel() }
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
        guard let h = unsafe handleBox?.raw else { throw UpcelloEngineError.modelNotLoaded }
        let rgbCount = 3 * 1024 * 1024
        guard rgbInNCHW.count == rgbCount else {
            throw UpcelloEngineError.invalidInputShape("Expected \(rgbCount) FP32 elements for rgbInNCHW, got \(rgbInNCHW.count).")
        }
        var rgbOut = [Float](repeating: 0, count: rgbCount)
        let raw: UpcelloEngineRunReport = rgbInNCHW.withUnsafeBufferPointer { inPtr in
            rgbOut.withUnsafeMutableBufferPointer { outPtr in
                unsafe upcello_engine_run_full_tile(h, inPtr.baseAddress, timestep, bakedTimestepIndex, forceStrip512MiB, outPtr.baseAddress)
            }
        }
        if !raw.succeeded {
            let err = withUnsafePointer(to: raw.errorMessage) { ptr in
                unsafe ptr.withMemoryRebound(to: CChar.self, capacity: 512) { unsafe String(cString: $0) }
            }
            if err.localizedCaseInsensitiveContains("retired") { unloadModel() }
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
        guard let h = unsafe handleBox?.raw else { throw UpcelloEngineError.modelNotLoaded }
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
                                        unsafe upcello_engine_run_dit_tile(
                                            h, zPtr.baseAddress, timestep, bakedTimestepIndex,
                                            predPtr.baseAddress, zHrPtr.baseAddress,
                                            p0.baseAddress, p1.baseAddress, p2.baseAddress, p3.baseAddress
                                        )
                                    }
                                }
                            }
                        }
                    } else {
                        return unsafe upcello_engine_run_dit_tile(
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
                unsafe ptr.withMemoryRebound(to: CChar.self, capacity: 512) { unsafe String(cString: $0) }
            }
            if err.localizedCaseInsensitiveContains("retired") { unloadModel() }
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

    public func setProfilingEnabled(_ enabled: Bool) {
        desiredProfilingEnabled = enabled
        guard let h = unsafe handleBox?.raw else { return }
        unsafe upcello_engine_set_profiling(h, enabled)
    }

    /// Enables or disables R7 2-slot double-buffered command-buffer overlap (`inFlight <= 2`).
    /// Driven by `ThermalPolicy.allowCommandBufferOverlap` (true on `.nominal`/`.fair`, false on `.serious`/`.critical`/LPM).
    public func setCommandBufferOverlapEnabled(_ enabled: Bool) {
        liveControlLock.withLock { state in
            state.desiredCommandBufferOverlap = enabled
            if let box = state.handleBox {
                unsafe upcello_engine_set_command_buffer_overlap(box.raw, enabled)
            }
        }
    }

    /// Returns whether R7 2-slot command-buffer overlap is currently enabled.
    public func isCommandBufferOverlapEnabled() -> Bool {
        liveControlLock.withLock { state in
            if let box = state.handleBox {
                return unsafe upcello_engine_get_command_buffer_overlap(box.raw)
            }
            return state.desiredCommandBufferOverlap
        }
    }

    /// Thread-safe, lock-protected live overlap toggle callable from synchronous per-tile boundary
    /// callbacks while the actor executor is busy running multi-tile GPU inference.
    public nonisolated func applyLiveCommandBufferOverlap(_ enabled: Bool) {
        liveControlLock.withLock { state in
            state.desiredCommandBufferOverlap = enabled
            if let box = state.handleBox {
                unsafe upcello_engine_set_command_buffer_overlap(box.raw, enabled)
            }
        }
    }

    public func lastKernelProfile() -> EngineKernelProfile? {
        guard let h = unsafe handleBox?.raw else { return nil }
        let raw = unsafe upcello_engine_get_last_profile(h)
        return Self.decodeProfile(raw)
    }

    private static let profileBucketMeta: [(id: String, stage: String, gflops: Double?, perTileFixed: Bool)] = [
        ("dit.patchify",              "DiT",     0.0042,  false),
        ("dit.adaln_quant",           "DiT",     nil,     false),
        ("dit.qkv_linear",            "DiT",     161.061, false),
        ("dit.qk_rope_split",         "DiT",     nil,     false),
        ("dit.flash_attn",            "DiT",     171.799, false),
        ("dit.attn_out_quant",        "DiT",     nil,     false),
        ("dit.attn_out_linear",       "DiT",     53.687,  false),
        ("dit.ff_in_w8_bf16",         "DiT",     214.748, false),
        ("dit.ff_out_quant",          "DiT",     nil,     false),
        ("dit.ff_out_w8_bf16",        "DiT",     214.748, false),
        ("dit.final_out",             "DiT",     0.0042,  false),
        ("vae_enc.io_rgb",            "VAE Enc", nil,     false),
        ("vae_enc.conv3x3",           "VAE Enc", nil,     false),
        ("vae_enc.conv1x1",           "VAE Enc", nil,     false),
        ("vae_enc.groupnorm_silu",    "VAE Enc", nil,     false),
        ("vae_enc.mid_flash_attn",    "VAE Enc", 549.756, true),
        ("vae_enc.mid_linear",        "VAE Enc", nil,     false),
        ("vae_dec.io_rgb",            "VAE Dec", nil,     false),
        ("vae_dec.conv3x3",           "VAE Dec", nil,     false),
        ("vae_dec.conv1x1",           "VAE Dec", nil,     false),
        ("vae_dec.groupnorm_silu",    "VAE Dec", nil,     false),
        ("vae_dec.mid_flash_attn",    "VAE Dec", 549.756, true),
        ("vae_dec.mid_linear",        "VAE Dec", nil,     false),
        ("vae_dec.upsample_strip",    "VAE Dec", nil,     false),
        ("tiling.bicubic",            "Tiling",  nil,     false),
        ("tiling.hann_blend",         "Tiling",  nil,     false),
        ("tiling.row_finalize",       "Tiling",  nil,     false),
    ]

    private static func thermalStateName(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    private static func decodeProfile(_ raw: UpcelloKernelProfileReport) -> EngineKernelProfile {
        let count = Int(UPCELLO_PROFILE_BUCKET_COUNT)
        var gpuMs = [Double](repeating: 0, count: count)
        var counts = [UInt32](repeating: 0, count: count)
        withUnsafePointer(to: raw.bucketGpuMilliseconds) { ptr in
            unsafe ptr.withMemoryRebound(to: Double.self, capacity: count) { p in
                for i in 0..<count {
                    unsafe gpuMs[i] = p[i]
                }
            }
        }
        withUnsafePointer(to: raw.bucketDispatchCount) { ptr in
            unsafe ptr.withMemoryRebound(to: UInt32.self, capacity: count) { p in
                for i in 0..<count {
                    unsafe counts[i] = p[i]
                }
            }
        }

        let denom = max(1e-6, raw.totalGpuMilliseconds)
        // `dit.patchify` runs once per tile in full-tile & multi-tile sessions (0 in standalone VAE benchmarks).
        let tileCount = max(1, counts.isEmpty ? 1 : Int(counts[0]))
        var buckets: [KernelProfileBucket] = []
        buckets.reserveCapacity(count)
        for i in 0..<min(count, profileBucketMeta.count) {
            let dispatches = Int(counts[i])
            let ms = gpuMs[i]
            guard dispatches > 0 || ms > 0 else { continue }
            let meta = profileBucketMeta[i]
            let gflops: Double? = meta.gflops.map { perUnit in
                perUnit * Double(meta.perTileFixed ? tileCount : dispatches)
            }
            let tflops: Double? = (gflops != nil && ms > 1e-4) ? (gflops! / ms) : nil
            buckets.append(KernelProfileBucket(
                id: meta.id,
                stage: meta.stage,
                gpuMilliseconds: ms,
                dispatchCount: dispatches,
                sharePercent: (ms / denom) * 100.0,
                estimatedGFLOPs: gflops,
                effectiveTFLOPS: tflops
            ))
        }
        buckets.sort { $0.gpuMilliseconds > $1.gpuMilliseconds }

        let mib = 1024.0 * 1024.0
        return EngineKernelProfile(
            profilingEnabled: raw.profilingEnabled,
            counterHeapUsed: raw.counterHeapUsed,
            commandBufferCount: Int(raw.commandBufferCount),
            totalGpuMilliseconds: raw.totalGpuMilliseconds,
            totalWallMilliseconds: raw.totalWallMilliseconds,
            peakFootprintMiB: Double(raw.peakFootprintBytes) / mib,
            metalAllocatedMiB: Double(raw.metalAllocatedBytes) / mib,
            thermalState: thermalStateName(ProcessInfo.processInfo.thermalState),
            buckets: buckets
        )
    }

    public func runMetal4SmokeCheck(runBenchmarks: Bool = false) throws -> Metal4SmokeResult {
        let source = try UpcelloKernelLibrary.loadSmokeShaderSource()
        let raw = source.withCString { cstr in
            unsafe upcello_run_metal4_smoke(cstr, runBenchmarks)
        }
        let err: String? = withUnsafePointer(to: raw.errorMessage) { ptr in
            unsafe ptr.withMemoryRebound(to: CChar.self, capacity: 512) { cstr in
                let text = unsafe String(cString: cstr)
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
