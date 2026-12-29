import Darwin
import Foundation
import os
import UpcelloEngine
import UpcelloPolicies

/// Serializable manifest for an in-progress multi-tile upscale checkpoint on disk.
/// Stored alongside `output.f32` (finalized RGB rows) and alternating `ring.a` / `ring.b`
/// (or legacy `ring.bin`) active-band Hann accumulator snapshots under a `Guideline 2.23`
/// backup-excluded directory so thermal auto-pauses, background task expirations, or sudden
/// app restarts resume bit-exactly from the last completed tile.
public struct TileCheckpointManifest: Codable, Equatable, Identifiable, Sendable {
    public var id: UUID { jobID }
    public let jobID: UUID
    public let inputPath: String
    public let inputFilename: String
    public let outputPath: String?
    public let modelTierID: String
    public let scale: Int
    public let creativity: Int
    public let inputWidth: Int
    public let inputHeight: Int
    public let workingWidth: Int
    public let workingHeight: Int
    public let outputWidth: Int
    public let outputHeight: Int
    public let tileRows: Int
    public let tileColumns: Int
    public let totalTiles: Int
    public var completedTiles: Int
    public var emittedRows: Int
    public var ringBufferBytes: UInt64
    public var accumulatedTileGpuMilliseconds: Double
    public var pauseReason: String?
    public let exportFormat: String
    public let exportBitDepth: Int
    public let stripGPS: Bool
    public let useSRGBReference: Bool
    public let includeIPTCDigitalSourceType: Bool
    public let createdAt: Date
    public var updatedAt: Date
    /// Alternating ring snapshot filename (`"ring.a"` or `"ring.b"`). `nil` on legacy `"ring.bin"` manifests.
    public var activeRingFilename: String?
    /// Modulo starting row (`0..<1024`) of the persisted active Hann ring band. `nil` on legacy full-ring checkpoints.
    public var activeRingRowStart: Int?
    /// Number of active modulo rows (`0...1024`) persisted in the ring file. `nil` on legacy full-ring checkpoints.
    public var activeRingRowCount: Int?

    public var fractionCompleted: Double {
        guard totalTiles > 0 else { return 0 }
        return min(1.0, max(0.0, Double(completedTiles) / Double(totalTiles)))
    }

    public init(
        jobID: UUID = UUID(),
        inputPath: String,
        inputFilename: String,
        outputPath: String? = nil,
        modelTierID: String,
        scale: Int,
        creativity: Int,
        inputWidth: Int,
        inputHeight: Int,
        workingWidth: Int,
        workingHeight: Int,
        outputWidth: Int,
        outputHeight: Int,
        tileRows: Int,
        tileColumns: Int,
        totalTiles: Int,
        completedTiles: Int = 0,
        emittedRows: Int = 0,
        ringBufferBytes: UInt64 = 0,
        accumulatedTileGpuMilliseconds: Double = 0,
        pauseReason: String? = nil,
        exportFormat: String = "heic",
        exportBitDepth: Int = 8,
        stripGPS: Bool = false,
        useSRGBReference: Bool = false,
        includeIPTCDigitalSourceType: Bool = true,
        createdAt: Date = Date(),
        updatedAt: Date = Date(),
        activeRingFilename: String? = nil,
        activeRingRowStart: Int? = nil,
        activeRingRowCount: Int? = nil
    ) {
        self.jobID = jobID
        self.inputPath = inputPath
        self.inputFilename = inputFilename
        self.outputPath = outputPath
        self.modelTierID = modelTierID
        self.scale = scale
        self.creativity = creativity
        self.inputWidth = inputWidth
        self.inputHeight = inputHeight
        self.workingWidth = workingWidth
        self.workingHeight = workingHeight
        self.outputWidth = outputWidth
        self.outputHeight = outputHeight
        self.tileRows = tileRows
        self.tileColumns = tileColumns
        self.totalTiles = totalTiles
        self.completedTiles = completedTiles
        self.emittedRows = emittedRows
        self.ringBufferBytes = ringBufferBytes
        self.accumulatedTileGpuMilliseconds = accumulatedTileGpuMilliseconds
        self.pauseReason = pauseReason
        self.exportFormat = exportFormat
        self.exportBitDepth = exportBitDepth
        self.stripGPS = stripGPS
        self.useSRGBReference = useSRGBReference
        self.includeIPTCDigitalSourceType = includeIPTCDigitalSourceType
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.activeRingFilename = activeRingFilename
        self.activeRingRowStart = activeRingRowStart
        self.activeRingRowCount = activeRingRowCount
    }
}

public enum TileCheckpointError: Error, LocalizedError, Sendable {
    case unsupportedModel
    case checkpointNotFound(UUID)
    case corruptedCheckpoint(String)

    public var errorDescription: String? {
        switch self {
        case .unsupportedModel:
            "This checkpoint requires a discontinued model. Start a new Studio export from the original photo."
        case .checkpointNotFound(let id):
            "Upscale checkpoint \(id.uuidString) could not be found."
        case .corruptedCheckpoint(let reason):
            "Upscale checkpoint data is incomplete or corrupted: \(reason)"
        }
    }
}

/// Thread-safe, atomic, iCloud-backup-excluded per-tile checkpoint persistence for multi-tile upscales.
/// Uses alternating `ring.a` / `ring.b` files + active-band ring persistence so a crash mid-write
/// never corrupts the previously committed checkpoint and row-end writes persist only active modulo rows.
public final class UpcelloTileCheckpointStore: Sendable {
    public static let shared = UpcelloTileCheckpointStore()
    public static let ringCapacityRows: Int = 1024
    public static let legacyRingFilename: String = "ring.bin"
    public static let ringSlotAFilename: String = "ring.a"
    public static let ringSlotBFilename: String = "ring.b"

    public let rootDirectory: URL

    public init(rootDirectory: URL? = nil) {
        self.rootDirectory = rootDirectory ?? Self.defaultCheckpointsDirectory()
    }

    public static func defaultCheckpointsDirectory() -> URL {
        UpcelloAppGroup.checkpointsDirectory()
    }

    public static func ringRowByteStride(outputWidth: Int) -> Int {
        max(0, outputWidth) * 4 * MemoryLayout<Float>.stride
    }

    public static func fullRingByteCount(outputWidth: Int) -> Int {
        ringCapacityRows * ringRowByteStride(outputWidth: outputWidth)
    }

    /// Computes the exact active (potentially non-zero) modulo ring row range
    /// `(rowStart in 0..<1024, rowCount in 0...1024)` right after `completedTiles` tiles have been
    /// accumulated and `emittedRows` global rows have been finalized and cleared to zero.
    public static func computeActiveRingBand(
        workingHeight: Int,
        outputHeight: Int,
        scale: Int,
        tileColumns: Int,
        completedTiles: Int,
        emittedRows: Int
    ) -> (rowStart: Int, rowCount: Int)? {
        guard tileColumns > 0, completedTiles > 0, outputHeight > 0 else { return nil }
        let clampedScale = (scale == 1 || scale == 2) ? scale : 4
        let lqTileSize = TileGridPlanner.hrTileSize / clampedScale
        let lqStride = max(1, (lqTileSize * 3) / 4)
        let paddedH = max(workingHeight, lqTileSize)
        let ys = TileGridPlanner.tilePositions(length: paddedH, tileSize: lqTileSize, stride: lqStride)
        let lastTileRow = (completedTiles - 1) / tileColumns
        guard lastTileRow >= 0, lastTileRow < ys.count else { return nil }

        let hrY0 = ys[lastTileRow] * clampedScale
        let globalStart = max(0, min(emittedRows, outputHeight))
        let globalEnd = max(globalStart, min(hrY0 + ringCapacityRows, outputHeight))
        let count = min(ringCapacityRows, globalEnd - globalStart)
        let start = globalStart & (ringCapacityRows - 1)
        return (start, count)
    }

    /// Ensures the checkpoints directory exists and recursively excludes it from iCloud Backup (Guideline 2.23).
    @discardableResult
    public func ensureProtectedDirectory() throws -> BackupExclusionAuditResult {
        try FileManager.default.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
        return StorageProtectionPolicy.enforceRecursiveBackupExclusion(at: rootDirectory)
    }

    public func jobDirectory(for jobID: UUID) -> URL {
        rootDirectory.appendingPathComponent(jobID.uuidString, isDirectory: true)
    }

    public func manifestURL(for jobID: UUID) -> URL {
        jobDirectory(for: jobID).appendingPathComponent("checkpoint.json", isDirectory: false)
    }

    public func outputRowsURL(for jobID: UUID) -> URL {
        jobDirectory(for: jobID).appendingPathComponent("output.f32", isDirectory: false)
    }

    public func ringSlotURL(for jobID: UUID, filename: String) -> URL {
        jobDirectory(for: jobID).appendingPathComponent(filename, isDirectory: false)
    }

    /// Returns the currently active ring file URL for `jobID` (`ring.a`, `ring.b`, or legacy `ring.bin`).
    public func ringBufferURL(for jobID: UUID) -> URL {
        if let activeName = loadManifest(jobID: jobID)?.activeRingFilename, !activeName.isEmpty {
            return ringSlotURL(for: jobID, filename: activeName)
        }
        return ringSlotURL(for: jobID, filename: Self.legacyRingFilename)
    }

    private func nextAlternatingRingFilename(for manifest: TileCheckpointManifest) -> String {
        let current = manifest.activeRingFilename ?? loadManifest(jobID: manifest.jobID)?.activeRingFilename
        return (current == Self.ringSlotAFilename) ? Self.ringSlotBFilename : Self.ringSlotAFilename
    }

    /// Persists newly finalized RGB rows, writes the Hann ring (or active modulo band) into the
    /// inactive alternating `ring.a` / `ring.b` file, and commits `checkpoint.json` atomically LAST
    /// so a sudden termination can never corrupt the previously committed checkpoint.
    public func saveBoundary(
        manifest: TileCheckpointManifest,
        newlyEmittedStartRow: Int,
        newlyEmittedRowCount: Int,
        newlyEmittedRGBData: Data?,
        ringBufferData: Data?,
        activeRingRowStart: Int? = nil,
        activeRingRowCount: Int? = nil
    ) throws {
        _ = try saveBoundaryReturningManifest(
            manifest: manifest,
            newlyEmittedStartRow: newlyEmittedStartRow,
            newlyEmittedRowCount: newlyEmittedRowCount,
            newlyEmittedRGBData: newlyEmittedRGBData,
            ringBufferData: ringBufferData,
            activeRingRowStart: activeRingRowStart,
            activeRingRowCount: activeRingRowCount
        )
    }

    @discardableResult
    public func saveBoundaryReturningManifest(
        manifest: TileCheckpointManifest,
        newlyEmittedStartRow: Int,
        newlyEmittedRowCount: Int,
        newlyEmittedRGBData: Data?,
        ringBufferData: Data?,
        activeRingRowStart: Int? = nil,
        activeRingRowCount: Int? = nil
    ) throws -> TileCheckpointManifest {
        try unsafe withOptionalRawBytes(newlyEmittedRGBData) { rgbBuf in
            try unsafe withOptionalRawBytes(ringBufferData) { ringBuf in
                try unsafe saveBoundaryRaw(
                    manifest: manifest,
                    newlyEmittedStartRow: newlyEmittedStartRow,
                    newlyEmittedRowCount: newlyEmittedRowCount,
                    newlyEmittedRGB: rgbBuf,
                    fullRingBuffer: ringBuf,
                    activeRingRowStart: activeRingRowStart,
                    activeRingRowCount: activeRingRowCount
                )
            }
        }
    }

    /// Zero-copy raw-pointer boundary persistence directly from shared GPU/host memory
    /// (e.g. `bufRing.contents` and `outRGB` finalized rows) with zero intermediate `Data` copies.
    @unsafe
    @discardableResult
    public func saveBoundaryRaw(
        manifest: TileCheckpointManifest,
        newlyEmittedStartRow: Int,
        newlyEmittedRowCount: Int,
        newlyEmittedRGB: UnsafeRawBufferPointer?,
        fullRingBuffer: UnsafeRawBufferPointer?,
        activeRingRowStart: Int? = nil,
        activeRingRowCount: Int? = nil
    ) throws -> TileCheckpointManifest {
        let fm = FileManager.default
        let jobDir = jobDirectory(for: manifest.jobID)
        try fm.createDirectory(at: jobDir, withIntermediateDirectories: true)
        _ = try? StorageProtectionPolicy.excludeFromBackup(at: rootDirectory)
        _ = try? StorageProtectionPolicy.excludeFromBackup(at: jobDir)

        // 1. Append newly finalized FP32 RGB rows at their exact row offset via zero-copy POSIX pwrite
        if newlyEmittedRowCount > 0,
           let rgbBuf = unsafe newlyEmittedRGB,
           let base = rgbBuf.baseAddress,
           rgbBuf.count > 0 {
            let outURL = outputRowsURL(for: manifest.jobID)
            let rowByteStride = UInt64(manifest.outputWidth) * 3 * UInt64(MemoryLayout<Float>.stride)
            let byteOffset = UInt64(max(0, newlyEmittedStartRow)) * rowByteStride
            try unsafe Self.pwriteRaw(at: outURL, baseAddress: base, count: rgbBuf.count, offset: byteOffset)
            _ = try? StorageProtectionPolicy.excludeFromBackup(at: outURL)
        }

        // 2. Write the inactive alternating ring slot (ring.a / ring.b) without touching the active slot.
        //    When persisting a full-sized 1024-row Hann ring, store ONLY the active modulo row band.
        var updated = manifest
        if let ringBuf = unsafe fullRingBuffer {
            let nextRingName = nextAlternatingRingFilename(for: manifest)
            let nextRingURL = ringSlotURL(for: manifest.jobID, filename: nextRingName)
            let rowStride = Self.ringRowByteStride(outputWidth: manifest.outputWidth)
            let expectedFullBytes = Self.fullRingByteCount(outputWidth: manifest.outputWidth)

            var resolvedStart: Int? = nil
            var resolvedCount: Int? = nil
            if expectedFullBytes > 0, ringBuf.count == expectedFullBytes {
                if let explicitStart = activeRingRowStart, let explicitCount = activeRingRowCount {
                    let modMask = Self.ringCapacityRows - 1
                    resolvedStart = ((explicitStart % Self.ringCapacityRows) + Self.ringCapacityRows) & modMask
                    resolvedCount = min(Self.ringCapacityRows, max(0, explicitCount))
                } else if let computed = Self.computeActiveRingBand(
                    workingHeight: manifest.workingHeight,
                    outputHeight: manifest.outputHeight,
                    scale: manifest.scale,
                    tileColumns: manifest.tileColumns,
                    completedTiles: manifest.completedTiles,
                    emittedRows: manifest.emittedRows
                ) {
                    resolvedStart = computed.rowStart
                    resolvedCount = computed.rowCount
                }
            }

            try unsafe Self.writeRingSlotRaw(
                at: nextRingURL,
                ringBuffer: ringBuf,
                rowStride: rowStride,
                activeRowStart: resolvedStart,
                activeRowCount: resolvedCount
            )
            _ = try? StorageProtectionPolicy.excludeFromBackup(at: nextRingURL)

            updated.activeRingFilename = nextRingName
            updated.activeRingRowStart = resolvedStart
            updated.activeRingRowCount = resolvedCount
            updated.ringBufferBytes = UInt64(ringBuf.count)
        }

        // 3. Commit checkpoint.json atomically LAST so the manifest always references consistent rows + ring slot.
        updated.updatedAt = Date()
        let enc = JSONEncoder()
        enc.dateEncodingStrategy = .iso8601
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        let manifestData = try enc.encode(updated)
        let mURL = manifestURL(for: manifest.jobID)
        try manifestData.write(to: mURL, options: .atomic)
        _ = try? StorageProtectionPolicy.excludeFromBackup(at: mURL)
        return updated
    }

    public func loadManifest(jobID: UUID) -> TileCheckpointManifest? {
        let mURL = manifestURL(for: jobID)
        guard let data = try? Data(contentsOf: mURL) else { return nil }
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        return try? dec.decode(TileCheckpointManifest.self, from: data)
    }

    /// Lists all valid, incomplete resumable checkpoints sorted newest-first.
    public func listResumableCheckpoints() -> [TileCheckpointManifest] {
        let fm = FileManager.default
        guard let dirs = try? fm.contentsOfDirectory(
            at: rootDirectory,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        var manifests: [TileCheckpointManifest] = []
        for dir in dirs {
            let mURL = dir.appendingPathComponent("checkpoint.json", isDirectory: false)
            guard let data = try? Data(contentsOf: mURL),
                  let manifest = try? dec.decode(TileCheckpointManifest.self, from: data),
                  manifest.completedTiles > 0,
                  manifest.completedTiles < manifest.totalTiles,
                  fm.fileExists(atPath: manifest.inputPath) else {
                continue
            }
            manifests.append(manifest)
        }
        return manifests.sorted { $0.updatedAt > $1.updatedAt }
    }

    public func loadResumeState(for manifest: TileCheckpointManifest) throws -> TileResumeState {
        guard ModelCatalog.entry(id: manifest.modelTierID) != nil else {
            throw TileCheckpointError.unsupportedModel
        }
        let fm = FileManager.default
        let ringFilename = (manifest.activeRingFilename?.isEmpty == false)
            ? manifest.activeRingFilename!
            : Self.legacyRingFilename
        let ringURL = ringSlotURL(for: manifest.jobID, filename: ringFilename)

        let ringData: Data
        if let rowStart = manifest.activeRingRowStart, let rowCount = manifest.activeRingRowCount {
            guard rowStart >= 0, rowStart < Self.ringCapacityRows,
                  rowCount >= 0, rowCount <= Self.ringCapacityRows else {
                throw TileCheckpointError.corruptedCheckpoint(
                    "Invalid active ring band [\(rowStart), count=\(rowCount)) for checkpoint \(manifest.jobID)."
                )
            }
            let rowStride = Self.ringRowByteStride(outputWidth: manifest.outputWidth)
            let fullBytes = Self.fullRingByteCount(outputWidth: manifest.outputWidth)
            guard rowStride > 0, fullBytes > 0 else {
                throw TileCheckpointError.corruptedCheckpoint("Invalid output width \(manifest.outputWidth) for active-band ring.")
            }
            if manifest.ringBufferBytes > 0 && manifest.ringBufferBytes != UInt64(fullBytes) {
                throw TileCheckpointError.corruptedCheckpoint(
                    "Manifest ringBufferBytes \(manifest.ringBufferBytes) != expected \(fullBytes)."
                )
            }

            let expectedBandBytes = rowCount * rowStride
            var fullRing = Data(count: fullBytes) // Zero-initialized so cleared/inactive rows are bit-exact 0.0f
            if expectedBandBytes > 0 {
                guard fm.fileExists(atPath: ringURL.path) else {
                    throw TileCheckpointError.corruptedCheckpoint("Missing \(ringFilename) for checkpoint \(manifest.jobID).")
                }
                let bandData = try Data(contentsOf: ringURL)
                guard bandData.count == expectedBandBytes else {
                    throw TileCheckpointError.corruptedCheckpoint(
                        "\(ringFilename) active-band length \(bandData.count) != expected \(expectedBandBytes)."
                    )
                }

                let firstRows = min(rowCount, Self.ringCapacityRows - rowStart)
                let secondRows = rowCount - firstRows
                let firstBytes = firstRows * rowStride
                let secondBytes = secondRows * rowStride
                let firstDstOffset = rowStart * rowStride

                unsafe bandData.withUnsafeBytes { srcRaw in
                    unsafe fullRing.withUnsafeMutableBytes { dstRaw in
                        guard let srcBase = srcRaw.baseAddress,
                              let dstBase = dstRaw.baseAddress else { return }
                        if firstBytes > 0 {
                            _ = unsafe memcpy(dstBase.advanced(by: firstDstOffset), srcBase, firstBytes)
                        }
                        if secondBytes > 0 {
                            _ = unsafe memcpy(dstBase, srcBase.advanced(by: firstBytes), secondBytes)
                        }
                    }
                }
            }
            ringData = fullRing
        } else {
            // Backward-compatible legacy full-ring load (ring.bin or full-size ring.a / ring.b)
            guard fm.fileExists(atPath: ringURL.path) else {
                throw TileCheckpointError.corruptedCheckpoint("Missing \(ringFilename) for checkpoint \(manifest.jobID).")
            }
            let rawRing = try Data(contentsOf: ringURL)
            if manifest.ringBufferBytes > 0 && UInt64(rawRing.count) != manifest.ringBufferBytes {
                throw TileCheckpointError.corruptedCheckpoint(
                    "\(ringFilename) length \(rawRing.count) != expected \(manifest.ringBufferBytes)."
                )
            }
            ringData = rawRing
        }

        let expectedEmittedBytes = manifest.emittedRows * manifest.outputWidth * 3 * MemoryLayout<Float>.stride
        let emittedData: Data
        if expectedEmittedBytes > 0 {
            let outURL = outputRowsURL(for: manifest.jobID)
            guard fm.fileExists(atPath: outURL.path) else {
                throw TileCheckpointError.corruptedCheckpoint("Missing output.f32 for checkpoint \(manifest.jobID).")
            }
            let raw = try Data(contentsOf: outURL)
            guard raw.count >= expectedEmittedBytes else {
                throw TileCheckpointError.corruptedCheckpoint("output.f32 truncated (\(raw.count) < \(expectedEmittedBytes) bytes).")
            }
            emittedData = raw.count == expectedEmittedBytes ? raw : raw.prefix(expectedEmittedBytes)
        } else {
            emittedData = Data()
        }

        return TileResumeState(
            completedTiles: manifest.completedTiles,
            emittedRows: manifest.emittedRows,
            emittedRGBData: emittedData,
            ringBufferData: ringData
        )
    }

    public func removeCheckpoint(jobID: UUID) {
        let dir = jobDirectory(for: jobID)
        try? FileManager.default.removeItem(at: dir)
    }

    public func pruneStaleCheckpoints(olderThanDays days: Int = 7) {
        let fm = FileManager.default
        guard let dirs = try? fm.contentsOfDirectory(
            at: rootDirectory,
            includingPropertiesForKeys: [.contentModificationDateKey],
            options: [.skipsHiddenFiles]
        ) else {
            return
        }
        let cutoff = Date().addingTimeInterval(-Double(max(1, days)) * 86_400.0)
        for dir in dirs {
            let mURL = dir.appendingPathComponent("checkpoint.json", isDirectory: false)
            if let data = try? Data(contentsOf: mURL) {
                let dec = JSONDecoder()
                dec.dateDecodingStrategy = .iso8601
                if let m = try? dec.decode(TileCheckpointManifest.self, from: data), m.updatedAt >= cutoff {
                    continue
                }
            } else if let mod = try? dir.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate,
                      mod >= cutoff {
                continue
            }
            try? fm.removeItem(at: dir)
        }
    }

    private func withOptionalRawBytes<R>(
        _ data: Data?,
        _ body: (UnsafeRawBufferPointer?) throws -> R
    ) rethrows -> R {
        guard let data else {
            return try body(nil)
        }
        return try unsafe data.withUnsafeBytes { rawBuf in
            try unsafe body(rawBuf)
        }
    }

    @unsafe
    private static func writeRingSlotRaw(
        at url: URL,
        ringBuffer: UnsafeRawBufferPointer,
        rowStride: Int,
        activeRowStart: Int?,
        activeRowCount: Int?
    ) throws {
        let fd = url.path.withCString { cPath in
            unsafe Darwin.open(cPath, O_WRONLY | O_CREAT | O_TRUNC, S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH)
        }
        guard fd >= 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        defer { _ = Darwin.close(fd) }

        if let start = activeRowStart, let count = activeRowCount {
            guard count > 0, let base = ringBuffer.baseAddress else {
                return // Truncated cleanly to 0 bytes
            }
            let firstRows = min(count, ringCapacityRows - start)
            let secondRows = count - firstRows
            let firstBytes = firstRows * rowStride
            let secondBytes = secondRows * rowStride
            if firstBytes > 0 {
                try unsafe pwriteAll(
                    fd: fd,
                    baseAddress: base.advanced(by: start * rowStride),
                    count: firstBytes,
                    offset: 0
                )
            }
            if secondBytes > 0 {
                try unsafe pwriteAll(
                    fd: fd,
                    baseAddress: base,
                    count: secondBytes,
                    offset: UInt64(firstBytes)
                )
            }
        } else if let base = ringBuffer.baseAddress, ringBuffer.count > 0 {
            try unsafe pwriteAll(fd: fd, baseAddress: base, count: ringBuffer.count, offset: 0)
        }
    }

    @unsafe
    private static func pwriteRaw(
        at url: URL,
        baseAddress: UnsafeRawPointer,
        count: Int,
        offset: UInt64
    ) throws {
        let fd = url.path.withCString { cPath in
            unsafe Darwin.open(cPath, O_RDWR | O_CREAT, S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH)
        }
        guard fd >= 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        defer { _ = Darwin.close(fd) }
        try unsafe pwriteAll(fd: fd, baseAddress: baseAddress, count: count, offset: offset)
    }

    @unsafe
    private static func pwriteAll(
        fd: Int32,
        baseAddress: UnsafeRawPointer,
        count: Int,
        offset: UInt64
    ) throws {
        var remaining = count
        var written = 0
        while remaining > 0 {
            let ptr = unsafe baseAddress.advanced(by: written)
            let res = unsafe Darwin.pwrite(fd, ptr, remaining, off_t(offset) + off_t(written))
            if res < 0 {
                if errno == EINTR { continue }
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            written += res
            remaining -= res
        }
    }
}

/// Sendable raw pointer span carrier for zero-copy async checkpoint writes.
/// Lifetime safety is enforced by the caller draining `AsyncCheckpointWriter` before mutating or freeing the buffers.
private struct SendableRawSpan: @unchecked Sendable {
    let isPresent: Bool
    let address: UInt
    let count: Int

    @unsafe
    init(_ buffer: UnsafeRawBufferPointer?) {
        if let buffer = unsafe buffer {
            self.isPresent = true
            self.address = unsafe buffer.baseAddress.map { UInt(bitPattern: $0) } ?? 0
            self.count = buffer.count
        } else {
            self.isPresent = false
            self.address = 0
            self.count = 0
        }
    }

    @unsafe
    var bufferPointer: UnsafeRawBufferPointer? {
        guard isPresent else { return nil }
        let ptr = (address != 0) ? unsafe UnsafeRawPointer(bitPattern: address) : nil
        return unsafe UnsafeRawBufferPointer(start: ptr, count: count)
    }
}

/// Serial `.utility`-QoS asynchronous checkpoint writer supporting zero-copy raw-pointer writes,
/// strict FIFO ordering across alternating `ring.a` / `ring.b` files, and bounded `drain()`
/// compatible with iOS 27 `BGContinuedProcessingTask` expiration handlers (`<= 1.5 s`).
public final class AsyncCheckpointWriter: @unchecked Sendable {
    private struct State: Sendable {
        var lastSavedManifest: TileCheckpointManifest? = nil
        var lastActiveRingFilenameByJob: [UUID: String] = [:]
        var lastErrorDescription: String? = nil
        var completedWriteCount: Int = 0
        var pendingWriteCount: Int = 0
    }

    public let store: UpcelloTileCheckpointStore
    private let ioQueue: DispatchQueue
    private let inFlightGroup = DispatchGroup()
    private let state = OSAllocatedUnfairLock<State>(initialState: State())

    public init(
        store: UpcelloTileCheckpointStore = .shared,
        qos: DispatchQoS = .utility
    ) {
        self.store = store
        self.ioQueue = DispatchQueue(
            label: "com.patricedery.upcello.checkpoint.io.\(UUID().uuidString)",
            qos: qos
        )
    }

    public var lastSavedManifest: TileCheckpointManifest? {
        state.withLock { $0.lastSavedManifest }
    }

    public var lastErrorDescription: String? {
        state.withLock { $0.lastErrorDescription }
    }

    public var completedWriteCount: Int {
        state.withLock { $0.completedWriteCount }
    }

    private func manifestWithTrackedRingSlot(_ manifest: TileCheckpointManifest) -> TileCheckpointManifest {
        var out = manifest
        if let tracked = state.withLock({ $0.lastActiveRingFilenameByJob[manifest.jobID] }) {
            out.activeRingFilename = tracked
        }
        return out
    }

    private func recordResult(_ result: Result<TileCheckpointManifest, Error>) {
        state.withLock { st in
            switch result {
            case .success(let saved):
                st.lastSavedManifest = saved
                if let ringFile = saved.activeRingFilename {
                    st.lastActiveRingFilenameByJob[saved.jobID] = ringFile
                }
                st.lastErrorDescription = nil
                st.completedWriteCount += 1
            case .failure(let error):
                st.lastErrorDescription = error.localizedDescription
            }
        }
    }

    /// Executes a zero-copy raw-pointer boundary write synchronously on the serial I/O queue,
    /// guaranteeing strict FIFO ordering after any previously enqueued async writes.
    @unsafe
    @discardableResult
    public func writeBoundarySync(
        manifest: TileCheckpointManifest,
        newlyEmittedStartRow: Int,
        newlyEmittedRowCount: Int,
        newlyEmittedRGB: UnsafeRawBufferPointer?,
        fullRingBuffer: UnsafeRawBufferPointer?,
        activeRingRowStart: Int? = nil,
        activeRingRowCount: Int? = nil
    ) throws -> TileCheckpointManifest {
        let rgbSpan = unsafe SendableRawSpan(newlyEmittedRGB)
        let ringSpan = unsafe SendableRawSpan(fullRingBuffer)
        let result: Result<TileCheckpointManifest, Error> = ioQueue.sync {
            do {
                let prepared = manifestWithTrackedRingSlot(manifest)
                let saved = try unsafe store.saveBoundaryRaw(
                    manifest: prepared,
                    newlyEmittedStartRow: newlyEmittedStartRow,
                    newlyEmittedRowCount: newlyEmittedRowCount,
                    newlyEmittedRGB: rgbSpan.bufferPointer,
                    fullRingBuffer: ringSpan.bufferPointer,
                    activeRingRowStart: activeRingRowStart,
                    activeRingRowCount: activeRingRowCount
                )
                recordResult(.success(saved))
                return .success(saved)
            } catch {
                recordResult(.failure(error))
                return .failure(error)
            }
        }
        return try result.get()
    }

    /// Executes a `Data`-backed boundary write synchronously on the serial I/O queue.
    @discardableResult
    public func writeBoundarySync(
        manifest: TileCheckpointManifest,
        newlyEmittedStartRow: Int,
        newlyEmittedRowCount: Int,
        newlyEmittedRGBData: Data?,
        ringBufferData: Data?,
        activeRingRowStart: Int? = nil,
        activeRingRowCount: Int? = nil
    ) throws -> TileCheckpointManifest {
        let result: Result<TileCheckpointManifest, Error> = ioQueue.sync {
            do {
                let prepared = manifestWithTrackedRingSlot(manifest)
                let saved = try store.saveBoundaryReturningManifest(
                    manifest: prepared,
                    newlyEmittedStartRow: newlyEmittedStartRow,
                    newlyEmittedRowCount: newlyEmittedRowCount,
                    newlyEmittedRGBData: newlyEmittedRGBData,
                    ringBufferData: ringBufferData,
                    activeRingRowStart: activeRingRowStart,
                    activeRingRowCount: activeRingRowCount
                )
                recordResult(.success(saved))
                return .success(saved)
            } catch {
                recordResult(.failure(error))
                return .failure(error)
            }
        }
        return try result.get()
    }

    /// Enqueues a zero-copy raw-pointer boundary write on the serial utility I/O queue.
    /// The caller MUST ensure the pointed-to memory stays valid and unmodified until `drainSync()` or `drain()` completes.
    @unsafe
    public func enqueueBoundaryWrite(
        manifest: TileCheckpointManifest,
        newlyEmittedStartRow: Int,
        newlyEmittedRowCount: Int,
        newlyEmittedRGB: UnsafeRawBufferPointer?,
        fullRingBuffer: UnsafeRawBufferPointer?,
        activeRingRowStart: Int? = nil,
        activeRingRowCount: Int? = nil,
        onComplete: (@Sendable (Result<TileCheckpointManifest, Error>) -> Void)? = nil
    ) {
        let rgbSpan = unsafe SendableRawSpan(newlyEmittedRGB)
        let ringSpan = unsafe SendableRawSpan(fullRingBuffer)
        state.withLock { $0.pendingWriteCount += 1 }
        inFlightGroup.enter()
        ioQueue.async { [self] in
            defer {
                state.withLock { $0.pendingWriteCount -= 1 }
                inFlightGroup.leave()
            }
            let result: Result<TileCheckpointManifest, Error>
            do {
                let prepared = manifestWithTrackedRingSlot(manifest)
                let saved = try unsafe store.saveBoundaryRaw(
                    manifest: prepared,
                    newlyEmittedStartRow: newlyEmittedStartRow,
                    newlyEmittedRowCount: newlyEmittedRowCount,
                    newlyEmittedRGB: rgbSpan.bufferPointer,
                    fullRingBuffer: ringSpan.bufferPointer,
                    activeRingRowStart: activeRingRowStart,
                    activeRingRowCount: activeRingRowCount
                )
                result = .success(saved)
            } catch {
                result = .failure(error)
            }
            recordResult(result)
            onComplete?(result)
        }
    }

    /// Enqueues a `Data`-backed boundary write on the serial utility I/O queue.
    public func enqueueBoundaryWrite(
        manifest: TileCheckpointManifest,
        newlyEmittedStartRow: Int,
        newlyEmittedRowCount: Int,
        newlyEmittedRGBData: Data?,
        ringBufferData: Data?,
        activeRingRowStart: Int? = nil,
        activeRingRowCount: Int? = nil,
        onComplete: (@Sendable (Result<TileCheckpointManifest, Error>) -> Void)? = nil
    ) {
        state.withLock { $0.pendingWriteCount += 1 }
        inFlightGroup.enter()
        ioQueue.async { [self] in
            defer {
                state.withLock { $0.pendingWriteCount -= 1 }
                inFlightGroup.leave()
            }
            let result: Result<TileCheckpointManifest, Error>
            do {
                let prepared = manifestWithTrackedRingSlot(manifest)
                let saved = try store.saveBoundaryReturningManifest(
                    manifest: prepared,
                    newlyEmittedStartRow: newlyEmittedStartRow,
                    newlyEmittedRowCount: newlyEmittedRowCount,
                    newlyEmittedRGBData: newlyEmittedRGBData,
                    ringBufferData: ringBufferData,
                    activeRingRowStart: activeRingRowStart,
                    activeRingRowCount: activeRingRowCount
                )
                result = .success(saved)
            } catch {
                result = .failure(error)
            }
            recordResult(result)
            onComplete?(result)
        }
    }

    /// Blocks the calling thread until all previously enqueued writes complete (or optional timeout expires).
    /// Safe to invoke from synchronous C/Metal callbacks (e.g. before Tile N+1 mutates `bufRing`).
    @discardableResult
    public func drainSync(timeoutSeconds: Double? = nil) -> Bool {
        if state.withLock({ $0.pendingWriteCount == 0 }) {
            return true
        }
        // Waiting on an item at the tail of the serial queue raises every write ahead of it to this thread's
        // QoS. A dispatch group cannot do that, so the wait would leave them at utility priority.
        let tail = DispatchWorkItem {}
        ioQueue.async(execute: tail)
        guard let timeoutSeconds else {
            tail.wait()
            return true
        }
        return tail.wait(timeout: .now() + max(0.0, timeoutSeconds)) == .success
    }

    /// Non-blocking async drain that awaits all previously enqueued checkpoint writes (with optional
    /// bounded timeout, e.g. `1.5` s for iOS `BGContinuedProcessingTask` expiration handlers).
    /// Returns `true` if all in-flight writes finished before the deadline.
    @discardableResult
    public func drain(timeoutSeconds: Double? = nil) async -> Bool {
        if state.withLock({ $0.pendingWriteCount == 0 }) {
            return true
        }
        return await withCheckedContinuation { cont in
            let gate = OSAllocatedUnfairLock<CheckedContinuation<Bool, Never>?>(initialState: cont)
            let resumeOnce: @Sendable (Bool) -> Void = { drained in
                let pending = gate.withLock { slot -> CheckedContinuation<Bool, Never>? in
                    let c = slot
                    slot = nil
                    return c
                }
                pending?.resume(returning: drained)
            }
            if let timeoutSeconds {
                let clamped = max(0.0, timeoutSeconds)
                DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + clamped) {
                    resumeOnce(false)
                }
            }
            inFlightGroup.notify(queue: DispatchQueue.global(qos: .userInitiated)) {
                resumeOnce(true)
            }
        }
    }
}
