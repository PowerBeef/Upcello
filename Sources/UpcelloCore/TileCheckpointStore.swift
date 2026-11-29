import Darwin
import Foundation
import UpcelloEngine
import UpcelloPolicies

/// Serializable manifest for an in-progress multi-tile upscale checkpoint on disk.
/// Stored alongside `output.f32` (finalized RGB rows) and `ring.bin` (<= 128 MiB Hann accumulator)
/// under a `Guideline 2.23` backup-excluded directory so thermal auto-pauses, background task
/// expirations, or sudden app restarts resume bit-exactly from the last completed tile.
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
        updatedAt: Date = Date()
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
    }
}

public enum TileCheckpointError: Error, LocalizedError, Sendable {
    case checkpointNotFound(UUID)
    case corruptedCheckpoint(String)

    public var errorDescription: String? {
        switch self {
        case .checkpointNotFound(let id):
            "Upscale checkpoint \(id.uuidString) could not be found."
        case .corruptedCheckpoint(let reason):
            "Upscale checkpoint data is incomplete or corrupted: \(reason)"
        }
    }
}

/// Thread-safe, atomic, iCloud-backup-excluded per-tile checkpoint persistence for multi-tile upscales.
public final class UpcelloTileCheckpointStore: Sendable {
    public static let shared = UpcelloTileCheckpointStore()

    public let rootDirectory: URL

    public init(rootDirectory: URL? = nil) {
        self.rootDirectory = rootDirectory ?? Self.defaultCheckpointsDirectory()
    }

    public static func defaultCheckpointsDirectory() -> URL {
        UpcelloAppGroup.checkpointsDirectory()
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

    public func ringBufferURL(for jobID: UUID) -> URL {
        jobDirectory(for: jobID).appendingPathComponent("ring.bin", isDirectory: false)
    }

    /// Persists newly finalized RGB rows, atomically swaps the Hann ring snapshot, and commits
    /// `checkpoint.json` last so a sudden termination can never leave a torn manifest referencing
    /// un-flushed pixel or ring data.
    public func saveBoundary(
        manifest: TileCheckpointManifest,
        newlyEmittedStartRow: Int,
        newlyEmittedRowCount: Int,
        newlyEmittedRGBData: Data?,
        ringBufferData: Data?
    ) throws {
        let fm = FileManager.default
        let jobDir = jobDirectory(for: manifest.jobID)
        try fm.createDirectory(at: jobDir, withIntermediateDirectories: true)
        _ = try? StorageProtectionPolicy.excludeFromBackup(at: rootDirectory)
        _ = try? StorageProtectionPolicy.excludeFromBackup(at: jobDir)

        // 1. Append newly finalized FP32 RGB rows at their exact row offset via POSIX pwrite
        if newlyEmittedRowCount > 0, let rgbData = newlyEmittedRGBData, !rgbData.isEmpty {
            let outURL = outputRowsURL(for: manifest.jobID)
            let rowByteStride = UInt64(manifest.outputWidth) * 3 * UInt64(MemoryLayout<Float>.stride)
            let byteOffset = UInt64(max(0, newlyEmittedStartRow)) * rowByteStride
            try Self.pwriteFile(at: outURL, data: rgbData, offset: byteOffset)
            _ = try? StorageProtectionPolicy.excludeFromBackup(at: outURL)
        }

        // 2. Atomically replace ring.bin (<= 128 MiB at 8K)
        if let ringData = ringBufferData, !ringData.isEmpty {
            let ringURL = ringBufferURL(for: manifest.jobID)
            try ringData.write(to: ringURL, options: .atomic)
            _ = try? StorageProtectionPolicy.excludeFromBackup(at: ringURL)
        }

        // 3. Commit checkpoint.json LAST so manifest always matches on-disk rows + ring
        var updated = manifest
        updated.updatedAt = Date()
        let enc = JSONEncoder()
        enc.dateEncodingStrategy = .iso8601
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        let manifestData = try enc.encode(updated)
        let mURL = manifestURL(for: manifest.jobID)
        try manifestData.write(to: mURL, options: .atomic)
        _ = try? StorageProtectionPolicy.excludeFromBackup(at: mURL)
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
        let fm = FileManager.default
        let ringURL = ringBufferURL(for: manifest.jobID)
        guard fm.fileExists(atPath: ringURL.path) else {
            throw TileCheckpointError.corruptedCheckpoint("Missing ring.bin for checkpoint \(manifest.jobID).")
        }
        let ringData = try Data(contentsOf: ringURL)
        if manifest.ringBufferBytes > 0 && UInt64(ringData.count) != manifest.ringBufferBytes {
            throw TileCheckpointError.corruptedCheckpoint("ring.bin length \(ringData.count) != expected \(manifest.ringBufferBytes).")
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

    private static func pwriteFile(at url: URL, data: Data, offset: UInt64) throws {
        let fd = url.path.withCString { cPath in
            unsafe Darwin.open(cPath, O_RDWR | O_CREAT, S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH)
        }
        guard fd >= 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        defer { _ = Darwin.close(fd) }

        try unsafe data.withUnsafeBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return }
            var remaining = rawBuf.count
            var written = 0
            while remaining > 0 {
                let ptr = unsafe base.advanced(by: written)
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
}
