import CryptoKit
import Foundation
import UpcelloEngine
import UpcelloPolicies

public enum ModelInstallState: Codable, Equatable, Sendable {
    case notInstalled
    case partial(downloadedBytes: UInt64, totalBytes: UInt64)
    case installed(bytes: UInt64, verifiedSHA256: Bool)
}

public struct InstalledModelStatus: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let entry: ModelCatalogEntry
    public let localPath: String
    public let state: ModelInstallState
    public let excludedFromBackup: Bool
}

public struct ModelDownloadProgress: Codable, Equatable, Sendable {
    public let modelID: String
    public let bytesDownloaded: UInt64
    public let totalBytes: UInt64
    public let fractionCompleted: Double
    public let bytesPerSecond: Double
    public let phase: String // "downloading" | "verifying" | "installed"
}

public enum ModelStoreError: Error, LocalizedError, Sendable {
    case unknownModelID(String)
    case admissionDenied(DownloadAdmissionDecision)
    case httpError(Int, URL)
    case sizeMismatch(expected: UInt64, actual: UInt64)
    case checksumMismatch(expected: String, actual: String)
    case modelNotInstalled(String)

    public var errorDescription: String? {
        switch self {
        case .unknownModelID(let id):
            "Unknown Upcello model tier '\(id)'. Valid tiers: compact, studio, reference."
        case .admissionDenied(let decision):
            switch decision {
            case .admitted:
                "Download admitted."
            case .insufficientStorage(let req, let avail, let shortfall):
                "Insufficient storage: requires \(ByteCountFormatter.string(fromByteCount: Int64(req), countStyle: .file)), only \(ByteCountFormatter.string(fromByteCount: Int64(avail), countStyle: .file)) available (need \(ByteCountFormatter.string(fromByteCount: Int64(shortfall), countStyle: .file)) more)."
            case .blockedLowDataMode:
                "Download paused because Low Data Mode is enabled."
            case .requiresExpensiveNetworkConsent(let bytes):
                "Downloading \(ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file)) over cellular or metered network requires explicit user confirmation."
            }
        case .httpError(let status, let url):
            "HTTP \(status) while downloading \(url.absoluteString)."
        case .sizeMismatch(let expected, let actual):
            "Downloaded model size mismatch (expected \(expected) bytes, got \(actual) bytes)."
        case .checksumMismatch(let expected, let actual):
            "SHA-256 verification failed (expected \(expected.prefix(16))..., got \(actual.prefix(16))...)."
        case .modelNotInstalled(let id):
            "Model '\(id)' is not installed. Run 'upcello models install \(id)' or pass --model <path.upcello>."
        }
    }
}

/// Manages `.upcello` (`UPCM` v1) model storage, resumable `.partial` downloads,
/// streaming SHA-256 verification, and App Store Guideline 2.23 backup exclusion.
public actor ModelStore {
    public static let shared = ModelStore()

    public let modelsDirectory: URL

    public init(modelsDirectory: URL? = nil) {
        self.modelsDirectory = modelsDirectory ?? Self.defaultModelsDirectory()
    }

    public static func defaultModelsDirectory() -> URL {
        let fm = FileManager.default
        #if os(iOS)
        if let group = fm.containerURL(forSecurityApplicationGroupIdentifier: "group.com.patricedery.upcello") {
            return group.appendingPathComponent("Models", isDirectory: true)
        }
        #endif
        let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        return appSupport
            .appendingPathComponent("Upcello", isDirectory: true)
            .appendingPathComponent("Models", isDirectory: true)
    }

    /// Ensures the models directory exists and recursively enforces `isExcludedFromBackup = true` (Guideline 2.23).
    @discardableResult
    public func ensureProtectedDirectory() throws -> BackupExclusionAuditResult {
        try FileManager.default.createDirectory(at: modelsDirectory, withIntermediateDirectories: true)
        return StorageProtectionPolicy.enforceRecursiveBackupExclusion(at: modelsDirectory)
    }

    public func fileURL(for entry: ModelCatalogEntry) -> URL {
        modelsDirectory.appendingPathComponent(entry.filename, isDirectory: false)
    }

    public func partialURL(for entry: ModelCatalogEntry) -> URL {
        modelsDirectory.appendingPathComponent("\(entry.filename).partial", isDirectory: false)
    }

    /// Resolves either an explicit filesystem path, a tier/catalog ID installed in `ModelStore`,
    /// or a workspace-local `Models/packed/<filename>` checkout when running from a source tree.
    public func resolveModelURL(specifier: String?, fallbackTier: ComputeTier = .studio) throws -> URL {
        let fm = FileManager.default
        if let spec = specifier, !spec.isEmpty {
            let direct = URL(fileURLWithPath: (spec as NSString).expandingTildeInPath)
            if fm.fileExists(atPath: direct.path) {
                return direct
            }
            if let entry = ModelCatalog.entry(id: spec) {
                let installed = fileURL(for: entry)
                if fm.fileExists(atPath: installed.path) {
                    return installed
                }
                let localPacked = URL(fileURLWithPath: fm.currentDirectoryPath)
                    .appendingPathComponent("Models/packed/\(entry.filename)")
                if fm.fileExists(atPath: localPacked.path) {
                    return localPacked
                }
                throw ModelStoreError.modelNotInstalled(entry.id)
            }
            throw ModelStoreError.unknownModelID(spec)
        }

        // Auto-select default installed model (preferred fallbackTier first, then any installed tier)
        let preferred = ModelCatalog.entry(for: fallbackTier)
        let ordered = [preferred] + ModelCatalog.entries.filter { $0.id != preferred.id }
        for entry in ordered {
            let installed = fileURL(for: entry)
            if fm.fileExists(atPath: installed.path) {
                return installed
            }
            let localPacked = URL(fileURLWithPath: fm.currentDirectoryPath)
                .appendingPathComponent("Models/packed/\(entry.filename)")
            if fm.fileExists(atPath: localPacked.path) {
                return localPacked
            }
        }
        throw ModelStoreError.modelNotInstalled(preferred.id)
    }

    public func listStatuses(verifyChecksums: Bool = false) -> [InstalledModelStatus] {
        _ = try? ensureProtectedDirectory()
        let fm = FileManager.default
        return ModelCatalog.entries.map { entry in
            let url = fileURL(for: entry)
            let partial = partialURL(for: entry)
            if fm.fileExists(atPath: url.path),
               let attrs = try? fm.attributesOfItem(atPath: url.path),
               let size = attrs[.size] as? UInt64 {
                var verified = false
                if verifyChecksums && size == entry.approximateBytes {
                    verified = (try? Self.streamingSHA256(of: url)) == entry.sha256
                }
                return InstalledModelStatus(
                    id: entry.id,
                    entry: entry,
                    localPath: url.path,
                    state: .installed(bytes: size, verifiedSHA256: verified),
                    excludedFromBackup: StorageProtectionPolicy.isExcludedFromBackup(at: url)
                )
            }
            if fm.fileExists(atPath: partial.path),
               let attrs = try? fm.attributesOfItem(atPath: partial.path),
               let pSize = attrs[.size] as? UInt64 {
                return InstalledModelStatus(
                    id: entry.id,
                    entry: entry,
                    localPath: url.path,
                    state: .partial(downloadedBytes: pSize, totalBytes: entry.approximateBytes),
                    excludedFromBackup: StorageProtectionPolicy.isExcludedFromBackup(at: partial)
                )
            }
            return InstalledModelStatus(
                id: entry.id,
                entry: entry,
                localPath: url.path,
                state: .notInstalled,
                excludedFromBackup: StorageProtectionPolicy.isExcludedFromBackup(at: modelsDirectory)
            )
        }
    }

    /// Streams SHA-256 in 4 MiB chunks so verifying an 8.13 GB Reference container uses `< 8 MiB` RAM.
    public static func streamingSHA256(of url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        let chunkSize = 4 * 1_048_576
        while true {
            let chunk = try handle.read(upToCount: chunkSize) ?? Data()
            if chunk.isEmpty { break }
            hasher.update(data: chunk)
        }
        let hexTable: [Character] = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "a", "b", "c", "d", "e", "f"]
        var out = String()
        out.reserveCapacity(64)
        for byte in hasher.finalize() {
            out.append(hexTable[Int(byte >> 4)])
            out.append(hexTable[Int(byte & 0x0F)])
        }
        return out
    }

    public func verifyInstalledModel(id: String) throws -> (url: URL, bytes: UInt64, sha256: String) {
        guard let entry = ModelCatalog.entry(id: id) else {
            throw ModelStoreError.unknownModelID(id)
        }
        let url = fileURL(for: entry)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw ModelStoreError.modelNotInstalled(entry.id)
        }
        let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
        let bytes = (attrs[.size] as? UInt64) ?? 0
        guard bytes == entry.approximateBytes else {
            throw ModelStoreError.sizeMismatch(expected: entry.approximateBytes, actual: bytes)
        }
        let digest = try Self.streamingSHA256(of: url)
        guard digest == entry.sha256 else {
            throw ModelStoreError.checksumMismatch(expected: entry.sha256, actual: digest)
        }
        _ = try? StorageProtectionPolicy.excludeFromBackup(at: url)
        return (url, bytes, digest)
    }

    /// Resumable download into `.partial` with `Range` header support, admission checks,
    /// streaming SHA-256 verification, atomic move, and Guideline 2.23 backup exclusion.
    public func installModel(
        id: String,
        allowExpensiveNetwork: Bool = false,
        isExpensiveNetwork: Bool = false,
        isConstrainedNetwork: Bool = false,
        onProgress: (@Sendable (ModelDownloadProgress) -> Void)? = nil
    ) async throws -> URL {
        guard let entry = ModelCatalog.entry(id: id) else {
            throw ModelStoreError.unknownModelID(id)
        }
        _ = try ensureProtectedDirectory()

        let finalURL = fileURL(for: entry)
        let tempURL = partialURL(for: entry)
        let fm = FileManager.default

        // Fast path: already installed and verified
        if fm.fileExists(atPath: finalURL.path),
           let attrs = try? fm.attributesOfItem(atPath: finalURL.path),
           (attrs[.size] as? UInt64) == entry.approximateBytes {
            onProgress?(ModelDownloadProgress(
                modelID: entry.id,
                bytesDownloaded: entry.approximateBytes,
                totalBytes: entry.approximateBytes,
                fractionCompleted: 1.0,
                bytesPerSecond: 0,
                phase: "verifying"
            ))
            let digest = try Self.streamingSHA256(of: finalURL)
            if digest == entry.sha256 {
                _ = try? StorageProtectionPolicy.excludeFromBackup(at: finalURL)
                onProgress?(ModelDownloadProgress(
                    modelID: entry.id,
                    bytesDownloaded: entry.approximateBytes,
                    totalBytes: entry.approximateBytes,
                    fractionCompleted: 1.0,
                    bytesPerSecond: 0,
                    phase: "installed"
                ))
                return finalURL
            }
            try? fm.removeItem(at: finalURL)
        }

        // Check existing partial byte offset for seamless HTTP Range resume
        var existingBytes: UInt64 = 0
        if fm.fileExists(atPath: tempURL.path),
           let attrs = try? fm.attributesOfItem(atPath: tempURL.path),
           let pSize = attrs[.size] as? UInt64 {
            if pSize < entry.approximateBytes {
                existingBytes = pSize
            } else if pSize > entry.approximateBytes {
                try? fm.removeItem(at: tempURL)
            } else {
                existingBytes = pSize
            }
        }

        let remainingBytes = entry.approximateBytes > existingBytes ? (entry.approximateBytes - existingBytes) : 0
        let availableBytes = StorageProtectionPolicy.availableStorageBytes(at: modelsDirectory)
        let decision = DownloadAdmissionPolicy.evaluate(
            DownloadAdmissionRequest(
                modelID: entry.id,
                downloadBytes: remainingBytes,
                availableVolumeBytes: availableBytes,
                isExpensiveNetwork: isExpensiveNetwork,
                isConstrainedNetwork: isConstrainedNetwork,
                userConfirmedExpensiveNetwork: allowExpensiveNetwork
            )
        )
        guard decision.isAdmitted else {
            throw ModelStoreError.admissionDenied(decision)
        }

        if remainingBytes > 0 {
            var request = URLRequest(url: entry.downloadURL)
            request.httpMethod = "GET"
            if existingBytes > 0 {
                request.setValue("bytes=\(existingBytes)-", forHTTPHeaderField: "Range")
            }

            let config = URLSessionConfiguration.default
            config.waitsForConnectivity = true
            let session = URLSession(configuration: config)
            defer { session.invalidateAndCancel() }

            let (asyncBytes, response) = try await session.bytes(for: request)
            guard let http = response as? HTTPURLResponse else {
                throw ModelStoreError.httpError(-1, entry.downloadURL)
            }
            guard http.statusCode == 200 || http.statusCode == 206 else {
                throw ModelStoreError.httpError(http.statusCode, entry.downloadURL)
            }

            // If server ignored Range and returned 200, restart cleanly from byte 0
            if http.statusCode == 200 && existingBytes > 0 {
                try? fm.removeItem(at: tempURL)
                existingBytes = 0
            }

            if !fm.fileExists(atPath: tempURL.path) {
                fm.createFile(atPath: tempURL.path, contents: nil)
                _ = try? StorageProtectionPolicy.excludeFromBackup(at: tempURL)
            }
            let handle = try FileHandle(forWritingTo: tempURL)
            defer { try? handle.close() }
            try handle.seekToEnd()

            var written = existingBytes
            var buffer = Data()
            buffer.reserveCapacity(1_048_576)
            let startTime = CFAbsoluteTimeGetCurrent()
            var lastEmit = startTime

            for try await byte in asyncBytes {
                try Task.checkCancellation()
                buffer.append(byte)
                if buffer.count >= 1_048_576 {
                    try handle.write(contentsOf: buffer)
                    written += UInt64(buffer.count)
                    buffer.removeAll(keepingCapacity: true)
                    let now = CFAbsoluteTimeGetCurrent()
                    if now - lastEmit >= 0.25 {
                        let elapsed = max(0.001, now - startTime)
                        let speed = Double(written - existingBytes) / elapsed
                        onProgress?(ModelDownloadProgress(
                            modelID: entry.id,
                            bytesDownloaded: written,
                            totalBytes: entry.approximateBytes,
                            fractionCompleted: Double(written) / Double(max(1, entry.approximateBytes)),
                            bytesPerSecond: speed,
                            phase: "downloading"
                        ))
                        lastEmit = now
                    }
                }
            }
            if !buffer.isEmpty {
                try handle.write(contentsOf: buffer)
                written += UInt64(buffer.count)
            }
        }

        // Verify byte count & SHA-256 before atomic activation
        onProgress?(ModelDownloadProgress(
            modelID: entry.id,
            bytesDownloaded: entry.approximateBytes,
            totalBytes: entry.approximateBytes,
            fractionCompleted: 1.0,
            bytesPerSecond: 0,
            phase: "verifying"
        ))
        let attrs = try fm.attributesOfItem(atPath: tempURL.path)
        let actualSize = (attrs[.size] as? UInt64) ?? 0
        guard actualSize == entry.approximateBytes else {
            throw ModelStoreError.sizeMismatch(expected: entry.approximateBytes, actual: actualSize)
        }
        let digest = try Self.streamingSHA256(of: tempURL)
        guard digest == entry.sha256 else {
            try? fm.removeItem(at: tempURL)
            throw ModelStoreError.checksumMismatch(expected: entry.sha256, actual: digest)
        }

        if fm.fileExists(atPath: finalURL.path) {
            try fm.removeItem(at: finalURL)
        }
        try fm.moveItem(at: tempURL, to: finalURL)
        _ = try? StorageProtectionPolicy.excludeFromBackup(at: finalURL)

        onProgress?(ModelDownloadProgress(
            modelID: entry.id,
            bytesDownloaded: entry.approximateBytes,
            totalBytes: entry.approximateBytes,
            fractionCompleted: 1.0,
            bytesPerSecond: 0,
            phase: "installed"
        ))
        return finalURL
    }

    public func removeModel(id: String) throws {
        guard let entry = ModelCatalog.entry(id: id) else {
            throw ModelStoreError.unknownModelID(id)
        }
        let fm = FileManager.default
        for url in [fileURL(for: entry), partialURL(for: entry)] {
            if fm.fileExists(atPath: url.path) {
                try fm.removeItem(at: url)
            }
        }
    }
}
