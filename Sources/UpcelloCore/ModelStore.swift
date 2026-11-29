import CryptoKit
import Foundation
import Network
import os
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

public struct NetworkConditionSnapshot: Equatable, Sendable {
    public let isExpensive: Bool
    public let isConstrained: Bool

    public init(isExpensive: Bool, isConstrained: Bool) {
        self.isExpensive = isExpensive
        self.isConstrained = isConstrained
    }

    /// Probes the current system `NWPathMonitor` status asynchronously (bounded to 150 ms).
    public static func current() async -> NetworkConditionSnapshot {
        await withCheckedContinuation { continuation in
            let monitor = NWPathMonitor()
            let queue = DispatchQueue(label: "com.patricedery.upcello.network-probe")
            let settled = OSAllocatedUnfairLock(initialState: false)

            @Sendable func finish(_ snap: NetworkConditionSnapshot) {
                let shouldResume = settled.withLock { done -> Bool in
                    if done { return false }
                    done = true
                    return true
                }
                guard shouldResume else { return }
                monitor.cancel()
                continuation.resume(returning: snap)
            }

            monitor.pathUpdateHandler = { path in
                finish(NetworkConditionSnapshot(
                    isExpensive: path.isExpensive,
                    isConstrained: path.isConstrained
                ))
            }
            monitor.start(queue: queue)
            queue.asyncAfter(deadline: .now() + .milliseconds(150)) {
                finish(NetworkConditionSnapshot(isExpensive: false, isConstrained: false))
            }
        }
    }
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

private enum ChunkedDownloadOutcome: Sendable {
    case completed
    case retryFromZero // HTTP 416 or mismatched 206 Content-Range
}

/// Serialized `URLSessionDataDelegate` that streams multi-GB HTTP downloads directly to a
/// `.partial` file in OS-sized chunks (64 KiB–512 KiB) with zero per-byte `AsyncBytes` overhead,
/// strict `Content-Range` + max-byte enforcement, and immediate cancellation support.
private final class ChunkedFileDownloadDelegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let entry: ModelCatalogEntry
    private let tempURL: URL
    private let modelsDirectory: URL
    private let requestedOffset: UInt64
    private let isExpensiveNetwork: Bool
    private let isConstrainedNetwork: Bool
    private let allowExpensiveNetwork: Bool
    private let onProgress: (@Sendable (ModelDownloadProgress) -> Void)?

    private var fileHandle: FileHandle?
    private var writtenBytes: UInt64 = 0
    private var sessionStartBytes: UInt64 = 0
    private var startTime: CFAbsoluteTime = 0
    private var lastEmit: CFAbsoluteTime = 0
    private var terminalError: Error?
    private var shouldRetryFromZero = false
    private struct CompletionState {
        var continuation: CheckedContinuation<ChunkedDownloadOutcome, Error>?
        var result: Result<ChunkedDownloadOutcome, Error>?
        var resumed = false
    }
    private let completionLock = OSAllocatedUnfairLock<CompletionState>(initialState: CompletionState())
    private var settled = false

    init(
        entry: ModelCatalogEntry,
        tempURL: URL,
        modelsDirectory: URL,
        requestedOffset: UInt64,
        isExpensiveNetwork: Bool,
        isConstrainedNetwork: Bool,
        allowExpensiveNetwork: Bool,
        onProgress: (@Sendable (ModelDownloadProgress) -> Void)?
    ) {
        self.entry = entry
        self.tempURL = tempURL
        self.modelsDirectory = modelsDirectory
        self.requestedOffset = requestedOffset
        self.isExpensiveNetwork = isExpensiveNetwork
        self.isConstrainedNetwork = isConstrainedNetwork
        self.allowExpensiveNetwork = allowExpensiveNetwork
        self.onProgress = onProgress
        self.writtenBytes = requestedOffset
        self.sessionStartBytes = requestedOffset
        super.init()
    }

    func setContinuation(_ cont: CheckedContinuation<ChunkedDownloadOutcome, Error>) {
        let ready: Result<ChunkedDownloadOutcome, Error>? = completionLock.withLock { state in
            if let existingResult = state.result, !state.resumed {
                state.resumed = true
                return existingResult
            }
            state.continuation = cont
            return nil
        }
        if let ready {
            switch ready {
            case .success(let outcome): cont.resume(returning: outcome)
            case .failure(let err): cont.resume(throwing: err)
            }
        }
    }

    private func closeHandle() {
        if let h = fileHandle {
            try? h.close()
            fileHandle = nil
        }
    }

    private func finish(_ result: Result<ChunkedDownloadOutcome, Error>) {
        guard !settled else { return }
        settled = true
        closeHandle()
        let cont: CheckedContinuation<ChunkedDownloadOutcome, Error>? = completionLock.withLock { state in
            if state.resumed { return nil }
            state.result = result
            if let c = state.continuation {
                state.continuation = nil
                state.resumed = true
                return c
            }
            return nil
        }
        guard let cont else { return }
        switch result {
        case .success(let outcome):
            cont.resume(returning: outcome)
        case .failure(let err):
            cont.resume(throwing: err)
        }
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let http = response as? HTTPURLResponse else {
            terminalError = ModelStoreError.httpError(-1, entry.downloadURL)
            completionHandler(.cancel)
            return
        }

        let fm = FileManager.default
        if http.statusCode == 416 && requestedOffset > 0 {
            try? fm.removeItem(at: tempURL)
            shouldRetryFromZero = true
            completionHandler(.cancel)
            return
        }

        guard http.statusCode == 200 || http.statusCode == 206 else {
            terminalError = ModelStoreError.httpError(http.statusCode, entry.downloadURL)
            completionHandler(.cancel)
            return
        }

        var effectiveStart = requestedOffset
        if http.statusCode == 206 {
            // Verify Content-Range starts at exact requestedOffset and matches total size if reported
            let rangeHeader = http.value(forHTTPHeaderField: "Content-Range") ?? ""
            let expectedPrefix = "bytes \(requestedOffset)-"
            if !rangeHeader.hasPrefix(expectedPrefix) {
                try? fm.removeItem(at: tempURL)
                shouldRetryFromZero = true
                completionHandler(.cancel)
                return
            }
            if let slashIdx = rangeHeader.lastIndex(of: "/") {
                let totalStr = String(rangeHeader[rangeHeader.index(after: slashIdx)...]).trimmingCharacters(in: .whitespaces)
                if let serverTotal = UInt64(totalStr), serverTotal != entry.approximateBytes {
                    terminalError = ModelStoreError.sizeMismatch(expected: entry.approximateBytes, actual: serverTotal)
                    completionHandler(.cancel)
                    return
                }
            }
        } else if http.statusCode == 200 && requestedOffset > 0 {
            // Server ignored Range and is resending the full file: re-check disk headroom for full size
            let avail = StorageProtectionPolicy.availableStorageBytes(at: modelsDirectory)
            let fullDecision = DownloadAdmissionPolicy.evaluate(
                DownloadAdmissionRequest(
                    modelID: entry.id,
                    downloadBytes: entry.approximateBytes,
                    availableVolumeBytes: avail,
                    isExpensiveNetwork: isExpensiveNetwork,
                    isConstrainedNetwork: isConstrainedNetwork,
                    userConfirmedExpensiveNetwork: allowExpensiveNetwork
                )
            )
            guard fullDecision.isAdmitted else {
                terminalError = ModelStoreError.admissionDenied(fullDecision)
                completionHandler(.cancel)
                return
            }
            effectiveStart = 0
        }

        do {
            if !fm.fileExists(atPath: tempURL.path) {
                fm.createFile(atPath: tempURL.path, contents: nil)
                _ = try? StorageProtectionPolicy.excludeFromBackup(at: tempURL)
            }
            let handle = try FileHandle(forWritingTo: tempURL)
            if effectiveStart == 0 {
                try handle.truncate(atOffset: 0)
            } else {
                try handle.seek(toOffset: effectiveStart)
            }
            self.fileHandle = handle
            self.writtenBytes = effectiveStart
            self.sessionStartBytes = effectiveStart
            self.startTime = CFAbsoluteTimeGetCurrent()
            self.lastEmit = self.startTime
            completionHandler(.allow)
        } catch {
            terminalError = error
            completionHandler(.cancel)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard !settled, let handle = fileHandle else { return }
        let (nextTotal, overflow) = writtenBytes.addingReportingOverflow(UInt64(data.count))
        if overflow || nextTotal > entry.approximateBytes {
            terminalError = ModelStoreError.sizeMismatch(expected: entry.approximateBytes, actual: overflow ? .max : nextTotal)
            dataTask.cancel()
            return
        }
        do {
            try handle.write(contentsOf: data)
            writtenBytes = nextTotal
            let now = CFAbsoluteTimeGetCurrent()
            if now - lastEmit >= 0.25 || writtenBytes == entry.approximateBytes {
                let elapsed = max(0.001, now - startTime)
                let speed = Double(writtenBytes - sessionStartBytes) / elapsed
                onProgress?(ModelDownloadProgress(
                    modelID: entry.id,
                    bytesDownloaded: writtenBytes,
                    totalBytes: entry.approximateBytes,
                    fractionCompleted: Double(writtenBytes) / Double(max(1, entry.approximateBytes)),
                    bytesPerSecond: speed,
                    phase: "downloading"
                ))
                lastEmit = now
            }
        } catch {
            terminalError = error
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if shouldRetryFromZero {
            finish(.success(.retryFromZero))
            return
        }
        if let terminalError {
            finish(.failure(terminalError))
            return
        }
        if let error {
            let nsErr = error as NSError
            if nsErr.domain == NSURLErrorDomain && nsErr.code == NSURLErrorCancelled {
                finish(.failure(CancellationError()))
            } else {
                finish(.failure(error))
            }
            return
        }
        finish(.success(.completed))
    }
}

/// Manages `.upcello` (`UPCM` v1) model storage, chunked resumable `.partial` downloads,
/// reentrancy coalescing, streaming SHA-256 verification, and App Store Guideline 2.23 backup exclusion.
public actor ModelStore {
    public static let shared = ModelStore()

    public let modelsDirectory: URL
    private let customSessionConfiguration: URLSessionConfiguration?
    private var activeDownloads: [String: Task<URL, Error>] = [:]
    private var activeWaiters: [String: Set<UUID>] = [:]
    private var progressSubscribers: [String: [UUID: @Sendable (ModelDownloadProgress) -> Void]] = [:]

    public init(
        modelsDirectory: URL? = nil,
        sessionConfiguration: URLSessionConfiguration? = nil
    ) {
        self.modelsDirectory = modelsDirectory ?? Self.defaultModelsDirectory()
        self.customSessionConfiguration = sessionConfiguration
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
    /// or (on macOS developer/CLI runs) a workspace-local `Models/packed/<filename>` checkout.
    public func resolveModelURL(specifier: String?, fallbackTier: ComputeTier? = nil) throws -> URL {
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
                #if os(macOS)
                let localPacked = URL(fileURLWithPath: fm.currentDirectoryPath)
                    .appendingPathComponent("Models/packed/\(entry.filename)")
                if fm.fileExists(atPath: localPacked.path) {
                    return localPacked
                }
                #endif
                throw ModelStoreError.modelNotInstalled(entry.id)
            }
            throw ModelStoreError.unknownModelID(spec)
        }

        // Auto-select default installed model (hardware-appropriate fallbackTier first, then any installed tier)
        #if os(macOS)
        let resolvedFallback = fallbackTier ?? HardwareProfile.current().defaultTier(isMacOS: true)
        #else
        let resolvedFallback = fallbackTier ?? HardwareProfile.current().defaultTier(isMacOS: false)
        #endif
        let preferred = ModelCatalog.entry(for: resolvedFallback)
        let ordered = [preferred] + ModelCatalog.entries.filter { $0.id != preferred.id }
        for entry in ordered {
            let installed = fileURL(for: entry)
            if fm.fileExists(atPath: installed.path) {
                return installed
            }
            #if os(macOS)
            let localPacked = URL(fileURLWithPath: fm.currentDirectoryPath)
                .appendingPathComponent("Models/packed/\(entry.filename)")
            if fm.fileExists(atPath: localPacked.path) {
                return localPacked
            }
            #endif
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

    private func broadcastProgress(for modelID: String, _ progress: ModelDownloadProgress) {
        guard let subs = progressSubscribers[modelID] else { return }
        for handler in subs.values {
            handler(progress)
        }
    }

    private func unregisterWaiter(modelID: String, token: UUID, cancelIfLast: Bool) {
        progressSubscribers[modelID]?.removeValue(forKey: token)
        if progressSubscribers[modelID]?.isEmpty == true {
            progressSubscribers.removeValue(forKey: modelID)
        }
        activeWaiters[modelID]?.remove(token)
        if activeWaiters[modelID]?.isEmpty == true {
            activeWaiters.removeValue(forKey: modelID)
            if cancelIfLast {
                activeDownloads[modelID]?.cancel()
            }
        }
    }

    /// Resumable download into `.partial` with chunked `URLSessionDataDelegate` streaming,
    /// concurrent-install coalescing per `modelID`, `Content-Range` / HTTP 416 handling,
    /// streaming SHA-256 verification, atomic move, and Guideline 2.23 backup exclusion.
    public func installModel(
        id: String,
        allowExpensiveNetwork: Bool = false,
        isExpensiveNetwork: Bool? = nil,
        isConstrainedNetwork: Bool? = nil,
        onProgress: (@Sendable (ModelDownloadProgress) -> Void)? = nil
    ) async throws -> URL {
        guard let entry = ModelCatalog.entry(id: id) else {
            throw ModelStoreError.unknownModelID(id)
        }

        let waiterToken = UUID()
        activeWaiters[entry.id, default: []].insert(waiterToken)
        if let onProgress {
            progressSubscribers[entry.id, default: [:]][waiterToken] = onProgress
        }
        defer {
            unregisterWaiter(modelID: entry.id, token: waiterToken, cancelIfLast: false)
        }

        let task: Task<URL, Error>
        if let existingTask = activeDownloads[entry.id] {
            task = existingTask
        } else {
            let created = Task<URL, Error> { [self] in
                try await self.performInstall(
                    entry: entry,
                    allowExpensiveNetwork: allowExpensiveNetwork,
                    isExpensiveNetwork: isExpensiveNetwork,
                    isConstrainedNetwork: isConstrainedNetwork
                )
            }
            activeDownloads[entry.id] = created
            task = created
        }

        let modelID = entry.id
        do {
            let result = try await withTaskCancellationHandler {
                try await task.value
            } onCancel: {
                Task { await self.unregisterWaiter(modelID: modelID, token: waiterToken, cancelIfLast: true) }
            }
            if activeDownloads[modelID] == task {
                activeDownloads.removeValue(forKey: modelID)
            }
            return result
        } catch {
            if activeDownloads[modelID] == task && activeWaiters[modelID]?.subtracting([waiterToken]).isEmpty != false {
                activeDownloads.removeValue(forKey: modelID)
            }
            throw error
        }
    }

    private func performInstall(
        entry: ModelCatalogEntry,
        allowExpensiveNetwork: Bool,
        isExpensiveNetwork: Bool?,
        isConstrainedNetwork: Bool?
    ) async throws -> URL {
        _ = try ensureProtectedDirectory()

        let finalURL = fileURL(for: entry)
        let tempURL = partialURL(for: entry)
        let fm = FileManager.default

        let emit: @Sendable (ModelDownloadProgress) -> Void = { [weak self] prog in
            Task { await self?.broadcastProgress(for: entry.id, prog) }
        }

        // Fast path: already installed and verified
        if fm.fileExists(atPath: finalURL.path),
           let attrs = try? fm.attributesOfItem(atPath: finalURL.path),
           (attrs[.size] as? UInt64) == entry.approximateBytes {
            broadcastProgress(
                for: entry.id,
                ModelDownloadProgress(
                    modelID: entry.id,
                    bytesDownloaded: entry.approximateBytes,
                    totalBytes: entry.approximateBytes,
                    fractionCompleted: 1.0,
                    bytesPerSecond: 0,
                    phase: "verifying"
                )
            )
            let digest = try Self.streamingSHA256(of: finalURL)
            if digest == entry.sha256 {
                _ = try? StorageProtectionPolicy.excludeFromBackup(at: finalURL)
                broadcastProgress(
                    for: entry.id,
                    ModelDownloadProgress(
                        modelID: entry.id,
                        bytesDownloaded: entry.approximateBytes,
                        totalBytes: entry.approximateBytes,
                        fractionCompleted: 1.0,
                        bytesPerSecond: 0,
                        phase: "installed"
                    )
                )
                return finalURL
            }
            try? fm.removeItem(at: finalURL)
        }

        // Resolve live network conditions if caller did not explicitly specify them
        let netSnap: NetworkConditionSnapshot
        if let exp = isExpensiveNetwork, let con = isConstrainedNetwork {
            netSnap = NetworkConditionSnapshot(isExpensive: exp, isConstrained: con)
        } else {
            let live = await NetworkConditionSnapshot.current()
            netSnap = NetworkConditionSnapshot(
                isExpensive: isExpensiveNetwork ?? live.isExpensive,
                isConstrained: isConstrainedNetwork ?? live.isConstrained
            )
        }

        // Up to 2 attempts: initial Range resume + optional single full restart after HTTP 416 / Range mismatch
        for attempt in 0..<2 {
            try Task.checkCancellation()

            var existingBytes: UInt64 = 0
            if fm.fileExists(atPath: tempURL.path),
               let attrs = try? fm.attributesOfItem(atPath: tempURL.path),
               let pSize = attrs[.size] as? UInt64 {
                if pSize <= entry.approximateBytes {
                    existingBytes = pSize
                } else {
                    try? fm.removeItem(at: tempURL)
                }
            }

            let remainingBytes = entry.approximateBytes > existingBytes ? (entry.approximateBytes - existingBytes) : 0
            let availableBytes = StorageProtectionPolicy.availableStorageBytes(at: modelsDirectory)
            let decision = DownloadAdmissionPolicy.evaluate(
                DownloadAdmissionRequest(
                    modelID: entry.id,
                    downloadBytes: remainingBytes,
                    availableVolumeBytes: availableBytes,
                    isExpensiveNetwork: netSnap.isExpensive,
                    isConstrainedNetwork: netSnap.isConstrained,
                    userConfirmedExpensiveNetwork: allowExpensiveNetwork
                )
            )
            guard decision.isAdmitted else {
                throw ModelStoreError.admissionDenied(decision)
            }

            if remainingBytes == 0 {
                break
            }

            let outcome = try await runChunkedDownload(
                entry: entry,
                tempURL: tempURL,
                requestedOffset: existingBytes,
                isExpensiveNetwork: netSnap.isExpensive,
                isConstrainedNetwork: netSnap.isConstrained,
                allowExpensiveNetwork: allowExpensiveNetwork,
                onProgress: emit
            )
            if outcome == .completed {
                break
            }
            if attempt == 1 {
                throw ModelStoreError.httpError(416, entry.downloadURL)
            }
        }

        try Task.checkCancellation()

        // Verify byte count & SHA-256 before atomic activation
        broadcastProgress(
            for: entry.id,
            ModelDownloadProgress(
                modelID: entry.id,
                bytesDownloaded: entry.approximateBytes,
                totalBytes: entry.approximateBytes,
                fractionCompleted: 1.0,
                bytesPerSecond: 0,
                phase: "verifying"
            )
        )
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

        broadcastProgress(
            for: entry.id,
            ModelDownloadProgress(
                modelID: entry.id,
                bytesDownloaded: entry.approximateBytes,
                totalBytes: entry.approximateBytes,
                fractionCompleted: 1.0,
                bytesPerSecond: 0,
                phase: "installed"
            )
        )
        return finalURL
    }

    private func runChunkedDownload(
        entry: ModelCatalogEntry,
        tempURL: URL,
        requestedOffset: UInt64,
        isExpensiveNetwork: Bool,
        isConstrainedNetwork: Bool,
        allowExpensiveNetwork: Bool,
        onProgress: (@Sendable (ModelDownloadProgress) -> Void)?
    ) async throws -> ChunkedDownloadOutcome {
        var request = URLRequest(url: entry.downloadURL)
        request.httpMethod = "GET"
        if requestedOffset > 0 {
            request.setValue("bytes=\(requestedOffset)-", forHTTPHeaderField: "Range")
        }

        let config = (customSessionConfiguration?.copy() as? URLSessionConfiguration) ?? URLSessionConfiguration.default
        config.waitsForConnectivity = true
        let delegateQueue = OperationQueue()
        delegateQueue.name = "com.patricedery.upcello.model-download.\(entry.id)"
        delegateQueue.maxConcurrentOperationCount = 1

        let delegate = ChunkedFileDownloadDelegate(
            entry: entry,
            tempURL: tempURL,
            modelsDirectory: modelsDirectory,
            requestedOffset: requestedOffset,
            isExpensiveNetwork: isExpensiveNetwork,
            isConstrainedNetwork: isConstrainedNetwork,
            allowExpensiveNetwork: allowExpensiveNetwork,
            onProgress: onProgress
        )
        let session = URLSession(configuration: config, delegate: delegate, delegateQueue: delegateQueue)
        defer { session.invalidateAndCancel() }

        let dataTask = session.dataTask(with: request)
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                delegate.setContinuation(continuation)
                dataTask.resume()
            }
        } onCancel: {
            dataTask.cancel()
        }
    }

    public func removeModel(id: String) async throws {
        guard let entry = ModelCatalog.entry(id: id) else {
            throw ModelStoreError.unknownModelID(id)
        }
        // Cancel and await any active download before deleting `.partial` / final files
        if let active = activeDownloads.removeValue(forKey: entry.id) {
            active.cancel()
            _ = try? await active.value
        }
        let fm = FileManager.default
        for url in [fileURL(for: entry), partialURL(for: entry)] {
            if fm.fileExists(atPath: url.path) {
                try fm.removeItem(at: url)
            }
        }
    }
}
