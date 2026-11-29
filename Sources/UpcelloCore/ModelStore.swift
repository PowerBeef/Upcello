import CryptoKit
import Darwin
import Dispatch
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

public struct ModelStorageSummary: Codable, Equatable, Sendable {
    public let installedCount: Int
    public let totalCatalogCount: Int
    public let installedBytes: UInt64
    public let partialBytes: UInt64
    public let psoCacheBytes: UInt64
    public let availableVolumeBytes: UInt64
    public let modelsDirectoryPath: String
    public let backupExcluded: Bool
}

public struct ModelDownloadProgress: Codable, Equatable, Sendable {
    public let modelID: String
    public let bytesDownloaded: UInt64
    public let totalBytes: UInt64
    public let fractionCompleted: Double
    public let bytesPerSecond: Double
    public let estimatedSecondsRemaining: Double?
    public let activeStreams: Int
    public let phase: String // "downloading" | "verifying" | "installed"

    public init(
        modelID: String,
        bytesDownloaded: UInt64,
        totalBytes: UInt64,
        fractionCompleted: Double,
        bytesPerSecond: Double,
        estimatedSecondsRemaining: Double? = nil,
        activeStreams: Int = 1,
        phase: String
    ) {
        self.modelID = modelID
        self.bytesDownloaded = bytesDownloaded
        self.totalBytes = totalBytes
        self.fractionCompleted = fractionCompleted
        self.bytesPerSecond = bytesPerSecond
        self.estimatedSecondsRemaining = estimatedSecondsRemaining
        self.activeStreams = activeStreams
        self.phase = phase
    }
}

private struct PartialDownloadMetadata: Codable, Equatable, Sendable {
    let modelID: String
    let expectedBytes: UInt64
    let sha256: String
    let chunkSize: UInt64
    var etag: String?
    var completedChunks: [Int]

    func completedByteCount() -> UInt64 {
        guard chunkSize > 0, expectedBytes > 0 else { return 0 }
        let totalChunks = Int((expectedBytes + chunkSize - 1) / chunkSize)
        var sum: UInt64 = 0
        for idx in Set(completedChunks) where idx >= 0 && idx < totalChunks {
            let start = UInt64(idx) * chunkSize
            let end = min(expectedBytes, start + chunkSize)
            sum &+= (end - start)
        }
        return min(sum, expectedBytes)
    }
}

/// Writes a `Data` buffer completely at a fixed file offset using POSIX `pwrite` (thread-safe across concurrent chunks).
private func pwriteAll(fd: Int32, data: Data, offset: UInt64) throws {
    if data.isEmpty { return }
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

/// Persistent per-worker `URLSession` keeping TLS/TCP sockets warm across sequential 16 MiB Range
/// slices and streaming bytes straight to `fd` via `pwrite` with zero full-chunk RAM buffering.
private final class RangeWorkerSession: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private struct ActiveSlice {
        let fd: Int32
        let rangeStart: UInt64
        let expectedLength: UInt64
        let onBytesDelta: @Sendable (UInt64) -> Void
        var writtenInSlice: UInt64 = 0
        var terminalError: Error?
        var continuation: CheckedContinuation<Void, Error>?
        var result: Result<Void, Error>?
        var resumed = false
    }

    private let lock = OSAllocatedUnfairLock<[Int: ActiveSlice]>(initialState: [:])
    private var session: URLSession!

    init(configuration: URLSessionConfiguration, queueName: String) {
        super.init()
        let queue = OperationQueue()
        queue.name = queueName
        queue.maxConcurrentOperationCount = 1
        self.session = URLSession(configuration: configuration, delegate: self, delegateQueue: queue)
    }

    func invalidate() {
        session.invalidateAndCancel()
    }

    func downloadSlice(
        url: URL,
        fd: Int32,
        rangeStart: UInt64,
        expectedLength: UInt64,
        allowExpensiveNetwork: Bool,
        onBytesDelta: @escaping @Sendable (UInt64) -> Void
    ) async throws {
        var req = URLRequest(url: url)
        req.httpMethod = "GET"
        req.allowsExpensiveNetworkAccess = allowExpensiveNetwork
        req.allowsConstrainedNetworkAccess = allowExpensiveNetwork
        let rangeEnd = rangeStart + expectedLength - 1
        req.setValue("bytes=\(rangeStart)-\(rangeEnd)", forHTTPHeaderField: "Range")

        let task = session.dataTask(with: req)
        let tid = task.taskIdentifier
        lock.withLock { map in
            map[tid] = ActiveSlice(
                fd: fd,
                rangeStart: rangeStart,
                expectedLength: expectedLength,
                onBytesDelta: onBytesDelta
            )
        }

        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
                let earlyResult: Result<Void, Error>? = lock.withLock { map in
                    guard var slice = map[tid] else { return .failure(CancellationError()) }
                    if let r = slice.result, !slice.resumed {
                        slice.resumed = true
                        map.removeValue(forKey: tid)
                        return r
                    }
                    slice.continuation = cont
                    map[tid] = slice
                    return nil
                }
                if let earlyResult {
                    switch earlyResult {
                    case .success: cont.resume()
                    case .failure(let err): cont.resume(throwing: err)
                    }
                    return
                }
                task.resume()
            }
        } onCancel: {
            task.cancel()
        }
    }

    private func complete(taskID: Int, result: Result<Void, Error>) {
        let cont: CheckedContinuation<Void, Error>? = lock.withLock { map in
            guard var slice = map[taskID], !slice.resumed else { return nil }
            slice.result = result
            if let c = slice.continuation {
                slice.continuation = nil
                slice.resumed = true
                map.removeValue(forKey: taskID)
                return c
            }
            map[taskID] = slice
            return nil
        }
        guard let cont else { return }
        switch result {
        case .success: cont.resume()
        case .failure(let err): cont.resume(throwing: err)
        }
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        let tid = dataTask.taskIdentifier
        guard let http = response as? HTTPURLResponse else {
            let err = ModelStoreError.httpError(-1, dataTask.originalRequest?.url ?? URL(fileURLWithPath: "/"))
            lock.withLock { $0[tid]?.terminalError = err }
            completionHandler(.cancel)
            return
        }
        guard http.statusCode == 206 else {
            let err = ModelStoreError.httpError(http.statusCode, http.url ?? dataTask.originalRequest?.url ?? URL(fileURLWithPath: "/"))
            lock.withLock { $0[tid]?.terminalError = err }
            completionHandler(.cancel)
            return
        }
        let rangeStart = lock.withLock { $0[tid]?.rangeStart }
        let rangeHeader = http.value(forHTTPHeaderField: "Content-Range") ?? ""
        if let rs = rangeStart, !rangeHeader.hasPrefix("bytes \(rs)-") {
            let err = ModelStoreError.httpError(416, http.url ?? dataTask.originalRequest?.url ?? URL(fileURLWithPath: "/"))
            lock.withLock { $0[tid]?.terminalError = err }
            completionHandler(.cancel)
            return
        }
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        let tid = dataTask.taskIdentifier
        let info: (fd: Int32, offset: UInt64, cb: @Sendable (UInt64) -> Void)? = lock.withLock { map in
            guard var slice = map[tid], slice.terminalError == nil else { return nil }
            let next = slice.writtenInSlice + UInt64(data.count)
            if next > slice.expectedLength {
                slice.terminalError = ModelStoreError.sizeMismatch(expected: slice.expectedLength, actual: next)
                map[tid] = slice
                return nil
            }
            let offset = slice.rangeStart + slice.writtenInSlice
            slice.writtenInSlice = next
            map[tid] = slice
            return (slice.fd, offset, slice.onBytesDelta)
        }
        guard let info else {
            dataTask.cancel()
            return
        }
        do {
            try pwriteAll(fd: info.fd, data: data, offset: info.offset)
            info.cb(UInt64(data.count))
        } catch {
            lock.withLock { $0[tid]?.terminalError = error }
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        let tid = task.taskIdentifier
        let snap: (err: Error?, written: UInt64, expected: UInt64)? = lock.withLock { map in
            guard let slice = map[tid] else { return nil }
            return (slice.terminalError, slice.writtenInSlice, slice.expectedLength)
        }
        if let tErr = snap?.err {
            complete(taskID: tid, result: .failure(tErr))
            return
        }
        if let error {
            let nsErr = error as NSError
            if nsErr.domain == NSURLErrorDomain && nsErr.code == NSURLErrorCancelled {
                complete(taskID: tid, result: .failure(CancellationError()))
            } else {
                complete(taskID: tid, result: .failure(error))
            }
            return
        }
        if let snap, snap.written != snap.expected {
            complete(taskID: tid, result: .failure(ModelStoreError.sizeMismatch(expected: snap.expected, actual: snap.written)))
            return
        }
        complete(taskID: tid, result: .success(()))
    }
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
            if now - lastEmit >= 0.20 || writtenBytes == entry.approximateBytes {
                let elapsed = max(0.001, now - startTime)
                let speed = Double(writtenBytes - sessionStartBytes) / elapsed
                let remaining = entry.approximateBytes > writtenBytes ? Double(entry.approximateBytes - writtenBytes) : 0
                let eta: Double? = (speed > 1024 && remaining > 0) ? (remaining / speed) : nil
                onProgress?(ModelDownloadProgress(
                    modelID: entry.id,
                    bytesDownloaded: writtenBytes,
                    totalBytes: entry.approximateBytes,
                    fractionCompleted: Double(writtenBytes) / Double(max(1, entry.approximateBytes)),
                    bytesPerSecond: speed,
                    estimatedSecondsRemaining: eta,
                    activeStreams: 1,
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
    private let enableParallelRangeDownloads: Bool?
    private let parallelChunkSizeBytes: UInt64
    private let parallelStreamCount: Int
    private var activeDownloads: [String: Task<URL, Error>] = [:]
    private var activeWaiters: [String: Set<UUID>] = [:]
    private var progressSubscribers: [String: [UUID: @Sendable (ModelDownloadProgress) -> Void]] = [:]

    public init(
        modelsDirectory: URL? = nil,
        sessionConfiguration: URLSessionConfiguration? = nil,
        enableParallelRangeDownloads: Bool? = nil,
        parallelChunkSizeBytes: UInt64 = 16 * 1_048_576,
        parallelStreamCount: Int = 4
    ) {
        self.modelsDirectory = modelsDirectory ?? Self.defaultModelsDirectory()
        self.customSessionConfiguration = sessionConfiguration
        self.enableParallelRangeDownloads = enableParallelRangeDownloads
        self.parallelChunkSizeBytes = max(1024, parallelChunkSizeBytes)
        self.parallelStreamCount = max(1, parallelStreamCount)
    }

    /// Builds a `URLSessionConfiguration` that consistently enforces Upcello's cellular/metered
    /// and Low Data Mode policy across probe, parallel Range, and sequential fallback transfers.
    public static func makeDownloadSessionConfiguration(
        base: URLSessionConfiguration?,
        ephemeralFallback: Bool,
        allowExpensiveNetwork: Bool,
        waitsForConnectivity: Bool,
        maxConnectionsPerHost: Int? = nil,
        requestTimeout: TimeInterval? = nil,
        resourceTimeout: TimeInterval? = nil
    ) -> URLSessionConfiguration {
        let config: URLSessionConfiguration
        if let copied = base?.copy() as? URLSessionConfiguration {
            config = copied
        } else {
            config = ephemeralFallback ? .ephemeral : .default
        }
        config.allowsExpensiveNetworkAccess = allowExpensiveNetwork
        config.allowsConstrainedNetworkAccess = allowExpensiveNetwork
        config.waitsForConnectivity = waitsForConnectivity
        if let maxConnectionsPerHost {
            config.httpMaximumConnectionsPerHost = maxConnectionsPerHost
        }
        if let requestTimeout {
            config.timeoutIntervalForRequest = requestTimeout
        }
        if let resourceTimeout {
            config.timeoutIntervalForResource = resourceTimeout
        }
        return config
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

    private func partialMetaURL(for entry: ModelCatalogEntry) -> URL {
        modelsDirectory.appendingPathComponent("\(entry.filename).partial.meta", isDirectory: false)
    }

    private func loadPartialMeta(for entry: ModelCatalogEntry) -> PartialDownloadMetadata? {
        let metaURL = partialMetaURL(for: entry)
        guard let data = try? Data(contentsOf: metaURL),
              let meta = try? JSONDecoder().decode(PartialDownloadMetadata.self, from: data),
              meta.modelID == entry.id,
              meta.expectedBytes == entry.approximateBytes,
              meta.sha256 == entry.sha256,
              meta.chunkSize > 0 else {
            return nil
        }
        return meta
    }

    private func savePartialMeta(_ meta: PartialDownloadMetadata, for entry: ModelCatalogEntry) {
        let metaURL = partialMetaURL(for: entry)
        if let data = try? JSONEncoder().encode(meta) {
            try? data.write(to: metaURL, options: .atomic)
            _ = try? StorageProtectionPolicy.excludeFromBackup(at: metaURL)
        }
    }

    private static func directoryAllocatedBytes(at directory: URL) -> UInt64 {
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.fileSizeKey], options: [.skipsHiddenFiles]) else {
            return 0
        }
        var total: UInt64 = 0
        for item in items {
            if let sz = try? item.resourceValues(forKeys: [.fileSizeKey]).fileSize, sz > 0 {
                total &+= UInt64(sz)
            }
        }
        return total
    }

    public func storageSummary() -> ModelStorageSummary {
        let statuses = listStatuses(verifyChecksums: false)
        var installedCount = 0
        var installedBytes: UInt64 = 0
        var partialBytes: UInt64 = 0
        for st in statuses {
            switch st.state {
            case .installed(let b, _):
                installedCount += 1
                installedBytes &+= b
            case .partial(let b, _):
                partialBytes &+= b
            case .notInstalled:
                break
            }
        }
        let psoBytes = UpcelloInferenceEngine.defaultPSOArchiveDirectory().map(Self.directoryAllocatedBytes(at:)) ?? 0
        let available = StorageProtectionPolicy.availableStorageBytes(at: modelsDirectory)
        return ModelStorageSummary(
            installedCount: installedCount,
            totalCatalogCount: ModelCatalog.entries.count,
            installedBytes: installedBytes,
            partialBytes: partialBytes,
            psoCacheBytes: psoBytes,
            availableVolumeBytes: available,
            modelsDirectoryPath: modelsDirectory.path,
            backupExcluded: StorageProtectionPolicy.isExcludedFromBackup(at: modelsDirectory)
        )
    }

    @discardableResult
    public func clearPSOCache() -> UInt64 {
        guard let dir = UpcelloInferenceEngine.defaultPSOArchiveDirectory() else { return 0 }
        let freed = Self.directoryAllocatedBytes(at: dir)
        let fm = FileManager.default
        if let items = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) {
            for item in items {
                try? fm.removeItem(at: item)
            }
        }
        return freed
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
            if fm.fileExists(atPath: partial.path) {
                let reportedBytes: UInt64
                if let meta = loadPartialMeta(for: entry) {
                    reportedBytes = meta.completedByteCount()
                } else if let attrs = try? fm.attributesOfItem(atPath: partial.path),
                          let pSize = attrs[.size] as? UInt64 {
                    reportedBytes = min(pSize, entry.approximateBytes)
                } else {
                    reportedBytes = 0
                }
                return InstalledModelStatus(
                    id: entry.id,
                    entry: entry,
                    localPath: url.path,
                    state: .partial(downloadedBytes: reportedBytes, totalBytes: entry.approximateBytes),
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

    /// Streams SHA-256 in 4 MiB chunks so verifying an 8.13 GB Reference container uses `< 8 MiB` RAM
    /// and reports smooth live progress during multi-GB checksum verification.
    public static func streamingSHA256(
        of url: URL,
        expectedBytes: UInt64? = nil,
        onBytesHashed: (@Sendable (UInt64, UInt64) -> Void)? = nil
    ) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let fileSize: UInt64 = {
            if let expectedBytes, expectedBytes > 0 { return expectedBytes }
            let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
            return (attrs?[.size] as? UInt64) ?? 0
        }()
        var hasher = SHA256()
        let chunkSize = 4 * 1_048_576
        var hashed: UInt64 = 0
        var lastReport: UInt64 = 0
        while true {
            try Task.checkCancellation()
            let chunk = try handle.read(upToCount: chunkSize) ?? Data()
            if chunk.isEmpty { break }
            hasher.update(data: chunk)
            hashed &+= UInt64(chunk.count)
            if let onBytesHashed, hashed - lastReport >= 32 * 1_048_576 || hashed == fileSize {
                onBytesHashed(hashed, max(hashed, fileSize))
                lastReport = hashed
            }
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

    public func verifyInstalledModel(
        id: String,
        onProgress: (@Sendable (Double) -> Void)? = nil
    ) async throws -> (url: URL, bytes: UInt64, sha256: String) {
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
        let digest = try await Task.detached(priority: .utility) {
            try Self.streamingSHA256(of: url, expectedBytes: bytes) { hashed, total in
                onProgress?(Double(hashed) / Double(max(1, total)))
            }
        }.value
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

    /// Resumable download into `.partial` with parallel HTTP Range or chunked `URLSessionDataDelegate`
    /// streaming, concurrent-install coalescing per `modelID`, `Content-Range` / HTTP 416 handling,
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
        return try await installEntry(
            entry,
            allowExpensiveNetwork: allowExpensiveNetwork,
            isExpensiveNetwork: isExpensiveNetwork,
            isConstrainedNetwork: isConstrainedNetwork,
            onProgress: onProgress
        )
    }

    /// Installs an explicit `ModelCatalogEntry` through the exact same coalescing, resume,
    /// SHA-256 verification, and backup-exclusion pipeline as `installModel(id:)`.
    public func installEntry(
        _ entry: ModelCatalogEntry,
        allowExpensiveNetwork: Bool = false,
        isExpensiveNetwork: Bool? = nil,
        isConstrainedNetwork: Bool? = nil,
        onProgress: (@Sendable (ModelDownloadProgress) -> Void)? = nil
    ) async throws -> URL {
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

        // Prefer 4-stream parallel HTTP Range downloads on multi-GB models (2.5-4x faster on HuggingFace CDN)
        // with crash-safe `.partial.meta` resume and safe single-stream fallback when Range is unsupported.
        var usedParallel = false
        let allowParallel = enableParallelRangeDownloads ?? (customSessionConfiguration == nil)
        let minParallelBytes: UInt64 = (enableParallelRangeDownloads == true)
            ? (parallelChunkSizeBytes * 2)
            : max(32 * 1_048_576, parallelChunkSizeBytes * 2)
        let parallelEligible = allowParallel && (entry.approximateBytes >= minParallelBytes)
        if parallelEligible {
            let existingMeta = fm.fileExists(atPath: tempURL.path) ? loadPartialMeta(for: entry) : nil
            let existingParallelBytes = existingMeta?.completedByteCount() ?? 0
            let remainingParallel = entry.approximateBytes > existingParallelBytes ? (entry.approximateBytes - existingParallelBytes) : 0
            let availableBytes = StorageProtectionPolicy.availableStorageBytes(at: modelsDirectory)
            let decision = DownloadAdmissionPolicy.evaluate(
                DownloadAdmissionRequest(
                    modelID: entry.id,
                    downloadBytes: remainingParallel,
                    availableVolumeBytes: availableBytes,
                    isExpensiveNetwork: netSnap.isExpensive,
                    isConstrainedNetwork: netSnap.isConstrained,
                    userConfirmedExpensiveNetwork: allowExpensiveNetwork
                )
            )
            guard decision.isAdmitted else {
                throw ModelStoreError.admissionDenied(decision)
            }
            if remainingParallel == 0 && existingMeta != nil {
                usedParallel = true
            } else {
                // Transient transport / HTTP 5xx errors throw here WITHOUT touching `.partial` or `.partial.meta`
                // so paused sparse downloads are never silently wiped on resume.
                let probe = try await probeRangeSupport(for: entry, allowExpensiveNetwork: allowExpensiveNetwork)
                switch probe {
                case .supported(let totalBytes, let etag):
                    guard totalBytes == entry.approximateBytes else {
                        throw ModelStoreError.sizeMismatch(expected: entry.approximateBytes, actual: totalBytes)
                    }
                    try await runParallelRangeDownload(
                        entry: entry,
                        tempURL: tempURL,
                        etag: etag,
                        existingMeta: existingMeta,
                        chunkSize: parallelChunkSizeBytes,
                        streamCount: parallelStreamCount,
                        allowExpensiveNetwork: allowExpensiveNetwork,
                        onProgress: emit
                    )
                    usedParallel = true
                case .unsupported:
                    break
                }
            }
        }

        if !usedParallel {
            // If `.partial.meta` exists, `.partial` was sparsely pre-extended by parallel mode and
            // contains uninitialized holes. Discard BOTH files before starting a sequential stream
            // so sequential resume never mistakes sparse file length for downloaded bytes.
            let metaURL = partialMetaURL(for: entry)
            if fm.fileExists(atPath: metaURL.path) {
                try? fm.removeItem(at: metaURL)
                try? fm.removeItem(at: tempURL)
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
        }

        try Task.checkCancellation()

        // Verify byte count & streaming SHA-256 (emitting smooth 0..100% progress) before atomic activation
        broadcastProgress(
            for: entry.id,
            ModelDownloadProgress(
                modelID: entry.id,
                bytesDownloaded: 0,
                totalBytes: entry.approximateBytes,
                fractionCompleted: 0.0,
                bytesPerSecond: 0,
                estimatedSecondsRemaining: nil,
                activeStreams: 0,
                phase: "verifying"
            )
        )
        let attrs = try fm.attributesOfItem(atPath: tempURL.path)
        let actualSize = (attrs[.size] as? UInt64) ?? 0
        guard actualSize == entry.approximateBytes else {
            throw ModelStoreError.sizeMismatch(expected: entry.approximateBytes, actual: actualSize)
        }
        let verifyStart = CFAbsoluteTimeGetCurrent()
        let entryID = entry.id
        let digest = try Self.streamingSHA256(of: tempURL, expectedBytes: entry.approximateBytes) { hashed, total in
            let elapsed = max(0.001, CFAbsoluteTimeGetCurrent() - verifyStart)
            let rate = Double(hashed) / elapsed
            let rem = total > hashed ? Double(total - hashed) / max(1.0, rate) : 0.0
            emit(ModelDownloadProgress(
                modelID: entryID,
                bytesDownloaded: hashed,
                totalBytes: total,
                fractionCompleted: Double(hashed) / Double(max(1, total)),
                bytesPerSecond: rate,
                estimatedSecondsRemaining: rem,
                activeStreams: 0,
                phase: "verifying"
            ))
        }
        guard digest == entry.sha256 else {
            try? fm.removeItem(at: tempURL)
            try? fm.removeItem(at: partialMetaURL(for: entry))
            throw ModelStoreError.checksumMismatch(expected: entry.sha256, actual: digest)
        }

        try? fm.removeItem(at: partialMetaURL(for: entry))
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
                estimatedSecondsRemaining: 0,
                activeStreams: 0,
                phase: "installed"
            )
        )
        return finalURL
    }

    private enum RangeProbeOutcome: Sendable {
        case supported(totalBytes: UInt64, etag: String?)
        case unsupported
    }

    private func probeRangeSupport(
        for entry: ModelCatalogEntry,
        allowExpensiveNetwork: Bool
    ) async throws -> RangeProbeOutcome {
        var req = URLRequest(url: entry.downloadURL)
        req.httpMethod = "GET"
        req.setValue("bytes=0-0", forHTTPHeaderField: "Range")
        req.timeoutInterval = 15
        req.allowsExpensiveNetworkAccess = allowExpensiveNetwork
        req.allowsConstrainedNetworkAccess = allowExpensiveNetwork
        let config = Self.makeDownloadSessionConfiguration(
            base: customSessionConfiguration,
            ephemeralFallback: true,
            allowExpensiveNetwork: allowExpensiveNetwork,
            waitsForConnectivity: false,
            requestTimeout: 15
        )
        let session = URLSession(configuration: config)
        defer { session.invalidateAndCancel() }
        let resp: URLResponse
        do {
            (_, resp) = try await session.data(for: req)
        } catch let err as URLError where err.code == .cancelled {
            throw CancellationError()
        }
        guard let http = resp as? HTTPURLResponse else {
            throw ModelStoreError.httpError(-1, entry.downloadURL)
        }
        switch http.statusCode {
        case 206:
            guard let rangeHeader = http.value(forHTTPHeaderField: "Content-Range"),
                  let slash = rangeHeader.lastIndex(of: "/") else {
                return .unsupported
            }
            let totalStr = String(rangeHeader[rangeHeader.index(after: slash)...]).trimmingCharacters(in: .whitespaces)
            guard let total = UInt64(totalStr), total > 0 else {
                return .unsupported
            }
            return .supported(totalBytes: total, etag: http.value(forHTTPHeaderField: "ETag"))
        case 200, 405, 501:
            return .unsupported
        default:
            throw ModelStoreError.httpError(http.statusCode, http.url ?? entry.downloadURL)
        }
    }

    private func runParallelRangeDownload(
        entry: ModelCatalogEntry,
        tempURL: URL,
        etag: String?,
        existingMeta: PartialDownloadMetadata?,
        chunkSize: UInt64,
        streamCount: Int,
        allowExpensiveNetwork: Bool,
        onProgress: (@Sendable (ModelDownloadProgress) -> Void)?
    ) async throws {
        let totalBytes = entry.approximateBytes
        let totalChunks = Int((totalBytes + chunkSize - 1) / chunkSize)
        let fm = FileManager.default
        let metaURL = partialMetaURL(for: entry)

        var meta: PartialDownloadMetadata
        let isFreshStart: Bool
        if let existing = existingMeta,
           existing.chunkSize == chunkSize,
           (existing.etag == nil || etag == nil || existing.etag == etag),
           fm.fileExists(atPath: tempURL.path) {
            meta = existing
            if meta.etag == nil { meta.etag = etag }
            isFreshStart = false
        } else {
            try? fm.removeItem(at: tempURL)
            try? fm.removeItem(at: metaURL)
            meta = PartialDownloadMetadata(
                modelID: entry.id,
                expectedBytes: totalBytes,
                sha256: entry.sha256,
                chunkSize: chunkSize,
                etag: etag,
                completedChunks: []
            )
            isFreshStart = true
        }

        // Write `.partial.meta` BEFORE sparsely pre-extending `.partial` so a crash or kill
        // can never leave a sparse full-length `.partial` without its parallel sidecar.
        savePartialMeta(meta, for: entry)

        let fd = tempURL.path.withCString { cPath in
            unsafe Darwin.open(cPath, O_RDWR | O_CREAT, S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH)
        }
        guard fd >= 0 else {
            let errCode = POSIXErrorCode(rawValue: errno) ?? .EIO
            if isFreshStart { try? fm.removeItem(at: metaURL) }
            throw POSIXError(errCode)
        }
        defer { _ = Darwin.close(fd) }

        if Darwin.ftruncate(fd, off_t(totalBytes)) != 0 {
            let errCode = POSIXErrorCode(rawValue: errno) ?? .ENOSPC
            if isFreshStart {
                try? fm.removeItem(at: tempURL)
                try? fm.removeItem(at: metaURL)
            }
            throw POSIXError(errCode)
        }
        _ = try? StorageProtectionPolicy.excludeFromBackup(at: tempURL)

        let completedSet = Set(meta.completedChunks)
        let pendingChunks = (0..<totalChunks).filter { !completedSet.contains($0) }
        if pendingChunks.isEmpty { return }

        let initialCompletedBytes = meta.completedByteCount()

        struct SharedCoordinatorState {
            var nextQueueIndex: Int = 0
            var completedChunks: Set<Int>
            var downloadedBytes: UInt64
            var lastSampleTime: CFAbsoluteTime
            var lastSampleBytes: UInt64
            var emaSpeed: Double = 0
            var lastEmitTime: CFAbsoluteTime
        }
        let now0 = CFAbsoluteTimeGetCurrent()
        let stateLock = OSAllocatedUnfairLock<SharedCoordinatorState>(
            initialState: SharedCoordinatorState(
                nextQueueIndex: 0,
                completedChunks: completedSet,
                downloadedBytes: initialCompletedBytes,
                lastSampleTime: now0,
                lastSampleBytes: initialCompletedBytes,
                emaSpeed: 0,
                lastEmitTime: now0 - 1.0
            )
        )
        let metaWriteQueue = DispatchQueue(label: "com.patricedery.upcello.partial-meta-writer.\(entry.id)")

        let config = Self.makeDownloadSessionConfiguration(
            base: customSessionConfiguration,
            ephemeralFallback: false,
            allowExpensiveNetwork: allowExpensiveNetwork,
            waitsForConnectivity: true,
            maxConnectionsPerHost: max(streamCount + 2, 6),
            requestTimeout: 45,
            resourceTimeout: 60 * 60 * 6
        )

        let workerCount = min(max(1, streamCount), pendingChunks.count)
        let downloadURL = entry.downloadURL
        let entryID = entry.id
        let entrySHA = entry.sha256

        try await withThrowingTaskGroup(of: Void.self) { group in
            for workerIdx in 0..<workerCount {
                group.addTask {
                    let workerSession = RangeWorkerSession(
                        configuration: config,
                        queueName: "com.patricedery.upcello.range-worker.\(entryID).\(workerIdx)"
                    )
                    defer { workerSession.invalidate() }

                    while true {
                        try Task.checkCancellation()
                        let chunkIndex: Int? = stateLock.withLock { st in
                            guard st.nextQueueIndex < pendingChunks.count else { return nil }
                            let c = pendingChunks[st.nextQueueIndex]
                            st.nextQueueIndex += 1
                            return c
                        }
                        guard let chunkIdx = chunkIndex else { return }

                        let rangeStart = UInt64(chunkIdx) * chunkSize
                        let rangeEnd = min(totalBytes, rangeStart + chunkSize) - 1
                        let expectedLen = rangeEnd - rangeStart + 1

                        var lastErr: Error?
                        var succeeded = false
                        for retry in 0..<3 {
                            try Task.checkCancellation()
                            let retryBytesWritten = OSAllocatedUnfairLock<UInt64>(initialState: 0)
                            do {
                                try await workerSession.downloadSlice(
                                    url: downloadURL,
                                    fd: fd,
                                    rangeStart: rangeStart,
                                    expectedLength: expectedLen,
                                    allowExpensiveNetwork: allowExpensiveNetwork,
                                    onBytesDelta: { delta in
                                        retryBytesWritten.withLock { $0 &+= delta }
                                        let now = CFAbsoluteTimeGetCurrent()
                                        let snapshot: ModelDownloadProgress? = stateLock.withLock { st in
                                            st.downloadedBytes = min(totalBytes, st.downloadedBytes &+ delta)
                                            let dtSample = now - st.lastSampleTime
                                            if dtSample >= 0.40 {
                                                let instSpeed = Double(st.downloadedBytes >= st.lastSampleBytes ? (st.downloadedBytes - st.lastSampleBytes) : 0) / dtSample
                                                st.emaSpeed = st.emaSpeed <= 0 ? instSpeed : (0.30 * instSpeed + 0.70 * st.emaSpeed)
                                                st.lastSampleTime = now
                                                st.lastSampleBytes = st.downloadedBytes
                                            }
                                            guard now - st.lastEmitTime >= 0.20 || st.downloadedBytes == totalBytes else {
                                                return nil
                                            }
                                            st.lastEmitTime = now
                                            let speed = st.emaSpeed > 0 ? st.emaSpeed : (Double(st.downloadedBytes >= initialCompletedBytes ? (st.downloadedBytes - initialCompletedBytes) : 0) / max(0.05, now - now0))
                                            let remBytes = totalBytes > st.downloadedBytes ? Double(totalBytes - st.downloadedBytes) : 0
                                            let eta: Double? = (speed > 1024 && remBytes > 0) ? (remBytes / speed) : nil
                                            return ModelDownloadProgress(
                                                modelID: entryID,
                                                bytesDownloaded: st.downloadedBytes,
                                                totalBytes: totalBytes,
                                                fractionCompleted: Double(st.downloadedBytes) / Double(max(1, totalBytes)),
                                                bytesPerSecond: speed,
                                                estimatedSecondsRemaining: eta,
                                                activeStreams: workerCount,
                                                phase: "downloading"
                                            )
                                        }
                                        if let snapshot {
                                            onProgress?(snapshot)
                                        }
                                    }
                                )
                                succeeded = true
                                break
                            } catch is CancellationError {
                                let partial = retryBytesWritten.withLock { $0 }
                                stateLock.withLock { st in
                                    st.downloadedBytes = st.downloadedBytes >= partial ? (st.downloadedBytes - partial) : 0
                                }
                                throw CancellationError()
                            } catch {
                                let partial = retryBytesWritten.withLock { $0 }
                                stateLock.withLock { st in
                                    st.downloadedBytes = st.downloadedBytes >= partial ? (st.downloadedBytes - partial) : 0
                                }
                                lastErr = error
                                if retry < 2 {
                                    try await Task.sleep(for: .milliseconds(400 * (retry + 1)))
                                }
                            }
                        }
                        if !succeeded {
                            throw lastErr ?? ModelStoreError.httpError(-1, downloadURL)
                        }

                        // Persist completed chunk bitmap monotonically on a serialized writer queue
                        // so concurrent workers can never overwrite a newer superset with an older snapshot.
                        stateLock.withLock { st in
                            _ = st.completedChunks.insert(chunkIdx)
                        }
                        metaWriteQueue.sync {
                            let latestCompleted = stateLock.withLock { st in
                                st.completedChunks.sorted()
                            }
                            let updatedMeta = PartialDownloadMetadata(
                                modelID: entryID,
                                expectedBytes: totalBytes,
                                sha256: entrySHA,
                                chunkSize: chunkSize,
                                etag: etag,
                                completedChunks: latestCompleted
                            )
                            if let encoded = try? JSONEncoder().encode(updatedMeta) {
                                try? encoded.write(to: metaURL, options: .atomic)
                                _ = try? StorageProtectionPolicy.excludeFromBackup(at: metaURL)
                            }
                        }
                    }
                }
            }
            try await group.waitForAll()
        }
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
        request.allowsExpensiveNetworkAccess = allowExpensiveNetwork
        request.allowsConstrainedNetworkAccess = allowExpensiveNetwork
        if requestedOffset > 0 {
            request.setValue("bytes=\(requestedOffset)-", forHTTPHeaderField: "Range")
        }

        let config = Self.makeDownloadSessionConfiguration(
            base: customSessionConfiguration,
            ephemeralFallback: false,
            allowExpensiveNetwork: allowExpensiveNetwork,
            waitsForConnectivity: true
        )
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

    public func discardPartialDownload(id: String) async throws {
        guard let entry = ModelCatalog.entry(id: id) else {
            throw ModelStoreError.unknownModelID(id)
        }
        if let active = activeDownloads.removeValue(forKey: entry.id) {
            active.cancel()
            _ = try? await active.value
        }
        let fm = FileManager.default
        for url in [partialURL(for: entry), partialMetaURL(for: entry)] {
            if fm.fileExists(atPath: url.path) {
                try fm.removeItem(at: url)
            }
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
        for url in [fileURL(for: entry), partialURL(for: entry), partialMetaURL(for: entry)] {
            if fm.fileExists(atPath: url.path) {
                try fm.removeItem(at: url)
            }
        }
    }
}
