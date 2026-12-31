import Foundation
import os
import UpcelloCore
import UpcelloEngine
import UpcelloPolicies

public struct BatchUpscaleConfiguration: Sendable {
    public let modelURL: URL
    public let outputDirectory: URL
    public let inputRootDirectory: URL?
    public let scale: UpscaleFactor
    public let creativity: CreativityLevel
    public let format: UpcelloImageFormat?
    public let bitDepth: Int?
    public let metadataPolicy: MetadataExportPolicy
    public let forceStrip512MiB: Bool
    public let filenameSuffix: String

    public init(
        modelURL: URL,
        outputDirectory: URL,
        inputRootDirectory: URL? = nil,
        scale: UpscaleFactor,
        creativity: CreativityLevel = .balanced,
        format: UpcelloImageFormat? = nil,
        bitDepth: Int? = nil,
        metadataPolicy: MetadataExportPolicy = .default,
        forceStrip512MiB: Bool = false,
        filenameSuffix: String? = nil
    ) {
        self.modelURL = modelURL
        self.outputDirectory = outputDirectory
        self.inputRootDirectory = inputRootDirectory?.standardizedFileURL
        self.scale = scale
        self.creativity = creativity
        self.format = format
        self.bitDepth = bitDepth
        self.metadataPolicy = metadataPolicy
        self.forceStrip512MiB = forceStrip512MiB
        self.filenameSuffix = filenameSuffix ?? "_\(scale.rawValue)x"
    }
}

public struct BatchItemOutcome: Codable, Sendable {
    public let index: Int
    public let totalItems: Int
    public let inputPath: String
    public let outputPath: String?
    public let succeeded: Bool
    public let summary: UpcelloFileUpscaleSummary?
    public let error: String?
}

public struct BatchRunSummary: Codable, Sendable {
    public let totalItems: Int
    public let succeededCount: Int
    public let failedCount: Int
    public let cancelled: Bool
    public let totalGpuMilliseconds: Double
    public let totalWallMilliseconds: Double
    public let items: [BatchItemOutcome]
}

public enum BatchProgressEvent: Sendable {
    case started(totalItems: Int)
    case itemStarted(index: Int, totalItems: Int, inputURL: URL)
    case tileCompleted(itemIndex: Int, totalItems: Int, completedTiles: Int, totalTiles: Int, tileGpuMilliseconds: Double)
    case itemCompleted(BatchItemOutcome)
}

public enum BatchQueueCoordinator {
    private static let directlyWritableExtensions: Set<String> = [
        "png", "jpg", "jpeg", "heic", "heif", "tif", "tiff",
    ]

    /// Expands a list of file and/or directory URLs into sorted, deduplicated supported image URLs.
    /// Optionally resolves symlinks (`resolvingSymlinks: true`) and skips `excludingDirectory`
    /// (preventing recursive batch jobs from ingesting their own output folder).
    public static func discoverImages(
        from inputs: [URL],
        recursive: Bool = false,
        resolvingSymlinks: Bool = false,
        excludingDirectory: URL? = nil
    ) -> [URL] {
        let fm = FileManager.default
        var seen = Set<String>()
        var results: [URL] = []

        let excludedCanonical = excludingDirectory?.resolvingSymlinksInPath().standardizedFileURL.path

        func isInsideExcluded(_ url: URL) -> Bool {
            guard let excl = excludedCanonical else { return false }
            let candidate = url.resolvingSymlinksInPath().standardizedFileURL.path
            let prefix = excl.hasSuffix("/") ? excl : excl + "/"
            return candidate == excl || candidate.hasPrefix(prefix)
        }

        func consider(_ url: URL) {
            let normalized = resolvingSymlinks
                ? url.resolvingSymlinksInPath().standardizedFileURL
                : url.standardizedFileURL
            guard !url.lastPathComponent.hasPrefix("."), !normalized.lastPathComponent.hasPrefix(".") else { return }
            if isInsideExcluded(normalized) { return }
            let isDir = (try? normalized.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false
            guard !isDir else { return }
            let ext = normalized.pathExtension.lowercased()
            guard UpcelloImageIO.supportedImageExtensions.contains(ext) else { return }
            if seen.insert(normalized.path).inserted {
                results.append(normalized)
            }
        }

        for input in inputs {
            guard fm.fileExists(atPath: input.path) else { continue }
            let isDir = (try? input.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false
            if !isDir {
                consider(input)
            } else if recursive {
                if let enumerator = fm.enumerator(
                    at: input,
                    includingPropertiesForKeys: [.isRegularFileKey, .isDirectoryKey],
                    options: [.skipsHiddenFiles]
                ) {
                    for case let child as URL in enumerator {
                        if isInsideExcluded(child) {
                            enumerator.skipDescendants()
                            continue
                        }
                        consider(child)
                    }
                }
            } else if let children = try? fm.contentsOfDirectory(
                at: input,
                includingPropertiesForKeys: [.isRegularFileKey, .isDirectoryKey],
                options: [.skipsHiddenFiles]
            ) {
                for child in children {
                    consider(child)
                }
            }
        }
        return results.sorted { $0.path.localizedStandardCompare($1.path) == .orderedAscending }
    }

    public static func outputURL(for inputURL: URL, config: BatchUpscaleConfiguration) -> URL {
        let stem = inputURL.deletingPathExtension().lastPathComponent
        let ext: String
        if let explicitFormat = config.format {
            ext = (explicitFormat == .jpeg) ? "jpg" : explicitFormat.rawValue
        } else {
            let srcExt = inputURL.pathExtension.lowercased()
            // Normalize RAW, WebP, BMP, and unknown extensions to PNG so file extension always matches bytes
            if directlyWritableExtensions.contains(srcExt) {
                ext = srcExt
            } else {
                ext = "png"
            }
        }

        var targetDir = config.outputDirectory
        if let root = config.inputRootDirectory {
            let rootPath = root.resolvingSymlinksInPath().standardizedFileURL.path
            let parentPath = inputURL.deletingLastPathComponent().resolvingSymlinksInPath().standardizedFileURL.path
            let prefix = rootPath.hasSuffix("/") ? rootPath : rootPath + "/"
            if parentPath.hasPrefix(prefix) {
                let relSubdir = String(parentPath.dropFirst(prefix.count))
                if !relSubdir.isEmpty {
                    targetDir = targetDir.appendingPathComponent(relSubdir, isDirectory: true)
                }
            }
        }

        return targetDir.appendingPathComponent("\(stem)\(config.filenameSuffix).\(ext)", isDirectory: false)
    }

    private static func uniqueOutputURL(
        base candidate: URL,
        inputURL: URL,
        usedPaths: inout Set<String>
    ) -> URL {
        let canonicalInput = inputURL.resolvingSymlinksInPath().standardizedFileURL.path
        var attempt = candidate
        var counter = 2
        let dir = candidate.deletingLastPathComponent()
        let stem = candidate.deletingPathExtension().lastPathComponent
        let ext = candidate.pathExtension
        while true {
            let key = attempt.standardizedFileURL.path
            let canonicalAttempt = attempt.resolvingSymlinksInPath().standardizedFileURL.path
            if !usedPaths.contains(key) && canonicalAttempt != canonicalInput {
                usedPaths.insert(key)
                return attempt
            }
            attempt = dir.appendingPathComponent("\(stem)_\(counter).\(ext)", isDirectory: false)
            counter += 1
        }
    }

    private enum EncodeTaskOutcome: Sendable {
        case completed(BatchItemOutcome)
        case cancelled
    }

    /// Executes a bounded 3-stage cross-image pipeline (`Decode(k+1)` + `GPU(k)` + `Encode(k-1)`)
    /// with strict `inFlight <= 1` decode-ahead and `inFlight <= 1` encode-behind while preserving
    /// deterministic item order, progress events, per-item error isolation, and immediate cancellation.
    public static func runPipelined<Decoded: Sendable, GPUResult: Sendable>(
        inputs: [URL],
        outputURLs: [URL],
        decodeStage: @escaping @Sendable (URL) async throws -> Decoded,
        gpuStage: @escaping @Sendable (
            Int,
            URL,
            URL,
            Decoded,
            @escaping @Sendable (Int, Int, Double) -> Void
        ) async throws -> GPUResult,
        encodeStage: @escaping @Sendable (Int, URL, URL, GPUResult) async throws -> UpcelloFileUpscaleSummary,
        cancelPendingGPUOutput: (@Sendable (GPUResult) -> Void)? = nil,
        onEvent: (@Sendable (BatchProgressEvent) -> Void)? = nil
    ) async -> BatchRunSummary {
        precondition(inputs.count == outputURLs.count, "inputs and outputURLs must have identical counts")
        let wallStart = CFAbsoluteTimeGetCurrent()
        let total = inputs.count
        // Saving reports from its own task, so the lock keeps callers receiving one event at a time.
        let eventLock = OSAllocatedUnfairLock()
        @Sendable func report(_ event: BatchProgressEvent) {
            guard let onEvent else { return }
            eventLock.withLock { onEvent(event) }
        }
        report(.started(totalItems: total))

        var outcomes: [BatchItemOutcome] = []
        outcomes.reserveCapacity(total)
        var succeededCount = 0
        var failedCount = 0
        var totalGpuMs = 0.0
        var wasCancelled = false

        guard total > 0 else {
            let wallMs = (CFAbsoluteTimeGetCurrent() - wallStart) * 1000.0
            return BatchRunSummary(
                totalItems: 0,
                succeededCount: 0,
                failedCount: 0,
                cancelled: Task.isCancelled,
                totalGpuMilliseconds: 0.0,
                totalWallMilliseconds: wallMs,
                items: []
            )
        }

        func startDecodeTask(for url: URL) -> Task<Result<Decoded, Error>, Never> {
            Task.detached(priority: .userInitiated) {
                do {
                    try Task.checkCancellation()
                    let decoded = try await decodeStage(url)
                    return .success(decoded)
                } catch {
                    return .failure(error)
                }
            }
        }

        var pendingDecode: Task<Result<Decoded, Error>, Never>? = nil
        var pendingEncode: Task<EncodeTaskOutcome, Never>? = nil

        func drainPendingEncode() async {
            guard let encTask = pendingEncode else { return }
            pendingEncode = nil
            switch await encTask.value {
            case .completed(let outcome):
                if outcome.succeeded {
                    succeededCount += 1
                    totalGpuMs += outcome.summary?.totalGpuMilliseconds ?? 0.0
                } else {
                    failedCount += 1
                }
                outcomes.append(outcome)
            case .cancelled:
                wasCancelled = true
            }
        }

        func cancelAndDrainPendingTasks() async {
            if let decTask = pendingDecode {
                decTask.cancel()
                _ = await decTask.value
                pendingDecode = nil
            }
            if let encTask = pendingEncode {
                encTask.cancel()
                if case .completed(let outcome) = await encTask.value {
                    if outcome.succeeded {
                        succeededCount += 1
                        totalGpuMs += outcome.summary?.totalGpuMilliseconds ?? 0.0
                    } else {
                        failedCount += 1
                    }
                    outcomes.append(outcome)
                }
                pendingEncode = nil
            }
        }

        if !Task.isCancelled {
            pendingDecode = startDecodeTask(for: inputs[0])
        } else {
            wasCancelled = true
        }

        batchLoop: for idx in 0..<total {
            if wasCancelled || Task.isCancelled {
                wasCancelled = true
                break batchLoop
            }

            let inputURL = inputs[idx]
            let outURL = outputURLs[idx]

            let currentDecodeTask = pendingDecode ?? startDecodeTask(for: inputURL)
            pendingDecode = nil
            let decodeResult = await currentDecodeTask.value

            if Task.isCancelled {
                wasCancelled = true
                break batchLoop
            }

            // Stage 1 prefetch (`inFlight <= 1`): overlap `Decode(idx+1)` with `GPU(idx)` and `Encode(idx-1)`.
            if idx + 1 < total && !Task.isCancelled {
                pendingDecode = startDecodeTask(for: inputs[idx + 1])
            }

            report(.itemStarted(index: idx, totalItems: total, inputURL: inputURL))

            let decoded: Decoded
            switch decodeResult {
            case .success(let value):
                decoded = value
            case .failure(let err):
                if err is CancellationError {
                    wasCancelled = true
                    break batchLoop
                }
                // Preserve strict output order before emitting this item's failure outcome.
                await drainPendingEncode()
                if wasCancelled { break batchLoop }
                failedCount += 1
                let outcome = BatchItemOutcome(
                    index: idx,
                    totalItems: total,
                    inputPath: inputURL.path,
                    outputPath: nil,
                    succeeded: false,
                    summary: nil,
                    error: err.localizedDescription
                )
                outcomes.append(outcome)
                report(.itemCompleted(outcome))
                continue batchLoop
            }

            if wasCancelled { break batchLoop }

            // Stage 2 (`GPU(idx)`): executes sequentially on the single GPU engine actor.
            let gpuResult: GPUResult
            do {
                gpuResult = try await gpuStage(idx, inputURL, outURL, decoded) { completed, totalTiles, tileMs in
                    report(.tileCompleted(
                        itemIndex: idx,
                        totalItems: total,
                        completedTiles: completed,
                        totalTiles: totalTiles,
                        tileGpuMilliseconds: tileMs
                    ))
                }
            } catch is CancellationError {
                wasCancelled = true
                break
            } catch UpcelloEngineError.cancelled {
                wasCancelled = true
                break
            } catch {
                await drainPendingEncode()
                if wasCancelled { break }
                failedCount += 1
                let outcome = BatchItemOutcome(
                    index: idx,
                    totalItems: total,
                    inputPath: inputURL.path,
                    outputPath: nil,
                    succeeded: false,
                    summary: nil,
                    error: error.localizedDescription
                )
                outcomes.append(outcome)
                report(.itemCompleted(outcome))
                continue
            }

            // Enforce strict `inFlight <= 1` encode-behind, which also keeps `.itemCompleted` in order.
            await drainPendingEncode()
            if wasCancelled || Task.isCancelled {
                cancelPendingGPUOutput?(gpuResult)
                wasCancelled = true
                break
            }

            // Stage 3 (`Encode(idx)`): runs concurrently behind `Decode(idx+1)` + `GPU(idx+1)`.
            pendingEncode = Task.detached(priority: .userInitiated) {
                let outcome: BatchItemOutcome
                do {
                    try Task.checkCancellation()
                    let summary = try await encodeStage(idx, inputURL, outURL, gpuResult)
                    outcome = BatchItemOutcome(
                        index: idx,
                        totalItems: total,
                        inputPath: inputURL.path,
                        outputPath: outURL.path,
                        succeeded: true,
                        summary: summary,
                        error: nil
                    )
                } catch is CancellationError {
                    cancelPendingGPUOutput?(gpuResult)
                    return .cancelled
                } catch {
                    cancelPendingGPUOutput?(gpuResult)
                    outcome = BatchItemOutcome(
                        index: idx,
                        totalItems: total,
                        inputPath: inputURL.path,
                        outputPath: nil,
                        succeeded: false,
                        summary: nil,
                        error: error.localizedDescription
                    )
                }
                // Reported as soon as the file is saved, not when the next image leaves the GPU.
                report(.itemCompleted(outcome))
                return .completed(outcome)
            }
        }

        if wasCancelled {
            await cancelAndDrainPendingTasks()
        } else {
            if let strayDecode = pendingDecode {
                strayDecode.cancel()
                _ = await strayDecode.value
                pendingDecode = nil
            }
            await drainPendingEncode()
        }

        let wallMs = (CFAbsoluteTimeGetCurrent() - wallStart) * 1000.0
        return BatchRunSummary(
            totalItems: total,
            succeededCount: succeededCount,
            failedCount: failedCount,
            cancelled: wasCancelled,
            totalGpuMilliseconds: totalGpuMs,
            totalWallMilliseconds: wallMs,
            items: outcomes
        )
    }

    /// Processes all discovered items using a bounded 3-stage cross-image pipeline
    /// (`Decode(k+1)` + `GPU(k)` + `Encode(k-1)`, `inFlight <= 1` per CPU stage) under a single
    /// hot model and exclusive GPU lease.
    public static func run(
        inputs: [URL],
        config: BatchUpscaleConfiguration,
        hostKind: String = "upcello-batch",
        engine: UpcelloInferenceEngine = .shared,
        onEvent: (@Sendable (BatchProgressEvent) -> Void)? = nil
    ) async throws -> BatchRunSummary {
        try FileManager.default.createDirectory(at: config.outputDirectory, withIntermediateDirectories: true)

        let lease = try await EngineHostLease.acquireAsync(hostKind: hostKind)
        defer { lease.release() }

        var usedOutputPaths = Set<String>()
        var outputURLs: [URL] = []
        outputURLs.reserveCapacity(inputs.count)
        for inputURL in inputs {
            let baseOut = outputURL(for: inputURL, config: config)
            outputURLs.append(uniqueOutputURL(base: baseOut, inputURL: inputURL, usedPaths: &usedOutputPaths))
        }

        let colorMode = config.metadataPolicy.colorManagement
        return await runPipelined(
            inputs: inputs,
            outputURLs: outputURLs,
            decodeStage: { inputURL in
                try UpcelloImageIO.decode(url: inputURL, colorManagement: colorMode)
            },
            gpuStage: { _, inputURL, outURL, decoded, onTileProgress in
                let itemWallStart = CFAbsoluteTimeGetCurrent()
                try FileManager.default.createDirectory(
                    at: outURL.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                return try await UpcelloImagePipeline.upscaleDecodedForBatch(
                    decoded: decoded,
                    inputURL: inputURL,
                    outputURL: outURL,
                    modelURL: config.modelURL,
                    scale: config.scale,
                    creativity: config.creativity,
                    requestedBitDepth: config.bitDepth,
                    requestedFormat: config.format,
                    metadataPolicy: config.metadataPolicy,
                    forceStrip512MiB: config.forceStrip512MiB,
                    engine: engine,
                    itemWallStart: itemWallStart,
                    onTileProgress: onTileProgress
                )
            },
            encodeStage: { _, _, _, gpuResult in
                try UpcelloImagePipeline.finishBatchExport(gpuResult)
            },
            cancelPendingGPUOutput: { gpuResult in
                gpuResult.cancelPendingExport()
            },
            onEvent: onEvent
        )
    }
}
