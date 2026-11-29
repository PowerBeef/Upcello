import Foundation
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

    /// Processes all discovered items sequentially under a single loaded model and exclusive GPU lease.
    public static func run(
        inputs: [URL],
        config: BatchUpscaleConfiguration,
        hostKind: String = "upcello-batch",
        engine: UpcelloInferenceEngine = .shared,
        onEvent: (@Sendable (BatchProgressEvent) -> Void)? = nil
    ) async throws -> BatchRunSummary {
        let wallStart = CFAbsoluteTimeGetCurrent()
        try FileManager.default.createDirectory(at: config.outputDirectory, withIntermediateDirectories: true)

        let lease = try await EngineHostLease.acquireAsync(hostKind: hostKind)
        defer { lease.release() }

        let total = inputs.count
        onEvent?(.started(totalItems: total))

        var outcomes: [BatchItemOutcome] = []
        outcomes.reserveCapacity(total)
        var usedOutputPaths = Set<String>()
        var succeededCount = 0
        var failedCount = 0
        var totalGpuMs = 0.0
        var wasCancelled = false

        for (idx, inputURL) in inputs.enumerated() {
            if Task.isCancelled {
                wasCancelled = true
                break
            }
            onEvent?(.itemStarted(index: idx, totalItems: total, inputURL: inputURL))
            let baseOut = outputURL(for: inputURL, config: config)
            let outURL = uniqueOutputURL(base: baseOut, inputURL: inputURL, usedPaths: &usedOutputPaths)
            do {
                try FileManager.default.createDirectory(
                    at: outURL.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                let summary = try await UpcelloImagePipeline.upscaleFile(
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
                    onTileProgress: { completed, totalTiles, tileMs in
                        onEvent?(.tileCompleted(
                            itemIndex: idx,
                            totalItems: total,
                            completedTiles: completed,
                            totalTiles: totalTiles,
                            tileGpuMilliseconds: tileMs
                        ))
                    }
                )
                succeededCount += 1
                totalGpuMs += summary.totalGpuMilliseconds
                let outcome = BatchItemOutcome(
                    index: idx,
                    totalItems: total,
                    inputPath: inputURL.path,
                    outputPath: outURL.path,
                    succeeded: true,
                    summary: summary,
                    error: nil
                )
                outcomes.append(outcome)
                onEvent?(.itemCompleted(outcome))
            } catch is CancellationError {
                wasCancelled = true
                break
            } catch UpcelloEngineError.cancelled {
                wasCancelled = true
                break
            } catch {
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
                onEvent?(.itemCompleted(outcome))
            }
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
}
