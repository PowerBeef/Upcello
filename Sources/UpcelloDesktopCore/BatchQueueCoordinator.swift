import Foundation
import UpcelloCore
import UpcelloEngine
import UpcelloPolicies

public struct BatchUpscaleConfiguration: Sendable {
    public let modelURL: URL
    public let outputDirectory: URL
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
    /// Expands a list of file and/or directory URLs into sorted, deduplicated supported image URLs.
    public static func discoverImages(from inputs: [URL], recursive: Bool = false) -> [URL] {
        let fm = FileManager.default
        var seen = Set<String>()
        var results: [URL] = []

        func consider(_ url: URL) {
            let std = url.standardizedFileURL
            guard !std.lastPathComponent.hasPrefix(".") else { return }
            let ext = std.pathExtension.lowercased()
            guard UpcelloImageIO.supportedImageExtensions.contains(ext) else { return }
            if seen.insert(std.path).inserted {
                results.append(std)
            }
        }

        for input in inputs {
            guard fm.fileExists(atPath: input.path) else { continue }
            let isDir = (try? input.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false
            if !isDir {
                consider(input)
            } else if recursive {
                if let enumerator = fm.enumerator(at: input, includingPropertiesForKeys: [.isRegularFileKey], options: [.skipsHiddenFiles]) {
                    for case let child as URL in enumerator {
                        consider(child)
                    }
                }
            } else if let children = try? fm.contentsOfDirectory(at: input, includingPropertiesForKeys: [.isRegularFileKey], options: [.skipsHiddenFiles]) {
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
            if UpcelloImageIO.supportedRAWExtensions.contains(srcExt) || srcExt.isEmpty {
                ext = "png"
            } else {
                ext = srcExt
            }
        }
        return config.outputDirectory.appendingPathComponent("\(stem)\(config.filenameSuffix).\(ext)", isDirectory: false)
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

        let lease = try EngineHostLease.acquire(hostKind: hostKind)
        defer { lease.release() }

        let total = inputs.count
        onEvent?(.started(totalItems: total))

        var outcomes: [BatchItemOutcome] = []
        outcomes.reserveCapacity(total)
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
            let outURL = outputURL(for: inputURL, config: config)
            do {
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
