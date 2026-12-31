import Foundation
import UpcelloCore
import UpcelloDesktopCore
import UpcelloEngine
import UpcelloPolicies

/// One in-memory render of the open document: the full image, or a single preview tile when `previewOrigin` is set.
struct StudioRenderRequest: Sendable {
    struct PixelOrigin: Equatable, Sendable {
        let x: Int
        let y: Int
    }

    let decoded: UpcelloDecodedImage
    let inputPath: String
    let modelURL: URL
    let scale: UpscaleFactor
    let creativity: CreativityLevel
    let previewOrigin: PixelOrigin?
}

/// The model and engine calls `StudioStore` depends on. The app always uses `.live`.
/// Unit tests supply their own closures, so cancelling and queueing are checked without a model.
struct StudioEngineClient: Sendable {
    typealias TileProgress = @Sendable (_ completed: Int, _ total: Int, _ milliseconds: Double) -> Void
    typealias BatchProgress = @Sendable (BatchProgressEvent) -> Void

    var studioModelURL: @Sendable () -> URL?
    var acquireLease: @Sendable (_ hostKind: String) async throws -> EngineHostLease
    var render: @Sendable (StudioRenderRequest, @escaping TileProgress) async throws -> UpcelloImagePipeline.InMemoryResult
    var runBatch: @Sendable ([URL], BatchUpscaleConfiguration, _ hostKind: String, @escaping BatchProgress) async throws -> BatchRunSummary

    static let live = StudioEngineClient(
        studioModelURL: { installedURL(for: ModelCatalog.entry(for: .studio)) },
        acquireLease: { hostKind in
            try await EngineHostLease.acquireAsync(hostKind: hostKind, waitTimeoutSeconds: 0.25)
        },
        render: { request, onTileProgress in
            if let origin = request.previewOrigin {
                return try await UpcelloImagePipeline.previewCropInMemory(
                    decoded: request.decoded,
                    inputPath: request.inputPath,
                    modelURL: request.modelURL,
                    scale: request.scale,
                    creativity: request.creativity,
                    cropOriginX: origin.x,
                    cropOriginY: origin.y
                )
            }
            return try await UpcelloImagePipeline.upscaleInMemory(
                decoded: request.decoded,
                inputPath: request.inputPath,
                modelURL: request.modelURL,
                scale: request.scale,
                creativity: request.creativity,
                onTileProgress: onTileProgress
            )
        },
        runBatch: { inputs, config, hostKind, onEvent in
            try await BatchQueueCoordinator.run(inputs: inputs, config: config, hostKind: hostKind, onEvent: onEvent)
        }
    )

    /// Returns the local URL for `entry` if installed in Application Support or a workspace checkout.
    static func installedURL(for entry: ModelCatalogEntry) -> URL? {
        let fm = FileManager.default
        let appSupportURL = ModelStore.defaultModelsDirectory().appendingPathComponent(entry.filename)
        if fm.fileExists(atPath: appSupportURL.path) { return appSupportURL }
        let localPacked = URL(fileURLWithPath: fm.currentDirectoryPath)
            .appendingPathComponent("Models/packed/\(entry.filename)")
        if fm.fileExists(atPath: localPacked.path) { return localPacked }
        return nil
    }
}
