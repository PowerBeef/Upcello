import AppKit
import CoreGraphics
import Foundation
import Observation
import UniformTypeIdentifiers
import UpcelloCore
import UpcelloDesktopCore
import UpcelloEngine
import UpcelloPolicies
import UpcelloUI

public enum MacDestination: String, CaseIterable, Identifiable, Hashable, Sendable {
    case studio = "Studio"
    case batch = "Batch"
    case history = "History"
    case settings = "Settings"

    public var id: String { rawValue }

    public var systemImage: String {
        switch self {
        case .studio: "wand.and.rays"
        case .batch: "square.stack.3d.up"
        case .history: "clock.arrow.trianglehead.counterclockwise.rotate.90"
        case .settings: "slider.horizontal.3"
        }
    }
}

public struct WatchFolderLogEntry: Identifiable, Sendable {
    public let id = UUID()
    public let timestamp: Date
    public let filename: String
    public let message: String
    public let succeeded: Bool
}

@MainActor
@Observable
final class StudioStore {
    let engineStore: EngineStore
    let viewport = ViewportInspectionState()

    var selectedDestination: MacDestination = .studio

    // MARK: - Active Studio Document
    var sourceURL: URL?
    var sourceFilename: String = ""
    var decodedImage: UpcelloDecodedImage?
    var sourceCGImage: CGImage?
    var resultCGImage: CGImage?
    var lastInMemoryResult: UpcelloImagePipeline.InMemoryResult?
    var lastExportURL: URL?
    var isSourceRAW = false

    // MARK: - Upscale & Export Controls
    var scale: UpscaleFactor = .x4
    var creativity: CreativityLevel = .balanced
    var selectedTierID: String = "kandinsky-sr2-studio"
    var exportFormat: UpcelloImageFormat = .png
    var exportBitDepth: Int = 8
    var stripGPS = false
    var useSRGBReference = false
    var includeIPTCDigitalSourceType = true

    // MARK: - Active Inference State (drives GatedGlass performance gate)
    var isProcessing = false
    var completedTiles = 0
    var totalTiles = 0
    var activeTileMs: Double?
    var statusBanner: String?
    var errorMessage: String?

    // MARK: - Model Store State
    var modelStatuses: [InstalledModelStatus] = []
    var downloadingTierID: String?
    var downloadProgress: ModelDownloadProgress?
    var activeLeaseOwner: EngineHostLeaseDescriptor?
    var backupExclusionVerified = false

    // MARK: - Batch & Watch Folder State
    var batchInputs: [URL] = []
    var batchOutputDirectory: URL?
    var batchFormatOverride: UpcelloImageFormat? = nil
    var isRunningBatch = false
    var batchCompletedCount = 0
    var batchTotalCount = 0
    var batchActiveItemName: String?
    var batchOutcomes: [BatchItemOutcome] = []
    var watchFolderURL: URL?
    var isWatchingFolder = false
    var watchLog: [WatchFolderLogEntry] = []

    // MARK: - History State
    var historyEntries: [UpscaleHistoryEntrySnapshot] = []

    private var activeTask: Task<Void, Never>?
    private var downloadTask: Task<Void, Never>?
    private var watchTask: Task<Void, Never>?
    private var folderWatcher: FolderWatcher?
    private var historyStore: UpcelloHistoryStore?

    init(engineStore: EngineStore = EngineStore()) {
        self.engineStore = engineStore
        if case .supported(let defaultTier) = engineStore.eligibility {
            self.selectedTierID = defaultTier
        }
        self.historyStore = try? UpcelloHistoryStore()
    }

    var currentTilePlan: TileGridPlan? {
        guard let decoded = decodedImage else { return nil }
        return TileGridPlanner.plan(
            inputSize: PixelSize(width: decoded.width, height: decoded.height),
            scale: scale.rawValue
        )
    }

    var isAnyGPUWorkActive: Bool {
        isProcessing || isRunningBatch || engineStore.isRunningSmokeCheck
    }

    var estimatedSecondsPerTile: Double {
        switch selectedTierID {
        case ComputeTier.reference.rawValue: 8.3
        case ComputeTier.compact.rawValue: 5.7
        default: 5.6
        }
    }

    var activeMetadataPolicy: MetadataExportPolicy {
        MetadataExportPolicy(
            stripGPS: stripGPS,
            includeIPTCDigitalSourceType: includeIPTCDigitalSourceType,
            colorManagement: useSRGBReference ? .sRGBReference : .wideGamutPreserve
        )
    }

    var hasReadyModel: Bool {
        resolveUsableModelURL() != nil
    }

    var resolvedColorSpaceBadge: String? {
        guard let decoded = decodedImage else { return nil }
        if useSRGBReference { return "sRGB Ref" }
        if let name = decoded.colorSpaceName {
            if name.localizedCaseInsensitiveContains("DisplayP3") || name.localizedCaseInsensitiveContains("Display P3") {
                return "Display P3"
            }
            if name.localizedCaseInsensitiveContains("sRGB") {
                return "sRGB"
            }
            if name.localizedCaseInsensitiveContains("Adobe") {
                return "Adobe RGB"
            }
        }
        return decoded.colorSpaceICCData != nil ? "ICC Profile" : nil
    }

    // MARK: - Lifecycle

    func onLaunch() async {
        // Enforce Guideline 2.23 backup exclusion on launch
        let audit = try? await ModelStore.shared.ensureProtectedDirectory()
        backupExclusionVerified = audit?.succeeded ?? false
        if let psoDir = UpcelloInferenceEngine.defaultPSOArchiveDirectory() {
            _ = StorageProtectionPolicy.enforceRecursiveBackupExclusion(at: psoDir)
        }
        await refreshModelStatuses()
        await refreshHistory()
        activeLeaseOwner = EngineHostLease.currentOwner()
    }

    func refreshModelStatuses() async {
        modelStatuses = await ModelStore.shared.listStatuses(verifyChecksums: false)
        activeLeaseOwner = EngineHostLease.currentOwner()
    }

    func refreshHistory() async {
        guard let store = historyStore else { return }
        if let entries = try? await store.fetchRecent(limit: 120) {
            historyEntries = entries
        }
    }

    func resolveUsableModelURL() -> URL? {
        let fm = FileManager.default
        if let selected = ModelCatalog.entry(id: selectedTierID) {
            let appSupportURL = ModelStore.defaultModelsDirectory().appendingPathComponent(selected.filename)
            if fm.fileExists(atPath: appSupportURL.path) { return appSupportURL }
            let localPacked = URL(fileURLWithPath: fm.currentDirectoryPath)
                .appendingPathComponent("Models/packed/\(selected.filename)")
            if fm.fileExists(atPath: localPacked.path) { return localPacked }
        }
        for entry in ModelCatalog.entries {
            let appSupportURL = ModelStore.defaultModelsDirectory().appendingPathComponent(entry.filename)
            if fm.fileExists(atPath: appSupportURL.path) { return appSupportURL }
            let localPacked = URL(fileURLWithPath: fm.currentDirectoryPath)
                .appendingPathComponent("Models/packed/\(entry.filename)")
            if fm.fileExists(atPath: localPacked.path) { return localPacked }
        }
        return nil
    }

    // MARK: - Document Loading (Open, Drop, Paste)

    func presentOpenPanel() {
        let panel = NSOpenPanel()
        panel.title = "Open Photograph or Artwork"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.image, .rawImage]
        if panel.runModal() == .OK, let url = panel.url {
            loadImage(from: url)
        }
    }

    func loadImage(from url: URL) {
        errorMessage = nil
        statusBanner = nil
        do {
            let decoded = try UpcelloImageIO.decode(url: url, colorManagement: activeMetadataPolicy.colorManagement)
            let cg = try UpcelloImageIO.makeDisplayCGImage(
                rgbHWC: decoded.rgbHWC,
                alphaPlane: decoded.alphaPlane,
                width: decoded.width,
                height: decoded.height,
                colorSpace: decoded.resolvedColorSpace()
            )
            sourceURL = url
            sourceFilename = url.lastPathComponent
            decodedImage = decoded
            sourceCGImage = cg
            resultCGImage = nil
            lastInMemoryResult = nil
            lastExportURL = nil
            isSourceRAW = UpcelloImageIO.supportedRAWExtensions.contains(url.pathExtension.lowercased())
            exportBitDepth = decoded.originalBitDepth >= 16 ? 16 : 8
            viewport.resetView()
            viewport.wipePosition = 0.5
            viewport.isHoldingOriginal = false
            viewport.isFlickerShowingOriginal = false
            viewport.showPreviewCropReticle = false
            selectedDestination = .studio
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func pasteImageFromClipboard() {
        let pb = NSPasteboard.general
        if let urls = pb.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL],
           let first = urls.first,
           UpcelloImageIO.supportedImageExtensions.contains(first.pathExtension.lowercased()) {
            loadImage(from: first)
            return
        }
        guard let image = NSImage(pasteboard: pb),
              let tiff = image.tiffRepresentation,
              let rep = NSBitmapImageRep(data: tiff),
              let pngData = rep.representation(using: .png, properties: [:]) else {
            errorMessage = "Clipboard does not contain a supported image."
            return
        }
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("Upcello-Clipboard-\(Int(Date().timeIntervalSince1970)).png")
        do {
            try pngData.write(to: tmp, options: .atomic)
            loadImage(from: tmp)
            sourceFilename = "Pasted Image.png"
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func clearDocument() {
        cancelInference()
        sourceURL = nil
        sourceFilename = ""
        decodedImage = nil
        sourceCGImage = nil
        resultCGImage = nil
        lastInMemoryResult = nil
        lastExportURL = nil
        statusBanner = nil
        errorMessage = nil
    }

    // MARK: - Studio Inference (Full Upscale & 1-Tile Preview Crop)

    func runFullUpscale() {
        guard !isAnyGPUWorkActive, let decoded = decodedImage else { return }
        guard let modelURL = resolveUsableModelURL() else {
            errorMessage = "No UPCM v1 model is installed yet. Open Settings to download a model tier."
            return
        }
        let plan = TileGridPlanner.plan(
            inputSize: PixelSize(width: decoded.width, height: decoded.height),
            scale: scale.rawValue
        )
        let inputPath = sourceURL?.path ?? sourceFilename
        let chosenScale = scale
        let chosenCreativity = creativity
        let chosenTier = selectedTierID
        let force512 = (chosenTier == ComputeTier.compact.rawValue)

        errorMessage = nil
        statusBanner = nil
        isProcessing = true
        completedTiles = 0
        totalTiles = plan.totalTiles
        activeTileMs = nil
        viewport.showPreviewCropReticle = false

        activeTask = Task { [weak self] in
            guard let self else { return }
            defer {
                self.isProcessing = false
                self.activeTask = nil
                self.activeLeaseOwner = EngineHostLease.currentOwner()
            }

            let lease: EngineHostLease
            do {
                lease = try EngineHostLease.acquire(hostKind: "UpcelloMac", waitTimeoutSeconds: 0.25)
            } catch {
                self.errorMessage = error.localizedDescription
                return
            }
            defer { lease.release() }

            do {
                let result = try await UpcelloImagePipeline.upscaleInMemory(
                    decoded: decoded,
                    inputPath: inputPath,
                    modelURL: modelURL,
                    scale: chosenScale,
                    creativity: chosenCreativity,
                    forceStrip512MiB: force512,
                    onTileProgress: { [weak self = self] completed, total, tileMs in
                        Task { @MainActor in
                            self?.completedTiles = completed
                            self?.totalTiles = total
                            self?.activeTileMs = tileMs
                        }
                    }
                )
                let cg = try UpcelloImageIO.makeDisplayCGImage(
                    rgbHWC: result.rgbHWC,
                    alphaPlane: result.alphaPlane,
                    width: result.width,
                    height: result.height,
                    colorSpace: decoded.resolvedColorSpace()
                )
                self.lastInMemoryResult = result
                self.resultCGImage = cg
                self.viewport.isFlickerShowingOriginal = false
                let sec = result.summary.totalGpuMilliseconds / 1000.0
                self.statusBanner = "Rendered \(result.width)×\(result.height) (\(result.summary.totalTiles) \(result.summary.totalTiles == 1 ? "tile" : "tiles")) in \(sec.formatted(.number.precision(.fractionLength(2)))) s GPU · Ready to export."
            } catch is CancellationError {
                self.statusBanner = "Upscale cancelled."
            } catch UpcelloEngineError.cancelled {
                self.statusBanner = "Upscale cancelled."
            } catch {
                self.errorMessage = error.localizedDescription
            }
        }
    }

    func runPreviewCrop() {
        guard !isAnyGPUWorkActive, let decoded = decodedImage else { return }
        guard let modelURL = resolveUsableModelURL() else {
            errorMessage = "No UPCM v1 model is installed yet. Open Settings to download a model tier."
            return
        }
        let crop = viewport.previewCropPixelOrigin(
            inputWidth: decoded.width,
            inputHeight: decoded.height,
            scale: scale.rawValue
        )
        let inputPath = sourceURL?.path ?? sourceFilename
        let chosenScale = scale
        let chosenCreativity = creativity
        let force512 = (selectedTierID == ComputeTier.compact.rawValue)

        errorMessage = nil
        statusBanner = nil
        isProcessing = true
        completedTiles = 0
        totalTiles = 1
        activeTileMs = nil

        activeTask = Task { [weak self] in
            guard let self else { return }
            defer {
                self.isProcessing = false
                self.activeTask = nil
                self.activeLeaseOwner = EngineHostLease.currentOwner()
            }

            let lease: EngineHostLease
            do {
                lease = try EngineHostLease.acquire(hostKind: "UpcelloMac-Preview", waitTimeoutSeconds: 0.25)
            } catch {
                self.errorMessage = error.localizedDescription
                return
            }
            defer { lease.release() }

            do {
                let result = try await UpcelloImagePipeline.previewCropInMemory(
                    decoded: decoded,
                    inputPath: inputPath,
                    modelURL: modelURL,
                    scale: chosenScale,
                    creativity: chosenCreativity,
                    cropOriginX: crop.x,
                    cropOriginY: crop.y,
                    forceStrip512MiB: force512
                )
                let cg = try UpcelloImageIO.makeDisplayCGImage(
                    rgbHWC: result.rgbHWC,
                    alphaPlane: result.alphaPlane,
                    width: result.width,
                    height: result.height,
                    colorSpace: decoded.resolvedColorSpace()
                )
                self.lastInMemoryResult = result
                self.resultCGImage = cg
                self.viewport.showPreviewCropReticle = true
                self.viewport.isFlickerShowingOriginal = false
                let sec = result.summary.totalGpuMilliseconds / 1000.0
                self.statusBanner = "1-Tile Preview (\(result.width)×\(result.height), Creativity \(chosenCreativity.rawValue)) in \(sec.formatted(.number.precision(.fractionLength(2)))) s GPU."
            } catch is CancellationError {
                self.statusBanner = "Preview cancelled."
            } catch UpcelloEngineError.cancelled {
                self.statusBanner = "Preview cancelled."
            } catch {
                self.errorMessage = error.localizedDescription
            }
        }
    }

    func cancelInference() {
        activeTask?.cancel()
    }

    // MARK: - Atomic Export & Reveal

    func presentExportPanel() {
        guard let result = lastInMemoryResult, let decoded = decodedImage else { return }
        let panel = NSSavePanel()
        panel.title = result.isPreviewCrop ? "Export 1-Tile Preview" : "Export Upscaled Image"
        let baseName = (sourceURL?.deletingPathExtension().lastPathComponent ?? "Upcello")
        let suffix = result.isPreviewCrop ? "_preview_\(scale.rawValue)x" : "_\(scale.rawValue)x"
        let ext = (exportFormat == .jpeg) ? "jpg" : exportFormat.rawValue
        panel.nameFieldStringValue = "\(baseName)\(suffix).\(ext)"
        panel.allowedContentTypes = [exportFormat.utType]
        panel.canCreateDirectories = true

        guard panel.runModal() == .OK, let destURL = panel.url else { return }
        do {
            try UpcelloImageIO.encode(
                rgbHWC: result.rgbHWC,
                width: result.width,
                height: result.height,
                alphaPlane: result.alphaPlane,
                source: decoded,
                to: destURL,
                format: exportFormat,
                bitDepth: exportBitDepth,
                upscaledGainMap: result.gainMap,
                metadataPolicy: activeMetadataPolicy
            )
            lastExportURL = destURL
            statusBanner = "Exported \(destURL.lastPathComponent) (\(exportFormat.rawValue.uppercased()), \(exportBitDepth)-bit)."

            // Record into SwiftData history ledger
            if let store = historyStore {
                let s = result.summary
                let persisted = UpcelloFileUpscaleSummary(
                    inputPath: sourceURL?.path ?? sourceFilename,
                    outputPath: destURL.path,
                    format: exportFormat.rawValue,
                    bitDepth: exportBitDepth,
                    inputWidth: s.inputWidth,
                    inputHeight: s.inputHeight,
                    workingWidth: s.workingWidth,
                    workingHeight: s.workingHeight,
                    outputWidth: result.width,
                    outputHeight: result.height,
                    scale: s.scale,
                    creativity: s.creativity,
                    creativityLabel: s.creativityLabel,
                    wasDownscaledForOutputCap: s.wasDownscaledForOutputCap,
                    preservedICCProfile: s.preservedICCProfile,
                    preservedAlpha: s.preservedAlpha,
                    preservedGainMap: s.preservedGainMap,
                    tierID: s.tierID,
                    heapMiB: s.heapMiB,
                    ringBufferMiB: s.ringBufferMiB,
                    psoArchiveHit: s.psoArchiveHit,
                    psoCompileMilliseconds: s.psoCompileMilliseconds,
                    tileRows: s.tileRows,
                    tileColumns: s.tileColumns,
                    totalTiles: s.totalTiles,
                    vaeEncGpuMilliseconds: s.vaeEncGpuMilliseconds,
                    ditGpuMilliseconds: s.ditGpuMilliseconds,
                    vaeDecGpuMilliseconds: s.vaeDecGpuMilliseconds,
                    tilingGpuMilliseconds: s.tilingGpuMilliseconds,
                    totalGpuMilliseconds: s.totalGpuMilliseconds,
                    totalWallMilliseconds: s.totalWallMilliseconds
                )
                let tier = selectedTierID
                let gps = stripGPS
                Task { [weak self] in
                    _ = try? await store.record(from: persisted, modelTierID: tier, strippedGPS: gps)
                    await self?.refreshHistory()
                }
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func revealLastExportInFinder() {
        if let url = lastExportURL {
            NSWorkspace.shared.activateFileViewerSelecting([url])
        } else if let url = sourceURL {
            NSWorkspace.shared.activateFileViewerSelecting([url])
        }
    }

    // MARK: - Model Management (Settings)

    func downloadModel(id: String) {
        guard downloadingTierID == nil else { return }
        downloadingTierID = id
        downloadProgress = nil
        errorMessage = nil

        downloadTask = Task { [weak self] in
            guard let self else { return }
            defer {
                self.downloadingTierID = nil
                self.downloadTask = nil
            }
            do {
                _ = try await ModelStore.shared.installModel(
                    id: id,
                    onProgress: { [weak self = self] prog in
                        Task { @MainActor in
                            self?.downloadProgress = prog
                        }
                    }
                )
                self.selectedTierID = id
                await self.refreshModelStatuses()
                self.statusBanner = "Installed and verified \(id)."
            } catch is CancellationError {
                self.statusBanner = "Download paused — partial progress preserved."
                await self.refreshModelStatuses()
            } catch {
                self.errorMessage = error.localizedDescription
                await self.refreshModelStatuses()
            }
        }
    }

    func cancelModelDownload() {
        downloadTask?.cancel()
    }

    func removeModel(id: String) async {
        do {
            try await ModelStore.shared.removeModel(id: id)
            await refreshModelStatuses()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func verifyModel(id: String) async {
        do {
            let res = try await ModelStore.shared.verifyInstalledModel(id: id)
            statusBanner = "SHA-256 verified (\(res.sha256.prefix(12))…)."
            await refreshModelStatuses()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    // MARK: - Batch Queue & Watch Folder

    func presentBatchAddPanel() {
        let panel = NSOpenPanel()
        panel.title = "Add Images or Folders to Batch Queue"
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        if panel.runModal() == .OK {
            addBatchURLs(panel.urls)
        }
    }

    func addBatchURLs(_ urls: [URL]) {
        let discovered = BatchQueueCoordinator.discoverImages(from: urls, recursive: false)
        var existing = Set(batchInputs.map(\.path))
        for u in discovered where existing.insert(u.path).inserted {
            batchInputs.append(u)
        }
        if batchOutputDirectory == nil, let firstParent = batchInputs.first?.deletingLastPathComponent() {
            batchOutputDirectory = firstParent.appendingPathComponent("Upcello-Upscaled", isDirectory: true)
        }
    }

    func presentBatchOutputDirectoryPanel() {
        let panel = NSOpenPanel()
        panel.title = "Choose Batch Output Folder"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        if panel.runModal() == .OK, let dir = panel.url {
            batchOutputDirectory = dir
        }
    }

    func runBatchQueue() {
        guard !isAnyGPUWorkActive, !batchInputs.isEmpty else { return }
        guard let modelURL = resolveUsableModelURL() else {
            errorMessage = "No UPCM v1 model is installed yet. Download one in Settings."
            return
        }
        let outDir = batchOutputDirectory
            ?? batchInputs[0].deletingLastPathComponent().appendingPathComponent("Upcello-Upscaled", isDirectory: true)
        let cfg = BatchUpscaleConfiguration(
            modelURL: modelURL,
            outputDirectory: outDir,
            scale: scale,
            creativity: creativity,
            format: batchFormatOverride,
            bitDepth: nil,
            metadataPolicy: activeMetadataPolicy,
            forceStrip512MiB: selectedTierID == ComputeTier.compact.rawValue
        )
        let inputs = batchInputs
        let tier = selectedTierID
        let gps = stripGPS

        isRunningBatch = true
        batchOutcomes = []
        batchCompletedCount = 0
        batchTotalCount = inputs.count
        batchActiveItemName = nil
        errorMessage = nil

        activeTask = Task { [weak self] in
            guard let self else { return }
            defer {
                self.isRunningBatch = false
                self.activeTask = nil
                self.batchActiveItemName = nil
            }
            do {
                let summary = try await BatchQueueCoordinator.run(
                    inputs: inputs,
                    config: cfg,
                    hostKind: "UpcelloMac-Batch",
                    onEvent: { [weak self = self] event in
                        Task { @MainActor in
                            guard let self else { return }
                            switch event {
                            case .started(let total):
                                self.batchTotalCount = total
                            case .itemStarted(_, _, let url):
                                self.batchActiveItemName = url.lastPathComponent
                                self.completedTiles = 0
                            case .tileCompleted(_, _, let done, let total, let tileMs):
                                self.completedTiles = done
                                self.totalTiles = total
                                self.activeTileMs = tileMs
                            case .itemCompleted(let outcome):
                                self.batchOutcomes.append(outcome)
                                self.batchCompletedCount = self.batchOutcomes.count
                            }
                        }
                    }
                )
                if let store = self.historyStore {
                    for item in summary.items where item.succeeded {
                        if let s = item.summary {
                            _ = try? await store.record(from: s, modelTierID: tier, strippedGPS: gps)
                        }
                    }
                    await self.refreshHistory()
                }
                self.statusBanner = "Batch finished: \(summary.succeededCount)/\(summary.totalItems) succeeded."
            } catch {
                self.errorMessage = error.localizedDescription
            }
        }
    }

    func toggleWatchFolder() {
        if isWatchingFolder {
            stopWatchFolder()
            return
        }
        let panel = NSOpenPanel()
        panel.title = "Choose Watch Folder for Automatic Upscaling"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        guard panel.runModal() == .OK, let dir = panel.url else { return }
        startWatchFolder(at: dir)
    }

    func startWatchFolder(at directory: URL) {
        stopWatchFolder()
        guard let modelURL = resolveUsableModelURL() else {
            errorMessage = "Install a model tier in Settings before enabling Watch Folder."
            return
        }
        let watcher = FolderWatcher(directoryURL: directory)
        do {
            let stream = try watcher.start(seedExistingAsProcessed: true)
            folderWatcher = watcher
            watchFolderURL = directory
            isWatchingFolder = true

            let outDir = directory.appendingPathComponent("Upcello-Output", isDirectory: true)
            watchTask = Task { [weak self] in
                for await incomingURL in stream {
                    guard let self, !Task.isCancelled else { break }
                    let cfg = BatchUpscaleConfiguration(
                        modelURL: modelURL,
                        outputDirectory: outDir,
                        scale: self.scale,
                        creativity: self.creativity,
                        format: self.batchFormatOverride,
                        metadataPolicy: self.activeMetadataPolicy,
                        forceStrip512MiB: self.selectedTierID == ComputeTier.compact.rawValue
                    )
                    do {
                        let summary = try await BatchQueueCoordinator.run(
                            inputs: [incomingURL],
                            config: cfg,
                            hostKind: "UpcelloMac-Watch"
                        )
                        let ok = summary.succeededCount == 1
                        let msg = ok
                            ? "Upscaled → \(summary.items.first?.outputPath.map { URL(fileURLWithPath: $0).lastPathComponent } ?? "output")"
                            : (summary.items.first?.error ?? "Failed")
                        self.watchLog.insert(
                            WatchFolderLogEntry(timestamp: Date(), filename: incomingURL.lastPathComponent, message: msg, succeeded: ok),
                            at: 0
                        )
                        if ok, let s = summary.items.first?.summary, let store = self.historyStore {
                            _ = try? await store.record(from: s, modelTierID: self.selectedTierID, strippedGPS: self.stripGPS)
                            await self.refreshHistory()
                        }
                    } catch {
                        self.watchLog.insert(
                            WatchFolderLogEntry(timestamp: Date(), filename: incomingURL.lastPathComponent, message: error.localizedDescription, succeeded: false),
                            at: 0
                        )
                    }
                }
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func stopWatchFolder() {
        watchTask?.cancel()
        watchTask = nil
        folderWatcher?.stop()
        folderWatcher = nil
        isWatchingFolder = false
    }

    // MARK: - History Actions

    func deleteHistoryEntry(id: UUID) async {
        guard let store = historyStore else { return }
        try? await store.delete(id: id)
        await refreshHistory()
    }

    func stepCreativity(delta: Int) {
        let nextVal = min(max(0, creativity.rawValue + delta), 8)
        if let next = CreativityLevel(rawValue: nextVal) {
            creativity = next
        }
    }
}
