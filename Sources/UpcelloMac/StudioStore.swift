import AppKit
import CoreGraphics
import Foundation
import Observation
import SwiftUI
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

    public var accessibilityIdentifier: String {
        switch self {
        case .studio: "sidebar_studio"
        case .batch: "sidebar_batch"
        case .history: "sidebar_history"
        case .settings: "sidebar_settings"
        }
    }
}

public enum MacSettingsCategory: String, CaseIterable, Identifiable, Hashable, Sendable {
    case modelsStorage
    case exportColor
    case privacyMetadata
    case cliMCP
    case diagnostics

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .modelsStorage: "Models & Storage"
        case .exportColor: "Export & Color"
        case .privacyMetadata: "Privacy & Metadata"
        case .cliMCP: "CLI & MCP"
        case .diagnostics: "Performance & Diagnostics"
        }
    }

    public var systemImage: String {
        switch self {
        case .modelsStorage: "shippingbox"
        case .exportColor: "paintpalette"
        case .privacyMetadata: "hand.raised"
        case .cliMCP: "terminal"
        case .diagnostics: "cpu"
        }
    }

    public var tint: Color {
        switch self {
        case .modelsStorage: UpcelloTheme.Brand.prism
        case .exportColor: UpcelloTheme.Brand.glacier
        case .privacyMetadata: UpcelloTheme.Brand.rose
        case .cliMCP: UpcelloTheme.Brand.gold
        case .diagnostics: UpcelloTheme.Brand.silver
        }
    }
}

public struct WatchFolderLogEntry: Identifiable, Sendable {
    public enum Status: Sendable {
        case waiting
        case upscaling
        case succeeded
        case cancelled
        case failed
    }

    public let id = UUID()
    public let timestamp: Date
    public let filename: String
    public var message: String
    public var status: Status
}

/// Work that has the GPU engine. A job stays active until the engine has let go of it, including while it is
/// being cancelled, so nothing else can start too early and the job can still report what it finished.
struct EngineJob: Identifiable, Sendable {
    enum Kind: Sendable {
        case upscale
        case preview
        case batch
        case watchItem
    }

    let id = UUID()
    let kind: Kind
    var isCancelling = false
}

/// The outcome of the last batch, shown on the Batch screen.
struct BatchNotice: Equatable, Sendable {
    let message: String
    let isError: Bool
}

/// What the user would lose by quitting now.
struct QuitWarning: Equatable, Sendable {
    let title: String
    let message: String
}

@MainActor
@Observable
final class StudioStore {
    private enum PrefKeys {
        static let exportFormat = "upcello.pref.exportFormat"
        static let exportBitDepth = "upcello.pref.exportBitDepth"
        static let stripGPS = "upcello.pref.stripGPS"
        static let useSRGBReference = "upcello.pref.useSRGBReference"
        static let includeIPTC = "upcello.pref.includeIPTCDigitalSourceType"
        static let enableDetailedTelemetry = "upcello.pref.enableDetailedTelemetry"
    }

    let engineStore: EngineStore
    let viewport = ViewportInspectionState()

    var selectedDestination: MacDestination = .studio
    var selectedSettingsCategory: MacSettingsCategory? = nil
    var highlightedTierID: String? = nil

    // MARK: - Active Studio Document
    var sourceURL: URL?
    var sourceFilename: String = ""
    var decodedImage: UpcelloDecodedImage?
    var sourceCGImage: CGImage?
    var resultCGImage: CGImage?
    var lastInMemoryResult: UpcelloImagePipeline.InMemoryResult?
    var lastExportURL: URL?
    var isSourceRAW = false
    var isLoadingImage = false
    var isExporting = false

    // MARK: - Upscale & Export Controls (UserDefaults-backed)
    var scale: UpscaleFactor = .x4
    var creativity: CreativityLevel = .balanced
    let studioID = ComputeTier.studio.rawValue
    var exportFormat: UpcelloImageFormat = .png {
        didSet {
            if !isRestoringPrefs {
                UserDefaults.standard.set(exportFormat.rawValue, forKey: PrefKeys.exportFormat)
            }
        }
    }
    var exportBitDepth: Int = 8 {
        didSet {
            if !isRestoringPrefs {
                UserDefaults.standard.set(exportBitDepth, forKey: PrefKeys.exportBitDepth)
            }
        }
    }
    var stripGPS = false {
        didSet {
            if !isRestoringPrefs {
                UserDefaults.standard.set(stripGPS, forKey: PrefKeys.stripGPS)
            }
        }
    }
    var useSRGBReference = false {
        didSet {
            if !isRestoringPrefs {
                UserDefaults.standard.set(useSRGBReference, forKey: PrefKeys.useSRGBReference)
                // Re-decode currently open image so color mode takes effect immediately
                if let url = sourceURL, !isProcessing, !isLoadingImage {
                    let preservedName = sourceFilename
                    loadImage(from: url, displayFilenameOverride: preservedName)
                }
            }
        }
    }
    var includeIPTCDigitalSourceType = true {
        didSet {
            if !isRestoringPrefs {
                UserDefaults.standard.set(includeIPTCDigitalSourceType, forKey: PrefKeys.includeIPTC)
            }
        }
    }
    var enableDetailedTelemetry = false {
        didSet {
            if !isRestoringPrefs {
                UserDefaults.standard.set(enableDetailedTelemetry, forKey: PrefKeys.enableDetailedTelemetry)
                let enabled = enableDetailedTelemetry
                Task {
                    await UpcelloInferenceEngine.shared.setProfilingEnabled(enabled)
                }
            }
        }
    }

    // MARK: - Active Inference State (drives GatedGlass performance gate)
    private(set) var activeJob: EngineJob?
    var isProcessing: Bool { activeJob?.kind == .upscale || activeJob?.kind == .preview }
    var isRunningBatch: Bool { activeJob?.kind == .batch }
    var isRunningWatchItem: Bool { activeJob?.kind == .watchItem }
    var isCancelling: Bool { activeJob?.isCancelling ?? false }
    var canCancelActiveJob: Bool { activeJob != nil && !isCancelling }
    var completedTiles = 0
    var totalTiles = 0
    var activeTileMs: Double?
    var statusBanner: String?
    var errorMessage: String?

    // MARK: - Model Store & CLI/MCP State
    var modelStatuses: [InstalledModelStatus] = []
    var storageSummary: ModelStorageSummary?
    var downloadingTierID: String?
    var downloadProgress: ModelDownloadProgress?
    var verifyingTierID: String?
    var verifyProgress: Double = 0
    var activeLeaseOwner: EngineHostLeaseDescriptor?
    var backupExclusionVerified = false
    var cliInstalledPath: String?
    var cliInstallMessage: String?
    var mcpCopiedBanner = false

    // MARK: - Batch & Watch Folder State
    var batchInputs: [URL] = []
    var batchOutputDirectory: URL?
    var batchFormatOverride: UpcelloImageFormat? = nil
    var batchCompletedCount = 0
    var batchTotalCount = 0
    var batchActiveItemName: String?
    var batchOutcomes: [BatchItemOutcome] = []
    var batchNotice: BatchNotice?
    var watchFolderURL: URL?
    var isWatchingFolder = false
    var watchLog: [WatchFolderLogEntry] = []

    // MARK: - History State
    var historyEntries: [UpscaleHistoryEntrySnapshot] = []
    var historySearchText: String = ""

    private var isRestoringPrefs = false
    private var loadGeneration: UInt64 = 0
    private var resultID = UUID()
    private var exportingResultID: UUID?
    private var exportedResultID: UUID?
    private var lastClipboardTempURL: URL?
    private var activeTask: Task<Void, Never>?
    private var loadTask: Task<Void, Never>?
    private var exportTask: Task<Void, Never>?
    private var downloadTask: Task<Void, Never>?
    private var watchTask: Task<Void, Never>?
    private var watchItemTask: Task<BatchRunSummary, any Error>?
    private var folderWatcher: FolderWatcher?
    private let historyStore: UpcelloHistoryStore?
    private let engine: StudioEngineClient
    private let watchRetryInterval: Duration

    init(
        engineStore: EngineStore = EngineStore(),
        engine: StudioEngineClient = .live,
        historyStore: UpcelloHistoryStore? = try? UpcelloHistoryStore(),
        watchRetryInterval: Duration = .seconds(2)
    ) {
        self.engineStore = engineStore
        self.engine = engine
        self.historyStore = historyStore
        self.watchRetryInterval = watchRetryInterval
        self.isRestoringPrefs = true
        let defaults = UserDefaults.standard
        if let rawFmt = defaults.string(forKey: PrefKeys.exportFormat),
           let fmt = UpcelloImageFormat(rawValue: rawFmt) {
            self.exportFormat = fmt
        }
        let savedBits = defaults.integer(forKey: PrefKeys.exportBitDepth)
        if savedBits == 8 || savedBits == 16 {
            self.exportBitDepth = savedBits
        }
        if defaults.object(forKey: PrefKeys.stripGPS) != nil {
            self.stripGPS = defaults.bool(forKey: PrefKeys.stripGPS)
        }
        if defaults.object(forKey: PrefKeys.useSRGBReference) != nil {
            self.useSRGBReference = defaults.bool(forKey: PrefKeys.useSRGBReference)
        }
        if defaults.object(forKey: PrefKeys.includeIPTC) != nil {
            self.includeIPTCDigitalSourceType = defaults.bool(forKey: PrefKeys.includeIPTC)
        }
        if defaults.object(forKey: PrefKeys.enableDetailedTelemetry) != nil {
            self.enableDetailedTelemetry = defaults.bool(forKey: PrefKeys.enableDetailedTelemetry)
        }
        self.isRestoringPrefs = false
    }

    var currentTilePlan: TileGridPlan? {
        guard let decoded = decodedImage else { return nil }
        return TileGridPlanner.plan(
            inputSize: PixelSize(width: decoded.width, height: decoded.height),
            scale: scale.rawValue
        )
    }

    var isAnyGPUWorkActive: Bool {
        activeJob != nil || engineStore.isRunningSmokeCheck
    }

    var filteredHistoryEntries: [UpscaleHistoryEntrySnapshot] {
        let q = historySearchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return historyEntries }
        return historyEntries.filter { entry in
            entry.inputFilename.lowercased().contains(q)
                || entry.outputPath.lowercased().contains(q)
                || entry.format.lowercased().contains(q)
                || entry.modelTierID.lowercased().contains(q)
                || "x\(entry.scale)".contains(q)
                || "×\(entry.scale)".contains(q)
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
        studioURL != nil
    }

    func openSettings(category: MacSettingsCategory? = nil, highlightTier: String? = nil) {
        selectedDestination = .settings
        selectedSettingsCategory = category
        highlightedTierID = highlightTier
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
        await UpcelloInferenceEngine.shared.setProfilingEnabled(enableDetailedTelemetry)
        await refreshModelStatuses()
        await refreshHistory()
        await engineStore.refreshLastKernelProfile()
        activeLeaseOwner = EngineHostLease.currentOwner()
    }

    func refreshModelStatuses() async {
        modelStatuses = await ModelStore.shared.listStatuses(verifyChecksums: false)
        storageSummary = await ModelStore.shared.storageSummary()
        activeLeaseOwner = EngineHostLease.currentOwner()
        refreshCLIStatus()
    }

    func refreshHistory() async {
        guard let store = historyStore else { return }
        if let entries = try? await store.fetchRecent(limit: 120) {
            historyEntries = entries
        }
    }

    private var studioURL: URL? {
        engine.studioModelURL()
    }

    // MARK: - Document Loading (Open, Drop, Paste — Off-MainActor Decode)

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

    func loadImage(from url: URL, displayFilenameOverride: String? = nil, isTemporaryClipboardFile: Bool = false) {
        cancelDocumentRender()
        loadTask?.cancel()
        loadGeneration &+= 1
        let gen = loadGeneration

        if !isTemporaryClipboardFile, let oldClip = lastClipboardTempURL, oldClip != url {
            try? FileManager.default.removeItem(at: oldClip)
            lastClipboardTempURL = nil
        } else if isTemporaryClipboardFile {
            if let oldClip = lastClipboardTempURL, oldClip != url {
                try? FileManager.default.removeItem(at: oldClip)
            }
            lastClipboardTempURL = url
        }

        let colorMode = activeMetadataPolicy.colorManagement
        let rawExt = UpcelloImageIO.supportedRAWExtensions.contains(url.pathExtension.lowercased())
        errorMessage = nil
        statusBanner = nil
        isLoadingImage = true
        selectedDestination = .studio

        loadTask = Task { [weak self] in
            do {
                let (decoded, cg) = try await Task.detached(priority: .userInitiated) {
                    let dec = try UpcelloImageIO.decode(url: url, colorManagement: colorMode)
                    let img = try UpcelloImageIO.makeDisplayCGImage(
                        rgbHWC: dec.rgbHWC,
                        alphaPlane: dec.alphaPlane,
                        width: dec.width,
                        height: dec.height,
                        colorSpace: dec.resolvedColorSpace()
                    )
                    return (dec, img)
                }.value

                guard let self, self.loadGeneration == gen, !Task.isCancelled else { return }
                self.sourceURL = url
                self.sourceFilename = displayFilenameOverride ?? url.lastPathComponent
                self.decodedImage = decoded
                self.sourceCGImage = cg
                self.resultCGImage = nil
                self.lastInMemoryResult = nil
                self.lastExportURL = nil
                self.isSourceRAW = rawExt
                self.viewport.resetView()
                self.viewport.wipePosition = 0.5
                self.viewport.isHoldingOriginal = false
                self.viewport.isFlickerShowingOriginal = false
                self.viewport.showPreviewCropReticle = false
                self.isLoadingImage = false
            } catch is CancellationError {
                guard let self, self.loadGeneration == gen else { return }
                self.isLoadingImage = false
            } catch {
                guard let self, self.loadGeneration == gen else { return }
                self.isLoadingImage = false
                self.errorMessage = error.localizedDescription
            }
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
            .appendingPathComponent("Upcello-Clipboard-\(UUID().uuidString).png")
        do {
            try pngData.write(to: tmp, options: .atomic)
            loadImage(from: tmp, displayFilenameOverride: "Pasted Image.png", isTemporaryClipboardFile: true)
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func clearDocument() {
        cancelDocumentRender()
        loadTask?.cancel()
        loadGeneration &+= 1
        if let oldClip = lastClipboardTempURL {
            try? FileManager.default.removeItem(at: oldClip)
            lastClipboardTempURL = nil
        }
        sourceURL = nil
        sourceFilename = ""
        decodedImage = nil
        sourceCGImage = nil
        resultCGImage = nil
        lastInMemoryResult = nil
        lastExportURL = nil
        statusBanner = nil
        errorMessage = nil
        isLoadingImage = false
    }

    func zoomToOneToOne() {
        guard let decoded = decodedImage else { return }
        let outSize: CGSize
        if let plan = currentTilePlan {
            outSize = CGSize(width: CGFloat(plan.outputSize.width), height: CGFloat(plan.outputSize.height))
        } else if let res = lastInMemoryResult, !res.isPreviewCrop {
            outSize = CGSize(width: CGFloat(res.width), height: CGFloat(res.height))
        } else {
            outSize = CGSize(width: CGFloat(decoded.width * scale.rawValue), height: CGFloat(decoded.height * scale.rawValue))
        }
        let vpSize = (viewport.lastViewportPointSize.width > 10 && viewport.lastViewportPointSize.height > 10)
            ? viewport.lastViewportPointSize
            : CGSize(width: 960, height: 640)
        let backing = max(1.0, viewport.lastBackingScaleFactor)
        viewport.applyZoomPreset(
            .oneToOne,
            imagePixelSize: outSize,
            viewportPointSize: vpSize,
            backingScaleFactor: backing
        )
    }

    // MARK: - Studio Inference (Full Upscale & 1-Tile Preview Crop)

    func runFullUpscale() {
        guard !isAnyGPUWorkActive, !isLoadingImage, let decoded = decodedImage else { return }
        guard let modelURL = studioURL else {
            errorMessage = "Download Studio in Settings before upscaling."
            return
        }
        let plan = TileGridPlanner.plan(
            inputSize: PixelSize(width: decoded.width, height: decoded.height),
            scale: scale.rawValue
        )

        // Release any previous 8K in-memory RGB buffer before allocating the next upscale output!
        lastInMemoryResult = nil
        resultCGImage = nil
        viewport.showPreviewCropReticle = false

        startRender(
            StudioRenderRequest(
                decoded: decoded,
                inputPath: sourceURL?.path ?? sourceFilename,
                modelURL: modelURL,
                scale: scale,
                creativity: creativity,
                previewOrigin: nil
            ),
            kind: .upscale,
            hostKind: "UpcelloMac",
            expectedTiles: plan.totalTiles,
            cancelledBanner: "Upscale cancelled."
        ) { store, result in
            store.viewport.isFlickerShowingOriginal = false
            let sec = result.summary.totalGpuMilliseconds / 1000.0
            store.statusBanner = "Rendered \(result.width)×\(result.height) (\(result.summary.totalTiles) \(result.summary.totalTiles == 1 ? "tile" : "tiles")) in \(sec.formatted(.number.precision(.fractionLength(2)))) s GPU · Ready to export."
        }
    }

    func runPreviewCrop() {
        guard !isAnyGPUWorkActive, !isLoadingImage, let decoded = decodedImage else { return }
        guard let modelURL = studioURL else {
            errorMessage = "Download Studio in Settings before upscaling."
            return
        }
        let crop = viewport.previewCropPixelOrigin(
            inputWidth: decoded.width,
            inputHeight: decoded.height,
            scale: scale.rawValue
        )
        let chosenCreativity = creativity

        startRender(
            StudioRenderRequest(
                decoded: decoded,
                inputPath: sourceURL?.path ?? sourceFilename,
                modelURL: modelURL,
                scale: scale,
                creativity: chosenCreativity,
                previewOrigin: StudioRenderRequest.PixelOrigin(x: crop.x, y: crop.y)
            ),
            kind: .preview,
            hostKind: "UpcelloMac-Preview",
            expectedTiles: 1,
            cancelledBanner: "Preview cancelled."
        ) { store, result in
            store.viewport.showPreviewCropReticle = true
            store.viewport.isFlickerShowingOriginal = false
            let sec = result.summary.totalGpuMilliseconds / 1000.0
            store.statusBanner = "1-Tile Preview (\(result.width)×\(result.height), Creativity \(chosenCreativity.rawValue)) in \(sec.formatted(.number.precision(.fractionLength(2)))) s GPU."
        }
    }

    private func startRender(
        _ request: StudioRenderRequest,
        kind: EngineJob.Kind,
        hostKind: String,
        expectedTiles: Int,
        cancelledBanner: String,
        onPublish: @escaping @MainActor (StudioStore, UpcelloImagePipeline.InMemoryResult) -> Void
    ) {
        let jobID = beginJob(kind)
        let generation = loadGeneration
        errorMessage = nil
        statusBanner = nil
        completedTiles = 0
        totalTiles = expectedTiles
        activeTileMs = nil

        activeTask = Task { [weak self, engine] in
            guard let self else { return }
            // Runs after the lease below is released, so the next job never finds this one still holding the engine.
            defer { self.endJob(jobID) }
            do {
                let lease = try await engine.acquireLease(hostKind)
                defer { lease.release() }

                let result = try await engine.render(request) { [weak self = self] completed, total, tileMs in
                    Task { @MainActor in
                        guard let self, self.activeJob?.id == jobID else { return }
                        self.completedTiles = completed
                        self.totalTiles = total
                        self.activeTileMs = tileMs
                    }
                }
                try Task.checkCancellation()
                let cg = try await Task.detached(priority: .userInitiated) {
                    try UpcelloImageIO.makeDisplayCGImage(
                        rgbHWC: result.rgbHWC,
                        alphaPlane: result.alphaPlane,
                        width: result.width,
                        height: result.height,
                        colorSpace: request.decoded.resolvedColorSpace()
                    )
                }.value
                try Task.checkCancellation()
                guard self.loadGeneration == generation else { return }
                self.lastInMemoryResult = result
                self.resultCGImage = cg
                self.resultID = UUID()
                onPublish(self, result)
                await self.engineStore.refreshLastKernelProfile()
            } catch is CancellationError, UpcelloEngineError.cancelled {
                // A newly opened document shouldn't show a message about the previous one.
                if self.loadGeneration == generation { self.statusBanner = cancelledBanner }
            } catch {
                if self.loadGeneration == generation { self.errorMessage = error.localizedDescription }
            }
        }
    }

    // MARK: - Engine Job Lifecycle

    private func beginJob(_ kind: EngineJob.Kind) -> UUID {
        let job = EngineJob(kind: kind)
        activeJob = job
        return job.id
    }

    private func endJob(_ id: UUID) {
        guard activeJob?.id == id else { return }
        activeJob = nil
        activeTask = nil
        watchItemTask = nil
        batchActiveItemName = nil
        activeLeaseOwner = EngineHostLease.currentOwner()
    }

    /// Asks the active job to stop. It stays active until the engine has let go, usually within one GPU command buffer.
    func cancelInference() {
        guard canCancelActiveJob else { return }
        activeJob?.isCancelling = true
        activeTask?.cancel()
        watchItemTask?.cancel()
    }

    /// Opening or closing a document stops work on that document. A batch or watch-folder item keeps running.
    private func cancelDocumentRender() {
        if isProcessing { cancelInference() }
    }

    // MARK: - Quitting

    /// True when the loaded full-size result exists only in memory.
    var hasUnexportedResult: Bool {
        guard let result = lastInMemoryResult, !result.isPreviewCrop else { return false }
        return exportedResultID != resultID
    }

    /// What quitting now would lose, or `nil` when it is safe. An export in progress is finished first, so it isn't a risk.
    var quitWarning: QuitWarning? {
        var title: String?
        var messages: [String] = []
        if let job = activeJob, !job.isCancelling {
            switch job.kind {
            case .upscale:
                title = "Quit while an image is upscaling?"
                messages.append("The upscale will stop and its progress will be lost.")
            case .batch:
                title = "Quit while a batch is running?"
                messages.append("Finished images are already saved. The rest won't be upscaled.")
            case .watchItem:
                title = "Quit while a watch folder image is upscaling?"
                messages.append("This image won't be finished. You can add it to the batch queue later.")
            case .preview:
                break
            }
        }
        if hasUnexportedResult, exportingResultID != resultID {
            title = title ?? "Quit without exporting?"
            messages.append("Your upscaled image hasn't been exported and will be lost.")
        }
        guard let title else { return nil }
        return QuitWarning(title: title, message: messages.joined(separator: " "))
    }

    /// True while a job is stopping or a file is being written, so quitting has to wait briefly.
    var hasWorkToFinishBeforeQuitting: Bool {
        activeJob != nil || isExporting
    }

    /// Stops engine work, records what it finished and waits for a running export.
    /// Returns `false` if that export failed, because quitting would then lose the image.
    func finishWorkBeforeQuitting() async -> Bool {
        let render = activeTask
        let watch = watchTask
        let export = exportTask
        let exportedID = exportingResultID
        stopWatchFolder()
        cancelInference()
        await render?.value
        await watch?.value
        await export?.value
        return exportedID == nil || exportedResultID == exportedID
    }

    // MARK: - Atomic Export & Reveal (Off-MainActor Encode)

    func presentExportPanel() {
        guard !isExporting, let result = lastInMemoryResult else { return }
        let panel = NSSavePanel()
        panel.title = result.isPreviewCrop ? "Export 1-Tile Preview" : "Export Upscaled Image"
        let baseName = (sourceURL?.deletingPathExtension().lastPathComponent ?? "Upcello")
        let renderedScale = result.summary.scale
        let suffix = result.isPreviewCrop ? "_preview_\(renderedScale)x" : "_\(renderedScale)x"
        let ext = (exportFormat == .jpeg) ? "jpg" : exportFormat.rawValue
        panel.nameFieldStringValue = "\(baseName)\(suffix).\(ext)"
        panel.allowedContentTypes = [exportFormat.utType]
        panel.canCreateDirectories = true

        guard panel.runModal() == .OK, let destURL = panel.url else { return }
        exportResult(to: destURL)
    }

    /// Writes the current result to `destURL` and records full-size renders in History.
    func exportResult(to destURL: URL) {
        guard !isExporting, let result = lastInMemoryResult, let decoded = decodedImage else { return }
        let format = exportFormat
        let bitDepth = exportBitDepth
        let metaPolicy = activeMetadataPolicy
        let sourceMeta = decoded.metadata
        let inputPathForHistory = sourceURL?.path ?? sourceFilename
        let gps = stripGPS
        let exportID = resultID
        exportingResultID = exportID
        isExporting = true
        errorMessage = nil
        statusBanner = "Exporting \(destURL.lastPathComponent)…"

        exportTask = Task { [weak self] in
            guard let self else { return }
            defer {
                self.isExporting = false
                self.exportingResultID = nil
                self.exportTask = nil
            }
            do {
                try await Task.detached(priority: .userInitiated) {
                    try UpcelloImageIO.encode(
                        rgbHWC: result.rgbHWC,
                        width: result.width,
                        height: result.height,
                        alphaPlane: result.alphaPlane,
                        metadata: sourceMeta,
                        to: destURL,
                        format: format,
                        bitDepth: bitDepth,
                        upscaledGainMap: result.gainMap,
                        metadataPolicy: metaPolicy
                    )
                }.value

                self.exportedResultID = exportID
                self.lastExportURL = destURL
                self.statusBanner = "Exported \(destURL.lastPathComponent) (\(format.rawValue.uppercased()), \(bitDepth)-bit)."

                // Record full renders into SwiftData history ledger (skip 1-tile temporary preview crops)
                if !result.isPreviewCrop, let store = self.historyStore {
                    let s = result.summary
                    let persisted = UpcelloFileUpscaleSummary(
                        inputPath: inputPathForHistory,
                        outputPath: destURL.path,
                        format: format.rawValue,
                        bitDepth: bitDepth,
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
                        preservedAlpha: s.preservedAlpha && (format == .png || format == .tiff || format == .heic),
                        preservedGainMap: (result.gainMap != nil) && (format == .heic || format == .jpeg),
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
                    _ = try? await store.record(from: persisted, modelTierID: ComputeTier.studio.rawValue, strippedGPS: gps)
                    await self.refreshHistory()
                }
            } catch {
                self.errorMessage = error.localizedDescription
            }
        }
    }

    func revealLastExportInFinder() {
        if let url = lastExportURL {
            NSWorkspace.shared.activateFileViewerSelecting([url])
        } else if let url = sourceURL {
            NSWorkspace.shared.activateFileViewerSelecting([url])
        }
    }

    // MARK: - Model Management, Storage & CLI/MCP (Settings)

    func downloadModel(id: String) {
        guard downloadingTierID == nil, id == studioID else { return }
        downloadingTierID = id
        downloadProgress = ModelDownloadProgress(
            modelID: id,
            bytesDownloaded: 0,
            totalBytes: ModelCatalog.entry(id: id)?.approximateBytes ?? 0,
            fractionCompleted: 0,
            bytesPerSecond: 0,
            estimatedSecondsRemaining: nil,
            activeStreams: 4,
            phase: "downloading"
        )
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
                await self.refreshModelStatuses()
                let label = ModelCatalog.entry(id: id)?.displayName ?? id
                self.statusBanner = "Installed and SHA-256 verified \(label)."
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

    func discardPartialDownload(id: String) async {
        do {
            try await ModelStore.shared.discardPartialDownload(id: id)
            statusBanner = "Discarded partial download for \(ModelCatalog.entry(id: id)?.displayName ?? id)."
            await refreshModelStatuses()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func removeModel(id: String) async {
        guard !isAnyGPUWorkActive else {
            errorMessage = "Finish or cancel active upscaling before deleting a model."
            return
        }
        do {
            await UpcelloInferenceEngine.shared.unloadModel()
            try await ModelStore.shared.removeModel(id: id)
            statusBanner = "Removed \(ModelCatalog.entry(id: id)?.displayName ?? id) from local storage."
            await refreshModelStatuses()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func verifyModel(id: String) async {
        guard verifyingTierID == nil else { return }
        verifyingTierID = id
        verifyProgress = 0
        errorMessage = nil
        defer {
            verifyingTierID = nil
            verifyProgress = 0
        }
        do {
            let res = try await ModelStore.shared.verifyInstalledModel(id: id) { [weak self] frac in
                Task { @MainActor in
                    self?.verifyProgress = frac
                }
            }
            let label = ModelCatalog.entry(id: id)?.displayName ?? id
            statusBanner = "\(label) SHA-256 verified (\(res.sha256.prefix(12))…)."
            await refreshModelStatuses()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func clearPSOCache() async {
        guard !isAnyGPUWorkActive else {
            errorMessage = "Cannot clear shader cache while Metal 4.1 inference is running."
            return
        }
        let freed = await ModelStore.shared.clearPSOCache()
        await refreshModelStatuses()
        let formatted = ByteCountFormatter.string(fromByteCount: Int64(freed), countStyle: .file)
        statusBanner = freed > 0
            ? "Cleared Metal 4.1 shader cache (\(formatted) freed)."
            : "Metal 4.1 shader cache is already empty."
    }

    func revealModelsFolder() {
        let dir = ModelStore.defaultModelsDirectory()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        NSWorkspace.shared.activateFileViewerSelecting([dir])
    }

    func revealModelInFinder(id: String) {
        guard let entry = ModelCatalog.entry(id: id), let url = StudioEngineClient.installedURL(for: entry) else { return }
        NSWorkspace.shared.activateFileViewerSelecting([url])
    }

    // MARK: - CLI & MCP Setup Helpers

    func bundledCLIURL() -> URL? {
        let fm = FileManager.default
        let bundled = Bundle.main.bundleURL
            .appendingPathComponent("Contents/Helpers/upcello")
        if fm.isExecutableFile(atPath: bundled.path) {
            return bundled
        }
        let devProduct = URL(fileURLWithPath: fm.currentDirectoryPath)
            .appendingPathComponent("build/DerivedData/Build/Products/Release/upcello")
        if fm.isExecutableFile(atPath: devProduct.path) {
            return devProduct
        }
        return nil
    }

    func refreshCLIStatus() {
        let fm = FileManager.default
        let homeBin = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".local/bin/upcello").path
        let candidates = ["/usr/local/bin/upcello", "/opt/homebrew/bin/upcello", homeBin]
        cliInstalledPath = candidates.first { fm.isExecutableFile(atPath: $0) }
    }

    func installBundledCLI() {
        guard let source = bundledCLIURL() else {
            cliInstallMessage = "Bundled upcello CLI was not found inside Upcello.app. Install using the standalone CLI DMG."
            return
        }
        let fm = FileManager.default
        let systemTarget = URL(fileURLWithPath: "/usr/local/bin/upcello")
        if trySymlinkCLI(from: source, to: systemTarget, fileManager: fm) {
            refreshCLIStatus()
            cliInstallMessage = "Linked \(systemTarget.path) → \(source.path)."
            statusBanner = "Installed upcello CLI to /usr/local/bin/upcello."
            return
        }

        let userBinDir = fm.homeDirectoryForCurrentUser.appendingPathComponent(".local/bin", isDirectory: true)
        let userTarget = userBinDir.appendingPathComponent("upcello")
        try? fm.createDirectory(at: userBinDir, withIntermediateDirectories: true)
        if trySymlinkCLI(from: source, to: userTarget, fileManager: fm) {
            refreshCLIStatus()
            cliInstallMessage = "Linked \(userTarget.path). Ensure ~/.local/bin is in your shell PATH, or run: sudo ln -sf \"\(source.path)\" /usr/local/bin/upcello"
            statusBanner = "Installed upcello CLI to ~/.local/bin/upcello."
        } else {
            cliInstallMessage = "Run in Terminal: sudo ln -sf \"\(source.path)\" /usr/local/bin/upcello"
        }
    }

    private func trySymlinkCLI(from source: URL, to destination: URL, fileManager fm: FileManager) -> Bool {
        let parent = destination.deletingLastPathComponent()
        if !fm.fileExists(atPath: parent.path) {
            try? fm.createDirectory(at: parent, withIntermediateDirectories: true)
        }
        if fm.fileExists(atPath: destination.path) || (try? fm.attributesOfItem(atPath: destination.path)) != nil {
            do {
                try fm.removeItem(at: destination)
            } catch {
                return false
            }
        }
        do {
            try fm.createSymbolicLink(at: destination, withDestinationURL: source)
            return true
        } catch {
            return false
        }
    }

    func mcpConfigJSON(allowDirectory: String? = nil) -> String {
        let bin = cliInstalledPath ?? bundledCLIURL()?.path ?? "/usr/local/bin/upcello"
        let dir = allowDirectory ?? FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Pictures").path
        return UpcelloMCPClientConfig.serverConfigJSON(commandPath: bin, allowDirectory: dir)
    }

    func copyMCPConfigToClipboard() {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(mcpConfigJSON(), forType: .string)
        mcpCopiedBanner = true
        statusBanner = "Copied Upcello MCP server JSON to clipboard."
        Task { [weak self] in
            try? await Task.sleep(for: .seconds(2.2))
            self?.mcpCopiedBanner = false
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
        guard !isRunningBatch else { return }
        let discovered = BatchQueueCoordinator.discoverImages(
            from: urls,
            recursive: false,
            excludingDirectory: batchOutputDirectory
        )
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
        guard let modelURL = studioURL else {
            errorMessage = "Download Studio in Settings before upscaling."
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
            forceStrip512MiB: false
        )
        let inputs = batchInputs
        let gps = stripGPS

        let jobID = beginJob(.batch)
        batchOutcomes = []
        batchCompletedCount = 0
        batchTotalCount = inputs.count
        batchActiveItemName = nil
        batchNotice = nil
        errorMessage = nil

        activeTask = Task { [weak self, engine] in
            guard let self else { return }
            defer { self.endJob(jobID) }
            do {
                let summary = try await engine.runBatch(inputs, cfg, "UpcelloMac-Batch") { [weak self = self] event in
                    Task { @MainActor in
                        guard let self, self.activeJob?.id == jobID else { return }
                        self.applyBatchEvent(event)
                    }
                }
                // The summary is complete even if some progress events are still on their way.
                self.batchOutcomes = summary.items
                self.batchCompletedCount = summary.items.count
                await self.recordInHistory(summary, strippedGPS: gps)
                let message = summary.cancelled
                    ? "Batch stopped (\(summary.succeededCount)/\(summary.totalItems) completed)."
                    : "Batch finished: \(summary.succeededCount)/\(summary.totalItems) succeeded."
                self.statusBanner = message
                self.batchNotice = BatchNotice(message: message, isError: false)
            } catch is CancellationError {
                self.batchNotice = BatchNotice(message: "Batch stopped.", isError: false)
            } catch {
                self.errorMessage = error.localizedDescription
                self.batchNotice = BatchNotice(message: error.localizedDescription, isError: true)
            }
        }
    }

    private func applyBatchEvent(_ event: BatchProgressEvent) {
        switch event {
        case .started(let total):
            batchTotalCount = total
        case .itemStarted(_, _, let url):
            batchActiveItemName = url.lastPathComponent
            completedTiles = 0
        case .tileCompleted(_, _, let done, let total, let tileMs):
            completedTiles = done
            totalTiles = total
            activeTileMs = tileMs
        case .itemCompleted(let outcome):
            guard !batchOutcomes.contains(where: { $0.index == outcome.index }) else { return }
            batchOutcomes.append(outcome)
            batchCompletedCount = batchOutcomes.count
        }
    }

    private func recordInHistory(_ summary: BatchRunSummary, strippedGPS: Bool) async {
        guard let historyStore else { return }
        for item in summary.items where item.succeeded {
            if let s = item.summary {
                _ = try? await historyStore.record(from: s, modelTierID: ComputeTier.studio.rawValue, strippedGPS: strippedGPS)
            }
        }
        await refreshHistory()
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
        guard studioURL != nil else {
            errorMessage = "Install Studio in Settings before enabling Watch Folder."
            return
        }
        let watcher = FolderWatcher(directoryURL: directory)
        do {
            let stream = try watcher.start(seedExistingAsProcessed: true)
            folderWatcher = watcher
            watchFolderURL = directory
            isWatchingFolder = true

            let outDir = directory.appendingPathComponent("Upcello-Output", isDirectory: true)
            let previousWatch = watchTask
            watchTask = Task { [weak self] in
                await previousWatch?.value
                for await incomingURL in stream {
                    guard let self, !Task.isCancelled else { break }
                    await self.processWatchedFile(incomingURL, outputDirectory: outDir)
                }
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func stopWatchFolder() {
        if isRunningWatchItem { cancelInference() }
        // Kept after cancelling, so quitting can wait for an image that is still stopping.
        watchTask?.cancel()
        folderWatcher?.stop()
        folderWatcher = nil
        isWatchingFolder = false
    }

    /// Upscales one new file. Waits its turn while this app or another Upcello process is using the engine.
    private func processWatchedFile(_ url: URL, outputDirectory: URL) async {
        var waitingEntryID: UUID?
        defer { watchLog.removeAll { $0.id == waitingEntryID } }

        while !Task.isCancelled {
            if isAnyGPUWorkActive {
                try? await Task.sleep(for: .milliseconds(250))
                continue
            }
            // Resolve the Studio file again for each item in the watch folder
            guard let modelURL = studioURL else {
                logWatchedFile(url, "Skipped — Studio is not installed.", .failed)
                return
            }
            let cfg = BatchUpscaleConfiguration(
                modelURL: modelURL,
                outputDirectory: outputDirectory,
                scale: scale,
                creativity: creativity,
                format: batchFormatOverride,
                metadataPolicy: activeMetadataPolicy,
                forceStrip512MiB: false
            )
            let gps = stripGPS

            // A separate task, so cancelling this image doesn't also stop watching the folder.
            let jobID = beginJob(.watchItem)
            let itemTask = Task { [weak self, engine, waitingEntryID] in
                try await engine.runBatch([url], cfg, "UpcelloMac-Watch") { event in
                    guard let waitingEntryID, case .started = event else { return }
                    Task { @MainActor in self?.markWatchedFileUpscaling(waitingEntryID) }
                }
            }
            watchItemTask = itemTask
            let outcome = await withTaskCancellationHandler {
                await itemTask.result
            } onCancel: {
                itemTask.cancel()
            }
            endJob(jobID)

            switch outcome {
            case .success(let summary):
                if summary.succeededCount == 1 {
                    let output = summary.items.first?.outputPath.map { URL(fileURLWithPath: $0).lastPathComponent } ?? "output"
                    logWatchedFile(url, "Upscaled → \(output)", .succeeded)
                    await recordInHistory(summary, strippedGPS: gps)
                } else if summary.cancelled {
                    logWatchedFile(url, "Cancelled.", .cancelled)
                } else {
                    logWatchedFile(url, summary.items.first?.error ?? "Failed", .failed)
                }
                return
            case .failure(EngineHostLeaseError.leaseBusy(let owner)):
                if waitingEntryID == nil {
                    waitingEntryID = logWatchedFile(url, "Waiting for \(owner?.hostKind ?? "another Upcello process") to finish…", .waiting)
                }
                try? await Task.sleep(for: watchRetryInterval)
            case .failure(is CancellationError):
                logWatchedFile(url, "Cancelled.", .cancelled)
                return
            case .failure(let error):
                logWatchedFile(url, error.localizedDescription, .failed)
                return
            }
        }
    }

    @discardableResult
    private func logWatchedFile(_ url: URL, _ message: String, _ status: WatchFolderLogEntry.Status) -> UUID {
        let entry = WatchFolderLogEntry(timestamp: Date(), filename: url.lastPathComponent, message: message, status: status)
        watchLog.insert(entry, at: 0)
        return entry.id
    }

    /// Does nothing if the image has already finished and its waiting entry is gone.
    private func markWatchedFileUpscaling(_ entryID: UUID) {
        guard let index = watchLog.firstIndex(where: { $0.id == entryID }) else { return }
        watchLog[index].message = "Upscaling…"
        watchLog[index].status = .upscaling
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
