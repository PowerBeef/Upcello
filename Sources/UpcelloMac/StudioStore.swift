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
    public let id = UUID()
    public let timestamp: Date
    public let filename: String
    public let message: String
    public let succeeded: Bool
}

@MainActor
@Observable
final class StudioStore {
    private enum PrefKeys {
        static let selectedTierID = "upcello.pref.selectedTierID"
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
    var selectedTierID: String = "kandinsky-sr2-studio" {
        didSet {
            if !isRestoringPrefs {
                UserDefaults.standard.set(selectedTierID, forKey: PrefKeys.selectedTierID)
            }
        }
    }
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
    var isProcessing = false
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
    var downloadQueue: [String] = []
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
    var isRunningBatch = false
    var batchCompletedCount = 0
    var batchTotalCount = 0
    var batchActiveItemName: String?
    var batchOutcomes: [BatchItemOutcome] = []
    var watchFolderURL: URL?
    var isWatchingFolder = false
    var isRunningWatchItem = false
    var watchLog: [WatchFolderLogEntry] = []

    // MARK: - History State
    var historyEntries: [UpscaleHistoryEntrySnapshot] = []
    var historySearchText: String = ""

    private var isRestoringPrefs = false
    private var activeJobID: UUID?
    private var loadGeneration: UInt64 = 0
    private var lastClipboardTempURL: URL?
    private var activeTask: Task<Void, Never>?
    private var loadTask: Task<Void, Never>?
    private var exportTask: Task<Void, Never>?
    private var downloadTask: Task<Void, Never>?
    private var watchTask: Task<Void, Never>?
    private var folderWatcher: FolderWatcher?
    private var historyStore: UpcelloHistoryStore?

    init(engineStore: EngineStore = EngineStore()) {
        self.engineStore = engineStore
        self.isRestoringPrefs = true
        let defaults = UserDefaults.standard
        if let savedTier = defaults.string(forKey: PrefKeys.selectedTierID),
           ModelCatalog.entry(id: savedTier) != nil {
            self.selectedTierID = savedTier
        } else if case .supported(let defaultTier) = engineStore.eligibility {
            self.selectedTierID = defaultTier
        }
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
        isProcessing || isRunningBatch || isRunningWatchItem || engineStore.isRunningSmokeCheck
    }

    var estimatedSecondsPerTile: Double {
        switch selectedTierID {
        case ComputeTier.reference.rawValue: 7.2
        case ComputeTier.compact.rawValue: 5.0
        default: 4.7
        }
    }

    var recommendedTierID: String {
        if case .supported(let defaultTier) = engineStore.eligibility {
            return defaultTier
        }
        return ComputeTier.studio.rawValue
    }

    var installedModelCount: Int {
        ModelCatalog.entries.filter { installedURL(for: $0) != nil }.count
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
        resolveSelectedInstalledModel() != nil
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
        reconcileSelectedTierToInstalled()
        activeLeaseOwner = EngineHostLease.currentOwner()
        refreshCLIStatus()
    }

    func refreshHistory() async {
        guard let store = historyStore else { return }
        if let entries = try? await store.fetchRecent(limit: 120) {
            historyEntries = entries
        }
    }

    /// Returns the local URL for `entry` if installed in Application Support or workspace checkout.
    func installedURL(for entry: ModelCatalogEntry) -> URL? {
        let fm = FileManager.default
        let appSupportURL = ModelStore.defaultModelsDirectory().appendingPathComponent(entry.filename)
        if fm.fileExists(atPath: appSupportURL.path) { return appSupportURL }
        let localPacked = URL(fileURLWithPath: fm.currentDirectoryPath)
            .appendingPathComponent("Models/packed/\(entry.filename)")
        if fm.fileExists(atPath: localPacked.path) { return localPacked }
        return nil
    }

    func isTierInstalled(_ tierID: String) -> Bool {
        guard let entry = ModelCatalog.entry(id: tierID) else { return false }
        return installedURL(for: entry) != nil
    }

    /// Strict resolver: returns ONLY the currently selected tier if installed (never silently falls back
    /// to a different quantization tier behind the user's back).
    func resolveSelectedInstalledModel() -> (entry: ModelCatalogEntry, url: URL)? {
        guard let entry = ModelCatalog.entry(id: selectedTierID),
              let url = installedURL(for: entry) else {
            return nil
        }
        return (entry, url)
    }

    /// If the currently selected tier is not installed, automatically selects an installed tier
    /// (preferring hardware default tier first) so the UI badge always matches what executes.
    private func reconcileSelectedTierToInstalled() {
        if resolveSelectedInstalledModel() != nil { return }
        if case .supported(let defaultTier) = engineStore.eligibility,
           let defEntry = ModelCatalog.entry(id: defaultTier),
           installedURL(for: defEntry) != nil {
            selectedTierID = defEntry.id
            return
        }
        for entry in ModelCatalog.entries where installedURL(for: entry) != nil {
            selectedTierID = entry.id
            return
        }
    }

    private static func catalogTierID(for numericTierID: UInt32, fallback: String) -> String {
        switch numericTierID {
        case 1: return ComputeTier.compact.rawValue
        case 2: return ComputeTier.studio.rawValue
        case 3: return ComputeTier.reference.rawValue
        default: return fallback
        }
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
        cancelInference()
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
        cancelInference()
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
        guard let resolved = resolveSelectedInstalledModel() else {
            errorMessage = "Selected model tier is not installed. Download or select an installed model in Settings."
            return
        }
        let plan = TileGridPlanner.plan(
            inputSize: PixelSize(width: decoded.width, height: decoded.height),
            scale: scale.rawValue
        )
        let inputPath = sourceURL?.path ?? sourceFilename
        let chosenScale = scale
        let chosenCreativity = creativity
        let force512 = (resolved.entry.id == ComputeTier.compact.rawValue)

        // Release any previous 8K in-memory RGB buffer before allocating the next upscale output!
        lastInMemoryResult = nil
        resultCGImage = nil

        let jobID = UUID()
        activeJobID = jobID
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
                if self.activeJobID == jobID {
                    self.isProcessing = false
                    self.activeTask = nil
                    self.activeJobID = nil
                }
                self.activeLeaseOwner = EngineHostLease.currentOwner()
            }

            let lease: EngineHostLease
            do {
                lease = try await EngineHostLease.acquireAsync(hostKind: "UpcelloMac", waitTimeoutSeconds: 0.25)
            } catch {
                if self.activeJobID == jobID {
                    self.errorMessage = error.localizedDescription
                }
                return
            }
            defer { lease.release() }

            do {
                let result = try await UpcelloImagePipeline.upscaleInMemory(
                    decoded: decoded,
                    inputPath: inputPath,
                    modelURL: resolved.url,
                    scale: chosenScale,
                    creativity: chosenCreativity,
                    forceStrip512MiB: force512,
                    onTileProgress: { [weak self = self] completed, total, tileMs in
                        Task { @MainActor in
                            guard let self, self.activeJobID == jobID else { return }
                            self.completedTiles = completed
                            self.totalTiles = total
                            self.activeTileMs = tileMs
                        }
                    }
                )
                try Task.checkCancellation()
                let cg = try await Task.detached(priority: .userInitiated) {
                    try UpcelloImageIO.makeDisplayCGImage(
                        rgbHWC: result.rgbHWC,
                        alphaPlane: result.alphaPlane,
                        width: result.width,
                        height: result.height,
                        colorSpace: decoded.resolvedColorSpace()
                    )
                }.value
                guard self.activeJobID == jobID, !Task.isCancelled else { return }
                self.lastInMemoryResult = result
                self.resultCGImage = cg
                self.viewport.isFlickerShowingOriginal = false
                let sec = result.summary.totalGpuMilliseconds / 1000.0
                self.statusBanner = "Rendered \(result.width)×\(result.height) (\(result.summary.totalTiles) \(result.summary.totalTiles == 1 ? "tile" : "tiles")) in \(sec.formatted(.number.precision(.fractionLength(2)))) s GPU · Ready to export."
                await self.engineStore.refreshLastKernelProfile()
            } catch is CancellationError {
                if self.activeJobID == jobID { self.statusBanner = "Upscale cancelled." }
            } catch UpcelloEngineError.cancelled {
                if self.activeJobID == jobID { self.statusBanner = "Upscale cancelled." }
            } catch {
                if self.activeJobID == jobID { self.errorMessage = error.localizedDescription }
            }
        }
    }

    func runPreviewCrop() {
        guard !isAnyGPUWorkActive, !isLoadingImage, let decoded = decodedImage else { return }
        guard let resolved = resolveSelectedInstalledModel() else {
            errorMessage = "Selected model tier is not installed. Download or select an installed model in Settings."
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
        let force512 = (resolved.entry.id == ComputeTier.compact.rawValue)

        let jobID = UUID()
        activeJobID = jobID
        errorMessage = nil
        statusBanner = nil
        isProcessing = true
        completedTiles = 0
        totalTiles = 1
        activeTileMs = nil

        activeTask = Task { [weak self] in
            guard let self else { return }
            defer {
                if self.activeJobID == jobID {
                    self.isProcessing = false
                    self.activeTask = nil
                    self.activeJobID = nil
                }
                self.activeLeaseOwner = EngineHostLease.currentOwner()
            }

            let lease: EngineHostLease
            do {
                lease = try await EngineHostLease.acquireAsync(hostKind: "UpcelloMac-Preview", waitTimeoutSeconds: 0.25)
            } catch {
                if self.activeJobID == jobID {
                    self.errorMessage = error.localizedDescription
                }
                return
            }
            defer { lease.release() }

            do {
                let result = try await UpcelloImagePipeline.previewCropInMemory(
                    decoded: decoded,
                    inputPath: inputPath,
                    modelURL: resolved.url,
                    scale: chosenScale,
                    creativity: chosenCreativity,
                    cropOriginX: crop.x,
                    cropOriginY: crop.y,
                    forceStrip512MiB: force512
                )
                try Task.checkCancellation()
                let cg = try await Task.detached(priority: .userInitiated) {
                    try UpcelloImageIO.makeDisplayCGImage(
                        rgbHWC: result.rgbHWC,
                        alphaPlane: result.alphaPlane,
                        width: result.width,
                        height: result.height,
                        colorSpace: decoded.resolvedColorSpace()
                    )
                }.value
                guard self.activeJobID == jobID, !Task.isCancelled else { return }
                self.lastInMemoryResult = result
                self.resultCGImage = cg
                self.viewport.showPreviewCropReticle = true
                self.viewport.isFlickerShowingOriginal = false
                let sec = result.summary.totalGpuMilliseconds / 1000.0
                self.statusBanner = "1-Tile Preview (\(result.width)×\(result.height), Creativity \(chosenCreativity.rawValue)) in \(sec.formatted(.number.precision(.fractionLength(2)))) s GPU."
                await self.engineStore.refreshLastKernelProfile()
            } catch is CancellationError {
                if self.activeJobID == jobID { self.statusBanner = "Preview cancelled." }
            } catch UpcelloEngineError.cancelled {
                if self.activeJobID == jobID { self.statusBanner = "Preview cancelled." }
            } catch {
                if self.activeJobID == jobID { self.errorMessage = error.localizedDescription }
            }
        }
    }

    func cancelInference() {
        activeJobID = nil
        activeTask?.cancel()
        activeTask = nil
        isProcessing = false
        isRunningBatch = false
        batchActiveItemName = nil
    }

    // MARK: - Atomic Export & Reveal (Off-MainActor Encode)

    func presentExportPanel() {
        guard !isExporting, let result = lastInMemoryResult, let decoded = decodedImage else { return }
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

        let format = exportFormat
        let bitDepth = exportBitDepth
        let metaPolicy = activeMetadataPolicy
        let sourceMeta = decoded.metadata
        let inputPathForHistory = sourceURL?.path ?? sourceFilename
        let gps = stripGPS
        let fallbackTier = selectedTierID
        isExporting = true
        errorMessage = nil
        statusBanner = "Exporting \(destURL.lastPathComponent)…"

        exportTask = Task { [weak self] in
            guard let self else { return }
            defer {
                self.isExporting = false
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

                self.lastExportURL = destURL
                self.statusBanner = "Exported \(destURL.lastPathComponent) (\(format.rawValue.uppercased()), \(bitDepth)-bit)."

                // Record full renders into SwiftData history ledger (skip 1-tile temporary preview crops)
                if !result.isPreviewCrop, let store = self.historyStore {
                    let s = result.summary
                    let actualTier = Self.catalogTierID(for: s.tierID, fallback: fallbackTier)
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
                    _ = try? await store.record(from: persisted, modelTierID: actualTier, strippedGPS: gps)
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

    func downloadRecommendedModel() {
        let target = recommendedTierID
        openSettings(category: .modelsStorage, highlightTier: target)
        if !isTierInstalled(target) {
            downloadModel(id: target)
        }
    }

    func downloadModel(id: String) {
        if downloadingTierID == id { return }
        if downloadingTierID != nil {
            if !downloadQueue.contains(id) {
                downloadQueue.append(id)
                statusBanner = "Queued \(ModelCatalog.entry(id: id)?.displayName ?? id) for download."
            }
            return
        }
        downloadQueue.removeAll { $0 == id }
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
            var wasCancelled = false
            defer {
                self.downloadingTierID = nil
                self.downloadTask = nil
                if !wasCancelled, let next = self.downloadQueue.first {
                    self.downloadQueue.removeFirst()
                    self.downloadModel(id: next)
                }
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
                let label = ModelCatalog.entry(id: id)?.displayName ?? id
                self.statusBanner = "Installed and SHA-256 verified \(label)."
            } catch is CancellationError {
                wasCancelled = true
                self.statusBanner = "Download paused — partial progress preserved."
                await self.refreshModelStatuses()
            } catch {
                self.errorMessage = error.localizedDescription
                await self.refreshModelStatuses()
            }
        }
    }

    func cancelQueuedDownload(id: String) {
        downloadQueue.removeAll { $0 == id }
    }

    func cancelModelDownload() {
        downloadQueue.removeAll()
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
        guard let entry = ModelCatalog.entry(id: id), let url = installedURL(for: entry) else { return }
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
        return """
        {
          "mcpServers": {
            "upcello": {
              "command": "\(bin)",
              "args": ["mcp", "--allow-dir", "\(dir)"]
            }
          }
        }
        """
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
        guard let resolved = resolveSelectedInstalledModel() else {
            errorMessage = "Selected model tier is not installed. Download or select one in Settings."
            return
        }
        let outDir = batchOutputDirectory
            ?? batchInputs[0].deletingLastPathComponent().appendingPathComponent("Upcello-Upscaled", isDirectory: true)
        let cfg = BatchUpscaleConfiguration(
            modelURL: resolved.url,
            outputDirectory: outDir,
            scale: scale,
            creativity: creativity,
            format: batchFormatOverride,
            bitDepth: nil,
            metadataPolicy: activeMetadataPolicy,
            forceStrip512MiB: resolved.entry.id == ComputeTier.compact.rawValue
        )
        let inputs = batchInputs
        let fallbackTier = resolved.entry.id
        let gps = stripGPS

        let jobID = UUID()
        activeJobID = jobID
        isRunningBatch = true
        batchOutcomes = []
        batchCompletedCount = 0
        batchTotalCount = inputs.count
        batchActiveItemName = nil
        errorMessage = nil

        activeTask = Task { [weak self] in
            guard let self else { return }
            defer {
                if self.activeJobID == jobID {
                    self.isRunningBatch = false
                    self.activeTask = nil
                    self.activeJobID = nil
                    self.batchActiveItemName = nil
                }
                self.activeLeaseOwner = EngineHostLease.currentOwner()
            }
            do {
                let summary = try await BatchQueueCoordinator.run(
                    inputs: inputs,
                    config: cfg,
                    hostKind: "UpcelloMac-Batch",
                    onEvent: { [weak self = self] event in
                        Task { @MainActor in
                            guard let self, self.activeJobID == jobID else { return }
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
                guard self.activeJobID == jobID else { return }
                if let store = self.historyStore {
                    for item in summary.items where item.succeeded {
                        if let s = item.summary {
                            let actualTier = Self.catalogTierID(for: s.tierID, fallback: fallbackTier)
                            _ = try? await store.record(from: s, modelTierID: actualTier, strippedGPS: gps)
                        }
                    }
                    await self.refreshHistory()
                }
                self.statusBanner = summary.cancelled
                    ? "Batch stopped (\(summary.succeededCount)/\(summary.totalItems) completed)."
                    : "Batch finished: \(summary.succeededCount)/\(summary.totalItems) succeeded."
            } catch {
                if self.activeJobID == jobID {
                    self.errorMessage = error.localizedDescription
                }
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
        guard resolveSelectedInstalledModel() != nil else {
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

                    // Wait cleanly if Studio or Batch is currently using the GPU inside this process
                    while (self.isProcessing || self.isRunningBatch) && !Task.isCancelled {
                        try? await Task.sleep(for: .milliseconds(250))
                    }
                    guard !Task.isCancelled else { break }

                    // Resolve the currently selected installed model dynamically per watch item
                    guard let resolved = self.resolveSelectedInstalledModel() else {
                        self.watchLog.insert(
                            WatchFolderLogEntry(
                                timestamp: Date(),
                                filename: incomingURL.lastPathComponent,
                                message: "Skipped — selected model tier is not installed.",
                                succeeded: false
                            ),
                            at: 0
                        )
                        continue
                    }

                    self.isRunningWatchItem = true
                    let cfg = BatchUpscaleConfiguration(
                        modelURL: resolved.url,
                        outputDirectory: outDir,
                        scale: self.scale,
                        creativity: self.creativity,
                        format: self.batchFormatOverride,
                        metadataPolicy: self.activeMetadataPolicy,
                        forceStrip512MiB: resolved.entry.id == ComputeTier.compact.rawValue
                    )
                    let fallbackTier = resolved.entry.id
                    let gps = self.stripGPS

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
                            let actualTier = Self.catalogTierID(for: s.tierID, fallback: fallbackTier)
                            _ = try? await store.record(from: s, modelTierID: actualTier, strippedGPS: gps)
                            await self.refreshHistory()
                        }
                    } catch {
                        self.watchLog.insert(
                            WatchFolderLogEntry(timestamp: Date(), filename: incomingURL.lastPathComponent, message: error.localizedDescription, succeeded: false),
                            at: 0
                        )
                    }
                    self.isRunningWatchItem = false
                    self.activeLeaseOwner = EngineHostLease.currentOwner()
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
        isRunningWatchItem = false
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
