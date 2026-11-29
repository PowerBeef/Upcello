import CoreGraphics
import Foundation
import Observation
import Photos
import PhotosUI
import SwiftUI
import UIKit
import UniformTypeIdentifiers
import UpcelloCore
import UpcelloEngine
import UpcelloPolicies
import UpcelloUI
import WidgetKit

enum IOSDestination: String, CaseIterable, Identifiable, Hashable, Sendable {
    case studio = "Studio"
    case batch = "Batch"
    case history = "History"
    case settings = "Settings"

    var id: String { rawValue }

    var systemImage: String {
        switch self {
        case .studio: "wand.and.rays"
        case .batch: "square.stack.3d.up"
        case .history: "clock.arrow.trianglehead.counterclockwise.rotate.90"
        case .settings: "slider.horizontal.3"
        }
    }

    var accent: Color {
        switch self {
        case .studio: UpcelloTheme.Brand.prism
        case .batch: UpcelloTheme.Brand.gold
        case .history: UpcelloTheme.Brand.rose
        case .settings: UpcelloTheme.Brand.silver
        }
    }
}

struct IOSBatchItem: Identifiable, Equatable, Sendable {
    enum Status: Equatable, Sendable {
        case queued
        case running(completedTiles: Int, totalTiles: Int)
        case succeeded(outputURL: URL, outputDimensions: String, durationSeconds: Double)
        case pausedThermal(checkpointID: UUID, completedTiles: Int, totalTiles: Int)
        case failed(String)
    }

    let id: UUID
    let sourceURL: URL
    let filename: String
    var status: Status

    init(id: UUID = UUID(), sourceURL: URL, filename: String? = nil, status: Status = .queued) {
        self.id = id
        self.sourceURL = sourceURL
        self.filename = filename ?? sourceURL.lastPathComponent
        self.status = status
    }
}

/// Lossless Transferable wrapper so `PhotosPicker` hands over the original asset bytes
/// (HEIC + HDR Gain Map, Display P3 PNG, or ProRAW DNG) without JPEG recompression.
struct OriginalPhotoTransfer: Transferable, Sendable {
    let data: Data
    let contentType: UTType

    static var transferRepresentation: some TransferRepresentation {
        DataRepresentation(importedContentType: .image) { data in
            OriginalPhotoTransfer(data: data, contentType: .image)
        }
    }
}

/// Lightweight SwiftUI `FileDocument` for Save to Files (`.fileExporter`), avoiding raw UIKit popovers.
struct ExportedImageFileDocument: FileDocument, Sendable {
    static let readableContentTypes: [UTType] = [.heic, .png, .jpeg, .tiff]
    let fileURL: URL

    init(fileURL: URL) {
        self.fileURL = fileURL
    }

    init(configuration: ReadConfiguration) throws {
        throw CocoaError(.featureUnsupported)
    }

    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper {
        try FileWrapper(url: fileURL, options: .immediate)
    }
}

@MainActor
@Observable
final class IOSStudioStore {
    private enum PrefKeys {
        static let selectedTierID = "upcello.ios.pref.selectedTierID"
        static let exportFormat = "upcello.ios.pref.exportFormat"
        static let exportBitDepth = "upcello.ios.pref.exportBitDepth"
        static let stripGPS = "upcello.ios.pref.stripGPS"
        static let useSRGBReference = "upcello.ios.pref.useSRGBReference"
        static let includeIPTC = "upcello.ios.pref.includeIPTCDigitalSourceType"
        static let onboardingDismissed = "upcello.ios.pref.onboardingDismissed"
        static let enableDetailedTelemetry = "upcello.ios.pref.enableDetailedTelemetry"
    }

    let engineStore: EngineStore
    let viewport = ViewportInspectionState()

    var selectedDestination: IOSDestination = .studio
    var isDrawerOpen = false
    var isControlDeckExpanded = true
    var showOnboardingSheet = false
    var showExportSheet = false
    var showFileImporter = false
    var showBatchFileImporter = false
    var showFileExporter = false

    // MARK: - Active Studio Document
    var sourceURL: URL?
    var sourceFilename: String = ""
    var decodedImage: UpcelloDecodedImage?
    var sourceCGImage: CGImage?
    var resultCGImage: CGImage?
    var lastInMemoryResult: UpcelloImagePipeline.InMemoryResult?
    var stagedExportURL: URL?
    var isSourceRAW = false
    var isLoadingImage = false
    var isExporting = false
    var savedToPhotosBanner = false

    // MARK: - Controls (UserDefaults-backed)
    var scale: UpscaleFactor = .x4
    var creativity: CreativityLevel = .balanced
    var selectedTierID: String = "kandinsky-sr2-compact" {
        didSet {
            if !isRestoringPrefs {
                UserDefaults.standard.set(selectedTierID, forKey: PrefKeys.selectedTierID)
            }
        }
    }
    var exportFormat: UpcelloImageFormat = .heic {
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
                if let url = sourceURL, !isProcessing, !isLoadingImage {
                    let preserved = sourceFilename
                    loadImage(from: url, displayNameOverride: preserved)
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

    // MARK: - Inference, Thermal & Checkpoint State
    var isProcessing = false
    var completedTiles = 0
    var totalTiles = 0
    var activeTileMs: Double?
    var thermalLevel: ThermalLevel = ThermalLevel(systemState: ProcessInfo.processInfo.thermalState)
    var thermalBannerText: String?
    var statusBanner: String?
    var errorMessage: String?
    var resumableCheckpoints: [TileCheckpointManifest] = []

    // MARK: - Model Store & Consent State
    var modelStatuses: [InstalledModelStatus] = []
    var storageSummary: ModelStorageSummary?
    var downloadingTierID: String?
    var downloadProgress: ModelDownloadProgress?
    var verifyingTierID: String?
    var verifyProgress: Double = 0
    var backupExclusionVerified = false
    var pendingExpensiveConsentTierID: String?
    var pendingExpensiveConsentMessage: String?

    // MARK: - Batch & History
    var batchItems: [IOSBatchItem] = []
    var isRunningBatch = false
    var historyEntries: [UpscaleHistoryEntrySnapshot] = []
    var historySearchText = ""

    private var isRestoringPrefs = false
    private var activeTask: Task<Void, Never>?
    private var downloadTask: Task<Void, Never>?
    private var historyStore: UpcelloHistoryStore?
    private var thermalObserver: NSObjectProtocol?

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
        self.stripGPS = defaults.bool(forKey: PrefKeys.stripGPS)
        self.useSRGBReference = defaults.bool(forKey: PrefKeys.useSRGBReference)
        if defaults.object(forKey: PrefKeys.includeIPTC) != nil {
            self.includeIPTCDigitalSourceType = defaults.bool(forKey: PrefKeys.includeIPTC)
        }
        if defaults.object(forKey: PrefKeys.enableDetailedTelemetry) != nil {
            self.enableDetailedTelemetry = defaults.bool(forKey: PrefKeys.enableDetailedTelemetry)
        }
        self.isRestoringPrefs = false

        self.historyStore = try? UpcelloHistoryStore()

        self.thermalObserver = NotificationCenter.default.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.refreshThermalState()
            }
        }
        refreshThermalState()
    }

    // MARK: - Computed Properties

    var currentPlan: TileGridPlan? {
        guard let decoded = decodedImage else { return nil }
        return TileGridPlanner.plan(
            inputSize: PixelSize(width: decoded.width, height: decoded.height),
            scale: scale.rawValue
        )
    }

    var shouldUseStrip512MiB: Bool {
        // Strict 512 MiB unified heap discipline on 12 GB iPhones/iPads and whenever Compact tier is selected
        engineStore.hardwareProfile.physicalMemoryBytes < 16 * 1_073_741_824
            || selectedTierID == ComputeTier.compact.rawValue
    }

    var estimatedSecondsPerTile: Double {
        let is16GBOrMore = engineStore.hardwareProfile.physicalMemoryBytes >= 16 * 1_073_741_824
        if is16GBOrMore {
            return selectedTierID == ComputeTier.reference.rawValue ? 8.0 : 5.2
        }
        return 9.5
    }

    var hasAnyInstalledModel: Bool {
        modelStatuses.contains {
            if case .installed = $0.state { return true }
            return false
        }
    }

    var isSelectedModelInstalled: Bool {
        modelStatuses.contains {
            guard $0.id == selectedTierID else { return false }
            if case .installed = $0.state { return true }
            return false
        }
    }

    var recommendedTierID: String {
        if case .supported(let defaultTier) = engineStore.eligibility {
            return defaultTier
        }
        return ComputeTier.compact.rawValue
    }

    var formattedDeviceGPUName: String {
        let name = engineStore.hardwareProfile.deviceName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { return "Apple Silicon GPU" }
        return name.localizedCaseInsensitiveContains("GPU") ? name : "\(name) GPU"
    }

    var colorSpaceLabel: String? {
        guard let name = decodedImage?.colorSpaceName else { return nil }
        if name.localizedCaseInsensitiveContains("displayP3") { return "Display P3" }
        if name.localizedCaseInsensitiveContains("sRGB") { return "sRGB" }
        if name.localizedCaseInsensitiveContains("adobeRGB") { return "Adobe RGB" }
        return "ICC"
    }

    var metadataExportPolicy: MetadataExportPolicy {
        MetadataExportPolicy(
            stripGPS: stripGPS,
            includeIPTCDigitalSourceType: includeIPTCDigitalSourceType,
            colorManagement: useSRGBReference ? .sRGBReference : .wideGamutPreserve
        )
    }

    var filteredHistory: [UpscaleHistoryEntrySnapshot] {
        let q = historySearchText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return historyEntries }
        return historyEntries.filter {
            $0.inputFilename.localizedCaseInsensitiveContains(q)
                || $0.modelTierID.localizedCaseInsensitiveContains(q)
                || $0.format.localizedCaseInsensitiveContains(q)
        }
    }

    // MARK: - Lifecycle & Refresh

    func bootstrap() async {
        UpcelloAppGroup.enforceAllStorageExclusions()
        _ = try? await ModelStore.shared.ensureProtectedDirectory()
        _ = try? UpcelloTileCheckpointStore.shared.ensureProtectedDirectory()
        UpcelloTileCheckpointStore.shared.pruneStaleCheckpoints(olderThanDays: 7)
        UpcelloShareInboxStore.pruneOldFiles(olderThanHours: 24)

        await refreshModels()
        await UpcelloInferenceEngine.shared.setProfilingEnabled(enableDetailedTelemetry)
        await engineStore.refreshLastKernelProfile()
        refreshCheckpoints()
        await refreshHistory()
        consumePendingShareInbox()
        publishWidgetSnapshot()

        let dismissed = UserDefaults.standard.bool(forKey: PrefKeys.onboardingDismissed)
        if !hasAnyInstalledModel && !dismissed {
            showOnboardingSheet = true
        }
    }

    func dismissOnboarding() {
        UserDefaults.standard.set(true, forKey: PrefKeys.onboardingDismissed)
        showOnboardingSheet = false
    }

    func refreshThermalState() {
        let level = ThermalLevel(systemState: ProcessInfo.processInfo.thermalState)
        thermalLevel = level
        let guidance = ThermalPolicy.guidance(
            level: level,
            isLowPowerModeEnabled: ProcessInfo.processInfo.isLowPowerModeEnabled
        )
        thermalBannerText = guidance.userBannerText
    }

    func refreshModels() async {
        let statuses = await ModelStore.shared.listStatuses(verifyChecksums: false)
        let summary = await ModelStore.shared.storageSummary()
        modelStatuses = statuses
        storageSummary = summary
        backupExclusionVerified = summary.backupExcluded
        if !isSelectedModelInstalled,
           let installed = statuses.first(where: { if case .installed = $0.state { return true }; return false }) {
            selectedTierID = installed.id
        }
        publishWidgetSnapshot()
    }

    func refreshCheckpoints() {
        resumableCheckpoints = UpcelloTileCheckpointStore.shared.listResumableCheckpoints()
    }

    func refreshHistory() async {
        guard let store = historyStore else { return }
        if let rows = try? await store.fetchRecent(limit: 100) {
            historyEntries = rows
        }
        publishWidgetSnapshot()
    }

    // MARK: - Deep Link & Share Extension Handoff

    func handleIncomingURL(_ url: URL) {
        guard url.scheme?.lowercased() == UpcelloAppGroup.urlScheme else { return }
        let host = url.host?.lowercased() ?? ""
        switch host {
        case "studio":
            selectedDestination = .studio
            isDrawerOpen = false
        case "import":
            let uuidStr = url.pathComponents.last ?? ""
            if let batchID = UUID(uuidString: uuidStr) {
                let urls = UpcelloShareInboxStore.consumeBatch(id: batchID)
                ingestSharedURLs(urls)
            } else {
                consumePendingShareInbox()
            }
        case "import-photo":
            selectedDestination = .studio
            isDrawerOpen = false
        default:
            consumePendingShareInbox()
        }
    }

    func consumePendingShareInbox() {
        let urls = UpcelloShareInboxStore.consumeAllPendingBatches()
        ingestSharedURLs(urls)
    }

    private func ingestSharedURLs(_ urls: [URL]) {
        guard !urls.isEmpty else { return }
        if urls.count == 1, let first = urls.first {
            selectedDestination = .studio
            isDrawerOpen = false
            loadImage(from: first)
            statusBanner = "Imported \(first.lastPathComponent) from Share Sheet."
        } else {
            selectedDestination = .batch
            isDrawerOpen = false
            enqueueBatchURLs(urls)
            statusBanner = "Queued \(urls.count) shared photos for upscaling."
        }
    }

    // MARK: - Image Loading (`PhotosPicker`, Files, Pasteboard)

    func importPhotosPickerItems(_ items: [PhotosPickerItem], intoBatch: Bool = false) {
        guard !items.isEmpty else { return }
        errorMessage = nil
        Task { @MainActor in
            var stagedURLs: [URL] = []
            let inbox = UpcelloAppGroup.shareInboxDirectory()
            try? FileManager.default.createDirectory(at: inbox, withIntermediateDirectories: true)
            _ = try? StorageProtectionPolicy.excludeFromBackup(at: inbox)

            for (idx, item) in items.enumerated() {
                if let transfer = try? await item.loadTransferable(type: OriginalPhotoTransfer.self) {
                    let ext = Self.inferExtension(from: transfer.data)
                    let name = "photo_\(Int(Date().timeIntervalSince1970))_\(idx).\(ext)"
                    let dest = inbox.appendingPathComponent(name)
                    if (try? transfer.data.write(to: dest, options: .atomic)) != nil {
                        _ = try? StorageProtectionPolicy.excludeFromBackup(at: dest)
                        stagedURLs.append(dest)
                    }
                }
            }

            guard !stagedURLs.isEmpty else {
                errorMessage = "Could not load the selected photo. Try another image or import from Files."
                IOSHaptics.error()
                return
            }

            if intoBatch || stagedURLs.count > 1 {
                enqueueBatchURLs(stagedURLs)
                selectedDestination = .batch
            } else if let first = stagedURLs.first {
                loadImage(from: first, displayNameOverride: "Photo.\(first.pathExtension)")
                selectedDestination = .studio
            }
            IOSHaptics.selection()
        }
    }

    func importFromFilesResult(_ result: Result<[URL], Error>, intoBatch: Bool = false) {
        switch result {
        case .failure(let err):
            errorMessage = err.localizedDescription
        case .success(let urls):
            guard !urls.isEmpty else { return }
            let inbox = UpcelloAppGroup.shareInboxDirectory()
            try? FileManager.default.createDirectory(at: inbox, withIntermediateDirectories: true)
            _ = try? StorageProtectionPolicy.excludeFromBackup(at: inbox)

            var copied: [(url: URL, name: String)] = []
            for url in urls {
                let accessed = url.startAccessingSecurityScopedResource()
                defer { if accessed { url.stopAccessingSecurityScopedResource() } }
                let ext = url.pathExtension.isEmpty ? "png" : url.pathExtension
                let dest = inbox.appendingPathComponent("\(UUID().uuidString).\(ext)")
                if (try? FileManager.default.copyItem(at: url, to: dest)) != nil {
                    _ = try? StorageProtectionPolicy.excludeFromBackup(at: dest)
                    copied.append((dest, url.lastPathComponent))
                }
            }
            guard !copied.isEmpty else {
                errorMessage = "Could not read the selected file."
                return
            }
            if intoBatch || copied.count > 1 {
                for item in copied {
                    batchItems.append(IOSBatchItem(sourceURL: item.url, filename: item.name))
                }
                selectedDestination = .batch
            } else if let first = copied.first {
                loadImage(from: first.url, displayNameOverride: first.name)
                selectedDestination = .studio
            }
            IOSHaptics.selection()
        }
    }

    func pasteImageFromClipboard() {
        let pb = UIPasteboard.general
        guard let image = pb.image, let pngData = image.pngData() else {
            statusBanner = "No image found on the clipboard."
            return
        }
        let inbox = UpcelloAppGroup.shareInboxDirectory()
        try? FileManager.default.createDirectory(at: inbox, withIntermediateDirectories: true)
        let dest = inbox.appendingPathComponent("clipboard_\(UUID().uuidString).png")
        do {
            try pngData.write(to: dest, options: .atomic)
            _ = try? StorageProtectionPolicy.excludeFromBackup(at: dest)
            loadImage(from: dest, displayNameOverride: "Clipboard.png")
            selectedDestination = .studio
            IOSHaptics.selection()
        } catch {
            errorMessage = "Failed reading clipboard image."
        }
    }

    func closeCurrentDocument() {
        guard !isProcessing else { return }
        sourceURL = nil
        sourceFilename = ""
        decodedImage = nil
        sourceCGImage = nil
        resultCGImage = nil
        lastInMemoryResult = nil
        stagedExportURL = nil
        isSourceRAW = false
        savedToPhotosBanner = false
        statusBanner = nil
        errorMessage = nil
        viewport.resetView()
    }

    func loadImage(from url: URL, displayNameOverride: String? = nil) {
        guard !isProcessing else { return }
        isLoadingImage = true
        errorMessage = nil
        statusBanner = nil
        resultCGImage = nil
        lastInMemoryResult = nil
        stagedExportURL = nil
        savedToPhotosBanner = false
        viewport.resetView()

        let colorMode: ColorManagementMode = useSRGBReference ? .sRGBReference : .wideGamutPreserve
        let name = displayNameOverride ?? url.lastPathComponent
        let rawExt = UpcelloImageIO.supportedRAWExtensions.contains(url.pathExtension.lowercased())

        Task.detached(priority: .userInitiated) {
            do {
                let decoded = try UpcelloImageIO.decode(url: url, colorManagement: colorMode)
                let cg = try UpcelloImageIO.makeDisplayCGImage(
                    rgbHWC: decoded.rgbHWC,
                    alphaPlane: decoded.alphaPlane,
                    width: decoded.width,
                    height: decoded.height,
                    colorSpace: decoded.resolvedColorSpace()
                )
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.sourceURL = url
                    self.sourceFilename = name
                    self.decodedImage = decoded
                    self.sourceCGImage = cg
                    self.isSourceRAW = rawExt
                    self.isLoadingImage = false
                    self.isControlDeckExpanded = true
                }
            } catch {
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isLoadingImage = false
                    self.errorMessage = error.localizedDescription
                    IOSHaptics.error()
                }
            }
        }
    }

    // MARK: - Inference: 1-Tile Preview Crop, Full Upscale, and Checkpoint Resume

    func runPreviewCrop() {
        guard let decoded = decodedImage, let srcURL = sourceURL, !isProcessing else { return }
        guard isSelectedModelInstalled else {
            showOnboardingSheet = true
            return
        }
        errorMessage = nil
        statusBanner = nil
        isProcessing = true
        completedTiles = 0
        totalTiles = 1
        activeTileMs = nil

        let crop = viewport.previewCropPixelOrigin(
            inputWidth: decoded.width,
            inputHeight: decoded.height,
            scale: scale.rawValue
        )
        let chosenScale = scale
        let chosenCreativity = creativity
        let tierID = selectedTierID
        let strip512 = shouldUseStrip512MiB
        let colorSpace = decoded.resolvedColorSpace()

        activeTask?.cancel()
        activeTask = Task { [weak self] in
            guard let self else { return }
            defer {
                Task { @MainActor [weak self] in
                    self?.isProcessing = false
                }
            }
            do {
                let modelURL = try await ModelStore.shared.resolveModelURL(specifier: tierID)
                let res = try await UpcelloImagePipeline.previewCropInMemory(
                    decoded: decoded,
                    inputPath: srcURL.path,
                    modelURL: modelURL,
                    scale: chosenScale,
                    creativity: chosenCreativity,
                    cropOriginX: crop.x,
                    cropOriginY: crop.y,
                    forceStrip512MiB: strip512
                )
                let cg = try UpcelloImageIO.makeDisplayCGImage(
                    rgbHWC: res.rgbHWC,
                    alphaPlane: res.alphaPlane,
                    width: res.width,
                    height: res.height,
                    colorSpace: colorSpace
                )
                self.lastInMemoryResult = res
                self.resultCGImage = cg
                self.completedTiles = 1
                self.activeTileMs = res.summary.totalGpuMilliseconds
                self.statusBanner = "1-Tile Preview ready in \((res.summary.totalGpuMilliseconds / 1000.0).formatted(.number.precision(.fractionLength(1)))) s."
                await self.engineStore.refreshLastKernelProfile()
                IOSHaptics.success()
            } catch is CancellationError {
                self.statusBanner = "Preview cancelled."
            } catch {
                self.errorMessage = error.localizedDescription
                IOSHaptics.error()
            }
        }
    }

    func runFullUpscale(resuming manifest: TileCheckpointManifest? = nil) {
        guard let decoded = decodedImage, let srcURL = sourceURL, !isProcessing else { return }
        guard isSelectedModelInstalled else {
            showOnboardingSheet = true
            return
        }

        let chosenScale = manifest.flatMap { UpscaleFactor(rawValue: $0.scale) } ?? scale
        let chosenCreativity = manifest.flatMap { CreativityLevel(rawValue: $0.creativity) } ?? creativity
        let tierID = manifest?.modelTierID ?? selectedTierID
        let plan = TileGridPlanner.plan(
            inputSize: PixelSize(width: decoded.width, height: decoded.height),
            scale: chosenScale.rawValue
        )

        errorMessage = nil
        statusBanner = nil
        stagedExportURL = nil
        savedToPhotosBanner = false
        isProcessing = true
        completedTiles = manifest?.completedTiles ?? 0
        totalTiles = plan.totalTiles
        activeTileMs = nil

        let strip512 = shouldUseStrip512MiB || tierID == ComputeTier.compact.rawValue
        let jobID = manifest?.jobID ?? UUID()
        let displayName = sourceFilename.isEmpty ? srcURL.lastPathComponent : sourceFilename
        let outDims = "\(plan.outputSize.width)×\(plan.outputSize.height)"
        let fmt = exportFormat
        let bits = exportBitDepth
        let policy = metadataExportPolicy
        let colorSpace = decoded.resolvedColorSpace()

        activeTask?.cancel()
        activeTask = Task { [weak self] in
            guard let self else { return }
            defer {
                Task { @MainActor [weak storeRef = self] in
                    guard let storeRef else { return }
                    storeRef.isProcessing = false
                    storeRef.refreshCheckpoints()
                    storeRef.publishWidgetSnapshot()
                }
            }
            do {
                let modelURL = try await ModelStore.shared.resolveModelURL(specifier: tierID)
                let res = try await IOSBackgroundUpscaleCoordinator.shared.runWithBackgroundContinuation(
                    jobID: jobID,
                    filename: displayName,
                    outputDimensions: outDims,
                    scaleLabel: "×\(chosenScale.rawValue)",
                    creativityStop: chosenCreativity.rawValue,
                    totalTiles: plan.totalTiles,
                    onExpired: { [weak storeRef = self] in
                        Task { @MainActor in
                            storeRef?.activeTask?.cancel()
                        }
                    },
                    operation: { [weak storeRef = self] bgHandle in
                        try await UpcelloImagePipeline.upscaleInMemory(
                            decoded: decoded,
                            inputPath: srcURL.path,
                            inputFilename: displayName,
                            modelURL: modelURL,
                            modelTierID: tierID,
                            scale: chosenScale,
                            creativity: chosenCreativity,
                            forceStrip512MiB: strip512,
                            checkpointStore: .shared,
                            resumeManifest: manifest,
                            exportFormat: fmt,
                            exportBitDepth: bits,
                            metadataPolicy: policy,
                            onThermalBanner: { banner in
                                Task { @MainActor in
                                    storeRef?.thermalBannerText = banner
                                }
                            },
                            onTileProgress: { done, total, tileMs in
                                let secStr = (tileMs / 1000.0).formatted(.number.precision(.fractionLength(1)))
                                let subtitle = "Tile \(done) of \(total) · \(secStr) s"
                                bgHandle.updateProgress(completedTiles: done, totalTiles: total, subtitle: subtitle)
                                Task { @MainActor in
                                    guard let storeRef else { return }
                                    storeRef.completedTiles = done
                                    storeRef.totalTiles = total
                                    storeRef.activeTileMs = tileMs
                                    if done == total || done % 5 == 0 {
                                        IOSHaptics.tileMilestone()
                                    }
                                    storeRef.publishWidgetSnapshot(activeTitle: displayName, activeDone: done, activeTotal: total)
                                }
                            }
                        )
                    }
                )

                let cg = try UpcelloImageIO.makeDisplayCGImage(
                    rgbHWC: res.rgbHWC,
                    alphaPlane: res.alphaPlane,
                    width: res.width,
                    height: res.height,
                    colorSpace: colorSpace
                )
                self.lastInMemoryResult = res
                self.resultCGImage = cg
                self.completedTiles = res.summary.totalTiles
                self.totalTiles = res.summary.totalTiles
                self.statusBanner = "Upscaled to \(res.width)×\(res.height) in \((res.summary.totalGpuMilliseconds / 1000.0).formatted(.number.precision(.fractionLength(1)))) s GPU."
                await self.engineStore.refreshLastKernelProfile()
                IOSHaptics.success()

                if let hist = self.historyStore {
                    _ = try? await hist.record(from: res.summary, modelTierID: tierID, strippedGPS: policy.stripGPS)
                    await self.refreshHistory()
                }
            } catch UpcelloImageIOError.thermalPaused(_, let done, let total) {
                self.statusBanner = "Paused to cool down (\(done) of \(total) tiles saved). Tap Resume once cooled."
                self.refreshCheckpoints()
                IOSHaptics.warning()
            } catch is CancellationError {
                self.statusBanner = "Upscale paused. Completed tiles remain checkpointed."
                self.refreshCheckpoints()
            } catch UpcelloEngineError.cancelled {
                self.statusBanner = "Upscale paused. Completed tiles remain checkpointed."
                self.refreshCheckpoints()
            } catch {
                self.errorMessage = error.localizedDescription
                IOSHaptics.error()
            }
        }
    }

    func resumeCheckpoint(_ manifest: TileCheckpointManifest) {
        guard !isProcessing else { return }
        let url = URL(fileURLWithPath: manifest.inputPath)
        guard FileManager.default.fileExists(atPath: url.path) else {
            UpcelloTileCheckpointStore.shared.removeCheckpoint(jobID: manifest.jobID)
            refreshCheckpoints()
            errorMessage = "Original photo for this checkpoint is no longer available."
            return
        }
        selectedDestination = .studio
        isDrawerOpen = false
        if let s = UpscaleFactor(rawValue: manifest.scale) { scale = s }
        if let c = CreativityLevel(rawValue: manifest.creativity) { creativity = c }
        selectedTierID = manifest.modelTierID

        isLoadingImage = true
        let colorMode: ColorManagementMode = manifest.useSRGBReference ? .sRGBReference : .wideGamutPreserve
        Task.detached(priority: .userInitiated) {
            do {
                let decoded = try UpcelloImageIO.decode(url: url, colorManagement: colorMode)
                let cg = try UpcelloImageIO.makeDisplayCGImage(
                    rgbHWC: decoded.rgbHWC,
                    alphaPlane: decoded.alphaPlane,
                    width: decoded.width,
                    height: decoded.height,
                    colorSpace: decoded.resolvedColorSpace()
                )
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.sourceURL = url
                    self.sourceFilename = manifest.inputFilename
                    self.decodedImage = decoded
                    self.sourceCGImage = cg
                    self.isLoadingImage = false
                    self.runFullUpscale(resuming: manifest)
                }
            } catch {
                await MainActor.run { [weak self] in
                    self?.isLoadingImage = false
                    self?.errorMessage = error.localizedDescription
                }
            }
        }
    }

    func discardCheckpoint(_ manifest: TileCheckpointManifest) {
        UpcelloTileCheckpointStore.shared.removeCheckpoint(jobID: manifest.jobID)
        refreshCheckpoints()
        publishWidgetSnapshot()
    }

    func cancelActiveWork() {
        activeTask?.cancel()
        activeTask = nil
    }

    // MARK: - Export (Stage -> ShareLink / Save to Photos / Save to Files)

    func prepareExportFileIfNeeded() async -> URL? {
        if let existing = stagedExportURL, FileManager.default.fileExists(atPath: existing.path) {
            return existing
        }
        guard let result = lastInMemoryResult, let decoded = decodedImage else { return nil }
        isExporting = true
        defer { isExporting = false }

        let dir = UpcelloAppGroup.exportsStagingDirectory()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        _ = try? StorageProtectionPolicy.excludeFromBackup(at: dir)

        let stem = ((sourceFilename.isEmpty ? "Upcello" : sourceFilename) as NSString).deletingPathExtension
        let suffix = result.isPreviewCrop ? "preview_\(scale.rawValue)x" : "\(scale.rawValue)x"
        let outURL = dir.appendingPathComponent("\(stem)_\(suffix).\(exportFormat.rawValue)")

        let fmt = exportFormat
        let bits = (fmt == .png || fmt == .tiff) ? exportBitDepth : 8
        let policy = metadataExportPolicy
        let sourceMeta = decoded.metadata

        do {
            try await Task.detached(priority: .userInitiated) {
                try UpcelloImageIO.encode(
                    rgbHWC: result.rgbHWC,
                    width: result.width,
                    height: result.height,
                    alphaPlane: result.alphaPlane,
                    metadata: sourceMeta,
                    to: outURL,
                    format: fmt,
                    bitDepth: bits,
                    upscaledGainMap: result.gainMap,
                    metadataPolicy: policy
                )
            }.value
            _ = try? StorageProtectionPolicy.excludeFromBackup(at: outURL)
            stagedExportURL = outURL
            return outURL
        } catch {
            errorMessage = error.localizedDescription
            IOSHaptics.error()
            return nil
        }
    }

    func invalidateStagedExport() {
        stagedExportURL = nil
        savedToPhotosBanner = false
    }

    /// Saves the encoded file directly to Apple Photos using `.addOnly` authorization (preserving
    /// original EXIF, ICC profile, and ISO 21496-1 HDR Gain Map; triggers native prompt directly per 5.1.1(iv)).
    func saveResultToPhotos() async {
        guard let fileURL = await prepareExportFileIfNeeded() else { return }
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else {
            errorMessage = "Photos library write access was denied. Enable Add Photos Only in Settings > Upcello."
            IOSHaptics.warning()
            return
        }
        do {
            try await PHPhotoLibrary.shared().performChanges {
                let req = PHAssetCreationRequest.forAsset()
                let opts = PHAssetResourceCreationOptions()
                opts.originalFilename = fileURL.lastPathComponent
                req.addResource(with: .photo, fileURL: fileURL, options: opts)
            }
            savedToPhotosBanner = true
            statusBanner = "Saved \(fileURL.lastPathComponent) to Photos."
            IOSHaptics.success()
        } catch {
            errorMessage = "Could not save to Photos: \(error.localizedDescription)"
            IOSHaptics.error()
        }
    }

    // MARK: - Batch Queue

    func enqueueBatchURLs(_ urls: [URL]) {
        let existing = Set(batchItems.map(\.sourceURL))
        for url in urls where !existing.contains(url) {
            batchItems.append(IOSBatchItem(sourceURL: url))
        }
    }

    func removeBatchItem(_ item: IOSBatchItem) {
        batchItems.removeAll { $0.id == item.id }
    }

    func clearCompletedBatchItems() {
        batchItems.removeAll {
            if case .succeeded = $0.status { return true }
            return false
        }
    }

    func runBatchQueue() {
        guard !isRunningBatch, !isProcessing, !batchItems.isEmpty else { return }
        guard isSelectedModelInstalled else {
            showOnboardingSheet = true
            return
        }
        isRunningBatch = true
        isProcessing = true
        errorMessage = nil

        let chosenScale = scale
        let chosenCreativity = creativity
        let tierID = selectedTierID
        let fmt = exportFormat
        let bits = (fmt == .png || fmt == .tiff) ? exportBitDepth : 8
        let policy = metadataExportPolicy
        let strip512 = shouldUseStrip512MiB
        let exportDir = UpcelloAppGroup.exportsStagingDirectory()

        activeTask?.cancel()
        activeTask = Task { [weak self] in
            guard let self else { return }
            defer {
                Task { @MainActor [weak self] in
                    self?.isRunningBatch = false
                    self?.isProcessing = false
                    self?.refreshCheckpoints()
                    self?.publishWidgetSnapshot()
                }
            }
            try? FileManager.default.createDirectory(at: exportDir, withIntermediateDirectories: true)
            _ = try? StorageProtectionPolicy.excludeFromBackup(at: exportDir)

            guard let modelURL = try? await ModelStore.shared.resolveModelURL(specifier: tierID) else {
                self.errorMessage = "Selected model is not installed."
                return
            }

            let itemsSnapshot = self.batchItems
            for item in itemsSnapshot {
                if Task.isCancelled { break }
                if case .succeeded = item.status { continue }

                let stem = (item.filename as NSString).deletingPathExtension
                let outURL = exportDir.appendingPathComponent("\(stem)_\(chosenScale.rawValue)x.\(fmt.rawValue)")
                if let idx = self.batchItems.firstIndex(where: { $0.id == item.id }) {
                    self.batchItems[idx].status = .running(completedTiles: 0, totalTiles: 1)
                }

                do {
                    let summary = try await IOSBackgroundUpscaleCoordinator.shared.runWithBackgroundContinuation(
                        jobID: item.id,
                        filename: item.filename,
                        outputDimensions: "×\(chosenScale.rawValue)",
                        scaleLabel: "×\(chosenScale.rawValue)",
                        creativityStop: chosenCreativity.rawValue,
                        totalTiles: 1,
                        onExpired: { [weak storeRef = self] in
                            Task { @MainActor in storeRef?.activeTask?.cancel() }
                        },
                        operation: { [weak storeRef = self] bgHandle in
                            try await UpcelloImagePipeline.upscaleFile(
                                inputURL: item.sourceURL,
                                outputURL: outURL,
                                modelURL: modelURL,
                                scale: chosenScale,
                                creativity: chosenCreativity,
                                requestedBitDepth: bits,
                                requestedFormat: fmt,
                                metadataPolicy: policy,
                                forceStrip512MiB: strip512,
                                checkpointStore: .shared,
                                modelTierID: tierID,
                                onThermalBanner: { banner in
                                    Task { @MainActor in storeRef?.thermalBannerText = banner }
                                },
                                onTileProgress: { done, total, tileMs in
                                    bgHandle.updateProgress(completedTiles: done, totalTiles: total, subtitle: "Tile \(done) of \(total)")
                                    Task { @MainActor in
                                        guard let storeRef else { return }
                                        storeRef.completedTiles = done
                                        storeRef.totalTiles = total
                                        storeRef.activeTileMs = tileMs
                                        if let idx = storeRef.batchItems.firstIndex(where: { $0.id == item.id }) {
                                            storeRef.batchItems[idx].status = .running(completedTiles: done, totalTiles: total)
                                        }
                                    }
                                }
                            )
                        }
                    )
                    if let idx = self.batchItems.firstIndex(where: { $0.id == item.id }) {
                        self.batchItems[idx].status = .succeeded(
                            outputURL: outURL,
                            outputDimensions: "\(summary.outputWidth)×\(summary.outputHeight)",
                            durationSeconds: summary.totalGpuMilliseconds / 1000.0
                        )
                    }
                    if let hist = self.historyStore {
                        _ = try? await hist.record(from: summary, modelTierID: tierID, strippedGPS: policy.stripGPS)
                        await self.refreshHistory()
                    }
                    IOSHaptics.tileMilestone()
                } catch UpcelloImageIOError.thermalPaused(let cpID, let done, let total) {
                    if let idx = self.batchItems.firstIndex(where: { $0.id == item.id }), let cpID {
                        self.batchItems[idx].status = .pausedThermal(checkpointID: cpID, completedTiles: done, totalTiles: total)
                    }
                    self.statusBanner = "Batch paused to cool down. Completed tiles are checkpointed."
                    IOSHaptics.warning()
                    break
                } catch is CancellationError {
                    break
                } catch {
                    if let idx = self.batchItems.firstIndex(where: { $0.id == item.id }) {
                        self.batchItems[idx].status = .failed(error.localizedDescription)
                    }
                }
            }
        }
    }

    // MARK: - Model Store Actions (4.2.3(ii) Transparent Download & Consent)

    func downloadModel(id: String, allowExpensiveNetwork: Bool = false) {
        guard downloadingTierID == nil else { return }
        downloadingTierID = id
        downloadProgress = ModelDownloadProgress(
            modelID: id,
            bytesDownloaded: 0,
            totalBytes: ModelCatalog.entry(id: id)?.approximateBytes ?? 1,
            fractionCompleted: 0,
            bytesPerSecond: 0,
            activeStreams: 4,
            phase: "downloading"
        )
        errorMessage = nil

        downloadTask?.cancel()
        downloadTask = Task { [weak self] in
            guard let self else { return }
            defer {
                Task { @MainActor [weak storeRef = self] in
                    storeRef?.downloadingTierID = nil
                    storeRef?.downloadProgress = nil
                }
            }
            do {
                _ = try await ModelStore.shared.installModel(
                    id: id,
                    allowExpensiveNetwork: allowExpensiveNetwork
                ) { [weak storeRef = self] prog in
                    Task { @MainActor in
                        storeRef?.downloadProgress = prog
                    }
                }
                self.selectedTierID = id
                await self.refreshModels()
                self.statusBanner = "\(ModelCatalog.entry(id: id)?.displayName ?? id) model verified and ready."
                IOSHaptics.success()
                if self.showOnboardingSheet {
                    self.dismissOnboarding()
                }
            } catch ModelStoreError.admissionDenied(let decision) {
                switch decision {
                case .requiresExpensiveNetworkConsent(let bytes):
                    let gb = ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file)
                    self.pendingExpensiveConsentTierID = id
                    self.pendingExpensiveConsentMessage = "Downloading \(gb) over a cellular or hotspot connection may use substantial mobile data. Continue anyway?"
                case .blockedLowDataMode:
                    self.pendingExpensiveConsentTierID = id
                    self.pendingExpensiveConsentMessage = "Low Data Mode is currently enabled on this network. Override Low Data Mode and download now?"
                default:
                    self.errorMessage = ModelStoreError.admissionDenied(decision).localizedDescription
                }
                IOSHaptics.warning()
            } catch is CancellationError {
                await self.refreshModels()
                self.statusBanner = "Download paused. Partial progress is saved."
            } catch {
                await self.refreshModels()
                self.errorMessage = error.localizedDescription
                IOSHaptics.error()
            }
        }
    }

    func pauseModelDownload() {
        downloadTask?.cancel()
        downloadTask = nil
    }

    func discardPartialDownload(id: String) async {
        try? await ModelStore.shared.discardPartialDownload(id: id)
        await refreshModels()
    }

    func verifyModel(id: String) async {
        guard verifyingTierID == nil else { return }
        verifyingTierID = id
        verifyProgress = 0
        defer {
            verifyingTierID = nil
            verifyProgress = 0
        }
        do {
            _ = try await ModelStore.shared.verifyInstalledModel(id: id) { [weak storeRef = self] frac in
                Task { @MainActor in storeRef?.verifyProgress = frac }
            }
            statusBanner = "SHA-256 checksum verified for \(ModelCatalog.entry(id: id)?.displayName ?? id)."
            IOSHaptics.success()
        } catch {
            errorMessage = error.localizedDescription
            IOSHaptics.error()
        }
    }

    func removeModel(id: String) async {
        do {
            try await ModelStore.shared.removeModel(id: id)
            await UpcelloInferenceEngine.shared.unloadModel()
            await refreshModels()
            statusBanner = "Removed \(ModelCatalog.entry(id: id)?.displayName ?? id) weights."
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func clearPSOCache() async {
        let freed = await ModelStore.shared.clearPSOCache()
        await refreshModels()
        let str = ByteCountFormatter.string(fromByteCount: Int64(freed), countStyle: .file)
        statusBanner = "Cleared \(str) of Metal 4 shader caches."
    }

    func deleteHistoryEntry(_ entry: UpscaleHistoryEntrySnapshot) async {
        try? await historyStore?.delete(id: entry.id)
        await refreshHistory()
    }

    // MARK: - Widget Snapshot Sync

    private func publishWidgetSnapshot(activeTitle: String? = nil, activeDone: Int = 0, activeTotal: Int = 0) {
        let installedCount = modelStatuses.filter {
            if case .installed = $0.state { return true }
            return false
        }.count
        let latest = historyEntries.first
        let snap = UpcelloWidgetStatusSnapshot(
            updatedAt: Date(),
            installedTierName: ModelCatalog.entry(id: selectedTierID)?.displayName,
            installedModelCount: installedCount,
            lastFilename: latest?.inputFilename,
            lastInputDimensions: latest.map { "\($0.inputWidth)×\($0.inputHeight)" },
            lastOutputDimensions: latest.map { "\($0.outputWidth)×\($0.outputHeight)" },
            lastScale: latest?.scale,
            lastDurationSeconds: latest.map { $0.totalGpuMilliseconds / 1000.0 },
            activeJobTitle: activeTitle,
            activeCompletedTiles: activeDone,
            activeTotalTiles: activeTotal,
            resumableCheckpointCount: resumableCheckpoints.count
        )
        UpcelloWidgetStatusSnapshot.save(snap)
        WidgetCenter.shared.reloadAllTimelines()
    }

    private static func inferExtension(from data: Data) -> String {
        if data.count >= 12 {
            let header = [UInt8](data.prefix(12))
            if header[0] == 0x89 && header[1] == 0x50 && header[2] == 0x4E && header[3] == 0x47 {
                return "png"
            }
            if header[0] == 0xFF && header[1] == 0xD8 && header[2] == 0xFF {
                return "jpg"
            }
            if (header[0] == 0x49 && header[1] == 0x49) || (header[0] == 0x4D && header[1] == 0x4D) {
                return "dng"
            }
            if header[4] == 0x66 && header[5] == 0x74 && header[6] == 0x79 && header[7] == 0x70 {
                return "heic"
            }
        }
        return "heic"
    }
}
