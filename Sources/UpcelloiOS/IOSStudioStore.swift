import CoreGraphics
import Foundation
import ImageIO
import Observation
import os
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
    var openedHistoryEntry: UpscaleHistoryEntrySnapshot?
    var isSourceRAW = false
    var isLoadingImage = false
    var isExporting = false
    var savedToPhotosBanner = false

    // MARK: - Controls (UserDefaults-backed)
    var scale: UpscaleFactor = .x4
    var creativity: CreativityLevel = .balanced
    var selectedTierID: String = ComputeTier.studio.rawValue {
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
    private var backgroundExportTask: Task<URL?, Never>?
    private var lastRecordedHistoryEntryID: UUID?
    private var historyStore: UpcelloHistoryStore?
    private var thermalObserver: NSObjectProtocol?
    private var memoryWarningObserver: NSObjectProtocol?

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
        self.memoryWarningObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                await self?.handleMemoryWarning()
            }
        }
        refreshThermalState()
    }

    func handleMemoryWarning() async {
        guard !isProcessing, !isRunningBatch else { return }
        // Reclaim idle cached output/preview buffers and unload the idle Metal engine under Jetsam pressure.
        backgroundExportTask?.cancel()
        backgroundExportTask = nil
        resultCGImage = nil
        lastInMemoryResult = nil
        if !isExporting {
            stagedExportURL = nil
            openedHistoryEntry = nil
        }
        await UpcelloInferenceEngine.shared.unloadModel()
    }

    // MARK: - Computed Properties

    var hasExportableResult: Bool {
        if lastInMemoryResult != nil { return true }
        if let url = stagedExportURL, FileManager.default.fileExists(atPath: url.path) { return true }
        return false
    }

    var currentPlan: TileGridPlan? {
        guard let decoded = decodedImage else { return nil }
        return TileGridPlanner.plan(
            inputSize: PixelSize(width: decoded.width, height: decoded.height),
            scale: scale.rawValue
        )
    }

    var shouldUseStrip512MiB: Bool {
        // Bit-exact 512 MiB strip-tiled activation heap on 12 GB iPhones/iPads (613.7 MiB dirty RAM on A19 Pro)
        engineStore.hardwareProfile.prefersStrip512MiB(isMacOS: false)
    }

    var estimatedSecondsPerTile: Double {
        let is16GBOrMore = engineStore.hardwareProfile.physicalMemoryBytes >= 16 * 1_073_741_824
        if is16GBOrMore {
            return selectedTierID == ComputeTier.reference.rawValue ? 7.2 : 4.7
        }
        return 11.5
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
        return ComputeTier.studio.rawValue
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

        await refreshModels()
        await UpcelloInferenceEngine.shared.setProfilingEnabled(enableDetailedTelemetry)
        await engineStore.refreshLastKernelProfile()
        refreshCheckpoints()
        await refreshHistory()
        consumePendingShareInbox()
        UpcelloShareInboxStore.pruneOldFiles(olderThanHours: 24)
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
        backgroundExportTask?.cancel()
        backgroundExportTask = nil
        sourceURL = nil
        sourceFilename = ""
        decodedImage = nil
        sourceCGImage = nil
        resultCGImage = nil
        lastInMemoryResult = nil
        stagedExportURL = nil
        openedHistoryEntry = nil
        lastRecordedHistoryEntryID = nil
        isSourceRAW = false
        savedToPhotosBanner = false
        statusBanner = nil
        errorMessage = nil
        viewport.resetView()
    }

    func loadImage(from url: URL, displayNameOverride: String? = nil, completionBanner: String? = nil) {
        guard !isProcessing else { return }
        backgroundExportTask?.cancel()
        backgroundExportTask = nil
        isLoadingImage = true
        errorMessage = nil
        statusBanner = nil
        resultCGImage = nil
        lastInMemoryResult = nil
        stagedExportURL = nil
        openedHistoryEntry = nil
        lastRecordedHistoryEntryID = nil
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
                    if let completionBanner {
                        self.statusBanner = completionBanner
                    }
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
        backgroundExportTask?.cancel()
        backgroundExportTask = nil
        errorMessage = nil
        statusBanner = nil
        // Release any previous 4K/8K in-memory result before allocating a new preview buffer.
        lastInMemoryResult = nil
        resultCGImage = nil
        stagedExportURL = nil
        openedHistoryEntry = nil
        lastRecordedHistoryEntryID = nil
        savedToPhotosBanner = false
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

        backgroundExportTask?.cancel()
        backgroundExportTask = nil
        errorMessage = nil
        statusBanner = nil
        // Release any previous 4K/8K in-memory RGB buffer and display CGImage before allocating the next output.
        lastInMemoryResult = nil
        resultCGImage = nil
        stagedExportURL = nil
        openedHistoryEntry = nil
        lastRecordedHistoryEntryID = nil
        savedToPhotosBanner = false
        isProcessing = true
        completedTiles = manifest?.completedTiles ?? 0
        totalTiles = plan.totalTiles
        activeTileMs = nil

        let strip512 = shouldUseStrip512MiB
        let jobID = manifest?.jobID ?? UUID()
        let displayName = sourceFilename.isEmpty ? srcURL.lastPathComponent : sourceFilename
        let outDims = "\(plan.outputSize.width)×\(plan.outputSize.height)"
        let fmt = exportFormat
        let bits = exportBitDepth
        let policy = metadataExportPolicy
        let colorSpace = decoded.resolvedColorSpace()
        let checkpointWriter = AsyncCheckpointWriter(store: .shared)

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
                    onDrainBeforeExpiration: {
                        _ = await checkpointWriter.drain(timeoutSeconds: IOSBackgroundUpscaleCoordinator.maxExpirationDrainSeconds)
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
                            },
                            checkpointWriter: checkpointWriter,
                            shouldCancel: { Task.isCancelled || bgHandle.isExpired }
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

                let recordedID: UUID?
                if let hist = self.historyStore {
                    recordedID = try? await hist.record(from: res.summary, modelTierID: tierID, strippedGPS: policy.stripGPS)
                    self.lastRecordedHistoryEntryID = recordedID
                    await self.refreshHistory()
                } else {
                    recordedID = nil
                }

                // Persist the upscaled output in the background to backup-excluded `Exports/` so both
                // History tap-to-open and Export/Save-to-Photos work instantaneously without re-encoding.
                let effectiveBits = (fmt == .png || fmt == .tiff) ? bits : 8
                let exportStem = (displayName as NSString).deletingPathExtension
                let sourceMeta = decoded.metadata
                let histRef = self.historyStore
                self.backgroundExportTask?.cancel()
                self.backgroundExportTask = Task.detached(priority: .userInitiated) { [weak storeRef = self] in
                    guard !Task.isCancelled else { return nil }
                    let outURL = IOSStudioStore.uniqueExportFileURL(
                        stem: exportStem,
                        scale: chosenScale.rawValue,
                        isPreviewCrop: false,
                        format: fmt
                    )
                    do {
                        try UpcelloImageIO.encode(
                            rgbHWC: res.rgbHWC,
                            width: res.width,
                            height: res.height,
                            alphaPlane: res.alphaPlane,
                            metadata: sourceMeta,
                            to: outURL,
                            format: fmt,
                            bitDepth: effectiveBits,
                            upscaledGainMap: res.gainMap,
                            metadataPolicy: policy
                        )
                        _ = try? StorageProtectionPolicy.excludeFromBackup(at: outURL)
                        if let recordedID, let histRef {
                            try? await histRef.updateOutputPath(
                                id: recordedID,
                                outputPath: outURL.path,
                                format: fmt.rawValue,
                                bitDepth: effectiveBits
                            )
                        }
                        await MainActor.run {
                            guard let storeRef else { return }
                            let currentBits = (storeRef.exportFormat == .png || storeRef.exportFormat == .tiff)
                                ? storeRef.exportBitDepth
                                : 8
                            if storeRef.lastRecordedHistoryEntryID == recordedID,
                               storeRef.stagedExportURL == nil,
                               storeRef.exportFormat == fmt,
                               currentBits == effectiveBits,
                               storeRef.stripGPS == policy.stripGPS,
                               storeRef.includeIPTCDigitalSourceType == policy.includeIPTCDigitalSourceType {
                                storeRef.stagedExportURL = outURL
                            }
                        }
                        if let storeRef {
                            await storeRef.refreshHistory()
                        }
                        return outURL
                    } catch {
                        try? FileManager.default.removeItem(at: outURL)
                        return nil
                    }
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
        if let bgTask = backgroundExportTask {
            isExporting = true
            _ = await bgTask.value
            isExporting = false
            if let existing = stagedExportURL, FileManager.default.fileExists(atPath: existing.path) {
                return existing
            }
        }
        guard let result = lastInMemoryResult, let decoded = decodedImage else { return nil }
        isExporting = true
        defer { isExporting = false }

        let fmt = exportFormat
        let bits = (fmt == .png || fmt == .tiff) ? exportBitDepth : 8
        let policy = metadataExportPolicy
        let sourceMeta = decoded.metadata
        let stem = ((sourceFilename.isEmpty ? "Upcello" : sourceFilename) as NSString).deletingPathExtension
        let outURL = Self.uniqueExportFileURL(
            stem: stem,
            scale: result.summary.scale,
            isPreviewCrop: result.isPreviewCrop,
            format: fmt
        )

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
            if !result.isPreviewCrop, let entryID = lastRecordedHistoryEntryID, let hist = historyStore {
                try? await hist.updateOutputPath(
                    id: entryID,
                    outputPath: outURL.path,
                    format: fmt.rawValue,
                    bitDepth: bits
                )
                await refreshHistory()
            }
            return outURL
        } catch {
            errorMessage = error.localizedDescription
            IOSHaptics.error()
            return nil
        }
    }

    func invalidateStagedExport() {
        backgroundExportTask?.cancel()
        backgroundExportTask = nil
        // Preserve stagedExportURL when viewing a reopened History entry that has no in-memory pixels to re-encode.
        if lastInMemoryResult != nil {
            stagedExportURL = nil
        }
        savedToPhotosBanner = false
    }

    /// Saves an already-encoded file to Apple Photos outside `@MainActor` isolation.
    /// PhotoKit invokes `performChanges`'s non-`@Sendable` change block on a private background
    /// serial queue; running inside `Task.detached` with an explicitly `@Sendable` change block
    /// prevents Swift 6 from emitting a main-executor assertion (`_dispatch_assert_queue_fail`).
    nonisolated static func saveFileToPhotoLibrary(_ fileURL: URL) async throws {
        let url = fileURL
        let filename = fileURL.lastPathComponent
        try await Task.detached(priority: .userInitiated) {
            let changeBlock: @Sendable () -> Void = {
                let req = PHAssetCreationRequest.forAsset()
                let opts = PHAssetResourceCreationOptions()
                opts.originalFilename = filename
                opts.shouldMoveFile = false
                req.addResource(with: .photo, fileURL: url, options: opts)
            }
            try await PHPhotoLibrary.shared().performChanges(changeBlock)
        }.value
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
            try await Self.saveFileToPhotoLibrary(fileURL)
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
        let pendingItems = batchItems.filter {
            if case .succeeded = $0.status { return false }
            return true
        }
        guard !pendingItems.isEmpty else { return }

        // Release any stale Studio 4K/8K output buffers before allocating batch inference buffers.
        backgroundExportTask?.cancel()
        backgroundExportTask = nil
        lastInMemoryResult = nil
        resultCGImage = nil
        stagedExportURL = nil
        openedHistoryEntry = nil
        lastRecordedHistoryEntryID = nil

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

        // Pre-compute aggregate tile count across all queued images from lightweight image headers (no pixel decode).
        let estimatedTilesPerItem: [Int] = pendingItems.map { item in
            Self.estimatedTileCount(for: item.sourceURL, scale: chosenScale.rawValue)
        }
        let initialAggregateTotalTiles = max(1, estimatedTilesPerItem.reduce(0, +))
        let batchJobID = UUID()
        let batchDisplayTitle = pendingItems.count == 1
            ? pendingItems[0].filename
            : "\(pendingItems.count) photos"
        let batchDimensionsLabel = pendingItems.count == 1
            ? "×\(chosenScale.rawValue)"
            : "\(pendingItems.count) items · ×\(chosenScale.rawValue)"
        let checkpointWriter = AsyncCheckpointWriter(store: .shared)

        completedTiles = 0
        totalTiles = initialAggregateTotalTiles
        activeTileMs = nil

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

            let progressState = OSAllocatedUnfairLock<(priorCompleted: Int, aggregateTotal: Int)>(
                initialState: (0, initialAggregateTotalTiles)
            )

            // Wrap the entire batch in ONE BGContinuedProcessingTask so iOS 27 keeps GPU execution
            // alive seamlessly from Image 1 through Image N after moving to the background.
            do {
                try await IOSBackgroundUpscaleCoordinator.shared.runWithBackgroundContinuation(
                    jobID: batchJobID,
                    filename: batchDisplayTitle,
                    outputDimensions: batchDimensionsLabel,
                    scaleLabel: "×\(chosenScale.rawValue)",
                    creativityStop: chosenCreativity.rawValue,
                    totalTiles: initialAggregateTotalTiles,
                    onExpired: { [weak storeRef = self] in
                        Task { @MainActor in storeRef?.activeTask?.cancel() }
                    },
                    onDrainBeforeExpiration: {
                        _ = await checkpointWriter.drain(timeoutSeconds: IOSBackgroundUpscaleCoordinator.maxExpirationDrainSeconds)
                    },
                    operation: { [weak storeRef = self] bgHandle in
                        for (itemIndex, item) in pendingItems.enumerated() {
                            if Task.isCancelled || bgHandle.isExpired { break }

                            let estimatedTiles = estimatedTilesPerItem[itemIndex]
                            let stem = (item.filename as NSString).deletingPathExtension
                            let outURL = IOSStudioStore.uniqueExportFileURL(
                                stem: stem,
                                scale: chosenScale.rawValue,
                                isPreviewCrop: false,
                                format: fmt
                            )
                            await MainActor.run {
                                guard let storeRef else { return }
                                if let idx = storeRef.batchItems.firstIndex(where: { $0.id == item.id }) {
                                    storeRef.batchItems[idx].status = .running(completedTiles: 0, totalTiles: estimatedTiles)
                                }
                            }

                            let itemAdjusted = OSAllocatedUnfairLock<Bool>(initialState: false)
                            do {
                                let summary = try await UpcelloImagePipeline.upscaleFile(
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
                                        let (aggDone, aggTotal) = progressState.withLock { st -> (Int, Int) in
                                            let needsAdjust = itemAdjusted.withLock { adjusted -> Bool in
                                                if adjusted { return false }
                                                adjusted = true
                                                return true
                                            }
                                            if needsAdjust && total != estimatedTiles {
                                                st.aggregateTotal = max(1, st.aggregateTotal + (total - estimatedTiles))
                                            }
                                            let currentDone = st.priorCompleted + done
                                            let currentTotal = max(currentDone, st.aggregateTotal)
                                            return (currentDone, currentTotal)
                                        }
                                        let sub = pendingItems.count > 1
                                            ? "Photo \(itemIndex + 1)/\(pendingItems.count) · Tile \(done)/\(total)"
                                            : "Tile \(done) of \(total)"
                                        bgHandle.updateProgress(completedTiles: aggDone, totalTiles: aggTotal, subtitle: sub)
                                        Task { @MainActor in
                                            guard let storeRef else { return }
                                            storeRef.completedTiles = aggDone
                                            storeRef.totalTiles = aggTotal
                                            storeRef.activeTileMs = tileMs
                                            if let idx = storeRef.batchItems.firstIndex(where: { $0.id == item.id }) {
                                                storeRef.batchItems[idx].status = .running(completedTiles: done, totalTiles: total)
                                            }
                                            storeRef.publishWidgetSnapshot(
                                                activeTitle: item.filename,
                                                activeDone: aggDone,
                                                activeTotal: aggTotal
                                            )
                                        }
                                    },
                                    checkpointWriter: checkpointWriter,
                                    shouldCancel: { Task.isCancelled || bgHandle.isExpired }
                                )

                                let actualTiles = max(1, summary.totalTiles)
                                let (aggDone, aggTotal) = progressState.withLock { st -> (Int, Int) in
                                    let needsAdjust = itemAdjusted.withLock { adjusted -> Bool in
                                        if adjusted { return false }
                                        adjusted = true
                                        return true
                                    }
                                    if needsAdjust && actualTiles != estimatedTiles {
                                        st.aggregateTotal = max(1, st.aggregateTotal + (actualTiles - estimatedTiles))
                                    }
                                    st.priorCompleted += actualTiles
                                    return (st.priorCompleted, max(st.priorCompleted, st.aggregateTotal))
                                }
                                bgHandle.updateProgress(
                                    completedTiles: aggDone,
                                    totalTiles: aggTotal,
                                    subtitle: "Completed \(itemIndex + 1)/\(pendingItems.count) · \(item.filename)"
                                )

                                await MainActor.run {
                                    guard let storeRef else { return }
                                    storeRef.completedTiles = aggDone
                                    storeRef.totalTiles = aggTotal
                                    if let idx = storeRef.batchItems.firstIndex(where: { $0.id == item.id }) {
                                        storeRef.batchItems[idx].status = .succeeded(
                                            outputURL: outURL,
                                            outputDimensions: "\(summary.outputWidth)×\(summary.outputHeight)",
                                            durationSeconds: summary.totalGpuMilliseconds / 1000.0
                                        )
                                    }
                                    IOSHaptics.tileMilestone()
                                }
                                if let storeRef, let hist = await MainActor.run(body: { storeRef.historyStore }) {
                                    _ = try? await hist.record(from: summary, modelTierID: tierID, strippedGPS: policy.stripGPS)
                                    await storeRef.refreshHistory()
                                }
                            } catch UpcelloImageIOError.thermalPaused(let cpID, let done, let total) {
                                await MainActor.run {
                                    guard let storeRef else { return }
                                    if let idx = storeRef.batchItems.firstIndex(where: { $0.id == item.id }), let cpID {
                                        storeRef.batchItems[idx].status = .pausedThermal(checkpointID: cpID, completedTiles: done, totalTiles: total)
                                    }
                                    storeRef.statusBanner = "Batch paused to cool down. Completed tiles are checkpointed."
                                    IOSHaptics.warning()
                                }
                                throw UpcelloImageIOError.thermalPaused(checkpointID: cpID, completedTiles: done, totalTiles: total)
                            } catch is CancellationError {
                                throw CancellationError()
                            } catch UpcelloEngineError.cancelled {
                                throw CancellationError()
                            } catch {
                                // Advance past failed item's estimated tiles so aggregate progress stays monotonic.
                                progressState.withLock { st in
                                    st.priorCompleted += estimatedTiles
                                }
                                await MainActor.run {
                                    guard let storeRef else { return }
                                    if let idx = storeRef.batchItems.firstIndex(where: { $0.id == item.id }) {
                                        storeRef.batchItems[idx].status = .failed(error.localizedDescription)
                                    }
                                }
                            }
                        }
                    }
                )
            } catch UpcelloImageIOError.thermalPaused {
                // Status banner and per-item thermal pause state already recorded inside the operation.
            } catch is CancellationError {
                self.statusBanner = "Batch paused. Completed tiles remain checkpointed."
            } catch {
                self.errorMessage = error.localizedDescription
            }
        }
    }

    private static func estimatedTileCount(for url: URL, scale: Int) -> Int {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let rawW = props[kCGImagePropertyPixelWidth] as? Int,
              let rawH = props[kCGImagePropertyPixelHeight] as? Int,
              rawW > 0, rawH > 0 else {
            return 1
        }
        let orientation = (props[kCGImagePropertyOrientation] as? UInt32) ?? 1
        let swapsAxes = (5...8).contains(orientation)
        let w = swapsAxes ? rawH : rawW
        let h = swapsAxes ? rawW : rawH
        return max(1, TileGridPlanner.plan(inputSize: PixelSize(width: w, height: h), scale: scale).totalTiles)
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
        guard !isProcessing, !isRunningBatch else {
            errorMessage = "Finish or cancel active upscaling before deleting a model."
            return
        }
        do {
            await UpcelloInferenceEngine.shared.unloadModel()
            try await ModelStore.shared.removeModel(id: id)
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

    func openHistoryEntry(_ entry: UpscaleHistoryEntrySnapshot) {
        guard !isProcessing else {
            statusBanner = "Finish or pause the active upscale before opening a History item."
            return
        }

        selectedDestination = .studio
        isDrawerOpen = false
        if let s = UpscaleFactor(rawValue: entry.scale) {
            scale = s
        }
        if let c = CreativityLevel(rawValue: entry.creativity) {
            creativity = c
        }
        if ModelCatalog.entry(id: entry.modelTierID) != nil {
            selectedTierID = entry.modelTierID
        }

        let fm = FileManager.default
        let outURL: URL? = entry.outputPath.isEmpty ? nil : URL(fileURLWithPath: entry.outputPath)
        let inURL: URL? = entry.inputPath.isEmpty ? nil : URL(fileURLWithPath: entry.inputPath)
        let hasOutput = outURL.map { fm.fileExists(atPath: $0.path) } ?? false
        let hasInput = inURL.map { fm.fileExists(atPath: $0.path) } ?? false

        if hasOutput, let outURL {
            backgroundExportTask?.cancel()
            backgroundExportTask = nil
            isLoadingImage = true
            errorMessage = nil
            statusBanner = nil
            savedToPhotosBanner = false
            lastInMemoryResult = nil
            decodedImage = nil
            viewport.resetView()

            let inputToDecode: URL? = hasInput ? inURL : nil
            let rawExt = inputToDecode.map {
                UpcelloImageIO.supportedRAWExtensions.contains($0.pathExtension.lowercased())
            } ?? false

            Task.detached(priority: .userInitiated) { [weak self] in
                let afterCG = IOSStudioStore.decodeLightweightDisplayCGImage(at: outURL, maxPixelSize: 4096)
                let beforeCG = inputToDecode.flatMap {
                    IOSStudioStore.decodeLightweightDisplayCGImage(at: $0, maxPixelSize: 4096)
                }
                await MainActor.run {
                    guard let self else { return }
                    guard let afterCG else {
                        self.isLoadingImage = false
                        self.errorMessage = "Could not open saved image for \(entry.inputFilename)."
                        IOSHaptics.error()
                        return
                    }
                    self.sourceURL = (beforeCG != nil) ? inputToDecode : nil
                    self.sourceFilename = entry.inputFilename
                    self.decodedImage = nil
                    self.sourceCGImage = beforeCG ?? afterCG
                    self.resultCGImage = (beforeCG != nil) ? afterCG : nil
                    self.lastInMemoryResult = nil
                    self.stagedExportURL = outURL
                    self.openedHistoryEntry = entry
                    self.lastRecordedHistoryEntryID = entry.id
                    self.isSourceRAW = rawExt
                    self.completedTiles = entry.totalTiles
                    self.totalTiles = entry.totalTiles
                    self.activeTileMs = nil
                    self.isLoadingImage = false
                    self.isControlDeckExpanded = true
                    self.viewport.resetView()
                    self.statusBanner = "Opened \(entry.inputFilename) from History."
                    IOSHaptics.selection()
                }
            }
            return
        }

        if hasInput, let inURL {
            loadImage(
                from: inURL,
                displayNameOverride: entry.inputFilename,
                completionBanner: "Loaded original \(entry.inputFilename). Tap Upscale to regenerate."
            )
            return
        }

        errorMessage = "Saved image for \(entry.inputFilename) is no longer on this device."
        statusBanner = nil
        IOSHaptics.warning()
    }

    func deleteHistoryEntry(_ entry: UpscaleHistoryEntrySnapshot) async {
        try? await historyStore?.delete(id: entry.id)
        Self.removeManagedExportIfOwned(path: entry.outputPath)
        if stagedExportURL?.path == entry.outputPath {
            stagedExportURL = nil
        }
        if openedHistoryEntry?.id == entry.id {
            openedHistoryEntry = nil
        }
        if lastRecordedHistoryEntryID == entry.id {
            lastRecordedHistoryEntryID = nil
        }
        await refreshHistory()
    }

    private nonisolated static func uniqueExportFileURL(
        stem: String,
        scale: Int,
        isPreviewCrop: Bool,
        format: UpcelloImageFormat
    ) -> URL {
        let dir = UpcelloAppGroup.exportsStagingDirectory()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        _ = try? StorageProtectionPolicy.excludeFromBackup(at: dir)
        let cleanStem = stem.isEmpty ? "Upcello" : stem
        let suffix = isPreviewCrop ? "preview_\(scale)x" : "\(scale)x"
        let token = String(UUID().uuidString.prefix(8)).lowercased()
        let ext = (format == .jpeg) ? "jpg" : format.rawValue
        return dir.appendingPathComponent("\(cleanStem)_\(suffix)_\(token).\(ext)", isDirectory: false)
    }

    private nonisolated static func removeManagedExportIfOwned(path: String) {
        guard !path.isEmpty else { return }
        let exportsRoot = UpcelloAppGroup.exportsStagingDirectory()
            .resolvingSymlinksInPath()
            .standardizedFileURL
            .path
        let targetURL = URL(fileURLWithPath: path)
        let resolvedTarget = targetURL
            .resolvingSymlinksInPath()
            .standardizedFileURL
            .path
        let prefix = exportsRoot.hasSuffix("/") ? exportsRoot : exportsRoot + "/"
        guard resolvedTarget.hasPrefix(prefix) else { return }
        try? FileManager.default.removeItem(at: targetURL)
    }

    private nonisolated static func decodeLightweightDisplayCGImage(at url: URL, maxPixelSize: Int = 4096) -> CGImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        if let thumb = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) {
            return thumb
        }
        return CGImageSourceCreateImageAtIndex(src, 0, nil)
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
