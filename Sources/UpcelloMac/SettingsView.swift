import AppKit
import SwiftUI
import UpcelloCore
import UpcelloDesktopCore
import UpcelloEngine
import UpcelloPolicies
import UpcelloUI

struct SettingsView: View {
    @Bindable var store: StudioStore
    var showsNavigationTitle: Bool = true

    @State private var pendingDeleteEntry: ModelCatalogEntry?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        ZStack {
            UpcelloModeBackdrop(
                accent: store.selectedSettingsCategory?.tint ?? UpcelloTheme.Brand.silver,
                intensity: .whisper,
                column: showsNavigationTitle ? .detail : .fullWindow
            )

            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    if let category = store.selectedSettingsCategory {
                        detailHeader(for: category)
                        detailBody(for: category)
                    } else {
                        overviewHeader
                        overviewBody
                    }
                }
                .padding(.horizontal, 24)
                .padding(.vertical, 22)
                .frame(maxWidth: 740, alignment: .leading)
                .frame(maxWidth: .infinity, alignment: .center)
            }
            .scrollBounceBehavior(.basedOnSize)
        }
        .task {
            await store.refreshModelStatuses()
            await store.engineStore.refreshLastKernelProfile()
        }
        .confirmationDialog(
            "Delete \(pendingDeleteEntry?.displayName ?? "Model")?",
            isPresented: Binding(
                get: { pendingDeleteEntry != nil },
                set: { if !$0 { pendingDeleteEntry = nil } }
            ),
            titleVisibility: .visible
        ) {
            if let entry = pendingDeleteEntry {
                Button("Delete \(entry.displayName) (\(Self.formatBytes(entry.approximateBytes)))", role: .destructive) {
                    let id = entry.id
                    pendingDeleteEntry = nil
                    Task { await store.removeModel(id: id) }
                }
            }
            Button("Cancel", role: .cancel) {
                pendingDeleteEntry = nil
            }
        } message: {
            Text("The local UPCM v1 model file will be removed from Application Support. You can re-download it at any time.")
        }
    }

    // MARK: - Overview Screen (Vocello -ello Category Hierarchy)

    private var overviewHeader: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Settings")
                .upcelloType(.hero)
                .foregroundStyle(UpcelloTheme.Text.primary)
            Text("Manage on-device models, color & privacy defaults, CLI/MCP automation, and Metal 4.1 diagnostics.")
                .upcelloType(.rowMeta)
                .foregroundStyle(UpcelloTheme.Text.secondary)
        }
    }

    private var overviewBody: some View {
        VStack(alignment: .leading, spacing: 18) {
            UpcelloSettingsSection(title: "Workflow & Models") {
                categoryRow(.modelsStorage)
                UpcelloSettingsDivider()
                categoryRow(.exportColor)
                UpcelloSettingsDivider()
                categoryRow(.privacyMetadata)
            }

            UpcelloSettingsSection(title: "Automation & Engine") {
                categoryRow(.cliMCP)
                UpcelloSettingsDivider()
                categoryRow(.diagnostics)
            }

            UpcelloSettingsSection(title: "Open-Source Licenses") {
                HStack(alignment: .center, spacing: 12) {
                    UpcelloSettingsIcon(symbol: "doc.text", tint: UpcelloTheme.Brand.silver)
                    VStack(alignment: .leading, spacing: 3) {
                        Text("Upcello · Apache License 2.0")
                            .upcelloType(.rowTitle)
                            .foregroundStyle(UpcelloTheme.Text.primary)
                        Text("Kandinsky-ImageSR-2.0 (MIT License) · FLUX.1-schnell Autoencoder (Apache License 2.0)")
                            .upcelloType(.rowMeta)
                            .foregroundStyle(UpcelloTheme.Text.secondary)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 12)
                .frame(maxWidth: .infinity, minHeight: 54, alignment: .leading)
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("settings_open_source_licenses")
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("settings_overview")
    }

    private func categoryRow(_ category: MacSettingsCategory) -> some View {
        let badge = categoryBadge(for: category)
        return Button {
            withAnimation(UpcelloTheme.Motion.animation(for: .dissolve, reduceMotion: reduceMotion)) {
                store.selectedSettingsCategory = category
            }
        } label: {
            UpcelloSettingsNavigationRow(
                symbol: category.systemImage,
                title: category.title,
                subtitle: categorySubtitle(for: category),
                tint: category.tint,
                badgeText: badge?.text,
                badgeTint: badge?.tint ?? category.tint
            )
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("settings_category_\(category.rawValue)")
    }

    private func categorySubtitle(for category: MacSettingsCategory) -> String {
        switch category {
        case .modelsStorage:
            if let activeID = store.downloadingTierID, let prog = store.downloadProgress {
                let name = ModelCatalog.entry(id: activeID)?.displayName ?? activeID
                let pct = Int((prog.fractionCompleted * 100).rounded())
                return prog.phase == "verifying"
                    ? "Verifying \(name) SHA-256 (\(pct)%)"
                    : "Downloading \(name) · \(pct)% (\(Self.formatSpeed(prog.bytesPerSecond)))"
            }
            let installed = store.installedModelCount
            if installed == 0 {
                return "No model installed yet · Download Studio (4.20 GB) to start upscaling"
            }
            let activeName = ModelCatalog.entry(id: store.selectedTierID)?.displayName ?? "Studio"
            let used = store.storageSummary.map { Self.formatBytes($0.installedBytes) } ?? ""
            return "\(activeName) active · \(installed) of \(ModelCatalog.entries.count) installed" + (used.isEmpty ? "" : " · \(used)")

        case .exportColor:
            let color = store.useSRGBReference ? "Strict sRGB Reference" : "Wide Gamut Preserve"
            return "\(store.exportFormat.rawValue.uppercased()) · \(store.exportBitDepth)-bit · \(color)"

        case .privacyMetadata:
            let gps = store.stripGPS ? "Strip GPS" : "Keep GPS"
            let iptc = store.includeIPTCDigitalSourceType ? "IPTC Disclosure On" : "IPTC Disclosure Off"
            return "\(gps) · \(iptc) · 100% On-Device"

        case .cliMCP:
            if let path = store.cliInstalledPath {
                return "CLI active at \(path) · Local stdio MCP server"
            }
            return "Bundle-ready upcello CLI & stdio MCP server for AI agents"

        case .diagnostics:
            let hw = store.engineStore.hardwareProfile
            let ram = "\(hw.physicalMemoryGiB.formatted(.number.precision(.fractionLength(0)))) GiB"
            return "\(hw.deviceName) · \(ram) · Metal 4.1"
        }
    }

    private func categoryBadge(for category: MacSettingsCategory) -> (text: String, tint: Color)? {
        switch category {
        case .modelsStorage:
            if let prog = store.downloadProgress, store.downloadingTierID != nil {
                return ("\(Int((prog.fractionCompleted * 100).rounded()))%", UpcelloTheme.Brand.prism)
            }
            if !store.hasReadyModel {
                return ("Setup Required", UpcelloTheme.Brand.gold)
            }
            return ("Ready", UpcelloTheme.Status.healthy)
        case .cliMCP:
            if store.cliInstalledPath != nil {
                return ("Installed", UpcelloTheme.Status.healthy)
            }
            return nil
        case .diagnostics:
            return store.engineStore.eligibility.isSupported
                ? ("Apple10+", UpcelloTheme.Status.healthy)
                : ("Unsupported", UpcelloTheme.Status.critical)
        case .exportColor, .privacyMetadata:
            return nil
        }
    }

    // MARK: - Detail Header

    private func detailHeader(for category: MacSettingsCategory) -> some View {
        HStack(spacing: 12) {
            Button {
                withAnimation(UpcelloTheme.Motion.animation(for: .dissolve, reduceMotion: reduceMotion)) {
                    store.selectedSettingsCategory = nil
                    store.highlightedTierID = nil
                }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "chevron.left")
                        .font(.system(size: 11.5, weight: .semibold))
                    Text("Settings")
                        .upcelloType(.badge)
                }
                .foregroundStyle(UpcelloTheme.Text.secondary)
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(Color.white.opacity(0.05), in: Capsule(style: .continuous))
                .overlay(Capsule(style: .continuous).strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.75))
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("settings_backButton")

            Text(category.title)
                .upcelloType(.sheetTitle)
                .foregroundStyle(UpcelloTheme.Text.primary)

            Spacer()
        }
    }

    @ViewBuilder
    private func detailBody(for category: MacSettingsCategory) -> some View {
        switch category {
        case .modelsStorage:
            modelsStorageDetail
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("settings_detail_modelsStorage")
        case .exportColor:
            exportColorDetail
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("settings_detail_exportColor")
        case .privacyMetadata:
            privacyMetadataDetail
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("settings_detail_privacyMetadata")
        case .cliMCP:
            cliMCPDetail
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("settings_detail_cliMCP")
        case .diagnostics:
            diagnosticsDetail
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("settings_detail_diagnostics")
        }
    }

    // MARK: - 1. Models & Storage

    private var modelsStorageDetail: some View {
        VStack(alignment: .leading, spacing: 18) {
            // Storage Summary Card
            UpcelloSettingsSection(title: "Storage Overview") {
                modelStorageSummaryRow
            }

            // Catalog Rows
            UpcelloSettingsSection(title: "On-Device Models · \(ModelCatalog.hostingRepo)") {
                ForEach(Array(ModelCatalog.entries.enumerated()), id: \.element.id) { index, entry in
                    if index > 0 {
                        UpcelloSettingsDivider()
                    }
                    let status = store.modelStatuses.first { $0.id == entry.id }
                    modelCatalogRow(entry: entry, status: status)
                }
            }

            // Storage Hygiene & Metal 4.1 PSO Cache
            UpcelloSettingsSection(title: "Storage & Shader Cache") {
                UpcelloSettingsRow(
                    symbol: "folder",
                    title: "Models Directory",
                    tint: UpcelloTheme.Brand.silver
                ) {
                    Text(((store.storageSummary?.modelsDirectoryPath ?? ModelStore.defaultModelsDirectory().path) as NSString).abbreviatingWithTildeInPath)
                        .upcelloType(.caption)
                        .foregroundStyle(UpcelloTheme.Text.tertiary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                } trailing: {
                    Button("Reveal") {
                        store.revealModelsFolder()
                    }
                    .buttonStyle(UpcelloSettingsActionButtonStyle(tint: UpcelloTheme.Brand.silver, prominence: .secondary, width: 88))
                    .accessibilityIdentifier("settings_revealModelsButton")
                }

                UpcelloSettingsDivider()

                UpcelloSettingsRow(
                    symbol: "icloud.slash",
                    title: "iCloud Backup Exclusion",
                    tint: store.backupExclusionVerified ? UpcelloTheme.Status.healthy : UpcelloTheme.Status.guarded
                ) {
                    Text("Large multi-GB weights and shader caches are automatically excluded from iCloud and Time Machine backups.")
                        .upcelloType(.rowMeta)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                } trailing: {
                    Text(store.backupExclusionVerified ? "Protected" : "Checking")
                        .upcelloType(.badge)
                        .foregroundStyle(store.backupExclusionVerified ? UpcelloTheme.Status.healthy : UpcelloTheme.Status.guarded)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .background(
                            (store.backupExclusionVerified ? UpcelloTheme.Status.healthy : UpcelloTheme.Status.guarded).opacity(0.14),
                            in: Capsule(style: .continuous)
                        )
                }

                UpcelloSettingsDivider()

                let psoBytes = store.storageSummary?.psoCacheBytes ?? 0
                UpcelloSettingsRow(
                    symbol: "bolt.shield",
                    title: "Metal 4.1 Pipeline Cache",
                    tint: UpcelloTheme.Brand.glacier
                ) {
                    Text("Compiled MTL4Archive binary shaders for instant cold startup (\(Self.formatBytes(psoBytes))).")
                        .upcelloType(.rowMeta)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                } trailing: {
                    Button("Clear Cache") {
                        Task { await store.clearPSOCache() }
                    }
                    .buttonStyle(UpcelloSettingsActionButtonStyle(tint: UpcelloTheme.Brand.silver, prominence: .secondary, width: 98))
                    .disabled(psoBytes == 0 || store.isAnyGPUWorkActive)
                    .accessibilityIdentifier("settings_clearPSOCacheButton")
                }
            }

            if let err = store.errorMessage {
                settingsStatusStrip(text: err, tint: UpcelloTheme.Status.critical, icon: "exclamationmark.triangle.fill")
            } else if let banner = store.statusBanner {
                settingsStatusStrip(text: banner, tint: UpcelloTheme.Brand.prism, icon: "checkmark.circle.fill")
            }
        }
    }

    private var modelStorageSummaryRow: some View {
        let installedBytes = store.storageSummary?.installedBytes ?? 0
        let partialBytes = store.storageSummary?.partialBytes ?? 0
        let psoBytes = store.storageSummary?.psoCacheBytes ?? 0
        let freeBytes = store.storageSummary?.availableVolumeBytes ?? 0
        let totalCatalogBytes = ModelCatalog.entries.reduce(UInt64(0)) { $0 + $1.approximateBytes }
        let usedFraction = Double(installedBytes + partialBytes) / Double(max(1, totalCatalogBytes))

        return VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .center, spacing: 14) {
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 8) {
                        Text("\(store.installedModelCount) of \(ModelCatalog.entries.count) models installed")
                            .upcelloType(.rowTitle)
                            .foregroundStyle(UpcelloTheme.Text.primary)
                        if installedBytes > 0 {
                            Text(Self.formatBytes(installedBytes))
                                .upcelloType(.counter)
                                .foregroundStyle(UpcelloTheme.Brand.prism)
                        }
                    }

                    let psoStr = Self.formatBytes(psoBytes)
                    let freeStr = freeBytes > 0 ? "\(Self.formatBytes(freeBytes)) free on volume" : "Local Application Support"
                    Text("4-stream resumable HTTP Range downloader · SHA-256 verified · Cache \(psoStr) · \(freeStr)")
                        .upcelloType(.rowMeta)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .frame(maxWidth: .infinity, alignment: .leading)

                if !store.hasReadyModel && store.downloadingTierID == nil {
                    Button("Download Studio") {
                        store.downloadModel(id: store.recommendedTierID)
                    }
                    .buttonStyle(UpcelloSettingsActionButtonStyle(tint: UpcelloTheme.Brand.prism, prominence: .primary))
                    .accessibilityIdentifier("settings_downloadRecommendedButton")
                }
            }

            // Proportional local catalog footprint bar
            UpcelloTransferProgressBar(
                fraction: usedFraction,
                tint: UpcelloTheme.Brand.prism,
                accessibilityLabel: "Installed model footprint",
                accessibilityIdentifier: "settings_storageSummaryBar"
            )
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 14)
    }

    private func modelCatalogRow(entry: ModelCatalogEntry, status: InstalledModelStatus?) -> some View {
        let isSelected = (store.selectedTierID == entry.id)
        let isRecommended = (entry.id == store.recommendedTierID)
        let isDownloadingThis = (store.downloadingTierID == entry.id)
        let isQueued = store.downloadQueue.contains(entry.id)
        let isVerifyingThis = (store.verifyingTierID == entry.id)
        let isHighlighted = (store.highlightedTierID == entry.id)

        let localCheckoutExists = FileManager.default.fileExists(
            atPath: URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
                .appendingPathComponent("Models/packed/\(entry.filename)").path
        )
        let isManagedInstalled: Bool = {
            if case .installed = status?.state { return true }
            return false
        }()
        let isInstalled = isManagedInstalled || localCheckoutExists
        let partialPair: (UInt64, UInt64)? = {
            if case .partial(let got, let total) = status?.state { return (got, total) }
            return nil
        }()

        return VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .center, spacing: 12) {
                // Radio Selection Toggle
                Button {
                    guard isInstalled else { return }
                    store.selectedTierID = entry.id
                } label: {
                    Image(systemName: (isSelected && isInstalled) ? "checkmark.circle.fill" : "circle")
                        .font(.system(size: 17, weight: .medium))
                        .foregroundStyle(
                            (isSelected && isInstalled)
                                ? UpcelloTheme.Brand.prism
                                : UpcelloTheme.Text.tertiary.opacity(isInstalled ? 0.9 : 0.35)
                        )
                        .frame(width: 24, height: 24)
                }
                .buttonStyle(.plain)
                .disabled(!isInstalled || store.isAnyGPUWorkActive)
                .accessibilityIdentifier("settings_modelSelect_\(entry.id)")
                .help(isInstalled ? "Use \(entry.displayName) for upscaling" : "Download \(entry.displayName) first to select it")

                // 2-Line Structured Model Details
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 7) {
                        Text(entry.displayName)
                            .upcelloType(.rowTitle)
                            .foregroundStyle(UpcelloTheme.Text.primary)

                        if isRecommended {
                            Text("Recommended")
                                .upcelloType(.badge)
                                .foregroundStyle(UpcelloTheme.Brand.prism)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2)
                                .background(UpcelloTheme.Brand.prism.opacity(0.14), in: Capsule(style: .continuous))
                        }

                        if isInstalled {
                            Text(isManagedInstalled ? "Installed" : "Workspace")
                                .upcelloType(.badge)
                                .foregroundStyle(UpcelloTheme.Status.healthy)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2)
                                .background(UpcelloTheme.Status.healthy.opacity(0.13), in: Capsule(style: .continuous))
                        }
                    }

                    Text("\(Self.formatBytes(entry.approximateBytes)) · \(entry.activationHeapMiB) MiB heap · \(Self.tierMeasuredCaption(entry.id))")
                        .upcelloType(.rowMeta)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                        .monospacedDigit()
                        .fixedSize(horizontal: false, vertical: true)
                }
                .frame(maxWidth: .infinity, alignment: .leading)

                // Trailing Aligned Action Slot
                modelRowAction(
                    entry: entry,
                    isInstalled: isInstalled,
                    isManagedInstalled: isManagedInstalled,
                    isDownloadingThis: isDownloadingThis,
                    isQueued: isQueued,
                    isVerifyingThis: isVerifyingThis,
                    partialPair: partialPair
                )
            }

            // Live Transfer / Verification Progress Bar
            if isDownloadingThis, let prog = store.downloadProgress {
                VStack(alignment: .leading, spacing: 5) {
                    UpcelloTransferProgressBar(
                        fraction: prog.fractionCompleted,
                        tint: prog.phase == "verifying" ? UpcelloTheme.Brand.glacier : UpcelloTheme.Brand.prism,
                        accessibilityLabel: "\(entry.displayName) download progress",
                        accessibilityIdentifier: "settings_modelProgress_\(entry.id)"
                    )

                    HStack(spacing: 8) {
                        if prog.phase == "verifying" {
                            Text("Verifying SHA-256 · \(Int((prog.fractionCompleted * 100).rounded()))%")
                                .upcelloType(.captionEmphasis)
                                .foregroundStyle(UpcelloTheme.Brand.glacier)
                        } else {
                            Text("Downloading (\(prog.activeStreams) streams)")
                                .upcelloType(.captionEmphasis)
                                .foregroundStyle(UpcelloTheme.Text.secondary)
                        }
                        Spacer()
                        let gotStr = Self.formatBytes(prog.bytesDownloaded)
                        let totStr = Self.formatBytes(prog.totalBytes)
                        let speedStr = prog.bytesPerSecond > 1024 ? " · \(Self.formatSpeed(prog.bytesPerSecond))" : ""
                        let etaStr = prog.estimatedSecondsRemaining.map { " · \(Self.formatETA($0))" } ?? ""
                        Text("\(gotStr) / \(totStr)\(speedStr)\(etaStr)")
                            .upcelloType(.counter)
                            .foregroundStyle(UpcelloTheme.Text.tertiary)
                            .lineLimit(1)
                    }
                }
                .padding(.leading, 36)
            } else if isVerifyingThis {
                VStack(alignment: .leading, spacing: 5) {
                    UpcelloTransferProgressBar(
                        fraction: store.verifyProgress,
                        tint: UpcelloTheme.Brand.glacier,
                        accessibilityLabel: "\(entry.displayName) verification progress",
                        accessibilityIdentifier: "settings_modelVerifyProgress_\(entry.id)"
                    )
                    HStack {
                        Text("Verifying SHA-256 integrity…")
                            .upcelloType(.captionEmphasis)
                            .foregroundStyle(UpcelloTheme.Brand.glacier)
                        Spacer()
                        Text("\(Int((store.verifyProgress * 100).rounded()))%")
                            .upcelloType(.counter)
                            .foregroundStyle(UpcelloTheme.Text.tertiary)
                    }
                }
                .padding(.leading, 36)
            } else if let (got, total) = partialPair, got > 0 {
                let frac = Double(got) / Double(max(1, total))
                HStack(spacing: 8) {
                    UpcelloTransferProgressBar(
                        fraction: frac,
                        tint: UpcelloTheme.Brand.gold,
                        accessibilityLabel: "\(entry.displayName) paused partial progress",
                        accessibilityIdentifier: "settings_modelPartialProgress_\(entry.id)"
                    )
                    Text("\(Int((frac * 100).rounded()))% paused")
                        .upcelloType(.counter)
                        .foregroundStyle(UpcelloTheme.Brand.gold)
                }
                .padding(.leading, 36)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .background(isHighlighted ? UpcelloTheme.Brand.prism.opacity(0.06) : Color.clear)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("settings_modelRow_\(entry.id)")
    }

    @ViewBuilder
    private func modelRowAction(
        entry: ModelCatalogEntry,
        isInstalled: Bool,
        isManagedInstalled: Bool,
        isDownloadingThis: Bool,
        isQueued: Bool,
        isVerifyingThis: Bool,
        partialPair: (UInt64, UInt64)?
    ) -> some View {
        if isDownloadingThis {
            Button("Pause") {
                store.cancelModelDownload()
            }
            .buttonStyle(UpcelloSettingsActionButtonStyle(tint: UpcelloTheme.Status.guarded, prominence: .secondary, width: 92))
            .accessibilityIdentifier("settings_modelPause_\(entry.id)")
        } else if isQueued {
            Button("Queued ×") {
                store.cancelQueuedDownload(id: entry.id)
            }
            .buttonStyle(UpcelloSettingsActionButtonStyle(tint: UpcelloTheme.Brand.silver, prominence: .secondary, width: 92))
        } else if isInstalled {
            Menu {
                if store.selectedTierID != entry.id {
                    Button("Set Active Tier") {
                        store.selectedTierID = entry.id
                    }
                }
                if isManagedInstalled {
                    Button("Verify SHA-256") {
                        Task { await store.verifyModel(id: entry.id) }
                    }
                    .disabled(isVerifyingThis || store.verifyingTierID != nil)
                }
                Button("Reveal in Finder") {
                    store.revealModelInFinder(id: entry.id)
                }
                if isManagedInstalled {
                    Divider()
                    Button("Delete Model…", role: .destructive) {
                        pendingDeleteEntry = entry
                    }
                    .disabled(store.isAnyGPUWorkActive)
                }
            } label: {
                HStack(spacing: 4) {
                    Text(isVerifyingThis ? "Checking" : "Manage")
                    Image(systemName: "chevron.down")
                        .font(.system(size: 9, weight: .semibold))
                }
                .upcelloType(.badge)
                .foregroundStyle(UpcelloTheme.Text.secondary)
                .frame(width: 92, height: 28)
                .background(Color.white.opacity(0.05), in: Capsule(style: .continuous))
                .overlay(Capsule(style: .continuous).strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.8))
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .fixedSize()
            .accessibilityIdentifier("settings_modelManage_\(entry.id)")
        } else {
            HStack(spacing: 6) {
                if let (got, _) = partialPair, got > 0 {
                    Button("Resume") {
                        store.downloadModel(id: entry.id)
                    }
                    .buttonStyle(UpcelloSettingsActionButtonStyle(tint: UpcelloTheme.Brand.prism, prominence: .primary, width: 92))
                    .accessibilityIdentifier("settings_modelResume_\(entry.id)")

                    Button {
                        Task { await store.discardPartialDownload(id: entry.id) }
                    } label: {
                        Image(systemName: "trash")
                            .font(.system(size: 11.5))
                            .foregroundStyle(UpcelloTheme.Text.tertiary)
                            .frame(width: 26, height: 26)
                    }
                    .buttonStyle(.plain)
                    .help("Discard partial download")
                } else {
                    Button("Download") {
                        store.downloadModel(id: entry.id)
                    }
                    .buttonStyle(UpcelloSettingsActionButtonStyle(tint: UpcelloTheme.Brand.prism, prominence: .secondary, width: 92))
                    .accessibilityIdentifier("settings_modelDownload_\(entry.id)")
                }
            }
        }
    }

    // MARK: - 2. Export & Color

    private var exportColorDetail: some View {
        VStack(alignment: .leading, spacing: 18) {
            UpcelloSettingsSection(title: "Default Output") {
                UpcelloSettingsRow(
                    symbol: "doc.richtext",
                    title: "Default Export Format",
                    tint: UpcelloTheme.Brand.glacier
                ) {
                    Text("Used when exporting from Studio and as fallback for Batch workflows.")
                        .upcelloType(.rowMeta)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                } trailing: {
                    Picker("Export Format", selection: $store.exportFormat) {
                        Text("PNG (Parallel Lossless)").tag(UpcelloImageFormat.png)
                        Text("HEIC (HDR Gain Map)").tag(UpcelloImageFormat.heic)
                        Text("JPEG").tag(UpcelloImageFormat.jpeg)
                        Text("TIFF").tag(UpcelloImageFormat.tiff)
                    }
                    .labelsHidden()
                    .frame(width: 205)
                    .accessibilityIdentifier("settings_exportFormatPicker")
                }

                UpcelloSettingsDivider()

                UpcelloSettingsRow(
                    symbol: "square.3.layers.3d",
                    title: "Bit Depth (PNG / TIFF)",
                    tint: UpcelloTheme.Brand.prism
                ) {
                    Text("16-bit preserves full tonal gradients for print and darkroom post-processing.")
                        .upcelloType(.rowMeta)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                } trailing: {
                    Picker("Bit Depth", selection: $store.exportBitDepth) {
                        Text("8-bit").tag(8)
                        Text("16-bit").tag(16)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .frame(width: 144)
                    .accessibilityIdentifier("settings_bitDepthPicker")
                }
            }

            UpcelloSettingsSection(title: "Color Management & HDR") {
                UpcelloSettingsToggleRow(
                    symbol: "camera.filters",
                    title: "Strict sRGB Reference Color Mode",
                    subtitle: "Normalizes decode and export strictly to sRGB IEC61966-2.1 instead of preserving Display P3 or Adobe RGB ICC profiles.",
                    tint: UpcelloTheme.Brand.glacier,
                    accessibilityIdentifier: "settings_toggle_srgbReference",
                    isOn: $store.useSRGBReference
                )

                UpcelloSettingsDivider()

                UpcelloSettingsRow(
                    symbol: "sun.max.fill",
                    title: "ISO 21496-1 HDR Gain Maps",
                    tint: UpcelloTheme.Brand.gold
                ) {
                    Text("Detected HDR gain maps on iPhone HEIC and JPEG photos are bicubic-upscaled and re-attached cleanly on export.")
                        .upcelloType(.rowMeta)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                } trailing: {
                    Text("Automatic")
                        .upcelloType(.badge)
                        .foregroundStyle(UpcelloTheme.Brand.gold)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .background(UpcelloTheme.Brand.gold.opacity(0.14), in: Capsule(style: .continuous))
                }
            }
        }
    }

    // MARK: - 3. Privacy & Metadata

    private var privacyMetadataDetail: some View {
        VStack(alignment: .leading, spacing: 18) {
            UpcelloSettingsSection(title: "Export Metadata") {
                UpcelloSettingsToggleRow(
                    symbol: "location.slash",
                    title: "Strip GPS Location Metadata",
                    subtitle: "Removes EXIF GPS latitude, longitude, and altitude tags before writing exported images.",
                    tint: UpcelloTheme.Brand.rose,
                    accessibilityIdentifier: "settings_toggle_stripGPS",
                    isOn: $store.stripGPS
                )

                UpcelloSettingsDivider()

                UpcelloSettingsToggleRow(
                    symbol: "signature",
                    title: "Embed IPTC DigitalSourceType Disclosure",
                    subtitle: "Tags exported files with compositeWithTrainedAlgorithmicMedia for editorial and archival provenance.",
                    tint: UpcelloTheme.Brand.prism,
                    accessibilityIdentifier: "settings_toggle_iptc",
                    isOn: $store.includeIPTCDigitalSourceType
                )
            }

            UpcelloSettingsSection(title: "Local-First Guarantee") {
                UpcelloSettingsRow(
                    symbol: "lock.shield",
                    title: "Zero Telemetry · Zero Cloud Upload",
                    tint: UpcelloTheme.Status.healthy
                ) {
                    Text("Images never leave your Mac. Network access is used exclusively when you explicitly download verified model containers from Hugging Face.")
                        .upcelloType(.rowMeta)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                } trailing: {
                    Text("Verified")
                        .upcelloType(.badge)
                        .foregroundStyle(UpcelloTheme.Status.healthy)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .background(UpcelloTheme.Status.healthy.opacity(0.14), in: Capsule(style: .continuous))
                }
            }
        }
    }

    // MARK: - 4. CLI & MCP

    private var cliMCPDetail: some View {
        VStack(alignment: .leading, spacing: 18) {
            UpcelloSettingsSection(title: "Command-Line Tool (upcello)") {
                UpcelloSettingsRow(
                    symbol: "terminal",
                    title: "Upcello CLI Binary",
                    tint: UpcelloTheme.Brand.gold
                ) {
                    VStack(alignment: .leading, spacing: 3) {
                        if let path = store.cliInstalledPath {
                            Text("Available on PATH at \(path)")
                                .upcelloType(.rowMeta)
                                .foregroundStyle(UpcelloTheme.Status.healthy)
                        } else if let bundled = store.bundledCLIURL() {
                            Text("Bundled inside Upcello.app (\(bundled.lastPathComponent)). Install to link onto your shell PATH.")
                                .upcelloType(.rowMeta)
                                .foregroundStyle(UpcelloTheme.Text.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        } else {
                            Text("Run Upcello from Applications to link the bundled CLI, or install from the standalone macOS CLI DMG.")
                                .upcelloType(.rowMeta)
                                .foregroundStyle(UpcelloTheme.Text.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        if let msg = store.cliInstallMessage {
                            Text(msg)
                                .upcelloType(.caption)
                                .foregroundStyle(UpcelloTheme.Text.tertiary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                } trailing: {
                    Button(store.cliInstalledPath == nil ? "Install CLI" : "Relink CLI") {
                        store.installBundledCLI()
                    }
                    .buttonStyle(UpcelloSettingsActionButtonStyle(tint: UpcelloTheme.Brand.gold, prominence: .secondary, width: 96))
                    .accessibilityIdentifier("settings_installCLIButton")
                }
            }

            UpcelloSettingsSection(title: "Local MCP Server (Claude Desktop · Cursor · Antigravity)") {
                VStack(alignment: .leading, spacing: 12) {
                    HStack(alignment: .center, spacing: 12) {
                        UpcelloSettingsIcon(symbol: "network.badge.shield.half.filled", tint: UpcelloTheme.Brand.prism)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Sandboxed Stdio MCP Configuration")
                                .upcelloType(.rowTitle)
                                .foregroundStyle(UpcelloTheme.Text.primary)
                            Text("Expose local upscaling, batch processing, and hardware doctor tools over stdio restricted to your allowlisted folders.")
                                .upcelloType(.rowMeta)
                                .foregroundStyle(UpcelloTheme.Text.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer(minLength: 8)
                        Button(store.mcpCopiedBanner ? "Copied" : "Copy JSON") {
                            store.copyMCPConfigToClipboard()
                        }
                        .buttonStyle(UpcelloSettingsActionButtonStyle(
                            tint: store.mcpCopiedBanner ? UpcelloTheme.Status.healthy : UpcelloTheme.Brand.prism,
                            prominence: .primary,
                            width: 96
                        ))
                        .accessibilityIdentifier("settings_copyMCPButton")
                    }

                    Text(store.mcpConfigJSON())
                        .font(.system(size: 11.5, weight: .regular, design: .monospaced))
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                        .textSelection(.enabled)
                        .padding(12)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(UpcelloTheme.Surface.card, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                        .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.7))
                }
                .padding(14)
            }
        }
    }

    // MARK: - 5. Performance & Diagnostics

    private var diagnosticsDetail: some View {
        let hw = store.engineStore.hardwareProfile
        return VStack(alignment: .leading, spacing: 18) {
            UpcelloSettingsSection(title: "Apple Silicon & Metal 4.1 Runtime") {
                VStack(alignment: .leading, spacing: 14) {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 145), spacing: 14)], alignment: .leading, spacing: 12) {
                        metricCell(label: "Device", value: hw.deviceName)
                        metricCell(label: "Unified Memory", value: "\(hw.physicalMemoryGiB.formatted(.number.precision(.fractionLength(0)))) GiB")
                        metricCell(label: "Metal 4.1", value: hw.supportsMetal4 ? "Active (Apple10+)" : "Unavailable")
                        metricCell(
                            label: "GPU Host Lease",
                            value: store.activeLeaseOwner.map { "\($0.hostKind) (PID \($0.processID))" } ?? "Available"
                        )
                    }

                    if let smoke = store.engineStore.smokeResult {
                        Divider().overlay(UpcelloTheme.Surface.hairline)
                        HStack(spacing: 10) {
                            Image(systemName: smoke.succeeded ? "checkmark.circle.fill" : "xmark.octagon.fill")
                                .foregroundStyle(smoke.succeeded ? UpcelloTheme.Status.healthy : UpcelloTheme.Status.critical)
                            if smoke.succeeded && smoke.w8a8BenchTOPS > 0 {
                                let w8Tops = smoke.w8a8BenchTOPS.formatted(.number.precision(.fractionLength(2)))
                                let w8Ms = smoke.w8a8GpuMilliseconds.formatted(.number.precision(.fractionLength(2)))
                                let w4Tflops = smoke.w4a16BenchTFLOPS.formatted(.number.precision(.fractionLength(2)))
                                Text("Metal 4.1 bit-exact · W8A8 \(w8Tops) TOPS (\(w8Ms) ms) · W4A16 \(w4Tflops) TFLOPS")
                                    .font(UpcelloTheme.Typography.monoMetric)
                                    .foregroundStyle(UpcelloTheme.Text.secondary)
                            } else {
                                Text(smoke.errorMessage ?? (smoke.succeeded ? "Metal 4.1 kernels verified bit-exact." : "Self-check failed."))
                                    .upcelloType(.rowMeta)
                                    .foregroundStyle(smoke.succeeded ? UpcelloTheme.Status.healthy : UpcelloTheme.Status.critical)
                            }
                        }
                    }

                    HStack {
                        Button(store.engineStore.isRunningSmokeCheck ? "Running Self-Check…" : "Run Metal 4.1 Self-Check") {
                            Task { await store.engineStore.runMetal4SmokeCheck(runBenchmarks: true) }
                        }
                        .buttonStyle(UpcelloSettingsActionButtonStyle(tint: UpcelloTheme.Brand.prism, prominence: .secondary))
                        .disabled(store.isAnyGPUWorkActive)
                        .accessibilityIdentifier("settings_smokeCheckButton")
                        Spacer()
                    }
                }
                .padding(14)
            }

            UpcelloSettingsSection(title: "GPU Kernel Telemetry (Metal 4.1)") {
                UpcelloSettingsToggleRow(
                    symbol: "waveform.path.ecg",
                    title: "Record Per-Kernel GPU Timestamps",
                    subtitle: "Enables Metal 4.1 hardware counter heap profiling on the next inference run (adds negligible dispatch serialization overhead when enabled).",
                    tint: UpcelloTheme.Brand.prism,
                    accessibilityIdentifier: "settings_toggle_telemetry",
                    isOn: $store.enableDetailedTelemetry
                )

                if let prof = store.engineStore.lastKernelProfile, prof.totalGpuMilliseconds > 0 {
                    UpcelloSettingsDivider()
                    VStack(alignment: .leading, spacing: 10) {
                        LazyVGrid(columns: [GridItem(.adaptive(minimum: 130), spacing: 12)], alignment: .leading, spacing: 10) {
                            metricCell(label: "Last GPU Time", value: "\(prof.totalGpuMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms")
                            metricCell(label: "Wall Time", value: "\(prof.totalWallMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms")
                            metricCell(label: "Peak Footprint", value: "\(prof.peakFootprintMiB.formatted(.number.precision(.fractionLength(0)))) MiB")
                            metricCell(label: "Thermal State", value: prof.thermalState.capitalized)
                        }

                        if !prof.buckets.isEmpty {
                            Divider().overlay(UpcelloTheme.Surface.hairline)
                            Text("TOP KERNEL BUCKETS")
                                .upcelloType(.eyebrow)
                                .foregroundStyle(UpcelloTheme.Text.tertiary)

                            ForEach(prof.buckets.prefix(5)) { bucket in
                                HStack(spacing: 10) {
                                    Text(bucket.id)
                                        .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                                        .foregroundStyle(UpcelloTheme.Text.primary)
                                        .lineLimit(1)
                                    Spacer()
                                    if let tflops = bucket.effectiveTFLOPS {
                                        Text("\(tflops.formatted(.number.precision(.fractionLength(1)))) T/s")
                                            .upcelloType(.counter)
                                            .foregroundStyle(UpcelloTheme.Brand.prism)
                                    }
                                    Text("\(bucket.gpuMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms (\(bucket.sharePercent.formatted(.number.precision(.fractionLength(1))))%)")
                                        .upcelloType(.counter)
                                        .foregroundStyle(UpcelloTheme.Text.secondary)
                                        .frame(width: 125, alignment: .trailing)
                                }
                            }
                        }
                    }
                    .padding(14)
                }
            }
        }
    }

    // MARK: - Helpers

    private func metricCell(label: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .upcelloType(.caption)
                .foregroundStyle(UpcelloTheme.Text.tertiary)
            Text(value)
                .upcelloType(.rowTitle)
                .foregroundStyle(UpcelloTheme.Text.primary)
                .monospacedDigit()
                .lineLimit(1)
        }
    }

    private func settingsStatusStrip(text: String, tint: Color, icon: String) -> some View {
        HStack(spacing: 8) {
            Image(systemName: icon)
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(tint)
            Text(text)
                .upcelloType(.rowMeta)
                .foregroundStyle(UpcelloTheme.Text.primary)
                .fixedSize(horizontal: false, vertical: true)
            Spacer()
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(tint.opacity(0.08), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(tint.opacity(0.32), lineWidth: 0.75))
    }

    private static func tierMeasuredCaption(_ id: String) -> String {
        switch id {
        case ComputeTier.studio.rawValue:
            "~4.7 s/tile · 43.9 dB PSNR · SmoothQuant W8A8"
        case ComputeTier.reference.rawValue:
            "~7.2 s/tile · 48.2 dB PSNR · Lossless Pre-Baked BF16"
        default:
            "Metal 4.1 UPCM v1"
        }
    }

    private static func formatBytes(_ bytes: UInt64) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file)
    }

    private static func formatSpeed(_ bytesPerSecond: Double) -> String {
        let mbps = bytesPerSecond / 1_000_000.0
        return "\(mbps.formatted(.number.precision(.fractionLength(1)))) MB/s"
    }

    private static func formatETA(_ seconds: Double) -> String {
        let s = max(1, Int(seconds.rounded()))
        if s < 60 { return "~\(s)s left" }
        let m = s / 60
        let rem = s % 60
        return rem == 0 ? "~\(m)m left" : "~\(m)m \(rem)s left"
    }
}
