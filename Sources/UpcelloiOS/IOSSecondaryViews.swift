import Foundation
import PhotosUI
import SwiftUI
import UpcelloCore
import UpcelloEngine
import UpcelloPolicies
import UpcelloUI

// MARK: - Batch Queue View (iPhone & iPad)

struct IOSBatchView: View {
    @Bindable var store: IOSStudioStore
    @State private var batchPickerItems: [PhotosPickerItem] = []

    var body: some View {
        ZStack {
            AmbientBackdrop(accent: UpcelloTheme.Brand.gold, intensity: .whisper)

            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    controlsCard
                    if store.batchItems.isEmpty {
                        emptyBatchCard
                    } else {
                        queueList
                    }
                }
                .padding(16)
            }
        }
        .onChange(of: batchPickerItems) { _, newItems in
            guard !newItems.isEmpty else { return }
            let picked = newItems
            batchPickerItems = []
            store.importPhotosPickerItems(picked, intoBatch: true)
        }
    }

    private var controlsCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                ScaleCapsuleSelector(selection: $store.scale, isDisabled: store.isProcessing)
                Spacer()
                if !store.batchItems.isEmpty {
                    Button("Clear Done") {
                        store.clearCompletedBatchItems()
                    }
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(UpcelloTheme.Text.secondary)
                }
            }

            CreativityDetentDial(creativity: $store.creativity, isDisabled: store.isProcessing)

            HStack(spacing: 10) {
                PhotosPicker(
                    selection: $batchPickerItems,
                    maxSelectionCount: 25,
                    matching: .images,
                    photoLibrary: .shared()
                ) {
                    Label("Add Photos", systemImage: "plus.rectangle.on.rectangle")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .frame(minHeight: 44)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.gold, prominence: .subtle))
                .disabled(store.isProcessing)

                Button {
                    store.showBatchFileImporter = true
                } label: {
                    Label("Files", systemImage: "folder.badge.plus")
                        .font(.subheadline.weight(.semibold))
                        .frame(minWidth: 96, minHeight: 44)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.silver, prominence: .subtle))
                .disabled(store.isProcessing)
            }

            if !store.batchItems.isEmpty {
                if store.isRunningBatch {
                    Button {
                        store.cancelActiveWork()
                    } label: {
                        Label("Pause Batch Queue", systemImage: "pause.fill")
                            .font(.subheadline.weight(.semibold))
                            .frame(maxWidth: .infinity)
                            .frame(minHeight: 46)
                    }
                    .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Status.guarded, prominence: .subtle))
                } else {
                    Button {
                        store.runBatchQueue()
                    } label: {
                        Label("Run Batch (\(store.batchItems.count) photos)", systemImage: "play.fill")
                            .font(.subheadline.weight(.semibold))
                            .frame(maxWidth: .infinity)
                            .frame(minHeight: 46)
                    }
                    .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.prism, prominence: .primary))
                }
            }
        }
        .padding(14)
        .upcelloGatedGlass(cornerRadius: UpcelloTheme.Radius.card, gatedFill: UpcelloTheme.Surface.stage)
    }

    private var emptyBatchCard: some View {
        VStack(spacing: 10) {
            Image(systemName: "square.stack.3d.up")
                .font(.system(size: 32, weight: .light))
                .foregroundStyle(UpcelloTheme.Brand.gold)
            Text("No Photos Queued")
                .font(.headline)
                .foregroundStyle(UpcelloTheme.Text.primary)
            Text("Add multiple photos from your library or Files. Upcello runs them sequentially with per-tile checkpointing and background GPU continuation.")
                .font(.caption)
                .multilineTextAlignment(.center)
                .foregroundStyle(UpcelloTheme.Text.secondary)
                .frame(maxWidth: 320)
        }
        .frame(maxWidth: .infinity)
        .padding(28)
        .background(UpcelloTheme.Surface.card, in: RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous)
                .strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.8)
        )
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("ios_batch_emptyCard")
    }

    private var queueList: some View {
        VStack(spacing: 10) {
            ForEach(store.batchItems) { item in
                HStack(spacing: 12) {
                    statusIcon(for: item.status)
                    VStack(alignment: .leading, spacing: 3) {
                        Text(item.filename)
                            .font(.subheadline.weight(.medium))
                            .foregroundStyle(UpcelloTheme.Text.primary)
                            .lineLimit(1)
                        Text(statusCaption(for: item.status))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(UpcelloTheme.Text.secondary)
                    }
                    Spacer()
                    switch item.status {
                    case .succeeded(let outURL, _, _):
                        ShareLink(item: outURL) {
                            Image(systemName: "square.and.arrow.up")
                                .font(.subheadline)
                                .foregroundStyle(UpcelloTheme.Brand.prism)
                                .frame(minWidth: 44, minHeight: 44)
                                .contentShape(Rectangle())
                        }
                    default:
                        if !store.isRunningBatch {
                            Button {
                                store.removeBatchItem(item)
                            } label: {
                                Image(systemName: "trash")
                                    .font(.caption)
                                    .foregroundStyle(UpcelloTheme.Text.tertiary)
                                    .frame(minWidth: 44, minHeight: 44)
                                    .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel("Remove \(item.filename)")
                        }
                    }
                }
                .padding(12)
                .background(UpcelloTheme.Surface.stage, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.75)
                )
            }
        }
    }

    @ViewBuilder
    private func statusIcon(for status: IOSBatchItem.Status) -> some View {
        switch status {
        case .queued:
            Image(systemName: "clock")
                .foregroundStyle(UpcelloTheme.Text.tertiary)
        case .running:
            ProgressView()
                .controlSize(.small)
                .tint(UpcelloTheme.Brand.gold)
        case .succeeded:
            Image(systemName: "checkmark.circle.fill")
                .foregroundStyle(UpcelloTheme.Status.healthy)
        case .pausedThermal:
            Image(systemName: "thermometer.high")
                .foregroundStyle(UpcelloTheme.Status.guarded)
        case .failed:
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(UpcelloTheme.Status.critical)
        }
    }

    private func statusCaption(for status: IOSBatchItem.Status) -> String {
        switch status {
        case .queued: "Queued"
        case .running(let done, let total): "Tile \(min(done + 1, max(1, total))) of \(max(1, total))"
        case .succeeded(_, let dims, let sec): "\(dims) · \(sec.formatted(.number.precision(.fractionLength(1)))) s GPU"
        case .pausedThermal(_, let done, let total): "Paused to cool down (\(done)/\(total) tiles saved)"
        case .failed(let msg): msg
        }
    }
}

// MARK: - History View

struct IOSHistoryView: View {
    @Bindable var store: IOSStudioStore

    var body: some View {
        ZStack {
            AmbientBackdrop(accent: UpcelloTheme.Brand.rose, intensity: .whisper)

            if store.historyEntries.isEmpty {
                VStack(spacing: 12) {
                    Image(systemName: "clock.arrow.trianglehead.counterclockwise.rotate.90")
                        .font(.system(size: 34, weight: .light))
                        .foregroundStyle(UpcelloTheme.Brand.rose)
                    Text("No Upscale History Yet")
                        .font(.headline)
                        .foregroundStyle(UpcelloTheme.Text.primary)
                    Text("Completed upscales appear here with resolution, Creativity stop, and on-device GPU timing.")
                        .font(.caption)
                        .multilineTextAlignment(.center)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                        .frame(maxWidth: 300)
                }
                .padding(32)
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("ios_history_emptyState")
            } else {
                List {
                    ForEach(Array(store.filteredHistory.enumerated()), id: \.element.id) { index, entry in
                        let hasSavedOutput = !entry.outputPath.isEmpty && FileManager.default.fileExists(atPath: entry.outputPath)
                        let hasSavedInput = !entry.inputPath.isEmpty && FileManager.default.fileExists(atPath: entry.inputPath)
                        Button {
                            store.openHistoryEntry(entry)
                        } label: {
                            HStack(spacing: 12) {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(entry.inputFilename)
                                        .font(.subheadline.weight(.semibold))
                                        .foregroundStyle(UpcelloTheme.Text.primary)
                                        .lineLimit(1)
                                    Text("\(String(entry.inputWidth))×\(String(entry.inputHeight)) → \(String(entry.outputWidth))×\(String(entry.outputHeight)) · ×\(entry.scale) · C\(entry.creativity)")
                                        .font(.caption.monospacedDigit())
                                        .foregroundStyle(UpcelloTheme.Brand.prism)
                                    Text("\((entry.totalGpuMilliseconds / 1000.0).formatted(.number.precision(.fractionLength(1)))) s GPU · \(entry.totalTiles) tiles · \(entry.createdAt.formatted(date: .abbreviated, time: .shortened))")
                                        .font(.caption2.monospacedDigit())
                                        .foregroundStyle(UpcelloTheme.Text.tertiary)
                                }
                                Spacer(minLength: 8)
                                HStack(spacing: 6) {
                                    if entry.preservedGainMap {
                                        Text("HDR")
                                            .font(.caption2.weight(.bold))
                                            .foregroundStyle(UpcelloTheme.Brand.gold)
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 2)
                                            .background(UpcelloTheme.Brand.gold.opacity(0.15), in: Capsule())
                                    }
                                    if hasSavedOutput {
                                        Text(entry.format.uppercased())
                                            .font(.caption2.weight(.semibold))
                                            .foregroundStyle(UpcelloTheme.Text.secondary)
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 2)
                                            .background(UpcelloTheme.Surface.card, in: Capsule())
                                    }
                                    Image(systemName: "chevron.right")
                                        .font(.caption2.weight(.semibold))
                                        .foregroundStyle(
                                            (hasSavedOutput || hasSavedInput)
                                                ? UpcelloTheme.Text.secondary
                                                : UpcelloTheme.Text.tertiary.opacity(0.5)
                                        )
                                }
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .disabled(store.isProcessing)
                        .accessibilityLabel(
                            "Open \(entry.inputFilename), \(entry.inputWidth)×\(entry.inputHeight) → \(entry.outputWidth)×\(entry.outputHeight), \(entry.scale)x"
                        )
                        .accessibilityIdentifier("ios_history_row_\(index)")
                        .listRowBackground(UpcelloTheme.Surface.stage)
                        .swipeActions(edge: .trailing, allowsFullSwipe: true) {
                            Button(role: .destructive) {
                                Task { await store.deleteHistoryEntry(entry) }
                            } label: {
                                Label("Delete", systemImage: "trash")
                            }
                        }
                    }
                }
                .scrollContentBackground(.hidden)
                .searchable(text: $store.historySearchText, prompt: "Filter by filename or tier")
                .accessibilityIdentifier("ios_history_list")
            }
        }
    }
}

// MARK: - Settings View (Models & Storage, Export & Color, Privacy, Metal 4.1 Diagnostics)

struct IOSSettingsView: View {
    @Bindable var store: IOSStudioStore

    var body: some View {
        ZStack {
            AmbientBackdrop(accent: UpcelloTheme.Brand.silver, intensity: .whisper)

            List {
                modelsSection
                exportColorSection
                privacySection
                diagnosticsSection
                attributionsSection
            }
            .scrollContentBackground(.hidden)
        }
    }

    private var modelsSection: some View {
        Section {
            ForEach(ModelCatalog.entries) { entry in
                let status = store.modelStatuses.first { $0.id == entry.id }
                let isSelected = (store.selectedTierID == entry.id)
                let isDownloading = (store.downloadingTierID == entry.id)
                let sizeStr = ByteCountFormatter.string(fromByteCount: Int64(entry.approximateBytes), countStyle: .file)

                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 6) {
                                Text(entry.displayName)
                                    .font(.subheadline.weight(.semibold))
                                    .foregroundStyle(UpcelloTheme.Text.primary)
                                if isSelected {
                                    Text("Active")
                                        .font(.caption2.weight(.semibold))
                                        .foregroundStyle(UpcelloTheme.Brand.prism)
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(UpcelloTheme.Brand.prism.opacity(0.16), in: Capsule())
                                }
                            }
                            Text("\(sizeStr) · \(entry.effectiveActivationHeapMiB(prefersStrip512MiB: store.shouldUseStrip512MiB)) MiB GPU heap")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(UpcelloTheme.Text.secondary)
                        }
                        Spacer()
                        modelActionControl(entry: entry, status: status, isDownloading: isDownloading)
                    }

                    if isDownloading, let prog = store.downloadProgress {
                        ProgressView(value: prog.fractionCompleted)
                            .tint(UpcelloTheme.Brand.prism)
                        Text(prog.phase == "verifying" ? "Verifying SHA-256…" : "\(Int((prog.fractionCompleted * 100).rounded()))% downloaded")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(UpcelloTheme.Text.tertiary)
                    } else if store.verifyingTierID == entry.id {
                        ProgressView(value: store.verifyProgress)
                            .tint(UpcelloTheme.Brand.glacier)
                    }
                }
                .padding(.vertical, 4)
                .listRowBackground(UpcelloTheme.Surface.stage)
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("ios_settings_modelRow_\(entry.id)")
            }

            if let summary = store.storageSummary {
                HStack {
                    Label("iCloud Backup Excluded", systemImage: "icloud.slash")
                        .font(.caption)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                    Spacer()
                    Text(summary.backupExcluded ? "Verified" : "Pending")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(summary.backupExcluded ? UpcelloTheme.Status.healthy : UpcelloTheme.Status.guarded)
                }
                .listRowBackground(UpcelloTheme.Surface.stage)
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("ios_settings_backupExcludedRow")

                Button {
                    Task { await store.clearPSOCache() }
                } label: {
                    HStack {
                        Text("Clear Metal 4 Shader Cache")
                            .foregroundStyle(UpcelloTheme.Text.primary)
                        Spacer()
                        Text(ByteCountFormatter.string(fromByteCount: Int64(summary.psoCacheBytes), countStyle: .file))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(UpcelloTheme.Text.tertiary)
                    }
                }
                .listRowBackground(UpcelloTheme.Surface.stage)
            }
        } header: {
            Text("On-Device Models & Storage")
        } footer: {
            Text("Models are static weight files verified with SHA-256 and excluded from iCloud Backup.")
        }
    }

    @ViewBuilder
    private func modelActionControl(entry: ModelCatalogEntry, status: InstalledModelStatus?, isDownloading: Bool) -> some View {
        if isDownloading {
            Button("Pause") {
                store.pauseModelDownload()
            }
            .font(.caption.weight(.semibold))
            .foregroundStyle(UpcelloTheme.Status.guarded)
        } else if case .installed = status?.state {
            Menu {
                if store.selectedTierID != entry.id {
                    Button("Set Active") { store.selectedTierID = entry.id }
                }
                Button("Verify SHA-256") { Task { await store.verifyModel(id: entry.id) } }
                Button("Remove Weights", role: .destructive) { Task { await store.removeModel(id: entry.id) } }
            } label: {
                Label("Installed", systemImage: "checkmark.circle.fill")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(UpcelloTheme.Status.healthy)
            }
        } else {
            let isPartial: Bool = {
                if case .partial = status?.state { return true }
                return false
            }()
            HStack(spacing: 8) {
                Button(isPartial ? "Resume" : "Download") {
                    store.downloadModel(id: entry.id)
                }
                .font(.caption.weight(.semibold))
                .foregroundStyle(UpcelloTheme.Brand.prism)
                .disabled(store.downloadingTierID != nil)

                if isPartial {
                    Button {
                        Task { await store.discardPartialDownload(id: entry.id) }
                    } label: {
                        Image(systemName: "trash")
                            .font(.caption)
                            .foregroundStyle(UpcelloTheme.Status.critical)
                    }
                    .buttonStyle(.plain)
                }
            }
        }
    }

    private var exportColorSection: some View {
        Section("Export & Color Pipeline") {
            Picker("Default Format", selection: $store.exportFormat) {
                Text("HEIC (HDR)").tag(UpcelloImageFormat.heic)
                Text("PNG (Lossless)").tag(UpcelloImageFormat.png)
                Text("JPEG").tag(UpcelloImageFormat.jpeg)
                Text("TIFF").tag(UpcelloImageFormat.tiff)
            }
            .listRowBackground(UpcelloTheme.Surface.stage)

            if store.exportFormat == .png || store.exportFormat == .tiff {
                Picker("Bit Depth", selection: $store.exportBitDepth) {
                    Text("8-bit").tag(8)
                    Text("16-bit").tag(16)
                }
                .listRowBackground(UpcelloTheme.Surface.stage)
            }

            Toggle("Strict sRGB Reference Mode", isOn: $store.useSRGBReference)
                .tint(UpcelloTheme.Brand.prism)
                .listRowBackground(UpcelloTheme.Surface.stage)
        }
    }

    private var privacySection: some View {
        Section {
            Toggle("Strip GPS Coordinates on Export", isOn: $store.stripGPS)
                .tint(UpcelloTheme.Brand.prism)
                .listRowBackground(UpcelloTheme.Surface.stage)

            Toggle("Embed IPTC DigitalSourceType", isOn: $store.includeIPTCDigitalSourceType)
                .tint(UpcelloTheme.Brand.prism)
                .listRowBackground(UpcelloTheme.Surface.stage)
        } header: {
            Text("Privacy & Metadata")
        } footer: {
            Text("Zero analytics, zero telemetry, zero cloud inference. All image processing executes strictly on your device.")
        }
    }

    private var diagnosticsSection: some View {
        Section("Metal 4.1 Hardware & Telemetry") {
            LabeledContent("Device", value: store.engineStore.hardwareProfile.deviceName)
                .listRowBackground(UpcelloTheme.Surface.stage)
                .accessibilityIdentifier("ios_settings_deviceRow")
            LabeledContent("Unified Memory", value: "\(store.engineStore.hardwareProfile.physicalMemoryGiB.formatted(.number.precision(.fractionLength(1)))) GiB")
                .listRowBackground(UpcelloTheme.Surface.stage)
            LabeledContent("VAE Memory Mode", value: store.shouldUseStrip512MiB ? "512 MiB Strip-Tiled" : "768 MiB Full-Res")
                .listRowBackground(UpcelloTheme.Surface.stage)
                .accessibilityIdentifier("ios_settings_vaeModeRow")
            LabeledContent("Thermal State", value: store.thermalLevel.rawValue.capitalized)
                .listRowBackground(UpcelloTheme.Surface.stage)

            Toggle("Record GPU Kernel Timestamps", isOn: $store.enableDetailedTelemetry)
                .tint(UpcelloTheme.Brand.prism)
                .listRowBackground(UpcelloTheme.Surface.stage)
                .accessibilityIdentifier("ios_settings_toggle_telemetry")

            VStack(alignment: .leading, spacing: 6) {
                Button {
                    Task { await store.engineStore.runMetal4SmokeCheck(runBenchmarks: true) }
                } label: {
                    HStack {
                        Text(store.engineStore.isRunningSmokeCheck ? "Verifying Metal 4.1…" : "Run Metal 4.1 Self-Check")
                            .foregroundStyle(UpcelloTheme.Brand.prism)
                        Spacer()
                        if let smoke = store.engineStore.smokeResult {
                            Text(smoke.succeeded ? "PASS" : "FAIL")
                                .font(.caption.weight(.bold))
                                .foregroundStyle(smoke.succeeded ? UpcelloTheme.Status.healthy : UpcelloTheme.Status.critical)
                        }
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(store.engineStore.isRunningSmokeCheck || store.isProcessing)
                .accessibilityIdentifier("ios_settings_smokeCheckButton")

                if let smoke = store.engineStore.smokeResult, smoke.succeeded, smoke.w8a8BenchTOPS > 0 {
                    let w8Tops = smoke.w8a8BenchTOPS.formatted(.number.precision(.fractionLength(2)))
                    let w8Ms = smoke.w8a8GpuMilliseconds.formatted(.number.precision(.fractionLength(2)))
                    let w4Tflops = smoke.w4a16BenchTFLOPS.formatted(.number.precision(.fractionLength(2)))
                    Text("W8A8 \(w8Tops) TOPS (\(w8Ms) ms) · W4A16 \(w4Tflops) TFLOPS · bit-exact")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(UpcelloTheme.Status.healthy)
                        .accessibilityIdentifier("ios_settings_smokeResultText")
                } else if let smoke = store.engineStore.smokeResult, !smoke.succeeded {
                    Text(smoke.errorMessage ?? "Self-check failed.")
                        .font(.caption)
                        .foregroundStyle(UpcelloTheme.Status.critical)
                        .accessibilityIdentifier("ios_settings_smokeResultText")
                }
            }
            .padding(.vertical, 2)
            .listRowBackground(UpcelloTheme.Surface.stage)

            if let prof = store.engineStore.lastKernelProfile, prof.totalGpuMilliseconds > 0 {
                VStack(alignment: .leading, spacing: 6) {
                    Text("LAST RUN · \(prof.totalGpuMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms GPU · \(prof.peakFootprintMiB.formatted(.number.precision(.fractionLength(0)))) MiB RSS")
                        .font(.caption2.weight(.semibold).monospacedDigit())
                        .foregroundStyle(UpcelloTheme.Brand.prism)
                    ForEach(prof.buckets.prefix(5)) { bucket in
                        HStack {
                            Text(bucket.id)
                                .font(.caption2.monospaced())
                                .foregroundStyle(UpcelloTheme.Text.primary)
                                .lineLimit(1)
                            Spacer()
                            Text("\(bucket.gpuMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms (\(bucket.sharePercent.formatted(.number.precision(.fractionLength(1))))%)")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(UpcelloTheme.Text.secondary)
                        }
                    }
                }
                .padding(.vertical, 4)
                .listRowBackground(UpcelloTheme.Surface.stage)
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("ios_settings_telemetrySummary")
            }
        }
    }

    private var attributionsSection: some View {
        Section("Open-Source Licenses") {
            VStack(alignment: .leading, spacing: 6) {
                Text("Upcello · Apache License 2.0")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(UpcelloTheme.Text.primary)
                Text("Kandinsky-ImageSR-2.0 (MIT License) · FLUX.1-schnell Autoencoder (Apache-2.0)")
                    .font(.caption2)
                    .foregroundStyle(UpcelloTheme.Text.secondary)
            }
            .padding(.vertical, 2)
            .listRowBackground(UpcelloTheme.Surface.stage)
        }
    }
}
