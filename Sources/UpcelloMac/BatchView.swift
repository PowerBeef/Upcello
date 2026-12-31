import AppKit
import SwiftUI
import UniformTypeIdentifiers
import UpcelloCore
import UpcelloDesktopCore
import UpcelloEngine
import UpcelloUI

struct BatchView: View {
    @Bindable var store: StudioStore
    @State private var isDropTargeted = false

    var body: some View {
        ZStack {
            UpcelloModeBackdrop(accent: UpcelloTheme.Brand.gold, intensity: .whisper, column: .detail)

            VStack(alignment: .leading, spacing: 16) {
                headerBar
                configCard

                if store.batchInputs.isEmpty {
                    emptyQueueDropWell
                } else {
                    queueList
                }

                watchFolderPanel
            }
            .padding(22)
        }
        .dropDestination(for: URL.self) { items, _ in
            guard !store.isRunningBatch, !items.isEmpty else { return false }
            store.addBatchURLs(items)
            return true
        } isTargeted: { targeted in
            isDropTargeted = !store.isRunningBatch && targeted
        }
    }

    private var headerBar: some View {
        ViewThatFits(in: .horizontal) {
            HStack(alignment: .center, spacing: 12) {
                headerTitle
                Spacer(minLength: 10)
                headerButtons
            }
            VStack(alignment: .leading, spacing: 10) {
                headerTitle
                headerButtons
            }
        }
    }

    private var headerTitle: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Batch Queue")
                .upcelloType(.hero)
                .foregroundStyle(UpcelloTheme.Text.primary)
            Text("Upscale folders sequentially on-device with shared scale and Creativity settings.")
                .upcelloType(.rowMeta)
                .foregroundStyle(UpcelloTheme.Text.secondary)
        }
    }

    private var headerButtons: some View {
        HStack(spacing: 8) {
            Button {
                store.presentBatchAddPanel()
            } label: {
                Label("Add Files…", systemImage: "plus")
                    .upcelloType(.badge)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
            }
            .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.silver, prominence: .subtle))
            .disabled(store.isRunningBatch)
            .accessibilityIdentifier("batch_addFilesButton")

            if !store.batchInputs.isEmpty && !store.isRunningBatch {
                Button {
                    store.batchInputs.removeAll()
                    store.batchOutcomes.removeAll()
                    store.batchNotice = nil
                } label: {
                    Text("Clear")
                        .upcelloType(.badge)
                        .padding(.horizontal, 11)
                        .padding(.vertical, 8)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.silver, prominence: .subtle))
                .accessibilityIdentifier("batch_clearButton")
            }

            if store.isRunningBatch {
                Button {
                    store.cancelInference()
                } label: {
                    Label(store.isCancelling ? "Stopping…" : "Stop Batch", systemImage: "stop.fill")
                        .upcelloType(.buttonLabel)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Status.critical, prominence: .primary))
                .disabled(store.isCancelling)
                .accessibilityIdentifier("batch_stopButton")
            } else {
                Button {
                    store.runBatchQueue()
                } label: {
                    Label("Run Batch (\(store.batchInputs.count))", systemImage: "play.fill")
                        .upcelloType(.buttonLabel)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.gold, prominence: .primary))
                .disabled(store.batchInputs.isEmpty || store.isAnyGPUWorkActive || !store.hasReadyModel)
                .accessibilityIdentifier("batch_runButton")
            }
        }
        .fixedSize(horizontal: true, vertical: false)
    }

    private var configCard: some View {
        ViewThatFits(in: .horizontal) {
            // Wide single-row layout
            HStack(spacing: 14) {
                ScaleCapsuleSelector(selection: $store.scale, isDisabled: store.isRunningBatch)
                CreativityDetentDial(creativity: $store.creativity, isDisabled: store.isRunningBatch)
                    .frame(minWidth: 190, maxWidth: 230)
                Spacer(minLength: 6)
                batchFormatControl
                batchOutputFolderControl
            }
            .padding(14)
            .upcelloGatedGlass(cornerRadius: UpcelloTheme.Radius.card)

            // Compact 2-row layout (zero clipping at 860×580)
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 12) {
                    ScaleCapsuleSelector(selection: $store.scale, isDisabled: store.isRunningBatch)
                    CreativityDetentDial(creativity: $store.creativity, isDisabled: store.isRunningBatch)
                        .frame(minWidth: 170, maxWidth: .infinity)
                }
                Divider().overlay(UpcelloTheme.Surface.hairline)
                HStack(spacing: 16) {
                    batchFormatControl
                    Spacer(minLength: 8)
                    batchOutputFolderControl
                }
            }
            .padding(14)
            .upcelloGatedGlass(cornerRadius: UpcelloTheme.Radius.card)
        }
    }

    private var batchFormatControl: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Format")
                .upcelloType(.caption)
                .foregroundStyle(UpcelloTheme.Text.tertiary)
            Picker("Batch Format", selection: $store.batchFormatOverride) {
                Text("Auto (Preserve / PNG)").tag(UpcelloImageFormat?.none)
                Text("PNG").tag(UpcelloImageFormat?.some(.png))
                Text("HEIC").tag(UpcelloImageFormat?.some(.heic))
                Text("JPEG").tag(UpcelloImageFormat?.some(.jpeg))
                Text("TIFF").tag(UpcelloImageFormat?.some(.tiff))
            }
            .labelsHidden()
            .frame(width: 176)
            .disabled(store.isRunningBatch)
            .accessibilityIdentifier("batch_formatPicker")
        }
    }

    private var batchOutputFolderControl: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Output Folder")
                .upcelloType(.caption)
                .foregroundStyle(UpcelloTheme.Text.tertiary)
            Button {
                store.presentBatchOutputDirectoryPanel()
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "folder")
                        .font(.system(size: 11.5))
                        .foregroundStyle(UpcelloTheme.Brand.gold)
                    Text(store.batchOutputDirectory?.lastPathComponent ?? "Auto (Upcello-Upscaled)")
                        .upcelloType(.rowTitle)
                        .foregroundStyle(UpcelloTheme.Text.primary)
                        .lineLimit(1)
                }
            }
            .buttonStyle(.plain)
            .disabled(store.isRunningBatch)
            .accessibilityIdentifier("batch_outputFolderButton")
        }
    }

    private var emptyQueueDropWell: some View {
        VStack(spacing: 12) {
            Image(systemName: "square.stack.3d.up")
                .font(.system(size: 30, weight: .light))
                .foregroundStyle(UpcelloTheme.Brand.gold)
            Text("Drop images or folders here")
                .upcelloType(.rowTitle)
                .foregroundStyle(UpcelloTheme.Text.primary)
            Text("Supports PNG, JPEG, HEIC, TIFF, and Apple ProRAW / DNG.")
                .upcelloType(.rowMeta)
                .foregroundStyle(UpcelloTheme.Text.tertiary)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(UpcelloTheme.Surface.card.opacity(0.75), in: RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous)
                .strokeBorder(
                    isDropTargeted ? UpcelloTheme.Brand.gold : UpcelloTheme.Surface.hairline,
                    style: StrokeStyle(lineWidth: isDropTargeted ? 1.8 : 0.9, dash: [6, 5])
                )
        )
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("batch_dropWell")
    }

    private var queueList: some View {
        VStack(alignment: .leading, spacing: 10) {
            if store.isRunningBatch {
                VStack(spacing: 6) {
                    HStack(spacing: 10) {
                        if let name = store.batchActiveItemName {
                            Text("Processing \(name)…")
                                .upcelloType(.rowMeta)
                                .foregroundStyle(UpcelloTheme.Brand.gold)
                                .lineLimit(1)
                        }
                        Spacer()
                        Text("\(store.batchCompletedCount) / \(store.batchTotalCount)")
                            .upcelloType(.counter)
                            .foregroundStyle(UpcelloTheme.Text.primary)
                    }
                    UpcelloTransferProgressBar(
                        fraction: Double(store.batchCompletedCount) / Double(max(1, store.batchTotalCount)),
                        tint: UpcelloTheme.Brand.gold,
                        accessibilityLabel: "Batch progress",
                        accessibilityIdentifier: "batch_progressBar"
                    )
                }
            } else if let notice = store.batchNotice {
                Text(notice.message)
                    .upcelloType(.rowMeta)
                    .foregroundStyle(notice.isError ? UpcelloTheme.Status.critical : UpcelloTheme.Text.secondary)
                    .accessibilityIdentifier("batch_notice")
            }

            ScrollView {
                LazyVStack(spacing: 6) {
                    ForEach(Array(store.batchInputs.enumerated()), id: \.element) { idx, url in
                        let outcome = store.batchOutcomes.first { $0.inputPath == url.path }
                        HStack(spacing: 12) {
                            Text("\(idx + 1)")
                                .upcelloType(.counter)
                                .foregroundStyle(UpcelloTheme.Text.tertiary)
                                .frame(width: 24, alignment: .trailing)

                            VStack(alignment: .leading, spacing: 2) {
                                Text(url.lastPathComponent)
                                    .upcelloType(.rowTitle)
                                    .foregroundStyle(UpcelloTheme.Text.primary)
                                    .lineLimit(1)
                                Text(url.deletingLastPathComponent().path)
                                    .upcelloType(.caption)
                                    .foregroundStyle(UpcelloTheme.Text.tertiary)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                            }

                            Spacer(minLength: 8)

                            if let outcome {
                                if outcome.succeeded, let s = outcome.summary {
                                    Text("\(s.outputWidth)×\(s.outputHeight) · \((s.totalGpuMilliseconds / 1000.0).formatted(.number.precision(.fractionLength(1))))s")
                                        .upcelloType(.counter)
                                        .foregroundStyle(UpcelloTheme.Status.healthy)
                                    if let outPath = outcome.outputPath {
                                        Button {
                                            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: outPath)])
                                        } label: {
                                            Image(systemName: "folder")
                                                .foregroundStyle(UpcelloTheme.Text.secondary)
                                        }
                                        .buttonStyle(.plain)
                                        .help("Reveal output in Finder")
                                    }
                                } else {
                                    Text(outcome.error ?? "Failed")
                                        .upcelloType(.caption)
                                        .foregroundStyle(UpcelloTheme.Status.critical)
                                        .lineLimit(1)
                                }
                            } else if !store.isRunningBatch {
                                Button {
                                    store.batchInputs.removeAll { $0 == url }
                                } label: {
                                    Image(systemName: "xmark")
                                        .font(.system(size: 11, weight: .semibold))
                                        .foregroundStyle(UpcelloTheme.Text.tertiary)
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 10)
                        .background(UpcelloTheme.Surface.card.opacity(0.85), in: RoundedRectangle(cornerRadius: UpcelloTheme.Radius.row, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: UpcelloTheme.Radius.row, style: .continuous)
                                .strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.7)
                        )
                    }
                }
            }
        }
    }

    private var watchFolderPanel: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                UpcelloSettingsIcon(
                    symbol: store.isWatchingFolder ? "eye.fill" : "folder.badge.gearshape",
                    tint: store.isWatchingFolder ? UpcelloTheme.Status.healthy : UpcelloTheme.Brand.gold
                )

                VStack(alignment: .leading, spacing: 2) {
                    Text("Watch Folder")
                        .upcelloType(.rowTitle)
                        .foregroundStyle(UpcelloTheme.Text.primary)
                    Text(
                        store.isWatchingFolder
                            ? "Monitoring \(store.watchFolderURL?.path ?? "") — new images upscale automatically."
                            : "Automatically upscale images dropped into a designated macOS folder."
                    )
                    .upcelloType(.rowMeta)
                    .foregroundStyle(UpcelloTheme.Text.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                }

                Spacer(minLength: 8)

                Button {
                    store.toggleWatchFolder()
                } label: {
                    Label(
                        store.isWatchingFolder ? "Stop Watching" : "Choose Folder…",
                        systemImage: store.isWatchingFolder ? "eye.slash" : "folder.badge.gearshape"
                    )
                    .upcelloType(.badge)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 7)
                }
                .buttonStyle(
                    LitButtonStyle(
                        accent: store.isWatchingFolder ? UpcelloTheme.Status.critical : UpcelloTheme.Brand.gold,
                        prominence: .subtle
                    )
                )
                .fixedSize(horizontal: true, vertical: false)
                .accessibilityIdentifier("batch_watchFolderButton")
            }

            if !store.watchLog.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(store.watchLog.prefix(4)) { entry in
                        HStack(spacing: 8) {
                            Circle()
                                .fill(watchStatusTint(entry.status))
                                .frame(width: 6, height: 6)
                            Text(entry.filename)
                                .upcelloType(.rowMeta)
                                .foregroundStyle(UpcelloTheme.Text.primary)
                            Text(entry.message)
                                .upcelloType(.caption)
                                .foregroundStyle(UpcelloTheme.Text.secondary)
                                .lineLimit(1)
                            Spacer()
                            Text(entry.timestamp, style: .time)
                                .upcelloType(.counter)
                                .foregroundStyle(UpcelloTheme.Text.tertiary)
                        }
                    }
                }
                .padding(.top, 4)
            }
        }
        .padding(14)
        .upcelloGatedGlass(cornerRadius: UpcelloTheme.Radius.card)
    }

    private func watchStatusTint(_ status: WatchFolderLogEntry.Status) -> Color {
        switch status {
        case .waiting: UpcelloTheme.Brand.gold
        case .upscaling: UpcelloTheme.Brand.prism
        case .succeeded: UpcelloTheme.Status.healthy
        case .cancelled: UpcelloTheme.Text.tertiary
        case .failed: UpcelloTheme.Status.critical
        }
    }
}
