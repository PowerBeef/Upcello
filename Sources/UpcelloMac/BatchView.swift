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
            AmbientBackdrop(accent: UpcelloTheme.Brand.gold, intensity: .whisper)

            VStack(alignment: .leading, spacing: 18) {
                headerBar

                // Batch configuration bar
                HStack(spacing: 16) {
                    ScaleCapsuleSelector(selection: $store.scale, isDisabled: store.isRunningBatch)

                    CreativityDetentDial(creativity: $store.creativity, isDisabled: store.isRunningBatch)
                        .frame(width: 220)

                    Spacer(minLength: 8)

                    VStack(alignment: .trailing, spacing: 3) {
                        Text("Format")
                            .font(UpcelloTheme.Typography.micro)
                            .foregroundStyle(UpcelloTheme.Text.tertiary)
                        Picker("Batch Format", selection: $store.batchFormatOverride) {
                            Text("Auto (Preserve / PNG)").tag(UpcelloImageFormat?.none)
                            Text("PNG").tag(UpcelloImageFormat?.some(.png))
                            Text("HEIC").tag(UpcelloImageFormat?.some(.heic))
                            Text("JPEG").tag(UpcelloImageFormat?.some(.jpeg))
                            Text("TIFF").tag(UpcelloImageFormat?.some(.tiff))
                        }
                        .labelsHidden()
                        .frame(width: 155)
                        .disabled(store.isRunningBatch)
                    }

                    VStack(alignment: .trailing, spacing: 3) {
                        Text("Output Folder")
                            .font(UpcelloTheme.Typography.micro)
                            .foregroundStyle(UpcelloTheme.Text.tertiary)
                        Button {
                            store.presentBatchOutputDirectoryPanel()
                        } label: {
                            Text(store.batchOutputDirectory?.lastPathComponent ?? "Auto (Upcello-Upscaled)")
                                .font(UpcelloTheme.Typography.subheadMedium)
                                .foregroundStyle(UpcelloTheme.Text.primary)
                        }
                        .buttonStyle(.plain)
                        .disabled(store.isRunningBatch)
                    }
                }
                .padding(16)
                .upcelloGatedGlass(cornerRadius: UpcelloTheme.Radius.card)

                // Filmstrip queue list
                if store.batchInputs.isEmpty {
                    emptyQueueDropWell
                } else {
                    queueList
                }

                // Live Watch Folder section
                watchFolderPanel
            }
            .padding(24)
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
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text("Batch Queue")
                    .font(.system(size: 22, weight: .semibold, design: .rounded))
                    .foregroundStyle(UpcelloTheme.Text.primary)
                Text("Process entire folders sequentially under one loaded model and exclusive GPU lease.")
                    .font(UpcelloTheme.Typography.subhead)
                    .foregroundStyle(UpcelloTheme.Text.secondary)
            }

            Spacer()

            Button {
                store.presentBatchAddPanel()
            } label: {
                Label("Add Files…", systemImage: "plus")
                    .font(.system(size: 13, weight: .medium))
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
            }
            .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.silver, prominence: .subtle))
            .disabled(store.isRunningBatch)

            if !store.batchInputs.isEmpty && !store.isRunningBatch {
                Button {
                    store.batchInputs.removeAll()
                    store.batchOutcomes.removeAll()
                } label: {
                    Text("Clear")
                        .font(.system(size: 13, weight: .medium))
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.silver, prominence: .subtle))
            }

            if store.isRunningBatch {
                Button {
                    store.cancelInference()
                } label: {
                    Label("Stop Batch", systemImage: "stop.fill")
                        .font(.system(size: 13, weight: .semibold))
                        .padding(.horizontal, 16)
                        .padding(.vertical, 8)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Status.critical, prominence: .primary))
            } else {
                Button {
                    store.runBatchQueue()
                } label: {
                    Label("Run Batch (\(store.batchInputs.count))", systemImage: "play.fill")
                        .font(.system(size: 13, weight: .semibold))
                        .padding(.horizontal, 16)
                        .padding(.vertical, 8)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.gold, prominence: .primary))
                .disabled(store.batchInputs.isEmpty || store.isAnyGPUWorkActive || !store.hasReadyModel)
            }
        }
    }

    private var emptyQueueDropWell: some View {
        VStack(spacing: 12) {
            Image(systemName: "square.stack.3d.up")
                .font(.system(size: 30, weight: .light))
                .foregroundStyle(UpcelloTheme.Brand.gold)
            Text("Drop images or folders here")
                .font(UpcelloTheme.Typography.bodyMedium)
                .foregroundStyle(UpcelloTheme.Text.primary)
            Text("Supports PNG, JPEG, HEIC, TIFF, and Apple ProRAW / DNG.")
                .font(UpcelloTheme.Typography.caption)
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
    }

    private var queueList: some View {
        VStack(alignment: .leading, spacing: 10) {
            if store.isRunningBatch {
                HStack(spacing: 10) {
                    ProgressView(value: Double(store.batchCompletedCount), total: Double(max(1, store.batchTotalCount)))
                        .tint(UpcelloTheme.Brand.gold)
                    Text("\(store.batchCompletedCount)/\(store.batchTotalCount)")
                        .font(UpcelloTheme.Typography.monoMetric)
                        .foregroundStyle(UpcelloTheme.Text.primary)
                        .monospacedDigit()
                    if let name = store.batchActiveItemName {
                        Text("Processing \(name)…")
                            .font(UpcelloTheme.Typography.caption)
                            .foregroundStyle(UpcelloTheme.Brand.gold)
                            .lineLimit(1)
                    }
                }
            }

            ScrollView {
                LazyVStack(spacing: 6) {
                    ForEach(Array(store.batchInputs.enumerated()), id: \.element) { idx, url in
                        let outcome = store.batchOutcomes.first { $0.inputPath == url.path }
                        HStack(spacing: 12) {
                            Text("\(idx + 1)")
                                .font(UpcelloTheme.Typography.monoMetric)
                                .foregroundStyle(UpcelloTheme.Text.tertiary)
                                .frame(width: 24, alignment: .trailing)

                            VStack(alignment: .leading, spacing: 2) {
                                Text(url.lastPathComponent)
                                    .font(UpcelloTheme.Typography.subheadMedium)
                                    .foregroundStyle(UpcelloTheme.Text.primary)
                                Text(url.deletingLastPathComponent().path)
                                    .font(UpcelloTheme.Typography.micro)
                                    .foregroundStyle(UpcelloTheme.Text.tertiary)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                            }

                            Spacer()

                            if let outcome {
                                if outcome.succeeded, let s = outcome.summary {
                                    Text("\(s.outputWidth)×\(s.outputHeight) · \((s.totalGpuMilliseconds / 1000.0).formatted(.number.precision(.fractionLength(1))))s")
                                        .font(UpcelloTheme.Typography.monoMetric)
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
                                        .font(UpcelloTheme.Typography.caption)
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
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Watch Folder")
                        .font(UpcelloTheme.Typography.bodyMedium)
                        .foregroundStyle(UpcelloTheme.Text.primary)
                    Text(
                        store.isWatchingFolder,
                        ifTrue: "Monitoring \(store.watchFolderURL?.path ?? "") — new images upscale automatically.",
                        ifFalse: "Automatically upscale images dropped into a designated macOS folder."
                    )
                    .font(UpcelloTheme.Typography.caption)
                    .foregroundStyle(UpcelloTheme.Text.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                }

                Spacer()

                Button {
                    store.toggleWatchFolder()
                } label: {
                    Label(
                        store.isWatchingFolder ? "Stop Watching" : "Choose Watch Folder…",
                        systemImage: store.isWatchingFolder ? "eye.slash" : "folder.badge.gearshape"
                    )
                    .font(.system(size: 12.5, weight: .semibold))
                    .padding(.horizontal, 14)
                    .padding(.vertical, 7)
                }
                .buttonStyle(
                    LitButtonStyle(
                        accent: store.isWatchingFolder ? UpcelloTheme.Status.critical : UpcelloTheme.Brand.gold,
                        prominence: .subtle
                    )
                )
            }

            if !store.watchLog.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(store.watchLog.prefix(4)) { entry in
                        HStack(spacing: 8) {
                            Circle()
                                .fill(entry.succeeded ? UpcelloTheme.Status.healthy : UpcelloTheme.Status.critical)
                                .frame(width: 6, height: 6)
                            Text(entry.filename)
                                .font(UpcelloTheme.Typography.caption)
                                .foregroundStyle(UpcelloTheme.Text.primary)
                            Text(entry.message)
                                .font(UpcelloTheme.Typography.micro)
                                .foregroundStyle(UpcelloTheme.Text.secondary)
                                .lineLimit(1)
                            Spacer()
                            Text(entry.timestamp, style: .time)
                                .font(UpcelloTheme.Typography.micro)
                                .foregroundStyle(UpcelloTheme.Text.tertiary)
                                .monospacedDigit()
                        }
                    }
                }
                .padding(.top, 4)
            }
        }
        .padding(16)
        .upcelloGatedGlass(cornerRadius: UpcelloTheme.Radius.card)
    }
}

private extension Text {
    init(_ condition: Bool, ifTrue: String, ifFalse: String) {
        self.init(condition ? ifTrue : ifFalse)
    }
}
