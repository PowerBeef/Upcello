import AppKit
import SwiftUI
import UpcelloCore
import UpcelloUI

struct HistoryView: View {
    @Bindable var store: StudioStore

    var body: some View {
        ZStack {
            UpcelloModeBackdrop(accent: UpcelloTheme.Brand.rose, intensity: .whisper, column: .detail)

            VStack(alignment: .leading, spacing: 16) {
                headerBar

                if store.historyEntries.isEmpty {
                    emptyHistoryView
                } else if store.filteredHistoryEntries.isEmpty {
                    emptySearchView
                } else {
                    ScrollView {
                        LazyVStack(spacing: 8) {
                            ForEach(store.filteredHistoryEntries) { entry in
                                historyRow(entry)
                            }
                        }
                    }
                }
            }
            .padding(22)
        }
        .task {
            await store.refreshHistory()
        }
    }

    private var headerBar: some View {
        ViewThatFits(in: .horizontal) {
            HStack(alignment: .center, spacing: 14) {
                titleBlock
                Spacer(minLength: 10)
                searchField
                    .frame(width: 220)
                countBadge
            }

            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    titleBlock
                    Spacer()
                    countBadge
                }
                searchField
            }
        }
    }

    private var titleBlock: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("History")
                .upcelloType(.hero)
                .foregroundStyle(UpcelloTheme.Text.primary)
            Text("Recent exports with output dimensions, Creativity stop, and GPU timing.")
                .upcelloType(.rowMeta)
                .foregroundStyle(UpcelloTheme.Text.secondary)
        }
    }

    private var searchField: some View {
        HStack(spacing: 7) {
            Image(systemName: "magnifyingglass")
                .font(.system(size: 12))
                .foregroundStyle(UpcelloTheme.Text.tertiary)
            TextField("Filter exports…", text: $store.historySearchText)
                .textFieldStyle(.plain)
                .upcelloType(.body)
                .foregroundStyle(UpcelloTheme.Text.primary)
                .accessibilityIdentifier("history_searchField")
            if !store.historySearchText.isEmpty {
                Button {
                    store.historySearchText = ""
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 12))
                        .foregroundStyle(UpcelloTheme.Text.tertiary)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 9, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 9, style: .continuous).strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.75))
    }

    private var countBadge: some View {
        let count = store.filteredHistoryEntries.count
        return Text("\(count) \(count == 1 ? "export" : "exports")")
            .upcelloType(.counter)
            .foregroundStyle(UpcelloTheme.Text.tertiary)
            .accessibilityIdentifier("history_countLabel")
    }

    private var emptyHistoryView: some View {
        VStack(spacing: 12) {
            Image(systemName: "clock.arrow.trianglehead.counterclockwise.rotate.90")
                .font(.system(size: 30, weight: .light))
                .foregroundStyle(UpcelloTheme.Brand.rose)
            Text("No exports recorded yet")
                .upcelloType(.rowTitle)
                .foregroundStyle(UpcelloTheme.Text.primary)
            Text("Exported Studio renders and Batch outputs appear here with exact GPU timings and metadata.")
                .upcelloType(.rowMeta)
                .foregroundStyle(UpcelloTheme.Text.tertiary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 380)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(UpcelloTheme.Surface.card.opacity(0.72), in: RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous)
                .strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.8)
        )
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("history_emptyState")
    }

    private var emptySearchView: some View {
        VStack(spacing: 10) {
            Image(systemName: "magnifyingglass")
                .font(.system(size: 24, weight: .light))
                .foregroundStyle(UpcelloTheme.Text.tertiary)
            Text("No matching exports")
                .upcelloType(.rowTitle)
                .foregroundStyle(UpcelloTheme.Text.primary)
            Button("Clear Search") {
                store.historySearchText = ""
            }
            .buttonStyle(UpcelloSettingsActionButtonStyle(tint: UpcelloTheme.Brand.rose, prominence: .secondary))
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(UpcelloTheme.Surface.card.opacity(0.72), in: RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous)
                .strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.8)
        )
    }

    private func historyRow(_ entry: UpscaleHistoryEntrySnapshot) -> some View {
        let outURL = URL(fileURLWithPath: entry.outputPath)
        let outExists = FileManager.default.fileExists(atPath: outURL.path)
        let tierShort = ModelCatalog.entry(id: entry.modelTierID)?.displayName ?? entry.modelTierID

        return HStack(spacing: 12) {
            Button {
                if outExists {
                    store.loadImage(from: outURL)
                }
            } label: {
                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 5) {
                        HStack(spacing: 7) {
                            Text(entry.inputFilename)
                                .upcelloType(.rowTitle)
                                .foregroundStyle(UpcelloTheme.Text.primary)
                                .lineLimit(1)

                            pill("×\(entry.scale)", tint: UpcelloTheme.Brand.prism)
                            pill("C\(entry.creativity)", tint: UpcelloTheme.Brand.accent(forCreativity: entry.creativity))
                            pill(tierShort, tint: UpcelloTheme.Brand.silver)
                            if entry.preservedGainMap {
                                pill("HDR", tint: UpcelloTheme.Brand.gold)
                            }
                            if entry.strippedGPS {
                                pill("GPS Stripped", tint: UpcelloTheme.Brand.rose)
                            }
                        }

                        HStack(spacing: 8) {
                            Text("\(entry.inputWidth)×\(entry.inputHeight) → \(entry.outputWidth)×\(entry.outputHeight)")
                                .font(UpcelloTheme.Typography.monoMetric)
                                .foregroundStyle(UpcelloTheme.Text.secondary)
                                .lineLimit(1)
                            Text("·")
                                .foregroundStyle(UpcelloTheme.Text.tertiary)
                            Text("\(entry.format.uppercased()) \(entry.bitDepth)-bit")
                                .upcelloType(.rowMeta)
                                .foregroundStyle(UpcelloTheme.Text.secondary)
                                .lineLimit(1)
                            Text("·")
                                .foregroundStyle(UpcelloTheme.Text.tertiary)
                            Text("\((entry.totalGpuMilliseconds / 1000.0).formatted(.number.precision(.fractionLength(2)))) s GPU")
                                .upcelloType(.counter)
                                .foregroundStyle(UpcelloTheme.Text.tertiary)
                                .lineLimit(1)
                        }
                    }

                    Spacer(minLength: 8)

                    Text(entry.createdAt, format: .dateTime.month(.abbreviated).day().hour().minute())
                        .upcelloType(.counter)
                        .foregroundStyle(UpcelloTheme.Text.tertiary)
                        .lineLimit(1)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(!outExists)

            if outExists {
                Button {
                    store.loadImage(from: outURL)
                } label: {
                    Image(systemName: "arrow.up.left.square")
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                }
                .buttonStyle(.plain)
                .help("Open output in Studio")

                Button {
                    NSWorkspace.shared.activateFileViewerSelecting([outURL])
                } label: {
                    Image(systemName: "folder")
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                }
                .buttonStyle(.plain)
                .help("Reveal in Finder")
            }

            Button {
                Task { await store.deleteHistoryEntry(id: entry.id) }
            } label: {
                Image(systemName: "trash")
                    .foregroundStyle(UpcelloTheme.Text.tertiary)
            }
            .buttonStyle(.plain)
            .help("Remove from History")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
        .background(UpcelloTheme.Surface.card.opacity(0.84), in: RoundedRectangle(cornerRadius: UpcelloTheme.Radius.row, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: UpcelloTheme.Radius.row, style: .continuous)
                .strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.75)
        )
    }

    private func pill(_ title: String, tint: Color) -> some View {
        Text(title)
            .upcelloType(.badge)
            .foregroundStyle(tint)
            .padding(.horizontal, 7)
            .padding(.vertical, 2)
            .background(tint.opacity(0.14), in: Capsule(style: .continuous))
            .lineLimit(1)
    }
}
