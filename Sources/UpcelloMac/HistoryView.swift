import AppKit
import SwiftUI
import UpcelloCore
import UpcelloUI

struct HistoryView: View {
    @Bindable var store: StudioStore

    var body: some View {
        ZStack {
            AmbientBackdrop(accent: UpcelloTheme.Brand.rose, intensity: .whisper)

            VStack(alignment: .leading, spacing: 18) {
                HStack(alignment: .center) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("History")
                            .font(.system(size: 22, weight: .semibold, design: .rounded))
                            .foregroundStyle(UpcelloTheme.Text.primary)
                        Text("Local SwiftData ledger of exported super-resolution runs.")
                            .font(UpcelloTheme.Typography.subhead)
                            .foregroundStyle(UpcelloTheme.Text.secondary)
                    }

                    Spacer()

                    Text("\(store.historyEntries.count) \(store.historyEntries.count == 1 ? "export" : "exports")")
                        .font(UpcelloTheme.Typography.monoMetric)
                        .foregroundStyle(UpcelloTheme.Text.tertiary)
                        .monospacedDigit()
                }

                if store.historyEntries.isEmpty {
                    emptyHistoryView
                } else {
                    ScrollView {
                        LazyVStack(spacing: 8) {
                            ForEach(store.historyEntries) { entry in
                                historyRow(entry)
                            }
                        }
                    }
                }
            }
            .padding(24)
        }
        .task {
            await store.refreshHistory()
        }
    }

    private var emptyHistoryView: some View {
        VStack(spacing: 12) {
            Image(systemName: "clock.arrow.trianglehead.counterclockwise.rotate.90")
                .font(.system(size: 30, weight: .light))
                .foregroundStyle(UpcelloTheme.Brand.rose)
            Text("No exports recorded yet")
                .font(UpcelloTheme.Typography.bodyMedium)
                .foregroundStyle(UpcelloTheme.Text.primary)
            Text("Exported Studio renders and Batch outputs appear here with exact timings and metadata.")
                .font(UpcelloTheme.Typography.caption)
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
    }

    private func historyRow(_ entry: UpscaleHistoryEntrySnapshot) -> some View {
        let outURL = URL(fileURLWithPath: entry.outputPath)
        let outExists = FileManager.default.fileExists(atPath: outURL.path)
        let tierShort = ModelCatalog.entry(id: entry.modelTierID)?.displayName ?? entry.modelTierID

        return HStack(spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    Text(entry.inputFilename)
                        .font(UpcelloTheme.Typography.bodyMedium)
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

                HStack(spacing: 10) {
                    Text("\(entry.inputWidth)×\(entry.inputHeight) → \(entry.outputWidth)×\(entry.outputHeight)")
                        .font(UpcelloTheme.Typography.monoMetric)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                    Text("·")
                        .foregroundStyle(UpcelloTheme.Text.tertiary)
                    Text("\(entry.format.uppercased()) \(entry.bitDepth)-bit")
                        .font(UpcelloTheme.Typography.caption)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                    Text("·")
                        .foregroundStyle(UpcelloTheme.Text.tertiary)
                    Text("\((entry.totalGpuMilliseconds / 1000.0).formatted(.number.precision(.fractionLength(2)))) s GPU (\(entry.totalTiles) \(entry.totalTiles == 1 ? "tile" : "tiles"))")
                        .font(UpcelloTheme.Typography.caption)
                        .foregroundStyle(UpcelloTheme.Text.tertiary)
                        .monospacedDigit()
                }
            }

            Spacer()

            Text(entry.createdAt, format: .dateTime.month(.abbreviated).day().hour().minute())
                .font(UpcelloTheme.Typography.micro)
                .foregroundStyle(UpcelloTheme.Text.tertiary)
                .monospacedDigit()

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
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .background(UpcelloTheme.Surface.card.opacity(0.84), in: RoundedRectangle(cornerRadius: UpcelloTheme.Radius.row, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: UpcelloTheme.Radius.row, style: .continuous)
                .strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.75)
        )
    }

    private func pill(_ title: String, tint: Color) -> some View {
        Text(title)
            .font(.system(size: 10.5, weight: .semibold))
            .foregroundStyle(tint)
            .padding(.horizontal, 7)
            .padding(.vertical, 2)
            .background(tint.opacity(0.14), in: Capsule(style: .continuous))
    }
}
