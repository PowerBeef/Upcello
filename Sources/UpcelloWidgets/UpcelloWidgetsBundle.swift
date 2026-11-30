import ActivityKit
import SwiftUI
import UpcelloCore
import WidgetKit

@main
struct UpcelloWidgetsBundle: WidgetBundle {
    var body: some Widget {
        UpcelloStatusWidget()
        UpcelloUpscaleLiveActivity()
    }
}

// MARK: - Home Screen & Lock Screen Quick-Launch Status Widget

private struct UpcelloWidgetEntry: TimelineEntry {
    let date: Date
    let snapshot: UpcelloWidgetStatusSnapshot
}

private struct UpcelloStatusProvider: TimelineProvider {
    func placeholder(in context: Context) -> UpcelloWidgetEntry {
        UpcelloWidgetEntry(
            date: Date(),
            snapshot: UpcelloWidgetStatusSnapshot(
                installedTierName: "Studio",
                installedModelCount: 1,
                lastFilename: "Portrait_4K.heic",
                lastInputDimensions: "1024×1024",
                lastOutputDimensions: "4096×4096",
                lastScale: 4,
                lastDurationSeconds: 18.4
            )
        )
    }

    func getSnapshot(in context: Context, completion: @escaping (UpcelloWidgetEntry) -> Void) {
        completion(UpcelloWidgetEntry(date: Date(), snapshot: UpcelloWidgetStatusSnapshot.load()))
    }

    func getTimeline(in context: Context, completion: @escaping (Timeline<UpcelloWidgetEntry>) -> Void) {
        let entry = UpcelloWidgetEntry(date: Date(), snapshot: UpcelloWidgetStatusSnapshot.load())
        let next = Calendar.current.date(byAdding: .minute, value: 30, to: Date()) ?? Date().addingTimeInterval(1800)
        completion(Timeline(entries: [entry], policy: .after(next)))
    }
}

struct UpcelloStatusWidget: Widget {
    let kind = "com.patricedery.upcello.status-widget"

    var body: some WidgetConfiguration {
        StaticConfiguration(kind: kind, provider: UpcelloStatusProvider()) { entry in
            UpcelloStatusWidgetView(entry: entry)
                .containerBackground(for: .widget) {
                    LinearGradient(
                        colors: [
                            Color(red: 0.086, green: 0.094, blue: 0.137),
                            Color(red: 0.038, green: 0.044, blue: 0.056),
                        ],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                }
        }
        .configurationDisplayName("Upcello Studio")
        .description("Quick-launch local AI super-resolution and view your latest upscale.")
        .supportedFamilies([.systemSmall, .systemMedium, .accessoryRectangular])
    }
}

private struct UpcelloStatusWidgetView: View {
    let entry: UpcelloWidgetEntry
    @Environment(\.widgetFamily) private var family

    private let prism = Color(red: 0.478, green: 0.769, blue: 0.729)
    private let gold = Color(red: 0.929, green: 0.800, blue: 0.541)
    private let textPrimary = Color(red: 0.95, green: 0.94, blue: 0.92)
    private let textSecondary = Color(red: 0.78, green: 0.76, blue: 0.72)

    var body: some View {
        Group {
            switch family {
            case .accessoryRectangular:
                VStack(alignment: .leading, spacing: 2) {
                    Text("UPCELLO")
                        .font(.caption2.weight(.bold))
                        .foregroundStyle(prism)
                    if let out = entry.snapshot.lastOutputDimensions, let scale = entry.snapshot.lastScale {
                        Text("\(out) · ×\(scale)")
                            .font(.caption.weight(.semibold).monospacedDigit())
                    } else {
                        Text("Local 4× Super-Res")
                            .font(.caption.weight(.semibold))
                    }
                    if entry.snapshot.resumableCheckpointCount > 0 {
                        Text("\(entry.snapshot.resumableCheckpointCount) job ready to resume")
                            .font(.caption2)
                    } else {
                        Text(entry.snapshot.installedTierName ?? "Tap to open")
                            .font(.caption2)
                    }
                }
            default:
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("UPCELLO")
                            .font(.system(size: 11, weight: .bold, design: .rounded))
                            .tracking(0.9)
                            .foregroundStyle(prism)
                        Spacer()
                        if let tier = entry.snapshot.installedTierName {
                            Text(tier)
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(textPrimary)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2)
                                .background(prism.opacity(0.18), in: Capsule())
                        }
                    }

                    Spacer(minLength: 2)

                    if entry.snapshot.activeTotalTiles > 0 && entry.snapshot.activeCompletedTiles < entry.snapshot.activeTotalTiles {
                        Text(entry.snapshot.activeJobTitle ?? "Upscaling…")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(textPrimary)
                            .lineLimit(1)
                        ProgressView(
                            value: Double(entry.snapshot.activeCompletedTiles),
                            total: Double(max(1, entry.snapshot.activeTotalTiles))
                        )
                        .tint(gold)
                        Text("Tile \(entry.snapshot.activeCompletedTiles) of \(entry.snapshot.activeTotalTiles)")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(gold)
                    } else if entry.snapshot.resumableCheckpointCount > 0 {
                        Text("Paused Job Saved")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(gold)
                        Text("Tap to resume from last tile checkpoint.")
                            .font(.caption2)
                            .foregroundStyle(textSecondary)
                            .lineLimit(2)
                    } else if let name = entry.snapshot.lastFilename, let out = entry.snapshot.lastOutputDimensions {
                        Text(name)
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(textPrimary)
                            .lineLimit(1)
                        Text("\(out) · ×\(entry.snapshot.lastScale ?? 4)")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(prism)
                        if let sec = entry.snapshot.lastDurationSeconds {
                            Text("\(sec.formatted(.number.precision(.fractionLength(1)))) s on-device GPU")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(textSecondary)
                        }
                    } else {
                        Text("Pocket Darkroom")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(textPrimary)
                        Text("Tap to upscale photos up to 4× locally on Metal 4.1.")
                            .font(.caption2)
                            .foregroundStyle(textSecondary)
                            .lineLimit(2)
                    }
                }
            }
        }
        .widgetURL(URL(string: "\(UpcelloAppGroup.urlScheme)://studio"))
    }
}

// MARK: - Live Activity (Lock Screen + Dynamic Island)

struct UpcelloUpscaleLiveActivity: Widget {
    private let prism = Color(red: 0.478, green: 0.769, blue: 0.729)
    private let gold = Color(red: 0.929, green: 0.800, blue: 0.541)
    private let textPrimary = Color(red: 0.95, green: 0.94, blue: 0.92)
    private let textSecondary = Color(red: 0.78, green: 0.76, blue: 0.72)

    var body: some WidgetConfiguration {
        ActivityConfiguration(for: UpcelloUpscaleActivityAttributes.self) { context in
            // Lock Screen / StandBy presentation
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Label("Upcello \(context.attributes.scaleLabel)", systemImage: "wand.and.rays")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(prism)
                    Spacer()
                    Text("\(context.attributes.outputDimensions) · C\(context.attributes.creativityStop)")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(textSecondary)
                }

                Text(context.attributes.filename)
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(textPrimary)
                    .lineLimit(1)

                ProgressView(value: context.state.fractionCompleted)
                    .tint(context.state.phase == "paused_thermal" ? gold : prism)

                HStack {
                    Text(phaseLabel(for: context.state))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(context.state.phase == "paused_thermal" ? gold : textSecondary)
                    Spacer()
                    Text("\(Int((context.state.fractionCompleted * 100).rounded()))%")
                        .font(.caption2.weight(.semibold).monospacedDigit())
                        .foregroundStyle(textPrimary)
                }
            }
            .padding(16)
            .activityBackgroundTint(Color(red: 0.086, green: 0.094, blue: 0.137))
            .activitySystemActionForegroundColor(prism)
        } dynamicIsland: { context in
            DynamicIsland {
                DynamicIslandExpandedRegion(.leading) {
                    Label(context.attributes.scaleLabel, systemImage: "wand.and.rays")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(prism)
                }
                DynamicIslandExpandedRegion(.trailing) {
                    Text("\(context.state.completedTiles)/\(context.state.totalTiles)")
                        .font(.caption.weight(.semibold).monospacedDigit())
                        .foregroundStyle(gold)
                }
                DynamicIslandExpandedRegion(.bottom) {
                    VStack(alignment: .leading, spacing: 6) {
                        Text(context.attributes.filename)
                            .font(.caption.weight(.medium))
                            .lineLimit(1)
                        ProgressView(value: context.state.fractionCompleted)
                            .tint(prism)
                    }
                }
            } compactLeading: {
                Image(systemName: "wand.and.rays")
                    .foregroundStyle(prism)
            } compactTrailing: {
                Text("\(context.state.completedTiles)/\(context.state.totalTiles)")
                    .font(.caption2.weight(.semibold).monospacedDigit())
                    .foregroundStyle(gold)
            } minimal: {
                Image(systemName: "wand.and.rays")
                    .foregroundStyle(prism)
            }
            .widgetURL(URL(string: "\(UpcelloAppGroup.urlScheme)://studio"))
            .keylineTint(prism)
        }
    }

    private func phaseLabel(for state: UpcelloUpscaleActivityAttributes.ContentState) -> String {
        switch state.phase {
        case "paused_thermal":
            "Paused to cool down (\(state.completedTiles)/\(state.totalTiles) tiles saved)"
        case "completed":
            "Upscale complete"
        case "cancelled":
            "Upscale cancelled"
        case "failed":
            "Upscale failed"
        default:
            state.thermalStatus ?? "Tile \(min(state.completedTiles + 1, max(1, state.totalTiles))) of \(max(1, state.totalTiles))"
        }
    }
}
