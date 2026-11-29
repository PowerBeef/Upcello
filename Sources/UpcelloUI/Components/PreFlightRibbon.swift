import SwiftUI
import UpcelloPolicies

/// Pre-flight resolution, tile grid count, calibrated ETA, and color/HDR metadata ribbon.
public struct PreFlightRibbon: View {
    public let inputWidth: Int
    public let inputHeight: Int
    public let plan: TileGridPlan
    public let estimatedSecondsPerTile: Double
    public let bitDepth: Int
    public let hasGainMap: Bool
    public let colorSpaceLabel: String?
    public let isRAW: Bool
    public let compact: Bool

    public init(
        inputWidth: Int,
        inputHeight: Int,
        plan: TileGridPlan,
        estimatedSecondsPerTile: Double = 4.7,
        bitDepth: Int = 8,
        hasGainMap: Bool = false,
        colorSpaceLabel: String? = nil,
        isRAW: Bool = false,
        compact: Bool = false
    ) {
        self.inputWidth = inputWidth
        self.inputHeight = inputHeight
        self.plan = plan
        self.estimatedSecondsPerTile = estimatedSecondsPerTile
        self.bitDepth = bitDepth
        self.hasGainMap = hasGainMap
        self.colorSpaceLabel = colorSpaceLabel
        self.isRAW = isRAW
        self.compact = compact
    }

    public var body: some View {
        let totalEstSec = max(1, Int((Double(plan.totalTiles) * estimatedSecondsPerTile).rounded()))
        let etaText = Self.formatDuration(seconds: totalEstSec)

        HStack(spacing: compact ? 7 : 10) {
            HStack(spacing: 4) {
                Text("\(String(inputWidth))×\(String(inputHeight))")
                    .foregroundStyle(UpcelloTheme.Text.secondary)
                Image(systemName: "arrow.right")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(UpcelloTheme.Text.tertiary)
                Text("\(String(plan.outputSize.width))×\(String(plan.outputSize.height))")
                    .foregroundStyle(UpcelloTheme.Text.primary)
            }
            .font(UpcelloTheme.Typography.monoMetric)
            .monospacedDigit()
            .contentTransition(.numericText())

            dividerDot

            Text("\(plan.totalTiles) \(plan.totalTiles == 1 ? "tile" : "tiles")")
                .font(UpcelloTheme.Typography.caption)
                .foregroundStyle(UpcelloTheme.Text.secondary)
                .monospacedDigit()

            dividerDot

            Text("~\(etaText)")
                .font(UpcelloTheme.Typography.caption)
                .foregroundStyle(UpcelloTheme.Brand.prism)
                .monospacedDigit()

            if !compact {
                if plan.wasDownscaledForOutputCap {
                    badge("8192 px cap", tint: UpcelloTheme.Status.guarded)
                }
                if isRAW {
                    badge("RAW", tint: UpcelloTheme.Brand.lavender)
                }
                if bitDepth >= 16 {
                    badge("16-bit", tint: UpcelloTheme.Brand.glacier)
                }
                if hasGainMap {
                    badge("HDR Gain Map", tint: UpcelloTheme.Brand.gold)
                }
                if let cs = colorSpaceLabel, !cs.isEmpty {
                    badge(cs, tint: UpcelloTheme.Brand.silver)
                }
            }
        }
        .lineLimit(1)
        .fixedSize(horizontal: true, vertical: false)
    }

    private var dividerDot: some View {
        Circle()
            .fill(UpcelloTheme.Text.tertiary.opacity(0.5))
            .frame(width: 3, height: 3)
            .accessibilityHidden(true)
    }

    private func badge(_ text: String, tint: Color) -> some View {
        Text(text)
            .font(.system(size: 10.5, weight: .semibold))
            .foregroundStyle(tint)
            .padding(.horizontal, 7)
            .padding(.vertical, 2.5)
            .background(tint.opacity(0.14), in: RoundedRectangle(cornerRadius: UpcelloTheme.Radius.chip, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: UpcelloTheme.Radius.chip, style: .continuous)
                    .strokeBorder(tint.opacity(0.32), lineWidth: 0.7)
            )
    }

    private static func formatDuration(seconds: Int) -> String {
        if seconds < 60 {
            return "\(seconds)s"
        }
        let m = seconds / 60
        let s = seconds % 60
        return s == 0 ? "\(m)m" : "\(m)m \(s)s"
    }
}
