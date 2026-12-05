import SwiftUI
import UpcelloPolicies

/// Pre-flight resolution, tile grid count, and color/HDR metadata ribbon.
public struct PreFlightRibbon: View {
    public let inputWidth: Int
    public let inputHeight: Int
    public let plan: TileGridPlan
    public let bitDepth: Int
    public let hasGainMap: Bool
    public let colorSpaceLabel: String?
    public let isRAW: Bool
    public let compact: Bool

    public init(
        inputWidth: Int,
        inputHeight: Int,
        plan: TileGridPlan,
        bitDepth: Int = 8,
        hasGainMap: Bool = false,
        colorSpaceLabel: String? = nil,
        isRAW: Bool = false,
        compact: Bool = false
    ) {
        self.inputWidth = inputWidth
        self.inputHeight = inputHeight
        self.plan = plan
        self.bitDepth = bitDepth
        self.hasGainMap = hasGainMap
        self.colorSpaceLabel = colorSpaceLabel
        self.isRAW = isRAW
        self.compact = compact
    }

    public var body: some View {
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
}
