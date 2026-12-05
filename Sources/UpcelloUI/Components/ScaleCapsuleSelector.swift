import SwiftUI
import UpcelloEngine

/// Sliding matched-geometry scale selector (`1× Enhance`, `2×`, `4×`).
public struct ScaleCapsuleSelector: View {
    @Binding private var selection: UpscaleFactor
    private let isDisabled: Bool

    @Namespace private var capsuleNamespace
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(selection: Binding<UpscaleFactor>, isDisabled: Bool = false) {
        self._selection = selection
        self.isDisabled = isDisabled
    }

    public var body: some View {
        HStack(spacing: 2) {
            ForEach(UpscaleFactor.allCases, id: \.self) { factor in
                let isSelected = (selection == factor)
                let tint = UpcelloTheme.Brand.prism

                Button {
                    guard selection != factor else { return }
                    withAnimation(UpcelloTheme.Motion.animation(for: .spatial, reduceMotion: reduceMotion)) {
                        selection = factor
                    }
                    Self.triggerDetent()
                } label: {
                    HStack(spacing: 4) {
                        Text("\(factor.rawValue)×")
                            .font(.system(size: 13, weight: .semibold, design: .rounded))
                            .monospacedDigit()
                        if let subtitle = Self.shortLabel(for: factor) {
                            Text(subtitle)
                                .font(.system(size: 11, weight: .medium))
                                .foregroundStyle(isSelected ? UpcelloTheme.Text.primary.opacity(0.88) : UpcelloTheme.Text.tertiary)
                        }
                    }
                    .foregroundStyle(isSelected ? UpcelloTheme.Text.primary : UpcelloTheme.Text.secondary)
                    .lineLimit(1)
                    .fixedSize(horizontal: true, vertical: false)
                    #if os(iOS)
                    .padding(.horizontal, factor == .x1 ? 12 : 14)
                    .padding(.vertical, 8)
                    #else
                    .padding(.horizontal, factor == .x1 ? 11 : 13)
                    .padding(.vertical, 6)
                    #endif
                    .background {
                        if isSelected {
                            Capsule(style: .continuous)
                                .fill(tint.opacity(0.24))
                                .overlay(
                                    Capsule(style: .continuous)
                                        .strokeBorder(tint.opacity(0.55), lineWidth: 0.85)
                                )
                                .matchedGeometryEffect(id: "scale-pill", in: capsuleNamespace)
                        }
                    }
                    .contentShape(Capsule(style: .continuous))
                }
                .buttonStyle(.plain)
                .disabled(isDisabled)
                .accessibilityIdentifier("scale_option_\(factor.rawValue)x")
                .accessibilityLabel(Self.accessibilityLabel(for: factor))
                .accessibilityAddTraits(isSelected ? [.isSelected] : [])
            }
        }
        .padding(3)
        .fixedSize(horizontal: true, vertical: false)
        .background(UpcelloTheme.Surface.card, in: Capsule(style: .continuous))
        .overlay(Capsule(style: .continuous).strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.8))
    }

    private static func shortLabel(for factor: UpscaleFactor) -> String? {
        switch factor {
        case .x1: "Enhance"
        case .x2, .x4: nil
        }
    }

    private static func accessibilityLabel(for factor: UpscaleFactor) -> String {
        switch factor {
        case .x1: "Scale 1x Enhance"
        case .x2: "Scale 2x Upscale"
        case .x4: "Scale 4x Upscale"
        }
    }

    private static func triggerDetent() {
        #if os(macOS)
        NSHapticFeedbackManager.defaultPerformer.perform(.alignment, performanceTime: .default)
        #elseif os(iOS)
        let gen = UIImpactFeedbackGenerator(style: .light)
        gen.impactOccurred()
        #endif
    }
}
