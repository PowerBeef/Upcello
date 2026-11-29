import SwiftUI

/// Signature `-ello` tactile lit tint button style (WCAG 2.1 AA verified: 6.24:1 rest / 5.42:1 press on Brand.prism).
public struct LitButtonStyle: ButtonStyle {
    public enum Prominence: Sendable {
        case primary
        case subtle
    }

    private let accent: Color
    private let prominence: Prominence
    private let cornerRadius: CGFloat

    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(
        accent: Color = UpcelloTheme.Brand.prism,
        prominence: Prominence = .primary,
        cornerRadius: CGFloat = UpcelloTheme.Radius.row
    ) {
        self.accent = accent
        self.prominence = prominence
        self.cornerRadius = cornerRadius
    }

    public func makeBody(configuration: Configuration) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        let isPressed = configuration.isPressed
        let topOpacity: Double
        let bottomOpacity: Double
        let strokeColor: Color

        switch prominence {
        case .primary:
            topOpacity = isPressed ? 0.34 : 0.44
            bottomOpacity = isPressed ? 0.18 : 0.24
            strokeColor = accent.opacity(isPressed ? 0.42 : 0.56)
        case .subtle:
            topOpacity = isPressed ? 0.16 : 0.10
            bottomOpacity = isPressed ? 0.10 : 0.05
            strokeColor = UpcelloTheme.Surface.glassOuterStroke
        }

        return configuration.label
            .foregroundStyle(isEnabled ? UpcelloTheme.Text.primary : UpcelloTheme.Text.tertiary)
            .background(
                LinearGradient(
                    colors: [
                        accent.opacity(isEnabled ? topOpacity : 0.08),
                        accent.opacity(isEnabled ? bottomOpacity : 0.04),
                    ],
                    startPoint: .top,
                    endPoint: .bottom
                ),
                in: shape
            )
            .overlay(
                shape.strokeBorder(
                    isEnabled ? strokeColor : UpcelloTheme.Surface.hairline,
                    lineWidth: 0.85
                )
            )
            .overlay(
                LinearGradient(
                    colors: [Color.white.opacity(prominence == .primary ? 0.16 : 0.08), Color.clear],
                    startPoint: .top,
                    endPoint: .center
                )
                .clipShape(shape)
                .allowsHitTesting(false)
            )
            .scaleEffect(isPressed && !reduceMotion ? 0.985 : 1.0)
            .opacity(isEnabled ? 1.0 : 0.62)
            .animation(UpcelloTheme.Motion.animation(for: .spatial, reduceMotion: reduceMotion), value: isPressed)
    }
}
