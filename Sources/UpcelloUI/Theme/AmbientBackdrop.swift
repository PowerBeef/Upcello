import SwiftUI

public enum AmbientIntensity: Sendable {
    case whisper
    case warm
    case loud

    public var opacity: Double {
        switch self {
        case .whisper: 0.08
        case .warm: 0.11
        case .loud: 0.135
        }
    }
}

/// Signature `-ello` top-edge normal-blended radial wash (WCAG AA verified).
/// Never render behind active photographs — active imagery sits on neutral `UpcelloTheme.Surface.card`.
public struct AmbientBackdrop: View {
    private let accent: Color
    private let intensity: AmbientIntensity

    public init(accent: Color = UpcelloTheme.Brand.prism, intensity: AmbientIntensity = .whisper) {
        self.accent = accent
        self.intensity = intensity
    }

    public var body: some View {
        ZStack {
            LinearGradient(
                colors: [UpcelloTheme.Surface.canvas, UpcelloTheme.Surface.canvasBottom],
                startPoint: .top,
                endPoint: .bottom
            )
            RadialGradient(
                colors: [accent.opacity(intensity.opacity), Color.clear],
                center: UnitPoint(x: 0.5, y: 0.0),
                startRadius: 0,
                endRadius: 520
            )
            .scaleEffect(x: 1.55, y: 0.92, anchor: .top)
        }
        .ignoresSafeArea()
    }
}
