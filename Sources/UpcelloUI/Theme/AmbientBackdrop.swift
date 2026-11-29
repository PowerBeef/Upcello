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

private struct UpcelloWindowSizeKey: EnvironmentKey {
    static let defaultValue: CGSize? = nil
}

public extension EnvironmentValues {
    /// Full macOS window dimensions, injected at `MacRootView` so `UpcelloModeBackdrop` can paint
    /// one unbroken top-edge radial wash seamlessly across Sidebar and Detail columns.
    var upcelloWindowSize: CGSize? {
        get { self[UpcelloWindowSizeKey.self] }
        set { self[UpcelloWindowSizeKey.self] = newValue }
    }
}

public enum UpcelloBackdropColumn: Sendable {
    case fullWindow
    case sidebar
    case detail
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

/// Window-coordinated `-ello` backdrop (adapted from Vocello's `MacModeBackdrop`):
/// Both Sidebar and Detail render a slice of the exact same full-window wash inside `.compositingGroup()`,
/// eliminating split-view gradient seams while staying 100% GPU-light.
public struct UpcelloModeBackdrop: View {
    private let accent: Color
    private let intensity: AmbientIntensity
    private let column: UpcelloBackdropColumn

    @Environment(\.upcelloWindowSize) private var windowSize

    public init(
        accent: Color = UpcelloTheme.Brand.prism,
        intensity: AmbientIntensity = .whisper,
        column: UpcelloBackdropColumn = .fullWindow
    ) {
        self.accent = accent
        self.intensity = intensity
        self.column = column
    }

    public var body: some View {
        GeometryReader { proxy in
            let fullWidth = max(proxy.size.width, windowSize?.width ?? proxy.size.width)
            let fullHeight = max(proxy.size.height, windowSize?.height ?? proxy.size.height)
            let xOffset: CGFloat = {
                switch column {
                case .fullWindow, .sidebar:
                    return 0
                case .detail:
                    return -(fullWidth - proxy.size.width)
                }
            }()

            ZStack {
                LinearGradient(
                    colors: [UpcelloTheme.Surface.canvas, UpcelloTheme.Surface.canvasBottom],
                    startPoint: .top,
                    endPoint: .bottom
                )

                RadialGradient(
                    colors: [
                        accent.opacity(intensity.opacity),
                        accent.opacity(intensity.opacity * 0.34),
                        Color.clear
                    ],
                    center: UnitPoint(x: 0.54, y: 0.0),
                    startRadius: 0,
                    endRadius: max(460, fullWidth * 0.52)
                )
                .scaleEffect(x: 1.45, y: 0.88, anchor: .top)
            }
            .compositingGroup()
            .frame(width: fullWidth, height: fullHeight, alignment: .topLeading)
            .offset(x: xOffset, y: 0)
            .clipped()
        }
        .ignoresSafeArea()
        .allowsHitTesting(false)
    }
}
