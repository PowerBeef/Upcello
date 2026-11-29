import SwiftUI
#if os(macOS)
import AppKit
#endif

/// Upcello brand emblem matching the sculpted satin "U" AppIcon and `-ello` family identity.
/// On macOS, renders the real bundled `AppIcon` artwork when available, falling back to the
/// cross-platform sculpted vector ribbon mark on iOS and headless test targets.
public struct UpcelloHeaderMark: View {
    private let size: CGFloat

    public init(size: CGFloat = 28) {
        self.size = size
    }

    public var body: some View {
        #if os(macOS)
        if let appIcon = NSImage(named: NSImage.applicationIconName),
           appIcon.size.width >= 32,
           Bundle.main.bundleURL.pathExtension == "app" {
            Image(nsImage: appIcon)
                .resizable()
                .interpolation(.high)
                .antialiased(true)
                .aspectRatio(contentMode: .fit)
                .frame(width: size, height: size)
                .accessibilityHidden(true)
        } else {
            vectorFallbackMark
        }
        #else
        vectorFallbackMark
        #endif
    }

    private var vectorFallbackMark: some View {
        let radius = size * 0.24
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)

        return ZStack {
            LinearGradient(
                colors: [
                    Color(red: 0.180, green: 0.200, blue: 0.243),
                    Color(red: 0.078, green: 0.090, blue: 0.122),
                ],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )

            RadialGradient(
                colors: [UpcelloTheme.Brand.prism.opacity(0.26), Color.clear],
                center: UnitPoint(x: 0.5, y: 0.78),
                startRadius: 0,
                endRadius: size * 0.62
            )

            UpcelloRibbonUShape()
                .stroke(
                    LinearGradient(
                        stops: [
                            .init(color: UpcelloTheme.Text.primary, location: 0.0),
                            .init(color: UpcelloTheme.Brand.prism, location: 0.50),
                            .init(color: UpcelloTheme.Brand.gold, location: 1.0),
                        ],
                        startPoint: .topLeading,
                        endPoint: .topTrailing
                    ),
                    style: StrokeStyle(
                        lineWidth: max(2.2, size * 0.155),
                        lineCap: .round,
                        lineJoin: .round
                    )
                )
                .shadow(color: Color.black.opacity(0.45), radius: size * 0.08, x: 0, y: size * 0.05)

            UpcelloRibbonUShape()
                .stroke(
                    LinearGradient(
                        colors: [Color.white.opacity(0.38), Color.clear, UpcelloTheme.Brand.gold.opacity(0.28)],
                        startPoint: .topLeading,
                        endPoint: .topTrailing
                    ),
                    style: StrokeStyle(
                        lineWidth: max(0.8, size * 0.038),
                        lineCap: .round,
                        lineJoin: .round
                    )
                )
        }
        .frame(width: size, height: size)
        .clipShape(shape)
        .overlay(shape.strokeBorder(UpcelloTheme.Surface.glassOuterStroke, lineWidth: 0.8))
        .accessibilityHidden(true)
    }
}

private struct UpcelloRibbonUShape: Shape {
    func path(in rect: CGRect) -> Path {
        let w = rect.width
        let h = rect.height
        let leftX = rect.minX + w * 0.29
        let rightX = rect.minX + w * 0.71
        let topY = rect.minY + h * 0.24
        let curveStartY = rect.minY + h * 0.57
        let bottomY = rect.minY + h * 0.78

        var p = Path()
        p.move(to: CGPoint(x: leftX, y: topY))
        p.addLine(to: CGPoint(x: leftX, y: curveStartY))
        p.addCurve(
            to: CGPoint(x: rightX, y: curveStartY),
            control1: CGPoint(x: leftX, y: bottomY),
            control2: CGPoint(x: rightX, y: bottomY)
        )
        p.addLine(to: CGPoint(x: rightX, y: topY))
        return p
    }
}
