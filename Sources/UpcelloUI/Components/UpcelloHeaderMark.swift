import SwiftUI
#if os(macOS)
import AppKit
#endif

/// Upcello brand emblem matching the sculpted 3D satin "U" AppIcon and `-ello` family identity.
/// Renders the bundled macOS `AppIcon` when running inside the app bundle, and falls back to the
/// matching thick cylindrical satin "U" squircle on iOS and headless test targets.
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
            sculptedVectorSquircle
        }
        #else
        sculptedVectorSquircle
        #endif
    }

    private var sculptedVectorSquircle: some View {
        let radius = size * 0.225
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        let strokeW = max(3.0, size * 0.19)

        return ZStack {
            LinearGradient(
                colors: [
                    Color(red: 0.182, green: 0.202, blue: 0.246),
                    Color(red: 0.068, green: 0.078, blue: 0.106),
                ],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )

            RadialGradient(
                colors: [UpcelloTheme.Brand.prism.opacity(0.24), Color.clear],
                center: UnitPoint(x: 0.5, y: 0.72),
                startRadius: 0,
                endRadius: size * 0.58
            )

            // Main sculpted satin cylindrical U (Warm Ivory -> Prism Teal -> Champagne Gold)
            UpcelloSculptedUShape()
                .stroke(
                    AngularGradient(
                        stops: [
                            .init(color: UpcelloTheme.Brand.gold, location: 0.00),
                            .init(color: UpcelloTheme.Brand.prism, location: 0.25),
                            .init(color: UpcelloTheme.Text.primary, location: 0.52),
                            .init(color: UpcelloTheme.Text.primary, location: 0.72),
                            .init(color: UpcelloTheme.Brand.gold, location: 1.00),
                        ],
                        center: UnitPoint(x: 0.5, y: 0.42)
                    ),
                    style: StrokeStyle(lineWidth: strokeW, lineCap: .round, lineJoin: .round)
                )
                .shadow(color: Color.black.opacity(0.48), radius: size * 0.06, x: size * 0.01, y: size * 0.035)

            // Top-left porcelain studio specular sheen along cylindrical crest
            UpcelloSculptedUShape()
                .stroke(
                    LinearGradient(
                        colors: [Color.white.opacity(0.42), Color.white.opacity(0.10), Color.clear],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    ),
                    style: StrokeStyle(lineWidth: max(1.0, strokeW * 0.34), lineCap: .round, lineJoin: .round)
                )
                .offset(x: -size * 0.016, y: -size * 0.016)
                .mask(
                    UpcelloSculptedUShape()
                        .stroke(style: StrokeStyle(lineWidth: strokeW, lineCap: .round, lineJoin: .round))
                )
        }
        .frame(width: size, height: size)
        .clipShape(shape)
        .overlay(shape.strokeBorder(UpcelloTheme.Surface.glassOuterStroke, lineWidth: 0.8))
        .accessibilityHidden(true)
    }
}

private struct UpcelloSculptedUShape: Shape {
    func path(in rect: CGRect) -> Path {
        let w = rect.width
        let h = rect.height
        let cx = rect.midX
        let halfW = w * 0.225
        let topY = rect.minY + h * 0.29
        let arcCenterY = rect.minY + h * 0.535

        var p = Path()
        p.move(to: CGPoint(x: cx - halfW, y: topY))
        p.addLine(to: CGPoint(x: cx - halfW, y: arcCenterY))
        p.addArc(
            center: CGPoint(x: cx, y: arcCenterY),
            radius: halfW,
            startAngle: .degrees(180),
            endAngle: .degrees(0),
            clockwise: true
        )
        p.addLine(to: CGPoint(x: cx + halfW, y: topY))
        return p
    }
}
