import SwiftUI

private struct GenerationPerformanceGateKey: EnvironmentKey {
    static let defaultValue = false
}

public extension EnvironmentValues {
    /// True while Metal 4.1 inference is actively executing tiles.
    /// `GatedGlass` drops Liquid Glass compositor work without branching the view tree.
    var upcelloGenerationPerformanceGate: Bool {
        get { self[GenerationPerformanceGateKey.self] }
        set { self[GenerationPerformanceGateKey.self] = newValue }
    }
}

public struct GatedGlassModifier: ViewModifier {
    @Environment(\.upcelloGenerationPerformanceGate) private var isInferenceGated
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency

    private let cornerRadius: CGFloat
    private let gatedFill: Color

    public init(cornerRadius: CGFloat = UpcelloTheme.Radius.card, gatedFill: Color = UpcelloTheme.Surface.stage) {
        self.cornerRadius = cornerRadius
        self.gatedFill = gatedFill
    }

    public func body(content: Content) -> some View {
        let shouldGate = isInferenceGated || reduceTransparency
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        content
            .background(shouldGate ? gatedFill : Color.clear, in: shape)
            .glassEffect(shouldGate ? .identity : .regular, in: shape)
            .overlay(
                shape
                    .strokeBorder(UpcelloTheme.Surface.glassOuterStroke, lineWidth: 0.8)
            )
    }
}

public extension View {
    func upcelloGatedGlass(
        cornerRadius: CGFloat = UpcelloTheme.Radius.card,
        gatedFill: Color = UpcelloTheme.Surface.stage
    ) -> some View {
        modifier(GatedGlassModifier(cornerRadius: cornerRadius, gatedFill: gatedFill))
    }
}
