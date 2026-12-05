import SwiftUI
import UpcelloEngine

/// Tactile 9-stop Creativity detent dial (`0` Faithful .. `4` Balanced .. `8` Reimagined)
/// mapped directly to Kandinsky-ImageSR-2.0's 26 pre-baked timesteps.
public struct CreativityDetentDial: View {
    @Binding private var creativity: CreativityLevel
    private let isDisabled: Bool
    private let showKeyboardHint: Bool

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(
        creativity: Binding<CreativityLevel>,
        isDisabled: Bool = false,
        showKeyboardHint: Bool = false
    ) {
        self._creativity = creativity
        self.isDisabled = isDisabled
        self.showKeyboardHint = showKeyboardHint
    }

    public var body: some View {
        let level = creativity.rawValue
        let activeAccent = UpcelloTheme.Brand.accent(forCreativity: level)

        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                Text("Creativity")
                    .font(UpcelloTheme.Typography.caption)
                    .foregroundStyle(UpcelloTheme.Text.secondary)

                Text("\(level) · \(creativity.semanticLabel)")
                    .font(.system(size: 12, weight: .semibold, design: .rounded))
                    .foregroundStyle(activeAccent)
                    .monospacedDigit()
                    .contentTransition(.numericText())

                Spacer(minLength: 8)

                #if os(macOS)
                if showKeyboardHint {
                    Text("[ / ]")
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(UpcelloTheme.Text.tertiary)
                }
                #endif
            }

            GeometryReader { geo in
                let width = max(1, geo.size.width)
                let inset: CGFloat = 10
                let usable = max(1, width - inset * 2)
                let fraction = CGFloat(level) / 8.0
                let thumbX = inset + usable * fraction

                ZStack(alignment: .leading) {
                    // Track rail
                    Capsule(style: .continuous)
                        .fill(UpcelloTheme.Surface.card)
                        .frame(height: 6)
                        .overlay(
                            Capsule(style: .continuous)
                                .strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.7)
                        )

                    // Active fill from 0 to current stop
                    Capsule(style: .continuous)
                        .fill(
                            LinearGradient(
                                colors: [UpcelloTheme.Brand.glacier.opacity(0.6), activeAccent],
                                startPoint: .leading,
                                endPoint: .trailing
                            )
                        )
                        .frame(width: max(6, thumbX - inset + 3), height: 6)
                        .offset(x: inset - 3)

                    // 9 tactile detent ticks (stronger anchors at 0, 4, 8)
                    ForEach(0...8, id: \.self) { stop in
                        let sx = inset + usable * (CGFloat(stop) / 8.0)
                        let isAnchor = (stop == 0 || stop == 4 || stop == 8)
                        let isCurrent = (stop == level)
                        RoundedRectangle(cornerRadius: 1, style: .continuous)
                            .fill(
                                isCurrent
                                    ? UpcelloTheme.Text.primary
                                    : (isAnchor ? UpcelloTheme.Text.secondary.opacity(0.55) : UpcelloTheme.Text.tertiary.opacity(0.35))
                            )
                            .frame(width: isAnchor ? 2 : 1.5, height: isAnchor ? 13 : 8)
                            .position(x: sx, y: geo.size.height / 2)
                    }

                    // Thumb reticle
                    Circle()
                        .fill(UpcelloTheme.Surface.stage)
                        #if os(iOS)
                        .frame(width: 20, height: 20)
                        #else
                        .frame(width: 16, height: 16)
                        #endif
                        .overlay(
                            Circle()
                                .strokeBorder(activeAccent, lineWidth: 2.0)
                        )
                        .shadow(color: Color.black.opacity(0.45), radius: 3, x: 0, y: 1.5)
                        .position(x: thumbX, y: geo.size.height / 2)
                        .animation(UpcelloTheme.Motion.animation(for: .spatial, reduceMotion: reduceMotion), value: level)
                }
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { value in
                            guard !isDisabled else { return }
                            let clamped = min(max(value.location.x - inset, 0), usable)
                            let rawStop = Int((clamped / usable * 8.0).rounded())
                            if let next = CreativityLevel(rawValue: rawStop), next != creativity {
                                creativity = next
                                Self.triggerDetent(isAnchor: rawStop == 0 || rawStop == 4 || rawStop == 8)
                            }
                        }
                )
            }
            #if os(iOS)
            .frame(height: 34)
            #else
            .frame(height: 22)
            #endif
        }
        .opacity(isDisabled ? 0.55 : 1.0)
        #if os(macOS)
        .help(showKeyboardHint ? "Creativity: 0 Faithful to 8 Reimagined ([ and ] keys)" : "Creativity: 0 Faithful to 8 Reimagined")
        #endif
        .accessibilityElement(children: .ignore)
        .accessibilityIdentifier("creativity_dial")
        .accessibilityLabel("Creativity")
        .accessibilityValue("\(level), \(creativity.semanticLabel)")
        .accessibilityAdjustableAction { direction in
            guard !isDisabled else { return }
            switch direction {
            case .increment:
                if let next = CreativityLevel(rawValue: min(8, creativity.rawValue + 1)) {
                    creativity = next
                }
            case .decrement:
                if let prev = CreativityLevel(rawValue: max(0, creativity.rawValue - 1)) {
                    creativity = prev
                }
            @unknown default:
                break
            }
        }
    }

    private static func triggerDetent(isAnchor: Bool) {
        #if os(macOS)
        NSHapticFeedbackManager.defaultPerformer.perform(
            isAnchor ? .levelChange : .alignment,
            performanceTime: .default
        )
        #elseif os(iOS)
        let gen = UIImpactFeedbackGenerator(style: isAnchor ? .medium : .light)
        gen.impactOccurred()
        #endif
    }
}
