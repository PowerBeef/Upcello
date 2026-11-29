import SwiftUI

/// Quiet flat grouped surface for Settings (Vocello `-ello` convention: zero heavy glass clutter in Settings).
public struct UpcelloSettingsGroup<Content: View>: View {
    private let accent: Color?
    private let content: Content

    public init(accent: Color? = nil, @ViewBuilder content: () -> Content) {
        self.accent = accent
        self.content = content()
    }

    public var body: some View {
        let shape = RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous)
        VStack(alignment: .leading, spacing: 0) {
            content
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(accent?.opacity(0.06) ?? Color.white.opacity(0.035), in: shape)
        .overlay {
            shape.strokeBorder(
                accent?.opacity(0.22) ?? UpcelloTheme.Surface.hairline,
                lineWidth: 0.8
            )
        }
    }
}

/// Labeled section container with tracked uppercase eyebrow heading (matching Vocello's `MacSettingsSection`).
public struct UpcelloSettingsSection<Content: View>: View {
    private let title: String?
    private let accent: Color?
    private let content: Content

    public init(title: String? = nil, accent: Color? = nil, @ViewBuilder content: () -> Content) {
        self.title = title
        self.accent = accent
        self.content = content()
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if let title, !title.isEmpty {
                Text(title)
                    .textCase(.uppercase)
                    .upcelloType(.eyebrow)
                    .foregroundStyle(UpcelloTheme.Text.secondary)
                    .accessibilityAddTraits(.isHeader)
                    .padding(.leading, 4)
                    .padding(.bottom, 8)
            }
            UpcelloSettingsGroup(accent: accent) {
                content
            }
        }
    }
}

/// Indented warm hairline aligned with row titles past the 30 pt icon column.
public struct UpcelloSettingsDivider: View {
    public init() {}

    public var body: some View {
        Rectangle()
            .fill(UpcelloTheme.Surface.hairline)
            .frame(height: 0.75)
            .padding(.leading, 14 + 30 + 12)
    }
}

public struct UpcelloSettingsIcon: View {
    private let symbol: String
    private let tint: Color

    public init(symbol: String, tint: Color = UpcelloTheme.Brand.silver) {
        self.symbol = symbol
        self.tint = tint
    }

    public var body: some View {
        Image(systemName: symbol)
            .font(.system(size: 14, weight: .medium))
            .foregroundStyle(tint)
            .frame(width: 30, height: 30)
            .background(tint.opacity(0.10), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            .accessibilityHidden(true)
    }
}

/// Category navigation row for the Settings overview (title + live summary subtitle below, trailing chevron).
public struct UpcelloSettingsNavigationRow: View {
    private let symbol: String
    private let title: String
    private let subtitle: String
    private let tint: Color
    private let badgeText: String?
    private let badgeTint: Color

    @State private var isHovering = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(
        symbol: String,
        title: String,
        subtitle: String,
        tint: Color = UpcelloTheme.Brand.silver,
        badgeText: String? = nil,
        badgeTint: Color = UpcelloTheme.Brand.prism
    ) {
        self.symbol = symbol
        self.title = title
        self.subtitle = subtitle
        self.tint = tint
        self.badgeText = badgeText
        self.badgeTint = badgeTint
    }

    public var body: some View {
        HStack(alignment: .center, spacing: 12) {
            UpcelloSettingsIcon(symbol: symbol, tint: tint)

            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 8) {
                    Text(title)
                        .upcelloType(.rowTitle)
                        .foregroundStyle(UpcelloTheme.Text.primary)
                        .lineLimit(1)
                    if let badgeText, !badgeText.isEmpty {
                        Text(badgeText)
                            .upcelloType(.badge)
                            .foregroundStyle(badgeTint)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                            .background(badgeTint.opacity(0.14), in: Capsule(style: .continuous))
                            .lineLimit(1)
                    }
                }
                Text(subtitle)
                    .upcelloType(.rowMeta)
                    .foregroundStyle(UpcelloTheme.Text.secondary)
                    .lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            Image(systemName: "chevron.right")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(UpcelloTheme.Text.tertiary)
                .accessibilityHidden(true)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .frame(maxWidth: .infinity, minHeight: 54, alignment: .leading)
        .background(isHovering ? Color.white.opacity(0.03) : Color.clear)
        .contentShape(Rectangle())
        .onHover { hovering in
            withAnimation(UpcelloTheme.Motion.animation(for: .dissolve, reduceMotion: reduceMotion)) {
                isHovering = hovering
            }
        }
    }
}

/// Standard two-column Settings row: icon + title/detail on leading edge, controls on trailing edge.
public struct UpcelloSettingsRow<Detail: View, Trailing: View>: View {
    private let symbol: String
    private let title: String
    private let tint: Color
    private let detail: Detail
    private let trailing: Trailing

    public init(
        symbol: String,
        title: String,
        tint: Color = UpcelloTheme.Brand.silver,
        @ViewBuilder detail: () -> Detail,
        @ViewBuilder trailing: () -> Trailing
    ) {
        self.symbol = symbol
        self.title = title
        self.tint = tint
        self.detail = detail()
        self.trailing = trailing()
    }

    public var body: some View {
        HStack(alignment: .center, spacing: 14) {
            HStack(alignment: .top, spacing: 12) {
                UpcelloSettingsIcon(symbol: symbol, tint: tint)

                VStack(alignment: .leading, spacing: 3) {
                    Text(title)
                        .upcelloType(.rowTitle)
                        .foregroundStyle(UpcelloTheme.Text.primary)
                        .fixedSize(horizontal: false, vertical: true)
                    detail
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            HStack(spacing: 8) {
                trailing
            }
            .fixedSize(horizontal: true, vertical: false)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .frame(minHeight: 52)
    }
}

public struct UpcelloSettingsToggleRow: View {
    private let symbol: String
    private let title: String
    private let subtitle: String
    private let tint: Color
    private let accessibilityIdentifier: String
    @Binding private var isOn: Bool

    public init(
        symbol: String,
        title: String,
        subtitle: String,
        tint: Color = UpcelloTheme.Brand.prism,
        accessibilityIdentifier: String,
        isOn: Binding<Bool>
    ) {
        self.symbol = symbol
        self.title = title
        self.subtitle = subtitle
        self.tint = tint
        self.accessibilityIdentifier = accessibilityIdentifier
        self._isOn = isOn
    }

    public var body: some View {
        UpcelloSettingsRow(symbol: symbol, title: title, tint: tint) {
            Text(subtitle)
                .upcelloType(.rowMeta)
                .foregroundStyle(UpcelloTheme.Text.secondary)
                .fixedSize(horizontal: false, vertical: true)
        } trailing: {
            Toggle(title, isOn: $isOn)
                .toggleStyle(.switch)
                .labelsHidden()
                .tint(tint)
                .accessibilityIdentifier(accessibilityIdentifier)
                .accessibilityLabel(title)
        }
    }
}

public enum UpcelloSettingsActionProminence: Sendable {
    case primary
    case secondary
    case destructive
}

/// Capsule settings action button with crisp hover brightness lift and optional fixed width for row alignment.
public struct UpcelloSettingsActionButtonStyle: ButtonStyle {
    private let tint: Color
    private let prominence: UpcelloSettingsActionProminence
    private let width: CGFloat?

    public init(
        tint: Color = UpcelloTheme.Brand.prism,
        prominence: UpcelloSettingsActionProminence = .secondary,
        width: CGFloat? = nil
    ) {
        self.tint = tint
        self.prominence = prominence
        self.width = width
    }

    public func makeBody(configuration: Configuration) -> some View {
        UpcelloSettingsActionButtonBody(
            configuration: configuration,
            tint: tint,
            prominence: prominence,
            width: width
        )
    }
}

private struct UpcelloSettingsActionButtonBody: View {
    let configuration: ButtonStyleConfiguration
    let tint: Color
    let prominence: UpcelloSettingsActionProminence
    let width: CGFloat?

    @State private var isHovering = false
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        configuration.label
            .upcelloType(.badge)
            .lineLimit(1)
            .foregroundStyle(foregroundColor)
            .padding(.horizontal, 12)
            .frame(width: width, height: 28)
            .frame(minWidth: 68)
            .background(backgroundColor, in: Capsule(style: .continuous))
            .overlay(Capsule(style: .continuous).strokeBorder(strokeColor, lineWidth: 0.8))
            .contentShape(Capsule(style: .continuous))
            .brightness(isHovering && isEnabled ? 0.08 : 0)
            .opacity(isEnabled ? (configuration.isPressed ? 0.82 : 1.0) : 0.48)
            .onHover { hovering in
                withAnimation(UpcelloTheme.Motion.animation(for: .dissolve, reduceMotion: reduceMotion)) {
                    isHovering = hovering
                }
            }
    }

    private var foregroundColor: Color {
        switch prominence {
        case .primary: UpcelloTheme.Surface.card
        case .secondary: tint
        case .destructive: UpcelloTheme.Status.critical
        }
    }

    private var backgroundColor: Color {
        switch prominence {
        case .primary: tint.opacity(configuration.isPressed ? 0.78 : 0.94)
        case .secondary, .destructive: Color.white.opacity(0.05)
        }
    }

    private var strokeColor: Color {
        let opacity = configuration.isPressed ? 0.70 : 0.42
        switch prominence {
        case .primary: return Color.white.opacity(configuration.isPressed ? 0.14 : 0.22)
        case .secondary: return tint.opacity(opacity)
        case .destructive: return UpcelloTheme.Status.critical.opacity(opacity)
        }
    }
}

/// Fixed-geometry 6 pt transfer bar with implicit animations disabled for smooth, low-CPU rapid download updates.
public struct UpcelloTransferProgressBar: View {
    private let fraction: Double
    private let tint: Color
    private let accessibilityLabel: String
    private let accessibilityIdentifier: String

    public init(
        fraction: Double,
        tint: Color = UpcelloTheme.Brand.prism,
        accessibilityLabel: String = "Transfer Progress",
        accessibilityIdentifier: String = "transfer_progressBar"
    ) {
        self.fraction = fraction
        self.tint = tint
        self.accessibilityLabel = accessibilityLabel
        self.accessibilityIdentifier = accessibilityIdentifier
    }

    public var body: some View {
        let clamped = min(max(fraction, 0), 1)
        GeometryReader { proxy in
            ZStack(alignment: .leading) {
                Capsule(style: .continuous)
                    .fill(Color.white.opacity(0.07))
                Capsule(style: .continuous)
                    .fill(tint)
                    .frame(width: clamped > 0 ? max(6, proxy.size.width * clamped) : 0)
            }
        }
        .frame(height: 6)
        .transaction { tx in
            tx.animation = nil
            tx.disablesAnimations = true
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(accessibilityLabel)
        .accessibilityValue("\(Int((clamped * 100).rounded()))%")
        .accessibilityIdentifier(accessibilityIdentifier)
    }
}
