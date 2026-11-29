import SwiftUI

/// Upcello's disciplined 6-step macOS typography ladder (aligned with Vocello & Agello `-ello` family):
///   20 pt: hero
///   17 pt: sheetTitle
///   15 pt: screenTitle
///   13 pt: rowTitle / body / buttonLabel / chipLabel
///   12 pt: rowMeta
///   11 pt: caption / captionEmphasis / badge / counter / eyebrow (+0.88 pt tracking)
public enum UpcelloTypeRole: Sendable {
    case hero
    case sheetTitle
    case screenTitle
    case rowTitle
    case body
    case buttonLabel
    case chipLabel
    case rowMeta
    case caption
    case captionEmphasis
    case badge
    case counter
    case eyebrow
}

public struct UpcelloTextStyle: Sendable {
    public let size: CGFloat
    public let weight: Font.Weight
    public let design: Font.Design
    public let tracking: CGFloat
    public let monospacedDigit: Bool

    public init(
        size: CGFloat,
        weight: Font.Weight = .regular,
        design: Font.Design = .default,
        tracking: CGFloat = 0,
        monospacedDigit: Bool = false
    ) {
        self.size = size
        self.weight = weight
        self.design = design
        self.tracking = tracking
        self.monospacedDigit = monospacedDigit
    }
}

public enum UpcelloType {
    public static func style(_ role: UpcelloTypeRole) -> UpcelloTextStyle {
        switch role {
        case .hero:
            UpcelloTextStyle(size: 20, weight: .semibold, design: .rounded, tracking: -0.20)
        case .sheetTitle:
            UpcelloTextStyle(size: 17, weight: .semibold, design: .rounded)
        case .screenTitle:
            UpcelloTextStyle(size: 15, weight: .semibold, design: .rounded)
        case .rowTitle:
            UpcelloTextStyle(size: 13, weight: .semibold)
        case .body:
            UpcelloTextStyle(size: 13, weight: .regular)
        case .buttonLabel:
            UpcelloTextStyle(size: 13, weight: .semibold, tracking: -0.12)
        case .chipLabel:
            UpcelloTextStyle(size: 13, weight: .semibold)
        case .rowMeta:
            UpcelloTextStyle(size: 12, weight: .regular)
        case .caption:
            UpcelloTextStyle(size: 11, weight: .regular)
        case .captionEmphasis:
            UpcelloTextStyle(size: 11, weight: .medium)
        case .badge:
            UpcelloTextStyle(size: 11, weight: .semibold)
        case .counter:
            UpcelloTextStyle(size: 11, weight: .medium, monospacedDigit: true)
        case .eyebrow:
            UpcelloTextStyle(size: 11, weight: .semibold, tracking: 0.88)
        }
    }

    public static func font(_ role: UpcelloTypeRole) -> Font {
        let s = style(role)
        let base = Font.system(size: s.size, weight: s.weight, design: s.design)
        return s.monospacedDigit ? base.monospacedDigit() : base
    }
}

private struct UpcelloTypeModifier: ViewModifier {
    let role: UpcelloTypeRole

    func body(content: Content) -> some View {
        let s = UpcelloType.style(role)
        if s.tracking == 0 {
            content.font(UpcelloType.font(role))
        } else {
            content.font(UpcelloType.font(role)).tracking(s.tracking)
        }
    }
}

public extension View {
    func upcelloType(_ role: UpcelloTypeRole) -> some View {
        modifier(UpcelloTypeModifier(role: role))
    }
}
