import SwiftUI

public enum UpcelloTheme {
    public enum Surface {
        /// Deep obsidian-indigo primary canvas (#161823) — byte-identical across Vocello & Agello.
        public static let canvas = Color(red: 0.086, green: 0.094, blue: 0.137)
        /// Bottom gradient anchor (#0A0B0E).
        public static let canvasBottom = Color(red: 0.038, green: 0.044, blue: 0.056)
        /// Raised stage & GatedGlass solid-fill fallback (#1C1E26).
        public static let stage = Color(red: 0.110, green: 0.118, blue: 0.149)
        /// Recessed dark well & color-accurate neutral matte darkroom surround (#0D0E12).
        public static let card = Color(red: 0.051, green: 0.055, blue: 0.071)
        /// Toggleable neutral proofing surround (#121214).
        public static let proofingNeutral = Color(red: 0.071, green: 0.071, blue: 0.078)
        /// Grouped list row fill.
        public static let group = Color.white.opacity(0.04)
        /// Warm cream hairline divider (#F7EBD1 @ 8%).
        public static let hairline = Color(red: 0.97, green: 0.92, blue: 0.82).opacity(0.08)
        public static let glassOuterStroke = Color.white.opacity(0.12)
        public static let glassInnerStroke = Color.white.opacity(0.04)
    }

    public enum Text {
        /// Warm ivory primary ink (#F2F0EB — never pure #FFFFFF).
        public static let primary = Color(red: 0.95, green: 0.94, blue: 0.92)
        /// Warm taupe-ivory secondary ink (#C7C2B8).
        public static let secondary = Color(red: 0.78, green: 0.76, blue: 0.72)
        /// Metadata & uppercase eyebrow ink (#9E998C).
        public static let tertiary = Color(red: 0.62, green: 0.60, blue: 0.55)
        /// Cool placeholder ink (#99A1AD, >= 4.5:1 WCAG AA).
        public static let placeholder = Color(red: 0.60, green: 0.63, blue: 0.68)
    }

    public enum Status {
        /// Muted sage green (#8CB38C).
        public static let healthy = Color(red: 0.55, green: 0.70, blue: 0.55)
        /// Muted amber-ochre (#D9B373).
        public static let guarded = Color(red: 0.85, green: 0.70, blue: 0.45)
        /// Muted coral-red (#D98080).
        public static let critical = Color(red: 0.85, green: 0.50, blue: 0.50)
    }

    public enum Brand {
        /// Upcello signature accent: Optical Prism Teal (#7AC4BA, WCAG 6.24:1 on LitTint).
        public static let prism = Color(red: 0.478, green: 0.769, blue: 0.729)
        /// Faithful Creativity (0..2) & optical truth (#8AB0C8).
        public static let glacier = Color(red: 0.541, green: 0.690, blue: 0.784)
        /// Reimagined Creativity (6..8) (#BFAADC).
        public static let lavender = Color(red: 0.749, green: 0.667, blue: 0.863)
        /// Batch Queue, active tile bracket, HDR Gain Map badge (#EDCC8A).
        public static let gold = Color(red: 0.929, green: 0.800, blue: 0.541)
        /// History destination (#BFA0AB).
        public static let rose = Color(red: 0.749, green: 0.627, blue: 0.671)
        /// Settings & neutral chrome (#ADB5C2).
        public static let silver = Color(red: 0.680, green: 0.710, blue: 0.760)

        public static func accent(forCreativity level: Int) -> Color {
            switch level {
            case ...2: glacier
            case 3...5: prism
            default: lavender
            }
        }
    }

    public enum Radius {
        public static let chip: CGFloat = 8
        public static let input: CGFloat = 10
        public static let row: CGFloat = 12
        public static let card: CGFloat = 16
        public static let group: CGFloat = 18
        public static let stage: CGFloat = 22
        public static let dock: CGFloat = 28
    }

    public enum Typography {
        public static let title: Font = .system(size: 17, weight: .semibold, design: .rounded)
        public static let body: Font = .system(size: 15, weight: .regular)
        public static let bodyMedium: Font = .system(size: 15, weight: .medium)
        public static let subhead: Font = .system(size: 13, weight: .regular)
        public static let subheadMedium: Font = .system(size: 13, weight: .medium)
        public static let caption: Font = .system(size: 12, weight: .medium)
        public static let micro: Font = .system(size: 11, weight: .medium)
        public static let monoMetric: Font = .system(size: 12, weight: .medium, design: .monospaced)
    }

    public enum MotionKind: Sendable {
        /// Geometric / layout transitions — disabled when Reduce Motion is active.
        case spatial
        /// Opacity / crossfade transitions — softens to 0.18 s ease-out dissolve under Reduce Motion.
        case dissolve
    }

    public enum Motion {
        /// Critically-damped `-ello` spring (response 0.31, damping 0.84, zero bounce).
        public static let spring: Animation = .spring(response: 0.31, dampingFraction: 0.84)
        public static let quickSpring: Animation = .spring(response: 0.22, dampingFraction: 0.88)
        public static let dissolve: Animation = .easeOut(duration: 0.18)

        public static func animation(for kind: MotionKind, reduceMotion: Bool) -> Animation? {
            if reduceMotion {
                switch kind {
                case .spatial: return nil
                case .dissolve: return dissolve
                }
            }
            switch kind {
            case .spatial: return spring
            case .dissolve: return dissolve
            }
        }
    }
}
