import UIKit

/// Taptic Engine feedback coordinator calibrated to Upcello's tactile darkroom interactions.
@MainActor
enum IOSHaptics {
    static func selection() {
        let generator = UISelectionFeedbackGenerator()
        generator.selectionChanged()
    }

    static func detent(isAnchor: Bool) {
        let generator = UIImpactFeedbackGenerator(style: isAnchor ? .medium : .light)
        generator.impactOccurred(intensity: isAnchor ? 0.9 : 0.65)
    }

    static func wipeSnap() {
        let generator = UIImpactFeedbackGenerator(style: .rigid)
        generator.impactOccurred(intensity: 0.72)
    }

    static func tileMilestone() {
        let generator = UIImpactFeedbackGenerator(style: .soft)
        generator.impactOccurred(intensity: 0.55)
    }

    static func success() {
        let generator = UINotificationFeedbackGenerator()
        generator.notificationOccurred(.success)
    }

    static func warning() {
        let generator = UINotificationFeedbackGenerator()
        generator.notificationOccurred(.warning)
    }

    static func error() {
        let generator = UINotificationFeedbackGenerator()
        generator.notificationOccurred(.error)
    }
}
