import SwiftUI
import UpcelloUI

/// Shown cleanly when running below Upcello's strict `MTLGPUFamilyApple10` + 12 GB unified memory floor
/// (e.g., older Apple Silicon devices or non-Metal-4 environments). Never crashes or falls back to broken shaders.
struct UnsupportedDeviceView: View {
    let reason: String

    var body: some View {
        ZStack {
            AmbientBackdrop(accent: UpcelloTheme.Brand.silver, intensity: .warm)

            VStack(spacing: 22) {
                UpcelloHeaderMark(size: 56)

                VStack(spacing: 8) {
                    Text("Apple10 GPU Required")
                        .font(.system(.title2, design: .rounded, weight: .semibold))
                        .foregroundStyle(UpcelloTheme.Text.primary)

                    Text(reason)
                        .font(.subheadline)
                        .multilineTextAlignment(.center)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                        .frame(maxWidth: 340)
                }

                VStack(alignment: .leading, spacing: 10) {
                    requirementRow(icon: "iphone", title: "iPhone", detail: "iPhone 17 Pro, iPhone 17 Pro Max, iPhone Air, or newer (12 GB+ RAM)")
                    requirementRow(icon: "ipad", title: "iPad", detail: "iPad Pro (M5) or newer running iPadOS 27.0+")
                    requirementRow(icon: "cpu", title: "Metal 4.1 TensorOps", detail: "Dedicated Apple10+ Neural Accelerators required for on-device 4.0B super-resolution")
                }
                .padding(16)
                .background(UpcelloTheme.Surface.card, in: RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous)
                        .strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.85)
                )
                .frame(maxWidth: 380)
            }
            .padding(28)
        }
    }

    private func requirementRow(icon: String, title: String, detail: String) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: icon)
                .font(.system(size: 16, weight: .medium))
                .foregroundStyle(UpcelloTheme.Brand.prism)
                .frame(width: 24)
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(UpcelloTheme.Text.primary)
                Text(detail)
                    .font(.caption)
                    .foregroundStyle(UpcelloTheme.Text.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}
