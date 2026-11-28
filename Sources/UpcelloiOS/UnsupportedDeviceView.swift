import SwiftUI
import UpcelloUI

struct UnsupportedDeviceView: View {
    let reason: String

    var body: some View {
        ZStack {
            AmbientBackdrop(accent: UpcelloTheme.Brand.silver, intensity: .whisper)

            VStack(spacing: 16) {
                Image(systemName: "cpu")
                    .font(.system(size: 40, weight: .light))
                    .foregroundStyle(UpcelloTheme.Brand.prism)

                Text("Unsupported Device")
                    .font(.system(.title2, design: .rounded, weight: .semibold))
                    .foregroundStyle(UpcelloTheme.Text.primary)

                Text(reason)
                    .font(.body)
                    .multilineTextAlignment(.center)
                    .foregroundStyle(UpcelloTheme.Text.secondary)
                    .frame(maxWidth: 340)
            }
            .padding(32)
        }
    }
}
