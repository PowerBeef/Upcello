import SwiftUI
import UpcelloCore
import UpcelloEngine
import UpcelloUI

struct IOSRootView: View {
    let engineStore: EngineStore

    var body: some View {
        ZStack {
            AmbientBackdrop(accent: UpcelloTheme.Brand.prism, intensity: .whisper)

            VStack(spacing: 20) {
                Text("Upcello")
                    .font(.system(.largeTitle, design: .rounded, weight: .semibold))
                    .foregroundStyle(UpcelloTheme.Text.primary)

                Text("\(engineStore.hardwareProfile.deviceName) · \(engineStore.hardwareProfile.physicalMemoryGiB.formatted(.number.precision(.fractionLength(0)))) GiB")
                    .font(.subheadline)
                    .foregroundStyle(UpcelloTheme.Text.secondary)
                    .monospacedDigit()

                if let smoke = engineStore.smokeResult {
                    Text(smoke.succeeded ? "Metal 4.1 W8A8 & W4A16(UE8M0) Ready" : (smoke.errorMessage ?? "Check failed"))
                        .font(.footnote)
                        .foregroundStyle(smoke.succeeded ? UpcelloTheme.Status.healthy : UpcelloTheme.Status.critical)
                }

                Button {
                    Task {
                        await engineStore.runMetal4SmokeCheck(runBenchmarks: false)
                    }
                } label: {
                    Text(engineStore.isRunningSmokeCheck ? "Checking Metal 4.1…" : "Verify Metal 4.1 Engine")
                        .font(.headline)
                        .foregroundStyle(UpcelloTheme.Text.primary)
                        .frame(maxWidth: .infinity)
                        .frame(minHeight: 52)
                        .background(
                            LinearGradient(
                                colors: [UpcelloTheme.Brand.prism.opacity(0.42), UpcelloTheme.Brand.prism.opacity(0.22)],
                                startPoint: .top,
                                endPoint: .bottom
                            ),
                            in: Capsule(style: .continuous)
                        )
                }
                .disabled(engineStore.isRunningSmokeCheck)
                .padding(.horizontal, 24)
            }
            .padding(24)
        }
        .environment(\.upcelloGenerationPerformanceGate, engineStore.isRunningSmokeCheck)
    }
}
