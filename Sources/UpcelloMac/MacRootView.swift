import SwiftUI
import UpcelloCore
import UpcelloEngine
import UpcelloPolicies
import UpcelloUI

struct MacRootView: View {
    let engineStore: EngineStore

    var body: some View {
        ZStack {
            AmbientBackdrop(accent: UpcelloTheme.Brand.prism, intensity: .whisper)

            VStack(spacing: 24) {
                VStack(spacing: 8) {
                    Text("Upcello")
                        .font(.system(.largeTitle, design: .rounded, weight: .semibold))
                        .foregroundStyle(UpcelloTheme.Text.primary)
                    Text("Private AI super-resolution on Apple Silicon · Metal 4.1")
                        .font(.system(size: 15))
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                }

                VStack(alignment: .leading, spacing: 12) {
                    HStack {
                        Text("HARDWARE PROFILE")
                            .font(.system(size: 11, weight: .semibold))
                            .tracking(0.88)
                            .foregroundStyle(UpcelloTheme.Text.tertiary)
                        Spacer()
                        Text(engineStore.eligibility.isSupported ? "Apple10+ Ready" : "Unsupported")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(
                                engineStore.eligibility.isSupported
                                    ? UpcelloTheme.Status.healthy
                                    : UpcelloTheme.Status.critical
                            )
                    }

                    Text("\(engineStore.hardwareProfile.deviceName) · \(engineStore.hardwareProfile.physicalMemoryGiB.formatted(.number.precision(.fractionLength(0)))) GiB")
                        .font(.system(size: 15, weight: .medium))
                        .foregroundStyle(UpcelloTheme.Text.primary)
                        .monospacedDigit()

                    if let smoke = engineStore.smokeResult {
                        Divider().overlay(UpcelloTheme.Surface.hairline)
                        Text(smoke.succeeded ? "Metal 4.1 W8A8 & W4A16(UE8M0) verified bit-exact." : (smoke.errorMessage ?? "Smoke check failed."))
                            .font(.system(size: 13))
                            .foregroundStyle(smoke.succeeded ? UpcelloTheme.Status.healthy : UpcelloTheme.Status.critical)
                        if smoke.w8a8BenchTOPS > 0 {
                            let w8Tops = smoke.w8a8BenchTOPS.formatted(.number.precision(.fractionLength(2)))
                            let w8Ms = smoke.w8a8GpuMilliseconds.formatted(.number.precision(.fractionLength(2)))
                            let w4Tflops = smoke.w4a16BenchTFLOPS.formatted(.number.precision(.fractionLength(2)))
                            let w4Ms = smoke.w4a16GpuMilliseconds.formatted(.number.precision(.fractionLength(2)))
                            Text("DiT 4096×2560×2560 · W8A8: \(w8Tops) TOPS (\(w8Ms) ms) · W4A16: \(w4Tflops) TFLOPS (\(w4Ms) ms)")
                                .font(.system(size: 12))
                                .foregroundStyle(UpcelloTheme.Text.secondary)
                                .monospacedDigit()
                        }
                    }

                    if let err = engineStore.lastErrorMessage {
                        Text(err)
                            .font(.system(size: 12))
                            .foregroundStyle(UpcelloTheme.Status.critical)
                    }
                }
                .padding(20)
                .frame(maxWidth: 560, alignment: .leading)
                .upcelloGatedGlass(cornerRadius: UpcelloTheme.Radius.card)

                Button {
                    Task {
                        await engineStore.runMetal4SmokeCheck(runBenchmarks: true)
                    }
                } label: {
                    Text(engineStore.isRunningSmokeCheck ? "Running Metal 4.1 Check…" : "Run Metal 4.1 Smoke Check")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(UpcelloTheme.Text.primary)
                        .padding(.horizontal, 20)
                        .padding(.vertical, 12)
                        .background(
                            LinearGradient(
                                colors: [UpcelloTheme.Brand.prism.opacity(0.42), UpcelloTheme.Brand.prism.opacity(0.22)],
                                startPoint: .top,
                                endPoint: .bottom
                            ),
                            in: Capsule(style: .continuous)
                        )
                        .overlay(
                            Capsule(style: .continuous)
                                .strokeBorder(UpcelloTheme.Surface.glassOuterStroke, lineWidth: 0.8)
                        )
                }
                .buttonStyle(.plain)
                .disabled(engineStore.isRunningSmokeCheck)
            }
            .padding(32)
        }
        .environment(\.upcelloGenerationPerformanceGate, engineStore.isRunningSmokeCheck)
        .frame(minWidth: 860, minHeight: 580)
    }
}
