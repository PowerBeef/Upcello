import Foundation
import SwiftUI
import UpcelloCore
import UpcelloEngine
import UpcelloPolicies
import UpcelloUI

/// Single-screen transparent on-device AI model onboarding compliant with App Store Guideline 4.2.3(ii)
/// (exact upfront download size disclosure, Wi-Fi/cellular consent, static weights privacy pledge,
/// pause/resume/cancel, SHA-256 verification, and Guideline 2.23 backup exclusion).
struct IOSModelOnboardingView: View {
    @Bindable var store: IOSStudioStore

    var body: some View {
        NavigationStack {
            ZStack {
                AmbientBackdrop(accent: UpcelloTheme.Brand.prism, intensity: .warm)

                ScrollView {
                    VStack(alignment: .leading, spacing: 20) {
                        headerBlock
                        privacyGuaranteesCard
                        tierCardsSection
                        footerNote
                    }
                    .padding(.horizontal, 20)
                    .padding(.top, 16)
                    .padding(.bottom, 32)
                }
            }
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Later") {
                        store.dismissOnboarding()
                    }
                    .foregroundStyle(UpcelloTheme.Text.secondary)
                    .accessibilityIdentifier("ios_onboarding_laterButton")
                }
            }
            .alert(
                "Cellular or Low Data Network",
                isPresented: Binding(
                    get: { store.pendingExpensiveConsentTierID != nil },
                    set: { if !$0 { store.pendingExpensiveConsentTierID = nil } }
                )
            ) {
                Button("Download Anyway") {
                    if let tierID = store.pendingExpensiveConsentTierID {
                        store.pendingExpensiveConsentTierID = nil
                        store.downloadModel(id: tierID, allowExpensiveNetwork: true)
                    }
                }
                Button("Wait for Wi-Fi", role: .cancel) {
                    store.pendingExpensiveConsentTierID = nil
                }
            } message: {
                Text(store.pendingExpensiveConsentMessage ?? "This model download is several gigabytes. Wi-Fi is recommended.")
            }
        }
        .preferredColorScheme(.dark)
    }

    private var headerBlock: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                UpcelloHeaderMark(size: 40)
                VStack(alignment: .leading, spacing: 2) {
                    Text("ON-DEVICE AI WEIGHTS")
                        .font(.system(size: 11, weight: .semibold))
                        .tracking(0.9)
                        .foregroundStyle(UpcelloTheme.Brand.prism)
                    Text("Choose Your Model Tier")
                        .font(.system(.title2, design: .rounded, weight: .semibold))
                        .foregroundStyle(UpcelloTheme.Text.primary)
                }
            }

            Text("Upcello runs Kandinsky-ImageSR-2.0 locally on your \(store.formattedDeviceGPUName). Download one model tier once over Wi-Fi to upscale photos offline forever.")
                .font(.subheadline)
                .foregroundStyle(UpcelloTheme.Text.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var privacyGuaranteesCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            guaranteeRow(
                icon: "lock.shield",
                tint: UpcelloTheme.Brand.prism,
                title: "100% Local & Offline",
                detail: "Photos never leave your device. Zero accounts, telemetry, or cloud uploads."
            )
            guaranteeRow(
                icon: "checkmark.seal",
                tint: UpcelloTheme.Brand.glacier,
                title: "Static Tensor Weights Verified by SHA-256",
                detail: "Downloads contain static model weights only, verified locally before activation."
            )
            guaranteeRow(
                icon: "icloud.slash",
                tint: UpcelloTheme.Brand.silver,
                title: "Excluded from iCloud Backup",
                detail: "Model files never consume your iCloud storage quota and can be removed anytime."
            )
        }
        .padding(16)
        .background(UpcelloTheme.Surface.card, in: RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous)
                .strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.85)
        )
    }

    private func guaranteeRow(icon: String, tint: Color, title: String, detail: String) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: icon)
                .font(.system(size: 16, weight: .medium))
                .foregroundStyle(tint)
                .frame(width: 24, height: 24)
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(UpcelloTheme.Text.primary)
                Text(detail)
                    .font(.caption)
                    .foregroundStyle(UpcelloTheme.Text.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var tierCardsSection: some View {
        VStack(spacing: 12) {
            ForEach(ModelCatalog.entries) { entry in
                let status = store.modelStatuses.first { $0.id == entry.id }
                let isRecommended = (entry.id == store.recommendedTierID)
                tierCard(entry: entry, status: status, isRecommended: isRecommended)
            }
        }
    }

    private func tierCard(entry: ModelCatalogEntry, status: InstalledModelStatus?, isRecommended: Bool) -> some View {
        let isDownloading = (store.downloadingTierID == entry.id)
        let exactSizeStr = ByteCountFormatter.string(fromByteCount: Int64(entry.approximateBytes), countStyle: .file)
        let accent: Color = {
            switch entry.tier {
            case .compact: UpcelloTheme.Brand.prism
            case .studio: UpcelloTheme.Brand.glacier
            case .reference: UpcelloTheme.Brand.lavender
            }
        }()

        return VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 8) {
                        Text(entry.displayName)
                            .font(.headline.weight(.semibold))
                            .foregroundStyle(UpcelloTheme.Text.primary)

                        if isRecommended {
                            Text("Recommended")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(UpcelloTheme.Brand.prism)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(UpcelloTheme.Brand.prism.opacity(0.16), in: Capsule(style: .continuous))
                        }
                    }

                    Text("\(exactSizeStr) download · \(entry.activationHeapMiB) MiB GPU heap")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(accent)
                }

                Spacer()

                if case .installed = status?.state {
                    Label("Ready", systemImage: "checkmark.circle.fill")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(UpcelloTheme.Status.healthy)
                }
            }

            Text(tierDescription(for: entry.tier))
                .font(.caption)
                .foregroundStyle(UpcelloTheme.Text.secondary)
                .fixedSize(horizontal: false, vertical: true)

            if isDownloading, let prog = store.downloadProgress {
                VStack(alignment: .leading, spacing: 6) {
                    ProgressView(value: prog.fractionCompleted)
                        .tint(accent)
                    HStack {
                        Text(prog.phase == "verifying" ? "Verifying SHA-256…" : "\(Int((prog.fractionCompleted * 100).rounded()))% · \(formatSpeed(prog.bytesPerSecond))")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(UpcelloTheme.Text.secondary)
                        Spacer()
                        if let eta = prog.estimatedSecondsRemaining, eta.isFinite, eta > 0 {
                            Text("~\(Int(eta.rounded()))s left")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(UpcelloTheme.Text.tertiary)
                        }
                    }
                    Button(role: .destructive) {
                        store.pauseModelDownload()
                    } label: {
                        Text("Pause Download")
                            .font(.subheadline.weight(.semibold))
                            .frame(maxWidth: .infinity)
                            .frame(minHeight: 44)
                    }
                    .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Status.guarded, prominence: .subtle))
                }
            } else if case .installed = status?.state {
                Button {
                    store.selectedTierID = entry.id
                    store.dismissOnboarding()
                } label: {
                    Text("Use \(entry.displayName)")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .frame(minHeight: 44)
                }
                .buttonStyle(LitButtonStyle(accent: accent, prominence: .primary))
            } else {
                let isPartial: Bool = {
                    if case .partial = status?.state { return true }
                    return false
                }()
                Button {
                    store.downloadModel(id: entry.id)
                } label: {
                    Text(isPartial ? "Resume Download (\(exactSizeStr))" : "Download \(entry.displayName) (\(exactSizeStr))")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .frame(minHeight: 44)
                }
                .buttonStyle(LitButtonStyle(accent: accent, prominence: isRecommended ? .primary : .subtle))
                .disabled(store.downloadingTierID != nil)
            }
        }
        .padding(16)
        .background(UpcelloTheme.Surface.stage, in: RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous)
                .strokeBorder(isRecommended ? accent.opacity(0.45) : UpcelloTheme.Surface.hairline, lineWidth: isRecommended ? 1.1 : 0.8)
        )
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("ios_onboarding_card_\(entry.id)")
    }

    private var footerNote: some View {
        Group {
            if let summary = store.storageSummary {
                let avail = ByteCountFormatter.string(fromByteCount: Int64(summary.availableVolumeBytes), countStyle: .file)
                Text("Available device storage: \(avail). Wi-Fi is recommended for multi-gigabyte model downloads; you can pause and resume at any time.")
                    .font(.caption)
                    .foregroundStyle(UpcelloTheme.Text.tertiary)
            }
        }
    }

    private func tierDescription(for tier: ComputeTier) -> String {
        switch tier {
        case .compact:
            "Hybrid W8A8 + FWHT-128 W4A8 engineered specifically for 12 GB iPhone and iPad with a 512 MiB GPU activation heap."
        case .studio:
            "Full 50-block SmoothQuant W8A8 matching upstream PyTorch BF16 below human perceptual JND (0.57 ΔE₀₀). Ideal for 16 GB+ M5 iPad Pro."
        case .reference:
            "Unquantized pre-baked BF16 weights for archival reference fidelity. Best reserved for 16 GB+ iPads with ample free storage."
        }
    }

    private func formatSpeed(_ bytesPerSec: Double) -> String {
        guard bytesPerSec > 1024 else { return "Starting…" }
        let mb = bytesPerSec / 1_048_576.0
        return "\(mb.formatted(.number.precision(.fractionLength(1)))) MB/s"
    }
}
