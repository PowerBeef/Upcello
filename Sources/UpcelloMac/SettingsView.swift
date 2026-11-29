import SwiftUI
import UpcelloCore
import UpcelloDesktopCore
import UpcelloEngine
import UpcelloPolicies
import UpcelloUI

struct SettingsView: View {
    @Bindable var store: StudioStore

    var body: some View {
        ZStack {
            AmbientBackdrop(accent: UpcelloTheme.Brand.silver, intensity: .whisper)

            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("Settings")
                            .font(.system(size: 22, weight: .semibold, design: .rounded))
                            .foregroundStyle(UpcelloTheme.Text.primary)
                        Text("Manage on-device UPCM v1 model containers, color & privacy defaults, and Metal 4.1 diagnostics.")
                            .font(UpcelloTheme.Typography.subhead)
                            .foregroundStyle(UpcelloTheme.Text.secondary)
                    }

                    modelsSection
                    colorPrivacySection
                    hardwareDiagnosticsSection
                }
                .padding(24)
                .frame(maxWidth: 860, alignment: .leading)
            }
        }
        .task {
            await store.refreshModelStatuses()
        }
    }

    // MARK: - Models & Storage

    private var modelsSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 10) {
                Text("On-Device Models")
                    .font(UpcelloTheme.Typography.title)
                    .foregroundStyle(UpcelloTheme.Text.primary)

                Text(ModelCatalog.hostingRepo)
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundStyle(UpcelloTheme.Text.tertiary)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(UpcelloTheme.Surface.card, in: Capsule(style: .continuous))
                    .overlay(Capsule(style: .continuous).strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.7))

                Spacer()
                if store.backupExclusionVerified {
                    Label("Excluded from iCloud Backup", systemImage: "checkmark.shield")
                        .font(UpcelloTheme.Typography.micro)
                        .foregroundStyle(UpcelloTheme.Status.healthy)
                }
            }

            VStack(spacing: 8) {
                ForEach(ModelCatalog.entries) { entry in
                    let status = store.modelStatuses.first { $0.id == entry.id }
                    modelRow(entry: entry, status: status)
                }
            }
        }
        .padding(18)
        .upcelloGatedGlass(cornerRadius: UpcelloTheme.Radius.card)
    }

    private func modelRow(entry: ModelCatalogEntry, status: InstalledModelStatus?) -> some View {
        let isSelected = (store.selectedTierID == entry.id)
        let isDownloadingThis = (store.downloadingTierID == entry.id)
        let localCheckoutExists = FileManager.default.fileExists(
            atPath: URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
                .appendingPathComponent("Models/packed/\(entry.filename)").path
        )

        let isInstalled: Bool = {
            if case .installed = status?.state { return true }
            return localCheckoutExists
        }()

        return VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .center, spacing: 12) {
                Button {
                    guard isInstalled else { return }
                    store.selectedTierID = entry.id
                } label: {
                    Image(systemName: (isSelected && isInstalled) ? "checkmark.circle.fill" : "circle")
                        .font(.system(size: 16, weight: .medium))
                        .foregroundStyle((isSelected && isInstalled) ? UpcelloTheme.Brand.prism : UpcelloTheme.Text.tertiary.opacity(isInstalled ? 1.0 : 0.45))
                }
                .buttonStyle(.plain)
                .disabled(!isInstalled)
                .help(isInstalled ? "Select \(entry.displayName) model" : "Download \(entry.displayName) first to select it")
                .accessibilityLabel("Select \(entry.displayName) model")

                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 8) {
                        Text(entry.displayName)
                            .font(UpcelloTheme.Typography.bodyMedium)
                            .foregroundStyle(UpcelloTheme.Text.primary)

                        Text(ByteCountFormatter.string(fromByteCount: Int64(entry.approximateBytes), countStyle: .file))
                            .font(UpcelloTheme.Typography.monoMetric)
                            .foregroundStyle(UpcelloTheme.Brand.prism)

                        Text("\(entry.activationHeapMiB) MiB heap")
                            .font(UpcelloTheme.Typography.micro)
                            .foregroundStyle(UpcelloTheme.Text.tertiary)
                            .monospacedDigit()
                    }

                    Text(entry.summary)
                        .font(UpcelloTheme.Typography.caption)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }

                Spacer(minLength: 10)

                if isDownloadingThis {
                    Button {
                        store.cancelModelDownload()
                    } label: {
                        Text("Pause")
                            .font(.system(size: 12, weight: .semibold))
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                    }
                    .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Status.guarded, prominence: .subtle))
                } else if isInstalled {
                    HStack(spacing: 8) {
                        Text(localCheckoutExists && status?.state == .notInstalled ? "Workspace" : "Installed")
                            .font(UpcelloTheme.Typography.micro)
                            .foregroundStyle(UpcelloTheme.Status.healthy)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(UpcelloTheme.Status.healthy.opacity(0.14), in: Capsule(style: .continuous))

                        if case .installed = status?.state {
                            Button {
                                Task { await store.verifyModel(id: entry.id) }
                            } label: {
                                Text("Verify")
                                    .font(.system(size: 11.5, weight: .medium))
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 5)
                            }
                            .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.silver, prominence: .subtle))

                            Button {
                                Task { await store.removeModel(id: entry.id) }
                            } label: {
                                Image(systemName: "trash")
                                    .font(.system(size: 12))
                                    .foregroundStyle(UpcelloTheme.Text.tertiary)
                            }
                            .buttonStyle(.plain)
                            .help("Delete local model file")
                        }
                    }
                } else {
                    let buttonTitle: String = {
                        if case .partial(let got, _) = status?.state {
                            let pct = Int((Double(got) / Double(max(1, entry.approximateBytes)) * 100.0).rounded())
                            return "Resume (\(pct)%)"
                        }
                        return "Download"
                    }()
                    Button {
                        store.downloadModel(id: entry.id)
                    } label: {
                        Label(buttonTitle, systemImage: "arrow.down.circle")
                            .font(.system(size: 12, weight: .semibold))
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                    }
                    .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.prism, prominence: .subtle))
                    .disabled(store.downloadingTierID != nil)
                }
            }

            if isDownloadingThis, let prog = store.downloadProgress {
                VStack(alignment: .leading, spacing: 4) {
                    ProgressView(value: prog.fractionCompleted, total: 1.0)
                        .tint(UpcelloTheme.Brand.prism)
                    HStack {
                        Text(prog.phase == "verifying" ? "Verifying streaming SHA-256…" : "Downloading…")
                            .font(UpcelloTheme.Typography.micro)
                            .foregroundStyle(UpcelloTheme.Text.secondary)
                        Spacer()
                        let gotStr = ByteCountFormatter.string(fromByteCount: Int64(prog.bytesDownloaded), countStyle: .file)
                        let totStr = ByteCountFormatter.string(fromByteCount: Int64(prog.totalBytes), countStyle: .file)
                        let mbps = prog.bytesPerSecond / 1_000_000.0
                        Text("\(gotStr) / \(totStr) · \(mbps.formatted(.number.precision(.fractionLength(1)))) MB/s")
                            .font(UpcelloTheme.Typography.monoMetric)
                            .foregroundStyle(UpcelloTheme.Text.tertiary)
                            .monospacedDigit()
                    }
                }
            }
        }
        .padding(14)
        .background(UpcelloTheme.Surface.card.opacity(0.85), in: RoundedRectangle(cornerRadius: UpcelloTheme.Radius.row, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: UpcelloTheme.Radius.row, style: .continuous)
                .strokeBorder(isSelected ? UpcelloTheme.Brand.prism.opacity(0.45) : UpcelloTheme.Surface.hairline, lineWidth: isSelected ? 1.0 : 0.75)
        )
    }

    // MARK: - Color, Metadata & Export Defaults

    private var colorPrivacySection: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Color, Export & Metadata Privacy")
                .font(UpcelloTheme.Typography.title)
                .foregroundStyle(UpcelloTheme.Text.primary)

            HStack(spacing: 16) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Default Export Format")
                        .font(UpcelloTheme.Typography.subheadMedium)
                        .foregroundStyle(UpcelloTheme.Text.primary)
                    Picker("Export Format", selection: $store.exportFormat) {
                        Text("PNG (Parallel Lossless)").tag(UpcelloImageFormat.png)
                        Text("HEIC (HDR Gain Map)").tag(UpcelloImageFormat.heic)
                        Text("JPEG").tag(UpcelloImageFormat.jpeg)
                        Text("TIFF").tag(UpcelloImageFormat.tiff)
                    }
                    .labelsHidden()
                    .frame(width: 210)
                }

                VStack(alignment: .leading, spacing: 4) {
                    Text("Bit Depth (PNG / TIFF)")
                        .font(UpcelloTheme.Typography.subheadMedium)
                        .foregroundStyle(UpcelloTheme.Text.primary)
                    Picker("Bit Depth", selection: $store.exportBitDepth) {
                        Text("8-bit").tag(8)
                        Text("16-bit").tag(16)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .frame(width: 150)
                }

                Spacer()
            }

            Divider().overlay(UpcelloTheme.Surface.hairline)

            Toggle(isOn: $store.stripGPS) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Strip GPS Location Metadata on Export")
                        .font(UpcelloTheme.Typography.subheadMedium)
                        .foregroundStyle(UpcelloTheme.Text.primary)
                    Text("Removes EXIF GPS latitude, longitude, and altitude before writing output files.")
                        .font(UpcelloTheme.Typography.caption)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                }
            }
            .tint(UpcelloTheme.Brand.prism)

            Toggle(isOn: $store.includeIPTCDigitalSourceType) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Embed IPTC DigitalSourceType Disclosure")
                        .font(UpcelloTheme.Typography.subheadMedium)
                        .foregroundStyle(UpcelloTheme.Text.primary)
                    Text("Tags exported photos with compositeWithTrainedAlgorithmicMedia for provenance transparency.")
                        .font(UpcelloTheme.Typography.caption)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                }
            }
            .tint(UpcelloTheme.Brand.prism)

            Toggle(isOn: $store.useSRGBReference) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Strict sRGB Reference Color Mode")
                        .font(UpcelloTheme.Typography.subheadMedium)
                        .foregroundStyle(UpcelloTheme.Text.primary)
                    Text("Normalizes decode & export strictly to sRGB IEC61966-2.1 instead of preserving Display P3 / Adobe RGB ICC profiles.")
                        .font(UpcelloTheme.Typography.caption)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                }
            }
            .tint(UpcelloTheme.Brand.glacier)
        }
        .padding(18)
        .upcelloGatedGlass(cornerRadius: UpcelloTheme.Radius.card)
    }

    // MARK: - Hardware & Metal 4.1 Engine Diagnostics

    private var hardwareDiagnosticsSection: some View {
        let hw = store.engineStore.hardwareProfile
        return VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Apple Silicon & Metal 4.1 Runtime")
                    .font(UpcelloTheme.Typography.title)
                    .foregroundStyle(UpcelloTheme.Text.primary)
                Spacer()
                Text(store.engineStore.eligibility.isSupported ? "Apple10+ Verified" : "Unsupported Hardware")
                    .font(UpcelloTheme.Typography.caption)
                    .foregroundStyle(store.engineStore.eligibility.isSupported ? UpcelloTheme.Status.healthy : UpcelloTheme.Status.critical)
            }

            HStack(spacing: 24) {
                metricColumn(label: "Device", value: hw.deviceName)
                metricColumn(label: "Unified Memory", value: "\(hw.physicalMemoryGiB.formatted(.number.precision(.fractionLength(0)))) GiB")
                metricColumn(label: "Metal 4.1", value: hw.supportsMetal4 ? "Active" : "Unavailable")
                metricColumn(
                    label: "GPU Host Lease",
                    value: store.activeLeaseOwner.map { "\($0.hostKind) (PID \($0.processID))" } ?? "Available"
                )
            }

            if let smoke = store.engineStore.smokeResult {
                Divider().overlay(UpcelloTheme.Surface.hairline)
                HStack(spacing: 10) {
                    Image(systemName: smoke.succeeded ? "checkmark.circle.fill" : "xmark.octagon.fill")
                        .foregroundStyle(smoke.succeeded ? UpcelloTheme.Status.healthy : UpcelloTheme.Status.critical)
                    if smoke.succeeded && smoke.w8a8BenchTOPS > 0 {
                        let w8Tops = smoke.w8a8BenchTOPS.formatted(.number.precision(.fractionLength(2)))
                        let w8Ms = smoke.w8a8GpuMilliseconds.formatted(.number.precision(.fractionLength(2)))
                        let w4Tflops = smoke.w4a16BenchTFLOPS.formatted(.number.precision(.fractionLength(2)))
                        Text("Metal 4.1 verified bit-exact · W8A8 \(w8Tops) TOPS (\(w8Ms) ms) · W4A16 \(w4Tflops) TFLOPS")
                            .font(UpcelloTheme.Typography.monoMetric)
                            .foregroundStyle(UpcelloTheme.Text.secondary)
                    } else {
                        Text(smoke.errorMessage ?? (smoke.succeeded ? "Metal 4.1 kernels verified bit-exact." : "Self-check failed."))
                            .font(UpcelloTheme.Typography.caption)
                            .foregroundStyle(smoke.succeeded ? UpcelloTheme.Status.healthy : UpcelloTheme.Status.critical)
                    }
                }
            }

            HStack {
                Button {
                    Task { await store.engineStore.runMetal4SmokeCheck(runBenchmarks: true) }
                } label: {
                    Label(
                        store.engineStore.isRunningSmokeCheck ? "Running Metal 4.1 Self-Check…" : "Run Metal 4.1 Self-Check",
                        systemImage: "cpu"
                    )
                    .font(.system(size: 12.5, weight: .semibold))
                    .padding(.horizontal, 14)
                    .padding(.vertical, 7)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.prism, prominence: .subtle))
                .disabled(store.isAnyGPUWorkActive)

                Spacer()
            }
        }
        .padding(18)
        .upcelloGatedGlass(cornerRadius: UpcelloTheme.Radius.card)
    }

    private func metricColumn(label: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(UpcelloTheme.Typography.micro)
                .foregroundStyle(UpcelloTheme.Text.tertiary)
            Text(value)
                .font(UpcelloTheme.Typography.subheadMedium)
                .foregroundStyle(UpcelloTheme.Text.primary)
                .monospacedDigit()
        }
    }
}
