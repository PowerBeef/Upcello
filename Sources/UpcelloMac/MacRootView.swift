import SwiftUI
import UpcelloCore
import UpcelloEngine
import UpcelloPolicies
import UpcelloUI

struct MacRootView: View {
    @Bindable var store: StudioStore
    @State private var windowSize: CGSize?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var activeBackdropAccent: Color {
        accentFor(destination: store.selectedDestination)
    }

    private var isViewingActivePhoto: Bool {
        store.selectedDestination == .studio && store.sourceCGImage != nil
    }

    var body: some View {
        Group {
            if !store.engineStore.eligibility.isSupported {
                unsupportedMacView
            } else {
                workstationSplitView
            }
        }
        .background {
            Color.clear
                .onGeometryChange(for: CGSize.self, of: \.size) { newSize in
                    if newSize.width > 10, newSize.height > 10 {
                        windowSize = newSize
                    }
                }
        }
        .environment(\.upcelloWindowSize, windowSize)
        .environment(\.upcelloGenerationPerformanceGate, store.isAnyGPUWorkActive)
        .frame(minWidth: 860, minHeight: 580)
        .task {
            await store.onLaunch()
        }
    }

    private var workstationSplitView: some View {
        NavigationSplitView {
            sidebar
        } detail: {
            detailContent
        }
        .navigationSplitViewStyle(.balanced)
        .toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
        .toolbar {
            ToolbarItemGroup(placement: .navigation) {
                Button {
                    store.presentOpenPanel()
                } label: {
                    Label("Open", systemImage: "photo.badge.plus")
                }
                .accessibilityIdentifier("toolbar_openButton")
                .help("Open Image (⌘O)")
            }

            ToolbarItemGroup(placement: .primaryAction) {
                Button {
                    store.viewport.isFlickerShowingOriginal.toggle()
                } label: {
                    Label(
                        store.viewport.isFlickerShowingOriginal ? "Showing Original" : "Compare A/B",
                        systemImage: store.viewport.isFlickerShowingOriginal ? "eye.slash" : "eye"
                    )
                }
                .accessibilityIdentifier("toolbar_compareButton")
                .disabled(store.resultCGImage == nil)
                .help(Text(verbatim: "Toggle Original / Upscaled Flicker A/B (\\)"))

                Button {
                    store.presentExportPanel()
                } label: {
                    Label("Export", systemImage: "square.and.arrow.up")
                }
                .accessibilityIdentifier("toolbar_exportButton")
                .disabled(store.resultCGImage == nil || store.isProcessing)
                .help("Export Upscaled Image (⌘E)")
            }
        }
    }

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 14) {
            // Brand header
            HStack(spacing: 10) {
                UpcelloHeaderMark(size: 30)
                VStack(alignment: .leading, spacing: 1) {
                    Text("Upcello")
                        .font(.system(size: 15.5, weight: .semibold, design: .rounded))
                        .foregroundStyle(UpcelloTheme.Text.primary)
                    Text("Metal 4.1 Studio")
                        .upcelloType(.caption)
                        .foregroundStyle(UpcelloTheme.Text.tertiary)
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 14)
            .padding(.top, 12)

            // Primary navigation list (Vocello `-ello` sidebar rail)
            VStack(spacing: 4) {
                ForEach(MacDestination.allCases) { dest in
                    MacSidebarNavRow(
                        destination: dest,
                        accent: accentFor(destination: dest),
                        isSelected: store.selectedDestination == dest,
                        badgeText: sidebarBadge(for: dest),
                        badgeTint: sidebarBadgeTint(for: dest),
                        action: {
                            withAnimation(UpcelloTheme.Motion.animation(for: .dissolve, reduceMotion: reduceMotion)) {
                                if dest == .settings && store.selectedDestination == .settings {
                                    store.selectedSettingsCategory = nil
                                }
                                store.selectedDestination = dest
                            }
                        }
                    )
                }
            }
            .padding(.horizontal, 10)

            Spacer(minLength: 0)

            // Live activity pill (shown when download is active, or while upscaling away from Studio)
            if let prog = store.downloadProgress, store.downloadingTierID != nil {
                sidebarTransferPill(progress: prog)
                    .padding(.horizontal, 10)
            } else if store.isProcessing && store.totalTiles > 0 && store.selectedDestination != .studio {
                sidebarInferencePill
                    .padding(.horizontal, 10)
            } else if !store.hasReadyModel {
                Button {
                    store.openSettings(category: .modelsStorage)
                } label: {
                    HStack(spacing: 8) {
                        Image(systemName: "arrow.down.circle.fill")
                            .font(.system(size: 13))
                            .foregroundStyle(UpcelloTheme.Brand.gold)
                        VStack(alignment: .leading, spacing: 1) {
                            Text("Download Model")
                                .upcelloType(.badge)
                                .foregroundStyle(UpcelloTheme.Text.primary)
                            Text("Required for upscaling")
                                .upcelloType(.caption)
                                .foregroundStyle(UpcelloTheme.Text.tertiary)
                        }
                        Spacer(minLength: 0)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 8)
                    .background(UpcelloTheme.Brand.gold.opacity(0.08), in: RoundedRectangle(cornerRadius: 11, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 11, style: .continuous)
                            .strokeBorder(UpcelloTheme.Brand.gold.opacity(0.28), lineWidth: 0.75)
                    )
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("sidebar_downloadModelPrompt")
                .padding(.horizontal, 10)
            }

            // Quiet local privacy footer
            HStack(spacing: 6) {
                Image(systemName: "lock.fill")
                    .font(.system(size: 10))
                    .foregroundStyle(UpcelloTheme.Brand.prism)
                Text("100% On-Device · Zero Cloud")
                    .upcelloType(.caption)
                    .foregroundStyle(UpcelloTheme.Text.tertiary)
                    .lineLimit(1)
            }
            .padding(.horizontal, 14)
            .padding(.bottom, 12)
        }
        .navigationSplitViewColumnWidth(min: 196, ideal: 214, max: 244)
        .background {
            if isViewingActivePhoto {
                UpcelloTheme.Surface.canvas.ignoresSafeArea()
            } else {
                UpcelloModeBackdrop(accent: activeBackdropAccent, intensity: .whisper, column: .sidebar)
            }
        }
    }

    private func sidebarTransferPill(progress: ModelDownloadProgress) -> some View {
        Button {
            store.openSettings(category: .modelsStorage)
        } label: {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Image(systemName: progress.phase == "verifying" ? "checkmark.shield" : "arrow.down.circle.fill")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(UpcelloTheme.Brand.prism)
                    Text(progress.phase == "verifying" ? "Verifying SHA-256" : "Downloading")
                        .upcelloType(.badge)
                        .foregroundStyle(UpcelloTheme.Text.primary)
                        .lineLimit(1)
                    Spacer(minLength: 4)
                    Text("\(Int((progress.fractionCompleted * 100).rounded()))%")
                        .upcelloType(.counter)
                        .foregroundStyle(UpcelloTheme.Brand.prism)
                }
                UpcelloTransferProgressBar(
                    fraction: progress.fractionCompleted,
                    tint: UpcelloTheme.Brand.prism,
                    accessibilityLabel: "Model download progress",
                    accessibilityIdentifier: "sidebar_downloadProgress"
                )
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .background(Color.white.opacity(0.045), in: RoundedRectangle(cornerRadius: 11, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 11, style: .continuous)
                    .strokeBorder(UpcelloTheme.Brand.prism.opacity(0.28), lineWidth: 0.75)
            )
        }
        .buttonStyle(.plain)
    }

    private var sidebarInferencePill: some View {
        Button {
            store.selectedDestination = .studio
        } label: {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Image(systemName: "sparkles")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(UpcelloTheme.Brand.prism)
                    Text("Upscaling")
                        .upcelloType(.badge)
                        .foregroundStyle(UpcelloTheme.Text.primary)
                    Spacer(minLength: 4)
                    Text("\(store.completedTiles)/\(store.totalTiles)")
                        .upcelloType(.counter)
                        .foregroundStyle(UpcelloTheme.Brand.prism)
                }
                UpcelloTransferProgressBar(
                    fraction: Double(store.completedTiles) / Double(max(1, store.totalTiles)),
                    tint: UpcelloTheme.Brand.prism,
                    accessibilityLabel: "Upscale progress",
                    accessibilityIdentifier: "sidebar_upscaleProgress"
                )
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .background(Color.white.opacity(0.045), in: RoundedRectangle(cornerRadius: 11, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 11, style: .continuous)
                    .strokeBorder(UpcelloTheme.Brand.prism.opacity(0.28), lineWidth: 0.75)
            )
        }
        .buttonStyle(.plain)
    }

    @ViewBuilder
    private var detailContent: some View {
        switch store.selectedDestination {
        case .studio:
            StudioView(store: store)
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("screen_studio")
                .navigationTitle(store.sourceFilename.isEmpty ? "Studio" : store.sourceFilename)
        case .batch:
            BatchView(store: store)
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("screen_batch")
                .navigationTitle("Batch")
        case .history:
            HistoryView(store: store)
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("screen_history")
                .navigationTitle("History")
        case .settings:
            SettingsView(store: store)
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("screen_settings")
                .navigationTitle(store.selectedSettingsCategory?.title ?? "Settings")
        }
    }

    private var unsupportedMacView: some View {
        ZStack {
            AmbientBackdrop(accent: UpcelloTheme.Status.critical, intensity: .whisper)
            VStack(spacing: 18) {
                UpcelloHeaderMark(size: 56)
                Text("Apple Silicon M5 or Newer Required")
                    .font(.system(size: 22, weight: .semibold, design: .rounded))
                    .foregroundStyle(UpcelloTheme.Text.primary)
                Text("Upcello requires an Apple10+ GPU with Metal 4.1 Neural Accelerators and at least 16 GiB of unified memory. Detected: \(store.engineStore.hardwareProfile.deviceName).")
                    .font(UpcelloTheme.Typography.body)
                    .foregroundStyle(UpcelloTheme.Text.secondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 460)
            }
            .padding(32)
        }
    }

    private func accentFor(destination: MacDestination) -> Color {
        switch destination {
        case .studio: UpcelloTheme.Brand.prism
        case .batch: UpcelloTheme.Brand.gold
        case .history: UpcelloTheme.Brand.rose
        case .settings: UpcelloTheme.Brand.silver
        }
    }

    private func sidebarBadge(for dest: MacDestination) -> String? {
        switch dest {
        case .studio:
            return nil
        case .batch:
            return store.batchInputs.isEmpty ? nil : "\(store.batchInputs.count)"
        case .history:
            return store.historyEntries.isEmpty ? nil : "\(store.historyEntries.count)"
        case .settings:
            if let prog = store.downloadProgress, store.downloadingTierID != nil {
                return "\(Int((prog.fractionCompleted * 100).rounded()))%"
            }
            return nil
        }
    }

    private func sidebarBadgeTint(for dest: MacDestination) -> Color {
        switch dest {
        case .studio: UpcelloTheme.Brand.prism
        case .batch: UpcelloTheme.Brand.gold
        case .history: UpcelloTheme.Text.tertiary
        case .settings: store.downloadingTierID != nil ? UpcelloTheme.Brand.prism : UpcelloTheme.Brand.gold
        }
    }
}

private struct MacSidebarNavRow: View {
    let destination: MacDestination
    let accent: Color
    let isSelected: Bool
    let badgeText: String?
    let badgeTint: Color
    let action: () -> Void

    @State private var isHovering = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                Image(systemName: destination.systemImage)
                    .font(.system(size: 14, weight: isSelected ? .semibold : .medium))
                    .foregroundStyle(isSelected ? accent : UpcelloTheme.Text.secondary)
                    .frame(width: 22, alignment: .center)

                Text(destination.rawValue)
                    .upcelloType(.rowTitle)
                    .foregroundStyle(isSelected ? UpcelloTheme.Text.primary : UpcelloTheme.Text.secondary)
                    .lineLimit(1)

                Spacer(minLength: 4)

                if let badgeText {
                    Text(badgeText)
                        .upcelloType(.counter)
                        .foregroundStyle(badgeTint)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(badgeTint.opacity(0.14), in: Capsule(style: .continuous))
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background {
                if isSelected {
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .fill(accent.opacity(0.14))
                        .overlay(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .strokeBorder(accent.opacity(0.32), lineWidth: 0.75)
                        )
                } else if isHovering {
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .fill(Color.white.opacity(0.045))
                }
            }
            .contentShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier(destination.accessibilityIdentifier)
        .accessibilityAddTraits(isSelected ? [.isSelected] : [])
        .onHover { hovering in
            withAnimation(UpcelloTheme.Motion.animation(for: .dissolve, reduceMotion: reduceMotion)) {
                isHovering = hovering
            }
        }
    }
}
