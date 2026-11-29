import SwiftUI
import UpcelloCore
import UpcelloEngine
import UpcelloPolicies
import UpcelloUI

struct MacRootView: View {
    @Bindable var store: StudioStore

    var body: some View {
        Group {
            if !store.engineStore.eligibility.isSupported {
                unsupportedMacView
            } else {
                workstationSplitView
            }
        }
        .environment(\.upcelloGenerationPerformanceGate, store.isAnyGPUWorkActive)
        .frame(minWidth: 860, minHeight: 580)
        .task {
            await store.onLaunch()
        }
        .onOpenURL { url in
            store.loadImage(from: url)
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
                .disabled(store.resultCGImage == nil)
                .help(Text(verbatim: "Toggle Original / Upscaled Flicker A/B (\\)"))

                Button {
                    store.presentExportPanel()
                } label: {
                    Label("Export", systemImage: "square.and.arrow.up")
                }
                .disabled(store.resultCGImage == nil || store.isProcessing)
                .help("Export Upscaled Image (⌘E)")
            }
        }
    }

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                UpcelloHeaderMark(size: 30)
                VStack(alignment: .leading, spacing: 1) {
                    Text("Upcello")
                        .font(.system(size: 16, weight: .semibold, design: .rounded))
                        .foregroundStyle(UpcelloTheme.Text.primary)
                    Text("Metal 4.1 Studio")
                        .font(UpcelloTheme.Typography.micro)
                        .foregroundStyle(UpcelloTheme.Text.tertiary)
                }
            }
            .padding(.horizontal, 12)
            .padding(.top, 10)

            List(MacDestination.allCases, selection: $store.selectedDestination) { dest in
                let isSelected = (store.selectedDestination == dest)
                let accent = accentFor(destination: dest)
                HStack(spacing: 10) {
                    Image(systemName: dest.systemImage)
                        .font(.system(size: 14, weight: .medium))
                        .foregroundStyle(isSelected ? accent : UpcelloTheme.Text.secondary)
                        .frame(width: 20)
                    Text(dest.rawValue)
                        .font(UpcelloTheme.Typography.subheadMedium)
                        .foregroundStyle(isSelected ? UpcelloTheme.Text.primary : UpcelloTheme.Text.secondary)
                    Spacer()
                    if dest == .batch && !store.batchInputs.isEmpty {
                        Text("\(store.batchInputs.count)")
                            .font(UpcelloTheme.Typography.micro)
                            .foregroundStyle(UpcelloTheme.Brand.gold)
                            .monospacedDigit()
                    } else if dest == .history && !store.historyEntries.isEmpty {
                        Text("\(store.historyEntries.count)")
                            .font(UpcelloTheme.Typography.micro)
                            .foregroundStyle(UpcelloTheme.Text.tertiary)
                            .monospacedDigit()
                    }
                }
                .padding(.vertical, 4)
                .tag(dest)
            }
            .listStyle(.sidebar)
            .scrollContentBackground(.hidden)

            Spacer(minLength: 0)

            // Subtle local privacy footer
            HStack(spacing: 6) {
                Image(systemName: "lock.fill")
                    .font(.system(size: 10))
                    .foregroundStyle(UpcelloTheme.Brand.prism)
                Text("100% On-Device · Zero Cloud")
                    .font(UpcelloTheme.Typography.micro)
                    .foregroundStyle(UpcelloTheme.Text.tertiary)
            }
            .padding(.horizontal, 14)
            .padding(.bottom, 12)
        }
        .navigationSplitViewColumnWidth(min: 196, ideal: 214, max: 248)
        .background(UpcelloTheme.Surface.canvas)
    }

    @ViewBuilder
    private var detailContent: some View {
        switch store.selectedDestination {
        case .studio:
            StudioView(store: store)
                .navigationTitle(store.sourceFilename.isEmpty ? "Studio" : store.sourceFilename)
        case .batch:
            BatchView(store: store)
                .navigationTitle("Batch")
        case .history:
            HistoryView(store: store)
                .navigationTitle("History")
        case .settings:
            SettingsView(store: store)
                .navigationTitle("Settings")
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
}
