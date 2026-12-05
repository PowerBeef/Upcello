import PhotosUI
import SwiftUI
import UniformTypeIdentifiers
import UpcelloCore
import UpcelloEngine
import UpcelloUI

/// Adaptive iPhone & M5 iPad Pro Pocket Studio shell:
/// - **iPhone (`.compact`):** Canvas-first stage + concentric slide-over drawer (`Studio`, `Batch`, `History`, `Settings`).
/// - **M5 iPad Pro (`.regular`):** Native `NavigationSplitView` sidebar + Apple Pencil hover + hardware keyboard shortcuts.
struct IOSRootView: View {
    @Bindable var store: IOSStudioStore

    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @State private var toolbarPhotoItems: [PhotosPickerItem] = []

    private var isCompact: Bool {
        horizontalSizeClass != .regular
    }

    var body: some View {
        Group {
            if isCompact {
                compactIPhoneShell
            } else {
                regularIPadShell
            }
        }
        .environment(\.upcelloGenerationPerformanceGate, store.isProcessing || store.engineStore.isRunningSmokeCheck)
        .sheet(isPresented: $store.showOnboardingSheet) {
            IOSModelOnboardingView(store: store)
        }
        .fileImporter(
            isPresented: $store.showFileImporter,
            allowedContentTypes: [.image],
            allowsMultipleSelection: false
        ) { result in
            store.importFromFilesResult(result, intoBatch: false)
        }
        .fileImporter(
            isPresented: $store.showBatchFileImporter,
            allowedContentTypes: [.image],
            allowsMultipleSelection: true
        ) { result in
            store.importFromFilesResult(result, intoBatch: true)
        }
        .alert(
            "Cellular or Low Data Network",
            isPresented: Binding(
                get: { store.pendingExpensiveConsentTierID != nil && !store.showOnboardingSheet },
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
        .onChange(of: toolbarPhotoItems) { _, newItems in
            guard !newItems.isEmpty else { return }
            let picked = newItems
            toolbarPhotoItems = []
            store.importPhotosPickerItems(picked, intoBatch: store.selectedDestination == .batch)
        }
        .task {
            await store.bootstrap()
        }
    }

    // MARK: - iPhone Canvas-First + Concentric Slide-Over Drawer

    private var compactIPhoneShell: some View {
        ZStack(alignment: .leading) {
            NavigationStack {
                destinationContent(isCompactWidth: true)
                    .navigationTitle(store.selectedDestination == .studio ? "" : store.selectedDestination.rawValue)
                    .navigationBarTitleDisplayMode(.inline)
                    .toolbar {
                        ToolbarItem(placement: .topBarLeading) {
                            Button {
                                withAnimation(UpcelloTheme.Motion.animation(for: .spatial, reduceMotion: reduceMotion)) {
                                    store.isDrawerOpen.toggle()
                                }
                                IOSHaptics.selection()
                            } label: {
                                Image(systemName: "line.3.horizontal")
                                    .font(.system(size: 16, weight: .semibold))
                                    .foregroundStyle(UpcelloTheme.Text.primary)
                            }
                            .accessibilityLabel("Open navigation drawer")
                            .accessibilityIdentifier("ios_nav_drawerButton")
                        }

                        ToolbarItem(placement: .principal) {
                            if store.selectedDestination == .studio {
                                HStack(spacing: 7) {
                                    UpcelloHeaderMark(size: 20)
                                    Text(store.sourceFilename.isEmpty ? "Upcello" : store.sourceFilename)
                                        .font(.system(size: 14, weight: .semibold, design: .rounded))
                                        .foregroundStyle(UpcelloTheme.Text.primary)
                                        .lineLimit(1)
                                }
                            }
                        }

                        ToolbarItem(placement: .topBarTrailing) {
                            importAndExportToolbarMenu
                        }
                    }
            }

            // Concentric slide-over drawer overlay
            if store.isDrawerOpen {
                Color.black.opacity(0.56)
                    .ignoresSafeArea()
                    .onTapGesture {
                        withAnimation(UpcelloTheme.Motion.animation(for: .spatial, reduceMotion: reduceMotion)) {
                            store.isDrawerOpen = false
                        }
                    }
                    .transition(.opacity)

                concentricDrawer
                    .transition(.move(edge: .leading))
            }
        }
        .gesture(
            DragGesture(minimumDistance: 24)
                .onEnded { value in
                    if !store.isDrawerOpen && value.startLocation.x < 28 && value.translation.width > 64 {
                        withAnimation(UpcelloTheme.Motion.animation(for: .spatial, reduceMotion: reduceMotion)) {
                            store.isDrawerOpen = true
                        }
                    } else if store.isDrawerOpen && value.translation.width < -54 {
                        withAnimation(UpcelloTheme.Motion.animation(for: .spatial, reduceMotion: reduceMotion)) {
                            store.isDrawerOpen = false
                        }
                    }
                }
        )
    }

    private var concentricDrawer: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack(spacing: 10) {
                UpcelloHeaderMark(size: 34)
                VStack(alignment: .leading, spacing: 1) {
                    Text("Upcello")
                        .font(.system(.title3, design: .rounded, weight: .semibold))
                        .foregroundStyle(UpcelloTheme.Text.primary)
                    Text(store.engineStore.hardwareProfile.deviceName)
                        .font(.caption2)
                        .foregroundStyle(UpcelloTheme.Text.tertiary)
                }
                Spacer()
                Button {
                    withAnimation(UpcelloTheme.Motion.animation(for: .spatial, reduceMotion: reduceMotion)) {
                        store.isDrawerOpen = false
                    }
                } label: {
                    Image(systemName: "xmark")
                        .font(.caption.weight(.bold))
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                        .frame(width: 32, height: 32)
                        .background(UpcelloTheme.Surface.stage, in: Circle())
                        .frame(minWidth: 44, minHeight: 44)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Close navigation drawer")
                .accessibilityIdentifier("ios_drawer_closeButton")
            }
            .padding(.top, 12)

            VStack(spacing: 6) {
                ForEach(IOSDestination.allCases) { dest in
                    let active = (store.selectedDestination == dest)
                    Button {
                        store.selectedDestination = dest
                        withAnimation(UpcelloTheme.Motion.animation(for: .spatial, reduceMotion: reduceMotion)) {
                            store.isDrawerOpen = false
                        }
                        IOSHaptics.selection()
                    } label: {
                        HStack(spacing: 12) {
                            Image(systemName: dest.systemImage)
                                .font(.system(size: 16, weight: .medium))
                                .foregroundStyle(active ? dest.accent : UpcelloTheme.Text.secondary)
                                .frame(width: 24)
                            Text(dest.rawValue)
                                .font(.body.weight(active ? .semibold : .regular))
                                .foregroundStyle(active ? UpcelloTheme.Text.primary : UpcelloTheme.Text.secondary)
                            Spacer()
                            if dest == .batch && !store.batchItems.isEmpty {
                                Text("\(store.batchItems.count)")
                                    .font(.caption2.weight(.semibold).monospacedDigit())
                                    .foregroundStyle(UpcelloTheme.Brand.gold)
                                    .padding(.horizontal, 7)
                                    .padding(.vertical, 2)
                                    .background(UpcelloTheme.Brand.gold.opacity(0.16), in: Capsule())
                            }
                        }
                        .padding(.horizontal, 14)
                        .frame(minHeight: 48)
                        .background(
                            active ? dest.accent.opacity(0.16) : Color.clear,
                            in: RoundedRectangle(cornerRadius: 14, style: .continuous)
                        )
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("ios_drawer_dest_\(dest.rawValue.lowercased())")
                }
            }

            Spacer()

            // Active model pill at drawer bottom
            Button {
                store.selectedDestination = .settings
                withAnimation(UpcelloTheme.Motion.animation(for: .spatial, reduceMotion: reduceMotion)) {
                    store.isDrawerOpen = false
                }
            } label: {
                HStack(spacing: 10) {
                    Circle()
                        .fill(store.isSelectedModelInstalled ? UpcelloTheme.Status.healthy : UpcelloTheme.Status.guarded)
                        .frame(width: 8, height: 8)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(ModelCatalog.entry(id: store.selectedTierID)?.displayName ?? "Model")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(UpcelloTheme.Text.primary)
                        Text(store.isSelectedModelInstalled ? "On-Device Ready" : "Tap to Download")
                            .font(.caption2)
                            .foregroundStyle(UpcelloTheme.Text.tertiary)
                    }
                    Spacer()
                    Image(systemName: "chevron.right")
                        .font(.caption2)
                        .foregroundStyle(UpcelloTheme.Text.tertiary)
                }
                .padding(12)
                .background(UpcelloTheme.Surface.stage, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.75)
                )
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("ios_drawer_modelPill")
        }
        .padding(.horizontal, 16)
        .padding(.bottom, 20)
        .frame(width: 286)
        .frame(maxHeight: .infinity)
        .background(
            ZStack {
                UpcelloTheme.Surface.canvas
                AmbientBackdrop(accent: store.selectedDestination.accent, intensity: .whisper)
            }
            .clipShape(UnevenRoundedRectangle(topLeadingRadius: 0, bottomLeadingRadius: 0, bottomTrailingRadius: 28, topTrailingRadius: 28, style: .continuous))
            .ignoresSafeArea()
        )
        .overlay(alignment: .trailing) {
            Rectangle()
                .fill(UpcelloTheme.Surface.hairline)
                .frame(width: 0.8)
                .ignoresSafeArea()
        }
    }

    // MARK: - M5 iPad Pro Adaptive Split View + Hardware Keyboard Shortcuts

    private var regularIPadShell: some View {
        NavigationSplitView {
            ZStack {
                AmbientBackdrop(accent: store.selectedDestination.accent, intensity: .whisper)

                List(IOSDestination.allCases, selection: Binding<IOSDestination?>(
                    get: { store.selectedDestination },
                    set: { if let v = $0 { store.selectedDestination = v } }
                )) { dest in
                    Label(dest.rawValue, systemImage: dest.systemImage)
                        .foregroundStyle(store.selectedDestination == dest ? dest.accent : UpcelloTheme.Text.secondary)
                        .tag(dest)
                }
                .scrollContentBackground(.hidden)
            }
            .navigationTitle("Upcello")
        } detail: {
            NavigationStack {
                destinationContent(isCompactWidth: false)
                    .navigationTitle(store.selectedDestination == .studio ? (store.sourceFilename.isEmpty ? "Studio" : store.sourceFilename) : store.selectedDestination.rawValue)
                    .navigationBarTitleDisplayMode(.inline)
                    .toolbar {
                        ToolbarItem(placement: .topBarTrailing) {
                            importAndExportToolbarMenu
                        }
                    }
            }
        }
        .background(iPadKeyboardShortcuts)
    }

    @ViewBuilder
    private var iPadKeyboardShortcuts: some View {
        ZStack {
            Button("") { store.showFileImporter = true }
                .keyboardShortcut("o", modifiers: [.command])
            Button("") { store.pasteImageFromClipboard() }
                .keyboardShortcut("v", modifiers: [.command])
            Button("") { store.runFullUpscale() }
                .keyboardShortcut(.return, modifiers: [.command])
            Button("") { store.cancelActiveWork() }
                .keyboardShortcut(".", modifiers: [.command])
            Button("") { store.runPreviewCrop() }
                .keyboardShortcut("p", modifiers: [])
            Button("") { store.viewport.showTileGrid.toggle() }
                .keyboardShortcut("g", modifiers: [])
            Button("") { store.viewport.resetView() }
                .keyboardShortcut("0", modifiers: [.command])
            Button("") {
                if store.hasExportableResult {
                    store.showExportSheet = true
                }
            }
            .keyboardShortcut("e", modifiers: [.command])
            Button("") {
                if let prev = CreativityLevel(rawValue: max(0, store.creativity.rawValue - 1)) {
                    store.creativity = prev
                }
            }
            .keyboardShortcut("[", modifiers: [])
            Button("") {
                if let next = CreativityLevel(rawValue: min(8, store.creativity.rawValue + 1)) {
                    store.creativity = next
                }
            }
            .keyboardShortcut("]", modifiers: [])
        }
        .opacity(0.001)
        .frame(width: 1, height: 1)
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    // MARK: - Shared Toolbar & Destination Switcher

    private var importAndExportToolbarMenu: some View {
        HStack(spacing: 10) {
            PhotosPicker(
                selection: $toolbarPhotoItems,
                maxSelectionCount: 10,
                matching: .images,
                photoLibrary: .shared()
            ) {
                Image(systemName: "photo.badge.plus")
                    .font(.system(size: 16, weight: .medium))
                    .foregroundStyle(UpcelloTheme.Brand.prism)
            }
            .accessibilityLabel("Import from Photos")
            .accessibilityIdentifier("ios_toolbar_photosButton")

            Menu {
                Button {
                    store.showFileImporter = true
                } label: {
                    Label("Import from Files…", systemImage: "folder")
                }
                Button {
                    store.pasteImageFromClipboard()
                } label: {
                    Label("Paste from Clipboard", systemImage: "doc.on.clipboard")
                }
                if store.hasExportableResult {
                    Divider()
                    Button {
                        store.showExportSheet = true
                    } label: {
                        Label("Export Result…", systemImage: "square.and.arrow.up")
                    }
                }
                if store.sourceCGImage != nil && !store.isProcessing {
                    Divider()
                    Button(role: .destructive) {
                        store.closeCurrentDocument()
                    } label: {
                        Label("Close Photo", systemImage: "xmark.circle")
                    }
                }
                Divider()
                Button {
                    store.showOnboardingSheet = true
                } label: {
                    Label("Models & Storage…", systemImage: "shippingbox")
                }
            } label: {
                Image(systemName: "ellipsis.circle")
                    .font(.system(size: 17, weight: .medium))
                    .foregroundStyle(UpcelloTheme.Text.secondary)
            }
            .accessibilityLabel("More actions")
            .accessibilityIdentifier("ios_toolbar_moreMenu")
        }
    }

    @ViewBuilder
    private func destinationContent(isCompactWidth: Bool) -> some View {
        switch store.selectedDestination {
        case .studio:
            IOSStudioCanvasView(store: store, isCompactWidth: isCompactWidth)
        case .batch:
            IOSBatchView(store: store)
        case .history:
            IOSHistoryView(store: store)
        case .settings:
            IOSSettingsView(store: store)
        }
    }
}
