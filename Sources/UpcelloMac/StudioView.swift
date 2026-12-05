import AppKit
import SwiftUI
import UniformTypeIdentifiers
import UpcelloCore
import UpcelloEngine
import UpcelloPolicies
import UpcelloUI

struct StudioView: View {
    @Bindable var store: StudioStore
    @State private var isDropTargeted = false
    @State private var isDockCollapsed = false
    @State private var keyMonitor: Any?
    @State private var resignKeyObserver: NSObjectProtocol?
    @State private var resignAppObserver: NSObjectProtocol?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        ZStack {
            if store.sourceCGImage != nil {
                activeDarkroomView
            } else {
                emptyDarkroomView
            }
        }
        .onAppear {
            installDarkroomKeyMonitor()
        }
        .onDisappear {
            removeDarkroomKeyMonitor()
        }
        .dropDestination(for: URL.self) { items, _ in
            guard let first = items.first else { return false }
            store.loadImage(from: first)
            return true
        } isTargeted: { targeted in
            isDropTargeted = targeted
        }
        .overlay {
            if isDropTargeted {
                RoundedRectangle(cornerRadius: UpcelloTheme.Radius.stage, style: .continuous)
                    .strokeBorder(UpcelloTheme.Brand.prism, style: StrokeStyle(lineWidth: 2, dash: [8, 6]))
                    .background(UpcelloTheme.Brand.prism.opacity(0.06), in: RoundedRectangle(cornerRadius: UpcelloTheme.Radius.stage, style: .continuous))
                    .padding(14)
                    .allowsHitTesting(false)
            }
        }
    }

    // MARK: - Empty State (Continuous -ello Wash Permitted — No Active Photograph)

    private var emptyDarkroomView: some View {
        ZStack {
            UpcelloModeBackdrop(accent: UpcelloTheme.Brand.prism, intensity: .warm, column: .detail)

            ScrollView {
                VStack(spacing: 24) {
                    Spacer(minLength: 24)

                    UpcelloHeaderMark(size: 56)

                    VStack(spacing: 8) {
                        Text("Upcello Studio")
                            .font(.system(size: 26, weight: .semibold, design: .rounded))
                            .foregroundStyle(UpcelloTheme.Text.primary)

                        Text("Drop a photograph, Apple ProRAW, or artwork to super-resolve locally on Apple Silicon.")
                            .upcelloType(.body)
                            .foregroundStyle(UpcelloTheme.Text.secondary)
                            .multilineTextAlignment(.center)
                            .frame(maxWidth: 420)
                    }

                    // Primary Open & Paste Actions
                    HStack(spacing: 12) {
                        Button {
                            store.presentOpenPanel()
                        } label: {
                            Label("Open Image…", systemImage: "photo.badge.plus")
                                .upcelloType(.buttonLabel)
                                .padding(.horizontal, 18)
                                .padding(.vertical, 10)
                        }
                        .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.prism, prominence: .primary))
                        .accessibilityIdentifier("studio_openButton")

                        Button {
                            store.pasteImageFromClipboard()
                        } label: {
                            Label("Paste", systemImage: "doc.on.clipboard")
                                .upcelloType(.buttonLabel)
                                .padding(.horizontal, 16)
                                .padding(.vertical, 10)
                        }
                        .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.silver, prominence: .subtle))
                        .accessibilityIdentifier("studio_pasteButton")
                    }

                    // Quiet capability strip (single-row on wide windows, wrapping smoothly on compact windows)
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 10) {
                            capabilityPill(icon: "arrow.up.left.and.arrow.down.right", text: "×1 Enhance · ×2 · ×4", tint: UpcelloTheme.Brand.prism)
                            capabilityPill(icon: "dial.medium", text: "Creativity 0–8", tint: UpcelloTheme.Brand.glacier)
                            capabilityPill(icon: "viewfinder", text: "1-Tile Preview", tint: UpcelloTheme.Brand.gold)
                        }
                        VStack(spacing: 8) {
                            HStack(spacing: 8) {
                                capabilityPill(icon: "arrow.up.left.and.arrow.down.right", text: "×1 · ×2 · ×4", tint: UpcelloTheme.Brand.prism)
                                capabilityPill(icon: "dial.medium", text: "Creativity 0–8", tint: UpcelloTheme.Brand.glacier)
                            }
                            capabilityPill(icon: "viewfinder", text: "1-Tile Preview · HDR & ICC Preserved", tint: UpcelloTheme.Brand.gold)
                        }
                    }

                    // Readiness strip: hardware + model status / direct setup link
                    readinessCapsule

                    if let err = store.errorMessage {
                        Text(err)
                            .upcelloType(.rowMeta)
                            .foregroundStyle(UpcelloTheme.Status.critical)
                            .frame(maxWidth: 460)
                            .multilineTextAlignment(.center)
                    }

                    Spacer(minLength: 24)
                }
                .padding(.horizontal, 28)
                .padding(.vertical, 20)
                .frame(maxWidth: .infinity, minHeight: 460)
            }
            .scrollBounceBehavior(.basedOnSize)
        }
    }

    private var readinessCapsule: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 14) {
                hardwareStatusLabel
                Divider()
                    .frame(height: 12)
                    .overlay(UpcelloTheme.Surface.hairline)
                modelReadinessControl
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 9)
            .background(UpcelloTheme.Surface.card.opacity(0.84), in: Capsule(style: .continuous))
            .overlay(Capsule(style: .continuous).strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.8))

            VStack(spacing: 8) {
                hardwareStatusLabel
                modelReadinessControl
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 10)
            .background(UpcelloTheme.Surface.card.opacity(0.84), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.8))
        }
    }

    private var hardwareStatusLabel: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(store.engineStore.eligibility.isSupported ? UpcelloTheme.Status.healthy : UpcelloTheme.Status.critical)
                .frame(width: 7, height: 7)
            Text("\(store.engineStore.hardwareProfile.deviceName) · Metal 4.1")
                .upcelloType(.rowMeta)
                .foregroundStyle(UpcelloTheme.Text.secondary)
                .lineLimit(1)
        }
    }

    @ViewBuilder
    private var modelReadinessControl: some View {
        if store.hasReadyModel {
            let tierName = ModelCatalog.entry(id: store.selectedTierID)?.displayName ?? "Studio"
            Button {
                store.openSettings(category: .modelsStorage)
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "checkmark.circle.fill")
                        .font(.system(size: 11))
                        .foregroundStyle(UpcelloTheme.Brand.prism)
                    Text("\(tierName) model ready")
                        .upcelloType(.rowMeta)
                        .foregroundStyle(UpcelloTheme.Brand.prism)
                }
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("studio_modelReadyButton")
        } else if let prog = store.downloadProgress, store.downloadingTierID != nil {
            Button {
                store.openSettings(category: .modelsStorage)
            } label: {
                Text("Downloading model · \(Int((prog.fractionCompleted * 100).rounded()))%")
                    .upcelloType(.rowMeta)
                    .foregroundStyle(UpcelloTheme.Brand.prism)
                    .monospacedDigit()
            }
            .buttonStyle(.plain)
        } else {
            Button {
                store.openSettings(category: .modelsStorage, highlightTier: store.recommendedTierID)
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "arrow.down.circle.fill")
                        .font(.system(size: 11))
                    Text("Set up Studio model (4.20 GB) →")
                        .upcelloType(.badge)
                }
                .foregroundStyle(UpcelloTheme.Brand.gold)
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("studio_setupModelButton")
        }
    }

    private func capabilityPill(icon: String, text: String, tint: Color) -> some View {
        HStack(spacing: 6) {
            Image(systemName: icon)
                .font(.system(size: 10.5, weight: .semibold))
                .foregroundStyle(tint)
            Text(text)
                .upcelloType(.captionEmphasis)
                .foregroundStyle(UpcelloTheme.Text.secondary)
                .lineLimit(1)
        }
        .padding(.horizontal, 11)
        .padding(.vertical, 6)
        .background(Color.white.opacity(0.035), in: Capsule(style: .continuous))
        .overlay(Capsule(style: .continuous).strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.7))
    }

    // MARK: - Active Darkroom (Strictly Neutral Matte Surround — Zero Color Cast)

    private var activeDarkroomView: some View {
        let surroundColor = store.viewport.useProofingGraySurround
            ? UpcelloTheme.Surface.proofingNeutral
            : UpcelloTheme.Surface.card

        return VStack(spacing: 0) {
            ZStack(alignment: .bottom) {
                DarkroomCanvasView(
                    state: store.viewport,
                    beforeImage: store.sourceCGImage,
                    afterImage: store.resultCGImage,
                    isPreviewOverlay: store.lastInMemoryResult?.isPreviewCrop ?? false,
                    previewNormalizedRect: store.lastInMemoryResult?.previewCropNormalizedRect ?? CGRect(x: 0, y: 0, width: 1, height: 1),
                    tilePlan: store.currentTilePlan,
                    isProcessing: store.isProcessing,
                    completedTiles: store.completedTiles,
                    totalTiles: store.totalTiles,
                    activeTileMs: store.activeTileMs,
                    scaleFactor: store.scale.rawValue,
                    showProcessingPill: isDockCollapsed
                )

                if let err = store.errorMessage {
                    toastBanner(
                        text: err,
                        tint: UpcelloTheme.Status.critical,
                        icon: "exclamationmark.triangle.fill",
                        onDismiss: { store.errorMessage = nil }
                    )
                    .padding(.horizontal, 16)
                    .padding(.bottom, 10)
                    .transition(.opacity)
                } else if let status = store.statusBanner {
                    toastBanner(
                        text: status,
                        tint: UpcelloTheme.Brand.prism,
                        icon: "checkmark.circle.fill",
                        onDismiss: { store.statusBanner = nil }
                    )
                    .padding(.horizontal, 16)
                    .padding(.bottom, 10)
                    .transition(.opacity)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            // Unobstructed Bottom GatedGlass Control Dock over continuous neutral darkroom surround
            Group {
                if isDockCollapsed {
                    collapsedControlDock
                } else {
                    floatingControlDock
                }
            }
            .padding(.horizontal, 16)
            .padding(.top, 8)
            .padding(.bottom, 14)
        }
        .background(surroundColor.ignoresSafeArea())
        .task(id: store.statusBanner) {
            guard let current = store.statusBanner, !current.isEmpty else { return }
            try? await Task.sleep(for: .seconds(5))
            if store.statusBanner == current {
                withAnimation(UpcelloTheme.Motion.animation(for: .dissolve, reduceMotion: reduceMotion)) {
                    store.statusBanner = nil
                }
            }
        }
    }

    private var collapsedControlDock: some View {
        HStack(spacing: 10) {
            Button {
                withAnimation(UpcelloTheme.Motion.animation(for: .spatial, reduceMotion: reduceMotion)) {
                    isDockCollapsed = false
                }
            } label: {
                Label(
                    "\(store.scale.rawValue)× · C\(store.creativity.rawValue)",
                    systemImage: "slider.horizontal.3"
                )
                .upcelloType(.badge)
                .foregroundStyle(UpcelloTheme.Text.primary)
                .monospacedDigit()
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("studio_expandDockButton")
            .help("Expand Studio controls")

            if store.isProcessing {
                Button {
                    store.cancelInference()
                } label: {
                    Label("Cancel", systemImage: "xmark")
                        .upcelloType(.badge)
                        .padding(.horizontal, 11)
                        .padding(.vertical, 6)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Status.critical, prominence: .primary))
                .accessibilityIdentifier("studio_cancelButton")
            } else if store.resultCGImage != nil {
                Button {
                    store.presentExportPanel()
                } label: {
                    Label("Export…", systemImage: "square.and.arrow.up")
                        .upcelloType(.badge)
                        .padding(.horizontal, 11)
                        .padding(.vertical, 6)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.prism, prominence: .primary))
                .disabled(store.isExporting)
                .accessibilityIdentifier("studio_exportButton")
            }
        }
        .padding(5)
        .upcelloGatedGlass(cornerRadius: 22, gatedFill: UpcelloTheme.Surface.stage)
        .shadow(color: Color.black.opacity(0.35), radius: 14, x: 0, y: 6)
    }

    private var floatingControlDock: some View {
        VStack(spacing: 10) {
            // Top Row: Adaptive Pre-Flight Ribbon + Model Switcher + Collapse + Close Document
            dockTopRow

            if store.isProcessing && store.totalTiles > 0 {
                liveInferenceProgressRow
            }

            Divider()
                .overlay(UpcelloTheme.Surface.hairline)

            // Bottom Row: Adaptive Scale + Creativity + Preview / Upscale / Export CTAs
            dockControlsRow
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 11)
        .frame(maxWidth: 940)
        .upcelloGatedGlass(cornerRadius: UpcelloTheme.Radius.dock, gatedFill: UpcelloTheme.Surface.stage)
        .shadow(color: Color.black.opacity(0.42), radius: 18, x: 0, y: 8)
    }

    private var dockTopRow: some View {
        HStack(spacing: 10) {
            if let decoded = store.decodedImage, let plan = store.currentTilePlan {
                ViewThatFits(in: .horizontal) {
                    PreFlightRibbon(
                        inputWidth: decoded.width,
                        inputHeight: decoded.height,
                        plan: plan,
                        bitDepth: decoded.originalBitDepth,
                        hasGainMap: decoded.gainMap != nil,
                        colorSpaceLabel: store.resolvedColorSpaceBadge,
                        isRAW: store.isSourceRAW,
                        compact: false
                    )
                    PreFlightRibbon(
                        inputWidth: decoded.width,
                        inputHeight: decoded.height,
                        plan: plan,
                        bitDepth: decoded.originalBitDepth,
                        hasGainMap: decoded.gainMap != nil,
                        colorSpaceLabel: store.resolvedColorSpaceBadge,
                        isRAW: store.isSourceRAW,
                        compact: true
                    )
                }
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("studio_preflightRibbon")
            }

            Spacer(minLength: 6)

            if !store.hasReadyModel {
                Button {
                    store.openSettings(category: .modelsStorage, highlightTier: store.recommendedTierID)
                } label: {
                    Text("Install model →")
                        .upcelloType(.badge)
                        .foregroundStyle(UpcelloTheme.Brand.gold)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .background(UpcelloTheme.Brand.gold.opacity(0.14), in: Capsule(style: .continuous))
                        .overlay(Capsule(style: .continuous).strokeBorder(UpcelloTheme.Brand.gold.opacity(0.4), lineWidth: 0.7))
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("studio_installModelButton")
                .help("Open Settings to download an on-device UPCM v1 model")
            }

            // Quick Model Tier Switcher (single native trailing chevron — zero double-chevron glitch)
            HStack(spacing: 6) {
                Circle()
                    .fill(store.hasReadyModel ? UpcelloTheme.Brand.prism : UpcelloTheme.Brand.gold)
                    .frame(width: 6, height: 6)
                Menu {
                    ForEach(ModelCatalog.entries) { entry in
                        let installed = store.isTierInstalled(entry.id)
                        Button {
                            if installed {
                                store.selectedTierID = entry.id
                            } else {
                                store.openSettings(category: .modelsStorage, highlightTier: entry.id)
                            }
                        } label: {
                            if store.selectedTierID == entry.id && installed {
                                Label(entry.displayName, systemImage: "checkmark")
                            } else {
                                Text(installed ? entry.displayName : "\(entry.displayName) (Download…)")
                            }
                        }
                    }
                    Divider()
                    Button("Manage Models…") {
                        store.openSettings(category: .modelsStorage)
                    }
                } label: {
                    Text(ModelCatalog.entry(id: store.selectedTierID)?.displayName ?? "Studio")
                        .upcelloType(.badge)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
                .disabled(store.isProcessing)
                .accessibilityIdentifier("studio_modelPicker")
                .help("Switch active model tier")
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
            .background(UpcelloTheme.Surface.card, in: Capsule(style: .continuous))
            .overlay(Capsule(style: .continuous).strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.7))

            // Collapse control dock for unobstructed photo inspection
            Button {
                withAnimation(UpcelloTheme.Motion.animation(for: .spatial, reduceMotion: reduceMotion)) {
                    isDockCollapsed = true
                }
            } label: {
                Image(systemName: "chevron.down")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(UpcelloTheme.Text.tertiary)
                    .frame(width: 22, height: 22)
                    .background(Color.white.opacity(0.05), in: Circle())
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("studio_collapseDockButton")
            .help("Collapse controls to expand photo view")

            // Close active document cleanly
            Button {
                store.clearDocument()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(UpcelloTheme.Text.tertiary)
                    .frame(width: 22, height: 22)
                    .background(Color.white.opacity(0.05), in: Circle())
            }
            .buttonStyle(.plain)
            .disabled(store.isProcessing)
            .accessibilityIdentifier("studio_closeDocumentButton")
            .help("Close current image")
        }
    }

    private var liveInferenceProgressRow: some View {
        let done = store.completedTiles
        let total = max(1, store.totalTiles)
        let frac = Double(done) / Double(total)

        return VStack(spacing: 5) {
            HStack(spacing: 8) {
                Text("Rendering tile \(min(done + 1, total)) of \(total)")
                    .upcelloType(.captionEmphasis)
                    .foregroundStyle(UpcelloTheme.Text.primary)
                    .monospacedDigit()
                Spacer()
                if let ms = store.activeTileMs, ms > 0 {
                    Text("\((ms / 1000.0).formatted(.number.precision(.fractionLength(2)))) s/tile")
                        .upcelloType(.counter)
                        .foregroundStyle(UpcelloTheme.Brand.prism)
                }
            }
            UpcelloTransferProgressBar(
                fraction: max(0.04, frac),
                tint: UpcelloTheme.Brand.prism,
                accessibilityLabel: "Inference tile progress",
                accessibilityIdentifier: "studio_inferenceProgress"
            )
        }
    }

    private var dockControlsRow: some View {
        ViewThatFits(in: .horizontal) {
            // Wide single-row layout (≥ ~740 pt detail pane)
            HStack(spacing: 14) {
                ScaleCapsuleSelector(selection: $store.scale, isDisabled: store.isProcessing)
                    .accessibilityElement(children: .contain)
                    .accessibilityIdentifier("studio_scaleSelector")

                CreativityDetentDial(creativity: $store.creativity, isDisabled: store.isProcessing, showKeyboardHint: true)
                    .frame(minWidth: 196, maxWidth: 256)

                Spacer(minLength: 6)

                dockActionButtons(compact: false)
            }

            // Compact 2-row layout (860×580 min window size — zero clipping!)
            VStack(spacing: 10) {
                HStack(spacing: 12) {
                    ScaleCapsuleSelector(selection: $store.scale, isDisabled: store.isProcessing)
                        .accessibilityElement(children: .contain)
                        .accessibilityIdentifier("studio_scaleSelector")

                    CreativityDetentDial(creativity: $store.creativity, isDisabled: store.isProcessing, showKeyboardHint: true)
                        .frame(minWidth: 170, maxWidth: .infinity)
                }

                HStack(spacing: 10) {
                    Spacer(minLength: 0)
                    dockActionButtons(compact: true)
                }
            }
        }
    }

    @ViewBuilder
    private func dockActionButtons(compact: Bool) -> some View {
        HStack(spacing: compact ? 8 : 10) {
            // 1-Tile Preview Crop (`P`)
            Button {
                store.runPreviewCrop()
            } label: {
                Label(compact ? "Preview" : "Preview Tile", systemImage: "viewfinder")
                    .upcelloType(.badge)
                    .padding(.horizontal, compact ? 10 : 12)
                    .padding(.vertical, 8)
            }
            .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.silver, prominence: .subtle))
            .disabled(store.isAnyGPUWorkActive || !store.hasReadyModel)
            .accessibilityIdentifier("studio_previewButton")
            .help("Render a single 1024×1024 preview crop tile (P)")

            if store.isProcessing {
                Button {
                    store.cancelInference()
                } label: {
                    Label("Cancel", systemImage: "xmark")
                        .upcelloType(.buttonLabel)
                        .padding(.horizontal, 15)
                        .padding(.vertical, 8)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Status.critical, prominence: .primary))
                .accessibilityIdentifier("studio_cancelButton")
                .help("Cancel upscale (⌘.)")
            } else {
                Button {
                    store.runFullUpscale()
                } label: {
                    Label(store.scale == .x1 ? "Enhance 1×" : "Upscale \(store.scale.rawValue)×", systemImage: "sparkles")
                        .upcelloType(.buttonLabel)
                        .padding(.horizontal, 15)
                        .padding(.vertical, 8)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.prism, prominence: .primary))
                .disabled(store.isAnyGPUWorkActive || !store.hasReadyModel)
                .accessibilityIdentifier("studio_upscaleButton")
                .help("Super-resolve full image (⌘↩)")
            }

            if store.resultCGImage != nil && !store.isProcessing {
                Button {
                    store.presentExportPanel()
                } label: {
                    Label(store.isExporting ? "Exporting…" : "Export…", systemImage: "square.and.arrow.up")
                        .upcelloType(.badge)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.silver, prominence: .subtle))
                .disabled(store.isExporting)
                .accessibilityIdentifier("studio_exportButton")
                .help("Export upscaled image (⌘E)")
            }
        }
        .fixedSize(horizontal: true, vertical: false)
    }

    private func toastBanner(text: String, tint: Color, icon: String, onDismiss: (() -> Void)? = nil) -> some View {
        HStack(spacing: 8) {
            Image(systemName: icon)
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(tint)
            Text(text)
                .upcelloType(.rowMeta)
                .foregroundStyle(UpcelloTheme.Text.primary)
                .lineLimit(1)
            if let onDismiss {
                Button(action: onDismiss) {
                    Image(systemName: "xmark")
                        .font(.system(size: 9.5, weight: .bold))
                        .foregroundStyle(UpcelloTheme.Text.tertiary)
                        .frame(width: 18, height: 18)
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Dismiss notification")
            }
        }
        .padding(.leading, 14)
        .padding(.trailing, onDismiss == nil ? 14 : 10)
        .padding(.vertical, 7)
        .background(UpcelloTheme.Surface.stage.opacity(0.95), in: Capsule(style: .continuous))
        .overlay(Capsule(style: .continuous).strokeBorder(tint.opacity(0.45), lineWidth: 0.8))
    }

    private func installDarkroomKeyMonitor() {
        guard keyMonitor == nil else { return }

        resignKeyObserver = NotificationCenter.default.addObserver(
            forName: NSWindow.didResignKeyNotification,
            object: nil,
            queue: .main
        ) { _ in
            MainActor.assumeIsolated {
                store.viewport.isHoldingOriginal = false
            }
        }
        resignAppObserver = NotificationCenter.default.addObserver(
            forName: NSApplication.didResignActiveNotification,
            object: nil,
            queue: .main
        ) { _ in
            MainActor.assumeIsolated {
                store.viewport.isHoldingOriginal = false
            }
        }

        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .keyUp]) { event in
            if event.type == .keyUp && event.keyCode == 49 {
                if store.viewport.isHoldingOriginal {
                    store.viewport.isHoldingOriginal = false
                    return nil
                }
                return event
            }

            if NSApp.keyWindow is NSPanel || NSApp.keyWindow?.firstResponder is NSTextView {
                return event
            }
            guard store.selectedDestination == .studio, store.sourceCGImage != nil else {
                return event
            }

            let primaryMods = event.modifierFlags.intersection([.command, .option, .control, .shift])

            if event.keyCode == 49 && primaryMods.isEmpty {
                guard store.resultCGImage != nil else { return event }
                if !event.isARepeat {
                    store.viewport.isHoldingOriginal = true
                }
                return nil
            }

            guard event.type == .keyDown else { return event }

            if primaryMods.isEmpty, let chars = event.charactersIgnoringModifiers?.lowercased() {
                switch chars {
                case "p":
                    guard !event.isARepeat, !store.isAnyGPUWorkActive, store.hasReadyModel else { return nil }
                    store.runPreviewCrop()
                    return nil
                case "[":
                    guard !store.isProcessing else { return nil }
                    store.stepCreativity(delta: -1)
                    return nil
                case "]":
                    guard !store.isProcessing else { return nil }
                    store.stepCreativity(delta: 1)
                    return nil
                case "\\":
                    guard !event.isARepeat, store.resultCGImage != nil else { return nil }
                    store.viewport.isFlickerShowingOriginal.toggle()
                    return nil
                case "g":
                    guard !event.isARepeat else { return nil }
                    store.viewport.showTileGrid.toggle()
                    return nil
                case "0":
                    guard !event.isARepeat else { return nil }
                    store.viewport.resetView()
                    return nil
                case "1":
                    guard !event.isARepeat else { return nil }
                    store.zoomToOneToOne()
                    return nil
                default:
                    break
                }
            }

            if primaryMods.subtracting(.shift).isEmpty, store.viewport.zoomScale > 1.001 {
                let step: CGFloat = primaryMods.contains(.shift) ? 0.50 : 0.10
                switch event.keyCode {
                case 123: store.viewport.nudgePan(dxFraction: step, dyFraction: 0); return nil
                case 124: store.viewport.nudgePan(dxFraction: -step, dyFraction: 0); return nil
                case 126: store.viewport.nudgePan(dxFraction: 0, dyFraction: step); return nil
                case 125: store.viewport.nudgePan(dxFraction: 0, dyFraction: -step); return nil
                default: break
                }
            }
            return event
        }
    }

    private func removeDarkroomKeyMonitor() {
        if let monitor = keyMonitor {
            NSEvent.removeMonitor(monitor)
            keyMonitor = nil
        }
        if let obs = resignKeyObserver {
            NotificationCenter.default.removeObserver(obs)
            resignKeyObserver = nil
        }
        if let obs = resignAppObserver {
            NotificationCenter.default.removeObserver(obs)
            resignAppObserver = nil
        }
        store.viewport.isHoldingOriginal = false
    }
}
