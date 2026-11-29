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
    @State private var keyMonitor: Any?
    @State private var resignKeyObserver: NSObjectProtocol?
    @State private var resignAppObserver: NSObjectProtocol?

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

    // MARK: - Empty State (AmbientBackdrop Permitted — No Active Photograph)

    private var emptyDarkroomView: some View {
        ZStack {
            AmbientBackdrop(accent: UpcelloTheme.Brand.prism, intensity: .whisper)

            VStack(spacing: 24) {
                UpcelloHeaderMark(size: 58)

                VStack(spacing: 8) {
                    Text("Upcello Studio")
                        .font(.system(size: 26, weight: .semibold, design: .rounded))
                        .foregroundStyle(UpcelloTheme.Text.primary)

                    Text("Drop a photograph, ProRAW, or artwork to super-resolve locally on Apple Silicon.")
                        .font(UpcelloTheme.Typography.body)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                        .multilineTextAlignment(.center)
                        .frame(maxWidth: 420)
                }

                HStack(spacing: 12) {
                    Button {
                        store.presentOpenPanel()
                    } label: {
                        Label("Open Image…", systemImage: "photo.badge.plus")
                            .font(.system(size: 13.5, weight: .semibold))
                            .padding(.horizontal, 18)
                            .padding(.vertical, 10)
                    }
                    .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.prism, prominence: .primary))

                    Button {
                        store.pasteImageFromClipboard()
                    } label: {
                        Label("Paste", systemImage: "doc.on.clipboard")
                            .font(.system(size: 13.5, weight: .medium))
                            .padding(.horizontal, 16)
                            .padding(.vertical, 10)
                    }
                    .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.silver, prominence: .subtle))
                }

                // Readiness strip: hardware + model status
                HStack(spacing: 14) {
                    HStack(spacing: 6) {
                        Circle()
                            .fill(store.engineStore.eligibility.isSupported ? UpcelloTheme.Status.healthy : UpcelloTheme.Status.critical)
                            .frame(width: 7, height: 7)
                        Text("\(store.engineStore.hardwareProfile.deviceName) · Metal 4.1")
                            .font(UpcelloTheme.Typography.caption)
                            .foregroundStyle(UpcelloTheme.Text.secondary)
                    }

                    Divider()
                        .frame(height: 12)
                        .overlay(UpcelloTheme.Surface.hairline)

                    if store.hasReadyModel {
                        let tierName = ModelCatalog.entry(id: store.selectedTierID)?.displayName ?? "Studio"
                        Text("\(tierName) model ready")
                            .font(UpcelloTheme.Typography.caption)
                            .foregroundStyle(UpcelloTheme.Brand.prism)
                    } else {
                        Button {
                            store.selectedDestination = .settings
                        } label: {
                            Text("Download model in Settings →")
                                .font(UpcelloTheme.Typography.caption)
                                .foregroundStyle(UpcelloTheme.Brand.gold)
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 9)
                .background(UpcelloTheme.Surface.card.opacity(0.82), in: Capsule(style: .continuous))
                .overlay(Capsule(style: .continuous).strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.8))

                if let err = store.errorMessage {
                    Text(err)
                        .font(UpcelloTheme.Typography.caption)
                        .foregroundStyle(UpcelloTheme.Status.critical)
                        .frame(maxWidth: 460)
                        .multilineTextAlignment(.center)
                }
            }
            .padding(32)
        }
    }

    // MARK: - Active Darkroom (Strictly Neutral Matte Surround — Zero Color Cast)

    private var activeDarkroomView: some View {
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
                scaleFactor: store.scale.rawValue
            )

            // Floating Bottom GatedGlass Control Dock
            VStack(spacing: 8) {
                if let err = store.errorMessage {
                    toastBanner(text: err, tint: UpcelloTheme.Status.critical, icon: "exclamationmark.triangle.fill")
                } else if let status = store.statusBanner {
                    toastBanner(text: status, tint: UpcelloTheme.Brand.prism, icon: "checkmark.circle.fill")
                }

                floatingControlDock
            }
            .padding(.horizontal, 20)
            .padding(.bottom, 16)
        }
    }

    private var floatingControlDock: some View {
        VStack(spacing: 12) {
            // Top row: Pre-flight geometry/ETA ribbon + document name + model tier badge
            HStack(spacing: 12) {
                if let decoded = store.decodedImage, let plan = store.currentTilePlan {
                    PreFlightRibbon(
                        inputWidth: decoded.width,
                        inputHeight: decoded.height,
                        plan: plan,
                        estimatedSecondsPerTile: store.estimatedSecondsPerTile,
                        bitDepth: decoded.originalBitDepth,
                        hasGainMap: decoded.gainMap != nil,
                        colorSpaceLabel: store.resolvedColorSpaceBadge,
                        isRAW: store.isSourceRAW
                    )
                }

                Spacer(minLength: 8)

                if !store.hasReadyModel {
                    Button {
                        store.selectedDestination = .settings
                    } label: {
                        Text("Install model →")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(UpcelloTheme.Brand.gold)
                            .padding(.horizontal, 9)
                            .padding(.vertical, 3)
                            .background(UpcelloTheme.Brand.gold.opacity(0.14), in: Capsule(style: .continuous))
                            .overlay(Capsule(style: .continuous).strokeBorder(UpcelloTheme.Brand.gold.opacity(0.4), lineWidth: 0.7))
                    }
                    .buttonStyle(.plain)
                    .help("Open Settings to download an on-device UPCM v1 model")
                }

                if let entry = ModelCatalog.entry(id: store.selectedTierID) {
                    Text(entry.displayName)
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(UpcelloTheme.Surface.card, in: Capsule(style: .continuous))
                        .overlay(Capsule(style: .continuous).strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.7))
                }
            }

            Divider()
                .overlay(UpcelloTheme.Surface.hairline)

            // Bottom row: Scale Capsule + Creativity Detent Dial + Preview & Upscale / Export CTAs
            HStack(spacing: 16) {
                ScaleCapsuleSelector(selection: $store.scale, isDisabled: store.isProcessing)

                CreativityDetentDial(creativity: $store.creativity, isDisabled: store.isProcessing)
                    .frame(minWidth: 210, maxWidth: 270)

                Spacer(minLength: 8)

                // 1-Tile Preview Crop (`P`)
                Button {
                    store.runPreviewCrop()
                } label: {
                    Label("Preview Tile", systemImage: "viewfinder")
                        .font(.system(size: 12.5, weight: .medium))
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.gold, prominence: .subtle))
                .disabled(store.isAnyGPUWorkActive || !store.hasReadyModel)
                .help("Render a single 1024×1024 preview crop tile (P)")

                if store.isProcessing {
                    Button {
                        store.cancelInference()
                    } label: {
                        Label("Cancel", systemImage: "xmark")
                            .font(.system(size: 13, weight: .semibold))
                            .padding(.horizontal, 16)
                            .padding(.vertical, 8)
                    }
                    .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Status.critical, prominence: .primary))
                    .help("Cancel upscale (⌘.)")
                } else {
                    Button {
                        store.runFullUpscale()
                    } label: {
                        Label("Upscale ×\(store.scale.rawValue)", systemImage: "sparkles")
                            .font(.system(size: 13, weight: .semibold))
                            .padding(.horizontal, 16)
                            .padding(.vertical, 8)
                    }
                    .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.prism, prominence: .primary))
                    .disabled(store.isAnyGPUWorkActive || !store.hasReadyModel)
                    .help("Super-resolve full image (⌘↩)")
                }

                if store.resultCGImage != nil && !store.isProcessing {
                    Button {
                        store.presentExportPanel()
                    } label: {
                        Label(store.isExporting ? "Exporting…" : "Export…", systemImage: "square.and.arrow.up")
                            .font(.system(size: 12.5, weight: .semibold))
                            .padding(.horizontal, 13)
                            .padding(.vertical, 8)
                    }
                    .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.glacier, prominence: .subtle))
                    .disabled(store.isExporting)
                    .help("Export upscaled image (⌘E)")
                }
            }
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 14)
        .frame(maxWidth: 940)
        .upcelloGatedGlass(cornerRadius: UpcelloTheme.Radius.dock, gatedFill: UpcelloTheme.Surface.stage)
        .shadow(color: Color.black.opacity(0.42), radius: 18, x: 0, y: 8)
    }

    private func toastBanner(text: String, tint: Color, icon: String) -> some View {
        HStack(spacing: 8) {
            Image(systemName: icon)
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(tint)
            Text(text)
                .font(UpcelloTheme.Typography.caption)
                .foregroundStyle(UpcelloTheme.Text.primary)
                .lineLimit(1)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 7)
        .background(UpcelloTheme.Surface.stage.opacity(0.95), in: Capsule(style: .continuous))
        .overlay(Capsule(style: .continuous).strokeBorder(tint.opacity(0.45), lineWidth: 0.8))
    }

    private func installDarkroomKeyMonitor() {
        guard keyMonitor == nil else { return }

        // Always release Space hold if window/app loses focus mid-press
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
            // Always release Space hold on keyUp regardless of current modifiers or tab
            if event.type == .keyUp && event.keyCode == 49 {
                if store.viewport.isHoldingOriginal {
                    store.viewport.isHoldingOriginal = false
                    return nil
                }
                return event
            }

            // Never intercept typing inside text views or modal save/open panels
            if NSApp.keyWindow is NSPanel || NSApp.keyWindow?.firstResponder is NSTextView {
                return event
            }
            guard store.selectedDestination == .studio, store.sourceCGImage != nil else {
                return event
            }

            let primaryMods = event.modifierFlags.intersection([.command, .option, .control, .shift])

            // Hold Space (ignore Caps Lock & key repeat) to compare Original baseline
            if event.keyCode == 49 && primaryMods.isEmpty {
                guard store.resultCGImage != nil else { return event }
                if !event.isARepeat {
                    store.viewport.isHoldingOriginal = true
                }
                return nil
            }

            guard event.type == .keyDown else { return event }

            // Single-key darkroom shortcuts handled only inside active Studio canvas (never hijacking Save dialogs)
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
                default:
                    break
                }
            }

            // Arrow keys nudge zoomed pan (10% normal, 50% Shift) — never swallow ⌘/⌥/⌃ + Arrow
            if primaryMods.subtracting(.shift).isEmpty, store.viewport.zoomScale > 1.001 {
                let step: CGFloat = primaryMods.contains(.shift) ? 0.50 : 0.10
                switch event.keyCode {
                case 123: store.viewport.nudgePan(dxFraction: step, dyFraction: 0); return nil  // Left
                case 124: store.viewport.nudgePan(dxFraction: -step, dyFraction: 0); return nil // Right
                case 126: store.viewport.nudgePan(dxFraction: 0, dyFraction: step); return nil  // Up
                case 125: store.viewport.nudgePan(dxFraction: 0, dyFraction: -step); return nil // Down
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
