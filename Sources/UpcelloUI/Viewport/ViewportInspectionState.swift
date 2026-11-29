import CoreGraphics
import Foundation
import Observation
import UpcelloPolicies

public enum ViewportZoomPreset: String, CaseIterable, Sendable {
    case fit = "Fit"
    case oneToOne = "1:1"
    case twoHundred = "200%"
    case fourHundred = "400%"

    public var numericMultiplier: CGFloat? {
        switch self {
        case .fit: nil
        case .oneToOne: 1.0
        case .twoHundred: 2.0
        case .fourHundred: 4.0
        }
    }
}

public enum BaselineFilterMode: String, CaseIterable, Sendable {
    case bicubic = "Bicubic"
    case nearest = "Nearest"
}

/// Interactive darkroom inspection state shared between the 120 Hz Metal viewport,
/// toolbar actions, keyboard shortcuts, and mini-map navigator.
@MainActor
@Observable
public final class ViewportInspectionState {
    /// Split-curtain divider position in `[0, 1]` across the visible viewport width.
    public var wipePosition: CGFloat = 0.5
    /// True while user holds `Space` (or long-presses on iOS) to inspect original baseline.
    public var isHoldingOriginal = false
    /// Latched flicker A/B toggle (`\`) to inspect artifacts cleanly.
    public var isFlickerShowingOriginal = false
    /// Overlay exact `TileGridPlanner` boundaries (`G`).
    public var showTileGrid = false
    /// Show draggable 1-tile preview crop reticle (`P` placement / preview context).
    public var showPreviewCropReticle = false
    /// Top-left normalized origin `[0, 1]` of the 1-tile preview crop box in input image space.
    public var previewCropCenterNorm: CGPoint = CGPoint(x: 0.5, y: 0.5)
    /// Baseline sampling filter for the Before side (Keys Bicubic `a = -0.75` vs Nearest).
    public var baselineFilter: BaselineFilterMode = .bicubic
    /// Active zoom preset (nil when user pinch-zooms freely away from a preset).
    public var zoomPreset: ViewportZoomPreset? = .fit
    /// Effective zoom factor relative to Fit (`1.0` = Fit, up to `16.0`).
    public var zoomScale: CGFloat = 1.0
    /// Pan offset in normalized fit-frame UV units `[-limit, +limit]` where `limit = (zoom - 1) / (2 * zoom)`.
    public var panOffset: CGSize = .zero
    /// Toggleable neutral proofing surround (`#0D0E12` obsidian vs `#121214` proofing gray).
    public var useProofingGraySurround = false
    /// Last measured viewport size & backing scale from `DarkroomCanvasView` (used by ⌘1 menu actions).
    public var lastViewportPointSize: CGSize = .zero
    public var lastBackingScaleFactor: CGFloat = 2.0

    public init() {}

    public var isShowingOriginalOnly: Bool {
        isHoldingOriginal || isFlickerShowingOriginal
    }

    public func resetView() {
        zoomPreset = .fit
        zoomScale = 1.0
        panOffset = .zero
    }

    public func applyZoomPreset(
        _ preset: ViewportZoomPreset,
        imagePixelSize: CGSize,
        viewportPointSize: CGSize,
        backingScaleFactor: CGFloat
    ) {
        zoomPreset = preset
        guard let multiplier = preset.numericMultiplier,
              imagePixelSize.width > 0, imagePixelSize.height > 0,
              viewportPointSize.width > 0, viewportPointSize.height > 0 else {
            zoomScale = 1.0
            panOffset = .zero
            return
        }
        // Physical Retina pixel mapping: 1:1 means 1 output pixel == 1 physical display pixel
        let vpPxW = viewportPointSize.width * max(1.0, backingScaleFactor)
        let vpPxH = viewportPointSize.height * max(1.0, backingScaleFactor)
        let fitScaleX = vpPxW / imagePixelSize.width
        let fitScaleY = vpPxH / imagePixelSize.height
        let fitScale = min(fitScaleX, fitScaleY)
        let neededZoom = max(0.25, min(16.0, multiplier / max(fitScale, 1e-4)))
        zoomScale = neededZoom
        clampPan()
    }

    public func nudgePan(dxFraction: CGFloat, dyFraction: CGFloat) {
        guard zoomScale > 1.001 else { return }
        panOffset.width += dxFraction / zoomScale
        panOffset.height += dyFraction / zoomScale
        clampPan()
    }

    public func clampPan() {
        let limit = max(0.0, (zoomScale - 1.0) / max(2.0 * zoomScale, 1e-4))
        panOffset.width = min(max(panOffset.width, -limit), limit)
        panOffset.height = min(max(panOffset.height, -limit), limit)
    }

    /// Computes exact integer top-left `(x, y)` in source pixel coordinates for a single 1024² output tile crop.
    public func previewCropPixelOrigin(inputWidth: Int, inputHeight: Int, scale: Int) -> (x: Int, y: Int, cropW: Int, cropH: Int) {
        let tileInSide = max(1, 1024 / max(1, scale))
        let cropW = min(inputWidth, tileInSide)
        let cropH = min(inputHeight, tileInSide)
        let centerX = Int((previewCropCenterNorm.x * CGFloat(inputWidth)).rounded())
        let centerY = Int((previewCropCenterNorm.y * CGFloat(inputHeight)).rounded())
        let originX = min(max(0, centerX - cropW / 2), max(0, inputWidth - cropW))
        let originY = min(max(0, centerY - cropH / 2), max(0, inputHeight - cropH))
        return (originX, originY, cropW, cropH)
    }
}
