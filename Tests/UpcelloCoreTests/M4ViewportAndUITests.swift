import CoreGraphics
import Foundation
import Testing
import UpcelloCore
import UpcelloUI

@Suite("Upcello M4 Viewport Math, Motion & Display CGImage Tests")
struct M4ViewportAndUITests {
    @Test("ViewportInspectionState computes exact 1:1 physical Retina zoom and clamps pan")
    @MainActor
    func physicalRetinaZoomAndPanClamping() {
        let vp = ViewportInspectionState()
        #expect(vp.zoomPreset == .fit)
        #expect(vp.zoomScale == 1.0)
        #expect(!vp.isShowingOriginalOnly)

        // 4096x4096 image displayed in 1024x1024 pt viewport at 2x Retina (2048x2048 physical px)
        // Fit scale = 2048/4096 = 0.5 -> 1:1 physical pixels requires zoomScale = 2.0
        vp.applyZoomPreset(
            .oneToOne,
            imagePixelSize: CGSize(width: 4096, height: 4096),
            viewportPointSize: CGSize(width: 1024, height: 1024),
            backingScaleFactor: 2.0
        )
        #expect(abs(vp.zoomScale - 2.0) < 1e-4)

        // Pan clamping at zoomScale = 2.0 -> exact shader limit = (zoom - 1) / (2 * zoom) = 0.25
        vp.nudgePan(dxFraction: 10.0, dyFraction: -10.0)
        #expect(abs(vp.panOffset.width - 0.25) < 1e-4)
        #expect(abs(vp.panOffset.height - (-0.25)) < 1e-4)

        // Pan clamping at 16x -> (16 - 1) / 32 = 0.46875 (never lets image drift off-screen!)
        vp.zoomScale = 16.0
        vp.nudgePan(dxFraction: 100.0, dyFraction: -100.0)
        #expect(abs(vp.panOffset.width - 0.46875) < 1e-4)
        #expect(abs(vp.panOffset.height - (-0.46875)) < 1e-4)

        // Hold-to-compare and flicker A/B flags
        vp.isHoldingOriginal = true
        #expect(vp.isShowingOriginalOnly)
        vp.isHoldingOriginal = false
        vp.isFlickerShowingOriginal = true
        #expect(vp.isShowingOriginalOnly)

        vp.resetView()
        #expect(vp.zoomPreset == .fit)
        #expect(vp.zoomScale == 1.0)
        #expect(vp.panOffset == .zero)
    }

    @Test("ViewportInspectionState previewCropPixelOrigin clamps cleanly to image bounds")
    @MainActor
    func previewCropOriginClamping() {
        let vp = ViewportInspectionState()
        // 1000x800 image at 4x -> lqTileSize = 256
        vp.previewCropCenterNorm = CGPoint(x: 0.5, y: 0.5)
        let center = vp.previewCropPixelOrigin(inputWidth: 1000, inputHeight: 800, scale: 4)
        #expect(center.cropW == 256 && center.cropH == 256)
        #expect(center.x == 500 - 128)
        #expect(center.y == 400 - 128)

        // Far bottom-right corner clamps cleanly within [0, inputWidth - cropW]
        vp.previewCropCenterNorm = CGPoint(x: 1.0, y: 1.0)
        let corner = vp.previewCropPixelOrigin(inputWidth: 1000, inputHeight: 800, scale: 4)
        #expect(corner.x == 1000 - 256)
        #expect(corner.y == 800 - 256)

        // Image smaller than lqTileSize returns exact image size at (0, 0)
        let small = vp.previewCropPixelOrigin(inputWidth: 180, inputHeight: 120, scale: 4)
        #expect(small.x == 0 && small.y == 0 && small.cropW == 180 && small.cropH == 120)
    }

    @Test("UpcelloTheme.Motion honors Reduce Motion spatial vs dissolve split")
    func reduceMotionContract() {
        #expect(UpcelloTheme.Motion.animation(for: .spatial, reduceMotion: false) != nil)
        #expect(UpcelloTheme.Motion.animation(for: .spatial, reduceMotion: true) == nil)
        #expect(UpcelloTheme.Motion.animation(for: .dissolve, reduceMotion: true) != nil)
    }

    @Test("UpcelloImageIO.makeDisplayCGImage produces Display P3 image in memory without disk I/O")
    func displayCGImageInMemory() throws {
        let p3 = try #require(CGColorSpace(name: CGColorSpace.displayP3))
        let w = 32
        let h = 24
        let rgb = [Float](repeating: 0.5, count: w * h * 3)
        let cg = try UpcelloImageIO.makeDisplayCGImage(rgbHWC: rgb, alphaPlane: nil, width: w, height: h, colorSpace: p3)
        #expect(cg.width == w)
        #expect(cg.height == h)
        #expect(cg.colorSpace?.name == CGColorSpace.displayP3)
    }
}
