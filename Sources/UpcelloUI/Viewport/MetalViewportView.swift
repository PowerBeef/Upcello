import CoreGraphics
import Metal
import MetalKit
import SwiftUI
import UpcelloPolicies

#if os(macOS)
import AppKit
private typealias PlatformViewRepresentable = NSViewRepresentable
#else
import UIKit
private typealias PlatformViewRepresentable = UIViewRepresentable
#endif

/// GPU uniform layout shared identically between Swift and the inline Metal darkroom shader.
private struct DarkroomViewportUniforms {
    var viewportAspect: Float
    var imageAspect: Float
    var zoomScale: Float
    var wipePosition: Float
    var panX: Float
    var panY: Float
    var showOriginalOnly: UInt32
    var hasAfterTexture: UInt32
    var isPreviewOverlay: UInt32
    var useNearestBaseline: UInt32
    var surroundR: Float
    var surroundG: Float
    var surroundB: Float
    var _pad0: Float
    // Normalized preview crop rect [x, y, w, h] in [0, 1] image UV space when showing a 1-tile preview crop
    var previewRectX: Float
    var previewRectY: Float
    var previewRectW: Float
    var previewRectH: Float
    var beforeTexWidth: Float
    var beforeTexHeight: Float
}

private let kDarkroomDisplayShaderMSL = """
#include <metal_stdlib>
using namespace metal;

struct ViewportUniforms {
    float viewportAspect;
    float imageAspect;
    float zoomScale;
    float wipePosition;
    float panX;
    float panY;
    uint showOriginalOnly;
    uint hasAfterTexture;
    uint isPreviewOverlay;
    uint useNearestBaseline;
    float surroundR;
    float surroundG;
    float surroundB;
    float _pad0;
    float previewRectX;
    float previewRectY;
    float previewRectW;
    float previewRectH;
    float beforeTexWidth;
    float beforeTexHeight;
};

struct VertexOut {
    float4 position [[position]];
    float2 screenUV;
};

vertex VertexOut upcello_darkroom_vs(uint vid [[vertex_id]]) {
    constexpr float2 positions[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    VertexOut out;
    float2 p = positions[vid];
    out.position = float4(p, 0.0, 1.0);
    out.screenUV = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

static inline float keys_cubic_w(float x) {
    float ax = fabs(x);
    constexpr float a = -0.75f;
    if (ax < 1.0f) {
        return ((a + 2.0f) * ax - (a + 3.0f)) * ax * ax + 1.0f;
    } else if (ax < 2.0f) {
        return ((a * ax - 5.0f * a) * ax + 8.0f * a) * ax - 4.0f * a;
    }
    return 0.0f;
}

static inline float4 sample_keys_bicubic(texture2d<float> tex, float2 uv, float2 texSize) {
    constexpr sampler clampPt(address::clamp_to_edge, filter::nearest);
    float2 coord = uv * texSize - 0.5f;
    float2 base = floor(coord);
    float2 f = coord - base;

    float wx[4];
    float wy[4];
    for (int i = 0; i < 4; ++i) {
        wx[i] = keys_cubic_w(float(i - 1) - f.x);
        wy[i] = keys_cubic_w(float(i - 1) - f.y);
    }

    float4 accum = float4(0.0f);
    float wsum = 0.0f;
    for (int j = 0; j < 4; ++j) {
        float y = (base.y + float(j - 1) + 0.5f) / texSize.y;
        for (int i = 0; i < 4; ++i) {
            float x = (base.x + float(i - 1) + 0.5f) / texSize.x;
            float w = wx[i] * wy[j];
            accum += tex.sample(clampPt, float2(x, y)) * w;
            wsum += w;
        }
    }
    return clamp(accum / max(wsum, 1e-6f), 0.0f, 1.0f);
}

fragment float4 upcello_darkroom_fs(
    VertexOut in [[stage_in]],
    constant ViewportUniforms& u [[buffer(0)]],
    texture2d<float> beforeTex [[texture(0)]],
    texture2d<float> afterTex [[texture(1)]]
) {
    constexpr sampler linearSampler(address::clamp_to_edge, filter::linear, mip_filter::none);
    constexpr sampler nearestSampler(address::clamp_to_edge, filter::nearest, mip_filter::none);

    float4 bg = float4(u.surroundR, u.surroundG, u.surroundB, 1.0f);

    // Map screenUV [0,1]^2 -> aspect-correct imageUV [0,1]^2 with zoom and pan
    float2 centered = (in.screenUV - 0.5f) / max(u.zoomScale, 0.05f) - float2(u.panX, u.panY);
    float2 scaleToImg = float2(1.0f, 1.0f);
    if (u.viewportAspect > u.imageAspect) {
        scaleToImg.x = u.viewportAspect / max(u.imageAspect, 1e-4f);
    } else {
        scaleToImg.y = max(u.imageAspect, 1e-4f) / max(u.viewportAspect, 1e-4f);
    }
    float2 imgUV = centered * scaleToImg + 0.5f;

    if (imgUV.x < 0.0f || imgUV.x > 1.0f || imgUV.y < 0.0f || imgUV.y > 1.0f) {
        return bg;
    }

    float4 beforeCol = (u.useNearestBaseline != 0)
        ? beforeTex.sample(nearestSampler, imgUV)
        : sample_keys_bicubic(beforeTex, imgUV, float2(u.beforeTexWidth, u.beforeTexHeight));

    // Porter-Duff source-over composite for premultiplied textures over opaque neutral matte surround
    float3 beforeOut = clamp(beforeCol.rgb, 0.0f, beforeCol.a) + bg.rgb * (1.0f - beforeCol.a);

    if (u.hasAfterTexture == 0 || u.showOriginalOnly != 0) {
        return float4(beforeOut, 1.0f);
    }

    bool rightOfWipe = (in.screenUV.x >= u.wipePosition);
    if (!rightOfWipe) {
        return float4(beforeOut, 1.0f);
    }

    if (u.isPreviewOverlay != 0) {
        // Only substitute afterTex inside the preview crop rectangle
        float2 rel = (imgUV - float2(u.previewRectX, u.previewRectY)) / max(float2(u.previewRectW, u.previewRectH), float2(1e-5f));
        if (rel.x < 0.0f || rel.x > 1.0f || rel.y < 0.0f || rel.y > 1.0f) {
            return float4(beforeOut, 1.0f);
        }
        float4 afterCol = afterTex.sample(linearSampler, rel);
        float3 afterOut = clamp(afterCol.rgb, 0.0f, afterCol.a) + bg.rgb * (1.0f - afterCol.a);
        return float4(afterOut, 1.0f);
    } else {
        float4 afterCol = afterTex.sample(linearSampler, imgUV);
        float3 afterOut = clamp(afterCol.rgb, 0.0f, afterCol.a) + bg.rgb * (1.0f - afterCol.a);
        return float4(afterOut, 1.0f);
    }
}
"""

/// Native 120 Hz Metal darkroom renderer backed by `MTKView` / `CAMetalLayer`.
/// Runs zero GPU cycles when idle (`isPaused = true`, `enableSetNeedsDisplay = true`) and
/// renders instantaneously at up to 120 Hz during wipe, pan, zoom, and flicker interactions.
public struct MetalDarkroomSurface: PlatformViewRepresentable {
    public let beforeImage: CGImage?
    public let afterImage: CGImage?
    public let isPreviewOverlay: Bool
    public let previewNormalizedRect: CGRect
    public let wipePosition: CGFloat
    public let showOriginalOnly: Bool
    public let zoomScale: CGFloat
    public let panOffset: CGSize
    public let baselineFilter: BaselineFilterMode
    public let useProofingGraySurround: Bool

    public init(
        beforeImage: CGImage?,
        afterImage: CGImage?,
        isPreviewOverlay: Bool,
        previewNormalizedRect: CGRect,
        wipePosition: CGFloat,
        showOriginalOnly: Bool,
        zoomScale: CGFloat,
        panOffset: CGSize,
        baselineFilter: BaselineFilterMode,
        useProofingGraySurround: Bool
    ) {
        self.beforeImage = beforeImage
        self.afterImage = afterImage
        self.isPreviewOverlay = isPreviewOverlay
        self.previewNormalizedRect = previewNormalizedRect
        self.wipePosition = wipePosition
        self.showOriginalOnly = showOriginalOnly
        self.zoomScale = zoomScale
        self.panOffset = panOffset
        self.baselineFilter = baselineFilter
        self.useProofingGraySurround = useProofingGraySurround
    }

    public func makeCoordinator() -> DarkroomMetalCoordinator {
        DarkroomMetalCoordinator()
    }

    #if os(macOS)
    public func makeNSView(context: Context) -> MTKView {
        let view = MTKView()
        configure(view: view, coordinator: context.coordinator)
        return view
    }

    public func updateNSView(_ nsView: MTKView, context: Context) {
        applyState(to: nsView, coordinator: context.coordinator)
    }
    #else
    public func makeUIView(context: Context) -> MTKView {
        let view = MTKView()
        configure(view: view, coordinator: context.coordinator)
        return view
    }

    public func updateUIView(_ uiView: MTKView, context: Context) {
        applyState(to: uiView, coordinator: context.coordinator)
    }
    #endif

    private func configure(view: MTKView, coordinator: DarkroomMetalCoordinator) {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        view.device = device
        view.preferredFramesPerSecond = 120
        view.enableSetNeedsDisplay = true
        view.isPaused = true
        view.colorPixelFormat = .bgra8Unorm
        view.framebufferOnly = true
        #if os(macOS)
        view.colorspace = CGColorSpace(name: CGColorSpace.displayP3)
        if let metalLayer = view.layer as? CAMetalLayer {
            metalLayer.colorspace = CGColorSpace(name: CGColorSpace.displayP3)
        }
        #else
        if let metalLayer = view.layer as? CAMetalLayer {
            metalLayer.colorspace = CGColorSpace(name: CGColorSpace.displayP3)
        }
        #endif
        coordinator.setup(device: device, pixelFormat: view.colorPixelFormat)
        view.delegate = coordinator
        applyState(to: view, coordinator: coordinator)
    }

    private func applyState(to view: MTKView, coordinator: DarkroomMetalCoordinator) {
        coordinator.updateTextures(before: beforeImage, after: afterImage)
        coordinator.isPreviewOverlay = isPreviewOverlay
        coordinator.previewRect = previewNormalizedRect
        coordinator.wipePosition = Float(wipePosition)
        coordinator.showOriginalOnly = showOriginalOnly
        coordinator.zoomScale = Float(zoomScale)
        coordinator.panOffset = panOffset
        coordinator.useNearestBaseline = (baselineFilter == .nearest)
        coordinator.useProofingGraySurround = useProofingGraySurround
        #if os(macOS)
        view.needsDisplay = true
        #else
        view.setNeedsDisplay()
        #endif
    }
}

@MainActor
public final class DarkroomMetalCoordinator: NSObject, MTKViewDelegate {
    private var device: MTLDevice?
    private var commandQueue: MTLCommandQueue?
    private var pipelineState: MTLRenderPipelineState?
    private var textureLoader: MTKTextureLoader?

    private var cachedBeforeImage: CGImage?
    private var cachedAfterImage: CGImage?
    private var beforeTexture: MTLTexture?
    private var afterTexture: MTLTexture?

    fileprivate var isPreviewOverlay = false
    fileprivate var previewRect: CGRect = CGRect(x: 0, y: 0, width: 1, height: 1)
    fileprivate var wipePosition: Float = 0.5
    fileprivate var showOriginalOnly = false
    fileprivate var zoomScale: Float = 1.0
    fileprivate var panOffset: CGSize = .zero
    fileprivate var useNearestBaseline = false
    fileprivate var useProofingGraySurround = false

    func setup(device: MTLDevice, pixelFormat: MTLPixelFormat) {
        self.device = device
        self.commandQueue = device.makeCommandQueue()
        self.textureLoader = MTKTextureLoader(device: device)

        do {
            let library = try device.makeLibrary(source: kDarkroomDisplayShaderMSL, options: nil)
            guard let vs = library.makeFunction(name: "upcello_darkroom_vs"),
                  let fs = library.makeFunction(name: "upcello_darkroom_fs") else {
                return
            }
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = vs
            desc.fragmentFunction = fs
            desc.colorAttachments[0].pixelFormat = pixelFormat
            self.pipelineState = try device.makeRenderPipelineState(descriptor: desc)
        } catch {
            // If shader creation fails on unsupported hardware, MTKView gracefully clears to darkroom matte.
            self.pipelineState = nil
        }
    }

    func updateTextures(before: CGImage?, after: CGImage?) {
        if before !== cachedBeforeImage {
            cachedBeforeImage = before
            beforeTexture = before.flatMap { loadDisplayP3Texture(from: $0) }
        }
        if after !== cachedAfterImage {
            cachedAfterImage = after
            afterTexture = after.flatMap { loadDisplayP3Texture(from: $0) }
        }
    }

    private func loadDisplayP3Texture(from cgImage: CGImage) -> MTLTexture? {
        guard let loader = textureLoader else { return nil }
        let options: [MTKTextureLoader.Option: Any] = [
            .SRGB: false,
            .textureUsage: MTLTextureUsage.shaderRead.rawValue,
            .textureStorageMode: MTLStorageMode.private.rawValue,
        ]
        // Convert to Display P3 8-bit premultiplied RGBA if source is non-P3, non-8-bit, or non-premultiplied.
        let prepared = Self.normalizeToDisplayP3IfNeeded(cgImage)
        return try? loader.newTexture(cgImage: prepared, options: options)
    }

    private static func normalizeToDisplayP3IfNeeded(_ image: CGImage) -> CGImage {
        let isPremultOrOpaque = (image.alphaInfo == .premultipliedLast || image.alphaInfo == .noneSkipLast)
        if let cs = image.colorSpace,
           cs.name == CGColorSpace.displayP3,
           image.bitsPerComponent == 8,
           image.bitsPerPixel == 32,
           isPremultOrOpaque {
            return image
        }
        let w = image.width
        let h = image.height
        guard w > 0, h > 0,
              let p3 = CGColorSpace(name: CGColorSpace.displayP3) else {
            return image
        }
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
        guard let ctx = unsafe CGContext(
            data: nil,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: p3,
            bitmapInfo: bitmapInfo
        ) else {
            return image
        }
        ctx.interpolationQuality = .high
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        return ctx.makeImage() ?? image
    }

    public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        #if os(macOS)
        view.needsDisplay = true
        #else
        view.setNeedsDisplay()
        #endif
    }

    public func draw(in view: MTKView) {
        let bgR: Double = useProofingGraySurround ? 0.071 : 0.051
        let bgG: Double = useProofingGraySurround ? 0.071 : 0.055
        let bgB: Double = useProofingGraySurround ? 0.078 : 0.071
        view.clearColor = MTLClearColor(red: bgR, green: bgG, blue: bgB, alpha: 1.0)

        guard let queue = commandQueue,
              let rpd = view.currentRenderPassDescriptor,
              let drawable = view.currentDrawable,
              let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeRenderCommandEncoder(descriptor: rpd) else {
            return
        }

        if let pso = pipelineState, let beforeTex = beforeTexture {
            let drawableW = max(1.0, Float(view.drawableSize.width))
            let drawableH = max(1.0, Float(view.drawableSize.height))
            let imgW = max(1.0, Float(beforeTex.width))
            let imgH = max(1.0, Float(beforeTex.height))

            var uniforms = DarkroomViewportUniforms(
                viewportAspect: drawableW / drawableH,
                imageAspect: imgW / imgH,
                zoomScale: zoomScale,
                wipePosition: wipePosition,
                panX: Float(panOffset.width),
                panY: Float(panOffset.height),
                showOriginalOnly: showOriginalOnly ? 1 : 0,
                hasAfterTexture: (afterTexture != nil) ? 1 : 0,
                isPreviewOverlay: isPreviewOverlay ? 1 : 0,
                useNearestBaseline: useNearestBaseline ? 1 : 0,
                surroundR: Float(bgR),
                surroundG: Float(bgG),
                surroundB: Float(bgB),
                _pad0: 0,
                previewRectX: Float(previewRect.origin.x),
                previewRectY: Float(previewRect.origin.y),
                previewRectW: Float(previewRect.size.width),
                previewRectH: Float(previewRect.size.height),
                beforeTexWidth: imgW,
                beforeTexHeight: imgH
            )

            enc.setRenderPipelineState(pso)
            unsafe enc.setFragmentBytes(&uniforms, length: MemoryLayout<DarkroomViewportUniforms>.stride, index: 0)
            enc.setFragmentTexture(beforeTex, index: 0)
            enc.setFragmentTexture(afterTexture ?? beforeTex, index: 1)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }

        enc.endEncoding()
        cmd.present(drawable)
        cmd.commit()
    }
}

/// Complete darkroom canvas with 120 Hz Metal surface, interactive split-curtain wipe handle,
/// pan/zoom gestures, tile grid overlay, active tile progress bracket, preview crop reticle,
/// and compact GatedGlass inspection HUD on a strictly neutral matte surround.
public struct DarkroomCanvasView: View {
    @Bindable public var state: ViewportInspectionState
    public let beforeImage: CGImage?
    public let afterImage: CGImage?
    public let isPreviewOverlay: Bool
    public let previewNormalizedRect: CGRect
    public let tilePlan: TileGridPlan?
    public let isProcessing: Bool
    public let completedTiles: Int
    public let totalTiles: Int
    public let activeTileMs: Double?
    public let scaleFactor: Int
    public let showProcessingPill: Bool

    @Environment(\.displayScale) private var displayScale
    @State private var panGestureBaseline: CGSize?
    @State private var zoomGestureBaseline: CGFloat?
    @State private var reticleDragBaseline: CGPoint?

    public init(
        state: ViewportInspectionState,
        beforeImage: CGImage?,
        afterImage: CGImage?,
        isPreviewOverlay: Bool = false,
        previewNormalizedRect: CGRect = CGRect(x: 0, y: 0, width: 1, height: 1),
        tilePlan: TileGridPlan? = nil,
        isProcessing: Bool = false,
        completedTiles: Int = 0,
        totalTiles: Int = 0,
        activeTileMs: Double? = nil,
        scaleFactor: Int = 4,
        showProcessingPill: Bool = true
    ) {
        self.state = state
        self.beforeImage = beforeImage
        self.afterImage = afterImage
        self.isPreviewOverlay = isPreviewOverlay
        self.previewNormalizedRect = previewNormalizedRect
        self.tilePlan = tilePlan
        self.isProcessing = isProcessing
        self.completedTiles = completedTiles
        self.totalTiles = totalTiles
        self.activeTileMs = activeTileMs
        self.scaleFactor = scaleFactor
        self.showProcessingPill = showProcessingPill
    }

    public var body: some View {
        let surroundColor = state.useProofingGraySurround
            ? UpcelloTheme.Surface.proofingNeutral
            : UpcelloTheme.Surface.card

        GeometryReader { geo in
            let vpSize = geo.size
            let effectiveOutputSize: CGSize = {
                if let plan = tilePlan {
                    return CGSize(width: CGFloat(plan.outputSize.width), height: CGFloat(plan.outputSize.height))
                }
                if !isPreviewOverlay, let after = afterImage {
                    return CGSize(width: CGFloat(after.width), height: CGFloat(after.height))
                }
                return CGSize(
                    width: CGFloat((beforeImage?.width ?? 1) * max(1, scaleFactor)),
                    height: CGFloat((beforeImage?.height ?? 1) * max(1, scaleFactor))
                )
            }()
            let beforePixelSize = CGSize(
                width: CGFloat(beforeImage?.width ?? 1),
                height: CGFloat(beforeImage?.height ?? 1)
            )
            let imgFrame = imageFrameInViewport(viewport: vpSize, imageSize: beforePixelSize)

            ZStack {
                surroundColor
                    .ignoresSafeArea()

                MetalDarkroomSurface(
                    beforeImage: beforeImage,
                    afterImage: afterImage,
                    isPreviewOverlay: isPreviewOverlay,
                    previewNormalizedRect: previewNormalizedRect,
                    wipePosition: state.wipePosition,
                    showOriginalOnly: state.isShowingOriginalOnly,
                    zoomScale: state.zoomScale,
                    panOffset: state.panOffset,
                    baselineFilter: state.baselineFilter,
                    useProofingGraySurround: state.useProofingGraySurround
                )
                .contentShape(Rectangle())
                .gesture(panGesture(viewportSize: vpSize))
                .gesture(magnifyGesture())

                // Tile grid & active processing tile bracket
                if let plan = tilePlan, (state.showTileGrid || isProcessing), imgFrame.width > 8, imgFrame.height > 8 {
                    tileGridOverlay(plan: plan, imageFrame: imgFrame)
                        .allowsHitTesting(false)
                }

                // 1-tile preview crop draggable reticle
                if state.showPreviewCropReticle, beforeImage != nil, imgFrame.width > 8, imgFrame.height > 8 {
                    previewCropReticleOverlay(imageFrame: imgFrame, inputPixelSize: beforePixelSize)
                }

                // Interactive split-curtain wipe divider & Liquid Glass grip
                if afterImage != nil && !state.isShowingOriginalOnly {
                    splitCurtainOverlay(viewportSize: vpSize)
                }

                // Top-left Original / Top-center Inspection HUD / Top-right Upcello comparison tags
                let isNarrowViewport = vpSize.width < 560
                VStack(spacing: 8) {
                    if isNarrowViewport {
                        inspectionHUD(viewportSize: vpSize, outputPixelSize: effectiveOutputSize, compact: true)
                            .padding(.horizontal, 12)
                            .padding(.top, 8)

                        HStack(alignment: .center) {
                            if afterImage != nil {
                                if state.isShowingOriginalOnly {
                                    cornerPill("Original (\(state.baselineFilter.rawValue))", tint: UpcelloTheme.Brand.glacier)
                                } else {
                                    cornerPill("Original", tint: UpcelloTheme.Text.secondary)
                                }
                            } else if beforeImage != nil {
                                cornerPill("Source", tint: UpcelloTheme.Text.secondary)
                            }
                            Spacer()
                            if showProcessingPill && isProcessing && totalTiles > 0 {
                                processingProgressPill
                            } else if afterImage != nil && !state.isShowingOriginalOnly {
                                cornerPill(
                                    isPreviewOverlay ? "1-Tile Preview · Upcello" : "Upcello",
                                    tint: UpcelloTheme.Brand.prism
                                )
                            }
                        }
                        .padding(.horizontal, 14)
                    } else {
                        ZStack {
                            HStack(alignment: .center) {
                                if afterImage != nil {
                                    if state.isShowingOriginalOnly {
                                        cornerPill("Original (\(state.baselineFilter.rawValue))", tint: UpcelloTheme.Brand.glacier)
                                    } else {
                                        cornerPill("Original", tint: UpcelloTheme.Text.secondary)
                                    }
                                } else if beforeImage != nil {
                                    cornerPill("Source", tint: UpcelloTheme.Text.secondary)
                                }

                                Spacer()

                                if afterImage != nil && !state.isShowingOriginalOnly {
                                    cornerPill(
                                        isPreviewOverlay ? "1-Tile Preview · Upcello" : "Upcello",
                                        tint: UpcelloTheme.Brand.prism
                                    )
                                }
                            }

                            inspectionHUD(viewportSize: vpSize, outputPixelSize: effectiveOutputSize, compact: false)
                        }
                        .padding(.horizontal, 16)
                        .padding(.top, 12)
                    }

                    Spacer()

                    // Live processing progress pill (when dock is collapsed) or mini-map navigator
                    HStack(alignment: .bottom) {
                        if !isNarrowViewport && showProcessingPill && isProcessing && totalTiles > 0 {
                            processingProgressPill
                        }
                        Spacer()
                        if state.zoomScale > 1.25 {
                            miniMapNavigator(viewportSize: vpSize, imageSize: beforePixelSize)
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.bottom, 12)
                }
            }
            .onAppear {
                state.lastViewportPointSize = vpSize
                state.lastBackingScaleFactor = displayScale
            }
            .onChange(of: vpSize) { _, newSize in
                state.lastViewportPointSize = newSize
            }
            .onChange(of: displayScale) { _, newScale in
                state.lastBackingScaleFactor = newScale
            }
        }
    }

    private func imageFrameInViewport(viewport: CGSize, imageSize: CGSize) -> CGRect {
        guard viewport.width > 0, viewport.height > 0, imageSize.width > 0, imageSize.height > 0 else {
            return .zero
        }
        let vpAspect = viewport.width / viewport.height
        let imgAspect = imageSize.width / imageSize.height
        let baseW: CGFloat
        let baseH: CGFloat
        if vpAspect > imgAspect {
            baseH = viewport.height
            baseW = baseH * imgAspect
        } else {
            baseW = viewport.width
            baseH = baseW / imgAspect
        }
        let scaledW = baseW * state.zoomScale
        let scaledH = baseH * state.zoomScale
        let cx = viewport.width * 0.5 + state.panOffset.width * viewport.width * state.zoomScale
        let cy = viewport.height * 0.5 + state.panOffset.height * viewport.height * state.zoomScale
        return CGRect(x: cx - scaledW * 0.5, y: cy - scaledH * 0.5, width: scaledW, height: scaledH)
    }

    private func splitCurtainOverlay(viewportSize: CGSize) -> some View {
        let clampedPos = min(max(state.wipePosition, 0.03), 0.97)
        let x = viewportSize.width * clampedPos

        return ZStack {
            Rectangle()
                .fill(UpcelloTheme.Text.primary.opacity(0.75))
                .frame(width: 1.0, height: viewportSize.height)
                .shadow(color: Color.black.opacity(0.65), radius: 2, x: 0, y: 0)
                .position(x: x, y: viewportSize.height * 0.5)
                .allowsHitTesting(false)

            // Liquid Glass / GatedGlass grab handle with generous touch hit area
            ZStack {
                HStack(spacing: 4) {
                    Image(systemName: "chevron.left")
                    Image(systemName: "chevron.right")
                }
                .font(.system(size: 10, weight: .bold))
                .foregroundStyle(UpcelloTheme.Text.primary)
                .frame(width: 34, height: 34)
                .upcelloGatedGlass(cornerRadius: 17, gatedFill: UpcelloTheme.Surface.stage)
                .shadow(color: Color.black.opacity(0.45), radius: 6, x: 0, y: 2)
            }
            .frame(width: 52, height: 52)
            .contentShape(Rectangle())
            .position(x: x, y: viewportSize.height * 0.5)
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        let raw = min(max(value.location.x / max(1, viewportSize.width), 0.03), 0.97)
                        // Subtle magnetic 50% snap detent
                        if abs(raw - 0.5) < 0.012 {
                            if abs(state.wipePosition - 0.5) >= 0.012 {
                                #if os(macOS)
                                NSHapticFeedbackManager.defaultPerformer.perform(.alignment, performanceTime: .default)
                                #elseif os(iOS)
                                let gen = UIImpactFeedbackGenerator(style: .light)
                                gen.impactOccurred()
                                #endif
                            }
                            state.wipePosition = 0.5
                        } else {
                            state.wipePosition = raw
                        }
                    }
            )
            .accessibilityLabel("Split comparison divider")
            .accessibilityValue("\(Int((state.wipePosition * 100).rounded())) percent")
        }
    }

    private func tileGridOverlay(plan: TileGridPlan, imageFrame: CGRect) -> some View {
        let activeIdx = isProcessing ? min(completedTiles, max(0, plan.totalTiles - 1)) : -1
        let workW = CGFloat(max(1, plan.workingInputSize.width))
        let workH = CGFloat(max(1, plan.workingInputSize.height))
        let lqTileSide = CGFloat(max(1, TileGridPlanner.hrTileSize / max(1, plan.scale)))

        return Canvas { context, _ in
            for tile in plan.tiles {
                let x0 = CGFloat(tile.lqOriginX) / workW
                let y0 = CGFloat(tile.lqOriginY) / workH
                let x1 = min(1.0, CGFloat(tile.lqOriginX) / workW + lqTileSide / workW)
                let y1 = min(1.0, CGFloat(tile.lqOriginY) / workH + lqTileSide / workH)
                let rect = CGRect(
                    x: imageFrame.minX + x0 * imageFrame.width,
                    y: imageFrame.minY + y0 * imageFrame.height,
                    width: max(2, (x1 - x0) * imageFrame.width),
                    height: max(2, (y1 - y0) * imageFrame.height)
                )
                if tile.index == activeIdx {
                    context.stroke(
                        Path(rect.insetBy(dx: 1, dy: 1)),
                        with: .color(UpcelloTheme.Brand.gold),
                        lineWidth: 2.0
                    )
                    context.fill(
                        Path(rect.insetBy(dx: 1, dy: 1)),
                        with: .color(UpcelloTheme.Brand.gold.opacity(0.08))
                    )
                } else if state.showTileGrid {
                    let strokeCol = (isProcessing && tile.index < completedTiles)
                        ? UpcelloTheme.Brand.prism.opacity(0.35)
                        : UpcelloTheme.Brand.silver.opacity(0.28)
                    context.stroke(Path(rect), with: .color(strokeCol), lineWidth: 0.75)
                }
            }
        }
    }

    private func previewCropReticleOverlay(imageFrame: CGRect, inputPixelSize: CGSize) -> some View {
        let inW = max(1, Int(inputPixelSize.width))
        let inH = max(1, Int(inputPixelSize.height))
        let crop = state.previewCropPixelOrigin(inputWidth: inW, inputHeight: inH, scale: scaleFactor)
        let rx = imageFrame.minX + CGFloat(crop.x) / CGFloat(inW) * imageFrame.width
        let ry = imageFrame.minY + CGFloat(crop.y) / CGFloat(inH) * imageFrame.height
        let rw = CGFloat(crop.cropW) / CGFloat(inW) * imageFrame.width
        let rh = CGFloat(crop.cropH) / CGFloat(inH) * imageFrame.height

        return ZStack(alignment: .topLeading) {
            RoundedRectangle(cornerRadius: 4, style: .continuous)
                .strokeBorder(
                    UpcelloTheme.Brand.gold,
                    style: StrokeStyle(lineWidth: 1.6, dash: [6, 4])
                )
                .background(UpcelloTheme.Brand.gold.opacity(0.06))
                .frame(width: max(20, rw), height: max(20, rh))

            Text("1024² Preview Crop · (\(crop.x), \(crop.y))")
                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                .foregroundStyle(UpcelloTheme.Brand.gold)
                .padding(.horizontal, 6)
                .padding(.vertical, 3)
                .background(UpcelloTheme.Surface.card.opacity(0.88), in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                .offset(x: 4, y: 4)
        }
        .position(x: rx + rw * 0.5, y: ry + rh * 0.5)
        .gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { value in
                    if reticleDragBaseline == nil {
                        reticleDragBaseline = state.previewCropCenterNorm
                    }
                    guard let base = reticleDragBaseline else { return }
                    let dx = value.translation.width / max(1, imageFrame.width)
                    let dy = value.translation.height / max(1, imageFrame.height)
                    state.previewCropCenterNorm = CGPoint(
                        x: min(max(base.x + dx, 0.0), 1.0),
                        y: min(max(base.y + dy, 0.0), 1.0)
                    )
                }
                .onEnded { _ in
                    reticleDragBaseline = nil
                }
        )
    }

    private func inspectionHUD(viewportSize: CGSize, outputPixelSize: CGSize, compact: Bool = false) -> some View {
        let hasActiveViewOption = state.useProofingGraySurround || state.baselineFilter == .nearest
            || (compact && (state.showTileGrid || state.showPreviewCropReticle))

        return HStack(spacing: compact ? 3 : 4) {
            ForEach(ViewportZoomPreset.allCases, id: \.self) { preset in
                let active = (state.zoomPreset == preset)
                Button {
                    state.applyZoomPreset(
                        preset,
                        imagePixelSize: outputPixelSize,
                        viewportPointSize: viewportSize,
                        backingScaleFactor: displayScale
                    )
                } label: {
                    Text(preset.rawValue)
                        .font(.system(size: compact ? 12 : 11, weight: .semibold, design: .rounded))
                        .monospacedDigit()
                        .lineLimit(1)
                        .fixedSize(horizontal: true, vertical: false)
                        .foregroundStyle(active ? UpcelloTheme.Text.primary : UpcelloTheme.Text.secondary)
                        .padding(.horizontal, compact ? 10 : 8)
                        .frame(minWidth: compact ? 44 : nil, minHeight: compact ? 36 : 24)
                        .background(
                            active ? UpcelloTheme.Brand.prism.opacity(0.24) : Color.clear,
                            in: RoundedRectangle(cornerRadius: 7, style: .continuous)
                        )
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }

            Divider()
                .frame(height: compact ? 18 : 14)
                .overlay(UpcelloTheme.Surface.hairline)
                .padding(.horizontal, 2)

            if !compact {
                hudIconToggle(
                    systemImage: "square.grid.3x3",
                    active: state.showTileGrid,
                    tint: UpcelloTheme.Brand.gold,
                    help: "Toggle Tile Grid (G)"
                ) {
                    state.showTileGrid.toggle()
                }

                hudIconToggle(
                    systemImage: "viewfinder",
                    active: state.showPreviewCropReticle,
                    tint: UpcelloTheme.Brand.gold,
                    help: "Position 1-Tile Preview Crop"
                ) {
                    state.showPreviewCropReticle.toggle()
                }
            }

            Menu {
                if compact {
                    Button {
                        state.showTileGrid.toggle()
                    } label: {
                        Label("Tile Grid", systemImage: state.showTileGrid ? "checkmark" : "square.grid.3x3")
                    }

                    Button {
                        state.showPreviewCropReticle.toggle()
                    } label: {
                        Label("1-Tile Preview Reticle", systemImage: state.showPreviewCropReticle ? "checkmark" : "viewfinder")
                    }

                    Divider()
                }

                Button {
                    state.useProofingGraySurround.toggle()
                } label: {
                    Label(
                        "Neutral Proofing Gray",
                        systemImage: state.useProofingGraySurround ? "checkmark" : "circle.lefthalf.filled"
                    )
                }

                Divider()

                Section("Original Comparison Filter") {
                    Button {
                        state.baselineFilter = .bicubic
                    } label: {
                        if state.baselineFilter == .bicubic {
                            Label("Keys Bicubic", systemImage: "checkmark")
                        } else {
                            Text("Keys Bicubic")
                        }
                    }
                    Button {
                        state.baselineFilter = .nearest
                    } label: {
                        if state.baselineFilter == .nearest {
                            Label("Nearest Neighbor", systemImage: "checkmark")
                        } else {
                            Text("Nearest Neighbor")
                        }
                    }
                }
            } label: {
                Image(systemName: "slider.horizontal.3")
                    .font(.system(size: compact ? 14 : 12, weight: .medium))
                    .foregroundStyle(hasActiveViewOption ? UpcelloTheme.Brand.prism : UpcelloTheme.Text.secondary)
                    .frame(width: compact ? 40 : 26, height: compact ? 36 : 24)
                    .background(
                        hasActiveViewOption ? UpcelloTheme.Brand.prism.opacity(0.18) : Color.clear,
                        in: RoundedRectangle(cornerRadius: 6, style: .continuous)
                    )
                    .contentShape(Rectangle())
            }
            #if os(macOS)
            .buttonStyle(.plain)
            #endif
            .help("Display & Comparison Options")
            .accessibilityLabel("Display and comparison options")
        }
        .padding(.horizontal, compact ? 5 : 6)
        .padding(.vertical, compact ? 4 : 4)
        .upcelloGatedGlass(cornerRadius: compact ? 13 : 11, gatedFill: UpcelloTheme.Surface.stage)
    }

    private func hudIconToggle(
        systemImage: String,
        active: Bool,
        tint: Color,
        help: String,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Image(systemName: systemImage)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(active ? tint : UpcelloTheme.Text.secondary)
                .frame(width: 26, height: 24)
                .background(
                    active ? tint.opacity(0.18) : Color.clear,
                    in: RoundedRectangle(cornerRadius: 6, style: .continuous)
                )
        }
        .buttonStyle(.plain)
        .help(help)
        .accessibilityLabel(help)
    }

    private var processingProgressPill: some View {
        HStack(spacing: 10) {
            ProgressView()
                .controlSize(.small)
                .tint(UpcelloTheme.Brand.gold)
            Text("Tile \(min(completedTiles + 1, totalTiles)) of \(totalTiles)")
                .font(UpcelloTheme.Typography.monoMetric)
                .foregroundStyle(UpcelloTheme.Text.primary)
                .monospacedDigit()
            if let ms = activeTileMs, ms > 0 {
                Text("\((ms / 1000.0).formatted(.number.precision(.fractionLength(2)))) s/tile")
                    .font(UpcelloTheme.Typography.caption)
                    .foregroundStyle(UpcelloTheme.Text.secondary)
                    .monospacedDigit()
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .background(UpcelloTheme.Surface.stage.opacity(0.95), in: Capsule(style: .continuous))
        .overlay(Capsule(style: .continuous).strokeBorder(UpcelloTheme.Brand.gold.opacity(0.45), lineWidth: 0.85))
    }

    private func miniMapNavigator(viewportSize: CGSize, imageSize: CGSize) -> some View {
        let imgAspect = max(0.05, imageSize.width / max(1, imageSize.height))
        let vpAspect = max(0.05, viewportSize.width / max(1, viewportSize.height))
        let scaleToImgX: CGFloat = (vpAspect > imgAspect) ? (vpAspect / imgAspect) : 1.0
        let scaleToImgY: CGFloat = (vpAspect > imgAspect) ? 1.0 : (imgAspect / vpAspect)

        let clampedAspect = max(0.35, min(2.8, imgAspect))
        let mapW: CGFloat = clampedAspect >= 1 ? 104 : 104 * clampedAspect
        let mapH: CGFloat = clampedAspect >= 1 ? 104 / clampedAspect : 104
        let boxW = min(mapW, mapW * scaleToImgX / max(1.0, state.zoomScale))
        let boxH = min(mapH, mapH * scaleToImgY / max(1.0, state.zoomScale))
        let cx = mapW * (0.5 - state.panOffset.width * scaleToImgX)
        let cy = mapH * (0.5 - state.panOffset.height * scaleToImgY)

        return ZStack {
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .fill(UpcelloTheme.Surface.card.opacity(0.92))
                .overlay(
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .strokeBorder(UpcelloTheme.Surface.glassOuterStroke, lineWidth: 0.8)
                )
            RoundedRectangle(cornerRadius: 3, style: .continuous)
                .strokeBorder(UpcelloTheme.Brand.prism, lineWidth: 1.5)
                .background(UpcelloTheme.Brand.prism.opacity(0.16))
                .frame(width: max(10, boxW), height: max(10, boxH))
                .position(x: cx, y: cy)
        }
        .frame(width: mapW, height: mapH)
        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
        .shadow(color: Color.black.opacity(0.45), radius: 6, x: 0, y: 2)
        .accessibilityHidden(true)
    }

    private func cornerPill(_ title: String, tint: Color) -> some View {
        Text(title)
            .font(.system(size: 11, weight: .semibold))
            .foregroundStyle(tint)
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(UpcelloTheme.Surface.card.opacity(0.82), in: Capsule(style: .continuous))
            .overlay(Capsule(style: .continuous).strokeBorder(UpcelloTheme.Surface.hairline, lineWidth: 0.7))
    }

    private func panGesture(viewportSize: CGSize) -> some Gesture {
        DragGesture(minimumDistance: 2)
            .onChanged { value in
                guard state.zoomScale > 1.001 else { return }
                if panGestureBaseline == nil {
                    panGestureBaseline = state.panOffset
                }
                guard let base = panGestureBaseline else { return }
                let dx = value.translation.width / max(1, viewportSize.width * state.zoomScale)
                let dy = value.translation.height / max(1, viewportSize.height * state.zoomScale)
                state.panOffset = CGSize(width: base.width + dx, height: base.height + dy)
                state.clampPan()
            }
            .onEnded { _ in
                panGestureBaseline = nil
            }
    }

    private func magnifyGesture() -> some Gesture {
        MagnifyGesture()
            .onChanged { value in
                if zoomGestureBaseline == nil {
                    zoomGestureBaseline = state.zoomScale
                }
                guard let base = zoomGestureBaseline else { return }
                let nextZoom = min(max(base * value.magnification, 1.0), 16.0)
                state.zoomScale = nextZoom
                state.zoomPreset = (nextZoom <= 1.01) ? .fit : nil
                state.clampPan()
            }
            .onEnded { _ in
                zoomGestureBaseline = nil
            }
    }
}
