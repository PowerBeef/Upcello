import AppKit
import ApplicationServices
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest

enum UpcelloMacTab: String, CaseIterable {
    case studio
    case batch
    case history
    case settings

    var sidebarID: String { "sidebar_\(rawValue)" }
    var screenID: String { "screen_\(rawValue)" }
    var shortcutKey: String {
        switch self {
        case .studio: "1"
        case .batch: "2"
        case .history: "3"
        case .settings: "4"
        }
    }
}

@MainActor
class UpcelloMacUITestCase: XCTestCase {
    var app: XCUIApplication!

    override func setUp() async throws {
        try await super.setUp()
        // Keep test methods synchronous. A failure in an async one deadlocks XCTest with this setting.
        continueAfterFailure = false
        app = XCUIApplication()
        app.launchArguments = [
            "-AppleLanguages", "(en)",
            "-AppleLocale", "en_US",
            "-ApplePersistenceIgnoreState", "YES",
        ]
        app.launch()
        XCTAssertTrue(
            app.windows.firstMatch.waitForExistence(timeout: 20),
            "UpcelloMac must present its main window on launch"
        )
        app.activate()
        XCTAssertTrue(
            waitForCondition(timeout: 12) { self.button("sidebar_studio").exists },
            "Sidebar navigation must appear on launch"
        )
    }

    override func tearDown() async throws {
        if let run = testRun, run.failureCount > 0, let app, app.windows.firstMatch.exists {
            attachScreenshot(named: "failure-\(name)")
        }
        app?.terminate()
        app = nil
        try await super.tearDown()
    }

    // MARK: - Element Queries & Waits

    func element(_ id: String, type: XCUIElement.ElementType = .any) -> XCUIElement {
        app.descendants(matching: type).matching(identifier: id).firstMatch
    }

    func button(_ id: String) -> XCUIElement {
        app.buttons.matching(identifier: id).firstMatch
    }

    @discardableResult
    func waitForCondition(timeout: TimeInterval = 10, pollInterval: TimeInterval = 0.1, _ condition: () -> Bool) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if condition() { return true }
            RunLoop.current.run(until: Date().addingTimeInterval(pollInterval))
        }
        return condition()
    }

    // MARK: - Navigation Helpers

    func navigate(to tab: UpcelloMacTab, viaShortcut: Bool = false) {
        let sidebarBtn = button(tab.sidebarID)
        let screen = element(tab.screenID)
        XCTAssertTrue(sidebarBtn.waitForExistence(timeout: 10), "Sidebar item \(tab.sidebarID) must exist")

        if viaShortcut {
            app.typeKey(tab.shortcutKey, modifierFlags: .command)
        } else {
            sidebarBtn.click()
        }

        XCTAssertTrue(
            waitForCondition(timeout: 8) { screen.exists },
            "Screen \(tab.screenID) must appear after navigating to \(tab.rawValue)"
        )
    }

    func openSettingsOverview() {
        navigate(to: .settings)
        let back = button("settings_backButton")
        if back.exists && back.isHittable {
            back.click()
        }
        XCTAssertTrue(
            button("settings_category_modelsStorage").waitForExistence(timeout: 8),
            "Settings overview categories must be visible"
        )
    }

    func openSettingsCategory(_ rawValue: String) {
        openSettingsOverview()
        let row = button("settings_category_\(rawValue)")
        XCTAssertTrue(row.waitForExistence(timeout: 8), "Category row settings_category_\(rawValue) must exist")
        row.click()
        XCTAssertTrue(
            element("settings_detail_\(rawValue)").waitForExistence(timeout: 8),
            "Category detail settings_detail_\(rawValue) must open"
        )
    }

    // MARK: - Responsive Window Sizing (Accessibility AX API)

    @discardableResult
    func resizeMainWindow(width: CGFloat, height: CGFloat) -> CGRect {
        let window = app.windows.firstMatch
        XCTAssertTrue(window.waitForExistence(timeout: 10), "Main window must exist before resizing")

        let visibleFrame = NSScreen.main?.visibleFrame ?? CGRect(x: 0, y: 0, width: 1280, height: 720)
        let clampedW = max(860, min(width, visibleFrame.width - 16))
        let clampedH = max(580, min(height, visibleFrame.height - 16))

        // First try fast AX resize if the test runner has AX trust
        if let pid = NSRunningApplication.runningApplications(withBundleIdentifier: "com.patricedery.upcello.mac").first?.processIdentifier {
            let axApp = AXUIElementCreateApplication(pid)
            var windowsObj: CFTypeRef?
            let copyStatus = unsafe AXUIElementCopyAttributeValue(axApp, kAXWindowsAttribute as CFString, &windowsObj)
            if copyStatus == .success, let axWindows = windowsObj as? [AXUIElement], let axWin = axWindows.first {
                var targetSize = CGSize(width: clampedW, height: clampedH)
                let sizeVal = withUnsafePointer(to: &targetSize) { ptr in
                    unsafe AXValueCreate(.cgSize, ptr)
                }
                if let sizeVal {
                    _ = AXUIElementSetAttributeValue(axWin, kAXSizeAttribute as CFString, sizeVal)
                }
            }
        }

        // Fall back to real user bottom-right corner drag via XCUITest (always works via testmanagerd!)
        for _ in 0..<2 {
            let f = window.frame
            let dw = clampedW - f.width
            let dh = clampedH - f.height
            if abs(dw) <= 14 && abs(dh) <= 20 { break }

            let corner = window
                .coordinate(withNormalizedOffset: CGVector(dx: 1.0, dy: 1.0))
                .withOffset(CGVector(dx: -2, dy: -2))
            let target = corner.withOffset(CGVector(dx: dw, dy: dh))
            corner.press(forDuration: 0.08, thenDragTo: target, withVelocity: .fast, thenHoldForDuration: 0.05)
            RunLoop.current.run(until: Date().addingTimeInterval(0.25))
        }

        RunLoop.current.run(until: Date().addingTimeInterval(0.20))
        return window.frame
    }

    // MARK: - Geometry Assertions & Screenshots

    func assertWithinWindow(
        _ control: XCUIElement,
        label: String? = nil,
        tolerance: CGFloat = 3.0,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        let desc = label ?? control.identifier
        XCTAssertTrue(control.waitForExistence(timeout: 8), "\(desc) must exist", file: file, line: line)
        let win = app.windows.firstMatch.frame
        let f = control.frame
        XCTAssertGreaterThan(f.width, 1, "\(desc) must have non-zero width (frame=\(f))", file: file, line: line)
        XCTAssertGreaterThan(f.height, 1, "\(desc) must have non-zero height (frame=\(f))", file: file, line: line)
        XCTAssertGreaterThanOrEqual(
            f.minX,
            win.minX - tolerance,
            "\(desc) clips left edge of window (\(f.minX) < \(win.minX))",
            file: file,
            line: line
        )
        XCTAssertLessThanOrEqual(
            f.maxX,
            win.maxX + tolerance,
            "\(desc) clips right edge of window (\(f.maxX) > \(win.maxX))",
            file: file,
            line: line
        )
        XCTAssertGreaterThanOrEqual(
            f.minY,
            win.minY - tolerance,
            "\(desc) clips top edge of window (\(f.minY) < \(win.minY))",
            file: file,
            line: line
        )
        XCTAssertLessThanOrEqual(
            f.maxY,
            win.maxY + tolerance,
            "\(desc) clips bottom edge of window (\(f.maxY) > \(win.maxY))",
            file: file,
            line: line
        )
    }

    func attachScreenshot(named name: String) {
        let shot = app.windows.firstMatch.screenshot()
        let attachment = XCTAttachment(screenshot: shot)
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)

        if let outDir = ProcessInfo.processInfo.environment["UPCELLO_UI_SCREENSHOT_DIR"], !outDir.isEmpty {
            let dirURL = URL(fileURLWithPath: outDir, isDirectory: true)
            try? FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
            let sanitized = name.replacingOccurrences(of: "/", with: "_")
                .replacingOccurrences(of: " ", with: "-")
            let fileURL = dirURL.appendingPathComponent("\(sanitized).png")
            try? shot.pngRepresentation.write(to: fileURL, options: .atomic)
        }
    }

    // MARK: - Synthetic Test Images (Zero Debug Hooks)

    func putSyntheticPNGOnPasteboard(width: Int = 512, height: Int = 384) throws {
        let png = try syntheticPNG(width: width, height: height)
        let pb = NSPasteboard.general
        pb.clearContents()
        XCTAssertTrue(pb.setData(png, forType: .png), "Must write synthetic PNG to NSPasteboard")
    }

    func syntheticPNG(width: Int = 512, height: Int = 384) throws -> Data {
        let cs = CGColorSpaceCreateDeviceRGB()
        let ctx = try XCTUnwrap(unsafe CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ), "Failed to create CGContext for synthetic test image")

        // Draw crisp darkroom-like gradient + geometric test pattern
        ctx.setFillColor(CGColor(red: 0.12, green: 0.16, blue: 0.22, alpha: 1.0))
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))

        ctx.setFillColor(CGColor(red: 0.48, green: 0.77, blue: 0.73, alpha: 1.0))
        ctx.fillEllipse(in: CGRect(x: width / 4, y: height / 4, width: width / 2, height: height / 2))

        ctx.setStrokeColor(CGColor(red: 0.93, green: 0.80, blue: 0.54, alpha: 1.0))
        ctx.setLineWidth(6)
        ctx.stroke(CGRect(x: 36, y: 36, width: width - 72, height: height - 72))

        let cgImg = try XCTUnwrap(ctx.makeImage(), "Failed to create CGImage")
        let mutableData = NSMutableData()
        let dest = try XCTUnwrap(
            CGImageDestinationCreateWithData(mutableData as CFMutableData, UTType.png.identifier as CFString, 1, nil),
            "Failed to create PNG image destination"
        )
        CGImageDestinationAddImage(dest, cgImg, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest), "PNG destination must finalize")
        return mutableData as Data
    }
}
