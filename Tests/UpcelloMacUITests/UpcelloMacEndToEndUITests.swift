import AppKit
import XCTest

@MainActor
final class UpcelloMacEndToEndUITests: UpcelloMacUITestCase {
    private static let sampleInputsDir = URL(
        fileURLWithPath: "/tmp/upcello-e2e-samples",
        isDirectory: true
    )

    private func putPNGFileOnPasteboard(_ url: URL) throws {
        let data = try Data(contentsOf: url)
        let pb = NSPasteboard.general
        pb.clearContents()
        XCTAssertTrue(pb.setData(data, forType: .png), "Must write \(url.lastPathComponent) PNG to NSPasteboard")
    }

    func test01_LiveEndToEndUpscaleAndShowcaseCapture() throws {
        // Pure UI truth check: skip cleanly on machines with no installed model
        navigate(to: .studio)
        guard button("studio_modelReadyButton").waitForExistence(timeout: 6) else {
            throw XCTSkip("Requires an installed model in Upcello for live Metal 4.1 GUI upscale test.")
        }

        // 1. Enable Hardware GPU Telemetry and run live Metal 4.1 Self-Check in Settings
        openSettingsCategory("diagnostics")
        let telemetryToggle = element("settings_toggle_telemetry", type: .checkBox).exists
            ? element("settings_toggle_telemetry", type: .checkBox)
            : element("settings_toggle_telemetry")
        XCTAssertTrue(telemetryToggle.waitForExistence(timeout: 8))
        let originallyEnabled = (telemetryToggle.value as? Int) == 1
        if !originallyEnabled {
            telemetryToggle.click()
            RunLoop.current.run(until: Date().addingTimeInterval(0.25))
        }
        defer {
            if !originallyEnabled {
                openSettingsCategory("diagnostics")
                let t = element("settings_toggle_telemetry", type: .checkBox).exists
                    ? element("settings_toggle_telemetry", type: .checkBox)
                    : element("settings_toggle_telemetry")
                if t.exists, (t.value as? Int) == 1 {
                    t.click()
                    RunLoop.current.run(until: Date().addingTimeInterval(0.2))
                }
            }
        }

        let smokeBtn = button("settings_smokeCheckButton")
        XCTAssertTrue(smokeBtn.waitForExistence(timeout: 8))
        smokeBtn.click()
        XCTAssertTrue(
            waitForCondition(timeout: 15) {
                self.app.staticTexts.matching(NSPredicate(format: "value CONTAINS[c] %@", "TOPS")).firstMatch.exists
            },
            "Metal 4.1 Self-Check must report live W8A8 TOPS"
        )

        // 2. Live Studio 4x Upscale of Kingfisher photograph
        navigate(to: .studio, viaShortcut: true)
        let wildlifeURL = Self.sampleInputsDir.appendingPathComponent("wildlife_384x256.png")
        if FileManager.default.fileExists(atPath: wildlifeURL.path) {
            try putPNGFileOnPasteboard(wildlifeURL)
        } else {
            try putSyntheticPNGOnPasteboard(width: 384, height: 256)
        }
        button("studio_pasteButton").click()

        let upscaleBtn = button("studio_upscaleButton")
        XCTAssertTrue(upscaleBtn.waitForExistence(timeout: 12), "Darkroom dock must appear after pasting photo")
        XCTAssertTrue(
            waitForCondition(timeout: 8) { upscaleBtn.isEnabled },
            "Upscale button must be enabled when Studio model is installed"
        )

        upscaleBtn.click()
        let exportBtn = button("studio_exportButton")
        XCTAssertTrue(
            exportBtn.waitForExistence(timeout: 60),
            "Live 4x Metal 4.1 upscale must complete inside Upcello.app and reveal Export…"
        )
        RunLoop.current.run(until: Date().addingTimeInterval(0.5))
        attachScreenshot(named: "upcello-studio-darkroom")

        // Verify Compare A/B toolbar button became enabled and toggles cleanly
        let compareBtn = button("toolbar_compareButton")
        XCTAssertTrue(compareBtn.exists && compareBtn.isEnabled, "Toolbar Compare A/B must be enabled after upscale")

        // 3. Live Studio 4x Upscale + 200% Zoom + Tile Grid on Watchmaker portrait
        let portraitURL = Self.sampleInputsDir.appendingPathComponent("portrait_384x256.png")
        if FileManager.default.fileExists(atPath: portraitURL.path) {
            button("studio_closeDocumentButton").click()
            XCTAssertTrue(button("studio_pasteButton").waitForExistence(timeout: 8))
            try putPNGFileOnPasteboard(portraitURL)
            button("studio_pasteButton").click()
            XCTAssertTrue(upscaleBtn.waitForExistence(timeout: 12))
            XCTAssertTrue(waitForCondition(timeout: 8) { upscaleBtn.isEnabled })
            upscaleBtn.click()
            XCTAssertTrue(exportBtn.waitForExistence(timeout: 60))

            // Click 200% zoom HUD button and toggle Tile Grid (`g`) for inspection screenshot
            let zoom200 = app.buttons["200%"].firstMatch
            if zoom200.exists && zoom200.isHittable {
                zoom200.click()
                RunLoop.current.run(until: Date().addingTimeInterval(0.25))
            }
            app.typeText("g")
            RunLoop.current.run(until: Date().addingTimeInterval(0.4))
            attachScreenshot(named: "upcello-studio-loupe")
        }

        // 4. Batch Queue & Watch Folder
        navigate(to: .batch, viaShortcut: true)
        XCTAssertTrue(element("batch_dropWell").waitForExistence(timeout: 8))
        RunLoop.current.run(until: Date().addingTimeInterval(0.3))
        attachScreenshot(named: "upcello-batch-watch")

        // 5. Settings Overview, Models & Storage, and Live Telemetry Diagnostics
        openSettingsOverview()
        RunLoop.current.run(until: Date().addingTimeInterval(0.3))
        attachScreenshot(named: "upcello-settings-overview")

        openSettingsCategory("modelsStorage")
        XCTAssertTrue(element("settings_modelRow_kandinsky-sr2-studio").waitForExistence(timeout: 8))
        RunLoop.current.run(until: Date().addingTimeInterval(0.3))
        attachScreenshot(named: "upcello-settings-models")

        openSettingsCategory("diagnostics")
        XCTAssertTrue(
            waitForCondition(timeout: 8) {
                self.app.staticTexts.matching(NSPredicate(format: "value CONTAINS[c] %@", "dit.flash_attn")).firstMatch.exists
                    || self.app.staticTexts.matching(NSPredicate(format: "value CONTAINS[c] %@", "vae_dec.conv3x3")).firstMatch.exists
            },
            "Diagnostics view must display live MTL4CounterHeap kernel buckets from the Studio upscale"
        )
        RunLoop.current.run(until: Date().addingTimeInterval(0.3))
        attachScreenshot(named: "upcello-settings-diagnostics")
    }
}
