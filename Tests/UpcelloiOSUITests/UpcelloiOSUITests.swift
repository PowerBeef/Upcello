import Foundation
import XCTest

@MainActor
final class UpcelloiOSUITests: XCTestCase {
    private var app: XCUIApplication!

    override func setUpWithError() throws {
        try super.setUpWithError()
        continueAfterFailure = false
        app = XCUIApplication()
    }

    override func tearDownWithError() throws {
        if let app, app.state == .runningForeground {
            app.terminate()
        }
        app = nil
        try super.tearDownWithError()
    }

    // MARK: - Helpers

    private func attachScreenshot(named name: String) {
        let shot = XCUIScreen.main.screenshot()
        let attachment = XCTAttachment(screenshot: shot)
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    private func waitForCondition(timeout: TimeInterval, pollInterval: TimeInterval = 0.2, _ condition: () -> Bool) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if condition() { return true }
            RunLoop.current.run(until: Date().addingTimeInterval(pollInterval))
        }
        return condition()
    }

    private func dismissOnboardingIfShown() {
        let laterBtn = app.buttons["ios_onboarding_laterButton"].firstMatch
        if laterBtn.waitForExistence(timeout: 3) {
            laterBtn.tap()
            _ = waitForCondition(timeout: 4) { !laterBtn.exists }
        }
    }

    private func navigateViaDrawer(to destination: String) {
        let drawerBtn = app.buttons["ios_nav_drawerButton"].firstMatch
        XCTAssertTrue(drawerBtn.waitForExistence(timeout: 10), "Navigation drawer button must exist on iPhone")
        drawerBtn.tap()

        let destBtn = app.buttons["ios_drawer_dest_\(destination)"].firstMatch
        XCTAssertTrue(destBtn.waitForExistence(timeout: 8), "Drawer destination \(destination) must appear")
        destBtn.tap()
        RunLoop.current.run(until: Date().addingTimeInterval(0.35))
    }

    private func scrollToElement(_ element: XCUIElement, maxSwipes: Int = 6) -> Bool {
        if element.exists && element.isHittable { return true }
        for _ in 0..<maxSwipes {
            app.swipeUp()
            RunLoop.current.run(until: Date().addingTimeInterval(0.25))
            if element.exists && element.isHittable { return true }
        }
        return element.exists
    }

    // MARK: - 1. Onboarding Disclosures, Concentric Drawer & All 4 Destinations

    func test01_NavigationDrawerOnboardingAndEmptyStates() throws {
        app.launch()
        RunLoop.current.run(until: Date().addingTimeInterval(1.0))

        // Verify hardware gate passed on physical Apple10 iPhone (not UnsupportedDeviceView)
        XCTAssertFalse(
            app.staticTexts["Apple10 GPU Required"].exists,
            "Physical iPhone 17 Pro must pass Apple10 + 12 GB gate and enter Pocket Studio"
        )

        dismissOnboardingIfShown()

        // Open Models & Storage onboarding sheet via More Actions menu to verify Guideline 4.2.3(ii) disclosures
        let moreMenu = app.buttons["ios_toolbar_moreMenu"].firstMatch
        XCTAssertTrue(moreMenu.waitForExistence(timeout: 8), "Toolbar More menu must exist")
        moreMenu.tap()
        let modelsMenuItem = app.buttons["Models & Storage…"].firstMatch
        XCTAssertTrue(modelsMenuItem.waitForExistence(timeout: 6), "Models & Storage menu item must exist")
        modelsMenuItem.tap()

        let studioCard = app.descendants(matching: .any)["ios_onboarding_card_kandinsky-sr2-studio"].firstMatch
        XCTAssertTrue(studioCard.waitForExistence(timeout: 8), "Studio model card must appear in onboarding sheet")
        XCTAssertTrue(
            app.staticTexts.matching(NSPredicate(format: "label CONTAINS[c] %@", "SHA-256")).firstMatch.exists,
            "Onboarding must disclose static SHA-256 weight verification"
        )
        XCTAssertTrue(
            app.staticTexts.matching(NSPredicate(format: "label CONTAINS[c] %@", "iCloud Backup")).firstMatch.exists,
            "Onboarding must disclose iCloud Backup exclusion"
        )
        RunLoop.current.run(until: Date().addingTimeInterval(0.3))
        attachScreenshot(named: "ios-01-onboarding")

        let laterBtn = app.buttons["ios_onboarding_laterButton"].firstMatch
        XCTAssertTrue(laterBtn.exists)
        laterBtn.tap()
        RunLoop.current.run(until: Date().addingTimeInterval(0.4))

        // Verify empty Studio stage
        XCTAssertTrue(app.buttons["ios_studio_filesButton"].waitForExistence(timeout: 8), "Empty Studio Files button must appear")
        XCTAssertTrue(
            app.descendants(matching: .any)["ios_studio_photosButton"].firstMatch.exists
                || app.buttons["Photos"].firstMatch.exists,
            "Empty Studio PhotosPicker button must appear"
        )
        attachScreenshot(named: "ios-02-studio-empty")

        // Open concentric slide-over drawer and capture screenshot
        let drawerBtn = app.buttons["ios_nav_drawerButton"].firstMatch
        drawerBtn.tap()
        XCTAssertTrue(app.buttons["ios_drawer_dest_batch"].waitForExistence(timeout: 6))
        XCTAssertTrue(app.buttons["ios_drawer_modelPill"].exists)
        RunLoop.current.run(until: Date().addingTimeInterval(0.3))
        attachScreenshot(named: "ios-03-drawer")

        // Batch destination
        app.buttons["ios_drawer_dest_batch"].tap()
        RunLoop.current.run(until: Date().addingTimeInterval(0.35))
        attachScreenshot(named: "ios-04-batch")

        // History destination
        navigateViaDrawer(to: "history")
        attachScreenshot(named: "ios-05-history")

        // Settings destination: verify Guideline 2.23 backup exclusion & 512 MiB VAE mode
        navigateViaDrawer(to: "settings")
        let backupRow = app.descendants(matching: .any)["ios_settings_backupExcludedRow"].firstMatch
        XCTAssertTrue(scrollToElement(backupRow), "iCloud Backup Excluded status row must be visible in Settings")
        attachScreenshot(named: "ios-06-settings-models")

        let vaeRow = app.descendants(matching: .any)["ios_settings_vaeModeRow"].firstMatch
        XCTAssertTrue(scrollToElement(vaeRow), "VAE Memory Mode diagnostics row must be visible in Settings")
        attachScreenshot(named: "ios-07-settings-diagnostics")
    }

    // MARK: - 2. Live Metal 4.1 Self-Check (TOPS/TFLOPS) & GPU Telemetry Toggle

    func test02_LiveMetal4SelfCheckAndTelemetryToggle() throws {
        app.launch()
        dismissOnboardingIfShown()
        navigateViaDrawer(to: "settings")

        // Enable Hardware GPU Kernel Timestamps toggle (tap right-aligned UISwitch control inside SwiftUI List row)
        let telemetrySwitch = app.switches["ios_settings_toggle_telemetry"].firstMatch
        XCTAssertTrue(scrollToElement(telemetrySwitch), "GPU Kernel Timestamps toggle must exist in Settings")
        func isSwitchOn(_ el: XCUIElement) -> Bool {
            (el.value as? String) == "1" || (el.value as? Int) == 1
        }
        if !isSwitchOn(telemetrySwitch) {
            telemetrySwitch.coordinate(withNormalizedOffset: CGVector(dx: 0.9, dy: 0.5)).tap()
            RunLoop.current.run(until: Date().addingTimeInterval(0.35))
        }
        if !isSwitchOn(telemetrySwitch) {
            telemetrySwitch.tap()
            RunLoop.current.run(until: Date().addingTimeInterval(0.35))
        }
        XCTAssertTrue(isSwitchOn(telemetrySwitch), "GPU Kernel Timestamps toggle must switch ON")

        // Run live Metal 4.1 Self-Check on physical Apple A19 Pro GPU
        let smokeBtn = app.buttons["ios_settings_smokeCheckButton"].firstMatch
        XCTAssertTrue(scrollToElement(smokeBtn), "Run Metal 4.1 Self-Check button must exist")
        smokeBtn.tap()

        let smokeText = app.staticTexts["ios_settings_smokeResultText"].firstMatch
        var scrolledOnce = false
        XCTAssertTrue(
            waitForCondition(timeout: 25, pollInterval: 0.5) {
                if smokeText.exists { return true }
                let topsMatch = self.app.staticTexts.matching(NSPredicate(format: "label CONTAINS[c] %@", "TOPS")).firstMatch
                if topsMatch.exists { return true }
                if !scrolledOnce {
                    scrolledOnce = true
                    self.app.swipeUp()
                }
                return false
            },
            "Live Metal 4.1 Self-Check must finish on A19 Pro and display W8A8 TOPS / W4A16 TFLOPS"
        )
        let resolvedLabel = smokeText.exists
            ? smokeText.label
            : app.staticTexts.matching(NSPredicate(format: "label CONTAINS[c] %@", "TOPS")).firstMatch.label
        XCTAssertTrue(
            resolvedLabel.localizedCaseInsensitiveContains("TOPS") &&
                resolvedLabel.localizedCaseInsensitiveContains("bit-exact"),
            "Unexpected Metal 4.1 smoke result text: \(resolvedLabel)"
        )
        RunLoop.current.run(until: Date().addingTimeInterval(0.3))
        attachScreenshot(named: "ios-08-settings-metal4-smoke")
    }

    // MARK: - 3. Live End-to-End Share Inbox -> Darkroom Preview -> 4x Upscale -> Export -> History -> Telemetry

    func test03_LiveEndToEndShareImportPreviewUpscaleExportAndTelemetry() throws {
        app.launch()
        dismissOnboardingIfShown()

        // If bootstrap() didn't already ingest the staged batch, explicitly deliver the Share Extension URL.
        // Also handle the case where bootstrap() ingested the batch with a collapsed control deck.
        let upscaleBtn = app.buttons["ios_studio_upscaleButton"].firstMatch
        let expandDeckBtn = app.buttons["ios_studio_expandDeckButton"].firstMatch
        let studioLoadedInitially = waitForCondition(timeout: 8, pollInterval: 0.4) {
            upscaleBtn.exists || expandDeckBtn.exists
        }
        if !studioLoadedInitially {
            let importURL = URL(string: "upcello://import/11111111-2222-3333-4444-555555555555")!
            app.open(importURL)
        }
        if !upscaleBtn.exists && expandDeckBtn.waitForExistence(timeout: 3) {
            expandDeckBtn.tap()
        }

        XCTAssertTrue(
            upscaleBtn.waitForExistence(timeout: 15),
            "Photo staged via real App Group Share Inbox must open in Studio Darkroom and show control deck"
        )
        RunLoop.current.run(until: Date().addingTimeInterval(0.5))
        attachScreenshot(named: "ios-09-studio-loaded")

        // Verify collapsible GatedGlass control deck collapses & expands cleanly
        let collapseBtn = app.buttons["ios_studio_collapseDeckButton"].firstMatch
        XCTAssertTrue(collapseBtn.exists)
        collapseBtn.tap()
        let expandBtn = app.buttons["ios_studio_expandDeckButton"].firstMatch
        XCTAssertTrue(expandBtn.waitForExistence(timeout: 5), "Collapsed slim inspection pill must appear")
        expandBtn.tap()
        XCTAssertTrue(upscaleBtn.waitForExistence(timeout: 5), "Expanded control deck must reappear")

        // 1. Live 1-Tile Preview Crop on A19 Pro
        let previewBtn = app.buttons["ios_studio_previewButton"].firstMatch
        XCTAssertTrue(previewBtn.exists)
        previewBtn.tap()

        let exportBtn = app.buttons["ios_studio_exportButton"].firstMatch
        XCTAssertTrue(
            exportBtn.waitForExistence(timeout: 60),
            "Live 1-Tile Metal 4.1 Preview must complete on A19 Pro and reveal Export button"
        )
        RunLoop.current.run(until: Date().addingTimeInterval(0.4))
        attachScreenshot(named: "ios-10-studio-preview")

        // 2. Live Full 4x Multi-Tile Upscale (384x256 -> 1536x1024, 2 tiles, 512 MiB strip-tiled)
        XCTAssertTrue(upscaleBtn.waitForExistence(timeout: 8))
        upscaleBtn.tap()

        // Confirm Pause button appears while GPU tiles execute (GatedGlass active)
        let pauseBtn = app.buttons["ios_studio_pauseButton"].firstMatch
        let sawProcessing = pauseBtn.waitForExistence(timeout: 12)
        XCTAssertTrue(sawProcessing, "Pause button must appear while Metal 4.1 tiles execute")

        // Wait for multi-tile upscale completion (Pause disappears and 1536×1024 banner + Export return)
        let completedBanner = app.staticTexts.matching(NSPredicate(format: "label CONTAINS[c] %@", "1536×1024")).firstMatch
        XCTAssertTrue(
            waitForCondition(timeout: 120) {
                !pauseBtn.exists && exportBtn.exists && upscaleBtn.exists && completedBanner.exists
            },
            "Live 4x multi-tile Metal 4.1 upscale must complete cleanly inside UpcelloiOS"
        )
        RunLoop.current.run(until: Date().addingTimeInterval(0.5))
        attachScreenshot(named: "ios-11-studio-upscaled-4x")

        // 3. Open IOSBottomEdgeExportSheet and verify format controls + Share/Save actions are all visible & hittable without clipping
        exportBtn.tap()
        let savePhotosBtn = app.buttons["ios_export_savePhotosButton"].firstMatch
        let saveFilesBtn = app.buttons["ios_export_saveFilesButton"].firstMatch
        let shareBtn = app.buttons["ios_export_shareButton"].firstMatch
        XCTAssertTrue(savePhotosBtn.waitForExistence(timeout: 8), "IOSBottomEdgeExportSheet must present Save to Photos")
        XCTAssertTrue(saveFilesBtn.waitForExistence(timeout: 6), "Export sheet must present Save to Files")
        XCTAssertTrue(shareBtn.waitForExistence(timeout: 12), "Export sheet must present ShareLink")
        RunLoop.current.run(until: Date().addingTimeInterval(0.35))
        XCTAssertTrue(savePhotosBtn.isHittable, "Save to Photos button must be fully visible and hittable without scrolling")
        XCTAssertTrue(saveFilesBtn.isHittable, "Save to Files button must be fully visible and hittable without clipping")
        XCTAssertTrue(shareBtn.isHittable, "Share button must be fully visible and hittable without clipping")

        // Switch format segment PNG -> HEIC to verify live export re-staging
        if app.buttons["PNG"].firstMatch.exists {
            app.buttons["PNG"].firstMatch.tap()
            RunLoop.current.run(until: Date().addingTimeInterval(0.3))
        }
        if app.buttons["HEIC"].firstMatch.exists {
            app.buttons["HEIC"].firstMatch.tap()
            RunLoop.current.run(until: Date().addingTimeInterval(0.3))
        }
        attachScreenshot(named: "ios-12-export-sheet")

        app.buttons["ios_export_doneButton"].firstMatch.tap()
        RunLoop.current.run(until: Date().addingTimeInterval(0.4))

        // 4. Verify SwiftData History recorded the completed 4x upscale
        navigateViaDrawer(to: "history")
        let historyList = app.descendants(matching: .any)["ios_history_list"].firstMatch
        XCTAssertTrue(historyList.waitForExistence(timeout: 8), "History list must record completed upscale")
        XCTAssertTrue(
            app.descendants(matching: .any)
                .matching(NSPredicate(format: "label CONTAINS[c] %@", "1536×1024"))
                .firstMatch
                .waitForExistence(timeout: 6),
            "History entry must show 1536×1024 upscaled dimensions"
        )
        attachScreenshot(named: "ios-13-history-recorded")

        // 5. Verify Settings Diagnostics shows live MTL4CounterHeap kernel buckets from the Studio upscale
        navigateViaDrawer(to: "settings")
        let telemetrySummary = app.descendants(matching: .any)["ios_settings_telemetrySummary"].firstMatch
        XCTAssertTrue(
            scrollToElement(telemetrySummary, maxSwipes: 8),
            "Settings Diagnostics must display live MTL4CounterHeap kernel telemetry from the Studio upscale"
        )
        attachScreenshot(named: "ios-14-settings-live-telemetry")
    }
}
