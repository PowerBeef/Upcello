import AppKit
import XCTest

@MainActor
final class UpcelloMacSmokeUITests: UpcelloMacUITestCase {

    func test01_NavigationAndKeyboardShortcuts() {
        // Default destination is Studio
        XCTAssertTrue(element("screen_studio").waitForExistence(timeout: 10))
        XCTAssertTrue(button("studio_openButton").waitForExistence(timeout: 8))
        XCTAssertTrue(button("studio_pasteButton").exists)

        // Click through every sidebar tab
        for tab in [UpcelloMacTab.batch, .history, .settings, .studio] {
            navigate(to: tab, viaShortcut: false)
            XCTAssertTrue(button(tab.sidebarID).isSelected, "Sidebar item \(tab.sidebarID) should be selected")
        }

        // Verify ⌘1..⌘4 Navigate menu keyboard shortcuts
        for tab in [UpcelloMacTab.batch, .history, .settings, .studio] {
            navigate(to: tab, viaShortcut: true)
            XCTAssertTrue(element(tab.screenID).exists, "Keyboard shortcut ⌘\(tab.shortcutKey) must open \(tab.rawValue)")
        }
    }

    func test02_ResponsiveWindowSizeMatrix() {
        let sizes: [(name: String, width: CGFloat, height: CGFloat)] = [
            ("minimum", 860, 580),
            ("compact", 1024, 650),
            ("default", 1200, 690),
        ]

        for spec in sizes {
            let actual = resizeMainWindow(width: spec.width, height: spec.height)
            let tag = "\(spec.name)-\(Int(actual.width))x\(Int(actual.height))"

            // Studio Empty
            navigate(to: .studio)
            assertWithinWindow(button("studio_openButton"), label: "studio_openButton [\(tag)]")
            assertWithinWindow(button("studio_pasteButton"), label: "studio_pasteButton [\(tag)]")
            attachScreenshot(named: "01-studio-empty-\(tag)")

            // Batch Queue
            navigate(to: .batch)
            assertWithinWindow(button("batch_addFilesButton"), label: "batch_addFilesButton [\(tag)]")
            assertWithinWindow(button("batch_runButton"), label: "batch_runButton [\(tag)]")
            assertWithinWindow(button("batch_watchFolderButton"), label: "batch_watchFolderButton [\(tag)]")
            attachScreenshot(named: "02-batch-\(tag)")

            // History
            navigate(to: .history)
            assertWithinWindow(element("history_searchField"), label: "history_searchField [\(tag)]")
            assertWithinWindow(element("history_countLabel"), label: "history_countLabel [\(tag)]")
            attachScreenshot(named: "03-history-\(tag)")

            // Settings Overview
            openSettingsOverview()
            assertWithinWindow(button("settings_category_modelsStorage"), label: "settings_category_modelsStorage [\(tag)]")
            assertWithinWindow(button("settings_category_diagnostics"), label: "settings_category_diagnostics [\(tag)]")
            attachScreenshot(named: "04-settings-overview-\(tag)")

            // Models & Storage Detail
            openSettingsCategory("modelsStorage")
            assertWithinWindow(element("settings_modelRow_kandinsky-sr2-studio"), label: "studio row [\(tag)]")
            XCTAssertFalse(element("settings_modelRow_kandinsky-sr2-reference").exists)
            if spec.name == "default" {
                attachScreenshot(named: "05-settings-models-\(tag)")
            }
        }
    }

    func test03_SettingsCategoriesModelManagerAndCLIMCP() {
        _ = resizeMainWindow(width: 1200, height: 760)

        // 1. Models & Storage
        openSettingsCategory("modelsStorage")
        XCTAssertTrue(element("settings_storageSummaryBar").waitForExistence(timeout: 8))
        XCTAssertTrue(element("settings_modelRow_kandinsky-sr2-studio").exists)
        XCTAssertFalse(element("settings_modelRow_kandinsky-sr2-reference").exists)
        XCTAssertTrue(button("settings_revealModelsButton").exists)
        XCTAssertTrue(button("settings_clearPSOCacheButton").exists)

        // 2. Export & Color
        openSettingsCategory("exportColor")
        XCTAssertTrue(element("settings_exportFormatPicker").waitForExistence(timeout: 8))
        XCTAssertTrue(element("settings_bitDepthPicker").exists)
        XCTAssertTrue(element("settings_toggle_srgbReference").exists)

        // 3. Privacy & Metadata (live toggle + clean restore)
        openSettingsCategory("privacyMetadata")
        let gpsToggle = element("settings_toggle_stripGPS", type: .checkBox)
        let targetToggle = gpsToggle.exists ? gpsToggle : element("settings_toggle_stripGPS")
        XCTAssertTrue(targetToggle.waitForExistence(timeout: 8))
        let beforeVal = targetToggle.value as? Int
        targetToggle.click()
        RunLoop.current.run(until: Date().addingTimeInterval(0.2))
        let afterVal = targetToggle.value as? Int
        if let beforeVal, let afterVal {
            XCTAssertNotEqual(beforeVal, afterVal, "Strip GPS toggle must update state on click")
            // Restore original user preference
            targetToggle.click()
            RunLoop.current.run(until: Date().addingTimeInterval(0.2))
        }
        XCTAssertTrue(element("settings_toggle_iptc").exists)

        // 4. CLI & MCP (copy real JSON config to clipboard and validate schema)
        openSettingsCategory("cliMCP")
        XCTAssertTrue(button("settings_installCLIButton").waitForExistence(timeout: 8))
        let copyBtn = button("settings_copyMCPButton")
        XCTAssertTrue(copyBtn.exists)
        copyBtn.click()
        XCTAssertTrue(
            waitForCondition(timeout: 4) {
                let txt = NSPasteboard.general.string(forType: .string) ?? ""
                return txt.contains("\"mcpServers\"") && txt.contains("\"upcello\"")
            },
            "Copy MCP Config button must place valid Upcello MCP JSON onto clipboard"
        )
        attachScreenshot(named: "06-settings-climcp")

        // 5. Performance & Diagnostics
        openSettingsCategory("diagnostics")
        XCTAssertTrue(button("settings_smokeCheckButton").waitForExistence(timeout: 8))
        XCTAssertTrue(element("settings_toggle_telemetry").exists)
        attachScreenshot(named: "07-settings-diagnostics")

        // Return to overview via Back button
        button("settings_backButton").click()
        XCTAssertTrue(button("settings_category_modelsStorage").waitForExistence(timeout: 6))

        // Native ⌘, Settings window opens and closes cleanly
        app.typeKey(",", modifierFlags: .command)
        XCTAssertTrue(
            waitForCondition(timeout: 6) { self.app.windows.count >= 2 },
            "⌘, must open the native macOS Settings window"
        )
        app.typeKey("w", modifierFlags: .command)
        _ = waitForCondition(timeout: 4) { self.app.windows.count == 1 }
    }

    func test04_StudioPasteWorkflowAndDarkroomResponsiveDock() throws {
        _ = resizeMainWindow(width: 1200, height: 760)
        navigate(to: .studio)

        // Paste a real synthetic PNG via NSPasteboard (zero debug hooks)
        try putSyntheticPNGOnPasteboard(width: 512, height: 384)
        button("studio_pasteButton").click()

        // Active darkroom dock must appear with all key upscaling controls
        XCTAssertTrue(
            button("studio_upscaleButton").waitForExistence(timeout: 12),
            "Active darkroom dock must appear after pasting an image"
        )
        XCTAssertTrue(button("studio_previewButton").exists)
        XCTAssertTrue(button("scale_option_1x").exists)
        XCTAssertTrue(button("scale_option_2x").exists)
        XCTAssertTrue(button("scale_option_4x").exists)
        XCTAssertTrue(element("creativity_dial").exists)

        // Verify interactive Scale & Keyboard shortcuts
        button("scale_option_2x").click()
        XCTAssertTrue(waitForCondition(timeout: 4) { self.button("scale_option_2x").isSelected })
        button("scale_option_1x").click()
        XCTAssertTrue(waitForCondition(timeout: 4) { self.button("scale_option_1x").isSelected })
        button("scale_option_4x").click()
        XCTAssertTrue(waitForCondition(timeout: 4) { self.button("scale_option_4x").isSelected })

        // Adjust Creativity with darkroom keys `]` and `[` and toggle Tile Grid `g`
        app.typeText("]")
        app.typeText("[")
        app.typeText("g")
        RunLoop.current.run(until: Date().addingTimeInterval(0.25))

        // Assert zero clipping at Default (1200×760)
        assertWithinWindow(button("studio_upscaleButton"), label: "darkroom upscale [1200x760]")
        assertWithinWindow(button("studio_previewButton"), label: "darkroom preview [1200x760]")
        assertWithinWindow(button("scale_option_1x"), label: "darkroom scale 1x [1200x760]")
        assertWithinWindow(element("creativity_dial"), label: "darkroom creativity [1200x760]")
        attachScreenshot(named: "08-studio-active-1200x760")

        // Resize to Minimum (860×580) — adaptive compact dock must keep EVERY button inside bounds!
        _ = resizeMainWindow(width: 860, height: 580)
        assertWithinWindow(button("studio_upscaleButton"), label: "darkroom upscale [860x580]")
        assertWithinWindow(button("studio_previewButton"), label: "darkroom preview [860x580]")
        assertWithinWindow(button("scale_option_1x"), label: "darkroom scale 1x [860x580]")
        assertWithinWindow(button("scale_option_4x"), label: "darkroom scale 4x [860x580]")
        assertWithinWindow(element("creativity_dial"), label: "darkroom creativity [860x580]")
        attachScreenshot(named: "09-studio-active-860x580")

        // Close document and verify clean return to empty darkroom
        button("studio_closeDocumentButton").click()
        XCTAssertTrue(
            button("studio_openButton").waitForExistence(timeout: 8),
            "Closing active document must return to empty Studio drop screen"
        )
    }

    func test05_BatchAndHistoryControls() {
        _ = resizeMainWindow(width: 1200, height: 760)

        navigate(to: .batch, viaShortcut: true)
        XCTAssertTrue(element("batch_dropWell").waitForExistence(timeout: 8))
        XCTAssertTrue(button("batch_addFilesButton").isEnabled)
        XCTAssertFalse(button("batch_runButton").isEnabled, "Run Batch must be disabled when queue is empty")
        XCTAssertTrue(element("batch_formatPicker").exists)
        XCTAssertTrue(button("batch_outputFolderButton").exists)
        XCTAssertTrue(button("batch_watchFolderButton").exists)

        navigate(to: .history, viaShortcut: true)
        let search = element("history_searchField")
        XCTAssertTrue(search.waitForExistence(timeout: 8))
        XCTAssertTrue(element("history_countLabel").exists)
        search.click()
        search.typeText("upcello-nonexistent-query")
        RunLoop.current.run(until: Date().addingTimeInterval(0.2))
        app.typeKey("a", modifierFlags: .command)
        app.typeKey(.delete, modifierFlags: [])
    }

    /// Opens files the way Finder does. No model is needed.
    func test06_OpenedFilesReuseTheMainWindow() throws {
        let bundleID = "com.patricedery.upcello.mac"
        let appURL = try XCTUnwrap(NSRunningApplication.runningApplications(withBundleIdentifier: bundleID).first?.bundleURL)
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("upcello-ui-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        XCTAssertEqual(app.windows.count, 1)

        func open(_ name: String) throws {
            let file = folder.appendingPathComponent(name)
            try syntheticPNG(width: 256, height: 192).write(to: file)
            NSWorkspace.shared.open([file], withApplicationAt: appURL, configuration: NSWorkspace.OpenConfiguration())
            let opened = app.windows.matching(NSPredicate(format: "title == %@", name)).firstMatch
            XCTAssertTrue(opened.waitForExistence(timeout: 10), "\(name) must open in Studio")
            XCTAssertFalse(
                waitForCondition(timeout: 1) { self.app.windows.count != 1 },
                "\(name) must open in one window, not add another"
            )
        }

        try open("first.png")
        try open("second.png")

        // With the window closed, opening a file brings one back.
        app.typeKey("w", modifierFlags: .command)
        XCTAssertTrue(waitForCondition(timeout: 5) { self.app.windows.count == 0 }, "⌘W must close the window")
        try open("third.png")
    }
}
