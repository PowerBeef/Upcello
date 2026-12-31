import AppKit

@MainActor
final class UpcelloMacAppDelegate: NSObject, NSApplicationDelegate {
    weak var store: StudioStore?
    var onOpenURLs: (([URL]) -> Void)?
    var confirmQuit: @MainActor (QuitWarning) -> Bool = UpcelloMacAppDelegate.showQuitAlert
    var replyToQuitRequest: @MainActor (Bool) -> Void = { NSApplication.shared.reply(toApplicationShouldTerminate: $0) }
    private var pendingURLs: [URL] = []

    func application(_ application: NSApplication, open urls: [URL]) {
        guard !urls.isEmpty else { return }
        if let handler = onOpenURLs {
            handler(urls)
        } else {
            pendingURLs.append(contentsOf: urls)
        }
    }

    func drainPendingURLs() -> [URL] {
        let copy = pendingURLs
        pendingURLs.removeAll()
        return copy
    }

    /// Asks before quitting would lose work, then lets a running job stop cleanly and a running export finish.
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let store else { return .terminateNow }
        if let warning = store.quitWarning, !confirmQuit(warning) {
            return .terminateCancel
        }
        guard store.hasWorkToFinishBeforeQuitting else { return .terminateNow }
        Task {
            replyToQuitRequest(await store.finishWorkBeforeQuitting())
        }
        return .terminateLater
    }

    private static func showQuitAlert(_ warning: QuitWarning) -> Bool {
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = warning.title
        alert.informativeText = warning.message
        let quit = alert.addButton(withTitle: "Quit")
        quit.hasDestructiveAction = true
        quit.keyEquivalent = ""
        alert.addButton(withTitle: "Cancel")
        return alert.runModal() == .alertFirstButtonReturn
    }
}
