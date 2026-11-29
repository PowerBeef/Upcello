import ActivityKit
import BackgroundTasks
import Foundation
import os
import UIKit
import UpcelloCore

private final class BGContinuationBridge<Value: Sendable>: @unchecked Sendable {
    let lock = OSAllocatedUnfairLock<CheckedContinuation<Result<Value, Error>?, Never>?>(initialState: nil)
    let started = OSAllocatedUnfairLock<Bool>(initialState: false)
    private let earlyLock = OSAllocatedUnfairLock<Result<Value, Error>?>(initialState: nil)

    func setContinuation(_ cont: CheckedContinuation<Result<Value, Error>?, Never>) {
        if let pending = earlyLock.withLock({ v -> Result<Value, Error>? in
            let out = v
            v = nil
            return out
        }) {
            cont.resume(returning: pending)
            return
        }
        lock.withLock { $0 = cont }
    }

    func resumeOnce(with value: Result<Value, Error>?) {
        let cont: CheckedContinuation<Result<Value, Error>?, Never>? = lock.withLock { slot in
            let c = slot
            slot = nil
            return c
        }
        if let cont {
            cont.resume(returning: value)
        } else if let value {
            earlyLock.withLock { $0 = value }
        }
    }
}

/// Thread-safe, once-completing wrapper around `BGContinuedProcessingTask` so Swift 6 strict
/// concurrency and `SWIFT_STRICT_MEMORY_SAFETY` require zero `@preconcurrency` imports.
private final class ContinuedTaskBox: @unchecked Sendable {
    private let lock = NSLock()
    private var task: BGContinuedProcessingTask?

    init(_ task: BGContinuedProcessingTask) {
        self.task = task
    }

    func update(completedTiles: Int, totalTiles: Int, title: String, subtitle: String) {
        lock.lock()
        let current = task
        lock.unlock()
        guard let current else { return }
        current.progress.totalUnitCount = Int64(max(1, totalTiles))
        current.progress.completedUnitCount = Int64(min(completedTiles, totalTiles))
        current.updateTitle(title, subtitle: subtitle)
    }

    func completeOnce(success: Bool, title: String? = nil, finalSubtitle: String? = nil) {
        lock.lock()
        let current = task
        task = nil
        lock.unlock()
        guard let current else { return }
        if let title, let finalSubtitle {
            current.updateTitle(title, subtitle: finalSubtitle)
        }
        if success {
            current.progress.completedUnitCount = current.progress.totalUnitCount
        }
        current.setTaskCompleted(success: success)
    }
}

/// Manages optional ActivityKit Live Activity lifecycle by `Activity.id` (`Sendable` `String`)
/// so non-Sendable `Activity` handles never cross Swift 6 actor isolation boundaries.
private final class IOSLiveActivityManager: @unchecked Sendable {
    static let shared = IOSLiveActivityManager()
    private let activeIDLock = OSAllocatedUnfairLock<String?>(initialState: nil)

    func start(
        jobID: String,
        filename: String,
        outputDimensions: String,
        scaleLabel: String,
        creativityStop: Int,
        totalTiles: Int
    ) {
        guard ActivityAuthorizationInfo().areActivitiesEnabled else { return }
        let attrs = UpcelloUpscaleActivityAttributes(
            jobID: jobID,
            filename: filename,
            outputDimensions: outputDimensions,
            scaleLabel: scaleLabel,
            creativityStop: creativityStop
        )
        let state = UpcelloUpscaleActivityAttributes.ContentState(
            completedTiles: 0,
            totalTiles: max(1, totalTiles),
            phase: "upscaling"
        )
        let content = ActivityContent(state: state, staleDate: Date().addingTimeInterval(60 * 30))
        if let activity = try? Activity.request(attributes: attrs, content: content, pushType: nil) {
            let actID = activity.id
            activeIDLock.withLock { $0 = actID }
        }
    }

    func update(completedTiles: Int, totalTiles: Int, phase: String, thermal: String?) {
        guard let targetID = activeIDLock.withLock({ $0 }) else { return }
        let state = UpcelloUpscaleActivityAttributes.ContentState(
            completedTiles: completedTiles,
            totalTiles: max(1, totalTiles),
            phase: phase,
            thermalStatus: thermal
        )
        let content = ActivityContent(state: state, staleDate: Date().addingTimeInterval(60 * 30))
        Task.detached(priority: .utility) {
            if let activity = Activity<UpcelloUpscaleActivityAttributes>.activities.first(where: { $0.id == targetID }) {
                await activity.update(content)
            }
        }
    }

    func end(completedTiles: Int, totalTiles: Int, phase: String) async {
        let targetID: String? = activeIDLock.withLock { id in
            let current = id
            id = nil
            return current
        }
        guard let targetID else { return }
        let state = UpcelloUpscaleActivityAttributes.ContentState(
            completedTiles: completedTiles,
            totalTiles: max(1, totalTiles),
            phase: phase
        )
        let content = ActivityContent(state: state, staleDate: nil)
        await Task.detached(priority: .utility) {
            if let activity = Activity<UpcelloUpscaleActivityAttributes>.activities.first(where: { $0.id == targetID }) {
                await activity.end(content, dismissalPolicy: .after(Date().addingTimeInterval(12)))
            }
        }.value
    }
}

/// Coordinates iOS 27 `BGContinuedProcessingTaskRequest` (`.gpu` only, submitted asynchronously
/// off the main thread via `try await BGTaskScheduler.shared.submitTaskRequest(_:)`) alongside
/// ActivityKit Live Activity updates and `UIApplication.beginBackgroundTask` fallback.
final class IOSBackgroundUpscaleCoordinator: @unchecked Sendable {
    static let shared = IOSBackgroundUpscaleCoordinator()

    static let taskIdentifierPrefix = "com.patricedery.upcello.upscale."

    struct ActiveHandle: Sendable {
        let taskIdentifier: String
        fileprivate let reportProgressHandler: @Sendable (Int, Int, String) -> Void
        fileprivate let finishHandler: @Sendable (Bool, String) -> Void

        func updateProgress(completedTiles: Int, totalTiles: Int, subtitle: String) {
            reportProgressHandler(completedTiles, totalTiles, subtitle)
        }

        func finish(success: Bool, finalSubtitle: String) {
            finishHandler(success, finalSubtitle)
        }
    }

    private let registeredIdentifiers = OSAllocatedUnfairLock<Set<String>>(initialState: [])

    private init() {}

    /// Starts background GPU continuation + optional Live Activity for a user-initiated upscale job.
    /// The actual inference closure executes inside the `BGContinuedProcessingTask` launch handler when
    /// granted by iOS 27, or seamlessly falls back to a protected foreground + `beginBackgroundTask`
    /// execution window if `BGContinuedProcessingTaskRequest` cannot be scheduled (e.g., Simulator or load).
    func runWithBackgroundContinuation<T: Sendable>(
        jobID: UUID,
        filename: String,
        outputDimensions: String,
        scaleLabel: String,
        creativityStop: Int,
        totalTiles: Int,
        onExpired: @escaping @Sendable () -> Void,
        operation: @escaping @Sendable (_ handle: ActiveHandle) async throws -> T
    ) async throws -> T {
        let shortToken = String(jobID.uuidString.replacingOccurrences(of: "-", with: "").prefix(8)).lowercased()
        let taskID = Self.taskIdentifierPrefix + shortToken
        let initialTitle = "Upscaling \(filename)"
        let initialSubtitle = "0 of \(max(1, totalTiles)) tiles · \(scaleLabel)"

        await MainActor.run {
            IOSLiveActivityManager.shared.start(
                jobID: jobID.uuidString,
                filename: filename,
                outputDimensions: outputDimensions,
                scaleLabel: scaleLabel,
                creativityStop: creativityStop,
                totalTiles: totalTiles
            )
        }

        let supportsGPU = BGTaskScheduler.supportedResources.contains(.gpu)
        let shouldAttemptContinuedTask = (totalTiles > 1) || supportsGPU

        if shouldAttemptContinuedTask {
            let resultFromBGTask: Result<T, Error>? = await attemptContinuedTask(
                taskID: taskID,
                title: initialTitle,
                subtitle: initialSubtitle,
                totalTiles: totalTiles,
                requireGPU: supportsGPU,
                onExpired: onExpired,
                operation: operation
            )
            if let resultFromBGTask {
                switch resultFromBGTask {
                case .success(let value):
                    await IOSLiveActivityManager.shared.end(completedTiles: totalTiles, totalTiles: totalTiles, phase: "completed")
                    return value
                case .failure(let error):
                    let phase = (error is UpcelloImageIOError) ? "paused_thermal" : "completed"
                    await IOSLiveActivityManager.shared.end(completedTiles: 0, totalTiles: totalTiles, phase: phase)
                    throw error
                }
            }
        }

        // Fallback: UIApplication background grace window (with per-tile disk checkpointing active)
        let bgIDBox = OSAllocatedUnfairLock<UIBackgroundTaskIdentifier>(initialState: .invalid)
        let bgID = await MainActor.run {
            UIApplication.shared.beginBackgroundTask(withName: "UpcelloUpscale-\(shortToken)") {
                onExpired()
                let pending = bgIDBox.withLock { id -> UIBackgroundTaskIdentifier in
                    let cur = id
                    id = .invalid
                    return cur
                }
                if pending != .invalid {
                    Task { @MainActor in
                        UIApplication.shared.endBackgroundTask(pending)
                    }
                }
            }
        }
        bgIDBox.withLock { $0 = bgID }
        defer {
            let pending = bgIDBox.withLock { id -> UIBackgroundTaskIdentifier in
                let cur = id
                id = .invalid
                return cur
            }
            if pending != .invalid {
                Task { @MainActor in
                    UIApplication.shared.endBackgroundTask(pending)
                }
            }
        }

        let handle = ActiveHandle(
            taskIdentifier: taskID,
            reportProgressHandler: { done, total, subtitle in
                Task { @MainActor in
                    IOSLiveActivityManager.shared.update(completedTiles: done, totalTiles: total, phase: "upscaling", thermal: subtitle)
                }
            },
            finishHandler: { _, _ in }
        )
        do {
            let value = try await operation(handle)
            await IOSLiveActivityManager.shared.end(completedTiles: totalTiles, totalTiles: totalTiles, phase: "completed")
            return value
        } catch {
            let phase = (error is UpcelloImageIOError) ? "paused_thermal" : "completed"
            await IOSLiveActivityManager.shared.end(completedTiles: 0, totalTiles: totalTiles, phase: phase)
            throw error
        }
    }

    private func attemptContinuedTask<T: Sendable>(
        taskID: String,
        title: String,
        subtitle: String,
        totalTiles: Int,
        requireGPU: Bool,
        onExpired: @escaping @Sendable () -> Void,
        operation: @escaping @Sendable (_ handle: ActiveHandle) async throws -> T
    ) async -> Result<T, Error>? {
        let alreadyRegistered = registeredIdentifiers.withLock { set -> Bool in
            if set.contains(taskID) { return true }
            set.insert(taskID)
            return false
        }
        guard !alreadyRegistered else { return nil }

        let bridge = BGContinuationBridge<T>()
        let registered = BGTaskScheduler.shared.register(forTaskWithIdentifier: taskID, using: nil) { rawTask in
            guard let continuedTask = rawTask as? BGContinuedProcessingTask else {
                rawTask.setTaskCompleted(success: false)
                bridge.resumeOnce(with: nil)
                return
            }

            bridge.started.withLock { $0 = true }
            let taskBox = ContinuedTaskBox(continuedTask)
            taskBox.update(completedTiles: 0, totalTiles: max(1, totalTiles), title: title, subtitle: subtitle)

            continuedTask.expirationHandler = {
                onExpired()
                taskBox.completeOnce(success: false)
            }

            let handle = ActiveHandle(
                taskIdentifier: taskID,
                reportProgressHandler: { done, total, liveSub in
                    taskBox.update(completedTiles: done, totalTiles: total, title: title, subtitle: liveSub)
                    Task { @MainActor in
                        IOSLiveActivityManager.shared.update(completedTiles: done, totalTiles: total, phase: "upscaling", thermal: liveSub)
                    }
                },
                finishHandler: { success, finalSub in
                    taskBox.completeOnce(success: success, title: title, finalSubtitle: finalSub)
                }
            )

            Task.detached(priority: .userInitiated) {
                do {
                    let output = try await operation(handle)
                    taskBox.completeOnce(success: true)
                    bridge.resumeOnce(with: .success(output))
                } catch {
                    taskBox.completeOnce(success: false)
                    bridge.resumeOnce(with: .failure(error))
                }
            }
        }

        guard registered else { return nil }

        let submitResult: Bool = await Task.detached(priority: .userInitiated) {
            let request = BGContinuedProcessingTaskRequest(
                identifier: taskID,
                title: title,
                subtitle: subtitle
            )
            request.strategy = .queue
            if requireGPU {
                request.requiredResources = .gpu
            }
            do {
                try await BGTaskScheduler.shared.submitTaskRequest(request)
                return true
            } catch {
                return false
            }
        }.value

        guard submitResult else { return nil }

        return await withCheckedContinuation { cont in
            bridge.setContinuation(cont)
            Task.detached(priority: .utility) {
                try? await Task.sleep(for: .milliseconds(900))
                let didStart = bridge.started.withLock { $0 }
                if !didStart {
                    BGTaskScheduler.shared.cancel(taskRequestWithIdentifier: taskID)
                    bridge.resumeOnce(with: nil)
                }
            }
        }
    }
}
