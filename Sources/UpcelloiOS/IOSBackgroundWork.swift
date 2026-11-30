import ActivityKit
import BackgroundTasks
import Foundation
import os
import UIKit
import UpcelloCore
import UpcelloEngine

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

/// Thread-safe atomic expiration flag flipped synchronously inside background expiration handlers
/// so active Metal 4.1 command buffer loops abort immediately before suspension.
private final class ExpirationFlag: @unchecked Sendable {
    private let state = OSAllocatedUnfairLock<Bool>(initialState: false)

    var isExpired: Bool {
        state.withLock { $0 }
    }

    @discardableResult
    func markExpired() -> Bool {
        state.withLock { flag in
            if flag { return false }
            flag = true
            return true
        }
    }
}

/// Thread-safe one-shot async completion notifier with bounded non-blocking timeout support.
private final class CompletionSignal: @unchecked Sendable {
    private struct State {
        var completed = false
        var waiters: [UUID: @Sendable (Bool) -> Void] = [:]
    }

    private let lock = OSAllocatedUnfairLock<State>(initialState: State())

    func signal() {
        let callbacks = lock.withLock { st -> [@Sendable (Bool) -> Void] in
            guard !st.completed else { return [] }
            st.completed = true
            let out = Array(st.waiters.values)
            st.waiters.removeAll(keepingCapacity: false)
            return out
        }
        for cb in callbacks {
            cb(true)
        }
    }

    @discardableResult
    func wait(timeoutSeconds: Double) async -> Bool {
        if lock.withLock({ $0.completed }) {
            return true
        }
        let token = UUID()
        return await withCheckedContinuation { cont in
            let gate = OSAllocatedUnfairLock<CheckedContinuation<Bool, Never>?>(initialState: cont)
            let resumeOnce: @Sendable (Bool) -> Void = { signaled in
                let pending = gate.withLock { slot -> CheckedContinuation<Bool, Never>? in
                    let c = slot
                    slot = nil
                    return c
                }
                pending?.resume(returning: signaled)
            }
            let alreadyDone = lock.withLock { st -> Bool in
                if st.completed { return true }
                st.waiters[token] = resumeOnce
                return false
            }
            if alreadyDone {
                resumeOnce(true)
                return
            }
            let clamped = max(0.0, timeoutSeconds)
            DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + clamped) { [weak self] in
                _ = self?.lock.withLock { $0.waiters.removeValue(forKey: token) }
                resumeOnce(false)
            }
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

/// Coordinates iOS 27 `BGContinuedProcessingTaskRequest` (`.gpu` only, `strategy = .queue`, submitted
/// asynchronously off the main thread via `try await BGTaskScheduler.shared.submitTaskRequest(_:)`)
/// using a bounded pool of reusable task identifiers, atomic expiration cancellation + bounded flush
/// drain (`<= 1.5 s`), ActivityKit Live Activity updates, and `UIApplication.beginBackgroundTask` fallback.
final class IOSBackgroundUpscaleCoordinator: @unchecked Sendable {
    static let shared = IOSBackgroundUpscaleCoordinator()

    static let taskIdentifierPrefix = "com.patricedery.upcello.upscale."
    static let maxExpirationDrainSeconds: Double = 1.5

    /// Bounded pool of reusable wildcard-permitted identifiers (`com.patricedery.upcello.upscale.*`)
    /// so `BGTaskScheduler.register(forTaskWithIdentifier:)` is called at most 4 times per process lifetime.
    private static let reusableTaskIdentifiers: [String] = (0..<4).map {
        "\(taskIdentifierPrefix)worker\($0)"
    }

    struct ActiveHandle: Sendable {
        let taskIdentifier: String
        fileprivate let expirationFlag: ExpirationFlag
        fileprivate let reportProgressHandler: @Sendable (Int, Int, String) -> Void
        fileprivate let finishHandler: @Sendable (Bool, String) -> Void

        /// Synchronously flipped to `true` as soon as iOS signals background expiration.
        var isExpired: Bool {
            expirationFlag.isExpired
        }

        func updateProgress(completedTiles: Int, totalTiles: Int, subtitle: String) {
            reportProgressHandler(completedTiles, totalTiles, subtitle)
        }

        func finish(success: Bool, finalSubtitle: String) {
            finishHandler(success, finalSubtitle)
        }
    }

    private let registeredSlotsLock = NSLock()
    private var registeredSlots: Set<String> = []
    private let pendingLaunches = OSAllocatedUnfairLock<[String: @Sendable (BGTask) -> Void]>(initialState: [:])
    private let slotCursor = OSAllocatedUnfairLock<Int>(initialState: 0)

    private init() {}

    /// Starts background GPU continuation + optional Live Activity for a user-initiated upscale or batch job.
    /// Multi-tile jobs execute inside `BGContinuedProcessingTask` (`.gpu`, `.queue`) when granted by iOS 27,
    /// while foreground single-tile runs bypass the scheduler startup wait and run immediately under a
    /// protected `UIApplication.beginBackgroundTask` window.
    func runWithBackgroundContinuation<T: Sendable>(
        jobID: UUID,
        filename: String,
        outputDimensions: String,
        scaleLabel: String,
        creativityStop: Int,
        totalTiles: Int,
        expirationDrainTimeoutSeconds: Double = IOSBackgroundUpscaleCoordinator.maxExpirationDrainSeconds,
        onExpired: @escaping @Sendable () -> Void,
        onDrainBeforeExpiration: (@Sendable () async -> Void)? = nil,
        operation: @escaping @Sendable (_ handle: ActiveHandle) async throws -> T
    ) async throws -> T {
        let clampedDrainTimeout = min(Self.maxExpirationDrainSeconds, max(0.1, expirationDrainTimeoutSeconds))
        let initialTitle = "Upscaling \(filename)"
        let initialSubtitle = "0 of \(max(1, totalTiles)) tiles · \(scaleLabel)"

        let isForegroundActive = await MainActor.run {
            IOSLiveActivityManager.shared.start(
                jobID: jobID.uuidString,
                filename: filename,
                outputDimensions: outputDimensions,
                scaleLabel: scaleLabel,
                creativityStop: creativityStop,
                totalTiles: totalTiles
            )
            return UIApplication.shared.applicationState == .active
        }

        let supportsGPU = BGTaskScheduler.supportedResources.contains(.gpu)
        // Avoid the BGTaskScheduler launch-wait startup stall on foreground single-tile runs,
        // where a single 1024^2 tile fits comfortably inside iOS's beginBackgroundTask grace window.
        let shouldAttemptContinuedTask = (totalTiles > 1) || !isForegroundActive

        if shouldAttemptContinuedTask {
            let resultFromBGTask: Result<T, Error>? = await attemptContinuedTask(
                title: initialTitle,
                subtitle: initialSubtitle,
                totalTiles: totalTiles,
                requireGPU: supportsGPU,
                drainTimeoutSeconds: clampedDrainTimeout,
                onExpired: onExpired,
                onDrainBeforeExpiration: onDrainBeforeExpiration,
                operation: operation
            )
            if let resultFromBGTask {
                switch resultFromBGTask {
                case .success(let value):
                    await IOSLiveActivityManager.shared.end(completedTiles: totalTiles, totalTiles: totalTiles, phase: "completed")
                    return value
                case .failure(let error):
                    let outcome = Self.liveActivityFailureOutcome(for: error)
                    await IOSLiveActivityManager.shared.end(
                        completedTiles: outcome.completedTiles,
                        totalTiles: totalTiles,
                        phase: outcome.phase
                    )
                    throw error
                }
            }
        }

        // Fallback (and fast path for foreground single-tile runs): UIApplication background grace window
        // with atomic expiration cancellation + bounded checkpoint drain before endBackgroundTask.
        let shortToken = String(jobID.uuidString.replacingOccurrences(of: "-", with: "").prefix(8)).lowercased()
        let fallbackTaskID = Self.taskIdentifierPrefix + "fg.\(shortToken)"
        let expirationFlag = ExpirationFlag()
        let operationDone = CompletionSignal()
        let bgIDBox = OSAllocatedUnfairLock<UIBackgroundTaskIdentifier>(initialState: .invalid)

        let endBackgroundTaskOnce: @Sendable () -> Void = {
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

        let bgID = await MainActor.run {
            UIApplication.shared.beginBackgroundTask(withName: "UpcelloUpscale-\(shortToken)") {
                expirationFlag.markExpired()
                onExpired()
                Task.detached(priority: .userInitiated) {
                    await Self.drainBeforeSuspension(
                        operationDone: operationDone,
                        budgetSeconds: clampedDrainTimeout,
                        onDrainBeforeExpiration: onDrainBeforeExpiration
                    )
                    endBackgroundTaskOnce()
                }
            }
        }
        bgIDBox.withLock { $0 = bgID }
        defer { endBackgroundTaskOnce() }

        let handle = ActiveHandle(
            taskIdentifier: fallbackTaskID,
            expirationFlag: expirationFlag,
            reportProgressHandler: { done, total, subtitle in
                Task { @MainActor in
                    IOSLiveActivityManager.shared.update(completedTiles: done, totalTiles: total, phase: "upscaling", thermal: subtitle)
                }
            },
            finishHandler: { _, _ in }
        )
        do {
            let value = try await operation(handle)
            operationDone.signal()
            await IOSLiveActivityManager.shared.end(completedTiles: totalTiles, totalTiles: totalTiles, phase: "completed")
            return value
        } catch {
            operationDone.signal()
            if let onDrainBeforeExpiration {
                await Self.runBoundedAsync(timeoutSeconds: clampedDrainTimeout, onDrainBeforeExpiration)
            }
            let outcome = Self.liveActivityFailureOutcome(for: error)
            await IOSLiveActivityManager.shared.end(
                completedTiles: outcome.completedTiles,
                totalTiles: totalTiles,
                phase: outcome.phase
            )
            throw error
        }
    }

    private static func liveActivityFailureOutcome(for error: Error) -> (phase: String, completedTiles: Int) {
        if case UpcelloEngineError.pausedForThermal(let done, _) = error {
            return ("paused_thermal", done)
        }
        if case UpcelloImageIOError.thermalPaused(_, let done, _) = error {
            return ("paused_thermal", done)
        }
        if case UpcelloImageIOError.thermalPauseRequired = error {
            return ("paused_thermal", 0)
        }
        if error is CancellationError {
            return ("cancelled", 0)
        }
        if case UpcelloEngineError.cancelled = error {
            return ("cancelled", 0)
        }
        return ("failed", 0)
    }

    private func nextReusableTaskIdentifier() -> String {
        let idx = slotCursor.withLock { cursor -> Int in
            let current = cursor
            cursor = (cursor + 1) % Self.reusableTaskIdentifiers.count
            return current
        }
        return Self.reusableTaskIdentifiers[idx]
    }

    private func ensureSlotRegistered(taskID: String) -> Bool {
        registeredSlotsLock.lock()
        defer { registeredSlotsLock.unlock() }
        if registeredSlots.contains(taskID) {
            return true
        }
        let ok = BGTaskScheduler.shared.register(forTaskWithIdentifier: taskID, using: nil) { [weak self] rawTask in
            let launch = self?.pendingLaunches.withLock { $0.removeValue(forKey: taskID) }
            if let launch {
                launch(rawTask)
            } else {
                rawTask.setTaskCompleted(success: false)
            }
        }
        if ok {
            registeredSlots.insert(taskID)
        }
        return ok
    }

    private func attemptContinuedTask<T: Sendable>(
        title: String,
        subtitle: String,
        totalTiles: Int,
        requireGPU: Bool,
        drainTimeoutSeconds: Double,
        onExpired: @escaping @Sendable () -> Void,
        onDrainBeforeExpiration: (@Sendable () async -> Void)?,
        operation: @escaping @Sendable (_ handle: ActiveHandle) async throws -> T
    ) async -> Result<T, Error>? {
        let taskID = nextReusableTaskIdentifier()
        guard ensureSlotRegistered(taskID: taskID) else { return nil }

        let bridge = BGContinuationBridge<T>()
        let launchBlock: @Sendable (BGTask) -> Void = { rawTask in
            guard let continuedTask = rawTask as? BGContinuedProcessingTask else {
                rawTask.setTaskCompleted(success: false)
                bridge.resumeOnce(with: nil)
                return
            }

            bridge.started.withLock { $0 = true }
            let taskBox = ContinuedTaskBox(continuedTask)
            let expirationFlag = ExpirationFlag()
            let operationDone = CompletionSignal()
            taskBox.update(completedTiles: 0, totalTiles: max(1, totalTiles), title: title, subtitle: subtitle)

            continuedTask.expirationHandler = {
                // Flip atomic cancel flag synchronously so the active Metal 4.1 CB loop stops at the next boundary,
                // cancel the Swift task, wait for unwind + async checkpoint drain (<= 1.5 s), then complete task.
                expirationFlag.markExpired()
                onExpired()
                Task.detached(priority: .userInitiated) {
                    await Self.drainBeforeSuspension(
                        operationDone: operationDone,
                        budgetSeconds: drainTimeoutSeconds,
                        onDrainBeforeExpiration: onDrainBeforeExpiration
                    )
                    taskBox.completeOnce(success: false)
                }
            }

            let handle = ActiveHandle(
                taskIdentifier: taskID,
                expirationFlag: expirationFlag,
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
                    operationDone.signal()
                    taskBox.completeOnce(success: true)
                    bridge.resumeOnce(with: .success(output))
                } catch {
                    operationDone.signal()
                    if let onDrainBeforeExpiration {
                        await Self.runBoundedAsync(timeoutSeconds: drainTimeoutSeconds, onDrainBeforeExpiration)
                    }
                    taskBox.completeOnce(success: false)
                    bridge.resumeOnce(with: .failure(error))
                }
            }
        }

        pendingLaunches.withLock { $0[taskID] = launchBlock }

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

        guard submitResult else {
            _ = pendingLaunches.withLock { $0.removeValue(forKey: taskID) }
            return nil
        }

        return await withCheckedContinuation { cont in
            bridge.setContinuation(cont)
            Task.detached(priority: .utility) { [weak self] in
                try? await Task.sleep(for: .milliseconds(900))
                let claimedStaleLaunch = self?.pendingLaunches.withLock { $0.removeValue(forKey: taskID) } != nil
                let didStart = bridge.started.withLock { $0 }
                if claimedStaleLaunch && !didStart {
                    BGTaskScheduler.shared.cancel(taskRequestWithIdentifier: taskID)
                    bridge.resumeOnce(with: nil)
                }
            }
        }
    }

    private static func drainBeforeSuspension(
        operationDone: CompletionSignal,
        budgetSeconds: Double,
        onDrainBeforeExpiration: (@Sendable () async -> Void)?
    ) async {
        let clampedBudget = min(maxExpirationDrainSeconds, max(0.1, budgetSeconds))
        let deadline = CFAbsoluteTimeGetCurrent() + clampedBudget
        // Reserve a bounded tail window for explicit async checkpoint draining if the active CB takes longer.
        let opWaitBudget = (onDrainBeforeExpiration != nil)
            ? min(1.0, clampedBudget * 0.65)
            : clampedBudget
        _ = await operationDone.wait(timeoutSeconds: opWaitBudget)
        if let onDrainBeforeExpiration {
            let remaining = max(0.05, deadline - CFAbsoluteTimeGetCurrent())
            await runBoundedAsync(timeoutSeconds: remaining, onDrainBeforeExpiration)
        }
    }

    private static func runBoundedAsync(
        timeoutSeconds: Double,
        _ work: @escaping @Sendable () async -> Void
    ) async {
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            let gate = OSAllocatedUnfairLock<CheckedContinuation<Void, Never>?>(initialState: cont)
            let resumeOnce: @Sendable () -> Void = {
                let pending = gate.withLock { slot -> CheckedContinuation<Void, Never>? in
                    let c = slot
                    slot = nil
                    return c
                }
                pending?.resume()
            }
            let clamped = max(0.0, timeoutSeconds)
            DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + clamped) {
                resumeOnce()
            }
            Task.detached(priority: .userInitiated) {
                await work()
                resumeOnce()
            }
        }
    }
}
