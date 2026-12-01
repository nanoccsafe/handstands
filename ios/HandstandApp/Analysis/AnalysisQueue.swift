import BackgroundTasks
import Foundation
import Observation
import os
import SwiftData
import UIKit

// --------------------------------------------------------------------------- #
// Analyses the recordings nobody has analysed yet, on its own, while the app
// is open and idle (chainlink #112): the user's request of 2026-11-30, "the
// app should probably start analyzing the videos which haven't been analyzed
// yet after a period of inactivity".
//
// A take that is stopped is analysed as soon as it lands in History
// (chainlink #114): `takeSaved()` skips the idle wait, so the Record screen
// can stay open between takes — "just trigger it as soon as the video is
// stopped but in way that doesnt prevent me from starting a new video
// recording". Pressing Record again cancels the run in flight and starts the
// camera at once; the cancelled take stays pending for the next stop.
//
// It is deliberately dumb about *when*: every 5 s it asks `AutoAnalysisPolicy`
// whether this is a good moment, and only then starts the next pending row.
// The work is a normal `AnalysisService` run — its own instance, with the
// row's own store — so the result lands on the row exactly like a manual run:
// `analyzedAt`, score, and the diagnostics JSON beside the movie.
//
// Anything that means "the user needs the phone now" (opening the camera, a
// manual analysis, the app leaving the foreground, a hot or low battery)
// cancels the run in flight. Cancelling saves nothing (`AnalysisService`'s
// generation), so the row simply stays pending for the next idle period.
//
// The one exception is a take the user just stopped (chainlink #115, iOS 26+):
// `takeSaved()` also submits a `BGContinuedProcessingTask`, and while that
// task is attached, locking the phone no longer cancels the run — the window
// drains the pending takes newest first with the system's own progress UI.
// When it is not attached (older iOS, the toggle off, or a failed submit),
// everything above still holds: the app leaving the foreground cancels the
// run and hands the rest to the `BGProcessingTask`.
// --------------------------------------------------------------------------- #

private let logger = Logger(subsystem: "com.nanoccsafe.handstand", category: "AnalysisQueue")

/// Why a continued-processing request was not submitted. Nothing the user can
/// act on: the take simply stays pending for the other two paths.
private enum ContinuedSubmitError: Error {
    /// The scheduler refused to register a handler for the concrete identifier
    /// (the Info.plist wildcard should have permitted it).
    case handlerNotRegistered
}

/// One queue for the whole app, created in `HandstandApp` and passed down with
/// `.environment(queue)`.
@MainActor
@Observable
final class AnalysisQueue {
    /// The movie file being analysed right now, for the History row that says
    /// "Analysing…"; `nil` when nothing is running.
    private(set) var current: String?

    /// How many rows are still waiting for a first analysis (not counting the
    /// one running), for the History header.
    private(set) var remaining = 0

    /// The queue's own run: an automatic analysis must not share state with a
    /// screen's `AnalysisService`, or opening a take would fight over it.
    private let service = AnalysisService()
    /// The store the runs write through; `nil` when the Recordings folder
    /// could not be opened, which simply means there is nothing to analyse.
    private let store: SessionStore?
    /// Where the Settings toggle lives — injectable so a test never has to
    /// write the app's real defaults.
    private let defaults: UserDefaults
    /// How the queue asks iOS for a continued-processing window (chainlink
    /// #115): injectable so the tests never submit to the real
    /// `BGTaskScheduler` — the test host must not register a real
    /// `BGTaskScheduler` identifier, which would raise. `nil` on iOS before 26, where
    /// there is no such task.
    private var submitContinuedTask: (@MainActor () throws -> Void)?

    /// The conditions `AutoAnalysisPolicy` reads, gathered here.
    private var appActive = false
    /// A take is being captured (the red light is on), not just that the
    /// Record screen is open (chainlink #114). While it is true, any run in
    /// flight is cancelled — analysis must never delay the next take.
    private var recording = false
    private var manualRunning = false
    /// When the user last did something that should pause the queue.
    private var lastActivity = Date()
    /// Rows whose run failed (or whose movie is gone) this launch: one bad
    /// file must not loop forever between ticks.
    private var skipped: Set<String> = []
    /// Is `service` in the middle of a run this queue started?
    private var isRunning = false
    /// Bumped whenever a run starts or is cancelled: a run that wakes up
    /// after its cancellation cannot report on a newer one.
    private var runToken = 0
    /// The 5 s evaluation loop, alive only while the app is active.
    private var ticker: Task<Void, Never>?
    /// The background task run in flight (chainlink #113): expiry cancels it
    /// and it stays pending; `backgroundCompleted` makes the task's single
    /// `setTaskCompleted` call safe from the expiry handler and the run.
    private var backgroundExpired = false
    private var backgroundCompleted = false

    /// The continued-processing window attached by iOS 26 (chainlink #115).
    /// Kept as `BGTask` so the rest of the queue — the app still deploys to
    /// iOS 17 — can hold it; the iOS 26 code casts it back for progress and
    /// title updates. `continuedCompleted` is the same single-`setTaskCompleted`
    /// guard as `backgroundCompleted`, `continuedSubmitted` stops a second
    /// `takeSaved()` from asking for a duplicate window, and `continuedDone`
    /// is how many takes this window has finished (the "n of total" subtitle).
    private var continuedTask: BGTask?
    private var continuedCompleted = false
    private var continuedExpired = false
    private var continuedSubmitted = false
    private var continuedDone = 0
    /// The 1 s progress pump for the attached continued task.
    private var continuedProgress: Task<Void, Never>?

    /// - Parameters:
    ///   - context: the History context — the container's `mainContext` in
    ///     the app, so a result saved here is the one History already shows.
    ///   - recordingsDirectory: where the movies live; the app passes
    ///     `RecordingFile.directory()`, a test its own folder.
    ///   - defaults: where the Settings toggle is read from.
    ///   - submitContinued: how to submit the iOS 26 continued-processing
    ///     request; the app leaves it `nil` and the queue builds the real
    ///     request, the tests pass a no-op so nothing reaches the scheduler.
    init(
        context: ModelContext,
        recordingsDirectory: URL? = nil,
        defaults: UserDefaults = .standard,
        submitContinued: (@MainActor () throws -> Void)? = nil
    ) {
        self.defaults = defaults
        self.submitContinuedTask = nil
        let directory = recordingsDirectory ?? (try? RecordingFile.directory())
        if let directory {
            store = SessionStore(context: context, recordingsDirectory: directory)
        } else {
            store = nil
        }
        // Battery level and state are only reported while monitoring is on;
        // the simulator then answers -1, which the policy reads as "unknown,
        // do not block on me".
        UIDevice.current.isBatteryMonitoringEnabled = true

        if let submitContinued {
            submitContinuedTask = submitContinued
        } else if #available(iOS 26, *) {
            // The Info.plist wildcard only permits the `…continued.*`
            // family; the system looks the handler up by the *submitted*
            // identifier, so each submission registers its own concrete
            // identifier here — one registration per identifier, never a
            // second one (iOS kills the app for that), and continued
            // registrations are exempt from the before-launch rule.
            // `[weak self]` avoids the queue retaining itself through the
            // scheduler.
            submitContinuedTask = { [weak self] in
                try Self.submitContinuedRequest { task in
                    self?.attachContinued(task)
                }
            }
        }
    }

    // MARK: - What the UI tells the queue

    /// The user did something: restart the idle clock. Also re-evaluates, so
    /// an action that opens a screen (which sets `manualRunning` separately)
    /// is felt at once rather than on the next tick.
    func noteActivity() {
        lastActivity = Date()
        reevaluate()
    }

    /// The app entered or left the foreground. The ticker only exists while
    /// the app is active; leaving it stops the foreground path and asks iOS
    /// for a background run when there is still work (chainlink #113).
    ///
    /// With a continued-processing window attached (chainlink #115) leaving
    /// the foreground must NOT cancel the run: that is exactly the case the
    /// window exists for — the user locked the phone right after Stop.
    func setAppActive(_ active: Bool) {
        guard appActive != active else { return }
        appActive = active
        if active {
            startTicking()
        } else {
            stopTicking()
            if continuedTask == nil {
                cancelCurrent()
                scheduleBackgroundIfNeeded()
            }
        }
        reevaluate()
    }

    /// The Record screen opened or closed — now only a safety net
    /// (chainlink #114): what matters is the take itself, which
    /// `CaptureService` reports through the same call. Closing the screen
    /// with a take still open (a dismissed sheet) must never leave the queue
    /// paused.
    ///
    /// Pressing Record is the one thing that always ends a continued window
    /// (chainlink #115): the run is cancelled as before and the attached task
    /// completes as failed, so the next Stop submits a fresh one.
    func setRecording(_ recording: Bool) {
        guard self.recording != recording else { return }
        self.recording = recording
        if recording {
            // A new take is starting: the next Stop may ask for a fresh
            // window even if a previous request never attached.
            continuedSubmitted = false
            if continuedTask != nil {
                cancelCurrent()
                completeContinued(success: false)
            }
        }
        reevaluate()
    }

    /// A take finished saving and is in History (chainlink #114): analyse it
    /// now instead of waiting out the idle period. The newest take is first
    /// in `pending`, so the take that just stopped is the one that starts.
    /// Pressing Record again cancels it immediately (`cancelCurrent`) and the
    /// row stays pending for the next stop or idle moment.
    ///
    /// On iOS 26 this also asks for a continued-processing window (chainlink
    /// #115), so locking the phone does not stop the analysis. A second Stop
    /// while that window is attached does not submit another request: the
    /// attached window picks the new take up.
    func takeSaved() {
        lastActivity = .distantPast
        submitContinuedIfNeeded()
        reevaluate()
    }

    /// A manual analysis (SessionDetailView / AnalyseVideoView) started or
    /// ended: while it runs, the queue stays out of the way.
    func setManualRunning(_ running: Bool) {
        guard manualRunning != running else { return }
        manualRunning = running
        if running { noteActivity() } else { reevaluate() }
    }

    /// Stops the run in flight (if any) without starting another: the row
    /// stays pending. Used when a screen opens on the file being analysed, so
    /// the same movie is never read twice at once.
    func cancelCurrent() {
        guard isRunning else { return }
        isRunning = false
        runToken += 1
        service.cancel()
        current = nil
        refreshRemaining()
    }

    // MARK: - The loop

    /// Asks the policy once: cancel what must stop, start what may start.
    ///
    /// The idle clock gates *starting*, not finishing: the user scrolling
    /// through History resets it, and that must not throw away a run that is
    /// seconds from saving a result. Every other condition — the toggle, the
    /// camera, a manual run, the app leaving, heat, Low Power Mode, a low
    /// battery — stops the run in flight as well.
    private func reevaluate() {
        let now = conditions()
        let attached = continuedTask != nil
        if isRunning {
            // A continued window (chainlink #115) keeps the run alive while
            // the app is inactive; without one, leaving the foreground still
            // cancels it. `mayContinue` covers both.
            if !AutoAnalysisPolicy.mayContinue(now, continuedAttached: attached) {
                cancelCurrent()
            }
        } else if attached && !now.appActive {
            // The phone is locked with a window attached: start the next take
            // under the background guards, not the foreground idle rule.
            if AutoAnalysisPolicy.mayContinue(now, continuedAttached: true) {
                startNext()
            }
        } else if AutoAnalysisPolicy.mayRun(now) {
            startNext()
        }
        refreshRemaining()

        // A continued window that has nothing left, or that cannot make
        // progress (a hot phone, Low Power Mode, a low battery, the toggle
        // off), ends now instead of sitting at 0 % until iOS expires it. The
        // rest stays pending for the background task.
        guard continuedTask != nil, !continuedExpired, !continuedCompleted, !isRunning else {
            return
        }
        if remaining == 0
            || (!now.recording && !AutoAnalysisPolicy.mayContinue(now, continuedAttached: true))
        {
            scheduleBackgroundIfNeeded()
            completeContinued(success: true)
        }
    }

    private func startTicking() {
        guard ticker == nil else { return }
        ticker = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(5))
                guard !Task.isCancelled, let self else { return }
                self.reevaluate()
            }
        }
    }

    private func stopTicking() {
        ticker?.cancel()
        ticker = nil
    }

    /// The phone's state, read fresh every time: UserDefaults may have changed,
    /// the battery moves, and `thermalState` is the whole point of checking.
    /// Internal rather than private so `AnalysisQueueTests` can pin what
    /// `takeSaved` leaves behind (chainlink #114).
    func conditions() -> AutoAnalysisConditions {
        let device = UIDevice.current
        return AutoAnalysisConditions(
            enabled: AnalysisSettingsStorage.isEnabled(defaults),
            appActive: appActive,
            recording: recording,
            manualRunning: manualRunning,
            // The 5 s tick is not the only caller (`noteActivity` re-evaluates
            // on every screen change), so the clock is read here, not stored.
            secondsSinceActivity: Date().timeIntervalSince(lastActivity),
            thermal: ProcessInfo.processInfo.thermalState,
            lowPowerMode: ProcessInfo.processInfo.isLowPowerModeEnabled,
            batteryLevel: device.batteryLevel,
            charging: device.batteryState == .charging || device.batteryState == .full
        )
    }

    /// The next pending row, oldest failure aside, started as one normal
    /// analysis run. Returns immediately — the run itself is awaited in its
    /// own task so the safety checks above keep ticking.
    private func startNext() {
        guard !isRunning, let store else { return }
        var candidates = AutoAnalysisPolicy
            .pending((try? store.sessions()) ?? [])
            .filter { !skipped.contains($0.movieFilename) }
        while let next = candidates.first {
            let movie = store.movieURL(for: next)
            // A row whose file went missing is skipped like a failed run —
            // the diagnostics and pose cache sit beside the movie, so there is
            // nothing to analyse anyway.
            guard FileManager.default.fileExists(atPath: movie.path) else {
                skipped.insert(next.movieFilename)
                candidates.removeFirst()
                continue
            }
            start(
                next,
                movie: movie,
                store: store,
                // A run started while the app is not in front is a background
                // run (chainlink #113/#115): MediaPipe's CPU delegate, no GPU.
                processing: appActive ? .foreground : .background
            )
            return
        }
        refreshRemaining()
    }

    private func start(
        _ session: Session,
        movie: URL,
        store: SessionStore,
        processing: PoseProcessing
    ) {
        isRunning = true
        runToken += 1
        let token = runToken
        current = session.movieFilename
        refreshRemaining()
        Task { [weak self] in
            guard let self else { return }
            // Cancelled or replaced before the task got its turn: the run
            // never starts (a newer one may already be waiting).
            guard self.runToken == token, self.isRunning else { return }
            await self.service.analyse(
                movie: movie,
                holdType: session.holdType,
                session: session,
                store: store,
                processing: processing
            )
            // A cancelled run already cleared `isRunning` and bumped the
            // token: this one has nothing left to say.
            guard self.runToken == token else { return }
            self.isRunning = false
            self.current = nil
            // One failure must not loop forever: the row is left pending for
            // the next launch, not retried on every tick.
            if case .failed = self.service.state {
                self.skipped.insert(session.movieFilename)
            }
            self.refreshRemaining()
            // With a continued window attached this is where the next pending
            // take starts (or the window ends).
            self.continuedRunFinished()
        }
    }

    /// "N waiting for analysis": the rows the policy would hand out next,
    /// minus the one in flight and the ones this launch gave up on.
    private func refreshRemaining() {
        guard let store else {
            remaining = 0
            return
        }
        remaining = AutoAnalysisPolicy
            .pending((try? store.sessions()) ?? [])
            .filter {
                !skipped.contains($0.movieFilename) && $0.movieFilename != current
            }
            .count
    }

    // MARK: - Background processing (chainlink #113)

    /// Runs the pending recordings for a `BGProcessingTask`, one at a time,
    /// through the same `AnalysisService` path as the foreground queue.
    ///
    /// The app is in the background here: there is no ticker and no UI. iOS
    /// may run the task on battery as well as on the charger (chainlink
    /// #114), so before each take the same battery/thermal/Low Power Mode
    /// guards as the foreground queue are checked. If one says stop, the
    /// loop ends, another request is submitted and the task completes
    /// successfully — the rest of the work waits for the next window.
    /// Expiry cancels the run in flight — nothing is saved and the row stays
    /// pending — and completes the task as failed; an empty list completes it
    /// successfully.
    func runBackground(_ task: BGProcessingTask) {
        backgroundExpired = false
        backgroundCompleted = false

        // A continued window (chainlink #115) already owns the analysis; two
        // paths must not fight over the same `AnalysisService`.
        guard continuedTask == nil else {
            completeBackground(task, success: true)
            return
        }

        guard AnalysisSettingsStorage.isEnabled(defaults), let store else {
            scheduleBackgroundIfNeeded()
            completeBackground(task, success: true)
            return
        }

        // No foreground run may overlap the background one: a scene change
        // can race the launch, so stop anything still in flight.
        cancelCurrent()

        task.expirationHandler = { [weak self] in
            Task { @MainActor [weak self] in
                guard let self else {
                    task.setTaskCompleted(success: false)
                    return
                }
                self.backgroundExpired = true
                self.cancelCurrent()
                self.scheduleBackgroundIfNeeded()
                self.completeBackground(task, success: false)
            }
        }

        Task { [weak self] in
            guard let self else { return }
            await self.runPendingInBackground(task: task, store: store)
        }
    }

    /// The sequential loop behind `runBackground`: the same policy and
    /// skip-on-failure rule as the foreground queue, but awaited one row at a
    /// time so the task knows exactly when the list is empty.
    private func runPendingInBackground(task: BGProcessingTask, store: SessionStore) async {
        while !backgroundExpired {
            guard let next = nextBackgroundCandidate(store: store) else { break }
            // The same guards as the foreground queue, now that the task may
            // run on battery (chainlink #114): a hot phone, Low Power Mode or
            // a low battery ends this window. Nothing is started, the rest
            // stays pending, and the post-loop code asks iOS for another run.
            guard AutoAnalysisPolicy.mayRunInBackground(conditions()) else { break }
            let movie = store.movieURL(for: next)
            // A row whose file is gone is skipped like a failed run: the
            // diagnostics and pose cache sit beside the movie, so there is
            // nothing to analyse.
            guard FileManager.default.fileExists(atPath: movie.path) else {
                skipped.insert(next.movieFilename)
                continue
            }

            isRunning = true
            runToken += 1
            let token = runToken
            current = next.movieFilename
            refreshRemaining()
            await service.analyse(
                movie: movie,
                holdType: next.holdType,
                session: next,
                store: store,
                processing: .background
            )
            // Expiry (or a foreground takeover) cancelled this run: nothing
            // was saved and the row stays pending for the next window.
            guard runToken == token else { break }
            isRunning = false
            current = nil
            // One bad file must not loop forever: same rule as the queue.
            if case .failed = service.state {
                skipped.insert(next.movieFilename)
            }
            refreshRemaining()
        }

        // Expiry has already completed the task (and asked for another run).
        guard !backgroundExpired else { return }
        scheduleBackgroundIfNeeded()
        completeBackground(task, success: true)
    }

    private func nextBackgroundCandidate(store: SessionStore) -> Session? {
        AutoAnalysisPolicy
            .pending((try? store.sessions()) ?? [])
            .first { !skipped.contains($0.movieFilename) }
    }

    /// What the app tells iOS when it leaves the foreground or a background
    /// run ends: ask for another run only if there is still pending work and
    /// the toggle is on.
    private func scheduleBackgroundIfNeeded() {
        guard let store else {
            BackgroundAnalysis.schedule(pendingCount: 0, enabled: false)
            return
        }
        let pending = AutoAnalysisPolicy.pending((try? store.sessions()) ?? []).count
        BackgroundAnalysis.schedule(
            pendingCount: pending,
            enabled: AnalysisSettingsStorage.isEnabled(defaults)
        )
    }

    /// `setTaskCompleted` exactly once, whichever of the run and the expiry
    /// handler gets there first.
    private func completeBackground(_ task: BGProcessingTask, success: Bool) {
        guard !backgroundCompleted else { return }
        backgroundCompleted = true
        task.setTaskCompleted(success: success)
    }

    // MARK: - Continued processing (chainlink #115, iOS 26+)

    /// Registers a handler for one concrete continued identifier and submits
    /// the request. `BGTaskScheduler` looks the handler up by the submitted
    /// identifier; the Info.plist's `…continued.*` wildcard only permits it,
    /// it is never registered as a handler itself. This is the *only*
    /// registration: each submission's identifier is unique, so no
    /// identifier is ever registered twice (iOS kills the app on a second
    /// registration of the same one). Continued registrations are exempt
    /// from the "before launch finishes" rule, so doing it here is allowed.
    @available(iOS 26, *)
    private static func submitContinuedRequest(
        attaching attach: @escaping @MainActor (BGContinuedProcessingTask) -> Void
    ) throws {
        let request = BackgroundAnalysis.continuedRequest(
            title: "Analysing your take",
            subtitle: "Handstand"
        )
        let registered = BGTaskScheduler.shared.register(
            forTaskWithIdentifier: request.identifier,
            using: nil
        ) { task in
            guard let task = task as? BGContinuedProcessingTask else {
                task.setTaskCompleted(success: false)
                return
            }
            Task { @MainActor in
                attach(task)
            }
        }
        guard registered else { throw ContinuedSubmitError.handlerNotRegistered }
        try BGTaskScheduler.shared.submit(request)
    }

    /// Asks iOS for a continued-processing window when a take is stopped: the
    /// work the user just started may keep running after the phone locks,
    /// with the system's own progress UI. One window at a time — a second
    /// Stop while it is attached is picked up by the same window.
    private func submitContinuedIfNeeded() {
        guard let submit = submitContinuedTask else { return }
        guard continuedTask == nil, !continuedSubmitted else { return }
        guard AnalysisSettingsStorage.isEnabled(defaults) else { return }
        do {
            try submit()
            continuedSubmitted = true
        } catch {
            // Nothing is lost: the take stays pending for the idle queue and
            // the BGProcessingTask. There is no user action for this error.
            logger.error(
                "Continued task could not be submitted: \(error.localizedDescription, privacy: .public)"
            )
        }
    }

    /// iOS 26 launched the continued task submitted by `takeSaved()`: attach
    /// it to the queue and let it drain the pending takes newest first.
    ///
    /// While it is attached, `setAppActive(false)` does not cancel the run and
    /// the background guards (`mayRunInBackground`) decide whether to keep
    /// going. Progress is reported through `task.progress` every second — a
    /// continued task that looks stalled is expired by the system.
    @available(iOS 26, *)
    func attachContinued(_ task: BGContinuedProcessingTask) {
        // Only one window at a time; a duplicate is completed as failed.
        guard continuedTask == nil else {
            task.setTaskCompleted(success: false)
            return
        }
        continuedTask = task
        continuedSubmitted = false
        continuedCompleted = false
        continuedExpired = false
        continuedDone = 0
        task.progress.totalUnitCount = 100
        task.progress.completedUnitCount = 0

        task.expirationHandler = { [weak self] in
            Task { @MainActor [weak self] in
                guard let self else {
                    task.setTaskCompleted(success: false)
                    return
                }
                // Nothing is saved by a cancelled run: the row stays pending
                // for the next window.
                self.continuedExpired = true
                self.cancelCurrent()
                self.scheduleBackgroundIfNeeded()
                self.completeContinued(success: false)
            }
        }

        startContinuedProgress()
        // The take that was stopped may already be running (it started while
        // the app was still in front); otherwise start the newest pending one.
        reevaluate()
    }

    /// One take finished while a window was attached: count it, start the next
    /// if the guards still allow it, and end the window when nothing is left.
    private func continuedRunFinished() {
        guard continuedTask != nil, !continuedExpired, !continuedCompleted else { return }
        continuedDone += 1
        updateContinuedProgress()

        let now = conditions()
        if !now.recording, AutoAnalysisPolicy.mayContinue(now, continuedAttached: true) {
            startNext()
        }
        guard !isRunning else { return }

        // Nothing left, or a guard (heat, Low Power Mode, battery) said stop:
        // end the window and hand any remainder to iOS.
        scheduleBackgroundIfNeeded()
        completeContinued(success: true)
    }

    private func startContinuedProgress() {
        continuedProgress?.cancel()
        continuedProgress = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                self.updateContinuedProgress()
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }

    private func stopContinuedProgress() {
        continuedProgress?.cancel()
        continuedProgress = nil
    }

    /// The progress pump: `completedUnitCount` follows the current take's
    /// `.running(progress)`; with several takes waiting the title says which
    /// one is running.
    private func updateContinuedProgress() {
        guard continuedTask != nil, !continuedCompleted else { return }
        if #available(iOS 26, *) {
            updateContinuedProgress(continuedTask as? BGContinuedProcessingTask)
        }
    }

    @available(iOS 26, *)
    private func updateContinuedProgress(_ task: BGContinuedProcessingTask?) {
        guard let task, !continuedCompleted else { return }
        var progress = 0.0
        if isRunning, case .running(let value) = service.state {
            progress = min(max(value, 0), 1)
        }
        task.progress.completedUnitCount = Int64((progress * 100).rounded())

        let total = continuedDone + remaining + (isRunning ? 1 : 0)
        if total > 1 {
            let current = min(continuedDone + (isRunning ? 1 : 0), total)
            task.updateTitle("Analysing your takes", subtitle: "\(current) of \(total)")
        } else {
            task.updateTitle("Analysing your take", subtitle: "Handstand")
        }
    }

    /// `setTaskCompleted` exactly once for the continued window, then detach:
    /// the next Stop may submit a fresh request.
    private func completeContinued(success: Bool) {
        guard let task = continuedTask, !continuedCompleted else { return }
        continuedCompleted = true
        stopContinuedProgress()
        if #available(iOS 26, *), success, let continued = task as? BGContinuedProcessingTask {
            continued.progress.completedUnitCount = continued.progress.totalUnitCount
        }
        continuedTask = nil
        continuedSubmitted = false
        continuedExpired = false
        continuedDone = 0
        task.setTaskCompleted(success: success)
    }
}
