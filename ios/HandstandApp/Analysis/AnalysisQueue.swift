import BackgroundTasks
import Foundation
import Observation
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
// --------------------------------------------------------------------------- #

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

    /// - Parameters:
    ///   - context: the History context — the container's `mainContext` in
    ///     the app, so a result saved here is the one History already shows.
    ///   - recordingsDirectory: where the movies live; the app passes
    ///     `RecordingFile.directory()`, a test its own folder.
    ///   - defaults: where the Settings toggle is read from.
    init(
        context: ModelContext,
        recordingsDirectory: URL? = nil,
        defaults: UserDefaults = .standard
    ) {
        self.defaults = defaults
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
    func setAppActive(_ active: Bool) {
        guard appActive != active else { return }
        appActive = active
        if active {
            startTicking()
        } else {
            stopTicking()
            cancelCurrent()
            scheduleBackgroundIfNeeded()
        }
        reevaluate()
    }

    /// The Record screen opened or closed — now only a safety net
    /// (chainlink #114): what matters is the take itself, which
    /// `CaptureService` reports through the same call. Closing the screen
    /// with a take still open (a dismissed sheet) must never leave the queue
    /// paused.
    func setRecording(_ recording: Bool) {
        guard self.recording != recording else { return }
        self.recording = recording
        reevaluate()
    }

    /// A take finished saving and is in History (chainlink #114): analyse it
    /// now instead of waiting out the idle period. The newest take is first
    /// in `pending`, so the take that just stopped is the one that starts.
    /// Pressing Record again cancels it immediately (`cancelCurrent`) and the
    /// row stays pending for the next stop or idle moment.
    func takeSaved() {
        lastActivity = .distantPast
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
        if isRunning {
            var stillAllowed = now
            // Same conditions with the idle gate satisfied: if that is false,
            // something other than fresh activity took the phone away.
            stillAllowed.secondsSinceActivity = AutoAnalysisPolicy.idleSeconds
            if !AutoAnalysisPolicy.mayRun(stillAllowed) {
                cancelCurrent()
            }
        } else if AutoAnalysisPolicy.mayRun(now) {
            startNext()
        }
        refreshRemaining()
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
            start(next, movie: movie, store: store)
            return
        }
        refreshRemaining()
    }

    private func start(_ session: Session, movie: URL, store: SessionStore) {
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
                store: store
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
}
