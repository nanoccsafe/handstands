import Foundation

// --------------------------------------------------------------------------- #
// When the app may analyse recordings on its own (chainlink #112): "the app
// should probably start analyzing the videos which haven't been analyzed yet
// after a period of inactivity" (user request, 2026-11-30).
//
// The decision is a pure function of the phone's state, so it can be tested
// without a clock, a battery or a camera: `AutoAnalysisPolicy.mayRun` says
// whether this is a good moment, and `pending` says which rows are waiting.
// `AnalysisQueue` is what acts on the answer; nothing here knows about
// timers, SwiftData or `AnalysisService`.
// --------------------------------------------------------------------------- #

/// Everything the policy needs to know, in one value — what the queue reads
/// from `UserDefaults`, the scene, the camera screen, itself, the wall clock,
/// `ProcessInfo` and `UIDevice` before every decision.
struct AutoAnalysisConditions: Equatable {
    /// The Settings toggle (`AnalysisSettingsStorage.enabledKey`).
    var enabled: Bool
    /// `scenePhase == .active`.
    var appActive: Bool
    /// A take is being captured (the red light is on) — not merely that the
    /// Record screen is open (chainlink #114).
    var recording: Bool
    /// A `SessionDetailView` / `AnalyseVideoView` run is in progress.
    var manualRunning: Bool
    /// Seconds since the user last did something that matters (navigation,
    /// a manual run, the app coming back to the foreground) — what makes the
    /// run happen "after a period of inactivity".
    var secondsSinceActivity: Double
    /// `ProcessInfo.processInfo.thermalState`.
    var thermal: ProcessInfo.ThermalState
    /// `ProcessInfo.processInfo.isLowPowerModeEnabled`.
    var lowPowerMode: Bool
    /// `UIDevice.current.batteryLevel`: 0…1, or -1 when unknown (the
    /// simulator reports -1).
    var batteryLevel: Float
    /// The phone is plugged in (charging or already full).
    var charging: Bool
}

/// The one place the automatic analysis decides anything.
enum AutoAnalysisPolicy {
    /// How long the app must sit untouched before it starts working on its
    /// own: long enough not to race a user who is about to open a take, short
    /// enough that the acceptance run ("wait ~30 s") sees it.
    static let idleSeconds = 20.0

    /// The lowest battery the queue may start a run at, unless the phone is
    /// charging (an analysis is a few seconds of CPU, but not one to spend
    /// the last of the charge on).
    static let minBattery: Float = 0.30

    /// Is this a good moment to analyse in the background (well — while the
    /// app is open and idle)?
    static func mayRun(_ c: AutoAnalysisConditions) -> Bool {
        // The user is driving: something is recording, a manual run is on
        // screen, or the app is not even in front.
        guard c.enabled, c.appActive, !c.recording, !c.manualRunning else { return false }
        // "After a period of inactivity" — exactly the threshold, so a tick
        // that lands on 20 s may start.
        guard c.secondsSinceActivity >= idleSeconds else { return false }
        // A hot phone (or one in Low Power Mode) is telling us to stop; the
        // session stays pending for the next cool, idle moment.
        guard c.thermal == .nominal || c.thermal == .fair else { return false }
        guard !c.lowPowerMode else { return false }
        // Unknown battery (the simulator's -1) must not block the run.
        return c.charging || c.batteryLevel < 0 || c.batteryLevel >= minBattery
    }

    /// Is this a good moment to analyse from the background task (chainlink
    /// #114) — on battery as well as on the charger?
    ///
    /// The app is not in front here, so `appActive`, `recording`,
    /// `manualRunning` and the idle clock say nothing: iOS only runs the
    /// task when the phone is idle, and the Record screen does not exist.
    /// What still applies is the protection the foreground queue has — the
    /// toggle, a cool phone, no Low Power Mode, and a battery that can fund
    /// the work unless the phone is charging.
    static func mayRunInBackground(_ c: AutoAnalysisConditions) -> Bool {
        guard c.enabled else { return false }
        guard c.thermal == .nominal || c.thermal == .fair else { return false }
        guard !c.lowPowerMode else { return false }
        // Unknown battery (the simulator's -1) must not block the run.
        return c.charging || c.batteryLevel < 0 || c.batteryLevel >= minBattery
    }

    /// May the queue keep working once a continued-processing window is
    /// attached (chainlink #115)? This is the one case where the app may
    /// analyse without being in front: the user stopped a take and locked
    /// the phone.
    ///
    /// - When the app is not active and a task is attached, the background
    ///   guards apply (`mayRunInBackground`): toggle, heat, Low Power Mode,
    ///   battery. The phone is locked, so the idle clock says nothing.
    /// - Otherwise it is the existing rule for a run already in flight: the
    ///   idle clock gates *starting*, not finishing, so it is ignored.
    /// - A take being captured always stops the work, attached or not.
    static func mayContinue(
        _ c: AutoAnalysisConditions,
        continuedAttached: Bool
    ) -> Bool {
        guard !c.recording else { return false }
        if continuedAttached && !c.appActive {
            return mayRunInBackground(c)
        }
        var inFlight = c
        inFlight.secondsSinceActivity = idleSeconds
        return mayRun(inFlight)
    }

    /// The rows still waiting for a first analysis, newest take first — the
    /// order the History list shows, so the most recent attempt is analysed
    /// first. Whether the movie file is actually there is not checked here:
    /// that needs the Recordings folder, and `AnalysisQueue` is what has it.
    static func pending(_ sessions: [Session]) -> [Session] {
        sessions
            .filter { $0.analyzedAt == nil }
            .sorted { $0.recordedAt > $1.recordedAt }
    }
}

/// The `@AppStorage` key and words behind the Settings toggle (chainlink
/// #112), in one place so `SettingsView` and `AnalysisQueue` cannot disagree
/// about the spelling or the default.
enum AnalysisSettingsStorage {
    static let enabledKey = "autoAnalysis"

    /// A fresh install analyses new recordings automatically (the user's
    /// request); the toggle is how it is turned off.
    static let defaultEnabled = true

    /// The footer under the toggle, one string so the test can pin the exact
    /// words. It covers every path: the continued task submitted when a take
    /// is stopped (chainlink #115, iOS 26+), the foreground idle queue
    /// (chainlink #112) and the background task (chainlink #113, #114), with
    /// the same battery/thermal guards.
    static let explanation =
        "Starts when you stop a take and keeps going if you lock the phone; "
        + "otherwise runs when the app is idle or iOS allows. "
        + "Pauses below 30% battery, in Low Power Mode or when the phone is hot."

    /// The toggle out of a defaults store: a key that was never written reads
    /// as the default, a written `false` reads as off.
    static func isEnabled(_ defaults: UserDefaults) -> Bool {
        defaults.object(forKey: enabledKey) == nil
            ? defaultEnabled
            : defaults.bool(forKey: enabledKey)
    }
}
