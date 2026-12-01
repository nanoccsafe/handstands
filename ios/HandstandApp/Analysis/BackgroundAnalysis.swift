import BackgroundTasks
import Foundation

// --------------------------------------------------------------------------- #
// The decisions and plumbing behind the background analysis (chainlink #113):
// a `BGProcessingTask` that iOS may run while the phone is idle — on the
// charger or on battery (chainlink #114: the user, 2026-11-30, "we shouldnt
// wait until the phone is charging").
//
// iOS 26 adds a second, better-fitting task for work the user just started
// (chainlink #115): a `BGContinuedProcessingTask` submitted when a take is
// stopped keeps running after the phone is locked, with the system's own
// progress UI. The Info.plist permits the `…continued.*` family, so every
// submission gets a fresh suffix and registers its own concrete handler
// just before it submits (chainlink #115 review: one registration per
// identifier — a second one kills the app).
//
// The work itself is not here — `AnalysisQueue.runBackground(_:)` and
// `AnalysisQueue.attachContinued(_:)` run the same `AnalysisService` path as
// the foreground idle queue. This type is the small, testable part: the
// identifiers (which must match the generated Info.plist), whether a request
// is worth submitting, and the requests' own rules (no external power
// required, no network, no GPU).
// --------------------------------------------------------------------------- #

/// The identifiers, scheduling rule and requests for the background analysis
/// tasks. `shouldSchedule` is pure so the tests never touch `BGTaskScheduler`.
enum BackgroundAnalysis {
    /// Registered at launch in `HandstandApp` and listed in
    /// `BGTaskSchedulerPermittedIdentifiers` (`ios/project.yml`, which
    /// generates the Info.plist). A unit test pins the two together.
    static let identifier = "com.nanoccsafe.handstand.analysis"

    /// The wildcard family `BGTaskSchedulerPermittedIdentifiers` permits for
    /// the continued-processing handlers (chainlink #115). Each submission
    /// gets a fresh concrete `…continued.<8 hex>` identifier — the system
    /// matches the submitted identifier against this permitted pattern, and
    /// `AnalysisQueue` registers a handler for that concrete identifier
    /// itself, once per submission.
    static let continuedPrefix = "com.nanoccsafe.handstand.continued."
    static let continuedWildcard = continuedPrefix + "*"

    /// A fresh identifier for one submission: the permitted prefix plus eight
    /// lowercase hex characters. Two calls never collide in practice, and the
    /// system can tell each continued task apart in its UI.
    static func continuedIdentifier() -> String {
        let suffix = String(
            UUID().uuidString
                .replacingOccurrences(of: "-", with: "")
                .lowercased()
                .prefix(8))
        return continuedPrefix + suffix
    }

    /// The request submitted when a take is stopped (chainlink #115): iOS 26
    /// runs it immediately — even after the phone locks — and shows the
    /// system's progress UI. `strategy = .fail` is deliberate: if iOS cannot
    /// start it right now, nothing is lost, because the take stays pending
    /// for the idle queue and the `BGProcessingTask`.
    ///
    /// `requiredResources` keeps its default (no GPU entitlement): MediaPipe
    /// runs with its CPU delegate, exactly like the other background path.
    @available(iOS 26, *)
    static func continuedRequest(
        title: String,
        subtitle: String
    ) -> BGContinuedProcessingTaskRequest {
        let request = BGContinuedProcessingTaskRequest(
            identifier: continuedIdentifier(),
            title: title,
            subtitle: subtitle
        )
        request.strategy = .fail
        return request
    }

    /// Whether the app should ask iOS for a background run: there is at
    /// least one take waiting and the Settings toggle is on. iOS still
    /// decides *whether and when* the task actually runs; this only says
    /// the app has a reason to ask.
    static func shouldSchedule(pendingCount: Int, enabled: Bool) -> Bool {
        enabled && pendingCount > 0
    }

    /// The request submitted when the app goes to the background. iOS decides
    /// when it runs; it is not tied to the charger (chainlink #114), and it
    /// needs no network — everything it needs is already on the phone. The
    /// battery, thermal and Low Power Mode guards are checked in
    /// `AnalysisQueue` before each take, exactly as for the foreground queue.
    static func request() -> BGProcessingTaskRequest {
        let request = BGProcessingTaskRequest(identifier: identifier)
        request.requiresExternalPower = false
        request.requiresNetworkConnectivity = false
        return request
    }

    /// Replaces any pending request with one that matches the current state —
    /// or cancels it when there is nothing to do. Called when the app enters
    /// the background and again after a background run that leaves work.
    ///
    /// - Returns: whether a request was submitted. A failed submit is not an
    ///   error the user can act on (the simulator has no scheduler, for one)
    ///   and must not crash; the foreground idle path still exists.
    @discardableResult
    static func schedule(pendingCount: Int, enabled: Bool) -> Bool {
        BGTaskScheduler.shared.cancel(taskRequestWithIdentifier: identifier)
        guard shouldSchedule(pendingCount: pendingCount, enabled: enabled) else {
            return false
        }
        do {
            try BGTaskScheduler.shared.submit(request())
            return true
        } catch {
            return false
        }
    }
}
