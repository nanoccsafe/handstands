import BackgroundTasks
import Foundation

// --------------------------------------------------------------------------- #
// The decisions and plumbing behind the background analysis (chainlink #113):
// a `BGProcessingTask` that iOS may run while the phone is idle — on the
// charger or on battery (chainlink #114: the user, 2026-11-30, "we shouldnt
// wait until the phone is charging").
//
// The work itself is not here — `AnalysisQueue.runBackground(_:)` runs the
// same `AnalysisService` path as the foreground idle queue. This type is the
// small, testable part: the identifier (which must match the generated
// Info.plist), whether a request is worth submitting, and the request's own
// rules (no external power required, no network).
// --------------------------------------------------------------------------- #

/// The identifier, scheduling rule and request for the background analysis
/// task. `shouldSchedule` is pure so the tests never touch `BGTaskScheduler`.
enum BackgroundAnalysis {
    /// Registered at launch in `HandstandApp` and listed in
    /// `BGTaskSchedulerPermittedIdentifiers` (`ios/project.yml`, which
    /// generates the Info.plist). A unit test pins the two together.
    static let identifier = "com.nanoccsafe.handstand.analysis"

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
