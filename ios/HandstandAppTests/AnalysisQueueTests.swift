import SwiftData
import XCTest

@testable import HandstandApp

/// `AnalysisQueue.takeSaved` (chainlink #114): a take that just stopped is
/// eligible at once — the 20 s idle wait is skipped — and a take still being
/// captured leaves the queue paused. The store is empty and in memory: no
/// movie is ever opened, so these tests only exercise the policy conditions
/// the queue builds.
@MainActor
final class AnalysisQueueTests: XCTestCase {
    /// A queue over an empty in-memory store, its own temp Recordings folder
    /// and its own defaults (so the Settings toggle never touches the app's).
    private func makeSUT() throws -> (
        queue: AnalysisQueue, container: ModelContainer, directory: URL,
        defaults: UserDefaults, suite: String
    ) {
        let container = try ModelContainer(
            for: Session.self,
            configurations: ModelConfiguration(isStoredInMemoryOnly: true)
        )
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AnalysisQueueTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let suite = "AnalysisQueueTests-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defaults.removePersistentDomain(forName: suite)
        defaults.set(true, forKey: AnalysisSettingsStorage.enabledKey)
        let queue = AnalysisQueue(
            context: container.mainContext,
            recordingsDirectory: directory,
            defaults: defaults
        )
        return (queue, container, directory, defaults, suite)
    }

    func testTakeSavedSkipsTheIdleWaitForTheTakeJustStopped() throws {
        let sut = try makeSUT()
        defer {
            try? FileManager.default.removeItem(at: sut.directory)
            sut.defaults.removePersistentDomain(forName: sut.suite)
        }

        // The Record screen stays open between takes: the app is active and
        // no take is being captured.
        sut.queue.setAppActive(true)
        sut.queue.setRecording(false)
        // A take stopped and landed in History.
        sut.queue.takeSaved()

        let conditions = sut.queue.conditions()
        // "Start now": the idle clock reads at least the full period, so the
        // take is analysed without waiting for a period of inactivity.
        XCTAssertGreaterThanOrEqual(
            conditions.secondsSinceActivity, AutoAnalysisPolicy.idleSeconds)
        XCTAssertFalse(conditions.recording)
        XCTAssertTrue(AutoAnalysisPolicy.mayRun(conditions))
    }

    func testTakeSavedLeavesTheQueuePausedWhileATakeIsBeingCaptured() throws {
        let sut = try makeSUT()
        defer {
            try? FileManager.default.removeItem(at: sut.directory)
            sut.defaults.removePersistentDomain(forName: sut.suite)
        }

        sut.queue.setAppActive(true)
        sut.queue.setRecording(true)
        sut.queue.takeSaved()

        let conditions = sut.queue.conditions()
        XCTAssertTrue(conditions.recording)
        XCTAssertGreaterThanOrEqual(
            conditions.secondsSinceActivity, AutoAnalysisPolicy.idleSeconds)
        // A take is being captured: the saved one waits for the next stop —
        // analysis must never delay the next take.
        XCTAssertFalse(AutoAnalysisPolicy.mayRun(conditions))
        XCTAssertNil(sut.queue.current)
    }

    func testStoppingATakeMakesTheSavedTakeEligibleAgain() throws {
        let sut = try makeSUT()
        defer {
            try? FileManager.default.removeItem(at: sut.directory)
            sut.defaults.removePersistentDomain(forName: sut.suite)
        }

        sut.queue.setAppActive(true)
        sut.queue.setRecording(false)
        sut.queue.takeSaved()
        // Press Record again: the queue pauses at once…
        sut.queue.setRecording(true)
        XCTAssertFalse(AutoAnalysisPolicy.mayRun(sut.queue.conditions()))
        // …and stopping makes the next evaluation immediate again.
        sut.queue.setRecording(false)
        sut.queue.takeSaved()
        XCTAssertTrue(AutoAnalysisPolicy.mayRun(sut.queue.conditions()))
    }
}
