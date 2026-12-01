import Foundation
import XCTest

@testable import HandstandApp

/// `AutoAnalysisPolicy` (chainlink #112): when the app may analyse new
/// recordings on its own, and which rows are waiting. Every test builds the
/// conditions by hand — no clock, battery, camera or SwiftData store is
/// touched — and the `Session` rows for `pending` are plain objects.
final class AutoAnalysisPolicyTests: XCTestCase {
    /// The all-good conditions: active, idle for exactly the threshold, cool,
    /// plugged in is not needed at full battery.
    private func conditions(
        enabled: Bool = true,
        appActive: Bool = true,
        recording: Bool = false,
        manualRunning: Bool = false,
        secondsSinceActivity: Double = AutoAnalysisPolicy.idleSeconds,
        thermal: ProcessInfo.ThermalState = .nominal,
        lowPowerMode: Bool = false,
        batteryLevel: Float = 0.8,
        charging: Bool = false
    ) -> AutoAnalysisConditions {
        AutoAnalysisConditions(
            enabled: enabled,
            appActive: appActive,
            recording: recording,
            manualRunning: manualRunning,
            secondsSinceActivity: secondsSinceActivity,
            thermal: thermal,
            lowPowerMode: lowPowerMode,
            batteryLevel: batteryLevel,
            charging: charging
        )
    }

    // MARK: - mayRun

    func testRunsWhenEverythingAllowsIt() {
        XCTAssertTrue(AutoAnalysisPolicy.mayRun(conditions()))
        // .fair is still cool enough — only .serious and .critical stop it.
        XCTAssertTrue(AutoAnalysisPolicy.mayRun(conditions(thermal: .fair)))
    }

    func testTheThresholdIsTheIdleTimeItself() {
        XCTAssertFalse(AutoAnalysisPolicy.mayRun(conditions(secondsSinceActivity: 19)))
        XCTAssertFalse(AutoAnalysisPolicy.mayRun(conditions(secondsSinceActivity: 19.9)))
        XCTAssertTrue(AutoAnalysisPolicy.mayRun(conditions(secondsSinceActivity: 20)))
        XCTAssertTrue(AutoAnalysisPolicy.mayRun(conditions(secondsSinceActivity: 20.1)))
    }

    func testDoesNotRunWhenTheToggleIsOff() {
        XCTAssertFalse(AutoAnalysisPolicy.mayRun(conditions(enabled: false)))
    }

    func testDoesNotRunWhenTheAppIsNotActive() {
        XCTAssertFalse(AutoAnalysisPolicy.mayRun(conditions(appActive: false)))
    }

    func testDoesNotRunWhileRecording() {
        XCTAssertFalse(AutoAnalysisPolicy.mayRun(conditions(recording: true)))
    }

    func testDoesNotRunWhileAManualAnalysisIsRunning() {
        XCTAssertFalse(AutoAnalysisPolicy.mayRun(conditions(manualRunning: true)))
    }

    func testDoesNotRunWhenThePhoneIsHot() {
        XCTAssertFalse(AutoAnalysisPolicy.mayRun(conditions(thermal: .serious)))
        XCTAssertFalse(AutoAnalysisPolicy.mayRun(conditions(thermal: .critical)))
    }

    func testDoesNotRunInLowPowerMode() {
        XCTAssertFalse(AutoAnalysisPolicy.mayRun(conditions(lowPowerMode: true)))
    }

    func testDoesNotRunOnALowBatteryUnlessCharging() {
        XCTAssertFalse(
            AutoAnalysisPolicy.mayRun(conditions(batteryLevel: 0.2, charging: false)))
        XCTAssertTrue(
            AutoAnalysisPolicy.mayRun(conditions(batteryLevel: 0.2, charging: true)))
        // Exactly at the floor is still enough.
        XCTAssertTrue(
            AutoAnalysisPolicy.mayRun(conditions(batteryLevel: AutoAnalysisPolicy.minBattery)))
    }

    func testRunsWhenTheBatteryLevelIsUnknown() {
        // The simulator reports -1: it must not look like an empty battery.
        XCTAssertTrue(AutoAnalysisPolicy.mayRun(conditions(batteryLevel: -1)))
    }

    // MARK: - mayRunInBackground

    func testBackgroundRunsOnBatteryWithTheAppOutOfTheForeground() {
        // iOS decides when the task runs, so the foreground signals say
        // nothing: not active, no take, no manual run, no idle wait yet.
        let background = conditions(
            appActive: false,
            recording: false,
            manualRunning: false,
            secondsSinceActivity: 0,
            batteryLevel: 0.8
        )
        XCTAssertTrue(AutoAnalysisPolicy.mayRunInBackground(background))
        XCTAssertTrue(AutoAnalysisPolicy.mayRunInBackground(conditions(thermal: .fair)))
    }

    func testBackgroundStillHonoursTheToggleHeatLowPowerAndBattery() {
        XCTAssertTrue(AutoAnalysisPolicy.mayRunInBackground(conditions()))
        XCTAssertFalse(
            AutoAnalysisPolicy.mayRunInBackground(conditions(enabled: false, appActive: false)))
        XCTAssertFalse(
            AutoAnalysisPolicy.mayRunInBackground(conditions(appActive: false, thermal: .serious)))
        XCTAssertFalse(
            AutoAnalysisPolicy.mayRunInBackground(
                conditions(appActive: false, lowPowerMode: true)))
        // A low battery stops a background run too, unless the phone charges.
        XCTAssertFalse(
            AutoAnalysisPolicy.mayRunInBackground(
                conditions(appActive: false, batteryLevel: 0.2, charging: false)))
        XCTAssertTrue(
            AutoAnalysisPolicy.mayRunInBackground(
                conditions(appActive: false, batteryLevel: 0.2, charging: true)))
        // Unknown battery (the simulator's -1) must not block the run.
        XCTAssertTrue(
            AutoAnalysisPolicy.mayRunInBackground(
                conditions(appActive: false, batteryLevel: -1)))
    }

    // MARK: - pending

    func testPendingIsOnlyUnanalysedRowsNewestFirst() {
        let old = Session(
            movieFilename: "old.mov",
            recordedAt: Date(timeIntervalSince1970: 100)
        )
        let newest = Session(
            movieFilename: "newest.mov",
            recordedAt: Date(timeIntervalSince1970: 300)
        )
        let middle = Session(
            movieFilename: "middle.mov",
            recordedAt: Date(timeIntervalSince1970: 200)
        )
        let analysed = Session(
            movieFilename: "analysed.mov",
            recordedAt: Date(timeIntervalSince1970: 400),
            analyzedAt: Date(timeIntervalSince1970: 500)
        )

        let pending = AutoAnalysisPolicy.pending([old, analysed, newest, middle])

        XCTAssertEqual(pending.map(\.movieFilename), ["newest.mov", "middle.mov", "old.mov"])
    }

    func testPendingIsEmptyWhenEverythingHasBeenAnalysed() {
        let analysed = Session(
            movieFilename: "done.mov",
            recordedAt: Date(),
            analyzedAt: Date()
        )
        XCTAssertTrue(AutoAnalysisPolicy.pending([analysed]).isEmpty)
        XCTAssertTrue(AutoAnalysisPolicy.pending([]).isEmpty)
    }

    // MARK: - The Settings toggle

    func testAutoAnalysisIsOnForAFreshInstallAndRoundTrips() throws {
        let suite = "AutoAnalysisPolicyTests-settings"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defaults.removePersistentDomain(forName: suite)
        defer { defaults.removePersistentDomain(forName: suite) }

        XCTAssertTrue(AnalysisSettingsStorage.isEnabled(defaults))
        XCTAssertTrue(AnalysisSettingsStorage.defaultEnabled)

        defaults.set(false, forKey: AnalysisSettingsStorage.enabledKey)
        XCTAssertFalse(AnalysisSettingsStorage.isEnabled(defaults))

        defaults.set(true, forKey: AnalysisSettingsStorage.enabledKey)
        XCTAssertTrue(AnalysisSettingsStorage.isEnabled(defaults))
    }

    func testTheFooterSaysWhatItMeans() {
        XCTAssertEqual(
            AnalysisSettingsStorage.explanation,
            "Runs while the app is open and idle, and in the background when iOS allows it; "
                + "pauses below 30% battery, in Low Power Mode or when the phone is hot."
        )
    }
}
