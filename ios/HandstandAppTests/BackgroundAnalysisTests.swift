import BackgroundTasks
import Foundation
import XCTest

@testable import HandstandApp

/// `BackgroundAnalysis` (chainlink #113): the pure scheduling decision, the
/// request's power/network rules, and the one thing that must never drift —
/// the identifier the app registers is the identifier the generated Info.plist
/// permits.
final class BackgroundAnalysisTests: XCTestCase {
    func testSchedulesOnlyWhenTheToggleIsOnAndThereIsWork() {
        XCTAssertTrue(BackgroundAnalysis.shouldSchedule(pendingCount: 1, enabled: true))
        XCTAssertTrue(BackgroundAnalysis.shouldSchedule(pendingCount: 2, enabled: true))
        XCTAssertFalse(BackgroundAnalysis.shouldSchedule(pendingCount: 0, enabled: true))
        XCTAssertFalse(BackgroundAnalysis.shouldSchedule(pendingCount: 1, enabled: false))
        XCTAssertFalse(BackgroundAnalysis.shouldSchedule(pendingCount: 0, enabled: false))
    }

    func testTheRequestRunsOnBatteryTooAndNeedsNoNetwork() {
        let request = BackgroundAnalysis.request()
        XCTAssertEqual(request.identifier, BackgroundAnalysis.identifier)
        // Chainlink #114: not tied to the charger — the queue checks the
        // battery/thermal guards before each take instead.
        XCTAssertFalse(request.requiresExternalPower)
        XCTAssertFalse(request.requiresNetworkConnectivity)
    }

    func testTheIdentifierIsPermittedByTheGeneratedInfoPlist() throws {
        let permitted = Bundle.main.object(
            forInfoDictionaryKey: "BGTaskSchedulerPermittedIdentifiers"
        ) as? [String]
        XCTAssertEqual(permitted, [BackgroundAnalysis.identifier])
    }

    func testTheAppDeclaresTheProcessingBackgroundMode() throws {
        let modes = Bundle.main.object(forInfoDictionaryKey: "UIBackgroundModes") as? [String]
        XCTAssertEqual(modes, ["processing"])
    }
}
