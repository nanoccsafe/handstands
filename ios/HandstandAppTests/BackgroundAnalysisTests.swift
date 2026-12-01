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
        XCTAssertEqual(
            Set(permitted ?? []),
            [BackgroundAnalysis.identifier, BackgroundAnalysis.continuedWildcard]
        )
    }

    // MARK: - Continued processing (chainlink #115)

    func testContinuedIdentifiersShareThePrefixAndAreUnique() {
        let first = BackgroundAnalysis.continuedIdentifier()
        let second = BackgroundAnalysis.continuedIdentifier()

        XCTAssertTrue(first.hasPrefix(BackgroundAnalysis.continuedPrefix))
        XCTAssertTrue(second.hasPrefix(BackgroundAnalysis.continuedPrefix))
        XCTAssertNotEqual(first, second)
    }

    func testContinuedIdentifiersAreEightLowercaseHexCharacters() {
        let suffix = String(
            BackgroundAnalysis.continuedIdentifier()
                .dropFirst(BackgroundAnalysis.continuedPrefix.count)
        )
        XCTAssertEqual(suffix.count, 8)
        XCTAssertTrue(
            suffix.allSatisfy { "0123456789abcdef".contains($0) },
            "expected lowercase hex, got \(suffix)"
        )
    }

    func testContinuedIdentifiersMatchTheRegisteredWildcard() {
        // The Info.plist wildcard is what permits each submission's concrete
        // identifier (the handler is registered per submission under that
        // concrete identifier); it must fall under the wildcard.
        let wildcardPrefix = String(BackgroundAnalysis.continuedWildcard.dropLast())
        XCTAssertEqual(wildcardPrefix, BackgroundAnalysis.continuedPrefix)
        XCTAssertTrue(
            BackgroundAnalysis.continuedIdentifier().hasPrefix(wildcardPrefix))
    }

    func testTheContinuedRequestFailsFastAndKeepsTheDefaultResources() throws {
        guard #available(iOS 26, *) else {
            throw XCTSkip("BGContinuedProcessingTaskRequest needs iOS 26")
        }
        let request = BackgroundAnalysis.continuedRequest(
            title: "Analysing your take",
            subtitle: "Handstand"
        )
        XCTAssertTrue(request.identifier.hasPrefix(BackgroundAnalysis.continuedPrefix))
        XCTAssertEqual(request.title, "Analysing your take")
        XCTAssertEqual(request.subtitle, "Handstand")
        // If iOS cannot run it now, nothing is lost: the take stays pending.
        XCTAssertEqual(request.strategy, .fail)
        // No GPU entitlement: MediaPipe runs with its CPU delegate.
        XCTAssertEqual(request.requiredResources.rawValue, 0)
    }

    func testTheAppDeclaresTheProcessingBackgroundMode() throws {
        let modes = Bundle.main.object(forInfoDictionaryKey: "UIBackgroundModes") as? [String]
        XCTAssertEqual(modes, ["processing"])
    }
}
