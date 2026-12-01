import BackgroundTasks
import SwiftData
import SwiftUI

/// The app entry point: one window, one navigation stack (`ContentView`), and
/// nothing that leaves the phone — no networking, no analytics, recordings
/// stay on the device.
@main
struct HandstandApp: App {
    /// The local History store (chainlink #51): just `Session`, in the app's
    /// own SwiftData store. `cloudKitDatabase: .none` is the promise that
    /// nothing in it is ever mirrored to iCloud or anywhere else — the rows
    /// only point at movies in `Application Support/Recordings`.
    ///
    /// Built here rather than through the scene modifier's `for:inMemory:`
    /// convenience so the CloudKit-off configuration is explicit; a store
    /// that cannot be opened means no History, so the app does not start
    /// without it.
    let container: ModelContainer
    /// The background analysis of new recordings (chainlink #112): one queue
    /// for the app, writing through the same context the screens use, so a
    /// result it saves is what History already shows.
    @State private var analysisQueue: AnalysisQueue

    init() {
        let container: ModelContainer
        do {
            container = try ModelContainer(
                for: Session.self,
                configurations: ModelConfiguration(cloudKitDatabase: .none)
            )
        } catch {
            fatalError("The History store could not be opened: \(error.localizedDescription)")
        }
        self.container = container
        let queue = AnalysisQueue(context: container.mainContext)
        _analysisQueue = State(initialValue: queue)
        // The background analysis (chainlink #113) must be registered before
        // the app finishes launching; iOS then calls this handler when it
        // decides to run the task — on battery too (chainlink #114).
        // `BackgroundAnalysis.identifier` is the same string as
        // `BGTaskSchedulerPermittedIdentifiers` in the generated Info.plist
        // (ios/project.yml).
        BGTaskScheduler.shared.register(
            forTaskWithIdentifier: BackgroundAnalysis.identifier,
            using: nil
        ) { task in
            guard let task = task as? BGProcessingTask else {
                task.setTaskCompleted(success: false)
                return
            }
            Task { @MainActor in
                queue.runBackground(task)
            }
        }
        // iOS 26 (chainlink #115): the continued-processing window submitted
        // when a take is stopped. The Info.plist permits the wildcard family
        // `…continued.*`; this registers the family handler at launch, and
        // `AnalysisQueue` additionally registers each submission's concrete
        // `…continued.<8 hex>` identifier (continued registrations are exempt
        // from the before-launch rule, and the scheduler looks a handler up by
        // the submitted identifier). Registering both keeps one handler in
        // one place without assuming which form the scheduler matches first.
        if #available(iOS 26, *) {
            BGTaskScheduler.shared.register(
                forTaskWithIdentifier: BackgroundAnalysis.continuedWildcard,
                using: nil
            ) { task in
                guard let task = task as? BGContinuedProcessingTask else {
                    task.setTaskCompleted(success: false)
                    return
                }
                Task { @MainActor in
                    queue.attachContinued(task)
                }
            }
        }
    }

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environment(analysisQueue)
        }
        .modelContainer(container)
    }
}
