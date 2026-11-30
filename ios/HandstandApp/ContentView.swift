import SwiftUI

/// The home screen: the app title, the one-line summary of what it is for,
/// and the things it can do. Capture (chainlink #46) leads to the live
/// camera screen, History (#51) to what has been recorded, and analysis
/// (#47) still leads to a placeholder.
struct ContentView: View {
    /// The automatic analysis of new recordings (chainlink #112). Every
    /// screen the user opens counts as activity: the queue restarts its idle
    /// clock, so it never starts working while something is being read.
    @Environment(AnalysisQueue.self) private var analysisQueue
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        NavigationStack {
            VStack(spacing: 16) {
                Text("Record a handstand or pick a video to analyse.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)

                NavigationLink {
                    RecordView()
                        .onAppear { analysisQueue.noteActivity() }
                } label: {
                    Label("Record", systemImage: "video.fill")
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .frame(maxWidth: .infinity)

                // The one assumption the whole pipeline makes: a single
                // athlete, framed by a stationary phone.
                Text("Only you in the frame, phone on a tripod.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)

                NavigationLink {
                    AnalyseVideoView()
                        .onAppear { analysisQueue.noteActivity() }
                } label: {
                    Label("Analyse a video", systemImage: "film")
                }
                .buttonStyle(.bordered)
                .controlSize(.large)
                .frame(maxWidth: .infinity)

                // Everything recorded, newest first (chainlink #51) —
                // local SwiftData, no network behind it.
                NavigationLink {
                    HistoryView()
                        .onAppear { analysisQueue.noteActivity() }
                } label: {
                    Label("History", systemImage: "clock.arrow.circlepath")
                }
                .buttonStyle(.bordered)
                .controlSize(.large)
                .frame(maxWidth: .infinity)

                Spacer()
            }
            .padding(.horizontal, 24)
            .navigationTitle("Handstand")
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    // Live cues on and off (chainlink #91): the gear opens the
                    // three toggles and the philosophy line under them.
                    NavigationLink {
                        SettingsView()
                            .onAppear { analysisQueue.noteActivity() }
                    } label: {
                        Label("Settings", systemImage: "gearshape")
                    }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    NavigationLink("About") {
                        AboutView()
                    }
                }
            }
        }
        // The queue only ticks while the app is in front (chainlink #112):
        // leaving the foreground stops the timer and the run in flight, and
        // coming back restarts the idle clock rather than the run.
        .onAppear {
            analysisQueue.setAppActive(scenePhase == .active)
        }
        .onChange(of: scenePhase) { _, phase in
            analysisQueue.noteActivity()
            analysisQueue.setAppActive(phase == .active)
        }
    }
}
