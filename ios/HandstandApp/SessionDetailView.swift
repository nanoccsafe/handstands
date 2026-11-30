import AVFoundation
import Foundation
import HandstandCore
import SwiftUI
import UIKit

/// One recording, played (chainlink #51) with its stress diagram over it
/// (chainlink #48): the movie the row points at, exactly the facts the list
/// shows beside it, the analysis of chainlink #47 (read the frames, run
/// Apple Vision + the pipeline, save the result back to this row), the
/// overlay drawn from the pose cache — a skeleton coloured by how far the
/// form is off, the stack line and the centre of mass — the summary under
/// the player (chainlink #49): a heat strip of the whole clip that seeks
/// where you tap, the worst moment of the hold as a tappable card, and up
/// to three coaching cues — the export of that same picture as a video
/// (chainlink #50): diagram and strip burned into an `.mp4` in Caches, with
/// progress, cancel and a share sheet, deleted when this screen goes away —
/// and the one destructive action in the app: deleting takes the video off
/// the phone too, after the same confirmation the list uses.
@MainActor
struct SessionDetailView: View {
    let session: Session
    /// The store the row came from: it owns the Recordings folder, so it is
    /// what `delete` and `movieURL(for:)` need.
    let store: SessionStore

    @Environment(\.dismiss) private var dismiss
    @State private var confirmingDelete = false
    @State private var deletionError: String?
    /// The player for this row's movie, made once — body would otherwise
    /// build a fresh `AVPlayer` (and restart the video) on every redraw.
    @State private var player: AVPlayer?
    /// The player's periodic time observer (every 1/30 s), removed when the
    /// screen goes away — the player outlives no callback that outlives it.
    @State private var timeObserver: Any?
    /// The analysis of this row: button, progress, results. Owned here, so
    /// leaving the screen stops a run in flight (see `onDisappear`).
    @State private var service = AnalysisService()
    /// The app's background queue (chainlink #112): a manual run here has to
    /// stop it, and opening the row it is reading stops that run so one file
    /// is never analysed twice at once.
    @Environment(AnalysisQueue.self) private var analysisQueue
    /// Where playback is, in the clip's own milliseconds — the clock the
    /// diagram's frames are stamped with (see `PlaybackClock`).
    @State private var clock = PlaybackClock()
    /// Is the movie playing (what the play/pause button shows)?
    @State private var isPlaying = false
    /// Is the scrubber being dragged, and where it was dragged to? While it
    /// is, the slider shows its own value and the time observer stays out
    /// of the way (the movie is paused for the drag).
    @State private var scrubbing = false
    @State private var scrubSeconds = 0.0
    /// The analysis the overlay is drawn from — from the pose cache when the
    /// screen opens on an analysed take, from the run that just finished
    /// otherwise. `nil` means no overlay: an un-analysed take shows the
    /// plain picture until "Analyse" runs.
    @State private var diagramAnalysis: Analysis?
    /// The reference that analysis was scored/severed against, for the
    /// legend's note line.
    @State private var diagramReference: ScoreReference?
    /// Is the overlay showing? On by default whenever there is one.
    @State private var showDiagram = true
    /// The summary (chainlink #49), computed once per analysis in
    /// `loadDiagram` — never per playback frame. The strip's bins, the
    /// worst moment (and its diagram, so the card's overlay is not
    /// rebuilt either) and the coaching cues.
    @State private var heatBins: [HeatBin] = []
    @State private var worstMoment: WorstMoment?
    @State private var worstMomentDiagram: DiagramFrame?
    @State private var cues: [CoachingCue] = []
    /// The annotated video export (chainlink #50), owned here so leaving
    /// the screen stops a run in flight and takes its cached file with it
    /// (see `onDisappear`). Starts `.idle`, like the analysis service.
    @State private var exporter = ExportService()

    /// What the last analysis saw, read from the `.diagnostics.json` beside
    /// the movie (chainlink #93): once when the screen opens and again
    /// after a run, because the panel starts over on every visit while the
    /// file keeps the last run's numbers.
    @State private var diagnostics: AnalysisDiagnostics?

    /// The recording's own sidecar (chainlink #66), read for the live-cue
    /// rows of Details (chainlink #91): what the phone said and how fast it
    /// thought while the camera rolled. `nil` for a take with no sidecar, or
    /// one written before live mode — which is exactly when those rows stay
    /// home.
    @State private var sidecar: RecordingMetadata?

    /// Is a run in flight — the state the screen has to stay awake for.
    private var isAnalysing: Bool {
        if case .running = service.state { return true }
        return false
    }

    /// The video's display size in pixels — the space the analysis's
    /// points are written in, and what the overlay's aspect-fit maths
    /// starts from.
    private var videoSize: CGSize {
        CGSize(width: session.width, height: session.height)
    }

    /// The diagram frame to draw right now: `nil` while the overlay is off,
    /// until an analysis is loaded, or while the playhead is before the
    /// clip's first frame (nothing has been seen yet).
    private var currentDiagram: DiagramFrame? {
        guard showDiagram, let analysis = diagramAnalysis else { return nil }
        guard
            let index = StressDiagram.frameIndex(
                atMs: clock.playheadMs, in: analysis.features.tMs)
        else {
            return nil
        }
        return StressDiagram.frame(
            index,
            analysis: analysis,
            reference: diagramReference,
            height: Double(session.height)
        )
    }

    var body: some View {
        List {
            Section {
                if let player {
                    VStack(spacing: 8) {
                        ZStack {
                            PlayerLayerView(player: player)
                            if let diagram = currentDiagram {
                                StressDiagramOverlay(diagram: diagram, videoSize: videoSize)
                            }
                        }
                        .frame(height: 260)
                        .background(Color.black)

                        if currentDiagram != nil {
                            StressDiagramLegend(hasReference: diagramReference != nil)
                        }

                        playbackControls(player)

                        // The summary (chainlink #49): everything below is
                        // computed once per analysis in `loadDiagram`, so
                        // only the playhead moves while the movie plays.
                        if let analysis = diagramAnalysis,
                            let firstMs = analysis.features.tMs.first,
                            let lastMs = analysis.features.tMs.last
                        {
                            HeatStripView(
                                bins: heatBins,
                                firstMs: firstMs,
                                lastMs: lastMs,
                                playheadMs: clock.playheadMs,
                                onSeek: { tMs in
                                    seek(player, to: Double(tMs) / 1000.0)
                                }
                            )
                            if let moment = worstMoment, let diagram = worstMomentDiagram {
                                WorstMomentCard(
                                    movieURL: store.movieURL(for: session),
                                    moment: moment,
                                    diagram: diagram,
                                    videoSize: videoSize,
                                    onTap: { seekToWorst(player, moment) }
                                )
                            }
                        }
                    }
                    .listRowInsets(EdgeInsets())
                } else {
                    ProgressView()
                        .frame(height: 260)
                        .listRowInsets(EdgeInsets())
                }
            }

            // What to work on: up to three plain-language cues about the
            // longest hold (chainlink #49), one line each. Shown with the
            // analysis, like everything else of its; an empty list (no
            // hold, unmeasurable clip) shows no section at all.
            if diagramAnalysis != nil, !cues.isEmpty {
                Section("What to work on") {
                    ForEach(Array(cues.enumerated()), id: \.offset) { index, cue in
                        Text("\(index + 1). \(cue.text)")
                            .font(.subheadline)
                    }
                }
            }

            Section("Recording") {
                LabeledContent("Recorded", value: SessionFormatter.dateTime(session.recordedAt))
                LabeledContent("Hold", value: session.holdType.displayName)
                LabeledContent("Duration", value: VideoInfoFormatter.duration(session.durationS))
                LabeledContent(
                    "Frame",
                    value: VideoInfoFormatter.pixelSize(width: session.width, height: session.height)
                )
                if session.analysisNote == nil, session.clipScore != nil {
                    // A real score keeps its own row (the one number worth
                    // reading); every other state is words, from the same
                    // function the History row uses (#96) so the two
                    // screens can never disagree.
                    LabeledContent("Score", value: SessionFormatter.score(session.clipScore))
                } else {
                    Text(
                        SessionFormatter.analysisStatus(
                            analyzedAt: session.analyzedAt,
                            clipScore: session.clipScore,
                            analysisNote: session.analysisNote,
                            holdCount: session.holdCount,
                            analysisView: session.analysisView
                        )
                    )
                    .foregroundStyle(.secondary)
                }
            }

            Section("Analysis") {
                // What the last run *saved* (chainlink #51's columns), while
                // the panel has nothing of its own to show: the panel starts
                // from `.idle` on every visit, so these rows are how a
                // re-opened session shows the numbers the run reported.
                if service.state == .idle, session.analyzedAt != nil {
                    if session.analysisNote != nil {
                        // The run could not measure this take: no holds to
                        // list, and a "0" would read as "did not hold".
                        Text("Couldn't measure")
                            .foregroundStyle(.secondary)
                    } else {
                        if let holds = session.holdCount {
                            LabeledContent("Holds", value: "\(holds)")
                            // Why there was none (chainlink #93): the same
                            // message the panel shows right after a run,
                            // read back from the diagnostics file — the two
                            // are never on screen together, because the
                            // panel only has results while a run is the
                            // current state.
                            if holds == 0, let explanation = diagnostics?.noHoldExplanation {
                                Text("No hold found")
                                    .font(.subheadline.weight(.semibold))
                                Text(explanation)
                                    .font(.footnote)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        if let longest = session.longestHoldS {
                            LabeledContent(
                                "Longest hold",
                                value: String(format: "%.1f s", longest)
                            )
                        }
                    }
                }
                // The first end-to-end run in the app (chainlink #47):
                // frames -> Apple Vision -> Analyzer -> this row.
                AnalysisPanel(
                    service: service,
                    startLabel: session.analyzedAt == nil ? "Analyse" : "Analyse again",
                    onStart: analyse
                )
            }

            // What the run saw (chainlink #93): the numbers from the few KB
            // of diagnostics written beside this recording, behind one
            // disclosure so they stay out of the way until somebody wants
            // them — the wall time, the frame counts, the reasons the
            // analysis could not see into, and the holds. Live mode's own
            // rows (chainlink #91) ride in the same disclosure, from the
            // recording's sidecar: the live rate, what an inference cost,
            // how many frames the recording dropped, and what was said.
            if diagnostics != nil || hasLiveRows {
                Section {
                    DisclosureGroup("Details") {
                        VStack(alignment: .leading, spacing: 6) {
                            if let diagnostics {
                                diagnosticsRows(diagnostics)
                            }
                            if let sidecar {
                                liveRows(sidecar)
                            }
                        }
                        .font(.footnote)
                    }
                }
            }

            // The annotated video (chainlink #50): the picture with the
            // diagram drawn on every frame and the heat strip along the
            // bottom, written to the app's Caches — out of it only through
            // the share sheet, and deleted when this screen goes away.
            // Shown exactly when there is an analysis to draw (the same
            // condition as the overlay).
            if diagramAnalysis != nil {
                Section("Export") {
                    switch exporter.state {
                    case .idle:
                        Button("Export video") { exportVideo() }
                    case .running(let progress):
                        ProgressView(value: progress)
                        Button("Cancel", role: .cancel) { exporter.cancel() }
                    case .finished(let url):
                        ShareLink(item: url) {
                            Label("Share video", systemImage: "square.and.arrow.up")
                        }
                        Button("Export again") { exportVideo() }
                    case .failed(let message):
                        Text(message)
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                        Button("Try again") { exportVideo() }
                    }
                }
            }

            Section {
                Button("Delete recording", role: .destructive) {
                    confirmingDelete = true
                }
            }
        }
        .navigationTitle(SessionFormatter.dateTime(session.recordedAt))
        .navigationBarTitleDisplayMode(.inline)
        .onAppear {
            // Opening a screen restarts the queue's idle clock (chainlink
            // #112); if it is reading *this* file, it stops — a manual look
            // and a background run must not read the same movie twice.
            analysisQueue.noteActivity()
            if analysisQueue.current == session.movieFilename {
                analysisQueue.cancelCurrent()
            }
            // One player per screen, for this screen's file — and one time
            // observer over it, feeding the diagram's clock at the clip's
            // own 30 fps rather than at the screen's refresh rate.
            if player == nil {
                player = AVPlayer(url: store.movieURL(for: session))
            }
            if let player, timeObserver == nil {
                let clock = self.clock
                timeObserver = player.addPeriodicTimeObserver(
                    forInterval: CMTime(value: 1, timescale: 30), queue: .main
                ) { time in
                    // Installed on the main queue, so this *is* the main
                    // actor — `PlaybackClock` is `@Observable`, which is
                    // what repaints the overlay from here.
                    MainActor.assumeIsolated {
                        clock.tick(time.seconds)
                    }
                }
            }
            // An already-analysed take: the pose cache has the frames, the
            // pipeline over them is milliseconds, and the overlay is on.
            loadDiagram()
            // What the last run saw (chainlink #93), if there is a file —
            // it is what the Details section and a stored "No hold found"
            // read from.
            loadDiagnostics()
        }
        .onDisappear {
            // Leaving the screen takes the sound with it, the analysis with
            // it (a run nobody is watching must not keep the CPU hot — and
            // Delete may be what sent this screen away), the time observer
            // with it, and the "stay awake" with it. The annotated export
            // (chainlink #50) goes too: it is a cache of *this* screen, so
            // a run in flight is cancelled (the export deletes its own
            // partial file) and the finished movie is deleted here — it is
            // always one button away, remade on demand.
            player?.pause()
            isPlaying = false
            if let timeObserver, let player {
                player.removeTimeObserver(timeObserver)
            }
            timeObserver = nil
            service.cancel()
            // This screen's run is over, whoever ended it: let the queue
            // take the next idle moment (chainlink #112).
            analysisQueue.setManualRunning(false)
            let exported = exporter.finishedURL
            exporter.cancel()
            if let exported {
                try? FileManager.default.removeItem(at: exported)
            }
            UIApplication.shared.isIdleTimerDisabled = false
        }
        .onChange(of: isAnalysing) { _, analysing in
            // The run takes seconds and the screen dims in ten: keep it
            // awake while it runs, and only while it runs — restored the
            // moment it finishes, fails or is cancelled.
            UIApplication.shared.isIdleTimerDisabled = analysing
            // A manual run outranks the background queue (chainlink #112).
            analysisQueue.setManualRunning(analysing)
        }
        .onChange(of: service.state) { _, state in
            // A finished run has just written its pose cache (chainlink
            // #48): re-read it so the overlay appears without leaving the
            // screen. Forced, because a diagram loaded earlier is exactly
            // what a re-run must replace. The diagnostics file (chainlink
            // #93) was written by the same run, so it is re-read too.
            if case .finished = state {
                loadDiagram(force: true)
                loadDiagnostics()
            }
        }
        .confirmationDialog(
            "Delete this recording? The video is removed from the phone.",
            isPresented: $confirmingDelete,
            titleVisibility: .visible
        ) {
            Button("Delete", role: .destructive) { delete() }
            Button("Cancel", role: .cancel) {}
        }
        .alert(
            "Could not delete the recording",
            isPresented: Binding(
                get: { deletionError != nil },
                set: { if !$0 { deletionError = nil } }
            )
        ) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(deletionError ?? "")
        }
    }

    // MARK: - Diagnostics (chainlink #93)

    /// The diagnostics file beside this movie: `nil` when there is none —
    /// never analysed, or a take from before the file existed — which is
    /// exactly when there is no Details section to show. The recording's
    /// sidecar comes along for the ride: it is written with the take, so it
    /// is there whenever the video is (and it, not the diagnostics, is what
    /// carries live mode's rows).
    private func loadDiagnostics() {
        let url = store.movieURL(for: session)
        diagnostics = AnalysisDiagnostics.read(for: url)
        sidecar = try? RecordingMetadata.read(for: url)
    }

    /// Does the sidecar carry anything live mode wrote (chainlink #91)? Then
    /// **Details** exists even for a take nobody has analysed yet — the live
    /// numbers are written with the recording, not with the analysis.
    private var hasLiveRows: Bool {
        guard let sidecar else { return false }
        return sidecar.liveFpsTarget != nil
            || sidecar.recordingFramesDropped != nil
            || !(sidecar.cuesSpoken ?? []).isEmpty
    }

    /// The live rows of Details (chainlink #91): the tuning numbers from the
    /// recording's own sidecar. Each one is optional, so a take from a build
    /// without live mode shows only what it actually has.
    private func liveRows(_ m: RecordingMetadata) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            if let target = m.liveFpsTarget {
                // The rate the take ended at, and what it actually managed:
                // the gap between them is what the performance guard did.
                let rate = m.liveFpsAchieved.map { String(format: "%.1f → %.1f fps", target, $0) }
                    ?? String(format: "%.1f fps", target)
                LabeledContent("Live rate", value: rate)
            }
            if let inference = m.avgInferenceMs {
                LabeledContent("Live inference", value: String(format: "%.1f ms", inference))
            }
            if let dropped = m.recordingFramesDropped {
                LabeledContent("Recording dropped", value: "\(dropped) frames")
            }
            if let cues = m.cuesSpoken, !cues.isEmpty {
                Text(
                    "Cues: "
                        + cues.map { cue in
                            "\(cue.cue) \(String(format: "%.1f", Double(cue.tMs) / 1000)) s"
                        }
                        .joined(separator: " · ")
                )
                .foregroundStyle(.secondary)
            }
        }
    }

    /// The rows of the Details disclosure: the diagnostics read compactly,
    /// one line per fact. The file itself has no per-frame rows and no
    /// keypoints (they are the pose cache's), so neither has this.
    private func diagnosticsRows(_ d: AnalysisDiagnostics) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            LabeledContent(
                "Analysed in", value: String(format: "%.1f s", d.analysisWallTimeS))
            LabeledContent("Backend", value: "\(d.backend) · \(d.analysisVersion)")
            LabeledContent(
                "Video",
                value: "\(VideoInfoFormatter.duration(d.video.durationS)) · "
                    + VideoInfoFormatter.pixelSize(width: d.video.width, height: d.video.height)
                    + " · \(frameRate(d.video.fps))"
            )
            LabeledContent(
                "Frame rate",
                value: "\(frameRate(d.analysedFps)) analysed / \(frameRate(d.video.fps)) recorded"
            )
            LabeledContent(
                "Frames with a person",
                value: "\(d.framesWithPerson) of \(d.framesTotal) "
                    + String(format: "(%.1f%%)", d.framesWithPersonPct)
            )
            if !d.unknownReasons.isEmpty {
                LabeledContent("Not seen in", value: reasonHistogram(d.unknownReasons))
            }
            if d.outOfFrame.notInFrame > 0 {
                LabeledContent(
                    "Nobody in frame", value: "\(d.outOfFrame.notInFrame) frames")
            }
            if d.outOfFrame.partly > 0 {
                LabeledContent("Partly out of frame", value: outOfFrameLine(d))
            }
            if d.usable {
                LabeledContent("Holds", value: holdsLine(d))
            } else {
                Text("Couldn't measure: \(d.unusableReason)")
                    .foregroundStyle(.secondary)
            }
        }
    }

    /// "29.9 fps" — a frame rate with its unit and one decimal, for both
    /// the rate the camera recorded at and the one the analysis kept.
    private func frameRate(_ value: Double) -> String {
        String(format: "%.1f fps", value)
    }

    /// The unknown-reason histogram as the file spells it — the segmenter's
    /// own keys (`no_visible_wrist 609`), most frames first. They stay in
    /// their own words because that is what the diagnostics are grepped
    /// for, on the phone and in the issue.
    private func reasonHistogram(_ counts: [String: Int]) -> String {
        counts.sorted { first, second in
                first.value == second.value ? first.key < second.key : first.value > second.value
            }
            .map { "\($0.key) \($0.value)" }
            .joined(separator: " · ")
    }

    /// "62 frames (top, right)" — how many frames were cut off, and at
    /// which edges, in `Edge.allCases` order.
    private func outOfFrameLine(_ d: AnalysisDiagnostics) -> String {
        let edges = Edge.allCases
            .filter { (d.outOfFrame.edges[$0.rawValue] ?? 0) > 0 }
            .map(\.rawValue)
        guard !edges.isEmpty else { return "\(d.outOfFrame.partly) frames" }
        return "\(d.outOfFrame.partly) frames (\(edges.joined(separator: ", ")))"
    }

    /// "2 (1.5 s)" — how many holds were found and each one's length; a
    /// take with none simply says `0`.
    private func holdsLine(_ d: AnalysisDiagnostics) -> String {
        guard d.holdCount > 0 else { return "0" }
        let lengths = d.holdDurationsS
            .map { String(format: "%.1f s", $0) }
            .joined(separator: ", ")
        return "\(d.holdCount) (\(lengths))"
    }

    // MARK: - Playback controls

    /// Play/pause, the scrubber, and the overlay's switch — kept simple on
    /// purpose: the picture and the diagram are the show, these only move
    /// the moment in time the diagram is drawn for.
    private func playbackControls(_ player: AVPlayer) -> some View {
        HStack(spacing: 12) {
            Button {
                togglePlayback(player)
            } label: {
                Image(systemName: isPlaying ? "pause.fill" : "play.fill")
                    .frame(width: 24)
            }
            .accessibilityLabel(isPlaying ? "Pause" : "Play")

            Slider(value: scrubBinding, in: scrubRange, onEditingChanged: { editing in
                scrubbing = editing
                if editing {
                    // Dragging seeks where you drop it, so the picture
                    // must hold still for the drag.
                    player.pause()
                    isPlaying = false
                    scrubSeconds = clock.seconds
                } else {
                    seek(player, to: scrubSeconds)
                }
            })

            if diagramAnalysis != nil {
                Button {
                    showDiagram.toggle()
                } label: {
                    Label("Diagram", systemImage: showDiagram ? "eye" : "eye.slash")
                }
                .accessibilityLabel(showDiagram ? "Hide diagram" : "Show diagram")
            }
        }
        .buttonStyle(.borderless)
        .frame(maxWidth: .infinity)
    }

    /// What the scrubber shows and writes: its own value while dragged,
    /// the clock's while the movie plays.
    private var scrubBinding: Binding<Double> {
        Binding(
            get: { scrubbing ? scrubSeconds : clock.seconds },
            set: { scrubSeconds = $0 }
        )
    }

    /// The scrubber's range: the movie's length, never `NaN` (a movie with
    /// unreadable metadata still gets a slider that answers).
    private var scrubRange: ClosedRange<Double> {
        let duration = session.durationS
        return 0...(duration.isFinite && duration > 0 ? duration : 0.1)
    }

    /// Play or pause — and start over when the movie has run out, so the
    /// play button is never a button that does nothing.
    private func togglePlayback(_ player: AVPlayer) {
        if isPlaying {
            player.pause()
            isPlaying = false
            return
        }
        let duration = session.durationS
        if duration.isFinite, duration > 0, clock.seconds >= duration - 0.05 {
            seek(player, to: 0)
        }
        player.play()
        isPlaying = true
    }

    /// Jump the movie (and the diagram with it) to `seconds`.
    private func seek(_ player: AVPlayer, to seconds: Double) {
        let duration = session.durationS
        let upper = duration.isFinite && duration > 0 ? duration : .greatestFiniteMagnitude
        let target = Swift.min(Swift.max(0, seconds.isFinite ? seconds : 0), upper)
        player.seek(
            to: CMTime(seconds: target, preferredTimescale: 600),
            toleranceBefore: .zero, toleranceAfter: .zero
        )
        clock.tick(target)
    }

    // MARK: - The diagram

    /// Loads the overlay's analysis from the take's pose cache — on appear,
    /// and (forced) after a run has just written one. Nothing to do when
    /// the take was never analysed, or when there is no cache yet (a take
    /// analysed before this feature): the overlay then appears after
    /// "Analyse", which is what writes it.
    private func loadDiagram(force: Bool = false) {
        guard force || diagramAnalysis == nil else { return }
        guard session.analyzedAt != nil else { return }
        guard let frames = PoseCache.read(for: store.movieURL(for: session)) else { return }
        // The same reference the run itself used: with one, the colours
        // compare against your own good holds; without one, against the
        // built-in thresholds (`FeatureTolerances`). Re-analysing here (it
        // is milliseconds) rather than caching the answer is what keeps the
        // overlay from going stale when a new reference lands.
        let reference = ReferenceLoader.load(for: session.holdType)
        let analysis = Analyzer.analyze(
            frames, reference: reference, config: PoseBackend.preferred.postProcessConfig)
        diagramReference = reference
        diagramAnalysis = analysis
        showDiagram = true

        // The summary under the player (chainlink #49): the strip's bins,
        // the worst moment with the diagram drawn over its thumbnail, and
        // the coaching cues — all computed *here*, once per analysis (and
        // so again after "Analyse again"), never per playback frame.
        heatBins = SessionSummary.heatStrip(analysis: analysis, reference: reference)
        let moment = SessionSummary.worstMoment(analysis: analysis, reference: reference)
        worstMoment = moment
        worstMomentDiagram = moment.map {
            StressDiagram.frame(
                $0.frameIndex, analysis: analysis, reference: reference,
                height: Double(session.height))
        }
        cues = CoachingCues.cues(analysis: analysis, reference: reference)
    }

    /// The worst-moment card's tap: seek there and **pause** — a jump to
    /// the moment you asked about should hold still while you look at it.
    private func seekToWorst(_ player: AVPlayer, _ moment: WorstMoment) {
        player.pause()
        isPlaying = false
        seek(player, to: Double(moment.tMs) / 1000.0)
    }

    private func delete() {
        // A run in flight must not write its result to a row that is about
        // to go: cancelling bumps the generation, so its save is refused
        // no matter when it wakes up. The export goes for the same reason —
        // `store.delete` takes the session's cached export with it, and a
        // writer still going would only put a file back.
        service.cancel()
        exporter.cancel()
        do {
            try store.delete(session)
            dismiss()
        } catch {
            // The row and the video are still there (delete only removes
            // the record once the files are gone), so say what went wrong.
            deletionError = error.localizedDescription
        }
    }

    /// The "Export video" button: this row's movie and the analysis on
    /// screen, into the app's Caches as `<basename>-annotated.mp4`
    /// (`SessionStore`'s own spelling, so `delete` removes exactly this
    /// file). Anything a previous export left behind is deleted first, so
    /// two exports never share a file. The footer stamps this session's
    /// own recording date, not the day of the export (chainlink #84).
    private func exportVideo() {
        guard let analysis = diagramAnalysis else { return }
        let output = store.annotatedExportURL(for: session)
        try? FileManager.default.removeItem(at: output)
        let reference = diagramReference
        let movie = store.movieURL(for: session)
        Task {
            await exporter.export(
                movie: movie, analysis: analysis, reference: reference,
                recordedAt: session.recordedAt, to: output)
        }
    }

    /// The "Analyse" button: this row's movie, this row's hold, saved back
    /// to this row. `AnalysisService` stops anything already running, so
    /// every tap means one run.
    private func analyse() {
        // A tap is activity, and the manual run must keep the background
        // queue off this file for as long as it lasts (chainlink #112).
        analysisQueue.noteActivity()
        analysisQueue.setManualRunning(true)
        Task {
            await service.analyse(
                movie: store.movieURL(for: session),
                holdType: session.holdType,
                session: session,
                store: store
            )
        }
    }
}
