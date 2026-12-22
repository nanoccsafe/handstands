# Architecture

How the handstand project fits together: the Python reference pipeline, the
labelling loop that feeds it, the Swift port that runs the same maths on the
phone, the iOS app, and the tooling around them. For depth on one piece, each
section links to its own note.

## The idea

Python is the **reference implementation**. Every measurement is first built
and validated in `pipeline/` against the user's own clips and hand labels. The
parts the app needs are then ported to Swift (`HandstandCore`), and **parity
tests** check that Swift reproduces Python's numbers on the same input. The app
analyses a take entirely on the phone: no network, no upload.

```mermaid
flowchart LR
    subgraph Inputs
        WA[WhatsApp exports<br/>videos/inbox] --> ING
        PH[iPhone app takes<br/>Recordings/*.mov + pose.json]
    end
    subgraph Pipeline["Python pipeline (pipeline/handstand)"]
        ING[ingest] --> CAT[catalogue.csv]
        ING --> POSE[pose_mediapipe]
        POSE --> ATH[athlete]
        ATH --> PP[postprocess]
        PP --> PHS[phases]
        PHS --> FEA[features]
        FEA --> SCO[score + reference]
        FEA --> HS[hold_shapes prelabel]
    end
    HS --> LS[Label Studio review]
    LS --> SM[shape_model]
    LS --> REF[reference build]
    REF --> SCO
    Pipeline -. golden fixtures .-> CORE
    subgraph Phone["Swift / iOS"]
        CORE[HandstandCore] --> APP[HandstandApp]
        VP[VisionPoseKit] --> APP
        MP[MediaPipe Tasks] --> APP
    end
    APP --> PH
```

## Repository layout

| Path | What |
|---|---|
| `pipeline/handstand/` | The `handstand` Python package (uv, tests in `pipeline/tests/`) |
| `swift/HandstandCore/` | SwiftPM port of the pipeline maths; no third-party dependencies |
| `swift/VisionPose/` | Apple Vision runner, `VisionPoseKit` (shared pose backend) and `AnnotatedVideo` (annotated export) |
| `ios/` | The SwiftUI app; the `.xcodeproj` is generated from `ios/project.yml` by XcodeGen and never committed |
| `tools/mac/` | Scripts that run Swift work on the Mac mini from Linux |
| `tools/labeling/` | Label Studio configs for each review task |
| `tools/worker/` | Worker-worktree helpers (spawn, status, merge, stop) |
| `docs/` | One note per subsystem |
| `data/` | Generated data (git-ignored, shared) |
| `videos/` | Raw videos, read-only |

`data/` and `videos/` live in the shared workspace, not in git. Paths come from
`handstand.paths` (`HANDSTAND_DATA`, `HANDSTAND_VIDEOS`), so the same code runs
on the Linux workstation, on the Mac and in tests.

## The Python pipeline

One clip flows through these stages. Each stage reads the previous stage's
files and is idempotent per clip (a stage whose output exists skips).

| Stage | Module | Output under `data/` |
|---|---|---|
| Catalogue | `catalogue` | `catalogue.csv` (ffprobe metadata plus the user's hand columns: camera angle, skill, outcome, hold length, good clip, notes) |
| Pose | `pose_mediapipe` (Linux), `vision_import` (Apple Vision CSVs from the Mac) | `keypoints/mediapipe*`, `keypoints/vision*` |
| Athlete selection | `athlete` | `keypoints/mediapipe_athlete/`: picks the athlete among up to 3 people and flags trainer contact |
| Post-process | `postprocess` | `processed/`: visibility gating, outlier rejection, gap fill, One-Euro smoothing, body length |
| Phases | `phases` | `phases/`: pre, kick-up, hold, exit, post per frame, and the holds |
| Features | `features`, `bodyframe`, `com` | `features/`, `hold_summary.csv`: stacking, joint angles, line and leg shape, centre of mass over the hands |
| Score | `score`, `reference` | per-hold weighted z-score against `references/reference-line.json` |

Keypoints use the 15-joint schema in `docs/keypoint_schema.md`. Coordinates are
in display orientation; `rotation` and `pose_mediapipe --rotate best` handle
phone clips filmed upside down.

### Situation detectors

Detectors for what a recording *is*, so the app does not have to ask:

| Detector | Module | Notes |
|---|---|---|
| Side view or not | `view`, `sides` | Side-view features are only honest from the side; the reference build keeps side holds only |
| Trainer present or in contact | `athlete`, `trainer_report`, `trainer_validation` | Training-data cleaning only. The app assumes one person in frame |
| Wall support | `wall_detect` | Heuristic; precision is low, see `data/reports/wall_validation.md` |
| Hand steps and walking | `hand_steps` | High precision, low recall, see `data/reports/hand_steps_validation.md` |
| Partial holds (feet out of frame) | `eval_partial_holds` | Evaluation only. Not adopted into `phases` |

### Hold shape

A clip can hold a line and then a tuck, so shape is labelled per hold:

- `hold_shapes` pre-labels one middle frame per hold, imports the Label Studio
  review into `labels/hold_shapes.csv`, and summarises it.
- `segments` and `segment_shapes` split a mixed hold into per-shape segments.
- `shape_model` learns the classifier (families: logreg, tree, forest, gbt;
  chosen by grouped cross-validation) and exports a portable JSON model to
  `models/shape_model.json`. `hold_shapes prelabel` predicts with it.

## Ingest and the labelling loop

`handstand.ingest` is the weekly entry point (`docs/ingest.md`):

1. Scan `videos/inbox/*.mp4`. A clip's id is the SHA-1 of its bytes, so
   duplicates are decided by content, never by file name.
2. Rename WhatsApp `(N)` suffixes to ` take{N+1}` and move into `videos/`.
3. Append new rows to `catalogue.csv` (the existing bytes stay a prefix).
4. Run pose, athlete, postprocess, phases, features and the hold-shape
   pre-label on the new clips only.
5. Import the new holds into the `handstand-hold-shapes` Label Studio project.
6. Write `data/reports/ingest/<date>_<time>.txt`.

Review happens in Label Studio (separate service, project 3). Its export goes
back through `hold_shapes import`, then `hold_shapes summary --write-catalogue`
refreshes the catalogue's skill column. The same loop feeds the reference build
(`reference`, `reference_review`), the keypoint bake-off (`bakeoff`, `labels`,
`frame_sampler`, `prelabel`) and the shape model.

## The Swift port: `HandstandCore`

`swift/HandstandCore/Sources/HandstandCore/` mirrors the pipeline stage for
stage:

| Swift | Python |
|---|---|
| `PostProcess` | `postprocess` |
| `Phases` | `phases` |
| `CentreOfMass`, `Features`, `BodyFrame` | `com`, `features`, `bodyframe` |
| `Scorer` | `score` |
| `Analyzer` | the whole chain behind one entry point |
| `OrientationChooser`, `Rotation` | `pose_mediapipe.choose_orientations`, `rotation` |
| `ViewDetector` | `view` |
| `HoldType` | the hold the user picks to train |
| `StressDiagram`, `SessionSummary` | the overlay and summary logic the app draws |
| `FramingCheck`, `LiveLine`, `LiveForm`, `CueScheduler` | live recording guidance and spoken cues |

Parity is enforced by **golden fixtures**. `handstand.golden` builds small
synthetic clips and records Python's answers; the Swift tests load the same
input and must match. Fixtures only prove numeric parity. They are not ground
truth for any form class and must never be used to train or tune classifiers
(see chainlink #80). `tools/mac/real_parity.sh` runs the same comparison over
real clips.

`swift/VisionPose/` holds the Apple Vision runner. `VisionPoseKit` is the pose
backend shared by that runner and the app. `AnnotatedVideo` renders annotated
exports.

## The iOS app

`ios/HandstandApp/` is a SwiftUI shell around `HandstandCore`:

| Area | Role |
|---|---|
| `Capture/` | Camera, recording writer, live framing guide, spoken cues |
| `Pose/` | Pose backends: MediaPipe Tasks (default, a CocoaPod, model fetched and never committed) and Apple Vision |
| `Analysis/` | `AnalysisService` plus the queue, auto-analysis policy and background tasks; pose cache; stress diagram overlay, heat strip, worst-moment card, export |
| `Sessions/` | Session model and store |
| Views | Record, History, Session detail, Analyse video, Settings |

Takes are analysed on the phone, either on demand or automatically (idle,
right after Stop, or in a continued background task, subject to thermal,
battery and Low Power Mode limits). The scoring reference is never committed
(`Analysis/ReferenceLoader.swift` loads it; see `docs/ios.md`).

### What the app stores on the phone

Under the app container's `Library/Application Support/Recordings/`, per take
(`<yyyymmdd-hhmmss>`):

| File | Contents |
|---|---|
| `.mov` | The recording |
| `.json` | Recording metadata |
| `.pose.json` | The pose cache from analysis |
| `.diagnostics.json` | Analysis diagnostics (used for the "No hold found" explanation) |

The container also holds the SwiftData store (`default.store`, plus the
`-shm`/`-wal` sidecars while they exist). `tools/mac/pull_phone_takes.sh`
copies new takes (by take id) and a dated store snapshot under
`data/phone_takes/<date>/` and `data/phone_takes/app_state/<date>/`.
`python -m handstand.retrospective` reads those takes and snapshots to maintain
`data/reports/retrospective/ledger.csv` and a per-app-version `summary.md`.

## Mac mini tooling

Swift cannot build on Linux. `tools/mac/` runs it over SSH on the Mac mini
(host alias `macmini`, currently `192.168.2.72`; DHCP can move it):

| Script | Does |
|---|---|
| `ios_build.sh` | rsync `ios/` and `swift/`, `xcodegen`, `pod install`, `xcodebuild build` and `test` |
| `swift_test.sh`, `swift_sync.sh` | Build and test one Swift package |
| `run_vision.sh` | Run the Apple Vision runner and bring the CSVs back |
| `real_parity.sh` | Real-clip Swift parity |
| `pull_phone_takes.sh` | Pull new takes and the SwiftData store snapshot from the iPhone over SSH |

Work is copied to `~/wt/<name>` on the Mac. Nothing touches `~/GitRepo`. The
iPhone is attached to the Mac; `xcrun devicectl` can list and copy the app
container.

## How work is run

- **Chainlink** tracks issues. A lead (or the user) specs them; workers
  implement one issue each, in a worktree, with tests.
- **`chainlink_dispatch`** (the omp chainlink-loop plugin) runs deterministic
  worker and reviewer processes per issue, gated by an acceptance command
  (usually `cd pipeline && uv run pytest -q`). An issue closes only on
  reviewer approval, a new commit and a passing acceptance command.
- `CHANGELOG.md` records closed issues. `main` is pushed to GitHub.

## Invariants

- Raw videos are read-only. Derived data goes under `data/`, which is never
  committed.
- A clip's identity is its content hash (`clip_id`), not its file name.
- Python is the reference; Swift must match it through golden fixtures.
- Synthetic fixtures are never training, validation or tuning data.
- The app assumes a single athlete in frame. Trainer detection exists only to
  clean training data.
- Detector thresholds must be evaluated out of sample (grouped by session)
  before they ship.
