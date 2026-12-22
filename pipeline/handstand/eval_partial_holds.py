"""Evaluate a partial-hold rule for clips whose feet are out of frame.

This module is **evaluation only**: it does not change the production hold gate in
:mod:`handstand.phases`. The production detector needs visible ankles to know the
body is inverted, so a hold whose feet leave the frame is dropped. The candidate
rule here asks instead whether the visible shoulder->hip->knee (or shoulder->hip)
axis is inverted, the hip is straight, the hands are planted and the body is
stable. It is measured on the existing processed clips and labels before anyone
adopts it.

The evaluation masks ankle and ``foot_index`` validity first (Test A), and then
also the knees (Test B). With the knees masked the straight hip angle cannot be
measured; the strict rule therefore cannot produce a hold, and a fallback that
drops the hip-angle check is also measured to show why it must not be adopted.
The report is written to ``<data>/reports/partial_holds_eval.md`` by default.

CLI::

    cd pipeline
    uv run python -m handstand.eval_partial_holds
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import pathlib
import statistics
from collections.abc import Mapping, Sequence

import numpy as np

from handstand import features, hold_shapes
from handstand import phases as ph
from handstand.paths import data_dir

__all__ = [
    "ANKLE_MASK_JOINTS",
    "DEFAULT_HIP_STRAIGHT_DEG",
    "KNEE_MASK_JOINTS",
    "LINE_SHAPE",
    "NOT_A_HOLD_SHAPE",
    "RELAXED_HIP_STRAIGHT_DEG",
    "REPORT_FILENAME",
    "SCENARIOS",
    "BaselineShape",
    "Evaluation",
    "HoldResult",
    "PartialSignals",
    "Scenario",
    "ScenarioResult",
    "ShapeStats",
    "Unevaluated",
    "build_arg_parser",
    "evaluate_dataset",
    "main",
    "mask_joints",
    "partial_signals",
    "render_report",
    "write_report",
]

REPORT_FILENAME = "partial_holds_eval.md"
LINE_SHAPE = "line"
NOT_A_HOLD_SHAPE = hold_shapes.NOT_A_HOLD

#: Joints hidden for Test A: the feet are out of frame, so no ankle or foot
#: position can be used.
ANKLE_MASK_JOINTS: tuple[str, ...] = (
    "left_ankle",
    "right_ankle",
    "left_foot_index",
    "right_foot_index",
)

#: Additional joints hidden for Test B: the knees are out of frame as well.
KNEE_MASK_JOINTS: tuple[str, ...] = ("left_knee", "right_knee")

#: The hip-angle threshold the line shape uses (a line has a straight hip).
DEFAULT_HIP_STRAIGHT_DEG = features.PIKE_HIP_DEG

#: A relaxed sensitivity threshold: a hip bent by at most ``HOLD_MAX_ANGLE``
#: from straight. It recovers more real line holds, at the cost of accepting
#: many more non-line shapes.
RELAXED_HIP_STRAIGHT_DEG = 180.0 - ph.HOLD_MAX_ANGLE


@dataclasses.dataclass(frozen=True)
class PartialSignals:
    """Per-frame measurements for the partial-hold rule, without any hold gate.

    The arrays are all length ``frames``. ``hip_angle_deg`` is NaN when either
    shoulder, hip or knee midpoint is not visible, which is exactly what happens
    when the knees are masked.
    """

    t_seconds: np.ndarray
    known: np.ndarray
    inverted: np.ndarray
    hip_angle_deg: np.ndarray
    hands_down: np.ndarray
    stable: np.ndarray
    hand_step: np.ndarray

    def holding(
        self, *, straight_hip_min_deg: float | None = DEFAULT_HIP_STRAIGHT_DEG
    ) -> np.ndarray:
        """The candidate holding mask for one straight-hip threshold.

        ``straight_hip_min_deg=None`` drops the hip-angle test entirely, which
        is the knees-masked fallback measured in Test B.
        """
        if straight_hip_min_deg is None:
            straight = np.ones(self.known.shape, dtype=bool)
        else:
            straight = np.isfinite(self.hip_angle_deg) & (
                self.hip_angle_deg >= straight_hip_min_deg
            )
        return (
            self.known
            & self.inverted
            & straight
            & self.hands_down
            & self.stable
            & ~self.hand_step
        )

    def runs(
        self, *, straight_hip_min_deg: float | None = DEFAULT_HIP_STRAIGHT_DEG
    ) -> tuple[ph.HoldRun, ...]:
        """Candidate hold runs, using the production duration/break thresholds."""
        return ph.hold_runs(
            self.t_seconds,
            self.holding(straight_hip_min_deg=straight_hip_min_deg),
            self.known,
            self.hand_step,
        )


@dataclasses.dataclass(frozen=True)
class Scenario:
    """One masking/rule variant to evaluate."""

    key: str
    label: str
    masked_joints: tuple[str, ...]
    straight_hip_min_deg: float | None
    note: str


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        key="test_a_ankles",
        label="A: ankles+foot_index masked, hip >= 165 deg",
        masked_joints=ANKLE_MASK_JOINTS,
        straight_hip_min_deg=DEFAULT_HIP_STRAIGHT_DEG,
        note="Primary candidate on the request's ankle/foot_index mask.",
    ),
    Scenario(
        key="test_a_relaxed",
        label="A sensitivity: ankles+foot_index masked, hip >= 145 deg",
        masked_joints=ANKLE_MASK_JOINTS,
        straight_hip_min_deg=RELAXED_HIP_STRAIGHT_DEG,
        note="Same mask, relaxed hip angle (180 - HOLD_MAX_ANGLE).",
    ),
    Scenario(
        key="test_b_knees_strict",
        label="B strict: ankles+knees masked, hip angle required",
        masked_joints=ANKLE_MASK_JOINTS + KNEE_MASK_JOINTS,
        straight_hip_min_deg=DEFAULT_HIP_STRAIGHT_DEG,
        note="Knees masked makes the hip angle NaN, so the strict rule cannot hold.",
    ),
    Scenario(
        key="test_b_knees_fallback",
        label="B fallback: ankles+knees masked, no hip-angle test",
        masked_joints=ANKLE_MASK_JOINTS + KNEE_MASK_JOINTS,
        straight_hip_min_deg=None,
        note="Fallback uses shoulder->hip only; measured to expose its false holds.",
    ),
)


def mask_joints(
    valid: np.ndarray, joints: Sequence[str], names: Sequence[str]
) -> np.ndarray:
    """Return a copy of ``valid`` with named joint columns set to False.

    Joint names this source does not report are ignored: the vision schema lacks
    ``foot_index``, and asking to mask it must not make the evaluation fail. The
    original array is never mutated.
    """
    masked = np.array(valid, dtype=bool, copy=True)
    joint_names = tuple(joints)
    if masked.ndim != 2 or masked.shape[1] != len(joint_names):
        raise ValueError(
            f"valid shape {masked.shape} does not match {len(joint_names)} joint names"
        )
    index = {name: column for column, name in enumerate(joint_names)}
    for name in names:
        column = index.get(name)
        if column is not None:
            masked[:, column] = False
    return masked


def partial_signals(
    t_ms: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    trainer_contact: np.ndarray,
    joints: Sequence[str],
    body_length: float,
    *,
    masked_joints: Sequence[str] = ANKLE_MASK_JOINTS,
) -> PartialSignals:
    """Measure the candidate rule's per-frame signals with joints masked.

    The body frame is placed from the wrist midpoint exactly as in
    :mod:`handstand.features`; the masked joints are made invisible before any
    geometry is measured. The distal point of the inverted axis is the knee
    midpoint where visible, else the hip midpoint, so the same function serves
    Test A and the knees-masked fallback.
    """
    times = np.asarray(t_ms, dtype=np.int64)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    valid_arr = np.asarray(valid, dtype=bool)
    contact = np.asarray(trainer_contact, dtype=bool)
    joint_names = tuple(joints)
    if x_arr.ndim != 2 or y_arr.shape != x_arr.shape or valid_arr.shape != x_arr.shape:
        raise ValueError("x, y and valid must have the same (frames, joints) shape")
    frames = x_arr.shape[0]
    if times.shape != (frames,):
        raise ValueError(f"t_ms has shape {times.shape}, expected ({frames},)")
    if contact.shape != (frames,):
        raise ValueError(f"trainer_contact has shape {contact.shape}, expected ({frames},)")
    if x_arr.shape[1] != len(joint_names):
        raise ValueError(f"x has {x_arr.shape[1]} joint columns but {len(joint_names)} names")
    if not math.isfinite(body_length) or body_length <= 0.0:
        raise ValueError(f"body_length must be finite and > 0, got {body_length!r}")

    masked = mask_joints(valid_arr, joint_names, masked_joints)
    track = features.body_frame_track(x_arr, y_arr, masked, joint_names, body_length)
    points = {name: track.point(name) for name in features.WANTED_JOINTS}
    wrist_mid = features._group_midpoint(points, "wrist", frames)
    shoulder_mid = features._group_midpoint(points, "shoulder", frames)
    hip_mid = features._group_midpoint(points, "hip", frames)
    knee_mid = features._group_midpoint(points, "knee", frames)

    wrist_ok = np.isfinite(wrist_mid[:, 0]) & np.isfinite(wrist_mid[:, 1])
    shoulder_ok = np.isfinite(shoulder_mid[:, 0]) & np.isfinite(shoulder_mid[:, 1])
    hip_ok = np.isfinite(hip_mid[:, 0]) & np.isfinite(hip_mid[:, 1])
    knee_ok = np.isfinite(knee_mid[:, 0]) & np.isfinite(knee_mid[:, 1])
    known = wrist_ok & shoulder_ok & hip_ok & ~contact

    distal = np.where(knee_ok[:, None], knee_mid, hip_mid)
    with np.errstate(invalid="ignore"):
        axis_angle = np.degrees(
            np.arctan2(
                distal[:, 0] - shoulder_mid[:, 0],
                distal[:, 1] - shoulder_mid[:, 1],
            )
        )
    inverted = (
        known
        & np.isfinite(axis_angle)
        & (np.abs(axis_angle) <= ph.HOLD_MAX_ANGLE)
        & (hip_mid[:, 1] > ph.HANDS_LOW_MIN_V)
        & (distal[:, 1] > ph.HANDS_LOW_MIN_V)
        & (hip_mid[:, 1] > shoulder_mid[:, 1])
        & (~knee_ok | (knee_mid[:, 1] > hip_mid[:, 1]))
    )
    hip_angle = features._both_sides(points, ("shoulder", "hip", "knee"))

    wrist_steps: list[np.ndarray] = []
    wrist_speeds: list[np.ndarray] = []
    for column in ph._joint_columns(joint_names, ph.WRIST_JOINTS):
        step_l, speed = ph.window_motion(
            times.astype(np.float64) / 1000.0,
            x_arr[:, column],
            y_arr[:, column],
            masked[:, column],
            body_length,
            ph.HAND_STILL_WINDOW_S,
        )
        wrist_steps.append(step_l)
        wrist_speeds.append(speed)
    steps = (
        np.stack(wrist_steps, axis=1)
        if wrist_steps
        else np.empty((frames, 0), dtype=np.float64)
    )
    speeds = (
        np.stack(wrist_speeds, axis=1)
        if wrist_speeds
        else np.empty((frames, 0), dtype=np.float64)
    )
    wrist_step = ph._largest(steps)
    wrist_speed = ph._largest(speeds)
    still = np.where(
        np.isfinite(wrist_speed), wrist_speed < ph.HAND_STILL_L_PER_S, True
    )
    hands_low = known & (hip_mid[:, 1] > ph.HANDS_LOW_MIN_V)
    hands_down = hands_low & still
    hand_step = known & (wrist_step > ph.HAND_STEP_L)

    proxy_v = np.where(knee_ok, knee_mid[:, 1], hip_mid[:, 1])
    proxy_known = known & np.isfinite(proxy_v)
    legs_velocity = ph.velocity_l_per_s(
        times.astype(np.float64) / 1000.0,
        proxy_v,
        proxy_known,
        ph.LEG_VELOCITY_WINDOW_S,
    )
    stable = known & (
        ~np.isfinite(legs_velocity)
        | (np.abs(legs_velocity) <= ph.LEG_VELOCITY_MIN_L_PER_S)
    )

    return PartialSignals(
        t_seconds=times.astype(np.float64) / 1000.0,
        known=known,
        inverted=inverted,
        hip_angle_deg=hip_angle,
        hands_down=hands_down,
        stable=stable,
        hand_step=hand_step,
    )


@dataclasses.dataclass(frozen=True)
class HoldResult:
    """One labelled baseline hold against the candidate runs of one scenario."""

    clip_id: str
    hold_id: int
    baseline_start: int
    baseline_end: int
    baseline_start_ms: int
    baseline_end_ms: int
    candidate_start: int | None
    candidate_end: int | None
    candidate_start_ms: int | None
    candidate_end_ms: int | None
    baseline_frames: int
    candidate_frames: int
    hit_frames: int
    overlapping_runs: int

    @property
    def recovered(self) -> bool:
        """Whether any candidate frame overlaps the baseline hold."""
        return self.hit_frames > 0

    @property
    def coverage(self) -> float:
        """Fraction of the baseline hold's frames covered by candidate runs."""
        return self.hit_frames / self.baseline_frames if self.baseline_frames else 0.0

    @property
    def start_shift_frames(self) -> int | None:
        """Candidate start minus baseline start; positive means a later start."""
        if self.candidate_start is None:
            return None
        return self.candidate_start - self.baseline_start

    @property
    def end_shift_frames(self) -> int | None:
        """Candidate end minus baseline end; positive means a later end."""
        if self.candidate_end is None:
            return None
        return self.candidate_end - self.baseline_end

    @property
    def duration_shift_s(self) -> float | None:
        """Candidate duration minus baseline duration, in seconds."""
        if self.candidate_start_ms is None or self.candidate_end_ms is None:
            return None
        baseline_ms = self.baseline_end_ms - self.baseline_start_ms
        candidate_ms = self.candidate_end_ms - self.candidate_start_ms
        return (candidate_ms - baseline_ms) / 1000.0


@dataclasses.dataclass(frozen=True)
class ShapeStats:
    """Candidate overlap with one labelled baseline shape."""

    shape: str
    holds: int
    frames: int
    candidate_holds: int
    candidate_frames: int
    candidate_runs: int


@dataclasses.dataclass(frozen=True)
class ScenarioResult:
    """Everything measured for one scenario."""

    scenario: Scenario
    line_holds: tuple[HoldResult, ...]
    shape_stats: tuple[ShapeStats, ...]
    background_frames: int
    background_candidate_frames: int
    background_runs: int
    candidate_runs: int

    def shape_stat(self, shape: str) -> ShapeStats:
        """The stats for ``shape``, or zero counts when the shape is absent."""
        for stats in self.shape_stats:
            if stats.shape == shape:
                return stats
        return ShapeStats(shape, 0, 0, 0, 0, 0)

    @property
    def false_runs(self) -> int:
        """Candidate runs that touch no line-labelled hold frame."""
        return self.candidate_runs - self.shape_stat(LINE_SHAPE).candidate_runs


@dataclasses.dataclass(frozen=True)
class BaselineShape:
    """Labelled baseline counts for one shape."""

    shape: str
    holds: int
    frames: int


@dataclasses.dataclass(frozen=True)
class Unevaluated:
    """One label that could not be evaluated."""

    clip_id: str
    hold_id: object
    reason: str


@dataclasses.dataclass(frozen=True)
class Evaluation:
    """The complete dataset evaluation behind the markdown report."""

    source: str
    labels_path: pathlib.Path
    labelled_clips: int
    labelled_holds: int
    evaluated_clips: int
    evaluated_holds: int
    baseline: tuple[BaselineShape, ...]
    background_frames: int
    scenarios: tuple[ScenarioResult, ...]
    unevaluated: tuple[Unevaluated, ...]


@dataclasses.dataclass
class _ScenarioAccumulator:
    spec: Scenario
    line_holds: list[HoldResult] = dataclasses.field(default_factory=list)
    shape_candidate_holds: dict[str, int] = dataclasses.field(default_factory=dict)
    shape_candidate_frames: dict[str, int] = dataclasses.field(default_factory=dict)
    shape_candidate_runs: dict[str, int] = dataclasses.field(default_factory=dict)
    background_candidate_frames: int = 0
    background_runs: int = 0
    candidate_runs: int = 0


def _label_groups(
    rows: Sequence[Mapping[str, object]],
) -> dict[str, list[Mapping[str, object]]]:
    groups: dict[str, list[Mapping[str, object]]] = {}
    for row in rows:
        clip_id = str(row.get("clip_id") or "").strip()
        if not clip_id:
            continue
        groups.setdefault(clip_id, []).append(row)
    return groups


def _shape_order(shapes: set[str]) -> tuple[str, ...]:
    known = [shape for shape in hold_shapes.SHAPES if shape in shapes]
    extra = sorted(shape for shape in shapes if shape not in hold_shapes.SHAPES)
    return tuple(known) + tuple(extra)


def _candidate_overlap(
    run: ph.HoldRun, candidate_runs: Sequence[ph.HoldRun]
) -> tuple[int, int, ph.HoldRun | None]:
    """Return ``(hit_frames, overlapping_runs, best_run)`` for one baseline run."""
    hits: list[tuple[int, int, ph.HoldRun]] = []
    for candidate in candidate_runs:
        start = max(run.start, candidate.start)
        end = min(run.end, candidate.end)
        if start <= end:
            hits.append((end - start + 1, candidate.start, candidate))
    if not hits:
        return 0, 0, None
    # Largest overlap wins; the earlier candidate start breaks a tie.
    best = max(hits, key=lambda item: (item[0], -item[1]))[2]
    return sum(item[0] for item in hits), len(hits), best


def evaluate_dataset(
    data: str | pathlib.Path,
    *,
    source: str = ph.DEFAULT_SOURCE,
    labels_path: str | pathlib.Path | None = None,
) -> Evaluation:
    """Evaluate every scenario on the labelled clips in ``data``.

    The reference hold boundaries are recomputed with full-visibility
    :func:`handstand.phases.classify_clip`; candidate rules read the same
    processed clips with masked validity. Labels whose hold id does not exist in
    the full-visibility phases, and clips that cannot be read, are returned in
    :attr:`Evaluation.unevaluated` rather than silently dropped.
    """
    root = pathlib.Path(data)
    if source not in ph.SOURCES:
        raise ValueError(f"unknown source {source!r}; choose from {', '.join(ph.SOURCES)}")
    labels_file = (
        pathlib.Path(labels_path)
        if labels_path is not None
        else hold_shapes.labels_path(root)
    )
    if not labels_file.is_file():
        raise FileNotFoundError(
            f"no hold-shape labels at {labels_file}; generate them with "
            "`cd pipeline && uv run python -m handstand.hold_shapes import ...`"
        )
    rows = hold_shapes.read_label_rows(labels_file)
    groups = _label_groups(rows)
    input_root = ph.input_dir(root, source)

    unevaluated: list[Unevaluated] = []
    evaluated_clips = 0
    evaluated_holds = 0
    baseline_holds_counts: dict[str, int] = {}
    baseline_frames_counts: dict[str, int] = {}
    baseline_background_frames = 0
    accumulators = {spec.key: _ScenarioAccumulator(spec) for spec in SCENARIOS}

    for clip_id in sorted(groups):
        clip_labels = groups[clip_id]
        parquet_path = input_root / f"{clip_id}.parquet"
        if not parquet_path.is_file():
            for row in clip_labels:
                unevaluated.append(
                    Unevaluated(
                        clip_id,
                        row.get("hold_id"),
                        f"processed clip not found: {parquet_path}",
                    )
                )
            continue
        try:
            clip, valid = ph.read_processed(parquet_path)
            body_length, body_reason = ph.read_body_length(parquet_path.with_suffix(".json"))
        except (OSError, ValueError) as error:
            for row in clip_labels:
                unevaluated.append(
                    Unevaluated(clip_id, row.get("hold_id"), f"cannot read processed clip: {error}")
                )
            continue
        if body_reason:
            for row in clip_labels:
                unevaluated.append(Unevaluated(clip_id, row.get("hold_id"), body_reason))
            continue
        baseline = ph.classify_clip(
            clip_id,
            source,
            clip.t_ms,
            clip.x,
            clip.y,
            valid,
            clip.trainer_contact,
            body_length,
            clip.joints,
        )
        if not baseline.usable:
            reason = baseline.unusable_reason or "full-visibility phases unusable"
            for row in clip_labels:
                unevaluated.append(Unevaluated(clip_id, row.get("hold_id"), reason))
            continue
        runs_by_id = {run.hold_id: run for run in baseline.runs}
        matched: list[tuple[ph.HoldRun, str]] = []
        for row in clip_labels:
            hold_id = row.get("hold_id")
            shape = str(row.get("shape") or "").strip()
            run = runs_by_id.get(hold_id)
            if run is None:
                unevaluated.append(
                    Unevaluated(
                        clip_id,
                        hold_id,
                        "hold id not present in full-visibility phases",
                    )
                )
                continue
            matched.append((run, shape))
        if not matched:
            continue

        evaluated_clips += 1
        evaluated_holds += len(matched)
        frames = clip.frames
        labelled_mask = np.zeros(frames, dtype=bool)
        shape_masks: dict[str, np.ndarray] = {}
        for run, shape in matched:
            baseline_holds_counts[shape] = baseline_holds_counts.get(shape, 0) + 1
            baseline_frames_counts[shape] = baseline_frames_counts.get(shape, 0) + run.frames
            if shape not in shape_masks:
                shape_masks[shape] = np.zeros(frames, dtype=bool)
            shape_masks[shape][run.start : run.end + 1] = True
            labelled_mask[run.start : run.end + 1] = True
        background_mask = ~labelled_mask
        baseline_background_frames += int(background_mask.sum())

        signal_cache: dict[tuple[str, ...], PartialSignals] = {}
        for spec in SCENARIOS:
            if spec.masked_joints not in signal_cache:
                signal_cache[spec.masked_joints] = partial_signals(
                    clip.t_ms,
                    clip.x,
                    clip.y,
                    valid,
                    clip.trainer_contact,
                    clip.joints,
                    body_length,
                    masked_joints=spec.masked_joints,
                )

        for spec in SCENARIOS:
            signals = signal_cache[spec.masked_joints]
            runs = signals.runs(straight_hip_min_deg=spec.straight_hip_min_deg)
            acc = accumulators[spec.key]
            acc.candidate_runs += len(runs)
            candidate_mask = np.zeros(frames, dtype=bool)
            for run in runs:
                candidate_mask[run.start : run.end + 1] = True
            for shape, shape_mask in shape_masks.items():
                acc.shape_candidate_frames[shape] = acc.shape_candidate_frames.get(shape, 0) + int(
                    (candidate_mask & shape_mask).sum()
                )
                for run in runs:
                    if bool(shape_mask[run.start : run.end + 1].any()):
                        acc.shape_candidate_runs[shape] = (
                            acc.shape_candidate_runs.get(shape, 0) + 1
                        )
            acc.background_candidate_frames += int((candidate_mask & background_mask).sum())
            for run in runs:
                if bool(background_mask[run.start : run.end + 1].any()):
                    acc.background_runs += 1
            for run, shape in matched:
                hit_frames, overlapping_runs, best_run = _candidate_overlap(run, runs)
                if hit_frames > 0:
                    acc.shape_candidate_holds[shape] = (
                        acc.shape_candidate_holds.get(shape, 0) + 1
                    )
                if shape != LINE_SHAPE:
                    continue
                if best_run is None:
                    candidate_start = None
                    candidate_end = None
                    candidate_start_ms = None
                    candidate_end_ms = None
                    candidate_frames = 0
                else:
                    candidate_start = best_run.start
                    candidate_end = best_run.end
                    candidate_start_ms = int(clip.t_ms[best_run.start])
                    candidate_end_ms = int(clip.t_ms[best_run.end])
                    candidate_frames = best_run.frames
                acc.line_holds.append(
                    HoldResult(
                        clip_id=clip_id,
                        hold_id=run.hold_id,
                        baseline_start=run.start,
                        baseline_end=run.end,
                        baseline_start_ms=int(clip.t_ms[run.start]),
                        baseline_end_ms=int(clip.t_ms[run.end]),
                        candidate_start=candidate_start,
                        candidate_end=candidate_end,
                        candidate_start_ms=candidate_start_ms,
                        candidate_end_ms=candidate_end_ms,
                        baseline_frames=run.frames,
                        candidate_frames=candidate_frames,
                        hit_frames=hit_frames,
                        overlapping_runs=overlapping_runs,
                    )
                )

    shapes = _shape_order(set(baseline_holds_counts))
    baseline_shapes = tuple(
        BaselineShape(shape, baseline_holds_counts[shape], baseline_frames_counts[shape])
        for shape in shapes
    )
    scenario_results: list[ScenarioResult] = []
    for spec in SCENARIOS:
        acc = accumulators[spec.key]
        stats = tuple(
            ShapeStats(
                shape=shape,
                holds=baseline_holds_counts[shape],
                frames=baseline_frames_counts[shape],
                candidate_holds=acc.shape_candidate_holds.get(shape, 0),
                candidate_frames=acc.shape_candidate_frames.get(shape, 0),
                candidate_runs=acc.shape_candidate_runs.get(shape, 0),
            )
            for shape in shapes
        )
        ordered_line_holds = tuple(
            sorted(
                acc.line_holds,
                key=lambda item: (item.clip_id, item.baseline_start, item.hold_id),
            )
        )
        scenario_results.append(
            ScenarioResult(
                scenario=spec,
                line_holds=ordered_line_holds,
                shape_stats=stats,
                background_frames=baseline_background_frames,
                background_candidate_frames=acc.background_candidate_frames,
                background_runs=acc.background_runs,
                candidate_runs=acc.candidate_runs,
            )
        )

    unevaluated.sort(key=lambda item: (item.clip_id, str(item.hold_id), item.reason))
    return Evaluation(
        source=source,
        labels_path=labels_file,
        labelled_clips=len(groups),
        labelled_holds=len(rows),
        evaluated_clips=evaluated_clips,
        evaluated_holds=evaluated_holds,
        baseline=baseline_shapes,
        background_frames=baseline_background_frames,
        scenarios=tuple(scenario_results),
        unevaluated=tuple(unevaluated),
    )


# --------------------------------------------------------------------------- #
# Report rendering
# --------------------------------------------------------------------------- #


def _markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _pct(part: int, total: int) -> str:
    if total <= 0:
        return "-"
    return f"{100.0 * part / total:.1f}%"


def _rate_text(part: int, total: int) -> str:
    if total <= 0:
        return "0/0 (-)"
    return f"{part}/{total} ({_pct(part, total)})"


def _signed(value: float, digits: int) -> str:
    return f"{value:+.{digits}f}"


def _boundary_table(holds: Sequence[HoldResult]) -> str:
    recovered = [hold for hold in holds if hold.recovered]
    rows: list[tuple[str, ...]] = []
    specs: tuple[tuple[str, tuple[float, ...], int], ...] = (
        (
            "start shift (frames; + later)",
            tuple(
                float(value)
                for hold in recovered
                if (value := hold.start_shift_frames) is not None
            ),
            1,
        ),
        (
            "end shift (frames; + later)",
            tuple(
                float(value)
                for hold in recovered
                if (value := hold.end_shift_frames) is not None
            ),
            1,
        ),
        (
            "duration shift (s)",
            tuple(
                float(value)
                for hold in recovered
                if (value := hold.duration_shift_s) is not None
            ),
            3,
        ),
    )
    for label, values, digits in specs:
        if not values:
            rows.append((label, "0", "-", "-", "-", "-", "0/0"))
            continue
        exact = sum(1 for value in values if abs(value) < 1e-9)
        rows.append(
            (
                label,
                str(len(values)),
                _signed(statistics.median(values), digits),
                _signed(statistics.fmean(values), digits),
                _signed(min(values), digits),
                _signed(max(values), digits),
                f"{exact}/{len(values)}",
            )
        )
    return _markdown_table(
        ("boundary shift vs full visibility", "n", "median", "mean", "min", "max", "zero shift"),
        rows,
    )


def _shape_table(result: ScenarioResult) -> str:
    rows: list[tuple[str, ...]] = []
    for stats in result.shape_stats:
        rows.append(
            (
                stats.shape,
                str(stats.holds),
                str(stats.frames),
                str(stats.candidate_holds),
                _rate_text(stats.candidate_frames, stats.frames),
                str(stats.candidate_runs),
            )
        )
    rows.append(
        (
            "_background (outside labelled holds)_",
            "-",
            str(result.background_frames),
            "-",
            _rate_text(result.background_candidate_frames, result.background_frames),
            str(result.background_runs),
        )
    )
    return _markdown_table(
        (
            "baseline shape",
            "baseline holds",
            "baseline frames",
            "holds touched",
            "candidate frames (frame FP)",
            "candidate runs overlapping",
        ),
        rows,
    )


def _line_holds_table(holds: Sequence[HoldResult]) -> str:
    if not holds:
        return "_No line-labelled baseline holds._"
    rows = []
    for hold in holds:
        start_shift = hold.start_shift_frames
        end_shift = hold.end_shift_frames
        duration_shift = hold.duration_shift_s
        rows.append(
            (
                f"`{hold.clip_id}`",
                str(hold.hold_id),
                str(hold.baseline_start),
                str(hold.baseline_end),
                str(hold.baseline_frames),
                str(hold.hit_frames),
                f"{100.0 * hold.coverage:.1f}%",
                "yes" if hold.recovered else "no",
                "-" if start_shift is None else f"{start_shift:+d}",
                "-" if end_shift is None else f"{end_shift:+d}",
                "-" if duration_shift is None else f"{duration_shift:+.3f}",
                str(hold.overlapping_runs),
            )
        )
    return _markdown_table(
        (
            "clip_id",
            "hold_id",
            "baseline start",
            "baseline end",
            "baseline frames",
            "hit frames",
            "coverage",
            "recovered",
            "start shift",
            "end shift",
            "duration shift (s)",
            "overlap runs",
        ),
        rows,
    )


def _summary_table(evaluation: Evaluation) -> str:
    rows: list[tuple[str, ...]] = []
    for result in evaluation.scenarios:
        not_hold = result.shape_stat(NOT_A_HOLD_SHAPE)
        line_holds = len(result.line_holds)
        recovered = sum(1 for hold in result.line_holds if hold.recovered)
        half_covered = sum(1 for hold in result.line_holds if hold.coverage >= 0.5)
        line_hits = sum(hold.hit_frames for hold in result.line_holds)
        line_frames = sum(hold.baseline_frames for hold in result.line_holds)
        non_line_shapes = [
            stats
            for stats in result.shape_stats
            if stats.shape not in (LINE_SHAPE, NOT_A_HOLD_SHAPE)
        ]
        non_line_frames = sum(stats.frames for stats in non_line_shapes)
        non_line_candidate = sum(stats.candidate_frames for stats in non_line_shapes)
        false_runs = result.false_runs
        rows.append(
            (
                result.scenario.label,
                _rate_text(recovered, line_holds),
                _rate_text(half_covered, line_holds),
                _rate_text(line_hits, line_frames),
                _rate_text(not_hold.candidate_frames, not_hold.frames),
                _rate_text(non_line_candidate, non_line_frames),
                _rate_text(
                    result.background_candidate_frames, result.background_frames
                ),
                f"{false_runs}/{result.candidate_runs}",
            )
        )
    return _markdown_table(
        (
            "scenario",
            "line holds recovered (any overlap)",
            "line holds >=50% covered",
            "line frame recall",
            "not_a_hold frame FP",
            "non-line shape frame FP",
            "background frame FP",
            "false runs (no line overlap)",
        ),
        rows,
    )


def _baseline_table(evaluation: Evaluation) -> str:
    rows = [
        (shape.shape, str(shape.holds), str(shape.frames))
        for shape in evaluation.baseline
    ]
    rows.append(("_background (outside labelled holds)_", "-", str(evaluation.background_frames)))
    return _markdown_table(("shape", "baseline holds", "baseline frames"), rows)


def render_report(evaluation: Evaluation) -> str:
    """Render the evaluation as markdown."""
    out: list[str] = [
        "# Partial holds: inferring a line hold with the feet out of frame",
        "",
        "Evaluation only: the production hold gate in `handstand.phases` was not changed. "
        "This report measures a candidate rule on the processed clips and reviewed hold "
        "labels before deciding whether to adopt it.",
        "",
        "## Method",
        "",
        f"- Source: `{evaluation.source}`; labels: `{evaluation.labels_path}`.",
        f"- Input labels: {evaluation.labelled_clips} clips, {evaluation.labelled_holds} holds; "
        f"evaluated: {evaluation.evaluated_clips} clips, "
        f"{evaluation.evaluated_holds} holds matched to full-visibility phases.",
        "- Reference: full-visibility `phases.classify_clip` recomputed from each processed "
        "clip; labels are matched to its hold ids.",
        "- Frame FP is candidate hold frames on baseline frames of that shape / baseline "
        "frames of that shape. Background is every frame outside a labelled baseline hold.",
        "- Test A masks `left_ankle`, `right_ankle`, `left_foot_index` and "
        "`right_foot_index` validity, then asks for a known wrist/shoulder/hip, inverted "
        "shoulder->knee axis within `HOLD_MAX_ANGLE`, straight hip angle >= "
        f"{DEFAULT_HIP_STRAIGHT_DEG:g} deg, planted hands and a stable lower body (knee "
        "velocity, falling back to hip when the knees are hidden). Candidate runs use "
        "production `phases.hold_runs` duration and break limits.",
        "- The `145 deg` sensitivity row keeps the same mask and relaxes the hip angle to "
        f"`180 - HOLD_MAX_ANGLE = {RELAXED_HIP_STRAIGHT_DEG:g} deg`.",
        "- Test B also masks the knees. The strict row keeps the hip-angle requirement, "
        "which needs visible knees (the hip angle is NaN when they are hidden); the "
        "fallback row drops that requirement and uses shoulder->hip, and is reported only "
        "to show its false holds.",
        "- `line holds recovered` counts any overlap between a candidate run and the "
        "baseline hold; `>=50% covered` requires at least half of the baseline hold's "
        "frames. False runs are candidate runs that touch no line-labelled hold frame.",
        "",
        "## Summary",
        "",
        _summary_table(evaluation),
        "",
        "## Baseline (full visibility)",
        "",
        _baseline_table(evaluation),
        "",
    ]
    for result in evaluation.scenarios:
        spec = result.scenario
        line_stats = result.shape_stat(LINE_SHAPE)
        not_hold = result.shape_stat(NOT_A_HOLD_SHAPE)
        line_holds = result.line_holds
        recovered = sum(1 for hold in line_holds if hold.recovered)
        half_covered = sum(1 for hold in line_holds if hold.coverage >= 0.5)
        line_hits = sum(hold.hit_frames for hold in line_holds)
        line_frames = sum(hold.baseline_frames for hold in line_holds)
        split_holds = sum(1 for hold in line_holds if hold.overlapping_runs > 1)
        masked = ", ".join(f"`{name}`" for name in spec.masked_joints)
        straight = (
            "not required (fallback; shoulder->hip axis)"
            if spec.straight_hip_min_deg is None
            else f">= {spec.straight_hip_min_deg:g} deg"
        )
        out.extend(
            [
                f"## {spec.key}: {spec.label}",
                "",
                f"- Masked joints: {masked} (names absent from the source are skipped).",
                f"- Straight hip angle: {straight}.",
                f"- Rule note: {spec.note}",
                f"- Line holds recovered: {_rate_text(recovered, len(line_holds))}; "
                f">=50% covered: {_rate_text(half_covered, len(line_holds))}.",
                f"- Line frame recall: {_rate_text(line_hits, line_frames)}; "
                f"line holds split across multiple overlapping candidate runs: {split_holds}.",
                f"- `not_a_hold` frame FP: "
                f"{_rate_text(not_hold.candidate_frames, not_hold.frames)} "
                f"({not_hold.candidate_holds}/{not_hold.holds} holds touched).",
                f"- False runs (no line-labelled hold overlap): "
                f"{result.false_runs} of {result.candidate_runs} candidate runs.",
                f"- Line-labelled shape runs overlapping: {line_stats.candidate_runs}.",
                "",
                "### Candidate overlap by baseline shape",
                "",
                _shape_table(result),
                "",
                f"_Runs overlapping a shape can also overlap another shape or background; "
                f"the per-row run counts are not expected to sum to "
                f"{result.candidate_runs}._",
                "",
                "### Boundary shifts vs full visibility (line holds)",
                "",
                f"Matched `{len([hold for hold in line_holds if hold.recovered])}` of "
                f"`{len(line_holds)}` line holds. Shifts compare the candidate run with the "
                "largest baseline-frame overlap to its baseline hold; positive start/end "
                "means later.",
                "",
                _boundary_table(line_holds),
                "",
            ]
        )
    primary = next(
        (result for result in evaluation.scenarios if result.scenario.key == "test_a_ankles"),
        evaluation.scenarios[0] if evaluation.scenarios else None,
    )
    if primary is not None:
        out.extend(
            [
                f"## Detailed line-hold outcomes ({primary.scenario.key})",
                "",
                _line_holds_table(primary.line_holds),
                "",
            ]
        )
    out.extend(
        [
            "## Limitations",
            "",
            "- The candidate only checks the shoulder->hip->knee axis and hip angle; with "
            "ankles and feet hidden it cannot see straddle, split, tuck, pike, walk or "
            "mexican leg shapes, so non-line shapes can look like a line hold.",
            "- Test B shows the hard limit: without knees the straight hip angle is NaN, so "
            "the strict rule has no positive evidence; dropping the hip test produces false "
            "holds on almost all non-line and flat/background poses.",
            "- Boundary shifts include frames bridged by `phases.hold_runs`; missing knees at "
            "the edges of a real hold tighten the candidate run relative to full visibility. "
            "The stability proxy switching between knee and hip when knees enter or leave "
            "visibility can tighten those edges further.",
            "",
        ]
    )
    if evaluation.unevaluated:
        out.extend(
            [
                "## Unevaluated labels",
                "",
                _markdown_table(
                    ("clip_id", "hold_id", "reason"),
                    [
                        (f"`{item.clip_id}`", str(item.hold_id), item.reason)
                        for item in evaluation.unevaluated
                    ],
                ),
                "",
            ]
        )
    return "\n".join(out)


def write_report(evaluation: Evaluation, path: str | pathlib.Path) -> pathlib.Path:
    """Write the rendered report atomically and return its path."""
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.tmp")
    try:
        temp.write_text(render_report(evaluation), encoding="utf-8")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def build_arg_parser() -> argparse.ArgumentParser:
    """The ``python -m handstand.eval_partial_holds`` command line."""
    parser = argparse.ArgumentParser(
        prog="python -m handstand.eval_partial_holds",
        description=(
            "Evaluate a partial-hold rule on labelled processed clips and write "
            "partial_holds_eval.md. Production phases.py is unchanged."
        ),
    )
    parser.add_argument(
        "--data",
        type=pathlib.Path,
        default=None,
        help="data directory holding processed/, labels/ and reports/ (default: $HANDSTAND_DATA)",
    )
    parser.add_argument(
        "--source",
        choices=ph.SOURCES,
        default=ph.DEFAULT_SOURCE,
        help=f"pose source (default: {ph.DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--labels",
        type=pathlib.Path,
        default=None,
        help="hold_shapes.csv path (default: <data>/labels/hold_shapes.csv)",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help=f"markdown output (default: <data>/reports/{REPORT_FILENAME})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point: ``python -m handstand.eval_partial_holds``."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    data = (args.data or data_dir()).expanduser()
    labels_file = args.labels or hold_shapes.labels_path(data)
    out_path = args.out or (data / features.REPORTS_DIRNAME / REPORT_FILENAME)
    try:
        evaluation = evaluate_dataset(data, source=args.source, labels_path=labels_file)
    except (FileNotFoundError, ValueError) as error:
        print(f"eval_partial_holds: {error}")
        return 2
    write_report(evaluation, out_path)
    for result in evaluation.scenarios:
        line_holds = result.line_holds
        recovered = sum(1 for hold in line_holds if hold.recovered)
        line_hits = sum(hold.hit_frames for hold in line_holds)
        line_frames = sum(hold.baseline_frames for hold in line_holds)
        print(
            f"{result.scenario.key}: line holds recovered "
            f"{_rate_text(recovered, len(line_holds))}; line recall "
            f"{_rate_text(line_hits, line_frames)}; false runs "
            f"{result.false_runs}/{result.candidate_runs}"
        )
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
