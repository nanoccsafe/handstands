"""Detect hand steps and classify handstand-walking clips.

A hand step is one hand lifting off the floor and landing at a new horizontal
position while the athlete is inverted.  All measurements are in body lengths
``L``, so the same thresholds work across camera distances.

The detector uses the wrist's vertical position against a rolling floor
baseline.  The baseline is the 75th percentile of the wrist's ``y`` over a
sliding window of half-width :data:`LIFT_WINDOW_S`: in image coordinates a
planted hand is lower (larger ``y``) than a lifted one, and a lift lasts at
most one second, so three quarters of a two-second window remains on the floor.
A lift above :data:`LIFT_MIN_L` starts a candidate episode; the hand must land
within :data:`LIFT_MIN_S` to :data:`LIFT_MAX_S` and settle at least
:data:`STEP_MIN_L` horizontally from its pre-lift position.  Invalid frames
(``trainer_contact=True``, ``detected=False`` or missing coordinates) are
skipped, but a lift can bridge a sparse gap in the valid frames as long as its
duration and landing pass the usual tests.

Near-simultaneous steps of both hands within :data:`MIN_STEP_SEPARATION_S` are
collapsed into the largest-displacement step before alternation is assessed.
A clip is classified ``walk`` when it contains at least three alternating-hand
steps whose absolute horizontal displacements sum to more than
:data:`WALK_PATH_MIN_L` (total step-path travel catches walking in place);
otherwise it is ``hold``.  Signed ``net_travel`` is retained as evidence.

Running the module as a script evaluates the detector against the clips in
``catalogue.csv`` with ``skill=walk`` versus ``skill=line``, and against
clip-level ``walk``/``line`` labels from ``labels/hold_shapes.csv`` when that
file exists, then writes a markdown validation report (default:
``<data_dir>/reports/hand_steps_validation.md``).
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import pathlib
from collections.abc import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from handstand import paths, postprocess

__all__ = [
    "ANKLE_JOINTS",
    "FLOOR_PERCENTILE",
    "HAND_LEFT",
    "HAND_RIGHT",
    "LIFT_MAX_S",
    "LIFT_MIN_L",
    "LIFT_MIN_S",
    "LIFT_WINDOW_S",
    "LANDING_RATIO",
    "MIN_ALTERNATING_STEPS",
    "MIN_STEP_SEPARATION_S",
    "PRE_MAX_S",
    "SHOULDER_JOINTS",
    "STEP_MIN_L",
    "WALK_PATH_MIN_L",
    "ClipClassification",
    "ClipKeypoints",
    "EvaluationRow",
    "HandStepDetection",
    "HandStepEvent",
    "Metrics",
    "classify_clip",
    "detect_hand_steps",
    "estimate_clip_body_length",
    "evaluate_catalogue",
    "evaluate_hold_shapes",
    "keypoints_path",
    "load_hold_shape_labels",
    "load_keypoints",
    "main",
    "summarize",
    "write_report",
]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

#: Wrist joint names, in display-frame coordinates.
WRIST_JOINTS = ("left_wrist", "right_wrist")
#: Ankle joint names used for the inversion gate and body lean.
ANKLE_JOINTS = ("left_ankle", "right_ankle")
#: Shoulder joint names used by the body-length fallback.
SHOULDER_JOINTS = ("left_shoulder", "right_shoulder")
#: Hip joint names used by the body-length fallback.
HIP_JOINTS = ("left_hip", "right_hip")

HAND_LEFT = "left"
HAND_RIGHT = "right"

#: Half-width of the rolling floor-baseline window, in seconds.
LIFT_WINDOW_S = 1.0
#: Percentile of wrist ``y`` treated as the planted floor in that window.
FLOOR_PERCENTILE = 75.0
#: Minimum vertical lift above the floor baseline, in body lengths.
LIFT_MIN_L = 0.04
#: Minimum horizontal displacement between pre-lift and landing, in body lengths.
STEP_MIN_L = 0.05
#: Shortest and longest accepted lift-to-landing duration, in seconds.
LIFT_MIN_S = 0.1
LIFT_MAX_S = 1.0
#: Fraction of the lift threshold below which a hand counts as landed.
LANDING_RATIO = 0.5
#: How far before a lift the pre-lift planted frame may be.
PRE_MAX_S = 2.0
#: Minimum time between two steps counted as separate alternating steps.
MIN_STEP_SEPARATION_S = 0.15
#: Minimum number of alternating-hand steps for a walk.
MIN_ALTERNATING_STEPS = 3
#: Minimum total absolute step-path travel of alternating steps, in body lengths.
WALK_PATH_MIN_L = 0.35

KEYPOINTS_RELATIVE = pathlib.Path("keypoints") / "mediapipe_athlete" / "best"
DEFAULT_REPORT_RELATIVE = pathlib.Path("reports") / "hand_steps_validation.md"


# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class ClipKeypoints:
    """One clip's raw keypoints as ``(frames, joints)`` arrays.

    ``x`` and ``y`` are display-frame pixels, with ``y`` increasing downwards.
    ``detected`` and ``trainer_contact`` are per-frame flags; coordinates for
    frames that fail either gate are ignored by :meth:`valid_mask`.
    """

    clip_id: str
    frame_idx: np.ndarray
    t_ms: np.ndarray
    joints: tuple[str, ...]
    x: np.ndarray
    y: np.ndarray
    detected: np.ndarray
    trainer_contact: np.ndarray

    @property
    def frames(self) -> int:
        """Number of frames in the clip."""
        return int(self.frame_idx.size)

    @property
    def t_seconds(self) -> np.ndarray:
        """Frame timestamps in seconds."""
        return self.t_ms.astype(np.float64) / 1000.0

    def valid_mask(self) -> np.ndarray:
        """``(frames, joints)`` mask of finite, detected, contact-free values."""
        finite = np.isfinite(self.x) & np.isfinite(self.y)
        gated = (~self.trainer_contact)[:, None] & self.detected[:, None]
        return finite & gated


@dataclasses.dataclass(frozen=True)
class HandStepEvent:
    """One observed hand step.

    ``hand`` is ``"left"`` or ``"right"``.  ``displacement`` is signed
    horizontal travel in body lengths (positive to the right in the display
    frame), measured from the last planted frame before the lift to the landing
    frame.
    """

    frame_idx: int
    t_ms: int
    hand: str
    displacement: float


@dataclasses.dataclass(frozen=True)
class HandStepDetection:
    """Result of running the hand-step detector on one clip."""

    events: list[HandStepEvent]
    hand_moving: np.ndarray
    body_length: float

    def __iter__(self):
        """Allow ``events, hand_moving = detect_hand_steps(clip)`` unpacking."""
        yield self.events
        yield self.hand_moving


@dataclasses.dataclass(frozen=True)
class ClipClassification:
    """Walk/hold label and the evidence behind it."""

    label: str
    step_count: int
    net_travel: float
    path_travel: float
    mean_body_lean: float

    @property
    def is_walk(self) -> bool:
        """Whether the clip was classified as a walk."""
        return self.label == "walk"

    def evidence(self) -> dict[str, float | int]:
        """Evidence fields as a plain dictionary."""
        return {
            "step_count": self.step_count,
            "net_travel": self.net_travel,
            "path_travel": self.path_travel,
            "mean_body_lean": self.mean_body_lean,
        }


@dataclasses.dataclass(frozen=True)
class EvaluationRow:
    """One catalogue clip's prediction for the validation report."""

    clip_id: str
    skill: str
    good_clip: bool
    label: str
    step_count: int
    net_travel: float
    path_travel: float
    mean_body_lean: float
    body_length: float
    event_count: int
    note: str = ""


@dataclasses.dataclass(frozen=True)
class Metrics:
    """Binary confusion counts and derived precision/recall."""

    true_positive: int = 0
    false_positive: int = 0
    true_negative: int = 0
    false_negative: int = 0

    @property
    def evaluated(self) -> int:
        """Number of clips in the confusion matrix."""
        return (
            self.true_positive + self.false_positive + self.true_negative + self.false_negative
        )

    @property
    def precision(self) -> float:
        """TP / (TP + FP), or 0.0 when nothing was predicted positive."""
        denominator = self.true_positive + self.false_positive
        return self.true_positive / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        """TP / (TP + FN), or 0.0 when there are no positive labels."""
        denominator = self.true_positive + self.false_negative
        return self.true_positive / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        """Harmonic mean of precision and recall, or 0.0."""
        precision, recall = self.precision, self.recall
        return (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def keypoints_path(clip_id: str, data_dir: str | pathlib.Path | None = None) -> pathlib.Path:
    """Path to a clip's athlete keypoint parquet."""
    base = paths.data_dir() if data_dir is None else pathlib.Path(data_dir)
    return base / KEYPOINTS_RELATIVE / f"{clip_id}.parquet"


def load_keypoints(
    clip_id: str, data_dir: str | pathlib.Path | None = None
) -> ClipKeypoints:
    """Load one clip's raw keypoint parquet into :class:`ClipKeypoints`.

    The parquet is the long ``(frame, joint)`` table written by the keypoint
    extractor.  Only the columns needed here are required; frame order and
    joint order in the file do not matter.
    """
    path = keypoints_path(clip_id, data_dir)
    table = pd.read_parquet(path)
    required = {"frame_idx", "t_ms", "joint", "x", "y"}
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"{path}: missing keypoint column(s) {missing}")
    if table.empty:
        raise ValueError(f"{path}: no keypoint rows")

    frames = np.sort(table["frame_idx"].to_numpy(dtype=np.int64))
    frames = np.unique(frames)
    joints = tuple(
        sorted({str(name) for name in table["joint"].to_numpy() if pd.notna(name)})
    )
    if not joints:
        raise ValueError(f"{path}: no joint names")
    column_of = {name: index for index, name in enumerate(joints)}
    rows = np.searchsorted(
        frames, table["frame_idx"].to_numpy(dtype=np.int64)
    )
    columns = np.array(
        [column_of[str(name)] for name in table["joint"].to_numpy()], dtype=np.int64
    )
    x = np.full((frames.size, len(joints)), np.nan, dtype=np.float64)
    y = np.full((frames.size, len(joints)), np.nan, dtype=np.float64)
    x[rows, columns] = pd.to_numeric(table["x"], errors="coerce").to_numpy(dtype=float)
    y[rows, columns] = pd.to_numeric(table["y"], errors="coerce").to_numpy(dtype=float)

    grouped = table.groupby("frame_idx", sort=True)
    time_series = grouped["t_ms"].first().reindex(frames)
    t_ms = pd.to_numeric(time_series, errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(t_ms)):
        raise ValueError(f"{path}: frame timestamps must be finite")

    def flag(column: str, default: bool) -> np.ndarray:
        if column not in table.columns:
            return np.full(frames.size, default, dtype=bool)
        values = grouped[column].first().reindex(frames)
        return values.fillna(default).astype(bool).to_numpy(dtype=bool)

    return ClipKeypoints(
        clip_id=clip_id,
        frame_idx=frames,
        t_ms=t_ms,
        joints=joints,
        x=x,
        y=y,
        detected=flag("detected", True),
        trainer_contact=flag("trainer_contact", False),
    )


# --------------------------------------------------------------------------- #
# Body scale and midpoints
# --------------------------------------------------------------------------- #


def _column(clip: ClipKeypoints, joint: str) -> int | None:
    try:
        return clip.joints.index(joint)
    except ValueError:
        return None


def _midpoint(clip: ClipKeypoints, names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame midpoint of the visible joints among ``names``; NaN if none."""
    valid = clip.valid_mask()
    columns = [index for name in names if (index := _column(clip, name)) is not None]
    if not columns:
        empty = np.full(clip.frames, np.nan, dtype=np.float64)
        return empty, empty.copy()
    mask = valid[:, columns]
    count = mask.sum(axis=1)
    safe = np.maximum(count, 1)
    x = np.where(mask, clip.x[:, columns], 0.0).sum(axis=1) / safe
    y = np.where(mask, clip.y[:, columns], 0.0).sum(axis=1) / safe
    x = np.where(count > 0, x, np.nan)
    y = np.where(count > 0, y, np.nan)
    return x, y


def estimate_clip_body_length(clip: ClipKeypoints) -> float:
    """Estimate the clip's body length ``L`` in pixels.

    Uses :func:`handstand.postprocess.estimate_body_length` (torso + longer-leg
    thigh + shin, 90th percentile of each) when the clip has the needed joints.
    For tiny or partial synthetic clips it falls back to the 90th percentile of
    an available shoulder/hip/wrist-to-ankle midpoint span.
    """
    valid = clip.valid_mask()
    if valid.shape[0] == 0 or not valid.any():
        return math.nan
    result = postprocess.estimate_body_length(
        clip.joints, clip.x, clip.y, valid, min_frames=1
    )
    if result.usable:
        return float(result.total)

    pairs: tuple[tuple[Sequence[str], Sequence[str]], ...] = (
        (SHOULDER_JOINTS, ANKLE_JOINTS),
        (SHOULDER_JOINTS, HIP_JOINTS),
        (HIP_JOINTS, ANKLE_JOINTS),
        (WRIST_JOINTS, ANKLE_JOINTS),
        (SHOULDER_JOINTS, WRIST_JOINTS),
    )
    for upper, lower in pairs:
        ux, uy = _midpoint(clip, upper)
        lx, ly = _midpoint(clip, lower)
        span = np.hypot(ux - lx, uy - ly)
        finite = span[np.isfinite(span)]
        if finite.size:
            value = float(np.percentile(finite, 90.0))
            if math.isfinite(value) and value > 0.0:
                return value
    return math.nan


def _inverted_mask(
    clip: ClipKeypoints,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    wrist_x, wrist_y = _midpoint(clip, WRIST_JOINTS)
    ankle_x, ankle_y = _midpoint(clip, ANKLE_JOINTS)
    gated = (~clip.trainer_contact) & clip.detected
    finite = (
        np.isfinite(wrist_x)
        & np.isfinite(wrist_y)
        & np.isfinite(ankle_x)
        & np.isfinite(ankle_y)
    )
    inverted = gated & finite & (wrist_y > ankle_y)
    return wrist_x, wrist_y, ankle_x, ankle_y, inverted


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #


def _floor_deviation(
    t_s: np.ndarray,
    y: np.ndarray,
    ok: np.ndarray,
    window_s: float,
    percentile: float,
) -> np.ndarray:
    """Vertical lift of a wrist above its rolling planted baseline, in pixels."""
    deviation = np.full(y.size, np.nan, dtype=np.float64)
    valid = ok & np.isfinite(y)
    valid_indices = np.flatnonzero(valid)
    if valid_indices.size == 0:
        return deviation

    order = np.argsort(t_s[valid_indices], kind="stable")
    sorted_indices = valid_indices[order]
    times = t_s[sorted_indices]
    values = y[sorted_indices]
    lower = np.searchsorted(times, times - window_s, side="left")
    upper = np.searchsorted(times, times + window_s, side="right")
    baseline = np.empty(values.size, dtype=np.float64)
    for position in range(values.size):
        baseline[position] = np.percentile(
            values[lower[position] : upper[position]], percentile
        )
    deviation[sorted_indices] = baseline - values
    return deviation


def _detect_hand(
    clip: ClipKeypoints,
    hand: str,
    joint_name: str,
    t_s: np.ndarray,
    inverted: np.ndarray,
    body_length: float,
    *,
    lift_min_l: float,
    step_min_l: float,
    min_duration_s: float,
    max_duration_s: float,
) -> tuple[list[HandStepEvent], np.ndarray]:
    column = _column(clip, joint_name)
    if column is None or not math.isfinite(body_length) or body_length <= 0.0:
        return [], np.zeros(clip.frames, dtype=bool)

    x = clip.x[:, column]
    y = clip.y[:, column]
    joint_valid = clip.valid_mask()[:, column]
    ok = inverted & joint_valid & np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        return [], np.zeros(clip.frames, dtype=bool)

    deviation = _floor_deviation(
        t_s, y, ok, LIFT_WINDOW_S, FLOOR_PERCENTILE
    )
    lift_px = lift_min_l * body_length
    land_px = lift_px * LANDING_RATIO
    lifted = ok & np.isfinite(deviation) & (deviation > lift_px)
    landed = ok & np.isfinite(deviation) & (deviation <= land_px)
    moving = lifted.copy()
    indices = np.flatnonzero(ok)
    events: list[HandStepEvent] = []
    position = 0

    while position < indices.size:
        start = int(indices[position])
        if not lifted[start]:
            position += 1
            continue

        # Find the first landed valid frame, bridging invalid/sparse frames.
        cursor = position + 1
        land: int | None = None
        while cursor < indices.size:
            frame = int(indices[cursor])
            if landed[frame]:
                land = frame
                break
            cursor += 1
        if land is None:
            break

        duration = float(t_s[land] - t_s[start])
        if min_duration_s <= duration <= max_duration_s:
            pre: int | None = None
            probe = position - 1
            while probe >= 0:
                frame = int(indices[probe])
                if float(t_s[start] - t_s[frame]) > PRE_MAX_S:
                    break
                if landed[frame]:
                    pre = frame
                    break
                probe -= 1
            if pre is not None:
                displacement = float(x[land] - x[pre]) / body_length
                if abs(displacement) > step_min_l:
                    events.append(
                        HandStepEvent(
                            frame_idx=int(clip.frame_idx[land]),
                            t_ms=int(round(float(clip.t_ms[land]))),
                            hand=hand,
                            displacement=displacement,
                        )
                    )
                    moving[start : land + 1] |= ok[start : land + 1]

        position = cursor + 1
        while position < indices.size and t_s[int(indices[position])] <= t_s[land]:
            position += 1

    return events, moving


def detect_hand_steps(
    clip: ClipKeypoints,
    *,
    lift_min_l: float = LIFT_MIN_L,
    step_min_l: float = STEP_MIN_L,
    min_duration_s: float = LIFT_MIN_S,
    max_duration_s: float = LIFT_MAX_S,
) -> HandStepDetection:
    """Find left/right hand steps and the per-frame hand-moving mask."""
    t_s = clip.t_seconds
    _, _, _, _, inverted = _inverted_mask(clip)
    body_length = estimate_clip_body_length(clip)
    moving = np.zeros(clip.frames, dtype=bool)
    events: list[HandStepEvent] = []
    if math.isfinite(body_length) and body_length > 0.0:
        for hand, joint_name in (
            (HAND_LEFT, "left_wrist"),
            (HAND_RIGHT, "right_wrist"),
        ):
            found, hand_moving = _detect_hand(
                clip,
                hand,
                joint_name,
                t_s,
                inverted,
                body_length,
                lift_min_l=lift_min_l,
                step_min_l=step_min_l,
                min_duration_s=min_duration_s,
                max_duration_s=max_duration_s,
            )
            events.extend(found)
            moving |= hand_moving
    events.sort(key=lambda event: (event.t_ms, event.frame_idx, event.hand))
    return HandStepDetection(events=events, hand_moving=moving, body_length=body_length)


def _mean_body_lean(clip: ClipKeypoints) -> float:
    wrist_x, wrist_y, ankle_x, ankle_y, inverted = _inverted_mask(clip)
    if not inverted.any():
        return 0.0
    dx = ankle_x[inverted] - wrist_x[inverted]
    up = wrist_y[inverted] - ankle_y[inverted]
    angles = np.degrees(np.arctan2(dx, up))
    return float(np.mean(angles))


def _alternating_events(events: Iterable[HandStepEvent]) -> list[HandStepEvent]:
    """Greedy alternating-hand subsequence after collapsing simultaneous steps."""
    separation_ms = MIN_STEP_SEPARATION_S * 1000.0
    collapsed: list[HandStepEvent] = []
    ordered = sorted(events, key=lambda item: (item.t_ms, item.frame_idx, item.hand))
    for event in ordered:
        if collapsed and event.t_ms - collapsed[-1].t_ms < separation_ms:
            if abs(event.displacement) > abs(collapsed[-1].displacement):
                collapsed[-1] = event
        else:
            collapsed.append(event)

    sequence: list[HandStepEvent] = []
    for event in collapsed:
        if not sequence or sequence[-1].hand != event.hand:
            sequence.append(event)
    return sequence


def classify_clip(
    clip: ClipKeypoints,
    detection: HandStepDetection,
    *,
    min_alternating_steps: int = MIN_ALTERNATING_STEPS,
    walk_path_min_l: float = WALK_PATH_MIN_L,
) -> ClipClassification:
    """Classify a clip as ``walk`` or ``hold`` from its detected hand steps."""
    alternating = _alternating_events(detection.events)
    net_travel = float(sum(event.displacement for event in alternating))
    path_travel = float(sum(abs(event.displacement) for event in alternating))
    label = (
        "walk"
        if len(alternating) >= min_alternating_steps and path_travel > walk_path_min_l
        else "hold"
    )
    return ClipClassification(
        label=label,
        step_count=len(detection.events),
        net_travel=net_travel,
        path_travel=path_travel,
        mean_body_lean=_mean_body_lean(clip),
    )


# --------------------------------------------------------------------------- #
# Validation against the catalogue
# --------------------------------------------------------------------------- #


def _as_bool(value: object) -> bool:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return bool(value)


def load_hold_shape_labels(
    labels_path: str | pathlib.Path,
) -> dict[str, str]:
    """Load unambiguous clip-level walk/line labels from ``hold_shapes.csv``.

    Multiple hold rows for one clip are aggregated.  A clip is positive when it
    has at least one ``walk`` hold and no ``line`` hold, and negative when it
    has at least one ``line`` hold and no ``walk`` hold.  Clips with both, or
    with neither, are excluded.
    """
    path = pathlib.Path(labels_path)
    table = pd.read_csv(path)
    if "clip_id" not in table.columns or "shape" not in table.columns:
        raise ValueError(f"{path}: labels need clip_id and shape columns")
    shapes_by_clip: dict[str, set[str]] = {}
    for clip_id, shape in table[["clip_id", "shape"]].itertuples(index=False, name=None):
        if pd.isna(clip_id) or pd.isna(shape):
            continue
        normalized_clip = str(clip_id).strip()
        normalized_shape = str(shape).strip().lower()
        if not normalized_clip or not normalized_shape:
            continue
        shapes_by_clip.setdefault(normalized_clip, set()).add(normalized_shape)

    labels: dict[str, str] = {}
    for clip_id, shapes in shapes_by_clip.items():
        has_walk = "walk" in shapes
        has_line = "line" in shapes
        if has_walk != has_line:
            labels[clip_id] = "walk" if has_walk else "line"
    return labels


def _evaluate_clip_row(
    base: pathlib.Path,
    clip_id: str,
    skill: str,
    good_clip: bool,
) -> EvaluationRow:
    path = keypoints_path(clip_id, base)
    if not path.exists():
        return EvaluationRow(
            clip_id=clip_id,
            skill=skill,
            good_clip=good_clip,
            label="skipped",
            step_count=0,
            net_travel=math.nan,
            path_travel=math.nan,
            mean_body_lean=math.nan,
            body_length=math.nan,
            event_count=0,
            note="missing keypoints",
        )
    try:
        clip = load_keypoints(clip_id, base)
        detection = detect_hand_steps(clip)
        classification = classify_clip(clip, detection)
    except Exception as error:  # noqa: BLE001 - one bad clip should not stop a report
        return EvaluationRow(
            clip_id=clip_id,
            skill=skill,
            good_clip=good_clip,
            label="skipped",
            step_count=0,
            net_travel=math.nan,
            path_travel=math.nan,
            mean_body_lean=math.nan,
            body_length=math.nan,
            event_count=0,
            note=f"error: {error}",
        )
    note = ""
    if not math.isfinite(detection.body_length) or detection.body_length <= 0.0:
        note = "body length unavailable"
    return EvaluationRow(
        clip_id=clip_id,
        skill=skill,
        good_clip=good_clip,
        label=classification.label,
        step_count=classification.step_count,
        net_travel=classification.net_travel,
        path_travel=classification.path_travel,
        mean_body_lean=classification.mean_body_lean,
        body_length=detection.body_length,
        event_count=len(detection.events),
        note=note,
    )


def evaluate_catalogue(
    data_dir: str | pathlib.Path | None = None,
    *,
    catalogue_path: str | pathlib.Path | None = None,
) -> list[EvaluationRow]:
    """Run the detector on every walk/line catalogue clip with keypoints."""
    base = paths.data_dir() if data_dir is None else pathlib.Path(data_dir)
    catalogue = (
        base / "catalogue.csv"
        if catalogue_path is None
        else pathlib.Path(catalogue_path)
    )
    table = pd.read_csv(catalogue)
    if "skill" not in table.columns or "clip_id" not in table.columns:
        raise ValueError(f"{catalogue}: catalogue needs clip_id and skill columns")
    rows: list[EvaluationRow] = []
    for record in table.to_dict("records"):
        skill = str(record.get("skill", "")).strip().lower()
        if skill not in {"walk", "line"}:
            continue
        clip_id = str(record["clip_id"])
        good_clip = _as_bool(record.get("good_clip"))
        rows.append(_evaluate_clip_row(base, clip_id, skill, good_clip))
    return rows


def evaluate_hold_shapes(
    data_dir: str | pathlib.Path | None = None,
    *,
    labels_path: str | pathlib.Path | None = None,
) -> list[EvaluationRow]:
    """Evaluate clip-level walk/line labels derived from ``hold_shapes.csv``."""
    base = paths.data_dir() if data_dir is None else pathlib.Path(data_dir)
    path = (
        base / "labels" / "hold_shapes.csv"
        if labels_path is None
        else pathlib.Path(labels_path)
    )
    labels = load_hold_shape_labels(path)
    return [
        _evaluate_clip_row(base, clip_id, skill, False)
        for clip_id, skill in labels.items()
    ]


def summarize(
    rows: Sequence[EvaluationRow],
    *,
    predicate: Callable[[EvaluationRow], bool] | None = None,
) -> Metrics:
    """Build binary confusion counts for walk-positive vs line-negative rows."""
    tp = fp = tn = fn = 0
    for row in rows:
        if row.label not in {"walk", "hold"}:
            continue
        if predicate is not None and not predicate(row):
            continue
        if row.skill == "walk":
            if row.label == "walk":
                tp += 1
            else:
                fn += 1
        elif row.skill == "line":
            if row.label == "walk":
                fp += 1
            else:
                tn += 1
    return Metrics(
        true_positive=tp,
        false_positive=fp,
        true_negative=tn,
        false_negative=fn,
    )


def _format_float(value: float, digits: int = 3) -> str:
    if not math.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def write_report(
    rows: Sequence[EvaluationRow],
    report_path: str | pathlib.Path,
    *,
    data_dir: str | pathlib.Path | None = None,
    hold_shape_rows: Sequence[EvaluationRow] | None = None,
) -> pathlib.Path:
    """Write the markdown validation report and return its path."""
    path = pathlib.Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    overall = summarize(rows)
    line_good = summarize(rows, predicate=lambda row: row.skill == "line" and row.good_clip)
    skipped = [row for row in rows if row.label == "skipped"]
    detected_walk = [row for row in rows if row.skill == "walk" and row.label == "walk"]
    missed_walk = [row for row in rows if row.skill == "walk" and row.label == "hold"]
    false_positives = [
        row for row in rows if row.skill == "line" and row.label == "walk"
    ]

    lines: list[str] = []
    lines.append("# Hand-step validation")
    lines.append("")
    lines.append("## Method")
    lines.append("")
    if data_dir is not None:
        lines.append(f"- Data directory: `{data_dir}`")
    lines.append(
        "- Positive label: `catalogue.csv` `skill == \"walk\"`; "
        "negative label: `skill == \"line\"`."
    )
    lines.append("- Keypoint source: `keypoints/mediapipe_athlete/best/<clip_id>.parquet`.")
    lines.append(
        "- Frames with `trainer_contact=True`, `detected=False`, or missing coordinates "
        "are skipped; lift-to-landing episodes can bridge gaps in valid frames."
    )
    lines.append(
        "- Secondary labels: `labels/hold_shapes.csv`, aggregated per clip "
        "(`shape == \"walk\"` positive, `shape == \"line\"` negative)."
    )
    lines.append("")
    lines.append("### Detector parameters")
    lines.append("")
    lines.append("| Parameter | Value | Meaning |")
    lines.append("| --- | --- | --- |")
    lines.append(
        f"| `LIFT_WINDOW_S` | {LIFT_WINDOW_S} | rolling floor-baseline half-window (s) |"
    )
    lines.append(
        f"| `FLOOR_PERCENTILE` | {FLOOR_PERCENTILE} | wrist `y` percentile treated as planted |"
    )
    lines.append(
        f"| `LIFT_MIN_L` | {LIFT_MIN_L} | minimum vertical lift, in body lengths `L` |"
    )
    lines.append(
        f"| `STEP_MIN_L` | {STEP_MIN_L} | minimum horizontal landing displacement, in `L` |"
    )
    lines.append(
        f"| `LIFT_MIN_S` / `LIFT_MAX_S` | {LIFT_MIN_S} / {LIFT_MAX_S} | "
        "accepted lift-to-landing duration (s) |"
    )
    lines.append(
        f"| `LANDING_RATIO` | {LANDING_RATIO} | fraction of lift threshold counted as landed |"
    )
    lines.append(
        f"| `PRE_MAX_S` | {PRE_MAX_S} | maximum lookback for the pre-lift planted frame (s) |"
    )
    lines.append(
        f"| `MIN_STEP_SEPARATION_S` | {MIN_STEP_SEPARATION_S} | "
        "window for collapsing near-simultaneous steps (s) |"
    )
    lines.append(
        f"| `WALK_PATH_MIN_L` | {WALK_PATH_MIN_L} | "
        "required total absolute alternating-step travel (`sum(|step|)`, in `L`) |"
    )
    lines.append(
        f"| `MIN_ALTERNATING_STEPS` | {MIN_ALTERNATING_STEPS} | "
        "minimum alternating-hand steps for `walk` |"
    )
    lines.append("")
    lines.append(
        f"Classification: `walk` if at least {MIN_ALTERNATING_STEPS} alternating-hand steps "
        f"remain after collapsing steps within {MIN_STEP_SEPARATION_S} s and total absolute "
        f"step-path travel is greater than {WALK_PATH_MIN_L} body lengths; otherwise `hold`."
    )
    lines.append("")
    lines.append("## Overall precision/recall (catalogue walk vs line)")
    lines.append("")
    lines.append(f"- Evaluated clips: {overall.evaluated}")
    lines.append(f"- Skipped clips: {len(skipped)}")
    lines.append(f"- True positives: {overall.true_positive}")
    lines.append(f"- False positives: {overall.false_positive}")
    lines.append(f"- True negatives: {overall.true_negative}")
    lines.append(f"- False negatives: {overall.false_negative}")
    lines.append(
        f"- Precision: {overall.precision:.3f} "
        f"({overall.true_positive}/{overall.true_positive + overall.false_positive})"
    )
    lines.append(
        f"- Recall: {overall.recall:.3f} "
        f"({overall.true_positive}/{overall.true_positive + overall.false_negative})"
    )
    lines.append(f"- F1: {overall.f1:.3f}")
    lines.append("")
    lines.append("## Line clips with `good_clip == 1`")
    lines.append("")
    lines.append(f"- Evaluated clips: {line_good.evaluated}")
    lines.append(f"- False positives: {line_good.false_positive}")
    lines.append(f"- True negatives: {line_good.true_negative}")
    lines.append(f"- Specificity: {line_good.true_negative}/{line_good.evaluated}")
    lines.append("")
    lines.append("## Secondary evaluation: hold shapes (`walk` vs `line`)")
    lines.append("")
    if hold_shape_rows is None:
        lines.append(
            "Hold-shape labels were not available (`labels/hold_shapes.csv`); "
            "secondary evaluation skipped."
        )
        lines.append("")
    else:
        shape_metrics = summarize(hold_shape_rows)
        shape_skipped = [row for row in hold_shape_rows if row.label == "skipped"]
        shape_false_positives = [
            row
            for row in hold_shape_rows
            if row.skill == "line" and row.label == "walk"
        ]
        lines.append(
            "Clip-level labels from `labels/hold_shapes.csv`: positive if any hold has "
            "`shape == \"walk\"`, negative if any hold has `shape == \"line\"`; clips with "
            "both are excluded."
        )
        lines.append("")
        lines.append(f"- Evaluated clips: {shape_metrics.evaluated}")
        lines.append(f"- Skipped clips: {len(shape_skipped)}")
        lines.append(f"- True positives: {shape_metrics.true_positive}")
        lines.append(f"- False positives: {shape_metrics.false_positive}")
        lines.append(f"- True negatives: {shape_metrics.true_negative}")
        lines.append(f"- False negatives: {shape_metrics.false_negative}")
        lines.append(
            f"- Precision: {shape_metrics.precision:.3f} "
            f"({shape_metrics.true_positive}/"
            f"{shape_metrics.true_positive + shape_metrics.false_positive})"
        )
        lines.append(
            f"- Recall: {shape_metrics.recall:.3f} "
            f"({shape_metrics.true_positive}/"
            f"{shape_metrics.true_positive + shape_metrics.false_negative})"
        )
        lines.append(f"- F1: {shape_metrics.f1:.3f}")
        lines.append("")
        if shape_false_positives:
            lines.append(
                "| clip_id | events | step_count | net_travel (L) | "
                "path_travel (L) | mean_body_lean (deg) |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for row in shape_false_positives:
                lines.append(
                    f"| {row.clip_id} | {row.event_count} | {row.step_count} | "
                    f"{_format_float(row.net_travel)} | {_format_float(row.path_travel)} | "
                    f"{_format_float(row.mean_body_lean)} |"
                )
            lines.append("")
        if shape_skipped:
            lines.append(
                "Skipped hold-shape clips: "
                + ", ".join(f"`{row.clip_id}` ({row.note})" for row in shape_skipped)
            )
            lines.append("")
    lines.append("## Detected walk clips")
    lines.append("")
    if detected_walk:
        lines.append(
            "| clip_id | events | step_count | net_travel (L) | path_travel (L) | "
            "mean_body_lean (deg) | label |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for row in detected_walk:
            lines.append(
                f"| {row.clip_id} | {row.event_count} | {row.step_count} | "
                f"{_format_float(row.net_travel)} | {_format_float(row.path_travel)} | "
                f"{_format_float(row.mean_body_lean)} | {row.label} |"
            )
    else:
        lines.append("No walk clips were classified as `walk`.")
    lines.append("")
    lines.append("## Missed walk clips")
    lines.append("")
    if missed_walk:
        lines.append(
            "| clip_id | events | step_count | net_travel (L) | path_travel (L) | "
            "mean_body_lean (deg) | note |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for row in missed_walk:
            lines.append(
                f"| {row.clip_id} | {row.event_count} | {row.step_count} | "
                f"{_format_float(row.net_travel)} | {_format_float(row.path_travel)} | "
                f"{_format_float(row.mean_body_lean)} | {row.note} |"
            )
    else:
        lines.append("No walk clips were missed.")
    lines.append("")
    lines.append("## False positives on line clips")
    lines.append("")
    if false_positives:
        lines.append(
            "| clip_id | good_clip | events | step_count | net_travel (L) | "
            "path_travel (L) | mean_body_lean (deg) |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for row in false_positives:
            lines.append(
                f"| {row.clip_id} | {row.good_clip} | {row.event_count} | "
                f"{row.step_count} | {_format_float(row.net_travel)} | "
                f"{_format_float(row.path_travel)} | "
                f"{_format_float(row.mean_body_lean)} |"
            )
    else:
        lines.append("No line clips were classified as `walk`.")
    lines.append("")
    if skipped:
        lines.append("## Skipped clips")
        lines.append("")
        lines.append("| clip_id | skill | note |")
        lines.append("| --- | --- | --- |")
        for row in skipped:
            lines.append(f"| {row.clip_id} | {row.skill} | {row.note} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_arg_parser() -> argparse.ArgumentParser:
    """Argument parser for the hand-step validation CLI."""
    parser = argparse.ArgumentParser(
        description="Validate hand-step detection against catalogue walk/line clips."
    )
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=None,
        help="Derived-data directory (default: $HANDSTAND_DATA or workspace data).",
    )
    parser.add_argument(
        "--catalogue",
        type=pathlib.Path,
        default=None,
        help="Catalogue CSV (default: <data-dir>/catalogue.csv).",
    )
    parser.add_argument(
        "--hold-shapes",
        type=pathlib.Path,
        default=None,
        help="Hold-shape labels CSV (default: <data-dir>/labels/hold_shapes.csv).",
    )
    parser.add_argument(
        "--report",
        type=pathlib.Path,
        default=None,
        help="Output markdown path (default: <data-dir>/reports/hand_steps_validation.md).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print the summary to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the validation report CLI and return an exit code."""
    args = build_arg_parser().parse_args(argv)
    data_dir = args.data_dir if args.data_dir is not None else paths.data_dir()
    catalogue = (
        args.catalogue
        if args.catalogue is not None
        else data_dir / "catalogue.csv"
    )
    report = (
        args.report
        if args.report is not None
        else data_dir / DEFAULT_REPORT_RELATIVE
    )
    rows = evaluate_catalogue(data_dir, catalogue_path=catalogue)
    hold_shape_rows: list[EvaluationRow] | None = None
    if args.hold_shapes is not None:
        hold_shape_rows = evaluate_hold_shapes(
            data_dir, labels_path=args.hold_shapes
        )
    else:
        default_hold_shapes = data_dir / "labels" / "hold_shapes.csv"
        if default_hold_shapes.exists():
            hold_shape_rows = evaluate_hold_shapes(
                data_dir, labels_path=default_hold_shapes
            )
    written = write_report(
        rows,
        report,
        data_dir=data_dir,
        hold_shape_rows=hold_shape_rows,
    )
    metrics = summarize(rows)
    if not args.quiet:
        print(
            f"evaluated={metrics.evaluated} precision={metrics.precision:.3f} "
            f"recall={metrics.recall:.3f} tp={metrics.true_positive} "
            f"fp={metrics.false_positive} fn={metrics.false_negative} "
            f"tn={metrics.true_negative}"
        )
        print(f"report={written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
