"""Wall-support detection from athlete keypoints and hold phases.

A wall-supported handstand is held with the feet or body against a wall, so the
feet are steadier horizontally, the body leans toward the wall with a consistent
side, and the foot line does not swing. The detector reads the athlete's
MediaPipe keypoints, keeps only phase ``hold`` frames not marked
``trainer_contact`` with finite, visible joints, and normalises every distance
by the clip's body length from the processed sidecar.

The score is a hand-set, interpretable feature heuristic rather than a trained
classifier: each cue is a ramp from a full-credit value to a zero-credit value,
and the confidence is the weighted sum scaled by how many usable hold frames
there were. The command line evaluates the detector against ``catalogue.csv``
and writes ``reports/wall_validation.md``.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import math
import pathlib
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from handstand import phases, postprocess
from handstand import trainer_report as tr
from handstand.paths import data_dir

__all__ = [
    "ANKLE_SPEED_FULL",
    "ANKLE_SPEED_ZERO",
    "ANKLE_X_STD_FULL",
    "ANKLE_X_STD_ZERO",
    "CATALOGUE_FILENAME",
    "DEFAULT_ROTATE",
    "DEFAULT_SOURCE",
    "DISPLAY_DIGITS",
    "FOOT_ANGLE_STD_FULL",
    "FOOT_ANGLE_STD_ZERO",
    "HEEL_X_STD_FULL",
    "HEEL_X_STD_ZERO",
    "LEAN_CONSISTENCY_FULL",
    "LEAN_CONSISTENCY_LOW",
    "LEAN_CONSISTENCY_MAX",
    "LEAN_MAG_FULL",
    "LEAN_MAG_LOW",
    "MIN_HOLD_FRAMES",
    "MIN_VISIBILITY",
    "RELIABILITY_FRAMES",
    "SKILL_COLUMN",
    "VALIDATION_MARKDOWN_FILENAME",
    "VERTICAL_STD_FULL",
    "VERTICAL_STD_ZERO",
    "WALL_CONFIDENCE_THRESHOLD",
    "WALL_KEYWORD",
    "WEIGHT_FOOT",
    "WEIGHT_HORIZONTAL",
    "WEIGHT_LEAN",
    "WEIGHT_VERTICAL",
    "CatalogueEntry",
    "ClipValidation",
    "Comparison",
    "Confusion",
    "Detection",
    "HoldFeatures",
    "build_arg_parser",
    "compare",
    "confusion",
    "detect_clip",
    "detect_table",
    "false_negatives",
    "false_positives",
    "has_wall_note",
    "is_evaluable",
    "keypoints_path",
    "main",
    "phases_path",
    "processed_sidecar_path",
    "read_catalogue",
    "render_report",
]

#: Report written by the CLI, under ``<data>/reports/``.
VALIDATION_MARKDOWN_FILENAME = "wall_validation.md"
#: Catalogue field that marks a wall-supported clip (case-insensitive).
WALL_KEYWORD = "wall"
#: Catalogue filename, shared with the rest of the pipeline.
CATALOGUE_FILENAME = tr.CATALOGUE_FILENAME
#: Catalogue column holding the handstand skill; only ``line`` freestanding clips
#: are negatives.
SKILL_COLUMN = "skill"

DEFAULT_SOURCE = postprocess.DEFAULT_SOURCE
DEFAULT_ROTATE = postprocess.DEFAULT_ROTATE
MIN_VISIBILITY = postprocess.MIN_VISIBILITY

#: A hold needs at least this many usable frames to be scored at all.
MIN_HOLD_FRAMES = 5
#: Number of usable hold frames at which the confidence is fully reliable.
RELIABILITY_FRAMES = 10

#: Feature ramps: coordinates are in body lengths (``L``), angles in degrees.
ANKLE_X_STD_FULL = 0.012
ANKLE_X_STD_ZERO = 0.060
HEEL_X_STD_FULL = 0.012
HEEL_X_STD_ZERO = 0.060
ANKLE_SPEED_FULL = 0.030
ANKLE_SPEED_ZERO = 0.30
VERTICAL_STD_FULL = 0.012
VERTICAL_STD_ZERO = 0.060
LEAN_MAG_LOW = 0.0
LEAN_MAG_FULL = 0.10
LEAN_CONSISTENCY_LOW = 1.0
LEAN_CONSISTENCY_FULL = 3.0
LEAN_CONSISTENCY_MAX = 100.0
FOOT_ANGLE_STD_FULL = 7.0
FOOT_ANGLE_STD_ZERO = 25.0

#: Weights of the horizontal, vertical, lean and foot cues (sum to one).
WEIGHT_HORIZONTAL = 0.35
WEIGHT_VERTICAL = 0.25
WEIGHT_LEAN = 0.20
WEIGHT_FOOT = 0.20

#: Clip confidence at or above which a wall-supported hold is predicted.
WALL_CONFIDENCE_THRESHOLD = 0.80
#: Decimal places used when rendering metrics and confidences.
DISPLAY_DIGITS = 3


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #


def keypoints_path(
    data: str | pathlib.Path,
    clip_id: str,
    *,
    source: str = DEFAULT_SOURCE,
    rotate: str = DEFAULT_ROTATE,
) -> pathlib.Path:
    """Path of a clip's raw athlete keypoints parquet."""
    root = pathlib.Path(data)
    return root / postprocess.clip_table(clip_id, rotate, source)


def processed_sidecar_path(
    data: str | pathlib.Path,
    clip_id: str,
    *,
    source: str = DEFAULT_SOURCE,
) -> pathlib.Path:
    """Path of the processed sidecar that carries ``body_length_px``."""
    return postprocess.output_dir(data, source) / f"{clip_id}.json"


def phases_path(
    data: str | pathlib.Path,
    clip_id: str,
    *,
    source: str = DEFAULT_SOURCE,
) -> pathlib.Path:
    """Path of a clip's phases parquet."""
    return phases.output_dir(data, source) / f"{clip_id}.parquet"


# --------------------------------------------------------------------------- #
# Feature extraction and scoring
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class HoldFeatures:
    """Interpretable features and score for one usable hold segment."""

    hold_id: int
    frames: int
    duration_s: float
    ankle_x_std: float
    heel_x_std: float
    sway: float
    ankle_speed: float
    vertical_std: float
    foot_angle_std: float
    lean: float
    lean_consistency: float
    foot_frames: int
    confidence: float


@dataclasses.dataclass(frozen=True)
class Detection:
    """One clip's wall-support decision, confidence, evidence and usable holds."""

    clip_id: str
    wall_support: bool
    confidence: float
    evidence: dict[str, object]
    holds: tuple[HoldFeatures, ...] = ()


def _ramp_down(value: float, full: float, zero: float) -> float:
    """1 at or below ``full``, 0 at or above ``zero``, linear between."""
    if not math.isfinite(value):
        return 0.0
    if value <= full:
        return 1.0
    if value >= zero:
        return 0.0
    return (zero - value) / (zero - full)


def _ramp_up(value: float, low: float, full: float) -> float:
    """0 at or below ``low``, 1 at or above ``full``, linear between."""
    if not math.isfinite(value):
        return 0.0
    if value <= low:
        return 0.0
    if value >= full:
        return 1.0
    return (value - low) / (full - low)


def _clamp01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def _joint_midpoint(
    keypoints: postprocess.ClipKeypoints,
    names: Sequence[str],
    joint_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean x/y over the valid sides of one joint pair, NaN when neither side is."""
    frames = keypoints.frames
    total_x = np.zeros(frames, dtype=np.float64)
    total_y = np.zeros(frames, dtype=np.float64)
    count = np.zeros(frames, dtype=np.int64)
    for name in names:
        column = postprocess.joint_columns(keypoints.joints, name)
        if column < 0:
            continue
        mask = joint_valid[:, column]
        total_x[mask] += keypoints.x[mask, column]
        total_y[mask] += keypoints.y[mask, column]
        count[mask] += 1
    ok = count > 0
    mid_x = np.full(frames, np.nan, dtype=np.float64)
    mid_y = np.full(frames, np.nan, dtype=np.float64)
    mid_x[ok] = total_x[ok] / count[ok]
    mid_y[ok] = total_y[ok] / count[ok]
    return mid_x, mid_y


def _score_hold(
    hold_id: int,
    frames: int,
    duration_s: float,
    ankle_x_std: float,
    heel_x_std: float,
    sway: float,
    ankle_speed: float,
    vertical_std: float,
    foot_angle_std: float,
    lean: float,
    lean_consistency: float,
    foot_frames: int,
) -> HoldFeatures:
    """Combine normalised hold features into a reliability-scaled confidence."""
    ankle_still = _ramp_down(ankle_x_std, ANKLE_X_STD_FULL, ANKLE_X_STD_ZERO)
    heel_still = _ramp_down(heel_x_std, HEEL_X_STD_FULL, HEEL_X_STD_ZERO)
    speed_still = _ramp_down(ankle_speed, ANKLE_SPEED_FULL, ANKLE_SPEED_ZERO)
    horizontal = 0.5 * ankle_still + 0.3 * heel_still + 0.2 * speed_still
    vertical = _ramp_down(vertical_std, VERTICAL_STD_FULL, VERTICAL_STD_ZERO)
    lean_cue = _ramp_up(abs(lean), LEAN_MAG_LOW, LEAN_MAG_FULL) * _ramp_up(
        lean_consistency, LEAN_CONSISTENCY_LOW, LEAN_CONSISTENCY_FULL
    )
    foot_cue = (
        _ramp_down(foot_angle_std, FOOT_ANGLE_STD_FULL, FOOT_ANGLE_STD_ZERO)
        if foot_frames >= 2
        else 0.0
    )
    raw_score = (
        WEIGHT_HORIZONTAL * horizontal
        + WEIGHT_VERTICAL * vertical
        + WEIGHT_LEAN * lean_cue
        + WEIGHT_FOOT * foot_cue
    )
    reliability = _clamp01(frames / RELIABILITY_FRAMES)
    confidence = _clamp01(raw_score * reliability)
    return HoldFeatures(
        hold_id=hold_id,
        frames=frames,
        duration_s=duration_s,
        ankle_x_std=ankle_x_std,
        heel_x_std=heel_x_std,
        sway=sway,
        ankle_speed=ankle_speed,
        vertical_std=vertical_std,
        foot_angle_std=foot_angle_std,
        lean=lean,
        lean_consistency=lean_consistency,
        foot_frames=foot_frames,
        confidence=confidence,
    )


def _extract_holds(
    keypoints: postprocess.ClipKeypoints,
    phase_table: pd.DataFrame,
    body_length_px: float,
) -> tuple[tuple[HoldFeatures, ...], int]:
    """Extract usable holds from gated keypoints, and the total hold count."""
    required = ("frame_idx", "t_ms", "phase", "hold_id")
    missing = [column for column in required if column not in phase_table.columns]
    if missing:
        raise ValueError(f"phases table is missing column(s) {missing}")
    if not math.isfinite(body_length_px) or body_length_px <= 0.0:
        raise ValueError(f"body length must be positive and finite, got {body_length_px!r}")
    if keypoints.frames == 0 or phase_table.empty:
        return (), 0

    frame_valid = np.asarray(keypoints.detected, dtype=bool) & ~np.asarray(
        keypoints.trainer_contact, dtype=bool
    )
    joint_valid = postprocess.gated_valid(
        keypoints.x, keypoints.y, keypoints.visibility, frame_valid, min_visibility=MIN_VISIBILITY
    )
    ankle_x, ankle_y = _joint_midpoint(
        keypoints, ("left_ankle", "right_ankle"), joint_valid
    )
    heel_x, heel_y = _joint_midpoint(keypoints, ("left_heel", "right_heel"), joint_valid)
    foot_x, foot_y = _joint_midpoint(
        keypoints, ("left_foot_index", "right_foot_index"), joint_valid
    )
    wrist_x, wrist_y = _joint_midpoint(
        keypoints, ("left_wrist", "right_wrist"), joint_valid
    )

    phase_values = [
        str(value).strip().casefold() if value is not None else ""
        for value in phase_table["phase"].tolist()
    ]
    phase_array = np.asarray(phase_values, dtype=object)
    frame_values = pd.to_numeric(phase_table["frame_idx"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    time_values = pd.to_numeric(phase_table["t_ms"], errors="coerce").to_numpy(dtype=np.float64)
    id_values = pd.to_numeric(phase_table["hold_id"], errors="coerce").to_numpy(dtype=np.float64)
    frames_finite = np.isfinite(frame_values) & (frame_values == np.floor(frame_values))
    ids_valid = (
        np.isfinite(id_values) & (id_values >= 0.0) & (id_values == np.floor(id_values))
    )
    hold_rows = np.flatnonzero(
        (phase_array == "hold") & frames_finite & ids_valid & np.isfinite(time_values)
    )
    if hold_rows.size == 0:
        return (), 0
    hold_frame_ids = frame_values[hold_rows].astype(np.int64)
    hold_ids = id_values[hold_rows].astype(np.int64)
    total_holds = len({int(value) for value in hold_ids})

    frame_to_row = {int(frame): row for row, frame in enumerate(keypoints.frame_idx.tolist())}
    mapped = np.fromiter(
        (frame_to_row.get(int(frame), -1) for frame in hold_frame_ids),
        dtype=np.int64,
        count=hold_frame_ids.size,
    )
    mapped_valid = mapped >= 0
    length = float(body_length_px)
    holds: list[HoldFeatures] = []
    for hold_id in sorted({int(value) for value in hold_ids[mapped_valid]}):
        positions = np.flatnonzero(mapped_valid & (hold_ids == hold_id))
        selected_kp = mapped[positions]
        selected_times = time_values[hold_rows[positions]]
        finite_base = (
            np.isfinite(ankle_x[selected_kp])
            & np.isfinite(ankle_y[selected_kp])
            & np.isfinite(heel_x[selected_kp])
            & np.isfinite(heel_y[selected_kp])
            & np.isfinite(wrist_x[selected_kp])
            & np.isfinite(wrist_y[selected_kp])
            & np.isfinite(selected_times)
        )
        if int(finite_base.sum()) < MIN_HOLD_FRAMES:
            continue
        kp_indices = selected_kp[finite_base]
        times = selected_times[finite_base]
        order = np.argsort(times, kind="stable")
        kp_indices = kp_indices[order]
        times = times[order]
        frame_count = int(kp_indices.size)
        duration_s = max(0.0, (float(times[-1]) - float(times[0])) / 1000.0)

        normalized_ankle_x = ankle_x[kp_indices] / length
        normalized_ankle_y = ankle_y[kp_indices] / length
        normalized_heel_x = heel_x[kp_indices] / length
        normalized_wrist_x = wrist_x[kp_indices] / length
        ankle_x_std = float(np.std(normalized_ankle_x))
        heel_x_std = float(np.std(normalized_heel_x))
        sway = float(np.max(normalized_ankle_x) - np.min(normalized_ankle_x))
        vertical_std = float(np.std(normalized_ankle_y))
        deltas = np.diff(times) / 1000.0
        positive = deltas > 0.0
        if bool(positive.any()):
            ankle_speed = float(
                np.mean(np.abs(np.diff(normalized_ankle_x))[positive] / deltas[positive])
            )
        else:
            ankle_speed = 0.0

        foot_ok = (
            np.isfinite(foot_x[kp_indices])
            & np.isfinite(foot_y[kp_indices])
            & np.isfinite(heel_x[kp_indices])
            & np.isfinite(heel_y[kp_indices])
        )
        foot_frames = int(foot_ok.sum())
        if foot_frames >= 2:
            foot_dx = (foot_x[kp_indices][foot_ok] - heel_x[kp_indices][foot_ok]) / length
            foot_dy = (foot_y[kp_indices][foot_ok] - heel_y[kp_indices][foot_ok]) / length
            angles = np.degrees(np.arctan2(foot_dx, -foot_dy))
            foot_angle_std = float(np.std(angles))
        else:
            foot_angle_std = 0.0

        lean_values = normalized_ankle_x - normalized_wrist_x
        lean = float(np.mean(lean_values))
        lean_std = float(np.std(lean_values))
        if lean_std <= 1e-12:
            lean_consistency = LEAN_CONSISTENCY_MAX if abs(lean) > 0.0 else 0.0
        else:
            lean_consistency = min(abs(lean) / lean_std, LEAN_CONSISTENCY_MAX)

        holds.append(
            _score_hold(
                hold_id=hold_id,
                frames=frame_count,
                duration_s=duration_s,
                ankle_x_std=ankle_x_std,
                heel_x_std=heel_x_std,
                sway=sway,
                ankle_speed=ankle_speed,
                vertical_std=vertical_std,
                foot_angle_std=foot_angle_std,
                lean=lean,
                lean_consistency=lean_consistency,
                foot_frames=foot_frames,
            )
        )
    return tuple(holds), total_holds


def _evidence(hold: HoldFeatures | None, total_holds: int, used_holds: int) -> dict[str, object]:
    """Flat, finite, JSON-serialisable evidence for the clip's chosen hold."""
    if hold is None:
        return {
            "hold_id": -1,
            "hold_frames": 0,
            "duration_s": 0.0,
            "foot_frames": 0,
            "ankle_x_std": 0.0,
            "heel_x_std": 0.0,
            "sway": 0.0,
            "ankle_speed": 0.0,
            "vertical_std": 0.0,
            "foot_angle_std": 0.0,
            "lean": 0.0,
            "lean_consistency": 0.0,
            "holds": total_holds,
            "holds_used": used_holds,
            "usable": False,
        }
    return {
        "hold_id": hold.hold_id,
        "hold_frames": hold.frames,
        "duration_s": hold.duration_s,
        "foot_frames": hold.foot_frames,
        "ankle_x_std": hold.ankle_x_std,
        "heel_x_std": hold.heel_x_std,
        "sway": hold.sway,
        "ankle_speed": hold.ankle_speed,
        "vertical_std": hold.vertical_std,
        "foot_angle_std": hold.foot_angle_std,
        "lean": hold.lean,
        "lean_consistency": hold.lean_consistency,
        "holds": total_holds,
        "holds_used": used_holds,
        "usable": True,
    }


def detect_table(
    keypoints: postprocess.ClipKeypoints,
    phase_table: pd.DataFrame,
    body_length_px: float,
    clip_id: str,
) -> Detection:
    """Detect wall support from loaded keypoints, phases and body length.

    The clip is scored by its best usable hold (highest confidence), because a
    wall-supported handstand need only have one sustained hold against the wall.
    A clip with no hold of at least :data:`MIN_HOLD_FRAMES` usable frames is a
    negative with zero confidence and ``usable: false`` in its evidence.
    """
    holds, total_holds = _extract_holds(keypoints, phase_table, body_length_px)
    if not holds:
        return Detection(
            clip_id=clip_id,
            wall_support=False,
            confidence=0.0,
            evidence=_evidence(None, total_holds, 0),
            holds=(),
        )
    best = max(holds, key=lambda hold: hold.confidence)
    confidence = _clamp01(best.confidence)
    return Detection(
        clip_id=clip_id,
        wall_support=confidence >= WALL_CONFIDENCE_THRESHOLD,
        confidence=confidence,
        evidence=_evidence(best, total_holds, len(holds)),
        holds=holds,
    )


def detect_clip(
    clip_id: str,
    data: str | pathlib.Path,
    *,
    source: str = DEFAULT_SOURCE,
    rotate: str = DEFAULT_ROTATE,
) -> Detection:
    """Read one clip's files and detect wall support.

    Missing keypoints, phases or a usable body length raise rather than silently
    producing a negative, so validation can list the clip as unevaluated.
    """
    keypoints_file = keypoints_path(data, clip_id, source=source, rotate=rotate)
    if not keypoints_file.is_file():
        raise FileNotFoundError(
            f"no athlete keypoints for {clip_id} at {keypoints_file}; "
            "generate them with: cd pipeline && uv run python -m handstand.athlete --rotate best"
        )
    phases_file = phases_path(data, clip_id, source=source)
    if not phases_file.is_file():
        raise FileNotFoundError(
            f"no phases for {clip_id} at {phases_file}; "
            "generate them with: cd pipeline && uv run python -m handstand.phases --all"
        )
    sidecar_file = processed_sidecar_path(data, clip_id, source=source)
    if not sidecar_file.is_file():
        raise FileNotFoundError(
            f"no processed sidecar for {clip_id} at {sidecar_file}; "
            "generate it with: cd pipeline && uv run python -m handstand.postprocess"
        )
    keypoints = postprocess.read_clip(keypoints_file)
    phase_table = phases.read_clip_phases(phases_file)
    body_length, reason = phases.read_body_length(sidecar_file)
    if not math.isfinite(body_length) or body_length <= 0.0:
        raise ValueError(f"{clip_id}: {reason or 'no usable body length'}")
    return detect_table(keypoints, phase_table, body_length, clip_id)


# --------------------------------------------------------------------------- #
# Catalogue and validation
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class CatalogueEntry:
    """The catalogue fields wall validation reads, including ``skill``."""

    clip_id: str
    filename: str = ""
    notes: str = ""
    skill: str = ""


def read_catalogue(path: str | pathlib.Path) -> list[CatalogueEntry]:
    """Read the catalogue in file order, keeping ``skill`` and skipping empty ids."""
    catalogue = pathlib.Path(path)
    if not catalogue.is_file():
        raise FileNotFoundError(
            f"no catalogue at {catalogue}; build it first with:\n"
            "  cd pipeline && uv run python -m handstand.catalogue"
        )
    entries: list[CatalogueEntry] = []
    with catalogue.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            clip_id = (row.get("clip_id") or "").strip()
            if not clip_id:
                continue
            entries.append(
                CatalogueEntry(
                    clip_id=clip_id,
                    filename=(row.get("filename") or "").strip(),
                    notes=(row.get(tr.NOTES_COLUMN) or "").strip(),
                    skill=(row.get(SKILL_COLUMN) or "").strip(),
                )
            )
    return entries


def has_wall_note(notes: str) -> bool:
    """Whether catalogue notes mention a wall (case-insensitive)."""
    return WALL_KEYWORD in notes.casefold()


def is_evaluable(entry: CatalogueEntry) -> bool:
    """Whether the entry is in the wall/freestanding evaluation set.

    Wall-labelled clips are positives; ``skill == "line"`` clips without a wall
    note are the freestanding negatives. Other skills are outside the scope.
    """
    return has_wall_note(entry.notes) or entry.skill.strip().casefold() == "line"


@dataclasses.dataclass(frozen=True)
class ClipValidation:
    """One clip's detector decision beside its catalogue-derived wall label."""

    clip_id: str
    filename: str
    predicted: bool
    actual: bool
    confidence: float = 0.0
    notes: str = ""

    @property
    def outcome(self) -> str:
        """``TP``, ``FP``, ``FN`` or ``TN``."""
        if self.predicted:
            return "TP" if self.actual else "FP"
        return "FN" if self.actual else "TN"


@dataclasses.dataclass(frozen=True)
class Comparison:
    """Evaluated clips in catalogue order, unmeasured clips and ignored entries."""

    clips: tuple[ClipValidation, ...]
    unmeasured: tuple[tuple[str, str], ...] = ()
    ignored: tuple[tuple[str, str], ...] = ()
    catalogue_clips: int = 0


def compare(
    catalogue: Sequence[CatalogueEntry],
    detections: Mapping[str, Detection] | Iterable[Detection],
    *,
    errors: Mapping[str, str] | None = None,
) -> Comparison:
    """Match catalogue entries to detections and score the evaluable subset.

    Entries outside the evaluation set are recorded in ``ignored``. Evaluable
    clips with an error or no detection are recorded in ``unmeasured`` rather
    than counted as false negatives.
    """
    if isinstance(detections, Mapping):
        by_id = dict(detections)
    else:
        by_id = {detection.clip_id: detection for detection in detections}
    failure_by_id = dict(errors or {})
    clips: list[ClipValidation] = []
    unmeasured: list[tuple[str, str]] = []
    ignored: list[tuple[str, str]] = []
    for entry in catalogue:
        if not is_evaluable(entry):
            ignored.append(
                (
                    entry.clip_id,
                    f"skill {entry.skill!r} is not 'line' and notes do not mention a wall",
                )
            )
            continue
        if entry.clip_id in failure_by_id:
            unmeasured.append((entry.clip_id, str(failure_by_id[entry.clip_id])))
            continue
        detection = by_id.get(entry.clip_id)
        if detection is None:
            unmeasured.append((entry.clip_id, "no wall detection result"))
            continue
        notes = entry.notes.strip()
        clips.append(
            ClipValidation(
                clip_id=entry.clip_id,
                filename=entry.filename,
                predicted=detection.wall_support,
                actual=has_wall_note(notes),
                confidence=float(detection.confidence),
                notes=notes,
            )
        )
    return Comparison(
        clips=tuple(clips),
        unmeasured=tuple(unmeasured),
        ignored=tuple(ignored),
        catalogue_clips=len(catalogue),
    )


@dataclasses.dataclass(frozen=True)
class Confusion:
    """Clip-level confusion counts and the metrics derived from them."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def precision(self) -> float:
        """TP / (TP + FP), or 0.0 when nothing was predicted wall-supported."""
        predicted_positive = self.tp + self.fp
        return self.tp / predicted_positive if predicted_positive else 0.0

    @property
    def recall(self) -> float:
        """TP / (TP + FN), or 0.0 when there are no wall-labelled clips."""
        actual_positive = self.tp + self.fn
        return self.tp / actual_positive if actual_positive else 0.0

    @property
    def f1(self) -> float:
        """Harmonic mean of precision and recall, or 0.0 when either is zero."""
        combined = self.precision + self.recall
        return 2.0 * self.precision * self.recall / combined if combined else 0.0


def confusion(clips: Iterable[ClipValidation]) -> Confusion:
    """Count TP/FP/FN/TN over the evaluated clips."""
    counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    for clip in clips:
        counts[clip.outcome] += 1
    return Confusion(tp=counts["TP"], fp=counts["FP"], fn=counts["FN"], tn=counts["TN"])


def false_positives(clips: Iterable[ClipValidation]) -> list[ClipValidation]:
    """Predicted wall-supported, but the catalogue does not label a wall."""
    return [clip for clip in clips if clip.outcome == "FP"]


def false_negatives(clips: Iterable[ClipValidation]) -> list[ClipValidation]:
    """Catalogue notes mention a wall, but the detector predicted no wall."""
    return [clip for clip in clips if clip.outcome == "FN"]


# --------------------------------------------------------------------------- #
# Markdown report and CLI
# --------------------------------------------------------------------------- #


def _markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _fmt_metric(value: float) -> str:
    return f"{value:.{DISPLAY_DIGITS}f}"


def _disagreement_table(clips: Sequence[ClipValidation]) -> str:
    if not clips:
        return "_None._"
    return _markdown_table(
        (
            "clip_id",
            "filename",
            "wall_support",
            "confidence",
            "catalogue notes",
        ),
        [
            (
                f"`{clip.clip_id}`",
                clip.filename or "-",
                "true" if clip.predicted else "false",
                _fmt_metric(clip.confidence),
                clip.notes or "-",
            )
            for clip in clips
        ],
    )


def _metrics_row(label: str, counts: Confusion) -> tuple[str, ...]:
    return (
        label,
        str(counts.total),
        str(counts.tp),
        str(counts.fp),
        str(counts.fn),
        str(counts.tn),
        _fmt_metric(counts.precision),
        _fmt_metric(counts.recall),
        _fmt_metric(counts.f1),
    )


def render_report(comparison: Comparison) -> str:
    """Render the validation markdown: metrics, disagreements and unevaluated clips."""
    counts = confusion(comparison.clips)
    misses = false_positives(comparison.clips)
    omissions = false_negatives(comparison.clips)
    evaluated = len(comparison.clips)
    total = comparison.catalogue_clips or (
        evaluated + len(comparison.unmeasured) + len(comparison.ignored)
    )
    out: list[str] = [
        "# Wall-support detection validated against the user's annotations",
        "",
        "Comparison of the interpretable wall-support detector against the user's "
        'hand annotations in `catalogue.csv`. Positives are clips whose `notes` '
        f'contain `"{WALL_KEYWORD}"` (case-insensitive); negatives are freestanding '
        "`skill=line` clips whose notes do not mention a wall. Metrics are clip-level.",
        "",
        f"- Evaluated {evaluated} of {total} catalogue clips"
        + (
            f"; {len(comparison.unmeasured)} could not be evaluated (listed below)."
            if comparison.unmeasured
            else "."
        ),
        (
            f"- {len(comparison.ignored)} catalogue clips are outside the evaluation "
            "set (skill is not `line` and notes do not mention a wall); they are not "
            "scored."
            if comparison.ignored
            else "- Every catalogue clip is in the evaluation set."
        ),
        "- Ground truth positive: catalogue `notes` contains `wall` (case-insensitive).",
        '- Ground truth negative: `skill == "line"` and notes do not mention a wall.',
        f"- Predicted positive: `wall_support` is `true` "
        f"(confidence >= {_fmt_metric(WALL_CONFIDENCE_THRESHOLD)}).",
        (
            "- Detection uses hold frames only, ignoring `trainer_contact` frames, "
            "undetected frames, non-finite points and joints below visibility "
            f"{MIN_VISIBILITY:.2f}. Features are normalised by body length: ankle/heel "
            "horizontal std and ankle speed, vertical std, lean magnitude and "
            "consistency, and foot-angle std. A clip's score is its best usable hold."
        ),
        "",
        "## Confusion matrix and metrics",
        "",
        _markdown_table(
            (
                "evaluated set",
                "clips",
                "TP",
                "FP",
                "FN",
                "TN",
                "precision",
                "recall",
                "F1",
            ),
            (_metrics_row("Evaluated clips", counts),),
        ),
        "",
        "## Disagreements",
        "",
        f"### False positives ({len(misses)})",
        "",
        "Predicted `wall_support = true`, but the catalogue does not label a wall "
        "on this clip.",
        "",
        _disagreement_table(misses),
        "",
        f"### False negatives ({len(omissions)})",
        "",
        "Catalogue notes mention a wall, but `wall_support = false`.",
        "",
        _disagreement_table(omissions),
        "",
        "## Limitations",
        "",
        "This is a hand-set heuristic over MediaPipe athlete keypoints, not a trained "
        "classifier, and the confidence threshold was chosen in-sample on this "
        "catalogue, so the metrics above are optimistic as a generalisation estimate. "
        "Short or badly tracked holds and clips with conflicting visual wall contact "
        "and catalogue notes can be mislabelled. Clips with no usable hold are "
        "reported as no wall support with zero confidence, not as unevaluated.",
    ]
    if comparison.unmeasured:
        out += [
            "",
            "## Unevaluated clips",
            "",
            _markdown_table(
                ("clip_id", "reason"),
                [(f"`{clip_id}`", reason) for clip_id, reason in comparison.unmeasured],
            ),
        ]
    return "\n".join(out) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    """The ``python -m handstand.wall_detect`` command line."""
    parser = argparse.ArgumentParser(
        prog="python -m handstand.wall_detect",
        description=(
            "Detect wall-supported handstands from athlete keypoints and phases, "
            "validate against catalogue.csv, and write wall_validation.md."
        ),
    )
    parser.add_argument(
        "--data",
        type=pathlib.Path,
        default=None,
        help="data directory holding catalogue.csv, keypoints, phases and reports/ "
        "(default: $HANDSTAND_DATA)",
    )
    parser.add_argument(
        "--catalogue",
        type=pathlib.Path,
        default=None,
        help="catalogue CSV (default: <data>/catalogue.csv)",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help=f"markdown output (default: <data>/reports/{VALIDATION_MARKDOWN_FILENAME})",
    )
    return parser


def _write_atomic(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    try:
        temp.write_text(text, encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point: ``python -m handstand.wall_detect``."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    data = (args.data or data_dir()).expanduser()
    catalogue_path = (args.catalogue or (data / CATALOGUE_FILENAME)).expanduser()
    out_path = (args.out or (tr.reports_dir(data) / VALIDATION_MARKDOWN_FILENAME)).expanduser()
    try:
        catalogue = read_catalogue(catalogue_path)
    except FileNotFoundError as error:
        print(f"wall_detect: {error}")
        return 2
    detections: list[Detection] = []
    errors: dict[str, str] = {}
    for entry in catalogue:
        if not is_evaluable(entry):
            continue
        try:
            detections.append(detect_clip(entry.clip_id, data=data))
        except Exception as error:  # one bad clip must not abort the report
            errors[entry.clip_id] = f"{type(error).__name__}: {error}"
    comparison = compare(catalogue, detections, errors=errors)
    _write_atomic(out_path, render_report(comparison))
    counts = confusion(comparison.clips)
    print(
        f"evaluated {len(comparison.clips)} of {comparison.catalogue_clips} clips: "
        f"precision={_fmt_metric(counts.precision)} "
        f"recall={_fmt_metric(counts.recall)} f1={_fmt_metric(counts.f1)}"
    )
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
