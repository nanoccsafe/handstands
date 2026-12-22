"""Tests for :mod:`handstand.eval_partial_holds`.

Every clip here is synthetic and tiny: no real video or data file is touched.
The handstand poses are built in the body frame (the wrist midpoint is the
origin, ``v`` points up in body lengths), folded into the processed long parquet
schema, and evaluated through the real readers, the real baseline phase
detector and the real report renderer.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from handstand import eval_partial_holds as ep
from handstand import features, hold_shapes
from handstand import phases as ph
from handstand import pose_mediapipe as pm

LENGTH = 300.0
FRAME_MS = 33
JOINTS = pm.JOINT_NAMES


@dataclasses.dataclass(frozen=True)
class BodyPose:
    """One synthetic frame in body-frame coordinates (v positive upwards)."""

    shoulder_v: float = 0.1
    hip_v: float = 0.4
    knee_v: float = 0.7
    ankle_v: float = 0.95
    knee_dx: float = 0.0
    wrist_x: float = 200.0
    wrist_y: float = 500.0
    wrist_valid: bool = True
    body_valid: bool = True
    knee_valid: bool = True
    ankle_valid: bool = True
    contact: bool = False


#: A straight, still line handstand: long enough to be a hold.
LINE = BodyPose()

#: A person standing on the floor, outside a hold.
STANDING = BodyPose(
    shoulder_v=-0.1,
    hip_v=-0.3,
    knee_v=-0.4,
    ankle_v=-0.5,
)


def _arrays(
    poses: Sequence[BodyPose], t_ms: Sequence[int] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fold body-frame poses into processed ``(frames, joints)`` arrays."""
    frames = len(poses)
    times = (
        np.arange(frames, dtype=np.int64) * FRAME_MS
        if t_ms is None
        else np.asarray(t_ms, dtype=np.int64)
    )
    if times.size != frames:
        raise ValueError("t_ms must hold one timestamp per frame")
    x = np.full((frames, len(JOINTS)), np.nan)
    y = np.full((frames, len(JOINTS)), np.nan)
    valid = np.zeros((frames, len(JOINTS)), dtype=bool)
    contact = np.array([pose.contact for pose in poses], dtype=bool)

    def column(joint: str) -> int:
        return JOINTS.index(joint)

    for index, pose in enumerate(poses):
        centre = (pose.wrist_x, pose.wrist_y)
        half = 0.1 * LENGTH
        shoulder_y = pose.wrist_y - pose.shoulder_v * LENGTH
        hip_y = pose.wrist_y - pose.hip_v * LENGTH
        knee_x = pose.wrist_x + pose.knee_dx * LENGTH
        knee_y = pose.wrist_y - pose.knee_v * LENGTH
        ankle_y = pose.wrist_y - pose.ankle_v * LENGTH
        points = (
            ("left_wrist", centre[0] - half, centre[1], pose.wrist_valid),
            ("right_wrist", centre[0] + half, centre[1], pose.wrist_valid),
            ("left_shoulder", centre[0] - 0.12 * LENGTH, shoulder_y, pose.body_valid),
            ("right_shoulder", centre[0] + 0.12 * LENGTH, shoulder_y, pose.body_valid),
            ("left_hip", centre[0] - 0.1 * LENGTH, hip_y, pose.body_valid),
            ("right_hip", centre[0] + 0.1 * LENGTH, hip_y, pose.body_valid),
            ("left_knee", knee_x - 0.06 * LENGTH, knee_y, pose.knee_valid),
            ("right_knee", knee_x + 0.06 * LENGTH, knee_y, pose.knee_valid),
            ("left_ankle", centre[0] - 0.05 * LENGTH, ankle_y, pose.ankle_valid),
            ("right_ankle", centre[0] + 0.05 * LENGTH, ankle_y, pose.ankle_valid),
        )
        for joint, px, py, known in points:
            if not known:
                continue
            col = column(joint)
            x[index, col] = px
            y[index, col] = py
            valid[index, col] = True
    return times, x, y, valid, contact


def _signals(
    poses: Sequence[BodyPose],
    *,
    masked_joints: Sequence[str] = ep.ANKLE_MASK_JOINTS,
) -> ep.PartialSignals:
    times, x, y, valid, contact = _arrays(poses)
    return ep.partial_signals(
        times,
        x,
        y,
        valid,
        contact,
        JOINTS,
        LENGTH,
        masked_joints=masked_joints,
    )


def _write_clip(
    root: pathlib.Path,
    clip_id: str,
    poses: Sequence[BodyPose],
    *,
    usable: bool = True,
) -> pathlib.Path:
    """Write a synthetic processed parquet + sidecar and return the parquet path."""
    times, x, y, valid, contact = _arrays(poses)
    rows: list[dict[str, object]] = []
    for frame in range(times.size):
        for joint in range(x.shape[1]):
            known = bool(valid[frame, joint])
            rows.append(
                {
                    "frame_idx": frame,
                    "t_ms": int(times[frame]),
                    "joint": JOINTS[joint],
                    "x": float(x[frame, joint]) if known else math.nan,
                    "y": float(y[frame, joint]) if known else math.nan,
                    "z": math.nan,
                    "visibility": 0.9 if known else math.nan,
                    "presence": 0.9 if known else math.nan,
                    "rotated": False,
                    "detected": known,
                    "athlete_score": 0.9,
                    "n_people": 2,
                    "trainer_contact": bool(contact[frame]),
                    "contact_reason": JOINTS[joint] if contact[frame] else "",
                    "x_raw": float(x[frame, joint]) if known else math.nan,
                    "y_raw": float(y[frame, joint]) if known else math.nan,
                    "valid": known,
                    "filled": False,
                }
            )
    processed = ph.input_dir(root, "mediapipe")
    processed.mkdir(parents=True, exist_ok=True)
    path = processed / f"{clip_id}.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    sidecar = {
        "clip_id": clip_id,
        "source": "mediapipe",
        "usable": usable,
        "unusable_reason": "" if usable else "not enough visible torso frames",
        "body_length_px": LENGTH if usable else None,
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n")
    return path


def _write_labels(root: pathlib.Path, rows: Sequence[tuple[str, int, str]]) -> pathlib.Path:
    path = hold_shapes.labels_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(hold_shapes.LABEL_COLUMNS)]
    for clip_id, hold_id, shape in rows:
        lines.append(f"{clip_id},{hold_id},{shape},,true,2026-01-01T00:00:00Z")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _line_with_knee_gaps() -> list[BodyPose]:
    """A line hold with a real standing background and missing knees at its edges."""
    poses = [STANDING] * 10
    for index in range(40):
        poses.append(dataclasses.replace(LINE, knee_valid=5 <= index < 37))
    poses += [STANDING] * 10
    return poses


@pytest.fixture
def synthetic_dataset(tmp_path: pathlib.Path) -> pathlib.Path:
    _write_clip(tmp_path, "clip_line", _line_with_knee_gaps())
    _write_clip(
        tmp_path,
        "clip_bent",
        [dataclasses.replace(LINE, knee_dx=0.12) for _ in range(40)],
    )
    _write_clip(tmp_path, "clip_not_hold", [LINE] * 40)
    _write_clip(tmp_path, "clip_tuck", [LINE] * 40)
    _write_labels(
        tmp_path,
        (
            ("clip_line", 0, "line"),
            ("clip_bent", 0, "line"),
            ("clip_not_hold", 0, "not_a_hold"),
            ("clip_tuck", 0, "tuck"),
        ),
    )
    return tmp_path


# --------------------------------------------------------------------------- #
# Masking and signals
# --------------------------------------------------------------------------- #


def test_mask_joints_copies_and_ignores_unknown_names() -> None:
    valid = np.array(
        [
            [True, False, True],
            [True, True, True],
        ],
        dtype=bool,
    )
    joints = ("left_ankle", "right_ankle", "nose")
    masked = ep.mask_joints(valid, joints, ("left_ankle", "left_foot_index"))

    assert masked.shape == valid.shape
    assert masked.dtype == bool
    assert not masked[:, 0].any()
    assert np.array_equal(masked[:, 1], valid[:, 1])
    assert np.array_equal(masked[:, 2], valid[:, 2])
    # The input is untouched, including the column that was masked.
    assert valid[:, 0].tolist() == [True, True]

    with pytest.raises(ValueError):
        ep.mask_joints(valid, ("left_ankle",), ())


def test_masked_ankle_line_hold_is_recovered() -> None:
    signals = _signals([LINE] * 40, masked_joints=ep.ANKLE_MASK_JOINTS)

    assert bool(signals.known.all())
    assert bool(signals.inverted.all())
    assert bool(signals.hands_down.all())
    assert bool(signals.stable.all())
    assert np.all(signals.hip_angle_deg > 175.0)
    assert bool(signals.holding().all())

    runs = signals.runs()
    assert len(runs) == 1
    assert runs[0].start == 0
    assert runs[0].end == 39
    assert runs[0].hold_id == 0


def test_standing_bent_hip_and_relaxed_threshold() -> None:
    standing = _signals([STANDING] * 40)
    assert not bool(standing.inverted.any())
    assert not bool(standing.holding().any())
    assert standing.runs() == ()

    bent_pose = dataclasses.replace(LINE, knee_dx=0.12)
    bent = _signals([bent_pose] * 40)
    assert bool(bent.inverted.all())
    assert np.all(bent.hip_angle_deg < features.PIKE_HIP_DEG)
    assert np.all(bent.hip_angle_deg > ep.RELAXED_HIP_STRAIGHT_DEG)
    assert not bool(bent.holding().any())
    assert bent.runs() == ()
    assert bool(bent.holding(straight_hip_min_deg=ep.RELAXED_HIP_STRAIGHT_DEG).all())
    relaxed_runs = bent.runs(straight_hip_min_deg=ep.RELAXED_HIP_STRAIGHT_DEG)
    assert len(relaxed_runs) == 1
    assert (relaxed_runs[0].start, relaxed_runs[0].end) == (0, 39)


def test_knees_masked_strict_has_no_hold_but_fallback_does() -> None:
    masked = ep.ANKLE_MASK_JOINTS + ep.KNEE_MASK_JOINTS
    signals = _signals([LINE] * 40, masked_joints=masked)

    assert not bool(np.isfinite(signals.hip_angle_deg).any())
    assert bool(signals.inverted.all())
    assert not bool(signals.holding().any())
    assert signals.runs() == ()

    # Dropping the unmeasurable hip-angle requirement recovers the hidden-feet
    # line hold, which is why Test B reports the fallback's false holds too.
    assert bool(signals.holding(straight_hip_min_deg=None).all())
    fallback_runs = signals.runs(straight_hip_min_deg=None)
    assert len(fallback_runs) == 1
    assert (fallback_runs[0].start, fallback_runs[0].end) == (0, 39)


def test_partial_signals_require_planted_hands_stability_and_no_contact() -> None:
    moving_wrists = [
        dataclasses.replace(
            LINE,
            wrist_x=LINE.wrist_x + index * 2.0 * LENGTH / 30.0,
        )
        for index in range(40)
    ]
    moving = _signals(moving_wrists)
    assert bool(moving.hand_step[-1])
    assert not bool(moving.hands_down[-1])
    assert not bool(moving.holding()[-1])
    assert moving.runs() == ()

    rising_knees = [
        dataclasses.replace(LINE, knee_v=LINE.knee_v + index * 0.01)
        for index in range(40)
    ]
    rising = _signals(rising_knees)
    assert not bool(rising.stable[-1])
    assert not bool(rising.holding()[-1])
    assert rising.runs() == ()

    contact = _signals([dataclasses.replace(LINE, contact=True)] * 40)
    assert not bool(contact.known.any())
    assert not bool(contact.holding().any())
    assert contact.runs() == ()


# --------------------------------------------------------------------------- #
# Dataset evaluation and report
# --------------------------------------------------------------------------- #


def test_evaluate_dataset_counts_recovery_false_holds_and_boundaries(
    synthetic_dataset: pathlib.Path,
) -> None:
    evaluation = ep.evaluate_dataset(synthetic_dataset)
    assert evaluation.evaluated_clips == 4
    assert evaluation.evaluated_holds == 4
    assert evaluation.unevaluated == ()

    baseline = {shape.shape: (shape.holds, shape.frames) for shape in evaluation.baseline}
    assert baseline == {"line": (2, 80), "tuck": (1, 40), "not_a_hold": (1, 40)}
    assert evaluation.background_frames == 20

    scenarios = {result.scenario.key: result for result in evaluation.scenarios}
    strict = scenarios["test_a_ankles"]
    line_by_clip = {hold.clip_id: hold for hold in strict.line_holds}
    bent = line_by_clip["clip_bent"]
    line = line_by_clip["clip_line"]

    assert not bent.recovered
    assert bent.candidate_start is None
    assert line.recovered
    assert line.baseline_start == 10
    assert line.baseline_end == 49
    # The knees become visible at hold-local frame 5 and disappear after 36;
    # the stability proxy then switches hip<->knee, so those visibility edges
    # cost two more frames on each side than the missing-knee gap alone.
    assert (line.candidate_start, line.candidate_end) == (17, 44)
    assert line.hit_frames == 28
    assert line.coverage == pytest.approx(0.7)
    assert line.start_shift_frames == 7
    assert line.end_shift_frames == -5
    assert line.duration_shift_s == pytest.approx(-0.396)
    assert line.overlapping_runs == 1

    not_hold = strict.shape_stat("not_a_hold")
    assert (not_hold.frames, not_hold.candidate_frames) == (40, 40)
    assert (not_hold.candidate_holds, not_hold.candidate_runs) == (1, 1)
    tuck = strict.shape_stat("tuck")
    assert (tuck.frames, tuck.candidate_frames) == (40, 40)
    assert (tuck.candidate_holds, tuck.candidate_runs) == (1, 1)
    assert strict.candidate_runs == 3
    assert strict.false_runs == 2
    assert strict.background_frames == 20
    assert strict.background_candidate_frames == 0

    relaxed = scenarios["test_a_relaxed"]
    assert sum(1 for hold in relaxed.line_holds if hold.recovered) == 2
    assert sum(hold.hit_frames for hold in relaxed.line_holds) == 68
    assert relaxed.false_runs == 2

    knees_strict = scenarios["test_b_knees_strict"]
    assert not any(hold.recovered for hold in knees_strict.line_holds)
    assert knees_strict.candidate_runs == 0
    assert knees_strict.shape_stat("not_a_hold").candidate_frames == 0

    knees_fallback = scenarios["test_b_knees_fallback"]
    assert sum(1 for hold in knees_fallback.line_holds if hold.recovered) == 2
    assert sum(hold.hit_frames for hold in knees_fallback.line_holds) == 76
    assert knees_fallback.candidate_runs == 4
    assert knees_fallback.false_runs == 2
    assert knees_fallback.shape_stat("not_a_hold").candidate_frames == 40
    assert knees_fallback.shape_stat("tuck").candidate_frames == 40


def test_render_report_and_cli_write_default_report(
    synthetic_dataset: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    evaluation = ep.evaluate_dataset(synthetic_dataset)
    report = ep.render_report(evaluation)
    assert "# Partial holds" in report
    assert "test_a_ankles" in report
    assert "test_b_knees_fallback" in report
    assert "clip_line" in report
    assert "clip_bent" in report
    assert "not_a_hold" in report
    assert "Boundary shifts" in report
    assert "68/80 (85.0%)" in report
    assert "76/80 (95.0%)" in report

    out_path = synthetic_dataset / "reports" / ep.REPORT_FILENAME
    assert not out_path.exists()
    assert ep.main(["--data", str(synthetic_dataset)]) == 0
    assert out_path.is_file()
    written = out_path.read_text(encoding="utf-8")
    assert "# Partial holds" in written
    assert "test_b_knees_strict" in written
    assert "Detailed line-hold outcomes (test_a_ankles)" in written
    assert "wrote " in capsys.readouterr().out

    empty = synthetic_dataset / "empty"
    empty.mkdir()
    assert ep.main(["--data", str(empty)]) == 2
    assert "eval_partial_holds: no hold-shape labels" in capsys.readouterr().out


def test_unevaluated_labels_are_reported(tmp_path: pathlib.Path) -> None:
    _write_labels(tmp_path, (("ghost_clip", 0, "line"),))
    evaluation = ep.evaluate_dataset(tmp_path)

    assert evaluation.evaluated_clips == 0
    assert len(evaluation.unevaluated) == 1
    assert evaluation.unevaluated[0].clip_id == "ghost_clip"
    assert "not found" in evaluation.unevaluated[0].reason
    assert "## Unevaluated labels" in ep.render_report(evaluation)
