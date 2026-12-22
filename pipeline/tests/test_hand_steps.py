"""Synthetic tests for hand-step detection and walk/hold classification."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pandas as pd
import pytest

from handstand import hand_steps

JOINTS = (
    "left_ankle",
    "left_hip",
    "left_knee",
    "left_shoulder",
    "left_wrist",
    "right_ankle",
    "right_hip",
    "right_knee",
    "right_shoulder",
    "right_wrist",
)
FPS = 30.0
FLOOR_Y = 520.0
BODY_BASE = {
    "left_shoulder": (190.0, 480.0),
    "right_shoulder": (210.0, 480.0),
    "left_hip": (190.0, 440.0),
    "right_hip": (210.0, 440.0),
    "left_knee": (190.0, 410.0),
    "right_knee": (210.0, 410.0),
    "left_ankle": (190.0, 380.0),
    "right_ankle": (210.0, 380.0),
    "left_wrist": (180.0, FLOOR_Y),
    "right_wrist": (220.0, FLOOR_Y),
}


def _build_clip(
    clip_id: str = "synthetic",
    *,
    frames: int = 90,
    steps: tuple[tuple[str, int, int, float, float], ...] = (),
    contact_frames: tuple[int, ...] = (),
    undetected_frames: tuple[int, ...] = (),
    wrist_jitter_px: float = 0.0,
) -> hand_steps.ClipKeypoints:
    """Build a synthetic inverted skeleton with optional step episodes.

    A step tuple is ``(hand, start_frame, duration_frames, new_x, lift_px)``.
    The hand lifts for ``duration_frames`` and lands at ``new_x`` on the next
    frame; body length is 100 px.
    """
    x_by_joint = {joint: np.full(frames, value[0]) for joint, value in BODY_BASE.items()}
    y_by_joint = {joint: np.full(frames, value[1]) for joint, value in BODY_BASE.items()}
    for hand, start, duration, new_x, lift_px in steps:
        land = start + duration
        assert 0 <= start < land < frames
        wrist = f"{hand}_wrist"
        y_by_joint[wrist][start:land] = FLOOR_Y - lift_px
        x_by_joint[wrist][land:] = new_x

    if wrist_jitter_px > 0.0:
        pattern = np.array([0.0, 0.4, 0.8, 1.2, 0.8, 0.4]) * wrist_jitter_px
        for frame in range(frames):
            offset = pattern[frame % pattern.size]
            for hand in ("left", "right"):
                x_by_joint[f"{hand}_wrist"][frame] += 0.8 * offset
                y_by_joint[f"{hand}_wrist"][frame] += offset

    x = np.column_stack([x_by_joint[joint] for joint in JOINTS]).astype(np.float64)
    y = np.column_stack([y_by_joint[joint] for joint in JOINTS]).astype(np.float64)
    frame_idx = np.arange(frames, dtype=np.int64)
    t_ms = np.round(frame_idx * 1000.0 / FPS).astype(np.int64)
    detected = np.ones(frames, dtype=bool)
    detected[list(undetected_frames)] = False
    contact = np.zeros(frames, dtype=bool)
    contact[list(contact_frames)] = True
    return hand_steps.ClipKeypoints(
        clip_id=clip_id,
        frame_idx=frame_idx,
        t_ms=t_ms,
        joints=JOINTS,
        x=x,
        y=y,
        detected=detected,
        trainer_contact=contact,
    )


def _write_parquet(
    clip: hand_steps.ClipKeypoints,
    data_dir: pathlib.Path,
    *,
    minimal: bool = False,
) -> pathlib.Path:
    path = hand_steps.keypoints_path(clip.clip_id, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for frame_row in range(clip.frames):
        for joint_column, joint in enumerate(clip.joints):
            row: dict[str, object] = {
                "frame_idx": int(clip.frame_idx[frame_row]),
                "t_ms": int(clip.t_ms[frame_row]),
                "joint": joint,
                "x": float(clip.x[frame_row, joint_column]),
                "y": float(clip.y[frame_row, joint_column]),
            }
            if not minimal:
                row["detected"] = bool(clip.detected[frame_row])
                row["trainer_contact"] = bool(clip.trainer_contact[frame_row])
            rows.append(row)
    table = pd.DataFrame(rows)
    if not minimal:
        table = table.sample(frac=1.0, random_state=7).reset_index(drop=True)
    table.to_parquet(path, index=False)
    return path


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #


def test_sliding_floor_deviation_matches_local_window_percentile() -> None:
    t_s = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = np.array([10.0, 12.0, 11.0, 8.0, 9.0])
    ok = np.array([True, True, False, True, True])

    deviation = hand_steps._floor_deviation(t_s, y, ok, 1.0, 75.0)

    expected = np.array([1.5, -0.5, np.nan, 0.75, -0.25])
    np.testing.assert_allclose(deviation, expected, equal_nan=True)


def test_clean_left_step_event_and_moving_mask() -> None:
    clip = _build_clip(steps=(("left", 15, 12, 200.0, 12.0),))
    detection = hand_steps.detect_hand_steps(clip)

    assert detection.body_length == pytest.approx(100.0)
    assert len(detection.events) == 1
    event = detection.events[0]
    assert event.hand == "left"
    assert event.frame_idx == 27
    assert event.t_ms == round(27 * 1000.0 / FPS)
    assert event.displacement == pytest.approx(0.2)

    assert detection.hand_moving.dtype == bool
    assert not detection.hand_moving[:15].any()
    assert detection.hand_moving[15:28].all()
    assert not detection.hand_moving[28:].any()


def test_detect_hand_steps_returns_unpackable_result() -> None:
    clip = _build_clip(steps=(("right", 15, 12, 240.0, 12.0),))
    events, hand_moving = hand_steps.detect_hand_steps(clip)

    assert len(events) == 1
    assert events[0].hand == "right"
    assert events[0].displacement == pytest.approx(0.2)
    assert hand_moving.shape == (clip.frames,)


def test_jitter_below_thresholds_is_ignored() -> None:
    clip = _build_clip(frames=60, wrist_jitter_px=2.0)
    detection = hand_steps.detect_hand_steps(clip)

    assert detection.events == []
    assert not detection.hand_moving.any()


def test_small_horizontal_landing_is_ignored() -> None:
    # The lift is clear, but the landing moves only 0.05 body lengths.
    clip = _build_clip(steps=(("left", 15, 12, 185.0, 12.0),))
    detection = hand_steps.detect_hand_steps(clip)

    assert detection.events == []


def test_lift_duration_outside_range_is_ignored() -> None:
    fast = _build_clip(steps=(("left", 15, 2, 200.0, 12.0),))
    slow = _build_clip(steps=(("left", 15, 40, 200.0, 12.0),))

    assert hand_steps.detect_hand_steps(fast).events == []
    assert hand_steps.detect_hand_steps(slow).events == []


def test_trainer_contact_frames_are_skipped() -> None:
    # All lifted and landing frames are marked trainer contact.
    clip = _build_clip(
        steps=(("left", 15, 12, 200.0, 12.0),),
        contact_frames=tuple(range(12, 32)),
    )
    detection = hand_steps.detect_hand_steps(clip)

    assert detection.events == []
    assert not detection.hand_moving[12:32].any()


def test_sparse_contact_gap_is_bridged() -> None:
    # Eight contact frames (0.267 s) bridge the lifted interval.
    clip = _build_clip(
        steps=(("left", 15, 12, 200.0, 12.0),),
        contact_frames=tuple(range(16, 24)),
    )
    detection = hand_steps.detect_hand_steps(clip)

    assert len(detection.events) == 1
    assert detection.events[0].frame_idx == 27
    assert detection.events[0].displacement == pytest.approx(0.2)
    assert detection.hand_moving[15]
    assert not detection.hand_moving[16:24].any()
    assert detection.hand_moving[24:28].all()


def test_undetected_frames_are_skipped() -> None:
    clip = _build_clip(
        steps=(("left", 15, 12, 200.0, 12.0),),
        undetected_frames=tuple(range(12, 32)),
    )
    detection = hand_steps.detect_hand_steps(clip)

    assert detection.events == []
    assert not detection.hand_moving[12:32].any()


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #


def test_static_clip_is_hold_with_zero_evidence() -> None:
    clip = _build_clip(frames=60)
    detection = hand_steps.detect_hand_steps(clip)
    classification = hand_steps.classify_clip(clip, detection)

    assert detection.events == []
    assert classification.label == "hold"
    assert classification.step_count == 0
    assert classification.net_travel == pytest.approx(0.0)
    assert classification.path_travel == pytest.approx(0.0)
    assert classification.mean_body_lean == pytest.approx(0.0)
    assert classification.evidence() == {
        "step_count": 0,
        "net_travel": 0.0,
        "path_travel": 0.0,
        "mean_body_lean": pytest.approx(0.0),
    }


def test_single_step_is_hold() -> None:
    clip = _build_clip(steps=(("left", 15, 12, 200.0, 12.0),))
    classification = hand_steps.classify_clip(clip, hand_steps.detect_hand_steps(clip))

    assert classification.label == "hold"
    assert classification.step_count == 1
    assert classification.net_travel == pytest.approx(0.2)
    assert classification.path_travel == pytest.approx(0.2)


def test_three_alternating_same_direction_steps_is_walk() -> None:
    clip = _build_clip(
        frames=100,
        steps=(
            ("left", 10, 12, 200.0, 12.0),
            ("right", 30, 12, 240.0, 12.0),
            ("left", 50, 12, 220.0, 12.0),
        ),
    )
    detection = hand_steps.detect_hand_steps(clip)
    classification = hand_steps.classify_clip(clip, detection)
    assert [event.hand for event in detection.events] == ["left", "right", "left"]
    assert [event.displacement for event in detection.events] == pytest.approx(
        [0.2, 0.2, 0.2]
    )
    assert classification.label == "walk"
    assert classification.step_count == 3
    assert classification.net_travel == pytest.approx(0.6)
    assert classification.path_travel == pytest.approx(0.6)
    assert classification.is_walk
    assert math.isfinite(classification.mean_body_lean)


def test_three_alternating_steps_with_low_path_travel_is_hold() -> None:
    clip = _build_clip(
        frames=100,
        steps=(
            ("left", 10, 12, 191.0, 12.0),
            ("right", 30, 12, 209.0, 12.0),
            ("left", 50, 12, 202.0, 12.0),
        ),
    )
    detection = hand_steps.detect_hand_steps(clip)
    classification = hand_steps.classify_clip(clip, detection)

    assert [event.displacement for event in detection.events] == pytest.approx(
        [0.11, -0.11, 0.11]
    )
    assert classification.label == "hold"
    assert classification.step_count == 3
    assert classification.net_travel == pytest.approx(0.11)
    assert classification.path_travel == pytest.approx(0.33)


def test_three_alternating_in_place_steps_with_low_net_travel_is_walk() -> None:
    clip = _build_clip(
        frames=100,
        steps=(
            ("left", 10, 12, 200.0, 12.0),
            ("right", 30, 12, 200.0, 12.0),
            ("left", 50, 12, 220.0, 12.0),
        ),
    )
    detection = hand_steps.detect_hand_steps(clip)
    classification = hand_steps.classify_clip(clip, detection)

    assert [event.displacement for event in detection.events] == pytest.approx(
        [0.2, -0.2, 0.2]
    )
    assert classification.label == "walk"
    assert classification.step_count == 3
    assert classification.net_travel == pytest.approx(0.2)
    assert classification.path_travel == pytest.approx(0.6)


def test_three_same_hand_steps_do_not_count_as_alternating() -> None:
    clip = _build_clip(
        frames=120,
        steps=(
            ("left", 10, 12, 200.0, 12.0),
            ("left", 35, 12, 220.0, 12.0),
            ("left", 60, 12, 240.0, 12.0),
        ),
    )
    detection = hand_steps.detect_hand_steps(clip)
    classification = hand_steps.classify_clip(clip, detection)

    assert len(detection.events) == 3
    # Only the first step survives the greedy alternating sequence.
    assert classification.net_travel == pytest.approx(0.2)
    assert classification.path_travel == pytest.approx(0.2)
    assert classification.label == "hold"
    assert classification.step_count == 3


def test_near_simultaneous_hand_steps_collapse_before_alternation() -> None:
    clip = _build_clip(
        frames=80,
        steps=(
            ("left", 15, 12, 220.0, 12.0),
            ("right", 18, 12, 160.0, 12.0),
        ),
    )
    detection = hand_steps.detect_hand_steps(clip)
    classification = hand_steps.classify_clip(clip, detection)

    assert len(detection.events) == 2
    assert classification.step_count == 2
    # The larger-displacement right step wins; one hand step is not a walk.
    assert classification.net_travel == pytest.approx(-0.6)
    assert classification.path_travel == pytest.approx(0.6)
    assert classification.label == "hold"


# --------------------------------------------------------------------------- #
# Loader and CLI
# --------------------------------------------------------------------------- #


def test_load_keypoints_reads_shuffled_parquet_and_flags(
    tmp_path: pathlib.Path,
) -> None:
    clip = _build_clip(
        clip_id="abc123",
        frames=4,
        steps=(("left", 0, 1, 200.0, 12.0),),
        contact_frames=(2,),
        undetected_frames=(3,),
    )
    _write_parquet(clip, tmp_path)

    loaded = hand_steps.load_keypoints("abc123", tmp_path)

    assert list(loaded.frame_idx) == [0, 1, 2, 3]
    assert loaded.joints == tuple(sorted(JOINTS))
    np.testing.assert_allclose(loaded.t_ms, clip.t_ms)
    column_of = {joint: index for index, joint in enumerate(clip.joints)}
    loaded_column_of = {joint: index for index, joint in enumerate(loaded.joints)}
    for joint in JOINTS:
        np.testing.assert_allclose(
            loaded.x[:, loaded_column_of[joint]],
            clip.x[:, column_of[joint]],
        )
        np.testing.assert_allclose(
            loaded.y[:, loaded_column_of[joint]],
            clip.y[:, column_of[joint]],
        )
    assert list(loaded.detected) == [True, True, True, False]
    assert list(loaded.trainer_contact) == [False, False, True, False]
    valid = loaded.valid_mask()
    assert valid[0].all()
    assert valid[1].all()
    assert not valid[2].any()  # trainer contact
    assert not valid[3].any()  # undetected


def test_load_keypoints_accepts_minimal_schema(tmp_path: pathlib.Path) -> None:
    clip = _build_clip(clip_id="minimal", frames=3)
    _write_parquet(clip, tmp_path, minimal=True)

    loaded = hand_steps.load_keypoints("minimal", tmp_path)

    assert loaded.detected.all()
    assert not loaded.trainer_contact.any()
    assert loaded.valid_mask().all()


def test_hold_shape_labels_aggregate_and_exclude_ambiguous(
    tmp_path: pathlib.Path,
) -> None:
    labels_path = tmp_path / "hold_shapes.csv"
    pd.DataFrame(
        [
            {"clip_id": "walk_clip", "hold_id": "h1", "shape": "walk"},
            {"clip_id": "walk_clip", "hold_id": "h2", "shape": "walk"},
            {"clip_id": "line_clip", "hold_id": "h1", "shape": "line"},
            {"clip_id": "line_clip", "hold_id": "h2", "shape": "line"},
            {"clip_id": "ambiguous_clip", "hold_id": "h1", "shape": "line"},
            {"clip_id": "ambiguous_clip", "hold_id": "h2", "shape": "walk"},
            {"clip_id": "other_clip", "hold_id": "h1", "shape": "tuck"},
            {"clip_id": "walk_clip", "hold_id": "h3", "shape": None},
        ]
    ).to_csv(labels_path, index=False)

    labels = hand_steps.load_hold_shape_labels(labels_path)

    assert labels == {"walk_clip": "walk", "line_clip": "line"}


def test_cli_writes_secondary_hold_shape_report(tmp_path: pathlib.Path) -> None:
    data_dir = tmp_path / "data"
    walk_clip = _build_clip(
        clip_id="walk_clip",
        frames=100,
        steps=(
            ("left", 10, 12, 200.0, 12.0),
            ("right", 30, 12, 240.0, 12.0),
            ("left", 50, 12, 220.0, 12.0),
        ),
    )
    line_clip = _build_clip(clip_id="line_clip", frames=60)
    ambiguous_clip = _build_clip(clip_id="ambiguous_clip", frames=60)
    _write_parquet(walk_clip, data_dir)
    _write_parquet(line_clip, data_dir)
    _write_parquet(ambiguous_clip, data_dir)
    pd.DataFrame(
        [
            {"clip_id": "walk_clip", "skill": "walk", "good_clip": 1},
            {"clip_id": "line_clip", "skill": "line", "good_clip": 1},
        ]
    ).to_csv(data_dir / "catalogue.csv", index=False)
    labels_dir = data_dir / "labels"
    labels_dir.mkdir()
    pd.DataFrame(
        [
            {"clip_id": "walk_clip", "hold_id": "h1", "shape": "walk"},
            {"clip_id": "walk_clip", "hold_id": "h2", "shape": "walk"},
            {"clip_id": "line_clip", "hold_id": "h1", "shape": "line"},
            {"clip_id": "missing_shape_clip", "hold_id": "h1", "shape": "walk"},
            {"clip_id": "ambiguous_clip", "hold_id": "h1", "shape": "line"},
            {"clip_id": "ambiguous_clip", "hold_id": "h2", "shape": "walk"},
            {"clip_id": "other_shape_clip", "hold_id": "h1", "shape": "tuck"},
        ]
    ).to_csv(labels_dir / "hold_shapes.csv", index=False)

    exit_code = hand_steps.main(["--data-dir", str(data_dir), "--quiet"])

    assert exit_code == 0
    report = (data_dir / "reports" / "hand_steps_validation.md").read_text(
        encoding="utf-8"
    )
    heading = "## Secondary evaluation: hold shapes (`walk` vs `line`)"
    assert heading in report
    secondary = report.split(heading, 1)[1]
    assert "Evaluated clips: 2" in secondary
    assert "Skipped clips: 1" in secondary
    assert "True positives: 1" in secondary
    assert "False positives: 0" in secondary
    assert "True negatives: 1" in secondary
    assert "False negatives: 0" in secondary
    assert "Precision: 1.000" in secondary
    assert "Recall: 1.000" in secondary
    assert "missing_shape_clip" in secondary
    assert "ambiguous_clip" not in secondary


def test_cli_writes_validation_report(tmp_path: pathlib.Path) -> None:
    data_dir = tmp_path / "data"
    walk_clip = _build_clip(
        clip_id="walk_clip",
        frames=100,
        steps=(
            ("left", 10, 12, 200.0, 12.0),
            ("right", 30, 12, 240.0, 12.0),
            ("left", 50, 12, 220.0, 12.0),
        ),
    )
    line_clip = _build_clip(clip_id="line_clip", frames=60)
    _write_parquet(walk_clip, data_dir)
    _write_parquet(line_clip, data_dir)
    catalogue = pd.DataFrame(
        [
            {"clip_id": "walk_clip", "skill": "walk", "good_clip": 1},
            {"clip_id": "line_clip", "skill": "line", "good_clip": 1},
            {"clip_id": "missing_clip", "skill": "walk", "good_clip": 1},
            {"clip_id": "other_clip", "skill": "other", "good_clip": 1},
        ]
    )
    catalogue.to_csv(data_dir / "catalogue.csv", index=False)

    exit_code = hand_steps.main(["--data-dir", str(data_dir), "--quiet"])

    assert exit_code == 0
    report_path = data_dir / "reports" / "hand_steps_validation.md"
    assert report_path.exists()
    report = report_path.read_text(encoding="utf-8")
    assert "# Hand-step validation" in report
    assert "Evaluated clips: 2" in report
    assert "Skipped clips: 1" in report
    assert "True positives: 1" in report
    assert "False positives: 0" in report
    assert "True negatives: 1" in report
    assert "Precision: 1.000" in report
    assert "Recall: 1.000" in report
    assert "## Line clips with `good_clip == 1`" in report
    assert "walk_clip" in report
    assert "missing_clip" in report
    assert "other_clip" not in report
    assert "## Secondary evaluation" in report
    assert "Hold-shape labels were not available" in report
