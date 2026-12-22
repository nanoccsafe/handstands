"""Tests for :mod:`handstand.wall_detect`.

Every clip is synthetic: a few required joints written in the athlete parquet
schema, a hand-written phases parquet and a body-length sidecar. Wall-like clips
hold the feet and body still with a small consistent lean; freestanding clips
sway and kick their feet; contact and low-visibility frames carry wild
coordinates that must be gated out.
"""

from __future__ import annotations

import json
import math
import pathlib
from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from handstand import postprocess
from handstand import wall_detect as wd

CLIP_ID = "wall00000001"
LENGTH = 100.0
FRAME_MS = 40
#: The joints every default fixture carries. A single side and missing joints
#: are covered by passing a shorter list to :func:`write_clip`.
JOINTS = (
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
    "left_wrist",
    "right_wrist",
)


# --------------------------------------------------------------------------- #
# Synthetic clip writer
# --------------------------------------------------------------------------- #


def _pose(motion: str, frame_idx: int) -> dict[str, tuple[float, float]]:
    """Coordinates of every default joint for one frame, in pixels."""
    if motion in ("wall", "vertical"):
        ankle_x = 500.0
        ankle_y = 300.0
        heel_x = 500.0
        heel_y = 310.0
        foot_x = 520.0
        foot_y = 310.0
        wrist_x = 485.0 if motion == "wall" else 500.0
        wrist_y = 500.0
    elif motion == "noisy":
        sway = math.sin(frame_idx * 1.7)
        bob = math.cos(frame_idx * 1.7)
        ankle_x = 500.0 + 70.0 * sway
        ankle_y = 300.0 + 60.0 * bob
        heel_x = ankle_x
        heel_y = ankle_y + 10.0
        foot_x = heel_x + 30.0 * math.cos(frame_idx * 1.3)
        foot_y = heel_y + 30.0 * math.sin(frame_idx * 1.3)
        wrist_x = 480.0 + 40.0 * sway
        wrist_y = 500.0
    else:
        raise ValueError(f"unknown motion {motion!r}")
    return {
        "left_ankle": (ankle_x - 2.0, ankle_y),
        "right_ankle": (ankle_x + 2.0, ankle_y),
        "left_heel": (heel_x - 2.0, heel_y),
        "right_heel": (heel_x + 2.0, heel_y),
        "left_foot_index": (foot_x - 2.0, foot_y),
        "right_foot_index": (foot_x + 2.0, foot_y),
        "left_wrist": (wrist_x - 2.0, wrist_y),
        "right_wrist": (wrist_x + 2.0, wrist_y),
    }


def write_clip(
    root: pathlib.Path,
    clip_id: str = CLIP_ID,
    *,
    frames: int = 12,
    motion: str = "wall",
    joints: Sequence[str] = JOINTS,
    contact_frames: Sequence[int] = (),
    low_visibility_frames: Sequence[int] = (),
    nan_frames: Sequence[int] = (),
    undetected_frames: Sequence[int] = (),
    hold_stop: int | None = None,
    hold_ids: Sequence[int] | None = None,
    motion_for: object = None,
) -> pathlib.Path:
    """Write one synthetic keypoints parquet, phases parquet and sidecar."""
    data = pathlib.Path(root)
    contact_set = set(contact_frames)
    low_vis_set = set(low_visibility_frames)
    nan_set = set(nan_frames)
    undetected_set = set(undetected_frames)
    rows: list[dict[str, object]] = []
    for frame_idx in range(frames):
        frame_motion = motion_for(frame_idx) if callable(motion_for) else motion
        coords = _pose(frame_motion, frame_idx)
        detected = frame_idx not in undetected_set
        contact = frame_idx in contact_set
        visibility = 0.1 if frame_idx in low_vis_set else 0.9
        for joint in joints:
            x, y = coords[joint]
            if frame_idx in nan_set:
                x, y = math.nan, math.nan
            elif frame_idx in contact_set:
                x, y = x + 400.0 + frame_idx, y - 300.0
            elif frame_idx in low_vis_set:
                x, y = x + 300.0, y + 200.0
            elif frame_idx in undetected_set:
                x, y = x + 600.0, y - 200.0
            rows.append(
                {
                    "frame_idx": frame_idx,
                    "t_ms": frame_idx * FRAME_MS,
                    "joint": joint,
                    "x": x,
                    "y": y,
                    "z": 0.0,
                    "visibility": visibility,
                    "presence": 0.9,
                    "rotated": False,
                    "detected": detected,
                    "trainer_contact": contact,
                }
            )
    kp_path = (
        data
        / "keypoints"
        / "mediapipe_athlete"
        / postprocess.DEFAULT_ROTATE
        / f"{clip_id}.parquet"
    )
    kp_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(kp_path, index=False)

    if hold_ids is None:
        if hold_stop is None:
            hold_values = [0] * frames
        else:
            hold_values = [0 if frame_idx < hold_stop else -1 for frame_idx in range(frames)]
    else:
        hold_values = list(hold_ids)
    phases_table = pd.DataFrame(
        {
            "frame_idx": list(range(frames)),
            "t_ms": [frame_idx * FRAME_MS for frame_idx in range(frames)],
            "phase": ["hold" if value >= 0 else "post" for value in hold_values],
            "hold_id": hold_values,
        }
    )
    phases_path = data / "phases" / "mediapipe" / f"{clip_id}.parquet"
    phases_path.parent.mkdir(parents=True, exist_ok=True)
    phases_table.to_parquet(phases_path, index=False)

    sidecar_path = data / "processed" / "mediapipe" / f"{clip_id}.json"
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path.write_text(
        json.dumps(
            {
                "clip_id": clip_id,
                "source": "mediapipe",
                "usable": True,
                "body_length_px": LENGTH,
            }
        ),
        encoding="utf-8",
    )
    return kp_path


def write_catalogue(path: pathlib.Path, rows: Sequence[tuple[str, str, str, str]]) -> pathlib.Path:
    """Write ``clip_id,filename,skill,notes`` rows as a catalogue CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(
        rows, columns=["clip_id", "filename", "skill", "notes"]
    )
    table.to_csv(path, index=False)
    return path


def assert_finite_evidence(evidence: dict[str, object]) -> None:
    for key, value in evidence.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, np.integer)):
            continue
        assert isinstance(value, (float, np.floating)), key
        assert math.isfinite(float(value)), key


# --------------------------------------------------------------------------- #
# Feature extraction and detection
# --------------------------------------------------------------------------- #


def test_a_steady_wall_like_hold_is_detected_with_full_confidence(
    tmp_path: pathlib.Path,
) -> None:
    write_clip(tmp_path)
    detection = wd.detect_clip(CLIP_ID, data=tmp_path)

    assert detection.clip_id == CLIP_ID
    assert detection.wall_support is True
    assert detection.confidence == pytest.approx(1.0)
    assert len(detection.holds) == 1
    hold = detection.holds[0]
    assert hold.hold_id == 0
    assert hold.frames == 12
    assert hold.duration_s == pytest.approx((12 - 1) * FRAME_MS / 1000.0)
    assert hold.ankle_x_std == pytest.approx(0.0, abs=1e-12)
    assert hold.heel_x_std == pytest.approx(0.0, abs=1e-12)
    assert hold.sway == pytest.approx(0.0, abs=1e-12)
    assert hold.ankle_speed == pytest.approx(0.0, abs=1e-12)
    assert hold.vertical_std == pytest.approx(0.0, abs=1e-12)
    assert hold.foot_angle_std == pytest.approx(0.0, abs=1e-12)
    assert hold.lean == pytest.approx(0.15)
    assert hold.foot_frames == 12
    evidence = detection.evidence
    assert evidence["usable"] is True
    assert evidence["hold_id"] == 0
    assert evidence["hold_frames"] == 12
    assert evidence["foot_frames"] == 12
    assert evidence["holds"] == 1
    assert evidence["holds_used"] == 1
    assert evidence["ankle_x_std"] == pytest.approx(0.0, abs=1e-12)
    assert evidence["sway"] == pytest.approx(0.0, abs=1e-12)
    assert evidence["lean"] == pytest.approx(0.15)
    assert_finite_evidence(evidence)


def test_a_static_vertical_hold_scores_exactly_the_threshold(
    tmp_path: pathlib.Path,
) -> None:
    write_clip(tmp_path, motion="vertical")
    detection = wd.detect_clip(CLIP_ID, data=tmp_path)

    # No lean and no motion: horizontal + vertical + foot cues give 0.35+0.25+0.20.
    assert detection.confidence == pytest.approx(0.8)
    assert detection.wall_support is True


def test_a_swaying_freestanding_hold_is_not_wall_supported(
    tmp_path: pathlib.Path,
) -> None:
    write_clip(tmp_path, motion="noisy")
    detection = wd.detect_clip(CLIP_ID, data=tmp_path)

    assert detection.wall_support is False
    assert detection.confidence < 0.5
    assert detection.evidence["usable"] is True
    assert detection.evidence["sway"] > 0.06
    assert_finite_evidence(detection.evidence)


def test_contact_low_visibility_undetected_and_nan_frames_are_ignored(
    tmp_path: pathlib.Path,
) -> None:
    write_clip(
        tmp_path,
        frames=20,
        contact_frames=(3, 4),
        low_visibility_frames=(7,),
        nan_frames=(8,),
        undetected_frames=(9,),
    )
    detection = wd.detect_clip(CLIP_ID, data=tmp_path)

    assert detection.wall_support is True
    assert detection.confidence == pytest.approx(1.0)
    # 20 frames minus five excluded frames; none of the wild coordinates leak in.
    assert detection.evidence["hold_frames"] == 15
    assert detection.evidence["ankle_x_std"] == pytest.approx(0.0, abs=1e-12)
    assert detection.holds[0].frames == 15


def test_the_best_usable_hold_sets_the_clip_score(tmp_path: pathlib.Path) -> None:
    write_clip(
        tmp_path,
        frames=24,
        motion_for=lambda frame_idx: "noisy" if frame_idx < 12 else "wall",
        hold_ids=[0] * 12 + [1] * 12,
    )
    detection = wd.detect_clip(CLIP_ID, data=tmp_path)

    assert [hold.hold_id for hold in detection.holds] == [0, 1]
    assert detection.holds[0].confidence < 0.5
    assert detection.holds[1].confidence == pytest.approx(1.0)
    assert detection.wall_support is True
    assert detection.evidence["hold_id"] == 1
    assert detection.evidence["holds"] == 2
    assert detection.evidence["holds_used"] == 2


def test_missing_foot_joints_do_not_earn_the_foot_cue(tmp_path: pathlib.Path) -> None:
    joints = (
        "left_ankle",
        "right_ankle",
        "left_heel",
        "right_heel",
        "left_wrist",
        "right_wrist",
    )
    write_clip(tmp_path, motion="vertical", joints=joints)
    detection = wd.detect_clip(CLIP_ID, data=tmp_path)

    assert detection.wall_support is False
    assert detection.confidence == pytest.approx(0.6)
    assert detection.evidence["foot_frames"] == 0
    assert detection.evidence["foot_angle_std"] == pytest.approx(0.0)


def test_missing_heel_joints_leave_no_usable_hold(tmp_path: pathlib.Path) -> None:
    write_clip(
        tmp_path,
        motion="wall",
        joints=("left_ankle", "right_ankle", "left_wrist", "right_wrist"),
    )
    detection = wd.detect_clip(CLIP_ID, data=tmp_path)

    assert detection.wall_support is False
    assert detection.confidence == 0.0
    assert detection.holds == ()
    assert detection.evidence["usable"] is False
    assert detection.evidence["hold_frames"] == 0
    assert_finite_evidence(detection.evidence)


def test_a_single_visible_side_is_enough(tmp_path: pathlib.Path) -> None:
    write_clip(
        tmp_path,
        motion="wall",
        joints=("left_ankle", "left_heel", "left_foot_index", "left_wrist"),
    )
    detection = wd.detect_clip(CLIP_ID, data=tmp_path)

    assert detection.wall_support is True
    assert detection.confidence == pytest.approx(1.0)
    assert detection.evidence["foot_frames"] == 12


def test_a_short_hold_is_not_scored(tmp_path: pathlib.Path) -> None:
    write_clip(tmp_path, frames=12, hold_stop=4)
    detection = wd.detect_clip(CLIP_ID, data=tmp_path)

    assert detection.wall_support is False
    assert detection.confidence == 0.0
    assert detection.holds == ()
    assert detection.evidence["usable"] is False
    assert detection.evidence["holds"] == 1
    assert detection.evidence["holds_used"] == 0


def test_a_clip_with_no_hold_phase_is_a_finite_negative(tmp_path: pathlib.Path) -> None:
    write_clip(tmp_path, frames=12, hold_stop=0)
    detection = wd.detect_clip(CLIP_ID, data=tmp_path)

    assert detection.wall_support is False
    assert detection.confidence == 0.0
    assert detection.holds == ()
    assert detection.evidence["holds"] == 0
    assert detection.evidence["holds_used"] == 0
    assert detection.evidence["usable"] is False
    assert_finite_evidence(detection.evidence)


def test_missing_files_raise_errors_that_name_the_missing_stage(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="athlete keypoints"):
        wd.detect_clip("missing00001", data=tmp_path)

    write_clip(tmp_path)
    (tmp_path / "phases" / "mediapipe" / f"{CLIP_ID}.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="phases"):
        wd.detect_clip(CLIP_ID, data=tmp_path)

    write_clip(tmp_path)
    sidecar = tmp_path / "processed" / "mediapipe" / f"{CLIP_ID}.json"
    sidecar.write_text(
        json.dumps({"clip_id": CLIP_ID, "usable": False, "unusable_reason": "too short"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="too short"):
        wd.detect_clip(CLIP_ID, data=tmp_path)


def test_invalid_body_length_is_rejected(tmp_path: pathlib.Path) -> None:
    write_clip(tmp_path)
    keypoints = postprocess.read_clip(wd.keypoints_path(tmp_path, CLIP_ID))
    phases = pd.read_parquet(tmp_path / "phases" / "mediapipe" / f"{CLIP_ID}.parquet")
    with pytest.raises(ValueError, match="body length"):
        wd.detect_table(keypoints, phases, 0.0, CLIP_ID)


# --------------------------------------------------------------------------- #
# Catalogue and comparison
# --------------------------------------------------------------------------- #


def test_has_wall_note_is_case_insensitive() -> None:
    assert wd.has_wall_note("Feet against the WALL") is True
    assert wd.has_wall_note("freestanding") is False


def test_read_catalogue_keeps_skill_and_skips_blank_ids(tmp_path: pathlib.Path) -> None:
    path = write_catalogue(
        tmp_path / "catalogue.csv",
        [
            ("a", "a.mp4", "line", "wall contact"),
            ("", "blank.mp4", "line", "wall"),
            ("b", "b.mp4", "straddle", ""),
        ],
    )
    entries = wd.read_catalogue(path)
    assert [entry.clip_id for entry in entries] == ["a", "b"]
    assert entries[0].skill == "line"
    assert entries[0].notes == "wall contact"
    assert entries[1].skill == "straddle"

    with pytest.raises(FileNotFoundError, match="catalogue"):
        wd.read_catalogue(tmp_path / "missing.csv")


def test_compare_scores_wall_notes_and_freestanding_line_but_ignores_other_skills(
    tmp_path: pathlib.Path,
) -> None:
    write_clip(tmp_path, "w1", motion="wall")
    write_clip(tmp_path, "f1", motion="wall")
    write_clip(tmp_path, "w2", motion="noisy")
    write_clip(tmp_path, "f2", motion="noisy")
    catalogue = [
        wd.CatalogueEntry("w1", "w1.mp4", "against WALL", "line"),
        wd.CatalogueEntry("f1", "f1.mp4", "", "line"),
        wd.CatalogueEntry("w2", "w2.mp4", "wall contact", "line"),
        wd.CatalogueEntry("f2", "f2.mp4", "", "line"),
        wd.CatalogueEntry("other", "other.mp4", "", "straddle"),
    ]
    detections = [
        wd.detect_clip(clip_id, data=tmp_path) for clip_id in ("w1", "f1", "w2", "f2")
    ]
    comparison = wd.compare(catalogue, detections)

    assert [clip.clip_id for clip in comparison.clips] == ["w1", "f1", "w2", "f2"]
    assert [clip.outcome for clip in comparison.clips] == ["TP", "FP", "FN", "TN"]
    assert [clip.clip_id for clip in wd.false_positives(comparison.clips)] == ["f1"]
    assert [clip.clip_id for clip in wd.false_negatives(comparison.clips)] == ["w2"]
    assert [clip_id for clip_id, _ in comparison.ignored] == ["other"]
    assert comparison.unmeasured == ()
    assert comparison.catalogue_clips == 5
    counts = wd.confusion(comparison.clips)
    assert (counts.tp, counts.fp, counts.fn, counts.tn) == (1, 1, 1, 1)
    assert counts.precision == pytest.approx(0.5)
    assert counts.recall == pytest.approx(0.5)
    assert counts.f1 == pytest.approx(0.5)


def test_compare_records_errors_and_missing_detections_as_unmeasured() -> None:
    catalogue = [
        wd.CatalogueEntry("w1", "w1.mp4", "wall", "line"),
        wd.CatalogueEntry("f1", "f1.mp4", "", "line"),
        wd.CatalogueEntry("other", "other.mp4", "", "straddle"),
    ]
    detection = wd.Detection(
        clip_id="w1", wall_support=True, confidence=0.9, evidence={"usable": True}
    )
    comparison = wd.compare(
        catalogue,
        {"w1": detection},
        errors={"f1": "ValueError: sidecar missing body length"},
    )
    assert [clip.clip_id for clip in comparison.clips] == ["w1"]
    assert comparison.unmeasured == (("f1", "ValueError: sidecar missing body length"),)
    assert [clip_id for clip_id, _ in comparison.ignored] == ["other"]


def test_render_report_includes_metrics_disagreements_and_unmeasured_clips() -> None:
    comparison = wd.Comparison(
        clips=(
            wd.ClipValidation("w1", "w1.mp4", True, True, 0.95, "wall"),
            wd.ClipValidation("f1", "f1.mp4", True, False, 0.91, ""),
            wd.ClipValidation("w2", "w2.mp4", False, True, 0.22, "wall"),
            wd.ClipValidation("f2", "f2.mp4", False, False, 0.05, ""),
        ),
        unmeasured=(("u1", "missing phases"),),
        ignored=(("other", "outside evaluation set"),),
        catalogue_clips=6,
    )
    report = wd.render_report(comparison)

    assert report.startswith("# Wall-support detection validated")
    assert "- Evaluated 4 of 6 catalogue clips; 1 could not be evaluated" in report
    assert "1 catalogue clips are outside the evaluation set" in report
    assert "| evaluated set | clips | TP | FP | FN | TN | precision | recall | F1 |" in report
    assert "| Evaluated clips | 4 | 1 | 1 | 1 | 1 | 0.500 | 0.500 | 0.500 |" in report
    assert "### False positives (1)" in report
    assert "`f1`" in report
    assert "### False negatives (1)" in report
    assert "`w2`" in report
    assert "## Unevaluated clips" in report
    assert "`u1`" in report
    assert "missing phases" in report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_main_evaluates_synthetic_clips_and_writes_the_report(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "data"
    write_clip(data, "wall00000001", motion="wall")
    write_clip(data, "free00000001", motion="noisy")
    write_catalogue(
        data / "catalogue.csv",
        [
            ("wall00000001", "wall.mp4", "line", "wall contact"),
            ("free00000001", "free.mp4", "line", ""),
            ("other0000001", "other.mp4", "straddle", ""),
        ],
    )
    code = wd.main(["--data", str(data)])
    captured = capsys.readouterr().out

    assert code == 0
    report_path = data / "reports" / "wall_validation.md"
    assert report_path.is_file()
    assert f"wrote {report_path}" in captured
    assert "evaluated 2 of 3 clips: precision=1.000 recall=1.000 f1=1.000" in captured
    report = report_path.read_text(encoding="utf-8")
    assert "wall00000001" not in report  # true positives are not listed as disagreements
    assert "free00000001" not in report
    assert "2 of 3 catalogue clips" in report
    assert "## Limitations" in report
    assert list((data / "reports").glob(".*.tmp")) == []


def test_main_returns_two_when_the_catalogue_is_missing(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "empty"
    code = wd.main(["--data", str(data)])
    captured = capsys.readouterr().out

    assert code == 2
    assert "wall_detect:" in captured
    assert "no catalogue" in captured
    assert not (data / "reports").exists()


def test_main_uses_explicit_catalogue_and_output_paths(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "data"
    write_clip(data, "wall00000001", motion="wall")
    catalogue = write_catalogue(
        tmp_path / "custom" / "clips.csv",
        [("wall00000001", "wall.mp4", "line", "wall contact")],
    )
    out_path = tmp_path / "custom" / "report.md"
    code = wd.main(
        ["--data", str(data), "--catalogue", str(catalogue), "--out", str(out_path)]
    )
    captured = capsys.readouterr().out

    assert code == 0
    assert out_path.is_file()
    assert f"wrote {out_path}" in captured
    assert not (data / "reports" / "wall_validation.md").exists()
    assert "evaluated 1 of 1 clips" in captured


def test_main_records_a_broken_clip_without_aborting_the_batch(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "data"
    write_clip(data, "wall00000001", motion="wall")
    write_catalogue(
        data / "catalogue.csv",
        [
            ("wall00000001", "wall.mp4", "line", "wall contact"),
            ("broken000001", "broken.mp4", "line", ""),
        ],
    )
    code = wd.main(["--data", str(data)])
    captured = capsys.readouterr().out

    assert code == 0
    assert "evaluated 1 of 2 clips" in captured
    report = (data / "reports" / "wall_validation.md").read_text(encoding="utf-8")
    assert "## Unevaluated clips" in report
    assert "`broken000001`" in report
    assert "FileNotFoundError" in report


def test_main_defaults_to_handstand_data_env_and_parser_defaults(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = wd.build_arg_parser().parse_args([])
    assert args.data is None
    assert args.catalogue is None
    assert args.out is None

    data = tmp_path / "envdata"
    write_clip(data, "wall00000001", motion="wall")
    write_catalogue(
        data / "catalogue.csv",
        [("wall00000001", "wall.mp4", "line", "wall contact")],
    )
    monkeypatch.setenv("HANDSTAND_DATA", str(data))
    code = wd.main([])
    captured = capsys.readouterr().out

    assert code == 0
    assert (data / "reports" / "wall_validation.md").is_file()
    assert "evaluated 1 of 1 clips" in captured
