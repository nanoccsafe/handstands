"""Tests for :mod:`handstand.fault_candidates`.

Synthetic clips, feature tables, hold labels and tiny generated videos; nothing
here reads the real data tree or videos.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import pathlib

import cv2
import numpy as np
import pandas as pd
import pytest

from handstand import catalogue as catalogue_module
from handstand import fault_candidates, fault_windows, score
from handstand import features as ft

CLIP_REV = "111111111111"
CLIP_NEG = "222222222222"
CLIP_FULL = "333333333333"
CLIP_QUEUED = "444444444444"
CLIP_SHORT = "555555555555"
CLIP_TOO_SHORT = "666666666666"
CLIP_SKILL = "777777777777"
CLIP_PIKE = "888888888888"
CLIP_BANANA = "999999999999"
CLIP_SHOULDER = "aaaaaaaaaaaa"
CLIP_KNEE = "bbbbbbbbbbbb"

WIDTH = 64
HEIGHT = 96
FPS = 30
FRAMES = 80
FRAME_STEP = 3

GOOD: dict[str, tuple[float, float]] = {
    "off_shoulder": (0.0, 0.03),
    "off_hip": (0.0, 0.03),
    "off_knee": (0.0, 0.04),
    "off_ankle": (0.0, 0.05),
    "line_deviation": (0.05, 0.03),
    "body_angle": (0.0, 3.0),
    "shoulder_angle": (178.0, 4.0),
    "hip_angle": (176.0, 3.0),
    "knee_angle": (179.0, 2.0),
    "elbow_angle": (175.0, 4.0),
    "banana": (0.02, 0.03),
    "head": (18.0, 6.0),
    "leg_separation": (3.0, 4.0),
    "hand_width": (0.4, 0.05),
    "com_forward": (0.01, 0.02),
    "com_sway_sd": (0.02, 0.01),
    "hip_angle_sd": (1.0, 0.5),
}

DEFAULT_FEATURES: dict[str, object] = {
    "phase": "hold",
    "hold_id": 0,
    "valid": True,
    "side_view": True,
    "facing_sign": 1.0,
    "com_u": 0.0,
    "com_v": 0.75,
    "com_complete": True,
    "balance_zone": "ok",
    "off_shoulder": 0.0,
    "off_hip": 0.0,
    "off_knee": 0.0,
    "off_ankle": 0.0,
    "line_deviation": 0.05,
    "body_angle": 0.0,
    "shoulder_angle": 175.0,
    "hip_angle": 175.0,
    "knee_angle": 175.0,
    "elbow_angle": 175.0,
    "banana": 0.0,
    "head": 18.0,
    "leg_separation": 3.0,
    "hand_width": 0.4,
    "com_forward": 0.01,
}

REQUIRED_TASK_DATA = {
    "image",
    "info",
    "window_key",
    "clip_id",
    "hold_id",
    "start_ms",
    "end_ms",
    "duration_s",
    "score",
    "selection",
    "session_date",
    "athlete",
}

CATALOGUE_COLUMNS = catalogue_module.COLUMNS
HOLD_SUMMARY_COLUMNS = (
    "clip_id",
    "hold_id",
    "hold_start_ms",
    "hold_end_ms",
    "hold_duration_s",
)
HOLD_LABEL_COLUMNS = (
    "clip_id",
    "hold_id",
    "shape",
    "predicted_shape",
    "agreed",
    "labeled_at",
)


def write_csv(
    path: pathlib.Path, columns: tuple[str, ...], rows: list[dict[str, object]]
) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            full = {column: "" for column in columns}
            full.update(row)
            writer.writerow(full)
    return path


def write_video(path: pathlib.Path) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT)
    )
    assert writer.isOpened(), f"cv2.VideoWriter could not open {path}"
    for index in range(FRAMES):
        writer.write(np.full((HEIGHT, WIDTH, 3), index * FRAME_STEP, np.uint8))
    writer.release()
    return path


def reference_payload() -> dict[str, object]:
    return {
        "schema": score.REFERENCE_SCHEMA,
        "version": score.REFERENCE_VERSION,
        "signs": score.REFERENCE_SIGNS,
        "built_from": "the tests' inline reference",
        "n_holds": 42,
        "features": {
            name: {"mean": mean, "sd": sd, "n": 42}
            for name, (mean, sd) in GOOD.items()
            if name in score.SCORE_FEATURES
        },
    }


def frame_table(**overrides: object) -> pd.DataFrame:
    defaults = dict(DEFAULT_FEATURES)
    defaults.update(overrides)
    data: dict[str, object] = {
        "frame_idx": np.arange(FRAMES),
        "t_ms": np.arange(FRAMES) * 20,
    }
    for name in (
        "phase",
        "hold_id",
        "valid",
        "side_view",
        *ft.FEATURE_NAMES,
        *ft.COM_COLUMNS,
    ):
        value = defaults[name]
        data[name] = np.full(FRAMES, value)
    return pd.DataFrame(data)


def write_clip_features(
    data: pathlib.Path, clip_id: str, **overrides: object
) -> pathlib.Path:
    path = ft.output_dir(data, "mediapipe") / f"{clip_id}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_table(**overrides).to_parquet(path, index=False)
    return path


def label_row(
    clip_id: str,
    *,
    hold_id: int = 0,
    start_ms: int = 0,
    end_ms: int = 2000,
    faults: tuple[str, ...] = (),
    none: bool = False,
) -> dict[str, object]:
    row: dict[str, object] = {
        "clip_id": clip_id,
        "hold_id": hold_id,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "labeled_at": "2026-01-01T00:00:00Z",
    }
    for fault in fault_windows.FAULTS:
        row[fault] = "true" if fault in faults else "false"
    row[fault_windows.NONE] = "true" if none else "false"
    return row


@pytest.fixture
def workspace(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Eleven synthetic clips covering reviewed, queued and every source."""
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    # clip_id -> (filename, skill, end_ms, shape, label refresh is separate)
    clips = {
        CLIP_REV: ("rev.avi", "line", 2000, "line"),
        CLIP_NEG: ("neg.avi", "line", 2000, "line"),
        CLIP_FULL: ("full.avi", "line", 2000, "line"),
        CLIP_QUEUED: ("queued.avi", "line", 2000, "line"),
        CLIP_SHORT: ("short.avi", "line", 1200, "line"),
        CLIP_TOO_SHORT: ("too_short.avi", "line", 800, "line"),
        CLIP_SKILL: ("skill.avi", "line", 2000, "straddle"),
        CLIP_PIKE: ("shape_pike.avi", "pike", 500, "pike"),
        CLIP_BANANA: ("banana.avi", "line", 2000, "tuck"),
        CLIP_SHOULDER: ("shoulder.avi", "line", 2000, "tuck"),
        CLIP_KNEE: ("knee.avi", "line", 2000, "tuck"),
    }
    feature_overrides: dict[str, dict[str, object]] = {
        CLIP_REV: {"hip_angle": 50.0},
        CLIP_NEG: {"hip_angle": 175.0},
        CLIP_QUEUED: {"hip_angle": 40.0},
        CLIP_TOO_SHORT: {"hip_angle": 45.0},
        CLIP_SHORT: {"hip_angle": 150.0, "elbow_angle": 140.0},
        CLIP_SKILL: {"elbow_angle": 130.0},
        CLIP_PIKE: {"hip_angle": 60.0},
        CLIP_BANANA: {"banana": -0.45},
        CLIP_SHOULDER: {"shoulder_angle": 110.0},
        CLIP_KNEE: {"knee_angle": 110.0},
    }

    catalogue_rows = []
    summary_rows = []
    label_rows = []
    for clip_id, (filename, skill, end_ms, shape) in clips.items():
        write_video(videos / filename)
        write_clip_features(data, clip_id, **feature_overrides.get(clip_id, {}))
        catalogue_rows.append(
            {
                "clip_id": clip_id,
                "filename": filename,
                "session_date": "2026-01-01",
                "duration_s": FRAMES / FPS,
                "skill": skill,
            }
        )
        summary_rows.append(
            {
                "clip_id": clip_id,
                "hold_id": 0,
                "hold_start_ms": 0,
                "hold_end_ms": end_ms,
                "hold_duration_s": round(end_ms / 1000.0, 3),
            }
        )
        label_rows.append(
            {
                "clip_id": clip_id,
                "hold_id": 0,
                "shape": shape,
                "predicted_shape": shape,
                "agreed": "true",
            }
        )

    write_csv(data / "catalogue.csv", CATALOGUE_COLUMNS, catalogue_rows)
    write_csv(
        ft.output_dir(data, "mediapipe") / ft.HOLD_SUMMARY_NAME,
        HOLD_SUMMARY_COLUMNS,
        summary_rows,
    )
    write_csv(
        data / "labels" / "hold_shapes.csv", HOLD_LABEL_COLUMNS, label_rows
    )
    write_csv(
        data / "labels" / "fault_windows.csv",
        fault_windows.LABEL_COLUMNS,
        [
            label_row(CLIP_REV, faults=("pike",)),
            label_row(CLIP_NEG, none=True),
        ],
    )
    # A first-pass task that was queued but never reviewed still must not be
    # duplicated by the candidate pass.
    queued = {column: "" for column in fault_windows.MANIFEST_COLUMNS}
    queued.update(
        {
            "image": "queued.jpg",
            "window_key": fault_windows.window_key(CLIP_QUEUED, 0, 0, 2000),
            "clip_id": CLIP_QUEUED,
            "hold_id": 0,
            "origin": "hold",
            "start_ms": 0,
            "end_ms": 2000,
            "duration_s": 2.0,
            "score": 50.0,
            "selection": "random",
            "session_date": "2026-01-01",
        }
    )
    write_csv(
        fault_windows.manifest_path(data),
        fault_windows.MANIFEST_COLUMNS,
        [queued],
    )
    ref_path = data / "references" / "reference-line.json"
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    ref_path.write_text(json.dumps(reference_payload()), encoding="utf-8")
    return data, videos


def manifest_rows(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def by_clip(windows: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    return {str(window["clip_id"]): window for window in windows}


def test_candidate_pool_sources_exclude_reviewed_and_queued(
    workspace: tuple[pathlib.Path, pathlib.Path],
) -> None:
    data, _videos = workspace

    windows = fault_candidates.candidate_windows(data=data)
    indexed = by_clip(windows)

    assert len(windows) == 7
    assert CLIP_REV not in indexed
    assert CLIP_NEG not in indexed
    assert CLIP_QUEUED not in indexed
    assert CLIP_TOO_SHORT not in indexed

    assert indexed[CLIP_FULL]["sources"] == (
        fault_candidates.SOURCE_LINE_FULL,
        fault_candidates.SOURCE_CATALOGUE_LINE,
    )
    assert indexed[CLIP_SHORT]["sources"] == (
        fault_candidates.SOURCE_LINE_SHORT,
        fault_candidates.SOURCE_CATALOGUE_LINE,
    )
    assert indexed[CLIP_SKILL]["sources"] == (fault_candidates.SOURCE_CATALOGUE_LINE,)
    assert indexed[CLIP_PIKE]["sources"] == (fault_candidates.SOURCE_SHAPE_PIKE,)
    assert indexed[CLIP_PIKE]["shape_pike"] is True
    assert indexed[CLIP_BANANA]["sources"] == (fault_candidates.SOURCE_CATALOGUE_LINE,)
    assert indexed[CLIP_PIKE]["duration_s"] == pytest.approx(0.5)

    relaxed = fault_candidates.candidate_windows(data=data, min_duration=2.0)
    relaxed_clips = {str(window["clip_id"]) for window in relaxed}
    assert CLIP_SHORT not in relaxed_clips
    assert CLIP_PIKE in relaxed_clips
    assert CLIP_FULL in relaxed_clips


def test_prelabel_ranks_dedupes_renders_tasks_and_report(
    workspace: tuple[pathlib.Path, pathlib.Path],
    tmp_path: pathlib.Path,
) -> None:
    data, videos = workspace
    labels_before = fault_windows.labels_path(data).read_text(encoding="utf-8")
    config = tmp_path / "fault_windows_config.xml"
    when = dt.datetime(2026, 1, 2, 3, 4, 5)

    report = fault_candidates.prelabel(
        data=data,
        videos=videos,
        per_fault=3,
        when=when,
        config_path=config,
    )

    assert report.pool == 7
    assert report.source_counts == {
        fault_candidates.SOURCE_LINE_FULL: 1,
        fault_candidates.SOURCE_LINE_SHORT: 1,
        fault_candidates.SOURCE_CATALOGUE_LINE: 6,
        fault_candidates.SOURCE_SHAPE_PIKE: 1,
    }
    assert report.reviewed_count == 2
    assert report.excluded_reviewed == 2
    assert report.excluded_queued == 1
    assert fault_windows.labels_path(data).read_text(encoding="utf-8") == labels_before

    tasks = json.loads(report.json_path.read_text(encoding="utf-8"))
    assert report.json_path == fault_candidates.tasks_path(data)
    keys = [task["data"]["window_key"] for task in tasks]
    assert len(keys) == len(set(keys))
    assert len(tasks) == 7
    for task in tasks:
        assert REQUIRED_TASK_DATA <= set(task["data"])
        assert task["data"]["image"].startswith(
            "/data/local-files/?d=label_frames_faults/"
        )
        assert (report.frames_dir / f"{task['data']['window_key']}.jpg").is_file()

    task_by_clip = {task["data"]["clip_id"]: task for task in tasks}
    assert CLIP_REV not in task_by_clip
    assert CLIP_QUEUED not in task_by_clip
    assert CLIP_TOO_SHORT not in task_by_clip

    short = task_by_clip[CLIP_SHORT]["data"]
    assert {"pike", "bent_arms"} <= set(short["faults"])
    assert "pike:hip_angle" in short["heuristics"]
    assert "bent_arms:elbow_angle" in short["heuristics"]
    assert "pike:hip_angle" in short["selection"]

    pike = task_by_clip[CLIP_PIKE]["data"]
    assert pike["shape_pike"] is True
    assert "shape-pike" in pike["selection"]
    assert "shape-pike" in pike["info"]
    assert pike["faults"] == ["pike"]
    assert pike["heuristics"] == ["pike:shape-pike"]

    banana = task_by_clip[CLIP_BANANA]["data"]
    assert "banana" in banana["faults"]
    assert "banana:banana" in banana["heuristics"]
    assert "banana" in banana["info"]

    shoulder = task_by_clip[CLIP_SHOULDER]["data"]
    assert "closed_shoulders" in shoulder["faults"]
    assert "closed_shoulders:shoulder_angle" in shoulder["heuristics"]

    knee = task_by_clip[CLIP_KNEE]["data"]
    assert "knee_bend" in knee["faults"]
    assert "knee_bend:knee_angle" in knee["heuristics"]

    skill = task_by_clip[CLIP_SKILL]["data"]
    assert "bent_arms:elbow_angle" in skill["heuristics"]
    assert fault_candidates.SOURCE_CATALOGUE_LINE in skill["sources"]

    full = task_by_clip[CLIP_FULL]["data"]
    assert fault_candidates.SOURCE_LINE_FULL in full["sources"]

    rows = manifest_rows(report.manifest)
    assert len(rows) == len(tasks)
    assert list(rows[0]) == list(fault_candidates.CANDIDATE_COLUMNS)
    pike_row = next(row for row in rows if row["clip_id"] == CLIP_PIKE)
    assert pike_row["shape_pike"] == "true"
    assert "shape-pike" in pike_row["sources"]
    assert "pike:shape-pike" in pike_row["heuristics"]

    assert report.faults["pike"].shape_pike_selected == 1
    assert report.faults["pike"].selected == 3
    assert report.faults["banana"].selected == 3

    validation = report.validation["pike"]
    assert validation.positives == 1
    assert validation.true_positives == 1
    assert validation.false_positives == 0
    assert validation.precision == pytest.approx(1.0)
    assert validation.recall == pytest.approx(1.0)

    expected_report = data / "reports" / "fault_candidates" / "2026-01-02.md"
    assert report.report == expected_report
    assert expected_report.is_file()
    text = expected_report.read_text(encoding="utf-8")
    assert "# Fault candidates report" in text
    for fault in fault_candidates.RARE_FAULTS:
        assert fault in text
    assert "threshold precision" in text
    assert "shape-pike" in text
    assert "pike:shape-pike" in text
    assert config.is_file()


def test_cli_prelabel_prints_summary(
    workspace: tuple[pathlib.Path, pathlib.Path],
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data, videos = workspace
    config = tmp_path / "cli_config.xml"

    code = fault_candidates.main(
        [
            "prelabel",
            "--data",
            str(data),
            "--videos",
            str(videos),
            "--per-fault",
            "2",
            "--min-duration",
            "1",
            "--config",
            str(config),
        ]
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "fault-candidate window(s)" in out
    assert "pike=2" in out
    assert fault_candidates.tasks_path(data).is_file()
    assert config.is_file()
