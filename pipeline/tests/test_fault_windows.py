"""Tests for :mod:`handstand.fault_windows`.

Nothing here touches the real videos or data: the data directory is built in
``tmp_path`` from small CSV/parquet fixtures and generated MJPEG clips whose
flat grey frames encode the frame index, so a strip proves the right frames
were chosen. All scores come from an inline synthetic reference.
"""

from __future__ import annotations

import csv
import json
import pathlib
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pandas as pd
import pytest

from handstand import catalogue as catalogue_module
from handstand import fault_windows, score
from handstand import features as ft

CLIP_A = "aaaaaaaaaaaa"
CLIP_B = "bbbbbbbbbbbb"
CLIP_C = "cccccccccccc"
SHORT_CLIP = "dddddddddddd"
ATHLETE_CLIP = "eeeeeeeeeeee"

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
    "com_forward": (0.01, 0.02),
    "com_sway_sd": (0.02, 0.01),
    "hip_angle_sd": (1.0, 0.5),
}
MEDIAN_FEATURES = tuple(
    name for name in score.SCORE_FEATURES if name not in ("com_sway_sd", "hip_angle_sd")
)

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
CATALOGUE_COLUMNS = (*catalogue_module.COLUMNS, "athlete")


# --------------------------------------------------------------------------- #
# Synthetic inputs
# --------------------------------------------------------------------------- #


def spread(mean: float, sd: float, frames: int = FRAMES) -> list[float]:
    if frames < 2:
        return [mean] * frames
    steps = np.arange(frames, dtype=float) - (frames - 1) / 2
    steps = steps / float(np.std(steps))
    return [float(mean + sd * step) for step in steps]


def frame_table(**overrides: object) -> pd.DataFrame:
    """A features table of FRAMES rows at the inline GOOD means by default."""
    defaults: dict[str, object] = {
        "phase": "hold",
        "hold_id": 0,
        "valid": True,
        "side_view": True,
        "facing_sign": 1.0,
        "com_u": 0.0,
        "com_v": 0.75,
        "com_complete": True,
        "balance_zone": "ok",
        "hand_width": 0.4,
        **{name: GOOD[name][0] for name in MEDIAN_FEATURES},
        "com_forward": spread(GOOD["com_forward"][0], GOOD["com_sway_sd"][0]),
        "hip_angle": spread(GOOD["hip_angle"][0], GOOD["hip_angle_sd"][0]),
    }
    defaults.update(overrides)
    data: dict[str, object] = {
        "frame_idx": np.arange(FRAMES),
        # 20 ms spacing keeps all 80 synthetic frames inside a 2 s hold, so the
        # spreads below are measured over the whole hold rather than truncated.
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
        if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
            data[name] = value
        else:
            data[name] = np.full(FRAMES, value)
    return pd.DataFrame(data)


def reference_payload(
    features: dict[str, tuple[float, float]] | None = None,
) -> dict[str, object]:
    entries = GOOD if features is None else features
    return {
        "schema": score.REFERENCE_SCHEMA,
        "version": score.REFERENCE_VERSION,
        "signs": score.REFERENCE_SIGNS,
        "built_from": "the tests' inline reference",
        "n_holds": 42,
        "features": {
            name: {"mean": mean, "sd": sd, "n": 42}
            for name, (mean, sd) in entries.items()
        },
    }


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


def write_catalogue(path: pathlib.Path, rows: list[dict[str, object]]) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(CATALOGUE_COLUMNS), lineterminator="\n"
        )
        writer.writeheader()
        for row in rows:
            full = {column: "" for column in CATALOGUE_COLUMNS}
            full["missing"] = "false"
            full.update(row)
            writer.writerow(full)
    return path


def write_clip_features(
    data: pathlib.Path, clip_id: str, **overrides: object
) -> pathlib.Path:
    path = ft.output_dir(data, "mediapipe") / f"{clip_id}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_table(**overrides).to_parquet(path, index=False)
    return path


def hold_row(
    clip_id: str, hold_id: int, start_ms: int, end_ms: int
) -> dict[str, object]:
    return {
        "clip_id": clip_id,
        "hold_id": hold_id,
        "hold_start_ms": start_ms,
        "hold_end_ms": end_ms,
        "hold_duration_s": round((end_ms - start_ms) / 1000.0, 3),
    }


def write_reviewed_labels(
    data: pathlib.Path, rows: list[dict[str, object]]
) -> pathlib.Path:
    return write_csv(
        fault_windows.labels_path(data),
        fault_windows.LABEL_COLUMNS,
        rows,
    )


@pytest.fixture
def workspace(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Four generated clips: three 2 s line holds and one 0.2 s short hold."""
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    entries = [
        (CLIP_A, "a.avi", "2026-01-01", {}),
        (CLIP_B, "b.avi", "2026-01-02", {"banana": 0.20}),
        (CLIP_C, "c.avi", "2026-01-03", {"body_angle": 18.0}),
        (SHORT_CLIP, "s.avi", "2026-01-04", {}),
    ]
    catalogue_rows = []
    summary_rows = []
    label_rows = []
    for clip_id, filename, session, overrides in entries:
        write_video(videos / filename)
        write_clip_features(data, clip_id, **overrides)
        catalogue_rows.append(
            {
                "clip_id": clip_id,
                "filename": filename,
                "session_date": session,
                "duration_s": FRAMES / FPS,
                "athlete": {CLIP_A: "alice", CLIP_B: "bob"}.get(clip_id, ""),
            }
        )
        end_ms = 200 if clip_id == SHORT_CLIP else 2000
        summary_rows.append(hold_row(clip_id, 0, 0, end_ms))
        label_rows.append(
            {
                "clip_id": clip_id,
                "hold_id": 0,
                "shape": "line",
                "predicted_shape": "line",
                "agreed": "true",
            }
        )
    write_catalogue(data / "catalogue.csv", catalogue_rows)
    write_csv(
        ft.output_dir(data, "mediapipe") / ft.HOLD_SUMMARY_NAME,
        HOLD_SUMMARY_COLUMNS,
        summary_rows,
    )
    write_csv(
        data / "labels" / "hold_shapes.csv",
        HOLD_LABEL_COLUMNS,
        label_rows,
    )
    ref_path = data / "references" / "reference-line.json"
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    ref_path.write_text(json.dumps(reference_payload()), encoding="utf-8")
    return data, videos


def run_prelabel(
    data: pathlib.Path,
    videos: pathlib.Path,
    tmp_path: pathlib.Path,
    **kwargs: object,
) -> fault_windows.PrelabelReport:
    return fault_windows.prelabel(
        data=data,
        videos=videos,
        config_path=tmp_path / "fault_windows_config.xml",
        **kwargs,
    )


def annotation(choices: list[str], labeled_at: str) -> dict[str, object]:
    return {
        "result": [
            {
                "type": "choices",
                "from_name": fault_windows.CHOICE_NAME,
                "to_name": fault_windows.IMAGE_NAME,
                "value": {"choices": choices},
            }
        ],
        "updated_at": labeled_at,
    }


def export_task(
    clip_id: str | None,
    hold_id: object,
    start_ms: int,
    end_ms: int,
    annotations: list[dict[str, object]],
) -> dict[str, object]:
    task_data: dict[str, object] = {
        "hold_id": hold_id,
        "start_ms": start_ms,
        "end_ms": end_ms,
    }
    if clip_id is not None:
        task_data["clip_id"] = clip_id
    return {"data": task_data, "annotations": annotations}


def manifest_rows(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# --------------------------------------------------------------------------- #
# Scoring and selection
# --------------------------------------------------------------------------- #


def test_score_window_uses_the_inline_reference_and_reports_unscored() -> None:
    ref = score.Reference(
        features={name: (mean, sd, 42) for name, (mean, sd) in GOOD.items()},
        n_holds=42,
        built_from="test",
    )
    window = {
        "clip_id": CLIP_A,
        "hold_id": 0,
        "start_ms": 0,
        "end_ms": 2000,
        "duration_s": 2.0,
    }

    at_means, reason = fault_windows.score_window(frame_table(), window, ref)
    assert at_means is not None and reason == ""
    assert at_means["score"] == 100.0
    assert at_means["clip_id"] == CLIP_A

    shifted, _ = fault_windows.score_window(
        frame_table(banana=0.20), window, ref
    )
    assert shifted is not None
    assert shifted["score"] < at_means["score"]

    too_few, reason = fault_windows.score_window(
        frame_table(valid=False), window, ref
    )
    assert too_few is None
    assert reason


def test_score_windows_skips_a_clip_without_its_feature_parquet(
    workspace: tuple[pathlib.Path, pathlib.Path],
) -> None:
    data, _videos = workspace
    ref = score.load_reference(fault_windows.reference_path(data))
    windows = [
        {
            "clip_id": CLIP_A,
            "hold_id": 0,
            "start_ms": 0,
            "end_ms": 2000,
            "duration_s": 2.0,
            "session_date": "2026-01-01",
            "athlete": "",
        },
        {
            "clip_id": "ffffffffffff",
            "hold_id": 0,
            "start_ms": 0,
            "end_ms": 2000,
            "duration_s": 2.0,
        },
    ]

    report = fault_windows.score_windows(windows, ref, data=data)

    assert [item["clip_id"] for item in report.windows] == [CLIP_A]
    assert report.unscored == 0
    assert [clip for clip, _ in report.skipped] == ["ffffffffffff"]
    assert "no feature table" in report.skipped[0][1]


def test_select_windows_takes_extremes_and_random_round_robin_by_session() -> None:
    scored = []
    for index, clip_id in enumerate((CLIP_A, CLIP_B, CLIP_C, SHORT_CLIP)):
        for hold_id in range(3):
            scored.append(
                {
                    "clip_id": clip_id,
                    "hold_id": hold_id,
                    "start_ms": 0,
                    "end_ms": 2000,
                    "duration_s": 2.0,
                    "score": float(index * 10 + hold_id),
                    "session_date": f"2026-01-0{index + 1}",
                    "athlete": "",
                }
            )

    selected = fault_windows.select_windows(
        scored, target=8, seed=7, extreme_fraction=0.5
    )

    assert len(selected) == 8
    assert len({fault_windows._item_key(item) for item in selected}) == 8
    counts = {name: 0 for name in fault_windows.SELECTIONS}
    for item in selected:
        counts[item["selection"]] += 1
    # round(8 * 0.5) = 4 extremes: 2 low, 2 high, then 4 random.
    assert counts == {"low": 2, "high": 2, "random": 4}
    # One low from each of the two lowest-sorted sessions, never two from one.
    low = [item for item in selected if item["selection"] == "low"]
    assert {item["session_date"] for item in low} == {"2026-01-01", "2026-01-02"}
    # High takes the highest per remaining session round-robin.
    high = [item for item in selected if item["selection"] == "high"]
    assert {item["session_date"] for item in high} == {"2026-01-01", "2026-01-02"}
    # Deterministic for the same seed.
    again = fault_windows.select_windows(
        scored, target=8, seed=7, extreme_fraction=0.5
    )
    assert [fault_windows._item_key(item) for item in selected] == [
        fault_windows._item_key(item) for item in again
    ]
    # Selected output is sorted deterministically.
    assert selected == sorted(selected, key=fault_windows._order_key)


def test_select_windows_round_robins_athlete_groups_and_excludes_reviewed() -> None:
    scored = []
    for athlete, base in (("alice", 0.0), ("bob", 100.0)):
        for hold_id, offset in ((0, 0.0), (1, 1.0)):
            scored.append(
                {
                    "clip_id": CLIP_A if athlete == "alice" else CLIP_B,
                    "hold_id": hold_id,
                    "start_ms": 0,
                    "end_ms": 2000,
                    "duration_s": 2.0,
                    "score": base + offset,
                    "session_date": "2026-01-01",
                    "athlete": athlete,
                }
            )

    selected = fault_windows.select_windows(
        scored, target=4, seed=0, extreme_fraction=1.0
    )
    low = {item["athlete"] for item in selected if item["selection"] == "low"}
    high = {item["athlete"] for item in selected if item["selection"] == "high"}
    assert low == {"alice", "bob"}
    assert high == {"alice", "bob"}

    excluded_key = (CLIP_B, 1, 0, 2000)
    reviewed = fault_windows.select_windows(
        scored,
        target=4,
        seed=0,
        extreme_fraction=1.0,
        exclude=[excluded_key],
    )
    assert excluded_key not in {fault_windows._item_key(item) for item in reviewed}
    assert len(reviewed) == 3


def test_select_windows_returns_fewer_when_pool_is_small_and_validates_args() -> None:
    scored = [
        {
            "clip_id": CLIP_A,
            "hold_id": 0,
            "start_ms": 0,
            "end_ms": 2000,
            "score": 50.0,
        }
    ]
    assert len(fault_windows.select_windows(scored, target=10)) == 1
    assert fault_windows.select_windows(scored, target=0) == []
    with pytest.raises(ValueError):
        fault_windows.select_windows(scored, target=-1)
    with pytest.raises(ValueError):
        fault_windows.select_windows(scored, extreme_fraction=1.5)


def test_normalise_fault_accepts_display_canonical_and_none() -> None:
    assert fault_windows.normalise_fault("bent arms") == "bent_arms"
    assert fault_windows.normalise_fault("Bent-Arms") == "bent_arms"
    assert fault_windows.normalise_fault("closed_shoulders") == "closed_shoulders"
    assert fault_windows.normalise_fault("none") == fault_windows.NONE
    assert fault_windows.normalise_fault("bogus") is None
    assert len(fault_windows.FAULTS) == 7
    assert len(fault_windows.CHOICES) == 8
    assert list(fault_windows.HOTKEYS) == list(fault_windows.CHOICES)
    assert list(fault_windows.HOTKEYS.values()) == [str(i) for i in range(1, 9)]


# --------------------------------------------------------------------------- #
# Prelabel: strips, manifest, tasks, config
# --------------------------------------------------------------------------- #


def test_prelabel_writes_strips_manifest_tasks_and_config(
    workspace: tuple[pathlib.Path, pathlib.Path],
    tmp_path: pathlib.Path,
) -> None:
    data, videos = workspace

    report = run_prelabel(data, videos, tmp_path, target=2)

    assert report.candidates == 3  # the 0.2 s hold is below the 2 s default
    assert report.windows == 2
    assert report.written == 2
    assert report.clips == 2
    assert report.unscored == 0
    assert report.skipped == []
    assert report.counts == {"low": 0, "high": 1, "random": 1}

    manifest = manifest_rows(report.manifest)
    assert list(manifest[0]) == list(fault_windows.MANIFEST_COLUMNS)
    assert len(manifest) == 2
    tasks = json.loads(report.json_path.read_text(encoding="utf-8"))
    assert len(tasks) == 2
    assert {row["window_key"] for row in manifest} == {
        task["data"]["window_key"] for task in tasks
    }

    for row in manifest:
        image_path = report.frames_dir / row["image"]
        assert image_path.is_file()
        strip = cv2.imread(str(image_path))
        assert strip is not None
        assert strip.shape == (HEIGHT, WIDTH * 3, 3)
        assert row["session_date"] in {"2026-01-01", "2026-01-02", "2026-01-03"}
        assert float(row["score"]) >= 0.0

    for task in tasks:
        assert set(task) == {"data"}  # no predictions: the labeler decides
        task_data = task["data"]
        assert task_data["image"].startswith(
            fault_windows.LOCAL_FILES_URL + "label_frames_faults/"
        )
        assert task_data["image"].endswith(".jpg")
        assert task_data["window_key"] in task_data["image"]
        assert task_data["clip_id"] in task_data["info"]
        assert "hold 0" in task_data["info"]
        assert task_data["selection"] in fault_windows.SELECTIONS
        assert task_data["hold_id"] == 0
        assert task_data["start_ms"] == 0
        assert task_data["end_ms"] == 2000

    metadata = fault_windows.catalogue_metadata(data)
    assert metadata[CLIP_A]["athlete"] == "alice"
    assert metadata[CLIP_B]["session_date"] == "2026-01-02"

    xml = report.config_path.read_text(encoding="utf-8")
    assert xml == fault_windows.config_xml()
    assert fault_windows.default_config_path().read_text(encoding="utf-8") == xml
    root = ET.fromstring(xml)
    choices = root.find(".//Choices")
    assert choices is not None
    assert choices.attrib["name"] == fault_windows.CHOICE_NAME
    assert choices.attrib["toName"] == fault_windows.IMAGE_NAME
    assert choices.attrib["choice"] == "multiple"
    assert choices.attrib["required"] == "true"
    elements = choices.findall("Choice")
    assert [element.attrib["value"] for element in elements] == list(
        fault_windows.CHOICES
    )
    assert {element.attrib["value"]: element.attrib["hotkey"] for element in elements} == (
        fault_windows.HOTKEYS
    )
    fields = set(re.findall(r"\$[A-Za-z_][A-Za-z0-9_]*", xml))
    assert fields == {"$info", "$image"}
    for task in tasks:
        for field in fields:
            assert field[1:] in task["data"]


def test_short_window_gets_one_frame_and_long_window_three(
    workspace: tuple[pathlib.Path, pathlib.Path],
    tmp_path: pathlib.Path,
) -> None:
    data, videos = workspace

    report = run_prelabel(
        data, videos, tmp_path, target=10, min_duration=0.0
    )

    assert report.candidates == 4
    assert report.written == 4
    by_clip = {row["clip_id"]: row for row in report.rows}

    short_strip = cv2.imread(
        str(report.frames_dir / by_clip[SHORT_CLIP]["image"])
    )
    assert short_strip is not None
    assert short_strip.shape == (HEIGHT, WIDTH, 3)
    # The one frame is the middle frame at ~100 ms (frame 3, grey 9).
    assert abs(int(short_strip[HEIGHT // 2, WIDTH // 2, 0]) - 9) <= 6

    long_strip = cv2.imread(
        str(report.frames_dir / by_clip[CLIP_A]["image"])
    )
    assert long_strip is not None
    assert long_strip.shape == (HEIGHT, WIDTH * 3, 3)
    centres = [
        int(long_strip[HEIGHT // 2, WIDTH // 2 + index * WIDTH, 0])
        for index in range(3)
    ]
    # Frames at 25/50/75 % of 0-2 s are frames ~15/30/45: 45, 90, 135 grey.
    assert centres[0] + 20 < centres[1]
    assert centres[1] + 20 < centres[2]
    assert centres[0] < 60 and centres[2] > 120


def test_skip_existing_merges_and_default_rewrites_manifest_and_tasks(
    workspace: tuple[pathlib.Path, pathlib.Path],
    tmp_path: pathlib.Path,
) -> None:
    data, videos = workspace

    first = run_prelabel(data, videos, tmp_path, target=2)
    assert first.written == 2
    first_keys = {row["window_key"] for row in first.rows}
    assert len(manifest_rows(first.manifest)) == 2

    second = run_prelabel(
        data, videos, tmp_path, target=10, skip_existing=True
    )
    assert second.windows == 3
    assert second.already_done == 2
    assert second.written == 1
    assert len(manifest_rows(second.manifest)) == 3
    second_tasks = json.loads(second.json_path.read_text(encoding="utf-8"))
    assert len(second_tasks) == 3
    assert first_keys < {
        task["data"]["window_key"] for task in second_tasks
    }

    third = run_prelabel(
        data, videos, tmp_path, target=10, skip_existing=True
    )
    assert third.written == 0
    assert third.already_done == 3
    assert len(manifest_rows(third.manifest)) == 3
    assert len(json.loads(third.json_path.read_text(encoding="utf-8"))) == 3

    # Without skip_existing, the manifest/tasks describe only this run's selection.
    rewrite = run_prelabel(data, videos, tmp_path, target=1)
    assert rewrite.written == 1
    assert len(manifest_rows(rewrite.manifest)) == 1
    assert len(json.loads(rewrite.json_path.read_text(encoding="utf-8"))) == 1


def test_reviewed_windows_are_never_selected_or_queued_and_labels_survive(
    workspace: tuple[pathlib.Path, pathlib.Path],
    tmp_path: pathlib.Path,
) -> None:
    data, videos = workspace
    first = run_prelabel(data, videos, tmp_path, target=10)
    assert first.written == 3
    reviewed = first.rows[0]
    write_reviewed_labels(
        data,
        [
            {
                "clip_id": reviewed["clip_id"],
                "hold_id": reviewed["hold_id"],
                "start_ms": reviewed["start_ms"],
                "end_ms": reviewed["end_ms"],
                "banana": True,
                "pike": False,
                "bent_arms": False,
                "closed_shoulders": False,
                "overbalance": False,
                "underbalance": False,
                "knee_bend": False,
                "none": False,
                "labeled_at": "2026-12-01T00:00:00Z",
            }
        ],
    )
    labels_before = fault_windows.labels_path(data).read_text(encoding="utf-8")

    report = run_prelabel(data, videos, tmp_path, target=10, skip_existing=True)

    assert report.reviewed_excluded == 1
    assert report.candidates == 3
    assert report.windows == 2
    assert report.written == 0
    assert report.already_done == 2
    queued = json.loads(report.json_path.read_text(encoding="utf-8"))
    queued_keys = {task["data"]["window_key"] for task in queued}
    assert reviewed["window_key"] not in queued_keys
    assert len(queued_keys) == 2
    assert len(manifest_rows(report.manifest)) == 2
    assert fault_windows.labels_path(data).read_text(encoding="utf-8") == labels_before


def test_missing_video_is_reported_without_aborting_the_run(
    workspace: tuple[pathlib.Path, pathlib.Path],
    tmp_path: pathlib.Path,
) -> None:
    data, videos = workspace
    gone_clip = "ffffffffffff"
    write_clip_features(data, gone_clip)

    def append_csv(path: pathlib.Path, row: dict[str, object]) -> None:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            existing = list(reader)
        existing.append({column: row.get(column, "") for column in fieldnames})
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=fieldnames, lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(existing)

    append_csv(
        data / "catalogue.csv",
        {
            "clip_id": gone_clip,
            "filename": "missing.avi",
            "session_date": "2026-01-05",
            "duration_s": FRAMES / FPS,
            "missing": "false",
        },
    )
    append_csv(
        ft.output_dir(data, "mediapipe") / ft.HOLD_SUMMARY_NAME,
        hold_row(gone_clip, 0, 0, 2000),
    )
    append_csv(
        data / "labels" / "hold_shapes.csv",
        {
            "clip_id": gone_clip,
            "hold_id": 0,
            "shape": "line",
            "predicted_shape": "line",
            "agreed": "true",
        },
    )

    report = run_prelabel(data, videos, tmp_path, target=10)

    assert report.candidates == 4
    assert report.written == 3
    assert report.skipped_windows == 1
    assert any(clip_id == gone_clip for clip_id, _ in report.skipped)
    assert gone_clip not in {row["clip_id"] for row in report.rows}
    assert len(manifest_rows(report.manifest)) == 3


# --------------------------------------------------------------------------- #
# Labels CSV and import
# --------------------------------------------------------------------------- #


def label_cells(
    clip_id: str,
    *,
    hold_id: int = 0,
    start_ms: int = 0,
    end_ms: int = 2000,
    faults: tuple[str, ...] = (),
    none: bool = False,
    labeled_at: str = "",
) -> dict[str, str]:
    row = {
        "clip_id": clip_id,
        "hold_id": str(hold_id),
        "start_ms": str(start_ms),
        "end_ms": str(end_ms),
        "labeled_at": labeled_at,
    }
    for fault in fault_windows.FAULTS:
        row[fault] = "true" if fault in faults else "false"
    row[fault_windows.NONE] = "true" if none else "false"
    return row


def write_export(path: pathlib.Path, tasks: list[dict[str, object]]) -> pathlib.Path:
    path.write_text(json.dumps(tasks), encoding="utf-8")
    return path


def test_import_merges_multilabel_export_and_preserves_reviewed_rows(
    tmp_path: pathlib.Path,
) -> None:
    data = tmp_path / "data"
    export_path = write_export(
        tmp_path / "export.json",
        [
            export_task(
                CLIP_A,
                0,
                0,
                2000,
                [
                    annotation(["banana"], "2026-11-01T12:00:00Z"),
                    annotation(
                        ["Pike", "Bent-Arms", "none"],
                        "2026-11-02T00:00:00Z",
                    ),
                ],
            ),
            export_task(
                CLIP_B,
                "0",
                0,
                2000,
                [annotation(["none"], "2026-11-03T00:00:00Z")],
            ),
            export_task(
                CLIP_C,
                0,
                0,
                2000,
                [
                    annotation(
                        ["underbalance", "closed shoulders", "not a fault"],
                        "2026-11-05T00:00:00Z",
                    )
                ],
            ),
            export_task(CLIP_A, 1, 0, 2000, []),  # no annotation
            export_task(None, 0, 0, 2000, [annotation(["banana"], "t")]),
            export_task(
                "keepclippppp",
                0,
                1000,
                2000,
                [annotation(["bogus"], "2026-11-06T00:00:00Z")],
            ),
        ],
    )
    write_reviewed_labels(
        data,
        [
            label_cells(
                CLIP_A,
                faults=("banana",),
                labeled_at="2026-11-01T00:00:00Z",
            ),
            label_cells(
                CLIP_B,
                none=True,
                labeled_at="2026-11-03T00:00:00Z",
            ),
            label_cells(
                "keepclippppp",
                start_ms=1000,
                faults=("banana",),
                labeled_at="2026-11-04T00:00:00Z",
            ),
        ],
    )

    report = fault_windows.import_export(export_path, data=data)

    assert report.tasks == 6
    assert report.annotated == 3
    assert report.skipped == 3
    assert report.added == 1
    assert report.updated == 1
    assert report.unchanged == 1
    assert report.rows == 4
    assert report.unknown_labels == ("bogus", "not a fault")

    path = fault_windows.labels_path(data)
    text = path.read_text(encoding="utf-8")
    assert text.splitlines()[0] == ",".join(fault_windows.LABEL_COLUMNS)
    assert "True" not in text and "False" not in text
    rows = fault_windows.read_label_rows(path)
    by_key = {
        (row["clip_id"], row["hold_id"], row["start_ms"], row["end_ms"]): row
        for row in rows
    }
    updated = by_key[(CLIP_A, 0, 0, 2000)]
    assert updated["pike"] is True
    assert updated["bent_arms"] is True
    assert updated["banana"] is False
    assert updated["none"] is False
    assert updated["labeled_at"] == "2026-11-02T00:00:00Z"
    none_row = by_key[(CLIP_B, 0, 0, 2000)]
    assert none_row["none"] is True
    assert all(none_row[fault] is False for fault in fault_windows.FAULTS)
    added = by_key[(CLIP_C, 0, 0, 2000)]
    assert added["underbalance"] is True
    assert added["closed_shoulders"] is True
    assert added["none"] is False
    preserved = by_key[("keepclippppp", 0, 1000, 2000)]
    assert preserved["banana"] is True
    assert preserved["labeled_at"] == "2026-11-04T00:00:00Z"
    assert all(isinstance(row[fault], bool) for row in rows for fault in fault_windows.FAULTS)

    again = fault_windows.import_export(export_path, data=data)
    assert again.annotated == 3
    assert again.skipped == 3
    assert again.added == 0
    assert again.updated == 0
    assert again.unchanged == 3
    assert again.rows == 4
    assert fault_windows.read_label_rows(path) == rows

    fresh = fault_windows.import_export(export_path, data=tmp_path / "fresh_data")
    assert fresh.added == 3
    assert fresh.rows == 3
    assert fault_windows.labels_path(tmp_path / "fresh_data").is_file()


def test_read_label_rows_rejects_short_headers_and_missing_file_is_empty(
    tmp_path: pathlib.Path,
) -> None:
    assert fault_windows.read_label_rows(tmp_path / "missing.csv") == []
    bad = write_csv(
        tmp_path / "bad.csv",
        ("clip_id", "hold_id", "start_ms", "end_ms"),
        [{"clip_id": CLIP_A, "hold_id": 0, "start_ms": 0, "end_ms": 2000}],
    )
    with pytest.raises(ValueError, match="missing column"):
        fault_windows.read_label_rows(bad)

    export_path = write_export(
        tmp_path / "export.json",
        [
            export_task(
                CLIP_A,
                0,
                0,
                2000,
                [annotation(["banana"], "t")],
            )
        ],
    )
    with pytest.raises(ValueError, match="missing column"):
        fault_windows.import_export(export_path, out_csv=bad)


def test_summary_counts_queued_reviewed_and_faults(
    workspace: tuple[pathlib.Path, pathlib.Path],
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data, videos = workspace
    run_prelabel(data, videos, tmp_path, target=2)
    write_reviewed_labels(
        data,
        [
            label_cells(CLIP_A, faults=("banana", "pike"), labeled_at="t1"),
            label_cells(CLIP_B, none=True, labeled_at="t2"),
        ],
    )

    text = fault_windows.summarise(data=data)

    assert "fault windows: 2 queued task(s), 2 reviewed row(s)" in text
    assert "banana=1" in text
    assert "pike=1" in text
    assert "none=1" in text
    assert "candidate line windows >= 2 s: 3" in text

    assert fault_windows.main(["summary", "--data", str(data)]) == 0
    assert "2 queued task(s)" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_cli_prelabel_import_and_summary(
    workspace: tuple[pathlib.Path, pathlib.Path],
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data, videos = workspace
    config = tmp_path / "cli_config.xml"

    code = fault_windows.main(
        [
            "prelabel",
            "--data",
            str(data),
            "--videos",
            str(videos),
            "--target",
            "2",
            "--min-duration",
            "2",
            "--config",
            str(config),
            "--skip-existing",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "pre-labelled 2 fault window(s)" in out
    assert config.is_file()
    assert fault_windows.tasks_path(data).is_file()

    export_path = write_export(
        tmp_path / "cli_export.json",
        [
            export_task(
                CLIP_A,
                0,
                0,
                2000,
                [annotation(["knee bend"], "2026-12-01T00:00:00Z")],
            )
        ],
    )
    assert fault_windows.main(["import", str(export_path), "--data", str(data)]) == 0
    assert "imported 1 task(s)" in capsys.readouterr().out
    rows = fault_windows.read_label_rows(fault_windows.labels_path(data))
    assert len(rows) == 1
    assert rows[0]["knee_bend"] is True

    assert fault_windows.main(["summary", "--data", str(data)]) == 0
    out = capsys.readouterr().out
    assert "1 reviewed row(s)" in out
    assert "knee_bend=1" in out

    with pytest.raises(SystemExit) as stopped:
        fault_windows.main(
            [
                "prelabel",
                "--data",
                str(data),
                "--videos",
                str(videos),
                "--extreme-fraction",
                "2",
            ]
        )
    assert stopped.value.code == 2
    capsys.readouterr()

    missing = fault_windows.main(
        [
            "prelabel",
            "--data",
            str(tmp_path / "empty"),
            "--videos",
            str(videos),
            "--config",
            str(tmp_path / "never.xml"),
        ]
    )
    assert missing == 2
    assert "fault_windows:" in capsys.readouterr().err
