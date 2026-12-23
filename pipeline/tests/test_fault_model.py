"""Tests for :mod:`handstand.fault_model`.

Every fixture lives in ``tmp_path``: tiny synthetic feature parquet files and
fault-window CSVs, never the real videos or the shared data directory. The
synthetic labels put one overbalance and one underbalance positive in each of
15 sessions, plus three banana positives, so the minimum-positive threshold and
the session-grouped CV contract are both exercised.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from handstand import fault_model, fault_windows, score, shape_model
from handstand import features as ft

SESSIONS = 15
END_MS = 900
FRAMES = 10
LABEL_COLUMNS = fault_windows.LABEL_COLUMNS
MANIFEST_COLUMNS = fault_windows.MANIFEST_COLUMNS
FOLDER_CLIP = "sliceclip"


def write_csv(
    path: pathlib.Path,
    columns: tuple[str, ...],
    rows: list[dict[str, object]],
) -> pathlib.Path:
    """Write a CSV with the exact header the module expects."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})
    return path


def frame_table(
    *,
    overbalance: bool = False,
    underbalance: bool = False,
    banana: bool = False,
    frames: int = FRAMES,
    start_ms: int = 0,
    values: dict[str, list[float]] | None = None,
) -> pd.DataFrame:
    """One tiny features parquet table with a controllable fault signature."""
    com_center = 0.01
    off_hip = 0.0
    body_angle = 0.0
    banana_value = 0.02
    if overbalance:
        com_center = 0.25
        off_hip = 0.20
        body_angle = 12.0
    elif underbalance:
        com_center = -0.25
        off_hip = -0.20
        body_angle = -12.0
    if banana:
        banana_value = 0.30

    records: list[dict[str, object]] = []
    for index in range(frames):
        row: dict[str, object] = {
            "frame_idx": index,
            "t_ms": start_ms + index * 100,
            "phase": "hold",
            "hold_id": 0,
            "valid": True,
            "side_view": True,
            "off_shoulder": 0.0,
            "off_hip": off_hip,
            "off_knee": 0.0,
            "off_ankle": 0.0,
            "line_deviation": 0.05,
            "body_angle": body_angle,
            "shoulder_angle": 178.0,
            "hip_angle": 176.0 + (1.0 if index % 2 else -1.0),
            "knee_angle": 179.0,
            "elbow_angle": 175.0,
            "banana": banana_value,
            "head": 18.0,
            "leg_separation": 3.0,
            "hand_width": 0.4,
            "com_u": 0.0,
            "com_v": 0.7,
            "facing_sign": 1.0,
            "com_forward": com_center + (0.02 if index % 2 else -0.02),
            "com_complete": True,
            "balance_zone": "ok",
        }
        if values is not None:
            for name, column in values.items():
                row[name] = column[index]
        records.append(row)
    return pd.DataFrame(records)


@pytest.fixture
def synthetic_data(tmp_path: pathlib.Path) -> pathlib.Path:
    """45 windows over 15 sessions: 15 overbalance, 15 underbalance, 3 banana."""
    data = tmp_path / "data"
    feature_dir = ft.output_dir(data, "mediapipe")
    feature_dir.mkdir(parents=True, exist_ok=True)

    label_rows: list[dict[str, object]] = []
    manifest_rows: list[dict[str, object]] = []
    for session in range(1, SESSIONS + 1):
        date = f"2026-01-{session:02d}"
        for kind in range(3):
            clip_id = f"s{session:02d}c{kind}"
            overbalance = kind == 0
            underbalance = kind == 1
            banana = kind == 2 and session <= 3
            table = frame_table(
                overbalance=overbalance,
                underbalance=underbalance,
                banana=banana,
            )
            table.to_parquet(feature_dir / f"{clip_id}.parquet", index=False)
            fault_flags = {
                "overbalance": overbalance,
                "underbalance": underbalance,
                "banana": banana,
            }
            label_row: dict[str, object] = {
                "clip_id": clip_id,
                "hold_id": 0,
                "start_ms": 0,
                "end_ms": END_MS,
                "labeled_at": "2026-12-22T00:00:00Z",
            }
            for fault in fault_windows.FAULTS:
                label_row[fault] = "true" if fault_flags.get(fault, False) else "false"
            label_row["none"] = "false" if any(fault_flags.values()) else "true"
            label_rows.append(label_row)

            manifest_rows.append(
                {
                    "image": f"{clip_id}_h0_0_{END_MS}.jpg",
                    "window_key": fault_windows.window_key(clip_id, 0, 0, END_MS),
                    "clip_id": clip_id,
                    "hold_id": 0,
                    "segment_id": "",
                    "origin": "hold",
                    "start_ms": 0,
                    "end_ms": END_MS,
                    "duration_s": "0.9",
                    "score": 20.0 if overbalance else 25.0 if underbalance else 80.0,
                    "selection": "random",
                    "session_date": date,
                    "athlete": "",
                }
            )

    write_csv(fault_windows.labels_path(data), LABEL_COLUMNS, label_rows)
    write_csv(fault_windows.manifest_path(data), MANIFEST_COLUMNS, manifest_rows)
    return data


# --------------------------------------------------------------------------- #
# window_rows and the scorer's feature contract
# --------------------------------------------------------------------------- #


def test_window_rows_uses_the_scorer_features_and_manifest_metadata(
    synthetic_data: pathlib.Path,
) -> None:
    frame = fault_model.window_rows(synthetic_data)

    assert len(frame) == 45
    assert list(frame.columns) == [
        *fault_model.ROW_COLUMNS,
        *(fault_model.LABEL_PREFIX + name for name in fault_windows.FAULTS),
        *score.SCORE_FEATURES,
    ]
    assert frame.attrs["features"] == list(score.SCORE_FEATURES)
    assert frame.attrs["skipped"] == []
    # The reviewed label is kept apart from the feature with the same name.
    assert bool(frame.loc[frame["clip_id"] == "s01c0", "label_banana"].iloc[0]) is False
    assert frame.loc[frame["clip_id"] == "s01c0", "banana"].iloc[0] == pytest.approx(0.02)

    positive = frame[frame["clip_id"] == "s01c0"].iloc[0]
    assert positive["group"] == "2026-01-01"
    assert positive["window_score"] == pytest.approx(20.0)
    assert positive["off_hip"] == pytest.approx(0.20)
    assert positive["com_forward"] == pytest.approx(0.25)
    assert positive["com_sway_sd"] == pytest.approx(0.02)
    assert positive["hip_angle_sd"] == pytest.approx(1.0)

    negative = frame[frame["clip_id"] == "s01c2"].iloc[0]
    assert negative["off_hip"] == pytest.approx(0.0)
    assert negative["com_forward"] == pytest.approx(0.01)


def test_window_rows_slices_each_window_before_measuring(tmp_path: pathlib.Path) -> None:
    data = tmp_path / "data"
    feature_dir = ft.output_dir(data, "mediapipe")
    feature_dir.mkdir(parents=True, exist_ok=True)
    # Twenty frames: the first five are an extreme pose, the rest are normal.
    com = [0.5] * 5 + [0.0] * 15
    off_hip = [0.4] * 5 + [0.0] * 15
    table = frame_table(
        frames=20,
        values={"com_forward": com, "off_hip": off_hip},
    )
    table.to_parquet(feature_dir / f"{FOLDER_CLIP}.parquet", index=False)
    labels = [
        {
            "clip_id": FOLDER_CLIP,
            "hold_id": 0,
            "start_ms": 0,
            "end_ms": 400,
            "overbalance": "true",
            "none": "false",
        },
        {
            "clip_id": FOLDER_CLIP,
            "hold_id": 0,
            "start_ms": 500,
            "end_ms": 1900,
            "none": "true",
        },
    ]
    write_csv(fault_windows.labels_path(data), LABEL_COLUMNS, labels)
    write_csv(
        fault_windows.manifest_path(data),
        MANIFEST_COLUMNS,
        [
            {
                "clip_id": FOLDER_CLIP,
                "hold_id": 0,
                "start_ms": 0,
                "end_ms": 400,
                "score": 30.0,
                "session_date": "2026-02-01",
            },
            {
                "clip_id": FOLDER_CLIP,
                "hold_id": 0,
                "start_ms": 500,
                "end_ms": 1900,
                "score": 80.0,
                "session_date": "2026-02-01",
            },
        ],
    )

    frame = fault_model.window_rows(data)

    assert len(frame) == 2
    extreme = frame[frame["start_ms"] == 0].iloc[0]
    calm = frame[frame["start_ms"] == 500].iloc[0]
    assert extreme["off_hip"] == pytest.approx(0.4)
    assert extreme["com_forward"] == pytest.approx(0.5)
    assert calm["off_hip"] == pytest.approx(0.0)
    assert calm["com_forward"] == pytest.approx(0.0)


def test_window_rows_skips_a_window_with_no_feature_table(
    synthetic_data: pathlib.Path,
) -> None:
    (ft.output_dir(synthetic_data, "mediapipe") / "s01c2.parquet").unlink()

    frame = fault_model.window_rows(synthetic_data)

    assert len(frame) == 44
    skipped = frame.attrs["skipped"]
    assert len(skipped) == 1
    assert skipped[0][0][0] == "s01c2"
    assert "no feature table" in skipped[0][1]


# --------------------------------------------------------------------------- #
# Grouping and grouped CV
# --------------------------------------------------------------------------- #


def test_group_key_uses_session_and_athlete_when_present() -> None:
    assert fault_model.group_key("2026-01-01", "", "clip") == "2026-01-01"
    assert fault_model.group_key("2026-01-01", "alex", "clip") == "2026-01-01|alex"
    assert fault_model.group_key("", "alex", "clip") == "athlete:alex"
    assert fault_model.group_key("", "", "clip") == "clip:clip"


def test_grouped_cv_keeps_each_session_on_one_side() -> None:
    groups = np.array([f"2026-01-{index // 3 + 1:02d}" for index in range(45)], dtype=object)
    truth = np.array([index % 3 == 0 for index in range(45)], dtype=bool)

    folds = fault_model.cv_folds(truth, groups, n_splits=5)

    assert len(folds) == 5
    tested: set[int] = set()
    for train, test in folds:
        assert not (set(groups[train]) & set(groups[test]))
        assert len(set(truth[train])) == 2
        tested.update(int(index) for index in test)
    assert tested == set(range(45))


def test_grouped_cv_rejects_too_few_groups() -> None:
    with pytest.raises(ValueError, match="at least 5 groups"):
        fault_model.cv_folds([True, False, True], ["s1", "s1", "s1"], n_splits=5)


# --------------------------------------------------------------------------- #
# Evaluation and report
# --------------------------------------------------------------------------- #


def test_evaluate_reports_trained_faults_baselines_and_small_counts(
    synthetic_data: pathlib.Path,
) -> None:
    when = dt.datetime(2026, 12, 22)
    result = fault_model.evaluate(synthetic_data, when=when)

    overbalance = result.faults["overbalance"]
    underbalance = result.faults["underbalance"]
    assert overbalance.trained and overbalance.positives == 15 and overbalance.negatives == 30
    assert underbalance.trained and underbalance.positives == 15
    assert overbalance.groups == SESSIONS
    assert sum(overbalance.fold_positives) == 15
    assert set(overbalance.models) == set(fault_model.CANDIDATE_FAMILIES)

    banana = result.faults["banana"]
    assert not banana.trained
    assert banana.positives == 3
    assert "insufficient positives" in banana.reason
    for fault in ("pike", "bent_arms", "closed_shoulders", "knee_bend"):
        assert not result.faults[fault].trained

    majority = overbalance.models["majority"]
    assert majority.precision.value == pytest.approx(0.0)
    assert majority.recall.value == pytest.approx(0.0)
    assert majority.f1.value == pytest.approx(0.0)
    assert majority.roc_auc.value == pytest.approx(0.5)

    score_baseline = overbalance.models["score_threshold"]
    assert score_baseline.f1.value > 0.5
    assert score_baseline.roc_auc.value > 0.5
    for family in ("knn", "logreg", "gbt"):
        model = overbalance.models[family]
        assert model.f1.value > majority.f1.value
        assert np.isfinite(model.roc_auc.value)

    assert result.report_path == synthetic_data / "reports" / "fault_model" / "2026-12-22.md"
    assert result.report_path is not None
    text = result.report_path.read_text(encoding="utf-8")
    assert "# Fault model report — 2026-12-22" in text
    assert "## overbalance" in text
    assert "## underbalance" in text
    assert "## Insufficient positives (not trained)" in text
    assert "| banana | 3 | 42 |" in text
    assert "underbalance has only 15 positive window(s)" in text
    assert "score_threshold" in text

    # evaluate must not fit or write final models.
    assert not (synthetic_data / "models").exists()


def test_evaluate_honours_the_minimum_positive_threshold(
    synthetic_data: pathlib.Path,
) -> None:
    result = fault_model.evaluate(synthetic_data, write=False, min_positives=16)

    # Both trained faults have 15 synthetic positives, so raising the threshold
    # above 15 must hold them out; the lower threshold was covered above.
    assert not result.faults["overbalance"].trained
    assert not result.faults["underbalance"].trained
    assert result.faults["overbalance"].positives == 15
    assert result.faults["underbalance"].positives == 15
    assert "15 < 16" in result.faults["overbalance"].reason


# --------------------------------------------------------------------------- #
# Training and saved models
# --------------------------------------------------------------------------- #


def test_train_saves_logreg_and_gbt_models_per_trained_fault(
    synthetic_data: pathlib.Path,
) -> None:
    result = fault_model.train(synthetic_data, when=dt.datetime(2026, 12, 22))

    expected = {
        fault_model.model_path(fault, kind, synthetic_data)
        for fault in ("overbalance", "underbalance")
        for kind in ("logreg", "gbt")
    }
    assert set(result.model_paths) == expected
    assert result.report_path is not None and result.report_path.is_file()
    assert not any(path.name.endswith("_knn.json") for path in result.model_paths)

    frame = fault_model.window_rows(synthetic_data)
    for path in expected:
        assert path.is_file()
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["version"] == shape_model.MODEL_VERSION
        assert payload["kind"] in ("logreg", "gbt")
        assert payload["features"] == list(score.SCORE_FEATURES)
        assert payload["classes"] == ["0", "1"]
        labels, probabilities = shape_model.predict_json(payload, frame)
        assert set(labels) <= {"0", "1"}
        assert probabilities.shape == (len(frame), 2)
        assert np.allclose(probabilities.sum(axis=1), 1.0)
        assert path.name in {
            "fault_overbalance_logreg.json",
            "fault_overbalance_gbt.json",
            "fault_underbalance_logreg.json",
            "fault_underbalance_gbt.json",
        }
