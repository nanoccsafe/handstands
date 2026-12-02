"""Tests for :mod:`handstand.shape_model`.

Nothing here touches the real videos or the shared data directory. The training
rows come from tiny CSVs in ``tmp_path`` and the camera widths are injected, so a
``view`` measurement never needs a processed parquet. The model-parity test fits
each family on an in-memory table and checks the numpy-only export against
sklearn's own ``predict`` and ``predict_proba``.
"""

from __future__ import annotations

import csv
import json
import pathlib

import numpy as np
import pandas as pd
import pytest
from test_hold_shapes import (
    LINE_HOLD,
    TUCK_HOLD,
    VIDEO_NAME,
    run_prelabel,
    write_catalogue,
    write_hold_summary,
    write_video,
)

from handstand import hold_shapes, shape_model
from handstand.shape_model import (
    CANDIDATE_GRIDS,
    build_model,
    cv_folds,
    export_model,
    predict_json,
    training_rows,
)

CLIP_A = "aaaaaaaaaaaa"
CLIP_B = "bbbbbbbbbbbb"

SUMMARY_COLUMNS = (
    "clip_id",
    "source",
    "hold_id",
    "hold_start_ms",
    "hold_end_ms",
    "hold_duration_s",
    "leg_separation_median",
    "knee_angle_median",
    "hip_angle_median",
    "com_forward_median",
    "summary_only_median",
)
SEGMENT_COLUMNS = (
    "clip_id",
    "source",
    "hold_id",
    "segment_id",
    "shape_guess",
    "mixed",
    "start_ms",
    "end_ms",
    "duration_s",
    "leg_separation_median",
    "knee_angle_median",
    "hip_angle_median",
    "com_forward_median",
    "segments_only_iqr",
)
HOLD_LABEL_COLUMNS = ("clip_id", "hold_id", "shape", "predicted_shape", "agreed", "labeled_at")
SEGMENT_LABEL_COLUMNS = (
    "clip_id",
    "hold_id",
    "segment_id",
    "start_ms",
    "end_ms",
    "shape",
    "predicted",
    "labeled_at",
)

#: The features of the synthetic tables: the median/IQR intersection, in the
#: hold summary's order, then the two names the model adds.
EXPECTED_FEATURES = [
    "leg_separation_median",
    "knee_angle_median",
    "hip_angle_median",
    "com_forward_median",
    "duration_s",
    "view_width",
]


# --------------------------------------------------------------------------- #
# Synthetic tables
# --------------------------------------------------------------------------- #


def write_csv(path: pathlib.Path, columns: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    """Write one CSV in the schema a real features/labels file uses."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def hold_row(clip_id: str, hold_id: int, **overrides: object) -> dict[str, object]:
    """One hold-summary row with every table column filled."""
    row: dict[str, object] = {
        "clip_id": clip_id,
        "source": "mediapipe",
        "hold_id": hold_id,
        "hold_start_ms": 0,
        "hold_end_ms": 1000,
        "hold_duration_s": 1.0,
        "leg_separation_median": 5.0 + hold_id,
        "knee_angle_median": 170.0,
        "hip_angle_median": 170.0,
        "com_forward_median": 0.01,
        "summary_only_median": 1.0,
    }
    row.update(overrides)
    return row


def segment_row(
    clip_id: str, hold_id: int, segment_id: int, **overrides: object
) -> dict[str, object]:
    """One hold-segments row with every table column filled."""
    row: dict[str, object] = {
        "clip_id": clip_id,
        "source": "mediapipe",
        "hold_id": hold_id,
        "segment_id": segment_id,
        "shape_guess": "tuck",
        "mixed": False,
        "start_ms": segment_id * 1000,
        "end_ms": segment_id * 1000 + 900,
        "duration_s": 0.9,
        "leg_separation_median": 8.0 + segment_id,
        "knee_angle_median": 100.0,
        "hip_angle_median": 160.0,
        "com_forward_median": 0.02,
        "segments_only_iqr": 0.5,
    }
    row.update(overrides)
    return row


@pytest.fixture
def synthetic_data(tmp_path: pathlib.Path) -> pathlib.Path:
    """A data dir where one hold is mixed and one label is a false hold.

    ``CLIP_A`` hold 1 is mixed and carries five reviewed segments; hold 2 is a
    reviewed ``not_a_hold``; ``CLIP_B`` hold 4 is a single ``pike`` (too few
    rows); every other reviewed hold is ``line`` (five of them, so the class
    survives). Segment 5 is reviewed but has no row in ``hold_segments.csv`` and
    must be skipped.
    """
    data = tmp_path / "data"
    features = data / "features" / "mediapipe"
    labels = data / "labels"

    summary = [
        hold_row(CLIP_A, 0),
        hold_row(CLIP_A, 1),
        hold_row(CLIP_A, 2),
        hold_row(CLIP_B, 0),
        hold_row(CLIP_B, 1),
        hold_row(CLIP_B, 2),
        hold_row(CLIP_B, 3),
        hold_row(CLIP_B, 4, hip_angle_median=130.0),
    ]
    write_csv(features / "hold_summary.csv", SUMMARY_COLUMNS, summary)

    segments = [
        segment_row(CLIP_A, 1, segment_id, mixed=segment_id == 0) for segment_id in range(5)
    ]
    segments.append(segment_row(CLIP_A, 0, 0, mixed=False, shape_guess="line"))
    write_csv(features / "hold_segments.csv", SEGMENT_COLUMNS, segments)

    hold_labels = [
        {"clip_id": CLIP_A, "hold_id": 0, "shape": "line"},
        {"clip_id": CLIP_A, "hold_id": 1, "shape": "tuck"},
        {"clip_id": CLIP_A, "hold_id": 2, "shape": "not_a_hold"},
        {"clip_id": CLIP_B, "hold_id": 0, "shape": "line"},
        {"clip_id": CLIP_B, "hold_id": 1, "shape": "line"},
        {"clip_id": CLIP_B, "hold_id": 2, "shape": "line"},
        {"clip_id": CLIP_B, "hold_id": 3, "shape": "line"},
        {"clip_id": CLIP_B, "hold_id": 4, "shape": "pike"},
    ]
    write_csv(labels / "hold_shapes.csv", HOLD_LABEL_COLUMNS, hold_labels)

    segment_labels = [
        {
            "clip_id": CLIP_A,
            "hold_id": 1,
            "segment_id": segment_id,
            "start_ms": segment_id * 1000,
            "end_ms": segment_id * 1000 + 900,
            "shape": "tuck",
        }
        for segment_id in range(6)
    ]
    write_csv(labels / "segment_shapes.csv", SEGMENT_LABEL_COLUMNS, segment_labels)
    return data


def hold_views(clip_id: str) -> dict[int, dict[str, object]]:
    """Injected whole-hold measurement: only ``CLIP_A`` hold 0 is known."""
    if clip_id == CLIP_A:
        return {0: {"view_width": 0.01, "view": "side"}}
    return {}


def window_views(clip_id: str, hold_id: object, start_ms: int, end_ms: int) -> tuple[float, str]:
    """Injected segment measurement: every segment is a front view."""
    return 0.02, "not_side"


# --------------------------------------------------------------------------- #
# training_rows
# --------------------------------------------------------------------------- #


def test_training_rows_drops_mixed_holds_and_small_labels(synthetic_data: pathlib.Path) -> None:
    frame = training_rows(synthetic_data, hold_views=hold_views, window_views=window_views)

    # Five line holds and five tuck segments survive; the mixed hold's own row,
    # the false hold and the single pike row are dropped.
    assert len(frame) == 10
    assert frame["shape"].value_counts().to_dict() == {"line": 5, "tuck": 5}
    assert frame.attrs["dropped"] == {"not_a_hold": 1, "pike": 1}

    # A mixed hold contributes no whole-hold row ...
    hold_origin = frame[frame["origin"] == "hold"]
    assert set(zip(hold_origin["clip_id"], hold_origin["hold_id"], strict=True)) == {
        (CLIP_A, 0),
        (CLIP_B, 0),
        (CLIP_B, 1),
        (CLIP_B, 2),
        (CLIP_B, 3),
    }

    # ... but its reviewed segments do, with the segment table's features.
    segments = frame[frame["origin"] == "segment"]
    assert len(segments) == 5
    assert set(segments["segment_id"]) == {0, 1, 2, 3, 4}
    assert set(segments["shape"]) == {"tuck"}
    assert (segments["view"] == "not_side").all()
    assert (segments["view_width"] == 0.02).all()
    assert (segments["knee_angle_median"] == 100.0).all()


def test_training_rows_uses_only_the_shared_feature_columns(
    synthetic_data: pathlib.Path,
) -> None:
    frame = training_rows(synthetic_data, hold_views=hold_views, window_views=window_views)

    assert list(frame.columns) == list(shape_model.ROW_COLUMNS) + EXPECTED_FEATURES
    assert frame.attrs["features"] == EXPECTED_FEATURES
    assert "summary_only_median" not in frame.columns
    assert "segments_only_iqr" not in frame.columns
    assert list(frame["clip_id"].unique()) == [CLIP_A, CLIP_B]


def test_training_rows_carries_the_injected_view_and_duration(
    synthetic_data: pathlib.Path,
) -> None:
    frame = training_rows(synthetic_data, hold_views=hold_views, window_views=window_views)

    line = frame[(frame["clip_id"] == CLIP_A) & (frame["hold_id"] == 0)].iloc[0]
    assert line["view"] == "side"
    assert line["view_width"] == pytest.approx(0.01)
    assert line["duration_s"] == pytest.approx(1.0)
    # A hold the provider does not know is unmeasured, not an error.
    unknown = frame[(frame["clip_id"] == CLIP_B) & (frame["hold_id"] == 0)].iloc[0]
    assert unknown["view"] == "unsure"
    assert np.isnan(unknown["view_width"])


# --------------------------------------------------------------------------- #
# Grouped CV
# --------------------------------------------------------------------------- #


def test_grouped_cv_never_puts_one_clip_on_both_sides() -> None:
    groups = np.array([f"clip{index // 3}" for index in range(30)], dtype=object)
    targets = np.array(["line", "tuck", "pike"] * 10, dtype=object)

    folds = cv_folds(targets, groups, n_splits=5)

    assert len(folds) == 5
    tested: set[int] = set()
    for train, test in folds:
        assert not (set(groups[train]) & set(groups[test]))
        assert len(test) > 0
        tested.update(int(index) for index in test)
    assert tested == set(range(len(groups)))


# --------------------------------------------------------------------------- #
# Metrics and the report
# --------------------------------------------------------------------------- #


def test_out_of_class_prediction_is_wrong_not_dropped() -> None:
    # The rule answers "unmeasured" for a hold with no medians. Counting that
    # row as an abstention (sklearn drops labels outside `labels`) would flatter
    # the baseline exactly where it gave up.
    truth = np.array(["line", "line", "tuck", "tuck"], dtype=object)
    prediction = np.array(["line", "unmeasured", "tuck", "unmeasured"], dtype=object)
    probabilities = np.zeros((4, 2))
    probabilities[[0, 1], 0] = 1.0
    probabilities[[2, 3], 1] = 1.0

    result = shape_model._family_result(
        "rule",
        truth,
        prediction,
        probabilities,
        ("line", "tuck"),
        np.array(["hold"] * 4, dtype=object),
        np.array(["side"] * 4, dtype=object),
        [],
    )

    assert result.accuracy == pytest.approx(0.5)
    assert result.balanced_accuracy == pytest.approx(0.5)
    # An abstention is not a false positive for any class, so each class keeps
    # precision 1.0 and recall 0.5: macro-F1 is 2/3, not 1/2.
    assert result.macro_f1 == pytest.approx(2.0 / 3.0)
    assert result.recall == {"line": 0.5, "tuck": 0.5}
    assert result.columns == ("line", "tuck", "unmeasured")
    assert result.confusion.shape == (2, 3)
    assert int(result.confusion[0, 2]) == 1
    assert int(result.confusion[1, 2]) == 1


# --------------------------------------------------------------------------- #
# The portable model: export and predict_json parity
# --------------------------------------------------------------------------- #


def parity_frame(rows: int = 120, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """A small imbalanced multi-class table with a few missing values."""
    rng = np.random.default_rng(seed)
    features = ["off_hip_median", "knee_angle_median", "leg_separation_median", "com_sway_sd"]
    matrix = rng.normal(size=(rows, len(features)))
    matrix[rng.random(size=matrix.shape) < 0.08] = np.nan
    # Deliberately unequal priors, so a gradient-boosting init that quietly
    # assumed uniform classes would show up in the parity check.
    pattern = np.array(["line", "line", "line", "straddle", "straddle", "tuck", "other"])
    labels = np.resize(pattern, rows)
    return pd.DataFrame(matrix, columns=features), labels


PARITY_CASES = [
    ("logreg", {"C": 1.0}),
    ("tree", {"max_depth": 4}),
    ("forest", {"max_depth": 3, "min_samples_leaf": 1}),
    ("gbt", {"n_estimators": 25, "max_depth": 2}),
]


@pytest.mark.parametrize(("kind", "params"), PARITY_CASES)
def test_predict_json_matches_sklearn_for_every_family(
    kind: str, params: dict[str, object]
) -> None:
    frame, labels = parity_frame()
    features = list(frame.columns)
    model = build_model(kind, params).fit(frame, labels)

    payload = json.loads(json.dumps(export_model(model, model.classes_, features)))
    predicted, probabilities = predict_json(payload, frame)

    assert payload["kind"] == kind
    assert payload["version"] == shape_model.MODEL_VERSION
    assert payload["features"] == features
    assert list(predicted) == list(model.predict(frame))
    assert np.allclose(probabilities, model.predict_proba(frame), atol=1e-9, rtol=0.0)


@pytest.mark.parametrize(
    ("kind", "params"),
    [("logreg", {"C": 1.0}), ("gbt", {"n_estimators": 15, "max_depth": 2})],
)
def test_predict_json_matches_sklearn_for_binary_models(
    kind: str, params: dict[str, object]
) -> None:
    frame, _labels = parity_frame()
    binary = np.where(frame["knee_angle_median"].to_numpy() > 0.0, "line", "tuck")
    model = build_model(kind, params).fit(frame, binary)
    payload = json.loads(json.dumps(export_model(model, model.classes_, list(frame.columns))))

    predicted, probabilities = predict_json(payload, frame)

    assert list(predicted) == list(model.predict(frame))
    assert np.allclose(probabilities, model.predict_proba(frame), atol=1e-9, rtol=0.0)


def test_predict_json_imputes_missing_values_like_sklearn() -> None:
    frame, labels = parity_frame()
    features = list(frame.columns)
    model = build_model("logreg", {"C": 1.0}).fit(frame, labels)
    payload = export_model(model, model.classes_, features)

    sparse = frame.copy()
    sparse.iloc[:, :] = np.nan
    predicted, probabilities = predict_json(payload, sparse)

    # Every value missing means every row is the imputed training median, which
    # must give exactly what sklearn gives that same constant row.
    median_row = pd.DataFrame([payload["impute"]], columns=features)
    assert list(predicted) == [model.predict(median_row)[0]] * len(sparse)
    assert np.allclose(probabilities, model.predict_proba(median_row)[0], atol=1e-9)


def test_candidate_grids_cover_the_issue_hyperparameters() -> None:
    assert [entry["C"] for entry in CANDIDATE_GRIDS["logreg"]] == [0.1, 1.0, 10.0]
    assert [entry["max_depth"] for entry in CANDIDATE_GRIDS["tree"]] == [4, 6, 8]
    assert len(CANDIDATE_GRIDS["forest"]) == 4
    assert {(entry["n_estimators"], entry["max_depth"]) for entry in CANDIDATE_GRIDS["gbt"]} == {
        (100, 2),
        (100, 3),
        (300, 2),
        (300, 3),
    }


def test_every_family_is_exportable_and_trainable() -> None:
    frame, labels = parity_frame(rows=80)
    for kind, params in PARITY_CASES:
        model = build_model(kind, params).fit(frame, labels)
        payload = export_model(model, model.classes_, list(frame.columns))
        assert payload["kind"] == kind
        if kind == "logreg":
            assert "coef" in payload and "intercept" in payload and "trees" not in payload
        elif kind == "gbt":
            assert "init" in payload and "learning_rate" in payload and "trees" in payload
        else:
            assert "trees" in payload and "coef" not in payload


# --------------------------------------------------------------------------- #
# prelabel integration
# --------------------------------------------------------------------------- #


@pytest.fixture
def workspace(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """The pre-label fixture: one generated clip, a line hold and a tuck hold."""
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    write_video(videos / VIDEO_NAME)
    write_hold_summary(data / "features" / "mediapipe" / "hold_summary.csv", [LINE_HOLD, TUCK_HOLD])
    write_catalogue(
        data / "catalogue.csv", [{"clip_id": LINE_HOLD["clip_id"], "filename": VIDEO_NAME}]
    )
    return data, videos


def fit_small_model(data: pathlib.Path) -> dict[str, object]:
    """A tiny tree on the three medians every hold-summary row carries."""
    features = ["leg_separation_median", "knee_angle_median", "hip_angle_median"]
    knees = np.array([90, 100, 110, 120, 150, 160, 170, 176] * 3, dtype=float)
    table = pd.DataFrame(
        {
            "leg_separation_median": np.linspace(0.0, 40.0, len(knees)),
            "knee_angle_median": knees,
            "hip_angle_median": np.full(len(knees), 170.0),
        }
    )
    labels = np.where(knees < 120.0, "tuck", "line")
    model = build_model("tree", {"max_depth": 2}).fit(table, labels)
    payload = export_model(model, model.classes_, features)
    shape_model.write_model(payload, data)
    return payload


def test_prelabel_uses_the_model_when_the_file_exists(
    workspace: tuple[pathlib.Path, pathlib.Path], tmp_path: pathlib.Path
) -> None:
    data, videos = workspace
    shape_model.write_model(fit_small_model(data), data)

    report = run_prelabel(data, videos, tmp_path)

    assert report.written == 2
    manifest = _read_manifest(hold_shapes.manifest_path(data))
    assert all(row["reason"].startswith("model tree p=") for row in manifest)
    assert {row["predicted_shape"] for row in manifest} == {"line", "tuck"}


def test_prelabel_falls_back_to_the_rule_without_a_model(
    workspace: tuple[pathlib.Path, pathlib.Path], tmp_path: pathlib.Path
) -> None:
    data, videos = workspace
    assert not shape_model.model_path(data).exists()

    report = run_prelabel(data, videos, tmp_path)

    assert report.written == 2
    manifest = _read_manifest(hold_shapes.manifest_path(data))
    assert not any(row["reason"].startswith("model ") for row in manifest)
    assert [row["predicted_shape"] for row in manifest] == ["line", "tuck"]
    assert manifest[0]["reason"] == hold_shapes.predict_shape(LINE_HOLD)[1]


def _read_manifest(path: pathlib.Path) -> list[dict[str, str]]:
    """The pre-label manifest as string rows."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
