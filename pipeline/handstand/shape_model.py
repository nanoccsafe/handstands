"""Learn the hold-shape classifier and export it as a portable JSON model.

The hand-written :func:`handstand.hold_shapes.predict_shape` rule agreed with the
user's review on only 270 of 504 holds (53.6 %). This module replaces it with a
model trained on the reviewed holds and segments, evaluated honestly with
**grouped** cross-validation (a clip never appears on both sides of a split), and
exported in a small numpy-only format the iOS app can mirror later.

Training rows
-------------

:func:`training_rows` builds one table from two sources:

* a **whole hold** — a row of ``hold_summary.csv`` whose hold has a reviewed
  shape and is not mixed (no row of ``hold_segments.csv`` with ``mixed`` true);
* a **reviewed segment** — a row of ``labels/segment_shapes.csv`` joined to
  ``hold_segments.csv`` for its features. A mixed hold therefore contributes no
  whole-hold row, but its reviewed segments do.

The features are every ``*_median`` and ``*_iqr`` column present in **both**
tables, plus ``duration_s`` and ``view_width``. ``not_a_hold`` and any label
with fewer than :data:`MIN_CLASS_ROWS` rows are dropped and reported. A
``view`` column carries the camera classification the view module already made
for the width; it is used by the report, not by the model.

Model families
--------------

``logreg`` (impute + scale + multinomial logistic regression), ``tree``,
``forest`` and ``gbt`` (classic :class:`GradientBoostingClassifier`, whose trees
are exportable). Every family is wrapped in the same imputer, so a fitted model
and its export share one preprocessing contract. Hyper-parameters are chosen
with an **inner** grouped CV on the training folds, so the outer accuracy is not
chosen on the data it is reported on.

Portable model
--------------

:func:`export_model` writes version 1 JSON and :func:`predict_json` evaluates it
with numpy only — no sklearn. That pair is the contract the Swift port mirrors:
impute at the training medians, and reproduce sklearn's ``predict`` and
``predict_proba`` exactly (``x[feature] <= threshold`` goes left in a tree).

CLI::

    cd pipeline
    uv run python -m handstand.shape_model evaluate   # report only
    uv run python -m handstand.shape_model train      # evaluate, then fit + write

``evaluate`` writes its report to
``<data>/reports/shape_model/<YYYY-MM-DD_HHMMSS>.txt`` and never writes a model.
``train`` writes the winner to ``<data>/models/shape_model.json``;
:func:`handstand.hold_shapes.prelabel` reads that file when it exists.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import json
import math
import os
import pathlib
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from handstand import hold_shapes, segment_shapes, view
from handstand.features import DEFAULT_SOURCE, HOLD_SUMMARY_NAME, REPORTS_DIRNAME, output_dir
from handstand.paths import data_dir
from handstand.postprocess import SOURCES
from handstand.segments import segments_path

__all__ = [
    "CANDIDATE_GRIDS",
    "FAMILIES",
    "MIN_CLASS_ROWS",
    "MODEL_DIRNAME",
    "MODEL_NAME",
    "MODEL_VERSION",
    "ROW_COLUMNS",
    "Evaluation",
    "FamilyResult",
    "build_arg_parser",
    "build_model",
    "clip_view_widths",
    "cv_folds",
    "evaluate",
    "export_model",
    "feature_columns",
    "fit_model",
    "hold_features",
    "load_model",
    "main",
    "model_path",
    "predict_hold",
    "predict_json",
    "report_path",
    "select_hyperparameters",
    "train",
    "training_rows",
    "write_model",
]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

#: The JSON format this module writes and :func:`predict_json` reads.
MODEL_VERSION = 1

#: ``<data>/models`` and the file inside it.
MODEL_DIRNAME = "models"
MODEL_NAME = "shape_model.json"

#: The report subdirectory under ``<data>/reports/``.
REPORT_DIRNAME = "shape_model"

#: A label with fewer rows than this is dropped rather than learnt.
MIN_CLASS_ROWS = 5

#: The non-feature columns of :func:`training_rows`, in order. ``view`` is a
#: diagnostic the report groups by; it is deliberately not a feature.
ROW_COLUMNS: tuple[str, ...] = (
    "clip_id",
    "hold_id",
    "segment_id",
    "origin",
    "shape",
    "view",
)

#: The learned families, simplest first. The tie-break within one accuracy point
#: walks this order, so a more complicated model must be clearly better to win.
FAMILIES: tuple[str, ...] = ("logreg", "tree", "forest", "gbt")

#: The feature names this module adds on top of the shared median/IQR columns.
SPECIAL_FEATURES: tuple[str, ...] = ("duration_s", "view_width")

#: The candidate hyper-parameters of each family, in the order the inner CV
#: tries them (an exact tie keeps the earlier, simpler entry).
CANDIDATE_GRIDS: dict[str, tuple[dict[str, Any], ...]] = {
    "logreg": ({"C": 0.1}, {"C": 1.0}, {"C": 10.0}),
    "tree": ({"max_depth": 4}, {"max_depth": 6}, {"max_depth": 8}),
    "forest": tuple(
        {"max_depth": depth, "min_samples_leaf": leaf} for depth in (None, 10) for leaf in (1, 3)
    ),
    "gbt": tuple(
        {"n_estimators": estimators, "max_depth": depth}
        for estimators in (100, 300)
        for depth in (2, 3)
    ),
}

#: The inner CV folds used to pick hyper-parameters (nested CV), and the outer
#: folds the reported accuracy comes from.
INNER_SPLITS = 3
OUTER_SPLITS = 5
SEED = 0


# --------------------------------------------------------------------------- #
# Paths and small helpers
# --------------------------------------------------------------------------- #


def _root(data: str | pathlib.Path | None = None) -> pathlib.Path:
    """The data directory, or the shared default when ``data`` is ``None``."""
    return pathlib.Path(data) if data is not None else data_dir()


def model_path(data: str | pathlib.Path | None = None) -> pathlib.Path:
    """``<data>/models/shape_model.json``, the portable model :func:`train` writes."""
    return _root(data) / MODEL_DIRNAME / MODEL_NAME


def report_path(
    data: str | pathlib.Path | None = None,
    when: dt.datetime | None = None,
) -> pathlib.Path:
    """``<data>/reports/shape_model/<YYYY-MM-DD_HHMMSS>.txt`` for one evaluation."""
    stamp = (when or dt.datetime.now()).strftime("%Y-%m-%d_%H%M%S")
    return _root(data) / REPORTS_DIRNAME / REPORT_DIRNAME / f"{stamp}.txt"


def _as_bool(value: object) -> bool:
    """A CSV/pandas flag as a bool: ``True``, ``"true"`` and ``1`` are true."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _as_int(value: object, default: int = -1) -> int:
    """Coerce a cell to an int, ``default`` when it is blank, absent or junk."""
    number = hold_shapes._as_float(value)
    return int(number) if math.isfinite(number) else default


def _read_csv(path: pathlib.Path) -> pd.DataFrame:
    """Read a features CSV, keeping ``clip_id`` text and asking for its producer."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist; generate it with: "
            "cd pipeline && uv run python -m handstand.features --all"
        )
    return pd.read_csv(path, dtype={"clip_id": str})


def _header(path: pathlib.Path) -> list[str]:
    """The first row of a CSV; a missing file raises with its producer."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist; generate it with: "
            "cd pipeline && uv run python -m handstand.features --all"
        )
    with path.open(encoding="utf-8", newline="") as handle:
        return next(csv.reader(handle), [])


def feature_columns(
    data: str | pathlib.Path | None = None,
    source: str = DEFAULT_SOURCE,
) -> list[str]:
    """The model's features: the median/IQR intersection, duration and width.

    The two tables must agree on a column for it to be a feature — a value the
    hold summary measures but the segment table does not cannot be learnt for a
    segment. The order follows ``hold_summary.csv``'s header, so a model's
    ``features`` list is reproducible, with :data:`SPECIAL_FEATURES` at the end.
    """
    root = _root(data)
    summary_header = _header(output_dir(root, source) / HOLD_SUMMARY_NAME)
    segment_header = set(_header(segments_path(root, source)))
    shared = [
        name
        for name in summary_header
        if name.endswith(("_median", "_iqr")) and name in segment_header
    ]
    return shared + list(SPECIAL_FEATURES)


# --------------------------------------------------------------------------- #
# Training rows
# --------------------------------------------------------------------------- #


def _default_hold_views(
    root: pathlib.Path, source: str
) -> Callable[[str], Mapping[Any, Mapping[str, Any]]]:
    """A per-clip cache of :func:`handstand.view.clip_hold_views`, keyed by hold.

    A clip whose processed parquet is gone is treated as unmeasured (NaN width,
    ``"unsure"``) rather than ending the build: its reviewed labels may still be
    worth training on. The provider is a parameter of :func:`training_rows` so a
    test can replace the measurement, exactly as ``prelabel`` replaces the video
    decoder.
    """
    cache: dict[str, dict[Any, dict[str, Any]]] = {}

    def provider(clip_id: str) -> Mapping[Any, Mapping[str, Any]]:
        if clip_id not in cache:
            try:
                rows = view.clip_hold_views(clip_id, root, source)
            except (FileNotFoundError, ValueError):
                rows = []
            cache[clip_id] = {
                hold_shapes._hold_key(row["hold_id"]): {
                    "view_width": float(row["view_width"]),
                    "view": str(row["view"]),
                }
                for row in rows
            }
        return cache[clip_id]

    return provider


def _default_window_views(
    root: pathlib.Path, source: str
) -> Callable[[str, Any, int, int], tuple[float, str]]:
    """One segment's ``(view_width, view)`` from :func:`handstand.view.window_view`."""

    def provider(clip_id: str, hold_id: Any, start_ms: int, end_ms: int) -> tuple[float, str]:
        try:
            width, name = view.window_view(
                str(clip_id), int(hold_id), int(start_ms), int(end_ms), root, source
            )
        except (FileNotFoundError, ValueError):
            return math.nan, "unsure"
        return float(width), str(name)

    return provider


def _feature_values(row: Mapping[str, Any], names: Sequence[str]) -> dict[str, float]:
    """The ordinary feature values of one CSV/table row; a blank is NaN."""
    return {name: hold_shapes._as_float(row.get(name)) for name in names}


def training_rows(
    data: str | pathlib.Path | None = None,
    source: str = DEFAULT_SOURCE,
    *,
    hold_views: Callable[[str], Mapping[Any, Mapping[str, Any]]] | None = None,
    window_views: Callable[[str, Any, int, int], tuple[float, str]] | None = None,
) -> pd.DataFrame:
    """Every reviewed hold and segment the model can learn from, one row each.

    Whole holds come from ``hold_summary.csv`` and segment rows from
    ``labels/segment_shapes.csv`` joined to ``hold_segments.csv``. A hold is
    **mixed** when any of its segment rows has ``mixed`` true; it then
    contributes no whole-hold row (its one label cannot describe it) but its
    reviewed segments still do. ``not_a_hold`` is dropped — it is a detector
    false hold, not a shape — and so is any label with fewer than
    :data:`MIN_CLASS_ROWS` rows. What was dropped is in
    ``frame.attrs["dropped"]`` and the feature names in
    ``frame.attrs["features"]``.

    ``hold_views`` and ``window_views`` are the measurement providers; the
    defaults read :mod:`handstand.view` and a test injects its own so no real
    video or processed parquet is needed.
    """
    root = _root(data)
    features = feature_columns(root, source)
    ordinary = [name for name in features if name not in SPECIAL_FEATURES]
    summary = _read_csv(output_dir(root, source) / HOLD_SUMMARY_NAME)
    segment_table = _read_csv(segments_path(root, source))
    labels = hold_shapes.load_hold_shapes(root)
    hold_view = hold_views or _default_hold_views(root, source)
    window_view = window_views or _default_window_views(root, source)

    mixed: set[tuple[str, Any]] = set()
    for row in segment_table.to_dict("records"):
        if _as_bool(row.get("mixed")):
            key = (
                str(row.get("clip_id") or "").strip(),
                hold_shapes._hold_key(row.get("hold_id")),
            )
            mixed.add(key)

    rows: list[dict[str, Any]] = []
    for row in summary.to_dict("records"):
        clip_id = str(row.get("clip_id") or "").strip()
        if not clip_id:
            continue
        hold_id = hold_shapes._hold_key(row.get("hold_id"))
        shape = labels.get((clip_id, hold_id))
        if shape is None or (clip_id, hold_id) in mixed:
            continue
        measured = hold_view(clip_id).get(hold_id, {"view_width": math.nan, "view": "unsure"})
        row_values: dict[str, Any] = {
            "clip_id": clip_id,
            "hold_id": hold_id,
            "segment_id": None,
            "origin": "hold",
            "shape": shape,
            "view": str(measured["view"]),
            "duration_s": hold_shapes._duration(row),
            "view_width": float(measured["view_width"]),
        }
        row_values.update(_feature_values(row, ordinary))
        rows.append(row_values)

    joined: dict[tuple[str, Any, int], Mapping[str, Any]] = {}
    for row in segment_table.to_dict("records"):
        key = (
            str(row.get("clip_id") or "").strip(),
            hold_shapes._hold_key(row.get("hold_id")),
            _as_int(row.get("segment_id")),
        )
        joined[key] = row

    for label in segment_shapes.read_label_rows(segment_shapes.labels_path(root)):
        key = (
            str(label["clip_id"]),
            hold_shapes._hold_key(label["hold_id"]),
            int(label["segment_id"]),
        )
        row = joined.get(key)
        if row is None:
            continue
        width, view_name = window_view(key[0], key[1], label["start_ms"], label["end_ms"])
        duration = hold_shapes._as_float(row.get("duration_s"))
        if math.isnan(duration):
            start = hold_shapes._as_float(row.get("start_ms"))
            end = hold_shapes._as_float(row.get("end_ms"))
            duration = max(0.0, end - start) / 1000.0 if math.isfinite(end) else 0.0
        row_values = {
            "clip_id": key[0],
            "hold_id": key[1],
            "segment_id": key[2],
            "origin": "segment",
            "shape": str(label["shape"]),
            "view": view_name,
            "duration_s": duration,
            "view_width": width,
        }
        row_values.update(_feature_values(row, ordinary))
        rows.append(row_values)

    frame = pd.DataFrame(rows, columns=list(ROW_COLUMNS) + features)
    dropped: dict[str, int] = {}
    if not frame.empty:
        not_a_hold = frame["shape"] == hold_shapes.NOT_A_HOLD
        if not_a_hold.any():
            dropped[hold_shapes.NOT_A_HOLD] = int(not_a_hold.sum())
            frame = frame.loc[~not_a_hold]
        counts = frame["shape"].value_counts()
        too_few = {
            str(name): int(count) for name, count in counts.items() if count < MIN_CLASS_ROWS
        }
        dropped.update(too_few)
        if too_few:
            frame = frame.loc[~frame["shape"].isin(too_few)]
        frame = frame.reset_index(drop=True)
    frame.attrs["features"] = features
    frame.attrs["dropped"] = dropped
    return frame


def clip_view_widths(
    clip_id: str,
    data: str | pathlib.Path | None = None,
    source: str = DEFAULT_SOURCE,
) -> dict[Any, float]:
    """One clip's ``{hold_id: view_width}``; ``{}`` when it cannot be measured."""
    try:
        rows = view.clip_hold_views(str(clip_id), _root(data), source)
    except (FileNotFoundError, ValueError):
        return {}
    return {hold_shapes._hold_key(row["hold_id"]): float(row["view_width"]) for row in rows}


# --------------------------------------------------------------------------- #
# Fitting and grouped cross-validation
# --------------------------------------------------------------------------- #


def build_model(kind: str, params: Mapping[str, Any] | None = None) -> Pipeline:
    """One candidate family as an unfit pipeline: impute, then the estimator.

    The imputer is part of every family so :func:`export_model` always has a
    single, explicit preprocessing contract: NaN is replaced by the training
    median. Logistic regression adds the standard scaler the export carries in
    ``scale``.
    """
    options = dict(params or {})
    impute = ("impute", SimpleImputer(strategy="median"))
    if kind == "logreg":
        # lbfgs is multinomial for a multiclass target in sklearn 1.5, which is
        # what the export's coef/intercept arrays and softmax mirror.
        estimator: Any = LogisticRegression(
            C=float(options.get("C", 1.0)),
            class_weight="balanced",
            max_iter=2000,
            random_state=SEED,
        )
        return Pipeline([impute, ("scale", StandardScaler()), ("model", estimator)])
    if kind == "tree":
        estimator = DecisionTreeClassifier(
            max_depth=options.get("max_depth"),
            class_weight="balanced",
            random_state=SEED,
        )
        return Pipeline([impute, ("model", estimator)])
    if kind == "forest":
        estimator = RandomForestClassifier(
            n_estimators=200,
            max_depth=options.get("max_depth"),
            min_samples_leaf=int(options.get("min_samples_leaf", 1)),
            class_weight="balanced_subsample",
            random_state=SEED,
        )
        return Pipeline([impute, ("model", estimator)])
    if kind == "gbt":
        estimator = GradientBoostingClassifier(
            n_estimators=int(options.get("n_estimators", 100)),
            max_depth=int(options.get("max_depth", 3)),
            learning_rate=0.1,
            random_state=SEED,
        )
        return Pipeline([impute, ("model", estimator)])
    raise ValueError(f"unknown model family: {kind!r}; expected one of {', '.join(FAMILIES)}")


def fit_model(
    kind: str,
    params: Mapping[str, Any] | None,
    X: np.ndarray,
    y: np.ndarray,
) -> Pipeline:
    """Fit one family to ``X``/``y`` and return the pipeline."""
    return build_model(kind, params).fit(X, y)


def cv_folds(
    targets: Sequence[Any],
    groups: Sequence[Any],
    *,
    n_splits: int = OUTER_SPLITS,
    seed: int = SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The ``(train, test)`` index arrays of a grouped stratified split.

    ``groups`` is the clip id: every row of a clip lands on exactly one side of
    every fold, so a model is never asked about a hold whose clip it has seen.
    """
    values = np.asarray(targets, dtype=object)
    group_values = np.asarray(groups, dtype=object)
    if len(values) != len(group_values):
        raise ValueError("targets and groups must have the same length")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    placeholder = np.zeros(len(values), dtype=np.float64)
    return [(train, test) for train, test in splitter.split(placeholder, values, group_values)]


def select_hyperparameters(
    kind: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    n_splits: int = INNER_SPLITS,
    seed: int = SEED,
) -> tuple[dict[str, Any], float]:
    """The family's best grid entry by mean grouped-CV accuracy, and that score.

    Runs an inner grouped CV on the rows it is given — which, in the nested
    evaluation, are the outer training folds only — so the choice never sees the
    rows the outer accuracy is measured on. An exact tie keeps the earlier grid
    entry, which :data:`CANDIDATE_GRIDS` orders simple to complex.
    """
    folds = cv_folds(y, groups, n_splits=n_splits, seed=seed)
    best = dict(CANDIDATE_GRIDS[kind][0])
    best_score = -math.inf
    for params in CANDIDATE_GRIDS[kind]:
        scores = []
        for train, test in folds:
            model = fit_model(kind, params, X[train], y[train])
            scores.append(float(np.mean(model.predict(X[test]) == y[test])))
        score = float(np.mean(scores))
        if score > best_score + 1e-12:
            best = dict(params)
            best_score = score
    return best, best_score


def _aligned_proba(model: Pipeline, X: np.ndarray, classes: Sequence[str]) -> np.ndarray:
    """``model.predict_proba`` re-columned to ``classes`` when a fold saw fewer."""
    proba = model.predict_proba(X)
    out = np.zeros((len(X), len(classes)), dtype=np.float64)
    index = {name: position for position, name in enumerate(classes)}
    for column, name in enumerate(model.classes_):
        position = index.get(str(name))
        if position is not None:
            out[:, position] = proba[:, column]
    return out


# --------------------------------------------------------------------------- #
# The portable model: export and numpy-only prediction
# --------------------------------------------------------------------------- #


def _tree_payload(tree: Any) -> dict[str, list[Any]]:
    """One fitted classifier tree as flat arrays plus a per-leaf distribution.

    sklearn's rule is exactly ``x[feature] <= threshold`` goes left; leaves are
    the nodes whose left child is ``-1``. ``tree.value`` at a leaf already holds
    the weighted class counts sklearn normalises, so the export stores that
    normalised distribution and the walk needs no counts.
    """
    inner = tree.tree_
    classes = int(inner.value.shape[2])
    values: list[list[float]] = []
    for node in range(inner.node_count):
        counts = np.asarray(inner.value[node, 0], dtype=np.float64)
        total = float(counts.sum())
        values.append((counts / total).tolist() if total > 0 else [1.0 / classes] * classes)
    return {
        "feature": inner.feature.tolist(),
        "threshold": inner.threshold.tolist(),
        "left": inner.children_left.tolist(),
        "right": inner.children_right.tolist(),
        "value": values,
    }


def _regression_tree_payload(tree: Any) -> dict[str, list[Any]]:
    """One gradient-boosting regression tree: flat arrays plus leaf values."""
    inner = tree.tree_
    return {
        "feature": inner.feature.tolist(),
        "threshold": inner.threshold.tolist(),
        "left": inner.children_left.tolist(),
        "right": inner.children_right.tolist(),
        "value": [float(inner.value[node, 0, 0]) for node in range(inner.node_count)],
    }


def export_model(
    fitted_pipeline: Pipeline,
    classes: Sequence[Any],
    features: Sequence[str],
) -> dict[str, Any]:
    """A fitted family as the version 1 JSON :func:`predict_json` evaluates.

    ``fitted_pipeline`` must be a pipeline from :func:`build_model`: the shared
    imputer supplies ``impute``, logistic regression adds ``scale``/``coef``/
    ``intercept``, tree and forest list ``trees`` with per-leaf class
    distributions, and gradient boosting lists per-class regression trees plus
    the raw ``init`` scores and ``learning_rate``. No sklearn object is left in
    the payload.
    """
    if not isinstance(fitted_pipeline, Pipeline):
        raise TypeError("export_model expects a pipeline from build_model")
    steps = fitted_pipeline.named_steps
    imputer = steps["impute"]
    estimator = steps["model"]
    feature_names = list(features)
    if len(feature_names) != int(estimator.n_features_in_):
        raise ValueError(
            f"{len(feature_names)} feature(s) exported but the model was fitted on "
            f"{int(estimator.n_features_in_)}"
        )
    impute = [float(value) for value in np.asarray(imputer.statistics_, dtype=np.float64)]
    if len(impute) != len(feature_names):
        raise ValueError("the imputer and the feature list disagree")
    if not all(math.isfinite(value) for value in impute):
        raise ValueError("a feature has no finite median to impute with")

    model_classes = [str(name) for name in estimator.classes_]
    if [str(name) for name in classes] != model_classes:
        raise ValueError("classes must be the estimator's classes, in its order")

    payload: dict[str, Any] = {
        "version": MODEL_VERSION,
        "kind": "",
        "classes": model_classes,
        "features": feature_names,
        "impute": impute,
    }

    if isinstance(estimator, LogisticRegression):
        scaler = steps["scale"]
        payload["kind"] = "logreg"
        payload["scale"] = {
            "mean": [float(value) for value in np.asarray(scaler.mean_, dtype=np.float64)],
            "sd": [float(value) for value in np.asarray(scaler.scale_, dtype=np.float64)],
        }
        payload["coef"] = np.asarray(estimator.coef_, dtype=np.float64).tolist()
        payload["intercept"] = [
            float(value) for value in np.asarray(estimator.intercept_, dtype=np.float64)
        ]
    elif isinstance(estimator, DecisionTreeClassifier):
        payload["kind"] = "tree"
        payload["trees"] = [_tree_payload(estimator)]
    elif isinstance(estimator, RandomForestClassifier):
        payload["kind"] = "forest"
        payload["trees"] = [_tree_payload(tree) for tree in estimator.estimators_]
    elif isinstance(estimator, GradientBoostingClassifier):
        payload["kind"] = "gbt"
        probe = np.zeros((1, int(estimator.n_features_in_)), dtype=np.float64)
        init = np.asarray(estimator._raw_predict_init(probe), dtype=np.float64)[0]
        payload["init"] = init.tolist()
        payload["learning_rate"] = float(estimator.learning_rate)
        payload["trees"] = [
            _regression_tree_payload(tree)
            for stage in estimator.estimators_
            for tree in np.asarray(stage).ravel()
        ]
    else:
        raise TypeError(f"cannot export {type(estimator).__name__}")

    return payload


def _feature_matrix(rows: Any, features: Sequence[str]) -> np.ndarray:
    """The selected features of ``rows`` as float64, NaN where unmeasured.

    Accepts a DataFrame or a sequence of mappings. A DataFrame is the shape
    :func:`training_rows` produces; mappings are what ``prelabel`` has for one
    hold, so the caller need not build a frame per hold.
    """
    names = list(features)
    if isinstance(rows, pd.DataFrame):
        missing = [name for name in names if name not in rows.columns]
        if missing:
            raise ValueError(f"rows lack feature(s): {', '.join(missing)}")
        if len(rows) == 0:
            return np.empty((0, len(names)), dtype=np.float64)
        columns = [
            pd.to_numeric(rows[name], errors="coerce").to_numpy(dtype=np.float64) for name in names
        ]
        return np.column_stack(columns) if columns else np.empty((len(rows), 0))
    records = list(rows)
    matrix = np.full((len(records), len(names)), np.nan, dtype=np.float64)
    for index, record in enumerate(records):
        for column, name in enumerate(names):
            matrix[index, column] = hold_shapes._as_float(record.get(name))
    return matrix


def _impute(matrix: np.ndarray, impute: np.ndarray) -> np.ndarray:
    """Replace non-finite cells with the training median, feature by feature."""
    filled = matrix.copy()
    for column in range(filled.shape[1]):
        missing = ~np.isfinite(filled[:, column])
        if missing.any():
            filled[missing, column] = impute[column]
    return filled


def _softmax(raw: np.ndarray) -> np.ndarray:
    """Row-wise softmax, shifted by the row max so a large score cannot overflow."""
    shifted = raw - raw.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=1, keepdims=True)


def _sigmoid(value: np.ndarray) -> np.ndarray:
    """The logistic function, stable for large positive and negative values."""
    out = np.empty_like(value)
    positive = value >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    exponent = np.exp(value[~positive])
    out[~positive] = exponent / (1.0 + exponent)
    return out


def _tree_nodes(tree: Mapping[str, Any], matrix: np.ndarray) -> np.ndarray:
    """The leaf index each row reaches in one exported tree."""
    left = np.asarray(tree["left"], dtype=np.int64)
    right = np.asarray(tree["right"], dtype=np.int64)
    feature = np.asarray(tree["feature"], dtype=np.int64)
    threshold = np.asarray(tree["threshold"], dtype=np.float64)
    nodes = np.zeros(len(matrix), dtype=np.int64)
    for index in range(len(matrix)):
        node = 0
        while left[node] != -1:
            node = left[node] if matrix[index, feature[node]] <= threshold[node] else right[node]
        nodes[index] = node
    return nodes


def _forest_proba(
    trees: Sequence[Mapping[str, Any]], matrix: np.ndarray, n_classes: int
) -> np.ndarray:
    """The mean of every tree's leaf distribution, exactly as sklearn does it."""
    total = np.zeros((len(matrix), n_classes), dtype=np.float64)
    for tree in trees:
        values = np.asarray(tree["value"], dtype=np.float64)
        total += values[_tree_nodes(tree, matrix)]
    return total / float(len(trees))


def _gbt_proba(model: Mapping[str, Any], matrix: np.ndarray, n_classes: int) -> np.ndarray:
    """Gradient boosting: init raw score + learning_rate * every tree, then link.

    Multiclass uses one regression tree per class per stage and a softmax;
    binary uses sklearn's single tree per stage and a sigmoid, matching
    :class:`GradientBoostingClassifier`'s own layout.
    """
    trees = list(model["trees"])
    init = np.asarray(model["init"], dtype=np.float64)
    rate = float(model["learning_rate"])
    per_stage = 1 if n_classes == 2 else n_classes
    stages = len(trees) // per_stage
    if per_stage == 1:
        raw = np.full(len(matrix), float(init[0]), dtype=np.float64)
        for stage in range(stages):
            raw += (
                rate
                * np.asarray(trees[stage]["value"], dtype=np.float64)[
                    _tree_nodes(trees[stage], matrix)
                ]
            )
        positive = _sigmoid(raw)
        return np.column_stack([1.0 - positive, positive])
    raw = np.tile(init, (len(matrix), 1))
    for stage in range(stages):
        for column in range(n_classes):
            tree = trees[stage * n_classes + column]
            raw[:, column] += (
                rate * np.asarray(tree["value"], dtype=np.float64)[_tree_nodes(tree, matrix)]
            )
    return _softmax(raw)


def predict_json(
    model: Mapping[str, Any],
    rows: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a portable model: ``(labels, probabilities)`` with numpy only.

    ``rows`` is a DataFrame (or a sequence of mappings) carrying the model's
    ``features``. Missing values are replaced by the model's ``impute`` medians;
    the probabilities are the same array sklearn's ``predict_proba`` returns and
    the labels are ``classes[argmax]``, so a mirrored Swift implementation can
    be checked against this function.
    """
    if int(model.get("version", 0)) != MODEL_VERSION:
        raise ValueError(f"unsupported model version: {model.get('version')!r}")
    kind = str(model.get("kind", ""))
    classes = [str(name) for name in model["classes"]]
    features = [str(name) for name in model["features"]]
    impute = np.asarray(model["impute"], dtype=np.float64)
    if len(impute) != len(features):
        raise ValueError("the model's impute and features disagree")
    matrix = _impute(_feature_matrix(rows, features), impute)

    if kind == "logreg":
        mean = np.asarray(model["scale"]["mean"], dtype=np.float64)
        sd = np.asarray(model["scale"]["sd"], dtype=np.float64)
        coef = np.asarray(model["coef"], dtype=np.float64)
        intercept = np.asarray(model["intercept"], dtype=np.float64)
        raw = ((matrix - mean) / sd) @ coef.T + intercept
        if coef.shape[0] == 1 and len(classes) == 2:
            # sklearn stores a binary logistic model as one coefficient row and
            # one sigmoid; the softmax is only the multiclass form.
            positive = _sigmoid(raw[:, 0])
            probabilities = np.column_stack([1.0 - positive, positive])
        else:
            probabilities = _softmax(raw)
    elif kind in ("tree", "forest"):
        probabilities = _forest_proba(model["trees"], matrix, len(classes))
    elif kind == "gbt":
        probabilities = _gbt_proba(model, matrix, len(classes))
    else:
        raise ValueError(f"unknown model kind: {kind!r}")

    indices = probabilities.argmax(axis=1)
    labels = np.array([classes[index] for index in indices], dtype=object)
    return labels, probabilities


def write_model(model: Mapping[str, Any], data: str | pathlib.Path | None = None) -> pathlib.Path:
    """Write the portable model atomically to its git-ignored location."""
    path = model_path(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    temp_path = pathlib.Path(temp_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(model, stream, ensure_ascii=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temp_path, 0o644)
        temp_path.replace(path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
    return path


def load_model(data: str | pathlib.Path | None = None) -> dict[str, Any] | None:
    """The portable model, or ``None`` when it is missing or not usable.

    A file that is absent is the normal state before the first ``train``; a file
    that is present but not version 1 (or carries no features) is treated the
    same way, so ``prelabel`` falls back to the rule instead of failing a run.
    """
    path = model_path(data)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    if int(payload.get("version", 0)) != MODEL_VERSION or not payload.get("features"):
        return None
    return payload


# --------------------------------------------------------------------------- #
# Prelabel helpers
# --------------------------------------------------------------------------- #


def hold_features(
    model: Mapping[str, Any],
    row: Mapping[str, Any],
    *,
    duration_s: float,
    view_width: float,
) -> dict[str, float] | None:
    """One hold's feature values in the model's order, or ``None`` if it cannot.

    ``duration_s`` and ``view_width`` come from the caller because the hold
    summary does not carry the name the model uses; every other feature is read
    from the row and left NaN when blank (the model imputes it). A hold summary
    that does not carry *any* of the model's ordinary features is a different
    schema — a model guess from medians alone would be dishonest, so the caller
    falls back to the rule.
    """
    names = [str(name) for name in model.get("features") or []]
    if not names:
        return None
    ordinary = [name for name in names if name not in SPECIAL_FEATURES]
    if not any(name in row for name in ordinary):
        return None
    values: dict[str, float] = {}
    for name in names:
        if name == "duration_s":
            values[name] = float(duration_s)
        elif name == "view_width":
            values[name] = float(view_width)
        else:
            values[name] = hold_shapes._as_float(row.get(name))
    return values


def predict_hold(
    model: Mapping[str, Any],
    hold: Mapping[str, Any],
    *,
    clip_id: str,
    data: str | pathlib.Path | None = None,
    source: str = DEFAULT_SOURCE,
    view_widths: Mapping[Any, float] | None = None,
) -> tuple[str, float] | None:
    """The model's ``(shape, max probability)`` for one hold, or ``None``.

    ``None`` means the row cannot be featurised and the caller must fall back to
    :func:`handstand.hold_shapes.predict_shape`. The view width is measured only
    when the model asks for it; ``view_widths`` lets a caller that pre-labels a
    whole clip reuse one measurement pass.
    """
    width = math.nan
    if "view_width" in (model.get("features") or []):
        widths = view_widths
        if widths is None:
            widths = clip_view_widths(clip_id, data, source)
        width = float(widths.get(hold_shapes._hold_key(hold.get("hold_id")), math.nan))
    values = hold_features(
        model,
        hold,
        duration_s=hold_shapes._duration(hold),
        view_width=width,
    )
    if values is None:
        return None
    labels, probabilities = predict_json(model, [values])
    return str(labels[0]), float(probabilities[0].max())


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class FamilyResult:
    """One candidate's outer-CV numbers, for the report and for ``train``."""

    name: str
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    recall: dict[str, float]
    confusion: np.ndarray
    columns: tuple[str, ...]
    by_origin: dict[str, tuple[int, float]]
    by_view: dict[str, tuple[int, float]]
    thresholds: dict[str, tuple[int, float, float]]
    chosen: tuple[dict[str, Any], ...]


@dataclasses.dataclass(frozen=True)
class Evaluation:
    """The report, its rows, and the winning family ``train`` should fit."""

    text: str
    families: dict[str, FamilyResult]
    winner: str
    winner_accuracy: float
    classes: tuple[str, ...]
    features: tuple[str, ...]
    rows: int
    groups: int
    dropped: dict[str, int]
    report_path: pathlib.Path | None = None


def _used_features(frame: pd.DataFrame) -> list[str]:
    """The row frame's features that have at least one value to learn from."""
    names = list(frame.attrs.get("features") or [])
    return [name for name in names if name in frame.columns and bool(frame[name].notna().any())]


def _family_result(
    name: str,
    truth: np.ndarray,
    prediction: np.ndarray,
    probabilities: np.ndarray,
    classes: Sequence[str],
    origin: np.ndarray,
    view_name: np.ndarray,
    chosen: Sequence[Mapping[str, Any]],
) -> FamilyResult:
    """Every number the report quotes for one candidate, on its outer predictions.

    A prediction outside ``classes`` — the rule's ``unmeasured`` when a hold has
    no medians — is a wrong answer, not an unmeasured one: it lowers the
    accuracy, keeps the true class's recall denominator, and appears as an extra
    column (the rule's ``unmeasured``) in the confusion matrix. Dropping those
    rows would flatter the baseline exactly where it gives up, which is the
    opposite of honest.
    """
    class_list = [str(label) for label in classes]
    extra = tuple(sorted({str(label) for label in prediction} - set(class_list)))
    columns = tuple(class_list) + extra
    # Rows are the true classes; columns add whatever the candidate predicted
    # outside them (the rule's "unmeasured"). sklearn's confusion_matrix takes
    # one label list for both axes, so the row for such a column would be a
    # phantom class of truths — build the counts directly instead.
    row_index = {label: index for index, label in enumerate(class_list)}
    column_index = {label: index for index, label in enumerate(columns)}
    confusion = np.zeros((len(class_list), len(columns)), dtype=np.int64)
    for actual, guessed in zip(truth, prediction, strict=True):
        confusion[row_index[str(actual)], column_index[str(guessed)]] += 1
    inside = confusion[:, : len(class_list)]
    total = int(confusion.sum())
    accuracy = float(np.mean(prediction == truth)) if total else math.nan

    support = confusion.sum(axis=1)
    recall_values = np.divide(
        np.diag(inside),
        support,
        out=np.zeros(len(class_list), dtype=np.float64),
        where=support > 0,
    )
    balanced = float(recall_values.mean()) if len(recall_values) else math.nan
    predicted_totals = inside.sum(axis=0)
    precision = np.divide(
        np.diag(inside),
        predicted_totals,
        out=np.zeros(len(class_list), dtype=np.float64),
        where=predicted_totals > 0,
    )
    f1_values = np.divide(
        2.0 * precision * recall_values,
        precision + recall_values,
        out=np.zeros(len(class_list), dtype=np.float64),
        where=(precision + recall_values) > 0,
    )
    macro = float(f1_values.mean()) if len(f1_values) else math.nan

    by_origin: dict[str, tuple[int, float]] = {}
    for value in ("hold", "segment"):
        mask = origin == value
        if mask.any():
            by_origin[value] = (
                int(mask.sum()),
                float(np.mean(prediction[mask] == truth[mask])),
            )
    by_view: dict[str, tuple[int, float]] = {}
    for value in view.VIEWS:
        mask = view_name == value
        if mask.any():
            by_view[value] = (
                int(mask.sum()),
                float(np.mean(prediction[mask] == truth[mask])),
            )

    thresholds: dict[str, tuple[int, float, float]] = {}
    confidence = probabilities.max(axis=1) if probabilities.size else np.zeros(len(truth))
    for threshold in (0.6, 0.8):
        keep = confidence >= threshold
        count = int(keep.sum())
        share = count / total if total else math.nan
        correct = float(np.mean(prediction[keep] == truth[keep])) if count else math.nan
        thresholds[f"{threshold:.1f}"] = (count, share, correct)

    return FamilyResult(
        name=name,
        accuracy=accuracy,
        balanced_accuracy=balanced,
        macro_f1=macro,
        recall={
            str(label): float(value) for label, value in zip(class_list, recall_values, strict=True)
        },
        confusion=confusion,
        columns=columns,
        by_origin=by_origin,
        by_view=by_view,
        thresholds=thresholds,
        chosen=tuple(dict(params) for params in chosen),
    )


def _percent(value: float) -> str:
    """One accuracy as a percentage, ``n/a`` when it was never measured."""
    return f"{100.0 * value:.1f} %" if math.isfinite(value) else "n/a"


def _dropped_text(dropped: Mapping[str, int]) -> str:
    """One line saying what was left out of training, and why."""
    if not dropped:
        return "dropped labels: none"
    parts = []
    for label, count in dropped.items():
        reason = "not a shape" if label == hold_shapes.NOT_A_HOLD else f"< {MIN_CLASS_ROWS} rows"
        parts.append(f"{label}={count} ({reason})")
    return "dropped labels: " + ", ".join(parts)


def _winner_text(families: Mapping[str, FamilyResult]) -> tuple[str, str]:
    """The winning family and why, with the one-point simplicity tie-break."""
    best = max(FAMILIES, key=lambda name: families[name].accuracy)
    best_accuracy = families[best].accuracy
    winner = next(
        name for name in FAMILIES if families[name].accuracy >= best_accuracy - 0.01 - 1e-12
    )
    if winner == best:
        why = f"highest outer accuracy ({_percent(best_accuracy)})"
    else:
        why = (
            f"within 1 point of {best} ({_percent(best_accuracy)}) and "
            f"{winner} is the simpler family"
        )
    return winner, why


def _report_text(
    frame: pd.DataFrame,
    families: Mapping[str, FamilyResult],
    classes: Sequence[str],
    features: Sequence[str],
    groups: int,
    source: str,
    stamp: str,
) -> str:
    """The whole evaluation report, in the order a reader needs it."""
    origins = frame["origin"].value_counts()
    hold_rows = int(origins.get("hold", 0))
    segment_rows = int(origins.get("segment", 0))
    lines = [
        f"shape model report — {stamp}",
        f"data: source {source}; {len(frame)} row(s) over {groups} clip(s)",
        f"  whole holds: {hold_rows}, reviewed segments: {segment_rows}",
        f"  classes: {', '.join(classes)}",
        f"  features: {len(features)} ({', '.join(features)})",
        "  " + _dropped_text(frame.attrs.get("dropped", {})),
        (
            f"grouped CV: StratifiedGroupKFold(n_splits={OUTER_SPLITS}, shuffle=True, "
            f"random_state={SEED}) by clip_id; hyper-parameters by inner "
            f"{INNER_SPLITS}-fold CV on each training fold"
        ),
        "",
        "family   accuracy  balanced  macro-F1   p>=0.6 (share)   p>=0.8 (share)",
    ]
    for name in ("rule",) + FAMILIES:
        result = families[name]
        low = result.thresholds["0.6"]
        high = result.thresholds["0.8"]
        lines.append(
            f"{name:<8} {_percent(result.accuracy):>8}  {_percent(result.balanced_accuracy):>8}  "
            f"{_percent(result.macro_f1):>8}   "
            f"{_percent(low[2]):>6} ({low[1] * 100:4.0f} %)   "
            f"{_percent(high[2]):>6} ({high[1] * 100:4.0f} %)"
        )

    lines.extend(["", "per-class recall:"])
    label_width = max(10, max(len(label) for label in classes) + 2)
    lines.append("  family   " + "".join(f"{label:>{label_width}}" for label in classes))
    for name in ("rule",) + FAMILIES:
        result = families[name]
        lines.append(
            f"  {name:<8} "
            + "".join(f"{_percent(result.recall[label]):>{label_width}}" for label in classes)
        )

    for name in ("rule",) + FAMILIES:
        result = families[name]
        columns = list(result.columns)
        width = max(10, max(len(label) for label in columns) + 2)
        lines.extend(["", f"confusion matrix — {name} (rows truth, cols predicted)"])
        lines.append("  truth     " + "".join(f"{label:>{width}}" for label in columns))
        for label, row in zip(classes, result.confusion, strict=True):
            lines.append(
                f"  {label:<{width}} " + "".join(f"{int(value):>{width}}" for value in row)
            )

    lines.extend(["", "accuracy by origin (n / accuracy):"])
    lines.append("  family   " + "".join(f"{value:>18}" for value in ("hold", "segment")))
    for name in ("rule",) + FAMILIES:
        cells = []
        for value in ("hold", "segment"):
            count, accuracy = families[name].by_origin.get(value, (0, math.nan))
            cells.append(f"{count:>6} / {_percent(accuracy):>7}")
        lines.append(f"  {name:<8} " + "".join(f"{cell:>18}" for cell in cells))

    lines.extend(["", "accuracy by view (n / accuracy):"])
    lines.append("  family   " + "".join(f"{value:>18}" for value in view.VIEWS))
    for name in ("rule",) + FAMILIES:
        cells = []
        for value in view.VIEWS:
            count, accuracy = families[name].by_view.get(value, (0, math.nan))
            cells.append(f"{count:>6} / {_percent(accuracy):>7}")
        lines.append(f"  {name:<8} " + "".join(f"{cell:>18}" for cell in cells))

    winner, why = _winner_text(families)
    lines.extend(
        [
            "",
            f"winner: {winner} (outer accuracy {_percent(families[winner].accuracy)})",
            f"  rule baseline: {_percent(families['rule'].accuracy)}",
            f"  choice: {why}",
        ]
    )
    return "\n".join(lines)


def _evaluate_frame(
    frame: pd.DataFrame,
    source: str,
    when: dt.datetime | None = None,
) -> Evaluation:
    """Run the nested grouped CV on prepared rows and build the report."""
    if frame.empty:
        raise ValueError("no training rows: review some holds in data/labels/hold_shapes.csv first")
    features = _used_features(frame)
    if not features:
        raise ValueError("no feature has a value to learn from")
    matrix = frame[features].to_numpy(dtype=np.float64)
    truth = frame["shape"].to_numpy(dtype=object)
    groups = frame["clip_id"].to_numpy(dtype=object)
    classes = tuple(sorted({str(value) for value in truth}))
    if len(classes) < 2:
        raise ValueError(f"need at least two shapes to classify, found {classes}")

    folds = cv_folds(truth, groups, n_splits=OUTER_SPLITS)
    rule_prediction = np.array(
        [hold_shapes.predict_shape(row)[0] for row in frame.to_dict("records")],
        dtype=object,
    )
    class_index = {name: position for position, name in enumerate(classes)}
    rule_probability = np.zeros((len(frame), len(classes)), dtype=np.float64)
    for index, label in enumerate(rule_prediction):
        position = class_index.get(str(label))
        if position is not None:
            rule_probability[index, position] = 1.0

    predictions: dict[str, np.ndarray] = {"rule": rule_prediction}
    probabilities: dict[str, np.ndarray] = {"rule": rule_probability}
    chosen: dict[str, list[dict[str, Any]]] = {}
    for name in FAMILIES:
        prediction = np.empty(len(frame), dtype=object)
        probability = np.zeros((len(frame), len(classes)), dtype=np.float64)
        chosen[name] = []
        for train, test in folds:
            # The inner CV sees only this outer fold's training rows, so its
            # choice cannot leak the outer test rows into the reported accuracy.
            params, _score = select_hyperparameters(
                name, matrix[train], truth[train], groups[train], n_splits=INNER_SPLITS
            )
            model = fit_model(name, params, matrix[train], truth[train])
            prediction[test] = model.predict(matrix[test])
            probability[test] = _aligned_proba(model, matrix[test], classes)
            chosen[name].append(params)
        predictions[name] = prediction
        probabilities[name] = probability

    origin = frame["origin"].to_numpy(dtype=object)
    view_names = frame["view"].to_numpy(dtype=object)
    results = {
        name: _family_result(
            name,
            truth,
            predictions[name],
            probabilities[name],
            classes,
            origin,
            view_names,
            chosen.get(name, []),
        )
        for name in ("rule",) + FAMILIES
    }
    winner, _why = _winner_text(results)
    stamp = (when or dt.datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    text = _report_text(frame, results, classes, features, len(set(groups.tolist())), source, stamp)
    return Evaluation(
        text=text,
        families=results,
        winner=winner,
        winner_accuracy=results[winner].accuracy,
        classes=classes,
        features=tuple(features),
        rows=len(frame),
        groups=len(set(groups.tolist())),
        dropped=dict(frame.attrs.get("dropped", {})),
    )


def _write_report(
    text: str,
    data: str | pathlib.Path | None = None,
    when: dt.datetime | None = None,
) -> pathlib.Path:
    """Write the report under ``<data>/reports/shape_model/``."""
    path = report_path(data, when)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def evaluate(
    data: str | pathlib.Path | None = None,
    source: str = DEFAULT_SOURCE,
    *,
    when: dt.datetime | None = None,
    write: bool = True,
) -> Evaluation:
    """Build the rows, run every candidate's nested CV and report the winner.

    Nothing is fitted on the full dataset and no model is written: this is the
    measurement. The report goes to
    ``<data>/reports/shape_model/<YYYY-MM-DD_HHMMSS>.txt`` when ``write`` is
    true.
    """
    frame = training_rows(data, source)
    result = _evaluate_frame(frame, source, when)
    if write:
        result = dataclasses.replace(result, report_path=_write_report(result.text, data, when))
    return result


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #


def train(
    data: str | pathlib.Path | None = None,
    source: str = DEFAULT_SOURCE,
    *,
    when: dt.datetime | None = None,
) -> pathlib.Path:
    """Evaluate, then fit the winning family on every row and write the model.

    The final hyper-parameters are chosen with a grouped 5-fold CV on **all**
    rows, and the model is then fitted on all of them. ``prelabel`` reads the
    written ``<data>/models/shape_model.json`` from the next run on.
    """
    root = _root(data)
    frame = training_rows(root, source)
    result = _evaluate_frame(frame, source, when)
    report = _write_report(result.text, root, when)

    features = list(result.features)
    matrix = frame[features].to_numpy(dtype=np.float64)
    truth = frame["shape"].to_numpy(dtype=object)
    groups = frame["clip_id"].to_numpy(dtype=object)
    params, _score = select_hyperparameters(
        result.winner, matrix, truth, groups, n_splits=OUTER_SPLITS
    )
    model = fit_model(result.winner, params, matrix, truth)
    payload = export_model(model, model.classes_, features)
    path = write_model(payload, root)

    print(result.text)
    print(f"report {report}")
    print(f"model {path}")
    print(f"family {result.winner} (parameters {params})")
    print(
        f"expected accuracy {_percent(result.winner_accuracy)} "
        f"(grouped {OUTER_SPLITS}-fold CV over {len(frame)} row(s))"
    )
    return path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_arg_parser() -> argparse.ArgumentParser:
    """The ``python -m handstand.shape_model`` command line."""
    parser = argparse.ArgumentParser(
        prog="python -m handstand.shape_model",
        description="Learn, evaluate and export the hold-shape classifier.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("evaluate", "run the nested grouped CV and write the report (no model)"),
        ("train", "evaluate, then fit the winner and write data/models/shape_model.json"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument(
            "--data",
            type=pathlib.Path,
            default=None,
            help="data directory (default: $HANDSTAND_DATA)",
        )
        command.add_argument(
            "--source",
            choices=SOURCES,
            default=DEFAULT_SOURCE,
            help=f"which features to read (default: {DEFAULT_SOURCE})",
        )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``evaluate`` or ``train``; exit 2 when the data cannot be read."""
    args = build_arg_parser().parse_args(argv)
    root = pathlib.Path(args.data) if args.data is not None else None
    try:
        if args.command == "evaluate":
            result = evaluate(root, args.source)
            print(result.text)
            print(f"report {result.report_path}")
        else:
            train(root, args.source)
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"shape_model: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
