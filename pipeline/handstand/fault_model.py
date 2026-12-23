"""Train per-fault binary classifiers from the reviewed fault windows.

The labelling loop (:mod:`handstand.fault_windows`) produces
``data/labels/fault_windows.csv`` and its manifest carries each window's
identity, ``session_date``/``athlete`` and the existing window score. This module
turns every reviewed window into the same 16 values the scorer uses
(:data:`handstand.score.SCORE_FEATURES`)::

    values = score.hold_values(
        score.window_table(table, hold_id, start_ms, end_ms), hold_id
    )

The medians and the two window spreads are the contract the iOS side can reuse,
so a saved model's feature list is exactly :data:`~handstand.score.SCORE_FEATURES`.

Models
------

For every fault with at least :data:`MIN_POSITIVES` positive windows, three
learners are compared:

* ``logreg`` — median impute, standard scale, balanced logistic regression;
* ``gbt`` — binary :class:`~sklearn.ensemble.GradientBoostingClassifier`
  (the family the Core ML export route is built around);
* ``knn`` — distance-weighted k-NN on imputed/scaled features, a Python-only
  baseline.

Faults with too few positives are reported as insufficient and not trained.
Evaluation uses **grouped** stratified cross-validation over
``(session_date, athlete)`` (the skater's session, and athlete when present),
never plain random CV: windows from one clip or session are correlated. Each
fault is reported with precision, recall, F1 and ROC-AUC — pooled out-of-fold
and as a mean ± population SD across folds — against two baselines: the majority
class and a threshold on the existing window score (chosen on each training
fold to maximise training F1, fault when the score is at or below it).

CLI::

    cd pipeline
    uv run python -m handstand.fault_model            # report + fitted models
    uv run python -m handstand.fault_model evaluate   # report only

The report is written to ``<data>/reports/fault_model/<YYYY-MM-DD>.md`` and the
portable models to ``<data>/models/fault_<fault>_{logreg,gbt}.json``; both are
under the git-ignored ``data/`` directory.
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
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from handstand import fault_windows, features, score, shape_model
from handstand.features import DEFAULT_SOURCE
from handstand.hold_shapes import _hold_key
from handstand.paths import data_dir
from handstand.postprocess import SOURCES

__all__ = [
    "BASELINE_FAMILIES",
    "CANDIDATE_FAMILIES",
    "CV_SPLITS",
    "FEATURE_NAMES",
    "LABEL_PREFIX",
    "KNN_NEIGHBORS",
    "MIN_POSITIVES",
    "MODEL_DIRNAME",
    "REPORT_DIRNAME",
    "SAVED_FAMILIES",
    "SEED",
    "FaultEvaluation",
    "FaultResult",
    "Metric",
    "ModelResult",
    "build_arg_parser",
    "build_model",
    "cv_folds",
    "evaluate",
    "fit_model",
    "group_key",
    "main",
    "model_path",
    "report_path",
    "train",
    "window_rows",
]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

#: ``<data>/models`` and the report directory under ``<data>/reports``.
MODEL_DIRNAME = "models"
REPORT_DIRNAME = "fault_model"

#: The per-window feature names, in the scorer's own order.
FEATURE_NAMES: tuple[str, ...] = tuple(score.SCORE_FEATURES)

#: Minimum positive windows a fault needs before a classifier is trained.
#: In the reviewed set overbalance has 53 and underbalance 15; the next largest
#: fault (banana) has 11, which is reported as insufficient.
MIN_POSITIVES = 15

#: Families whose fitted model is written to ``<data>/models``.
SAVED_FAMILIES: tuple[str, ...] = ("logreg", "gbt")

#: Baselines and learned families, in report order.
BASELINE_FAMILIES: tuple[str, ...] = ("majority", "score_threshold", "knn")
CANDIDATE_FAMILIES: tuple[str, ...] = (*BASELINE_FAMILIES, *SAVED_FAMILIES)

#: k-NN baseline's neighbourhood size and the grouped-CV defaults.
KNN_NEIGHBORS = 5
CV_SPLITS = 5
SEED = 0

#: Prefix of the reviewed fault-flag columns carried beside the features. A
#: prefix is needed because ``banana`` is both a fault label and a feature name.
LABEL_PREFIX = "label_"

#: Row columns of :func:`window_rows`, before the label and feature columns.
ROW_COLUMNS: tuple[str, ...] = (
    "clip_id",
    "hold_id",
    "start_ms",
    "end_ms",
    "session_date",
    "athlete",
    "group",
    "window_score",
)


# --------------------------------------------------------------------------- #
# Paths and small helpers
# --------------------------------------------------------------------------- #


def _root(data: str | pathlib.Path | None = None) -> pathlib.Path:
    """The data directory, or the shared default when ``data`` is ``None``."""
    return pathlib.Path(data) if data is not None else data_dir()


def report_path(
    data: str | pathlib.Path | None = None,
    when: dt.datetime | None = None,
) -> pathlib.Path:
    """``<data>/reports/fault_model/<YYYY-MM-DD>.md`` for one report."""
    date = (when or dt.datetime.now()).strftime("%Y-%m-%d")
    return _root(data) / "reports" / REPORT_DIRNAME / f"{date}.md"


def model_path(
    fault: str,
    kind: str,
    data: str | pathlib.Path | None = None,
) -> pathlib.Path:
    """``<data>/models/fault_<fault>_<kind>.json`` for one saved model."""
    return _root(data) / MODEL_DIRNAME / f"fault_{fault}_{kind}.json"


def _as_int(value: object, default: int = 0) -> int:
    """Coerce a CSV cell to an int, ``default`` when blank or unreadable."""
    text = str(value or "").strip()
    if not text:
        return default
    try:
        number = float(text)
    except ValueError:
        return default
    return int(number) if math.isfinite(number) else default


def _as_float(value: object) -> float:
    """Coerce a CSV cell to a float, NaN when blank or unreadable."""
    text = str(value or "").strip()
    if not text:
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def group_key(session_date: object, athlete: object, clip_id: object) -> str:
    """The CV group of one window: its session and athlete where present.

    A session alone is the common case (the reviewed manifest has no athlete
    column filled). When an athlete identifier exists, windows from two people
    on the same date must not share a fold, so it joins the session in the key.
    Only a window with neither piece of metadata falls back to its clip.
    """
    session = str(session_date or "").strip()
    who = str(athlete or "").strip()
    if session and who:
        return f"{session}|{who}"
    if session:
        return session
    if who:
        return f"athlete:{who}"
    return f"clip:{str(clip_id or '').strip()}"


def _read_manifest(root: pathlib.Path) -> dict[tuple[str, Any, int, int], dict[str, Any]]:
    """``(clip_id, hold_id, start_ms, end_ms) -> metadata`` from the fault manifest.

    The manifest is what prelabel wrote beside the label strips; each row carries
    the session/athlete grouping fields and the existing window score. Missing
    or unreadable manifests are simply empty, with :func:`window_rows` falling
    back to the catalogue and a NaN score.
    """
    path = fault_windows.manifest_path(root)
    metadata: dict[tuple[str, Any, int, int], dict[str, Any]] = {}
    if not path.is_file():
        return metadata
    with path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            clip_id = str(raw.get("clip_id") or "").strip()
            if not clip_id:
                continue
            key = (
                clip_id,
                _hold_key(raw.get("hold_id")),
                _as_int(raw.get("start_ms")),
                _as_int(raw.get("end_ms")),
            )
            metadata[key] = {
                "session_date": str(raw.get("session_date") or "").strip(),
                "athlete": str(raw.get("athlete") or "").strip(),
                "window_score": _as_float(raw.get("score")),
            }
    return metadata


# --------------------------------------------------------------------------- #
# Window rows
# --------------------------------------------------------------------------- #


def window_rows(
    data: str | pathlib.Path | None = None,
    source: str = DEFAULT_SOURCE,
) -> pd.DataFrame:
    """Every reviewed fault window featurised with the scorer's own values.

    Reads ``labels/fault_windows.csv``, joins each row to the fault manifest (or
    the catalogue for spacing metadata) and cuts each clip's feature table with
    :func:`handstand.score.window_table` before measuring
    :func:`handstand.score.hold_values`. A window whose clip/table cannot be read
    or has no measurable feature is skipped and recorded in
    ``frame.attrs["skipped"]`` rather than silently becoming an all-NaN row.
    """
    root = _root(data)
    labels = fault_windows.read_label_rows(fault_windows.labels_path(root))
    manifest = _read_manifest(root)
    catalogue = fault_windows.catalogue_metadata(root)
    directory = features.output_dir(root, source)

    tables: dict[str, pd.DataFrame | None] = {}
    skipped: list[tuple[tuple[str, Any, int, int], str]] = []
    rows: list[dict[str, Any]] = []
    columns = [
        *ROW_COLUMNS,
        *(f"{LABEL_PREFIX}{name}" for name in fault_windows.FAULTS),
        *FEATURE_NAMES,
    ]

    for label in labels:
        clip_id = str(label["clip_id"])
        hold_id = label["hold_id"]
        start_ms = int(label["start_ms"])
        end_ms = int(label["end_ms"])
        key = (clip_id, hold_id, start_ms, end_ms)

        if clip_id not in tables:
            path = directory / f"{clip_id}.parquet"
            if not path.is_file():
                skipped.append((key, f"no feature table: {path}"))
                tables[clip_id] = None
            else:
                try:
                    tables[clip_id] = features.read_clip_features(path)
                except (OSError, ValueError) as error:
                    skipped.append((key, str(error)))
                    tables[clip_id] = None
        table = tables[clip_id]
        if table is None:
            continue

        try:
            sliced = score.window_table(table, hold_id, start_ms, end_ms)
            values = score.hold_values(sliced, hold_id)
        except (KeyError, ValueError) as error:
            skipped.append((key, str(error)))
            continue
        if not any(math.isfinite(float(values.get(name, math.nan))) for name in FEATURE_NAMES):
            skipped.append((key, "no measurable feature values"))
            continue

        meta = manifest.get(key, {})
        cat = catalogue.get(clip_id, {})
        session_date = str(meta.get("session_date") or cat.get("session_date") or "").strip()
        athlete = str(meta.get("athlete") or cat.get("athlete") or "").strip()
        window_score = float(meta.get("window_score", math.nan))
        row: dict[str, Any] = {
            "clip_id": clip_id,
            "hold_id": hold_id,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "session_date": session_date,
            "athlete": athlete,
            "group": group_key(session_date, athlete, clip_id),
            "window_score": window_score,
        }
        for name in fault_windows.FAULTS:
            row[f"{LABEL_PREFIX}{name}"] = bool(label.get(name, False))
        for name in FEATURE_NAMES:
            row[name] = float(values.get(name, math.nan))
        rows.append(row)

    frame = pd.DataFrame(rows, columns=columns)
    frame.attrs["skipped"] = skipped
    frame.attrs["features"] = list(FEATURE_NAMES)
    return frame


# --------------------------------------------------------------------------- #
# Models and grouped cross-validation
# --------------------------------------------------------------------------- #


def build_model(kind: str) -> Pipeline:
    """One candidate family as an unfit pipeline from the shared contract.

    Every family starts with the same median imputer; logistic regression and
    k-NN add the standard scaler, while gradient boosting works on the imputed
    values directly. ``keep_empty_features`` keeps the feature dimension fixed
    even if one feature is entirely missing in a small training fold.
    """
    impute = ("impute", SimpleImputer(strategy="median", keep_empty_features=True))
    if kind == "logreg":
        estimator: Any = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=2000,
            random_state=SEED,
        )
        return Pipeline([impute, ("scale", StandardScaler()), ("model", estimator)])
    if kind == "knn":
        estimator = KNeighborsClassifier(n_neighbors=KNN_NEIGHBORS, weights="distance")
        return Pipeline([impute, ("scale", StandardScaler()), ("model", estimator)])
    if kind == "gbt":
        estimator = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.1,
            random_state=SEED,
        )
        return Pipeline([impute, ("model", estimator)])
    raise ValueError(f"unknown model family: {kind!r}")


def fit_model(kind: str, X: np.ndarray, y: np.ndarray) -> Pipeline:
    """Fit one candidate family to ``X``/``y`` and return the pipeline."""
    return build_model(kind).fit(X, y)


def cv_folds(
    targets: Sequence[Any],
    groups: Sequence[Any],
    *,
    n_splits: int = CV_SPLITS,
    seed: int = SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Grouped stratified ``(train, test)`` folds over session/athlete groups.

    ``groups`` is the key from :func:`group_key`: every window of a session (or
    a session+athlete) lands on exactly one side of every fold, so a model is
    never evaluated on a window whose clip or session it trained on.
    """
    truth = np.asarray(targets)
    group_values = np.asarray(groups, dtype=object)
    if len(truth) != len(group_values):
        raise ValueError("targets and groups must have the same length")
    if len(truth) == 0:
        raise ValueError("no windows to split")
    unique_groups = set(group_values.tolist())
    if len(unique_groups) < n_splits:
        raise ValueError(
            f"need at least {n_splits} groups for grouped CV, found {len(unique_groups)}"
        )
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    placeholder = np.zeros(len(truth), dtype=np.float64)
    folds = list(splitter.split(placeholder, truth, group_values))
    for index, (train, test) in enumerate(folds):
        if len(set(truth[train].tolist())) < 2:
            raise ValueError(
                f"training fold {index} has only one class; need more positive groups"
            )
        if len(test) == 0:
            raise ValueError(f"test fold {index} is empty")
    return folds


# --------------------------------------------------------------------------- #
# Metrics and one fault's evaluation
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class Metric:
    """A pooled out-of-fold value and its spread across outer folds."""

    value: float
    mean: float
    sd: float
    low: float
    high: float


@dataclasses.dataclass(frozen=True)
class ModelResult:
    """One candidate's outer-CV metrics for one fault."""

    name: str
    precision: Metric
    recall: Metric
    f1: Metric
    roc_auc: Metric


@dataclasses.dataclass(frozen=True)
class FaultResult:
    """What one fault's evaluation found; ``trained`` is false when sampled out."""

    fault: str
    positives: int
    negatives: int
    groups: int
    trained: bool
    reason: str
    fold_positives: tuple[int, ...]
    models: dict[str, ModelResult]


@dataclasses.dataclass(frozen=True)
class FaultEvaluation:
    """The markdown report, per-fault results and any saved model paths."""

    text: str
    faults: dict[str, FaultResult]
    windows: int
    clips: int
    groups: int
    skipped: tuple[tuple[tuple[str, Any, int, int], str], ...]
    report_path: pathlib.Path | None = None
    model_paths: tuple[pathlib.Path, ...] = ()


def _precision_recall_f1(truth: np.ndarray, predicted: np.ndarray) -> tuple[float, float, float]:
    """Binary precision/recall/F1 with zero for an undefined denominator."""
    actual = np.asarray(truth, dtype=bool)
    guessed = np.asarray(predicted, dtype=bool)
    true_positive = int(np.sum(actual & guessed))
    false_positive = int(np.sum(~actual & guessed))
    false_negative = int(np.sum(actual & ~guessed))
    precision = (
        true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    )
    if precision + recall > 0.0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    return float(precision), float(recall), float(f1)


def _roc_auc(truth: np.ndarray, risk: np.ndarray) -> float:
    """ROC-AUC on the finite rows when both classes are present, else NaN."""
    actual = np.asarray(truth, dtype=bool)
    values = np.asarray(risk, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        return math.nan
    kept = actual[finite]
    if len(set(kept.tolist())) < 2:
        return math.nan
    return float(roc_auc_score(kept, values[finite]))


def _metric(value: float, folds: Sequence[float]) -> Metric:
    """Pool one out-of-fold number and the mean/SD/min/max of its folds."""
    finite = [float(item) for item in folds if math.isfinite(float(item))]
    if not finite:
        return Metric(float(value), math.nan, math.nan, math.nan, math.nan)
    return Metric(
        value=float(value),
        mean=float(np.mean(finite)),
        sd=float(np.std(finite, ddof=0)),
        low=float(min(finite)),
        high=float(max(finite)),
    )


def _positive_probability(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """The fitted pipeline's probability for class 1, aligned to class order."""
    probabilities = model.predict_proba(X)
    classes = [int(value) for value in model.named_steps["model"].classes_]
    if 1 not in classes:
        return np.zeros(len(X), dtype=np.float64)
    return np.asarray(probabilities[:, classes.index(1)], dtype=np.float64)


def _choose_score_threshold(scores: np.ndarray, truth: np.ndarray) -> float:
    """The training-fold threshold maximising F1, fault when ``score <= t``."""
    finite = np.isfinite(scores)
    if not finite.any():
        return math.nan
    kept_scores = scores[finite]
    kept_truth = truth[finite]
    best_threshold = math.nan
    best_f1 = -1.0
    for candidate in np.unique(kept_scores):
        predicted = kept_scores <= candidate
        _, _, f1 = _precision_recall_f1(kept_truth, predicted)
        if f1 > best_f1 + 1e-12:
            best_f1 = f1
            best_threshold = float(candidate)
    return best_threshold


def _evaluate_family(
    name: str,
    X: np.ndarray,
    truth: np.ndarray,
    scores: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
) -> ModelResult:
    """One candidate's out-of-fold predictions and per-fold metric spread."""
    count = len(truth)
    oof_predicted = np.zeros(count, dtype=bool)
    oof_probability = np.full(count, math.nan, dtype=np.float64)
    fold_precision: list[float] = []
    fold_recall: list[float] = []
    fold_f1: list[float] = []
    fold_auc: list[float] = []

    for train, test in folds:
        if name == "majority":
            predicted = np.zeros(len(test), dtype=bool)
            probability = np.zeros(len(test), dtype=np.float64)
        elif name == "score_threshold":
            threshold = _choose_score_threshold(scores[train], truth[train])
            test_scores = scores[test]
            if math.isfinite(threshold):
                predicted = np.isfinite(test_scores) & (test_scores <= threshold)
            else:
                predicted = np.zeros(len(test), dtype=bool)
            # Higher risk means a lower score, matching the threshold direction.
            probability = np.where(np.isfinite(test_scores), -test_scores, math.nan)
        else:
            model = fit_model(name, X[train], truth[train].astype(np.int64))
            probability = _positive_probability(model, X[test])
            predicted = probability >= 0.5

        oof_predicted[test] = predicted
        oof_probability[test] = probability
        if len(set(truth[test].tolist())) < 2:
            # A single-class test fold has no meaningful recall/precision/AUC;
            # leave it out of the fold spread rather than averaging a zero in.
            fold_precision.append(math.nan)
            fold_recall.append(math.nan)
            fold_f1.append(math.nan)
            fold_auc.append(math.nan)
        else:
            precision, recall, f1 = _precision_recall_f1(truth[test], predicted)
            fold_precision.append(precision)
            fold_recall.append(recall)
            fold_f1.append(f1)
            fold_auc.append(_roc_auc(truth[test], probability))

    precision, recall, f1 = _precision_recall_f1(truth, oof_predicted)
    auc = _roc_auc(truth, oof_probability)
    return ModelResult(
        name=name,
        precision=_metric(precision, fold_precision),
        recall=_metric(recall, fold_recall),
        f1=_metric(f1, fold_f1),
        roc_auc=_metric(auc, fold_auc),
    )


def _evaluate_fault(
    fault: str,
    frame: pd.DataFrame,
    *,
    n_splits: int,
    min_positives: int,
    seed: int,
) -> FaultResult:
    """Evaluate one fault on prepared rows, or mark it insufficient."""
    truth = frame[f"{LABEL_PREFIX}{fault}"].to_numpy(dtype=bool)
    positives = int(truth.sum())
    negatives = int(len(truth) - positives)
    groups = frame["group"].to_numpy(dtype=object)
    group_count = len(set(groups.tolist()))
    if positives < min_positives:
        return FaultResult(
            fault=fault,
            positives=positives,
            negatives=negatives,
            groups=group_count,
            trained=False,
            reason=f"insufficient positives ({positives} < {min_positives})",
            fold_positives=(),
            models={},
        )

    X = frame[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    scores = frame["window_score"].to_numpy(dtype=np.float64)
    folds = cv_folds(truth, groups, n_splits=n_splits, seed=seed)
    fold_positives = tuple(int(np.sum(truth[test])) for _train, test in folds)
    models = {
        name: _evaluate_family(name, X, truth, scores, folds) for name in CANDIDATE_FAMILIES
    }
    return FaultResult(
        fault=fault,
        positives=positives,
        negatives=negatives,
        groups=group_count,
        trained=True,
        reason="",
        fold_positives=fold_positives,
        models=models,
    )


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _percent(value: float) -> str:
    """A metric to three decimals, ``n/a`` when it was never measured."""
    return f"{value:.3f}" if math.isfinite(value) else "n/a"


def _metric_text(metric: Metric) -> str:
    """Pooled value, with the fold mean ± SD when the folds had the metric."""
    if not math.isfinite(metric.value):
        return "n/a"
    if not math.isfinite(metric.mean):
        return f"{metric.value:.3f}"
    return f"{metric.value:.3f} [{metric.mean:.3f}±{metric.sd:.3f}]"


def _report_text(evaluation: FaultEvaluation, source: str, stamp: str) -> str:
    """The markdown report, in the order a reader needs it."""
    faults = evaluation.faults
    trained = [name for name in fault_windows.FAULTS if faults[name].trained]
    skipped_faults = [name for name in fault_windows.FAULTS if not faults[name].trained]
    lines = [
        f"# Fault model report — {stamp}",
        "",
        (
            f"data: source {source}; {evaluation.windows} labelled window(s) over "
            f"{evaluation.clips} clip(s), {evaluation.groups} CV group(s)"
        ),
        f"features: {len(FEATURE_NAMES)} ({', '.join(FEATURE_NAMES)})",
        (
            f"grouped CV: StratifiedGroupKFold(n_splits={CV_SPLITS}, shuffle=True, "
            f"random_state={SEED}) grouped by session_date (and athlete where present)"
        ),
        "models: logreg (median impute + scale), gbt (binary GradientBoostingClassifier), "
        f"knn (k={KNN_NEIGHBORS}, Python-only baseline)",
        (
            "baselines: majority (always negative); score threshold (fault when window "
            "score <= training-fold threshold chosen to maximise training F1)"
        ),
        (
            "metrics: pooled out-of-fold value, then [mean±population SD across outer "
            "folds]; ROC-AUC uses -score as risk for the threshold baseline"
        ),
        f"trained: {', '.join(trained) if trained else 'none'}",
        (
            "insufficient positives (not trained): "
            + (", ".join(f"{name}={faults[name].positives}" for name in skipped_faults) or "none")
        ),
    ]
    if evaluation.skipped:
        lines.append(f"skipped windows: {len(evaluation.skipped)}")
        for key, reason in evaluation.skipped[:10]:
            lines.append(f"  - {key[0]} h{key[1]} [{key[2]}, {key[3]}]: {reason}")
        if len(evaluation.skipped) > 10:
            lines.append(f"  ... and {len(evaluation.skipped) - 10} more")

    for name in trained:
        result = faults[name]
        lines.extend(
            [
                "",
                f"## {name}",
                (
                    f"positives={result.positives}, negatives={result.negatives} "
                    f"({evaluation.windows} windows), session/athlete groups={result.groups}, "
                    f"fold positives={list(result.fold_positives)}"
                ),
                "",
                "| model | precision | recall | F1 | ROC-AUC |",
                "|---|---|---|---|---|",
            ]
        )
        for family in CANDIDATE_FAMILIES:
            model = result.models[family]
            lines.append(
                f"| {family} | {_metric_text(model.precision)} | {_metric_text(model.recall)} | "
                f"{_metric_text(model.f1)} | {_metric_text(model.roc_auc)} |"
            )

    if skipped_faults:
        lines.extend(["", "## Insufficient positives (not trained)", ""])
        lines.append("| fault | positives | negatives |")
        lines.append("|---|---|---|")
        for name in skipped_faults:
            result = faults[name]
            lines.append(f"| {name} | {result.positives} | {result.negatives} |")
        lines.append("")
        lines.append(
            "Faults with fewer than "
            f"{MIN_POSITIVES} positive windows are reported only and not trained."
        )

    learned = [name for name in CANDIDATE_FAMILIES if name not in BASELINE_FAMILIES]
    lines.extend(["", "## Does the learned model beat the score baseline?", ""])
    if trained:
        lines.append(
            "| fault | best learned (pooled F1) | F1 | ROC-AUC | score threshold F1 | "
            "score threshold ROC-AUC | majority F1 |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for name in trained:
            result = faults[name]
            best_name = max(learned, key=lambda family: result.models[family].f1.value)
            best = result.models[best_name]
            baseline = result.models["score_threshold"]
            majority = result.models["majority"]
            lines.append(
                f"| {name} | {best_name} | {_percent(best.f1.value)} | "
                f"{_percent(best.roc_auc.value)} | {_percent(baseline.f1.value)} | "
                f"{_percent(baseline.roc_auc.value)} | {_percent(majority.f1.value)} |"
            )
    else:
        lines.append("No fault had enough positives to train a model.")

    lines.extend(["", "## Caveats", ""])
    lines.append(
        "- Session grouping is essential: windows from one clip or recording session are "
        "correlated, so plain random CV would overstate performance."
    )
    for name in trained:
        result = faults[name]
        if result.positives < 50:
            lines.append(
                f"- {name} has only {result.positives} positive window(s); one window "
                f"moves recall by about {100.0 / result.positives:.0f} percentage points, "
                "so the fold spread is wide and the estimate is provisional."
            )
    lines.append(
        "- Faults with fewer than "
        f"{MIN_POSITIVES} positives are not trained; they will join once more "
        "candidate windows are labelled."
    )
    lines.append(
        "- Fold mean/SD uses only folds whose test set contains both classes; a fold "
        "with no positives (visible in fold positives) cannot measure recall, "
        "precision, F1 or AUC and is left out of the spread."
    )
    return "\n".join(lines)


def _write_report(
    text: str,
    data: str | pathlib.Path | None = None,
    when: dt.datetime | None = None,
) -> pathlib.Path:
    """Write the markdown report under ``<data>/reports/fault_model/``."""
    path = report_path(data, when)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def _write_json(path: pathlib.Path, payload: Mapping[str, Any]) -> pathlib.Path:
    """Write one portable model atomically to its git-ignored location."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    temp_path = pathlib.Path(temp_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temp_path, 0o644)
        temp_path.replace(path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
    return path


# --------------------------------------------------------------------------- #
# Evaluate and train
# --------------------------------------------------------------------------- #


def _evaluate_frame(
    frame: pd.DataFrame,
    root: pathlib.Path,
    source: str,
    when: dt.datetime | None,
    *,
    n_splits: int,
    min_positives: int,
    seed: int,
    write: bool,
) -> FaultEvaluation:
    """Run every fault's grouped CV and build the report for prepared rows."""
    if frame.empty:
        raise ValueError(
            "no window rows: review windows in data/labels/fault_windows.csv first"
        )
    faults = {
        name: _evaluate_fault(
            name,
            frame,
            n_splits=n_splits,
            min_positives=min_positives,
            seed=seed,
        )
        for name in fault_windows.FAULTS
    }
    skipped = tuple(frame.attrs.get("skipped", ()))
    evaluation = FaultEvaluation(
        text="",
        faults=faults,
        windows=len(frame),
        clips=int(frame["clip_id"].nunique()),
        groups=int(frame["group"].nunique()),
        skipped=skipped,
    )
    stamp = (when or dt.datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    text = _report_text(evaluation, source, stamp)
    path = _write_report(text, root, when) if write else None
    return dataclasses.replace(evaluation, text=text, report_path=path)


def evaluate(
    data: str | pathlib.Path | None = None,
    source: str = DEFAULT_SOURCE,
    *,
    when: dt.datetime | None = None,
    write: bool = True,
    n_splits: int = CV_SPLITS,
    min_positives: int = MIN_POSITIVES,
    seed: int = SEED,
) -> FaultEvaluation:
    """Build the rows, run every fault's grouped CV and write the report.

    No model is fitted on the full dataset here: this is the measurement. The
    report goes to ``<data>/reports/fault_model/<YYYY-MM-DD>.md`` when ``write``
    is true.
    """
    root = _root(data)
    frame = window_rows(root, source)
    return _evaluate_frame(
        frame,
        root,
        source,
        when,
        n_splits=n_splits,
        min_positives=min_positives,
        seed=seed,
        write=write,
    )


def train(
    data: str | pathlib.Path | None = None,
    source: str = DEFAULT_SOURCE,
    *,
    when: dt.datetime | None = None,
    n_splits: int = CV_SPLITS,
    min_positives: int = MIN_POSITIVES,
    seed: int = SEED,
) -> FaultEvaluation:
    """Evaluate every fault, write the report and fit/save trained models.

    For each trained fault, both deployable families are fitted on **all** rows
    and exported in the portable version-1 JSON format of
    :mod:`handstand.shape_model` (``predict_json`` reads it without sklearn).
    """
    root = _root(data)
    frame = window_rows(root, source)
    evaluation = _evaluate_frame(
        frame,
        root,
        source,
        when,
        n_splits=n_splits,
        min_positives=min_positives,
        seed=seed,
        write=True,
    )
    saved: list[pathlib.Path] = []
    X = frame[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    for name in fault_windows.FAULTS:
        if not evaluation.faults[name].trained:
            continue
        truth = frame[f"{LABEL_PREFIX}{name}"].to_numpy(dtype=np.int64)
        for kind in SAVED_FAMILIES:
            model = fit_model(kind, X, truth)
            classes = model.named_steps["model"].classes_
            payload = shape_model.export_model(model, classes, FEATURE_NAMES)
            path = model_path(name, kind, root)
            _write_json(path, payload)
            saved.append(path)
    return dataclasses.replace(evaluation, model_paths=tuple(saved))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_arg_parser() -> argparse.ArgumentParser:
    """The ``python -m handstand.fault_model`` command line."""
    parser = argparse.ArgumentParser(
        prog="python -m handstand.fault_model",
        description="Evaluate and train per-fault window classifiers.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("evaluate", "train"),
        default="train",
        help="evaluate only writes the report; train also fits and writes models (default)",
    )
    parser.add_argument(
        "--data",
        type=pathlib.Path,
        default=None,
        help="data directory (default: $HANDSTAND_DATA)",
    )
    parser.add_argument(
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
            result = train(root, args.source)
            print(result.text)
            print(f"report {result.report_path}")
            for path in result.model_paths:
                print(f"model {path}")
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"fault_model: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
