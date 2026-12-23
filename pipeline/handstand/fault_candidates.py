"""Rank unlabelled windows for the rare line faults and pre-label a second pass.

The first fault-window pass (:mod:`handstand.fault_windows`, #125) labelled 196
windows and found only a handful of the rare faults: ``banana`` 11, ``pike`` 6,
``closed_shoulders`` 4, ``bent_arms`` 3 and ``knee_bend`` 1. This module builds
a ranking pass for just those five faults without touching the reviewed data.

Candidate pool
--------------

Every reviewed window in ``<data>/labels/fault_windows.csv`` and every window
already queued in the first pass's manifest is excluded, so a reviewed window
is never relabelled. The remaining windows come from four sources, in order:

1. **unselected line windows >= 2 s** — the full-length line windows the first
   pass did not queue;
2. **shorter line windows and line-skill holds** — every line window at least
   :data:`MIN_DURATION_S` (1 s by default) long, plus every hold of a clip whose
   ``catalogue.csv`` ``skill`` is ``line``;
3. **shape-pike holds** — every hold reviewed as shape ``pike`` in
   ``<data>/labels/hold_shapes.csv`` (all of them, regardless of duration),
   flagged ``shape-pike`` because a pike *shape* and a pike *fault* overlap but
   are not the same question;
4. **geometric heuristics from the feature table** — a window's median scores
   (:func:`handstand.score.hold_values`) rank the pool for each fault:
   small ``hip_angle`` for pike, large ``|banana|`` (the back-arch /
   shoulder-hip-ankle deviation) for banana, small ``elbow_angle`` for bent
   arms, small ``shoulder_angle`` for closed shoulders and small ``knee_angle``
   for knee bend.

Each fault keeps its top :data:`PER_FAULT` candidates (40 by default); shape-pike
holds are forced into the pike list and every full-length source-1 window is
kept. Candidates are deduplicated across faults, and each task carries the
reasons/heuristics that picked it (for example ``pike:hip_angle`` or
``shape-pike``).

Output
------

The Label Studio tasks have the same ``data`` schema as
:func:`handstand.fault_windows.build_task` (``image``, ``info``, ``window_key``,
``clip_id``, ``hold_id``, ``start_ms``, ``end_ms``, ``duration_s``, ``score``,
``selection``, ``session_date`` and ``athlete``) plus additive
``sources``/``faults``/``heuristics``/``shape_pike`` fields. They reuse the
existing strip renderer and local-files frame directory, so they target the
same ``handstand-fault-windows`` Label Studio project::

    handstand.fault_candidates prelabel -> data/label_frames_faults/<window_key>.jpg
                                          + data/label_frames_faults/candidates_manifest.csv
                                          + data/label_studio_fault_candidates.json
                                          + tools/labeling/fault_windows_config.xml
                                          + data/reports/fault_candidates/<YYYY-MM-DD>.md

The report says how many candidates exist per fault and how well each heuristic
would have performed on the 196 reviewed windows (threshold precision/recall
and top-k precision/recall), so the value of the labelling pass is visible
before the user spends time on it. Nothing under ``<data>/labels/`` is written.

CLI::

    cd pipeline
    uv run python -m handstand.fault_candidates prelabel
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import math
import pathlib
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from handstand import catalogue as catalogue_module
from handstand import fault_windows, hold_shapes, segment_shapes
from handstand import features as features_module
from handstand import score as score_module
from handstand.features import DEFAULT_SOURCE, HOLD_SUMMARY_NAME, output_dir
from handstand.frame_sampler import CATALOGUE_NAME
from handstand.paths import data_dir
from handstand.pose_mediapipe import DisplayVideo
from handstand.prelabel import write_json

__all__ = [
    "CANDIDATE_COLUMNS",
    "HEURISTICS",
    "MANIFEST_NAME",
    "MIN_DURATION_S",
    "PER_FAULT",
    "RARE_FAULTS",
    "REPORT_DIRNAME",
    "SOURCE_CATALOGUE_LINE",
    "SOURCE_LINE_FULL",
    "SOURCE_LINE_SHORT",
    "SOURCE_SHAPE_PIKE",
    "TASKS_FILENAME",
    "CandidatePrelabelReport",
    "FaultCandidateSummary",
    "Heuristic",
    "HeuristicValidation",
    "build_arg_parser",
    "candidate_windows",
    "catalogue_skills",
    "frames_dir",
    "main",
    "manifest_path",
    "prelabel",
    "rank_windows",
    "report_path",
    "selection_for_fault",
    "summarise_prelabel",
    "tasks_path",
    "validate_heuristics",
]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

#: The five faults with too few positives in the first labelling pass.
RARE_FAULTS: tuple[str, ...] = (
    "pike",
    "banana",
    "bent_arms",
    "closed_shoulders",
    "knee_bend",
)

#: Top candidates selected per fault.
PER_FAULT = 40

#: Minimum duration (s) of the relaxed line-window/shorter-hold pool.
MIN_DURATION_S = 1.0

#: A line window at least this long is source 1 (the first pass's 2 s cutoff).
FULL_WINDOW_S = fault_windows.MIN_WINDOW_S

#: Source labels written into the manifest, tasks and report.
SOURCE_LINE_FULL = "line>=2s"
SOURCE_LINE_SHORT = "line-short"
SOURCE_CATALOGUE_LINE = "catalogue-line-hold"
SOURCE_SHAPE_PIKE = "shape-pike"

#: The shape-pike flag shown to the labeler.
SHAPE_PIKE = "shape-pike"

#: Report directory under ``<data>/reports``.
REPORT_DIRNAME = "fault_candidates"

#: The candidate Label Studio import, under ``<data_dir>/``.
TASKS_FILENAME = "label_studio_fault_candidates.json"

#: The candidate manifest, inside the shared fault-window frames directory.
MANIFEST_NAME = "candidates_manifest.csv"

#: Manifest columns: the prelabel schema, then the candidate annotations.
CANDIDATE_COLUMNS: tuple[str, ...] = (
    *fault_windows.MANIFEST_COLUMNS,
    "sources",
    "faults",
    "heuristics",
    "shape_pike",
    "unscored",
)

#: Canonical source order for serialization.
_SOURCE_ORDER: tuple[str, ...] = (
    SOURCE_LINE_FULL,
    SOURCE_LINE_SHORT,
    SOURCE_CATALOGUE_LINE,
    SOURCE_SHAPE_PIKE,
)

#: Manifest columns used to read previously queued first-pass windows.
_MANIFEST_IDENTITY = ("clip_id", "hold_id", "start_ms", "end_ms")


@dataclasses.dataclass(frozen=True)
class Heuristic:
    """One geometric rule ranking windows for a rare fault."""

    fault: str
    feature: str
    direction: str  # "low" or "high_abs"
    threshold: float
    rule: str


#: Per-fault geometric heuristics from :mod:`handstand.features`.
HEURISTICS: dict[str, Heuristic] = {
    "pike": Heuristic(
        fault="pike",
        feature="hip_angle",
        direction="low",
        threshold=features_module.PIKE_HIP_DEG,
        rule=f"hip_angle < {features_module.PIKE_HIP_DEG:g} deg",
    ),
    "banana": Heuristic(
        fault="banana",
        feature="banana",
        direction="high_abs",
        threshold=features_module.BANANA_TOLERANCE_L,
        rule=f"abs(banana) > {features_module.BANANA_TOLERANCE_L:g} L",
    ),
    "bent_arms": Heuristic(
        fault="bent_arms",
        feature="elbow_angle",
        direction="low",
        threshold=features_module.BENT_ELBOW_DEG,
        rule=f"elbow_angle < {features_module.BENT_ELBOW_DEG:g} deg",
    ),
    "closed_shoulders": Heuristic(
        fault="closed_shoulders",
        feature="shoulder_angle",
        direction="low",
        threshold=features_module.OPEN_SHOULDER_DEG,
        rule=f"shoulder_angle < {features_module.OPEN_SHOULDER_DEG:g} deg",
    ),
    "knee_bend": Heuristic(
        fault="knee_bend",
        feature="knee_angle",
        direction="low",
        threshold=features_module.STRAIGHT_KNEE_DEG,
        rule=f"knee_angle < {features_module.STRAIGHT_KNEE_DEG:g} deg",
    ),
}


# --------------------------------------------------------------------------- #
# Paths and small helpers
# --------------------------------------------------------------------------- #


def _root(data: str | pathlib.Path | None = None) -> pathlib.Path:
    """The data directory, or ``data_dir()`` when ``data`` is not given."""
    return pathlib.Path(data) if data is not None else data_dir()


def frames_dir(data: str | pathlib.Path | None = None) -> pathlib.Path:
    """The shared fault-window strip directory (same Label Studio local files)."""
    return fault_windows.frames_dir(data)


def manifest_path(data: str | pathlib.Path | None = None) -> pathlib.Path:
    """``<frames_dir>/candidates_manifest.csv``."""
    return frames_dir(data) / MANIFEST_NAME


def tasks_path(data: str | pathlib.Path | None = None) -> pathlib.Path:
    """``<data>/label_studio_fault_candidates.json``."""
    return _root(data) / TASKS_FILENAME


def report_path(
    data: str | pathlib.Path | None = None,
    when: dt.datetime | None = None,
) -> pathlib.Path:
    """``<data>/reports/fault_candidates/<YYYY-MM-DD>.md``."""
    date = (when or dt.datetime.now()).strftime("%Y-%m-%d")
    return _root(data) / "reports" / REPORT_DIRNAME / f"{date}.md"


def _as_int(value: object, default: int = 0) -> int:
    """Coerce a cell to an int, ``default`` when blank or unreadable."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return int(number) if math.isfinite(number) else default


def _as_float(value: object) -> float:
    """Coerce a cell to a finite float, NaN when blank or unreadable."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _key(window: Mapping[str, Any]) -> tuple[str, int | str, int, int]:
    """A window's identity: ``(clip_id, hold_id, start_ms, end_ms)``."""
    return (
        str(window.get("clip_id") or "").strip(),
        hold_shapes._hold_key(window.get("hold_id")),
        _as_int(window.get("start_ms")),
        _as_int(window.get("end_ms")),
    )


def _order_key(window: Mapping[str, Any]) -> tuple[str, tuple[int, str], int, int]:
    """Deterministic order: clip, hold, start, end."""
    return (
        str(window.get("clip_id") or "").strip(),
        hold_shapes._hold_sort_key(window.get("hold_id")),
        _as_int(window.get("start_ms")),
        _as_int(window.get("end_ms")),
    )


def _window_key_text(window: Mapping[str, Any]) -> str:
    """Stable ``<clip_id>_h<hold_id>_<start_ms>_<end_ms>`` key."""
    return fault_windows.window_key(
        str(window.get("clip_id") or "").strip(),
        window.get("hold_id"),
        window.get("start_ms"),
        window.get("end_ms"),
    )


def _source_sort(sources: Iterable[str]) -> list[str]:
    """Sources in the documented (a), (b), (c) order."""
    order = {name: index for index, name in enumerate(_SOURCE_ORDER)}
    return sorted(set(sources), key=lambda name: (order.get(name, len(order)), name))


def catalogue_skills(root: pathlib.Path) -> dict[str, str]:
    """``clip_id -> catalogue skill`` from ``<data>/catalogue.csv``."""
    path = root / CATALOGUE_NAME
    skills: dict[str, str] = {}
    for row in catalogue_module.read_rows(path):
        clip_id = str(row.get("clip_id") or "").strip()
        if clip_id:
            skills[clip_id] = str(row.get("skill") or "").strip()
    return skills


def _manifest_keys(path: pathlib.Path) -> set[tuple[str, int | str, int, int]]:
    """Window identities already queued in a fault-window manifest."""
    if not path.is_file():
        return set()
    keys: set[tuple[str, int | str, int, int]] = set()
    with path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            if any(column not in raw for column in _MANIFEST_IDENTITY):
                continue
            key = _key(raw)
            if key[0]:
                keys.add(key)
    return keys


# --------------------------------------------------------------------------- #
# Candidate pool
# --------------------------------------------------------------------------- #


def candidate_windows(
    *,
    data: str | pathlib.Path | None = None,
    source: str = DEFAULT_SOURCE,
    min_duration: float = MIN_DURATION_S,
) -> list[dict[str, Any]]:
    """Every not-yet-reviewed/queued candidate window, deduplicated.

    Sources:

    * line windows from :func:`handstand.segment_shapes.line_windows` lasting at
      least ``min_duration`` seconds: at least :data:`FULL_WINDOW_S` (2 s) is
      :data:`SOURCE_LINE_FULL`, shorter is :data:`SOURCE_LINE_SHORT`;
    * every hold of a clip whose catalogue ``skill`` is ``line``, at least
      ``min_duration`` seconds long, tagged :data:`SOURCE_CATALOGUE_LINE`;
    * every hold whose reviewed shape is ``pike``, tagged
      :data:`SOURCE_SHAPE_PIKE` and flagged ``shape_pike`` regardless of
      duration.

    Windows whose identity is already in ``labels/fault_windows.csv`` or in the
    first pass's ``label_frames_faults/manifest.csv`` are never returned. Each
    window is a dict like the line-window dicts, with ``sources`` (tuple) and
    ``shape_pike`` (bool) added.
    """
    if min_duration < 0:
        raise ValueError("min_duration must be >= 0")
    root = _root(data)
    reviewed = fault_windows.read_label_rows(fault_windows.labels_path(root))
    reviewed_keys = {_key(row) for row in reviewed}
    queued_keys = _manifest_keys(fault_windows.manifest_path(root)) - reviewed_keys
    excluded = reviewed_keys | queued_keys

    pool: dict[tuple[str, int | str, int, int], dict[str, Any]] = {}
    sources: dict[tuple[str, int | str, int, int], set[str]] = {}

    def add(window: Mapping[str, Any], label: str, *, shape_pike: bool = False) -> None:
        key = _key(window)
        if not key[0] or key in excluded:
            return
        if key not in pool:
            item = dict(window)
            item["clip_id"] = key[0]
            item["hold_id"] = key[1]
            item["start_ms"] = key[2]
            item["end_ms"] = key[3]
            duration = _as_float(item.get("duration_s"))
            if math.isnan(duration):
                duration = max(0, key[3] - key[2]) / 1000.0
            item["duration_s"] = round(float(duration), 3)
            item["shape_pike"] = bool(shape_pike)
            pool[key] = item
            sources[key] = set()
        elif shape_pike:
            pool[key]["shape_pike"] = True
        sources[key].add(label)

    # (1) & (2) line windows from the segment/hold review.
    for window in segment_shapes.line_windows(root, source, min_s=min_duration):
        duration = _as_float(window.get("duration_s"))
        if math.isnan(duration):
            duration = max(0, _as_int(window["end_ms"]) - _as_int(window["start_ms"])) / 1000.0
        if duration < min_duration:
            continue
        label = SOURCE_LINE_FULL if duration >= FULL_WINDOW_S else SOURCE_LINE_SHORT
        add(window, label)

    # The hold summary is needed both for line-skill holds and for shape pike.
    summary_path = output_dir(root, source) / HOLD_SUMMARY_NAME
    hold_rows = hold_shapes.read_hold_summary(summary_path)
    by_clip_hold: dict[tuple[str, int | str], Mapping[str, Any]] = {
        (str(row["clip_id"]), hold_shapes._hold_key(row["hold_id"])): row
        for row in hold_rows
    }

    # (2b) holds in clips whose catalogue skill is line.
    skills = catalogue_skills(root)
    for row in hold_rows:
        clip_id = str(row["clip_id"])
        if skills.get(clip_id) != "line":
            continue
        start_ms = _as_int(row.get("hold_start_ms"))
        end_ms = _as_int(row.get("hold_end_ms"), start_ms)
        duration = hold_shapes._duration(row)
        if duration < min_duration:
            continue
        add(
            {
                "clip_id": clip_id,
                "hold_id": hold_shapes._hold_key(row["hold_id"]),
                "segment_id": None,
                "origin": "hold",
                "start_ms": start_ms,
                "end_ms": end_ms,
                "duration_s": duration,
            },
            SOURCE_CATALOGUE_LINE,
        )

    # (3) hold-shape holds reviewed as pike (shape pike != fault pike; flagged).
    shape_rows = hold_shapes.read_label_rows(hold_shapes.labels_path(root))
    for row in shape_rows:
        if str(row.get("shape") or "").strip() != "pike":
            continue
        clip_id = str(row["clip_id"])
        hold_id = hold_shapes._hold_key(row["hold_id"])
        hold = by_clip_hold.get((clip_id, hold_id))
        if hold is None:
            continue
        start_ms = _as_int(hold.get("hold_start_ms"))
        end_ms = _as_int(hold.get("hold_end_ms"), start_ms)
        add(
            {
                "clip_id": clip_id,
                "hold_id": hold_id,
                "segment_id": None,
                "origin": SHAPE_PIKE,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "duration_s": hold_shapes._duration(hold),
            },
            SOURCE_SHAPE_PIKE,
            shape_pike=True,
        )

    windows: list[dict[str, Any]] = []
    for key, item in pool.items():
        item["sources"] = tuple(_source_sort(sources[key]))
        windows.append(item)
    windows.sort(key=_order_key)
    return windows


# --------------------------------------------------------------------------- #
# Feature values and heuristics
# --------------------------------------------------------------------------- #


def _load_table(
    root: pathlib.Path,
    source: str,
    clip_id: str,
    cache: dict[str, Any],
) -> tuple[Any, str]:
    """Read one clip's feature table once; ``(table, reason)`` with None on error."""
    if clip_id in cache:
        table = cache[clip_id]
        return table, "" if table is not None else "feature table unavailable"
    path = output_dir(root, source) / f"{clip_id}.parquet"
    if not path.is_file():
        cache[clip_id] = None
        return None, f"no feature table: {path}"
    try:
        table = features_module.read_clip_features(path)
    except (OSError, ValueError) as error:
        cache[clip_id] = None
        return None, str(error)
    cache[clip_id] = table
    return table, ""


def _window_values(table: Any, window: Mapping[str, Any]) -> dict[str, float]:
    """The scorer's hold values for one window (median over its measurable frames)."""
    hold_id = hold_shapes._hold_key(window.get("hold_id"))
    sliced = score_module.window_table(
        table, hold_id, _as_int(window.get("start_ms")), _as_int(window.get("end_ms"))
    )
    try:
        return score_module.hold_values(sliced, hold_id)
    except (KeyError, ValueError):
        return {}


def _window_score(
    table: Any,
    window: Mapping[str, Any],
    reference: Any,
) -> float | None:
    """The window's reference score, or ``None`` when it cannot be scored."""
    hold_id = hold_shapes._hold_key(window.get("hold_id"))
    sliced = score_module.window_table(
        table, hold_id, _as_int(window.get("start_ms")), _as_int(window.get("end_ms"))
    )
    result = score_module.score_hold(sliced, hold_id, reference)
    if result.score is None:
        return None
    return float(result.score)


def _measure(
    root: pathlib.Path,
    source: str,
    windows: Sequence[Mapping[str, Any]],
    reference: Any,
    cache: dict[str, Any],
    skipped: list[tuple[str, str]],
) -> tuple[dict[tuple[str, int | str, int, int], dict[str, float]], dict[Any, float | None]]:
    """Feature values and reference score for each window, reading each clip once."""
    values: dict[tuple[str, int | str, int, int], dict[str, float]] = {}
    scores: dict[tuple[str, int | str, int, int], float | None] = {}
    reported: set[str] = set()
    for window in windows:
        key = _key(window)
        clip_id = key[0]
        table, reason = _load_table(root, source, clip_id, cache)
        if table is None:
            values[key] = {}
            scores[key] = None
            if clip_id and clip_id not in reported:
                skipped.append((clip_id, reason))
                reported.add(clip_id)
            continue
        values[key] = _window_values(table, window)
        scores[key] = _window_score(table, window, reference)
    return values, scores


def _feature_value(heuristic: Heuristic, values: Mapping[str, float] | None) -> float:
    """The feature value the heuristic uses, NaN when it could not be measured."""
    if not values:
        return math.nan
    return _as_float(values.get(heuristic.feature))


def _severity(heuristic: Heuristic, value: float) -> float:
    """Higher is more suspicious; NaN/not-measured sorts last (-inf)."""
    if not math.isfinite(value):
        return -math.inf
    if heuristic.direction == "low":
        return -value
    return abs(value)


def _caught(heuristic: Heuristic, value: float) -> bool | None:
    """Whether the threshold rule fires; ``None`` when the value is missing."""
    if not math.isfinite(value):
        return None
    if heuristic.direction == "low":
        return value < heuristic.threshold
    return abs(value) > heuristic.threshold


def rank_windows(
    fault: str,
    windows: Sequence[Mapping[str, Any]],
    values_by_key: Mapping[tuple[str, int | str, int, int], Mapping[str, float]],
) -> list[tuple[dict[str, Any], float]]:
    """Rank ``windows`` for ``fault`` by heuristic severity, best first.

    Windows whose heuristic feature is missing are dropped: they have no
    evidence and are never picked by the geometric heuristic.
    """
    heuristic = HEURISTICS[fault]
    ranked: list[tuple[dict[str, Any], float]] = []
    for window in windows:
        value = _feature_value(heuristic, values_by_key.get(_key(window)))
        severity = _severity(heuristic, value)
        if math.isfinite(severity):
            ranked.append((dict(window), severity))
    ranked.sort(
        key=lambda pair: (
            -pair[1],
            _order_key(pair[0]),
        )
    )
    return ranked


def selection_for_fault(
    fault: str,
    windows: Sequence[Mapping[str, Any]],
    values_by_key: Mapping[tuple[str, int | str, int, int], Mapping[str, float]],
    *,
    per_fault: int = PER_FAULT,
) -> list[tuple[dict[str, Any], str]]:
    """Top ``per_fault`` candidates for one fault with their picking label.

    For ``pike`` every ``shape_pike`` window is included first and labelled
    ``shape-pike`` (a shape-pike hold is not necessarily a pike fault, so the
    user is told which it is). The remaining slots (or all slots for every
    other fault) are filled by :func:`rank_windows` and labelled with the
    heuristic's feature name.
    """
    if fault not in HEURISTICS:
        raise ValueError(f"unknown rare fault: {fault!r}")
    if per_fault < 0:
        raise ValueError("per_fault must be >= 0")
    heuristic = HEURISTICS[fault]
    chosen: list[tuple[dict[str, Any], str]] = []
    taken: set[tuple[str, int | str, int, int]] = set()
    if fault == "pike":
        for window in sorted(windows, key=_order_key):
            if not window.get("shape_pike"):
                continue
            key = _key(window)
            if key in taken:
                continue
            chosen.append((dict(window), SHAPE_PIKE))
            taken.add(key)
    for window, _severity_value in rank_windows(fault, windows, values_by_key):
        if len(chosen) >= per_fault:
            break
        key = _key(window)
        if key in taken:
            continue
        chosen.append((window, heuristic.feature))
        taken.add(key)
    return chosen


# --------------------------------------------------------------------------- #
# Validation against the reviewed labels
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class HeuristicValidation:
    """One heuristic's performance on the already-reviewed windows."""

    fault: str
    feature: str
    rule: str
    positives: int
    measured: int
    caught: int
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    precision: float
    recall: float
    top_k: int
    top_true_positives: int
    top_precision: float
    top_recall: float


def validate_heuristics(
    reviewed_rows: Sequence[Mapping[str, Any]],
    reviewed_values: Mapping[tuple[str, int | str, int, int], Mapping[str, float]],
    *,
    per_fault: int = PER_FAULT,
) -> dict[str, HeuristicValidation]:
    """Measure each heuristic against the existing reviewed fault labels.

    Two answers are reported:

    * the threshold rule (:data:`features` tolerances: ``hip_angle < 165``,
      ``|banana| > 0.1``, ``elbow_angle < 160``, ``shoulder_angle < 160``,
      ``knee_angle < 165``) — how many of the reviewed windows it would have
      caught, with precision and recall;
    * the top-``per_fault`` ranking — how many positives land in the same size
      of list the candidate pass actually queues.
    """
    validations: dict[str, HeuristicValidation] = {}
    for fault in RARE_FAULTS:
        heuristic = HEURISTICS[fault]
        positives = sum(1 for row in reviewed_rows if bool(row.get(fault)))
        measured = 0
        caught = 0
        tp = fp = fn = tn = 0
        scored: list[tuple[float, tuple[str, int | str, int, int], bool]] = []
        for row in reviewed_rows:
            key = _key(row)
            value = _feature_value(heuristic, reviewed_values.get(key))
            positive = bool(row.get(fault))
            fired = _caught(heuristic, value)
            if fired is not None:
                measured += 1
            if fired:
                caught += 1
            if fired and positive:
                tp += 1
            elif fired and not positive:
                fp += 1
            elif not fired and positive:
                fn += 1
            else:
                tn += 1
            if math.isfinite(value):
                scored.append((_severity(heuristic, value), key, positive))
        scored.sort(key=lambda item: (-item[0], item[1]))
        top_k = min(per_fault, len(scored))
        top_tp = sum(1 for _, _, positive in scored[:top_k] if positive)
        validations[fault] = HeuristicValidation(
            fault=fault,
            feature=heuristic.feature,
            rule=heuristic.rule,
            positives=positives,
            measured=measured,
            caught=caught,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            true_negatives=tn,
            precision=tp / (tp + fp) if tp + fp else 0.0,
            recall=tp / positives if positives else 0.0,
            top_k=top_k,
            top_true_positives=top_tp,
            top_precision=top_tp / top_k if top_k else 0.0,
            top_recall=top_tp / positives if positives else 0.0,
        )
    return validations


# --------------------------------------------------------------------------- #
# Selection and report
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class FaultCandidateSummary:
    """What one rare fault's candidate selection looks like."""

    fault: str
    heuristic: str
    rule: str
    pool: int
    ranked: int
    selected: int
    heuristic_selected: int
    shape_pike_selected: int
    rows: tuple[dict[str, Any], ...] = ()


@dataclasses.dataclass(frozen=True)
class CandidatePrelabelReport:
    """What one candidate pre-label run produced."""

    rows: list[dict[str, Any]]
    tasks: list[dict[str, Any]]
    faults: dict[str, FaultCandidateSummary]
    validation: dict[str, HeuristicValidation]
    pool: int
    source_counts: dict[str, int]
    reviewed_count: int
    excluded_reviewed: int
    excluded_queued: int
    skipped: list[tuple[str, str]]
    unscored: int
    frames_dir: pathlib.Path
    manifest: pathlib.Path
    json_path: pathlib.Path
    config_path: pathlib.Path
    report: pathlib.Path
    text: str
    runtime_seconds: float = 0.0
    already_done: int = 0

    @property
    def written(self) -> int:
        """Windows with a strip, manifest row and task."""
        return len(self.rows)

    @property
    def clips(self) -> int:
        """Distinct clips contributing a candidate strip."""
        return len({str(row["clip_id"]) for row in self.rows})


def _selection_label(
    entry: Mapping[str, Any],
) -> str:
    """The value written to the task's ``selection`` field and info line."""
    labels = list(entry.get("heuristics", ()))
    if not labels:
        sources = entry.get("sources", ())
        labels = [f"source:{'+'.join(sources)}"] if sources else ["candidate"]
    if entry.get("shape_pike") and not any(SHAPE_PIKE in label for label in labels):
        labels.append(SHAPE_PIKE)
    return ", ".join(labels)


def _report_text(
    *,
    source: str,
    when: dt.datetime,
    report: CandidatePrelabelReport,
    min_duration: float,
    per_fault: int,
    values_by_key: Mapping[tuple[str, int | str, int, int], Mapping[str, float]],
) -> str:
    """The markdown summary of candidates and heuristic validation."""
    stamp = when.strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"# Fault candidates report — {stamp}",
        "",
        f"data: source {source}; {report.reviewed_count} reviewed window(s), "
        f"{report.pool} candidate window(s) in the pool",
        f"excluded: {report.excluded_reviewed} reviewed, "
        f"{report.excluded_queued} already queued in the first pass",
        f"minimum duration: {min_duration:g} s; top candidates per fault: {per_fault}",
        "pool by source: "
        + ", ".join(f"{name}={report.source_counts.get(name, 0)}" for name in _SOURCE_ORDER),
        "  (sources can overlap: a line window inside a line-skill clip carries both tags)",
        "",
        "## Candidates per fault",
        "",
        "| fault | heuristic feature | rule | pool | ranked | selected | "
        "heuristic-picked | shape-pike |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for fault in RARE_FAULTS:
        summary = report.faults[fault]
        lines.append(
            f"| {fault} | `{summary.heuristic}` | {summary.rule} | {summary.pool} | "
            f"{summary.ranked} | {summary.selected} | {summary.heuristic_selected} | "
            f"{summary.shape_pike_selected} |"
        )
    lines += [
        "",
        f"## Heuristic check against the {report.reviewed_count} reviewed windows",
        "",
        "The threshold rule uses the feature tolerances from `handstand.features`; "
        f"the top-{per_fault} columns show the same list size the candidate pass queues.",
        "",
        "| fault | positive labels | measured | threshold caught | TP | FP | FN | "
        "threshold precision | threshold recall | top-k TP | top-k precision | top-k recall |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for fault in RARE_FAULTS:
        v = report.validation[fault]
        lines.append(
            f"| {fault} | {v.positives} | {v.measured} | {v.caught} | "
            f"{v.true_positives} | {v.false_positives} | {v.false_negatives} | "
            f"{v.precision:.3f} | {v.recall:.3f} | {v.top_true_positives} | "
            f"{v.top_precision:.3f} | {v.top_recall:.3f} |"
        )
    lines += ["", "## Selected candidates per fault", ""]
    for fault in RARE_FAULTS:
        summary = report.faults[fault]
        heuristic = HEURISTICS[fault]
        lines += [
            f"### {fault} ({summary.heuristic}; {summary.rule})",
            "",
            "| rank | window_key | clip_id | hold_id | start-end ms | duration s | "
            "picked by | value | sources |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        if not summary.rows:
            lines.append("| — | — | — | — | — | — | — | — | — |")
        else:
            for item in summary.rows:
                value = _feature_value(heuristic, values_by_key.get(item["_key"]))
                value_text = f"{value:.3g}" if math.isfinite(value) else "n/a"
                lines.append(
                    f"| {item['rank']} | {item['window_key']} | {item['clip_id']} | "
                    f"{item['hold_id']} | {item['start_ms']}-{item['end_ms']} | "
                    f"{item['duration_s']:g} | {item['picked_by']} | {value_text} | "
                    f"{', '.join(item['sources'])} |"
                )
        lines.append("")
    lines += [
        "## Notes",
        "",
        "- Reviewed windows (`data/labels/fault_windows.csv`) and windows already queued "
        "in the first fault-window pass are never included.",
        "- `shape-pike` marks holds whose reviewed *shape* is pike in "
        "`hold_shapes.csv`; that is not the same as a pike *fault* and is flagged "
        "so the labeler checks it explicitly.",
        "- `score` in the tasks is the existing line-window reference score; a window "
        "with too few valid frames is marked unscored.",
        "- If a heuristic's precision/recall is poor on the reviewed windows, its "
        "top candidates are a guess, not a guarantee — label them like any other window.",
    ]
    return "\n".join(lines)


def _write_report(
    text: str,
    data: str | pathlib.Path | None = None,
    when: dt.datetime | None = None,
) -> pathlib.Path:
    path = report_path(data, when)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Pre-label
# --------------------------------------------------------------------------- #


def _info_line(
    *,
    clip_id: str,
    hold_id: object,
    start_ms: int,
    end_ms: int,
    duration_s: float,
    score: float | None,
    selection: str,
) -> str:
    """The info line above a strip; same format as prelabel, ``unscored`` if needed."""
    if score is not None:
        return fault_windows.window_header(
            clip_id, hold_id, start_ms, end_ms, duration_s, score, selection
        )
    return (
        f"{clip_id} hold {hold_shapes._hold_key(hold_id)}: "
        f"{start_ms / 1000:g}-{end_ms / 1000:g} s ({duration_s:g} s), "
        f"unscored, {selection}"
    )


def prelabel(
    *,
    data: str | pathlib.Path | None = None,
    videos: str | pathlib.Path | None = None,
    source: str = DEFAULT_SOURCE,
    reference: str | pathlib.Path | None = None,
    per_fault: int = PER_FAULT,
    min_duration: float = MIN_DURATION_S,
    skip_existing: bool = False,
    image_base: str | None = None,
    out_json: str | pathlib.Path | None = None,
    config_path: str | pathlib.Path | None = None,
    when: dt.datetime | None = None,
    open_video: Any = None,
) -> CandidatePrelabelReport:
    """Rank the five rare faults, render strips and write tasks + report.

    The candidate pool comes from :func:`candidate_windows`. Each fault gets
    :func:`selection_for_fault`'s top ``per_fault`` candidates; the windows are
    deduplicated across faults and annotated with every fault/heuristic and
    source that picked them. Render strips with the same
    :mod:`handstand.fault_windows` renderer and local-files directory, write
    the candidate manifest, the Label Studio task list and the markdown report.
    Reviewed windows are excluded by identity before anything is selected.
    """
    started = time.perf_counter()
    if per_fault < 0:
        raise ValueError("per_fault must be >= 0")
    if min_duration < 0:
        raise ValueError("min_duration must be >= 0")

    root = _root(data)
    reference_file = (
        pathlib.Path(reference)
        if reference is not None
        else fault_windows.reference_path(root)
    )
    reference_data = score_module.load_reference(reference_file)

    reviewed_rows = fault_windows.read_label_rows(fault_windows.labels_path(root))
    reviewed_keys = {_key(row) for row in reviewed_rows}
    queued_keys = _manifest_keys(fault_windows.manifest_path(root)) - reviewed_keys
    excluded_queued = len(queued_keys)
    # Counts actually excluded from the window pool, for the report.
    all_reviewed_windows = reviewed_keys
    excluded_reviewed = len(all_reviewed_windows)

    windows = candidate_windows(data=root, source=source, min_duration=min_duration)
    source_counts = Counter(
        name for window in windows for name in window.get("sources", ())
    )

    metadata = fault_windows.catalogue_metadata(root)
    for window in windows:
        info = metadata.get(str(window["clip_id"]), {})
        window["session_date"] = info.get("session_date", "")
        window["athlete"] = info.get("athlete", "")

    tables: dict[str, Any] = {}
    skipped: list[tuple[str, str]] = []
    values_by_key, scores_by_key = _measure(
        root, source, windows, reference_data, tables, skipped
    )

    # Heuristic validation uses the reviewed labels and the same feature cache.
    reviewed_values: dict[tuple[str, int | str, int, int], dict[str, float]] = {}
    reported_skips = {clip_id for clip_id, _reason in skipped}
    for row in reviewed_rows:
        clip_id = str(row["clip_id"])
        table, reason = _load_table(root, source, clip_id, tables)
        if table is None:
            if clip_id not in reported_skips:
                skipped.append((clip_id, reason))
                reported_skips.add(clip_id)
            reviewed_values[_key(row)] = {}
            continue
        reviewed_values[_key(row)] = _window_values(table, row)
    validation = validate_heuristics(
        reviewed_rows, reviewed_values, per_fault=per_fault
    )

    entries: dict[tuple[str, int | str, int, int], dict[str, Any]] = {}
    chosen_by_fault: dict[str, list[tuple[dict[str, Any], str, int]]] = {}
    for fault in RARE_FAULTS:
        chosen = selection_for_fault(
            fault, windows, values_by_key, per_fault=per_fault
        )
        chosen_by_fault[fault] = [
            (window, label, rank) for rank, (window, label) in enumerate(chosen, start=1)
        ]
        for window, label, rank in chosen_by_fault[fault]:
            key = _key(window)
            entry = entries.setdefault(
                key,
                {
                    "window": window,
                    "sources": tuple(window.get("sources", ())),
                    "shape_pike": bool(window.get("shape_pike")),
                    "faults": [],
                    "heuristics": [],
                    "ranks": {},
                },
            )
            entry["faults"].append(fault)
            entry["heuristics"].append(f"{fault}:{label}")
            entry["ranks"][fault] = rank

    # Every unselected full-length line window (source a) is queued even when no
    # heuristic ranks it near the top: it is the highest-value untouched pool.
    for window in windows:
        if SOURCE_LINE_FULL not in window.get("sources", ()):
            continue
        key = _key(window)
        if key in entries:
            continue
        entries[key] = {
            "window": window,
            "sources": tuple(window.get("sources", ())),
            "shape_pike": bool(window.get("shape_pike")),
            "faults": [],
            "heuristics": [],
            "ranks": {},
        }

    fault_summaries: dict[str, FaultCandidateSummary] = {}
    for fault in RARE_FAULTS:
        heuristic = HEURISTICS[fault]
        ranked_count = len(rank_windows(fault, windows, values_by_key))
        chosen = chosen_by_fault[fault]
        rows_for_fault: list[dict[str, Any]] = []
        for window, label, rank in chosen:
            value = _feature_value(heuristic, values_by_key.get(_key(window)))
            rows_for_fault.append(
                {
                    "_key": _key(window),
                    "rank": rank,
                    "window_key": _window_key_text(window),
                    "clip_id": str(window["clip_id"]),
                    "hold_id": hold_shapes._hold_key(window["hold_id"]),
                    "start_ms": int(window["start_ms"]),
                    "end_ms": int(window["end_ms"]),
                    "duration_s": float(window["duration_s"]),
                    "picked_by": f"{fault}:{label}",
                    "value": value,
                    "sources": tuple(window.get("sources", ())),
                }
            )
        fault_summaries[fault] = FaultCandidateSummary(
            fault=fault,
            heuristic=heuristic.feature,
            rule=heuristic.rule,
            pool=len(windows),
            ranked=ranked_count,
            selected=len(chosen),
            heuristic_selected=sum(1 for _, label, _ in chosen if label != SHAPE_PIKE),
            shape_pike_selected=sum(
                1 for window, _, _ in chosen if window.get("shape_pike")
            ),
            rows=tuple(rows_for_fault),
        )

    destination = frames_dir(root)
    if not destination.is_absolute():
        destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    json_out = pathlib.Path(out_json) if out_json is not None else tasks_path(root)
    config_out = (
        pathlib.Path(config_path)
        if config_path is not None
        else fault_windows.default_config_path()
    )
    read = open_video or DisplayVideo

    ordered_entries = sorted(entries.values(), key=lambda entry: _order_key(entry["window"]))
    pending_items: list[dict[str, Any]] = []
    already_done = 0
    for entry in ordered_entries:
        window = entry["window"]
        clip_id = str(window["clip_id"])
        hold_id = hold_shapes._hold_key(window["hold_id"])
        start_ms = _as_int(window["start_ms"])
        end_ms = _as_int(window["end_ms"])
        key = _window_key_text(window)
        if skip_existing and (
            _key(window) in reviewed_keys or (destination / f"{key}.jpg").is_file()
        ):
            already_done += 1
            continue
        score = scores_by_key.get(_key(window))
        selection = _selection_label(entry)
        item = dict(window)
        item.update(
            {
                "clip_id": clip_id,
                "hold_id": hold_id,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "duration_s": float(window.get("duration_s") or (end_ms - start_ms) / 1000.0),
                "window_key": key,
                "score": 0.0 if score is None else float(score),
                "selection": selection,
                "sources": list(entry["sources"]),
                "faults": list(entry["faults"]),
                "heuristics": list(entry["heuristics"]),
                "shape_pike": bool(entry["shape_pike"]),
                "ranks": dict(entry["ranks"]),
                "unscored": score is None,
                "targets": [
                    {"ms": t_ms, "dist": math.inf, "t_ms": -1, "frame": None, "done": False}
                    for t_ms in segment_shapes.segment_times(start_ms, end_ms)
                ],
            }
        )
        pending_items.append(item)

    groups: dict[str, list[dict[str, Any]]] = {}
    for item in pending_items:
        groups.setdefault(str(item["clip_id"]), []).append(item)

    rows: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    unscored = 0

    def finish(item: Mapping[str, Any]) -> None:
        nonlocal unscored
        row, task = fault_windows._finish_window(
            item, destination=destination, root=root, image_base=image_base
        )
        score = None if item.get("unscored") else float(item["score"])
        if score is None:
            unscored += 1
            row["score"] = ""
            task["data"]["score"] = None
        row["sources"] = ",".join(item["sources"])
        row["faults"] = ",".join(item["faults"])
        row["heuristics"] = ",".join(item["heuristics"])
        row["shape_pike"] = fault_windows.TRUE if item.get("shape_pike") else fault_windows.FALSE
        row["unscored"] = fault_windows.TRUE if score is None else fault_windows.FALSE
        task["data"].update(
            {
                "sources": list(item["sources"]),
                "faults": list(item["faults"]),
                "heuristics": list(item["heuristics"]),
                "shape_pike": bool(item.get("shape_pike")),
                "unscored": score is None,
                "ranks": dict(item.get("ranks", {})),
            }
        )
        task["data"]["info"] = _info_line(
            clip_id=str(item["clip_id"]),
            hold_id=item["hold_id"],
            start_ms=int(item["start_ms"]),
            end_ms=int(item["end_ms"]),
            duration_s=float(item.get("duration_s") or 0.0),
            score=score,
            selection=str(item["selection"]),
        )
        rows.append(row)
        tasks.append(task)

    for clip_id, pending in groups.items():
        try:
            video_path = None
            video_path = fault_windows.video_for_clip(clip_id, videos, root)
        except (FileNotFoundError, ValueError) as error:
            skipped.append((clip_id, str(error)))
            continue
        try:
            frames_seen = 0
            with read(video_path) as video:
                for packet in video:
                    frames_seen += 1
                    for item in pending:
                        for target in item["targets"]:
                            distance = abs(packet.t_ms - target["ms"])
                            if distance < target["dist"]:
                                target["dist"] = distance
                                target["t_ms"] = packet.t_ms
                                target["frame"] = packet.frame
                            if packet.t_ms > target["ms"]:
                                target["done"] = True
                    ready = [
                        item
                        for item in pending
                        if all(target["done"] for target in item["targets"])
                    ]
                    for item in ready:
                        finish(item)
                        pending.remove(item)
                    if not pending:
                        break
        except (RuntimeError, OSError) as error:
            skipped.append((clip_id, str(error)))
            continue
        if frames_seen == 0:
            skipped.append((clip_id, "the video decoded no frames"))
            continue
        for item in list(pending):
            if all(target["frame"] is None for target in item["targets"]):
                continue
            finish(item)
            pending.remove(item)

    rows.sort(key=_order_key)
    tasks_by_key = {task["data"]["window_key"]: task for task in tasks}
    tasks = [tasks_by_key[row["window_key"]] for row in rows if row["window_key"] in tasks_by_key]

    manifest_out = manifest_path(root)
    manifest_rows: Sequence[Mapping[str, Any]] = rows
    task_list: list[Any] = tasks
    if skip_existing:
        manifest_rows = fault_windows._merge_manifest(manifest_out, rows, reviewed_keys)
        task_list = fault_windows._merge_tasks(json_out, tasks, reviewed_keys)
    hold_shapes._write_csv(manifest_out, CANDIDATE_COLUMNS, manifest_rows)
    write_json(task_list, json_out)
    config_out.parent.mkdir(parents=True, exist_ok=True)
    config_out.write_text(fault_windows.config_xml(), encoding="utf-8")

    report = CandidatePrelabelReport(
        rows=rows,
        tasks=tasks,
        faults=fault_summaries,
        validation=validation,
        pool=len(windows),
        source_counts={name: source_counts.get(name, 0) for name in _SOURCE_ORDER},
        reviewed_count=len(reviewed_rows),
        excluded_reviewed=excluded_reviewed,
        excluded_queued=excluded_queued,
        skipped=skipped,
        unscored=unscored,
        frames_dir=destination,
        manifest=manifest_out,
        json_path=json_out,
        config_path=config_out,
        report=report_path(root, when),
        text="",
        runtime_seconds=time.perf_counter() - started,
        already_done=already_done,
    )
    text = _report_text(
        source=source,
        when=when or dt.datetime.now(),
        report=report,
        min_duration=min_duration,
        per_fault=per_fault,
        values_by_key=values_by_key,
    )
    report = dataclasses.replace(report, text=text)
    _write_report(text, root, when)
    return dataclasses.replace(
        report, runtime_seconds=time.perf_counter() - started
    )


# --------------------------------------------------------------------------- #
# Summary and CLI
# --------------------------------------------------------------------------- #


def summarise_prelabel(report: CandidatePrelabelReport) -> str:
    """Multi-line summary of a candidate prelabel run."""
    lines = [
        f"pre-labelled {report.written} fault-candidate window(s) -> "
        f"{len(report.tasks)} task(s)",
        f"  pool: {report.pool} window(s); sources: "
        + ", ".join(f"{name}={count}" for name, count in report.source_counts.items()),
        f"  excluded: {report.excluded_reviewed} reviewed, "
        f"{report.excluded_queued} already queued",
        "  per fault: "
        + ", ".join(
            f"{fault}={report.faults[fault].selected}"
            for fault in RARE_FAULTS
        ),
        f"  strips: {report.frames_dir} ({report.clips} clip(s))",
        f"  tasks: {report.json_path}",
        f"  manifest: {report.manifest}",
        f"  report: {report.report}",
        f"  {report.unscored} window(s) unscored, {report.already_done} already done, "
        f"{len(report.skipped)} clip problem(s), {report.runtime_seconds:.1f} s",
    ]
    if report.skipped:
        lines.append("  skipped clips:")
        lines += [f"    {clip_id}: {reason}" for clip_id, reason in report.skipped]
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """The argparse parser for ``python -m handstand.fault_candidates``."""
    parser = argparse.ArgumentParser(
        prog="python -m handstand.fault_candidates",
        description="Rank unlabelled windows for the rare faults and pre-label them.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prelabel_parser = commands.add_parser(
        "prelabel", help="rank candidates, write strips, tasks and report"
    )
    prelabel_parser.add_argument("--data", type=pathlib.Path, default=None)
    prelabel_parser.add_argument("--videos", type=pathlib.Path, default=None)
    prelabel_parser.add_argument("--source", default=DEFAULT_SOURCE)
    prelabel_parser.add_argument("--reference", type=pathlib.Path, default=None)
    prelabel_parser.add_argument(
        "--per-fault", type=int, default=PER_FAULT, metavar="N"
    )
    prelabel_parser.add_argument(
        "--min-duration", type=float, default=MIN_DURATION_S, metavar="SECONDS"
    )
    prelabel_parser.add_argument("--skip-existing", action="store_true")
    prelabel_parser.add_argument("--image-base", default=None, metavar="URL")
    prelabel_parser.add_argument("--out-json", type=pathlib.Path, default=None)
    prelabel_parser.add_argument("--config", type=pathlib.Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns a process exit code."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "prelabel":
            if args.per_fault < 0:
                parser.error("--per-fault must be >= 0")
            if args.min_duration < 0:
                parser.error("--min-duration must be >= 0")
            report = prelabel(
                data=args.data,
                videos=args.videos,
                source=args.source,
                reference=args.reference,
                per_fault=args.per_fault,
                min_duration=args.min_duration,
                skip_existing=args.skip_existing,
                image_base=args.image_base,
                out_json=args.out_json,
                config_path=args.config,
            )
            print(summarise_prelabel(report))
            return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"fault_candidates: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
