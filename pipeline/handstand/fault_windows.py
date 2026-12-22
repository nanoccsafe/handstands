"""Label faults on line-hold windows: pre-label, Label Studio import, summary.

The line-hold review (:mod:`handstand.segment_shapes`) finds the stretches of
video that are actually handstands and long enough to judge. This module turns
a stratified sample of those windows into Label Studio tasks and turns the
export back into one row per window with one boolean column per fault (#125):
the prelabel data for #32.

The workflow mirrors the other labeling stages::

    handstand.fault_windows prelabel -> data/label_frames_faults/<window_key>.jpg
                                          + manifest.csv
                                          + data/label_studio_fault_windows.json
                                          + tools/labeling/fault_windows_config.xml
    Label Studio (separate)           -> an export JSON
    handstand.fault_windows import    -> data/labels/fault_windows.csv
    handstand.fault_windows summary   -> counts and candidate line windows

Every window is one strip of the frames nearest 25 %, 50 % and 75 % of the
window (only the middle frame for a window under 300 ms), scaled to one height
with each frame's time in its corner. The candidate pool is all line windows of
at least :data:`MIN_WINDOW_S` seconds, scored against
``<data>/references/reference-line.json`` with :mod:`handstand.score`. Half of
the target is sampled away from the reference — the lowest and highest scoring
windows — and the rest randomly, round-robin across ``(session_date, athlete)``
groups so a held-out session split (#10) stays possible.

Faults are multi-label: ``banana``, ``pike``, ``bent arms``, ``closed
shoulders``, ``overbalance``, ``underbalance`` and ``knee bend``. ``none`` is a
choice in the labeling config too; the imported CSV always keeps the fault
columns and ``none`` consistent, with lowercase ``true``/``false`` cells.

A reviewed window is never queued or overwritten again. ``prelabel`` excludes
every key already in ``fault_windows.csv``, and ``import`` merges an export
with the rows already in that file, leaving rows the export does not mention
alone.

CLI::

    cd pipeline
    uv run python -m handstand.fault_windows prelabel
    uv run python -m handstand.fault_windows import ../data/label_studio_fault_windows_export.json
    uv run python -m handstand.fault_windows summary
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import pathlib
import random
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from handstand import catalogue as catalogue_module
from handstand import features as features_module
from handstand import hold_shapes, segment_shapes
from handstand import score as score_module
from handstand.features import DEFAULT_SOURCE
from handstand.frame_sampler import CATALOGUE_NAME, write_jpeg
from handstand.labels import LABELS_DIRNAME, read_export
from handstand.overlay import video_for_clip
from handstand.paths import data_dir
from handstand.pose_mediapipe import DisplayVideo
from handstand.prelabel import write_json

__all__ = [
    "CHOICES",
    "CHOICE_NAME",
    "CONFIG_RELATIVE",
    "DEFAULT_SEED",
    "EXTREME_FRACTION",
    "FAULTS",
    "FAULT_CHOICES",
    "FAULT_LABELS",
    "FRAMES_DIRNAME",
    "HOTKEYS",
    "IMAGE_NAME",
    "LABEL_COLUMNS",
    "LABELS_CSV_NAME",
    "LOCAL_FILES_URL",
    "MANIFEST_COLUMNS",
    "MANIFEST_NAME",
    "MIN_WINDOW_S",
    "NONE",
    "TARGET_WINDOWS",
    "TASKS_FILENAME",
    "ImportReport",
    "PrelabelReport",
    "ScoreReport",
    "build_arg_parser",
    "build_task",
    "catalogue_metadata",
    "config_xml",
    "default_config_path",
    "frames_dir",
    "import_export",
    "labels_path",
    "main",
    "manifest_path",
    "normalise_fault",
    "prelabel",
    "read_label_rows",
    "reference_path",
    "score_window",
    "score_windows",
    "select_windows",
    "summarise",
    "summarise_import",
    "summarise_prelabel",
    "task_image_uri",
    "tasks_path",
    "window_header",
    "window_key",
]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

#: Name of the output directory inside the data directory: one strip per window.
FRAMES_DIRNAME = "label_frames_faults"
#: Name of the manifest inside :data:`FRAMES_DIRNAME`.
MANIFEST_NAME = "manifest.csv"
#: The Label Studio import, under ``<data_dir>/``.
TASKS_FILENAME = "label_studio_fault_windows.json"
#: The imported labels, under ``<data_dir>/labels/``.
LABELS_CSV_NAME = "fault_windows.csv"
#: Where the generated labeling config lives, relative to the repository root.
CONFIG_RELATIVE = ("tools", "labeling", "fault_windows_config.xml")

#: The Local Files URL prefix Label Studio serves the data dir through.
LOCAL_FILES_URL = hold_shapes.LOCAL_FILES_URL
#: The image control name in the labeling config.
IMAGE_NAME = hold_shapes.IMAGE_NAME
#: The choices control name in the labeling config.
CHOICE_NAME = "faults"

#: Canonical fault column names, in CSV and canonical-choice order.
FAULTS: tuple[str, ...] = (
    "banana",
    "pike",
    "bent_arms",
    "closed_shoulders",
    "overbalance",
    "underbalance",
    "knee_bend",
)
#: Fault labels as Label Studio shows them.
FAULT_CHOICES: tuple[str, ...] = (
    "banana",
    "pike",
    "bent arms",
    "closed shoulders",
    "overbalance",
    "underbalance",
    "knee bend",
)
#: Canonical column -> Label Studio choice.
FAULT_LABELS: dict[str, str] = dict(zip(FAULTS, FAULT_CHOICES, strict=True))
#: The no-fault choice; a window with any fault has ``none`` false.
NONE = "none"
#: Every Label Studio choice, in hotkey order.
CHOICES: tuple[str, ...] = (*FAULT_CHOICES, NONE)
#: Choice -> hotkey, one per choice in :data:`CHOICES`.
HOTKEYS: dict[str, str] = {choice: str(index) for index, choice in enumerate(CHOICES, 1)}

#: How many windows one default prelabel run aims for.
TARGET_WINDOWS = 200
#: The default seed of the random half of the selection.
DEFAULT_SEED = 0
#: Fraction of the target spent on the low and high score extremes.
EXTREME_FRACTION = 0.5
#: Minimum window length (s) a default run queues.
MIN_WINDOW_S = 2.0
#: Boolean cells are written this way, lowercase like the other label CSVs.
TRUE = "true"
FALSE = "false"

#: Full manifest header, in order.
MANIFEST_COLUMNS: tuple[str, ...] = (
    "image",
    "window_key",
    "clip_id",
    "hold_id",
    "segment_id",
    "origin",
    "start_ms",
    "end_ms",
    "duration_s",
    "score",
    "selection",
    "session_date",
    "athlete",
)

#: Full header of ``fault_windows.csv``, in order.
LABEL_COLUMNS: tuple[str, ...] = (
    "clip_id",
    "hold_id",
    "start_ms",
    "end_ms",
    *FAULTS,
    NONE,
    "labeled_at",
)

#: Catalogue columns that might carry an athlete identifier, in priority order.
ATHLETE_COLUMNS: tuple[str, ...] = ("athlete", "athlete_id", "athlete_name")

#: Selection buckets, in reporting order.
SELECTIONS: tuple[str, ...] = ("low", "high", "random")

# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _root(data: str | pathlib.Path | None = None) -> pathlib.Path:
    """The data directory, or ``data_dir()`` when ``data`` is not given."""
    return pathlib.Path(data) if data is not None else data_dir()


def _as_int(value: object, default: int = 0) -> int:
    """Coerce a cell to an int, ``default`` when it is blank or junk."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return int(number) if math.isfinite(number) else default


def _as_bool(value: object) -> bool:
    """A CSV flag as a bool: ``True``, ``"true"``, ``"yes"`` and ``1`` are true."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value) and math.isfinite(float(value))
    return str(value or "").strip().lower() in {"true", "1", "yes", "y", "t"}


def frames_dir(data: str | pathlib.Path | None = None) -> pathlib.Path:
    """Where this module's window strips live: ``<data>/label_frames_faults``."""
    return _root(data) / FRAMES_DIRNAME


def manifest_path(data: str | pathlib.Path | None = None) -> pathlib.Path:
    """The manifest of rendered windows: ``<frames_dir>/manifest.csv``."""
    return frames_dir(data) / MANIFEST_NAME


def tasks_path(data: str | pathlib.Path | None = None) -> pathlib.Path:
    """The Label Studio import file: ``<data>/label_studio_fault_windows.json``."""
    return _root(data) / TASKS_FILENAME


def labels_path(data: str | pathlib.Path | None = None) -> pathlib.Path:
    """The imported labels CSV: ``<data>/labels/fault_windows.csv``."""
    return _root(data) / LABELS_DIRNAME / LABELS_CSV_NAME


def reference_path(data: str | pathlib.Path | None = None) -> pathlib.Path:
    """The line-hold reference file: ``<data>/references/reference-line.json``."""
    return _root(data) / "references" / "reference-line.json"


def default_config_path() -> pathlib.Path:
    """The committed labeling config in this checkout."""
    return pathlib.Path(__file__).resolve().parents[2].joinpath(*CONFIG_RELATIVE)


def window_key(
    clip_id: str, hold_id: object, start_ms: object, end_ms: object
) -> str:
    """A window's stable key: ``<clip_id>_h<hold_id>_<start_ms>_<end_ms>``."""
    return (
        f"{clip_id}_h{hold_shapes._hold_key(hold_id)}_"
        f"{_as_int(start_ms)}_{_as_int(end_ms)}"
    )


def _identity(
    clip_id: object, hold_id: object, start_ms: object, end_ms: object
) -> tuple[str, int | str, int, int]:
    """The matching key of one window: ``(clip_id, hold_id, start_ms, end_ms)``."""
    return (
        str(clip_id or "").strip(),
        hold_shapes._hold_key(hold_id),
        _as_int(start_ms),
        _as_int(end_ms),
    )


def _order_key(item: Mapping[str, Any]) -> tuple[str, tuple[int, str], int, int]:
    """The deterministic sort key of a window: clip, hold, start, end."""
    return (
        str(item.get("clip_id") or "").strip(),
        hold_shapes._hold_sort_key(item.get("hold_id")),
        _as_int(item.get("start_ms")),
        _as_int(item.get("end_ms")),
    )


def _item_key(item: Mapping[str, Any]) -> tuple[str, int | str, int, int]:
    """The identity of one window mapping."""
    return _identity(
        item.get("clip_id"), item.get("hold_id"), item.get("start_ms"), item.get("end_ms")
    )


def _seconds(ms: int) -> str:
    """Milliseconds as a compact seconds string for the info header."""
    return f"{ms / 1000:g}"


def window_header(
    clip_id: str,
    hold_id: object,
    start_ms: int,
    end_ms: int,
    duration_s: float,
    score: float,
    selection: str,
) -> str:
    """The one-line context shown above a window's strip in Label Studio."""
    return (
        f"{clip_id} hold {hold_shapes._hold_key(hold_id)}: "
        f"{_seconds(start_ms)}-{_seconds(end_ms)} s "
        f"({duration_s:g} s), score {score:.1f}, {selection}"
    )


def task_image_uri(
    image: str | pathlib.Path, data: str | pathlib.Path | None = None
) -> str:
    """The ``data.image`` URL for one strip.

    Default is Label Studio's local-files form,
    ``/data/local-files/?d=label_frames_faults/<window_key>.jpg``. A path
    outside the data directory falls back to its file name under this module's
    frames directory, the same convention as the other prelabel stages.
    """
    path = pathlib.Path(image)
    root = _root(data)
    try:
        relative = path.resolve().relative_to(root.resolve())
    except ValueError:
        relative = pathlib.Path(FRAMES_DIRNAME) / path.name
    return f"{LOCAL_FILES_URL}{relative.as_posix()}"


def normalise_fault(value: object) -> str | None:
    """One exported choice as a canonical fault name, ``"none"``, or ``None``.

    Display labels (``"bent arms"``), hyphenated spellings and canonical column
    names (``"bent_arms"``) are all accepted; anything else is unknown.
    """
    text = str(value or "").strip().lower().replace("-", " ").replace("_", " ")
    canonical = "_".join(text.split())
    if canonical == NONE:
        return NONE
    return canonical if canonical in FAULTS else None


# --------------------------------------------------------------------------- #
# Pre-label: candidate windows, scoring and selection
# --------------------------------------------------------------------------- #


def catalogue_metadata(root: pathlib.Path) -> dict[str, dict[str, str]]:
    """``clip_id -> {session_date, athlete}`` from ``<data>/catalogue.csv``."""
    path = root / CATALOGUE_NAME
    metadata: dict[str, dict[str, str]] = {}
    for row in catalogue_module.read_rows(path):
        clip_id = str(row.get("clip_id") or "").strip()
        if not clip_id:
            continue
        session = str(row.get("session_date") or "").strip()
        if not session:
            recorded = str(row.get("recorded_at") or "").strip()
            session = recorded[:10] if recorded else ""
        athlete = ""
        for column in ATHLETE_COLUMNS:
            candidate = str(row.get(column) or "").strip()
            if candidate:
                athlete = candidate
                break
        metadata[clip_id] = {"session_date": session, "athlete": athlete}
    return metadata


@dataclasses.dataclass(frozen=True)
class ScoreReport:
    """The scored candidate windows of one run."""

    #: Windows that have a score, each with its ``score`` float added.
    windows: list[dict[str, Any]]
    #: ``(clip_id, reason)`` for clips whose features could not be read.
    skipped: list[tuple[str, str]]
    #: Windows with too few valid frames (or all features missing) to score.
    unscored: int = 0


def score_window(
    table: Any, window: Mapping[str, Any], reference: Any
) -> tuple[dict[str, Any] | None, str]:
    """Score one line window against ``reference``; ``(None, reason)`` if unscored."""
    hold_id = hold_shapes._hold_key(window.get("hold_id"))
    start_ms = _as_int(window.get("start_ms"))
    end_ms = _as_int(window.get("end_ms"))
    sliced = score_module.window_table(table, hold_id, start_ms, end_ms)
    result = score_module.score_hold(sliced, hold_id, reference)
    if result.score is None:
        return None, str(result.reason or "")
    scored = dict(window)
    scored["hold_id"] = hold_id
    scored["start_ms"] = start_ms
    scored["end_ms"] = end_ms
    scored["score"] = float(result.score)
    return scored, ""


def score_windows(
    windows: Iterable[Mapping[str, Any]],
    reference: Any,
    *,
    data: str | pathlib.Path | None = None,
    source: str = DEFAULT_SOURCE,
) -> ScoreReport:
    """Score every window from each clip's feature parquet, one read per clip."""
    root = _root(data)
    directory = features_module.output_dir(root, source)
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for window in windows:
        grouped.setdefault(str(window.get("clip_id") or "").strip(), []).append(window)

    scored: list[dict[str, Any]] = []
    skipped: list[tuple[str, str]] = []
    unscored = 0
    for clip_id in sorted(grouped):
        parquet = directory / f"{clip_id}.parquet"
        if not clip_id or not parquet.is_file():
            skipped.append((clip_id, f"no feature table: {parquet}"))
            continue
        try:
            table = features_module.read_clip_features(parquet)
        except (OSError, ValueError) as error:
            skipped.append((clip_id, str(error)))
            continue
        for window in grouped[clip_id]:
            enriched, _reason = score_window(table, window, reference)
            if enriched is None:
                unscored += 1
            else:
                scored.append(enriched)
    scored.sort(key=_order_key)
    return ScoreReport(windows=scored, skipped=skipped, unscored=unscored)


def _strata(items: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Group windows by ``(session_date, athlete)``."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in items:
        key = (
            str(item.get("session_date") or "").strip(),
            str(item.get("athlete") or "").strip(),
        )
        groups.setdefault(key, []).append(dict(item))
    return groups


def _round_robin(
    groups: Mapping[tuple[str, str], list[dict[str, Any]]],
    quota: int,
    label: str,
    take: Any,
) -> int:
    """Take up to ``quota`` items round-robin across ``groups`` in key order."""
    if quota <= 0:
        return 0
    pending = {key: list(items) for key, items in groups.items()}
    taken = 0
    while taken < quota:
        progressed = False
        for key in sorted(pending):
            if taken >= quota:
                break
            items = pending[key]
            if not items:
                continue
            item = items.pop(0)
            if take(item, label):
                taken += 1
            progressed = True
        if not progressed:
            break
    return taken


def select_windows(
    scored: Iterable[Mapping[str, Any]],
    *,
    target: int = TARGET_WINDOWS,
    seed: int = DEFAULT_SEED,
    extreme_fraction: float = EXTREME_FRACTION,
    exclude: Iterable[tuple[str, object, int, int]] = (),
) -> list[dict[str, Any]]:
    """Choose up to ``target`` windows: score extremes + a random sample.

    ``extreme_fraction`` of the target goes to the lowest and highest scores
    (half each) and the rest is a seeded random sample. Every phase picks
    round-robin across ``(session_date, athlete)`` groups so one session or
    athlete cannot fill the queue. Windows whose identity is in ``exclude``
    (for example reviewed rows) are never chosen. The result is sorted
    deterministically and each window carries its ``selection`` label
    (``"low"``, ``"high"`` or ``"random"``).
    """
    if target < 0:
        raise ValueError("target must be >= 0")
    if not 0.0 <= extreme_fraction <= 1.0:
        raise ValueError("extreme_fraction must be between 0 and 1")
    excluded = {_identity(*key) for key in exclude}

    unique: dict[tuple[str, int | str, int, int], dict[str, Any]] = {}
    for item in scored:
        key = _item_key(item)
        if key in excluded or key in unique:
            continue
        copy = dict(item)
        copy["hold_id"] = hold_shapes._hold_key(copy.get("hold_id"))
        copy["start_ms"] = _as_int(copy.get("start_ms"))
        copy["end_ms"] = _as_int(copy.get("end_ms"))
        copy["score"] = float(copy.get("score", math.nan))
        unique[key] = copy
    eligible = sorted(unique.values(), key=_order_key)
    limit = min(target, len(eligible))
    if limit <= 0:
        return []

    picked: list[dict[str, Any]] = []
    picked_keys: set[tuple[str, int | str, int, int]] = set()

    def take(item: Mapping[str, Any], label: str) -> bool:
        key = _item_key(item)
        if key in picked_keys:
            return False
        copy = dict(item)
        copy["selection"] = label
        picked.append(copy)
        picked_keys.add(key)
        return True

    extreme_quota = min(limit, int(round(limit * extreme_fraction)))
    low_quota = extreme_quota // 2
    high_quota = extreme_quota - low_quota

    if low_quota:
        remaining = [item for item in eligible if _item_key(item) not in picked_keys]
        groups = _strata(remaining)
        for items in groups.values():
            items.sort(key=lambda item: (float(item["score"]), _order_key(item)))
        _round_robin(groups, low_quota, "low", take)

    if high_quota:
        remaining = [item for item in eligible if _item_key(item) not in picked_keys]
        groups = _strata(remaining)
        for items in groups.values():
            items.sort(key=lambda item: (-float(item["score"]), _order_key(item)))
        _round_robin(groups, high_quota, "high", take)

    random_quota = limit - len(picked)
    if random_quota:
        rng = random.Random(seed)
        remaining = [item for item in eligible if _item_key(item) not in picked_keys]
        groups = _strata(remaining)
        for key in sorted(groups):
            groups[key].sort(key=_order_key)
            rng.shuffle(groups[key])
        _round_robin(groups, random_quota, "random", take)

    picked.sort(key=_order_key)
    return picked


# --------------------------------------------------------------------------- #
# Pre-label: config, tasks and strips
# --------------------------------------------------------------------------- #


def config_xml() -> str:
    """The Label Studio config: one image, one info line, multi-label faults."""
    choices = "\n".join(
        f'    <Choice value="{choice}" hotkey="{HOTKEYS[choice]}"/>'
        for choice in CHOICES
    )
    return (
        f"""<View>
  <!--
    Generated by pipeline/handstand/fault_windows.py (prelabel); edit the
    module, not this file.

    Each task is one line-hold window shown as a strip of frames at 25 %, 50 %
    and 75 % of the window (the middle frame only for a window under 300 ms).
    Select EVERY fault visible in the window: banana, pike, bent arms, closed
    shoulders, overbalance, underbalance, knee bend. Select none when the
    window shows no fault. The info line gives the clip, hold, window times,
    the score against the reference and why the window was chosen.
  -->
  <Text name="window_info" value="$info" density="1"/>
  <Image name="{IMAGE_NAME}" value="$image" zoom="true" zoomControl="true"/>
  <Choices name="{CHOICE_NAME}" toName="{IMAGE_NAME}" choice="multiple"
           required="true" showInline="true">
{choices}
  </Choices>
</View>
"""
    )


def build_task(
    image: str | pathlib.Path,
    *,
    clip_id: str,
    hold_id: object,
    start_ms: int,
    end_ms: int,
    duration_s: float,
    score: float,
    selection: str,
    session_date: str = "",
    athlete: str = "",
    image_base: str | None = None,
    data: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """One Label Studio task for a window strip."""
    hold_key = hold_shapes._hold_key(hold_id)
    key = window_key(clip_id, hold_key, start_ms, end_ms)
    if image_base:
        uri = f"{image_base.rstrip('/')}/{pathlib.Path(image).name}"
    else:
        uri = task_image_uri(image, data)
    info = window_header(clip_id, hold_key, start_ms, end_ms, duration_s, score, selection)
    return {
        "data": {
            "image": uri,
            "info": info,
            "window_key": key,
            "clip_id": clip_id,
            "hold_id": hold_key,
            "start_ms": int(start_ms),
            "end_ms": int(end_ms),
            "duration_s": float(duration_s),
            "score": float(score),
            "selection": selection,
            "session_date": session_date,
            "athlete": athlete,
        }
    }


@dataclasses.dataclass(frozen=True)
class PrelabelReport:
    """What one pre-label run produced."""

    #: Written rows: one per rendered window (this run only).
    rows: list[dict[str, Any]]
    #: Written tasks: one per rendered window (this run only).
    tasks: list[dict[str, Any]]
    #: Windows selected for this run, after excluding reviewed windows.
    windows: int
    #: Scored candidate windows the selection could choose from.
    candidates: int
    #: Written windows per selection bucket (``low``, ``high``, ``random``).
    counts: dict[str, int]
    #: Scored windows that had too few valid frames to score.
    unscored: int
    #: Reviewed Windows excluded from selection.
    reviewed_excluded: int
    #: ``(clip_id, reason)`` for feature or video problems.
    skipped: list[tuple[str, str]]
    frames_dir: pathlib.Path
    manifest: pathlib.Path
    json_path: pathlib.Path
    config_path: pathlib.Path
    runtime_seconds: float = 0.0
    #: Selected windows ``skip_existing`` left alone: image already present.
    already_done: int = 0

    @property
    def written(self) -> int:
        """Windows with an image, a manifest row and a task."""
        return len(self.rows)

    @property
    def clips(self) -> int:
        """Distinct clips that contributed at least one strip."""
        return len({str(row["clip_id"]) for row in self.rows})

    @property
    def skipped_windows(self) -> int:
        """Selected windows that did not get a strip."""
        return max(0, self.windows - self.written - self.already_done)


def _finish_window(
    item: Mapping[str, Any],
    *,
    destination: pathlib.Path,
    root: pathlib.Path,
    image_base: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Write one window's strip and return its manifest row and task."""
    clip_id = str(item["clip_id"])
    hold_id = hold_shapes._hold_key(item["hold_id"])
    key = window_key(clip_id, hold_id, item["start_ms"], item["end_ms"])
    start_ms = _as_int(item["start_ms"])
    end_ms = _as_int(item["end_ms"])
    duration_s = float(item.get("duration_s") or (end_ms - start_ms) / 1000.0)
    score = float(item["score"])
    selection = str(item["selection"])
    targets = [target for target in item["targets"] if target["frame"] is not None]
    if not targets:
        raise RuntimeError("no frame was decoded for this window")
    frames = [target["frame"] for target in targets]
    times = [_as_int(target["t_ms"]) for target in targets]
    strip = segment_shapes.strip_image(frames, times)
    name = f"{key}.jpg"
    write_jpeg(strip, destination / name)
    row = {
        "image": name,
        "window_key": key,
        "clip_id": clip_id,
        "hold_id": hold_id,
        "segment_id": item.get("segment_id"),
        "origin": str(item.get("origin") or ""),
        "start_ms": start_ms,
        "end_ms": end_ms,
        "duration_s": duration_s,
        "score": score,
        "selection": selection,
        "session_date": str(item.get("session_date") or ""),
        "athlete": str(item.get("athlete") or ""),
    }
    task = build_task(
        destination / name,
        clip_id=clip_id,
        hold_id=hold_id,
        start_ms=start_ms,
        end_ms=end_ms,
        duration_s=duration_s,
        score=score,
        selection=selection,
        session_date=str(item.get("session_date") or ""),
        athlete=str(item.get("athlete") or ""),
        image_base=image_base,
        data=root,
    )
    return row, task


def _merge_manifest(
    path: pathlib.Path,
    rows: Sequence[Mapping[str, Any]],
    drop: set[tuple[str, int | str, int, int]] | None = None,
) -> list[Mapping[str, Any]]:
    """The manifest on disk minus reviewed and this run's keys, then its rows."""
    existing: list[dict[str, Any]] = []
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            existing = [dict(row) for row in csv.DictReader(handle)]
    excluded = drop or set()
    fresh = {str(row.get("window_key") or "") for row in rows}
    kept = [
        row
        for row in existing
        if str(row.get("window_key") or "") not in fresh
        and _identity(
            row.get("clip_id"), row.get("hold_id"), row.get("start_ms"), row.get("end_ms")
        )
        not in excluded
    ]
    return kept + list(rows)


def _task_key(task: Any) -> str | None:
    """The identity of a task: its ``window_key``, or ``None`` when absent."""
    data = task.get("data") if isinstance(task, Mapping) else None
    if not isinstance(data, Mapping):
        return None
    key = str(data.get("window_key") or "").strip()
    return key or None


def _merge_tasks(
    path: pathlib.Path,
    tasks: Sequence[Any],
    drop: set[tuple[str, int | str, int, int]] | None = None,
) -> list[Any]:
    """The task file on disk minus reviewed and this run's keys, then its tasks."""
    existing: list[Any] = []
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loaded = None
        if isinstance(loaded, list):
            existing = loaded
    excluded = drop or set()
    fresh = {key for key in (_task_key(task) for task in tasks) if key is not None}

    def keep(task: Any) -> bool:
        if _task_key(task) in fresh:
            return False
        data = task.get("data") if isinstance(task, Mapping) else None
        if not isinstance(data, Mapping):
            return True
        return _identity(
            data.get("clip_id"), data.get("hold_id"), data.get("start_ms"), data.get("end_ms")
        ) not in excluded

    return [task for task in existing if keep(task)] + list(tasks)


def prelabel(
    *,
    data: str | pathlib.Path | None = None,
    videos: str | pathlib.Path | None = None,
    source: str = DEFAULT_SOURCE,
    reference: str | pathlib.Path | None = None,
    target: int = TARGET_WINDOWS,
    seed: int = DEFAULT_SEED,
    min_duration: float = MIN_WINDOW_S,
    extreme_fraction: float = EXTREME_FRACTION,
    clips: Iterable[str] | None = None,
    skip_existing: bool = False,
    image_base: str | None = None,
    out_json: str | pathlib.Path | None = None,
    config_path: str | pathlib.Path | None = None,
    open_video: Any = None,
) -> PrelabelReport:
    """Write strips, the manifest and the Label Studio import for fault windows.

    Candidate pool: every line window of ``segment_shapes.line_windows`` whose
    duration is at least ``min_duration`` seconds (2 s by default; ``0`` keeps
    every window), optionally limited to ``clips``. Each clip's feature parquet
    is read once and every window is scored against ``reference`` (default
    ``<data>/references/reference-line.json``); windows too short on valid
    frames are not scored. Selection uses :func:`select_windows` over the
    scored pool and excludes every window already in ``fault_windows.csv``, so
    a reviewed window is never relabeled.

    Each selected window gets one strip named ``<window_key>.jpg`` in
    ``<data>/label_frames_faults``, made of display-oriented frames nearest the
    :func:`segment_shapes.segment_times` targets. A missing or unreadable video
    is recorded in the report and skipped rather than ending the run.

    The manifest and tasks are rewritten from the selected windows by default.
    With ``skip_existing`` a selected window whose image already exists is left
    alone and the manifest/tasks on disk are merged with the new rows, so a
    rerun adds only what is new.
    """
    started = time.perf_counter()
    if target < 0:
        raise ValueError("target must be >= 0")
    if min_duration < 0:
        raise ValueError("min_duration must be >= 0")
    if not 0.0 <= extreme_fraction <= 1.0:
        raise ValueError("extreme_fraction must be between 0 and 1")

    root = _root(data)
    reference_file = pathlib.Path(reference) if reference is not None else reference_path(root)
    reference_data = score_module.load_reference(reference_file)

    windows = segment_shapes.line_windows(root, source, min_s=min_duration)
    windows = [
        window for window in windows if float(window.get("duration_s") or 0.0) >= min_duration
    ]
    if clips is not None:
        wanted = {str(clip).strip() for clip in clips}
        windows = [window for window in windows if str(window.get("clip_id")) in wanted]

    metadata = catalogue_metadata(root)
    scanned = score_windows(windows, reference_data, data=root, source=source)
    for item in scanned.windows:
        info = metadata.get(str(item["clip_id"]), {})
        item["session_date"] = info.get("session_date", "")
        item["athlete"] = info.get("athlete", "")

    reviewed_rows = read_label_rows(labels_path(root))
    reviewed_keys = {
        _identity(row["clip_id"], row["hold_id"], row["start_ms"], row["end_ms"])
        for row in reviewed_rows
    }
    reviewed_excluded = sum(1 for item in scanned.windows if _item_key(item) in reviewed_keys)
    selected = select_windows(
        scanned.windows,
        target=target,
        seed=seed,
        extreme_fraction=extreme_fraction,
        exclude=reviewed_keys,
    )

    destination = frames_dir(root)
    if not destination.is_absolute():
        destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    json_out = pathlib.Path(out_json) if out_json is not None else tasks_path(root)
    config_out = pathlib.Path(config_path) if config_path is not None else default_config_path()
    read = open_video or DisplayVideo

    skipped = list(scanned.skipped)
    already_done = 0
    groups: dict[str, list[dict[str, Any]]] = {}
    for window in selected:
        clip_id = str(window["clip_id"])
        hold_id = hold_shapes._hold_key(window["hold_id"])
        start_ms = _as_int(window["start_ms"])
        end_ms = _as_int(window["end_ms"])
        key = window_key(clip_id, hold_id, start_ms, end_ms)
        if skip_existing and (
            _item_key(window) in reviewed_keys or (destination / f"{key}.jpg").is_file()
        ):
            already_done += 1
            continue
        item = dict(window)
        item["hold_id"] = hold_id
        item["window_key"] = key
        item["targets"] = [
            {"ms": t_ms, "dist": math.inf, "t_ms": -1, "frame": None, "done": False}
            for t_ms in segment_shapes.segment_times(start_ms, end_ms)
        ]
        groups.setdefault(clip_id, []).append(item)

    rows: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    for clip_id, pending in groups.items():
        try:
            video_path = video_for_clip(clip_id, videos, root)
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
                        row, task = _finish_window(
                            item, destination=destination, root=root, image_base=image_base
                        )
                        rows.append(row)
                        tasks.append(task)
                        counts[str(item["selection"])] += 1
                        pending.remove(item)
                    if not pending:
                        break
        except (RuntimeError, OSError) as error:
            skipped.append((clip_id, str(error)))
            continue

        if frames_seen == 0:
            skipped.append((clip_id, "the video decoded no frames"))
            continue
        # The video ended before these targets: the nearest frame that exists is
        # still the nearest frame.
        for item in list(pending):
            if all(target["frame"] is None for target in item["targets"]):
                continue
            row, task = _finish_window(
                item, destination=destination, root=root, image_base=image_base
            )
            rows.append(row)
            tasks.append(task)
            counts[str(item["selection"])] += 1
            pending.remove(item)

    rows.sort(key=_order_key)
    tasks_by_key = {_task_key(task): task for task in tasks}
    sorted_keys = [row["window_key"] for row in rows]
    tasks = [tasks_by_key[key] for key in sorted_keys if key in tasks_by_key]

    manifest_out = manifest_path(root)
    manifest_rows: Sequence[Mapping[str, Any]] = rows
    task_list: list[Any] = tasks
    if skip_existing:
        manifest_rows = _merge_manifest(manifest_out, rows, reviewed_keys)
        task_list = _merge_tasks(json_out, tasks, reviewed_keys)
    hold_shapes._write_csv(manifest_out, MANIFEST_COLUMNS, manifest_rows)
    write_json(task_list, json_out)
    config_out.parent.mkdir(parents=True, exist_ok=True)
    config_out.write_text(config_xml(), encoding="utf-8")

    return PrelabelReport(
        rows=rows,
        tasks=tasks,
        windows=len(selected),
        candidates=len(scanned.windows),
        counts={name: counts.get(name, 0) for name in SELECTIONS},
        unscored=scanned.unscored,
        reviewed_excluded=reviewed_excluded,
        skipped=skipped,
        frames_dir=destination,
        manifest=manifest_out,
        json_path=json_out,
        config_path=config_out,
        runtime_seconds=time.perf_counter() - started,
        already_done=already_done,
    )


def summarise_prelabel(report: PrelabelReport) -> str:
    """Multi-line summary of a prelabel run, for the CLI to print."""
    lines = [
        f"pre-labelled {report.written} fault window(s) -> {report.written} task(s)",
        f"  selected: {report.windows} of {report.candidates} scored candidate(s), "
        f"{report.reviewed_excluded} reviewed excluded",
        f"  selection: {report.counts['low']} low, {report.counts['high']} high, "
        f"{report.counts['random']} random",
        f"  strips: {report.frames_dir} ({report.clips} clip(s))",
        f"  tasks: {report.json_path}",
        f"  manifest: {report.manifest}",
        f"  config: {report.config_path}",
        f"  {report.unscored} window(s) unscored, {report.already_done} already done, "
        f"{report.skipped_windows} skipped with their clips",
        f"  {report.runtime_seconds:.1f} s",
    ]
    if report.skipped:
        lines.append(f"  {len(report.skipped)} clip problem(s):")
        lines += [f"    {clip_id}: {reason}" for clip_id, reason in report.skipped]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Labels CSV
# --------------------------------------------------------------------------- #


def _csv_bool(value: object) -> str:
    """A label flag as the CSV's lowercase boolean cell."""
    return TRUE if _as_bool(value) else FALSE


def _csv_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """One label row with lowercase boolean cells, ready for the CSV."""
    out: dict[str, Any] = {
        "clip_id": str(row.get("clip_id") or "").strip(),
        "hold_id": hold_shapes._hold_key(row.get("hold_id")),
        "start_ms": _as_int(row.get("start_ms")),
        "end_ms": _as_int(row.get("end_ms")),
        "labeled_at": str(row.get("labeled_at") or ""),
    }
    for fault in FAULTS:
        out[fault] = _csv_bool(row.get(fault))
    out[NONE] = _csv_bool(row.get(NONE))
    return out


def read_label_rows(path: str | pathlib.Path) -> list[dict[str, Any]]:
    """Read ``fault_windows.csv`` into typed rows; missing file means no rows.

    :class:`ValueError` when the header lacks any column of
    :data:`LABEL_COLUMNS`, so a wrong or hand-shortened file cannot pass as
    reviewed data. Boolean cells become Python bools and bounds ints.
    """
    file = pathlib.Path(path)
    if not file.is_file():
        return []
    with file.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        missing = [column for column in LABEL_COLUMNS if column not in fieldnames]
        if missing:
            raise ValueError(
                f"{file}: missing column(s) {', '.join(missing)} "
                f"(expected {', '.join(LABEL_COLUMNS)})"
            )
        rows: list[dict[str, Any]] = []
        for raw in reader:
            clip_id = str(raw.get("clip_id") or "").strip()
            hold_raw = str(raw.get("hold_id") or "").strip()
            if not clip_id or not hold_raw:
                continue
            row: dict[str, Any] = {
                "clip_id": clip_id,
                "hold_id": hold_shapes._hold_key(hold_raw),
                "start_ms": _as_int(raw.get("start_ms")),
                "end_ms": _as_int(raw.get("end_ms")),
                "labeled_at": str(raw.get("labeled_at") or ""),
            }
            for fault in FAULTS:
                row[fault] = _as_bool(raw.get(fault))
            row[NONE] = _as_bool(raw.get(NONE))
            rows.append(row)
    rows.sort(key=_order_key)
    return rows


# --------------------------------------------------------------------------- #
# Import
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class ImportReport:
    """What one Label Studio export import changed."""

    #: Tasks in the export.
    tasks: int
    #: Tasks with a usable last annotation (recognised choices).
    annotated: int
    #: Tasks skipped: missing window identity or no recognised choice.
    skipped: int
    #: Window keys not previously in the CSV.
    added: int
    #: Existing rows whose labels changed.
    updated: int
    #: Existing rows identical to the export.
    unchanged: int
    #: Exported choices outside the fault vocabulary and ``none``.
    unknown_labels: tuple[str, ...]
    #: Total rows in the CSV after the import.
    rows: int
    out_path: pathlib.Path


def _result_choices(result: Mapping[str, Any]) -> list[str]:
    """The values of one ``Choices`` result, whatever shape the export used."""
    value = result.get("value")
    if isinstance(value, Mapping):
        choices = value.get("choices")
        if isinstance(choices, list):
            return [str(choice) for choice in choices]
        if choices is not None:
            return [str(choices)]
        return []
    if isinstance(value, list):
        return [str(choice) for choice in value]
    return []


def _annotation_choices(annotation: Mapping[str, Any]) -> tuple[list[str] | None, str]:
    """The last non-empty fault choices of one annotation, and its timestamp."""
    chosen: list[str] | None = None
    labeled_at = ""
    results = annotation.get("result")
    for result in results if isinstance(results, list) else []:
        if not isinstance(result, Mapping):
            continue
        kind = str(result.get("type") or "")
        from_name = str(result.get("from_name") or "")
        if kind != "choices" and from_name != CHOICE_NAME:
            continue
        choices = _result_choices(result)
        if choices:
            chosen = choices
            labeled_at = hold_shapes._labeled_at(annotation)
    return chosen, labeled_at


def _task_faults(task: Mapping[str, Any]) -> tuple[set[str], set[str], str]:
    """``(known choices, unknown choices, labeled_at)`` of a task's last decision.

    The last annotation that has any non-empty ``Choices`` result wins; earlier
    annotations and annotations with no choices are ignored.
    """
    chosen: list[str] | None = None
    labeled_at = ""
    annotations = task.get("annotations")
    for annotation in annotations if isinstance(annotations, list) else []:
        if not isinstance(annotation, Mapping):
            continue
        choices, when = _annotation_choices(annotation)
        if choices is not None:
            chosen = choices
            labeled_at = when
    if chosen is None:
        return set(), set(), ""
    known: set[str] = set()
    unknown: set[str] = set()
    for raw in chosen:
        canonical = normalise_fault(raw)
        if canonical is None:
            unknown.add(str(raw).strip())
        else:
            known.add(canonical)
    return known, unknown, labeled_at


def _label_row(
    clip_id: str,
    hold_id: int | str,
    start_ms: int,
    end_ms: int,
    choices: set[str],
    labeled_at: str,
) -> dict[str, Any]:
    """One typed CSV row from a window's recognised choices.

    A window with any fault has ``none`` false even if the export also included
    the no-fault choice; a window with no fault has ``none`` true exactly when
    the export chose it.
    """
    chosen_faults = {fault for fault in FAULTS if fault in choices}
    row: dict[str, Any] = {
        "clip_id": clip_id,
        "hold_id": hold_id,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "labeled_at": labeled_at,
    }
    for fault in FAULTS:
        row[fault] = fault in chosen_faults
    row[NONE] = (not chosen_faults) and (NONE in choices)
    return row


def import_export(
    export_path: str | pathlib.Path,
    *,
    data: str | pathlib.Path | None = None,
    out_csv: str | pathlib.Path | None = None,
) -> ImportReport:
    """Merge one Label Studio export into ``data/labels/fault_windows.csv``.

    Each task needs ``clip_id``, ``hold_id``, ``start_ms`` and ``end_ms`` in
    its ``data``; tasks without them are skipped. Only the last annotation with
    fault choices counts per task. Choices are multi-label and normalised
    (display label or canonical column name); unknown choices are reported and
    ignored. If no recognised choice remains the task is skipped, so a partial
    export cannot overwrite a reviewed window with blanks.

    Rows already in the CSV that the export does not mention are preserved,
    rows with the same window key are replaced only when their labels changed,
    and the file is written atomically with lowercase ``true``/``false`` cells.
    """
    root = _root(data)
    destination = pathlib.Path(out_csv) if out_csv is not None else labels_path(root)
    tasks = read_export(export_path)
    merged: dict[tuple[str, int | str, int, int], dict[str, Any]] = {
        _identity(row["clip_id"], row["hold_id"], row["start_ms"], row["end_ms"]): dict(row)
        for row in read_label_rows(destination)
    }

    annotated = 0
    skipped = 0
    added = 0
    updated = 0
    unchanged = 0
    unknown_labels: set[str] = set()

    for task in tasks:
        if not isinstance(task, Mapping):
            skipped += 1
            continue
        task_data = task.get("data")
        if not isinstance(task_data, Mapping):
            skipped += 1
            continue
        clip_id = str(task_data.get("clip_id") or "").strip()
        raw_hold = task_data.get("hold_id")
        raw_start = task_data.get("start_ms")
        raw_end = task_data.get("end_ms")
        if (
            not clip_id
            or raw_hold is None
            or str(raw_hold).strip() == ""
            or raw_start is None
            or str(raw_start).strip() == ""
            or raw_end is None
            or str(raw_end).strip() == ""
        ):
            skipped += 1
            continue
        start_ms = _as_int(raw_start, default=-1)
        end_ms = _as_int(raw_end, default=-1)
        if start_ms < 0 or end_ms < start_ms:
            skipped += 1
            continue
        hold_id = hold_shapes._hold_key(raw_hold)
        known, unknown, labeled_at = _task_faults(task)
        unknown_labels.update(unknown)
        if not known:
            skipped += 1
            continue
        annotated += 1
        row = _label_row(clip_id, hold_id, start_ms, end_ms, known, labeled_at)
        key = _identity(clip_id, hold_id, start_ms, end_ms)
        existing = merged.get(key)
        if existing is None:
            added += 1
        elif existing == row:
            unchanged += 1
        else:
            updated += 1
        merged[key] = row

    ordered = sorted(merged.values(), key=_order_key)
    hold_shapes._write_csv(
        destination, LABEL_COLUMNS, [_csv_row(row) for row in ordered]
    )
    return ImportReport(
        tasks=len(tasks),
        annotated=annotated,
        skipped=skipped,
        added=added,
        updated=updated,
        unchanged=unchanged,
        unknown_labels=tuple(sorted(unknown_labels)),
        rows=len(ordered),
        out_path=destination,
    )


def summarise_import(report: ImportReport) -> str:
    """Multi-line summary of an import, for the CLI to print."""
    lines = [
        f"imported {report.tasks} task(s): {report.annotated} annotated, "
        f"{report.skipped} skipped",
        f"  rows: {report.rows} total ({report.added} added, {report.updated} updated, "
        f"{report.unchanged} unchanged)",
        f"  csv: {report.out_path}",
    ]
    if report.unknown_labels:
        lines.append(
            "  ignored unknown label(s): " + ", ".join(report.unknown_labels)
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #


def _read_tasks(path: pathlib.Path) -> list[Any]:
    """Read the task JSON list; a missing or malformed file counts as empty."""
    if not path.is_file():
        return []
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return loaded if isinstance(loaded, list) else []


def summarise(
    *, data: str | pathlib.Path | None = None, source: str = DEFAULT_SOURCE
) -> str:
    """Multi-line overview of queued tasks, reviewed rows and candidates."""
    root = _root(data)
    queued = _read_tasks(tasks_path(root))
    rows = read_label_rows(labels_path(root))
    fault_counts = {fault: sum(1 for row in rows if row[fault]) for fault in FAULTS}
    none_count = sum(1 for row in rows if row[NONE])
    lines = [
        f"fault windows: {len(queued)} queued task(s), {len(rows)} reviewed row(s)",
        "  reviewed per fault (multi-label): "
        + ", ".join(f"{fault}={fault_counts[fault]}" for fault in FAULTS)
        + f", {NONE}={none_count}",
    ]
    windows = [
        window
        for window in segment_shapes.line_windows(root, source, min_s=MIN_WINDOW_S)
        if float(window.get("duration_s") or 0.0) >= MIN_WINDOW_S
    ]
    duration = sum(float(window.get("duration_s") or 0.0) for window in windows)
    lines.append(
        f"  candidate line windows >= {MIN_WINDOW_S:g} s: {len(windows)} "
        f"({duration:.1f} s total)"
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_arg_parser() -> argparse.ArgumentParser:
    """The argparse parser for ``python -m handstand.fault_windows``."""
    parser = argparse.ArgumentParser(
        prog="python -m handstand.fault_windows",
        description="Pre-label and import fault labels for line-hold windows.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prelabel_parser = commands.add_parser(
        "prelabel", help="write strips, manifest, tasks and config"
    )
    prelabel_parser.add_argument("--data", type=pathlib.Path, default=None)
    prelabel_parser.add_argument("--videos", type=pathlib.Path, default=None)
    prelabel_parser.add_argument("--source", default=DEFAULT_SOURCE)
    prelabel_parser.add_argument("--reference", type=pathlib.Path, default=None)
    prelabel_parser.add_argument(
        "--target", "--limit", dest="target", type=int, default=TARGET_WINDOWS, metavar="N"
    )
    prelabel_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    prelabel_parser.add_argument(
        "--min-duration", type=float, default=MIN_WINDOW_S, metavar="SECONDS"
    )
    prelabel_parser.add_argument(
        "--extreme-fraction", type=float, default=EXTREME_FRACTION, metavar="FRACTION"
    )
    prelabel_parser.add_argument("--clips", nargs="+", metavar="CLIP_ID", default=None)
    prelabel_parser.add_argument("--skip-existing", action="store_true")
    prelabel_parser.add_argument("--image-base", default=None, metavar="URL")
    prelabel_parser.add_argument("--out-json", type=pathlib.Path, default=None)
    prelabel_parser.add_argument("--config", type=pathlib.Path, default=None)

    import_parser = commands.add_parser(
        "import", help="merge a Label Studio export into fault_windows.csv"
    )
    import_parser.add_argument("export", type=pathlib.Path)
    import_parser.add_argument("--data", type=pathlib.Path, default=None)
    import_parser.add_argument("--out", type=pathlib.Path, default=None, metavar="CSV")

    summary_parser = commands.add_parser(
        "summary", help="show queued, reviewed and candidate counts"
    )
    summary_parser.add_argument("--data", type=pathlib.Path, default=None)
    summary_parser.add_argument("--source", default=DEFAULT_SOURCE)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns a process exit code."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "prelabel":
            if args.target < 0:
                parser.error("--target must be >= 0")
            if args.min_duration < 0:
                parser.error("--min-duration must be >= 0")
            if not 0.0 <= args.extreme_fraction <= 1.0:
                parser.error("--extreme-fraction must be between 0 and 1")
            report = prelabel(
                data=args.data,
                videos=args.videos,
                source=args.source,
                reference=args.reference,
                target=args.target,
                seed=args.seed,
                min_duration=args.min_duration,
                extreme_fraction=args.extreme_fraction,
                clips=args.clips,
                skip_existing=args.skip_existing,
                image_base=args.image_base,
                out_json=args.out_json,
                config_path=args.config,
            )
            print(summarise_prelabel(report))
            return 0
        if args.command == "import":
            report = import_export(args.export, data=args.data, out_csv=args.out)
            print(summarise_import(report))
            return 0
        if args.command == "summary":
            print(summarise(data=args.data, source=args.source))
            return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"fault_windows: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
