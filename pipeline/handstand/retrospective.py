"""Retrospective ledger from the phone's analysed takes, deploy by deploy.

Each take in ``<data_dir>/phone_takes/<date>/`` has a recording sidecar
(``<take_id>.json``) and analysis diagnostics (``<take_id>.diagnostics.json``).
The sidecar describes live recording (camera, hold type, inference time, live
frame rate, dropped frames, cues); the diagnostics describe offline analysis
(versions, frames, holds, views, wall time). Both are flattened into
``<data_dir>/reports/retrospective/ledger.csv``, whose rows are appended once
per take id.

The app's SwiftData session store is optional but joins ``ZSESSION`` by
``ZMOVIEFILENAME`` to add the app's own ``clip_score`` and ``analysis_view``.
Store snapshots live under ``<phone_takes>/app_state/<date>/default.store``.
The store (and its ``-wal`` and ``-shm`` files) is copied to a temporary
directory before being opened, so the original is never modified.

A per-``app_version`` table of medians and no-hold rate is written next to the
ledger as ``summary.md`` so two app deploys can be compared. A take counts as
no-hold when its ``hold_count`` is 0.

CLI::

    cd pipeline
    uv run python -m handstand.retrospective

Options: ``--data DIR``, ``--phone-takes DIR``, ``--store FILE`` (repeatable),
``--ledger FILE``, ``--summary FILE`` and ``--rebuild`` to rewrite the ledger
instead of appending unseen takes.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import io
import json
import math
import pathlib
import re
import shutil
import sqlite3
import statistics
import tempfile
from collections.abc import Mapping, Sequence
from typing import Any

from handstand.paths import data_dir

__all__ = [
    "APP_STATE_DIRNAME",
    "DIAGNOSTICS_SUFFIX",
    "LEDGER_COLUMNS",
    "LEDGER_FILENAME",
    "PHONE_TAKES_DIRNAME",
    "POSE_SUFFIX",
    "REPORT_DIRNAME",
    "SUMMARY_FILENAME",
    "StoreEntry",
    "TakeMetrics",
    "build_arg_parser",
    "discover_store_paths",
    "discover_take_files",
    "hold_view_mix",
    "load_takes",
    "main",
    "parse_take",
    "read_ledger",
    "read_store",
    "read_stores",
    "render_row",
    "rows_from_metrics",
    "summary_markdown",
    "update_ledger",
    "write_ledger",
    "write_summary",
]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

PHONE_TAKES_DIRNAME = "phone_takes"
APP_STATE_DIRNAME = "app_state"
POSE_SUFFIX = ".pose.json"
DIAGNOSTICS_SUFFIX = ".diagnostics.json"
REPORT_DIRNAME = "retrospective"
LEDGER_FILENAME = "ledger.csv"
SUMMARY_FILENAME = "summary.md"

#: Ledger columns, in write order.
LEDGER_COLUMNS: tuple[str, ...] = (
    "take_id",
    "recorded_at",
    "app_version",
    "analysis_version",
    "backend",
    "camera",
    "hold_type",
    "clip_score",
    "analysis_view",
    "frames_total",
    "frames_with_person_pct",
    "hold_count",
    "longest_hold_s",
    "hold_view_mix",
    "analysed_fps",
    "analysis_wall_time_s",
    "avg_inference_ms",
    "live_fps_achieved",
    "live_fps_target",
    "recording_frames_dropped",
    "cues_spoken_count",
    "dominant_reason",
)

#: The view values the per-hold classifier produces, in summary order.
HOLD_VIEW_ORDER: tuple[str, ...] = ("side", "not_side", "unsure")

#: SwiftData store sidecar suffixes, copied together with the main file.
STORE_SUFFIXES: tuple[str, ...] = ("", "-wal", "-shm")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class StoreEntry:
    """The SwiftData session fields joined onto one take."""

    clip_score: float | None = None
    analysis_view: str = ""
    analysis_version: str = ""


@dataclasses.dataclass(frozen=True)
class TakeMetrics:
    """One take flattened from its sidecar, diagnostics and store row."""

    take_id: str
    recorded_at: str
    app_version: str
    analysis_version: str
    backend: str
    camera: str
    hold_type: str
    clip_score: float | None
    analysis_view: str
    frames_total: int
    frames_with_person_pct: float
    hold_count: int
    longest_hold_s: float
    hold_view_mix: str
    analysed_fps: float
    analysis_wall_time_s: float
    avg_inference_ms: float | None
    live_fps_achieved: float | None
    live_fps_target: float | None
    recording_frames_dropped: int | None
    cues_spoken_count: int
    dominant_reason: str


# --------------------------------------------------------------------------- #
# Field helpers
# --------------------------------------------------------------------------- #


def _text(value: Any) -> str:
    """A JSON scalar as a CSV string; missing/null becomes empty."""
    if value is None:
        return ""
    return str(value)


def _float(value: Any, default: float = 0.0) -> float:
    """A JSON number as float, ignoring bools and non-finite values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    number = float(value)
    return number if math.isfinite(number) else default


def _optional_float(value: Any) -> float | None:
    """A JSON number as float, or None when absent or invalid."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _int(value: Any, default: int = 0) -> int:
    """A JSON integer, falling back to a numeric conversion or default."""
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return default


def _optional_int(value: Any) -> int | None:
    """A JSON integer, or None when absent or invalid."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _format_float(value: float | None, digits: int = 3) -> str:
    """Render a CSV number without noisy trailing zeros."""
    if value is None or not math.isfinite(value):
        return ""
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def hold_view_mix(hold_views: Any) -> str:
    """Summarise diagnostics ``hold_views`` as ``side=N not_side=N unsure=N``.

    ``None`` means the diagnostics document predates the key, so the cell is
    left empty rather than claiming zero holds of every view.
    """
    if not isinstance(hold_views, list):
        return ""
    counts: dict[str, int] = {view: 0 for view in HOLD_VIEW_ORDER}
    for entry in hold_views:
        if not isinstance(entry, Mapping):
            continue
        view = entry.get("view")
        if not isinstance(view, str) or not view:
            continue
        counts[view] = counts.get(view, 0) + 1
    ordered = list(HOLD_VIEW_ORDER) + sorted(
        view for view in counts if view not in HOLD_VIEW_ORDER
    )
    return " ".join(f"{view}={counts[view]}" for view in ordered)


# --------------------------------------------------------------------------- #
# Reading phone takes
# --------------------------------------------------------------------------- #


def _read_json(path: pathlib.Path | None) -> dict[str, Any]:
    """Read a JSON object; a missing path is an empty document."""
    if path is None or not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{path} is not a JSON object")
    return payload


def _take_directories(root: pathlib.Path) -> list[pathlib.Path]:
    """The root plus each date directory, excluding the app-state snapshots."""
    directories: list[pathlib.Path] = []
    if not root.is_dir():
        return directories
    directories.append(root)
    for child in sorted(root.iterdir()):
        if child.is_dir() and child.name != APP_STATE_DIRNAME:
            directories.append(child)
    return directories


def discover_take_files(
    root: pathlib.Path,
) -> dict[str, tuple[pathlib.Path | None, pathlib.Path | None]]:
    """Map take ids to their ``(metadata_json, diagnostics_json)`` paths."""
    found: dict[str, list[pathlib.Path | None]] = {}
    for directory in _take_directories(root):
        for path in sorted(directory.iterdir()):
            if not path.is_file():
                continue
            name = path.name
            if name.endswith(DIAGNOSTICS_SUFFIX):
                take_id = name[: -len(DIAGNOSTICS_SUFFIX)]
                slot = 1
            elif name.endswith(POSE_SUFFIX):
                continue
            elif name.endswith(".json"):
                take_id = name[: -len(".json")]
                slot = 0
            else:
                continue
            entry = found.setdefault(take_id, [None, None])
            if entry[slot] is None:
                entry[slot] = path
    return {take_id: (pair[0], pair[1]) for take_id, pair in found.items()}


def parse_take(
    take_id: str,
    metadata: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
    store: StoreEntry | None = None,
) -> TakeMetrics:
    """Flatten one take's sidecar, diagnostics and optional store row."""
    durations = diagnostics.get("hold_durations_s")
    duration_values = (
        [_float(item) for item in durations]
        if isinstance(durations, list)
        else []
    )
    longest_hold = max(duration_values, default=0.0)

    hold_views_value = diagnostics.get("hold_views")
    mix = hold_view_mix(hold_views_value) if "hold_views" in diagnostics else ""

    cues = metadata.get("cues_spoken")
    cues_count = len(cues) if isinstance(cues, list) else 0

    analysis_version = _text(diagnostics.get("analysis_version"))
    if not analysis_version and store is not None:
        analysis_version = store.analysis_version

    return TakeMetrics(
        take_id=take_id,
        recorded_at=_text(metadata.get("recorded_at")),
        app_version=_text(metadata.get("app_version")),
        analysis_version=analysis_version,
        backend=_text(diagnostics.get("backend")),
        camera=_text(metadata.get("camera")),
        hold_type=_text(metadata.get("hold_type")),
        clip_score=store.clip_score if store is not None else None,
        analysis_view=store.analysis_view if store is not None else "",
        frames_total=_int(diagnostics.get("frames_total")),
        frames_with_person_pct=_float(diagnostics.get("frames_with_person_pct")),
        hold_count=_int(diagnostics.get("hold_count")),
        longest_hold_s=longest_hold,
        hold_view_mix=mix,
        analysed_fps=_float(diagnostics.get("analysed_fps")),
        analysis_wall_time_s=_float(diagnostics.get("analysis_wall_time_s")),
        avg_inference_ms=_optional_float(metadata.get("avg_inference_ms")),
        live_fps_achieved=_optional_float(metadata.get("live_fps_achieved")),
        live_fps_target=_optional_float(metadata.get("live_fps_target")),
        recording_frames_dropped=_optional_int(metadata.get("recording_frames_dropped")),
        cues_spoken_count=cues_count,
        dominant_reason=_text(diagnostics.get("dominant_reason")),
    )


# --------------------------------------------------------------------------- #
# SwiftData store
# --------------------------------------------------------------------------- #


def _store_entry(
    filename: Any,
    clip_score: Any,
    analysis_view: Any,
    analysis_version: Any,
) -> tuple[str, StoreEntry] | None:
    """Build a store entry keyed by the movie filename's take id."""
    if not isinstance(filename, str) or not filename:
        return None
    take_id = pathlib.PurePosixPath(filename).stem
    if not take_id:
        return None
    return take_id, StoreEntry(
        clip_score=_optional_float(clip_score),
        analysis_view=_text(analysis_view),
        analysis_version=_text(analysis_version),
    )


def discover_store_paths(phone_takes_root: pathlib.Path) -> list[pathlib.Path]:
    """Every ``default.store`` snapshot under ``<phone_takes>/app_state``."""
    root = pathlib.Path(phone_takes_root)
    app_state = root / APP_STATE_DIRNAME
    if not app_state.is_dir():
        return []
    paths: list[pathlib.Path] = []
    direct = app_state / "default.store"
    if direct.is_file():
        paths.append(direct)
    paths.extend(sorted(app_state.glob("*/default.store")))
    return [path for path in paths if path.is_file()]


def read_store(path: pathlib.Path) -> dict[str, StoreEntry]:
    """Read one SwiftData snapshot's ``ZSESSION`` rows, keyed by take id.

    Copies ``default.store`` together with ``-wal`` and ``-shm`` into a
    temporary directory before opening it, so the source snapshot is never
    modified (SQLite can touch a WAL store just by opening it).
    """
    source = pathlib.Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    entries: dict[str, StoreEntry] = {}
    with tempfile.TemporaryDirectory(prefix="handstand-store-") as temp_dir:
        scratch = pathlib.Path(temp_dir) / source.name
        for suffix in STORE_SUFFIXES:
            sidecar = source.with_name(source.name + suffix)
            if sidecar.is_file():
                shutil.copy2(sidecar, pathlib.Path(temp_dir) / (source.name + suffix))
        connection = sqlite3.connect(f"{scratch.as_uri()}?mode=ro", uri=True)
        try:
            columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(ZSESSION)").fetchall()
            }
            if "ZMOVIEFILENAME" not in columns:
                return entries

            def column(name: str) -> str:
                return name if name in columns else "NULL"

            query = (
                "SELECT ZMOVIEFILENAME, "
                f"{column('ZCLIPSCORE')}, {column('ZANALYSISVIEW')}, "
                f"{column('ZANALYSISVERSION')} FROM ZSESSION"
            )
            for row in connection.execute(query).fetchall():
                item = _store_entry(*row)
                if item is not None:
                    entries[item[0]] = item[1]
        finally:
            connection.close()
    return entries


def read_stores(paths: Sequence[pathlib.Path]) -> dict[str, StoreEntry]:
    """Merge store snapshots in the given order (later snapshots win)."""
    entries: dict[str, StoreEntry] = {}
    for path in paths:
        entries.update(read_store(path))
    return entries


def load_takes(
    phone_takes_root: pathlib.Path,
    stores: Mapping[str, StoreEntry] | None = None,
) -> list[TakeMetrics]:
    """Read every take under ``phone_takes_root`` in take-id order."""
    root = pathlib.Path(phone_takes_root)
    if not root.is_dir():
        return []
    store_rows = stores or {}
    files = discover_take_files(root)
    takes: list[TakeMetrics] = []
    for take_id in sorted(files):
        metadata_path, diagnostics_path = files[take_id]
        metadata = _read_json(metadata_path)
        diagnostics = _read_json(diagnostics_path)
        takes.append(parse_take(take_id, metadata, diagnostics, store_rows.get(take_id)))
    return takes


# --------------------------------------------------------------------------- #
# Ledger CSV
# --------------------------------------------------------------------------- #


def render_row(metrics: TakeMetrics) -> dict[str, str]:
    """Render one :class:`TakeMetrics` as a ledger row of strings."""
    return {
        "take_id": metrics.take_id,
        "recorded_at": metrics.recorded_at,
        "app_version": metrics.app_version,
        "analysis_version": metrics.analysis_version,
        "backend": metrics.backend,
        "camera": metrics.camera,
        "hold_type": metrics.hold_type,
        "clip_score": _format_float(metrics.clip_score),
        "analysis_view": metrics.analysis_view,
        "frames_total": str(metrics.frames_total),
        "frames_with_person_pct": _format_float(metrics.frames_with_person_pct),
        "hold_count": str(metrics.hold_count),
        "longest_hold_s": _format_float(metrics.longest_hold_s),
        "hold_view_mix": metrics.hold_view_mix,
        "analysed_fps": _format_float(metrics.analysed_fps),
        "analysis_wall_time_s": _format_float(metrics.analysis_wall_time_s),
        "avg_inference_ms": _format_float(metrics.avg_inference_ms),
        "live_fps_achieved": _format_float(metrics.live_fps_achieved),
        "live_fps_target": _format_float(metrics.live_fps_target),
        "recording_frames_dropped": (
            ""
            if metrics.recording_frames_dropped is None
            else str(metrics.recording_frames_dropped)
        ),
        "cues_spoken_count": str(metrics.cues_spoken_count),
        "dominant_reason": metrics.dominant_reason,
    }


def rows_from_metrics(metrics: Sequence[TakeMetrics]) -> list[dict[str, str]]:
    """Render a sequence of takes into ledger rows."""
    return [render_row(item) for item in metrics]


def read_ledger(path: pathlib.Path) -> list[dict[str, str]]:
    """Read an existing ledger, validating its column contract."""
    ledger_path = pathlib.Path(path)
    if not ledger_path.is_file():
        return []
    with ledger_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(LEDGER_COLUMNS):
            raise ValueError(
                f"{ledger_path} has columns {reader.fieldnames}, "
                f"expected {list(LEDGER_COLUMNS)}"
            )
        return [
            {column: (row.get(column) or "") for column in LEDGER_COLUMNS}
            for row in reader
        ]


def _write_atomic(path: pathlib.Path, text: str) -> None:
    """Write a text file through a sibling temporary file and replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    temp_path = pathlib.Path(handle.name)
    try:
        with handle:
            handle.write(text)
        temp_path.replace(path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def write_ledger(path: pathlib.Path, rows: Sequence[Mapping[str, str]]) -> None:
    """Write the ledger atomically with a stable column order."""
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(LEDGER_COLUMNS),
        lineterminator="\n",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in LEDGER_COLUMNS})
    _write_atomic(pathlib.Path(path), buffer.getvalue())


def update_ledger(
    path: pathlib.Path,
    rows: Sequence[Mapping[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Append unseen take ids to the ledger; returns ``(all_rows, added_rows)``."""
    ledger_path = pathlib.Path(path)
    existing = read_ledger(ledger_path)
    seen = {row["take_id"] for row in existing}
    added: list[dict[str, str]] = []
    for row in rows:
        take_id = row.get("take_id", "")
        if not take_id or take_id in seen:
            continue
        added.append({column: row.get(column, "") for column in LEDGER_COLUMNS})
        seen.add(take_id)
    all_rows = existing + added
    if added or not ledger_path.exists():
        write_ledger(ledger_path, all_rows)
    return all_rows, added


# --------------------------------------------------------------------------- #
# Summary markdown
# --------------------------------------------------------------------------- #


def _version_key(version: str) -> tuple[tuple[int, int | str], ...]:
    """Order versions naturally (``0.2.0`` after ``0.1.10``)."""
    parts: list[tuple[int, int | str]] = []
    for chunk in re.split(r"[.+\-]", version):
        if chunk.isdigit():
            parts.append((0, int(chunk)))
        else:
            parts.append((1, chunk))
    return tuple(parts)


def _row_float(row: Mapping[str, str], column: str) -> float | None:
    value = row.get(column, "").strip()
    if not value:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _row_int(row: Mapping[str, str], column: str) -> int | None:
    value = row.get(column, "").strip()
    if not value:
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def _median(rows: Sequence[Mapping[str, str]], column: str) -> float | None:
    values = [
        number
        for row in rows
        if (number := _row_float(row, column)) is not None
    ]
    return statistics.median(values) if values else None


def _median_text(rows: Sequence[Mapping[str, str]], column: str, digits: int = 2) -> str:
    value = _median(rows, column)
    return "—" if value is None else _format_float(value, digits=digits)


def summary_markdown(rows: Sequence[Mapping[str, str]]) -> str:
    """Render the per-app-version comparison table from ledger rows."""
    groups: dict[str, list[Mapping[str, str]]] = {}
    for row in rows:
        version = row.get("app_version", "") or "unknown"
        groups.setdefault(version, []).append(row)

    lines = [
        "# Handstand retrospective by app version",
        "",
        f"Takes in ledger: {len(rows)}. No-hold rate counts takes with "
        "`hold_count` = 0; medians ignore blank values.",
        "",
    ]
    if not groups:
        lines.append("No takes in ledger.")
        return "\n".join(lines) + "\n"

    headers = (
        "App version",
        "Takes",
        "No-hold rate",
        "Median clip score",
        "Median hold count",
        "Median longest hold (s)",
        "Median frames with person (%)",
        "Median analysed fps",
        "Median analysis wall time (s)",
        "Median avg inference (ms)",
        "Median live fps achieved",
        "Median live fps target",
        "Median recording frames dropped",
        "Median cues spoken",
    )
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join("---" for _ in headers) + "|")

    for version in sorted(groups, key=_version_key):
        group = groups[version]
        count = len(group)
        no_hold = sum(
            1
            for row in group
            if (_row_int(row, "hold_count") or 0) == 0
        )
        no_hold_rate = 100.0 * no_hold / count if count else 0.0
        cells = (
            version,
            str(count),
            f"{no_hold_rate:.1f}%",
            _median_text(group, "clip_score"),
            _median_text(group, "hold_count"),
            _median_text(group, "longest_hold_s"),
            _median_text(group, "frames_with_person_pct"),
            _median_text(group, "analysed_fps"),
            _median_text(group, "analysis_wall_time_s"),
            _median_text(group, "avg_inference_ms"),
            _median_text(group, "live_fps_achieved"),
            _median_text(group, "live_fps_target"),
            _median_text(group, "recording_frames_dropped"),
            _median_text(group, "cues_spoken_count"),
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_summary(path: pathlib.Path, rows: Sequence[Mapping[str, str]]) -> None:
    """Write the per-app-version markdown summary atomically."""
    _write_atomic(pathlib.Path(path), summary_markdown(rows))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Append new phone takes to the retrospective ledger and "
        "rewrite the per-app-version summary.",
    )
    parser.add_argument(
        "--data",
        type=pathlib.Path,
        default=None,
        help="Shared data directory (default: HANDSTAND_DATA or the repo data dir).",
    )
    parser.add_argument(
        "--phone-takes",
        type=pathlib.Path,
        default=None,
        help="Phone takes root (default: <data>/phone_takes).",
    )
    parser.add_argument(
        "--store",
        type=pathlib.Path,
        action="append",
        default=[],
        help="SwiftData default.store snapshot (repeatable; default: discover under app_state).",
    )
    parser.add_argument(
        "--ledger",
        type=pathlib.Path,
        default=None,
        help="Ledger CSV path (default: <data>/reports/retrospective/ledger.csv).",
    )
    parser.add_argument(
        "--summary",
        type=pathlib.Path,
        default=None,
        help="Summary markdown path (default: ledger's directory/summary.md).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rewrite the ledger from the current takes instead of appending unseen ids.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    data = args.data if args.data is not None else data_dir()
    phone_takes = (
        args.phone_takes
        if args.phone_takes is not None
        else data / PHONE_TAKES_DIRNAME
    )
    ledger_path = (
        args.ledger
        if args.ledger is not None
        else data / "reports" / REPORT_DIRNAME / LEDGER_FILENAME
    )
    summary_path = (
        args.summary
        if args.summary is not None
        else ledger_path.parent / SUMMARY_FILENAME
    )

    store_paths = list(args.store) if args.store else discover_store_paths(phone_takes)
    stores = read_stores(store_paths)
    takes = load_takes(phone_takes, stores)
    rows = rows_from_metrics(takes)

    if args.rebuild:
        all_rows = rows
        write_ledger(ledger_path, all_rows)
        added = rows
    else:
        all_rows, added = update_ledger(ledger_path, rows)
    write_summary(summary_path, all_rows)

    print(f"phone takes: {len(takes)} from {phone_takes}")
    print(f"stores: {len(store_paths)} snapshot(s), {len(stores)} session row(s)")
    print(f"ledger: {ledger_path} (+{len(added)} new, {len(all_rows)} total)")
    print(f"summary: {summary_path}")
    if added:
        print("new takes: " + ", ".join(row["take_id"] for row in added))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
