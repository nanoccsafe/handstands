"""Tests for :mod:`handstand.retrospective`.

All inputs are tiny synthetic JSON documents and a temporary SQLite store; no
real phone takes, videos or data files are read.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sqlite3
from collections.abc import Mapping
from typing import Any

from handstand import retrospective as retro


def write_take(
    root: pathlib.Path,
    date_dir: str,
    take_id: str,
    metadata: Mapping[str, Any] | None = None,
    diagnostics: Mapping[str, Any] | None = None,
) -> None:
    """Write a synthetic ``<take_id>.json`` + diagnostics pair."""
    directory = root / date_dir
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{take_id}.json").write_text(
        json.dumps(dict(metadata or {})), encoding="utf-8"
    )
    (directory / f"{take_id}.diagnostics.json").write_text(
        json.dumps(dict(diagnostics or {})), encoding="utf-8"
    )


def make_store(path: pathlib.Path, rows: list[tuple[str, float | None, str | None]]) -> None:
    """Create a minimal SwiftData-like store with a ``ZSESSION`` table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "CREATE TABLE ZSESSION ("
            "ZMOVIEFILENAME TEXT, ZCLIPSCORE REAL, ZANALYSISVIEW TEXT, ZANALYSISVERSION TEXT)"
        )
        connection.executemany(
            "INSERT INTO ZSESSION VALUES (?, ?, ?, ?)",
            [(name, score, view, "mediapipe-1") for name, score, view in rows],
        )
        connection.commit()
    finally:
        connection.close()


def sample_metadata(**overrides: Any) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "schema": 1,
        "app_version": "0.1.0",
        "recorded_at": "2026-01-02T03:04:05Z",
        "hold_type": "line",
        "camera": "side",
        "avg_inference_ms": 48.25,
        "live_fps_achieved": 8.7,
        "live_fps_target": 10.0,
        "recording_frames_dropped": 3,
        "cues_spoken": [{"t_ms": 100, "cue": "straight"}, {"t_ms": 900, "cue": "hold"}],
    }
    metadata.update(overrides)
    return metadata


def sample_diagnostics(**overrides: Any) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {
        "schema": 1,
        "app_version": "0.1.0",
        "backend": "mediapipe",
        "analysis_version": "mediapipe-1",
        "analysis_wall_time_s": 251.68,
        "video": {"duration_s": 12.5, "fps": 30.0, "width": 1920, "height": 1080},
        "analysed_fps": 29.9,
        "frames_total": 360,
        "frames_with_person": 350,
        "frames_with_person_pct": 97.2,
        "unknown_reasons": {},
        "out_of_frame": {"partly": 0, "not_in_frame": 0, "edges": []},
        "dominant_reason": "",
        "hold_count": 3,
        "hold_durations_s": [3.2, 11.502, 4.0],
        "usable": True,
        "unusable_reason": "",
        "hold_views": [
            {"hold_id": 0, "view": "side", "view_frames": 20, "view_width": 0.01},
            {"hold_id": 1, "view": "unsure", "view_frames": 20, "view_width": None},
            {"hold_id": 2, "view": "side", "view_frames": 20, "view_width": 0.02},
        ],
    }
    diagnostics.update(overrides)
    return diagnostics


def test_parse_take_flattens_fields_and_hold_view_mix() -> None:
    store = retro.StoreEntry(
        clip_score=54.7,
        analysis_view="side",
        analysis_version="store-version",
    )
    metrics = retro.parse_take(
        "20260102-030405", sample_metadata(), sample_diagnostics(), store
    )

    assert metrics.take_id == "20260102-030405"
    assert metrics.recorded_at == "2026-01-02T03:04:05Z"
    assert metrics.app_version == "0.1.0"
    assert metrics.analysis_version == "mediapipe-1"
    assert metrics.backend == "mediapipe"
    assert metrics.camera == "side"
    assert metrics.hold_type == "line"
    assert metrics.clip_score == 54.7
    assert metrics.analysis_view == "side"
    assert metrics.frames_total == 360
    assert metrics.frames_with_person_pct == 97.2
    assert metrics.hold_count == 3
    assert metrics.longest_hold_s == 11.502
    assert metrics.hold_view_mix == "side=2 not_side=0 unsure=1"
    assert metrics.analysed_fps == 29.9
    assert metrics.analysis_wall_time_s == 251.68
    assert metrics.avg_inference_ms == 48.25
    assert metrics.live_fps_achieved == 8.7
    assert metrics.live_fps_target == 10.0
    assert metrics.recording_frames_dropped == 3
    assert metrics.cues_spoken_count == 2
    assert metrics.dominant_reason == ""

    row = retro.render_row(metrics)
    assert list(row) == list(retro.LEDGER_COLUMNS)
    assert row["clip_score"] == "54.7"
    assert row["longest_hold_s"] == "11.502"
    assert row["live_fps_target"] == "10"
    assert row["recording_frames_dropped"] == "3"
    assert row["cues_spoken_count"] == "2"


def test_parse_take_defaults_missing_older_fields() -> None:
    metrics = retro.parse_take(
        "20260101-000000",
        {
            "app_version": "0.0.9",
            "recorded_at": "2026-01-01T00:00:00Z",
            "hold_type": "line",
        },
        {
            "backend": "mediapipe",
            "analysis_version": "mediapipe-1",
            "frames_total": 10,
            "frames_with_person": 4,
            "frames_with_person_pct": 40.0,
            "dominant_reason": "partly_out_of_frame",
            "hold_count": 0,
            "hold_durations_s": [],
            "analysed_fps": 10.0,
            "analysis_wall_time_s": 1.0,
        },
    )

    assert metrics.camera == ""
    assert metrics.hold_view_mix == ""
    assert metrics.longest_hold_s == 0.0
    assert metrics.cues_spoken_count == 0
    assert metrics.avg_inference_ms is None
    assert metrics.live_fps_achieved is None
    assert metrics.live_fps_target is None
    assert metrics.recording_frames_dropped is None
    row = retro.render_row(metrics)
    assert row["clip_score"] == ""
    assert row["analysis_view"] == ""
    assert row["avg_inference_ms"] == ""
    assert row["recording_frames_dropped"] == ""
    assert row["dominant_reason"] == "partly_out_of_frame"


def test_hold_view_mix_handles_empty_and_extra_views() -> None:
    assert retro.hold_view_mix(None) == ""
    assert retro.hold_view_mix([]) == "side=0 not_side=0 unsure=0"
    assert (
        retro.hold_view_mix(
            [
                {"view": "not_side"},
                {"view": "side"},
                {"view": "angled"},
            ]
        )
        == "side=1 not_side=1 unsure=0 angled=1"
    )


def test_read_store_uses_the_wal_trio_without_touching_the_source(
    tmp_path: pathlib.Path,
) -> None:
    store_path = tmp_path / "default.store"
    connection = sqlite3.connect(store_path)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(
            "CREATE TABLE ZSESSION ("
            "ZMOVIEFILENAME TEXT, ZCLIPSCORE REAL, ZANALYSISVIEW TEXT, ZANALYSISVERSION TEXT)"
        )
        connection.execute(
            "INSERT INTO ZSESSION VALUES (?, ?, ?, ?)",
            ("20260102-030405.mov", 61.25, "side", "mediapipe-1"),
        )
        connection.commit()
        # The schema and row are still in the WAL while this connection is open.
        assert (tmp_path / "default.store-wal").exists()
        assert (tmp_path / "default.store-shm").exists()
        before = {
            suffix: hashlib.sha256(
                (tmp_path / f"default.store{suffix}").read_bytes()
            ).hexdigest()
            for suffix in ("", "-wal", "-shm")
        }

        entries = retro.read_store(store_path)

        after = {
            suffix: hashlib.sha256(
                (tmp_path / f"default.store{suffix}").read_bytes()
            ).hexdigest()
            for suffix in ("", "-wal", "-shm")
        }
    finally:
        connection.close()

    assert entries == {
        "20260102-030405": retro.StoreEntry(
            clip_score=61.25,
            analysis_view="side",
            analysis_version="mediapipe-1",
        )
    }
    assert after == before


def test_load_takes_joins_latest_store_and_ignores_app_state(
    tmp_path: pathlib.Path,
) -> None:
    root = tmp_path / "phone_takes"
    write_take(
        root,
        "2026-01-02",
        "20260102-030405",
        sample_metadata(app_version="0.1.0"),
        sample_diagnostics(),
    )
    write_take(
        root,
        "2026-01-03",
        "20260103-030405",
        sample_metadata(app_version="0.2.0"),
        sample_diagnostics(hold_count=0, hold_durations_s=[], hold_views=[]),
    )
    (root / "2026-01-02" / "20260102-030405.pose.json").write_text("{}", encoding="utf-8")
    make_store(
        root / "app_state" / "2026-01-02" / "default.store",
        [
            ("20260102-030405.mov", 40.0, "side"),
            ("20260103-030405.mov", 50.0, "not_side"),
        ],
    )
    make_store(
        root / "app_state" / "2026-01-03" / "default.store",
        [("20260102-030405.mov", 61.25, "side")],
    )

    stores = retro.discover_store_paths(root)
    assert [path.parent.name for path in stores] == ["2026-01-02", "2026-01-03"]
    joined = retro.read_stores(stores)
    takes = retro.load_takes(root, joined)

    assert [take.take_id for take in takes] == ["20260102-030405", "20260103-030405"]
    first, second = takes
    assert first.clip_score == 61.25
    assert first.analysis_view == "side"
    assert second.clip_score == 50.0
    assert second.analysis_view == "not_side"
    assert second.hold_view_mix == "side=0 not_side=0 unsure=0"


def test_update_ledger_is_idempotent_and_keeps_old_rows(tmp_path: pathlib.Path) -> None:
    ledger = tmp_path / "reports" / "retrospective" / "ledger.csv"
    row_a = retro.render_row(
        retro.parse_take(
            "20260102-030405",
            sample_metadata(),
            sample_diagnostics(),
            retro.StoreEntry(clip_score=54.7, analysis_view="side"),
        )
    )
    row_b = retro.render_row(
        retro.parse_take(
            "20260103-030405",
            sample_metadata(app_version="0.2.0"),
            sample_diagnostics(hold_count=0, hold_durations_s=[]),
        )
    )

    all_rows, added = retro.update_ledger(ledger, [row_a, row_b])
    assert [row["take_id"] for row in added] == ["20260102-030405", "20260103-030405"]
    assert len(all_rows) == 2
    assert ledger.read_text(encoding="utf-8").splitlines()[0] == ",".join(
        retro.LEDGER_COLUMNS
    )

    changed_a = dict(row_a, clip_score="99.9")
    row_c = retro.render_row(
        retro.parse_take(
            "20260104-030405",
            sample_metadata(app_version="0.2.0"),
            sample_diagnostics(),
        )
    )
    all_rows, added = retro.update_ledger(ledger, [changed_a, row_c])
    assert [row["take_id"] for row in added] == ["20260104-030405"]
    assert len(all_rows) == 3

    stored = retro.read_ledger(ledger)
    assert [row["take_id"] for row in stored] == [
        "20260102-030405",
        "20260103-030405",
        "20260104-030405",
    ]
    assert stored[0]["clip_score"] == "54.7"

    all_rows, added = retro.update_ledger(ledger, [row_c])
    assert added == []
    assert len(all_rows) == 3


def test_summary_markdown_has_medians_and_no_hold_rate_per_app_version() -> None:
    def row(
        take_id: str,
        version: str,
        hold_count: int,
        clip_score: str = "",
        longest: float = 0.0,
        frames_pct: float = 90.0,
    ) -> dict[str, str]:
        return {
            "take_id": take_id,
            "app_version": version,
            "hold_count": str(hold_count),
            "clip_score": clip_score,
            "longest_hold_s": str(longest),
            "frames_with_person_pct": str(frames_pct),
            "analysed_fps": "30",
            "analysis_wall_time_s": "200",
            "avg_inference_ms": "48",
            "live_fps_achieved": "9",
            "live_fps_target": "10",
            "recording_frames_dropped": "2",
            "cues_spoken_count": "1",
        }

    rows = [
        row("a", "0.1.0", 2, "40", 10, 90),
        row("b", "0.1.0", 0, "", 0, 80),
        row("c", "0.1.0", 4, "50", 20, 100),
        row("d", "0.2.0", 0, "", 0, 10),
        row("e", "0.2.0", 0, "", 0, 20),
    ]
    markdown = retro.summary_markdown(rows)

    table = {}
    for line in markdown.splitlines():
        if line.startswith("| ") and not line.startswith("| App version"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            table[cells[0]] = cells
    assert list(table) == ["0.1.0", "0.2.0"]
    assert table["0.1.0"][1] == "3"
    assert table["0.1.0"][2] == "33.3%"
    assert table["0.1.0"][3] == "45"
    assert table["0.1.0"][4] == "2"
    assert table["0.1.0"][5] == "10"
    assert table["0.1.0"][6] == "90"
    assert table["0.2.0"][1] == "2"
    assert table["0.2.0"][2] == "100.0%"
    assert table["0.2.0"][3] == "—"


def test_cli_appends_new_takes_and_writes_summary(
    tmp_path: pathlib.Path, capsys: Any
) -> None:
    data = tmp_path / "data"
    root = data / "phone_takes"
    write_take(
        root,
        "2026-01-02",
        "20260102-030405",
        sample_metadata(app_version="0.1.0"),
        sample_diagnostics(),
    )
    make_store(
        root / "app_state" / "2026-01-02" / "default.store",
        [("20260102-030405.mov", 61.25, "side")],
    )

    assert retro.main(["--data", str(data)]) == 0
    ledger = data / "reports" / "retrospective" / "ledger.csv"
    summary = data / "reports" / "retrospective" / "summary.md"
    assert ledger.is_file()
    assert summary.is_file()
    rows = retro.read_ledger(ledger)
    assert len(rows) == 1
    assert rows[0]["clip_score"] == "61.25"
    assert rows[0]["analysis_view"] == "side"
    assert "| 0.1.0 | 1 | 0.0% |" in summary.read_text(encoding="utf-8")

    assert retro.main(["--data", str(data)]) == 0
    assert len(retro.read_ledger(ledger)) == 1

    write_take(
        root,
        "2026-01-03",
        "20260103-030405",
        sample_metadata(app_version="0.2.0"),
        sample_diagnostics(hold_count=0, hold_durations_s=[], hold_views=[]),
    )
    assert retro.main(["--data", str(data)]) == 0
    rows = retro.read_ledger(ledger)
    assert [row["take_id"] for row in rows] == [
        "20260102-030405",
        "20260103-030405",
    ]
    output = capsys.readouterr().out
    assert "+1 new" in output
    assert "new takes: 20260103-030405" in output
