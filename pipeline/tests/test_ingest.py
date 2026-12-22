"""Tests for :mod:`handstand.ingest`: the weekly inbox run (#86).

Everything here is synthetic: ``data``/``videos`` directories built in
``tmp_path``, tiny generated clips (an MJPEG file renamed to ``.mp4`` — the
decoder reads the bytes, not the suffix), ffprobe injected as a stub and the
model steps stubbed, so no MediaPipe weights are ever downloaded. The one real
step exercised end-to-end is ``hold_shapes.prelabel``, which only decodes the
generated clip.
"""

from __future__ import annotations

import csv
import datetime as dt
import http.server
import json
import math
import pathlib
import shutil
import threading
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
from test_score import write_clip as write_features

from handstand import athlete, features, frame_sampler, hold_shapes, ingest, view
from handstand import catalogue as catalogue_module

#: The generated clip: 20 frames at 30 fps (633 ms), grey level = index * 12.
WIDTH = 64
HEIGHT = 96
FPS = 30
FRAMES = 20
FRAME_STEP = 12

#: A plausible ffprobe report for the generated clips — enough for build_row.
PROBE_INFO: dict[str, Any] = {
    "streams": [
        {
            "codec_type": "video",
            "codec_name": "mjpeg",
            "width": WIDTH,
            "height": HEIGHT,
            "avg_frame_rate": f"{FPS}/1",
            "r_frame_rate": f"{FPS}/1",
        }
    ],
    "format": {"duration": "0.667", "bit_rate": "800000"},
}

HOLD_COLUMNS = (
    "clip_id",
    "source",
    "hold_id",
    "hold_frames",
    "valid_frames",
    "hold_start_ms",
    "hold_end_ms",
    "hold_duration_s",
    "leg_separation_median",
    "knee_angle_median",
    "hip_angle_median",
)

#: The two hold rows a 2-hold clip gets: a line (0-400 ms) and a tuck
#: (300-500 ms), inside the 667 ms the generated clip spans.
LINE_HOLD = {
    "source": "mediapipe",
    "hold_id": 0,
    "hold_frames": 12,
    "valid_frames": 12,
    "hold_start_ms": 0,
    "hold_end_ms": 400,
    "hold_duration_s": 0.4,
    "leg_separation_median": 5.0,
    "knee_angle_median": 176.0,
    "hip_angle_median": 172.0,
}
TUCK_HOLD = {
    **LINE_HOLD,
    "hold_id": 1,
    "hold_start_ms": 300,
    "hold_end_ms": 500,
    "hold_duration_s": 0.2,
    "leg_separation_median": 8.0,
    "knee_angle_median": 100.0,
    "hip_angle_median": 170.0,
}


# --------------------------------------------------------------------------- #
# Synthetic inputs
# --------------------------------------------------------------------------- #


def write_clip(
    directory: pathlib.Path, name: str, *, seed: int = 0, frames: int = FRAMES
) -> pathlib.Path:
    """A tiny generated clip at ``directory/name``; ``seed`` changes the bytes.

    Written as MJPEG into a temp ``.avi`` and renamed: OpenCV decodes by
    content, and two seeds produce two different files while the same file
    copied elsewhere keeps its hash — the property the duplicate tests are
    about.
    """
    directory.mkdir(parents=True, exist_ok=True)
    temp = directory / f".generated_{seed}_{frames}.avi"
    writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
    assert writer.isOpened(), f"cv2.VideoWriter could not open {temp}"
    for index in range(frames):
        value = (index * FRAME_STEP + seed) % 256
        writer.write(np.full((HEIGHT, WIDTH, 3), value, np.uint8))
    writer.release()
    target = directory / name
    shutil.move(str(temp), str(target))
    return target


def write_hold_summary(path: pathlib.Path, rows: list[dict[str, object]]) -> pathlib.Path:
    """The hold summary in the schema :func:`handstand.features` writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(HOLD_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


VIEW_JOINTS = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
VIEW_FRAME_MS = 33


def write_processed(
    root: pathlib.Path,
    clip_id: str,
    *,
    shoulders: Sequence[float],
    hips: Sequence[float],
    length: float = 200.0,
) -> pathlib.Path:
    """A synthetic processed parquet + sidecar for :mod:`handstand.view`.

    The torso is vertical (shoulders at y=100, hips at y=220), so the pair
    widths the test gives are exactly the across-the-body separations.
    """
    frames = len(shoulders)
    assert len(hips) == frames
    rows = []
    for index in range(frames):
        for part, width, y in (
            ("shoulder", shoulders[index], 100.0),
            ("hip", hips[index], 220.0),
        ):
            known = math.isfinite(float(width))
            for side, direction in (("left", -0.5), ("right", 0.5)):
                rows.append(
                    {
                        "frame_idx": index,
                        "t_ms": index * VIEW_FRAME_MS,
                        "joint": f"{side}_{part}",
                        "x": 200.0 + direction * width if known else math.nan,
                        "y": y if known else math.nan,
                        "z": math.nan,
                        "visibility": 0.9 if known else math.nan,
                        "presence": 0.9 if known else math.nan,
                        "rotated": False,
                        "detected": known,
                        "valid": known,
                    }
                )
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{clip_id}.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    sidecar = {
        "clip_id": clip_id,
        "source": "mediapipe",
        "usable": True,
        "body_length_px": length,
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return path


def write_view_clip(
    data: pathlib.Path,
    clip_id: str,
    *,
    shoulders: Sequence[float],
    hips: Sequence[float],
    hold_ids: Sequence[int] | None = None,
) -> None:
    """Write the processed + features parquet a view classification reads."""
    frames = len(shoulders)
    write_processed(features.input_dir(data), clip_id, shoulders=shoulders, hips=hips)
    write_features(
        data,
        clip_id,
        frames=frames,
        hold_id=list(hold_ids) if hold_ids is not None else [0] * frames,
    )


def write_catalogue(path: pathlib.Path, rows: list[dict[str, str]]) -> pathlib.Path:
    """A full-width catalogue; ``missing`` defaults to false."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(catalogue_module.COLUMNS), lineterminator="\n"
        )
        writer.writeheader()
        for row in rows:
            full = {column: "" for column in catalogue_module.COLUMNS}
            full[catalogue_module.MISSING_COLUMN] = "false"
            full.update(row)
            writer.writerow(full)
    return path


def write_labels(path: pathlib.Path, rows: list[dict[str, object]]) -> pathlib.Path:
    """A reviewed ``hold_shapes.csv``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(hold_shapes.LABEL_COLUMNS), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def fake_probe(path: pathlib.Path) -> Mapping[str, Any]:
    """ffprobe without the subprocess: :data:`PROBE_INFO` for any file."""
    return PROBE_INFO


def no_probe(path: pathlib.Path) -> Mapping[str, Any]:
    """A probe that must never run — a dry run reads nothing through ffprobe."""
    raise AssertionError(f"a dry run must not probe, but probed {path}")


def quiet(_message: str) -> None:
    """Progress sink for the tests."""


def stub_model_steps() -> dict[str, ingest.StepRunner]:
    """Everything except the real ``hold_shapes.prelabel``: no model runs."""
    return {step: (lambda clips: {}) for step in ingest.STEPS if step != "prelabel"}


def recorder(calls: list[tuple[str, list[str]]]) -> dict[str, ingest.StepRunner]:
    """Step runners that only record ``(step, clips)`` — nothing is executed."""

    def make(step: str) -> ingest.StepRunner:
        def run(clips: Sequence[str]) -> Mapping[str, str]:
            calls.append((step, list(clips)))
            return {}

        return run

    return {step: make(step) for step in ingest.STEPS}


def candidate(frame_idx: int) -> frame_sampler.FrameCandidate:
    """One sampler frame candidate, for :func:`ingest.pick_evenly`."""
    return frame_sampler.FrameCandidate(
        clip_id="aaaaaaaaaaaa",
        frame_idx=frame_idx,
        t_ms=frame_idx * 33,
        clip_t_start_ms=0,
        clip_t_end_ms=1000,
        stratum="clean_no_trainer",
        inverted=True,
        session_date="2026-10-02",
        skill="line",
        trainer_present=False,
        trainer_contact=False,
        display_width=WIDTH,
        display_height=HEIGHT,
    )


def run(
    data: pathlib.Path,
    videos: pathlib.Path,
    *,
    probe: Any = fake_probe,
    steps: dict[str, ingest.StepRunner] | None = None,
    **kwargs: Any,
) -> ingest.IngestReport:
    """One ingest run with the model steps stubbed and quiet progress."""
    return ingest.run_ingest(
        data=data,
        videos=videos,
        probe=probe,
        step_overrides=steps if steps is not None else stub_model_steps(),
        progress=quiet,
        **kwargs,
    )


# --------------------------------------------------------------------------- #
# The rename rule
# --------------------------------------------------------------------------- #


def test_whatsapp_target_turns_the_suffix_into_a_take() -> None:
    # The binding rule (#86): '(N)' becomes ' take{N+1}', space or no space.
    assert (
        ingest.whatsapp_target("WhatsApp Video 2026-10-02 at 12.47.45 PM(1).mp4")
        == "WhatsApp Video 2026-10-02 at 12.47.45 PM take2.mp4"
    )
    assert (
        ingest.whatsapp_target("WhatsApp Video 2026-10-02 at 12.47.45 PM (1).mp4")
        == "WhatsApp Video 2026-10-02 at 12.47.45 PM take2.mp4"
    )
    assert ingest.whatsapp_target("clip(2).mp4") == "clip take3.mp4"
    # No suffix: the file keeps its name (it is take 1 implicitly).
    assert ingest.whatsapp_target("clip.mp4") == "clip.mp4"
    assert (
        ingest.whatsapp_target("WhatsApp Video 2026-10-02 at 12.47.45 PM.mp4")
        == "WhatsApp Video 2026-10-02 at 12.47.45 PM.mp4"
    )
    # Not a WhatsApp numbering at the end: left alone.
    assert ingest.whatsapp_target("notes (draft).mp4") == "notes (draft).mp4"


# --------------------------------------------------------------------------- #
# Inbox scan, duplicates, renames, clashes, --keep, --dry-run
# --------------------------------------------------------------------------- #


def test_non_mp4_files_are_reported_and_left_alone(tmp_path: pathlib.Path) -> None:
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    inbox = videos / "inbox"
    write_clip(inbox, "WhatsApp Video 2026-10-02 at 3.00.00 PM.mp4", seed=1)
    jpeg = inbox / "WhatsApp Image 2026-10-02 at 3.01.00 PM.jpeg"
    jpeg.write_bytes(b"\xff\xd8 not really a jpeg \xff\xd9")

    report = run(data, videos, today="2026-10-02")

    assert jpeg.is_file(), "a WhatsApp .jpeg must be left in the inbox"
    assert len(report.others) == 1
    assert len(report.placed) == 1
    assert "left alone: WhatsApp Image 2026-10-02 at 3.01.00 PM.jpeg" in report.text
    assert "scan: 1 mp4 clip(s), 1 other" in report.text


def test_a_duplicate_by_content_stays_in_the_inbox(tmp_path: pathlib.Path) -> None:
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    inbox = videos / "inbox"
    # A clip that is already catalogued ...
    existing = write_clip(videos, "WhatsApp Video 2026-09-01 at 10.00.00 AM.mp4", seed=5)
    clip_id = catalogue_module.file_clip_id(existing)
    write_catalogue(data / "catalogue.csv", [{"clip_id": clip_id, "filename": existing.name}])
    # ... and its byte-identical '(1)' export, dropped into the inbox.
    inbox.mkdir(parents=True)
    duplicate = inbox / "WhatsApp Video 2026-10-02 at 12.47.45 PM(1).mp4"
    shutil.copyfile(existing, duplicate)
    new_clip = write_clip(inbox, "WhatsApp Video 2026-10-02 at 1.00.00 PM.mp4", seed=9)
    new_clip_id = catalogue_module.file_clip_id(new_clip)

    report = run(data, videos, today="2026-10-02")

    # Decided by content, never by the '(1)' name.
    assert len(report.duplicates) == 1
    path, duplicate_id, reason = report.duplicates[0]
    assert path == duplicate
    assert duplicate_id == clip_id
    assert reason == "already in the catalogue"
    assert duplicate.is_file(), "a duplicate is left in the inbox"
    assert not (videos / "WhatsApp Video 2026-10-02 at 12.47.45 PM take2.mp4").exists()
    assert "duplicate(s): 1" in report.text
    assert "already in the catalogue" in report.text
    # The genuinely new clip was still processed.
    assert list(report.placed) == [new_clip_id]


def test_two_identical_new_files_are_one_clip_and_one_duplicate(
    tmp_path: pathlib.Path,
) -> None:
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    inbox = videos / "inbox"
    first = write_clip(inbox, "WhatsApp Video 2026-10-02 at 2.00.00 PM.mp4", seed=4)
    twin = inbox / "WhatsApp Video 2026-10-02 at 2.00.00 PM(1).mp4"
    shutil.copyfile(first, twin)

    report = run(data, videos, today="2026-10-02")

    assert len(report.placed) == 1
    assert len(report.duplicates) == 1
    _path, _clip_id, reason = report.duplicates[0]
    assert "in this inbox" in reason
    # Exactly one file moved in, the twin stayed behind.
    assert len([p for p in videos.glob("*.mp4")]) == 1
    assert len(list(inbox.glob("*.mp4"))) == 1


def test_a_take2_rename_is_catalogued_and_processed(tmp_path, capsys) -> None:
    """The pair 12.47.45 PM.mp4 / (1).mp4: different content, two clips."""
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    inbox = videos / "inbox"
    plain = write_clip(inbox, "WhatsApp Video 2026-10-02 at 12.47.45 PM.mp4", seed=1)
    twin = write_clip(inbox, "WhatsApp Video 2026-10-02 at 12.47.45 PM(1).mp4", seed=2)
    plain_id = catalogue_module.file_clip_id(plain)
    twin_id = catalogue_module.file_clip_id(twin)
    assert plain_id != twin_id
    calls: list[tuple[str, list[str]]] = []

    code = ingest.main(
        ["--data", str(data), "--videos", str(videos)],
        probe=fake_probe,
        step_overrides=recorder(calls),
        today="2026-10-02",
        now=dt.datetime(2026, 10, 2, 9, 30, 0),
    )

    assert code == 0
    out = capsys.readouterr().out
    assert (
        "WhatsApp Video 2026-10-02 at 12.47.45 PM(1).mp4 -> "
        "WhatsApp Video 2026-10-02 at 12.47.45 PM take2.mp4"
    ) in out
    # Both files are in videos/, the '(1)' one under its take2 name.
    assert (videos / "WhatsApp Video 2026-10-02 at 12.47.45 PM.mp4").is_file()
    assert (videos / "WhatsApp Video 2026-10-02 at 12.47.45 PM take2.mp4").is_file()
    assert list(inbox.iterdir()) == []

    rows = catalogue_module.read_rows(data / "catalogue.csv")
    assert len(rows) == 2
    by_name = {row["filename"]: row for row in rows}
    take2 = by_name["WhatsApp Video 2026-10-02 at 12.47.45 PM take2.mp4"]
    # The timestamp parser reads ' takeN' names (#86): recorded_at stays right.
    assert take2["session_date"] == "2026-10-02"
    assert take2["recorded_at"] == "2026-10-02T12:47:45"
    assert take2["width"] == str(WIDTH)
    for row in rows:
        for column in catalogue_module.ANNOTATION_COLUMNS:
            assert row[column] == "", f"{column} must stay empty for a human"

    # Every step ran, in order, over both new clips (step-major).
    assert [step for step, _ in calls] == list(ingest.STEPS)
    expected_ids = {plain_id, twin_id}
    for _step, clips in calls:
        assert set(clips) == expected_ids

    # The report was written to data/reports/ingest/<date>_<HHMMSS>.txt (#90:
    # the stamp keeps two runs on one day from overwriting each other).
    report_path = data / "reports" / "ingest" / "2026-10-02_093000.txt"
    assert report_path.is_file()
    assert report_path.read_text(encoding="utf-8").startswith("weekly ingest 2026-10-02")


def test_a_name_clash_gets_the_ingest_suffix(tmp_path: pathlib.Path) -> None:
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    inbox = videos / "inbox"
    name = "WhatsApp Video 2026-10-02 at 12.47.45 PM.mp4"
    # A different file already sits at the target name.
    occupant = write_clip(videos, name, seed=3)
    occupant_id = catalogue_module.file_clip_id(occupant)
    incoming = write_clip(inbox, name, seed=4)
    incoming_id = catalogue_module.file_clip_id(incoming)

    report = run(data, videos, today="2026-10-02")

    # The occupant was never overwritten ...
    assert catalogue_module.file_clip_id(occupant) == occupant_id
    # ... the incoming file took the smallest free ' (ingest N)'.
    target = videos / "WhatsApp Video 2026-10-02 at 12.47.45 PM (ingest 1).mp4"
    assert target.is_file()
    assert catalogue_module.file_clip_id(target) == incoming_id
    assert list(inbox.iterdir()) == []
    assert " (ingest 1).mp4" in report.text
    assert str(target) in [str(path) for path in report.placed.values()]


def test_keep_copies_the_files(tmp_path: pathlib.Path) -> None:
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    inbox = videos / "inbox"
    source = write_clip(inbox, "WhatsApp Video 2026-10-02 at 4.00.00 PM.mp4", seed=6)
    before = catalogue_module.file_clip_id(source)

    report = run(data, videos, keep=True, today="2026-10-02")

    assert source.is_file(), "--keep must leave the inbox file where it was"
    target = videos / "WhatsApp Video 2026-10-02 at 4.00.00 PM.mp4"
    assert target.is_file()
    assert catalogue_module.file_clip_id(target) == before
    assert "mode: copy (--keep)" in report.text


def test_dry_run_prints_everything_and_writes_nothing(tmp_path, capsys) -> None:
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    inbox = videos / "inbox"
    plain = write_clip(inbox, "WhatsApp Video 2026-10-02 at 12.47.45 PM.mp4", seed=1)
    twin = write_clip(inbox, "WhatsApp Video 2026-10-02 at 12.47.45 PM(1).mp4", seed=2)
    jpeg = inbox / "WhatsApp Image 2026-10-02 at 5.00.00 PM.jpeg"
    jpeg.write_bytes(b"\xff\xd8 jpg \xff\xd9")
    inbox_before = sorted(p.name for p in inbox.iterdir())

    code = ingest.main(
        ["--dry-run", "--data", str(data), "--videos", str(videos)],
        probe=no_probe,
        today="2026-10-02",
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "DRY RUN: nothing was written" in out
    assert "scan: 2 mp4 clip(s), 1 other" in out
    assert "left alone: WhatsApp Image 2026-10-02 at 5.00.00 PM.jpeg" in out
    assert "duplicate(s): 0" in out
    # The take2 rename is shown without being done ...
    assert "12.47.45 PM(1).mp4 -> WhatsApp Video 2026-10-02 at 12.47.45 PM take2.mp4" in out
    # ... and so is what would run.
    assert "would run pose_mediapipe, athlete, postprocess, phases, features, prelabel" in out
    assert "would append 2 row(s)" in out
    assert "view per clip: would classify 2 clip(s) by hold" in out
    assert "non-side clips: pending (dry run)" in out
    # Nothing, anywhere: no catalogue, no report, no moves, no inbox mkdir.
    assert not (data / "catalogue.csv").exists()
    assert not (data / "reports").exists()
    assert not (data / "features").exists()
    assert sorted(p.name for p in inbox.iterdir()) == inbox_before
    assert plain.is_file() and twin.is_file() and jpeg.is_file()
    assert list(videos.glob("*.mp4")) == []


# --------------------------------------------------------------------------- #
# Per-clip view classification
# --------------------------------------------------------------------------- #


def test_the_summary_classifies_views_and_lists_non_side_clips(
    tmp_path: pathlib.Path,
) -> None:
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    inbox = videos / "inbox"
    side_file = write_clip(inbox, "WhatsApp Video 2026-10-02 at 1.00.00 PM.mp4", seed=30)
    front_file = write_clip(inbox, "WhatsApp Video 2026-10-02 at 1.01.00 PM.mp4", seed=31)
    mixed_file = write_clip(inbox, "WhatsApp Video 2026-10-02 at 1.02.00 PM.mp4", seed=32)
    side_id = catalogue_module.file_clip_id(side_file)
    front_id = catalogue_module.file_clip_id(front_file)
    mixed_id = catalogue_module.file_clip_id(mixed_file)
    # side: (4 + 6) / 2 / 200 = 0.025, under SIDE_MAX.
    write_view_clip(data, side_id, shoulders=[4.0] * 20, hips=[6.0] * 20)
    # front: (20 + 16) / 2 / 200 = 0.09, over NOT_SIDE_MIN.
    write_view_clip(data, front_id, shoulders=[20.0] * 20, hips=[16.0] * 20)
    # mixed: one side hold and one not-side hold -> the clip is not_side.
    write_view_clip(
        data,
        mixed_id,
        shoulders=[4.0] * 20 + [20.0] * 20,
        hips=[6.0] * 20 + [16.0] * 20,
        hold_ids=[0] * 20 + [1] * 20,
    )

    report = run(data, videos, steps=recorder([]), today="2026-10-02")

    assert report.ok, report.failures
    by_id = {item.clip_id: item for item in report.clip_views}
    assert by_id[side_id].view == "side"
    assert (by_id[side_id].side, by_id[side_id].not_side, by_id[side_id].unsure) == (1, 0, 0)
    assert by_id[front_id].view == "not_side"
    assert (by_id[front_id].side, by_id[front_id].not_side, by_id[front_id].unsure) == (0, 1, 0)
    assert by_id[mixed_id].view == "not_side"
    assert (by_id[mixed_id].side, by_id[mixed_id].not_side, by_id[mixed_id].unsure) == (1, 1, 0)

    assert f"{side_id}  {side_file.name}  side=1 not_side=0 unsure=0 -> side" in report.text
    assert f"{front_id}  {front_file.name}  side=0 not_side=1 unsure=0 -> not_side" in report.text
    assert f"{mixed_id}  {mixed_file.name}  side=1 not_side=1 unsure=0 -> not_side" in report.text

    non_side_section = report.text.split("  non-side clips:", 1)[1].split(
        "  trainer present:", 1
    )[0]
    assert "non-side clips: 2" in report.text
    assert f"{front_id}  {front_file.name}  not_side" in non_side_section
    assert f"{mixed_id}  {mixed_file.name}  not_side" in non_side_section
    assert side_id not in non_side_section

    sidecar = view.clip_views_path(data)
    assert sidecar.is_file()
    with sidecar.open(encoding="utf-8", newline="") as handle:
        rows = {row["clip_id"]: row for row in csv.DictReader(handle)}
    assert rows[side_id]["view"] == "side"
    assert rows[front_id]["view"] == "not_side"
    assert rows[mixed_id]["view"] == "not_side"
    assert (rows[mixed_id]["side"], rows[mixed_id]["not_side"]) == ("1", "1")
    # The hand-annotated catalogue column stays untouched; the sidecar is the
    # only place the detected view is written.
    catalogue_rows = catalogue_module.read_rows(data / "catalogue.csv")
    assert all(row["camera_angle"] == "" for row in catalogue_rows)


def test_an_unsure_hold_is_listed_but_a_clip_without_holds_is_not(
    tmp_path: pathlib.Path,
) -> None:
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    inbox = videos / "inbox"
    gap_file = write_clip(inbox, "WhatsApp Video 2026-10-02 at 2.00.00 PM.mp4", seed=40)
    none_file = write_clip(inbox, "WhatsApp Video 2026-10-02 at 2.01.00 PM.mp4", seed=41)
    gap_id = catalogue_module.file_clip_id(gap_file)
    none_id = catalogue_module.file_clip_id(none_file)
    # (5.2 + 8.0) / 2 / 200 = 0.033: in the threshold gap -> unsure.
    write_view_clip(data, gap_id, shoulders=[5.2] * 20, hips=[8.0] * 20)
    # No hold frames at all -> unsure with zero counts, not a non-side clip.
    write_view_clip(data, none_id, shoulders=[4.0] * 20, hips=[6.0] * 20, hold_ids=[-1] * 20)

    report = run(data, videos, steps=recorder([]), today="2026-10-02")

    assert report.ok, report.failures
    assert f"{gap_id}  {gap_file.name}  side=0 not_side=0 unsure=1 -> unsure" in report.text
    assert f"{none_id}  {none_file.name}  side=0 not_side=0 unsure=0 -> unsure" in report.text
    non_side_section = report.text.split("  non-side clips:", 1)[1].split(
        "  trainer present:", 1
    )[0]
    assert "non-side clips: 1" in report.text
    assert f"{gap_id}  {gap_file.name}  unsure" in non_side_section
    assert none_id not in non_side_section


def test_clip_views_sidecar_keeps_other_clips_and_replaces_the_same_clip(
    tmp_path: pathlib.Path,
) -> None:
    path = view.clip_views_path(tmp_path / "data")
    view.update_clip_views(
        path,
        [{"clip_id": "old", "side": 2, "not_side": 0, "unsure": 0, "view": "side"}],
    )
    view.update_clip_views(
        path,
        [
            {"clip_id": "old", "side": 0, "not_side": 1, "unsure": 0, "view": "not_side"},
            {"clip_id": "new", "side": 0, "not_side": 0, "unsure": 1, "view": "unsure"},
        ],
    )

    table = pd.read_csv(path)
    rows = {row["clip_id"]: row for row in table.to_dict("records")}
    assert list(table.columns) == list(view.CLIP_VIEW_COLUMNS)
    assert rows["old"]["view"] == "not_side"
    assert rows["old"]["not_side"] == 1
    assert rows["new"]["view"] == "unsure"
    assert list(table["clip_id"]) == ["new", "old"]


# --------------------------------------------------------------------------- #
# One report per RUN: the <date>_<HHMMSS> names (#90)
# --------------------------------------------------------------------------- #


def test_two_runs_on_one_day_keep_separate_reports_and_tasks_files(tmp_path, capsys) -> None:
    """#90: a morning run and an evening run the same day never overwrite."""
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    inbox = videos / "inbox"
    clip_a = write_clip(inbox, "WhatsApp Video 2026-10-04 at 9.00.00 AM.mp4", seed=20)
    hold_a = catalogue_module.file_clip_id(clip_a)
    write_hold_summary(
        data / "features" / "mediapipe" / "hold_summary.csv",
        [{**LINE_HOLD, "clip_id": hold_a}],
    )

    code = ingest.main(
        ["--data", str(data), "--videos", str(videos)],
        probe=fake_probe,
        step_overrides=stub_model_steps(),
        today="2026-10-04",
        now=dt.datetime(2026, 10, 4, 10, 15, 0),
    )
    assert code == 0
    first_out = capsys.readouterr().out
    first_report = data / "reports" / "ingest" / "2026-10-04_101500.txt"
    first_tasks = data / "reports" / "ingest" / "2026-10-04_101500_hold_shapes_tasks.json"
    assert first_report.is_file()
    assert first_tasks.is_file()
    first_report_text = first_report.read_text(encoding="utf-8")
    first_tasks_text = first_tasks.read_text(encoding="utf-8")

    # The second run of the day: another clip, another batch of holds.
    clip_b = write_clip(inbox, "WhatsApp Video 2026-10-04 at 5.00.00 PM.mp4", seed=21)
    hold_b = catalogue_module.file_clip_id(clip_b)
    write_hold_summary(
        data / "features" / "mediapipe" / "hold_summary.csv",
        [{**LINE_HOLD, "clip_id": hold_a}, {**TUCK_HOLD, "clip_id": hold_b}],
    )

    code = ingest.main(
        ["--data", str(data), "--videos", str(videos)],
        probe=fake_probe,
        step_overrides=stub_model_steps(),
        today="2026-10-04",
        now=dt.datetime(2026, 10, 4, 17, 30, 0),
    )
    assert code == 0
    second_out = capsys.readouterr().out
    second_report = data / "reports" / "ingest" / "2026-10-04_173000.txt"
    second_tasks = data / "reports" / "ingest" / "2026-10-04_173000_hold_shapes_tasks.json"

    # Both runs' files exist side by side, and the first is exactly as run 1
    # left it — the second run overwrote nothing.
    assert second_report.is_file()
    assert second_tasks.is_file()
    assert first_report.read_text(encoding="utf-8") == first_report_text
    assert first_tasks.read_text(encoding="utf-8") == first_tasks_text
    assert json.loads(first_tasks_text) != json.loads(second_tasks.read_text(encoding="utf-8"))
    # Each tasks file holds only its own run's hold.
    assert [task["data"]["clip_id"] for task in json.loads(first_tasks_text)] == [hold_a]
    second_task_list = json.loads(second_tasks.read_text(encoding="utf-8"))
    assert [task["data"]["clip_id"] for task in second_task_list] == [hold_b]
    # The summary of each run printed the actual paths it used.
    assert str(first_report) in first_out
    assert str(first_tasks) in first_out
    assert str(second_report) in second_out
    assert str(second_tasks) in second_out


def test_report_paths_add_the_smallest_free_number_when_even_the_stamp_is_taken(
    tmp_path: pathlib.Path,
) -> None:
    """Same-second runs share the stamp: the fallback is _2, then _3 …"""
    reports = tmp_path / "reports"
    reports.mkdir()
    moment = dt.datetime(2026, 10, 4, 10, 15, 0)

    first = ingest._report_paths(reports, "2026-10-04", moment)
    for path in first:
        path.write_text("x\n", encoding="utf-8")
    second = ingest._report_paths(reports, "2026-10-04", moment)
    for path in second:
        path.write_text("y\n", encoding="utf-8")
    third = ingest._report_paths(reports, "2026-10-04", moment)

    assert [path.name for path in first] == [
        "2026-10-04_101500.txt",
        "2026-10-04_101500_hold_shapes_tasks.json",
        "2026-10-04_101500_keypoint_tasks.json",
    ]
    # All three files of one run share the one tag, so a run stays findable.
    assert [path.name for path in second] == [
        "2026-10-04_101500_2.txt",
        "2026-10-04_101500_2_hold_shapes_tasks.json",
        "2026-10-04_101500_2_keypoint_tasks.json",
    ]
    assert third[0].name == "2026-10-04_101500_3.txt"
    # Nothing written so far was touched.
    assert first[0].read_text(encoding="utf-8") == "x\n"
    assert second[0].read_text(encoding="utf-8") == "y\n"


# --------------------------------------------------------------------------- #
# Step order and per-clip failure isolation
# --------------------------------------------------------------------------- #


def test_pipeline_runs_every_step_in_order() -> None:
    calls: list[tuple[str, list[str]]] = []
    report = ingest.run_pipeline(["a", "b"], recorder(calls), progress=quiet)

    assert [step for step, _ in calls] == list(ingest.STEPS)
    for _step, clips in calls:
        assert clips == ["a", "b"]
    assert report.done == ["a", "b"]
    assert report.failures == {}


def test_a_clip_failing_a_step_drops_out_and_the_others_continue() -> None:
    calls: list[tuple[str, list[str]]] = []
    runners = recorder(calls)

    def pose(clips: Sequence[str]) -> Mapping[str, str]:
        calls.append(("pose_mediapipe", list(clips)))
        return {"a": "boom"} if "a" in clips else {}

    runners["pose_mediapipe"] = pose
    report = ingest.run_pipeline(["a", "b"], runners, progress=quiet)

    assert report.failures == {"pose_mediapipe": {"a": "boom"}}
    assert report.done == ["b"]
    assert report.failed == {"a": "pose_mediapipe"}
    # 'a' ran its first step only; 'b' ran them all.
    after_pose = [step for step, _ in calls if step != "pose_mediapipe"]
    assert after_pose == ["athlete", "postprocess", "phases", "features", "prelabel"]
    for step, clips in calls:
        if step == "pose_mediapipe":
            assert clips == ["a", "b"]
        else:
            assert clips == ["b"]


def test_a_step_wrapper_records_an_exception_and_keeps_going() -> None:
    ran: list[str] = []

    def call(clip_id: str) -> None:
        ran.append(clip_id)
        if clip_id == "a":
            raise ValueError("undecodable")

    failed = ingest._per_clip(call)(["a", "b"])

    assert failed == {"a": "ValueError: undecodable"}
    assert ran == ["a", "b"]


def test_a_failed_step_is_reported_in_the_summary(tmp_path: pathlib.Path) -> None:
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    inbox = videos / "inbox"
    write_clip(inbox, "WhatsApp Video 2026-10-02 at 6.00.00 PM.mp4", seed=8)

    def failing_phases(clips: Sequence[str]) -> Mapping[str, str]:
        return {clip_id: "boom" for clip_id in clips}

    steps = {**stub_model_steps(), "phases": failing_phases}
    report = run(data, videos, steps=steps, today="2026-10-02")

    assert not report.ok
    clip_id = next(iter(report.placed))
    assert report.failures["phases"] == {clip_id: "boom"}
    assert "failures: 1 (per step)" in report.text
    assert f"phases: {clip_id}: boom" in report.text
    # The failure did not stop the file move or the catalogue.
    assert len(report.placed) == 1
    assert report.catalogue_added == 1


# --------------------------------------------------------------------------- #
# The review queue: holds per clip, queued tasks, reviewed holds
# --------------------------------------------------------------------------- #


def test_a_two_hold_clip_gives_two_queued_holds(tmp_path: pathlib.Path) -> None:
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    inbox = videos / "inbox"
    clip = write_clip(inbox, "WhatsApp Video 2026-10-02 at 7.00.00 PM.mp4", seed=10)
    clip_id = catalogue_module.file_clip_id(clip)
    write_hold_summary(
        data / "features" / "mediapipe" / "hold_summary.csv",
        [{**LINE_HOLD, "clip_id": clip_id}, {**TUCK_HOLD, "clip_id": clip_id}],
    )

    report = run(data, videos, today="2026-10-02")

    assert report.ok, report.failures
    assert report.queued == 2
    assert report.queued_per_shape == {"line": 1, "tuck": 1}
    assert report.holds_per_clip == {clip_id: 2}
    assert report.todo == 2
    assert report.import_file is not None and report.import_file.is_file()
    tasks = json.loads(report.import_file.read_text(encoding="utf-8"))
    assert len(tasks) == 2
    assert {task["data"]["hold_id"] for task in tasks} == {0, 1}
    # #87: the image URIs are the local-files form Label Studio can serve.
    for task in tasks:
        assert task["data"]["image"].startswith("/data/local-files/?d=label_frames_holds/")
    manifest = data / "label_frames_holds" / "manifest.csv"
    with manifest.open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 2
    assert "queued this run: 2 hold(s) per predicted shape: line=1 tuck=1" in report.text
    assert "review: 2 new hold(s) to label — import file:" in report.text


def test_reviewed_holds_are_not_re_queued(tmp_path: pathlib.Path) -> None:
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    inbox = videos / "inbox"
    clip = write_clip(inbox, "WhatsApp Video 2026-10-02 at 8.00.00 PM.mp4", seed=11)
    clip_id = catalogue_module.file_clip_id(clip)
    write_hold_summary(
        data / "features" / "mediapipe" / "hold_summary.csv",
        [{**LINE_HOLD, "clip_id": clip_id}, {**TUCK_HOLD, "clip_id": clip_id}],
    )
    write_labels(
        data / "labels" / "hold_shapes.csv",
        [{"clip_id": clip_id, "hold_id": 0, "shape": "line"}],
    )

    report = run(data, videos, today="2026-10-02")

    # Hold 0 was reviewed: only hold 1 is queued, and the to-do agrees.
    assert report.queued == 1
    assert report.todo == 1
    tasks = json.loads(report.import_file.read_text(encoding="utf-8"))
    assert [task["data"]["hold_id"] for task in tasks] == [1]
    with (data / "label_frames_holds" / "manifest.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert [row["hold_id"] for row in rows] == ["1"]
    assert "queued this run: 1 hold(s)" in report.text
    assert "review: 1 new hold(s) to label" in report.text


def test_the_summary_reports_the_trainer_and_the_clips_without_holds(
    tmp_path: pathlib.Path,
) -> None:
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    inbox = videos / "inbox"
    first = write_clip(inbox, "WhatsApp Video 2026-10-02 at 9.00.00 AM.mp4", seed=12)
    second = write_clip(inbox, "WhatsApp Video 2026-10-02 at 9.00.01 AM.mp4", seed=13)
    with_id_first = catalogue_module.file_clip_id(first)
    with_id_second = catalogue_module.file_clip_id(second)
    # Only the first clip has a hold; the second's sidecar says a trainer was in.
    write_hold_summary(
        data / "features" / "mediapipe" / "hold_summary.csv",
        [{**LINE_HOLD, "clip_id": with_id_first}],
    )
    athlete_dir = data / "keypoints" / athlete.output_dirname(features.DEFAULT_SOURCE) / "best"
    athlete_dir.mkdir(parents=True, exist_ok=True)
    (athlete_dir / f"{with_id_first}.json").write_text(
        json.dumps({"frames_by_people": {"1": 20}, "contact_frames": 0}), encoding="utf-8"
    )
    (athlete_dir / f"{with_id_second}.json").write_text(
        json.dumps({"frames_by_people": {"2": 10}, "contact_frames": 0}), encoding="utf-8"
    )

    report = run(data, videos, today="2026-10-02")

    assert report.trainer_present == [with_id_second]
    assert report.no_hold == [with_id_second]
    assert f"trainer present: {with_id_second}" in report.text
    assert f"no hold: {with_id_second}" in report.text


# --------------------------------------------------------------------------- #
# The catalogue is appended to, never rewritten
# --------------------------------------------------------------------------- #


def test_the_catalogue_keeps_every_existing_byte(tmp_path: pathlib.Path) -> None:
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    inbox = videos / "inbox"
    catalogue_path = data / "catalogue.csv"
    old = catalogue_module.normalise_row(
        {
            "clip_id": "0123456789ab",
            "filename": "WhatsApp Video 2026-09-01 at 10.00.00 AM.mp4",
            "session_date": "2026-09-01",
            "recorded_at": "2026-09-01T10:00:00",
            "duration_s": "6.667",
        }
    )
    old["skill"] = "line"
    old["notes"] = 'typed by hand, with a comma, and "quotes"'
    old["good_clip"] = "1"
    catalogue_module.write_rows([old], catalogue_path)
    before = catalogue_path.read_bytes()
    new_file = write_clip(inbox, "WhatsApp Video 2026-10-02 at 10.00.00 AM.mp4", seed=14)
    new_file_id = catalogue_module.file_clip_id(new_file)

    report = run(data, videos, today="2026-10-02")

    after = catalogue_path.read_bytes()
    # Byte-for-byte: the old file is a prefix of the new one, one row appended.
    assert after.startswith(before)
    assert len(after.decode("utf-8").splitlines()) == 3
    rows = catalogue_module.read_rows(catalogue_path)
    assert len(rows) == 2
    assert rows[0] == old, "the hand-annotated row must not shift by a byte"
    appended = rows[1]
    assert appended["clip_id"] == new_file_id
    assert appended["filename"] == new_file.name
    for column in catalogue_module.ANNOTATION_COLUMNS:
        assert appended[column] == ""
    assert report.catalogue_added == 1


def test_update_hold_summary_keeps_the_other_clips_rows(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "hold_summary.csv"
    columns = list(features.HOLD_SUMMARY_COLUMNS)
    existing = pd.DataFrame(
        [
            {"clip_id": "oldclip00001", "source": "mediapipe", "hold_id": 0},
            {"clip_id": "oldclip00001", "source": "mediapipe", "hold_id": 1},
            {"clip_id": "oldclip00002", "source": "mediapipe", "hold_id": 0},
        ],
        columns=columns,
    )
    existing.to_csv(path, index=False)
    fresh = pd.DataFrame(
        [{"clip_id": "newclip00001", "source": "mediapipe", "hold_id": 0}],
        columns=columns,
    )

    ingest.update_hold_summary(path, fresh)

    back = pd.read_csv(path)
    counts = Counter(back["clip_id"].astype(str))
    assert counts == {"oldclip00001": 2, "oldclip00002": 1, "newclip00001": 1}


# --------------------------------------------------------------------------- #
# Label Studio: only with --label-studio, and only over the API
# --------------------------------------------------------------------------- #

#: Label Studio 1.23's login page: the hidden token the POST must echo back.
LOGIN_PAGE = (
    b'<html><body><form method="post" action="/user/login/">'
    b'<input type="hidden" name="csrfmiddlewaretoken" value="page-csrf">'
    b"</form></body></html>"
)
#: The same page WITHOUT the hidden input: the csrftoken cookie is the fallback.
PLAIN_LOGIN_PAGE = b"<html><body><form>login</form></body></html>"


class FakeLabelStudio:
    """The whole HTTP conversation, recorded; answers like Label Studio does.

    ``existing`` is what the project already holds, so the dedupe of #89 has
    something to skip. The GET of the login page hands out the ``csrftoken``
    and an ANONYMOUS ``sessionid`` (the live server does exactly that); a
    successful login then answers the POST with a **302** that sets a NEW
    ``sessionid``. With ``login_sets_session=False`` the POST answers 200 —
    the login form re-rendered, the way refused credentials do (and, before
    the fix, the 404 on ``/user-login/`` did). With
    ``login_keeps_anonymous_session=True`` it answers 302 but leaves the
    anonymous sessionid in place: still a failed login.
    """

    def __init__(
        self,
        existing: Sequence[tuple[str, int]] = (),
        *,
        login_sets_session: bool = True,
        login_keeps_anonymous_session: bool = False,
        login_page: bytes = LOGIN_PAGE,
    ) -> None:
        self.calls: list[tuple[str, str, bytes | None, dict[str, str]]] = []
        #: Every answer, as ``(status, response headers)`` — the login tests
        #: need to see which ``Set-Cookie`` came from which response.
        self.responses: list[tuple[int, list[tuple[str, str]]]] = []
        self.existing = list(existing)
        self.login_sets_session = login_sets_session
        self.login_keeps_anonymous_session = login_keeps_anonymous_session
        self.login_page = login_page
        #: The tasks that reached ``POST …/import``.
        self.imported: list[dict[str, Any]] = []

    def __call__(
        self,
        method: str,
        url: str,
        body: bytes | None,
        headers: Mapping[str, str],
    ) -> tuple[int, list[tuple[str, str]], bytes]:
        status, response_headers, payload = self._answer(method, url, body, headers)
        self.responses.append((status, response_headers))
        return status, response_headers, payload

    def _answer(
        self,
        method: str,
        url: str,
        body: bytes | None,
        headers: Mapping[str, str],
    ) -> tuple[int, list[tuple[str, str]], bytes]:
        self.calls.append((method, url, body, dict(headers)))
        if url.endswith("/user/login/") and method == "GET":
            return (
                200,
                [
                    ("Set-Cookie", "csrftoken=tok123; Path=/"),
                    ("Set-Cookie", "sessionid=anon000; Path=/"),
                ],
                self.login_page,
            )
        if url.endswith("/user/login/") and method == "POST":
            if not self.login_sets_session:
                # 200, not a redirect: the login form re-rendered, refused.
                return 200, [], self.login_page
            if self.login_keeps_anonymous_session:
                # 302 that sets no NEW sessionid: still the anonymous session.
                return (
                    302,
                    [
                        ("Location", "/"),
                        ("Set-Cookie", "csrftoken=tok123; Path=/"),
                    ],
                    b"",
                )
            # The real answer: a 302 carrying the logged-in sessionid.
            return (
                302,
                [
                    ("Location", "/"),
                    ("Set-Cookie", "sessionid=sess42; Path=/; HttpOnly"),
                    ("Set-Cookie", "csrftoken=tok123; Path=/"),
                ],
                b"",
            )
        if "/api/projects?" in url:
            payload = json.dumps({"projects": [{"id": 3, "title": ingest.PROJECT_TITLE}]}).encode()
            return 200, [], payload
        if url.split("?")[0].endswith("/api/tasks"):
            return 200, [], json.dumps(self._tasks_page(url)).encode()
        if url.endswith("/import"):
            self.imported.extend(json.loads(body or b"[]"))
            return 201, [], b'{"tasks_imported": 2}'
        raise AssertionError(f"unexpected request: {method} {url}")

    def _tasks_page(self, url: str) -> dict[str, Any]:
        """The requested page of the tasks the project already holds."""
        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        page = int(query.get("page", ["1"])[0])
        page_size = int(query.get("page_size", ["100"])[0])
        tasks = [
            {"id": index + 1, "project": 3, "data": {"clip_id": clip_id, "hold_id": hold_id}}
            for index, (clip_id, hold_id) in enumerate(self.existing)
        ]
        start = (page - 1) * page_size
        return {"tasks": tasks[start : start + page_size], "total": len(tasks)}


def two_hold_workspace(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """A data/videos pair whose one clip has two holds waiting to be queued."""
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    clip = write_clip(videos / "inbox", "WhatsApp Video 2026-10-02 at 11.00.00 AM.mp4", seed=15)
    clip_id = catalogue_module.file_clip_id(clip)
    write_hold_summary(
        data / "features" / "mediapipe" / "hold_summary.csv",
        [{**LINE_HOLD, "clip_id": clip_id}, {**TUCK_HOLD, "clip_id": clip_id}],
    )
    return data, videos


def test_the_label_studio_api_is_only_used_with_the_flag(tmp_path: pathlib.Path) -> None:
    # Without the flag: no HTTP at all, the import JSON is written instead.
    data_a, videos_a = two_hold_workspace(tmp_path / "a")
    http_a = FakeLabelStudio()
    without_flag = run(data_a, videos_a, label_studio=False, http=http_a, today="2026-10-02")

    assert http_a.calls == []
    assert without_flag.import_file is not None and without_flag.import_file.is_file()
    assert "import file:" in without_flag.text

    # With the flag: session login, project lookup by title, then the import.
    data_b, videos_b = two_hold_workspace(tmp_path / "b")
    credentials = tmp_path / "label-studio.env"
    credentials.write_text(
        "LS_USER=tester@example.com\nLS_PASSWORD=sekret-please\n", encoding="utf-8"
    )
    http_b = FakeLabelStudio()
    with_flag = run(
        data_b,
        videos_b,
        label_studio=True,
        http=http_b,
        env_path=credentials,
        today="2026-10-02",
    )

    assert with_flag.ok, with_flag.failures
    methods = [method for method, _url, _body, _headers in http_b.calls]
    urls = [url for _method, url, _body, _headers in http_b.calls]
    assert methods == ["GET", "POST", "GET", "GET", "POST"]
    # The login posts to the login form's URL (#89), never to /user-login/ —
    # that URL does not exist in Label Studio 1.23 and answered HTTP 404.
    assert urls[0] == f"{ingest.DEFAULT_LS_URL}/user/login/"
    assert urls[1] == f"{ingest.DEFAULT_LS_URL}/user/login/"
    assert all(not url.endswith("/user-login/") for url in urls)
    assert urls[2] == f"{ingest.DEFAULT_LS_URL}/api/projects?page_size=100"
    assert urls[3] == f"{ingest.DEFAULT_LS_URL}/api/tasks?project=3&page=1&page_size=100"
    assert urls[4] == f"{ingest.DEFAULT_LS_URL}/api/projects/3/import"
    # The login POST carries the form fields and the Referer it asks for …
    form = urllib.parse.parse_qs(http_b.calls[1][2].decode())
    assert set(form) == {"csrfmiddlewaretoken", "email", "password"}
    assert form["csrfmiddlewaretoken"] == ["page-csrf"]
    assert form["email"] == ["tester@example.com"]
    assert http_b.calls[1][3]["Referer"] == f"{ingest.DEFAULT_LS_URL}/user/login/"
    # … and the API calls after it carry the CSRF token and the base Referer.
    for index in (2, 3, 4):
        assert http_b.calls[index][3]["X-CSRFToken"] == "tok123"
        assert http_b.calls[index][3]["Referer"] == ingest.DEFAULT_LS_URL
    # The imported payload is exactly the two new tasks …
    body = http_b.calls[4][2]
    assert body is not None and len(json.loads(body)) == 2
    assert len(http_b.imported) == 2
    # ... carrying the session and the CSRF token, as the API requires.
    import_headers = http_b.calls[4][3]
    assert "sessionid=sess42" in import_headers["Cookie"]
    assert "anon000" not in import_headers["Cookie"], "the anonymous session never reaches the API"
    assert import_headers["X-CSRFToken"] == "tok123"
    assert import_headers["Content-Type"] == "application/json"
    # The credentials never reach the summary.
    assert "sekret-please" not in with_flag.text
    assert "tester@example.com" not in with_flag.text
    assert (
        "0 already present, 2 imported into 'handstand-hold-shapes' (project 3)" in with_flag.text
    )
    assert with_flag.import_file is None, "with the flag the tasks go to the API"


def test_login_posts_the_csrf_email_password_form_to_user_login() -> None:
    """#89's bug: the login POST went to /user-login/ (404), not /user/login/."""
    http = FakeLabelStudio()
    client = ingest.LabelStudioClient(ingest.DEFAULT_LS_URL, http=http)

    client.login("tester@example.com", "sekret-please")

    asked = [(method, url) for method, url, _body, _headers in http.calls]
    assert asked == [
        ("GET", f"{ingest.DEFAULT_LS_URL}/user/login/"),
        ("POST", f"{ingest.DEFAULT_LS_URL}/user/login/"),
    ]
    _method, url, body, headers = http.calls[1]
    assert body is not None
    form = urllib.parse.parse_qs(body.decode())
    assert set(form) == {"csrfmiddlewaretoken", "email", "password"}
    assert form["csrfmiddlewaretoken"] == ["page-csrf"], "the hidden input of the page"
    assert form["email"] == ["tester@example.com"]
    assert form["password"] == ["sekret-please"]
    assert headers["Content-Type"] == "application/x-www-form-urlencoded"
    assert headers["Referer"] == f"{ingest.DEFAULT_LS_URL}/user/login/"
    assert client.cookies["sessionid"] == "sess42"


def test_login_falls_back_to_the_csrftoken_cookie() -> None:
    """The token can come from the cookie when the page has no hidden input."""
    http = FakeLabelStudio(login_page=PLAIN_LOGIN_PAGE)
    client = ingest.LabelStudioClient(ingest.DEFAULT_LS_URL, http=http)

    client.login("tester@example.com", "sekret-please")

    _method, url, body, _headers = http.calls[1]
    assert url.endswith("/user/login/")
    assert body is not None
    form = urllib.parse.parse_qs(body.decode())
    assert form["csrfmiddlewaretoken"] == ["tok123"], "the csrftoken cookie"
    assert client.cookies["sessionid"] == "sess42"


def test_the_api_calls_send_the_sessionid_the_302_set() -> None:
    """#89's live failure: the login POST must answer a 302 with a NEW session.

    The GET already handed out an ANONYMOUS sessionid; the 302 of a successful
    login overwrites it, and every later API call must send that new one —
    sending the anonymous cookie is what answered 401 on the real server.
    """
    http = FakeLabelStudio()
    client = ingest.LabelStudioClient(ingest.DEFAULT_LS_URL, http=http)

    client.login("tester@example.com", "sekret-please")

    # The GET set the anonymous sessionid …
    get_status, get_headers = http.responses[0]
    assert get_status == 200
    assert ("Set-Cookie", "sessionid=anon000; Path=/") in get_headers
    # … and the POST answered 302 with a DIFFERENT, logged-in one.
    post_status, post_headers = http.responses[1]
    assert post_status == 302
    assert ("Set-Cookie", "sessionid=sess42; Path=/; HttpOnly") in post_headers
    assert client.cookies["sessionid"] == "sess42", "the NEW sessionid off the 302"

    client.find_project_id(ingest.PROJECT_TITLE)
    cookie = http.calls[-1][3]["Cookie"]
    assert "sessionid=sess42" in cookie, "the API call must send the logged-in session"
    assert "anon000" not in cookie, "…never the anonymous session the GET set"


class FakeStorageHttp:
    """``/api/storages/localfiles`` only: list on GET, create on POST."""

    def __init__(self, storages: Sequence[Mapping[str, Any]] = ()) -> None:
        self.storages = [dict(storage) for storage in storages]
        self.calls: list[tuple[str, str, bytes | None, dict[str, str]]] = []

    def __call__(
        self,
        method: str,
        url: str,
        body: bytes | None,
        headers: Mapping[str, str],
    ) -> tuple[int, list[tuple[str, str]], bytes]:
        self.calls.append((method, url, body, dict(headers)))
        if method == "GET" and url.split("?")[0].endswith("/api/storages/localfiles"):
            payload = {"count": len(self.storages), "results": self.storages}
            return 200, [], json.dumps(payload).encode()
        if method == "POST" and url.endswith("/api/storages/localfiles"):
            storage = json.loads(body or b"{}")
            storage["id"] = 9
            self.storages.append(storage)
            return 201, [], json.dumps(storage).encode()
        raise AssertionError(f"unexpected request: {method} {url}")


def test_ensure_local_storage_posts_the_hold_shape_settings_when_missing(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "data" / "label_frames_segments"
    http = FakeStorageHttp()
    client = ingest.LabelStudioClient(ingest.DEFAULT_LS_URL, http=http)
    client.cookies["csrftoken"] = "tok123"

    storage_id = client.ensure_local_storage(7, path, "handstand-segment-shapes frames")

    assert storage_id == 9
    assert [(method, url) for method, url, _body, _headers in http.calls] == [
        ("GET", f"{ingest.DEFAULT_LS_URL}/api/storages/localfiles?project=7"),
        ("POST", f"{ingest.DEFAULT_LS_URL}/api/storages/localfiles"),
    ]
    body = json.loads(http.calls[1][2] or b"{}")
    assert body == {
        "project": 7,
        "path": str(path.resolve()),
        "title": "handstand-segment-shapes frames",
        "regex_filter": r".*\.jpg",
        "use_blob_urls": True,
        "recursive_scan": False,
    }
    assert http.calls[1][3]["Content-Type"] == "application/json"
    assert all("/sync" not in url for _method, url, _body, _headers in http.calls), (
        "a sync would import every image as an extra, empty task"
    )


def test_ensure_local_storage_reuses_a_storage_with_the_same_path(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "data" / "label_frames_segments"
    http = FakeStorageHttp(
        [{"id": 4, "project": 7, "path": str(path.resolve()), "title": "frames"}]
    )
    client = ingest.LabelStudioClient(ingest.DEFAULT_LS_URL, http=http)
    client.cookies["csrftoken"] = "tok123"

    storage_id = client.ensure_local_storage(7, path, "handstand-segment-shapes frames")

    assert storage_id == 4
    assert [method for method, _url, _body, _headers in http.calls] == ["GET"]
    assert len(http.storages) == 1, "nothing was created"
    assert all("/sync" not in url for _method, url, _body, _headers in http.calls)


def test_a_302_that_keeps_the_anonymous_session_is_a_failed_login() -> None:
    """A redirect that sets no NEW sessionid did not log anyone in."""
    http = FakeLabelStudio(login_keeps_anonymous_session=True)
    client = ingest.LabelStudioClient(ingest.DEFAULT_LS_URL, http=http)

    with pytest.raises(ingest.LabelStudioError) as error:
        client.login("tester@example.com", "sekret-please")

    message = str(error.value)
    assert "login failed" in message
    assert "sessionid" in message
    assert "LS_PASSWORD" in message
    assert "sekret-please" not in message


def test_a_login_without_a_session_cookie_is_a_clear_error() -> None:
    """POST answering 200 (form re-rendered): a failed login, never the password."""
    http = FakeLabelStudio(login_sets_session=False)
    client = ingest.LabelStudioClient(ingest.DEFAULT_LS_URL, http=http)

    with pytest.raises(ingest.LabelStudioError) as error:
        client.login("tester@example.com", "sekret-please")

    message = str(error.value)
    assert "login failed" in message
    assert "HTTP 200" in message, "a 200 is not the 302 a successful login sends"
    assert "sessionid" in message, "the error says exactly what is missing"
    assert "LS_PASSWORD" in message, "…and where to look"
    assert "sekret-please" not in message
    # It still asked the right URL — /user-login/ would only give a 404.
    assert http.calls[1][1] == f"{ingest.DEFAULT_LS_URL}/user/login/"


def test_urllib_http_does_not_follow_redirects() -> None:
    """#89's root cause: the session cookie sits ON the 302, which must survive.

    Against a local ``http.server`` that answers ``/start`` with a 302 to
    ``/end``: the stdlib default follows it and keeps only the final
    response's headers (the 302's cookie is lost), while ``urllib_http``
    answers with the 302 itself and never asks for ``/end`` at all.
    """
    hits: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append(self.path)
            if self.path == "/start":
                self.send_response(302)
                self.send_header("Location", "/end")
                self.send_header("Set-Cookie", "sessionid=logged-in; Path=/")
                self.end_headers()
                self.wfile.write(b"redirecting")
            else:
                self.send_response(200)
                self.send_header("Set-Cookie", "sessionid=anonymous; Path=/")
                self.end_headers()
                self.wfile.write(b"the far page")

        def log_message(self, *args: Any) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/start"
    try:
        # The default helper follows the redirect: it lands on /end and only
        # sees THAT response's Set-Cookie — the logged-in one is gone.
        with urllib.request.urlopen(url, timeout=5) as response:
            assert response.status == 200
            assert response.read() == b"the far page"
            assert response.headers.get_all("Set-Cookie") == ["sessionid=anonymous; Path=/"]
        assert hits == ["/start", "/end"], "the default really does follow it"

        hits.clear()
        status, headers, payload = ingest.urllib_http("GET", url, None, {})
    finally:
        server.shutdown()
        server.server_close()

    assert status == 302, "the 302 is the answer, not the page it points at"
    assert payload == b"redirecting"
    assert hits == ["/start"], "the redirect target was never requested"
    cookies = [value for name, value in headers if name.lower() == "set-cookie"]
    assert any("sessionid=logged-in" in cookie for cookie in cookies)
    assert any(name.lower() == "location" for name, _value in headers)


def test_the_default_helper_is_built_on_a_no_redirect_opener() -> None:
    """The opener behind ``urllib_http`` carries a redirect handler that says no."""
    handler = ingest._NoRedirectHandler()
    assert handler.redirect_request(None, None, 302, "Found", {}, "/elsewhere") is None
    assert any(
        isinstance(installed, ingest._NoRedirectHandler)
        for installed in ingest._NO_REDIRECT_OPENER.handlers
    )


def test_a_failed_login_is_reported_in_the_summary_without_the_password(
    tmp_path: pathlib.Path,
) -> None:
    data, videos = two_hold_workspace(tmp_path)
    credentials = tmp_path / "label-studio.env"
    credentials.write_text(
        "LS_USER=tester@example.com\nLS_PASSWORD=sekret-please\n", encoding="utf-8"
    )
    http = FakeLabelStudio(login_sets_session=False)

    report = run(
        data, videos, label_studio=True, http=http, env_path=credentials, today="2026-10-02"
    )

    assert not report.ok
    assert "login failed" in report.failures["label_studio"]["-"]
    assert "sekret-please" not in report.text
    assert "tester@example.com" not in report.text
    # A failed import must not lose the tasks: the fallback file is written.
    assert report.import_file is not None and report.import_file.is_file()
    assert len(json.loads(report.import_file.read_text(encoding="utf-8"))) == 2


def test_holds_already_in_the_project_are_not_imported_again(
    tmp_path: pathlib.Path,
) -> None:
    """#89's dedupe: a hold the project already has is skipped, not re-added."""
    data, videos = two_hold_workspace(tmp_path)
    clip_id = catalogue_module.file_clip_id(next((videos / "inbox").iterdir()))
    credentials = tmp_path / "label-studio.env"
    credentials.write_text(
        "LS_USER=tester@example.com\nLS_PASSWORD=sekret-please\n", encoding="utf-8"
    )
    http = FakeLabelStudio(existing=[(clip_id, 0)])  # the line hold is in already

    report = run(
        data, videos, label_studio=True, http=http, env_path=credentials, today="2026-10-02"
    )

    assert report.ok, report.failures
    assert "1 already present, 1 imported into 'handstand-hold-shapes' (project 3)" in report.text
    # The project was asked what it holds before anything was POSTed …
    asked = [url for _method, url, _body, _headers in http.calls]
    assert asked[3].split("?")[0].endswith("/api/tasks")
    assert asked[3] == f"{ingest.DEFAULT_LS_URL}/api/tasks?project=3&page=1&page_size=100"
    # … and only the OTHER hold crossed the wire.
    assert len(http.imported) == 1
    assert http.imported[0]["data"]["clip_id"] == clip_id
    assert http.imported[0]["data"]["hold_id"] == 1


def test_import_only_reports_present_and_imported(tmp_path, capsys) -> None:
    """``--import-only``: the recovery for a failed import (#89), deduplicated."""
    data, videos = two_hold_workspace(tmp_path)
    clip_id = catalogue_module.file_clip_id(next((videos / "inbox").iterdir()))
    first = run(data, videos, today="2026-10-02")  # no --label-studio: writes the file
    tasks_file = first.import_file
    assert tasks_file is not None
    assert len(json.loads(tasks_file.read_text(encoding="utf-8"))) == 2
    credentials = tmp_path / "label-studio.env"
    credentials.write_text(
        "LS_USER=tester@example.com\nLS_PASSWORD=sekret-please\n", encoding="utf-8"
    )

    # Everything is in the project already (the lead imported the file by hand).
    already = FakeLabelStudio(existing=[(clip_id, 0), (clip_id, 1)])
    code = ingest.main(["--import-only", str(tasks_file)], http=already, env_path=credentials)

    assert code == 0
    out = capsys.readouterr().out
    assert "2 already present, 0 imported" in out
    assert "sekret-please" not in out
    assert already.imported == [], "nothing may be POSTed when everything is present"
    assert not any(url.endswith("/import") for _m, url, _b, _h in already.calls)
    # It only touches Label Studio: no report, no catalogue, no pipeline.
    assert not list((data / "reports" / "ingest").glob("*.txt"))

    # A project without those tasks gets them (with --label-studio, as documented).
    fresh = FakeLabelStudio()
    code = ingest.main(
        ["--import-only", str(tasks_file), "--label-studio"],
        http=fresh,
        env_path=credentials,
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "0 already present, 2 imported" in out
    assert len(fresh.imported) == 2


def test_import_only_of_a_missing_file_is_an_error(tmp_path, capsys) -> None:
    missing = tmp_path / "never-written.json"
    code = ingest.main(["--import-only", str(missing)])
    assert code == 1
    err = capsys.readouterr().err
    assert str(missing) in err
    assert "LS_PASSWORD" not in err


# --------------------------------------------------------------------------- #
# --sample-frames: the frame picker
# --------------------------------------------------------------------------- #


def test_pick_evenly_spreads_the_picks_over_the_clip() -> None:
    frames = [candidate(index) for index in range(10)]
    assert [frame.frame_idx for frame in ingest.pick_evenly(frames, 4)] == [0, 3, 6, 9]
    assert [frame.frame_idx for frame in ingest.pick_evenly(frames, 1)] == [5]
    # Fewer candidates than asked for: take them all, in frame order.
    shuffled = [candidate(index) for index in (7, 2, 5)]
    assert [frame.frame_idx for frame in ingest.pick_evenly(shuffled, 9)] == [2, 5, 7]
    assert ingest.pick_evenly(frames, 0) == []
    assert ingest.pick_evenly([], 5) == []


def test_sample_frames_reports_clips_without_keypoints(tmp_path: pathlib.Path) -> None:
    """The sampler cannot work before the keypoints exist: reported, not raised."""
    data = tmp_path / "data"
    videos = tmp_path / "videos"
    clip = write_clip(videos / "inbox", "WhatsApp Video 2026-10-02 at 12.00.00 PM.mp4", seed=16)
    clip_id = catalogue_module.file_clip_id(clip)
    write_hold_summary(
        data / "features" / "mediapipe" / "hold_summary.csv",
        [{**LINE_HOLD, "clip_id": clip_id}],
    )

    report = run(data, videos, sample_frames=2, today="2026-10-02")

    assert "no keypoints" in report.failures["sample_frames"][clip_id]
    assert not report.ok
    assert "sampled frames: 0 of 2/clip requested" in report.text
    assert not (data / "label_frames").exists()


# --------------------------------------------------------------------------- #
# Credentials
# --------------------------------------------------------------------------- #


def test_credentials_are_read_from_the_env_file(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "label-studio.env"
    path.write_text(
        '# where the API login lives\nLS_USER = someone\nLS_PASSWORD="p4ss"\n\n',
        encoding="utf-8",
    )
    assert ingest.read_ls_credentials(path) == ("someone", "p4ss")

    missing = tmp_path / "nope.env"
    with pytest.raises(ingest.LabelStudioError) as error:
        ingest.read_ls_credentials(missing)
    assert "LS_USER" in str(error.value)
    assert "LS_PASSWORD" in str(error.value)

    incomplete = tmp_path / "incomplete.env"
    incomplete.write_text("LS_USER=only-a-user\n", encoding="utf-8")
    with pytest.raises(ingest.LabelStudioError):
        ingest.read_ls_credentials(incomplete)
