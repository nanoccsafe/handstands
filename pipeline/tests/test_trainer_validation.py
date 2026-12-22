"""Tests for :mod:`handstand.trainer_validation`.

Synthetic catalogue and trainer-report rows only: the validation reads two CSVs,
so each test builds the handful of rows it is about.
"""

from __future__ import annotations

import csv
import pathlib
from collections.abc import Sequence

import pytest

from handstand import trainer_report as tr
from handstand import trainer_validation as tv

CATALOGUE_HEADER = [
    "clip_id",
    "filename",
    "duration_s",
    "camera_angle",
    "full_body",
    "skill",
    "outcome",
    "hold_s",
    "good_clip",
    "notes",
    "missing",
]

REPORT_HEADER = [
    "clip_id",
    "filename",
    "second_person_seconds",
    "pct_trainer_contact",
    "trainer_present",
    "notes",
    "error",
]


def write_catalogue(path: pathlib.Path, rows: Sequence[dict[str, str]]) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CATALOGUE_HEADER, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in CATALOGUE_HEADER})
    return path


def write_report(path: pathlib.Path, rows: Sequence[dict[str, str]]) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_HEADER, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in REPORT_HEADER})
    return path


def sample_catalogue_entries() -> list[tr.CatalogueEntry]:
    return [
        tr.CatalogueEntry("tp1", "tp.mp4", "second person present; trainer"),
        tr.CatalogueEntry("fp1", "fp.mp4", ""),
        tr.CatalogueEntry("fn1", "fn.mp4", "Second person present; TRAINER"),
        tr.CatalogueEntry("tn1", "tn.mp4", "wall"),
        tr.CatalogueEntry("fp_note", "fpnote.mp4", "second person present"),
        tr.CatalogueEntry("tn_empty", "tnempty.mp4", ""),
    ]


def sample_report_rows() -> list[tv.ReportRow]:
    return [
        tv.ReportRow("tp1", "tp.mp4", True, 2.5, 40.0),
        tv.ReportRow("fp1", "fp.mp4", True, 0.7, 12.0),
        tv.ReportRow("fn1", "fn.mp4", False, 0.0, 0.0),
        tv.ReportRow("tn1", "tn.mp4", False, 0.0, 0.0),
        tv.ReportRow("fp_note", "fpnote.mp4", True, 1.2, 25.0),
        tv.ReportRow("tn_empty", "tnempty.mp4", False, 0.0, 0.0),
    ]


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


def test_parse_bool_accepts_the_report_spellings() -> None:
    assert tv.parse_bool("true") is True
    assert tv.parse_bool(" FALSE ") is False
    assert tv.parse_bool("1") is True
    assert tv.parse_bool("0") is False
    with pytest.raises(ValueError):
        tv.parse_bool("maybe")
    with pytest.raises(ValueError):
        tv.parse_bool("")


def test_read_trainer_report_reads_the_fields_validation_uses(tmp_path: pathlib.Path) -> None:
    path = write_report(
        tmp_path / "trainer_report.csv",
        [
            {
                "clip_id": "c1",
                "filename": "a.mp4",
                "second_person_seconds": "1.234",
                "pct_trainer_contact": "12.5",
                "trainer_present": "true",
                "notes": "trainer",
                "error": "",
            },
            {
                "clip_id": "c2",
                "filename": "b.mp4",
                "second_person_seconds": "0",
                "pct_trainer_contact": "0.0",
                "trainer_present": "false",
                "notes": "",
                "error": "RuntimeError: boom",
            },
        ],
    )

    rows = tv.read_trainer_report(path)

    assert [row.clip_id for row in rows] == ["c1", "c2"]
    assert rows[0].filename == "a.mp4"
    assert rows[0].trainer_present is True
    assert rows[0].second_person_seconds == pytest.approx(1.234)
    assert rows[0].pct_trainer_contact == pytest.approx(12.5)
    assert rows[1].trainer_present is False
    assert rows[1].error == "RuntimeError: boom"


def test_read_trainer_report_says_how_to_build_a_missing_one(tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError, match="handstand.trainer_report"):
        tv.read_trainer_report(tmp_path / "nope.csv")


def test_read_trainer_report_rejects_a_malformed_flag(tmp_path: pathlib.Path) -> None:
    path = write_report(
        tmp_path / "trainer_report.csv",
        [
            {
                "clip_id": "c1",
                "trainer_present": "maybe",
            }
        ],
    )
    with pytest.raises(ValueError, match=r"trainer_report\.csv.*c1"):
        tv.read_trainer_report(path)


# --------------------------------------------------------------------------- #
# Comparison and metrics
# --------------------------------------------------------------------------- #


def test_has_trainer_note_is_case_insensitive() -> None:
    assert tv.has_trainer_note("second person present; trainer")
    assert tv.has_trainer_note("Second person present; TRAINER; wall")
    assert not tv.has_trainer_note("second person present")
    assert not tv.has_trainer_note("")
    assert not tv.has_trainer_note("a training partner")


def test_confusion_counts_and_metrics_of_all_clips() -> None:
    comparison = tv.compare(sample_catalogue_entries(), sample_report_rows())
    counts = tv.confusion(comparison.clips)

    assert counts.tp == 1
    assert counts.fp == 2
    assert counts.fn == 1
    assert counts.tn == 2
    assert counts.total == 6
    assert counts.precision == pytest.approx(1 / 3)
    assert counts.recall == pytest.approx(1 / 2)
    assert counts.f1 == pytest.approx(2 * (1 / 3) * (1 / 2) / (1 / 3 + 1 / 2))


def test_annotated_set_excludes_clips_without_notes() -> None:
    comparison = tv.compare(sample_catalogue_entries(), sample_report_rows())
    counts = tv.confusion(comparison.clips, annotated_only=True)

    # fp1 and tn_empty have empty notes and drop out; 'wall' and
    # 'second person present' are annotated negatives and stay.
    assert counts.tp == 1
    assert counts.fp == 1
    assert counts.fn == 1
    assert counts.tn == 1
    assert counts.total == 4
    assert counts.precision == pytest.approx(1 / 2)
    assert counts.recall == pytest.approx(1 / 2)
    assert counts.f1 == pytest.approx(1 / 2)


def test_metrics_of_an_empty_or_one_sided_set_are_zero() -> None:
    empty = tv.confusion([])
    assert (empty.tp, empty.fp, empty.fn, empty.tn) == (0, 0, 0, 0)
    assert (empty.precision, empty.recall, empty.f1) == (0.0, 0.0, 0.0)

    no_predictions = tv.confusion(
        [tv.ClipValidation("a", "a.mp4", predicted=False, actual=True, notes="trainer")]
    )
    assert no_predictions.precision == 0.0
    assert no_predictions.recall == 0.0
    assert no_predictions.f1 == 0.0

    no_truth = tv.confusion([tv.ClipValidation("a", "a.mp4", predicted=True, actual=False)])
    assert no_truth.precision == 0.0
    assert no_truth.recall == 0.0
    assert no_truth.f1 == 0.0


def test_compare_matches_by_clip_id_and_keeps_catalogue_order() -> None:
    catalogue = [
        tr.CatalogueEntry("b", "b.mp4", "trainer"),
        tr.CatalogueEntry("a", "a.mp4", ""),
    ]
    report = [
        tv.ReportRow("a", "a-report.mp4", False, 0.1, 1.0),
        tv.ReportRow("b", "", True, 2.0, 50.0),
    ]

    comparison = tv.compare(catalogue, report)

    assert [clip.clip_id for clip in comparison.clips] == ["b", "a"]
    assert comparison.catalogue_clips == 2
    # The report's filename wins when present, falling back to the catalogue.
    assert comparison.clips[0].filename == "b.mp4"
    assert comparison.clips[1].filename == "a-report.mp4"
    assert comparison.clips[0].outcome == "TP"
    assert comparison.clips[1].outcome == "TN"
    assert comparison.clips[0].notes == "trainer"


def test_compare_sets_aside_missing_and_errored_clips() -> None:
    catalogue = [
        tr.CatalogueEntry("ok", "ok.mp4", "trainer"),
        tr.CatalogueEntry("missing", "missing.mp4", "trainer"),
        tr.CatalogueEntry("errored", "errored.mp4", "trainer"),
    ]
    report = [
        tv.ReportRow("ok", "ok.mp4", True, 1.0, 20.0),
        tv.ReportRow("errored", "errored.mp4", False, 0.0, 0.0, error="FileNotFoundError: x"),
        tv.ReportRow("extra", "extra.mp4", True, 1.0, 20.0),
    ]

    comparison = tv.compare(catalogue, report)

    assert [clip.clip_id for clip in comparison.clips] == ["ok"]
    assert [clip_id for clip_id, _ in comparison.unmeasured] == ["missing", "errored"]
    assert "no row in trainer report" in comparison.unmeasured[0][1]
    assert "report error" in comparison.unmeasured[1][1]


def test_false_positives_and_negatives_are_listed_separately() -> None:
    comparison = tv.compare(sample_catalogue_entries(), sample_report_rows())

    assert [clip.clip_id for clip in tv.false_positives(comparison.clips)] == [
        "fp1",
        "fp_note",
    ]
    assert [clip.clip_id for clip in tv.false_negatives(comparison.clips)] == ["fn1"]


# --------------------------------------------------------------------------- #
# Markdown rendering
# --------------------------------------------------------------------------- #


def test_render_report_has_both_sets_metrics_and_every_disagreement() -> None:
    comparison = tv.compare(sample_catalogue_entries(), sample_report_rows())

    text = tv.render_report(comparison)

    assert "# Trainer labels validated against the user's annotations" in text
    assert "Evaluated 6 of 6 catalogue clips." in text
    assert "All catalogue clips" in text
    assert "Annotated clips (non-empty notes)" in text
    assert "0.333" in text  # all-clips precision
    assert "0.500" in text  # recall/F1 for both sets
    assert "### False positives (2)" in text
    assert "### False negatives (1)" in text
    for clip_id in ("fp1", "fp_note", "fn1"):
        assert f"`{clip_id}`" in text
    assert "second person present" in text  # fp_note disagreement notes
    assert "0.700" in text and "12.000" in text  # fp1 disagreement fields
    assert "1.200" in text and "25.000" in text  # fp_note disagreement fields
    assert "Second person present; TRAINER" in text  # fn1 catalogue notes


def test_render_report_with_no_disagreements_says_none() -> None:
    comparison = tv.Comparison(
        clips=(tv.ClipValidation("a", "a.mp4", True, True, 1.0, 10.0, "trainer"),),
        catalogue_clips=1,
    )

    text = tv.render_report(comparison)

    assert "### False positives (0)" in text
    assert "### False negatives (0)" in text
    assert text.count("_None._") == 2
    assert "1.000" in text


def test_render_report_lists_unevaluated_clips() -> None:
    comparison = tv.Comparison(
        clips=(),
        unmeasured=(("missing", "no row in trainer report"),),
        catalogue_clips=1,
    )

    text = tv.render_report(comparison)

    assert "Evaluated 0 of 1 catalogue clips" in text
    assert "could not be evaluated" in text
    assert "## Unevaluated clips" in text
    assert "`missing`" in text
    assert "no row in trainer report" in text


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def validation_workspace(tmp_path: pathlib.Path) -> pathlib.Path:
    write_catalogue(
        tmp_path / "catalogue.csv",
        [
            {"clip_id": "tp1", "filename": "tp.mp4", "notes": "second person present; trainer"},
            {"clip_id": "fp1", "filename": "fp.mp4", "notes": ""},
            {"clip_id": "fn1", "filename": "fn.mp4", "notes": "trainer"},
            {"clip_id": "tn1", "filename": "tn.mp4", "notes": "wall"},
        ],
    )
    write_report(
        tmp_path / "reports" / "trainer_report.csv",
        [
            {
                "clip_id": "tp1",
                "filename": "tp.mp4",
                "trainer_present": "true",
                "second_person_seconds": "3.0",
                "pct_trainer_contact": "30.0",
            },
            {
                "clip_id": "fp1",
                "filename": "fp.mp4",
                "trainer_present": "true",
                "second_person_seconds": "0.7",
                "pct_trainer_contact": "10.0",
            },
            {
                "clip_id": "fn1",
                "filename": "fn.mp4",
                "trainer_present": "false",
                "second_person_seconds": "0.1",
                "pct_trainer_contact": "0.0",
            },
            {
                "clip_id": "tn1",
                "filename": "tn.mp4",
                "trainer_present": "false",
                "second_person_seconds": "0.0",
                "pct_trainer_contact": "0.0",
            },
        ],
    )
    return tmp_path


def test_cli_writes_the_validation_markdown(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = validation_workspace(tmp_path)

    assert tv.main(["--data", str(data)]) == 0

    out = data / "reports" / "trainer_validation.md"
    assert out.is_file()
    text = out.read_text(encoding="utf-8")
    assert "Evaluated 4 of 4 catalogue clips." in text
    assert "`fp1`" in text and "`fn1`" in text
    printed = capsys.readouterr().out
    assert "evaluated 4 of 4 clips" in printed
    assert "precision=0.500" in printed
    assert "recall=0.500" in printed
    assert "wrote " in printed
    # No temp file is left behind.
    assert sorted(path.name for path in (data / "reports").iterdir()) == [
        "trainer_report.csv",
        "trainer_validation.md",
    ]


def test_cli_accepts_explicit_paths(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = validation_workspace(tmp_path)
    catalogue = tmp_path / "elsewhere" / "cat.csv"
    report = tmp_path / "elsewhere" / "rep.csv"
    out = tmp_path / "elsewhere" / "out.md"
    catalogue.parent.mkdir(parents=True)
    catalogue.write_bytes((data / "catalogue.csv").read_bytes())
    report.write_bytes((data / "reports" / "trainer_report.csv").read_bytes())

    assert (
        tv.main(
            [
                "--data",
                str(data),
                "--catalogue",
                str(catalogue),
                "--report",
                str(report),
                "--out",
                str(out),
            ]
        )
        == 0
    )

    assert out.is_file()
    assert "Evaluated 4 of 4 catalogue clips." in out.read_text(encoding="utf-8")
    capsys.readouterr()


def test_cli_reports_missing_inputs(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert tv.main(["--data", str(tmp_path / "empty")]) == 2
    assert "handstand.catalogue" in capsys.readouterr().out

    write_catalogue(tmp_path / "only-catalogue" / "catalogue.csv", [])
    assert tv.main(["--data", str(tmp_path / "only-catalogue")]) == 2
    assert "handstand.trainer_report" in capsys.readouterr().out


def test_cli_arguments_are_the_documented_ones(tmp_path: pathlib.Path) -> None:
    args = tv.build_arg_parser().parse_args(
        ["--data", str(tmp_path), "--catalogue", "c.csv", "--report", "r.csv", "--out", "o.md"]
    )

    assert args.data == tmp_path
    assert pathlib.Path(args.catalogue) == pathlib.Path("c.csv")
    assert pathlib.Path(args.report) == pathlib.Path("r.csv")
    assert pathlib.Path(args.out) == pathlib.Path("o.md")

    defaults = tv.build_arg_parser().parse_args([])
    assert defaults.data is None
    assert defaults.catalogue is None and defaults.report is None and defaults.out is None
