"""Validate the trainer detector's clip-level labels against the user's annotations.

:mod:`handstand.trainer_report` writes one row per clip with ``trainer_present``,
``second_person_seconds`` and ``pct_trainer_contact``. The user's hand annotations
live in ``catalogue.csv``: a clip has a trainer when its ``notes`` contain
``trainer`` (case-insensitively), for example ``second person present; trainer``.

This module lines the two sheets up by ``clip_id`` and reports, at the **clip**
level, how well ``trainer_present`` agrees with the annotated label:

* precision, recall, F1 and the TP/FP/FN/TN counts for two evaluated sets:
  every evaluated catalogue clip, and the subset whose catalogue ``notes`` is
  non-empty (the clips the user actually annotated);
* every disagreement — false positives and false negatives — with the clip id,
  filename, prediction, duration, contact percentage and catalogue notes.

The output is written to ``<data_dir>/reports/trainer_validation.md``, which is
derived data and never committed::

    cd pipeline
    uv run python -m handstand.trainer_validation

A catalogue clip is excluded from the metrics when the trainer report has no row
for it or its row carries an ``error``; excluded clips are listed in the report.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import pathlib
from collections.abc import Iterable, Sequence

from handstand import trainer_report as tr
from handstand.paths import data_dir

__all__ = [
    "VALIDATION_MARKDOWN_FILENAME",
    "ClipValidation",
    "Comparison",
    "Confusion",
    "ReportRow",
    "build_arg_parser",
    "compare",
    "confusion",
    "false_negatives",
    "false_positives",
    "has_trainer_note",
    "main",
    "parse_bool",
    "read_trainer_report",
    "render_report",
]

#: The markdown output under ``<data_dir>/reports``.
VALIDATION_MARKDOWN_FILENAME = "trainer_validation.md"

#: The word in the catalogue's ``notes`` that marks a clip as having a trainer.
TRAINER_KEYWORD = "trainer"

#: Boolean spellings accepted in the report's ``trainer_present`` column.
_TRUE_VALUES = {"true", "1", "yes"}
_FALSE_VALUES = {"false", "0", "no"}

#: Decimal places used when printing the report's float columns and metrics.
DISPLAY_DIGITS = 3


# --------------------------------------------------------------------------- #
# Input rows
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class ReportRow:
    """One row of ``trainer_report.csv``, limited to the fields validation reads."""

    clip_id: str
    filename: str
    trainer_present: bool
    second_person_seconds: float
    pct_trainer_contact: float
    notes: str = ""
    error: str = ""


def parse_bool(value: str | None) -> bool:
    """Read a ``true``/``false`` flag the way ``trainer_report.csv`` writes it."""
    text = (value or "").strip().lower()
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    raise ValueError(f"not a boolean: {value!r}")


def _parse_float(value: str | None) -> float:
    """Read a numeric report cell; an empty cell is 0.0."""
    text = (value or "").strip()
    if not text:
        return 0.0
    try:
        return float(text)
    except ValueError as error:
        raise ValueError(f"not a number: {value!r}") from error


def read_trainer_report(path: str | pathlib.Path) -> list[ReportRow]:
    """Read ``trainer_report.csv`` in file order, skipping rows without a clip id.

    A missing report raises :class:`FileNotFoundError` naming the command that
    writes it, mirroring :func:`handstand.trainer_report.read_catalogue`. A
    malformed ``trainer_present`` or numeric cell raises :class:`ValueError`
    naming the line and clip, because a silently wrong label would corrupt the
    validation counts.
    """
    report = pathlib.Path(path)
    if not report.is_file():
        raise FileNotFoundError(
            f"no trainer report at {report}; build it first with:\n"
            "  cd pipeline && uv run python -m handstand.trainer_report"
        )
    rows: list[ReportRow] = []
    with report.open(encoding="utf-8", newline="") as handle:
        for line, row in enumerate(csv.DictReader(handle), start=2):
            clip_id = (row.get("clip_id") or "").strip()
            if not clip_id:
                continue
            try:
                rows.append(
                    ReportRow(
                        clip_id=clip_id,
                        filename=(row.get("filename") or "").strip(),
                        trainer_present=parse_bool(row.get("trainer_present")),
                        second_person_seconds=_parse_float(row.get("second_person_seconds")),
                        pct_trainer_contact=_parse_float(row.get("pct_trainer_contact")),
                        notes=(row.get(tr.NOTES_COLUMN) or "").strip(),
                        error=(row.get("error") or "").strip(),
                    )
                )
            except ValueError as error:
                raise ValueError(f"{report}:{line} clip {clip_id}: {error}") from error
    return rows


# --------------------------------------------------------------------------- #
# Comparison and metrics
# --------------------------------------------------------------------------- #


def has_trainer_note(notes: str) -> bool:
    """Whether the catalogue notes call this clip a trainer clip (case-insensitive)."""
    return TRAINER_KEYWORD in notes.casefold()


@dataclasses.dataclass(frozen=True)
class ClipValidation:
    """One clip's predicted label beside its catalogue-derived truth label."""

    clip_id: str
    filename: str
    predicted: bool
    actual: bool
    second_person_seconds: float = 0.0
    pct_trainer_contact: float = 0.0
    notes: str = ""

    @property
    def annotated(self) -> bool:
        """Whether the user wrote a note for this clip (so it is in the annotated set)."""
        return bool(self.notes.strip())

    @property
    def outcome(self) -> str:
        """``TP``, ``FP``, ``FN`` or ``TN``."""
        if self.predicted:
            return "TP" if self.actual else "FP"
        return "FN" if self.actual else "TN"


@dataclasses.dataclass(frozen=True)
class Comparison:
    """Evaluated clips in catalogue order plus clips that could not be evaluated."""

    clips: tuple[ClipValidation, ...]
    unmeasured: tuple[tuple[str, str], ...] = ()
    catalogue_clips: int = 0


def compare(catalogue: Sequence[tr.CatalogueEntry], report: Sequence[ReportRow]) -> Comparison:
    """Match the catalogue to the trainer report by ``clip_id``.

    The catalogue's ``notes`` decide the truth label. A report row with an
    ``error``, and a catalogue clip absent from the report, cannot be scored and
    is recorded in :attr:`Comparison.unmeasured` instead of being counted as a
    false negative. Report rows for clips not in the catalogue are ignored.
    """
    by_id = {row.clip_id: row for row in report}
    clips: list[ClipValidation] = []
    unmeasured: list[tuple[str, str]] = []
    for entry in catalogue:
        row = by_id.get(entry.clip_id)
        if row is None:
            unmeasured.append((entry.clip_id, "no row in trainer report"))
            continue
        if row.error:
            unmeasured.append((entry.clip_id, f"report error: {row.error}"))
            continue
        notes = entry.notes.strip()
        clips.append(
            ClipValidation(
                clip_id=entry.clip_id,
                filename=row.filename or entry.filename,
                predicted=row.trainer_present,
                actual=has_trainer_note(notes),
                second_person_seconds=row.second_person_seconds,
                pct_trainer_contact=row.pct_trainer_contact,
                notes=notes,
            )
        )
    return Comparison(
        clips=tuple(clips),
        unmeasured=tuple(unmeasured),
        catalogue_clips=len(catalogue),
    )


@dataclasses.dataclass(frozen=True)
class Confusion:
    """Clip-level confusion counts and the metrics derived from them."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def precision(self) -> float:
        """TP / (TP + FP), or 0.0 when nothing was predicted positive."""
        predicted_positive = self.tp + self.fp
        return self.tp / predicted_positive if predicted_positive else 0.0

    @property
    def recall(self) -> float:
        """TP / (TP + FN), or 0.0 when there are no annotated positives."""
        actual_positive = self.tp + self.fn
        return self.tp / actual_positive if actual_positive else 0.0

    @property
    def f1(self) -> float:
        """Harmonic mean of precision and recall, or 0.0 when either is zero."""
        combined = self.precision + self.recall
        return 2.0 * self.precision * self.recall / combined if combined else 0.0


def confusion(clips: Iterable[ClipValidation], *, annotated_only: bool = False) -> Confusion:
    """Count TP/FP/FN/TN, optionally restricted to clips with non-empty notes."""
    counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    for clip in clips:
        if annotated_only and not clip.annotated:
            continue
        counts[clip.outcome] += 1
    return Confusion(tp=counts["TP"], fp=counts["FP"], fn=counts["FN"], tn=counts["TN"])


def false_positives(clips: Iterable[ClipValidation]) -> list[ClipValidation]:
    """Predicted trainer, but the catalogue notes do not say trainer."""
    return [clip for clip in clips if clip.outcome == "FP"]


def false_negatives(clips: Iterable[ClipValidation]) -> list[ClipValidation]:
    """Catalogue notes say trainer, but the detector predicted no trainer."""
    return [clip for clip in clips if clip.outcome == "FN"]


# --------------------------------------------------------------------------- #
# Markdown report
# --------------------------------------------------------------------------- #


def _markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _fmt_metric(value: float) -> str:
    return f"{value:.{DISPLAY_DIGITS}f}"


def _fmt_float(value: float) -> str:
    return f"{value:.{DISPLAY_DIGITS}f}"


def _disagreement_table(clips: Sequence[ClipValidation]) -> str:
    if not clips:
        return "_None._"
    return _markdown_table(
        (
            "clip_id",
            "filename",
            "trainer_present",
            "second_person_seconds",
            "pct_trainer_contact",
            "catalogue notes",
        ),
        [
            (
                f"`{clip.clip_id}`",
                clip.filename or "-",
                "true" if clip.predicted else "false",
                _fmt_float(clip.second_person_seconds),
                _fmt_float(clip.pct_trainer_contact),
                clip.notes or "-",
            )
            for clip in clips
        ],
    )


def _metrics_row(label: str, counts: Confusion) -> tuple[str, ...]:
    return (
        label,
        str(counts.total),
        str(counts.tp),
        str(counts.fp),
        str(counts.fn),
        str(counts.tn),
        _fmt_metric(counts.precision),
        _fmt_metric(counts.recall),
        _fmt_metric(counts.f1),
    )


def render_report(comparison: Comparison) -> str:
    """Render the validation markdown: both evaluated sets and every disagreement."""
    all_counts = confusion(comparison.clips)
    annotated_counts = confusion(comparison.clips, annotated_only=True)
    misses = false_positives(comparison.clips)
    omissions = false_negatives(comparison.clips)
    evaluated = len(comparison.clips)
    total = comparison.catalogue_clips or (evaluated + len(comparison.unmeasured))

    out: list[str] = [
        "# Trainer labels validated against the user's annotations",
        "",
        "Comparison of `trainer_report.csv` (`trainer_present`) against the user's "
        'hand annotations in `catalogue.csv` (`notes` containing `"trainer"`, '
        "case-insensitively). Metrics are clip-level, not frame-level.",
        "",
        f"- Evaluated {evaluated} of {total} catalogue clips"
        + (
            f"; {len(comparison.unmeasured)} could not be evaluated (listed below)."
            if comparison.unmeasured
            else "."
        ),
        "- Ground truth positive: catalogue `notes` contains `trainer` (case-insensitive).",
        "- Predicted positive: `trainer_present` is `true`.",
        "- Evaluated sets: **All catalogue clips** (every evaluated clip) and "
        "**Annotated clips** (only clips whose catalogue `notes` is non-empty).",
        "",
        "## Confusion matrix and metrics",
        "",
        _markdown_table(
            (
                "evaluated set",
                "clips",
                "TP",
                "FP",
                "FN",
                "TN",
                "precision",
                "recall",
                "F1",
            ),
            (
                _metrics_row("All catalogue clips", all_counts),
                _metrics_row("Annotated clips (non-empty notes)", annotated_counts),
            ),
        ),
        "",
        "## Disagreements",
        "",
        f"### False positives ({len(misses)})",
        "",
        "Predicted `trainer_present = true`, but the catalogue notes do not mention a trainer.",
        "",
        _disagreement_table(misses),
        "",
        f"### False negatives ({len(omissions)})",
        "",
        "The catalogue notes mention a trainer, but `trainer_present = false`.",
        "",
        _disagreement_table(omissions),
    ]
    if comparison.unmeasured:
        out += [
            "",
            "## Unevaluated clips",
            "",
            _markdown_table(
                ("clip_id", "reason"),
                [(f"`{clip_id}`", reason) for clip_id, reason in comparison.unmeasured],
            ),
        ]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_arg_parser() -> argparse.ArgumentParser:
    """The ``python -m handstand.trainer_validation`` command line."""
    parser = argparse.ArgumentParser(
        prog="python -m handstand.trainer_validation",
        description=(
            "Validate trainer_present in trainer_report.csv against the user's "
            "catalogue notes and write trainer_validation.md."
        ),
    )
    parser.add_argument(
        "--data",
        type=pathlib.Path,
        default=None,
        help="data directory holding catalogue.csv and reports/ (default: $HANDSTAND_DATA)",
    )
    parser.add_argument(
        "--catalogue",
        type=pathlib.Path,
        default=None,
        help="catalogue CSV (default: <data>/catalogue.csv)",
    )
    parser.add_argument(
        "--report",
        type=pathlib.Path,
        default=None,
        help="trainer report CSV (default: <data>/reports/trainer_report.csv)",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help=f"markdown output (default: <data>/reports/{VALIDATION_MARKDOWN_FILENAME})",
    )
    return parser


def _write_atomic(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    try:
        temp.write_text(text, encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point: ``python -m handstand.trainer_validation``."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    data = (args.data or data_dir()).expanduser()
    catalogue_path = args.catalogue or (data / tr.CATALOGUE_FILENAME)
    report_path = args.report or (tr.reports_dir(data) / tr.CSV_FILENAME)
    out_path = args.out or (tr.reports_dir(data) / VALIDATION_MARKDOWN_FILENAME)
    try:
        catalogue = tr.read_catalogue(catalogue_path)
        report = read_trainer_report(report_path)
    except FileNotFoundError as error:
        print(f"trainer_validation: {error}")
        return 2
    comparison = compare(catalogue, report)
    _write_atomic(out_path, render_report(comparison))
    counts = confusion(comparison.clips)
    print(
        f"evaluated {len(comparison.clips)} of {comparison.catalogue_clips} clips: "
        f"precision={_fmt_metric(counts.precision)} "
        f"recall={_fmt_metric(counts.recall)} f1={_fmt_metric(counts.f1)}"
    )
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
