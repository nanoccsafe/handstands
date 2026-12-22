# Partial holds evaluation (not adopted)

Evaluation-only study of inferring a `line` hold when the feet are out of frame.
Production hold gating in `pipeline/handstand/phases.py` is unchanged.

- Code: `pipeline/handstand/eval_partial_holds.py`; tests:
  `pipeline/tests/test_eval_partial_holds.py`.
- Report (generated locally, git-ignored):
  `data/reports/partial_holds_eval.md`.
- Regenerate from the pipeline directory:

  ```sh
  uv run python -m handstand.eval_partial_holds
  ```

The candidate masks ankle and `foot_index` validity (Test A), then also masks
the knees (Test B). A candidate hold uses a shoulder->hip->knee (or
shoulder->hip) axis within `HOLD_MAX_ANGLE` of inverted, a straight hip angle
(>= `PIKE_HIP_DEG`, 165 deg), planted hands and a stable lower body, run through
the production `phases.hold_runs` thresholds. The reference is full-visibility
`phases.classify_clip` matched to the reviewed labels by hold id.

Results on 396 labelled clips / 708 holds (all labels matched the full-visibility
reference):

| scenario | line holds recovered | line frame recall | `not_a_hold` frame FP | non-line shape frame FP |
|---|---|---|---|---|
| Test A: ankles+feet masked, hip >= 165 deg | 267/331 (80.7%) | 36175/49407 (73.2%) | 39/376 (10.4%) | 7755/62830 (12.3%) |
| Test A relaxed: hip >= 145 deg | 300/331 (90.6%) | 40828/49407 (82.6%) | 302/376 (80.3%) | 15203/62830 (24.2%) |
| Test B strict: also knees masked | 0/331 (0.0%) | 0/49407 (0.0%) | 0/376 (0.0%) | 0/62830 (0.0%) |
| Test B fallback: no hip-angle test | 329/331 (99.4%) | 49014/49407 (99.2%) | 352/376 (93.6%) | 62230/62830 (99.0%) |

- The primary rule recovers four fifths of line holds, but false holds on other
  shapes (`other` 29.7%, `walk` 37.0%, `tuck` 12.0%, `straddle` 10.8%) and on
  `not_a_hold` remain too high for adoption; boundary shifts are often large
  when knees/ankles enter or leave visibility.
- Relaxing the hip threshold to 145 deg trades a small recall gain for much
  larger false holds (notably `walk` 85.0% and `not_a_hold` 80.3%).
- With knees hidden, the strict hip-angle requirement cannot be measured at all
  (hip angle is NaN). Dropping it recovers almost all line holds, but accepts
  essentially every non-line shape and most background frames, with 411 false
  runs. It must not be adopted.

Decision: keep the production full-visibility gate; do not add a partial-hold
path from this evaluation.
