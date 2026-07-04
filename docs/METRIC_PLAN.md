# Metric Plan

The eval contract for JobFit Judge — decided *before* looking at results, so the
metrics aren't chosen to flatter the judge.

## Decision being evaluated
Binary: should this posting reach the candidate (`good_fit`) or be filtered
(`bad_fit`)? The positive class is `good_fit`.

## Why these metrics
- **Precision (of `good_fit`)** — of the postings the judge surfaces, how many are
  genuinely worth the candidate's time? Low precision = noise in the inbox.
- **Recall (of `good_fit`)** — of the genuinely good postings, how many does the judge
  catch? Low recall = missed opportunities (the costlier error for a job seeker).
- **False-positive rate (FP / (FP+TN))** — how often a skip-worthy role gets through.
  Reported explicitly because on this task the negatives dominate.
- **Cohen's κ** — agreement corrected for chance. The headline trust number, because
  raw accuracy is inflated when one class dominates.
- **NOT raw accuracy** as the headline — a "always predict bad_fit" judge scores ~high
  accuracy on an imbalanced set while being useless (see `tests/test_calibration.py`).

## Uncertainty
Every proportion gets a **Wilson 95% CI**. With n≈25–40 the intervals are wide by
construction; the plan is to report them, not hide them. No single point estimate is
claimed as authoritative.

## Threshold policy
The model proposes a 0–100 `fit_score`; the binary label is derived from a threshold we
control (default 60). Calibration can sweep the threshold against human labels to pick an
operating point (e.g. favor recall for a job seeker) without re-querying the model.

## Ground truth
A single human labeler (the candidate) — so this measures judge↔*me* agreement, not an
inter-annotator gold standard. Stated plainly as a limitation; a second labeler and a
larger set are the obvious upgrades.

## Reproducibility
The offline mock judge + committed labels make the default run deterministic, so CI
verifies the calibration pipeline end-to-end with no API keys.
