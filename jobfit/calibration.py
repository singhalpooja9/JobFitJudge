"""Calibration: measure whether the judge agrees with a human before trusting it.

This is the point of the whole repo. An LLM judge is only useful if we know how
often it's right. So we:

  1. Run the judge over a set of postings that a human has labeled good/bad_fit.
  2. Compute a confusion matrix and precision / recall / FPR on the *positive*
     ("good_fit") class — NOT raw accuracy, which is misleading on imbalanced
     data (mostly-bad-fit postings).
  3. Compute Cohen's kappa (agreement corrected for chance).
  4. Report Wilson confidence intervals, because with a small hand-labeled set
     the point estimates have real uncertainty and must not be over-claimed.

Everything here is pure/deterministic given the labels, so it's unit-testable
and reproducible in CI with the mock judge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict


POS = "good_fit"
NEG = "bad_fit"


@dataclass
class Confusion:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.tn + self.fn


def confusion_matrix(y_true: list[str], y_pred: list[str]) -> Confusion:
    """Positive class = 'good_fit'. Raises on length mismatch or empty input."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"length mismatch: {len(y_true)} labels vs {len(y_pred)} predictions")
    if not y_true:
        raise ValueError("no labels provided")
    c = Confusion()
    for t, p in zip(y_true, y_pred):
        if p == POS and t == POS:
            c.tp += 1
        elif p == POS and t == NEG:
            c.fp += 1
        elif p == NEG and t == NEG:
            c.tn += 1
        else:
            c.fn += 1
    return c


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n (default 95%).

    Chosen over the normal approximation because it stays inside [0,1] and is
    sane for the small n and extreme proportions this project deals with.
    """
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def cohen_kappa(y_true: list[str], y_pred: list[str]) -> float:
    """Cohen's kappa: agreement corrected for what you'd get by chance.

    kappa = (po - pe) / (1 - pe). ~0 = chance-level, 1 = perfect. Reported
    because raw agreement looks inflated when one class dominates.
    """
    n = len(y_true)
    if n == 0:
        return 0.0
    po = _safe_div(sum(1 for t, p in zip(y_true, y_pred) if t == p), n)
    labels = {POS, NEG}
    pe = 0.0
    for lbl in labels:
        p_true = _safe_div(sum(1 for t in y_true if t == lbl), n)
        p_pred = _safe_div(sum(1 for p in y_pred if p == lbl), n)
        pe += p_true * p_pred
    if pe >= 1.0:  # degenerate: everything one class
        return 1.0 if po >= 1.0 else 0.0
    return (po - pe) / (1 - pe)


@dataclass
class CalibrationReport:
    n: int
    precision: float
    recall: float
    fpr: float                 # false-positive rate: FP / (FP + TN)
    accuracy: float
    kappa: float
    confusion: dict
    precision_ci: tuple[float, float]
    recall_ci: tuple[float, float]
    fpr_ci: tuple[float, float]

    def summary(self) -> str:
        c = self.confusion
        return (
            f"n={self.n}  kappa={self.kappa:.2f}\n"
            f"precision={self.precision:.2f} (95% CI {self.precision_ci[0]:.2f}-{self.precision_ci[1]:.2f})\n"
            f"recall   ={self.recall:.2f} (95% CI {self.recall_ci[0]:.2f}-{self.recall_ci[1]:.2f})\n"
            f"FPR      ={self.fpr:.2f} (95% CI {self.fpr_ci[0]:.2f}-{self.fpr_ci[1]:.2f})\n"
            f"confusion: TP={c['tp']} FP={c['fp']} TN={c['tn']} FN={c['fn']}"
        )


def calibrate(y_true: list[str], y_pred: list[str]) -> CalibrationReport:
    """Full calibration report on the positive ('good_fit') class."""
    c = confusion_matrix(y_true, y_pred)
    precision = _safe_div(c.tp, c.tp + c.fp)
    recall = _safe_div(c.tp, c.tp + c.fn)
    fpr = _safe_div(c.fp, c.fp + c.tn)
    accuracy = _safe_div(c.tp + c.tn, c.n)
    return CalibrationReport(
        n=c.n,
        precision=precision,
        recall=recall,
        fpr=fpr,
        accuracy=accuracy,
        kappa=cohen_kappa(y_true, y_pred),
        confusion=asdict(c),
        precision_ci=wilson_interval(c.tp, c.tp + c.fp),
        recall_ci=wilson_interval(c.tp, c.tp + c.fn),
        fpr_ci=wilson_interval(c.fp, c.fp + c.tn),
    )
