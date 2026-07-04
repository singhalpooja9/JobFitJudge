"""Unit tests for the calibration math — the load-bearing, must-be-correct part.

These use hand-worked examples so a reviewer can verify the numbers by hand.
"""

import math

import pytest

from jobfit.calibration import (
    calibrate, confusion_matrix, cohen_kappa, wilson_interval, POS, NEG,
)


def test_confusion_matrix_basic():
    y_true = [POS, POS, NEG, NEG]
    y_pred = [POS, NEG, POS, NEG]
    c = confusion_matrix(y_true, y_pred)
    assert (c.tp, c.fn, c.fp, c.tn) == (1, 1, 1, 1)
    assert c.n == 4


def test_perfect_agreement():
    y = [POS, NEG, POS, NEG, POS]
    r = calibrate(y, y)
    assert r.precision == 1.0
    assert r.recall == 1.0
    assert r.fpr == 0.0
    assert r.kappa == 1.0


def test_precision_recall_fpr_values():
    # 3 true-pos exist; judge predicts pos on 2 of them + 1 false pos.
    y_true = [POS, POS, POS, NEG, NEG, NEG]
    y_pred = [POS, POS, NEG, POS, NEG, NEG]
    r = calibrate(y_true, y_pred)
    # TP=2 FN=1 FP=1 TN=2
    assert r.precision == pytest.approx(2 / 3)     # 2 / (2+1)
    assert r.recall == pytest.approx(2 / 3)        # 2 / (2+1)
    assert r.fpr == pytest.approx(1 / 3)           # 1 / (1+2)
    assert r.accuracy == pytest.approx(4 / 6)


def test_fpr_not_accuracy_on_imbalanced():
    # 9 bad, 1 good. A judge that says "bad" always gets 90% accuracy but is useless.
    y_true = [POS] + [NEG] * 9
    y_pred = [NEG] * 10
    r = calibrate(y_true, y_pred)
    assert r.accuracy == pytest.approx(0.9)   # deceptively high
    assert r.recall == 0.0                    # but caught zero good fits
    assert r.kappa <= 0.0                     # kappa exposes the uselessness


def test_cohen_kappa_chance_level():
    # Independent-ish predictions should give kappa near 0, not near accuracy.
    y_true = [POS, NEG] * 10
    y_pred = [POS, POS] * 10   # always predicts POS
    k = cohen_kappa(y_true, y_pred)
    assert abs(k) < 0.2


def test_wilson_interval_bounds():
    lo, hi = wilson_interval(5, 10)
    assert 0.0 <= lo < 0.5 < hi <= 1.0
    # zero events -> lower bound pinned at 0
    lo0, hi0 = wilson_interval(0, 10)
    assert lo0 == 0.0 and hi0 > 0.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        confusion_matrix([POS, NEG], [POS])


def test_empty_raises():
    with pytest.raises(ValueError):
        confusion_matrix([], [])
