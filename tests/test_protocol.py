"""Tests du protocole d'evaluation T5 (partie A)."""

import numpy as np
import pytest

from src.evaluation import metrics as M


def test_auroc_known_values():
    y = np.array([0, 0, 1, 1])
    assert M.auroc(y, [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    assert M.auroc(y, [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert M.auroc(y, [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)


def test_bootstrap_is_paired_and_reproducible():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 80)
    probs = rng.random((3, 80))
    first = M.bootstrap_auroc(y, {"a": probs, "b": probs}, 50, 1)
    again = M.bootstrap_auroc(y, {"a": probs, "b": probs}, 50, 1)
    assert np.array_equal(first["a"], first["b"])
    assert np.array_equal(first["a"], again["a"])
    low, high = M.interval(first["a"])
    assert low <= high


def test_mcnemar_exact():
    y = np.ones(10, dtype=int)
    good, bad = np.ones(10, dtype=int), np.zeros(10, dtype=int)
    assert M.mcnemar_exact(y, good, bad)["p_value"] == pytest.approx(2 / 2**10)
    assert M.mcnemar_exact(y, good, good)["p_value"] == 1.0


def test_wilcoxon_cannot_reach_005_with_five_seeds():
    for n in (3, 5):
        result = M.wilcoxon_exact(np.arange(1, n + 1), np.zeros(n))
        assert result["p_value"] == pytest.approx(2 / 2**n)


def test_reliability_and_platt():
    rng = np.random.default_rng(0)
    true_p = rng.random(4000)
    y = (rng.random(4000) < true_p).astype(int)
    _, good = M.reliability(y, true_p, 10)
    skewed = true_p**0.4
    _, bad = M.reliability(y, skewed, 10)
    _, fixed = M.reliability(y, M.platt_apply(M.platt_fit(y, skewed), skewed), 10)
    assert good < 0.05 < bad
    assert fixed < bad


def test_curves_end_points():
    fpr, tpr, precision, recall = M.curves([0, 1, 0, 1], [0.2, 0.9, 0.4, 0.6])
    assert (fpr[0], tpr[0], fpr[-1], tpr[-1]) == (0, 0, 1, 1)
    assert len(precision) == len(recall)