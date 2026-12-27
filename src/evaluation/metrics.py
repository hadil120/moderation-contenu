"""Statistiques du protocole d'evaluation (T5, partie A), en numpy seul."""

from itertools import product
from math import comb

import numpy as np


def _ranks(values):
    """Rangs moyens (ex aequo inclus), a partir de 1."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def auroc(y, p):
    y = np.asarray(y)
    positives = int((y == 1).sum())
    negatives = len(y) - positives
    if not positives or not negatives:
        return float("nan")
    rank_sum = _ranks(np.asarray(p))[y == 1].sum()
    return float(
        (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
    )


def bootstrap_auroc(y, seed_probs, n_boot, seed):
    """AUROC moyenne des graines sur des echantillons tires avec remise.

    seed_probs : {modele: tableau (graines, exemples)}. Les memes tirages servent
    a tous les modeles, pour pouvoir comparer les differences (apparie).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    samples = {name: np.empty(n_boot) for name in seed_probs}
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        for name, probs in seed_probs.items():
            samples[name][b] = np.mean([auroc(y[idx], p[idx]) for p in probs])
    return samples


def interval(samples, level=0.95):
    tail = (1 - level) / 2 * 100
    low, high = np.nanpercentile(samples, [tail, 100 - tail])
    return [float(low), float(high)]


def mcnemar_exact(y, pred_a, pred_b):
    """Test de McNemar exact (binomial, bilateral) sur predictions appariees."""
    right_a = np.asarray(pred_a) == np.asarray(y)
    right_b = np.asarray(pred_b) == np.asarray(y)
    only_a = int((right_a & ~right_b).sum())
    only_b = int((~right_a & right_b).sum())
    n = only_a + only_b
    if n == 0:
        p_value = 1.0
    else:
        tail = sum(comb(n, k) for k in range(min(only_a, only_b) + 1))
        p_value = min(1.0, tail / 2 ** (n - 1))
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": p_value}


def wilcoxon_exact(a, b):
    """Wilcoxon signe, p bilaterale exacte par enumeration (peu de graines).

    Avec n graines, la plus petite p possible est 2 / 2**n : 0.25 pour 3 graines,
    0.0625 pour 5. Le seuil de 0.05 est donc inatteignable avec n <= 5.
    """
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    diff = diff[diff != 0]
    if len(diff) == 0:
        return {"n": 0, "p_value": 1.0}
    ranks = _ranks(np.abs(diff))
    center = ranks.sum() / 2
    observed = abs(ranks[diff > 0].sum() - center)
    extreme = sum(
        abs(float(np.dot(signs, ranks)) - center) >= observed - 1e-12
        for signs in product((0, 1), repeat=len(diff))
    )
    return {"n": len(diff), "p_value": extreme / 2 ** len(diff)}


def reliability(y, p, bins):
    """Diagramme de fiabilite de la classe haineuse : (lignes, ECE)."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    which = np.minimum((p * bins).astype(int), bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        inside = which == b
        if not inside.any():
            continue
        confidence, observed = float(p[inside].mean()), float(y[inside].mean())
        count = int(inside.sum())
        rows.append(
            {"bin": b, "count": count, "confidence": confidence, "observed": observed}
        )
        ece += count / len(y) * abs(confidence - observed)
    return rows, float(ece)


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def platt_fit(y, p, steps=50):
    """Recalibrage de Platt sigma(a * logit + b), ajuste sur val (Newton)."""
    x = np.stack([_logit(p), np.ones(len(p))], axis=1)
    y = np.asarray(y, dtype=float)
    weights = np.array([1.0, 0.0])
    for _ in range(steps):
        q = 1 / (1 + np.exp(-x @ weights))
        hessian = (x * (q * (1 - q))[:, None]).T @ x + 1e-6 * np.eye(2)
        step = np.linalg.solve(hessian, x.T @ (q - y))
        weights = weights - step
        if np.abs(step).max() < 1e-8:
            break
    return weights


def platt_apply(weights, p):
    return 1 / (1 + np.exp(-(weights[0] * _logit(p) + weights[1])))


def class_report(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    report = {}
    for label, name in ((0, "non_haineux"), (1, "haineux")):
        tp = int(((pred == label) & (y == label)).sum())
        predicted, actual = int((pred == label).sum()), int((y == label).sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        total = precision + recall
        report[name] = {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / total if total else 0.0,
            "support": actual,
        }
    return report


def curves(y, p):
    """Points des courbes ROC et precision-rappel (un par seuil distinct)."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(-p, kind="stable")
    y, p = y[order], p[order]
    last = np.append(np.diff(p) != 0, True)
    tp = np.cumsum(y == 1)[last]
    fp = np.cumsum(y == 0)[last]
    recall = tp / max(tp[-1], 1)
    fpr = fp / max(fp[-1], 1)
    precision = tp / (tp + fp)
    return (
        np.concatenate([[0.0], fpr]),
        np.concatenate([[0.0], recall]),
        precision,
        recall,
    )