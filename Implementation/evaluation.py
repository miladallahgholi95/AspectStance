"""Scores and confidence intervals (Sections 5.2 and 5.4)."""

import numpy as np
from sklearn.metrics import f1_score

import config

SCORED_LABELS = ["FAVOR", "AGAINST"]


def class_f1(stances, predictions, labels):
    """Return the F1 of each label on a 100-point scale."""
    return 100 * f1_score(stances, predictions, labels=labels, average=None, zero_division=0)


def f1_avg(stances, predictions):
    """Mean F1 of favor and against. Errors on none posts still count (Eq. 12)."""
    return class_f1(stances, predictions, SCORED_LABELS).mean()


def paired_bootstrap(targets, system, comparator):
    """Return the F1 difference between two systems with its 95% confidence interval.

    `targets` holds one (stances, predictions) pair per target of a benchmark, where
    `predictions` maps a system to an array with one row per seed and one column per post.
    """
    rng = np.random.default_rng(config.BOOTSTRAP_SEED)
    observed, resampled = [], []
    for stances, predictions in targets:
        pair = predictions[system], predictions[comparator]
        observed.append(_f1_difference(np.ones((1, len(stances))), stances, *pair))
        resampled.append(_f1_difference(_resample_within_classes(stances, rng), stances, *pair))

    low, high = np.percentile(np.mean(resampled, axis=0), [2.5, 97.5])
    return np.mean(observed), low, high


def _resample_within_classes(stances, rng):
    """Return how often each post is drawn in every bootstrap sample."""
    weights = np.zeros((config.BOOTSTRAP_SAMPLES, len(stances)))
    for label in np.unique(stances):
        posts = np.flatnonzero(stances == label)
        weights[:, posts] = rng.multinomial(
            len(posts), np.full(len(posts), 1 / len(posts)), size=config.BOOTSTRAP_SAMPLES
        )
    return weights


def _f1_difference(weights, stances, first, second):
    return _weighted_f1_avg(weights, stances, first) - _weighted_f1_avg(weights, stances, second)


def _weighted_f1_avg(weights, stances, predictions):
    """Return the mean F1avg over seeds for every row of post weights."""
    scores = []
    for label in SCORED_LABELS:
        gold, predicted = stances == label, predictions == label
        correct = weights @ (gold & predicted).T
        total = weights @ predicted.T + (weights @ gold)[:, None]
        scores.append(np.divide(200 * correct, total, out=np.zeros_like(correct, dtype=float), where=total > 0))
    return np.mean(scores, axis=(0, 2))
