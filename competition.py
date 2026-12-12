"""Soft exclusivity for products receiving strong support from competing queries."""

import numpy as np
from scipy.special import softmax

from retrieve import rows_for


HISTORY_WEIGHT = 0.75
MODEL_WEIGHTS = (0.10, 0.20, 0.70)


def metadata_blend(stages, weights=MODEL_WEIGHTS):
    return sum(weight * stage for weight, stage in zip(weights, stages))


def combine(cache, stage):
    source = cache / "simulation" if stage == "mixed" else cache
    labels = np.load(cache / "labels.npz")
    select = slice(-len(labels["holdout"]), None) if stage == "dev" else slice(None)
    with np.load(source / (stage + "_retrieval.npz")) as result:
        candidates = result["candidates"][select]
        diagnostics = result["baselines"][select]
    history = np.load(source / (stage + "_history.npy"), mmap_mode="r")[select]
    cold = np.load(source / (stage + "_cold.npz"))
    context = np.load(source / (stage + "_rich.npz"))
    graph = np.load(source / (stage + "_graph.npz"))
    scores = [(matrix["point"][select], matrix["listwise"][select]) for matrix in (cold, context, graph)]
    stages = [0.4 * point + 0.6 * rank for point, rank in scores]
    metadata = metadata_blend(stages)
    return candidates, diagnostics, stages, metadata, history


def availability_prior(cache, stage, candidates, scores):
    source = cache / "simulation" if stage == "mixed" else cache
    _, refs = rows_for(source, stage)
    labels = np.load(cache / "labels.npz")
    categories = labels["category"][refs]
    support = np.bincount(categories)[categories]
    group = np.zeros(50000, np.int32)
    group[labels["target"][refs]] = np.select([support <= 25, support <= 60], [1, 2], default=3)
    demand = np.bincount(candidates.ravel(), weights=softmax(scores, 1).ravel(), minlength=len(group))
    average = np.bincount(group, weights=demand) / np.bincount(group).clip(1)
    return np.clip(1 - average[group], 0.20, 1.0)[candidates]


def competitive_scores(candidates, scores, unused, steps=10):
    affinities = np.exp((scores - scores.max(axis=1, keepdims=True)).clip(-40, 0)).astype(np.float64)
    availability = np.ones_like(affinities)
    for _ in range(steps):
        supported = affinities * availability
        alternatives = (supported.sum(1, keepdims=True) - supported).clip(1e-8)
        demand = affinities / alternatives
        total = np.bincount(candidates.ravel(), weights=demand.ravel(), minlength=50000)
        outside = np.maximum(total[candidates] - demand, 0)
        updated = 1.0 / (unused + outside)
        availability = 0.3 * availability + 0.7 * updated
    return (scores + np.log(availability)).astype(np.float32)
