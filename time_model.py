"""Cross-fitted estimates of when a catalog listing tends to receive reviews."""

import json
from collections import defaultdict

import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import normalize
from xgboost import XGBClassifier, XGBRegressor

from common import SEED, sparse
from retrieve import rows_for, search


def moments(info):
    dates = np.sort(info[:, :, 0], axis=1)
    return np.column_stack([np.min(dates, 1), np.median(dates, 1), np.max(dates, 1),
                            np.log1p(np.ptp(dates, axis=1)), info[:, :, 1].mean(1),
                            info[:, :, 2].mean(1), np.log1p(info[:, :, 3]).mean(1),
                            np.log1p(info[:, :, 4]).mean(1)])


def neighbors(rows, anchor_items, values, stores):
    lookup = defaultdict(list)
    for index, item in enumerate(anchor_items):
        if stores[item]:
            lookup[stores[item]].append(index)
    output = np.zeros((len(rows), 16), np.float32)
    for ordinal, document in enumerate(rows):
        indices = lookup[stores[document]]
        output[ordinal, 0] = len(indices)
        if indices:
            output[ordinal, 1:5] = np.mean(values[indices, :4], 0)
            output[ordinal, 5] = values[indices, 0].min()
            output[ordinal, 6] = values[indices, 2].max()
    return output


def item_predictors(cache, refs, gold, targets):
    stores = json.loads((cache / "stores.json").read_text(encoding="utf8"))
    style = np.load(cache / "doc_style.npy")
    matrix = sparse(cache, "meta_cos")
    keep = np.asarray(matrix.getnnz(axis=0)) < 6000
    matrix.data[~keep[matrix.indices]] = 0
    matrix.eliminate_zeros()
    matrix = normalize(matrix, copy=False)
    latent = np.load(cache / "joint.npy", mmap_mode="r")[:50000]
    result = np.empty((50000, 16), np.float32)
    nonrefs = np.setdiff1d(np.arange(50000), gold[refs])
    for fit, valid in KFold(n_splits=5, shuffle=True, random_state=SEED).split(refs):
        anchors = gold[refs[fit]]
        rows = gold[refs[valid]]
        values = targets[refs[fit]]
        result[rows] = neighbors(rows, anchors, values, stores)
    result[nonrefs] = neighbors(nonrefs, gold[refs], targets[refs], stores)
    inverse = np.full(50000, -1, np.int32)
    inverse[gold[refs]] = np.arange(len(refs))
    postings = matrix[gold[refs]].T.tocsr()
    anchor_vectors = latent[gold[refs]]
    for start in range(0, len(matrix.indptr) - 1, 192):
        span = slice(start, min(start + 192, 50000))
        scores = 0.65 * search(matrix[span], postings) + 0.35 * (latent[span] @ anchor_vectors.T)
        seen = inverse[span]
        mask = seen >= 0
        scores[np.flatnonzero(mask), seen[mask]] = -1
        chosen = np.argpartition(scores, -25, axis=1)[:, -25:]
        best = np.take_along_axis(scores, chosen, 1)
        similar = targets[refs[chosen]]
        weights = np.exp(11 * best)
        weights /= weights.sum(1, keepdims=True)
        result[span, 7:11] = np.einsum("ij,ijk->ik", weights, similar[:, :, :4])
        result[span, 11] = np.std(similar[:, :, 1], axis=1)
        result[span, 12] = best.max(axis=1)
        result[span, 13] = best.mean(axis=1)
        result[span, 14:] = similar[np.arange(len(best)), best.argmax(1), :2]
    return np.column_stack([style, result, latent[:, :36]])


def fit_time(cache, stage):
    _, refs = rows_for(cache, stage)
    gold = np.load(cache / "labels.npz")["target"]
    info = np.load(cache / "info.npy")
    stats = moments(info)
    predictors = item_predictors(cache, refs, gold, stats)
    bins = np.array([2011, 2014, 2016, 2018, 2019.5, 2020.5, 2021.5, 2022.25, 2022.9])
    labels = np.digitize(stats[:, 1] / 365.25 + 1970, bins)
    settings = dict(n_estimators=165, max_depth=5, learning_rate=0.075, min_child_weight=12,
                    subsample=0.90, colsample_bytree=0.75, reg_lambda=3.0,
                    random_state=SEED, n_jobs=6, tree_method="hist")
    estimates = []
    for col in range(4):
        reg = XGBRegressor(**settings)
        reg.fit(predictors[gold[refs]], stats[refs, col])
        estimates.append(reg.predict(predictors))
    clf = XGBClassifier(**dict(settings, n_estimators=90, max_depth=4))
    clf.fit(predictors[gold[refs]], labels[refs])
    probabilities = clf.predict_proba(predictors)
    np.savez(cache / (stage + "_era.npz"), estimates=np.column_stack(estimates),
             probabilities=probabilities, bins=labels, stats=stats.astype(np.float32))
    valid = np.load(cache / "labels.npz")["holdout"]
    if stage == "dev":
        mae = np.mean(np.abs(estimates[1][gold[valid]] - stats[valid, 1])) / 365.25
        print(f"Holdout median-date MAE {mae:.2f} years.", flush=True)
