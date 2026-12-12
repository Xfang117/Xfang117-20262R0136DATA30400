"""Train cold-start probability and listwise ranking trees."""

import gc

import numpy as np
import xgboost as xgb
from scipy.special import softmax

from common import SEED
from retrieve import rows_for


def tree_params():
    return {"tree_method": "hist", "max_bin": 128, "max_depth": 6, "eta": 0.085, "lambda": 2.0,
            "subsample": 0.85, "colsample_bytree": 0.73, "min_child_weight": 5,
            "seed": SEED, "nthread": 6, "verbosity": 0}


def make_dmatrix(features, target):
    return xgb.QuantileDMatrix(features, label=target.astype(np.float32), nthread=6, max_bin=128)


def train_trees(values, labels, listwise=False, rounds=205, seed=SEED):
    params = tree_params()
    params["seed"] = seed
    if listwise:
        has_gold = labels.any(1)
        target = labels[has_gold]
        training = values[has_gold].reshape(-1, values.shape[-1])
        matrix = make_dmatrix(training, target.ravel())
        del training

        def objective(predictions, dataset):
            prob = softmax(predictions.reshape(target.shape), axis=1)
            return (prob - target).ravel(), (2 * prob * (1 - prob)).ravel()

        params.update(eta=0.105, min_child_weight=3, max_depth=5, base_score=0.0)
        return xgb.train(params, matrix, num_boost_round=rounds, obj=objective)
    params.update(objective="binary:logistic")
    matrix = make_dmatrix(values.reshape(-1, values.shape[-1]), labels.ravel())
    return xgb.train(params, matrix, num_boost_round=rounds)


def predict_values(model, values):
    output = np.empty(values.shape[:2], np.float32)
    for start in range(0, len(values), 384):
        span = slice(start, start + 384)
        batch = np.ascontiguousarray(values[span].reshape(-1, values.shape[-1]))
        output[span] = model.inplace_predict(batch, predict_type="margin").reshape(output[span].shape)
    return output


def top_ten(candidates, scores):
    order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    return np.take_along_axis(candidates, order, axis=1)


def accuracy(predictions, gold):
    relevant = predictions == gold[:, None]
    hits = relevant.any(axis=1)
    return dict(hits=int(hits.sum()), recall_at_10=float(hits.mean()),
                recall_at_1=float(relevant[:, 0].mean()),
                mrr_at_10=float((hits / (relevant.argmax(1) + 1)).mean()))


def score_trees(cache, stage, variant):
    source = cache / "simulation" if stage == "mixed" else cache
    labels = np.load(cache / "labels.npz")
    target = labels["target"]
    cal = len(labels["calibration"])
    rows, refs = rows_for(source, stage)
    with np.load(source / (stage + "_retrieval.npz")) as retrieval:
        candidates, raw = retrieval["candidates"], retrieval["scores"]
    settings = {"cold": (1, 90, 205), "rich": (2, 85, 210), "graph": (3, 80, 215)}
    count, depth, rounds = settings[variant]
    suffixes = ("features", "context", "bridge")[:count]
    arrays = [np.load(source / f"{stage}_{suffix}.npy", mmap_mode="r") for suffix in suffixes]
    results = {}
    for index, name in enumerate(("point", "listwise")):
        path = cache / f"{variant}_{name}.ubj"
        if stage == "dev":
            linked = np.isin(candidates[:cal], target[refs])
            fusion = np.where(linked, -np.inf, raw[:cal, :, 4])
            order = np.argsort(-fusion, axis=1, kind="stable")[:, :depth]
            chosen = np.arange(cal)[:, None]
            hits = candidates[chosen, order] == target[rows[:cal], None]
            matrix = np.concatenate([values[chosen, order] for values in arrays], axis=2)
            seed = SEED + 1 + index if variant == "rich" else SEED
            model = train_trees(matrix, hits, listwise=index == 1, rounds=rounds, seed=seed)
            model.save_model(path)
            del matrix
            gc.collect()
        else:
            model = xgb.Booster(params={"nthread": 6})
            model.load_model(path)
        scores = np.empty(candidates.shape, np.float32)
        for start in range(0, len(rows), 384):
            span = slice(start, start + 384)
            block = np.concatenate([values[span] for values in arrays], axis=2)
            scores[span] = predict_values(model, block)
        results[name] = scores
        if stage == "dev":
            ranking = top_ten(candidates[cal:], scores[cal:])
            print(variant, name, accuracy(ranking, target[rows[cal:]]), flush=True)
    np.savez(source / f"{stage}_{variant}.npz", **results)
