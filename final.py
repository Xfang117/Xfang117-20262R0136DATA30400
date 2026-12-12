"""Export ranked test candidates and a reproducible audit of both development protocols."""

import csv
import json

import numpy as np

from boost import accuracy, top_ten
from common import METHODS, SEED, seed_torch, sparse, top_indices, write_json, write_submission
from competition import (HISTORY_WEIGHT, MODEL_WEIGHTS, availability_prior, combine,
                         competitive_scores, metadata_blend)
from encoder import encode
from retrieve import search


def retrieval_baselines(cache, stage):
    prefix = "train" if stage == "dev" else "test"
    rows = np.load(cache / "labels.npz")["holdout"] if stage == "dev" else np.arange(19858)
    sparse_query = sparse(cache, prefix + "_plain")[rows]
    inverted = sparse(cache, "doc_plain").T.tocsr()
    basis = np.load(cache / "lsa_terms.npy")
    dense_docs = encode(sparse(cache, "doc_dense"), basis)
    dense_queries = encode(sparse(cache, prefix + "_dense")[rows], basis)
    predictions = {name: np.empty((len(rows), 10), np.int32) for name in ("bm25", "lsa")}
    for start in range(0, len(rows), 96):
        span = slice(start, start + 96)
        predictions["bm25"][span] = top_indices(search(sparse_query[span], inverted), 10)
        predictions["lsa"][span] = top_indices(dense_queries[span] @ dense_docs.T, 10)
    return predictions


def rank(cache, stage, weight=HISTORY_WEIGHT):
    pool, baselines, variants, metadata, histories = combine(cache, stage)
    joint = metadata + weight * histories.mean(axis=2)
    unused = availability_prior(cache, stage, pool, joint)
    final = competitive_scores(pool, joint, unused)
    predictions = {
        "joint_lexical": baselines[:, 0],
        "dense_ltr": baselines[:, 2],
        "fusion": baselines[:, 3],
        "metadata": top_ten(pool, metadata),
        "history": top_ten(pool, joint),
        "final": top_ten(pool, final),
    }
    details = {label: top_ten(pool, scores) for label, scores in
               zip(("trees", "context", "graph"), variants)}
    if stage != "mixed":
        predictions.update(retrieval_baselines(cache, stage))
    return predictions, details, pool, metadata, histories, final, variants


def paired_comparison(new, old, correct):
    improved = (new == correct[:, None]).any(1)
    baseline = (old == correct[:, None]).any(1)
    diff = improved.astype(np.int8) - baseline.astype(np.int8)
    rng = np.random.default_rng(SEED)
    samples = [diff[rng.integers(len(diff), size=(100, len(diff)))].mean(1) for _ in range(100)]
    return {"gained": int((diff == 1).sum()), "lost": int((diff == -1).sum()),
            "delta": float(diff.mean()), "paired_95": np.quantile(samples, [0.025, 0.975]).tolist()}


def score_protocol(cache, stage, out, ids):
    labels = np.load(cache / "labels.npz")
    rows = labels["holdout"]
    correct = labels["target"][rows]
    predictions, variants, pool, metadata, histories, final, components = rank(cache, stage)
    ranks = np.argsort(-final, axis=1, kind="stable")
    ordered = np.take_along_axis(pool, ranks, axis=1)
    pool_hits = ordered == correct[:, None]
    in_pool = pool_hits.any(axis=1)
    methods = {key: accuracy(prediction, correct) for key, prediction in predictions.items()}
    tuning = {}
    for weight in (0.50, 0.75, 1.0, 1.25, 1.50):
        values = metadata + weight * histories.mean(2)
        logits = competitive_scores(pool, values, availability_prior(cache, stage, pool, values))
        tuning[f"{weight:.2f}"] = accuracy(top_ten(pool, logits), correct)
    blends = {}
    for weights in ((0.20, 0.40, 0.40), MODEL_WEIGHTS, (0, 0, 1)):
        values = metadata_blend(components, weights) + HISTORY_WEIGHT * histories.mean(2)
        logits = competitive_scores(pool, values, availability_prior(cache, stage, pool, values))
        blends["/".join(str(round(100 * member)) for member in weights)] = accuracy(top_ten(pool, logits), correct)
    report = {
        "queries": len(rows), "pool_hits": int(in_pool.sum()), "methods": methods, "history_grid": tuning,
        "ensemble_grid": blends,
        "metadata_variants": {key: accuracy(pred, correct) for key, pred in variants.items()},
        "paired_against_fusion": paired_comparison(predictions["final"], predictions["fusion"], correct),
        "paired_against_metadata": paired_comparison(predictions["final"], predictions["metadata"], correct),
    }
    if stage == "mixed":
        known = np.load(cache / "simulation/mixed_labels.npz")["warm"]
        strata = {"with_history": known, "without_history": ~known}
    else:
        known = np.zeros(len(rows), bool)
        freq = np.bincount(labels["category"])[labels["category"][rows]]
        strata = {str(count): freq == count for count in np.unique(freq)}
    report["strata"] = {key: {"size": int(mask.sum()),
                              "methods": {name: accuracy(pred[mask], correct[mask])
                                          for name, pred in predictions.items()}}
                         for key, mask in strata.items()}
    with (out / f"{stage}_rankings.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["query_id", "gold_item_id", "has_history", "gold_pool_rank"] +
                        [name + "_rank_at_10" for name in predictions] +
                        [f"item_id_{index}" for index in range(1, 11)])
        for pos, row in enumerate(rows):
            product_id = ids["catalog"][correct[pos]]
            found = []
            for pred in predictions.values():
                rank_index = np.flatnonzero(pred[pos] == correct[pos])
                found.append(int(rank_index[0]) + 1 if len(rank_index) else "")
            pool_rank = int(pool_hits[pos].argmax()) + 1 if in_pool[pos] else ""
            items = [ids["catalog"][index] for index in predictions["final"][pos]]
            writer.writerow([ids["train"][row], product_id, int(known[pos]), pool_rank] + found + items)
    print(stage, methods["final"], flush=True)
    return report


def export(cache, out):
    seed_torch()
    out.mkdir(parents=True, exist_ok=True)
    ids = json.loads((cache / "ids.json").read_text(encoding="utf8"))
    report = {"seed": SEED, "selected": "final", "history_weight": HISTORY_WEIGHT, "metadata_weights": MODEL_WEIGHTS,
              "catalog_size": len(ids["catalog"]), "test_size": len(ids["test"])}
    for stage in ("dev", "mixed"):
        report[stage] = score_protocol(cache, stage, out, ids)
    write_json(out / "validation.json", report)
    predictions = rank(cache, "full", report["history_weight"])[0]
    for key in METHODS:
        path = out / "comparisons" / key / "2026952949_final.csv"
        write_submission(path, ids["test"], ids["catalog"], predictions[key])
    write_submission(out / "2026952949_final.csv", ids["test"], ids["catalog"], predictions["final"])
    print(f"Exported {len(ids['test']):,} rows for each of {len(predictions)} methods.", flush=True)
