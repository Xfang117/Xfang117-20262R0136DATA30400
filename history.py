"""Estimate the additional evidence supplied by a separate review history."""

import gc

import numpy as np
import scipy.sparse as sp
from numba import njit, prange
from sklearn.preprocessing import normalize

from common import sparse, top_indices
from lexicon import column_scale, weights
from prepare import log_tf
from retrieve import rows_for, search


def partial_matrix(individual, rows, positions):
    chosen = (rows[:, None] * 5 + np.asarray(positions)).ravel()
    selected = individual[chosen]
    group_size = len(positions)
    pool = sp.csr_matrix((np.ones(len(chosen), np.float32), np.arange(len(chosen)),
                          np.arange(0, len(chosen) + 1, group_size)), shape=(len(rows), len(chosen)))
    counts = (pool @ selected).tocsr()
    counts.sort_indices()
    return counts


def summary(info):
    dates = np.sort(info[:, :, 0], axis=1)
    return np.column_stack([dates[:, 0], dates[:, -1], dates.mean(1), np.ptp(dates, axis=1),
                            info[:, :, 1].mean(1), info[:, :, 2].mean(1),
                            np.log1p(info[:, :, 3]).mean(1), np.log1p(info[:, :, 4]).mean(1),
                            (info[:, :, 1] <= 2).mean(1)]).astype(np.float32)


def compressed(matrix):
    matrix.sort_indices()
    return matrix.indptr, matrix.indices, matrix.data


@njit(parallel=True, cache=True)
def _compare(reference, review, query_ids, reference_ids, meta_ids, docs, rarity, pair, number):
    ref_ptr, ref_term, ref_val = reference
    rev_ptr, rev_term, rev_val = review
    doc_ptr, doc_term, doc_val = docs
    height, width = reference_ids.shape
    values = np.zeros((height, width, 24), np.float32)
    for shard in prange(8):
        present = np.zeros(len(rarity), np.float32)
        other = np.zeros(len(rarity), np.float32)
        for row in range(shard, height, 8):
            query = query_ids[row]
            for pos in range(rev_ptr[query], rev_ptr[query + 1]):
                present[rev_term[pos]] = rev_val[pos]
            for col in range(width):
                ref = reference_ids[row, col]
                doc = meta_ids[row, col]
                out = values[row, col]
                for pos in range(ref_ptr[ref], ref_ptr[ref + 1]):
                    term = ref_term[pos]
                    other[term] = ref_val[pos]
                    left = present[term]
                    if left == 0:
                        continue
                    right = ref_val[pos]
                    weight = rarity[term]
                    product = left * right
                    out[10] += product
                    out[11] += min(left, right)
                    out[12] = max(out[12], product)
                    if pair[term]:
                        out[13] += weight
                        out[14] = max(out[14], weight)
                        out[15] += product
                    else:
                        out[16] += weight
                        out[17] = max(out[17], weight)
                        out[18] += number[term]
                        out[19] += weight * weight
                        out[20] += left
                        out[21] += right
                for pos in range(doc_ptr[doc], doc_ptr[doc + 1]):
                    term = doc_term[pos]
                    left = present[term]
                    right = other[term]
                    word = doc_val[pos]
                    if left > 0:
                        out[0] += left * word
                        out[1] = max(out[1], left * word)
                        out[2] += word
                        out[3] = max(out[3], rarity[term])
                    if right > 0:
                        out[4] += right * word
                        out[5] = max(out[5], right * word)
                        out[6] += word
                        if left > 0:
                            out[7] += word * left * right
                            out[8] = max(out[8], left * right * word)
                            out[9] += word
                            out[22] += left * right
                            out[23] += rarity[term]
                for pos in range(ref_ptr[ref], ref_ptr[ref + 1]):
                    other[ref_term[pos]] = 0
            for pos in range(rev_ptr[query], rev_ptr[query + 1]):
                present[rev_term[pos]] = 0
    return values


BASE_DIM = 15


def compare_groups(left, right, stats_left, stats_right, docs, query_ids, ref_ids, item_ids, term_data, style):
    rarity, pairs, digits = term_data
    overlap = _compare(compressed(right), compressed(left), query_ids, ref_ids, item_ids,
                       compressed(docs), rarity, pairs, digits)
    first = stats_left[query_ids, None, :]
    second = stats_right[ref_ids]
    start = np.minimum(first[:, :, 0], second[:, :, 0])
    end = np.maximum(first[:, :, 1], second[:, :, 1])
    spread = end - start + 1
    gap = np.maximum(first[:, :, 0], second[:, :, 0]) - np.minimum(first[:, :, 1], second[:, :, 1])
    distance = np.abs(first[:, :, 2] - second[:, :, 2])
    duration = first[:, :, 3] + second[:, :, 3] + 2
    joint = np.concatenate([
        overlap[:, :, :4], np.broadcast_to(first[:, :, [0, 1, 3, 4, 5, 7]], (*ref_ids.shape, 6)),
        style[item_ids], overlap[:, :, 4:], second,
        np.abs(first - second),
        np.stack([spread, gap, gap / spread, distance / duration, distance / spread,
                  np.abs(first[:, :, 0] - second[:, :, 0]) / spread,
                  np.abs(first[:, :, 1] - second[:, :, 1]) / spread,
                  np.abs(np.log1p(first[:, :, 3]) - np.log1p(second[:, :, 3])),
                  overlap[:, :, 10] - overlap[:, :, 22]], axis=2)
    ], axis=2)
    return joint.astype(np.float32)


def text_profile(matrix, review_weights):
    values = column_scale(log_tf(matrix), review_weights)
    values.eliminate_zeros()
    return normalize(values, copy=False)


def history_index(cache):
    joint, rev_idf, _, pairs, digits, _ = weights(cache)
    weight = rev_idf ** 1.12 * np.where(pairs, 0.45, 1)
    weight[rev_idf < 1.10] = 0
    docs = sparse(cache, "meta_cos")
    style = np.load(cache / "doc_style.npy")[:, [0, 1, 2, 4, 10]]
    return (rev_idf, pairs, digits), weight, docs, style


def make_training(cache):
    from boost import train_trees

    labels = np.load(cache / "labels.npz")
    gold = labels["target"]
    rows = np.sort(np.r_[labels["anchors"], labels["calibration"]])
    info = np.load(cache / "info.npy")
    individual = sparse(cache, "individual")
    term_data, weight, docs, style = history_index(cache)
    query_parts = (0, 1, 2)
    ref_parts = (3, 4)
    query_counts = partial_matrix(individual, rows, query_parts)
    ref_counts = partial_matrix(individual, rows, ref_parts)
    del individual
    left = text_profile(query_counts, weight)
    right = text_profile(ref_counts, weight)
    del query_counts, ref_counts
    query_stats = summary(info[rows][:, query_parts])
    ref_stats = summary(info[rows][:, ref_parts])
    inverted = docs[gold[rows]].T.tocsr()
    size = 55
    ref_ids = np.empty((len(rows), size), np.int32)
    for start in range(0, len(rows), 128):
        span = slice(start, min(len(rows), start + 128))
        output = search(left[span], inverted)
        ref_ids[span] = top_indices(output, size)
    del inverted
    training = compare_groups(left, right, query_stats, ref_stats, docs, np.arange(len(rows)), ref_ids,
                              gold[rows[ref_ids]], term_data, style)
    matches = ref_ids == np.arange(len(rows))[:, None]
    print(f"History simulation with {len(rows)} groups and {matches.sum()} retrieved links.", flush=True)
    del docs, left, right
    gc.collect()
    for key, count in [("base", BASE_DIM), ("extra", training.shape[-1])]:
        model = train_trees(np.ascontiguousarray(training[:, :, :count]), matches, rounds=142)
        model.save_model(cache / f"history_{key}.ubj")
        print(f"Trained {key} with {count} features.", flush=True)


def load_models(cache):
    import xgboost as xgb

    result = []
    for key in ("base", "extra"):
        model = xgb.Booster(params={"nthread": 5})
        model.load_model(cache / f"history_{key}.ubj")
        result.append(model)
    return result


def contrast(models, features):
    from boost import predict_values

    prior = predict_values(models[0], features[:, :, :BASE_DIM])
    joint = predict_values(models[1], features)
    return joint - prior


def score_history(cache, stage):
    rows, refs = rows_for(cache, stage)
    labels = np.load(cache / "labels.npz")
    gold = labels["target"]
    items = np.load(cache / (stage + "_retrieval.npz"))["candidates"]
    reverse = np.full(50000, -1, np.int32)
    reverse[gold[refs]] = np.arange(len(refs))
    ref_ids = reverse[items]
    info = np.load(cache / "info.npy")
    profiles = sparse(cache, "individual")
    term_data, weight, docs, style = history_index(cache)
    models = load_models(cache)
    views = 1 if stage == "mixed" else 5
    adjustments = np.zeros((*items.shape, views), dtype=np.float32)
    for step in range(views):
        query_parts = [(step + delta) % 5 for delta in (0, 1, 2)]
        ref_parts = [3, 4] if stage == "mixed" else [(2 * step + delta) % 5 for delta in (0, 2)]
        left = text_profile(partial_matrix(profiles, rows, query_parts), weight)
        right = text_profile(partial_matrix(profiles, refs, ref_parts), weight)
        query_stats = summary(info[rows][:, query_parts])
        ref_stats = summary(info[refs][:, ref_parts])
        for start in range(0, len(rows), 512):
            span = slice(start, min(start + 512, len(rows)))
            row, col = np.nonzero(ref_ids[span] >= 0)
            pair_features = compare_groups(left, right, query_stats, ref_stats, docs, row + start,
                                           ref_ids[span][row, col, None], items[span][row, col, None],
                                           term_data, style)
            adjustments[span][row, col, step] = contrast(models, pair_features).ravel()
        print(f"{stage} matched history view {step + 1}/{views}.", flush=True)
        del left, right
    np.save(cache / (stage + "_history.npy"), adjustments)
