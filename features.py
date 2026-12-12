"""Feature extraction for query-dependent, field-aware product ranking."""

import gc

import numpy as np
from numba import njit, prange

from common import sparse, write_json
from lexicon import weights
from retrieve import rows_for


FIELD_NAMES = [
    "matches", "rarity", "peak", "pair_total", "pair_peak", "repeated", "tfidf",
    "query_idf", "doc_idf", "shared_idf", "rare_coverage", "mass_coverage", "votes",
    "vote_peak", "vote_mass", "numbers", "codes", "local_idf", "specific", "local_peak",
    "number_fraction", "word_fraction", "rare_pair", "multi_specific", "vector_product",
    "support_max", "support_mean", "support_second", "support_min", "unique_clue",
]


def csr_tuple(matrix):
    matrix.sort_indices()
    return matrix.indptr, matrix.indices, matrix.data


@njit(cache=True, parallel=True)
def match_fields(candidates, query, votes, individual, field, metadata):
    query_ptr, query_ids, query_tf = query
    _, _, group_votes = votes
    individual_ptr, individual_ids, individual_tf = individual
    field_ptr, field_ids, field_tf = field
    rarity, review_idf, doc_idf, pairs, digits, codes = metadata
    height, width = candidates.shape
    output = np.zeros((height, width, 30), np.float32)
    for shard in prange(8):
        position = np.full(len(rarity), -1, np.int32)
        for row in range(shard, height, 8):
            start, end = query_ptr[row], query_ptr[row + 1]
            size = end - start
            local = np.zeros(size, np.float32)
            per_review = np.zeros((size, 5), np.float32)
            for offset in range(size):
                position[query_ids[start + offset]] = offset
            for review in range(5):
                point = 5 * row + review
                for index in range(individual_ptr[point], individual_ptr[point + 1]):
                    offset = position[individual_ids[index]]
                    per_review[offset, review] = 1.0 + np.log(individual_tf[index])
            for column in range(width):
                item = candidates[row, column]
                for index in range(field_ptr[item], field_ptr[item + 1]):
                    offset = position[field_ids[index]]
                    if offset >= 0:
                        local[offset] += 1
            for offset in range(size):
                local[offset] = np.log((width + 1.0) / (local[offset] + 0.5))
            for column in range(width):
                item = candidates[row, column]
                dest = output[row, column]
                support = np.zeros(5, np.float32)
                total_mass, number_count, word_count, rare_total = 0.0, 0.0, 0.0, 0.0
                for index in range(field_ptr[item], field_ptr[item + 1]):
                    term = field_ids[index]
                    value = rarity[term]
                    if not pairs[term]:
                        word_count += 1
                        total_mass += value
                        rare_total += min(doc_idf[term], review_idf[term])
                        if digits[term]:
                            number_count += 1
                    offset = position[term]
                    if offset < 0:
                        continue
                    count = query_tf[start + offset]
                    mentions = group_votes[start + offset]
                    weight = (1 + np.log(count)) * (1 + 0.25 * (mentions - 1))
                    intensity = 1 + np.log(field_tf[index])
                    local_value = local[offset]
                    dest[6] += value * weight * intensity
                    dest[17] += local_value * value * weight
                    dest[19] = max(dest[19], local_value * value)
                    dest[24] += value * weight * field_tf[index] / (1.5 + field_tf[index])
                    for review in range(5):
                        support[review] += value * per_review[offset, review]
                    if pairs[term]:
                        dest[3] += value * weight
                        dest[4] = max(dest[4], value)
                        dest[22] += value * local_value
                        continue
                    dest[0] += 1
                    dest[1] += value
                    dest[2] = max(dest[2], value)
                    dest[5] += value * (mentions >= 2)
                    dest[7] += review_idf[term] * weight
                    dest[8] += doc_idf[term] * weight
                    dest[9] += min(doc_idf[term], review_idf[term])
                    dest[12] += mentions
                    dest[13] = max(dest[13], mentions * value)
                    dest[14] += mentions * value
                    dest[15] += digits[term]
                    dest[16] += codes[term]
                    dest[18] += local_value * value
                    dest[23] += local_value * value * (mentions >= 2)
                    dest[29] = max(dest[29], value * local_value * weight)
                dest[10] = dest[9] / (rare_total + 0.01)
                dest[11] = dest[1] / (total_mass + 0.01)
                dest[20] = dest[15] / max(1.0, number_count)
                dest[21] = dest[0] / max(1.0, word_count)
                support.sort()
                dest[25] = support[4]
                dest[26] = support.mean()
                dest[27] = support[3]
                dest[28] = support[0]
            for offset in range(size):
                position[query_ids[start + offset]] = -1
    return output


def normalize_by_query(values):
    return values / values.max(axis=1, keepdims=True).clip(1e-6)


def field_features(cache, stage):
    rows, _ = rows_for(cache, stage)
    candidates = np.load(cache / (stage + "_retrieval.npz"))["candidates"]
    input_ids = sparse(cache, "all_reviews")[rows]
    votes = sparse(cache, "votes")[rows]
    assert np.array_equal(input_ids.indices, votes.indices)
    review_rows = (5 * rows[:, None] + np.arange(5)).ravel()
    individual = sparse(cache, "individual")[review_rows]
    details = weights(cache)
    for name in ["title", "copy", "brand"]:
        field = sparse(cache, name)
        results = match_fields(candidates, csr_tuple(input_ids), csr_tuple(votes),
                               csr_tuple(individual), csr_tuple(field), details)
        if name == "brand":
            results = results[:, :, [0, 2, 6, 11, 13, 16, 19, 21, 29]].copy()
        np.save(cache / f"{stage}_{name}_matches.npy", results)
        print(f"{stage} extracted {name} evidence.", flush=True)
        del results, field
        gc.collect()


def feature_arrays(cache, stage):
    rows, _ = rows_for(cache, stage)
    with np.load(cache / (stage + "_retrieval.npz")) as retrieval:
        scores, candidates = retrieval["scores"], retrieval["candidates"]
    with np.load(cache / (stage + "_vectors.npz")) as vectors:
        docs = vectors["docs"]
        if stage == "mixed":
            views = vectors["views"]
        else:
            views = vectors["views"][rows if stage == "dev" else rows - 20000]
    with np.load(cache / (stage + "_era.npz")) as age:
        stats, estimates = age["stats"][rows], age["estimates"]
        probabilities, bins = age["probabilities"], age["bins"][rows]
    style = np.load(cache / "doc_style.npy")
    fields = {name: np.load(cache / f"{stage}_{name}_matches.npy", mmap_mode="r")
              for name in ("title", "copy", "brand")}
    for start in range(0, len(rows), 384):
        span = slice(start, min(start + 384, len(rows)))
        items = candidates[span]
        features = {}
        for idx, name in enumerate(["cos", "dot", "joint", "dense", "fusion"]):
            values = scores[span, :, idx]
            features[name] = values
            features[name + "_relative"] = normalize_by_query(values)
        dense_scores = np.matmul(views[span], docs[items].transpose(0, 2, 1))
        dense_scores.sort(axis=1)
        for idx in range(5):
            features[f"dense_view_{idx}"] = dense_scores[:, idx, :]
        features["dense_view_mean"] = dense_scores.mean(1)
        features["dense_view_std"] = dense_scores.std(1)
        for name, matrix in fields.items():
            positions = range(len(FIELD_NAMES)) if name != "brand" else [0, 2, 6, 11, 13, 16, 19, 21, 29]
            for source, idx in enumerate(positions):
                values = matrix[span, :, source]
                features[name + "_" + FIELD_NAMES[idx]] = values
                if idx in [1, 6, 14, 17, 23, 27] and name != "brand":
                    features[name + "_" + FIELD_NAMES[idx] + "_relative"] = normalize_by_query(values)
        for index in [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 21, 23, 30, 35, 38]:
            features[f"style_{index}"] = style[items, index]
        for idx in range(stats.shape[1]):
            features[f"group_{idx}"] = np.broadcast_to(stats[span, idx, None], items.shape)
        for idx in range(4):
            value = estimates[items, idx]
            diff = value - stats[span, idx, None]
            features[f"estimated_{idx}"] = value
            features[f"date_delta_{idx}"] = diff
            features[f"date_abs_{idx}"] = np.abs(diff)
        features["era_probability"] = probabilities[items, bins[span, None]]
        features["era_confidence"] = probabilities.max(axis=1)[items]
        features["era_compatibility"] = features["era_probability"] / features["era_confidence"]
        yield span, list(features), np.stack(list(features.values()), axis=2).astype(np.float32)


def build_features(cache, stage):
    field_features(cache, stage)
    rows, _ = rows_for(cache, stage)
    for span, names, values in feature_arrays(cache, stage):
        if span.start == 0:
            write_json(cache / "features.json", names)
            result = np.lib.format.open_memmap(cache / (stage + "_features.npy"), mode="w+",
                                                dtype=np.float32, shape=(len(rows), *values.shape[1:]))
        result[span] = values
    result.flush()
    print(f"Prepared {result.shape} ranking features.", flush=True)
