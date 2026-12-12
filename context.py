"""Learn word mention rates and compare a query with multiple metadata views."""

import gc

import numpy as np
from numba import njit, prange
from sklearn.preprocessing import normalize

from common import sparse
from features import csr_tuple, normalize_by_query
from lexicon import frequencies, indicator, weights
from retrieve import rows_for


def probabilities(refs, gold, terms, queries):
    ref_docs = gold[refs]
    observed = indicator(terms[ref_docs])
    historical = indicator(queries[refs])
    agreement = np.asarray(observed.multiply(historical).sum(axis=0)).ravel()
    doc_freq = frequencies(observed)
    review_freq = frequencies(historical)
    prevalence = (review_freq + 0.5) / (len(refs) + 1)
    posterior = (agreement + 0.55 + 3 * prevalence) / (doc_freq + 5)
    lift = np.log(posterior / prevalence).clip(0, 10)
    evidence = (np.log1p(-prevalence) - np.log1p(-posterior)).clip(0, 4)
    return lift.astype(np.float32), evidence.astype(np.float32)


@njit(cache=True, parallel=True)
def term_support(candidates, queries, titles, row_vectors, vectors, indices, stats):
    left_ptr, left_id, left_count = queries
    title_ptr, title_id, _ = titles
    lift, missing, review_idf, doc_idf, pairs = stats
    size, width = candidates.shape
    features = np.zeros((size, width, 19), np.float32)
    for shard in prange(8):
        seen = np.zeros(len(review_idf), np.float32)
        local = np.zeros(len(review_idf), np.float32)
        similarity = np.full(len(review_idf), -2.0, np.float32)
        for row in range(shard, size, 8):
            for idx in range(left_ptr[row], left_ptr[row + 1]):
                seen[left_id[idx]] = left_count[idx]
            for col in range(width):
                item = candidates[row, col]
                for pos in range(title_ptr[item], title_ptr[item + 1]):
                    term = title_id[pos]
                    local[term] += 1
                    if indices[term] != -1 and similarity[term] == -2:
                        similarity[term] = np.dot(vectors[indices[term]], row_vectors[row])
            for col in range(width):
                item = candidates[row, col]
                dest = features[row, col]
                count = 0
                for pos in range(title_ptr[item], title_ptr[item + 1]):
                    term = title_id[pos]
                    if pairs[term]:
                        if seen[term] > 0:
                            dest[0] += lift[term]
                        continue
                    local_weight = np.log((width + 1) / (local[term] + 0.5))
                    if seen[term] > 0:
                        scale = np.log1p(seen[term])
                        dest[1] += lift[term]
                        dest[2] += lift[term] * scale
                        dest[3] += local_weight * lift[term] * scale
                        dest[4] = max(dest[4], lift[term] * scale)
                        dest[5] += local_weight * missing[term]
                        dest[6] = max(dest[6], local_weight * scale * lift[term])
                        dest[7] += review_idf[term] - doc_idf[term]
                    else:
                        dest[8] += missing[term]
                        dest[9] = max(dest[9], missing[term])
                        dest[10] += local_weight * missing[term]
                        dest[11] += lift[term] * missing[term]
                    if indices[term] != -1:
                        value = similarity[term]
                        dest[12] += value
                        dest[13] += value * missing[term]
                        dest[14] = max(dest[14], value)
                        dest[15] += max(value, 0.0) ** 2
                        dest[16] += local_weight * value
                        dest[17] += max(value, 0.0) * local_weight * missing[term]
                        dest[18] += max(value, 0.0) * (seen[term] == 0)
                        count += 1
                dest[12] /= max(count, 1)
                dest[15] /= max(count, 1)
            for idx in range(left_ptr[row], left_ptr[row + 1]):
                seen[left_id[idx]] = 0
            for col in range(width):
                item = candidates[row, col]
                for pos in range(title_ptr[item], title_ptr[item + 1]):
                    term = title_id[pos]
                    local[term] = 0
                    similarity[term] = -2.0
    return features


def context_features(cache, stage):
    source = cache / "simulation" if stage == "mixed" else cache
    rows, refs = rows_for(source, stage)
    labels = np.load(cache / "labels.npz")
    anchors = labels["anchors"] if stage != "full" else refs
    gold = labels["target"]
    candidates = np.load(source / (stage + "_retrieval.npz"))["candidates"]
    queries = sparse(source, "all_reviews")
    titles = sparse(cache, "title")
    linked_queries = sparse(cache, "all_reviews") if stage == "mixed" else queries
    lift, missing = probabilities(anchors, gold, titles, linked_queries)
    del linked_queries
    with np.load(cache / "self_vectors.npz") as learned:
        title, body, docs = learned["title"], learned["body"], learned["docs"]
        views = learned["views"][labels["holdout"], :3] if stage == "mixed" else learned["views"][rows]
    groups = np.ascontiguousarray(normalize(views.mean(1)))
    matrix = normalize(np.load(cache / "self_terms.npy"))
    _, rev_idf, doc_idf, pairs, _, _ = weights(cache)
    indices = np.full(len(rev_idf), -1, dtype=np.int32)
    basis_ids = np.load(cache / "joint_basis.npz")["ids"]
    indices[basis_ids] = np.arange(len(basis_ids))
    term_info = (lift, missing, rev_idf, doc_idf, pairs)
    lexical = term_support(candidates, csr_tuple(queries[rows]), csr_tuple(titles),
                           groups, np.ascontiguousarray(matrix), indices, term_info)
    del queries, titles, matrix
    gc.collect()
    features = np.lib.format.open_memmap(source / (stage + "_context.npy"), mode="w+",
                                         dtype=np.float32, shape=(*candidates.shape, 39))
    features[:, :, :19] = lexical
    for idx, col in enumerate([1, 2, 3, 4, 6]):
        features[:, :, 19 + idx] = normalize_by_query(lexical[:, :, col])
    for start in range(0, len(rows), 256):
        span = slice(start, start + 256)
        for order, field in enumerate([docs, title, body]):
            selected = field[candidates[span]]
            scores = np.matmul(views[span], selected.transpose(0, 2, 1))
            overall = np.einsum("id,ijd->ij", groups[span], selected)
            offset = 24 + 5 * order
            features[span, :, offset:offset+5] = np.stack(
                (overall, normalize_by_query(overall), scores.max(1), scores.mean(1), scores.min(1)), 2)
    features.flush()
    print(f"{stage} added {features.shape[2]} contextual features.", flush=True)
