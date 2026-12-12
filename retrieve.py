"""Generate candidates from the catalog and linked training reviews."""

import numpy as np
import scipy.sparse as sp
from numba import njit, prange
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from common import SEED, sparse, top_indices


def rows_for(cache, stage):
    if stage == "mixed":
        with np.load(cache / "mixed_labels.npz") as partition:
            return partition["rows"], partition["refs"]
    with np.load(cache / "labels.npz") as labels:
        if stage == "dev":
            return np.r_[labels["calibration"], labels["holdout"]], labels["anchors"]
        return np.arange(20000, 39858), np.arange(20000)


def local_svd(cache):
    from lexicon import weights

    _, rev_idf, doc_idf, pairs, _, _ = weights(cache)
    ids = np.flatnonzero(((rev_idf < 9.0) | (doc_idf < 8.8)) &
                         (~pairs | ((rev_idf < 7.6) & (doc_idf < 7.9))))
    matrix = sp.vstack([sparse(cache, "meta_cos")[:, ids], sparse(cache, "query_cos")[:, ids]])
    matrix = normalize(matrix, copy=False)
    svd = TruncatedSVD(n_components=288, n_iter=5, n_oversamples=20, random_state=SEED)
    vectors = svd.fit_transform(matrix)
    np.savez(cache / "joint_basis.npz", ids=ids,
             projection=np.ascontiguousarray(svd.components_.T / svd.singular_values_ ** 0.55))
    vectors /= svd.singular_values_ ** 0.55
    np.save(cache / "joint.npy", normalize(vectors, copy=False))
    print(f"Joint SVD fitted on {matrix.shape[0]:,} rows by {matrix.shape[1]:,} features.", flush=True)


@njit(parallel=True, cache=True)
def _postings(left_ptr, left_id, left_val, right_ptr, right_id, right_val, width):
    rows = len(left_ptr) - 1
    result = np.zeros((rows, width), np.float32)
    for row in prange(rows):
        for pos in range(left_ptr[row], left_ptr[row + 1]):
            term = left_id[pos]
            value = left_val[pos]
            for other in range(right_ptr[term], right_ptr[term + 1]):
                result[row, right_id[other]] += value * right_val[other]
    return result


def search(left, inverted):
    return _postings(left.indptr, left.indices, left.data, inverted.indptr,
                     inverted.indices, inverted.data, inverted.shape[1])


def filtered_index(cache, key, rows=None, keep=None):
    matrix = sparse(cache, key)
    if rows is not None:
        matrix = matrix[rows]
    if keep is not None:
        matrix.data[~keep[matrix.indices]] = 0
    matrix.eliminate_zeros()
    return matrix


def embeddings(cache, stage):
    from encoder import encode

    prefix = "train" if stage == "dev" else "test"
    with np.load(cache / (stage + "_encoder.npz")) as params:
        terms, projection = params["terms"], params["projection"]
    docs = encode(sparse(cache, "doc_dense"), terms)
    groups = encode(sparse(cache, prefix + "_dense"), terms, projection)
    views = encode(sparse(cache, prefix + "_review_dense"), terms, projection)
    views = views.reshape(len(groups), 5, -1)
    groups = normalize(0.7 * groups + 0.3 * views.mean(axis=1), copy=False)
    np.savez(cache / (stage + "_vectors.npz"), docs=docs, groups=groups, views=views)


def divide_by_peak(scores):
    return scores / np.maximum(scores.max(axis=1, keepdims=True), 1e-7)


def ranked_inputs(cache, stage):
    rows, refs = rows_for(cache, stage)
    gold = np.load(cache / "labels.npz")["target"]
    with np.load(cache / "word_stats.npz") as stats:
        keep = (stats["rev"] < 11000) & (stats["doc"] < 17500)
        keep_rr = stats["rev"] < 4500
    query_cos = filtered_index(cache, "query_cos", rows, keep)
    meta_cos = filtered_index(cache, "meta_cos").T.tocsr()
    query_dot = filtered_index(cache, "query_dot", rows, keep)
    meta_dot = filtered_index(cache, "meta_dot").T.tocsr()
    rev_left = filtered_index(cache, "review_cos", rows, keep_rr)
    rev_right = filtered_index(cache, "review_cos", refs).T.tocsr()
    joint = np.load(cache / "joint.npy", mmap_mode="r")
    sv_docs, sv_queries = joint[:50000], joint[50000:]
    with np.load(cache / (stage + "_vectors.npz")) as vec:
        dense_docs = vec["docs"]
        dense_q = vec["groups"][rows if stage == "dev" else rows - 20000] if stage != "mixed" else vec["groups"]
    ref_docs = gold[refs]
    for start in range(0, len(rows), 96):
        stop = min(start + 96, len(rows))
        span = slice(start, stop)
        ids = rows[span]
        cosine = search(query_cos[span], meta_cos)
        raw = search(query_dot[span], meta_dot)
        latent = sv_queries[ids] @ sv_docs.T
        supervised = dense_q[span] @ dense_docs.T
        rr = search(rev_left[span], rev_right)
        rr_latent = sv_queries[ids] @ sv_queries[refs].T
        fusion = (0.31 * divide_by_peak(cosine) + 0.28 * divide_by_peak(raw)
                  + 0.22 * latent + 0.42 * supervised)
        warm = (0.48 * divide_by_peak(rr) + 0.23 * rr_latent + 0.52 * fusion[:, ref_docs])
        yield span, cosine, raw, latent, supervised, fusion, rr, rr_latent, warm


def retrieve(cache, stage):
    rows, refs = rows_for(cache, stage)
    gold = np.load(cache / "labels.npz")["target"]
    ref_docs = gold[refs]
    warm_position = np.full(50000, -1, np.int32)
    warm_position[ref_docs] = np.arange(len(refs))
    width = 190
    candidates = np.empty((len(rows), width), np.int32)
    features = np.zeros((len(rows), width, 8), np.float32)
    examples = np.zeros((len(rows), 4, 10), np.int32)
    for span, cosine, raw, latent, dense, fusion, rr, rr_latent, warm in ranked_inputs(cache, stage):
        standard = top_indices(fusion, 122)
        extra = [top_indices(scores, count) for scores, count in
                 [(cosine, 25), (raw, 25), (dense, 24), (latent, 10)]]
        similar = ref_docs[top_indices(warm, 52)]
        neighbors = ref_docs[top_indices(rr, 22)]
        examples[span] = np.stack([extra[0][:, :10], extra[1][:, :10], extra[2][:, :10],
                                   standard[:, :10]], axis=1)
        for offset, position in enumerate(range(span.start, span.stop)):
            merged = np.concatenate([standard[offset, :80], similar[offset, :32], neighbors[offset],
                                     *(matrix[offset] for matrix in extra), similar[offset, 32:], standard[offset]])
            unique = list(dict.fromkeys(merged))[:width]
            if len(unique) < width:
                pool = top_indices(fusion[offset:offset+1], width)[0]
                unique = list(dict.fromkeys(unique + list(pool)))[:width]
            items = np.sort(np.array(unique, dtype=np.int32))
            candidates[position] = items
            features[position, :, :5] = np.column_stack([array[offset, items] for array in
                                                           (cosine, raw, latent, dense, fusion)])
            indices = warm_position[items]
            mask = indices >= 0
            features[position, mask, 5:] = np.column_stack([array[offset, indices[mask]] for array in
                                                              (rr, rr_latent, warm)])
        if span.start % 2880 == 0:
            print(f"{stage} retrieval {span.stop:,}/{len(rows):,}", flush=True)
    np.savez(cache / (stage + "_retrieval.npz"), candidates=candidates, scores=features,
             baselines=examples)
    if stage != "full":
        valid = slice(-2000, None)
        correct = gold[rows[valid]] if stage == "dev" else gold[np.load(cache / "labels.npz")["holdout"]]
        print("Recall@10", (examples[valid] == correct[:, None, None]).any(2).mean(0),
              "pool", (candidates[valid] == correct[:, None]).any(1).mean(), flush=True)
