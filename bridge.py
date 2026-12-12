"""Propagate leaf and calendar information through training-product neighbors."""

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize

from common import sparse
from retrieve import rows_for


def category_profiles(vectors, reference, labels):
    centers = np.zeros((500, vectors.shape[1]), np.float32)
    np.add.at(centers, labels, reference)
    centers = normalize(centers, copy=False)
    scores = np.empty((len(vectors), 500), np.float32)
    for start in range(0, len(vectors), 256):
        span = slice(start, start + 256)
        docs = vectors[span]
        similarities = docs @ reference.T
        best = np.argpartition(similarities, -36, 1)[:, -36:]
        values = np.take_along_axis(similarities, best, axis=1)
        votes = np.zeros((len(docs), 500), np.float32)
        np.add.at(votes, (np.arange(len(docs))[:, None], labels[best]), softmax(12 * values, axis=1))
        scores[span] = 0.55 * votes + 0.45 * softmax(17 * (docs @ centers.T), axis=1)
    return scores


def calendar(cache, anchors, gold, stats):
    meta = sparse(cache, "meta_cos")
    features = []
    for column in (0, 1, 2, 3, 4, 5, 6, 7):
        dates = stats[anchors, column]
        regression = Ridge(alpha=1.35, solver="lsqr", tol=0.001, max_iter=40)
        regression.fit(meta[gold[anchors]], dates)
        features.append(regression.predict(meta))
    return np.array(features, np.float32).T


def bridge_features(cache, stage):
    source = cache / "simulation" if stage == "mixed" else cache
    rows, _ = rows_for(source, stage)
    labels = np.load(cache / "labels.npz")
    gold = labels["target"]
    anchors = labels["anchors"] if stage != "full" else np.arange(len(gold))
    paths = labels["category"][anchors]
    items = np.load(source / (stage + "_retrieval.npz"))["candidates"]
    stats = np.load(source / (stage + "_era.npz"))["stats"]
    if stage != "mixed":
        estimated = calendar(cache, anchors, gold, stats)
        np.save(cache / (stage + "_ridge.npy"), estimated)
    else:
        estimated = np.load(cache / "dev_ridge.npy")
    joint = np.load(source / "joint.npy", mmap_mode="r")
    with np.load(cache / "self_vectors.npz") as learned:
        doc_vectors = np.hstack([learned["docs"], joint[:50000]]) / np.float32(np.sqrt(2))
        anchor_queries = learned["queries"][anchors]
        if stage == "mixed":
            group_vectors = normalize(learned["views"][labels["holdout"], :3].mean(1))
        else:
            group_vectors = learned["queries"][rows]
    anchor_joint = np.load(cache / "joint.npy", mmap_mode="r")[50000:][anchors]
    query_vectors = np.hstack([group_vectors, joint[50000:][rows]]) / np.float32(np.sqrt(2))
    support = np.hstack([anchor_queries, anchor_joint]) / np.float32(np.sqrt(2))
    reference = normalize(doc_vectors[gold[anchors]] + support)
    query_probs = category_profiles(query_vectors, reference, paths)
    doc_probs = category_profiles(doc_vectors, reference, paths)
    mean_query = query_probs.argmax(1)
    mean_doc = doc_probs.argmax(1)
    doc_norms = np.linalg.norm(doc_probs, axis=1)
    query_norms = np.linalg.norm(query_probs, axis=1)
    output = np.lib.format.open_memmap(source / (stage + "_bridge.npy"), mode="w+",
                                       dtype=np.float32, shape=(*items.shape, 29))
    for start in range(0, len(rows), 96):
        span = slice(start, start + 96)
        chosen = items[span]
        local_docs = doc_probs[chosen]
        overlap = np.einsum("ij,ikj->ik", query_probs[span], local_docs)
        cosine = overlap / (query_norms[span, None] * doc_norms[chosen])
        output[span, :, 0] = overlap
        output[span, :, 1] = cosine
        output[span, :, 2] = doc_probs[chosen, mean_query[span, None]]
        output[span, :, 3] = query_probs[np.arange(len(rows))[span, None], mean_doc[chosen]]
        output[span, :, 4] = np.sqrt(query_probs[span, None, :] * local_docs).sum(axis=2)
        output[span, :, 5:13] = estimated[chosen]
        delta = stats[rows[span], None] - estimated[chosen]
        output[span, :, 13:21] = delta
        output[span, :, 21:29] = np.abs(delta)
    output.flush()
    print(f"{stage} computed category and calendar features.", flush=True)


