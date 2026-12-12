"""Construct a separate three-review evaluation with disjoint two-review histories."""

import shutil

import numpy as np
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

from common import SEED, save_sparse, sparse
from encoder import encode
from history import partial_matrix
from lexicon import column_scale, combine_five, indicator, weights
from prepare import log_tf
from time_model import moments


def mixed_data(cache):
    sim = cache / "simulation"
    sim.mkdir(exist_ok=True)
    for file in ["labels.npz", "meta_cos.npz", "meta_dot.npz", "info.npy", "doc_style.npy",
                 "word_stats.npz", "title.npz", "brand.npz", "copy.npz",
                 "history_base.ubj", "history_extra.ubj"]:
        shutil.copyfile(cache / file, sim / file)
    labels = np.load(cache / "labels.npz")
    hold = labels["holdout"]
    warm, _ = train_test_split(hold, train_size=1000, random_state=SEED,
                               stratify=labels["category"][hold])
    rows = np.arange(20000, 22000)
    refs = np.sort(np.r_[labels["anchors"], warm])
    np.savez(sim / "mixed_labels.npz", rows=rows, refs=refs, warm=np.isin(hold, warm))
    original = sparse(cache, "individual")[:100000]
    subset = original[(5 * hold[:, None] + np.arange(5)).ravel()].copy()
    mask = np.tile(np.array([1, 1, 1, 0, 0], np.float32), len(hold))
    subset = (sp.diags(mask) @ subset).tocsr()
    subset.eliminate_zeros()
    save_sparse(sim, "individual", sp.vstack([original, subset]))
    counts = combine_five(subset)
    votes = combine_five(indicator(subset))
    blank = sp.csr_matrix((20000, counts.shape[1]), dtype=np.float32)
    save_sparse(sim, "all_reviews", sp.vstack([blank, counts]))
    save_sparse(sim, "votes", sp.vstack([blank, votes]))
    joint, review_idf, _, pairs, _, _ = weights(cache)
    votes.data = (votes.data - 1) * 0.28 + 1
    query = log_tf(counts).multiply(votes).tocsr()
    cosine = normalize(column_scale(query, np.sqrt(joint)), copy=False)
    save_sparse(sim, "query_dot", sp.vstack([blank, query]))
    save_sparse(sim, "query_cos", sp.vstack([blank, cosine]))
    reference = partial_matrix(original, np.arange(20000), [3, 4])
    rr = sp.vstack([reference, counts])
    rr = column_scale(log_tf(rr), review_idf ** 1.12 * np.where(pairs, 0.45, 1))
    save_sparse(sim, "review_cos", normalize(rr, copy=False))
    del original, rr, reference
    with np.load(cache / "joint_basis.npz") as basis:
        selected, projection = basis["ids"], basis["projection"]
    represented = normalize(cosine[:, selected]) @ projection
    refs_cos = sparse(sim, "review_cos")[:20000, selected]
    ref_embedding = normalize(refs_cos) @ projection
    catalog_vec = np.load(cache / "joint.npy", mmap_mode="r")[:50000]
    np.save(sim / "joint.npy", np.vstack([catalog_vec, normalize(ref_embedding), normalize(represented)]))
    with np.load(cache / "dev_encoder.npz") as learned:
        terms, projection = learned["terms"], learned["projection"]
    views = sparse(cache, "train_review_dense")[(5 * hold[:, None] + np.arange(3)).ravel()]
    separate = encode(views, terms, projection).reshape(len(hold), 3, -1)
    pooled = normalize(separate.mean(axis=1))
    augmented = np.concatenate((separate, np.repeat(pooled[:, None], 2, axis=1)), axis=1)
    np.savez(sim / "mixed_vectors.npz", docs=np.load(cache / "dev_vectors.npz")["docs"],
             groups=pooled, views=augmented)
    info = np.load(cache / "info.npy")[:20000]
    np.save(sim / "info.npy", np.concatenate([info, info[hold]]))
    with np.load(cache / "dev_era.npz") as era:
        stats = era["stats"].copy()
        bins = era["bins"].copy()
        stats[rows] = moments(info[hold, :3])
        thresholds = [2011, 2014, 2016, 2018, 2019.5, 2020.5, 2021.5, 2022.25, 2022.9]
        bins[rows] = np.digitize(stats[rows, 1] / 365.25 + 1970, thresholds)
        np.savez(sim / "mixed_era.npz", stats=stats, bins=bins, estimates=era["estimates"],
                 probabilities=era["probabilities"])
    return sim


def simulate(cache):
    from boost import score_trees
    from features import build_features
    from history import score_history
    from retrieve import retrieve

    sim = mixed_data(cache)
    retrieve(sim, "mixed")
    build_features(sim, "mixed")
    score_trees(cache, "mixed", "cold")
    score_history(sim, "mixed")
