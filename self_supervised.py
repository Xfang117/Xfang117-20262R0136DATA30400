"""Contrastive learning from disjoint views of the supplied unlabeled texts."""

import numpy as np
import torch
from sklearn.preprocessing import normalize
from torch import nn
from torch.nn import functional as functional

from common import SEED, seed_torch, sparse
from encoder import embed_rows, encode
from lexicon import column_scale, weights
from prepare import log_tf


def init_inputs(cache):
    joint, _, _, _, _, _ = weights(cache)
    with np.load(cache / "joint_basis.npz") as basis:
        ids = basis["ids"]
        projection = basis["projection"][:, :160].copy()
    importance = np.sqrt(joint[ids])
    reviews = sparse(cache, "individual")[:, ids]
    titles = (sparse(cache, "title")[:, ids] + sparse(cache, "brand")[:, ids]).tocsr()
    body = sparse(cache, "copy")[:, ids]
    reviews = normalize(column_scale(log_tf(reviews), importance), copy=False)
    titles = normalize(column_scale(log_tf(titles), importance), copy=False)
    body = normalize(column_scale(log_tf(body), importance), copy=False)
    return projection, reviews, titles, body


def contrastive_pretraining(cache):
    seed_torch()
    rng = np.random.default_rng(SEED)
    projection, reviews, titles, body = init_inputs(cache)
    norms = np.linalg.norm(projection, axis=1, keepdims=True)
    initial = projection / np.sqrt(norms.clip(1e-9))
    initial *= 0.28 / np.median(np.linalg.norm(initial, axis=1))
    model = nn.EmbeddingBag.from_pretrained(torch.from_numpy(initial), freeze=False, mode="sum",
                                            sparse=True, include_last_offset=True)
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=0.004)
    eligible = np.flatnonzero((body.getnnz(axis=1) >= 5) & (titles.getnnz(axis=1) >= 2))
    for epoch in range(5):
        optimizer.param_groups[0]["lr"] = 0.004 if epoch < 3 else 0.002
        groups = rng.permutation(reviews.shape[0] // 5)
        items = rng.permutation(eligible)[:len(groups)]
        losses = []
        for start in range(0, len(groups), 192):
            span = slice(start, start + 192)
            chosen = groups[span]
            order = np.argsort(rng.random((len(chosen), 5)), axis=1)
            indices = 5 * chosen[:, None] + order
            vectors = embed_rows(model, reviews, indices.ravel()).reshape(len(chosen), 5, -1)
            left = torch.cat([vectors[:, :2].sum(1), embed_rows(model, titles, items[span])])
            right = torch.cat([vectors[:, 2:].sum(1), embed_rows(model, body, items[span])])
            logits = functional.normalize(left) @ functional.normalize(right).T / 0.06
            target = torch.arange(len(logits))
            loss = (functional.cross_entropy(logits, target) +
                    functional.cross_entropy(logits.T, target)) / 2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"Unlabeled epoch {epoch+1}/5, contrastive loss {np.mean(losses):.4f}.", flush=True)
    terms = model.weight.detach().numpy()
    np.save(cache / "self_terms.npy", terms)
    title_vec = encode(titles, terms)
    body_vec = encode(body, terms)
    views = encode(reviews, terms).reshape(-1, 5, terms.shape[1])
    docs = normalize(title_vec + 0.86 * body_vec)
    queries = normalize(views.mean(1))
    np.savez(cache / "self_vectors.npz", docs=docs, queries=queries,
             title=title_vec, body=body_vec, views=views)
