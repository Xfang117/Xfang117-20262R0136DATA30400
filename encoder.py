"""Catalog-only LSA followed by supervised, listwise bi-encoder fine-tuning."""

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from torch import nn
from torch.nn import functional as F

from common import SEED, seed_torch, sparse, write_json


DIM = 144
BATCH = 128
EPOCHS = 10


def fit_lsa(cache):
    docs = sparse(cache, "doc_dense")
    svd = TruncatedSVD(n_components=DIM, n_iter=5, random_state=SEED)
    svd.fit(docs)
    basis = np.ascontiguousarray(svd.components_.T / np.sqrt(svd.singular_values_))
    np.save(cache / "lsa_terms.npy", basis)
    print(f"Fitted {DIM}-dimensional LSA to {docs.shape[0]:,} catalog entries.", flush=True)


def embed_rows(emb, matrix, rows):
    block = matrix[rows]
    indices = torch.from_numpy(block.indices.astype(np.int64))
    offsets = torch.from_numpy(block.indptr.astype(np.int64))
    return emb(indices, offsets, per_sample_weights=torch.from_numpy(block.data))


def fit_encoder(cache, name):
    seed_torch()
    rng = np.random.default_rng(SEED)
    labels = np.load(cache / "labels.npz")
    target = labels["target"]
    categories = labels["category"]
    fit = labels["anchors"] if name == "dev" else np.arange(len(target))
    hard = np.load(cache / "negatives.npy")
    docs = sparse(cache, "doc_dense")
    queries = sparse(cache, "train_dense")
    reviews = sparse(cache, "train_review_dense")
    basis = np.load(cache / "lsa_terms.npy")
    row_norm = np.linalg.norm(basis, axis=1, keepdims=True).clip(1e-8)
    initial = basis / np.sqrt(row_norm)
    initial *= 0.45 / np.median(np.linalg.norm(initial, axis=1))
    emb = nn.EmbeddingBag.from_pretrained(torch.from_numpy(initial), freeze=False, mode="sum",
                                          sparse=True, include_last_offset=True)
    projection = nn.Linear(DIM, DIM, bias=False)
    nn.init.eye_(projection.weight)
    prototypes = nn.Parameter(torch.randn(500, DIM) / np.sqrt(DIM))
    word_opt = torch.optim.SparseAdam(emb.parameters(), lr=0.005)
    other_opt = torch.optim.Adam([projection.weight, prototypes], lr=0.002)
    trace = []
    for epoch in range(EPOCHS):
        order = rng.permutation(fit)
        for group in word_opt.param_groups:
            group["lr"] = 0.005 if epoch < 6 else 0.0025
        for group in other_opt.param_groups:
            group["lr"] = 0.002 if epoch < 6 else 0.001
        totals = np.zeros(2)
        for batch_no, start in enumerate(range(0, len(order), BATCH)):
            idx = order[start:start + BATCH]
            if batch_no % 3 == 1:
                first = rng.integers(5, size=len(idx))
                second = (first + rng.integers(1, 5, size=len(idx))) % 5
                views = np.column_stack((5 * idx + first, 5 * idx + second)).ravel()
                query = embed_rows(emb, reviews, views).reshape(len(idx), 2, DIM).sum(1)
            else:
                query = embed_rows(emb, queries, idx)
            query = F.normalize(projection(query))
            doc = F.normalize(embed_rows(emb, docs, target[idx]))
            logits = query @ doc.T
            if epoch >= 2:
                columns = np.column_stack((rng.integers(0, 8, len(idx)), rng.integers(8, 32, len(idx))))
                candidates = hard[idx[:, None], columns].ravel()
                neg = F.normalize(embed_rows(emb, docs, candidates)).reshape(len(idx), 2, DIM)
                logits = torch.cat((logits, (query[:, None, :] * neg).sum(-1)), dim=1)
            rank_loss = F.cross_entropy(logits / 0.055, torch.arange(len(idx)))
            cat = torch.from_numpy(categories[idx]).long()
            centers = F.normalize(prototypes).T
            cat_loss = 0.5 * (F.cross_entropy(query @ centers / 0.10, cat)
                              + F.cross_entropy(doc @ centers / 0.10, cat))
            loss = rank_loss + 0.15 * cat_loss
            word_opt.zero_grad()
            other_opt.zero_grad()
            loss.backward()
            word_opt.step()
            other_opt.step()
            totals += len(idx) * np.array([rank_loss.item(), cat_loss.item()])
        totals /= len(order)
        trace.append({"epoch": epoch + 1, "rank_loss": float(totals[0]),
                      "category_loss": float(totals[1])})
        print(f"{name} encoder epoch {epoch+1:2}/{EPOCHS}: ranking {totals[0]:.4f}, "
              f"category {totals[1]:.4f}", flush=True)
    np.savez(cache / (name + "_encoder.npz"), terms=emb.weight.detach().numpy(),
             projection=projection.weight.detach().numpy())
    write_json(cache / (name + "_training.json"), trace)


def encode(matrix, terms, projection=None):
    """Apply the same weighted sum and query projection in bounded CPU batches."""
    vectors = np.empty((matrix.shape[0], terms.shape[1]), np.float32)
    for start in range(0, len(vectors), 1024):
        stop = min(start + 1024, len(vectors))
        part = matrix[start:stop] @ terms
        if projection is not None:
            part = part @ projection.T
        vectors[start:stop] = normalize(part, copy=False)
    return vectors
