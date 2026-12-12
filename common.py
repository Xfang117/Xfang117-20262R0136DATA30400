"""Shared I/O, deterministic ranking and scoring helpers."""

import csv
import json
import lzma
import random
from pathlib import Path

import numpy as np
import scipy.sparse as sp


SEED = 42
METHODS = ("bm25", "lsa", "dense_ltr", "joint_lexical", "fusion", "metadata", "history", "final")


def seed_torch():
    import torch

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)


def open_release(data_dir, name):
    path = Path(data_dir) / name
    if path.is_file():
        return path.open(encoding="utf-8")
    return lzma.open(str(path) + ".xz", "rt", encoding="utf-8")


def read_release(data_dir, name):
    with open_release(data_dir, name) as stream:
        return json.load(stream)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def save_sparse(cache, name, matrix):
    matrix = matrix.tocsr().astype(np.float32, copy=False)
    matrix.sort_indices()
    sp.save_npz(cache / (name + ".npz"), matrix, compressed=False)


def sparse(cache, name):
    return sp.load_npz(cache / (name + ".npz")).tocsr()


def top_indices(scores, count):
    """Descending score, then ascending catalog row, including ties at the cutoff."""
    cut = np.partition(scores, scores.shape[1] - count, axis=1)[:, -count]
    result = np.empty((len(scores), count), dtype=np.int32)
    for i, (row, threshold) in enumerate(zip(scores, cut)):
        better = np.flatnonzero(row > threshold)
        equal = np.flatnonzero(row == threshold)[:count - len(better)]
        chosen = np.concatenate((better, equal))
        result[i] = chosen[np.lexsort((chosen, -row[chosen]))]
    return result


def write_submission(path, queries, catalog, predictions):
    header = ["query_id"] + [f"item_id_{i}" for i in range(1, 11)]
    if predictions.shape != (len(queries), 10) or len(set(queries)) != len(queries):
        raise ValueError("Unexpected prediction shape or duplicate query IDs.")
    if np.any(predictions < 0) or np.any(predictions >= len(catalog)):
        raise ValueError("A predicted row is outside the catalog.")
    if np.any(np.diff(np.sort(predictions, axis=1), axis=1) == 0):
        raise ValueError("A ranking contains a repeated item.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        for query, row in zip(queries, predictions):
            writer.writerow([query] + [catalog[i] for i in row])
    temp.replace(path)
