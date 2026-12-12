"""Reproduce validation, train on the full release and export all Kaggle rankings."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from itertools import zip_longest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
STAGES = ("prepare", "mine", "lsa", "fit-dev", "fit-full", "index", "joint", "contrast",
          "retrieve-dev", "retrieve-full", "dates-dev", "dates-full", "features-dev",
          "features-full", "cold-dev", "cold-full", "history-fit", "history-dev", "history-full",
          "simulation", "context-dev", "context-mixed", "context-full", "export", "verify")


def verify(data, out):
    from common import METHODS, read_release, write_json

    queries = [r["query_id"] for r in read_release(data, "test_queries.json")]
    catalog = {r["item_id"] for r in read_release(data, "catalog.json")}
    if len(queries) != 19_858 or len(set(queries)) != len(queries) or len(catalog) != 50_000:
        raise ValueError("Unexpected release size.")
    files = {"submission": out / "2026952949_final.csv"}
    files.update({m: out / "comparisons" / m / "2026952949_final.csv" for m in METHODS})
    hashes = {}
    for method, path in files.items():
        with path.open(encoding="utf-8", newline="") as stream:
            rows = csv.reader(stream)
            if next(rows) != ["query_id"] + [f"item_id_{i}" for i in range(1, 11)]:
                raise ValueError(f"Invalid header in {path}.")
            for query, row in zip_longest(queries, rows):
                if row is None or query is None or len(row) != 11 or row[0] != query:
                    raise ValueError(f"Invalid query sequence in {path} near {query}.")
                if len(set(row[1:])) != 10 or not set(row[1:]).issubset(catalog):
                    raise ValueError(f"Invalid product ranking in {path} for {query}.")
        hashes[method] = hashlib.sha256(path.read_bytes()).hexdigest()
    winner = json.loads((out / "validation.json").read_text(encoding="utf-8"))["selected"]
    if hashes["submission"] != hashes[winner]:
        raise ValueError("The final submission differs from the selected method.")
    write_json(out / "prediction_sha256.json", hashes)
    print(f"Verified {len(files)} CSVs against the release. Final SHA-256: {hashes['submission']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--cache", type=Path, default=ROOT / "build")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--stage", choices=("all",) + STAGES, default="all",
                        help="Run a single stage using the outputs of its predecessors.")
    args = parser.parse_args()
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "4"
    os.environ["OMP_DYNAMIC"] = "FALSE"
    os.environ["MKL_DYNAMIC"] = "FALSE"
    os.environ["PYTHONHASHSEED"] = "42"
    os.environ["OMP_NUM_THREADS"] = "5"
    os.environ["NUMBA_NUM_THREADS"] = "6"
    if args.stage == "all":
        for stage in STAGES:
            subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--stage", stage,
                            "--data", str(args.data), "--cache", str(args.cache),
                            "--out", str(args.out)], check=True)
        return
    start = time.perf_counter()
    print(f"Starting {args.stage} ...", flush=True)
    action, _, mode = args.stage.partition("-")
    if args.stage in ("prepare", "mine"):
        from prepare import prepare, hard_negatives
        if args.stage == "prepare":
            prepare(args.data, args.cache)
        else:
            hard_negatives(args.cache)
    elif args.stage in ("lsa", "fit-dev", "fit-full"):
        from encoder import fit_lsa, fit_encoder
        if args.stage == "lsa":
            fit_lsa(args.cache)
        else:
            fit_encoder(args.cache, "dev" if args.stage == "fit-dev" else "full")
    elif action == "index":
        from lexicon import index_release, vector_views
        index_release(args.data, args.cache)
        vector_views(args.cache)
    elif action == "joint":
        from retrieve import local_svd
        local_svd(args.cache)
    elif action == "contrast":
        from self_supervised import contrastive_pretraining
        contrastive_pretraining(args.cache)
    elif action == "retrieve":
        from retrieve import embeddings, retrieve
        embeddings(args.cache, mode)
        retrieve(args.cache, mode)
    elif action == "dates":
        from time_model import fit_time
        fit_time(args.cache, mode)
    elif action == "features":
        from features import build_features
        build_features(args.cache, mode)
    elif action == "cold":
        from boost import score_trees
        score_trees(args.cache, mode, "cold")
    elif action == "history":
        from history import make_training, score_history
        if mode == "fit":
            make_training(args.cache)
        else:
            score_history(args.cache, mode)
    elif action == "simulation":
        from simulation import simulate
        simulate(args.cache)
    elif action == "context":
        from context import context_features
        from bridge import bridge_features
        from boost import score_trees
        context_features(args.cache, mode)
        score_trees(args.cache, mode, "rich")
        bridge_features(args.cache, mode)
        score_trees(args.cache, mode, "graph")
    elif action == "export":
        from final import export
        export(args.cache, args.out)
    else:
        verify(args.data, args.out)
    print(f"Finished {args.stage} in {time.perf_counter() - start:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
