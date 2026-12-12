"""Check the eight ranked files and recompute the local comparisons in the paper."""

import argparse
import csv
import hashlib
import json
import math
from itertools import zip_longest
from pathlib import Path

from common import METHODS, read_release

ROOT = Path(__file__).resolve().parent
FILENAME = "2026952949_final.csv"
FIELDS = [f"item_id_{rank}" for rank in range(1, 11)]


def read_rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def validate_rankings(path, queries, catalog, expected_hash):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"CSV differs from the reference prediction at {path}")
    with path.open(encoding="utf8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != ["query_id", *FIELDS]:
            raise ValueError(f"Invalid header in {path}")
        for query, row in zip_longest(queries, reader):
            if row is None or query is None or row[0] != query or len(row) != 11:
                raise ValueError(f"Incorrect row sequence in {path}")
            if len(set(row[1:])) != 10 or not set(row[1:]) <= catalog:
                raise ValueError(f"Invalid products in {path} for {query}")


def compare_files(output, data):
    reference = ROOT / "reference"
    scores = read_rows(reference / "kaggle_scores.csv")
    if [row["method"] for row in scores] != list(METHODS):
        raise ValueError("The score table must contain one row per method in report order.")
    expected = json.loads((reference / "prediction_sha256.json").read_text(encoding="utf8"))
    digests = json.loads((output / "prediction_sha256.json").read_text(encoding="utf8"))
    if expected != digests or digests["submission"] != digests["final"]:
        raise ValueError("Prediction fingerprints do not match the archived run.")
    queries = [record["query_id"] for record in read_release(data, "test_queries.json")]
    catalog = {record["item_id"] for record in read_release(data, "catalog.json")}
    if len(queries) != len(set(queries)) or len(queries) != 19858 or len(catalog) != 50000:
        raise ValueError("Unexpected course release.")
    for record in scores:
        method = record["method"]
        if record["sha256"] != digests[method]:
            raise ValueError(f"Incorrect score-to-file mapping for {method}")
        path = output / "comparisons" / method / FILENAME
        validate_rankings(path, queries, catalog, digests[method])
    validate_rankings(output / FILENAME, queries, catalog, digests["final"])
    print("Validated all eight methods and the submission copy against the reference digests.")
    print("The Kaggle column contains recorded leaderboard results. Local labels only support development metrics.")
    return scores


def verify_local(rows, section):
    if len(rows) != section["queries"] or len({row["query_id"] for row in rows}) != len(rows):
        raise ValueError("Unexpected number of local queries.")
    for row in rows:
        products = [row[field] for field in FIELDS]
        rank = products.index(row["gold_item_id"]) + 1 if row["gold_item_id"] in products else 0
        pool_rank = int(row["gold_pool_rank"] or 0)
        if rank != int(row["final_rank_at_10"] or 0) or rank != (pool_rank if pool_rank <= 10 else 0):
            raise ValueError(f"Gold rank mismatch for {row['query_id']}")
    if sum(bool(row["gold_pool_rank"]) for row in rows) != section["pool_hits"]:
        raise ValueError("Candidate coverage differs from the validation summary.")
    for method, metrics in section["methods"].items():
        ranks = [int(row[method + "_rank_at_10"] or 0) for row in rows]
        if any(rank < 0 or rank > 10 for rank in ranks):
            raise ValueError("Invalid local rank.")
        hits = sum(rank > 0 for rank in ranks)
        computed = {"hits": hits, "recall_at_10": hits / len(ranks),
                    "recall_at_1": ranks.count(1) / len(ranks),
                    "mrr_at_10": math.fsum(1 / rank for rank in ranks if rank) / len(ranks)}
        if not all(math.isclose(value, metrics[key], abs_tol=1e-12) for key, value in computed.items()):
            raise ValueError(f"Inconsistent development metrics for {method}")


def transitions(rows, source, target):
    baseline = {row["query_id"] for row in rows if row[source + "_rank_at_10"]}
    changed = {row["query_id"] for row in rows if row[target + "_rank_at_10"]}
    print(f"{source} to {target}    gained {len(changed - baseline)}    lost {len(baseline - changed)}")


def inspect_competition(output):
    before, after = [read_rows(output / "comparisons" / method / FILENAME)
                     for method in ("history", "final")]
    distinct = [len({row[FIELDS[0]] for row in dataset}) for dataset in (before, after)]
    first_changes = 0
    set_changes = 0
    for initial, adjusted in zip(before, after, strict=True):
        first_changes += initial[FIELDS[0]] != adjusted[FIELDS[0]]
        set_changes += {initial[field] for field in FIELDS} != {adjusted[field] for field in FIELDS}
    print(f"Distinct first choices {distinct[0]} to {distinct[1]}")
    print(f"First choices changed {first_changes}    top-ten sets changed {set_changes}")


def audit(output, data):
    scores = compare_files(output, data)
    report = json.loads((output / "validation.json").read_text(encoding="utf8"))
    if report["selected"] != "final" or set(report["dev"]["methods"]) != set(METHODS):
        raise ValueError("Incorrect method set.")
    print(f"{'Method':<17} {'Dev R@10':>10} {'Kaggle R@10':>15}")
    for result in scores:
        method = result["method"]
        local = report["dev"]["methods"][method]["recall_at_10"]
        print(f"{method:<17} {local:10.4f} {result['kaggle_recall_at_10']:>15}")
    for protocol in ("dev", "mixed"):
        rows = read_rows(output / f"{protocol}_rankings.csv")
        verify_local(rows, report[protocol])
        print(protocol, len(rows), "queries")
        for source, target in (("fusion", "metadata"), ("metadata", "history"),
                               ("history", "final"), ("fusion", "final")):
            transitions(rows, source, target)
        if protocol == "dev":
            cutoff_hits = sum(row["final_rank_at_10"] == "10" and not row["history_rank_at_10"]
                              for row in rows)
            print("New competition hits at rank ten", cutoff_hits)
            for lower, upper in ((11, 20), (21, 50), (51, 190)):
                count = sum(lower <= int(row["gold_pool_rank"] or 0) <= upper for row in rows)
                print(f"Ranks {lower} to {upper}    {count}")
            print("Outside the pool", sum(not row["gold_pool_rank"] for row in rows))
        else:
            for status in ("1", "0"):
                subset = [row for row in rows if row["has_history"] == status]
                print("With history" if status == "1" else "Without history", len(subset))
                for method in ("metadata", "history", "final"):
                    print(method, sum(bool(row[method + "_rank_at_10"]) for row in subset))
    inspect_competition(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    arguments = parser.parse_args()
    audit(arguments.out, arguments.data)
