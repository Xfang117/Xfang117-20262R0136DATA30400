"""Recreate the title and review evidence discussed in Section 4 after a full run."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common import read_release
from prepare import clean, terms

ROOT = Path(__file__).resolve().parent
CLUES = {
    "TR11908": ["mitt", "oven mitt", "thumb mitt"],
    "TR05534": ["lunch", "lunch box", "elephant"],
    "TR09847": ["sheet", "pinzon", "california king", "full", "400", "500"],
}


def evidence(data, cache, output):
    catalog = read_release(data, "catalog.json")
    groups = read_release(data, "train_gold.json")
    with np.load(cache / "labels.npz") as labels:
        selected = np.concatenate([labels["calibration"], labels["holdout"]])
    positions = {groups[index]["query_id"]: offset for offset, index in enumerate(selected)}
    with np.load(cache / "dev_retrieval.npz") as retrieved:
        candidates = retrieved["candidates"]
    with (output / "dev_rankings.csv").open(encoding="utf8", newline="") as stream:
        rankings = {row["query_id"]: row for row in csv.DictReader(stream)}
    results = {}
    for query, clues in CLUES.items():
        row = rankings[query]
        position = positions[query]
        group = groups[selected[position]]
        if row["gold_item_id"] != group["item_id"]:
            raise ValueError(f"Unexpected item for {query}")
        titles = [set(terms([clean(catalog[item]["title"])])) for item in candidates[position]]
        reviews = [set(terms([clean(review["text"])])) for review in group["reviews"]]
        results[query] = {
            "gold": group["item_id"], "first": row["item_id_1"], "second": row["item_id_2"],
            "final_rank": int(row["gold_pool_rank"]) if row["gold_pool_rank"] else None,
            "candidate_count": len(titles), "review_count": len(reviews),
            "clues": {term: {"titles": sum(term in title for title in titles),
                             "reviews": sum(term in review for review in reviews)}
                      for term in clues},
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--cache", type=Path, default=ROOT / "build")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    arguments = parser.parse_args()
    cases = evidence(arguments.data, arguments.cache, arguments.out)
    payload = json.dumps(cases, indent=2)
    (arguments.out / "case_studies.json").write_text(payload + "\n", encoding="utf8")
    print(payload)
