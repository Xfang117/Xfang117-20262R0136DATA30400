"""Build catalog-only vocabularies, field indexes and five-review query matrices."""

import gc
import html
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from itertools import chain

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
from sklearn.utils.sparsefuncs import inplace_csr_column_scale

from common import SEED, open_release, read_release, save_sparse, sparse, top_indices, write_json


MARKUP = re.compile(r"\[\[videoid:.*?\]\]|<[^>]{1,500}>", re.IGNORECASE)
TOKEN = re.compile(r"[a-z0-9]+(?:\.\d+)?")


@lru_cache(maxsize=100_000)
def singular(word):
    if len(word) > 4 and word.isalpha():
        if word.endswith("ies"):
            return word[:-3] + "y"
        if word.endswith(("ches", "shes", "xes", "sses")):
            return word[:-2]
        if word.endswith("s") and not word.endswith(("ss", "us", "is", "ous")):
            return word[:-1]
    return word


def clean(text):
    text = MARKUP.sub(" ", html.unescape(text or "")).lower().replace("×", " x ")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return " ".join(singular(token) for token in TOKEN.findall(text))


def terms(fields):
    for text in fields:
        tokens = text.split()
        yield from tokens
        yield from (left + " " + right for left, right in zip(tokens, tokens[1:]))


def log_tf(matrix):
    result = matrix.copy()
    np.log(result.data, out=result.data)
    result.data += 1
    return result


def bm25(counts, lengths, idf, b):
    result = counts.copy()
    k1 = 1.2
    length_penalty = k1 * (1 - b + b * lengths / max(1.0, lengths.mean()))
    penalties = np.repeat(length_penalty.astype(np.float32), np.diff(counts.indptr))
    result.data = (k1 + 1) * counts.data / (counts.data + penalties)
    inplace_csr_column_scale(result, idf)
    return result


def dense_weights(counts, weight):
    result = log_tf(counts)
    inplace_csr_column_scale(result, weight)
    return result


def unit_rows(matrix):
    return normalize(matrix, norm="l2", copy=False).tocsr()


def review_matrices(cache, prefix, records, vectorizer, uni, dense_ids, dense_idf):
    if any(len(r["reviews"]) != 5 for r in records):
        raise ValueError("Each query must contain exactly five reviews.")
    reviews = vectorizer.transform(
        (clean(review["text"]),) for record in records for review in record["reviews"]
    )
    n = len(records)
    group_rows = sp.csr_matrix(
        (np.ones(5 * n, np.float32), np.arange(5 * n), np.arange(0, 5 * n + 1, 5)),
        shape=(n, 5 * n),
    )
    grouped = group_rows @ reviews
    save_sparse(cache, prefix + "_plain", log_tf(grouped[:, uni]))
    save_sparse(cache, prefix + "_dense", unit_rows(dense_weights(grouped[:, dense_ids], dense_idf)))
    save_sparse(cache, prefix + "_review_dense", unit_rows(dense_weights(reviews[:, dense_ids], dense_idf)))
    review_weights = log_tf(reviews)
    save_sparse(cache, prefix + "_review_lex", review_weights)
    del review_weights
    reviews.data.fill(1)
    votes = group_rows @ reviews
    votes.data = 1.0 + 0.30 * (votes.data - 1.0)
    save_sparse(cache, prefix + "_lex", log_tf(grouped).multiply(votes))


def prepare(data, cache):
    cache.mkdir(parents=True, exist_ok=True)
    catalog = read_release(data, "catalog.json")
    ids = [record["item_id"] for record in catalog]
    positions = {item: i for i, item in enumerate(ids)}
    if len(positions) != 50_000 or len(catalog) != len(positions):
        raise ValueError("Expected 50,000 distinct catalog IDs.")
    fields = [tuple(clean(record[key]) for key in ("title", "store", "features", "description"))
              for record in catalog]
    del catalog
    df = Counter()
    for field in fields:
        df.update(set(terms(field)))
    words = sorted(t for t, n in df.items() if " " not in t or n >= 2)
    vocab = {t: i for i, t in enumerate(words)}
    freq = np.array([df[t] for t in words], dtype=np.float32)
    unigram = np.array([" " not in t for t in words])
    uni = np.flatnonzero(unigram)
    dense_ids = np.flatnonzero((unigram & (freq >= 3)) | (~unigram & (freq >= 15)))
    idf = np.log1p((len(fields) - freq + 0.5) / (freq + 0.5))
    dense_idf = (1.0 + np.log((len(fields) + 1.0) / (1.0 + freq[dense_ids]))) ** 0.8
    write_json(cache / "encoder_vocabulary.json", [words[i] for i in dense_ids])
    np.save(cache / "encoder_idf.npy", dense_idf)
    field_idf = (idf ** 1.25) * np.where(unigram, 1.0, 0.65).astype(np.float32)
    del df, words
    vectorizer = CountVectorizer(analyzer=terms, vocabulary=vocab, dtype=np.float32)
    head = vectorizer.transform(row[:2] for row in fields)
    body = vectorizer.transform(row[2:] for row in fields)
    hl = np.array([sum(len(s.split()) for s in row[:2]) for row in fields], dtype=np.float32)
    bl = np.array([sum(len(s.split()) for s in row[2:]) for row in fields], dtype=np.float32)
    del fields
    save_sparse(cache, "doc_plain", bm25(head[:, uni] + body[:, uni], hl + bl, idf[uni], 0.75))
    head_index = bm25(head, hl, field_idf, 0.45)
    save_sparse(cache, "doc_head", head_index)
    save_sparse(cache, "doc_field", 2.3 * head_index + bm25(body, bl, field_idf, 0.65))
    dense_doc = 2.3 * dense_weights(head[:, dense_ids], dense_idf) + dense_weights(body[:, dense_ids], dense_idf)
    save_sparse(cache, "doc_dense", unit_rows(dense_doc))
    del head, body, head_index, dense_doc
    gc.collect()
    with open_release(data, "category_taxonomy.txt") as stream:
        paths = [line.strip() for line in stream if line.strip()]
    cat_ids = {path: i for i, path in enumerate(paths)}
    train = read_release(data, "train_gold.json")
    target = np.array([positions[r["item_id"]] for r in train])
    cats = np.array([cat_ids[r["category_path"]] for r in train])
    if len(np.unique(target)) != len(train) or len(train) != 20_000 or len(cat_ids) != 500:
        raise ValueError("Training labels differ from the expected course release.")
    fit_pool, holdout = train_test_split(np.arange(len(train)), test_size=2000,
                                         random_state=SEED, stratify=cats)
    anchors, calibration = train_test_split(fit_pool, test_size=6000, random_state=SEED,
                                             stratify=cats[fit_pool])
    np.savez(cache / "labels.npz", target=target, category=cats, anchors=np.sort(anchors),
             calibration=np.sort(calibration), holdout=np.sort(holdout))
    train_ids = [r["query_id"] for r in train]
    print(f"Index: {len(vocab):,} lexical and {len(dense_ids):,} dense-input features.", flush=True)
    review_matrices(cache, "train", train, vectorizer, uni, dense_ids, dense_idf)
    del train
    gc.collect()
    test = read_release(data, "test_queries.json")
    test_ids = [r["query_id"] for r in test]
    if len(test_ids) != 19_858 or len(set(chain(test_ids, train_ids))) != len(test_ids) + len(train_ids):
        raise ValueError("Unexpected test count or duplicate query IDs.")
    review_matrices(cache, "test", test, vectorizer, uni, dense_ids, dense_idf)
    write_json(cache / "ids.json", {"catalog": ids, "train": train_ids, "test": test_ids})
    write_json(cache / "index_summary.json", {"lexical_terms": len(vocab), "unigrams": len(uni),
                                               "encoder_terms": len(dense_ids)})
    print("Prepared all sparse matrices.", flush=True)


def hard_negatives(cache):
    docs = sparse(cache, "doc_field").T.tocsr()
    queries = sparse(cache, "train_lex")
    gold = np.load(cache / "labels.npz")["target"]
    result = np.empty((len(gold), 32), dtype=np.int32)
    for start in range(0, len(gold), 64):
        stop = min(start + 64, len(gold))
        scores = (queries[start:stop] @ docs).toarray()
        scores[np.arange(stop - start), gold[start:stop]] = -np.inf
        result[start:stop] = top_indices(scores, 32)
    np.save(cache / "negatives.npy", result)
    print("Mined the top 32 lexical negatives for each labeled query.", flush=True)
