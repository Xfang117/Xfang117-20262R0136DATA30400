"""Catalog and review indexes shared by the two matching routes."""

import gc
from collections import Counter

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from sklearn.utils.sparsefuncs import inplace_csr_column_scale

from common import read_release, save_sparse, sparse, write_json
from prepare import clean, log_tf, terms


def column_scale(matrix, weights):
    result = matrix.tocsr(copy=True)
    inplace_csr_column_scale(result, weights.astype(np.float32))
    return result


def frequencies(matrix):
    return np.bincount(matrix.indices, minlength=matrix.shape[1]).astype(np.float32)


def indicator(matrix):
    result = matrix.copy()
    result.data.fill(1)
    return result


def combine_five(matrix):
    size = matrix.shape[0]
    pool = sp.csr_matrix((np.ones(size, np.float32), np.arange(size), np.arange(0, size + 1, 5)),
                         shape=(size // 5, size))
    return pool @ matrix


def document_style(catalog):
    counts = Counter(r["store"] for r in catalog)
    result = []
    for record in catalog:
        title, store, features, description = (record[key] or "" for key in
                                                  ("title", "store", "features", "description"))
        whole = title + " " + features + " " + description
        vector = [len(title), len(features), len(description), len(store), counts[record["store"]],
                  store.isupper(), store.lower() in title.lower(), title.lower().startswith(store.lower()),
                  len(features.split()), len(description.split()), len(title.split()),
                  len(set(clean(title).split())), len(set(clean(whole).split()))]
        for text in (title, whole):
            vector.extend([text.count(mark) for mark in (",", "|", "-", "/", ":", "!", "(", "【", "•", "&")])
            vector.extend([sum(ch.isupper() for ch in text) / max(1, len(text)),
                           sum(ord(ch) >= 128 for ch in text), sum(ch.isdigit() for ch in text)])
        result.append(vector)
    return np.asarray(result, np.float32)


def index_release(data, cache):
    catalog = read_release(data, "catalog.json")
    np.save(cache / "doc_style.npy", document_style(catalog))
    stores = [clean(r["store"]) for r in catalog]
    write_json(cache / "stores.json", stores)
    fields = [tuple(clean(r[key]) for key in ("title", "store", "features", "description"))
              for r in catalog]
    del catalog
    doc_df = Counter()
    for row in fields:
        doc_df.update(set(terms(row)))
    groups = []
    details = []
    for source in ("train_gold.json", "test_queries.json"):
        records = read_release(data, source)
        for record in records:
            group = record["reviews"]
            groups.append(tuple(clean(review["text"]) for review in group))
            details.append([[review["timestamp"] / 86400000, review["rating"],
                             int(review["verified_purchase"]), review["helpful_vote"], len(review["text"])]
                            for review in group])
        del records
    np.save(cache / "info.npy", np.asarray(details, np.float64))
    review_df = Counter()
    for row in groups:
        review_df.update(set(terms(row)))
    shared = sorted(term for term in review_df if term in doc_df or review_df[term] >= 2)
    vocab = {term: idx for idx, term in enumerate(shared)}
    df_doc = np.array([doc_df[t] for t in shared], np.float32)
    df_review = np.array([review_df[t] for t in shared], np.float32)
    df_title = Counter(t for field in fields for t in set(terms(field[:2])))
    title_count = np.asarray([df_title[t] for t in shared], np.float32)
    del doc_df, review_df, df_title
    is_pair = np.asarray([" " in t for t in shared])
    digits = np.asarray([any(ch.isdigit() for ch in t) for t in shared])
    code = np.asarray([len(t) >= 3 and any(ch.isalpha() for ch in t) for t in shared]) & digits & ~is_pair
    np.savez(cache / "word_stats.npz", doc=df_doc, title=title_count, rev=df_review,
             pair=is_pair, number=digits, code=code)
    print(f"Shared index contains {len(shared):,} terms and phrases.", flush=True)
    del shared
    vectorizer = CountVectorizer(analyzer=terms, vocabulary=vocab, dtype=np.float32)
    for name, positions in [("title", (0,)), ("brand", (1,)), ("copy", (2, 3))]:
        temp = vectorizer.transform(tuple(field[pos] for pos in positions) for field in fields)
        save_sparse(cache, name, temp)
        del temp
    del fields
    gc.collect()
    individual = vectorizer.transform((review,) for row in groups for review in row)
    del groups, vectorizer, vocab
    save_sparse(cache, "individual", individual)
    save_sparse(cache, "all_reviews", combine_five(individual))
    save_sparse(cache, "votes", combine_five(indicator(individual)))
    print("Review and field matrices ready.", flush=True)


def weights(cache):
    with np.load(cache / "word_stats.npz") as stats:
        doc_idf = np.log(50001 / (1 + stats["doc"]))
        rev_idf = np.log(39859 / (1 + stats["rev"]))
        is_pair = stats["pair"]
        is_digit = stats["number"]
        code = stats["code"]
    relevance = np.minimum(rev_idf, 0.5 * (doc_idf + rev_idf))
    emphasis = np.where(is_pair, 0.26, 1.0) * np.where(is_digit, 0.85, 1.0)
    joint = (relevance ** 1.65 * emphasis).astype(np.float32)
    return joint, rev_idf, doc_idf, is_pair, is_digit, code


def vector_views(cache):
    joint, rev_idf, doc_idf, is_pair, _, _ = weights(cache)
    title = sparse(cache, "title")
    brand = sparse(cache, "brand")
    body = sparse(cache, "copy")
    raw = title + brand + body
    combined = 2.75 * log_tf(title) + 1.7 * indicator(brand) + log_tf(body)
    matrix = normalize(column_scale(combined, np.sqrt(joint)), copy=False)
    save_sparse(cache, "meta_cos", matrix)
    del matrix
    field = 2.5 * indicator(title) + 1.75 * indicator(brand) + log_tf(body)
    power = np.where(is_pair, 0.42, 1) * np.minimum(doc_idf + 1.2, rev_idf) ** 1.5
    field = column_scale(field, power)
    penalty = np.power((30 + raw.getnnz(axis=1)) / 200, -0.24).astype(np.float32)
    save_sparse(cache, "meta_dot", sp.diags(penalty) @ field)
    del title, brand, body, raw, field, combined
    counts = sparse(cache, "all_reviews")
    votes = sparse(cache, "votes")
    query = log_tf(counts)
    votes.data = (votes.data - 1) * 0.28 + 1
    query = query.multiply(votes).tocsr()
    save_sparse(cache, "query_dot", query)
    save_sparse(cache, "query_cos", normalize(column_scale(query, np.sqrt(joint)), copy=False))
    review_weights = rev_idf ** 1.12 * np.where(is_pair, 0.45, 1)
    save_sparse(cache, "review_cos", normalize(column_scale(log_tf(counts), review_weights), copy=False))
