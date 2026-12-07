"""Verify exact search over the full news archive through Triton's HTTP endpoint."""

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from urllib.error import HTTPError

import faiss
import numpy as np

from client import DEFAULT_URL, get_articles, search
from encoder import Encoder
from prepare_data import clean_text


ROOT = Path(__file__).resolve().parent
LABELS = ROOT / "queries.json"
CATALOG_SIZE = 100_000
KNOWN_IDS = (0, 937, 13337, 24019, 35503, 40081, 51513, 63921, 75213, 82211, 93017, 99999)


def load_labels(catalog):
    """Validate labels against the catalog before making any search requests."""
    data = json.loads(LABELS.read_text(encoding="utf-8"))
    cases = [*data["queries"], data["challenge"]]
    query_keys = {clean_text(case["query"]).casefold() for case in cases}
    expected_ids = [case["expected_id"] for case in cases]
    if len(cases) != len(query_keys) or len(cases) != len(set(expected_ids)):
        raise ValueError("Repeated query or expected article in queries.json")
    articles = get_articles(expected_ids, catalog)
    for case, article in zip(cases, articles, strict=True):
        if case["expected_id"] != article["id"] or clean_text(case["query"]) != clean_text(article["title"]):
            raise ValueError(f"Original title and label disagree: {case}")
    with closing(sqlite3.connect(catalog.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        total = db.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
        if total != CATALOG_SIZE:
            raise ValueError(f"Evaluation requires {CATALOG_SIZE} articles, got {total}")
        for article_id, text in db.execute("SELECT id, text FROM articles"):
            if clean_text(text).casefold() in query_keys:
                raise ValueError(f"A held-out query is the complete text of article {article_id}")
    return data


def checked_search(vector, catalog, url):
    ids = search(vector, url)
    if ids.dtype != np.int64 or ids.shape != (5,) or len(set(ids.tolist())) != 5:
        raise AssertionError(f"Expected five distinct INT64 IDs, received {ids!r}")
    articles = get_articles(ids.tolist(), catalog)
    if [a["id"] for a in articles] != ids.tolist() or not all(a["text"] for a in articles):
        raise AssertionError("Search returned an ID without a matching article")
    return ids.tolist(), articles


def check_known(encoder, index, catalog, url, article_id):
    article = get_articles([article_id], catalog)[0]
    vector = encoder.encode([article["text"]])[0]
    ids, neighbors = checked_search(vector, catalog, url)
    local_scores, local_ids = index.search(vector[None, :], 5)
    margin = float(local_scores[0, 0] - local_scores[0, 1])
    if margin <= 1e-5:
        raise AssertionError(f"Query ID {article_id} has an ambiguous first neighbor (margin {margin})")
    if ids[0] != article_id:
        raise AssertionError(f"Query ID {article_id}: Triton={ids}, local FAISS={local_ids[0].tolist()}")
    neighbor_vectors = encoder.encode([row["text"] for row in neighbors])
    np.testing.assert_allclose(neighbor_vectors @ vector, local_scores[0], atol=2e-5, rtol=2e-5)
    return {"id": article_id, "neighbor_ids": ids, "top1_margin": margin}


def check_recovery(encoder, catalog, url):
    article = get_articles([KNOWN_IDS[0]], catalog)[0]
    vector = encoder.encode([article["text"]])[0]
    try:
        search(vector[:-1], url)
    except HTTPError as exc:
        if exc.code != 400:
            raise AssertionError(f"Expected Triton to reject the shape with HTTP 400, got {exc.code}") from exc
        message = json.loads(exc.read())["error"]
        if "EMBEDDING" not in message or "shape" not in message.lower():
            raise AssertionError(f"Unexpected Triton error: {message}") from exc
    else:
        raise AssertionError("Triton accepted an embedding with the wrong dimension")
    ids, _ = checked_search(vector, catalog, url)
    if ids[0] != article["id"]:
        raise AssertionError(f"Search failed to recover after invalid input: {ids}")
    return {"invalid_status": 400, "error": message, "next_neighbor_ids": ids}


def run_case(encoder, catalog, url, case):
    vector = encoder.encode([case["query"]])[0]
    ids, articles = checked_search(vector, catalog, url)
    expected_id = case["expected_id"]
    rank = ids.index(expected_id) + 1 if expected_id in ids else None
    return {**case, "rank": rank, "neighbor_ids": ids, "neighbors": articles}


def evaluate(artifacts, url):
    catalog = artifacts / "catalog.sqlite"
    labels = load_labels(catalog)
    encoder = Encoder()
    index = faiss.read_index(str(artifacts / "index.faiss"))
    if index.ntotal != CATALOG_SIZE:
        raise AssertionError(f"Expected {CATALOG_SIZE} vectors, got {index.ntotal}")
    known = [check_known(encoder, index, catalog, url, article_id) for article_id in KNOWN_IDS]
    recovery = check_recovery(encoder, catalog, url)
    queries = [run_case(encoder, catalog, url, case) for case in labels["queries"]]
    hits = sum(case["rank"] is not None for case in queries)
    challenge = run_case(encoder, catalog, url, labels["challenge"])
    return {
        "catalog_size": index.ntotal,
        "embedding_dimension": index.d,
        "labels_sha256": hashlib.sha256(LABELS.read_bytes()).hexdigest(),
        "known": known,
        "recovery": recovery,
        "hits": hits,
        "query_count": len(queries),
        "hit_at_5": hits / len(queries),
        "queries": queries,
        "challenge": challenge,
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path(os.getenv("ARTIFACTS", "artifacts")))
    parser.add_argument("--url", default=os.getenv("TRITON_URL", DEFAULT_URL))
    parser.add_argument("--report", type=Path, help="Write all queries, responses and source descriptions as JSON.")
    args = parser.parse_args()
    report = evaluate(args.artifacts, args.url)
    print(f"Self retrieval: {len(report['known'])}/{len(KNOWN_IDS)}")
    print(f"Wrong dimension: HTTP 400; valid request after error: {report['recovery']['next_neighbor_ids']}")
    print(f"Hit@5: {report['hits']}/{report['query_count']} = {report['hit_at_5']:.4f}")
    print(json.dumps(report["challenge"], indent=2, ensure_ascii=False))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
