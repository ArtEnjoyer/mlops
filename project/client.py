"""Encode a news query locally and request the five nearest article IDs over HTTP."""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np


DEFAULT_URL = "http://127.0.0.1:8500"


def search(vector, url=DEFAULT_URL):
    """Send an FP32 tensor using the Triton V2 HTTP protocol."""
    vector = np.asarray(vector, dtype=np.float32)
    payload = {
        "inputs": [{
            "name": "EMBEDDING",
            "shape": list(vector.shape),
            "datatype": "FP32",
            "data": vector.ravel().tolist(),
        }],
        "outputs": [{"name": "NEIGHBOR_IDS"}],
    }
    request = Request(
        f"{url.rstrip('/')}/v2/models/search/infer",
        data=json.dumps(payload, allow_nan=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        body = json.load(response)
    output, = body["outputs"]
    if (output["name"], output["datatype"], output["shape"]) != ("NEIGHBOR_IDS", "INT64", [5]):
        raise ValueError(f"Unexpected output tensor: {output}")
    values = output["data"]
    if len(values) != 5 or any(type(value) is not int for value in values):
        raise ValueError(f"Expected five integer IDs, got {values}")
    return np.asarray(values, dtype=np.int64)


def get_articles(ids, catalog: Path):
    """Resolve article IDs to source rows, preserving the requested rank order."""
    ids = [int(value) for value in ids]
    with closing(sqlite3.connect(Path(catalog).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        articles = []
        for article_id in ids:
            row = db.execute("SELECT id, title, text FROM articles WHERE id = ?", (article_id,)).fetchone()
            if row is None:
                raise KeyError(f"No article with ID {article_id} in {catalog}")
            articles.append(dict(row))
    return articles


def main():
    from encoder import Encoder

    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("query", nargs="?", help="news headline or description")
    source.add_argument("--id", type=int, help="use an existing article description as the query")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--url", default=DEFAULT_URL)
    args = parser.parse_args()
    catalog = args.artifacts / "catalog.sqlite"
    query = get_articles([args.id], catalog)[0]["text"] if args.id is not None else args.query
    embedding = Encoder().encode([query])[0]
    ids = search(embedding, args.url)
    print(json.dumps({
        "query": query,
        "NEIGHBOR_IDS": ids.tolist(),
        "articles": get_articles(ids, catalog),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
