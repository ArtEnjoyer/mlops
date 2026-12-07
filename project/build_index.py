"""Build a versioned catalogue and an exact cosine-similarity FAISS index."""

import argparse
import json
import os
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from itertools import islice
from pathlib import Path

import faiss

from encoder import DIMENSION, MAX_TOKENS, Encoder
from prepare_data import (
    CACHE, DATA_REVISION, DATASET, MODEL, MODEL_REVISION, ROOT, SHARD, SOURCES,
    cached_file, catalogue_rows, sha256,
)


def peak_rss_bytes():
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def make_bundle(directory, count, batch_size, cache):
    started = time.monotonic()
    source = cached_file(SHARD, cache)
    encoder = Encoder(cache)
    index = faiss.IndexFlatIP(DIMENSION)
    rows = catalogue_rows(source, count)
    db_path = directory / "catalog.sqlite"
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("CREATE TABLE articles(id INTEGER PRIMARY KEY, title TEXT NOT NULL, text TEXT NOT NULL)")
        while batch := list(islice(rows, batch_size)):
            vectors = encoder.encode([description for _, _, description in batch])
            index.add(vectors)
            db.executemany("INSERT INTO articles VALUES (?, ?, ?)", batch)
        db.commit()
        unique_ids, first, last = db.execute("SELECT COUNT(DISTINCT id), MIN(id), MAX(id) FROM articles").fetchone()
    if (unique_ids, first, last, index.ntotal) != (count, 0, count - 1, count):
        raise RuntimeError("The catalogue IDs and vector positions do not agree")
    index_path = directory / "index.faiss"
    faiss.write_index(index, str(index_path))
    del index
    saved = faiss.read_index(str(index_path))
    if (saved.ntotal, saved.d, saved.metric_type) != (count, DIMENSION, faiss.METRIC_INNER_PRODUCT):
        raise RuntimeError("Index read-back check failed")

    paths = (index_path, db_path)
    files = {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size} for path in paths}
    return {
        "dataset": DATASET, "dataset_revision": DATA_REVISION, "split": "pair/train",
        "model": MODEL, "model_revision": MODEL_REVISION, "max_tokens": MAX_TOKENS,
        "count": saved.ntotal, "dimension": saved.d, "unique_ids": unique_ids,
        "index": "IndexFlatIP", "similarity": "cosine",
        "source_sha256": {name: checksum for name, (_, checksum) in SOURCES.items()},
        "files": files, "batch_size": batch_size,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "peak_rss_bytes": peak_rss_bytes(),
    }


def existing_bundle(output, count):
    manifest_path = output / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"{output} already contains other files. Select a new --output directory.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest["count"], manifest["dataset_revision"], manifest["model_revision"]) != (
        count, DATA_REVISION, MODEL_REVISION
    ):
        raise ValueError(f"{output} contains a different build. Select a new --output directory.")
    for name in ("index.faiss", "catalog.sqlite"):
        if sha256(output / name) != manifest["files"][name]["sha256"]:
            raise ValueError(f"{output / name} failed SHA-256 verification. Rebuild in a new --output directory.")
    return manifest


def build(output, count, batch_size, cache):
    if count < 5 or batch_size < 1:
        raise ValueError("count must be at least 5 and batch-size must be positive")
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        return existing_bundle(output, count)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "bundle"
        staging.mkdir()
        manifest = make_bundle(staging, count, batch_size, cache)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if output.is_dir() and not any(output.iterdir()):
            output.rmdir()
        try:
            os.rename(staging, output)
        except OSError:
            if output.is_dir():
                return existing_bundle(output, count)
            raise
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    print(json.dumps(build(args.output, args.count, args.batch_size, args.cache), indent=2))
