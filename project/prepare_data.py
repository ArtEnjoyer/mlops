"""Download the pinned public inputs and iterate over the AG News catalogue."""

import argparse
import hashlib
import html
import http.client
import os
import shutil
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
DATASET = "sentence-transformers/agnews"
DATA_REVISION = "e8a1e3d19a3c0c6da937ceaebc94a120b5003b9d"
MODEL = "minishlab/potion-base-8M"
MODEL_REVISION = "bf8b056651a2c21b8d2565580b8569da283cab23"
SHARD = "train-00000-of-00001.parquet"
MODEL_URL = f"https://huggingface.co/{MODEL}/resolve/{MODEL_REVISION}"
DATA_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{DATA_REVISION}/pair"
SOURCES = {
    SHARD: (f"{DATA_URL}/{SHARD}", "6b1027ae7d9ac3c7299c6c11ae24b13b917e76135b0f672b948a381503a59809"),
    "tokenizer.json": (f"{MODEL_URL}/tokenizer.json", "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50"),
    "model.safetensors": (f"{MODEL_URL}/model.safetensors", "f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2"),
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, destination):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as response, destination.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code not in {408, 429, 500, 502, 503, 504}:
                raise
            if attempt == 2:
                raise
            print(f"Retrying HTTPS download after {error}", flush=True)
            time.sleep(2 ** attempt)


def cached_file(name, cache=CACHE):
    url, expected = SOURCES[name]
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    if path.is_file() and sha256(path) == expected:
        return path
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as pending:
        temporary = Path(pending.name)
    try:
        print(f"Downloading {name} ...", flush=True)
        download(url, temporary)
        if sha256(temporary) != expected:
            raise ValueError(f"{name}: downloaded file does not match pinned SHA-256 {expected}")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def clean_text(text):
    """Canonical representation used for duplicate detection and tokenization."""
    return " ".join(unicodedata.normalize("NFKC", html.unescape(text)).split())


def catalogue_rows(path, count):
    import pyarrow.parquet as pq

    seen = set()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["title", "description"]):
        for title, description in zip(*(column.to_pylist() for column in batch.columns), strict=True):
            if not title or not description:
                continue
            text = clean_text(description).casefold()
            heading = clean_text(title).casefold()
            if not heading or len(text.split()) < 4 or text == heading or text in seen:
                continue
            article_id = len(seen)
            seen.add(text)
            yield article_id, title, description
            if len(seen) == count:
                return
    raise ValueError(f"Only {len(seen)} eligible distinct descriptions for requested {count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and verify the source data and model")
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    for filename in SOURCES:
        print(cached_file(filename, args.cache))
