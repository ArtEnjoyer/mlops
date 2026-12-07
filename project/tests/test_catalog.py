"""Verify every persisted catalogue row and FAISS vector against the pinned source."""

import os
import sqlite3
import unittest
from contextlib import closing
from itertools import islice
from pathlib import Path

import faiss
import numpy as np

from encoder import DIMENSION, Encoder
from prepare_data import SHARD, cached_file, catalogue_rows


class FullCatalogBuildTests(unittest.TestCase):
    def test_all_rows_and_embeddings_match_source(self):
        count = 100_000
        bundle = Path(os.getenv("ARTIFACTS", "artifacts"))
        index = faiss.read_index(str(bundle / "index.faiss"))
        self.assertEqual((index.ntotal, index.d, index.metric_type),
                         (count, DIMENSION, faiss.METRIC_INNER_PRODUCT))
        source = catalogue_rows(cached_file(SHARD), count)
        encoder = Encoder()
        catalog = (bundle / "catalog.sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(catalog, uri=True)) as db:
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchall(), [("ok",)])
            records = db.execute("SELECT id, title, text FROM articles ORDER BY id")
            offset = 0
            # Use different batch boundaries from the default index builder.
            while rows := records.fetchmany(337):
                self.assertEqual(rows, list(islice(source, len(rows))), f"Rows starting at {offset}")
                rebuilt = encoder.encode([text for _, _, text in rows])
                persisted = index.reconstruct_n(offset, len(rows))
                np.testing.assert_allclose(persisted, rebuilt, atol=1e-6, rtol=1e-6,
                                           err_msg=f"Vectors starting at ID {offset}")
                np.testing.assert_allclose(np.linalg.norm(persisted, axis=1), 1.0, atol=1e-6, rtol=0)
                offset += len(rows)
        self.assertEqual(offset, count)
        self.assertIsNone(next(source, None))


if __name__ == "__main__":
    unittest.main()
