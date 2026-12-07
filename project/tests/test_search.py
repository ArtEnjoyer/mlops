"""End-to-end tests. Start the server with the full catalog before discovery."""

import os
import unittest
from pathlib import Path

import faiss

from encoder import Encoder
from evaluate import (
    CATALOG_SIZE,
    DEFAULT_URL,
    KNOWN_IDS,
    check_known,
    check_recovery,
    load_labels,
    run_case,
)


class FullCatalogSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        artifacts = Path(os.getenv("ARTIFACTS", "artifacts"))
        cls.catalog = artifacts / "catalog.sqlite"
        cls.labels = load_labels(cls.catalog)
        cls.url = os.getenv("TRITON_URL", DEFAULT_URL)
        cls.encoder = Encoder()
        cls.index = faiss.read_index(str(artifacts / "index.faiss"))
        if cls.index.ntotal != CATALOG_SIZE:
            raise AssertionError(f"Incorrect FAISS index size: {cls.index.ntotal}")

    def test_self_retrieval_and_neighbor_order(self):
        self.assertGreaterEqual(len(set(KNOWN_IDS)), 10)
        for article_id in KNOWN_IDS:
            with self.subTest(article_id=article_id):
                check_known(self.encoder, self.index, self.catalog, self.url, article_id)

    def test_invalid_dimension_then_valid_request(self):
        check_recovery(self.encoder, self.catalog, self.url)

    def test_held_out_titles(self):
        cases = self.labels["queries"]
        self.assertGreaterEqual(len(cases), 10)
        hits = 0
        for case in cases:
            with self.subTest(title=case["query"]):
                result = run_case(self.encoder, self.catalog, self.url, case)
                hits += result["rank"] is not None
        print(f"Hit@5: {hits}/{len(cases)} = {hits / len(cases):.4f}")
        run_case(self.encoder, self.catalog, self.url, self.labels["challenge"])


if __name__ == "__main__":
    unittest.main()
