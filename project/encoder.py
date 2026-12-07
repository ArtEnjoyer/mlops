"""CPU inference for the pinned, pretrained 256-dimensional Model2Vec model."""

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from prepare_data import CACHE, cached_file, clean_text


DIMENSION = 256
MAX_TOKENS = 512


class Encoder:
    def __init__(self, cache=CACHE):
        self.tokenizer = Tokenizer.from_file(str(cached_file("tokenizer.json", cache)))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.unknown = self.tokenizer.token_to_id("[UNK]")
        self.weights = load_file(str(cached_file("model.safetensors", cache)))["embeddings"]
        if self.weights.shape != (self.tokenizer.get_vocab_size(), DIMENSION):
            raise ValueError(f"Unexpected pretrained embedding matrix: {self.weights.shape}")

    def encode(self, texts):
        tokens = self.tokenizer.encode_batch([clean_text(t) for t in texts], add_special_tokens=False)
        vectors = np.empty((len(tokens), DIMENSION), dtype=np.float32)
        for i, sequence in enumerate(tokens):
            ids = [token for token in sequence.ids if token != self.unknown]
            if not ids:
                raise ValueError(f"Text {i} has no known tokens")
            vectors[i] = self.weights[ids].mean(axis=0)
        norms = np.sqrt(np.sum(vectors * vectors, axis=1, keepdims=True))
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("Text produced a zero or non-finite embedding")
        return vectors / norms
