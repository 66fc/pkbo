"""Tests for TF-IDF embedder."""

from pathlib import Path

from pkbo.embeddings.embedder import TFIDFEmbedder


class TestTFIDFEmbedder:
    def test_fit_on_corpus(self):
        texts = [
            "Python async programming patterns and best practices",
            "Docker container deployment and management tips",
            "Async Python with FastAPI for web services",
        ]
        embedder = TFIDFEmbedder(dimension=64)
        embedder.fit(texts)
        assert embedder._fitted
        assert len(embedder._vocab) > 0

    def test_embed_returns_vectors(self):
        texts = [
            "Python async programming",
            "Docker container management",
            "Web development with Python",
        ]
        embedder = TFIDFEmbedder(dimension=32)
        embedder.fit(texts)
        vectors = embedder.embed(texts)
        assert len(vectors) == 3
        assert all(len(v) == embedder.dimension for v in vectors)

    def test_embed_query(self):
        texts = ["machine learning basics", "deep learning advanced"]
        embedder = TFIDFEmbedder(dimension=32)
        embedder.fit(texts)
        vec = embedder.embed_query("machine learning")
        assert len(vec) == embedder.dimension

    def test_embed_without_fit_returns_zeros(self):
        embedder = TFIDFEmbedder()
        vectors = embedder.embed(["some text"])
        assert len(vectors) == 1
        assert all(v == 0.0 for v in vectors[0])

    def test_empty_corpus_fit(self):
        embedder = TFIDFEmbedder()
        embedder.fit([])
        assert embedder._fitted

    def test_similar_texts_closer(self):
        texts = [
            "apple banana orange fruit",
            "fruit salad apple pear",
            "car engine transmission brake automobile vehicle",
        ]
        embedder = TFIDFEmbedder(dimension=32)
        embedder.fit(texts)
        vectors = embedder.embed(texts)

        import numpy as np
        sim_0_1 = np.dot(vectors[0], vectors[1])
        sim_0_2 = np.dot(vectors[0], vectors[2])
        assert sim_0_1 > sim_0_2

    def test_save_and_load(self, temp_kb_path):
        texts = ["test document one", "another test document"]
        embedder = TFIDFEmbedder(dimension=32)
        embedder.fit(texts)

        save_path = temp_kb_path / "embedder.json"
        embedder.save(save_path)
        assert save_path.exists()

        embedder2 = TFIDFEmbedder()
        embedder2.load(save_path)
        assert embedder2._fitted
        assert embedder2._vocab == embedder._vocab

    def test_load_nonexistent(self, temp_kb_path):
        embedder = TFIDFEmbedder()
        embedder.load(temp_kb_path / "nonexistent.json")
        assert not embedder._fitted


class TestTokenizer:
    def test_tokenize_extracts_unigrams_and_bigrams(self):
        text = "hello world"
        tokens = TFIDFEmbedder._tokenize(text)
        assert "hello" in tokens
        assert "world" in tokens
        assert "hello_world" in tokens

    def test_tokenize_filters_short_tokens(self):
        text = "a b c ab cd ef"
        tokens = TFIDFEmbedder._tokenize(text)
        # "a", "b", "c" are too short (< 2 chars)
        assert "a" not in tokens
        assert "ab" in tokens
