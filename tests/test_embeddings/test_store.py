"""Tests for SimpleVectorStore."""

from pathlib import Path

from pkbo.core.entry import KnowledgeEntry
from pkbo.embeddings.embedder import TFIDFEmbedder
from pkbo.embeddings.store import SimpleVectorStore


def make_entry(rel_path: str, body: str, content_hash: str = "abc123") -> KnowledgeEntry:
    return KnowledgeEntry(
        relative_path=Path(rel_path),
        absolute_path=Path(f"/kb/{rel_path}"),
        body=body,
        content_hash=content_hash,
        frontmatter={"title": rel_path.replace(".md", ""), "tags": ["test"]},
    )


class TestSimpleVectorStore:
    def test_upsert_and_count(self, temp_kb_path):
        embedder = TFIDFEmbedder(dimension=16)
        embedder.fit(["test body content", "another body"])
        store = SimpleVectorStore(temp_kb_path, "test_collection")

        entry = make_entry("note1.md", "test body content")
        count = store.upsert(entry, embedder)
        assert count == 1
        assert store.count() == 1

    def test_upsert_batch(self, temp_kb_path):
        texts = ["first document body", "second document text", "third document here"]
        embedder = TFIDFEmbedder(dimension=16)
        embedder.fit(texts)

        store = SimpleVectorStore(temp_kb_path, "batch_test")
        entries = [
            make_entry(f"doc{i}.md", text, f"hash{i}")
            for i, text in enumerate(texts)
        ]
        count = store.upsert_batch(entries, embedder)
        assert count == 3
        assert store.count() == 3

    def test_upsert_batch_skips_same_hash(self, temp_kb_path):
        texts = ["document one", "document two"]
        embedder = TFIDFEmbedder(dimension=16)
        embedder.fit(texts)

        store = SimpleVectorStore(temp_kb_path, "skip_test")
        entries = [make_entry("doc1.md", texts[0], "hash_A")]
        count1 = store.upsert_batch(entries, embedder)
        assert count1 == 1

        # Second call with same hash should skip
        entries2 = [make_entry("doc1.md", texts[0], "hash_A")]
        count2 = store.upsert_batch(entries2, embedder)
        assert count2 == 0

    def test_upsert_batch_force_reprocesses(self, temp_kb_path):
        texts = ["document to reprocess"]
        embedder = TFIDFEmbedder(dimension=16)
        embedder.fit(texts)

        store = SimpleVectorStore(temp_kb_path, "force_test")
        entry = make_entry("doc.md", texts[0], "hash_X")
        store.upsert(entry, embedder)

        # Force should re-process even with same hash
        count = store.upsert_batch([entry], embedder, force=True)
        assert count == 1

    def test_query_returns_results(self, temp_kb_path):
        texts = [
            "python async programming patterns",
            "docker container deployment guide",
            "python web framework comparison",
        ]
        embedder = TFIDFEmbedder(dimension=32)
        embedder.fit(texts)

        store = SimpleVectorStore(temp_kb_path, "query_test")
        entries = [
            make_entry(f"doc{i}.md", text, f"h{i}")
            for i, text in enumerate(texts)
        ]
        store.upsert_batch(entries, embedder)

        results = store.query(embedder, "python programming", top_k=2)
        assert len(results) == 2
        # Python-related docs should rank higher
        assert "doc0.md" in results[0].path or "doc2.md" in results[0].path

    def test_query_with_tag_filter(self, temp_kb_path):
        texts = ["python content", "docker content"]
        embedder = TFIDFEmbedder(dimension=16)
        embedder.fit(texts)

        store = SimpleVectorStore(temp_kb_path, "tag_filter_test")
        entries = [
            KnowledgeEntry(
                relative_path=Path("py.md"),
                absolute_path=Path("/kb/py.md"),
                body=texts[0],
                content_hash="h0",
                frontmatter={"tags": ["python"]},
            ),
            KnowledgeEntry(
                relative_path=Path("dk.md"),
                absolute_path=Path("/kb/dk.md"),
                body=texts[1],
                content_hash="h1",
                frontmatter={"tags": ["docker"]},
            ),
        ]
        store.upsert_batch(entries, embedder)

        results = store.query(embedder, "content", filter_tags=["docker"])
        assert len(results) == 1
        assert results[0].path == "dk.md"

    def test_delete_removes_entry(self, temp_kb_path):
        embedder = TFIDFEmbedder(dimension=16)
        embedder.fit(["some text"])
        store = SimpleVectorStore(temp_kb_path, "delete_test")

        entry = make_entry("remove_me.md", "some text")
        store.upsert(entry, embedder)
        assert store.count() == 1

        store.delete("remove_me.md")
        assert store.count() == 0

    def test_get_vector(self, temp_kb_path):
        embedder = TFIDFEmbedder(dimension=16)
        embedder.fit(["vector test"])
        store = SimpleVectorStore(temp_kb_path, "get_test")

        entry = make_entry("vec.md", "vector test")
        store.upsert(entry, embedder)

        vec = store.get_vector("vec.md")
        assert vec is not None
        assert len(vec) == embedder.dimension

    def test_persists_to_disk(self, temp_kb_path):
        embedder = TFIDFEmbedder(dimension=16)
        embedder.fit(["persist test"])
        store1 = SimpleVectorStore(temp_kb_path, "persist_collection")
        store1.upsert(make_entry("p.md", "persist test"), embedder)

        store2 = SimpleVectorStore(temp_kb_path, "persist_collection")
        assert store2.count() == 1
