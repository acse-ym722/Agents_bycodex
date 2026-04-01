from __future__ import annotations

from ai_scientist.kg.graph_store import KnowledgeGraphStore, KnowledgeTriple
from ai_scientist.rag.chunking import DocumentChunk
from ai_scientist.rag.vector_store import InMemoryVectorStore


def test_vector_store_roundtrip(tmp_path) -> None:
    store = InMemoryVectorStore(str(tmp_path / "rag.json"))
    chunks = [DocumentChunk(chunk_id="a", source="doc.txt", text="hello world")]
    store.add(chunks, [[1.0, 0.0]])
    hits = store.search([1.0, 0.0], top_k=1)
    assert hits[0].chunk_id == "a"


def test_graph_store_roundtrip(tmp_path) -> None:
    store = KnowledgeGraphStore(str(tmp_path / "kg.json"))
    store.add_triples([KnowledgeTriple(subject="A", relation="relates_to", object="B", source="unit-test")])
    hits = store.query("A")
    assert hits[0].object == "B"
