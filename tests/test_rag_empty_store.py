from __future__ import annotations

from ai_scientist.rag.pipeline import RagService
from ai_scientist.rag.vector_store import InMemoryVectorStore


class ExplodingEmbeddingProvider:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("Embedding provider should not be called when the RAG store is empty")


def test_rag_retrieve_skips_embedding_when_store_empty(tmp_path) -> None:
    service = RagService(InMemoryVectorStore(str(tmp_path / "rag.json")))
    results = service.retrieve("any question", ExplodingEmbeddingProvider(), top_k=4)
    assert results == []
