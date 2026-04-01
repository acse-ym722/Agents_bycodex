from __future__ import annotations

from pathlib import Path

from ai_scientist.providers.base import BaseEmbeddingProvider, BaseLLMProvider
from ai_scientist.rag.chunking import TextChunker
from ai_scientist.rag.vector_store import InMemoryVectorStore, VectorRecord
from ai_scientist.schemas import Message


class RagService:
    def __init__(self, store: InMemoryVectorStore) -> None:
        self.store = store

    def index_directory(
        self,
        directory: str,
        embedding_provider: BaseEmbeddingProvider,
        *,
        glob_pattern: str = "*",
        extensions: list[str] | None = None,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
    ) -> int:
        base_dir = Path(directory)
        if not base_dir.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        allowed = {suffix.lower() for suffix in (extensions or [])}
        chunker = TextChunker(chunk_size=chunk_size, overlap=chunk_overlap)
        all_chunks = []
        for path in sorted(base_dir.rglob(glob_pattern)):
            if not path.is_file():
                continue
            if allowed and path.suffix.lower() not in allowed:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            all_chunks.extend(chunker.split(text, str(path)))

        if not all_chunks:
            return 0

        embeddings = embedding_provider.embed_texts([chunk.text for chunk in all_chunks])
        self.store.add(all_chunks, embeddings)
        return len(all_chunks)

    def retrieve(
        self,
        question: str,
        embedding_provider: BaseEmbeddingProvider,
        *,
        top_k: int = 4,
    ) -> list[VectorRecord]:
        if self.store.is_empty():
            return []
        query_embedding = embedding_provider.embed_texts([question])[0]
        return self.store.search(query_embedding, top_k=top_k)

    def answer(
        self,
        question: str,
        *,
        llm_provider: BaseLLMProvider,
        embedding_provider: BaseEmbeddingProvider,
        top_k: int = 4,
        extra_system_context: str | None = None,
    ) -> dict[str, object]:
        hits = self.retrieve(question, embedding_provider, top_k=top_k)
        context = "\n\n".join(f"[{item.source}]\n{item.text}" for item in hits)
        system_prompt = "You answer using the retrieved context. If context is insufficient, say so clearly."
        if extra_system_context:
            system_prompt += f"\n\nPersonalization Context:\n{extra_system_context}"
        messages = [
            Message(
                role="system",
                content=system_prompt,
            ),
            Message(
                role="user",
                content=f"Question:\n{question}\n\nContext:\n{context}",
            ),
        ]
        answer = llm_provider.generate(messages)
        return {
            "answer": answer,
            "references": [{"source": item.source, "chunk_id": item.chunk_id} for item in hits],
        }
