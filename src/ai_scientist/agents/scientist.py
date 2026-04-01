from __future__ import annotations

from typing import Any

from ai_scientist.agents.base import BaseAgent
from ai_scientist.kg.graph_store import triples_to_dicts
from ai_scientist.providers.base import BaseEmbeddingProvider, BaseLLMProvider
from ai_scientist.rag.pipeline import RagService
from ai_scientist.schemas import Message


class ScientistAgent(BaseAgent):
    name = "scientist"
    description = "Hybrid agent that combines direct LLM, RAG context, and KG context."

    def __init__(
        self,
        llm_provider: BaseLLMProvider,
        embedding_provider: BaseEmbeddingProvider,
        rag_service: RagService,
        graph_store: object,
    ) -> None:
        self.llm_provider = llm_provider
        self.embedding_provider = embedding_provider
        self.rag_service = rag_service
        self.graph_store = graph_store

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        question = str(payload["question"])
        entity = str(payload.get("entity", "")).strip()
        rag_hits = self.rag_service.retrieve(question, self.embedding_provider, top_k=int(payload.get("top_k", 4)))
        graph_hits = self.graph_store.query(entity) if entity else []
        context_blocks = [f"[RAG:{item.source}]\n{item.text}" for item in rag_hits]
        if graph_hits:
            context_blocks.append(f"[KG:{entity}]\n{triples_to_dicts(graph_hits)}")

        messages = [
            Message(
                role="system",
                content="You are an AI scientist assistant. Use retrieval and graph context when relevant.",
            ),
            Message(
                role="user",
                content=f"Question:\n{question}\n\nContext:\n" + "\n\n".join(context_blocks),
            ),
        ]
        answer = self.llm_provider.generate(messages)
        return {
            "answer": answer,
            "references": [{"source": item.source, "chunk_id": item.chunk_id} for item in rag_hits],
            "graph": triples_to_dicts(graph_hits),
        }
