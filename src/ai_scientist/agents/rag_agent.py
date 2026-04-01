from __future__ import annotations

from typing import Any

from ai_scientist.agents.base import BaseAgent
from ai_scientist.providers.base import BaseEmbeddingProvider, BaseLLMProvider
from ai_scientist.rag.pipeline import RagService


class RagAgent(BaseAgent):
    name = "rag"
    description = "RAG agent with retriever + synthesizer."

    def __init__(
        self,
        rag_service: RagService,
        llm_provider: BaseLLMProvider,
        embedding_provider: BaseEmbeddingProvider,
    ) -> None:
        self.rag_service = rag_service
        self.llm_provider = llm_provider
        self.embedding_provider = embedding_provider

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        question = str(payload["question"])
        top_k = int(payload.get("top_k", 4))
        return self.rag_service.answer(
            question,
            llm_provider=self.llm_provider,
            embedding_provider=self.embedding_provider,
            top_k=top_k,
        )
