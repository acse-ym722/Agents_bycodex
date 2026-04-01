from __future__ import annotations

from typing import Any

from ai_scientist.agents.base import BaseAgent
from ai_scientist.kg.graph_store import (
    KnowledgeGraphStore,
    KnowledgeTriple,
    heuristic_extract_triples,
    llm_extract_triples,
    triples_to_dicts,
)
from ai_scientist.providers.base import BaseLLMProvider


class KnowledgeGraphAgent(BaseAgent):
    name = "kg"
    description = "Knowledge graph extraction and query agent."

    def __init__(self, graph_store: KnowledgeGraphStore, llm_provider: BaseLLMProvider) -> None:
        self.graph_store = graph_store
        self.llm_provider = llm_provider

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        operation = payload.get("operation", "query")
        if operation == "extract":
            text = str(payload["text"])
            source = payload.get("source")
            triples = llm_extract_triples(text, self.llm_provider, source=source)
            if not triples:
                triples = heuristic_extract_triples(text, source=source)
            self.graph_store.add_triples(triples)
            return {"triples": triples_to_dicts(triples)}

        if operation == "add":
            triples = [KnowledgeTriple(**item) for item in payload.get("triples", [])]
            self.graph_store.add_triples(triples)
            return {"triples": triples_to_dicts(triples)}

        entity = str(payload["entity"])
        triples = self.graph_store.query(entity)
        return {"triples": triples_to_dicts(triples)}
