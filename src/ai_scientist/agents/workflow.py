from __future__ import annotations

from typing import Any

from ai_scientist.agents.base import BaseAgent
from ai_scientist.providers.base import BaseEmbeddingProvider, BaseLLMProvider
from ai_scientist.workflows.multi_agent import MultiAgentWorkflowService


class WorkflowAgent(BaseAgent):
    name = "workflow"
    description = "Planner / Researcher / Critic / Executor collaborative workflow."

    def __init__(
        self,
        workflow_service: MultiAgentWorkflowService,
        llm_provider: BaseLLMProvider,
        embedding_provider: BaseEmbeddingProvider,
    ) -> None:
        self.workflow_service = workflow_service
        self.llm_provider = llm_provider
        self.embedding_provider = embedding_provider

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.workflow_service.run(
            task=str(payload["task"]),
            llm_provider=self.llm_provider,
            embedding_provider=self.embedding_provider,
            user_id=payload.get("user_id"),
            session_id=payload.get("session_id"),
            include_profile=bool(payload.get("include_profile", True)),
            use_rag=bool(payload.get("use_rag", True)),
            entity=payload.get("entity"),
            top_k=int(payload.get("top_k", 4)),
        )
