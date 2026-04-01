from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from ai_scientist.agents.base import BaseAgent
from ai_scientist.agents.chat import ChatAgent
from ai_scientist.agents.kg_agent import KnowledgeGraphAgent
from ai_scientist.agents.rag_agent import RagAgent
from ai_scientist.agents.scientist import ScientistAgent
from ai_scientist.agents.workflow import WorkflowAgent
from ai_scientist.config import AppConfig
from ai_scientist.kg.graph_store import KnowledgeGraphStore
from ai_scientist.memory.user_profile import UserProfileService
from ai_scientist.providers.base import BaseEmbeddingProvider, BaseLLMProvider
from ai_scientist.providers.factory import build_embedding_provider, build_llm_provider
from ai_scientist.rag.pipeline import RagService
from ai_scientist.rag.vector_store import InMemoryVectorStore
from ai_scientist.schemas import Message
from ai_scientist.workflows.multi_agent import MultiAgentWorkflowService


@dataclass
class Runtime:
    config: AppConfig
    llm_cache: dict[str, BaseLLMProvider] = field(default_factory=dict)
    embedding_cache: dict[str, BaseEmbeddingProvider] = field(default_factory=dict)
    agents: dict[str, BaseAgent] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rag_service = RagService(InMemoryVectorStore(self.config.paths.rag_store))
        self.graph_store = KnowledgeGraphStore(self.config.paths.kg_store)
        self.user_profile_service = UserProfileService(
            self.config.paths.user_profile_store,
            self.config.paths.conversation_store,
        )
        self.workflow_service = MultiAgentWorkflowService(
            self.rag_service,
            self.graph_store,
            self.user_profile_service,
        )

    def get_llm(self, name: str | None = None) -> BaseLLMProvider:
        provider_name = name or self.config.defaults.llm
        if provider_name not in self.llm_cache:
            provider_config = self.config.providers[provider_name]
            self.llm_cache[provider_name] = build_llm_provider(provider_name, provider_config)
        return self.llm_cache[provider_name]

    def get_embedding(self, name: str | None = None) -> BaseEmbeddingProvider:
        provider_name = name or self.config.defaults.embedding
        if provider_name not in self.embedding_cache:
            provider_config = self.config.providers[provider_name]
            self.embedding_cache[provider_name] = build_embedding_provider(provider_name, provider_config)
        return self.embedding_cache[provider_name]

    def build_agents(self) -> dict[str, BaseAgent]:
        if self.agents:
            return self.agents
        for name, config in self.config.agents.items():
            if config.type == "chat":
                self.agents[name] = ChatAgent(self.get_llm(config.llm))
            elif config.type == "rag":
                self.agents[name] = RagAgent(
                    self.rag_service,
                    self.get_llm(config.llm),
                    self.get_embedding(config.embedding),
                )
            elif config.type == "kg":
                self.agents[name] = KnowledgeGraphAgent(self.graph_store, self.get_llm(config.llm))
            elif config.type == "scientist":
                self.agents[name] = ScientistAgent(
                    self.get_llm(config.llm),
                    self.get_embedding(config.embedding),
                    self.rag_service,
                    self.graph_store,
                )
            elif config.type == "workflow":
                self.agents[name] = WorkflowAgent(
                    self.workflow_service,
                    self.get_llm(config.llm),
                    self.get_embedding(config.embedding),
                )
            else:
                raise ValueError(f"Unsupported agent type: {config.type}")
        return self.agents

    def build_profile_context(self, user_id: str | None, session_id: str | None = None) -> str:
        if not user_id:
            return ""
        return self.user_profile_service.render_profile_context(user_id, session_id=session_id)

    def personalize_messages(
        self,
        messages: list[Message],
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        include_profile: bool = True,
    ) -> list[Message]:
        if not include_profile or not user_id:
            return messages
        profile_context = self.build_profile_context(user_id, session_id=session_id)
        if not profile_context:
            return messages
        personalization = Message(
            role="system",
            content=(
                "Use the following user profile and recent conversation context to make replies more "
                "personalized, helpful, and consistent.\n\n"
                f"{profile_context}"
            ),
        )
        return [personalization, *messages]

    def record_interaction(
        self,
        *,
        user_id: str | None,
        session_id: str | None,
        messages: list[Message],
        assistant_content: str,
        provider_name: str | None,
        channel: str,
        llm_provider: BaseLLMProvider | None = None,
    ) -> None:
        user_messages = [message.content for message in messages if message.role == "user"]
        self.user_profile_service.record_interaction(
            user_id=user_id,
            session_id=session_id,
            user_messages=user_messages,
            assistant_content=assistant_content,
            provider_name=provider_name,
            channel=channel,
            llm_provider=llm_provider,
        )

    def chat(
        self,
        *,
        provider_name: str,
        messages: list[Message],
        temperature: float | None = None,
        max_new_tokens: int | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        include_profile: bool = True,
        channel: str = "chat",
    ) -> str:
        provider = self.get_llm(provider_name)
        effective_messages = self.personalize_messages(
            messages,
            user_id=user_id,
            session_id=session_id,
            include_profile=include_profile,
        )
        content = provider.generate(
            effective_messages,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
        self.record_interaction(
            user_id=user_id,
            session_id=session_id,
            messages=messages,
            assistant_content=content,
            provider_name=provider_name,
            channel=channel,
            llm_provider=provider,
        )
        return content

    def stream_chat(
        self,
        *,
        provider_name: str,
        messages: list[Message],
        temperature: float | None = None,
        max_new_tokens: int | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        include_profile: bool = True,
        channel: str = "chat",
    ) -> Iterator[str]:
        provider = self.get_llm(provider_name)
        effective_messages = self.personalize_messages(
            messages,
            user_id=user_id,
            session_id=session_id,
            include_profile=include_profile,
        )
        chunks: list[str] = []
        for chunk in provider.stream_generate(
            effective_messages,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        ):
            chunks.append(chunk)
            yield chunk
        self.record_interaction(
            user_id=user_id,
            session_id=session_id,
            messages=messages,
            assistant_content="".join(chunks),
            provider_name=provider_name,
            channel=channel,
            llm_provider=provider,
        )
