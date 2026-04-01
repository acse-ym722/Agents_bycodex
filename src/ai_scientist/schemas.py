from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    provider: str | None = None
    messages: list[Message]
    temperature: float | None = None
    max_new_tokens: int | None = None
    user_id: str | None = None
    session_id: str | None = None
    include_profile: bool = True


class ChatResponse(BaseModel):
    provider: str
    content: str


class RagIndexRequest(BaseModel):
    directory: str
    glob_pattern: str = "*"
    extensions: list[str] = Field(default_factory=lambda: [".txt", ".md", ".py", ".json", ".csv"])
    chunk_size: int = 800
    chunk_overlap: int = 120


class RagQueryRequest(BaseModel):
    question: str
    provider: str | None = None
    embedding_provider: str | None = None
    top_k: int = 4
    user_id: str | None = None
    session_id: str | None = None
    include_profile: bool = True


class Triple(BaseModel):
    subject: str
    relation: str
    object: str
    source: str | None = None


class KgTriplesRequest(BaseModel):
    triples: list[Triple]


class KgExtractRequest(BaseModel):
    text: str
    provider: str | None = None
    source: str | None = None


class AgentRunRequest(BaseModel):
    payload: dict[str, Any] = Field(default_factory=dict)


class WorkflowRequest(BaseModel):
    task: str
    provider: str | None = None
    embedding_provider: str | None = None
    user_id: str | None = None
    session_id: str | None = None
    include_profile: bool = True
    use_rag: bool = True
    entity: str | None = None
    top_k: int = 4
    temperature: float | None = None
    max_new_tokens: int | None = 768
