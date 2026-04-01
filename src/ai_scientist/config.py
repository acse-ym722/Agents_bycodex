from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class PathsConfig(BaseModel):
    rag_store: str = "data/rag_store.json"
    kg_store: str = "data/kg_store.json"
    knowledge_dir: str = "data/knowledge"
    user_profile_store: str = "data/user_profile_store.json"
    conversation_store: str = "data/conversation_store.json"


class DefaultsConfig(BaseModel):
    llm: str
    embedding: str


class ProviderConfig(BaseModel):
    type: str
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    model_path: str | None = None
    temperature: float = 0.2
    max_new_tokens: int = 512


class AgentConfig(BaseModel):
    type: str
    llm: str | None = None
    embedding: str | None = None


class AppConfig(BaseModel):
    project_name: str = "AI Scientist"
    paths: PathsConfig
    defaults: DefaultsConfig
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    agents: dict[str, AgentConfig] = Field(default_factory=dict)


def resolve_project_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return Path.cwd() / path


def load_config(config_path: str | None = None) -> AppConfig:
    load_dotenv()
    source = config_path or os.getenv("AI_SCIENTIST_CONFIG") or "config/default.yaml"
    path = resolve_project_path(source)
    with path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    return AppConfig.model_validate(raw)
