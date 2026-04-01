from __future__ import annotations

from ai_scientist.config import ProviderConfig
from ai_scientist.providers.base import BaseEmbeddingProvider, BaseLLMProvider
from ai_scientist.providers.embeddings import LocalEmbeddingProvider
from ai_scientist.providers.local_transformers import LocalTransformersProvider
from ai_scientist.providers.openai_compatible import OpenAICompatibleProvider
from ai_scientist.providers.poe import PoeProvider


def build_llm_provider(name: str, config: ProviderConfig) -> BaseLLMProvider:
    if config.type == "poe":
        return PoeProvider(config)
    if config.type == "openai_compatible":
        return OpenAICompatibleProvider(config)
    if config.type == "local_transformers":
        return LocalTransformersProvider(config)
    raise ValueError(f"Unsupported llm provider type for {name}: {config.type}")


def build_embedding_provider(name: str, config: ProviderConfig) -> BaseEmbeddingProvider:
    if config.type == "local_embedding":
        return LocalEmbeddingProvider(config)
    raise ValueError(f"Unsupported embedding provider type for {name}: {config.type}")
