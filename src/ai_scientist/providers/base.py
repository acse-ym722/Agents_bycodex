from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator

from ai_scientist.schemas import Message


class BaseLLMProvider(ABC):
    @abstractmethod
    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
    ) -> str:
        raise NotImplementedError

    def stream_generate(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
    ) -> Iterator[str]:
        text = self.generate(messages, temperature=temperature, max_new_tokens=max_new_tokens)
        chunk_size = 48
        for start in range(0, len(text), chunk_size):
            yield text[start : start + chunk_size]


class BaseEmbeddingProvider(ABC):
    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError
