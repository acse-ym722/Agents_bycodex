from __future__ import annotations

import os
from collections.abc import Iterator

from openai import OpenAI

from ai_scientist.config import ProviderConfig
from ai_scientist.providers.base import BaseLLMProvider
from ai_scientist.schemas import Message


class OpenAICompatibleProvider(BaseLLMProvider):
    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        if not config.api_key_env:
            raise ValueError("api_key_env is required for openai-compatible providers")
        api_key = os.getenv(config.api_key_env)
        if not api_key:
            raise ValueError(f"Missing environment variable: {config.api_key_env}")
        self.client = OpenAI(api_key=api_key, base_url=config.base_url)

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[message.model_dump() for message in messages],
            temperature=temperature if temperature is not None else self.config.temperature,
            max_tokens=max_new_tokens if max_new_tokens is not None else self.config.max_new_tokens,
        )
        content = response.choices[0].message.content
        return content or ""

    def stream_generate(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
    ) -> Iterator[str]:
        stream = self.client.chat.completions.create(
            model=self.config.model,
            messages=[message.model_dump() for message in messages],
            temperature=temperature if temperature is not None else self.config.temperature,
            max_tokens=max_new_tokens if max_new_tokens is not None else self.config.max_new_tokens,
            stream=True,
        )
        for event in stream:
            if not event.choices:
                continue
            delta = event.choices[0].delta.content or ""
            if delta:
                yield delta
