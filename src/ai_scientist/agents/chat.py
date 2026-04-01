from __future__ import annotations

from typing import Any

from ai_scientist.agents.base import BaseAgent
from ai_scientist.providers.base import BaseLLMProvider
from ai_scientist.schemas import Message


class ChatAgent(BaseAgent):
    name = "chat"
    description = "Direct chat agent on top of any configured LLM provider."

    def __init__(self, llm_provider: BaseLLMProvider) -> None:
        self.llm_provider = llm_provider

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_messages = payload.get("messages", [])
        messages = [Message.model_validate(item) for item in raw_messages]
        content = self.llm_provider.generate(messages)
        return {"content": content}
