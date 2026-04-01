from __future__ import annotations

from ai_scientist.config import ProviderConfig
from ai_scientist.providers.openai_compatible import OpenAICompatibleProvider


class PoeProvider(OpenAICompatibleProvider):
    def __init__(self, config: ProviderConfig) -> None:
        if not config.base_url:
            config = config.model_copy(update={"base_url": "https://api.poe.com/v1"})
        super().__init__(config)
