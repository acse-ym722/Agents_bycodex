from __future__ import annotations

import re
from typing import cast

from ai_scientist.config import ProviderConfig
from ai_scientist.providers.base import BaseLLMProvider
from ai_scientist.schemas import Message


class LocalTransformersProvider(BaseLLMProvider):
    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self._model = None
        self._tokenizer = None
        self._device = None

    def _lazy_load(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        if not self.config.model_path:
            raise ValueError("model_path is required for local_transformers provider")

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self._device == "cuda" else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_path, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.config.model_path,
            dtype=dtype,
            trust_remote_code=True,
        )
        self._model.to(self._device)
        self._model.eval()

    def _prepare_messages(self, messages: list[Message]) -> list[dict[str, str]]:
        payload = [message.model_dump() for message in messages]
        model_path = (self.config.model_path or "").lower()
        if "qwen3" not in model_path:
            return payload
        if any("/think" in item["content"] or "/no_think" in item["content"] for item in payload):
            return payload
        for item in payload:
            if item["role"] == "user":
                item["content"] = f"/no_think\n{item['content']}"
                break
        return payload

    def _render_prompt(self, messages: list[Message]) -> str:
        tokenizer = cast(object, self._tokenizer)
        payload = self._prepare_messages(messages)
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                return tokenizer.apply_chat_template(
                    payload,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass
        return "\n".join(f"{item['role']}: {item['content']}" for item in payload) + "\nassistant:"

    def _postprocess(self, text: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        if cleaned.startswith("<think>"):
            lines = [line for line in cleaned.splitlines() if not line.strip().startswith("<think>")]
            cleaned = "\n".join(lines).strip()
        return cleaned

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
    ) -> str:
        self._lazy_load()

        import torch

        tokenizer = self._tokenizer
        model = self._model
        if tokenizer is None or model is None or self._device is None:
            raise RuntimeError("Local model failed to initialize")

        prompt = self._render_prompt(messages)
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        input_length = inputs["input_ids"].shape[-1]
        chosen_temperature = temperature if temperature is not None else self.config.temperature
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens if max_new_tokens is not None else self.config.max_new_tokens,
            temperature=chosen_temperature,
            do_sample=chosen_temperature > 0,
            pad_token_id=tokenizer.eos_token_id,
        )
        output_tokens = generated[0][input_length:]
        text = tokenizer.decode(output_tokens, skip_special_tokens=True)
        return self._postprocess(text)
