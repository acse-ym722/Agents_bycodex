from __future__ import annotations

from typing import cast

import numpy as np

from ai_scientist.config import ProviderConfig
from ai_scientist.providers.base import BaseEmbeddingProvider


class LocalEmbeddingProvider(BaseEmbeddingProvider):
    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self._model = None
        self._tokenizer = None
        self._device = None

    def _lazy_load(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        if not self.config.model_path:
            raise ValueError("model_path is required for local_embedding provider")

        import torch
        from transformers import AutoModel, AutoTokenizer

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_path, trust_remote_code=True)
        self._model = AutoModel.from_pretrained(self.config.model_path, trust_remote_code=True)
        self._model.to(self._device)
        self._model.eval()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self._lazy_load()

        import torch

        tokenizer = self._tokenizer
        model = self._model
        if tokenizer is None or model is None or self._device is None:
            raise RuntimeError("Embedding model failed to initialize")

        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {key: value.to(self._device) for key, value in encoded.items()}
        with torch.no_grad():
            output = model(**encoded)
        token_embeddings = output.last_hidden_state
        attention_mask = cast(torch.Tensor, encoded["attention_mask"]).unsqueeze(-1).expand(token_embeddings.size())
        masked = token_embeddings * attention_mask
        summed = masked.sum(dim=1)
        counts = attention_mask.sum(dim=1).clamp(min=1)
        embeddings = summed / counts
        normalized = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        return np.asarray(normalized.cpu()).tolist()
