from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ai_scientist.rag.chunking import DocumentChunk


@dataclass
class VectorRecord:
    chunk_id: str
    source: str
    text: str
    embedding: list[float]


class InMemoryVectorStore:
    def __init__(self, store_path: str) -> None:
        self.store_path = Path(store_path)
        self.records: list[VectorRecord] = []
        self.load()

    def add(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            self.records.append(
                VectorRecord(
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    text=chunk.text,
                    embedding=embedding,
                )
            )
        self.save()

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[VectorRecord]:
        if not self.records:
            return []
        matrix = np.asarray([record.embedding for record in self.records], dtype=float)
        query = np.asarray(query_embedding, dtype=float)
        scores = matrix @ query
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [self.records[int(index)] for index in top_indices]

    def is_empty(self) -> bool:
        return not self.records

    def save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(record) for record in self.records]
        self.store_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self) -> None:
        if not self.store_path.exists():
            self.records = []
            return
        raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        self.records = [VectorRecord(**item) for item in raw]
