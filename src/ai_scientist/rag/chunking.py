from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DocumentChunk:
    chunk_id: str
    source: str
    text: str


class TextChunker:
    def __init__(self, chunk_size: int = 800, overlap: int = 120) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str, source: str) -> list[DocumentChunk]:
        cleaned = text.strip()
        if not cleaned:
            return []
        step = max(1, self.chunk_size - self.overlap)
        chunks: list[DocumentChunk] = []
        for start in range(0, len(cleaned), step):
            block = cleaned[start : start + self.chunk_size].strip()
            if not block:
                continue
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source}::{len(chunks)}",
                    source=source,
                    text=block,
                )
            )
        return chunks
