from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import networkx as nx

from ai_scientist.providers.base import BaseLLMProvider
from ai_scientist.schemas import Message


@dataclass
class KnowledgeTriple:
    subject: str
    relation: str
    object: str
    source: str | None = None


class KnowledgeGraphStore:
    def __init__(self, store_path: str) -> None:
        self.store_path = Path(store_path)
        self.graph = nx.MultiDiGraph()
        self.load()

    def add_triples(self, triples: list[KnowledgeTriple]) -> None:
        for triple in triples:
            self.graph.add_edge(
                triple.subject,
                triple.object,
                key=triple.relation,
                relation=triple.relation,
                source=triple.source,
            )
        self.save()

    def query(self, entity: str) -> list[KnowledgeTriple]:
        triples: list[KnowledgeTriple] = []
        if entity not in self.graph:
            return triples
        for _, target, data in self.graph.out_edges(entity, data=True):
            triples.append(
                KnowledgeTriple(
                    subject=entity,
                    relation=data.get("relation", ""),
                    object=target,
                    source=data.get("source"),
                )
            )
        for source, _, data in self.graph.in_edges(entity, data=True):
            triples.append(
                KnowledgeTriple(
                    subject=source,
                    relation=data.get("relation", ""),
                    object=entity,
                    source=data.get("source"),
                )
            )
        return triples

    def save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = nx.node_link_data(self.graph, edges="edges")
        self.store_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self) -> None:
        if not self.store_path.exists():
            return
        payload = json.loads(self.store_path.read_text(encoding="utf-8"))
        self.graph = nx.node_link_graph(payload, edges="edges", multigraph=True)


def heuristic_extract_triples(text: str, source: str | None = None) -> list[KnowledgeTriple]:
    triples: list[KnowledgeTriple] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "|" in line:
            parts = [part.strip() for part in line.split("|")]
            if len(parts) >= 3:
                triples.append(KnowledgeTriple(subject=parts[0], relation=parts[1], object=parts[2], source=source))
    return triples


def llm_extract_triples(
    text: str,
    llm_provider: BaseLLMProvider,
    source: str | None = None,
) -> list[KnowledgeTriple]:
    prompt = (
        "Extract factual triples from the text and return JSON only. "
        'Use the schema [{"subject": "...", "relation": "...", "object": "..."}].'
    )
    raw = llm_provider.generate(
        [
            Message(role="system", content=prompt),
            Message(role="user", content=text),
        ]
    )
    match = re.search(r"(\[\s*\{.*\}\s*\])", raw, flags=re.DOTALL)
    if not match:
        return heuristic_extract_triples(text, source=source)
    try:
        data = json.loads(match.group(1))
    except json.JSONDecodeError:
        return heuristic_extract_triples(text, source=source)
    triples = []
    for item in data:
        if not all(key in item for key in ("subject", "relation", "object")):
            continue
        triples.append(
            KnowledgeTriple(
                subject=str(item["subject"]).strip(),
                relation=str(item["relation"]).strip(),
                object=str(item["object"]).strip(),
                source=source,
            )
        )
    return triples


def triples_to_dicts(triples: list[KnowledgeTriple]) -> list[dict[str, str | None]]:
    return [asdict(triple) for triple in triples]
