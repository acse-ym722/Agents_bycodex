from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from ai_scientist.kg.graph_store import KnowledgeGraphStore, KnowledgeTriple, triples_to_dicts
from ai_scientist.providers.base import BaseLLMProvider
from ai_scientist.schemas import Message


@dataclass
class ConversationTurn:
    user_id: str
    session_id: str
    role: str
    content: str
    timestamp: str
    channel: str = "chat"
    provider: str | None = None


class ConversationStore:
    def __init__(self, store_path: str) -> None:
        self.store_path = Path(store_path)
        self.turns: list[ConversationTurn] = []
        self.load()

    def append(self, turns: list[ConversationTurn]) -> None:
        self.turns.extend(turns)
        self.save()

    def list_turns(self, user_id: str, session_id: str | None = None, limit: int = 30) -> list[ConversationTurn]:
        filtered = [turn for turn in self.turns if turn.user_id == user_id]
        if session_id:
            filtered = [turn for turn in filtered if turn.session_id == session_id]
        return filtered[-limit:]

    def save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(turn) for turn in self.turns]
        self.store_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self) -> None:
        if not self.store_path.exists():
            self.turns = []
            return
        raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        self.turns = [ConversationTurn(**item) for item in raw]


class UserProfileService:
    def __init__(self, profile_store_path: str, conversation_store_path: str) -> None:
        self.profile_graph = KnowledgeGraphStore(profile_store_path)
        self.conversation_store = ConversationStore(conversation_store_path)

    def profile_subject(self, user_id: str) -> str:
        return f"user:{user_id}"

    def record_interaction(
        self,
        *,
        user_id: str | None,
        session_id: str | None,
        user_messages: list[str],
        assistant_content: str,
        provider_name: str | None = None,
        channel: str = "chat",
        llm_provider: BaseLLMProvider | None = None,
    ) -> None:
        if not user_id:
            return
        resolved_session = session_id or "default"
        now = datetime.now(timezone.utc).isoformat()
        turns = [
            ConversationTurn(
                user_id=user_id,
                session_id=resolved_session,
                role="user",
                content=content,
                timestamp=now,
                channel=channel,
                provider=provider_name,
            )
            for content in user_messages
        ]
        turns.append(
            ConversationTurn(
                user_id=user_id,
                session_id=resolved_session,
                role="assistant",
                content=assistant_content,
                timestamp=now,
                channel=channel,
                provider=provider_name,
            )
        )
        self.conversation_store.append(turns)

        if not user_messages:
            return
        latest_message = user_messages[-1]
        triples = self.extract_user_profile_triples(user_id, latest_message, llm_provider)
        if triples:
            self.profile_graph.add_triples(triples)

    def get_profile_snapshot(self, user_id: str, session_id: str | None = None, limit: int = 12) -> dict[str, object]:
        triples = self.profile_graph.query(self.profile_subject(user_id))
        history = self.conversation_store.list_turns(user_id, session_id=session_id, limit=limit)
        return {
            "user_id": user_id,
            "summary": self.render_profile_context(user_id, session_id=session_id, history_limit=min(6, limit)),
            "triples": triples_to_dicts(triples),
            "history": [asdict(turn) for turn in history],
        }

    def render_profile_context(self, user_id: str, session_id: str | None = None, history_limit: int = 6) -> str:
        triples = self.profile_graph.query(self.profile_subject(user_id))
        history = self.conversation_store.list_turns(user_id, session_id=session_id, limit=history_limit)
        blocks: list[str] = []
        if triples:
            facts = [f"- {triple.relation}: {triple.object}" for triple in triples[-12:]]
            blocks.append("Known user profile:\n" + "\n".join(facts))
        if history:
            recent = [f"- {turn.role}: {turn.content[:160]}" for turn in history[-history_limit:]]
            blocks.append("Recent conversation cues:\n" + "\n".join(recent))
        return "\n\n".join(blocks)

    def extract_user_profile_triples(
        self,
        user_id: str,
        text: str,
        llm_provider: BaseLLMProvider | None = None,
    ) -> list[KnowledgeTriple]:
        extracted = self._heuristic_profile_triples(user_id, text)
        if extracted or llm_provider is None:
            return extracted

        prompt = (
            "Extract stable user profile facts from the user's message. "
            'Return JSON only using [{"relation": "...", "object": "..."}]. '
            "Keep only durable preferences, background, goals, identity, location, tools, and dislikes. "
            "If nothing useful exists, return [] only."
        )
        raw = llm_provider.generate(
            [
                Message(role="system", content=prompt),
                Message(role="user", content=text),
            ],
            max_new_tokens=256,
        )
        match = re.search(r"(\[\s*\{.*\}\s*\])", raw, flags=re.DOTALL)
        if not match:
            return []
        try:
            data = json.loads(match.group(1))
        except json.JSONDecodeError:
            return []
        triples = []
        for item in data:
            relation = str(item.get("relation", "")).strip()
            obj = str(item.get("object", "")).strip()
            if not relation or not obj:
                continue
            triples.append(
                KnowledgeTriple(
                    subject=self.profile_subject(user_id),
                    relation=relation,
                    object=obj,
                    source="conversation_profile",
                )
            )
        return triples

    def _heuristic_profile_triples(self, user_id: str, text: str) -> list[KnowledgeTriple]:
        subject = self.profile_subject(user_id)
        triples: list[KnowledgeTriple] = []
        patterns = [
            (r"我叫\s*([^\s，。,]+)", "name"),
            (r"I am\s+([A-Za-z][^,.!\n]+)", "identity"),
            (r"我是\s*([^\s，。,]+)", "identity"),
            (r"我喜欢\s*([^\n。！，,]+)", "likes"),
            (r"I like\s+([^,.!\n]+)", "likes"),
            (r"我不喜欢\s*([^\n。！，,]+)", "dislikes"),
            (r"I dislike\s+([^,.!\n]+)", "dislikes"),
            (r"我在\s*([^\n。！，,]+)", "location"),
            (r"我住在\s*([^\n。！，,]+)", "location"),
            (r"我的工作是\s*([^\n。！，,]+)", "occupation"),
            (r"我用\s*([^\n。！，,]+)", "uses"),
            (r"我的目标是\s*([^\n。！，,]+)", "goal"),
            (r"我想要\s*([^\n。！，,]+)", "goal"),
        ]
        for pattern, relation in patterns:
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                value = match.group(1).strip()
                if value:
                    triples.append(
                        KnowledgeTriple(
                            subject=subject,
                            relation=relation,
                            object=value,
                            source="conversation_profile",
                        )
                    )
        return triples
