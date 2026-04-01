from __future__ import annotations

from ai_scientist.memory.user_profile import UserProfileService
from ai_scientist.schemas import Message


class DummyLLM:
    def generate(self, messages: list[Message], *, temperature=None, max_new_tokens=None) -> str:
        return '[{"relation":"goal","object":"build an AI scientist platform"}]'


def test_user_profile_heuristic_extraction_and_history(tmp_path) -> None:
    service = UserProfileService(
        str(tmp_path / "profile.json"),
        str(tmp_path / "conversation.json"),
    )
    service.record_interaction(
        user_id="alice",
        session_id="s1",
        user_messages=["我喜欢 Python，我的目标是做一个智能体平台。"],
        assistant_content="明白了。",
        provider_name="local_qwen",
        channel="chat",
        llm_provider=DummyLLM(),
    )
    snapshot = service.get_profile_snapshot("alice", session_id="s1")
    relations = {item["relation"] for item in snapshot["triples"]}
    assert "likes" in relations
    assert "goal" in relations
    assert len(snapshot["history"]) == 2
