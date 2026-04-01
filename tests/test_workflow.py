from __future__ import annotations

from ai_scientist.kg.graph_store import KnowledgeGraphStore, KnowledgeTriple
from ai_scientist.memory.user_profile import UserProfileService
from ai_scientist.rag.chunking import DocumentChunk
from ai_scientist.rag.pipeline import RagService
from ai_scientist.rag.vector_store import InMemoryVectorStore
from ai_scientist.schemas import Message
from ai_scientist.workflows.multi_agent import MultiAgentWorkflowService


class DummyLLM:
    def generate(self, messages: list[Message], *, temperature=None, max_new_tokens=None) -> str:
        system = messages[0].content
        if "Planner" in system:
            return "1. Gather requirements\n2. Build modules"
        if "Researcher" in system:
            return "Found local model and user preference context."
        if "Critic" in system:
            return "Risk: need more tests."
        return "Final answer with plan and critique."


class DummyEmbedding:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


def test_workflow_runs_with_profile_and_rag(tmp_path) -> None:
    rag_store = InMemoryVectorStore(str(tmp_path / "rag.json"))
    rag_store.add([DocumentChunk(chunk_id="1", source="doc.md", text="AI Scientist uses Qwen3-1.7B.")], [[1.0, 0.0]])
    rag_service = RagService(rag_store)

    graph_store = KnowledgeGraphStore(str(tmp_path / "kg.json"))
    graph_store.add_triples([KnowledgeTriple(subject="AI Scientist", relation="uses", object="RAG", source="test")])

    profile_service = UserProfileService(str(tmp_path / "profile.json"), str(tmp_path / "conversation.json"))
    profile_service.record_interaction(
        user_id="alice",
        session_id="s1",
        user_messages=["我喜欢结构化方案。"],
        assistant_content="收到。",
        llm_provider=DummyLLM(),
    )

    workflow = MultiAgentWorkflowService(rag_service, graph_store, profile_service)
    result = workflow.run(
        task="Design the next phase.",
        llm_provider=DummyLLM(),
        embedding_provider=DummyEmbedding(),
        user_id="alice",
        session_id="s1",
        include_profile=True,
        use_rag=True,
        entity="AI Scientist",
    )

    assert len(result["steps"]) == 4
    assert result["final_answer"] == "Final answer with plan and critique."
    assert result["references"][0]["source"] == "doc.md"


def test_workflow_stream_emits_ordered_steps(tmp_path) -> None:
    rag_store = InMemoryVectorStore(str(tmp_path / "rag.json"))
    rag_service = RagService(rag_store)
    graph_store = KnowledgeGraphStore(str(tmp_path / "kg.json"))
    profile_service = UserProfileService(str(tmp_path / "profile.json"), str(tmp_path / "conversation.json"))
    workflow = MultiAgentWorkflowService(rag_service, graph_store, profile_service)

    events = list(
        workflow.run_stream(
            task="Design the next phase.",
            llm_provider=DummyLLM(),
            embedding_provider=DummyEmbedding(),
            user_id="alice",
            session_id="s1",
            include_profile=False,
            use_rag=False,
        )
    )

    event_types = [event["type"] for event in events]
    assert event_types[0] == "status"
    assert event_types[-1] == "done"
    step_start_names = [event["step"]["name"] for event in events if event["type"] == "step_start"]
    step_done_names = [event["step"]["name"] for event in events if event["type"] == "step_done"]
    assert step_start_names == ["planner", "researcher", "critic", "executor"]
    assert step_done_names == ["planner", "researcher", "critic", "executor"]
    assert any(event["type"] == "step_delta" for event in events)
