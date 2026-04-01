from __future__ import annotations

from collections.abc import Iterator

from ai_scientist.kg.graph_store import triples_to_dicts
from ai_scientist.memory.user_profile import UserProfileService
from ai_scientist.providers.base import BaseEmbeddingProvider, BaseLLMProvider
from ai_scientist.rag.pipeline import RagService
from ai_scientist.schemas import Message


class MultiAgentWorkflowService:
    def __init__(self, rag_service: RagService, graph_store: object, user_profile_service: UserProfileService) -> None:
        self.rag_service = rag_service
        self.graph_store = graph_store
        self.user_profile_service = user_profile_service

    def run(
        self,
        *,
        task: str,
        llm_provider: BaseLLMProvider,
        embedding_provider: BaseEmbeddingProvider | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        include_profile: bool = True,
        use_rag: bool = True,
        entity: str | None = None,
        top_k: int = 4,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
    ) -> dict[str, object]:
        final_result: dict[str, object] | None = None
        for event in self.run_stream(
            task=task,
            llm_provider=llm_provider,
            embedding_provider=embedding_provider,
            user_id=user_id,
            session_id=session_id,
            include_profile=include_profile,
            use_rag=use_rag,
            entity=entity,
            top_k=top_k,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        ):
            if event["type"] == "done":
                final_result = event["result"]
        if final_result is None:
            raise RuntimeError("Workflow did not produce a final result")
        return final_result

    def run_stream(
        self,
        *,
        task: str,
        llm_provider: BaseLLMProvider,
        embedding_provider: BaseEmbeddingProvider | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        include_profile: bool = True,
        use_rag: bool = True,
        entity: str | None = None,
        top_k: int = 4,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
    ) -> Iterator[dict[str, object]]:
        profile_context = ""
        if include_profile and user_id:
            profile_context = self.user_profile_service.render_profile_context(user_id, session_id=session_id)

        rag_hits = []
        if use_rag and embedding_provider is not None:
            rag_hits = self.rag_service.retrieve(task, embedding_provider, top_k=top_k)

        graph_hits = self.graph_store.query(entity) if entity else []
        shared_context = self._build_shared_context(task, profile_context, rag_hits, graph_hits)

        yield {
            "type": "status",
            "stage": "started",
            "task": task,
            "references": [{"source": item.source, "chunk_id": item.chunk_id} for item in rag_hits],
            "graph": triples_to_dicts(graph_hits),
            "profile_context": profile_context,
        }

        step_specs = [
            ("planner", "Planner", "You are Planner. Break the task into a concise, high-quality execution plan."),
            ("researcher", "Researcher", "You are Researcher. Gather the best facts, context, and constraints for the task."),
            ("critic", "Critic", "You are Critic. Identify gaps, risks, missing assumptions, and improvements."),
            ("executor", "Executor", "You are Executor. Produce the best final answer by using the plan, research, and critique."),
        ]
        outputs: dict[str, str] = {}

        for name, title, system_prompt in step_specs:
            context = self._context_for_step(name, task, shared_context, outputs)
            yield {
                "type": "step_start",
                "step": {
                    "name": name,
                    "title": title,
                },
            }
            output = ""
            for delta in self._stream_step(
                llm_provider,
                system_prompt,
                task,
                context,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
            ):
                output += delta
                yield {
                    "type": "step_delta",
                    "step": {
                        "name": name,
                        "title": title,
                        "delta": delta,
                        "output": output,
                    },
                }
            outputs[name] = output
            yield {
                "type": "step_done",
                "step": {
                    "name": name,
                    "title": title,
                    "output": output,
                },
            }

        executor_output = outputs["executor"]

        if user_id:
            self.user_profile_service.record_interaction(
                user_id=user_id,
                session_id=session_id,
                user_messages=[task],
                assistant_content=executor_output,
                provider_name=None,
                channel="workflow",
                llm_provider=llm_provider,
            )

        final_result = {
            "task": task,
            "steps": [
                {"name": "planner", "title": "Planner", "output": outputs["planner"]},
                {"name": "researcher", "title": "Researcher", "output": outputs["researcher"]},
                {"name": "critic", "title": "Critic", "output": outputs["critic"]},
                {"name": "executor", "title": "Executor", "output": outputs["executor"]},
            ],
            "final_answer": executor_output,
            "references": [{"source": item.source, "chunk_id": item.chunk_id} for item in rag_hits],
            "graph": triples_to_dicts(graph_hits),
            "profile_context": profile_context,
        }
        yield {
            "type": "done",
            "result": final_result,
        }

    def _build_shared_context(self, task: str, profile_context: str, rag_hits: list[object], graph_hits: list[object]) -> str:
        blocks = [f"Task:\n{task}"]
        if profile_context:
            blocks.append(f"User Context:\n{profile_context}")
        if rag_hits:
            rag_text = "\n\n".join(f"[{item.source}]\n{item.text}" for item in rag_hits)
            blocks.append(f"RAG Context:\n{rag_text}")
        if graph_hits:
            blocks.append(f"Graph Context:\n{triples_to_dicts(graph_hits)}")
        return "\n\n".join(blocks)

    def _context_for_step(self, step_name: str, task: str, shared_context: str, outputs: dict[str, str]) -> str:
        if step_name == "planner":
            return shared_context
        if step_name == "researcher":
            return shared_context + f"\n\nPlanner Output:\n{outputs['planner']}"
        if step_name == "critic":
            return (
                shared_context
                + f"\n\nPlanner Output:\n{outputs['planner']}"
                + f"\n\nResearcher Output:\n{outputs['researcher']}"
            )
        return (
            shared_context
            + f"\n\nPlanner Output:\n{outputs['planner']}"
            + f"\n\nResearcher Output:\n{outputs['researcher']}"
            + f"\n\nCritic Output:\n{outputs['critic']}"
        )

    def _call_step(
        self,
        llm_provider: BaseLLMProvider,
        system_prompt: str,
        task: str,
        context: str,
        *,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
    ) -> str:
        return llm_provider.generate(
            [
                Message(role="system", content=system_prompt),
                Message(role="user", content=f"Task:\n{task}\n\nContext:\n{context}"),
            ],
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )

    def _stream_step(
        self,
        llm_provider: BaseLLMProvider,
        system_prompt: str,
        task: str,
        context: str,
        *,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
    ) -> Iterator[str]:
        messages = [
            Message(role="system", content=system_prompt),
            Message(role="user", content=f"Task:\n{task}\n\nContext:\n{context}"),
        ]
        stream_method = getattr(llm_provider, "stream_generate", None)
        if callable(stream_method):
            yield from stream_method(
                messages,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
            )
            return
        text = self._call_step(
            llm_provider,
            system_prompt,
            task,
            context,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
        chunk_size = 48
        for start in range(0, len(text), chunk_size):
            yield text[start : start + chunk_size]
