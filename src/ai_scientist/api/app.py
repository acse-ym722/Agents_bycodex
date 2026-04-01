from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from ai_scientist.config import load_config
from ai_scientist.kg.graph_store import KnowledgeTriple, llm_extract_triples, triples_to_dicts
from ai_scientist.runtime import Runtime
from ai_scientist.schemas import (
    AgentRunRequest,
    ChatRequest,
    ChatResponse,
    KgExtractRequest,
    KgTriplesRequest,
    Message,
    RagIndexRequest,
    RagQueryRequest,
    WorkflowRequest,
)


def create_app(config_path: str | None = None) -> FastAPI:
    config = load_config(config_path)
    runtime = Runtime(config)
    app = FastAPI(title=config.project_name)
    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", include_in_schema=False)
    def root() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/providers")
    def providers() -> dict[str, object]:
        return {
            "defaults": config.defaults.model_dump(),
            "providers": {name: provider.model_dump() for name, provider in config.providers.items()},
        }

    @app.get("/agents")
    def agents() -> dict[str, object]:
        registry = runtime.build_agents()
        return {name: {"description": agent.description} for name, agent in registry.items()}

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        provider_name = request.provider or config.defaults.llm
        content = runtime.chat(
            provider_name=provider_name,
            messages=request.messages,
            temperature=request.temperature,
            max_new_tokens=request.max_new_tokens,
            user_id=request.user_id,
            session_id=request.session_id,
            include_profile=request.include_profile,
        )
        return ChatResponse(provider=provider_name, content=content)

    @app.post("/chat/stream")
    def chat_stream(request: ChatRequest) -> StreamingResponse:
        provider_name = request.provider or config.defaults.llm

        def event_stream() -> object:
            try:
                for chunk in runtime.stream_chat(
                    provider_name=provider_name,
                    messages=request.messages,
                    temperature=request.temperature,
                    max_new_tokens=request.max_new_tokens,
                    user_id=request.user_id,
                    session_id=request.session_id,
                    include_profile=request.include_profile,
                ):
                    yield f"event: chunk\ndata: {json.dumps({'delta': chunk}, ensure_ascii=False)}\n\n"
                yield f"event: done\ndata: {json.dumps({'provider': provider_name}, ensure_ascii=False)}\n\n"
            except Exception as exc:
                yield f"event: error\ndata: {json.dumps({'detail': str(exc)}, ensure_ascii=False)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/rag/index")
    def rag_index(request: RagIndexRequest) -> dict[str, int]:
        embedding_provider = runtime.get_embedding(config.defaults.embedding)
        count = runtime.rag_service.index_directory(
            request.directory,
            embedding_provider,
            glob_pattern=request.glob_pattern,
            extensions=request.extensions,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
        )
        return {"indexed_chunks": count}

    @app.post("/rag/query")
    def rag_query(request: RagQueryRequest) -> dict[str, object]:
        llm_provider = runtime.get_llm(request.provider)
        embedding_provider = runtime.get_embedding(request.embedding_provider)
        result = runtime.rag_service.answer(
            request.question,
            llm_provider=llm_provider,
            embedding_provider=embedding_provider,
            top_k=request.top_k,
            extra_system_context=runtime.build_profile_context(request.user_id, request.session_id)
            if request.include_profile
            else None,
        )
        runtime.record_interaction(
            user_id=request.user_id,
            session_id=request.session_id,
            messages=[Message(role="user", content=request.question)],
            assistant_content=str(result["answer"]),
            provider_name=request.provider or config.defaults.llm,
            channel="rag",
            llm_provider=llm_provider,
        )
        return result

    @app.post("/kg/triples")
    def kg_triples(request: KgTriplesRequest) -> dict[str, object]:
        triples = [KnowledgeTriple(**item.model_dump()) for item in request.triples]
        runtime.graph_store.add_triples(triples)
        return {"triples": triples_to_dicts(triples)}

    @app.post("/kg/extract")
    def kg_extract(request: KgExtractRequest) -> dict[str, object]:
        llm_provider = runtime.get_llm(request.provider)
        triples = llm_extract_triples(request.text, llm_provider, source=request.source)
        runtime.graph_store.add_triples(triples)
        return {"triples": triples_to_dicts(triples)}

    @app.get("/kg/query")
    def kg_query(entity: str) -> dict[str, object]:
        return {"triples": triples_to_dicts(runtime.graph_store.query(entity))}

    @app.post("/agents/{agent_name}/run")
    def run_agent(agent_name: str, request: AgentRunRequest) -> dict[str, object]:
        registry = runtime.build_agents()
        agent = registry.get(agent_name)
        if agent is None:
            raise HTTPException(status_code=404, detail=f"Unknown agent: {agent_name}")
        result = agent.run(request.payload)
        user_id = request.payload.get("user_id")
        if user_id and isinstance(result, dict):
            answer = result.get("answer") or result.get("content") or result.get("final_answer")
            question = request.payload.get("question") or request.payload.get("task")
            if isinstance(answer, str) and isinstance(question, str):
                runtime.record_interaction(
                    user_id=user_id,
                    session_id=request.payload.get("session_id"),
                    messages=[Message(role="user", content=question)],
                    assistant_content=answer,
                    provider_name=None,
                    channel=f"agent:{agent_name}",
                    llm_provider=runtime.get_llm(config.defaults.llm),
                )
        return result

    @app.post("/workflow/run")
    def workflow_run(request: WorkflowRequest) -> dict[str, object]:
        provider_name = request.provider or config.defaults.llm
        embedding_name = request.embedding_provider or config.defaults.embedding
        return runtime.workflow_service.run(
            task=request.task,
            llm_provider=runtime.get_llm(provider_name),
            embedding_provider=runtime.get_embedding(embedding_name),
            user_id=request.user_id,
            session_id=request.session_id,
            include_profile=request.include_profile,
            use_rag=request.use_rag,
            entity=request.entity,
            top_k=request.top_k,
            temperature=request.temperature,
            max_new_tokens=request.max_new_tokens,
        )

    @app.post("/workflow/stream")
    def workflow_stream(request: WorkflowRequest) -> StreamingResponse:
        provider_name = request.provider or config.defaults.llm
        embedding_name = request.embedding_provider or config.defaults.embedding

        def event_stream() -> object:
            try:
                for event in runtime.workflow_service.run_stream(
                    task=request.task,
                    llm_provider=runtime.get_llm(provider_name),
                    embedding_provider=runtime.get_embedding(embedding_name),
                    user_id=request.user_id,
                    session_id=request.session_id,
                    include_profile=request.include_profile,
                    use_rag=request.use_rag,
                    entity=request.entity,
                    top_k=request.top_k,
                    temperature=request.temperature,
                    max_new_tokens=request.max_new_tokens,
                ):
                    event_type = str(event.get("type", "message"))
                    payload = {key: value for key, value in event.items() if key != "type"}
                    yield f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
            except Exception as exc:
                yield f"event: error\ndata: {json.dumps({'detail': str(exc)}, ensure_ascii=False)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.get("/users/{user_id}/profile")
    def user_profile(user_id: str, session_id: str | None = None) -> dict[str, object]:
        return runtime.user_profile_service.get_profile_snapshot(user_id, session_id=session_id)

    @app.get("/users/{user_id}/history")
    def user_history(
        user_id: str,
        session_id: str | None = None,
        limit: int = Query(default=30, ge=1, le=200),
    ) -> dict[str, object]:
        snapshot = runtime.user_profile_service.get_profile_snapshot(user_id, session_id=session_id, limit=limit)
        return {"user_id": user_id, "history": snapshot["history"]}

    return app


app = create_app()
