import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, cast

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from routing_llm.config import Settings, get_settings
from routing_llm.openai_schemas import (
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    DeltaMessage,
    ModelCard,
    ModelList,
)
from routing_llm.router import ModelRouter


def get_router() -> ModelRouter:
    # FastAPI resolves this through dependency overrides in tests and app.state at runtime.
    # The request object is avoided here so endpoint signatures stay close to OpenAI shapes.
    raise HTTPException(status_code=500, detail="router dependency is not configured")


RouterDep = Annotated[ModelRouter, Depends(get_router)]


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()
    router = ModelRouter.from_settings(resolved_settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await router.close()

    app = FastAPI(title="routing-llm", version="0.1.0", lifespan=lifespan)
    app.state.settings = resolved_settings
    app.state.router = router

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/status")
    async def status(model_router: RouterDep) -> dict[str, object]:
        return model_router.status()

    @app.get("/metrics")
    async def metrics(model_router: RouterDep) -> dict[str, object]:
        return cast(dict[str, object], model_router.status()["metrics"])

    @app.get("/v1/models")
    async def list_models(model_router: RouterDep) -> ModelList:
        return ModelList(
            data=[
                ModelCard(
                    id=model.model_id,
                    owned_by="routing-llm",
                    context_length=model.ctx_size,
                )
                for model in model_router.models
            ]
        )

    @app.get("/v1/models/{model_id:path}")
    async def retrieve_model(model_id: str, model_router: RouterDep) -> ModelCard:
        model = next(
            (candidate for candidate in model_router.models if candidate.model_id == model_id),
            None,
        )
        if model is None:
            raise HTTPException(status_code=404, detail=f"model is not configured: {model_id}")
        return ModelCard(
            id=model.model_id,
            owned_by="routing-llm",
            context_length=model.ctx_size,
        )

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        request: ChatCompletionRequest,
        model_router: RouterDep,
    ) -> ChatCompletionResponse | StreamingResponse:
        completion_request = request.model_copy(update={"stream": False})
        completion = await model_router.chat(completion_request)

        if request.stream:
            return StreamingResponse(
                _stream_openai_chunks(completion),
                media_type="text/event-stream",
            )

        return completion

    return app


async def _stream_openai_chunks(response: ChatCompletionResponse) -> AsyncIterator[str]:
    choice = response.choices[0]
    content = choice.message.content or ""
    role_chunk = ChatCompletionChunk(
        id=response.id,
        created=response.created,
        model=response.model,
        choices=[ChatCompletionChunkChoice(index=0, delta=DeltaMessage(role="assistant"))],
    )
    content_chunk = ChatCompletionChunk(
        id=response.id,
        created=response.created,
        model=response.model,
        choices=[ChatCompletionChunkChoice(index=0, delta=DeltaMessage(content=content))],
    )
    done_chunk = ChatCompletionChunk(
        id=response.id,
        created=response.created,
        model=response.model,
        choices=[
            ChatCompletionChunkChoice(
                index=0,
                delta=DeltaMessage(),
                finish_reason=choice.finish_reason,
            )
        ],
    )

    for chunk in (role_chunk, content_chunk, done_chunk):
        yield f"data: {json.dumps(chunk.model_dump(exclude_none=True))}\n\n"
    yield "data: [DONE]\n\n"


def build_app() -> FastAPI:
    app = create_app()
    app.dependency_overrides[get_router] = lambda: app.state.router
    return app


app = build_app()
