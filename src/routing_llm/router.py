import asyncio

from fastapi import HTTPException

from routing_llm.backends import ChatBackend, LlamaCppServerBackend, MockBackend
from routing_llm.config import RoutedModel, Settings
from routing_llm.openai_schemas import ChatCompletionRequest, ChatCompletionResponse
from routing_llm.response_judge import ResponseJudge
from routing_llm.routing_policy import RoutingPolicy


class ModelRouter:
    def __init__(
        self,
        models: list[RoutedModel],
        backends: dict[str, ChatBackend],
        routing_policy: RoutingPolicy,
        response_judge: ResponseJudge,
        judge_model: RoutedModel | None,
        judge_enabled: bool,
    ) -> None:
        self._models_by_id = {model.model_id: model for model in models}
        self._backends = backends
        self._routing_policy = routing_policy
        self._response_judge = response_judge
        self._judge_model = judge_model
        self._judge_enabled = judge_enabled
        self._judge_timeout_seconds = response_judge.timeout_seconds

    @classmethod
    def from_settings(cls, settings: Settings) -> "ModelRouter":
        return cls(
            models=settings.models,
            backends={
                "mock": MockBackend(),
                "llama_cpp": LlamaCppServerBackend(settings),
            },
            routing_policy=RoutingPolicy(
                settings=settings,
                models_by_id={model.model_id: model for model in settings.models},
            ),
            response_judge=ResponseJudge(settings),
            judge_model=(
                next(
                    (model for model in settings.models if model.model_id == settings.judge_model),
                    None,
                )
                if settings.judge_enabled
                else None
            ),
            judge_enabled=settings.judge_enabled,
        )

    @property
    def models(self) -> list[RoutedModel]:
        return list(self._models_by_id.values())

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        decision = self._routing_policy.select_initial_model(request)
        model = decision.model
        fallback_model = (
            self._routing_policy.fallback_model(model) if decision.allow_fallback else None
        )

        try:
            response = await self._chat_with_model(request, model)
        except HTTPException as exc:
            if fallback_model is not None and self._routing_policy.should_fallback_error(exc):
                return await self._chat_with_model(request, fallback_model)
            raise

        if fallback_model is not None and self._routing_policy.should_fallback_response(
            request,
            response,
        ):
            return await self._chat_with_model(request, fallback_model)

        if fallback_model is not None and await self._judge_requires_fallback(request, response):
            return await self._chat_with_model(request, fallback_model)

        return response

    async def _chat_with_model(
        self,
        request: ChatCompletionRequest,
        model: RoutedModel,
    ) -> ChatCompletionResponse:
        backend = self._backends.get(model.backend)
        if backend is None:
            raise HTTPException(
                status_code=501,
                detail=f"backend is not implemented: {model.backend}",
            )

        return await backend.chat(request, model)

    async def _judge_requires_fallback(
        self,
        request: ChatCompletionRequest,
        response: ChatCompletionResponse,
    ) -> bool:
        if not self._judge_enabled:
            return False
        if self._judge_model is None:
            return True

        judge_request = self._response_judge.build_judge_request(request, response)
        try:
            judge_response = await asyncio.wait_for(
                self._chat_with_model(judge_request, self._judge_model),
                timeout=self._judge_timeout_seconds,
            )
        except (HTTPException, TimeoutError):
            return True

        return self._response_judge.parse_judge_response(judge_response).should_fallback

    async def close(self) -> None:
        for backend in self._backends.values():
            await backend.close()
