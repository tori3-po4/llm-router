from fastapi import HTTPException

from routing_llm.backends import ChatBackend, LlamaCppServerBackend, MockBackend
from routing_llm.config import RoutedModel, Settings
from routing_llm.observability import RoutingMetrics
from routing_llm.openai_schemas import ChatCompletionRequest, ChatCompletionResponse
from routing_llm.response_judge import ResponseJudge
from routing_llm.routing_graph import RoutingStateMachine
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
        self._metrics = RoutingMetrics()
        self._routing_state_machine = RoutingStateMachine(
            routing_policy=routing_policy,
            response_judge=response_judge,
            judge_model=judge_model,
            judge_enabled=judge_enabled,
            chat_with_model=self._chat_with_model,
            metrics=self._metrics,
        )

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
        return await self._routing_state_machine.run(request)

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

    async def close(self) -> None:
        for backend in self._backends.values():
            await backend.close()

    def status(self) -> dict[str, object]:
        return {
            "models": [model.model_id for model in self.models],
            "backends": {
                name: backend.status()
                for name, backend in self._backends.items()
            },
            "metrics": self._metrics.snapshot(),
        }
