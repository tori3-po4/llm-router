from fastapi import HTTPException

from routing_llm.backends import ChatBackend, LlamaCppServerBackend, MockBackend
from routing_llm.config import RoutedModel, Settings
from routing_llm.openai_schemas import ChatCompletionRequest, ChatCompletionResponse


class ModelRouter:
    def __init__(
        self,
        models: list[RoutedModel],
        default_model: str,
        code_model: str,
        backends: dict[str, ChatBackend],
    ) -> None:
        self._models_by_id = {model.model_id: model for model in models}
        self._default_model = default_model
        self._code_model = code_model
        self._backends = backends

    @classmethod
    def from_settings(cls, settings: Settings) -> "ModelRouter":
        return cls(
            models=settings.models,
            default_model=settings.default_model,
            code_model=settings.code_model,
            backends={
                "mock": MockBackend(),
                "llama_cpp": LlamaCppServerBackend(settings),
            },
        )

    @property
    def models(self) -> list[RoutedModel]:
        return list(self._models_by_id.values())

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        model = self._select_model(request)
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

    def _select_model(self, request: ChatCompletionRequest) -> RoutedModel:
        requested_model = request.model
        if requested_model and requested_model != "auto":
            model = self._models_by_id.get(requested_model)
            if model is None:
                raise HTTPException(status_code=404, detail=f"unknown model: {requested_model}")
            return model

        selected_model_id = (
            self._code_model if self._looks_like_code_request(request) else self._default_model
        )
        model = self._models_by_id.get(selected_model_id)
        if model is None:
            raise HTTPException(
                status_code=500,
                detail=f"configured model is missing: {selected_model_id}",
            )
        return model

    @staticmethod
    def _looks_like_code_request(request: ChatCompletionRequest) -> bool:
        text = "\n".join(message.content or "" for message in request.messages).lower()
        code_markers = (
            "```",
            "def ",
            "class ",
            "function ",
            "typescript",
            "python",
            "コード",
            "実装",
        )
        return any(marker in text for marker in code_markers)
