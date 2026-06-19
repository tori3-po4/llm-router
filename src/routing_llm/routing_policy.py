from dataclasses import dataclass

from fastapi import HTTPException

from routing_llm.config import RoutedModel, Settings
from routing_llm.openai_schemas import ChatCompletionRequest, ChatCompletionResponse


@dataclass(frozen=True)
class RoutingDecision:
    model: RoutedModel
    allow_fallback: bool


class RoutingPolicy:
    def __init__(self, settings: Settings, models_by_id: dict[str, RoutedModel]) -> None:
        self._settings = settings
        self._models_by_id = models_by_id

    def select_initial_model(self, request: ChatCompletionRequest) -> RoutingDecision:
        requested_model = request.model
        if requested_model and requested_model != "auto":
            model = self._models_by_id.get(requested_model)
            if model is None:
                raise HTTPException(status_code=404, detail=f"unknown model: {requested_model}")
            return RoutingDecision(model=model, allow_fallback=False)

        selected_model_id = (
            self._settings.code_model
            if self._looks_like_code_request(request)
            else self._settings.default_model
        )
        return RoutingDecision(
            model=self._configured_model(selected_model_id),
            allow_fallback=selected_model_id == self._settings.default_model,
        )

    def fallback_model(self, primary_model: RoutedModel) -> RoutedModel | None:
        if not self._settings.fallback_enabled:
            return None
        if primary_model.model_id == self._settings.code_model:
            return None

        fallback = self._models_by_id.get(self._settings.code_model)
        if fallback is None or fallback.model_id == primary_model.model_id:
            return None
        return fallback

    def should_fallback_response(self, response: ChatCompletionResponse) -> bool:
        if not self._settings.fallback_enabled:
            return False
        if not response.choices:
            return True

        choice = response.choices[0]
        if choice.finish_reason == "length":
            return True

        content = (choice.message.content or "").lower()
        return any(marker.lower() in content for marker in self._settings.fallback_response_markers)

    @staticmethod
    def should_fallback_error(error: HTTPException) -> bool:
        return error.status_code >= 500

    def _configured_model(self, model_id: str) -> RoutedModel:
        model = self._models_by_id.get(model_id)
        if model is None:
            raise HTTPException(status_code=500, detail=f"configured model is missing: {model_id}")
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
