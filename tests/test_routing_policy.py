from fastapi import HTTPException

from routing_llm.config import DEFAULT_CHAT_MODEL_ID, DEFAULT_CODE_MODEL_ID, RoutedModel, Settings
from routing_llm.openai_schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
)
from routing_llm.routing_policy import RoutingPolicy


def build_policy() -> RoutingPolicy:
    models = [
        RoutedModel(model_id=DEFAULT_CHAT_MODEL_ID, role="chat", backend="mock"),
        RoutedModel(model_id=DEFAULT_CODE_MODEL_ID, role="code", backend="mock"),
    ]
    settings = Settings(
        default_model=DEFAULT_CHAT_MODEL_ID,
        code_model=DEFAULT_CODE_MODEL_ID,
        models=models,
    )
    return RoutingPolicy(
        settings=settings,
        models_by_id={model.model_id: model for model in models},
    )


def test_default_auto_request_allows_fallback() -> None:
    request = ChatCompletionRequest(messages=[ChatMessage(role="user", content="hello")])

    decision = build_policy().select_initial_model(request)

    assert decision.model.model_id == DEFAULT_CHAT_MODEL_ID
    assert decision.allow_fallback is True


def test_code_auto_request_routes_directly_to_code_model_without_fallback() -> None:
    request = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="Pythonで実装してください")],
    )

    decision = build_policy().select_initial_model(request)

    assert decision.model.model_id == DEFAULT_CODE_MODEL_ID
    assert decision.allow_fallback is False


def test_response_marker_triggers_fallback() -> None:
    response = ChatCompletionResponse(
        id="chatcmpl-test",
        created=0,
        model=DEFAULT_CHAT_MODEL_ID,
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(role="assistant", content="これは厳しいです"),
                finish_reason="stop",
            )
        ],
    )

    request = ChatCompletionRequest(messages=[ChatMessage(role="user", content="hello")])

    assert build_policy().should_fallback_response(request, response) is True


def test_server_error_triggers_fallback() -> None:
    assert RoutingPolicy.should_fallback_error(HTTPException(status_code=502)) is True
    assert RoutingPolicy.should_fallback_error(HTTPException(status_code=404)) is False
