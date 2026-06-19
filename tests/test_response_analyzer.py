from routing_llm.config import DEFAULT_CHAT_MODEL_ID, Settings
from routing_llm.openai_schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    FinishReason,
)
from routing_llm.response_analyzer import ResponseAnalyzer


def build_response(content: str, finish_reason: FinishReason = "stop") -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="chatcmpl-test",
        created=0,
        model=DEFAULT_CHAT_MODEL_ID,
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(role="assistant", content=content),
                finish_reason=finish_reason,
            )
        ],
    )


def test_analyzer_flags_code_request_without_code() -> None:
    request = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="Pythonで実装してください")],
    )

    analysis = ResponseAnalyzer(Settings()).analyze(
        request,
        build_response("この方針で進めるとよいです。"),
    )

    assert analysis.should_fallback is True
    assert "code_request_without_code" in analysis.reasons


def test_analyzer_flags_hallucination_markers_in_code_request() -> None:
    request = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="この関数を実装して")],
    )

    analysis = ResponseAnalyzer(Settings()).analyze(
        request,
        build_response("```python\nresult = imaginary_api()\n```\n適宜置き換えてください。"),
    )

    assert analysis.should_fallback is True
    assert "hallucination_marker" in analysis.reasons


def test_analyzer_accepts_concrete_code() -> None:
    request = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="Pythonで実装してください")],
    )

    analysis = ResponseAnalyzer(Settings()).analyze(
        request,
        build_response("```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"),
    )

    assert analysis.should_fallback is False
