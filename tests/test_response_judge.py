from routing_llm.config import DEFAULT_CHAT_MODEL_ID, Settings
from routing_llm.openai_schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
)
from routing_llm.response_judge import ResponseJudge


def build_response(content: str) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="chatcmpl-test",
        created=0,
        model=DEFAULT_CHAT_MODEL_ID,
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
    )


def test_build_judge_request_uses_system_prompt_and_candidate_payload() -> None:
    judge = ResponseJudge(Settings(judge_system_prompt="judge prompt"))
    original_request = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="hello")],
    )

    judge_request = judge.build_judge_request(
        original_request,
        build_response("candidate answer"),
    )

    assert judge_request.model == Settings().judge_model
    assert judge_request.messages[0].role == "system"
    assert judge_request.messages[0].content == "judge prompt"
    assert "candidate answer" in (judge_request.messages[1].content or "")


def test_parse_judge_accept_response() -> None:
    response = build_response(
        '{"verdict":"accept","confidence":0.9,"reasons":["ok"],'
        '"risk_tags":[],"analysis":{"strengths":["clear"]}}'
    )

    analysis = ResponseJudge(Settings()).parse_judge_response(response)

    assert analysis.verdict == "accept"
    assert analysis.should_fallback is False
    assert analysis.confidence == 0.9
    assert analysis.analysis["strengths"] == ("clear",)


def test_parse_judge_invalid_json_falls_back() -> None:
    analysis = ResponseJudge(Settings()).parse_judge_response(build_response("not json"))

    assert analysis.verdict == "fallback"
    assert analysis.should_fallback is True
    assert "judge_invalid_json" in analysis.reasons


def test_parse_judge_low_confidence_accept_falls_back() -> None:
    response = build_response('{"verdict":"accept","confidence":0.2,"reasons":[]}')

    analysis = ResponseJudge(Settings(judge_min_confidence=0.65)).parse_judge_response(response)

    assert analysis.verdict == "fallback"
    assert "judge_low_confidence" in analysis.reasons
