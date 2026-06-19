import json
import time
import uuid

from routing_llm.config import RoutedModel
from routing_llm.openai_schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    FunctionCall,
    ToolCall,
)


class MockBackend:
    async def chat(
        self,
        request: ChatCompletionRequest,
        routed_model: RoutedModel,
    ) -> ChatCompletionResponse:
        if routed_model.role == "judge":
            content = self._judge_content(request)
            return self._response(routed_model, content)

        last_user_message = next(
            (message.content for message in reversed(request.messages) if message.role == "user"),
            "",
        ) or ""
        if routed_model.role == "chat" and "force_fallback" in last_user_message:
            content = "できません"
        elif routed_model.role == "chat" and "hallucinate_code" in last_user_message:
            content = "おそらく架空のAPIを使えば実装できます。適宜置き換えてください。"
        elif request.tools:
            tool = request.tools[0]
            return ChatCompletionResponse(
                id=f"chatcmpl-{uuid.uuid4().hex}",
                created=int(time.time()),
                model=routed_model.model_id,
                choices=[
                    ChatCompletionResponseChoice(
                        index=0,
                        message=ChatMessage(
                            role="assistant",
                            content=None,
                            tool_calls=[
                                ToolCall(
                                    id=f"call_{uuid.uuid4().hex}",
                                    function=FunctionCall(
                                        name=tool.function.name,
                                        arguments="{}",
                                    ),
                                )
                            ],
                        ),
                        finish_reason="tool_calls",
                    )
                ],
            )
        else:
            content = f"[{routed_model.model_id}] {last_user_message}"

        return self._response(routed_model, content)

    def _response(self, routed_model: RoutedModel, content: str) -> ChatCompletionResponse:
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex}",
            created=int(time.time()),
            model=routed_model.model_id,
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=content),
                    finish_reason="stop",
                )
            ],
        )

    @staticmethod
    def _judge_content(request: ChatCompletionRequest) -> str:
        payload_content = next(
            (message.content for message in reversed(request.messages) if message.role == "user"),
            "{}",
        ) or "{}"
        try:
            payload = json.loads(payload_content)
        except json.JSONDecodeError:
            payload = {}

        candidate = payload.get("candidate_response", {})
        candidate_text = ""
        choices = candidate.get("choices") if isinstance(candidate, dict) else None
        if isinstance(choices, list) and choices:
            message = choices[0].get("message") if isinstance(choices[0], dict) else None
            if isinstance(message, dict):
                candidate_text = str(message.get("content") or "")

        verdict = "fallback" if "judge_fallback" in candidate_text else "accept"
        return json.dumps(
            {
                "verdict": verdict,
                "confidence": 0.95,
                "reasons": [f"mock_{verdict}"],
                "risk_tags": [],
                "analysis": {
                    "strengths": [],
                    "concerns": [],
                    "missing_context": [],
                },
            }
        )

    async def close(self) -> None:
        return None

    def status(self) -> dict[str, object]:
        return {"backend": "mock"}
