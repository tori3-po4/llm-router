import time
import uuid

from routing_llm.config import RoutedModel
from routing_llm.openai_schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
)


class MockBackend:
    async def chat(
        self,
        request: ChatCompletionRequest,
        routed_model: RoutedModel,
    ) -> ChatCompletionResponse:
        last_user_message = next(
            (message.content for message in reversed(request.messages) if message.role == "user"),
            "",
        ) or ""
        if routed_model.role == "chat" and "force_fallback" in last_user_message:
            content = "できません"
        elif routed_model.role == "chat" and "hallucinate_code" in last_user_message:
            content = "おそらく架空のAPIを使えば実装できます。適宜置き換えてください。"
        else:
            content = f"[{routed_model.model_id}] {last_user_message}"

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

    async def close(self) -> None:
        return None
