from typing import Protocol

from routing_llm.config import RoutedModel
from routing_llm.openai_schemas import ChatCompletionRequest, ChatCompletionResponse


class ChatBackend(Protocol):
    async def chat(
        self,
        request: ChatCompletionRequest,
        routed_model: RoutedModel,
    ) -> ChatCompletionResponse:
        """Generate a chat completion for the selected model."""

    async def close(self) -> None:
        """Release backend resources."""

    def status(self) -> dict[str, object]:
        """Return backend runtime status."""
