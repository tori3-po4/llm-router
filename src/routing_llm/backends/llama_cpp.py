import re
from collections.abc import Sequence

import httpx
from fastapi import HTTPException

from routing_llm.config import RoutedModel, Settings
from routing_llm.lifecycle import ModelLifecycleManager
from routing_llm.openai_schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
)

_FINAL_CHANNEL_PATTERN = re.compile(
    r"<\|channel\|>final(?:\s+[A-Za-z0-9_-]+)?<\|message\|>"
    r"(.*?)(?=<\|end\|>|<\|return\|>|$)",
    re.DOTALL,
)


class LlamaCppServerBackend:
    def __init__(
        self,
        settings: Settings,
        lifecycle_manager: ModelLifecycleManager | None = None,
    ) -> None:
        self._settings = settings
        self._lifecycle = lifecycle_manager or ModelLifecycleManager(settings)

    async def chat(
        self,
        request: ChatCompletionRequest,
        routed_model: RoutedModel,
    ) -> ChatCompletionResponse:
        loaded_model = await self._lifecycle.load(routed_model)

        payload = request.model_dump(exclude_none=True)
        payload["model"] = routed_model.model_id
        payload["stream"] = False

        url = f"{loaded_model.base_url}/v1/chat/completions"
        timeout = httpx.Timeout(self._settings.llama_server_request_timeout_seconds)

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"llama.cpp returned {exc.response.status_code}: {exc.response.text}",
            ) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"llama.cpp request failed: {exc}") from exc

        completion = ChatCompletionResponse.model_validate(response.json())
        return normalize_llama_cpp_response(completion, routed_model)

    async def close(self) -> None:
        await self._lifecycle.close()

    def status(self) -> dict[str, object]:
        return {
            "backend": "llama_cpp",
            "lifecycle": self._lifecycle.status(),
        }


def build_llama_server_command_for_test(
    settings: Settings,
    model: RoutedModel,
    port: int,
) -> Sequence[str]:
    return ModelLifecycleManager.build_llama_server_command(settings, model, port)


def normalize_llama_cpp_response(
    response: ChatCompletionResponse,
    routed_model: RoutedModel,
) -> ChatCompletionResponse:
    if not _needs_channel_normalization(routed_model):
        return response

    choices = [
        _normalize_choice(choice)
        for choice in response.choices
    ]
    return response.model_copy(update={"choices": choices})


def _needs_channel_normalization(model: RoutedModel) -> bool:
    return "gpt-oss" in model.model_id.lower() or "--skip-chat-parsing" in model.extra_args


def _normalize_choice(choice: ChatCompletionResponseChoice) -> ChatCompletionResponseChoice:
    message = choice.message
    if message.content is None or message.tool_calls:
        return choice

    normalized_content = _extract_final_channel(message.content)
    if normalized_content == message.content:
        return choice

    return choice.model_copy(
        update={"message": message.model_copy(update={"content": normalized_content})}
    )


def _extract_final_channel(content: str) -> str:
    match = _FINAL_CHANNEL_PATTERN.search(content)
    if match is None:
        return content
    return match.group(1).strip()


def normalize_llama_cpp_response_for_test(
    response: ChatCompletionResponse,
    routed_model: RoutedModel,
) -> ChatCompletionResponse:
    return normalize_llama_cpp_response(response, routed_model)
