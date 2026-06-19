from dataclasses import dataclass, field
from typing import Literal

from routing_llm.config import Settings
from routing_llm.openai_schemas import ChatCompletionRequest, ChatCompletionResponse

FallbackReason = Literal[
    "empty_response",
    "truncated_response",
    "shortfall_marker",
    "code_request_without_code",
    "hallucination_marker",
]


@dataclass(frozen=True)
class ResponseAnalysis:
    should_fallback: bool
    reasons: tuple[FallbackReason, ...] = field(default_factory=tuple)


class ResponseAnalyzer:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def analyze(
        self,
        request: ChatCompletionRequest,
        response: ChatCompletionResponse,
    ) -> ResponseAnalysis:
        reasons: list[FallbackReason] = []

        if not response.choices:
            return ResponseAnalysis(should_fallback=True, reasons=("empty_response",))

        choice = response.choices[0]
        content = choice.message.content or ""
        normalized_content = content.lower()

        if choice.finish_reason == "length":
            reasons.append("truncated_response")

        if any(
            marker.lower() in normalized_content
            for marker in self._settings.fallback_response_markers
        ):
            reasons.append("shortfall_marker")

        if self._is_code_generation_request(request):
            if not self._contains_code_artifact(content):
                reasons.append("code_request_without_code")
            if self._contains_hallucination_marker(normalized_content):
                reasons.append("hallucination_marker")

        return ResponseAnalysis(should_fallback=bool(reasons), reasons=tuple(reasons))

    @staticmethod
    def _is_code_generation_request(request: ChatCompletionRequest) -> bool:
        text = "\n".join(message.content or "" for message in request.messages).lower()
        markers = (
            "```",
            "code",
            "diff",
            "patch",
            "implement",
            "fix",
            "refactor",
            "function",
            "class",
            "python",
            "typescript",
            "javascript",
            "コード",
            "実装",
            "修正",
            "追加",
            "変更",
            "リファクタ",
            "テスト",
        )
        return any(marker in text for marker in markers)

    @staticmethod
    def _contains_code_artifact(content: str) -> bool:
        lowered = content.lower()
        code_markers = (
            "```",
            "diff --git",
            "@@",
            "def ",
            "class ",
            "function ",
            "import ",
            "from ",
            "const ",
            "let ",
            "var ",
            "return ",
        )
        return any(marker in lowered for marker in code_markers)

    @staticmethod
    def _contains_hallucination_marker(normalized_content: str) -> bool:
        markers = (
            "仮に",
            "おそらく",
            "たぶん",
            "存在するはず",
            "架空",
            "未確認",
            "適宜",
            "placeholder",
            "pseudo",
            "pseudocode",
            "assume",
            "assuming",
            "probably",
            "might exist",
            "should exist",
            "replace with actual",
        )
        return any(marker in normalized_content for marker in markers)
