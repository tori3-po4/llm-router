import json
from dataclasses import dataclass, field
from typing import Any, Literal

from routing_llm.config import Settings
from routing_llm.openai_schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
)

JudgeVerdict = Literal["accept", "fallback"]


@dataclass(frozen=True)
class JudgeAnalysis:
    verdict: JudgeVerdict
    confidence: float
    reasons: tuple[str, ...] = field(default_factory=tuple)
    risk_tags: tuple[str, ...] = field(default_factory=tuple)
    analysis: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def should_fallback(self) -> bool:
        return self.verdict == "fallback"


class ResponseJudge:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @property
    def timeout_seconds(self) -> float:
        return self._settings.judge_timeout_seconds

    def build_judge_request(
        self,
        original_request: ChatCompletionRequest,
        candidate_response: ChatCompletionResponse,
    ) -> ChatCompletionRequest:
        payload = {
            "task_messages": [message.model_dump() for message in original_request.messages],
            "candidate_model": candidate_response.model,
            "candidate_response": candidate_response.model_dump(),
            "required_output_schema": {
                "verdict": "accept | fallback",
                "confidence": "number from 0.0 to 1.0",
                "reasons": ["short reason strings"],
                "risk_tags": ["hallucination | missing_code | unsupported_claim | vague_answer"],
                "analysis": {
                    "strengths": ["strings"],
                    "concerns": ["strings"],
                    "missing_context": ["strings"],
                },
            },
        }

        return ChatCompletionRequest(
            model=self._settings.judge_model,
            messages=[
                ChatMessage(role="system", content=self._settings.judge_system_prompt),
                ChatMessage(role="user", content=json.dumps(payload, ensure_ascii=False)),
            ],
            temperature=0.0,
            max_tokens=512,
            stream=False,
        )

    def parse_judge_response(self, response: ChatCompletionResponse) -> JudgeAnalysis:
        if not response.choices:
            return JudgeAnalysis(
                verdict="fallback",
                confidence=0.0,
                reasons=("judge_empty_response",),
                risk_tags=("judge_failure",),
            )

        content = response.choices[0].message.content or ""
        try:
            raw = json.loads(self._extract_json_object(content))
        except json.JSONDecodeError:
            return JudgeAnalysis(
                verdict="fallback",
                confidence=0.0,
                reasons=("judge_invalid_json",),
                risk_tags=("judge_failure",),
            )

        verdict = raw.get("verdict")
        if verdict not in ("accept", "fallback"):
            verdict = "fallback"

        confidence = self._coerce_confidence(raw.get("confidence"))
        reasons = self._string_tuple(raw.get("reasons"))
        risk_tags = self._string_tuple(raw.get("risk_tags"))
        analysis = self._analysis_dict(raw.get("analysis"))

        if verdict == "accept" and confidence < self._settings.judge_min_confidence:
            verdict = "fallback"
            reasons = (*reasons, "judge_low_confidence")
            risk_tags = (*risk_tags, "low_confidence")

        return JudgeAnalysis(
            verdict=verdict,
            confidence=confidence,
            reasons=reasons,
            risk_tags=risk_tags,
            analysis=analysis,
        )

    @staticmethod
    def _extract_json_object(content: str) -> str:
        stripped = content.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            stripped = "\n".join(lines).strip()

        start = stripped.find("{")
        end = stripped.rfind("}")
        if start == -1 or end == -1 or end < start:
            return stripped
        return stripped[start : end + 1]

    @staticmethod
    def _coerce_confidence(value: Any) -> float:
        try:
            confidence = float(value)
        except (TypeError, ValueError):
            return 0.0
        return min(max(confidence, 0.0), 1.0)

    @staticmethod
    def _string_tuple(value: Any) -> tuple[str, ...]:
        if not isinstance(value, list):
            return ()
        return tuple(item for item in value if isinstance(item, str))

    @classmethod
    def _analysis_dict(cls, value: Any) -> dict[str, tuple[str, ...]]:
        if not isinstance(value, dict):
            return {}
        return {str(key): cls._string_tuple(item) for key, item in value.items()}
