import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, TypedDict, cast

from fastapi import HTTPException
from langgraph.graph import END, START, StateGraph

from routing_llm.config import RoutedModel
from routing_llm.observability import RoutingMetrics
from routing_llm.openai_schemas import ChatCompletionRequest, ChatCompletionResponse
from routing_llm.response_judge import JudgeAnalysis, ResponseJudge
from routing_llm.routing_policy import RoutingDecision, RoutingPolicy

ChatWithModel = Callable[[ChatCompletionRequest, RoutedModel], Awaitable[ChatCompletionResponse]]


class RoutingGraphState(TypedDict, total=False):
    request: ChatCompletionRequest
    decision: RoutingDecision
    primary_model: RoutedModel
    fallback_model: RoutedModel | None
    primary_response: ChatCompletionResponse
    final_response: ChatCompletionResponse
    primary_error: HTTPException
    judge_response: ChatCompletionResponse
    judge_analysis: JudgeAnalysis
    judge_requires_fallback: bool


class RoutingStateMachine:
    def __init__(
        self,
        routing_policy: RoutingPolicy,
        response_judge: ResponseJudge,
        judge_model: RoutedModel | None,
        judge_enabled: bool,
        chat_with_model: ChatWithModel,
        metrics: RoutingMetrics,
    ) -> None:
        self._routing_policy = routing_policy
        self._response_judge = response_judge
        self._judge_model = judge_model
        self._judge_enabled = judge_enabled
        self._chat_with_model = chat_with_model
        self._metrics = metrics
        self._judge_timeout_seconds = response_judge.timeout_seconds
        self._graph = self._build_graph()

    async def run(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self._metrics.increment("requests.total")
        result = cast(RoutingGraphState, await self._graph.ainvoke({"request": request}))
        response = result.get("final_response")
        if response is None:
            raise HTTPException(status_code=500, detail="routing graph finished without a response")
        return response

    def _build_graph(self) -> Any:
        graph = StateGraph(RoutingGraphState)
        graph.add_node("select_initial_model", self._select_initial_model)
        graph.add_node("call_primary_model", self._call_primary_model)
        graph.add_node("raise_primary_error", self._raise_primary_error)
        graph.add_node("call_judge_model", self._call_judge_model)
        graph.add_node("accept_primary_response", self._accept_primary_response)
        graph.add_node("call_fallback_model", self._call_fallback_model)

        graph.add_edge(START, "select_initial_model")
        graph.add_edge("select_initial_model", "call_primary_model")
        graph.add_conditional_edges(
            "call_primary_model",
            self._route_after_primary,
            {
                "raise_error": "raise_primary_error",
                "judge": "call_judge_model",
                "fallback": "call_fallback_model",
                "accept": "accept_primary_response",
            },
        )
        graph.add_conditional_edges(
            "call_judge_model",
            self._route_after_judge,
            {
                "fallback": "call_fallback_model",
                "accept": "accept_primary_response",
            },
        )
        graph.add_edge("raise_primary_error", END)
        graph.add_edge("accept_primary_response", END)
        graph.add_edge("call_fallback_model", END)
        return graph.compile()

    async def _select_initial_model(self, state: RoutingGraphState) -> RoutingGraphState:
        decision = self._routing_policy.select_initial_model(state["request"])
        fallback_model = (
            self._routing_policy.fallback_model(decision.model)
            if decision.allow_fallback
            else None
        )
        self._metrics.record(
            "select_initial_model",
            model=decision.model.model_id,
            allow_fallback=decision.allow_fallback,
        )
        return {
            "decision": decision,
            "primary_model": decision.model,
            "fallback_model": fallback_model,
        }

    async def _call_primary_model(self, state: RoutingGraphState) -> RoutingGraphState:
        try:
            response = await self._chat_with_model(state["request"], state["primary_model"])
        except HTTPException as exc:
            self._metrics.record(
                "primary_error",
                model=state["primary_model"].model_id,
                status_code=exc.status_code,
            )
            return {"primary_error": exc}
        self._metrics.record("primary_response", model=state["primary_model"].model_id)
        return {"primary_response": response}

    async def _raise_primary_error(self, state: RoutingGraphState) -> RoutingGraphState:
        raise state["primary_error"]

    async def _call_judge_model(self, state: RoutingGraphState) -> RoutingGraphState:
        judge_model = self._judge_model
        if judge_model is None:
            self._metrics.record("judge_missing")
            return {"judge_requires_fallback": True}

        judge_request = self._response_judge.build_judge_request(
            state["request"],
            state["primary_response"],
        )
        try:
            judge_response = await asyncio.wait_for(
                self._chat_with_model(judge_request, judge_model),
                timeout=self._judge_timeout_seconds,
            )
        except (HTTPException, TimeoutError):
            self._metrics.record("judge_error", model=judge_model.model_id)
            return {"judge_requires_fallback": True}

        judge_analysis = self._response_judge.parse_judge_response(judge_response)
        self._metrics.record(
            "judge_response",
            model=judge_model.model_id,
            verdict=judge_analysis.verdict,
            confidence=judge_analysis.confidence,
            risk_tags=list(judge_analysis.risk_tags),
        )
        return {
            "judge_response": judge_response,
            "judge_analysis": judge_analysis,
            "judge_requires_fallback": judge_analysis.should_fallback,
        }

    async def _accept_primary_response(self, state: RoutingGraphState) -> RoutingGraphState:
        self._metrics.record("accept_primary", model=state["primary_response"].model)
        return {"final_response": state["primary_response"]}

    async def _call_fallback_model(self, state: RoutingGraphState) -> RoutingGraphState:
        fallback_model = state.get("fallback_model")
        if fallback_model is None:
            raise HTTPException(status_code=500, detail="fallback model is not configured")

        response = await self._chat_with_model(state["request"], fallback_model)
        self._metrics.increment("fallbacks.total")
        self._metrics.record("fallback_response", model=fallback_model.model_id)
        return {"final_response": response}

    def _route_after_primary(self, state: RoutingGraphState) -> str:
        fallback_model = state.get("fallback_model")
        primary_error = state.get("primary_error")
        if primary_error is not None:
            if (
                fallback_model is not None
                and self._routing_policy.should_fallback_error(primary_error)
            ):
                self._metrics.record("route_fallback_error", status_code=primary_error.status_code)
                return "fallback"
            return "raise_error"

        primary_response = state["primary_response"]
        if fallback_model is not None and self._routing_policy.should_fallback_response(
            state["request"],
            primary_response,
        ):
            self._metrics.record("route_fallback_rule")
            return "fallback"

        if fallback_model is not None and self._judge_enabled:
            self._metrics.record("route_judge")
            return "judge"

        return "accept"

    @staticmethod
    def _route_after_judge(state: RoutingGraphState) -> str:
        if state.get("judge_requires_fallback"):
            return "fallback"
        return "accept"
