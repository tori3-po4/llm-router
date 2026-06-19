from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from routing_llm.app import create_app, get_router
from routing_llm.config import (
    DEFAULT_CHAT_MODEL_ID,
    DEFAULT_CODE_MODEL_ID,
    DEFAULT_JUDGE_MODEL_ID,
    RoutedModel,
    Settings,
)


def build_test_settings() -> Settings:
    return Settings(
        default_model=DEFAULT_CHAT_MODEL_ID,
        code_model=DEFAULT_CODE_MODEL_ID,
        judge_enabled=False,
        models=[
            RoutedModel(model_id=DEFAULT_CHAT_MODEL_ID, role="chat", backend="mock"),
            RoutedModel(model_id=DEFAULT_CODE_MODEL_ID, role="code", backend="mock"),
        ],
    )


def build_judge_test_settings() -> Settings:
    return Settings(
        default_model=DEFAULT_CHAT_MODEL_ID,
        code_model=DEFAULT_CODE_MODEL_ID,
        judge_enabled=True,
        judge_model=DEFAULT_JUDGE_MODEL_ID,
        models=[
            RoutedModel(model_id=DEFAULT_CHAT_MODEL_ID, role="chat", backend="mock"),
            RoutedModel(model_id=DEFAULT_CODE_MODEL_ID, role="code", backend="mock"),
            RoutedModel(model_id=DEFAULT_JUDGE_MODEL_ID, role="judge", backend="mock"),
        ],
    )


@pytest.fixture
def client() -> Iterator[TestClient]:
    app = create_app(build_test_settings())
    app.dependency_overrides[get_router] = lambda: app.state.router
    with TestClient(app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_list_models(client: TestClient) -> None:
    response = client.get("/v1/models")

    assert response.status_code == 200
    assert [model["id"] for model in response.json()["data"]] == [
        DEFAULT_CHAT_MODEL_ID,
        DEFAULT_CODE_MODEL_ID,
    ]


def test_retrieve_model_includes_context_length() -> None:
    settings = Settings(
        default_model=DEFAULT_CHAT_MODEL_ID,
        code_model=DEFAULT_CODE_MODEL_ID,
        judge_enabled=False,
        models=[
            RoutedModel(
                model_id=DEFAULT_CHAT_MODEL_ID,
                role="chat",
                backend="mock",
                ctx_size=24576,
            ),
        ],
    )
    app = create_app(settings)
    app.dependency_overrides[get_router] = lambda: app.state.router

    with TestClient(app) as test_client:
        response = test_client.get(f"/v1/models/{DEFAULT_CHAT_MODEL_ID}")

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == DEFAULT_CHAT_MODEL_ID
    assert body["context_length"] == 24576


def test_status_and_metrics(client: TestClient) -> None:
    status_response = client.get("/status")
    metrics_response = client.get("/metrics")

    assert status_response.status_code == 200
    assert metrics_response.status_code == 200
    assert "backends" in status_response.json()
    assert "counters" in metrics_response.json()


def test_chat_completion_uses_requested_model(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": DEFAULT_CHAT_MODEL_ID,
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == DEFAULT_CHAT_MODEL_ID
    assert body["choices"][0]["message"]["content"] == f"[{DEFAULT_CHAT_MODEL_ID}] hello"


def test_auto_routes_code_requests_to_code_model(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Pythonで実装してください"}],
        },
    )

    assert response.status_code == 200
    assert response.json()["model"] == DEFAULT_CODE_MODEL_ID


def test_tool_calling_schema_round_trip(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": DEFAULT_CHAT_MODEL_ID,
            "messages": [{"role": "user", "content": "use tool"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                            },
                            "required": ["path"],
                        },
                    },
                }
            ],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "read_file"


def test_auto_falls_back_to_code_model_when_default_model_cannot_answer(
    client: TestClient,
) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "force_fallback"}],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == DEFAULT_CODE_MODEL_ID
    assert body["choices"][0]["message"]["content"] == f"[{DEFAULT_CODE_MODEL_ID}] force_fallback"


def test_explicit_model_does_not_fallback(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": DEFAULT_CHAT_MODEL_ID,
            "messages": [{"role": "user", "content": "force_fallback"}],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == DEFAULT_CHAT_MODEL_ID
    assert body["choices"][0]["message"]["content"] == "できません"


def test_auto_falls_back_when_default_model_hallucinates_code(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "hallucinate_code"}],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == DEFAULT_CODE_MODEL_ID
    assert body["choices"][0]["message"]["content"] == (
        f"[{DEFAULT_CODE_MODEL_ID}] hallucinate_code"
    )


def test_auto_falls_back_when_judge_rejects_qwen_answer() -> None:
    app = create_app(build_judge_test_settings())
    app.dependency_overrides[get_router] = lambda: app.state.router

    with TestClient(app) as test_client:
        response = test_client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "judge_fallback"}],
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == DEFAULT_CODE_MODEL_ID
    assert body["choices"][0]["message"]["content"] == f"[{DEFAULT_CODE_MODEL_ID}] judge_fallback"


def test_unknown_model_returns_404(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "missing",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 404


def test_streaming_chat_completion(client: TestClient) -> None:
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": DEFAULT_CHAT_MODEL_ID,
            "stream": True,
            "messages": [{"role": "user", "content": "hello"}],
        },
    ) as response:
        body = response.read().decode()

    assert response.status_code == 200
    assert "data: " in body
    assert f"[{DEFAULT_CHAT_MODEL_ID}] hello" in body
    assert "data: [DONE]" in body
