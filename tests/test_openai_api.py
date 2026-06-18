from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from routing_llm.app import create_app, get_router
from routing_llm.config import Settings


@pytest.fixture
def client() -> Iterator[TestClient]:
    app = create_app(Settings())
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
        "qwen-router",
        "code-one-shot",
    ]


def test_chat_completion_uses_requested_model(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "qwen-router",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "qwen-router"
    assert body["choices"][0]["message"]["content"] == "[qwen-router] hello"


def test_auto_routes_code_requests_to_code_model(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Pythonで実装してください"}],
        },
    )

    assert response.status_code == 200
    assert response.json()["model"] == "code-one-shot"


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
            "model": "qwen-router",
            "stream": True,
            "messages": [{"role": "user", "content": "hello"}],
        },
    ) as response:
        body = response.read().decode()

    assert response.status_code == 200
    assert "data: " in body
    assert "[qwen-router] hello" in body
    assert "data: [DONE]" in body
