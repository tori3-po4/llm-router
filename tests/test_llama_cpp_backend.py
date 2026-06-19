from routing_llm.backends.llama_cpp import (
    build_llama_server_command_for_test,
    normalize_llama_cpp_response_for_test,
)
from routing_llm.config import DEFAULT_CHAT_MODEL_ID, DEFAULT_CODE_MODEL_ID, RoutedModel, Settings
from routing_llm.openai_schemas import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
)


def test_build_llama_server_command() -> None:
    settings = Settings(llama_server_binary="llama-server", llama_server_host="127.0.0.1")
    model = RoutedModel(
        model_id=DEFAULT_CHAT_MODEL_ID,
        backend="llama_cpp",
        path="/models/unsloth/Qwen3.5-9B-UD-Q6_K_XL.gguf",
        ctx_size=8192,
        gpu_layers="auto",
        flash_attn="on",
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        extra_args=["--no-webui"],
    )

    command = list(build_llama_server_command_for_test(settings, model, port=18080))

    assert command == [
        "llama-server",
        "-m",
        "/models/unsloth/Qwen3.5-9B-UD-Q6_K_XL.gguf",
        "--host",
        "127.0.0.1",
        "--port",
        "18080",
        "--flash-attn",
        "on",
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q8_0",
        "--slot-save-path",
        ".cache/routing-llm/kv/unsloth__Qwen3.5-9B-GGUF",
        "--cache-ram",
        "8192",
        "--cache-prompt",
        "--cache-idle-slots",
        "--ctx-size",
        "8192",
        "--n-gpu-layers",
        "auto",
        "--no-webui",
    ]


def test_build_llama_server_command_with_hf_repo_and_file() -> None:
    settings = Settings(llama_server_binary="llama-server", llama_server_host="127.0.0.1")
    model = RoutedModel(
        model_id=DEFAULT_CHAT_MODEL_ID,
        backend="llama_cpp",
        hf_repo=DEFAULT_CHAT_MODEL_ID,
        hf_file="Qwen3.5-9B-UD-Q6_K_XL.gguf",
    )

    command = list(build_llama_server_command_for_test(settings, model, port=18080))

    assert "-m" not in command
    assert command[:5] == [
        "llama-server",
        "--hf-repo",
        DEFAULT_CHAT_MODEL_ID,
        "--hf-file",
        "Qwen3.5-9B-UD-Q6_K_XL.gguf",
    ]


def test_build_llama_server_command_with_model_url_and_offline() -> None:
    settings = Settings(llama_server_binary="llama-server", llama_server_host="127.0.0.1")
    model = RoutedModel(
        model_id=DEFAULT_CHAT_MODEL_ID,
        backend="llama_cpp",
        model_url="https://example.com/model.gguf",
        offline=True,
    )

    command = list(build_llama_server_command_for_test(settings, model, port=18080))

    assert command[:4] == [
        "llama-server",
        "--model-url",
        "https://example.com/model.gguf",
        "--offline",
    ]


def test_gpt_oss_channel_response_is_normalized_to_final_content() -> None:
    model = RoutedModel(
        model_id=DEFAULT_CODE_MODEL_ID,
        backend="llama_cpp",
        extra_args=["--skip-chat-parsing"],
    )
    response = ChatCompletionResponse(
        id="chatcmpl-test",
        created=0,
        model=DEFAULT_CODE_MODEL_ID,
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(
                    role="assistant",
                    content=(
                        "<|channel|>analysis<|message|>hidden reasoning"
                        "<|end|><|channel|>final code<|message|>"
                        "def add(a, b):\n    return a + b<|return|>"
                    ),
                ),
                finish_reason="stop",
            )
        ],
    )

    normalized = normalize_llama_cpp_response_for_test(response, model)

    assert normalized.choices[0].message.content == "def add(a, b):\n    return a + b"
