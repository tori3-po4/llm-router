from routing_llm.backends.llama_cpp import build_llama_server_command_for_test
from routing_llm.config import RoutedModel, Settings


def test_build_llama_server_command() -> None:
    settings = Settings(llama_server_binary="llama-server", llama_server_host="127.0.0.1")
    model = RoutedModel(
        model_id="qwen-router",
        backend="llama_cpp",
        path="/models/qwen.gguf",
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
        "/models/qwen.gguf",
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
        "--ctx-size",
        "8192",
        "--n-gpu-layers",
        "auto",
        "--no-webui",
    ]
