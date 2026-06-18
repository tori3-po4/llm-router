# routing-llm

Local LLM router for switching llama.cpp models within a constrained VRAM budget.

## Development

```sh
nix develop
uv sync --all-groups
uv run routing-llm
```

The initial API surface is OpenAI-compatible:

- `GET /v1/models`
- `POST /v1/chat/completions`

## llama.cpp backend

Models use the mock backend by default. Configure `backend="llama_cpp"` and a GGUF path to run
through `llama-server`. Copy `.env.example` to `.env` and update the model paths.

Example settings can be provided from Python for now:

```python
from routing_llm.config import RoutedModel, Settings

settings = Settings(
    default_model="qwen-router",
    code_model="code-one-shot",
    models=[
        RoutedModel(
            model_id="qwen-router",
            backend="llama_cpp",
            path="/models/qwen.gguf",
        ),
        RoutedModel(
            model_id="code-one-shot",
            role="code",
            backend="llama_cpp",
            path="/models/code.gguf",
        ),
    ],
)
```

The router starts one `llama-server` process at a time. Switching to another model stops the current
server, starts the selected model, then forwards the request to
`/v1/chat/completions`.
