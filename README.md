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

Models use the llama.cpp backend by default. Copy `.env.example` to `.env` and update the GGUF
paths for your local model files.

Example settings can be provided from Python for now:

```python
from routing_llm.config import RoutedModel, Settings

settings = Settings(
    default_model="unsloth/Qwen3.5-9B-GGUF",
    code_model="unsloth/gpt-oss-20b-GGUF",
    models=[
        RoutedModel(
            model_id="unsloth/Qwen3.5-9B-GGUF",
            backend="llama_cpp",
            path="/models/unsloth/Qwen3.5-9B-UD-Q6_K_XL.gguf",
        ),
        RoutedModel(
            model_id="unsloth/gpt-oss-20b-GGUF",
            role="code",
            backend="llama_cpp",
            path="/models/unsloth/gpt-oss-20b-UD-Q4_K_XL.gguf",
        ),
    ],
)
```

The router starts one `llama-server` process at a time. Switching to another model stops the current
server, starts the selected model, then forwards the request to
`/v1/chat/completions`.

`ModelLifecycleManager` owns model load/unload and llama.cpp KV cache settings. It passes
`--slot-save-path`, `--cache-prompt`, `--cache-idle-slots`, and `--cache-ram` to `llama-server` so
that llama.cpp can keep reusable slot/prompt cache state under `.cache/routing-llm/kv` by default.
