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

Models use the llama.cpp backend by default. Copy `.env.example` to `.env` and adjust the model
source if needed. By default the router passes `--hf-repo` and `--hf-file` to `llama-server`, so
llama.cpp can download GGUF files from Hugging Face. A local `path` still works and takes priority
over Hugging Face settings.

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
            hf_repo="unsloth/Qwen3.5-9B-GGUF",
            hf_file="Qwen3.5-9B-UD-Q6_K_XL.gguf",
            ctx_size=24576,
            extra_args=["--no-ui", "--reasoning", "off", "--parallel", "1", "--no-mmproj"],
        ),
        RoutedModel(
            model_id="unsloth/gpt-oss-20b-GGUF",
            role="code",
            backend="llama_cpp",
            hf_repo="unsloth/gpt-oss-20b-GGUF",
            hf_file="gpt-oss-20b-UD-Q4_K_XL.gguf",
            extra_args=["--no-ui", "--reasoning", "off", "--parallel", "1", "--skip-chat-parsing"],
        ),
    ],
)
```

Model source priority is `path` > `hf_repo`/`hf_file` > `model_url`. Set `offline=True` when you
want llama.cpp to use only already cached Hugging Face files.

The default Qwen context is 24576 tokens so Hermes Agent can send its tool schemas without
immediately exceeding the llama.cpp context. The `/v1/models/{model_id}` endpoint returns
`context_length` for local clients that probe model metadata.

gpt-oss is started with `--skip-chat-parsing` because llama.cpp can otherwise fail while parsing
channel-formatted gpt-oss code responses. routing-llm normalizes raw gpt-oss output by extracting
the `<|channel|>final...<|message|>` payload before returning the OpenAI-compatible response.

The router starts one `llama-server` process at a time. Switching to another model stops the current
server, starts the selected model, then forwards the request to
`/v1/chat/completions`.

`ModelLifecycleManager` owns model load/unload and llama.cpp KV cache settings. It passes
`--slot-save-path`, `--cache-prompt`, `--cache-idle-slots`, and `--cache-ram` to `llama-server` so
that llama.cpp can keep reusable slot/prompt cache state under `.cache/routing-llm/kv` by default.

For `model="auto"` or omitted models, `RoutingPolicy` first chooses the default Qwen model unless
the prompt clearly looks like code generation. If Qwen returns a shortfall marker such as
`できません`, `厳しいです`, `cannot`, or `unable to`, or if the backend returns a server-side error,
the router retries the same request with the configured gpt-oss code model. Explicit model requests
do not fallback.

`ResponseAnalyzer` also inspects Qwen responses for code-generation risks. For code-like requests,
answers without concrete code artifacts or answers containing hallucination markers such as
`仮に`, `おそらく`, `未確認`, `placeholder`, or `pseudocode` are retried with gpt-oss.

When `judge_enabled` is true, routing-llm performs a local Fusion-style judge pass for auto-routed
Qwen responses. The router unloads Qwen, loads the configured judge model, asks it for structured
JSON analysis, and accepts the Qwen answer only when the judge returns `verdict: "accept"` with
sufficient confidence. Judge failures, invalid JSON, low confidence, or `verdict: "fallback"` cause
the same request to be retried with the configured gpt-oss model.

The default local judge model is `unsloth/gemma-4-12b-it-GGUF` with
`gemma-4-12b-it-UD-Q4_K_XL.gguf`. It is started with `--reasoning off` for judge
use so the OpenAI-compatible response contains the JSON verdict in `message.content`.

The auto-routing flow is defined as a LangGraph state machine: select the primary model, call it,
apply rule-based analysis, optionally call the judge model, then either accept the primary response
or call the fallback gpt-oss model.

The OpenAI-compatible chat schema accepts function tools, tool choices, assistant tool calls, and
tool result messages. Runtime status is available from `/status`, and routing counters/recent events
are available from `/metrics`. KV cache snapshots track save/restore timestamps and strict restore
checks ensure previously recorded slot cache paths still exist before a model is considered restored.
