from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ModelRole = Literal["chat", "code", "judge"]
FlashAttention = Literal["on", "off", "auto"]
KvCacheType = Literal["f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"]

DEFAULT_CHAT_MODEL_ID = "unsloth/Qwen3.5-9B-GGUF"
DEFAULT_CODE_MODEL_ID = "unsloth/gpt-oss-20b-GGUF"
DEFAULT_JUDGE_MODEL_ID = "unsloth/gemma-4-12b-it-GGUF"


class RoutedModel(BaseModel):
    model_id: str
    role: ModelRole = "chat"
    backend: Literal["mock", "llama_cpp"] = "mock"
    path: str | None = None
    hf_repo: str | None = None
    hf_file: str | None = None
    model_url: str | None = None
    offline: bool = False
    server_port: int | None = None
    ctx_size: int | None = None
    gpu_layers: int | Literal["auto", "all"] | None = "auto"
    flash_attn: FlashAttention = "on"
    cache_type_k: KvCacheType = "q8_0"
    cache_type_v: KvCacheType = "q8_0"
    slot_save_path: str | None = None
    extra_args: list[str] = Field(default_factory=list)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="ROUTING_LLM_",
        env_nested_delimiter="__",
    )

    default_model: str = DEFAULT_CHAT_MODEL_ID
    code_model: str = DEFAULT_CODE_MODEL_ID
    llama_server_binary: str = "llama-server"
    llama_server_host: str = "127.0.0.1"
    llama_server_base_port: int = 18080
    llama_server_startup_timeout_seconds: float = 120.0
    llama_server_request_timeout_seconds: float = 600.0
    kv_cache_dir: str = ".cache/routing-llm/kv"
    kv_cache_ram_mib: int = 8192
    kv_cache_prompt: bool = True
    kv_cache_idle_slots: bool = True
    kv_cache_strict_restore: bool = True
    fallback_enabled: bool = True
    judge_enabled: bool = True
    judge_model: str = DEFAULT_JUDGE_MODEL_ID
    judge_timeout_seconds: float = 120.0
    judge_min_confidence: float = 0.65
    judge_system_prompt: str = (
        "You are a strict response judge for a local LLM router. "
        "Evaluate whether the candidate answer is safe to return. "
        "Do not solve the task. Return only JSON with keys: verdict, confidence, reasons, "
        "risk_tags, analysis. verdict must be accept or fallback. confidence must be 0.0 to 1.0. "
        "Use fallback for hallucinated APIs, unsupported claims, vague placeholders, missing code "
        "for code requests, or low-confidence answers."
    )
    fallback_response_markers: list[str] = Field(
        default_factory=lambda: [
            "できません",
            "わかりません",
            "分かりません",
            "難しいです",
            "厳しいです",
            "対応できません",
            "cannot",
            "can't",
            "unable to",
            "i don't know",
            "not sure",
        ]
    )
    models: list[RoutedModel] = Field(
        default_factory=lambda: [
            RoutedModel(
                model_id=DEFAULT_CHAT_MODEL_ID,
                role="chat",
                backend="llama_cpp",
                hf_repo=DEFAULT_CHAT_MODEL_ID,
                hf_file="Qwen3.5-9B-UD-Q6_K_XL.gguf",
                ctx_size=24576,
                gpu_layers="auto",
                flash_attn="on",
                cache_type_k="q8_0",
                cache_type_v="q8_0",
                extra_args=["--no-ui", "--reasoning", "off", "--parallel", "1", "--no-mmproj"],
            ),
            RoutedModel(
                model_id=DEFAULT_CODE_MODEL_ID,
                role="code",
                backend="llama_cpp",
                hf_repo=DEFAULT_CODE_MODEL_ID,
                hf_file="gpt-oss-20b-UD-Q4_K_XL.gguf",
                ctx_size=8192,
                gpu_layers="auto",
                flash_attn="on",
                cache_type_k="q8_0",
                cache_type_v="q8_0",
                extra_args=[
                    "--no-ui",
                    "--reasoning",
                    "off",
                    "--parallel",
                    "1",
                    "--skip-chat-parsing",
                ],
            ),
            RoutedModel(
                model_id=DEFAULT_JUDGE_MODEL_ID,
                role="judge",
                backend="llama_cpp",
                hf_repo=DEFAULT_JUDGE_MODEL_ID,
                hf_file="gemma-4-12b-it-UD-Q4_K_XL.gguf",
                ctx_size=4096,
                gpu_layers="auto",
                flash_attn="on",
                cache_type_k="q8_0",
                cache_type_v="q8_0",
                extra_args=["--no-ui", "--reasoning", "off", "--parallel", "1", "--no-mmproj"],
            ),
        ]
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
