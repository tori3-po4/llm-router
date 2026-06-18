from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ModelRole = Literal["chat", "code"]
FlashAttention = Literal["on", "off", "auto"]
KvCacheType = Literal["f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"]


class RoutedModel(BaseModel):
    model_id: str
    role: ModelRole = "chat"
    backend: Literal["mock", "llama_cpp"] = "mock"
    path: str | None = None
    server_port: int | None = None
    ctx_size: int | None = None
    gpu_layers: int | Literal["auto", "all"] | None = "auto"
    flash_attn: FlashAttention = "on"
    cache_type_k: KvCacheType = "q8_0"
    cache_type_v: KvCacheType = "q8_0"
    extra_args: list[str] = Field(default_factory=list)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="ROUTING_LLM_",
        env_nested_delimiter="__",
    )

    default_model: str = "qwen-router"
    code_model: str = "code-one-shot"
    llama_server_binary: str = "llama-server"
    llama_server_host: str = "127.0.0.1"
    llama_server_base_port: int = 18080
    llama_server_startup_timeout_seconds: float = 120.0
    llama_server_request_timeout_seconds: float = 600.0
    models: list[RoutedModel] = Field(
        default_factory=lambda: [
            RoutedModel(model_id="qwen-router", role="chat"),
            RoutedModel(model_id="code-one-shot", role="code"),
        ]
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
