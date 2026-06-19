from pathlib import Path

import pytest

from routing_llm.config import DEFAULT_CHAT_MODEL_ID, RoutedModel, Settings
from routing_llm.lifecycle import ModelLifecycleManager


def test_kv_slot_save_path_defaults_to_safe_model_id(tmp_path: Path) -> None:
    settings = Settings(kv_cache_dir=str(tmp_path))
    model = RoutedModel(
        model_id=DEFAULT_CHAT_MODEL_ID,
        backend="llama_cpp",
        path="/models/qwen.gguf",
    )

    command = ModelLifecycleManager.build_llama_server_command(settings, model, port=18080)

    assert "--slot-save-path" in command
    slot_save_path = command[command.index("--slot-save-path") + 1]
    assert slot_save_path == str(tmp_path / "unsloth__Qwen3.5-9B-GGUF")


@pytest.mark.asyncio
async def test_kv_snapshot_metadata_is_tracked(tmp_path: Path) -> None:
    settings = Settings(kv_cache_dir=str(tmp_path))
    model = RoutedModel(
        model_id=DEFAULT_CHAT_MODEL_ID,
        backend="llama_cpp",
        path="/models/qwen.gguf",
    )
    lifecycle = ModelLifecycleManager(settings)

    snapshot = await lifecycle.save_kv_cache(model)

    assert snapshot.model_id == DEFAULT_CHAT_MODEL_ID
    assert snapshot.slot_save_path == tmp_path / "unsloth__Qwen3.5-9B-GGUF"
    assert lifecycle.kv_snapshot_for(DEFAULT_CHAT_MODEL_ID) == snapshot
    assert await lifecycle.restore_kv_cache(model) == snapshot
