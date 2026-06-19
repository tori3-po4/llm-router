import asyncio
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
from fastapi import HTTPException

from routing_llm.config import RoutedModel, Settings


@dataclass(frozen=True)
class LoadedModel:
    model: RoutedModel
    host: str
    port: int
    kv_cache_restored: bool

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


@dataclass(frozen=True)
class KvCacheSnapshot:
    model_id: str
    slot_save_path: Path
    saved_at: float
    restored_at: float | None = None

    @property
    def exists_on_disk(self) -> bool:
        return self.slot_save_path.exists()


class ModelLifecycleManager:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._ports = {
            model.model_id: model.server_port or settings.llama_server_base_port + index
            for index, model in enumerate(settings.models)
        }
        self._lock = asyncio.Lock()
        self._process: asyncio.subprocess.Process | None = None
        self._log_task: asyncio.Task[None] | None = None
        self._loaded: LoadedModel | None = None
        self._recent_logs: deque[str] = deque(maxlen=80)
        self._kv_snapshots: dict[str, KvCacheSnapshot] = {}
        self._last_restored_snapshot: KvCacheSnapshot | None = None

    @property
    def loaded_model(self) -> LoadedModel | None:
        return self._loaded

    async def load(self, model: RoutedModel) -> LoadedModel:
        async with self._lock:
            if (
                self._loaded is not None
                and self._loaded.model.model_id == model.model_id
                and self._process_is_running()
            ):
                return self._loaded

            await self._unload_locked()
            return await self._load_locked(model)

    async def unload(self) -> None:
        async with self._lock:
            await self._unload_locked()

    async def close(self) -> None:
        await self.unload()

    def kv_snapshot_for(self, model_id: str) -> KvCacheSnapshot | None:
        return self._kv_snapshots.get(model_id)

    async def save_kv_cache(self, model: RoutedModel) -> KvCacheSnapshot:
        slot_save_path = self._slot_save_path(model)
        slot_save_path.mkdir(parents=True, exist_ok=True)
        snapshot = KvCacheSnapshot(
            model_id=model.model_id,
            slot_save_path=slot_save_path,
            saved_at=time.time(),
        )
        self._kv_snapshots[model.model_id] = snapshot
        return snapshot

    async def restore_kv_cache(self, model: RoutedModel) -> KvCacheSnapshot | None:
        snapshot = self._kv_snapshots.get(model.model_id)
        if snapshot is None:
            self._last_restored_snapshot = None
            return None
        if self._settings.kv_cache_strict_restore and not snapshot.exists_on_disk:
            raise HTTPException(
                status_code=500,
                detail=(
                    "strict KV cache restore failed: "
                    f"slot save path is missing for {model.model_id}: {snapshot.slot_save_path}"
                ),
            )
        restored = KvCacheSnapshot(
            model_id=snapshot.model_id,
            slot_save_path=snapshot.slot_save_path,
            saved_at=snapshot.saved_at,
            restored_at=time.time(),
        )
        self._kv_snapshots[model.model_id] = restored
        self._last_restored_snapshot = restored
        return restored

    def status(self) -> dict[str, object]:
        loaded = self._loaded
        return {
            "loaded_model": loaded.model.model_id if loaded is not None else None,
            "loaded_port": loaded.port if loaded is not None else None,
            "process_running": self._process_is_running(),
            "kv_cache": {
                model_id: {
                    "slot_save_path": str(snapshot.slot_save_path),
                    "exists_on_disk": snapshot.exists_on_disk,
                    "saved_at": snapshot.saved_at,
                    "restored_at": snapshot.restored_at,
                }
                for model_id, snapshot in self._kv_snapshots.items()
            },
            "last_restored_model": (
                self._last_restored_snapshot.model_id
                if self._last_restored_snapshot is not None
                else None
            ),
            "recent_logs": list(self._recent_logs),
        }

    async def _load_locked(self, model: RoutedModel) -> LoadedModel:
        if not self._has_model_source(model):
            raise HTTPException(
                status_code=500,
                detail=f"model source is not configured for llama.cpp model: {model.model_id}",
            )

        restored_snapshot = await self.restore_kv_cache(model)

        port = self._ports[model.model_id]
        command = self.build_llama_server_command(self._settings, model, port)
        self._slot_save_path(model).mkdir(parents=True, exist_ok=True)
        self._recent_logs.clear()

        self._process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        self._loaded = LoadedModel(
            model=model,
            host=self._settings.llama_server_host,
            port=port,
            kv_cache_restored=restored_snapshot is not None,
        )
        self._log_task = asyncio.create_task(self._collect_logs(self._process))

        await self._wait_until_ready(model.model_id, port)
        return self._loaded

    async def _unload_locked(self) -> None:
        loaded = self._loaded
        if loaded is not None:
            await self.save_kv_cache(loaded.model)

        process = self._process
        self._process = None
        self._loaded = None

        if process is not None and process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=10.0)
            except TimeoutError:
                process.kill()
                await process.wait()

        if self._log_task is not None:
            self._log_task.cancel()
            try:
                await self._log_task
            except asyncio.CancelledError:
                pass
            self._log_task = None

    @classmethod
    def build_llama_server_command(
        cls,
        settings: Settings,
        model: RoutedModel,
        port: int,
    ) -> list[str]:
        command = [
            settings.llama_server_binary,
            "--host",
            settings.llama_server_host,
            "--port",
            str(port),
            "--flash-attn",
            model.flash_attn,
            "--cache-type-k",
            model.cache_type_k,
            "--cache-type-v",
            model.cache_type_v,
            "--slot-save-path",
            str(cls._slot_save_path_for_settings(settings, model)),
            "--cache-ram",
            str(settings.kv_cache_ram_mib),
        ]
        command[1:1] = cls._model_source_args(model)

        command.append("--cache-prompt" if settings.kv_cache_prompt else "--no-cache-prompt")
        command.append(
            "--cache-idle-slots" if settings.kv_cache_idle_slots else "--no-cache-idle-slots"
        )

        if model.ctx_size is not None:
            command.extend(["--ctx-size", str(model.ctx_size)])
        if model.gpu_layers is not None:
            command.extend(["--n-gpu-layers", str(model.gpu_layers)])

        command.extend(model.extra_args)
        return command

    @staticmethod
    def _has_model_source(model: RoutedModel) -> bool:
        return model.path is not None or model.hf_repo is not None or model.model_url is not None

    @staticmethod
    def _model_source_args(model: RoutedModel) -> list[str]:
        if model.path is not None:
            args = ["-m", model.path]
        elif model.hf_repo is not None:
            args = ["--hf-repo", model.hf_repo]
            if model.hf_file is not None:
                args.extend(["--hf-file", model.hf_file])
        elif model.model_url is not None:
            args = ["--model-url", model.model_url]
        else:
            return []

        if model.offline:
            args.append("--offline")
        return args

    async def _wait_until_ready(self, model_id: str, port: int) -> None:
        url = f"http://{self._settings.llama_server_host}:{port}/health"
        deadline = (
            asyncio.get_running_loop().time()
            + self._settings.llama_server_startup_timeout_seconds
        )

        async with httpx.AsyncClient(timeout=1.0) as client:
            while asyncio.get_running_loop().time() < deadline:
                if self._process is not None and self._process.returncode is not None:
                    raise HTTPException(
                        status_code=502,
                        detail=f"llama.cpp exited while starting {model_id}: {self._format_logs()}",
                    )

                try:
                    response = await client.get(url)
                    if response.status_code < 500:
                        return
                except httpx.HTTPError:
                    pass

                await asyncio.sleep(0.25)

        raise HTTPException(
            status_code=504,
            detail=f"timed out waiting for llama.cpp model {model_id}: {self._format_logs()}",
        )

    async def _collect_logs(self, process: asyncio.subprocess.Process) -> None:
        if process.stdout is None:
            return

        while line := await process.stdout.readline():
            self._recent_logs.append(line.decode(errors="replace").rstrip())

    def _process_is_running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    def _format_logs(self) -> str:
        if not self._recent_logs:
            return "no llama.cpp logs captured"
        return "\n".join(self._recent_logs)

    def _slot_save_path(self, model: RoutedModel) -> Path:
        return self._slot_save_path_for_settings(self._settings, model)

    @staticmethod
    def _slot_save_path_for_settings(settings: Settings, model: RoutedModel) -> Path:
        if model.slot_save_path is not None:
            return Path(model.slot_save_path)

        safe_model_id = model.model_id.replace("/", "__")
        return Path(settings.kv_cache_dir) / safe_model_id


def build_llama_server_command_for_test(
    settings: Settings,
    model: RoutedModel,
    port: int,
) -> Sequence[str]:
    return ModelLifecycleManager.build_llama_server_command(settings, model, port)
