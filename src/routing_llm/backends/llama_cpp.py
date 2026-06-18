import asyncio
from collections import deque
from collections.abc import Sequence

import httpx
from fastapi import HTTPException

from routing_llm.config import RoutedModel, Settings
from routing_llm.openai_schemas import ChatCompletionRequest, ChatCompletionResponse


class LlamaCppServerBackend:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._ports = {
            model.model_id: model.server_port or settings.llama_server_base_port + index
            for index, model in enumerate(settings.models)
        }
        self._lock = asyncio.Lock()
        self._process: asyncio.subprocess.Process | None = None
        self._log_task: asyncio.Task[None] | None = None
        self._active_model_id: str | None = None
        self._recent_logs: deque[str] = deque(maxlen=80)

    async def chat(
        self,
        request: ChatCompletionRequest,
        routed_model: RoutedModel,
    ) -> ChatCompletionResponse:
        await self._ensure_server(routed_model)

        payload = request.model_dump(exclude_none=True)
        payload["model"] = routed_model.model_id
        payload["stream"] = False

        port = self._ports[routed_model.model_id]
        url = f"http://{self._settings.llama_server_host}:{port}/v1/chat/completions"
        timeout = httpx.Timeout(self._settings.llama_server_request_timeout_seconds)

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"llama.cpp returned {exc.response.status_code}: {exc.response.text}",
            ) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"llama.cpp request failed: {exc}") from exc

        return ChatCompletionResponse.model_validate(response.json())

    async def close(self) -> None:
        async with self._lock:
            await self._stop_locked()

    async def _ensure_server(self, model: RoutedModel) -> None:
        async with self._lock:
            if self._active_model_id == model.model_id and self._process_is_running():
                return

            await self._stop_locked()
            await self._start_locked(model)

    async def _start_locked(self, model: RoutedModel) -> None:
        if model.path is None:
            raise HTTPException(
                status_code=500,
                detail=f"model path is not configured for llama.cpp model: {model.model_id}",
            )

        port = self._ports[model.model_id]
        command = self._build_command(model, port)
        self._recent_logs.clear()

        self._process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        self._active_model_id = model.model_id
        self._log_task = asyncio.create_task(self._collect_logs(self._process))

        await self._wait_until_ready(model.model_id, port)

    def _build_command(self, model: RoutedModel, port: int) -> list[str]:
        command = [
            self._settings.llama_server_binary,
            "-m",
            model.path or "",
            "--host",
            self._settings.llama_server_host,
            "--port",
            str(port),
            "--flash-attn",
            model.flash_attn,
            "--cache-type-k",
            model.cache_type_k,
            "--cache-type-v",
            model.cache_type_v,
        ]

        if model.ctx_size is not None:
            command.extend(["--ctx-size", str(model.ctx_size)])
        if model.gpu_layers is not None:
            command.extend(["--n-gpu-layers", str(model.gpu_layers)])

        command.extend(model.extra_args)
        return command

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

    async def _stop_locked(self) -> None:
        process = self._process
        self._process = None
        self._active_model_id = None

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


def build_llama_server_command_for_test(
    settings: Settings,
    model: RoutedModel,
    port: int,
) -> Sequence[str]:
    return LlamaCppServerBackend(settings)._build_command(model, port)
