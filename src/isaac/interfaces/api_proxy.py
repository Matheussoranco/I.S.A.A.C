from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from isaac.agents.agent_loop import AgentRunResult, build_default_agent
from isaac.security.api_auth import validate_api_key
from isaac.security.egress import activate_runtime_egress_guard


@contextlib.asynccontextmanager
async def _lifespan(_app: FastAPI):
    activate_runtime_egress_guard()
    yield


app = FastAPI(title="I.S.A.A.C. OpenAI-Compatible API", lifespan=_lifespan)


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[dict]
    stream: bool | None = False
    temperature: float | None = 0.7
    max_tokens: int | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[dict]
    usage: dict[str, Any]


class ModelResponse(BaseModel):
    object: str = "list"
    data: list[dict]


class EmbeddingRequest(BaseModel):
    model: str
    input: Any  # str or List[str]


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif isinstance(part.get("content"), str):
                    parts.append(part["content"])
        return "\n".join(parts)
    return ""


def openai_messages_to_task(messages: list[dict]) -> tuple[str, str]:
    """Convert OpenAI messages to ``(task, context)``."""
    user_messages: list[str] = []
    context_lines: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", ""))
        text = _content_text(message.get("content")).strip()
        if not text:
            continue
        if role == "user":
            user_messages.append(text)
        elif role in {"system", "assistant"}:
            context_lines.append(f"{role.capitalize()}: {text}")

    if not user_messages:
        return "No task provided.", "\n".join(context_lines)

    task = user_messages[-1]
    context_lines.extend(f"User: {text}" for text in user_messages[:-1])
    return task, "\n".join(context_lines)


def _finish_reason(reason: str) -> str:
    if reason in {"max_iterations", "budget_exhausted", "output_limit"}:
        return "length"
    return "stop"


def _extract_provider_usage(result: AgentRunResult) -> dict[str, Any]:
    """Return provider-reported token usage when present, else honest nulls."""
    prompt_tokens = getattr(result, "prompt_tokens", None)
    completion_tokens = getattr(result, "completion_tokens", None)
    if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int):
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "usage_source": "provider",
        }

    total_in = 0
    total_out = 0
    found = False
    for msg in getattr(result, "messages", []) or []:
        usage = getattr(msg, "usage_metadata", None)
        if isinstance(usage, dict) and ("input_tokens" in usage or "output_tokens" in usage):
            total_in += int(usage.get("input_tokens") or 0)
            total_out += int(usage.get("output_tokens") or 0)
            found = True
            continue
        meta = getattr(msg, "response_metadata", None)
        if isinstance(meta, dict):
            token_usage = meta.get("token_usage")
            if isinstance(token_usage, dict) and (
                "prompt_tokens" in token_usage or "completion_tokens" in token_usage
            ):
                total_in += int(token_usage.get("prompt_tokens") or 0)
                total_out += int(token_usage.get("completion_tokens") or 0)
                found = True
    if found:
        return {
            "prompt_tokens": total_in,
            "completion_tokens": total_out,
            "total_tokens": total_in + total_out,
            "usage_source": "provider",
        }
    return {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "usage_source": "unavailable",
    }


def _build_proxy_agent(on_event: Any = None) -> Any:
    if on_event is not None:
        try:
            return build_default_agent(on_event=on_event)
        except TypeError:
            pass
    return build_default_agent()


@app.get("/v1/models", dependencies=[Depends(validate_api_key)])
async def list_models():
    return ModelResponse(data=[{"id": "isaac-strong", "object": "model", "owned_by": "isaac"}])


@app.post("/v1/embeddings", dependencies=[Depends(validate_api_key)])
async def create_embedding(request: EmbeddingRequest):
    raise HTTPException(status_code=501, detail="Embeddings not implemented in this proxy.")


@app.post("/v1/chat/completions", dependencies=[Depends(validate_api_key)])
async def create_chat_completion(request: ChatCompletionRequest):
    activate_runtime_egress_guard()
    task, context = openai_messages_to_task(request.messages)

    if request.stream:
        return StreamingResponse(
            stream_isaac_response(task, context, request.model),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    agent = _build_proxy_agent()
    result: AgentRunResult = await agent.arun(task, context=context)

    return ChatCompletionResponse(
        id=f"chatcmpl-{result.run_id}",
        created=int(time.time()),
        model=request.model,
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.output},
                "finish_reason": _finish_reason(result.stopped_reason),
            }
        ],
        usage=_extract_provider_usage(result),
    )


async def stream_isaac_response(
    task: str, context: str, model_name: str
) -> AsyncGenerator[str, None]:
    """Stream agent output as OpenAI-compatible SSE chunks.

    Forwards live ``stream_chunk`` / ``token`` events emitted by the agent loop
    as they arrive. If the underlying agent completes without emitting
    incremental text chunks, the final response is emitted upon completion.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    def on_event(kind: str, data: dict[str, Any]) -> None:
        if kind in {"stream_chunk", "token"}:
            text = str(data.get("text") or data.get("chunk") or "")
            if text:
                try:
                    same_loop = asyncio.get_running_loop() is loop
                except RuntimeError:
                    same_loop = False
                if same_loop:
                    queue.put_nowait(("delta", text))
                else:
                    loop.call_soon_threadsafe(queue.put_nowait, ("delta", text))

    agent = _build_proxy_agent(on_event=on_event)
    created = int(time.time())
    chunk_id = f"chatcmpl-{int(time.time() * 1000)}"

    def format_chunk(delta: dict[str, Any], finish: str | None = None) -> str:
        payload = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return f"data: {json.dumps(payload)}\n\n"

    async def _runner() -> None:
        try:
            res = await agent.arun(task, context=context)
            await asyncio.sleep(0)
            await queue.put(("done", res))
        except Exception as exc:
            await queue.put(("error", exc))

    runner_task = asyncio.create_task(_runner())
    emitted_text = False
    yield format_chunk({"role": "assistant"})

    try:
        while True:
            kind, payload = await queue.get()
            if kind == "delta":
                emitted_text = True
                yield format_chunk({"content": payload})
            elif kind == "done":
                result: AgentRunResult = payload
                chunk_id = f"chatcmpl-{result.run_id}"
                if not emitted_text and result.output:
                    yield format_chunk({"content": result.output})
                yield format_chunk({}, _finish_reason(result.stopped_reason))
                yield "data: [DONE]\n\n"
                break
            elif kind == "error":
                raise payload
    finally:
        if not runner_task.done():
            runner_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await runner_task
