"""Upstream OpenAI-compatible HTTP client and deterministic MockProvider."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Protocol

import httpx

from infergate.models import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ProviderTarget,
    UsageStats,
    estimate_tokens,
)


class UpstreamError(Exception):
    """Error raised when an upstream provider fails or returns non-2xx."""

    def __init__(
        self, message: str, *, provider_name: str, status_code: int | None = None
    ) -> None:
        super().__init__(message)
        self.provider_name = provider_name
        self.status_code = status_code


class UpstreamProvider(Protocol):
    """Protocol implemented by live HTTP and mock upstream providers."""

    async def complete(
        self, target: ProviderTarget, request: ChatCompletionRequest
    ) -> ChatCompletionResponse: ...

    async def aclose(self) -> None: ...


class OpenAICompatProvider:
    """Async httpx client for OpenAI-compatible /chat/completions endpoints."""

    def __init__(self, *, client: httpx.AsyncClient | None = None) -> None:
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient()

    async def complete(
        self, target: ProviderTarget, request: ChatCompletionRequest
    ) -> ChatCompletionResponse:
        api_key = os.getenv(target.api_key_env, "")
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "model": target.model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.response_format is not None:
            payload["response_format"] = request.response_format.model_dump(exclude_none=True)

        url = f"{target.base_url.rstrip('/')}/chat/completions"
        try:
            resp = await self._client.post(
                url,
                json=payload,
                headers=headers,
                timeout=target.timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise UpstreamError(str(exc), provider_name=target.name) from exc

        if resp.status_code >= 400:
            raise UpstreamError(
                f"Upstream {target.name} returned HTTP {resp.status_code}",
                provider_name=target.name,
                status_code=resp.status_code,
            )
        return ChatCompletionResponse.model_validate(resp.json())

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class MockProvider:
    """Deterministic async provider for offline CI, tests, and workload benchmarks."""

    def __init__(
        self,
        *,
        fast_latency_ms: float = 0.0,
        frontier_latency_ms: float = 0.0,
        fail_providers: set[str] | None = None,
        hedge_on_marker: str | None = "[hedge]",
        malformed_json_once: bool = False,
    ) -> None:
        self.fast_latency_ms = fast_latency_ms
        self.frontier_latency_ms = frontier_latency_ms
        self.fail_providers: set[str] = set(fail_providers or ())
        self.hedge_on_marker = hedge_on_marker
        self.malformed_json_once = malformed_json_once
        self._did_malform = False
        self.calls: list[tuple[str, str, list[ChatMessage]]] = []

    async def complete(
        self, target: ProviderTarget, request: ChatCompletionRequest
    ) -> ChatCompletionResponse:
        self.calls.append((target.name, target.model, list(request.messages)))

        if target.name in self.fail_providers:
            raise UpstreamError(
                f"Simulated 503 outage on {target.name}",
                provider_name=target.name,
                status_code=503,
            )

        delay_ms = self.fast_latency_ms if target.tier == "fast" else self.frontier_latency_ms
        if delay_ms > 0.0:
            await asyncio.sleep(delay_ms / 1000.0)

        last_user = next(
            (m.content for m in reversed(request.messages) if m.role == "user"),
            request.messages[-1].content,
        )
        prompt_tokens = sum(estimate_tokens(m.content) for m in request.messages)

        if target.tier == "fast" and self.hedge_on_marker and self.hedge_on_marker in last_user:
            text = "I'm not sure how to answer this reliably; insufficient capability."
        elif request.response_format and request.response_format.type in {
            "json_object",
            "json_schema",
        }:
            if self.malformed_json_once and not self._did_malform:
                self._did_malform = True
                text = "{not valid json"
            else:
                text = json.dumps(
                    {
                        "summary": f"Processed by {target.model}",
                        "status": "ok",
                        "model": target.model,
                    }
                )
        else:
            snippet = " ".join(last_user.split())[:100]
            text = f"[{target.model}] Answered: {snippet}"

        completion_tokens = max(12, estimate_tokens(text))
        return ChatCompletionResponse(
            model=target.model,
            choices=[ChatChoice(message=ChatMessage(role="assistant", content=text))],
            usage=UsageStats(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )

    async def aclose(self) -> None:
        return None
