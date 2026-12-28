"""FastAPI OpenAI-compatible AI gateway application."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse

from infergate.cache import SemanticCache
from infergate.embedder import Embedder, create_embedder
from infergate.guardrails import GuardrailsEngine, redact_text, validate_json_output
from infergate.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    GatewayConfig,
    ProviderTarget,
    RequestMetric,
    TierName,
)
from infergate.providers import OpenAICompatProvider, UpstreamError, UpstreamProvider
from infergate.router import CircuitBreaker, ComplexityRouter, should_escalate
from infergate.telemetry import TelemetryRecorder


def _build_cache_prompt(messages: list[ChatMessage]) -> str:
    return "\n".join(f"{m.role}: {m.content}" for m in messages)


def _select_candidates(
    config: GatewayConfig,
    breaker: CircuitBreaker,
    preferred_tier: TierName,
    explicit_model: str,
) -> list[ProviderTarget]:
    """Build ordered target list: preferred tier first, then fallback tier, healthy first."""
    if explicit_model != "auto":
        matching = [t for t in config.targets if t.model == explicit_model]
        ordered = matching or list(config.targets)
    else:
        other_tier: TierName = "frontier" if preferred_tier == "fast" else "fast"
        ordered = config.targets_for_tier(preferred_tier) + config.targets_for_tier(other_tier)

    healthy = [t for t in ordered if breaker.allow_request(t.name)]
    return healthy or ordered


def create_app(
    config: GatewayConfig | None = None,
    *,
    provider: UpstreamProvider | None = None,
    embedder: Embedder | None = None,
    cache_db: Path | str = ":memory:",
    trace_path: Path | str | None = None,
) -> FastAPI:
    """Create a configured FastAPI infergate application."""
    cfg = config or GatewayConfig()
    upstream: UpstreamProvider = provider or OpenAICompatProvider()
    emb: Embedder = embedder or create_embedder("fastembed")
    cache = SemanticCache(cache_db, similarity_threshold=cfg.cache_similarity_threshold)
    router = ComplexityRouter(threshold=cfg.complexity_threshold)
    breaker = CircuitBreaker(
        failure_threshold=cfg.circuit_failure_threshold,
        recovery_seconds=cfg.circuit_recovery_seconds,
    )
    guardrails = GuardrailsEngine(
        enable_pii_redaction=cfg.enable_pii_redaction,
        block_prompt_injection=cfg.block_prompt_injection,
        injection_threshold=cfg.injection_threshold,
    )
    telemetry = TelemetryRecorder(trace_path=trace_path)
    frontier_baseline = cfg.frontier_baseline_target()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        await upstream.aclose()
        cache.close()
        telemetry.shutdown()

    app = FastAPI(title="infergate", version="0.1.0", lifespan=lifespan)

    app.state.config = cfg
    app.state.cache = cache
    app.state.breaker = breaker
    app.state.telemetry = telemetry

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "circuit_breakers": breaker.snapshot(),
            "cache": cache.stats(),
        }

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        return telemetry.summary()

    @app.post("/v1/chat/completions")
    async def chat_completions(
        req: ChatCompletionRequest, response: Response
    ) -> Any:
        t0 = time.perf_counter()
        request_id = f"req-{uuid.uuid4().hex[:12]}"

        # 1. Ingress guardrails (prompt-injection block + PII/secret redaction).
        guard = guardrails.check_ingress(req.messages)
        pii_count = sum(guard.redactions.values())
        if not guard.allowed:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            telemetry.record(
                RequestMetric(
                    request_id=request_id,
                    status="blocked",
                    pii_redactions=pii_count,
                    latency_ms=latency_ms,
                )
            )
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "guardrail_blocked",
                        "message": guard.blocked_reason,
                        "rules": guard.matched_rules,
                        "injection_score": guard.injection_score,
                    }
                },
            )

        sanitized_req = req.model_copy(update={"messages": guard.sanitized_messages})
        cache_prompt = _build_cache_prompt(sanitized_req.messages)
        fmt_type = sanitized_req.response_format.type if sanitized_req.response_format else "text"
        scope_key = f"{sanitized_req.model}:{fmt_type}"

        # 2. Semantic cache lookup for low-temperature requests.
        can_cache = cfg.cache_enabled and sanitized_req.temperature <= cfg.cache_max_temperature
        if can_cache:
            cached = cache.lookup(cache_prompt, scope_key, emb)
            if cached is not None:
                cached_resp, sim = cached
                baseline_cost = frontier_baseline.estimate_cost(
                    cached_resp.usage.prompt_tokens, cached_resp.usage.completion_tokens
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                telemetry.record(
                    RequestMetric(
                        request_id=request_id,
                        status="completed",
                        model=cached_resp.model,
                        cache_hit=True,
                        cache_similarity=sim,
                        pii_redactions=pii_count,
                        prompt_tokens=cached_resp.usage.prompt_tokens,
                        completion_tokens=cached_resp.usage.completion_tokens,
                        cost_usd=0.0,
                        baseline_cost_usd=baseline_cost,
                        latency_ms=latency_ms,
                    )
                )
                response.headers["X-InferGate-Cache"] = "HIT"
                response.headers["X-InferGate-Cache-Similarity"] = f"{sim:.4f}"
                response.headers["X-InferGate-Cost-USD"] = "0.000000"
                return cached_resp

        # 3. Route request and try healthy upstream targets with circuit-breaker failover.
        decision = router.route(sanitized_req)
        candidates = _select_candidates(cfg, breaker, decision.tier, sanitized_req.model)
        used_target: ProviderTarget | None = None
        result: ChatCompletionResponse | None = None
        total_cost = 0.0
        total_prompt_tok = 0
        total_comp_tok = 0
        escalated = False
        fallback_used = False
        json_repaired = False
        last_error: str | None = None

        async def _call_target(
            target: ProviderTarget, call_req: ChatCompletionRequest
        ) -> ChatCompletionResponse:
            nonlocal total_cost, total_prompt_tok, total_comp_tok
            res = await upstream.complete(target, call_req)
            breaker.record_success(target.name)
            total_prompt_tok += res.usage.prompt_tokens
            total_comp_tok += res.usage.completion_tokens
            total_cost += target.estimate_cost(res.usage.prompt_tokens, res.usage.completion_tokens)
            return res

        for idx, target in enumerate(candidates):
            try:
                result = await _call_target(target, sanitized_req)
                used_target = target
                fallback_used = idx > 0 or (
                    sanitized_req.model == "auto" and target.tier != decision.tier
                )
                break
            except UpstreamError as exc:
                breaker.record_failure(target.name)
                last_error = str(exc)

        if result is None or used_target is None:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            telemetry.record(
                RequestMetric(
                    request_id=request_id,
                    status="error",
                    tier=decision.tier,
                    pii_redactions=pii_count,
                    latency_ms=latency_ms,
                )
            )
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "type": "upstream_unavailable",
                        "message": last_error or "All upstream providers failed.",
                    }
                },
            )

        # 4. JSON output validation + bounded repair retry.
        content = result.choices[0].message.content if result.choices else ""
        valid_json, normalized_content, json_err = validate_json_output(
            content, sanitized_req.response_format
        )
        retries = 0
        while not valid_json and retries < cfg.max_json_repair_retries:
            retries += 1
            repair_msgs = [
                *sanitized_req.messages,
                ChatMessage(
                    role="user",
                    content=(
                        f"Your previous reply failed JSON validation ({json_err}). "
                        "Return ONLY valid JSON matching the required format."
                    ),
                ),
            ]
            repair_req = sanitized_req.model_copy(update={"messages": repair_msgs})
            try:
                repaired = await _call_target(used_target, repair_req)
                repaired_text = repaired.choices[0].message.content if repaired.choices else ""
                valid_json, normalized_content, json_err = validate_json_output(
                    repaired_text, sanitized_req.response_format
                )
                if valid_json:
                    result = repaired
                    content = normalized_content
                    json_repaired = True
            except UpstreamError:
                breaker.record_failure(used_target.name)
                break

        if valid_json and result.choices:
            content = normalized_content

        # 5. Confidence / validation escalation from fast -> frontier.
        needs_escalation = (
            sanitized_req.model == "auto"
            and used_target.tier == "fast"
            and (should_escalate(content) or not valid_json)
        )
        if needs_escalation:
            frontier_targets = [
                t for t in cfg.targets_for_tier("frontier") if breaker.allow_request(t.name)
            ] or cfg.targets_for_tier("frontier")
            for f_target in frontier_targets:
                try:
                    esc_res = await _call_target(f_target, sanitized_req)
                    esc_content = esc_res.choices[0].message.content if esc_res.choices else ""
                    ok_json, norm_esc, _ = validate_json_output(
                        esc_content, sanitized_req.response_format
                    )
                    result = esc_res
                    used_target = f_target
                    content = norm_esc if ok_json else esc_content
                    escalated = True
                    break
                except UpstreamError:
                    breaker.record_failure(f_target.name)

        # 6. Egress PII scrubbing.
        if cfg.enable_pii_redaction and content:
            content, egress_counts = redact_text(content)
            pii_count += sum(egress_counts.values())
        if result.choices:
            result.choices[0].message.content = content

        # 7. Store in semantic cache, record telemetry & OpenTelemetry GenAI span.
        if can_cache and (sanitized_req.response_format is None or valid_json):
            cache.store(
                cache_prompt,
                scope_key,
                result,
                emb,
                ttl_seconds=cfg.cache_ttl_seconds,
            )

        baseline_cost = frontier_baseline.estimate_cost(total_prompt_tok, total_comp_tok)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        telemetry.record(
            RequestMetric(
                request_id=request_id,
                status="completed",
                tier=used_target.tier,
                provider=used_target.name,
                model=result.model,
                cache_hit=False,
                escalated=escalated,
                fallback_used=fallback_used,
                json_repaired=json_repaired,
                pii_redactions=pii_count,
                prompt_tokens=total_prompt_tok,
                completion_tokens=total_comp_tok,
                cost_usd=total_cost,
                baseline_cost_usd=baseline_cost,
                latency_ms=latency_ms,
            )
        )
        response.headers["X-InferGate-Tier"] = used_target.tier
        response.headers["X-InferGate-Provider"] = used_target.name
        response.headers["X-InferGate-Cache"] = "MISS"
        response.headers["X-InferGate-Escalated"] = "true" if escalated else "false"
        response.headers["X-InferGate-Fallback"] = "true" if fallback_used else "false"
        response.headers["X-InferGate-Cost-USD"] = f"{total_cost:.6f}"
        return result

    return app
