"""Pydantic v2 OpenAI-compatible schemas, gateway config, and telemetry models."""

from __future__ import annotations

import re
import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

TierName = Literal["fast", "frontier"]
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def estimate_tokens(text: str) -> int:
    """Estimate token count without heavyweight tokenizer dependencies."""
    # shortcut: regex token estimate; swap to tiktoken for exact provider billing
    if not text:
        return 0
    return len(_TOKEN_RE.findall(text))


class ChatMessage(BaseModel):
    """OpenAI-compatible chat message."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ResponseFormat(BaseModel):
    """Optional structured output constraint (OpenAI response_format subset)."""

    type: Literal["text", "json_object", "json_schema"] = "text"
    json_schema: dict[str, Any] | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible /v1/chat/completions request payload."""

    model: str = "auto"
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    response_format: ResponseFormat | None = None
    user: str | None = None


class UsageStats(BaseModel):
    """Token usage summary returned in OpenAI-compatible responses."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatChoice(BaseModel):
    """Single completion choice."""

    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible /v1/chat/completions response payload."""

    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:16]}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatChoice]
    usage: UsageStats = Field(default_factory=UsageStats)


class ProviderTarget(BaseModel):
    """Upstream OpenAI-compatible model endpoint and unit pricing."""

    name: str
    tier: TierName
    model: str
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    input_cost_per_1m: float = Field(ge=0.0)
    output_cost_per_1m: float = Field(ge=0.0)
    timeout_seconds: float = Field(default=30.0, gt=0.0)

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Compute USD cost for a single call."""
        return (
            prompt_tokens * self.input_cost_per_1m
            + completion_tokens * self.output_cost_per_1m
        ) / 1_000_000.0


def default_targets() -> list[ProviderTarget]:
    """Default fast primary + frontier primary + frontier fallback targets."""
    return [
        ProviderTarget(
            name="fast-primary",
            tier="fast",
            model="gpt-4o-mini",
            base_url="https://api.openai.com/v1",
            api_key_env="OPENAI_API_KEY",
            input_cost_per_1m=0.15,
            output_cost_per_1m=0.60,
        ),
        ProviderTarget(
            name="frontier-primary",
            tier="frontier",
            model="gpt-4o",
            base_url="https://api.openai.com/v1",
            api_key_env="OPENAI_API_KEY",
            input_cost_per_1m=2.50,
            output_cost_per_1m=10.00,
        ),
        ProviderTarget(
            name="frontier-fallback",
            tier="frontier",
            model="gemini-2.5-pro",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key_env="GEMINI_API_KEY",
            input_cost_per_1m=2.50,
            output_cost_per_1m=10.00,
        ),
    ]


class GatewayConfig(BaseModel):
    """Runtime configuration for infergate."""

    targets: list[ProviderTarget] = Field(default_factory=default_targets)
    complexity_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    cache_enabled: bool = True
    cache_similarity_threshold: float = Field(default=0.90, ge=0.5, le=1.0)
    cache_ttl_seconds: float = Field(default=3600.0, gt=0.0)
    cache_max_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    enable_pii_redaction: bool = True
    block_prompt_injection: bool = True
    injection_threshold: float = Field(default=0.6, ge=0.1, le=1.0)
    circuit_failure_threshold: int = Field(default=3, ge=1)
    circuit_recovery_seconds: float = Field(default=30.0, gt=0.0)
    max_json_repair_retries: int = Field(default=1, ge=0, le=3)

    def targets_for_tier(self, tier: TierName) -> list[ProviderTarget]:
        """Return configured providers belonging to a tier in priority order."""
        return [t for t in self.targets if t.tier == tier]

    def frontier_baseline_target(self) -> ProviderTarget:
        """Return the primary frontier target used to compute baseline cost savings."""
        frontiers = self.targets_for_tier("frontier")
        return frontiers[0] if frontiers else self.targets[0]


class RoutingDecision(BaseModel):
    """Output of the prompt complexity router."""

    tier: TierName
    score: float = Field(ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)


class GuardrailResult(BaseModel):
    """Ingress guardrail evaluation output."""

    allowed: bool
    blocked_reason: str | None = None
    injection_score: float = Field(default=0.0, ge=0.0, le=1.0)
    matched_rules: list[str] = Field(default_factory=list)
    redactions: dict[str, int] = Field(default_factory=dict)
    sanitized_messages: list[ChatMessage]


class RequestMetric(BaseModel):
    """Per-request accounting record emitted to telemetry."""

    request_id: str
    status: Literal["completed", "blocked", "error"]
    tier: TierName | None = None
    provider: str | None = None
    model: str | None = None
    cache_hit: bool = False
    cache_similarity: float = 0.0
    escalated: bool = False
    fallback_used: bool = False
    json_repaired: bool = False
    pii_redactions: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0
    latency_ms: float = 0.0


class BenchmarkRow(BaseModel):
    """Single strategy row from the infergate workload benchmark."""

    strategy: str
    total_requests: int
    completed_pct: float
    cache_hit_pct: float
    fast_tier_pct: float
    blocked: int
    fallbacks: int
    escalations: int
    cost_per_1k_usd: float
    cost_saved_pct: float
    p50_ms: float
    p95_ms: float
