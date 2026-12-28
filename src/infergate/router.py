"""Cascading complexity router, confidence escalation, and per-provider circuit breaker."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from infergate.models import ChatCompletionRequest, RoutingDecision, TierName, estimate_tokens

_COMPLEX_KEYWORDS_RE = re.compile(
    r"\b(architect|architecture|prove|proof|debug|diagnose|compare|trade-?offs?|"
    r"refactor|design|optimize|step-by-step|multi-step|security\s+audit|incident|"
    r"distributed|consensus|deadlock|race\s+condition|root\s+cause)\b",
    re.IGNORECASE,
)
_CODE_SIGNAL_RE = re.compile(
    r"(```|def\s+\w+|class\s+\w+|SELECT\s+.+\s+FROM|Traceback\s*\(|diff\s+--git|\{\s*\"[^\"]+\":)",
    re.IGNORECASE | re.DOTALL,
)
_HEDGE_MARKERS = (
    "i'm not sure",
    "i am not sure",
    "cannot reliably determine",
    "insufficient capability",
    "unable to determine with confidence",
)


def should_escalate(content: str) -> bool:
    """Return True when a fast-tier completion is empty or explicitly low-confidence."""
    stripped = content.strip()
    if not stripped:
        return True
    lower = stripped.lower()
    return any(marker in lower for marker in _HEDGE_MARKERS)


class ComplexityRouter:
    """Lightweight deterministic router selecting fast vs. frontier tiers."""

    def __init__(self, *, threshold: float = 0.45) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0.")
        self.threshold = threshold

    def route(self, request: ChatCompletionRequest) -> RoutingDecision:
        """Score request complexity in [0, 1] and select target tier."""
        joined = "\n".join(m.content for m in request.messages)
        tokens = estimate_tokens(joined)
        score = 0.0
        reasons: list[str] = []

        if tokens >= 220:
            score += 0.35
            reasons.append(f"long_prompt:{tokens}tok")
        elif tokens >= 90:
            score += 0.18
            reasons.append(f"medium_prompt:{tokens}tok")

        kw_hits = len(set(m.lower() for m in _COMPLEX_KEYWORDS_RE.findall(joined)))
        if kw_hits >= 2:
            score += 0.40
            reasons.append(f"reasoning_keywords:{kw_hits}")
        elif kw_hits == 1:
            score += 0.22
            reasons.append("reasoning_keyword:1")

        if _CODE_SIGNAL_RE.search(joined):
            score += 0.28
            reasons.append("code_or_trace")

        if len(request.messages) >= 5:
            score += 0.15
            reasons.append(f"multi_turn:{len(request.messages)}")

        if request.response_format and request.response_format.type == "json_schema":
            score += 0.20
            reasons.append("strict_json_schema")

        score = round(min(1.0, score), 3)
        tier: TierName = "frontier" if score >= self.threshold else "fast"
        return RoutingDecision(tier=tier, score=score, reasons=reasons)


@dataclass
class _BreakerState:
    failures: int = 0
    opened_at: float | None = None


class CircuitBreaker:
    """Per-provider closed -> open -> half_open circuit breaker."""

    def __init__(self, *, failure_threshold: int = 3, recovery_seconds: float = 30.0) -> None:
        if failure_threshold <= 0:
            raise ValueError("failure_threshold must be positive.")
        if recovery_seconds <= 0.0:
            raise ValueError("recovery_seconds must be positive.")
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self._states: dict[str, _BreakerState] = {}

    def _state_name(self, name: str, now: float) -> str:
        st = self._states.get(name)
        if st is None or st.opened_at is None:
            return "closed"
        if now - st.opened_at >= self.recovery_seconds:
            return "half_open"
        return "open"

    def allow_request(self, name: str, *, now: float | None = None) -> bool:
        """Return False while the provider circuit is open and recovery window has not elapsed."""
        ts = time.monotonic() if now is None else now
        return self._state_name(name, ts) != "open"

    def record_success(self, name: str) -> None:
        """Reset failure counters and close circuit on upstream success."""
        self._states[name] = _BreakerState(failures=0, opened_at=None)

    def record_failure(self, name: str, *, now: float | None = None) -> None:
        """Increment failure count and open circuit once threshold is reached."""
        ts = time.monotonic() if now is None else now
        st = self._states.setdefault(name, _BreakerState())
        st.failures += 1
        if st.failures >= self.failure_threshold or st.opened_at is not None:
            st.opened_at = ts

    def snapshot(self, *, now: float | None = None) -> dict[str, str]:
        """Return current state per known provider."""
        ts = time.monotonic() if now is None else now
        return {name: self._state_name(name, ts) for name in sorted(self._states)}
