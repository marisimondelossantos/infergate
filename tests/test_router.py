from __future__ import annotations

from infergate.models import ChatCompletionRequest, ChatMessage
from infergate.router import CircuitBreaker, ComplexityRouter, should_escalate


def test_complexity_router_splits_fast_and_frontier() -> None:
    router = ComplexityRouter(threshold=0.45)

    simple = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="What does TLS stand for?")]
    )
    d_simple = router.route(simple)
    assert d_simple.tier == "fast"

    complex_req = ChatCompletionRequest(
        messages=[
            ChatMessage(
                role="user",
                content=(
                    "Architect and debug this deadlock trade-off:\n"
                    "```python\ndef run(): pass\n```"
                ),
            )
        ]
    )
    d_complex = router.route(complex_req)
    assert d_complex.tier == "frontier"
    assert d_complex.score >= 0.45


def test_should_escalate_detects_hedges_and_empty() -> None:
    assert should_escalate("") is True
    assert should_escalate("I'm not sure how to resolve this.") is True
    assert should_escalate("Port 443 is the default HTTPS port.") is False


def test_circuit_breaker_lifecycle() -> None:
    cb = CircuitBreaker(failure_threshold=2, recovery_seconds=30.0)
    assert cb.allow_request("p1", now=0.0) is True
    cb.record_failure("p1", now=1.0)
    assert cb.allow_request("p1", now=2.0) is True
    cb.record_failure("p1", now=3.0)
    assert cb.allow_request("p1", now=10.0) is False
    assert cb.snapshot(now=10.0)["p1"] == "open"
    assert cb.allow_request("p1", now=35.0) is True
    assert cb.snapshot(now=35.0)["p1"] == "half_open"
    cb.record_success("p1")
    assert cb.snapshot(now=36.0)["p1"] == "closed"
