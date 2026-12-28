from __future__ import annotations

from infergate.cache import SemanticCache
from infergate.embedder import HashEmbedder
from infergate.models import ChatChoice, ChatCompletionResponse, ChatMessage


def _resp(text: str) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        model="gpt-4o-mini",
        choices=[ChatChoice(message=ChatMessage(role="assistant", content=text))],
    )


def test_exact_semantic_scope_and_ttl() -> None:
    emb = HashEmbedder()
    with SemanticCache(":memory:", similarity_threshold=0.80) as cache:
        cache.store(
            "What is the default port for HTTPS traffic?",
            "auto:text",
            _resp("443"),
            emb,
            ttl_seconds=60.0,
            now=100.0,
        )

        # Exact normalized hit
        hit = cache.lookup(
            "  what is the default port for https traffic? ",
            "auto:text",
            emb,
            now=110.0,
        )
        assert hit is not None
        assert hit[0].choices[0].message.content == "443"
        assert hit[1] == 1.0

        # Near-duplicate semantic hit
        sem = cache.lookup(
            "default port for HTTPS traffic",
            "auto:text",
            emb,
            now=110.0,
        )
        assert sem is not None
        assert sem[1] >= 0.80

        # Different scope key must miss
        q = "What is the default port for HTTPS traffic?"
        assert cache.lookup(q, "auto:json_object", emb, now=110.0) is None

        # Expired entry must miss and prune
        assert cache.lookup(q, "auto:text", emb, now=200.0) is None
        assert cache.stats(now=200.0)["entries"] == 0
