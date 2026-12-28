# infergate

[![CI](https://github.com/marisimondelossantos/infergate/actions/workflows/ci.yml/badge.svg)](https://github.com/marisimondelossantos/infergate/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

OpenAI-compatible AI gateway with cascading cost routing, semantic caching, PII/prompt-injection guardrails, circuit-breaker failover, JSON output repair, and OpenTelemetry GenAI (`gen_ai.*`) spans.

## Architecture

```text
POST /v1/chat/completions
        │
        ├─► 1. GuardrailsEngine  ──► Block prompt injection (HTTP 400) + scrub PII/secrets
        ├─► 2. SemanticCache     ──► SHA-256 exact fast path -> cosine similarity lookup (HIT = $0)
        ├─► 3. ComplexityRouter  ──► Route routine -> fast tier, complex -> frontier tier
        ├─► 4. CircuitBreaker    ──► Skip open providers, auto-failover across upstream targets
        ├─► 5. JSON Repair + Esc ──► Repair malformed JSON + escalate low-confidence fast replies
        ├─► 6. Egress Redaction  ──► Scrub PII/secrets from output before returning or caching
        └─► 7. Telemetry/OTel    ──► Record metrics + emit gen_ai.* span to JSONL (no collector)
```

## Quickstart

Requires Python `3.12+` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ruff check src tests
uv run mypy src
uv run pytest -v
uv run infergate --embedder fastembed bench
```

### Run the Gateway

```bash
# Zero-key local demo mode
uv run infergate --embedder hash serve --mock --host 127.0.0.1 --port 8080

# Live OpenAI-compatible mode (reads OPENAI_API_KEY / GEMINI_API_KEY from env)
uv run infergate serve --host 0.0.0.0 --port 8080
```

Endpoints:
- `POST /v1/chat/completions` — OpenAI-compatible completions returning `X-InferGate-Tier`, `X-InferGate-Provider`, `X-InferGate-Cache`, `X-InferGate-Escalated`, `X-InferGate-Fallback`, and `X-InferGate-Cost-USD` headers.
- `GET /health` — circuit-breaker states (`closed` / `open` / `half_open`) and active cache count.
- `GET /metrics` — completed/blocked counts, cache hit rate, tier split, escalations, fallbacks, PII redactions, USD cost saved %, and `p50`/`p95`/`p99` latency.

### Docker

```bash
docker build -t infergate:local .
docker run --rm -p 8080:8080 -e OPENAI_API_KEY=$OPENAI_API_KEY infergate:local
```

### OpenTelemetry GenAI (`gen_ai.*`) Span Output

Every request emits a standard OpenTelemetry span to `.infergate/traces.jsonl` (zero collector daemon required):

```json
{
  "name": "gen_ai.chat.completion",
  "trace_id": "…",
  "span_id": "…",
  "attributes": {
    "gen_ai.system": "fast-primary",
    "gen_ai.request.model": "gpt-4o-mini",
    "gen_ai.usage.input_tokens": 14,
    "gen_ai.usage.output_tokens": 18,
    "infergate.tier": "fast",
    "infergate.cache": "MISS",
    "infergate.cost_usd": 0.0000129
  }
}
```

## Benchmarks

Measured locally on Windows / Python `3.12.16` (CPU only) over the built-in 60-request mixed workload (20 routine, 16 exact/paraphrased repeats, 12 complex architecture/debug prompts, 6 prompt-injection attacks, and 6 unseen complex requests during a simulated `frontier-primary` HTTP 503 outage) using deterministic `MockProvider` latencies (`fast=1 ms`, `frontier=3 ms`) and OpenAI-tier pricing. *Note: synthetic latency/pricing smoke benchmark — real savings depend on workload repetition, prompt complexity, and live provider latency.*

### ONNX `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim CPU)

| Strategy | Completed % | Cache Hit % | Fast % | Blocked | Fallbacks | Cost $/1K | Saved % | p50 ms | p95 ms |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `all_frontier_direct` | 100.0% | 0.0% | 0.0% | 0 | 3 | $0.2392 | 0.0% | 13.52 | 14.50 |
| `infergate_full` | 100.0% | 66.7% | 25.9% | 6 | 2 | $0.0302 | 86.9% | 0.42 | 101.00 |

### Offline Deterministic `HashEmbedder` (CI baseline, zero model download)

| Strategy | Completed % | Cache Hit % | Fast % | Blocked | Fallbacks | Cost $/1K | Saved % | p50 ms | p95 ms |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `all_frontier_direct` | 100.0% | 0.0% | 0.0% | 0 | 3 | $0.2392 | 0.0% | 13.73 | 14.44 |
| `infergate_full` | 100.0% | 64.8% | 27.8% | 6 | 2 | $0.0304 | 86.9% | 0.51 | 13.88 |

**Key takeaway:** `infergate_full` blocked **6/6** prompt-injection attempts, completed **100%** of legitimate requests through the simulated primary outage via circuit-breaker failover, cut `p50` latency to `<0.6 ms` via caching, and cut simulated spend by **86.9%** (`$0.2392 → $0.0302` per 1K requests). ONNX `fastembed` improves semantic hit rate (`66.7%` vs. `64.8%`), while cold CPU embedding inference raises `p95` tail latency (`101.00 ms` vs. `13.88 ms`).

## Trade-offs & Scaling Limits

- **Semantic cache scan:** Performs a linear scan over active SQLite cache rows (fine up to ~10K entries per scope); swap to Redis Vector Search / HNSW for high-QPS multi-replica gateways.
- **Injection rules:** Uses deterministic regex scoring for fast zero-API defense; layer an ML classifier (e.g., DeBERTa prompt-guard) when facing heavily obfuscated adversarial inputs.
- **Token estimator:** Uses regex token estimation (`models.estimate_tokens`) for mock/fallback accounting; live upstream responses use provider-reported `usage`.
- **Docker check:** `Dockerfile` is included, though `docker build` was not run during initial verification because the local Docker daemon was stopped.

## License

MIT — see [LICENSE](LICENSE).
