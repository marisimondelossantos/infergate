"""infergate: OpenAI-compatible AI gateway with routing, caching, guardrails, and OTel spans."""

__version__ = "0.1.0"

from infergate.app import create_app
from infergate.bench import run_benchmark
from infergate.cache import SemanticCache
from infergate.embedder import Embedder, FastEmbedder, HashEmbedder, create_embedder
from infergate.guardrails import GuardrailsEngine
from infergate.models import GatewayConfig, ProviderTarget
from infergate.providers import MockProvider, OpenAICompatProvider, UpstreamError
from infergate.router import CircuitBreaker, ComplexityRouter
from infergate.telemetry import TelemetryRecorder

__all__ = [
    "CircuitBreaker",
    "ComplexityRouter",
    "Embedder",
    "FastEmbedder",
    "GatewayConfig",
    "GuardrailsEngine",
    "HashEmbedder",
    "MockProvider",
    "OpenAICompatProvider",
    "ProviderTarget",
    "SemanticCache",
    "TelemetryRecorder",
    "UpstreamError",
    "__version__",
    "create_app",
    "create_embedder",
    "run_benchmark",
]
