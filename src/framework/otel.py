"""
framework/otel.py - OpenTelemetry setup (week 14, 14b): spans go to the local Phoenix and, optionally, to memory

    provider, memory = setup_tracing("week14")        # once per process
    ... run any LangChain / LangGraph code ...         # OpenInference instruments it automatically
    provider.force_flush(); memory.get_finished_spans()

The app only exports OTLP over HTTP; Phoenix (tools/phoenix, its own environment) receives and shows them.
OTLP_ENDPOINT is explicit on purpose: something else on this machine listens on the default gRPC port 4317.
"""

import os

from openinference.instrumentation.langchain import LangChainInstrumentor
from openinference.semconv.resource import ResourceAttributes
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

OTLP_ENDPOINT = os.environ.get(
    "PHOENIX_OTLP_ENDPOINT", "http://127.0.0.1:6006/v1/traces"
)
_state: dict = {}


def setup_tracing(project: str, *, export: bool = True, keep_in_memory: bool = True):
    """Returns (provider, memory exporter or None). Instruments LangChain once; later calls reuse the provider."""
    if "provider" in _state:
        return _state["provider"], _state["memory"]
    provider = TracerProvider(
        resource=Resource.create({ResourceAttributes.PROJECT_NAME: project})
    )
    memory = InMemorySpanExporter() if keep_in_memory else None
    if memory is not None:
        provider.add_span_processor(SimpleSpanProcessor(memory))
    if export:
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=OTLP_ENDPOINT, timeout=10))
        )
    trace.set_tracer_provider(provider)
    LangChainInstrumentor().instrument(tracer_provider=provider)
    _state.update(provider=provider, memory=memory)
    return provider, memory


def tracer(name: str = "ai-engineer-journey"):
    return trace.get_tracer(name)
