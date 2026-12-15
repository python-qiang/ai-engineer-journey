"""
otel.py - OpenTelemetry traces of agent runs (19e), off unless an OTLP endpoint is configured

    OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://phoenix:6006/v1/traces     (or OTEL_EXPORTER_OTLP_ENDPOINT=http://host:4318)

One trace per task run: an `invoke_agent` span, a `chat <model>` span per model call (tokens, model, finish) and an
`execute_tool <name>` span per tool call (arguments, error). Attribute names follow the OpenTelemetry GenAI semantic
conventions, so any OTLP backend (Phoenix, Jaeger, Grafana Tempo, LangSmith's OTLP endpoint) can show them.
Written as a LangChain callback next to the task event log (week 14 14b showed both see the same calls); no
instrumentation package is needed. Tool arguments are recorded, tool results are not (they can hold source code).
"""

import json
import os
import threading

from langchain_core.callbacks import BaseCallbackHandler
from opentelemetry import context, trace
from opentelemetry.trace import Status, StatusCode

_lock = threading.Lock()
_provider = None


def configure() -> bool:
    """Installs an OTLP/HTTP exporter once if an endpoint is set; returns whether tracing is on."""
    global _provider
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or os.environ.get(
        "OTEL_EXPORTER_OTLP_ENDPOINT"
    )
    if not endpoint:
        return False
    with _lock:
        if _provider is None:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            _provider = TracerProvider(
                resource=Resource.create(
                    {
                        "service.name": os.environ.get(
                            "OTEL_SERVICE_NAME", "changewitness-api"
                        )
                    }
                )
            )
            # the exporter reads the OTEL_EXPORTER_OTLP_* variables itself (endpoint, headers, timeout)
            _provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
            trace.set_tracer_provider(_provider)
    return True


def flush() -> None:
    if _provider is not None:
        _provider.force_flush()


class AgentSpans(BaseCallbackHandler):
    """Turns one task run's callbacks into spans. Runs in the model / tool threads, so the parent is looked up by
    LangChain's parent_run_id instead of the thread's current context."""

    def __init__(self, task_id: str, repo_id: str | None = None):
        self.tracer = trace.get_tracer("changewitness")
        self.task_id, self.repo_id = task_id, repo_id
        self.spans: dict = {}  # run_id -> span that owns it (chains map to their nearest ancestor span)
        self.lock = threading.Lock()

    def _parent(self, parent_run_id):
        with self.lock:
            span = self.spans.get(parent_run_id)
        return trace.set_span_in_context(span) if span else context.Context()

    def _start(self, run_id, parent_run_id, name: str, attributes: dict):
        span = self.tracer.start_span(
            name, context=self._parent(parent_run_id), attributes=attributes
        )
        with self.lock:
            self.spans[run_id] = span
        return span

    def _end(self, run_id, error: BaseException | None = None, own=True):
        with self.lock:
            span = self.spans.pop(run_id, None) if own else None
        if span is None:
            return
        if error is not None:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, type(error).__name__))
        span.end()

    # ---- the graph: the root chain is the agent run; inner chains only pass their parent on
    def on_chain_start(
        self, serialized, inputs, *, run_id, parent_run_id=None, **kwargs
    ):
        if parent_run_id is None:
            self._start(
                run_id,
                None,
                "invoke_agent changewitness",
                {
                    "gen_ai.operation.name": "invoke_agent",
                    "gen_ai.agent.name": "changewitness",
                    "task.id": self.task_id,
                    "repo.id": self.repo_id or "",
                },
            )
        else:
            with self.lock:
                owner = self.spans.get(parent_run_id)
                if owner is not None:
                    self.spans[run_id] = owner

    def on_chain_end(self, outputs, *, run_id, parent_run_id=None, **kwargs):
        if parent_run_id is None:
            self._end(run_id)
        else:
            with self.lock:
                self.spans.pop(run_id, None)

    def on_chain_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        if parent_run_id is None:
            self._end(run_id, error)
        else:
            self.on_chain_end(None, run_id=run_id, parent_run_id=parent_run_id)

    # ---- model calls
    def on_chat_model_start(
        self, serialized, messages, *, run_id, parent_run_id=None, **kwargs
    ):
        params = kwargs.get("invocation_params") or {}
        model = params.get("model") or params.get("model_name") or "unknown"
        node = (kwargs.get("metadata") or {}).get("langgraph_node", "")
        self._start(
            run_id,
            parent_run_id,
            f"chat {model}",
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": model,
                # "model" / "finalize" for the agent, "tools" for the reranker inside search_docs
                "langgraph.node": node,
            },
        )

    def on_llm_end(self, response, *, run_id, **kwargs):
        with self.lock:
            span = self.spans.get(run_id)
        if span is not None:
            message = response.generations[0][0].message
            usage = getattr(message, "usage_metadata", None) or {}
            span.set_attribute(
                "gen_ai.usage.input_tokens", usage.get("input_tokens", 0)
            )
            span.set_attribute(
                "gen_ai.usage.output_tokens", usage.get("output_tokens", 0)
            )
            cached = (usage.get("input_token_details") or {}).get("cache_read", 0)
            span.set_attribute("gen_ai.usage.cache_read.input_tokens", cached)
            calls = [c["name"] for c in getattr(message, "tool_calls", [])]
            if calls:
                span.set_attribute("gen_ai.response.tool_calls", calls)
        self._end(run_id)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error)

    # ---- tool calls
    def on_tool_start(
        self, serialized, input_str, *, run_id, parent_run_id=None, **kwargs
    ):
        name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        args = kwargs.get("inputs")
        self._start(
            run_id,
            parent_run_id,
            f"execute_tool {name}",
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": name,
                "gen_ai.tool.call.arguments": json.dumps(args, ensure_ascii=False)[
                    :2000
                ]
                if args is not None
                else str(input_str)[:2000],
            },
        )

    def on_tool_end(self, output, *, run_id, **kwargs):
        with self.lock:
            span = self.spans.get(run_id)
        text = getattr(output, "content", output)
        # business errors come back as a normal result ({"ok": false, ...}), not as an exception
        if (
            span is not None
            and isinstance(text, str)
            and text.startswith('{"ok": false')
        ):
            span.set_status(Status(StatusCode.ERROR, "tool returned an error"))
            span.set_attribute("error.type", "business_error")
        self._end(run_id)

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error)
