"""
framework/tracing.py - a hand-written tracer (week 14, 14a): LangChain callbacks -> a tree of spans -> JSONL

Every runnable LangChain / LangGraph runs (the graph, each node, each chat model call, each tool) fires
start / end / error callbacks with its own run_id and its parent's run_id. That is all a trace is:
spans with an id, a parent, a start and end time, inputs, outputs, and for model calls the token usage.
14b replaces this with OpenTelemetry; this file exists to see what those tools record.
"""

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

MAX_CHARS = 2000


def _short(value: Any, limit: int = MAX_CHARS) -> Any:
    """JSON-safe and bounded: messages and tool results can be tens of KB."""
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = str(value)
    return text if len(text) <= limit else text[:limit] + f"... ({len(text)} chars)"


@dataclass
class Span:
    id: str
    parent: str | None
    kind: str  # chain | llm | tool | retriever
    name: str
    start: float
    end: float | None = None
    inputs: Any = None
    outputs: Any = None
    error: str | None = None
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    node: str | None = (
        None  # the LangGraph node this span runs in (from callback metadata)
    )
    attrs: dict = field(default_factory=dict)

    @property
    def seconds(self) -> float:
        return (self.end or time.time()) - self.start


class SpanTracer(BaseCallbackHandler):
    """Collects spans for every run below the one it is attached to (config={"callbacks": [tracer]})."""

    def __init__(self, max_chars: int = MAX_CHARS):
        """max_chars bounds each stored input / output; 14c raises it so keyword searches see whole tool results."""
        self.max_chars = max_chars
        self.spans: dict[str, Span] = {}
        self._lock = (
            threading.Lock()
        )  # tools run in a thread pool, their callbacks arrive concurrently

    # ---- start ----
    def _start(self, run_id, parent_run_id, kind, name, inputs, metadata, **attrs):
        span = Span(
            id=str(run_id),
            parent=str(parent_run_id) if parent_run_id else None,
            kind=kind,
            name=name,
            start=time.time(),
            inputs=_short(inputs, self.max_chars),
            node=(metadata or {}).get("langgraph_node"),
            attrs=attrs,
        )
        with self._lock:
            self.spans[span.id] = span

    def on_chain_start(
        self,
        serialized,
        inputs,
        *,
        run_id,
        parent_run_id=None,
        metadata=None,
        name=None,
        **kw,
    ):
        self._start(
            run_id,
            parent_run_id,
            "chain",
            name or (serialized or {}).get("name", "chain"),
            inputs,
            metadata,
        )

    def on_chat_model_start(
        self,
        serialized,
        messages,
        *,
        run_id,
        parent_run_id=None,
        metadata=None,
        name=None,
        **kw,
    ):
        model = (kw.get("invocation_params") or {}).get("model") or (
            metadata or {}
        ).get("ls_model_name")
        self._start(
            run_id,
            parent_run_id,
            "llm",
            name or "chat_model",
            [[m.type for m in b] for b in messages],
            metadata,
        )
        self.spans[str(run_id)].model = model
        self.spans[str(run_id)].attrs["messages"] = sum(len(b) for b in messages)

    def on_tool_start(
        self,
        serialized,
        input_str,
        *,
        run_id,
        parent_run_id=None,
        metadata=None,
        name=None,
        inputs=None,
        **kw,
    ):
        self._start(
            run_id,
            parent_run_id,
            "tool",
            name or (serialized or {}).get("name", "tool"),
            inputs or input_str,
            metadata,
        )

    def on_retriever_start(
        self,
        serialized,
        query,
        *,
        run_id,
        parent_run_id=None,
        metadata=None,
        name=None,
        **kw,
    ):
        self._start(
            run_id, parent_run_id, "retriever", name or "retriever", query, metadata
        )

    # ---- end ----
    def _end(self, run_id, outputs=None, error=None):
        with self._lock:
            span = self.spans.get(str(run_id))
            if span is None:
                return
            span.end = time.time()
            if outputs is not None:
                span.outputs = _short(outputs, self.max_chars)
            if error is not None:
                span.error = f"{type(error).__name__}: {str(error)[:300]}"

    def on_chain_end(self, outputs, *, run_id, **kw):
        self._end(run_id, outputs)

    def on_tool_end(self, output, *, run_id, **kw):
        self._end(run_id, getattr(output, "content", output))

    def on_retriever_end(self, documents, *, run_id, **kw):
        self._end(run_id, [getattr(d, "page_content", str(d))[:300] for d in documents])

    def on_llm_end(self, response, *, run_id, **kw):
        span = self.spans.get(str(run_id))
        message = None
        for gens in response.generations:
            for g in gens:
                message = getattr(g, "message", None)
        if span is not None and message is not None:
            usage = message.usage_metadata or {}
            # a cache hit returns the stored message with its original usage plus total_cost=0 (langchain_core)
            span.attrs["cache_hit"] = usage.get("total_cost") == 0
            span.input_tokens = usage.get("input_tokens", 0)
            span.output_tokens = usage.get("output_tokens", 0)
            span.model = span.model or (message.response_metadata or {}).get(
                "model_name"
            )
            # names and arguments: a structured-output call (13e's Plan) is only visible through its arguments (14c)
            calls = [
                {"name": c["name"], "args": c["args"]}
                for c in getattr(message, "tool_calls", [])
            ]
            self._end(
                run_id,
                {
                    "content": str(message.content)[: self.max_chars],
                    "tool_calls": calls,
                },
            )
        else:
            self._end(run_id, None)

    def on_chain_error(self, error, *, run_id, **kw):
        self._end(run_id, error=error)

    def on_tool_error(self, error, *, run_id, **kw):
        self._end(run_id, error=error)

    def on_llm_error(self, error, *, run_id, **kw):
        self._end(run_id, error=error)

    def on_retriever_error(self, error, *, run_id, **kw):
        self._end(run_id, error=error)

    # ---- views ----
    def roots(self) -> list[Span]:
        return sorted(
            (s for s in self.spans.values() if s.parent not in self.spans),
            key=lambda s: s.start,
        )

    def children(self, span_id: str) -> list[Span]:
        return sorted(
            (s for s in self.spans.values() if s.parent == span_id),
            key=lambda s: s.start,
        )

    def path(self, span: Span) -> list[str]:
        """Ancestor names from the root down, skipping the graph wrappers ("LangGraph"); for attributing a model call
        to the outer node or sub-agent it ran in (the callback metadata only knows the innermost node)."""
        names, current = [], self.spans.get(span.parent) if span.parent else None
        while current is not None:
            if current.name != "LangGraph":
                names.append(current.name)
            current = self.spans.get(current.parent) if current.parent else None
        return names[::-1]

    def tree(self, max_depth: int = 99) -> list[str]:
        lines = []

        def walk(span, depth):
            if depth > max_depth:
                return
            tok = (
                f" tok={span.input_tokens}+{span.output_tokens}"
                if span.kind == "llm"
                else ""
            )
            err = f" ERROR {span.error}" if span.error else ""
            lines.append(
                f"{'  ' * depth}{span.kind}:{span.name} {span.seconds:.2f}s{tok}{err}"
            )
            for child in self.children(span.id):
                walk(child, depth + 1)

        for root in self.roots():
            walk(root, 0)
        return lines

    def save(self, path: Path, **run_attrs) -> None:
        """One JSON object per span, plus run-level attributes (task id, design, model) on every line."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            for span in self.spans.values():
                # run attributes win: Span has its own `model` (None on chain / tool spans), which used to
                # overwrite the run's model; the span's own model is kept as span_model (14d)
                row = {**asdict(span), "span_model": span.model, **run_attrs}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_spans(path: Path, **match) -> list[dict]:
    """Spans from a JSONL file whose run attributes match (e.g. task="h04", design="react")."""
    if not path.exists():
        return []
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    return [r for r in rows if all(r.get(k) == v for k, v in match.items())]
