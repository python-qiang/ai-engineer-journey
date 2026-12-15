"""19e: a task run as OpenTelemetry spans, and a failure pinned to the step where it happened."""

import pytest
from codebase_intel.runtime import otel
from conftest import IMPACT_QUESTION
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

MEMORY = InMemorySpanExporter()


@pytest.fixture(scope="module", autouse=True)
def provider():
    p = TracerProvider()
    p.add_span_processor(SimpleSpanProcessor(MEMORY))
    trace.set_tracer_provider(p)
    return p


@pytest.fixture
def spans(monkeypatch):
    monkeypatch.setattr(otel, "configure", lambda: True)
    MEMORY.clear()
    return MEMORY


def by_trace(finished):
    traces = {}
    for s in finished:
        traces.setdefault(s.context.trace_id, []).append(s)
    return traces


def agent_trace(finished):
    """The task's own trace (FastAPI also traces the HTTP request that submitted it, as a separate trace)."""
    runs = [
        run
        for run in by_trace(finished).values()
        if any(s.name.startswith("invoke_agent") for s in run)
    ]
    assert len(runs) == 1, [[s.name for s in r] for r in runs]
    return runs[0]


def test_a_task_is_one_trace_with_model_and_tool_spans(env_factory, spans):
    env = env_factory(auth=False, model_delay=0.0)
    task = env.submit(question=IMPACT_QUESTION)
    assert env.wait(task)["status"] == "succeeded"
    run = agent_trace(spans.get_finished_spans())
    root = next(s for s in run if s.parent is None)
    assert root.name == "invoke_agent changewitness"
    assert root.attributes["task.id"] == task
    chats = [s for s in run if s.attributes.get("gen_ai.operation.name") == "chat"]
    tools = [
        s for s in run if s.attributes.get("gen_ai.operation.name") == "execute_tool"
    ]
    assert chats and tools
    assert all(s.parent.span_id == root.context.span_id for s in chats + tools)
    assert all("gen_ai.usage.input_tokens" in s.attributes for s in chats)
    assert {s.attributes["gen_ai.tool.name"] for s in tools} >= {"get_impact"}
    assert (
        "Client.send"
        in next(
            s for s in tools if s.attributes["gen_ai.tool.name"] == "get_impact"
        ).attributes["gen_ai.tool.call.arguments"]
    )


def test_a_failing_model_call_is_the_red_span(env_factory, spans, monkeypatch):
    from codebase_intel import testing

    env = env_factory(auth=False, model_delay=0.0)
    original = testing.scripted_agent

    def failing(*a, **k):
        return original(*a, **{**k, "error_at": 2})

    env.tasks.agent_factory = failing(env.comments, model_delay=0.0)
    task = env.submit(question=IMPACT_QUESTION)
    assert env.wait(task)["status"] == "failed"
    finished = agent_trace(spans.get_finished_spans())
    errors = [s for s in finished if s.status.status_code == StatusCode.ERROR]
    assert any(s.attributes.get("gen_ai.operation.name") == "chat" for s in errors), [
        (s.name, s.status) for s in finished
    ]
    root = next(s for s in finished if s.parent is None)
    assert root.status.status_code == StatusCode.ERROR
