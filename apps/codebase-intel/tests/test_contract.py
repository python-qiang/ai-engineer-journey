"""/v1/ask contract: request validation, problem details, model errors mapped to 503, no internal details leaked."""

import pytest
from codebase_intel.agent import graph as g
from codebase_intel.agent.adapters import ScriptedModel
from codebase_intel.agent.models import is_transient_model_error
from codebase_intel.agent.product import MAX_MODEL_CALLS, SYSTEMS, product_tools
from codebase_intel.api.http import create_app
from codebase_intel.runtime.service import ProductService
from fastapi.testclient import TestClient
from langchain_core.exceptions import ModelConnectionError, ModelRateLimitError
from langchain_core.messages import AIMessage
from langgraph.types import RetryPolicy
from pydantic import ConfigDict

FAKE_ANSWER = (
    "`Client.send` 定义在 httpx/_client.py, 会被 `Client.request` 调用。\n\n"
    "| 结论 | 证据 | 可信程度 |\n|---|---|---|\n"
    "| `Client.send` 的定义位置 | httpx/_client.py:879 | 确认 |\n"
    "| `Client.request` 调用 `Client.send` | httpx/_client.py:780 | 推测 |\n"
)


class ErrorModel(ScriptedModel):
    error: Exception
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _generate(self, *args, **kwargs):
        raise self.error


def service(error: Exception | None = None) -> ProductService:
    def build():
        if error is not None:
            llm = ErrorModel(messages=iter([]), error=error)
        else:
            llm = ScriptedModel(
                messages=iter(
                    [
                        AIMessage(
                            "",
                            tool_calls=[
                                {
                                    "id": "c1",
                                    "name": "find_symbol",
                                    "args": {"name": "Client.send"},
                                }
                            ],
                        ),
                        AIMessage(FAKE_ANSWER),
                    ]
                )
            )
        return g.build_react_graph(
            llm,
            product_tools("v2"),
            system_prompt=SYSTEMS["v2"],
            max_model_calls=MAX_MODEL_CALLS,
        )

    return ProductService(build, name="scripted")


def client(error=None) -> TestClient:
    return TestClient(create_app(service(error)), raise_server_exceptions=False)


def test_ok_answer_has_parsed_evidence():
    r = client().post("/v1/ask", json={"question": "改了 Client.send 会影响什么?"})
    body = r.json()
    assert r.status_code == 200
    assert [e["confidence"] for e in body["evidence"]] == ["confirmed", "inferred"]
    assert body["tool_calls"] == ["find_symbol"]
    assert body["stop_reason"] == "final"


@pytest.mark.parametrize(
    "payload",
    [{"question": ""}, {"question": "x", "model": "gpt-9"}, {"question": "x" * 2001}],
    ids=["empty", "extra_field", "too_long"],
)
def test_invalid_requests_are_422_problems(payload):
    r = client().post("/v1/ask", json=payload)
    assert r.status_code == 422
    assert r.headers["content-type"].startswith("application/problem+json")


def test_quota_exhausted_is_503_without_retry_after():
    quota = ModelRateLimitError(
        "Error code: 429 - SetLimitExceeded: usage limit reached, model paused"
    )
    r = client(quota).post("/v1/ask", json={"question": "q"})
    assert r.status_code == 503
    assert r.headers.get("retry-after") is None


def test_connection_error_is_503_with_retry_after(monkeypatch):
    monkeypatch.setattr(
        g,
        "MODEL_RETRY",
        RetryPolicy(
            max_attempts=2, initial_interval=0.1, retry_on=is_transient_model_error
        ),
    )
    r = client(ModelConnectionError("endpoint unreachable")).post(
        "/v1/ask", json={"question": "q"}
    )
    assert r.status_code == 503
    assert r.headers.get("retry-after") is not None


def test_unexpected_error_is_500_and_leaks_nothing():
    secret = "/home/someone/.env.dev contains KEY=abc123"
    r = client(RuntimeError(secret)).post("/v1/ask", json={"question": "q"})
    assert r.status_code == 500
    assert secret not in r.text
    assert r.json().get("request_id")


def test_request_id_is_echoed():
    r = client().post(
        "/v1/ask", json={"question": "q"}, headers={"x-request-id": "trace-123"}
    )
    assert r.headers.get("x-request-id") == "trace-123"


def test_openapi_has_the_contract_schemas():
    schemas = client().get("/openapi.json").json()["components"]["schemas"]
    assert {"AskRequest", "Answer", "Problem", "EvidenceRow"} <= set(schemas)
