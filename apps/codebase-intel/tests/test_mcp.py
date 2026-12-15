"""The MCP surface on a real uvicorn process with auth on: protocol, errors, API-key checks, and the same results as
the product's own tools (built-in httpx repository, no network)."""

import asyncio
import json

import httpx
import pytest
from codebase_intel.api.security import KeyStore
from codebase_intel.runtime.repos import BUILTIN_ID, RepoService, RepoStore, tools_for
from conftest import Server
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

ACCEPT = {"Accept": "application/json, text/event-stream"}


@pytest.fixture
def service(tmp_path):
    data = tmp_path / "mcp"
    data.mkdir()
    key = KeyStore(data / "keys.sqlite").issue("alice")
    s = Server(data, SERVICE_AUTH="on")
    s.headers = {"Authorization": f"Bearer {key}"}
    yield s
    s.stop()


async def mcp_calls(url, headers, calls):
    async with (
        httpx.AsyncClient(headers=headers, timeout=60) as http,
        streamable_http_client(url, http_client=http) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        tools = (await session.list_tools()).tools
        results = []
        for name, args in calls:
            r = await session.call_tool(name, args)
            parsed = None if r.isError else [json.loads(c.text) for c in r.content]
            results.append({"is_error": r.isError, "parsed": parsed})
        return tools, results


def test_protocol_and_errors(service):
    calls = [
        ("list_repos", {}),
        ("find_symbol", {"repo_id": BUILTIN_ID, "name": "Client.send"}),
        ("find_symbol", {"repo_id": "nope", "name": "x"}),
        (
            "get_impact",
            {"repo_id": BUILTIN_ID, "qualname": "httpx._client.Client.nope"},
        ),
    ]
    tools, results = asyncio.run(
        mcp_calls(f"{service.url}/mcp/", service.headers, calls)
    )
    names = {t.name for t in tools}
    assert {
        "list_repos",
        "repo_map",
        "find_symbol",
        "get_impact",
        "search_docs",
    } <= names
    assert all(t.annotations and t.annotations.readOnlyHint for t in tools)
    assert (
        "repo_id"
        in next(t for t in tools if t.name == "find_symbol").inputSchema["properties"]
    )
    assert [r["is_error"] for r in results] == [False, False, True, True]
    assert any(row["id"] == BUILTIN_ID for row in results[0]["parsed"])


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer cik_000000000000_x"}],
    ids=["none", "wrong"],
)
def test_key_required(service, headers):
    r = httpx.post(
        f"{service.url}/mcp/",
        headers={**headers, **ACCEPT},
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
    )
    assert r.status_code == 401


def test_no_trailing_slash_redirects(service):
    r = httpx.post(f"{service.url}/mcp", headers={**service.headers, **ACCEPT}, json={})
    assert r.status_code == 307 and r.headers["location"].endswith("/mcp/")


def test_same_results_as_the_product_tools(service):
    calls = [
        ("find_symbol", {"name": "BaseTransport"}),
        (
            "get_impact",
            {"qualname": "httpx._client.BaseClient._redirect_url", "depth": 2},
        ),
        ("get_callers", {"qualname": "httpx._client.Client.send"}),
        ("get_callees", {"qualname": "httpx._client.Client._send_handling_auth"}),
        ("read_source", {"qualname": "httpx._client.Client.send"}),
    ]
    _, results = asyncio.run(
        mcp_calls(
            f"{service.url}/mcp/",
            service.headers,
            [(n, {"repo_id": BUILTIN_ID, **a}) for n, a in calls],
        )
    )
    repos = RepoService(
        RepoStore(service.data / "repos-direct.sqlite"), lambda *a, **k: None
    )
    direct = {t.name: t for t in tools_for(repos.index(BUILTIN_ID), "v2")}
    for (name, args), r in zip(calls, results, strict=True):
        expected = json.loads(direct[name].invoke(args))["result"]
        got = r["parsed"] if isinstance(expected, list) else r["parsed"][0]
        assert got == expected, name
    repos.executor.shutdown()
