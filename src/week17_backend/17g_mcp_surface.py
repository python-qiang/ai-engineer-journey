"""
17g 同一个后端再暴露 MCP: 自己的前端用 REST, Claude Code / Kiro 这类现成 Agent 用 MCP

基于: 第 12 周 12c 的 codebase_server(业务函数写一次、多种包装), 17b 的 RepoService 和 tools_for, 17e 的 KeyStore / 令牌桶,
第 13 周"一般用现成 Agent, 自己做它们没有的部分"的结论。服务代码: service/mcp_surface.py, 挂在 /mcp/。

为什么做:
第 13 周问过"要不要自己做 Agent": 研发同事已经有 Claude Code / Kiro, 它们缺的是本团队代码库的调用图、影响分析、
证据位置这些工具。所以产品后端除了 REST(给第 18 周的前端), 还应该把同样的能力用 MCP 暴露出去, 让别人的 Agent 直接用。

需要掌握的:
1. 同一个后端, 三种入口, 一份业务代码: 产品 Agent(LangChain 工具)、REST(17a-17f)、MCP(这里)都调 repos.tools_for 里的同一批函数;
   MCP 的每个工具多一个 repo_id 参数, 外加 list_repos / repo_map 两个导航工具
2. 暴露什么: 只暴露确定性的工具(不调模型), 推理交给对方的 Agent; 不暴露"让我们的 Agent 回答"——那会变成
   Agent 调 Agent, 两边各花一份 token, 对方也看不到中间证据
3. 无状态的 Streamable HTTP(stateless_http): 每个请求自带全部信息, 不需要 Mcp-Session-Id, 多实例时不需要粘性会话
4. 鉴权: 远程 MCP 的规范做法是 OAuth 2.1(授权服务器发 token, MCP 服务器只验 token); 本服务是团队内部工具, 先用和 REST 相同的
   API Key(Bearer), 在 /mcp 前面加一个 ASGI 中间件校验, 限流共用同一个令牌桶
5. 只复用工具、不复用 prompt 会怎样: 产品 prompt 里有"证据表、每个方法写定义行号"这些规则, 外部 Agent 没有。
   Part C 用一个通用的 system prompt 测, 看工具本身(v2 的 get_impact 直接返回定义位置)能不能把这一部分质量带过去

不需要关心的:
- OAuth 2.1 的完整流程(授权服务器、动态客户端注册)
- MCP 的 resources / prompts(第 12 周学过; 这里只用 tools)
- 真的把服务注册进 Kiro CLI(公司 MCP registry 解析失败, 第 12 周的限制), 这里给出配置片段, 用 Python MCP 客户端代替

练习(都已实现, 读代码 + 看结果):
- Part A 协议和鉴权: 用 MCP Python SDK 的客户端连 /mcp/: 工具列表和 schema; list_repos / find_symbol / get_impact / read_source;
  未知 repo_id 和不存在的符号返回什么; 不带 key / key 错误
- Part B 一致性: 同一组调用, MCP 返回的结果和产品 Agent 用的工具函数直接返回的是否一样
- Part C 外部 Agent: 通过 langchain-mcp-adapters 把 MCP 工具加载成 LangChain 工具, 用一个通用 prompt(不带产品的证据表规则)
  的 ReAct Agent(SCNet-Max)回答 17b 的 8 道 starlette 影响分析题, 和 17b 产品 v2 的结果对比
- Part D 给 Claude Code / Kiro 的配置片段, 以及用 curl 发一次 initialize 看线上的样子
- 运行: python 17g_mcp_surface.py protocol | parity | agent | config | all

提示:
- 服务用 main.build_app 起在一个临时数据目录, 默认开鉴权; starlette 用 17b 的固定 tag(克隆和向量都有缓存)
- 结果: devenv_temp/test_results/week17/17g_results.json; 结论写在 week17 notes §7
"""

import asyncio
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from langchain_core.tools import StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from framework.free_models import ensure_quota
from framework.lc import chat_model
from framework.providers import split
from week13_langgraph.react_graph import build_react_graph, summarize
from week17_backend import repo_eval
from week17_backend.service.repos import tools_for
from week17_backend.service.security import KeyStore

w17b = importlib.import_module("week17_backend.17b_repo_indexing")
w17c = importlib.import_module("week17_backend.17c_tasks_sse")

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week17"
RESULTS_PATH = RESULTS_DIR / "17g_results.json"
MODEL = "scnet/SCNet-Max"
GENERIC_SYSTEM = (
    "你是一个编程助手。用户的问题都和一个已经导入的代码仓库有关: 先用 list_repos 找到仓库 id, "
    "再用代码库工具查证, 结论只依据工具结果, 不要凭记忆补充。用中文回答。"
)


class Service:
    """main.build_app in a subprocess with auth on, starlette indexed, one API key issued."""

    def __enter__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="17g_", dir=ROOT / "devenv_temp"))
        self.key = KeyStore(self.dir / "keys.sqlite").issue("alice")
        self.proc, self.url = w17c.start_server(
            "week17_backend.service.main:app",
            {"SERVICE_DATA_DIR": str(self.dir), "PRODUCT_MODEL": MODEL},
            factory=False,
        )
        self.h = {"Authorization": f"Bearer {self.key}"}
        repo = httpx.post(
            f"{self.url}/v1/repos", json=w17b.STARLETTE, headers=self.h, timeout=30
        ).json()
        while (
            repo := httpx.get(
                f"{self.url}/v1/repos/{repo['id']}", headers=self.h
            ).json()
        )["status"] not in (
            "ready",
            "failed",
        ):
            time.sleep(1)
        self.starlette = repo["id"]
        self.mcp_url = f"{self.url}/mcp/"
        return self

    def __exit__(self, *exc):
        w17c.stop_server(self.proc)
        shutil.rmtree(self.dir)


async def mcp_calls(url: str, headers: dict, calls: list[tuple[str, dict]], seen=None):
    """seen: a list that collects (method, status) of every HTTP request the MCP client makes."""

    async def note(response):
        if seen is not None:
            seen.append((response.request.method, response.status_code))

    async with (
        httpx.AsyncClient(
            headers=headers, timeout=60, event_hooks={"response": [note]}
        ) as http,
        streamable_http_client(url, http_client=http) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        init = await session.initialize()
        tools = (await session.list_tools()).tools
        results = []
        for name, args in calls:
            r = await session.call_tool(name, args)
            text = r.content[0].text if r.content else ""
            # FastMCP sends a list result as one content block per item (no structuredContent: the return type is Any)
            parsed = [json.loads(c.text) for c in r.content] if not r.isError else None
            results.append(
                {
                    "tool": name,
                    "args": args,
                    "is_error": r.isError,
                    "blocks": len(r.content),
                    "parsed": parsed,
                    "text": text,
                }
            )
        return init, tools, results


# ---------- Part A ----------


def protocol() -> dict:
    with Service() as s:
        calls = [
            ("list_repos", {}),
            ("find_symbol", {"repo_id": s.starlette, "name": "compile_path"}),
            (
                "get_impact",
                {
                    "repo_id": s.starlette,
                    "qualname": "starlette.routing.compile_path",
                    "depth": 1,
                },
            ),
            (
                "read_source",
                {"repo_id": s.starlette, "qualname": "starlette.routing.compile_path"},
            ),
            ("find_symbol", {"repo_id": "nope", "name": "x"}),
            (
                "get_impact",
                {
                    "repo_id": s.starlette,
                    "qualname": "starlette.routing.Router.add_middleware",
                },
            ),
            ("find_symbol", {"name": "compile_path"}),
        ]
        init, tools, results = asyncio.run(mcp_calls(s.mcp_url, s.h, calls))
        out = {
            "server": init.serverInfo.name,
            "protocol_version": init.protocolVersion,
            "tools": [t.name for t in tools],
            "find_symbol_schema": next(
                t.inputSchema for t in tools if t.name == "find_symbol"
            ),
            "read_only_hint": all(
                t.annotations and t.annotations.readOnlyHint for t in tools
            ),
            "calls": [{**r, "text": r["text"][:300]} for r in results],
        }
        for label, headers in (
            ("no_key", {}),
            ("wrong_key", {"Authorization": "Bearer cik_000000000000_x"}),
        ):
            r = httpx.post(
                s.mcp_url,
                headers={**headers, "Accept": "application/json, text/event-stream"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            out[label] = [r.status_code, r.headers.get("www-authenticate"), r.text[:80]]
        r = httpx.post(
            s.mcp_url.rstrip("/"),
            headers={**s.h, "Accept": "application/json, text/event-stream"},
            json={},
        )
        out["no_trailing_slash"] = [r.status_code, r.headers.get("location")]
    print(json.dumps(out, ensure_ascii=False, indent=1)[:4000])
    return out


# ---------- Part B ----------


def parity() -> dict:
    with Service() as s:
        from week17_backend.service.repos import RepoService, RepoStore

        repos = RepoService(RepoStore(s.dir / "repos.sqlite"), lambda *a, **k: None)
        index = repos.index(s.starlette)
        direct_tools = {t.name: t for t in tools_for(index, "v2")}
        calls = [
            ("find_symbol", {"name": "Router"}),
            ("get_impact", {"qualname": "starlette.routing.compile_path", "depth": 2}),
            ("get_callers", {"qualname": "starlette.datastructures.URL.replace"}),
            ("get_callees", {"qualname": "starlette.routing.Router.app"}),
            (
                "read_source",
                {"qualname": "starlette.middleware.gzip.GZipMiddleware.__init__"},
            ),
        ]
        _, _, results = asyncio.run(
            mcp_calls(
                s.mcp_url, s.h, [(n, {"repo_id": s.starlette, **a}) for n, a in calls]
            )
        )
        rows = []
        for (name, args), r in zip(calls, results, strict=True):
            direct = json.loads(direct_tools[name].invoke(args))["result"]
            rows.append(
                {
                    "tool": name,
                    "content_blocks": r["blocks"],
                    "equal": (
                        r["parsed"] if isinstance(direct, list) else r["parsed"][0]
                    )
                    == direct,
                }
            )
        repos.executor.shutdown()
    print(json.dumps(rows))
    return {
        "rows": rows,
        "equal": sum(r["equal"] for r in rows),
        "total": len(rows),
    }


# ---------- Part C ----------


def sync_tool(tool) -> StructuredTool:
    """MCP tools from langchain-mcp-adapters are async-only; the week 13 graph runs tools synchronously in threads."""
    return StructuredTool.from_function(
        func=lambda t=tool, **kw: asyncio.run(t.ainvoke(kw)),
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_schema,
    )


def agent() -> dict:
    records_path = RESULTS_DIR / "17g_agent_runs.json"
    records = json.loads(records_path.read_text()) if records_path.exists() else {}
    with Service() as s:
        from week17_backend.service.repos import RepoService, RepoStore

        repos = RepoService(RepoStore(s.dir / "repos.sqlite"), lambda *a, **k: None)
        graph_of = repos.index(s.starlette).graph
        items = [i for i in repo_eval.build_impact(graph_of, prefix="stimp")]
        todo = [i for i in items if i["id"] not in records]
        if todo:
            ensure_quota({MODEL: 8_000 * len(todo)})
        client = MultiServerMCPClient(
            {
                "codebase": {
                    "transport": "streamable_http",
                    "url": s.mcp_url,
                    "headers": s.h,
                }
            }
        )
        tools = [sync_tool(t) for t in asyncio.run(client.get_tools())]
        for item in todo:
            graph = build_react_graph(
                chat_model(MODEL, thinking=False),
                tools,
                system_prompt=GENERIC_SYSTEM,
                max_model_calls=12,
            )
            start = time.perf_counter()
            out = graph.invoke({"messages": [("user", item["question"])]})
            rec = summarize(out["messages"], time.perf_counter() - start)
            records[item["id"]] = {
                "model": MODEL,
                "provider": split(MODEL)[0].name,
                **rec,
            }
            records_path.write_text(json.dumps(records, ensure_ascii=False, indent=1))
            print(f"  {item['id']}: tools={rec['tool_calls']} {rec['seconds']}s")
        rows = []
        for item in items:
            rec = records[item["id"]]
            g = repo_eval.grade_impact(graph_of, item, rec["answer"], rec["tool_calls"])
            rows.append(
                {
                    "id": item["id"],
                    "tier": item["tier"],
                    **{
                        k: g[k]
                        for k in (
                            "correct",
                            "missing",
                            "unlocated",
                            "bad_locations",
                            "fabricated",
                        )
                    },
                    "prompt_tokens": rec["prompt_tokens"],
                    "tool_calls": len(rec["tool_calls"]),
                }
            )
        repos.executor.shutdown()
    product = json.loads((RESULTS_DIR / "17b_runs_v2_scnet_SCNet-Max.json").read_text())
    product_rows = [v for k, v in product.items() if k.startswith("stimp")]
    out = {
        "mcp_generic_prompt": f"{sum(r['correct'] for r in rows)}/{len(rows)}",
        "mcp_prompt_tokens_mean": round(
            sum(r["prompt_tokens"] for r in rows) / len(rows)
        ),
        "mcp_tool_calls_mean": round(sum(r["tool_calls"] for r in rows) / len(rows), 1),
        "product_v2_17b": "16/16 (starlette 8 questions x 2)",
        "product_prompt_tokens_mean": round(
            sum(v["prompt_tokens"] for v in product_rows) / len(product_rows)
        ),
        "product_tool_calls_mean": round(
            sum(len(v["tool_calls"]) for v in product_rows) / len(product_rows), 1
        ),
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False))
    for r in rows:
        if not r["correct"]:
            print("   FAIL", r)
    return out


# ---------- Part D ----------


def config() -> dict:
    snippet = {
        "mcpServers": {
            "codebase-intel": {
                "type": "http",
                "url": "http://127.0.0.1:8017/mcp/",
                "headers": {"Authorization": "Bearer ${CODEBASE_INTEL_KEY}"},
            }
        }
    }
    with Service() as s:
        body = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "curl", "version": "0"},
                },
            }
        )
        wire = subprocess.run(
            [
                "curl",
                "-s",
                "-i",
                s.mcp_url,
                "-H",
                f"Authorization: Bearer {s.key}",
                "-H",
                "Content-Type: application/json",
                "-H",
                "Accept: application/json, text/event-stream",
                "-d",
                body,
            ],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        one, five = [], []
        asyncio.run(mcp_calls(s.mcp_url, s.h, [("list_repos", {})], one))
        asyncio.run(mcp_calls(s.mcp_url, s.h, [("list_repos", {})] * 5, five))
    wire = wire.replace(s.key, "<key>")
    out = {
        "client_config": snippet,
        "initialize_wire": wire.splitlines()[:14],
        "http_requests_session_with_1_call": one,
        "http_requests_session_with_5_calls": len(five),
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def save(part: str, data: dict):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = (
        json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        if RESULTS_PATH.exists()
        else {}
    )
    results[part] = data
    RESULTS_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )


def main():
    os.environ.setdefault("SERVICE_AUTH", "on")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "protocol"
    parts = {"protocol": protocol, "parity": parity, "agent": agent, "config": config}
    for name in parts if cmd == "all" else [cmd]:
        print(f"== {name}")
        save(name, parts[name]())


if __name__ == "__main__":
    main()


# 讲给我听(检查题):
# 1. 同一个 find_symbol, 产品 Agent、REST、MCP 三个入口各自经过哪些代码? 改一个 bug 要改几处?
# 2. 为什么 MCP 接口只暴露确定性工具, 不暴露"让我们的 Agent 回答这个问题"?
# 3. 无状态的 Streamable HTTP 和有会话的相比, 部署上省了什么? 丢了什么?
# 4. Part C 里外部 Agent 没有产品的 prompt, 结果和 17b 的产品版差多少? 这个差距说明质量是在 prompt 里还是在工具里?
# 5. 这个服务给公司其他团队用时, 用 API Key 有什么不足? OAuth 2.1 解决的是什么问题?
