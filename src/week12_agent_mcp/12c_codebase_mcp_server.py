"""
第12周 - 任务 c: 用 FastMCP 写北极星产品的代码库 MCP Server, stdio 和 Streamable HTTP 两种跑法, 接入 Kiro CLI

基于 12a 的 codebase_tools(业务函数)和 12b 的协议知识扩展。Server 在 codebase_server.py:
6 个只读的代码库工具 + 1 个写报告的工具(save_report)+ 3 个资源 + 1 个提示词模板。
业务逻辑一行没改, 只多了 MCP 这一层包装(One Action Multiple Surface 的第三个入口)。

=== 本任务完成后你需要掌握的 ===

1. 写一个像样的 MCP Server 要注意:
   - 参数要有 description 和约束(12b 发现 FastMCP 默认不带), 这里从 12a 的 Pydantic 模型生成, 三种入口的 schema 一致
   - tool annotations(工具注解): readOnlyHint / destructiveHint / idempotentHint / openWorldHint, 告诉客户端这个工具危不危险;
     注解只是"提示", 客户端可以不信(恶意 server 可以谎报, 12e 会讲)
   - 结构化输出: 返回 dict / list 时同时给 content(文本)和 structuredContent(JSON)
   - instructions: server 级的使用说明, 客户端可以放进 system prompt
2. Transport(传输层)的选择:
   - stdio: 客户端把 server 当子进程启动, 一个客户端一个进程, 本地工具首选, 没有网络暴露
   - Streamable HTTP: 一个 HTTP 端点(POST /mcp), 回复可以是普通 JSON 或 SSE 流; 能被多个客户端远程访问, 所以要考虑认证(OAuth 2.1)
   - 旧的 HTTP+SSE transport(两个端点)在 2025-03-26 版被取代, 新项目不用
3. 会话(session): stateful 模式下 initialize 的回复带 Mcp-Session-Id 头, 之后每个请求都要带上; 会话状态在 server 进程的内存里
   -> server 重启或请求被负载均衡到另一个实例, 会话就没了。stateless 模式不发会话 id, 每个请求独立, 适合横向扩容, 代价是不能用依赖会话的功能
   (server 主动推送通知、sampling、elicitation 等)
4. 接入现成客户端: Kiro CLI 的 `kiro-cli mcp add`, 配置写在 .kiro/settings/mcp.json(workspace 级)或 ~/.kiro/settings/mcp.json(全局)

=== 本任务不需要关心的 ===

- OAuth 2.1 认证的实现 -> 只知道远程 server 需要它
- 多实例部署、网关、会话外置到 Redis -> 第 17 周(外部材料《MCP 高并发》只当背景)
- agent 怎么用这个 server -> 12d

=== 练习 ===

Part A stdio + SDK 客户端: 列出 tools / resources / templates / prompts, 调用几个工具和资源; 比较三种入口(ToolRegistry / LangChain / MCP)
       发给模型的工具定义有多大(token 数)
Part B Streamable HTTP, 用 httpx 手写请求(不用 SDK):
       stateful: initialize 拿 Mcp-Session-Id -> 不带 id 请求 -> 带 id 请求 -> 重启 server 后用旧 id -> DELETE 结束会话
       stateless: 不 initialize 直接 tools/list; 回复里有没有会话 id
Part C 接入 Kiro CLI: kiro-cli mcp add(workspace 级)+ kiro-cli mcp status(手动做, 结果记在 notes)。
       2026-12-10 实际: 本机 Kiro CLI 配置了公司的 MCP registry, mcp add 先拉注册表时解析失败("Registry contains invalid data. Contact your administrator"),
       没有手动改配置绕过; 端到端验证改由 SDK 客户端(Part A)和 12d 的 langchain-mcp-adapters 完成

运行: python 12c_codebase_mcp_server.py   (不调用模型; Part A 的 search_docs 用缓存过的查询, 不花 rerank 额度)
结果写到 devenv_temp/test_results/week12/12c_server.md

=== 实际完成情况(2026-12-10) ===

- 参数描述和约束从 12a 的 Pydantic 模型生成; 返回值注解是裸 dict 时没有 outputSchema, 改成 dict[str, Any] 才有
- 6 个工具的定义: ToolRegistry 887 / LangChain 851 / MCP 转 function calling 964 token(多了 title 字段)
- stateful HTTP: 不带会话 id 400, server 重启后旧 id 404 Session not found; stateless 不 initialize 也能直接调用
- Kiro CLI 接入没做成(公司 MCP registry 解析失败), 没有绕过
- 详见 docs/notes.md §3

=== 提示 ===

- HTTP 请求头: Content-Type: application/json, Accept: application/json, text/event-stream(两种都要接受); 回复默认是 SSE 格式(event: message / data: {...})
- 2025-06-18 版起, HTTP 请求还要带 MCP-Protocol-Version 头
- HTTP 模式只监听 127.0.0.1, 没有认证; 改成 0.0.0.0 等于把读源码、写文件的能力开放给同一网络里的任何人
- 可选: MCP Inspector(官方调试工具, `npx @modelcontextprotocol/inspector`)有网页界面和 --cli 模式, 本任务没用它(要从 npm 下载)
"""

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import tiktoken
from langchain_core.utils.function_calling import convert_to_openai_tool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from week12_agent_mcp.adapters import to_langchain, to_registry

ROOT = Path(__file__).resolve().parents[2]
SERVER = Path(__file__).resolve().parent / "codebase_server.py"
REPORT_PATH = ROOT / "devenv_temp" / "test_results" / "week12" / "12c_server.md"
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
PROTOCOL = "2025-11-25"
HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
    "MCP-Protocol-Version": PROTOCOL,
}
ENC = tiktoken.get_encoding("o200k_base")


def tokens(obj) -> int:
    return len(ENC.encode(json.dumps(obj, ensure_ascii=False)))


# ---------- Part A ----------
async def stdio_session(lines):
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)], env=ENV)
    async with (
        stdio_client(params) as (read, write),
        ClientSession(read, write) as session,
    ):
        init = await session.initialize()
        tools = (await session.list_tools()).tools
        resources = (await session.list_resources()).resources
        templates = (await session.list_resource_templates()).resourceTemplates
        prompts = (await session.list_prompts()).prompts
        lines += [
            f"- instructions: {init.instructions!r}",
            "- tools:",
            *[
                f"  - {t.name}: readOnly={t.annotations.readOnlyHint}, destructive={t.annotations.destructiveHint}, "
                f"outputSchema={'yes' if t.outputSchema else 'no'}"
                for t in tools
            ],
            f"- resources: {[str(r.uri) for r in resources]}",
            f"- resource templates: {[t.uriTemplate for t in templates]}",
            f"- prompts: {[(p.name, [a.name for a in p.arguments or []]) for p in prompts]}",
        ]
        impact = await session.call_tool(
            "get_impact", {"qualname": "httpx._config.Timeout.__init__", "depth": 1}
        )
        lines.append(
            f"- call get_impact -> isError={impact.isError}, structuredContent keys={list(impact.structuredContent or {})}"
        )
        docs = await session.call_tool(
            "search_docs",
            {
                "query": "keepalive_expiry default seconds Limits connection pool",
                "top_k": 1,
            },
        )
        lines.append(f"- call search_docs -> {docs.content[0].text[:160]!r}")
        stats = await session.read_resource("callgraph://stats")
        lines.append(
            f"- read callgraph://stats -> {stats.contents[0].text.replace(chr(10), ' ')[:200]}"
        )
        src = await session.read_resource(
            "source://httpx._client.BaseClient._merge_url"
        )
        lines.append(
            f"- read source://... -> {len(src.contents[0].text.splitlines())} lines"
        )
        prompt = await session.get_prompt(
            "impact_report", {"qualname": "httpx._client.Client.send"}
        )
        lines.append(
            f"- get_prompt impact_report -> {prompt.messages[0].content.text[:120]!r}"
        )
        return tools


def compare_surfaces(lines, mcp_tools):
    """What each surface would put into the model's context for the same 6 tools."""
    names = [n for n in to_registry().tools]
    registry = to_registry().schemas()
    langchain = [convert_to_openai_tool(t) for t in to_langchain()]
    mcp_as_fc = [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.inputSchema,
            },
        }
        for t in mcp_tools
        if t.name in names
    ]
    lines += [
        "",
        "Tool definitions for the same 6 tools, as function-calling JSON (o200k_base tokens, an approximation):",
        "",
        f"- ToolRegistry: {tokens(registry)}",
        f"- LangChain: {tokens(langchain)}",
        f"- MCP inputSchema converted to function calling: {tokens(mcp_as_fc)}",
        (
            "- raw MCP tools/list entries (with outputSchema and annotations): "
            f"{tokens([t.model_dump(exclude_none=True) for t in mcp_tools if t.name in names])}"
        ),
    ]


def part_a(lines):
    lines += ["## Part A: stdio + SDK client", ""]
    tools = asyncio.run(stdio_session(lines))
    compare_surfaces(lines, tools)
    lines.append("")


# ---------- Part B ----------
def start_http(port, stateless=False):
    args = [sys.executable, str(SERVER), "--http", str(port)] + (
        ["--stateless"] if stateless else []
    )
    proc = subprocess.Popen(
        args, env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    for _ in range(100):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return proc
        time.sleep(0.1)
    proc.kill()
    raise RuntimeError(f"server on port {port} did not start")


def stop(proc):
    proc.terminate()
    proc.wait(timeout=10)


def body_of(resp) -> str:
    """The reply is either plain JSON or an SSE stream; show the JSON-RPC message either way."""
    text = resp.text
    if resp.headers.get("content-type", "").startswith("text/event-stream"):
        data = [
            line[5:].strip() for line in text.splitlines() if line.startswith("data:")
        ]
        text = " | ".join(data)
    return text[:220]


def post(client, url, message, session_id=None):
    headers = dict(HEADERS)
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    return client.post(url, json=message, headers=headers)


def show(lines, label, resp):
    sid = resp.headers.get("mcp-session-id")
    lines.append(
        f"- {label}: HTTP {resp.status_code}, content-type={resp.headers.get('content-type')}, "
        f"Mcp-Session-Id={sid}, body={body_of(resp)!r}"
    )


INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": PROTOCOL,
        "capabilities": {},
        "clientInfo": {"name": "raw-http", "version": "0.1"},
    },
}
INITIALIZED = {"jsonrpc": "2.0", "method": "notifications/initialized"}
LIST = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}


def part_b(lines):
    lines += ["## Part B: Streamable HTTP by hand", "", "### stateful (port 8765)", ""]
    url = "http://127.0.0.1:8765/mcp"
    proc = start_http(8765)
    with httpx.Client(timeout=30) as client:
        resp = post(client, url, INIT)
        show(lines, "initialize", resp)
        sid = resp.headers.get("mcp-session-id")
        show(lines, "notifications/initialized", post(client, url, INITIALIZED, sid))
        show(lines, "tools/list without session id", post(client, url, LIST))
        show(lines, "tools/list with session id", post(client, url, LIST, sid))
        stop(proc)
        proc = start_http(8765)
        show(
            lines,
            "tools/list with the old session id after a server restart",
            post(client, url, LIST, sid),
        )
        resp = post(client, url, INIT)
        new_sid = resp.headers.get("mcp-session-id")
        post(client, url, INITIALIZED, new_sid)
        resp = client.delete(url, headers={**HEADERS, "Mcp-Session-Id": new_sid})
        lines.append(f"- DELETE (end session): HTTP {resp.status_code}")
        show(
            lines,
            "tools/list with the deleted session id",
            post(client, url, LIST, new_sid),
        )
    stop(proc)

    lines += ["", "### stateless (port 8766)", ""]
    url = "http://127.0.0.1:8766/mcp"
    proc = start_http(8766, stateless=True)
    with httpx.Client(timeout=30) as client:
        show(lines, "tools/list without any initialize", post(client, url, LIST))
        show(lines, "initialize", post(client, url, INIT))
        call = {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "find_symbol", "arguments": {"name": "_merge_url"}},
        }
        show(lines, "tools/call without session", post(client, url, call))
    stop(proc)
    lines.append("")


def main():
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# 12c codebase MCP server ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)", ""]
    part_a(lines)
    part_b(lines)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §3) ===
# 1. readOnlyHint / destructiveHint 是给谁看的? 能不能靠它来保证安全?
# 2. 什么情况选 stdio, 什么情况选 Streamable HTTP? 这个代码库 server 给团队共用时你选哪个, 要补什么?
# 3. Part B 里 server 重启后旧的会话 id 发生了什么? 这和"MCP 不能像普通 HTTP 服务那样随便负载均衡"是什么关系?
# 4. stateless 模式省掉了什么、失去了什么?
# 5. 同样 6 个工具, 三种入口发给模型的定义大小差不多, 那 MCP 相比直接写 function calling 的价值在哪里?
