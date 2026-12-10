"""
第12周 - 任务 b: 不用 SDK 客户端, 手写 JSON-RPC 走一遍 MCP 协议

和第 1 周"不用 SDK, 手写 HTTP 调大模型 API"同一个思路: 先看清协议本身, 再用 SDK。
Server 是 mini_server.py(FastMCP 写的, 2 个代码库工具 + 资源 + 提示词模板), 本任务把它当子进程启动,
往它的 stdin 写一行一个 JSON 消息, 从 stdout 读回复(stdio transport 就是这么简单)。

=== 本任务完成后你需要掌握的 ===

1. MCP(Model Context Protocol, 模型上下文协议)= JSON-RPC 2.0 消息 + 一套约定好的方法名:
   - request(请求: 有 id, 必须回复)/ response(回复: result 或 error, id 对应请求)/ notification(通知: 没有 id, 不回复)
2. 生命周期(lifecycle): initialize(客户端报协议版本和能力)-> 服务端回版本、能力、serverInfo -> 客户端发 notifications/initialized
   -> 正常调用 -> 关闭(stdio 下就是关掉 stdin / 结束进程)
3. 版本协商: 客户端报一个版本, 服务端支持就原样回, 不支持就回它自己支持的最新版本, 客户端再决定继续还是断开
4. Server 的三种能力:
   - Tools(工具: 模型决定调用, 有副作用的可能): tools/list、tools/call
   - Resources(资源: 应用决定读取的数据, 用 URI 标识, 可以有 URI 模板): resources/list、resources/templates/list、resources/read
   - Prompts(提示词模板: 用户选择使用): prompts/list、prompts/get
   Client 端还有 sampling(server 借用客户端的模型)、elicitation(server 向用户追问)、roots(可访问的目录), 本任务只了解概念
5. 两种错误:
   - 协议错误: JSON-RPC 的 error 字段(如 -32601 方法不存在、-32602 参数不对)
   - 工具执行错误: 正常的 result, 里面 isError: true —— 这样模型能看到错误信息并自己修正
6. stdio server 绝不能往 stdout 打印(print), stdout 是协议通道; 日志要写 stderr

=== 本任务不需要关心的 ===

- Streamable HTTP transport、会话(Mcp-Session-Id)-> 12c
- 认证(远程 server 用 OAuth 2.1)-> 只了解有这回事
- 进度通知、取消、分页(cursor)这些细节 -> 用到再查规范

=== 练习 ===

Part A 手写客户端: 按顺序发 initialize 之前就 tools/list、initialize、initialized、ping、tools/list、tools/call(成功 / 业务错误 /
       缺参数 / 工具不存在)、resources(静态 + 模板)、prompts、不存在的方法、往 stdout 打印的工具; 把每条收发消息记下来
Part B 版本协商: 分别用 2024-11-05、2025-11-25、一个不存在的版本做 initialize, 看服务端回什么
Part C 用 SDK 客户端(mcp.ClientSession)做同样的 list / call, 对比代码量; 记下 SDK 帮你做了什么

运行: python 12b_mcp_protocol.py   (不调用模型, 不花额度)
完整的收发记录写到 devenv_temp/test_results/week12/12b_protocol.md

=== 实际完成情况(2026-12-10) ===

- 生命周期、三种能力、版本协商都按规范走; 不支持的版本 -> 服务端回自己最新的 2025-11-25
- SDK 1.30.0 和规范有两处不一致: 工具不存在返回 isError: true(规范说是协议错误); 方法不存在返回 -32602(JSON-RPC 标准是 -32601)
- FastMCP 生成的 inputSchema 里参数没有 description, 12c 要补
- 往 stdout 打印: 手写客户端收到一行非 JSON; SDK 客户端跳过它, 后续调用正常
- 详见 docs/notes.md §2(含 Mermaid 时序图)

=== 提示 ===

- stdio 消息以换行分隔, 每条消息里不能有换行(json.dumps 默认就不会有)
- 读 stdout 用后台线程 + 队列, 否则 readline() 卡住就没法设超时
- 服务端还会主动发 notification(比如日志), 等某个 id 的回复时要把中间收到的通知也记下来
"""

import asyncio
import json
import os
import queue
import subprocess
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[2]
SERVER = Path(__file__).resolve().parent / "mini_server.py"
REPORT_PATH = ROOT / "devenv_temp" / "test_results" / "week12" / "12b_protocol.md"
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
CLIENT_INFO = {"name": "hand-written-client", "version": "0.1"}
SHOW = 700


class RawClient:
    """A JSON-RPC client over a subprocess's stdin / stdout, written without the MCP SDK."""

    def __init__(self, log: list[str]):
        self.proc = subprocess.Popen(
            [sys.executable, str(SERVER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=ENV,
        )
        self.lines: queue.Queue[str] = queue.Queue()
        self.next_id = 0
        self.log = log
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line.rstrip("\n"))

    def _send(self, message: dict):
        text = json.dumps(message, ensure_ascii=False)
        self.log.append(f"→ {text[:SHOW]}")
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()

    def notify(self, method: str, params: dict | None = None):
        self._send(
            {
                "jsonrpc": "2.0",
                "method": method,
                **({"params": params} if params else {}),
            }
        )

    def request(
        self, method: str, params: dict | None = None, timeout: float = 15
    ) -> dict | None:
        self.next_id += 1
        request_id = self.next_id
        self._send(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
                **({"params": params} if params else {}),
            }
        )
        while True:
            try:
                line = self.lines.get(timeout=timeout)
            except queue.Empty:
                self.log.append(f"   (no reply within {timeout}s)")
                return None
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                self.log.append(f"← NOT JSON: {line[:SHOW]!r}")
                continue
            self.log.append(f"← {json.dumps(message, ensure_ascii=False)[:SHOW]}")
            if message.get("id") == request_id:
                return message

    def initialize(self, version: str) -> dict | None:
        return self.request(
            "initialize",
            {"protocolVersion": version, "capabilities": {}, "clientInfo": CLIENT_INFO},
        )

    def close(self) -> int:
        self.proc.stdin.close()
        code = self.proc.wait(timeout=10)
        while not self.lines.empty():
            self.log.append(f"← (after exit) {self.lines.get()[:SHOW]!r}")
        return code


def section(log, title):
    log += ["", f"### {title}", ""]


def part_a(log):
    log += ["## Part A: hand-written JSON-RPC over stdio", "", "```text"]
    client = RawClient(log)
    section(log, "A0 tools/list before initialize")
    client.request("tools/list", timeout=5)
    section(log, "A1 initialize + initialized")
    client.initialize("2025-11-25")
    client.notify("notifications/initialized")
    section(log, "A2 ping")
    client.request("ping")
    section(log, "A3 tools/list")
    reply = client.request("tools/list")
    section(log, "A4 tools/call find_symbol (success)")
    client.request(
        "tools/call", {"name": "find_symbol", "arguments": {"name": "Client.send"}}
    )
    section(log, "A5 tools/call get_callers with an unknown qualname (business error)")
    client.request(
        "tools/call",
        {"name": "get_callers", "arguments": {"qualname": "httpx.Client.fetch"}},
    )
    section(log, "A6 tools/call with a missing argument")
    client.request("tools/call", {"name": "get_callers", "arguments": {}})
    section(log, "A7 tools/call an unknown tool")
    client.request("tools/call", {"name": "delete_repo", "arguments": {}})
    section(log, "A8 resources")
    client.request("resources/list")
    client.request("resources/templates/list")
    client.request("resources/read", {"uri": "httpx://version"})
    client.request(
        "resources/read", {"uri": "source://httpx._client.BaseClient._merge_url"}
    )
    section(log, "A9 prompts")
    client.request("prompts/list")
    client.request(
        "prompts/get",
        {
            "name": "explain_callers",
            "arguments": {"qualname": "httpx._client.Client.send"},
        },
    )
    section(log, "A10 unknown method")
    client.request("tools/delete")
    section(log, "A11 a tool that print()s to stdout")
    client.request("tools/call", {"name": "noisy_echo", "arguments": {"text": "hi"}})
    section(log, "A12 close stdin")
    log.append(f"   server exit code: {client.close()}")
    log.append("```")
    tools = reply["result"]["tools"] if reply else []
    log += ["", "Tool definitions as the server advertises them:", "", "```json"]
    log.append(json.dumps(tools, ensure_ascii=False, indent=1)[:3000])
    log.append("```")


def part_b(log):
    log += ["", "## Part B: protocol version negotiation", ""]
    for version in ["2024-11-05", "2025-11-25", "1999-01-01"]:
        scratch: list[str] = []
        client = RawClient(scratch)
        reply = client.initialize(version)
        client.close()
        result = (reply or {}).get("result", {})
        log.append(
            f"- client asks {version} -> server answers {result.get('protocolVersion')}, "
            f"capabilities={json.dumps(result.get('capabilities'))}, serverInfo={result.get('serverInfo')}"
        )


async def sdk_session(log):
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)], env=ENV)
    async with (
        stdio_client(params) as (read, write),
        ClientSession(read, write) as session,
    ):
        init = await session.initialize()
        tools = await session.list_tools()
        result = await session.call_tool("find_symbol", {"name": "Client.send"})
        bad = await session.call_tool("get_callers", {"qualname": "httpx.Client.fetch"})
        try:
            noisy = await asyncio.wait_for(
                session.call_tool("noisy_echo", {"text": "hi"}), 15
            )
            after = await asyncio.wait_for(
                session.call_tool("find_symbol", {"name": "_merge_url"}), 15
            )
            noisy_line = (
                f"isError={noisy.isError}; next call still works: {not after.isError}"
            )
        except Exception as e:  # noqa: BLE001 - record what the SDK does with a polluted stream
            noisy_line = f"{type(e).__name__}: {str(e)[:160]}"
        log += [
            f"- initialize -> protocol {init.protocolVersion}, server {init.serverInfo.name}",
            f"- list_tools -> {[t.name for t in tools.tools]}",
            f"- call_tool find_symbol -> isError={result.isError}, structuredContent={json.dumps(result.structuredContent)[:200]}",
            f"- call_tool get_callers(unknown) -> isError={bad.isError}, text={bad.content[0].text[:160]!r}",
            f"- call_tool noisy_echo (prints to stdout) -> {noisy_line}",
        ]


def part_c(log):
    log += ["", "## Part C: the same calls through the SDK client", ""]
    asyncio.run(sdk_session(log))


def main():
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    log = [f"# 12b MCP protocol by hand ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)", ""]
    part_a(log)
    part_b(log)
    part_c(log)
    REPORT_PATH.write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §2) ===
# 1. request、response、notification 三种消息怎么区分? notifications/initialized 为什么不需要回复?
# 2. 工具执行出错时, 为什么 MCP 把错误放在 result 里(isError: true), 而不是 JSON-RPC 的 error 里?
# 3. Tools、Resources、Prompts 分别由谁决定使用(模型 / 应用 / 用户)? 代码库助手里各举一个例子
# 4. A11 里工具往 stdout 打印了一行, 客户端看到了什么? 换成 HTTP transport 还会有这个问题吗?
# 5. 版本协商时服务端不支持客户端的版本, 会怎么回? 客户端该怎么办?
