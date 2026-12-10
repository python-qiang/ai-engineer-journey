"""
mini_server.py - 12b 用的最小 MCP Server(stdio): 2 个代码库工具 + 1 个故意往 stdout 打印的工具 + 资源 + 提示词模板

12b 不用 SDK 的客户端, 直接对这个进程的 stdin / stdout 收发 JSON-RPC 消息, 看协议本身长什么样。
正式的代码库 Server 在 12c 的 codebase_server.py。

运行: python mini_server.py   (一般不手动运行, 由 12b 作为子进程启动)
"""

from mcp.server.fastmcp import FastMCP

from week12_agent_mcp import codebase_tools as ct

mcp = FastMCP(
    "httpx-mini",
    instructions="Look up definitions and callers in the httpx 0.29.0 source code.",
)


@mcp.tool()
def find_symbol(name: str) -> list[dict]:
    """按名字在 httpx 源码里查找函数 / 类 / 方法的定义, 返回完整限定名和文件位置。"""
    return ct.find_symbol(name)


@mcp.tool()
def get_callers(qualname: str) -> list[dict]:
    """列出直接调用某个函数 / 方法的代码; label=confirmed 是静态分析确认的, inferred 是推测的。"""
    return ct.get_callers(qualname)


@mcp.tool()
def noisy_echo(text: str) -> str:
    """Echo the text back; it also print()s to stdout, which a stdio server must never do."""
    print(f"debug: echo {text}", flush=True)
    return text


@mcp.resource("httpx://version", mime_type="text/plain")
def version() -> str:
    """Which httpx release this server indexes."""
    return "httpx 0.29.0"


@mcp.resource("source://{qualname}", mime_type="text/x-python")
def source(qualname: str) -> str:
    """Source code of one function or method, with line numbers."""
    return ct.read_source(qualname)["source"]


@mcp.prompt()
def explain_callers(qualname: str) -> str:
    """Ask the model to explain who calls a function and how sure we are."""
    return f"请用 get_callers 查 {qualname} 的调用者, 按 confirmed / inferred 分组列出, 并说明推测的依据。"


if __name__ == "__main__":
    mcp.run("stdio")
