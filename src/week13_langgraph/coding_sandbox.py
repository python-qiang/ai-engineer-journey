"""
coding_sandbox.py - 13g 写代码任务的沙箱: 5 道 httpx 小改动题、只能在副本里读写的文件工具、隐藏测试

5 道题各有一个容易漏的地方: c1 改名要改全部调用点和 import; c2 Timeout 有 4 种写法; c3 同步和异步共用基类;
c4 header 值有好几个入口(__setitem__ 不走公共的规范化函数); c5 同步和异步各有一份重定向循环。

每次运行把 httpx 包复制到 devenv_temp/sandboxes/13g/<key>/httpx, 文件工具只能读写这个副本里已有的 .py 文件
(路径越界、新建文件都报业务错误)。Agent 不能执行代码: 执行要隔离环境, 留给第 15 周 15c;
验收用这里写死的隐藏测试(hidden test, Agent 看不到), 由脚本在子进程里跑。
"""

import difflib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from framework.tools import BusinessError
from week12_agent_mcp.adapters import payload
from week12_agent_mcp.codebase_tools import ensure_repo

ROOT = Path(__file__).resolve().parents[2]
SANDBOX_DIR = ROOT / "devenv_temp" / "sandboxes" / "13g"
ORIGINAL = ensure_repo() / "httpx"
MAX_READ_LINES = 120
MAX_GREP = 40
MAX_DIFF_CHARS = 8000

_PRELUDE = """
import pathlib, sys
import httpx
assert pathlib.Path(httpx.__file__).resolve().is_relative_to(pathlib.Path.cwd().resolve()), httpx.__file__
def raises(f, exc=ValueError):
    try:
        f()
    except exc:
        return True
    return False
"""

CODING_TASKS = [
    {
        "id": "c1",
        "kind": "rename",
        "instruction": (
            "把 httpx/_utils.py 里的函数 primitive_value_to_str 改名为 primitive_to_str, "
            "所有用到它的地方(包括 import)都要改过来; 不要保留旧名字的别名, 不要改其他逻辑。"
        ),
        "expected_files": {
            "httpx/_utils.py",
            "httpx/_content.py",
            "httpx/_multipart.py",
            "httpx/_urls.py",
        },
        "hidden_test": """
import subprocess
from httpx._utils import primitive_to_str
import httpx._utils as u
assert not hasattr(u, "primitive_value_to_str")
left = subprocess.run(["grep", "-rnw", "primitive_value_to_str", "httpx"], capture_output=True, text=True).stdout
assert not left, left
assert str(httpx.QueryParams({"a": 1, "b": True, "c": None})) == "a=1&b=true&c="
assert httpx.URL("http://x/").copy_add_param("n", 2).query == b"n=2"
assert httpx.Request("POST", "http://x/", data={"a": 1, "b": [2, 3]}).content == b"a=1&b=2&b=3"
r = httpx.Request("POST", "http://x/", data={"n": 5}, files={"f": ("f.txt", b"x")})
assert b'name="n"' in r.read() and b"\\r\\n\\r\\n5\\r\\n" in r.read()
""",
    },
    {
        "id": "c2",
        "kind": "validation_branches",
        "instruction": (
            "让 httpx.Timeout 拒绝负数: connect / read / write / pool 任何一个最终是负数时抛 ValueError。"
            "None 和 0 照常可以用; Timeout 支持的所有写法(单个默认值、关键字参数、元组、传入另一个 Timeout)都要覆盖。"
        ),
        "expected_files": {"httpx/_config.py"},
        "hidden_test": """
assert raises(lambda: httpx.Timeout(-1))
assert raises(lambda: httpx.Timeout(5.0, connect=-1))
assert raises(lambda: httpx.Timeout(5.0, pool=-0.5))
assert raises(lambda: httpx.Timeout((1.0, -2.0)))
assert raises(lambda: httpx.Timeout((1.0, 2.0, 3.0, -4.0)))
assert raises(lambda: httpx.Timeout(connect=1.0, read=1.0, write=-1.0, pool=1.0))
assert raises(lambda: httpx.Client(timeout=-3))
t = httpx.Timeout(None)
assert t.connect is None and t.pool is None
assert httpx.Timeout(0).read == 0
assert httpx.Timeout(5.0, pool=None).pool is None
assert httpx.Timeout((1.0, 2.0)).as_dict() == {"connect": 1.0, "read": 2.0, "write": None, "pool": None}
assert httpx.Timeout(httpx.Timeout(3.0)).write == 3.0
assert httpx.Timeout(connect=None, read=1.0, write=2.0, pool=3.0).pool == 3.0
assert raises(lambda: httpx.Timeout(), ValueError)
""",
    },
    {
        "id": "c3",
        "kind": "shared_base",
        "instruction": (
            "让 httpx.Client 和 httpx.AsyncClient 在 max_redirects 是负数时抛 ValueError; 0 照常可以用"
            "(0 表示不跟随任何重定向, 现有的 TooManyRedirects 行为不能变)。"
        ),
        "expected_files": {"httpx/_client.py"},
        "hidden_test": """
assert raises(lambda: httpx.Client(max_redirects=-1))
assert raises(lambda: httpx.AsyncClient(max_redirects=-1))
assert httpx.Client(max_redirects=0).max_redirects == 0
assert httpx.AsyncClient(max_redirects=3).max_redirects == 3

def handler(request):
    if request.url.path == "/start":
        return httpx.Response(302, headers={"Location": "/end"})
    return httpx.Response(200, text="ok")

with httpx.Client(transport=httpx.MockTransport(handler), max_redirects=0) as c:
    assert raises(lambda: c.get("http://x/start", follow_redirects=True), httpx.TooManyRedirects)
with httpx.Client(transport=httpx.MockTransport(handler), max_redirects=1) as c:
    assert c.get("http://x/start", follow_redirects=True).text == "ok"
""",
    },
    {
        "id": "c4",
        "kind": "security_entry_points",
        "instruction": (
            "防止 header 注入: 让 httpx.Headers 拒绝包含 \\r 或 \\n 的 header 值, 抛 ValueError。str 和 bytes 的值都算; "
            "所有能把值放进 Headers 的入口(构造时传 dict 或 list、headers[key] = value、update(), 以及 Client / Request 的 headers 参数)都要覆盖; "
            "其他值(含空格、制表符、空字符串)照常可以用, 非 str / bytes 的值照旧抛 TypeError。"
        ),
        "expected_files": {"httpx/_models.py"},
        "hidden_test": """
for bad in ["x\\r\\ny", "x\\ny", "x\\ry", b"x\\r\\ny", b"a\\nb"]:
    assert raises(lambda: httpx.Headers({"a": bad})), bad
    assert raises(lambda: httpx.Headers([("a", bad)])), bad
h = httpx.Headers({"a": "ok"})
assert raises(lambda: h.__setitem__("b", "x\\r\\ny"))
assert raises(lambda: h.update({"c": "x\\ny"}))
assert raises(lambda: httpx.Request("GET", "http://x/", headers={"a": "v\\r\\nInjected: 1"}))
assert raises(lambda: httpx.Client(headers={"a": "x\\ny"}))
c = httpx.Client()
assert raises(lambda: c.headers.__setitem__("a", "x\\ny"))
assert httpx.Headers({"a": "x y\\tz"})["a"] == "x y\\tz"
assert httpx.Headers({"a": b"bytes ok"})["a"] == "bytes ok"
assert httpx.Headers({"a": ""})["a"] == ""
h["a"] = "2"
assert h["a"] == "2"
h2 = httpx.Headers()
h2["x"] = "café"
assert h2.raw == [(b"x", "café".encode("utf-8"))]
assert raises(lambda: httpx.Headers({"a": 1}), TypeError)
assert httpx.Response(200, headers=[("set-cookie", "a=1"), ("set-cookie", "b=2")]).headers.get_list("set-cookie") == ["a=1", "b=2"]
""",
    },
    {
        "id": "c5",
        "kind": "sync_async_twins",
        "instruction": (
            "在 httpx.Client 和 httpx.AsyncClient 跟随重定向时记一条 DEBUG 日志, 用 _client.py 里已有的 logger(名字是 httpx), "
            "内容是 `Redirecting from <原请求的 URL> to <重定向后的 URL>`(URL 用 str() 的完整形式)。"
            "只在真的跟随重定向(follow_redirects=True)时记; 不跟随时不记, 其他行为不变。"
        ),
        "expected_files": {"httpx/_client.py"},
        "hidden_test": """
import asyncio, logging
records = []
class Collect(logging.Handler):
    def emit(self, record):
        records.append((record.levelno, record.getMessage()))
log = logging.getLogger("httpx")
log.addHandler(Collect())
log.setLevel(logging.DEBUG)

def handler(request):
    if request.url.path == "/start":
        return httpx.Response(302, headers={"Location": "/end"})
    return httpx.Response(200, text="ok")

expected = (logging.DEBUG, "Redirecting from http://x/start to http://x/end")
with httpx.Client(transport=httpx.MockTransport(handler)) as c:
    assert c.get("http://x/start", follow_redirects=True).text == "ok"
assert expected in records, records
records.clear()

async def main():
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
        r = await c.get("http://x/start", follow_redirects=True)
        assert r.text == "ok" and len(r.history) == 1

asyncio.run(main())
assert expected in records, records
records.clear()
with httpx.Client(transport=httpx.MockTransport(handler)) as c:
    r = c.get("http://x/start")
    assert r.status_code == 302 and r.next_request is not None
assert not any("Redirecting" in m for _, m in records), records
""",
    },
]

# reference solutions, only used by Part A to prove each hidden test fails on the original and passes when solved
REFERENCE_EDITS = {
    "c2": [
        (
            "httpx/_config.py",
            "    def as_dict(self) -> dict[str, float | None]:",
            (
                "        for name in ('connect', 'read', 'write', 'pool'):\n"
                "            value = getattr(self, name)\n"
                "            if value is not None and value < 0:\n"
                "                raise ValueError(f'{name} timeout must not be negative')\n\n"
                "    def as_dict(self) -> dict[str, float | None]:"
            ),
        )
    ],
    "c3": [
        (
            "httpx/_client.py",
            "        self.max_redirects = max_redirects\n",
            (
                "        if max_redirects < 0:\n"
                "            raise ValueError('max_redirects must not be negative')\n"
                "        self.max_redirects = max_redirects\n"
            ),
        )
    ],
    "c4": [
        (
            "httpx/_models.py",
            (
                "    if isinstance(value, bytes):\n        return value\n    if not isinstance(value, str):\n"
                '        raise TypeError(f"Header value must be str or bytes, not {type(value)}")\n'
                '    return value.encode(encoding or "ascii")\n'
            ),
            (
                "    if isinstance(value, str):\n        value = value.encode(encoding or 'ascii')\n"
                "    elif not isinstance(value, bytes):\n"
                '        raise TypeError(f"Header value must be str or bytes, not {type(value)}")\n'
                "    if b'\\r' in value or b'\\n' in value:\n"
                "        raise ValueError('Header values must not contain CR or LF')\n"
                "    return value\n"
            ),
        ),
        (
            "httpx/_models.py",
            '        set_value = value.encode(self._encoding or "utf-8")\n',
            (
                '        set_value = value.encode(self._encoding or "utf-8")\n'
                "        if b'\\r' in set_value or b'\\n' in set_value:\n"
                "            raise ValueError('Header values must not contain CR or LF')\n"
            ),
        ),
    ],
    "c5": [
        (
            "httpx/_client.py",
            "                if follow_redirects:\n                    response.read()\n",
            (
                "                if follow_redirects:\n"
                "                    logger.debug('Redirecting from %s to %s', response.request.url, request.url)\n"
                "                    response.read()\n"
            ),
        ),
        (
            "httpx/_client.py",
            "                if follow_redirects:\n                    await response.aread()\n",
            (
                "                if follow_redirects:\n"
                "                    logger.debug('Redirecting from %s to %s', response.request.url, request.url)\n"
                "                    await response.aread()\n"
            ),
        ),
    ],
}


def make_sandbox(key: str) -> Path:
    root = SANDBOX_DIR / re.sub(r"[^A-Za-z0-9_.-]", "_", key)
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(ORIGINAL, root / "httpx")
    return root


def apply_reference(task_id: str, root: Path, first_only: bool = False):
    """first_only: apply just the first edit (c4 / c5 have two), to check that the hidden test catches a half fix."""
    if task_id == "c1":
        for path in (root / "httpx").glob("*.py"):
            text = path.read_text(encoding="utf-8")
            if "primitive_value_to_str" in text:
                path.write_text(
                    text.replace("primitive_value_to_str", "primitive_to_str"),
                    encoding="utf-8",
                )
        return
    edits = REFERENCE_EDITS[task_id]
    for rel, old, new in edits[:1] if first_only else edits:
        path = root / rel
        text = path.read_text(encoding="utf-8")
        assert text.count(old) == 1, (task_id, rel)
        path.write_text(text.replace(old, new), encoding="utf-8")


def run_hidden(task: dict, root: Path) -> dict:
    """Run the hidden test in a child process with the sandbox first on sys.path."""
    env = {**os.environ, "PYTHONPATH": str(root)}
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _PRELUDE + task["hidden_test"]],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"passed": False, "output": "timeout"}
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-3:]
    return {"passed": proc.returncode == 0, "output": "\n".join(tail)}


def changed_files(root: Path) -> list[str]:
    out = []
    for path in sorted((root / "httpx").rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if path.read_bytes() != (ORIGINAL.parent / rel).read_bytes():
            out.append(rel)
    return out


def diff_text(root: Path) -> str:
    chunks = []
    for rel in changed_files(root):
        before = (ORIGINAL.parent / rel).read_text(encoding="utf-8").splitlines(True)
        after = (root / rel).read_text(encoding="utf-8").splitlines(True)
        chunks.append("".join(difflib.unified_diff(before, after, rel, rel, n=2)))
    return "".join(chunks)


# ---------- tools ----------
class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GrepArgs(Strict):
    pattern: str = Field(
        description="Python 正则表达式, 在 httpx/ 下所有 .py 文件里逐行搜索"
    )


class ReadArgs(Strict):
    path: str = Field(description="相对路径, 如 httpx/_config.py")
    start: int = Field(1, ge=1, description="起始行号(从 1 开始)")
    end: int | None = Field(
        None, description=f"结束行号(含), 不填就读 {MAX_READ_LINES} 行"
    )


class EditArgs(Strict):
    path: str = Field(description="相对路径, 如 httpx/_config.py")
    old: str = Field(
        description="要替换的原文, 必须和文件内容逐字一致(含缩进)且在文件里只出现一次"
    )
    new: str = Field(description="替换后的内容")


class NoArgs(Strict):
    pass


def _resolve(root: Path, rel: str) -> Path:
    base = (root / "httpx").resolve()
    path = (root / rel).resolve()
    if not path.is_relative_to(base) or path.suffix != ".py":
        raise BusinessError(f"path {rel!r} is outside httpx/ or not a .py file")
    if not path.exists():
        raise BusinessError(f"{rel!r} does not exist; creating files is not allowed")
    return path


def sandbox_tools(root: Path, writable: bool) -> list[StructuredTool]:
    def grep(pattern: str) -> str:
        try:
            regex = re.compile(pattern)
        except re.error as e:
            raise BusinessError(f"invalid regex: {e}") from e
        hits = []
        for path in sorted((root / "httpx").rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if regex.search(line):
                    hits.append(f"{rel}:{n}: {line.strip()[:160]}")
        return payload(
            {"matches": hits[:MAX_GREP], "total": len(hits)}
            if hits
            else {"matches": [], "total": 0}
        )

    def read_file(path: str, start: int = 1, end: int | None = None) -> str:
        lines = _resolve(root, path).read_text(encoding="utf-8").splitlines()
        end = min(
            end or start + MAX_READ_LINES - 1, start + MAX_READ_LINES - 1, len(lines)
        )
        shown = [f"{n:5d}  {lines[n - 1]}" for n in range(start, end + 1)]
        return payload(
            {
                "path": path,
                "lines": f"{start}-{end} of {len(lines)}",
                "text": "\n".join(shown),
            }
        )

    def edit_file(path: str, old: str, new: str) -> str:
        target = _resolve(root, path)
        text = target.read_text(encoding="utf-8")
        count = text.count(old)
        if count != 1:
            raise BusinessError(
                f"old text found {count} times in {path}; it must match exactly once (copy it from read_file, without the line numbers)"
            )
        target.write_text(text.replace(old, new), encoding="utf-8")
        return payload({"edited": path})

    def show_diff() -> str:
        text = diff_text(root)
        return json.dumps(
            {
                "ok": True,
                "diff": text[:MAX_DIFF_CHARS] or "(no changes)",
                "truncated": len(text) > MAX_DIFF_CHARS,
            },
            ensure_ascii=False,
        )

    specs = [
        (
            grep,
            GrepArgs,
            "在沙箱里的 httpx/ 源码中按正则逐行搜索, 返回 文件:行号: 内容(最多 40 条)。找所有用到某个名字的地方时用它。",
        ),
        (
            read_file,
            ReadArgs,
            f"读沙箱里一个 .py 文件的若干行(带行号, 一次最多 {MAX_READ_LINES} 行)。",
        ),
        (show_diff, NoArgs, "显示目前对 httpx/ 做的全部改动(unified diff)。"),
    ]
    if writable:
        specs.insert(
            2,
            (
                edit_file,
                EditArgs,
                "修改沙箱里的一个已有 .py 文件: 把只出现一次的 old 原文替换成 new。不能新建文件。",
            ),
        )
    return [
        StructuredTool.from_function(
            func=f, name=f.__name__, description=d, args_schema=a
        )
        for f, a, d in specs
    ]
