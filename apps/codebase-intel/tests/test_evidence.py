"""Evidence rows are checked against the repository: a definition line, another line, a doc, or nothing there."""

from codebase_intel.domain.answer import parse_evidence
from codebase_intel.runtime.repos import BUILTIN_ID, check_evidence

ANSWER = """结论如下。

| 结论 | 证据 | 可信程度 |
|---|---|---|
| `Client.send` 的定义 | httpx/_client.py:879 | 确认 |
| `Client.request` 调用 `send` | 调用处 httpx/_client.py:880 | 确认 |
| 一个编造的位置 | httpx/_client.py:99999 | 确认 |
| 不存在的文件 | httpx/_nope.py:1 | 推测 |
| 超时的默认值 | docs/advanced/timeouts.md | 确认 |
| 编造的文档 | docs/nope.md | 需要验证 |
| 没有位置 | 动态调用, 无法静态确定 | 需要验证 |
"""


def test_each_location_is_checked(env_factory):
    env = env_factory(auth=False)
    rows = check_evidence(env.repos.index(BUILTIN_ID), parse_evidence(ANSWER))
    assert [(r.location, r.location_status) for r in rows] == [
        ("httpx/_client.py:879", "definition"),
        ("httpx/_client.py:880", "line"),
        ("httpx/_client.py:99999", "missing"),
        ("httpx/_nope.py:1", "missing"),
        ("docs/advanced/timeouts.md", "doc"),
        ("docs/nope.md", "missing"),
        (None, None),
    ]
    assert [r.confidence for r in rows][:3] == ["confirmed"] * 3, (
        "the label is kept; the check sits next to it"
    )
