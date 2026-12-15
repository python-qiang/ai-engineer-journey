"""
code_tools.py - the code-base tools the agent calls (one business function each; LangChain / MCP wrap them)

- search_docs: docs search, dense top-10 -> LLM listwise rerank -> top-k
- find_symbol / read_source: find definitions, read source with line numbers (long bodies truncated)
- get_callers / get_callees / get_impact: the call graph, every edge labelled confirmed / inferred / unresolved

An unknown symbol raises BusinessError (told to the model, never retried) with the closest candidate names.
"""

import os
import threading
from functools import cache, partial
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..domain.callgraph import CONFIRMED, INFERRED, UNRESOLVED, CallGraph
from ..domain.corpus import build_chunks, ensure_repo
from .embeddings import embed_many
from .errors import BusinessError
from .rerank import is_cached, listwise_rerank

SEARCH_DEPTH = 10
# rankings already cached under an earlier model are reused; new queries go to the last model.
# RERANK_MODEL (19c) replaces the list with one model, e.g. "openai/gpt-4.1-mini" on another platform
DOCS_RERANKER = (
    [os.environ["RERANK_MODEL"]]
    if os.environ.get("RERANK_MODEL")
    else ["ark/doubao-seed-2.1-lite", "scnet/SCNet-Max"]
)
MAX_SOURCE_LINES = 60
MAX_LIST = 15
_lock = threading.Lock()


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchDocsArgs(Strict):
    query: str = Field(
        description="检索 httpx 官方文档和 CHANGELOG 的查询, 用英文效果最好"
    )
    top_k: int = Field(3, ge=1, le=5, description="返回几段, 1-5")


class FindSymbolArgs(Strict):
    name: str = Field(
        description="函数 / 类 / 方法名, 可以只写一部分, 如 send、Client.send、BaseTransport"
    )


class QualnameArgs(Strict):
    qualname: str = Field(
        description="完整限定名(qualified name), 如 httpx._client.Client.send; 不知道时先用 find_symbol 查"
    )


class ImpactArgs(QualnameArgs):
    depth: int = Field(2, ge=1, le=3, description="沿调用者往上找几跳, 1-3")
    include_inferred: bool = Field(
        False,
        description="是否把只能推测(inferred)的调用边也算进去; 默认只算静态分析能确认的",
    )


def top_indices(scores: np.ndarray, k: int) -> list[int]:
    return [int(i) for i in np.argsort(-scores, kind="stable")[:k]]


@cache
def _graph() -> CallGraph:
    return CallGraph(ensure_repo() / "httpx")


@cache
def _doc_index():
    chunks = build_chunks()
    matrix = np.array(embed_many([c.text for c in chunks]))
    return chunks, matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def _definition(qualname: str, graph: CallGraph | None = None):
    graph = graph or _graph()
    if qualname not in graph.defs:
        hint = [
            m["qualname"] for m in find_symbol(qualname.rsplit(".", 1)[-1], graph=graph)
        ][:5]
        raise BusinessError(
            f"unknown qualname {qualname!r}; closest matches: {hint or 'none'}"
        )
    return graph.defs[qualname]


def search_docs(query: str, top_k: int = 3) -> list[dict]:
    with _lock:
        chunks, matrix = _doc_index()
        vector = np.array(embed_many([query])[0])
    candidates = top_indices(matrix @ (vector / np.linalg.norm(vector)), SEARCH_DEPTH)
    texts = [chunks[i].text for i in candidates]
    model = next(
        (m for m in DOCS_RERANKER[:-1] if is_cached(query, texts, m)),
        DOCS_RERANKER[-1],
    )
    order = listwise_rerank(query, texts, model)
    ranked = [candidates[i] for i in order[:top_k]]
    return [
        {
            "source": chunks[i].metadata.get("source"),
            "section": chunks[i].metadata.get("section"),
            "text": chunks[i].text,
        }
        for i in ranked
    ]


def find_symbol(name: str, graph: CallGraph | None = None) -> list[dict]:
    needle = name.strip().lower()
    graph = graph or _graph()
    rows = [
        (d.qualname, "method" if d.cls else "function", f"{d.path}:{d.lineno}")
        for d in graph.defs.values()
    ] + [
        (c.qualname, "class", c.module.replace(".", "/") + ".py")
        for c in graph.classes.values()
    ]
    exact = [r for r in rows if r[0].lower().endswith("." + needle)]
    partial = [r for r in rows if needle in r[0].lower() and r not in exact]
    return [
        {"qualname": q, "kind": kind, "location": loc}
        for q, kind, loc in (exact + partial)[:MAX_LIST]
    ]


def read_source(qualname: str, graph: CallGraph | None = None) -> dict[str, Any]:
    d = _definition(qualname, graph)
    lines = d.source.splitlines()
    shown = [
        f"{d.lineno + n:5d}  {line}" for n, line in enumerate(lines[:MAX_SOURCE_LINES])
    ]
    return {
        "qualname": d.qualname,
        "location": f"{d.path}:{d.lineno}-{d.end_lineno}",
        "source": "\n".join(shown),
        "truncated": len(lines) > MAX_SOURCE_LINES,
    }


def get_callers(qualname: str, graph: CallGraph | None = None) -> list[dict]:
    _definition(qualname, graph)
    found = (graph or _graph()).callers(qualname, labels=(CONFIRMED, INFERRED))
    rows = [
        {"caller": caller, "label": e.label, "line": e.lineno, "expr": e.expr}
        for caller, edges in sorted(found.items())
        for e in edges[:1]
    ]
    return rows[: MAX_LIST * 2]


def get_callees(qualname: str, graph: CallGraph | None = None) -> list[dict]:
    _definition(qualname, graph)
    rows = []
    for e in (graph or _graph()).callees(qualname):
        row = {"expr": e.expr, "label": e.label, "line": e.lineno}
        if e.label == UNRESOLVED:
            row["reason"] = e.reason
        else:
            row["callees"] = e.callees[:5]
        rows.append(row)
    return rows


def get_impact(
    qualname: str,
    depth: int = 2,
    include_inferred: bool = False,
    graph: CallGraph | None = None,
) -> dict[str, Any]:
    _definition(qualname, graph)
    labels = (CONFIRMED, INFERRED) if include_inferred else (CONFIRMED,)
    hops = (graph or _graph()).impact(qualname, depth=depth, labels=labels)
    by_hop: dict[int, list[str]] = {}
    for caller, hop in sorted(hops.items()):
        by_hop.setdefault(hop, []).append(caller)
    return {
        "qualname": qualname,
        "labels_used": list(labels),
        "affected_by_hop": {str(h): names for h, names in sorted(by_hop.items())},
        "total": len(hops),
    }


# name -> (function, args model, description); the descriptions are what the model sees
TOOLS = {
    "search_docs": (
        search_docs,
        SearchDocsArgs,
        (
            "检索 httpx 的官方文档和 CHANGELOG, 返回最相关的几段原文和出处。"
            "问用法、参数默认值、版本变化时用; 问代码里谁调用谁时不要用它, 用调用图工具。"
        ),
    ),
    "find_symbol": (
        find_symbol,
        FindSymbolArgs,
        (
            "按名字在 httpx 源码里查找函数 / 类 / 方法的定义, 返回完整限定名和文件位置。"
            "其他代码工具都要完整限定名, 不确定时先调用它。"
        ),
    ),
    "read_source": (
        read_source,
        QualnameArgs,
        f"读取一个函数 / 方法的源码(带行号, 超过 {MAX_SOURCE_LINES} 行会截断); 类本身不能读, 请读它的方法。",
    ),
    "get_callers": (
        get_callers,
        QualnameArgs,
        (
            "列出直接调用某个函数 / 方法的代码(谁调用了它)。label=confirmed 是静态分析能确认的,"
            " inferred 是按方法名或类型注解推测的, 回答时要区分。"
        ),
    ),
    "get_callees": (
        get_callees,
        QualnameArgs,
        "列出某个函数 / 方法内部调用了什么。label=unresolved 表示动态调用(回调、运行时属性), 静态分析无法确定目标。",
    ),
    "get_impact": (
        get_impact,
        ImpactArgs,
        "变更影响分析: 沿调用者往上找 depth 跳, 列出修改这个函数可能影响到的代码, 按跳数分组。",
    ),
}
CODE_TOOLS = ("find_symbol", "read_source", "get_callers", "get_callees", "get_impact")


def code_tools_for(graph: CallGraph, name: str) -> dict:
    """The five code tools bound to another repository's call graph, same shape as TOOLS.
    Descriptions say `name` where TOOLS says httpx; search_docs stays httpx-only (its index is the httpx docs)."""
    return {
        tool: (
            partial(TOOLS[tool][0], graph=graph),
            TOOLS[tool][1],
            TOOLS[tool][2].replace("httpx", name),
        )
        for tool in CODE_TOOLS
    }
