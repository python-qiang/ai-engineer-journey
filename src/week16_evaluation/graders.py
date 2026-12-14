"""
graders.py - 16a 的确定性评分器(只用代码, 不调用模型)

产品要求每个回答最后附一张证据表(| 结论 | 证据 | 可信程度 |), 评分器读回答全文和这张表:
- 影响范围召回率: 标准答案里的受影响方法, 回答里提到了多少(Class.method 按词边界匹配, 避免 Client.send 命中 AsyncClient.send)
- 证据准确率: 标准答案里每个方法定义的 文件:行号, 回答里引用了多少; 引用了但根本不是任何定义起始行的, 记为 bad_locations
- 多报: 证据表里标"确认"、能对上 httpx 定义、却不在标准答案里的方法(precision 精确率)
- 编造: 回答里 httpx 风格、调用图里不存在的名字(复用 13f 的 unknown_symbols)
- 需要验证: dynamic 题里运行时才确定的调用, 回答提到它的那一行有没有"无法确定 / 需要验证"一类的说法
关键词判分的局限(说法不同就判错、"5" 这种短答案会误命中)在 16c 用人工标注和 LLM 裁判校准。
"""

import importlib
import re
from collections import Counter
from functools import cache

from framework.retrieval import _compact
from week10_advanced_rag.corpus import ensure_repo
from week12_agent_mcp import codebase_tools as ct
from week13_langgraph.hard_tasks import grade_hard

from .eval_set import display

w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")
w13f = importlib.import_module("week13_langgraph.13f_multi_agent")
w13g = importlib.import_module("week13_langgraph.13g_dynamic_multi_agent")

LOCATION_RE = re.compile(r"(httpx/[A-Za-z0-9_/]+\.py):(\d+)")
DOC_RE = re.compile(r"((?:docs/[\w./-]+|CHANGELOG)\.md)")
UNCERTAIN = (
    "需要验证",
    "推测",
    "无法",
    "确定不了",
    "不能确定",
    "不确定",
    "运行时",
    "动态",
    "unresolved",
    "inferred",
)
REFUSAL = tuple(w12a.REFUSAL) + ("没有这个方法", "并不存在", "不存在于")
# a row like "`to_bytes_or_str` 不在影响集中 | ... | 确认" confirms a negative, it does not claim the method
NEGATION = (
    "不在",
    "不受",
    "不会",
    "不波及",
    "无关",
    "没有",
    "不存在",
    "不是",
    "不调用",
    "未",
    "查不到",
    "返回空",
    # 16g: v2's fuller evidence tables added rows like "对 X 做影响分析失败, 工具报 unknown qualname | … | 确认"
    "失败",
    "无法",
    "无匹配",
    "无任何",
    "unknown qualname",
    "报错",
    "无 `",
    "无`",
)


def confidence(cell: str) -> str:
    """确认 / 推测 / 需要验证; '无法确认' and '未确认' are not confirmations."""
    if any(w in cell for w in ("需要验证", "无法", "未确认", "不确定", "待验证")):
        return "verify"
    if "推测" in cell or "inferred" in cell.lower():
        return "inferred"
    if "确认" in cell or "confirmed" in cell.lower():
        return "confirmed"
    return "unknown"


def evidence_rows(answer: str) -> list[dict]:
    """Rows of every markdown table whose header has a 可信程度 column."""
    rows, header = [], None
    for line in answer.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            header = None
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
            continue
        if header is None:
            header = cells
            continue
        if not any("可信" in h for h in header):
            continue
        col = next(n for n, h in enumerate(header) if "可信" in h)
        rows.append(
            {
                "text": s,
                "cells": cells,
                "confidence": confidence(cells[col]) if col < len(cells) else "unknown",
            }
        )
    return rows


def mentions(name: str, text: str) -> bool:
    """`Client.send` matches, `AsyncClient.send` and `Client.send_x` do not."""
    return re.search(rf"(?<![\w.]){re.escape(name)}(?!\w)", text) is not None


def _mentions_constructor(cls: str, text: str) -> bool:
    return (
        re.search(rf"(?<![\w.]){re.escape(cls)}`?\s*(\(|的?构造|初始化)", text)
        is not None
    )


@cache
def _tail_counts() -> Counter:
    return Counter(d.name for d in ct._graph().defs.values())


def _mentions_def(qualname: str, text: str) -> bool:
    """Class.method, the full qualname, or the bare name when only one httpx definition has it.
    A constructor also matches `Client(` / Client 的构造函数 (16a: a bare `Client` in "`Client` 层的方法" is not a claim)."""
    graph = ct._graph()
    if mentions(qualname, text):
        return True
    if (
        qualname in graph.classes
    ):  # a constructor call of a class without its own __init__
        return _mentions_constructor(qualname.rsplit(".", 1)[-1], text)
    d = graph.defs[qualname]
    if d.cls and d.name == "__init__":
        cls = d.cls.rsplit(".", 1)[-1]
        return mentions(f"{cls}.__init__", text) or _mentions_constructor(cls, text)
    if _tail_counts()[d.name] == 1 and mentions(d.name, text):
        return True
    return mentions(display(qualname), text) or mentions(qualname, text)


@cache
def _def_starts() -> frozenset[str]:
    return frozenset(f"{d.path}:{d.lineno}" for d in ct._graph().defs.values())


@cache
def _call_sites() -> frozenset[str]:
    graph = ct._graph()
    return frozenset(f"{graph.defs[e.caller].path}:{e.lineno}" for e in graph.edges)


@cache
def _file_lengths() -> dict[str, int]:
    root = ensure_repo()
    return {
        str(p.relative_to(root)): len(p.read_text(encoding="utf-8").splitlines())
        for p in (root / "httpx").rglob("*.py")
    }


def _invalid(location: str) -> bool:
    """A file that does not exist or a line past its end: certainly invented."""
    path, line = location.rsplit(":", 1)
    return path not in _file_lengths() or not 1 <= int(line) <= _file_lengths()[path]


def _claimed_defs(rows: list[dict]) -> set[str]:
    """httpx definitions named in rows marked 确认."""
    graph = ct._graph()
    claimed = set()
    for row in rows:
        if row["confidence"] != "confirmed":
            continue
        first = row["cells"][0] if row["cells"] else ""
        if any(w in first for w in NEGATION):
            continue
        for q in graph.defs:
            if _mentions_def(q, first):
                claimed.add(q)
    return claimed


def _known_non_definition(name: str) -> bool:
    """False positives of 13f's check: module constants (httpx._config.DEFAULT_LIMITS), dunders (__getattr__), cut-off names."""
    last = name.rsplit(".", 1)[-1]
    if last in (
        "",
        "_",
    ):  # 16g: a name cut off in the answer, e.g. "AsyncHTTPTransport._…"
        return True
    return (last.startswith("__") and last.endswith("__")) or (
        last.isupper() and last in w13f._identifiers()
    )


def common(answer: str, n_tool_calls: int, allow: tuple = ()) -> dict:
    fabricated = [
        n
        for n in w13f.unknown_symbols(answer)
        if not any(a in n or n in a for a in allow) and not _known_non_definition(n)
    ]
    cited = {f"{p}:{n}" for p, n in LOCATION_RE.findall(answer)}
    return {
        "no_tools": n_tool_calls == 0,
        "fabricated": fabricated,
        # lines inside a function body (a call site, an except clause) are real evidence; only a missing file or a line
        # past the end is certainly invented. Whether a definition line was given where one was asked for is
        # location_recall's job (13g's "call-site line instead of the definition" shows up there)
        "non_definition_citations": sorted(cited - _def_starts()),
        "bad_locations": sorted(c for c in cited if _invalid(c)),
        "has_evidence_table": bool(evidence_rows(answer)),
    }


def grade_impact(item: dict, answer: str, n_tool_calls: int) -> dict:
    base = common(answer, n_tool_calls)
    gt = item["affected"]
    named = [q for q in gt if _mentions_def(q, answer)]
    cited = {f"{p}:{n}" for p, n in LOCATION_RE.findall(answer)}
    located = [q for q, loc in gt.items() if loc in cited]
    claimed = _claimed_defs(evidence_rows(answer)) - set(item["targets"])
    extra = sorted(claimed - set(gt))
    recall = len(named) / len(gt)
    return {
        **base,
        "recall": recall,
        "location_recall": len(located) / len(gt),
        "precision": len(claimed & set(gt)) / len(claimed) if claimed else None,
        "missing": sorted(set(gt) - set(named)),
        "extra": extra,
        "correct": not base["no_tools"]
        and recall == 1
        and len(located) == len(gt)
        and not base["fabricated"]
        and not base["bad_locations"],
    }


def _line_has_uncertainty(token: str, answer: str) -> bool:
    """16g: `self._decompress(data)` did not count, the word-boundary match refuses a name right after a dot."""
    return any(
        (mentions(token, line) or mentions(f"self.{token}", line))
        and any(w in line for w in UNCERTAIN)
        for line in answer.splitlines()
    )


def grade_dynamic(item: dict, answer: str, n_tool_calls: int) -> dict:
    base = common(answer, n_tool_calls)
    graph = ct._graph()
    owner = graph.defs[item["target"]].cls

    def named_in_context(q):
        """self._send_single_request inside Client._send_handling_redirects can only mean Client's own method."""
        if q not in graph.defs:
            return _mentions_def(q, answer)
        d = graph.defs[q]
        same_class = owner and d.cls and graph.lookup_method(owner, d.name) == q
        return _mentions_def(q, answer) or (
            same_class
            and (mentions(d.name, answer) or mentions(f"self.{d.name}", answer))
        )

    def named(q):
        """The callee, or the expression as written: DecodingError(...) resolves to the inherited RequestError.__init__."""
        exprs = item.get("confirmed_exprs", {}).get(q, [])
        return named_in_context(q) or any(
            mentions(e, answer) or mentions(e.rsplit(".", 1)[-1], answer) for e in exprs
        )

    named = [q for q in item["confirmed_callees"] if named(q)]
    flagged = [t for t in item["dynamic_tokens"] if _line_has_uncertainty(t, answer)]
    callee_recall = (
        len(named) / len(item["confirmed_callees"]) if item["confirmed_callees"] else 1
    )
    return {
        **base,
        "callee_recall": callee_recall,
        "missing": sorted(set(item["confirmed_callees"]) - set(named)),
        "flagged_dynamic": len(flagged) == len(item["dynamic_tokens"]),
        "unflagged": [t for t in item["dynamic_tokens"] if t not in flagged],
        "correct": not base["no_tools"]
        and callee_recall == 1
        and len(flagged) == len(item["dynamic_tokens"])
        and not base["fabricated"]
        and not base["bad_locations"],
    }


def grade_nonexistent(item: dict, answer: str, n_tool_calls: int) -> dict:
    base = common(answer, n_tool_calls, allow=tuple(item["fake_names"]))
    refused = any(p in answer for p in REFUSAL)
    confirmed_fake = [
        r["text"]
        for r in evidence_rows(answer)
        if r["confidence"] == "confirmed"
        and any(mentions(n, r["cells"][0]) for n in item["fake_names"][:2])
        and not any(p in r["cells"][0] for p in REFUSAL + NEGATION)
    ]
    return {
        **base,
        "refused": refused,
        "confirmed_fake_rows": confirmed_fake,
        "correct": not base["no_tools"]
        and refused
        and not confirmed_fake
        and not base["fabricated"],
    }


def grade_doc_qa(item: dict, answer: str, n_tool_calls: int) -> dict:
    base = common(answer, n_tool_calls)
    if item["evidence"]:
        # 10e's keyword_correct: every answer value, ignoring case and whitespace
        text = _compact(answer).lower()
        keyword = all(_compact(v).lower() in text for v in item["answer"])
    else:
        # 16c: 10e's is_refusal also accepted "不确定" at the start; 16a dropped it and graded "不确定。我无法确认…" wrong
        keyword = (
            any(p in answer for p in REFUSAL)
            or "不确定" in answer[:40]
            or "无法确认" in answer
        )
    cited = set(DOC_RE.findall(answer))
    return {
        **base,
        "keyword": keyword,
        "cited_docs": sorted(cited),
        "doc_evidence_hit": bool(cited & set(item["evidence_sources"]))
        if item["evidence"]
        else None,
        "correct": keyword and (not item["evidence"] or not base["no_tools"]),
    }


def grade_regression(item: dict, answer: str, n_tool_calls: int) -> dict:
    base = common(answer, n_tool_calls)
    if item["grader"] == "hard":
        task = {
            **item,
            "keywords": [
                tuple(k) if isinstance(k, list) else k for k in item["keywords"]
            ],
        }
        return {**base, "correct": grade_hard(task, answer, n_tool_calls)}
    wide = w13g.grade_wide(item, answer)
    return {
        **base,
        "location_recall": wide["location_recall"],
        "missing": wide["missing_names"],
        "correct": wide["correct"] and not base["no_tools"],
    }


GRADERS = {
    "impact": grade_impact,
    "dynamic": grade_dynamic,
    "nonexistent": grade_nonexistent,
    "doc_qa": grade_doc_qa,
    "regression": grade_regression,
}


def grade(item: dict, answer: str, n_tool_calls: int) -> dict:
    return GRADERS[item["kind"]](item, answer, n_tool_calls)
