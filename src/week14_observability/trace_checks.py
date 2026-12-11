"""
trace_checks.py - 不需要标准答案、只看"回答 + trace"的检查(14e 在线评估用, 第 15 / 16 周复用)

每个检查输入最终回答和这次运行的 span(14a 的 SpanTracer 存下的 dict: kind / name / outputs / error),
返回 (通过与否, 说明)。它们查的是"回答和证据对不对得上", 不判断答案是否正确。
"""

import importlib
import re

w13f = importlib.import_module("week13_langgraph.13f_multi_agent")

_UNKNOWN = re.compile(r"unknown qualname '([^']+)'")
_FILE_LINE = re.compile(r"([A-Za-z_][\w/]*\.py):(\d+)")
_CN_LINE = re.compile(r"第\s*(\d+)\s*行")
TOOL_NAMES = (
    "search_docs",
    "find_symbol",
    "read_source",
    "get_callers",
    "get_callees",
    "get_impact",
)


def _tool_spans(spans):
    return [s for s in spans if s["kind"] == "tool"]


def _tool_text(spans) -> str:
    return "\n".join(
        str(s.get("outputs") or "") + str(s.get("error") or "")
        for s in _tool_spans(spans)
    )


def check_symbols_exist(answer, spans):
    bad = w13f.unknown_symbols(answer)
    return not bad, f"symbols not in httpx: {bad}" if bad else "ok"


def check_rejected_names(answer, spans):
    """A tool said "unknown qualname X", and the answer still uses X."""
    rejected = {
        m
        for s in _tool_spans(spans)
        for m in _UNKNOWN.findall(
            str(s.get("error") or "") + str(s.get("outputs") or "")
        )
    }
    # a rejected qualname can still be a valid public name (httpx.HTTPTransport is not a qualname, but it exists):
    # only flag names the symbol check cannot resolve either (14e: the first version flagged httpx.HTTPTransport)
    used = sorted(r for r in rejected if r in answer and w13f.unknown_symbols(f"`{r}`"))
    return not used, f"answer uses names a tool rejected: {used}" if used else "ok"


def check_line_numbers(answer, spans):
    """Every cited line number (file.py:123 or 第 123 行) appears somewhere in the tool results."""
    text = _tool_text(spans)
    cited = {n for _, n in _FILE_LINE.findall(answer)} | set(_CN_LINE.findall(answer))
    missing = sorted((n for n in cited if n not in text), key=int)
    return (
        not missing,
        f"line numbers not in any tool result: {missing}"
        if missing
        else f"ok ({len(cited)} cited)",
    )


def check_claimed_tools(answer, spans):
    """Tool names the answer mentions (as if it used them) were actually called."""
    called = {s["name"] for s in _tool_spans(spans)}
    claimed = {t for t in TOOL_NAMES if t in answer}
    never = sorted(claimed - called)
    return (
        not never,
        f"answer mentions tools that were never called: {never}" if never else "ok",
    )


def check_used_tools(answer, spans):
    n = len(_tool_spans(spans))
    return n > 0, f"{n} tool calls"


CHECKS = {
    "symbols_exist": check_symbols_exist,
    "rejected_names": check_rejected_names,
    "line_numbers": check_line_numbers,
    "claimed_tools": check_claimed_tools,
    "used_tools": check_used_tools,
}


def run_checks(answer: str, spans: list[dict]) -> dict[str, tuple[bool, str]]:
    return {name: fn(answer or "", spans) for name, fn in CHECKS.items()}
