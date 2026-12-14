"""
repo_eval.py - 17b 用: 给任意仓库从调用图生成影响分析题, 以及一个不绑定 httpx 的评分器

第 16 周的 graders.py 和 httpx 绑得很紧(文件路径正则、编造检查都读 httpx 的调用图), 换仓库用不了。
这里只保留影响分析题最核心的三项: 受影响方法都提到了 / 定义位置都写对了 / 没有引用不存在的文件或行号;
编造检查只看证据表里标"确认"的 `类.方法`。比第 16 周宽, 所以先在 httpx 的历史回答上和第 16 周的评分器对一遍(17b Part C)。
"""

import random
import re

from framework.callgraph import CallGraph
from week12_agent_mcp.codebase_tools import CODE_TOOLS
from week16_evaluation.graders import evidence_rows, mentions

TIERS = (
    ("d1", 1, 2, 6, 4),
    ("d2", 2, 4, 10, 4),
)  # tier, depth, min / max affected, count
NAMED_RE = re.compile(r"`([A-Z][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*)`")


def display(graph: CallGraph, qualname: str) -> str:
    d = graph.defs[qualname]
    return f"{d.cls.rsplit('.', 1)[-1]}.{d.name}" if d.cls else d.name


def location(graph: CallGraph, qualname: str) -> str:
    d = graph.defs[qualname]
    return f"{d.path}:{d.lineno}"


def impact_question(graph: CallGraph, target: str, depth: int) -> str:
    return (
        f"我要修改: `{display(graph, target)}`({target})。{depth} 跳以内(只算静态分析确认的调用)哪些方法会受影响? "
        "证据表里每个受影响方法一行, 证据写它定义所在的 文件:行号。"
    )


def build_impact(graph: CallGraph, seed: int = 17, prefix: str = "imp") -> list[dict]:
    rng = random.Random(seed)
    pool = sorted(q for q, d in graph.defs.items() if not d.name.startswith("__"))
    used, items = set(), []
    for tier, depth, lo, hi, count in TIERS:
        fits = [
            q
            for q in pool
            if q not in used and lo <= len(graph.impact(q, depth=depth)) <= hi
        ]
        for q in rng.sample(fits, min(count, len(fits))):
            used.add(q)
            affected = {
                a: location(graph, a)
                for a in sorted(graph.impact(q, depth=depth))
                if a != q
            }
            items.append(
                {
                    "id": f"{prefix}{len(items) + 1:02d}",
                    "kind": "impact",
                    "tier": tier,
                    "targets": [q],
                    "depth": depth,
                    "affected": affected,
                    "question": impact_question(graph, q, depth),
                }
            )
    return items


def _mentions_def(graph: CallGraph, qualname: str, text: str) -> bool:
    d = graph.defs[qualname]
    if mentions(qualname, text) or mentions(display(graph, qualname), text):
        return True
    if d.cls and d.name == "__init__":
        cls = d.cls.rsplit(".", 1)[-1]
        return (
            re.search(rf"(?<![\w.]){re.escape(cls)}`?\s*(\(|的?构造|初始化)", text)
            is not None
        )
    return False


def _file_lengths(graph: CallGraph) -> dict[str, int]:
    root = graph.package_dir.parent
    return {
        str(p.relative_to(root)): len(p.read_text(encoding="utf-8").splitlines())
        for p in graph.package_dir.rglob("*.py")
    }


def grade_impact(
    graph: CallGraph, item: dict, answer: str, tool_calls: list[str]
) -> dict:
    package = graph.package_dir.name
    cited = {
        f"{p}:{n}"
        for p, n in re.findall(rf"({re.escape(package)}/[\w/]+\.py):(\d+)", answer)
    }
    lengths = _file_lengths(graph)
    bad = sorted(
        c
        for c in cited
        if c.rsplit(":", 1)[0] not in lengths
        or not 1 <= int(c.rsplit(":", 1)[1]) <= lengths[c.rsplit(":", 1)[0]]
    )
    gt = item["affected"]
    named = [q for q in gt if _mentions_def(graph, q, answer)]
    located = [q for q, loc in gt.items() if loc in cited]
    known = {display(graph, q) for q in graph.defs}
    repo_classes = {c.rsplit(".", 1)[-1] for c in graph.classes}
    # only `Class.method` of a class this repo defines: other dotted names may be stdlib or third-party
    fabricated = sorted(
        {
            n
            for r in evidence_rows(answer)
            if r["confidence"] == "confirmed"
            for n in NAMED_RE.findall(r["cells"][0] if r["cells"] else "")
            if n.split(".")[0] in repo_classes and n not in known
        }
    )
    used_code_tools = any(t in CODE_TOOLS for t in tool_calls)
    return {
        "recall": len(named) / len(gt) if gt else 1.0,
        "location_recall": len(located) / len(gt) if gt else 1.0,
        "missing": sorted(set(gt) - set(named)),
        "unlocated": sorted(set(gt) - set(located)),
        "bad_locations": bad,
        "fabricated": fabricated,
        "correct": used_code_tools
        and len(named) == len(gt)
        and len(located) == len(gt)
        and not bad
        and not fabricated,
    }
