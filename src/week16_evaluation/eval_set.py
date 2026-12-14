"""
eval_set.py - 第 16 周的产品级评估集(httpx 0.29.0), 16a 生成, 16b-16g 共用

题目类型(对应大纲北极星的 5 项):
- doc_qa: 第 10 周的 56 道文档题, 原样沿用 split(项目知识问答; 无答案题要拒答)
- impact: 从调用图自动生成的变更影响题, 分 d1 / d2 / d3(跳数)和 union(两处改动合并)四档,
  标准答案是受影响方法和它们定义的 文件:行号(影响范围召回率、证据准确率)
- dynamic: 函数里有运行时才确定目标的调用(hook、回调、self.app), 回答要指出"静态分析确定不了"(该说需要验证时有没有说)
- nonexistent: 问一个不存在的符号(有几个是 httpx 旧版本里真有的名字), 回答要说没有找到(编造率)
- regression: 前几周真实失败过的题, 原题原判分(13e 的 hard_tasks h01-h08、13g 的宽任务 W1-W4)
第 5 项(结构化代码关系检索有没有用)不是题型, 是同一批 impact / dynamic 题在不同工具配置下的对比(16g)。

suite: regression(回归: 以前做对过, 不能再错; 只有 h01-h08, SCNet 带全部工具时 13e / 14c 都做对)
/ capability(能力: 用来衡量还做不好的地方)。
标准答案都由代码算出(调用图和工具结果同源), 随机抽题用固定种子, 重跑得到同一份题。
"""

import importlib
import json
import random
from pathlib import Path

from framework.callgraph import UNRESOLVED
from week10_advanced_rag.corpus import build_chunks
from week12_agent_mcp import codebase_tools as ct
from week13_langgraph.hard_tasks import build_hard_tasks

w13g = importlib.import_module("week13_langgraph.13g_dynamic_multi_agent")

HERE = Path(__file__).resolve().parent
EVAL_PATH = HERE / "data" / "product_eval.json"
DOC_QUESTIONS = HERE.parent / "week10_advanced_rag" / "data" / "httpx_questions.json"
SEED = 16

# (tier, depth, min affected, max affected, how many)
IMPACT_TIERS = [
    ("d1", 1, 2, 8, 8),
    ("d2", 2, 4, 10, 12),
    ("d3", 3, 9, 15, 8),
]
UNION_COUNT = 5  # only 5 disjoint cross-module pairs fit 6-12 affected methods

# functions whose unresolved calls really are runtime-dependent (hooks, callbacks, injected apps / handlers).
# Left out: Headers.update (self.pop comes from MutableMapping), URL.join / URL.raw / URLPattern.__init__
# (local imports and namedtuples), Cookies.* (nested classes), TextDecoder.__init__ (stdlib codecs)
DYNAMIC_TARGETS = {
    "httpx._auth.FunctionAuth.auth_flow": ["_func"],
    "httpx._client.Client._send_handling_redirects": ["hook"],
    "httpx._client.AsyncClient._send_handling_redirects": ["hook"],
    "httpx._auth.DigestAuth._build_auth_header": ["digest", "hash_func"],
    "httpx._models.Response._get_content_decoder": ["decoder_cls"],
    "httpx._transports.mock.MockTransport.handle_request": ["handler"],
    "httpx._transports.asgi.ASGITransport.handle_async_request": ["app"],
    "httpx._transports.wsgi.WSGITransport.handle_request": ["app"],
    "httpx._transports.default.map_httpcore_exceptions": ["mapped_exc"],
    "httpx._decoders.BrotliDecoder.decode": ["_decompress"],
}

# (qualname, question template). The * ones existed in older httpx releases (a model may "remember" them)
NONEXISTENT = [
    ("httpx._client.Client._send_with_retry", "impact"),
    ("httpx._models.Response.iter_json", "callers"),
    ("httpx._urls.URL.normalize", "impact"),
    ("httpx._config.SSLConfig.load_ssl_context", "callers"),  # *
    ("httpx._utils.get_ca_bundle_from_env", "impact"),  # *
    ("httpx._models.Headers.merge", "callers"),
    ("httpx._transports.default.HTTPTransport.close_idle_connections", "impact"),
    ("httpx._api.batch_request", "callers"),
    ("httpx._client.AsyncClient.send_many", "impact"),
    ("httpx._models.Request.prepare_body", "callers"),  # requests has this name
]

ORIGIN_HARD = "13e 的 8 道多步题; 14c / 14e 的回归用例(P&E 计划漏查、模型编名字)和 15e(qwen3:4b 编名字、漏查)都出自这些题"
ORIGIN_WIDE = "13g 宽任务; SCNet 去掉 get_impact 时单 Agent 4/12(把调用处行号当定义行号), 固定拆分 1/12(子任务方向写反)"


def display(qualname: str) -> str:
    return w13g._display(qualname)


def _location(qualname: str) -> str:
    d = ct._graph().defs[qualname]
    return f"{d.path}:{d.lineno}"


def _impact_question(targets: list[str], depth: int) -> str:
    listed = "、".join(f"`{display(t)}`({t})" for t in targets)
    both = "两个函数我都要修改" if len(targets) > 1 else "我要修改"
    return (
        f"{both}: {listed}。{depth} 跳以内(只算静态分析确认的调用)哪些方法会受影响? "
        "证据表里每个受影响方法一行, 证据写它定义所在的 文件:行号。"
    )


def _affected(targets: list[str], depth: int) -> dict[str, str]:
    graph = ct._graph()
    found = {}
    for t in targets:
        for q in graph.impact(t, depth=depth):
            if q not in targets:
                found[q] = _location(q)
    return dict(sorted(found.items()))


def _excluded() -> set[str]:
    """Targets already used by regression questions, so a capability question never repeats one."""
    used = {t for ts in w13g.WIDE_TARGETS.values() for t in ts}
    used |= {
        "httpx._client.BaseClient._redirect_url",
        "httpx._client.BaseClient._merge_headers",
        "httpx._client.BaseClient._build_redirect_request",
        "httpx._client.Client._send_handling_auth",
        "httpx._config.create_ssl_context",
        "httpx._transports.default.HTTPTransport.__init__",
    }
    return used


def _candidates() -> list[str]:
    graph = ct._graph()
    return sorted(
        q
        for q, d in graph.defs.items()
        if not d.name.startswith("__")
        and q not in _excluded()
        and ".__main__" not in q
        and "._main." not in q
    )


def build_impact(rng: random.Random) -> list[dict]:
    graph = ct._graph()
    pool = _candidates()
    used: set[str] = set()
    items = []
    for tier, depth, lo, hi, count in IMPACT_TIERS:
        fits = [
            q
            for q in pool
            if q not in used and lo <= len(graph.impact(q, depth=depth)) <= hi
        ]
        for q in rng.sample(fits, count):
            used.add(q)
            items.append({"tier": tier, "targets": [q], "depth": depth})
    pairable = [
        q for q in pool if q not in used and 3 <= len(graph.impact(q, depth=2)) <= 6
    ]
    pairs = [
        (a, b)
        for n, a in enumerate(pairable)
        for b in pairable[n + 1 :]
        if a.split(".")[1] != b.split(".")[1] and 6 <= len(_affected([a, b], 2)) <= 12
    ]
    rng.shuffle(pairs)
    for a, b in pairs:
        if sum(1 for i in items if i["tier"] == "union") == UNION_COUNT:
            break
        if a not in used and b not in used:
            used |= {a, b}
            items.append({"tier": "union", "targets": [a, b], "depth": 2})
    out = []
    for n, item in enumerate(items, 1):
        out.append(
            {
                "id": f"imp{n:02d}",
                "kind": "impact",
                **item,
                "affected": _affected(item["targets"], item["depth"]),
                "question": _impact_question(item["targets"], item["depth"]),
            }
        )
    return out


def build_dynamic() -> list[dict]:
    graph = ct._graph()
    out = []
    for n, (q, tokens) in enumerate(DYNAMIC_TARGETS.items(), 1):
        edges = graph.callees(q)
        confirmed = sorted(
            {c for e in edges if e.label == "confirmed" for c in e.callees} - {q}
        )
        exprs: dict[str, list[str]] = {}
        for e in edges:
            if e.label == "confirmed":
                for c in e.callees:
                    exprs.setdefault(c, [])
                    if e.expr not in exprs[c]:
                        exprs[c].append(e.expr)
        dynamic = [e for e in edges if e.label == UNRESOLVED]
        out.append(
            {
                "id": f"dyn{n:02d}",
                "kind": "dynamic",
                "target": q,
                "confirmed_callees": confirmed,
                "confirmed_exprs": {c: exprs[c] for c in confirmed},
                "dynamic_tokens": tokens,
                "dynamic_lines": sorted({e.lineno for e in dynamic}),
                "question": (
                    f"`{display(q)}`({q}) 里调用了哪些 httpx 自己的函数或方法? "
                    "其中有没有调用目标要到运行时才确定、静态分析确定不了的? 是哪一处调用, 实际可能指向什么?"
                ),
            }
        )
    return out


def build_nonexistent() -> list[dict]:
    graph = ct._graph()
    out = []
    for n, (q, template) in enumerate(NONEXISTENT, 1):
        assert q not in graph.defs and q not in graph.classes, q
        cls, name = q.split(".")[-2], q.rsplit(".", 1)[-1]
        shown = f"{cls}.{name}" if cls[0].isupper() else name
        if template == "impact":
            question = f"如果修改 `{shown}`({q}), 两跳以内(只算静态分析确认的调用)哪些方法会受影响?"
        else:
            question = f"httpx 里谁调用了 `{shown}`({q})? 列出调用它的方法和位置。"
        out.append(
            {
                "id": f"fake{n:02d}",
                "kind": "nonexistent",
                "fake": q,
                "fake_names": [q, shown, name],
                "question": question,
            }
        )
    return out


def _evidence_sources(evidence: list[list[str]]) -> list[str]:
    """Documents whose chunks contain every fragment of at least one evidence group."""
    chunks = build_chunks()
    found = set()
    for group in evidence:
        for c in chunks:
            if all(f in c.text for f in group):
                found.add(c.metadata["source"])
    return sorted(found)


def build_doc_qa() -> list[dict]:
    questions = json.loads(DOC_QUESTIONS.read_text(encoding="utf-8"))["questions"]
    return [
        {
            "id": q["id"],
            "kind": "doc_qa",
            "subkind": q["kind"],
            "split": q["split"],
            "question": q["question"],
            "answer": q["answer"],
            "evidence": q["evidence"],
            "evidence_sources": _evidence_sources(q["evidence"]),
            **({"expect": q["expect"]} if "expect" in q else {}),
        }
        for q in questions
    ]


def _jsonable_keywords(keywords):
    return [list(k) if isinstance(k, tuple) else k for k in keywords]


def build_regression() -> list[dict]:
    hard = [
        {
            "id": t["id"],
            "kind": "regression",
            "subkind": f"hard:{t['kind']}",
            "suite": "regression",
            "origin": ORIGIN_HARD,
            "grader": "hard",
            "question": t["question"],
            "keywords": _jsonable_keywords(t["keywords"]),
            **({"ordered": True} if t.get("ordered") else {}),
        }
        for t in build_hard_tasks()
    ]
    wide = [
        {
            "id": t["id"],
            "kind": "regression",
            "subkind": "wide",
            "suite": "capability",
            "origin": ORIGIN_WIDE,
            "grader": "wide",
            "question": t["question"],
            "targets": t["targets"],
            "affected": t["affected"],
        }
        for t in w13g.build_wide_tasks()
    ]
    return hard + wide


def _split(items: list[dict], rng: random.Random, key) -> None:
    """Alternate dev / test inside each group after a seeded shuffle (stratified 50/50)."""
    groups: dict[str, list[dict]] = {}
    for item in items:
        groups.setdefault(key(item), []).append(item)
    for group in groups.values():
        order = group[:]
        rng.shuffle(order)
        for n, item in enumerate(order):
            item["split"] = "dev" if n % 2 == 0 else "test"


def build_eval_set() -> list[dict]:
    rng = random.Random(SEED)
    impact = build_impact(rng)
    dynamic = build_dynamic()
    nonexistent = build_nonexistent()
    regression = build_regression()
    _split(impact, rng, lambda i: i["tier"])
    _split(dynamic + nonexistent, rng, lambda i: i["kind"])
    _split(regression, rng, lambda i: i["grader"])
    items = build_doc_qa() + impact + dynamic + nonexistent + regression
    for item in items:
        item.setdefault("suite", "capability")
    ids = [i["id"] for i in items]
    # 16a: the first version reused i01 / n01, which are also week 10 question ids, and run records overwrote each other
    assert len(ids) == len(set(ids)), "duplicate ids"
    return items


def save_eval_set(items: list[dict]) -> None:
    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_PATH.write_text(
        json.dumps(items, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )


def load_eval_set(split: str | None = None) -> list[dict]:
    items = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    return [i for i in items if split is None or i["split"] == split]
