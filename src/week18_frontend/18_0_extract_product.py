"""
18-0 产品代码抽取: 把北极星产品从各周目录复制到 apps/codebase-intel/, 再证明行为没变

任务说明见 18_0_extract_product.md。这个脚本是"行为没变"的证据, 不调用任何模型(只读缓存):

    cd src && PYTHONPATH=.:../apps/codebase-intel python week18_frontend/18_0_extract_product.py [part]

    export   第 16 周的评估记录(SCNet-Max, v1 / v2_prompt / v2)压缩成产品的 evals/results/ 格式(只留评分要的字段)
    prompts  每个版本的 system prompt、工具名 / 描述 / 参数 schema 和学习仓库逐字相同(内置 httpx 和另一个仓库)
    tools    同一批调用, 两边的工具返回逐字相同(search_docs 只用缓存里有的查询, 不花钱)
    graders  第 16 周全部记录, 两边评分器的输出逐项相同
    gate     第 16 周评估门槛的数字(dev 3 次 / test 1 次)两边相同
    all      (默认) 依次跑上面五项

依赖方向是单向的: 这个脚本(周目录)同时 import 两边做对比; 产品代码不 import 任何周目录。
"""

import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week18"
MODEL = "scnet/SCNet-Max"
VERSIONS = ("v1", "v2_prompt", "v2")

# learning repo
w16_ev = importlib.import_module("week16_evaluation.eval")
w16_graders = importlib.import_module("week16_evaluation.graders")
w16_product = importlib.import_module("week16_evaluation.product")
w16b = importlib.import_module("week16_evaluation.16b_statistics")
w17_repos = importlib.import_module("week17_backend.service.repos")
w12_ct = importlib.import_module("week12_agent_mcp.codebase_tools")
w06_callgraph = importlib.import_module("framework.callgraph")

# product
from codebase_intel.agent import code_tools as p_ct
from codebase_intel.agent import product as p_product
from codebase_intel.domain.callgraph import CallGraph as PCallGraph
from codebase_intel.runtime import repos as p_repos
from evals import graders as p_graders
from evals import run as p_run


def check(name: str, ok: bool, detail="") -> dict:
    print(f"  {'PASS' if ok else 'FAIL'} {name} {detail}".rstrip())
    return {"name": name, "ok": ok, "detail": detail}


# ---------- export ----------


def export() -> list[dict]:
    rows = []
    for version in VERSIONS:
        runs = w16_ev.load_runs(version, "full", MODEL)
        compact = {
            k: {**p_run.compact(r), "model": MODEL}
            for k, r in sorted(runs.items())
            if not r.get("error")
        }
        path = p_run.store_path(version, "full", MODEL)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(compact, ensure_ascii=False, indent=1, sort_keys=True),
            encoding="utf-8",
        )
        errors = sum(1 for r in runs.values() if r.get("error"))
        rows.append(
            check(
                f"export {version}",
                len(compact) > 0,
                f"{len(compact)} records ({errors} errored runs left out), {path.stat().st_size // 1024} KB",
            )
        )
    return rows


# ---------- prompts and tool schemas ----------


def _schema(tools) -> list:
    return [
        (t.name, t.description, json.dumps(t.args_schema.model_json_schema()))
        for t in tools
    ]


def _other_repo_indexes():
    """A second repository for the non-builtin path: the learning repo's own framework package."""
    root = ROOT / "src"
    a = w17_repos.RepoIndex(
        "r1",
        "framework",
        "framework",
        root,
        w06_callgraph.CallGraph(root / "framework"),
    )
    b = p_repos.RepoIndex(
        "r1", "framework", "framework", root, PCallGraph(root / "framework")
    )
    return a, b


def prompts() -> list[dict]:
    rows = []
    for version in VERSIONS:
        rows.append(
            check(
                f"system prompt {version}",
                w16_product.SYSTEMS[version] == p_product.SYSTEMS[version],
            )
        )
        rows.append(
            check(
                f"tool schemas {version}",
                _schema(w16_product.product_tools(version))
                == _schema(p_product.product_tools(version)),
            )
        )
    a, b = _other_repo_indexes()
    for version in VERSIONS:
        rows.append(
            check(
                f"other repo: prompt + tool schemas {version}",
                w17_repos.system_for(a, version) == p_repos.system_for(b, version)
                and _schema(w17_repos.tools_for(a, version))
                == _schema(p_repos.tools_for(b, version)),
            )
        )
    return rows


# ---------- tool outputs ----------

CALLS = [
    ("find_symbol", {"name": "send"}),
    ("find_symbol", {"name": "BaseTransport"}),
    ("read_source", {"qualname": "httpx._client.Client.send"}),
    ("get_callers", {"qualname": "httpx._client.Client.send"}),
    ("get_callees", {"qualname": "httpx._client.Client._send_handling_auth"}),
    ("get_impact", {"qualname": "httpx._client.BaseClient._redirect_url", "depth": 3}),
    (
        "get_impact",
        {"qualname": "httpx._client.Client.send", "include_inferred": True},
    ),
    ("get_impact", {"qualname": "httpx._client.Client.nope"}),
]


def _invoke(tools, name, args) -> str:
    tool = next(t for t in tools if t.name == name)
    try:
        return tool.invoke(args)
    except Exception as e:  # noqa: BLE001 - business errors must match too
        return f"{type(e).__name__}: {e}"


def _cached_search_queries(limit: int = 30) -> list[dict]:
    """search_docs arguments the week 16 runs used; only these have embeddings and rankings cached."""
    seen, out = set(), []
    for version in VERSIONS:
        for r in w16_ev.load_runs(version, "full", MODEL).values():
            for s in r.get("steps", []):
                if s["name"] == "search_docs":
                    key = json.dumps(s["args"], sort_keys=True)
                    if key not in seen:
                        seen.add(key)
                        out.append(s["args"])
    return out[:limit]


def tools() -> list[dict]:
    rows = []
    for version in ("v1", "v2"):
        week, prod = (
            w16_product.product_tools(version),
            p_product.product_tools(version),
        )
        same = [_invoke(week, n, a) == _invoke(prod, n, a) for n, a in CALLS]
        rows.append(
            check(
                f"code tools {version}", all(same), f"{sum(same)}/{len(same)} identical"
            )
        )
    week, prod = w16_product.product_tools("v2"), p_product.product_tools("v2")
    queries = _cached_search_queries()
    chunks, _ = p_ct._doc_index()
    usable, same = 0, 0
    for args in queries:
        # only queries whose ranking is already cached (no model calls): replay the dense step to get the candidates
        import numpy as np

        _, matrix = p_ct._doc_index()
        vector = np.array(p_ct.embed_many([args["query"]])[0])
        cand = p_ct.top_indices(
            matrix @ (vector / np.linalg.norm(vector)), p_ct.SEARCH_DEPTH
        )
        texts = [chunks[i].text for i in cand]
        if not any(p_ct.is_cached(args["query"], texts, m) for m in p_ct.DOCS_RERANKER):
            continue
        usable += 1
        same += _invoke(week, "search_docs", args) == _invoke(prod, "search_docs", args)
    rows.append(
        check(
            "search_docs on cached queries",
            usable > 0 and same == usable,
            f"{same}/{usable} identical ({len(queries) - usable} uncached queries skipped)",
        )
    )
    return rows


# ---------- graders ----------


def _all_records() -> list[tuple[dict, dict]]:
    items = {i["id"]: i for i in w16_ev.load_eval_set(None)}
    records = []
    for key, r in w16b.load_all().items():
        qid = key.split(":")[2]
        if qid in items and not r.get("error"):
            records.append((items[qid], r))
    for path in sorted(w16_ev.OUT_DIR.glob("runs_*.json")):
        for key, r in json.loads(path.read_text(encoding="utf-8")).items():
            qid = key.split(":")[0]
            if qid in items and not r.get("error"):
                records.append((items[qid], r))
    return records


def graders() -> list[dict]:
    records = _all_records()
    diff = [
        item["id"]
        for item, r in records
        if w16_graders.grade(item, r["answer"], len(r["steps"]))
        != p_graders.grade(item, r["answer"], len(r["steps"]))
    ]
    return [
        check(
            "grader outputs",
            not diff,
            f"{len(records) - len(diff)}/{len(records)} records identical {diff[:5] or ''}",
        ),
        check(
            "eval set file",
            w16_ev.load_eval_set(None) == p_run.load_eval_set(None),
            f"{len(p_run.load_eval_set(None))} items",
        ),
    ]


# ---------- gate numbers ----------


def gate() -> list[dict]:
    rows = []
    for split, reps in (("dev", 3), ("test", 1)):
        for version in VERSIONS:
            week = w16_ev.evaluate(version, "full", MODEL, split, reps, cache_only=True)
            prod = p_run.evaluate(version, "full", MODEL, split, reps)
            total = prod["summary"].get("合计", {})
            rows.append(
                check(
                    f"{split} {version}",
                    week["summary"] == prod["summary"]
                    and week["gate_failed"] == prod["gate_failed"],
                    f"pass@1 {total.get('pass1', 0):.1%}, gate failed: {prod['gate_failed'] or 'none'}",
                )
            )
    return rows


PARTS = {
    "export": export,
    "prompts": prompts,
    "tools": tools,
    "graders": graders,
    "gate": gate,
}


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    names = list(PARTS) if part == "all" else [part]
    results = {}
    for name in names:
        print(f"== {name}")
        results[name] = PARTS[name]()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"18_0_{part}.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    failed = [r["name"] for rows in results.values() for r in rows if not r["ok"]]
    print(f"\n{'all passed' if not failed else 'FAILED: ' + ', '.join(failed)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
