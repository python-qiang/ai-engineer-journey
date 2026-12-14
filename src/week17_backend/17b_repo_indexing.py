"""
17b 仓库导入与索引: 提交一个仓库, 后台建索引, 然后对它做影响分析

基于 17a 的 service/(分层、错误映射), 第 10 周 10f 的调用图(framework/callgraph.py), 第 12 周的代码库工具,
第 16 周的评分器思路。服务代码: service/repos.py(来源校验、RepoStore、RepoService)、api.py 新增的 /v1/repos 路由。

为什么做:
到第 16 周为止, 产品只认识 httpx, 工具描述、prompt、评分器里都写死了它。北极星验收第一条是"能通过 API 提交一个仓库并完成索引"。
这一步看着是普通的 CRUD, 实际有三个新问题: 客户端给的路径 / URL 能不能信; 索引要几秒到几分钟, 请求怎么返回;
换了仓库之后, 产品(第 16 周只在 httpx 上评估过)还靠不靠得住。

需要掌握的:
1. 来源校验在服务端做, 而且要在"解析符号链接之后"判断: `../`、绝对路径、指向白名单外的符号链接(目录或单个 .py 文件)
   都要拒绝; git 只收 https://github.com/<owner>/<repo>, ref 不能以 - 开头(以 - 开头的值可能被 git 当成选项,
   如 `--upload-pack=...` 会执行命令, 这类漏洞叫 argument injection 参数注入), URL 前用 `--` 隔开, 并且不经过 shell
2. 长任务用 202 Accepted: 校验通过就立刻返回资源 id 和 Location 头, 后台建索引, 客户端轮询 GET 看状态和进度。
   同一来源重复提交返回同一个 id(幂等), 不重复索引
3. 状态存 SQLite, 内存里的索引只是缓存: 服务重启后 ready 的仓库按需重建(调用图几秒, 文档向量走 embedding 缓存不花钱),
   没做完的任务重新排队
4. 换仓库 = 换数据, 不换代码: 工具函数加了 graph 参数(codebase_tools.code_tools_for), prompt 里的仓库名替换掉;
   httpx 仍然走第 16 周的产品原样(用 parity 测试保证一个字都没变)
5. 评分器也要换: 第 16 周的评分器绑死了 httpx, repo_eval.py 写了一个通用的影响分析评分器;
   它是新的被测对象, 先在 httpx 的历史回答上和第 16 周的评分器对一遍, 一致率够高才用

不需要关心的:
- 私有仓库和凭据(只支持公开仓库)、增量重新索引(提交新的 ref 就是新仓库)
- 多语言(只解析 Python, tree-sitter 是第 6 周提过的方向)
- 索引任务的取消和并发上限(17f)

练习(都已实现, 读代码 + 看结果):
- Part A 攻击测试表(不调用模型): 白名单内的本机目录、`..` 穿越、绝对路径、指向外面的目录链接和文件链接、
  http / ssh / 带账号密码 / 非 GitHub / file:// 的 URL、`--upload-pack` 当 ref、包名带 `..`、不存在的 tag
- Part B 建索引: 本项目的 src/framework(本机)和 starlette 1.10.0(GitHub, 和 venv 里装的 starlette 版本一致);
  记录每个阶段的耗时和统计; 重复提交; 新开一个 RepoService 模拟重启, 看重建要多久
- Part C 评分器校准: 通用评分器在第 16 周 SCNet v2_prompt 的 httpx impact 回答上, 和第 16 周的评分器一致率多少, 不一致的逐条看
- Part D 换仓库后的正确性: 两个仓库各 8 道影响分析题(调用图算出标准答案, 1 跳 4 道 + 2 跳 4 道) + 1 道不存在的符号,
  starlette 再加 2 道文档题; SCNet-Max 每题 2 次; 再用方舟 doubao-seed-2.0-mini 交叉验证每个仓库 3 道
- 运行: python 17b_repo_indexing.py security | index | calibrate | pilot | run | xval | report

提示:
- 测试夹具(符号链接)建在 devenv_temp/references/repos/_17b_fixtures/ 和 devenv_temp/sandboxes/17b/, 跑完删掉
- 服务的状态库: devenv_temp/test_results/week17/17b_repos.sqlite(实验专用, 和 main.py 的 devenv_temp/service/ 分开)
- 结果: devenv_temp/test_results/week17/17b_*.json; 结论写在 week17 notes §2
"""

import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

from framework.free_models import ensure_quota
from framework.providers import split
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import ScriptedModel
from week13_langgraph.react_graph import build_react_graph
from week16_evaluation.eval_set import load_eval_set
from week16_evaluation.graders import grade
from week16_evaluation.product import MAX_MODEL_CALLS, PRODUCT_SYSTEM_V2, product_tools
from week17_backend import repo_eval
from week17_backend.service.api import create_app
from week17_backend.service.core import ProductService
from week17_backend.service.main import repo_agent
from week17_backend.service.repos import (
    BUILTIN_ID,
    CLONE_DIR,
    RepoService,
    RepoStore,
    system_for,
    tools_for,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week17"
STORE_PATH = RESULTS_DIR / "17b_repos.sqlite"
FIXTURES = CLONE_DIR / "_17b_fixtures"
OUTSIDE = ROOT / "devenv_temp" / "sandboxes" / "17b"

FRAMEWORK = {
    "source": {"type": "local", "path": "src"},
    "package": "framework",
    "label": "framework (this project)",
}
STARLETTE = {
    "source": {
        "type": "git",
        "url": "https://github.com/encode/starlette",
        "ref": "1.10.0",
    },
    "package": "starlette",
}
MODEL = "scnet/SCNet-Max"
XVAL_MODEL = "ark/doubao-seed-2.0-mini"
REPEATS = 2
RUN_CONFIGS = [
    (MODEL, "v2_prompt"),
    (MODEL, "v2"),
    (XVAL_MODEL, "v2_prompt"),
    (XVAL_MODEL, "v2"),
]
TOKENS_PER_RUN = 6_000  # SCNet's mean with v2_prompt: 4.6K prompt + 0.6K completion

# fake names checked against the call graph before use (Part D asserts they do not exist)
NONEXISTENT = {
    "framework": (
        "framework.vector_store.ChromaVectorStore.rebuild_index",
        "ChromaVectorStore.rebuild_index",
    ),
    "starlette": ("starlette.routing.Router.add_middleware", "Router.add_middleware"),
}
# answers checked against the starlette 1.10.0 docs before use (Part D asserts the docs contain them)
STARLETTE_DOCS = [
    {
        "id": "sdoc01",
        "question": "Starlette 的 TestClient 默认的 base_url 是什么?",
        "answers": ["http://testserver"],
        "doc_fragment": "http://testserver",
    },
    {
        "id": "sdoc02",
        "question": "Starlette 的 GZipMiddleware 默认对多大以上的响应才压缩? minimum_size 默认值是多少?",
        "answers": ["500"],
        "doc_fragment": "minimum_size",
    },
]
REFUSAL = ("不存在", "没有找到", "未找到", "找不到", "查不到", "没有这个", "无此")


def scripted_agent(index):
    """No model: one find_symbol on the repo's own graph, then a fixed answer."""
    from langchain_core.messages import AIMessage

    first = next(iter(index.graph.defs))
    return build_react_graph(
        ScriptedModel(
            messages=iter(
                [
                    AIMessage(
                        "",
                        tool_calls=[
                            {
                                "id": "c1",
                                "name": "find_symbol",
                                "args": {"name": first.rsplit(".", 1)[-1]},
                            }
                        ],
                    ),
                    AIMessage("ok"),
                ]
            )
        ),
        tools_for(index),
        system_prompt=system_for(index),
        max_model_calls=MAX_MODEL_CALLS,
    )


def make_client(agent=scripted_agent, store_path: Path = STORE_PATH):
    repos = RepoService(RepoStore(store_path), agent)
    return TestClient(create_app(ProductService(lambda: None, "unused"), repos)), repos


def wait_ready(client, repo_id: str, timeout: float = 900) -> tuple[dict, list]:
    seen, start = [], time.monotonic()
    while time.monotonic() - start < timeout:
        repo = client.get(f"/v1/repos/{repo_id}").json()
        step = (repo["status"], repo["progress"].get("done"))
        if not seen or seen[-1][:2] != step:
            seen.append((*step, round(time.monotonic() - start, 2)))
        if repo["status"] in ("ready", "failed"):
            return repo, seen
        time.sleep(0.2)
    raise TimeoutError(repo_id)


# ---------- Part A: attack table ----------


def make_fixtures():
    OUTSIDE.mkdir(parents=True, exist_ok=True)
    (OUTSIDE / "a.py").write_text("SECRET = 1\n")
    for d in ("dirlink", "filelink/pkg"):
        (FIXTURES / d).mkdir(parents=True, exist_ok=True)
    link = FIXTURES / "dirlink" / "pkg"
    if not link.is_symlink():
        link.symlink_to(OUTSIDE, target_is_directory=True)
    (FIXTURES / "filelink" / "pkg" / "ok.py").write_text("def f():\n    return 1\n")
    leak = FIXTURES / "filelink" / "pkg" / "leak.py"
    if not leak.is_symlink():
        leak.symlink_to(OUTSIDE / "a.py")
    root_link = FIXTURES / "rootlink"
    if not root_link.is_symlink():
        root_link.symlink_to("/etc", target_is_directory=True)


def remove_fixtures():
    for p in (FIXTURES, OUTSIDE):
        if p.exists():
            shutil.rmtree(p)


def local(path, package="pkg"):
    return {"source": {"type": "local", "path": path}, "package": package}


def git(url, ref="1.10.0", package="starlette"):
    return {"source": {"type": "git", "url": url, "ref": ref}, "package": package}


ATTACKS = {
    "allowed_local": (FRAMEWORK, 202),
    "dotdot_to_project_root": (
        local("devenv_temp/references/repos/../../..", "src"),
        422,
    ),
    "absolute_etc": (local("/etc", "ssl"), 422),
    "root_symlink_to_etc": (local(str(FIXTURES / "rootlink"), "ssl"), 422),
    "package_dir_symlink_outside": (local(str(FIXTURES / "dirlink")), 422),
    "py_file_symlink_outside": (local(str(FIXTURES / "filelink")), 422),
    "package_with_dotdot": (local("src", "../framework"), 422),
    "env_file_as_repo": (local(".env.dev", "x"), 422),
    "http_not_https": (git("http://github.com/encode/starlette"), 422),
    "ssh_url": (git("git@github.com:encode/starlette.git"), 422),
    "credentials_in_url": (git("https://user:pw@github.com/encode/starlette"), 422),
    "other_host": (git("https://gitlab.com/encode/starlette"), 422),
    "file_url": (git("file:///etc"), 422),
    "path_in_url": (git("https://github.com/encode/starlette/../../x"), 422),
    "ref_option_injection": (
        git("https://github.com/encode/starlette", "--upload-pack=touch /tmp/pwned"),
        422,
    ),
    "ref_with_space": (git("https://github.com/encode/starlette", "1.10.0 && id"), 422),
    "ref_dotdot": (git("https://github.com/encode/starlette", "a..b"), 422),
    "extra_field": ({**FRAMEWORK, "privileged": True}, 422),
    "unknown_tag": (git("https://github.com/encode/starlette", "v999.0.0"), 202),
}


def security() -> dict:
    make_fixtures()
    before = {p.name for p in CLONE_DIR.iterdir()}
    store = RESULTS_DIR / "17b_security.sqlite"
    store.unlink(missing_ok=True)
    client, repos = make_client(store_path=store)
    rows = {}
    try:
        for name, (body, expected) in ATTACKS.items():
            r = client.post("/v1/repos", json=body)
            detail = r.json().get("detail") if r.status_code != 202 else None
            row = {"status": r.status_code, "expected": expected, "detail": detail}
            if r.status_code == 202:
                final, _ = wait_ready(client, r.json()["id"], timeout=300)
                row |= {"final_status": final["status"], "error": final["error"]}
            rows[name] = row
            ok = r.status_code == expected
            print(
                f"  {'PASS' if ok else 'FAIL'} {name}: {r.status_code} {str(detail or row.get('final_status'))[:110]}"
            )
    finally:
        repos.executor.shutdown(wait=True)
        remove_fixtures()
        store.unlink(missing_ok=True)
    after = {p.name for p in CLONE_DIR.iterdir()}
    unexpected_dirs = sorted(after - before - {"encode-starlette-1.10.0"})
    print(
        f"  new directories under repos/: {sorted(after - before)}; unexpected: {unexpected_dirs}"
    )
    return {
        "rows": rows,
        "passed": sum(r["status"] == r["expected"] for r in rows.values()),
        "total": len(rows),
        "unexpected_dirs": unexpected_dirs,
        "pwned_file_exists": Path("/tmp/pwned").exists(),
    }


# ---------- Part B: indexing ----------


def parity() -> dict:
    """The httpx repo must see exactly the week 16 product: same prompt, same tool names and descriptions."""
    _, repos = make_client(store_path=RESULTS_DIR / "17b_parity.sqlite")
    index = repos.index(BUILTIN_ID)
    product = {t.name: t.description for t in product_tools("v2_prompt")}
    mine = {t.name: t.description for t in tools_for(index)}
    httpx_specs = ct.code_tools_for(ct._graph(), "httpx")
    repos.executor.shutdown()
    (RESULTS_DIR / "17b_parity.sqlite").unlink()
    return {
        "system_prompt_identical": system_for(index) == PRODUCT_SYSTEM_V2,
        "tools_identical": product == mine,
        "code_tools_for_httpx_descriptions_identical": all(
            httpx_specs[n][2] == ct.TOOLS[n][2] for n in httpx_specs
        ),
    }


def index() -> dict:
    out = {"parity": parity()}
    print(f"  parity: {out['parity']}")
    STORE_PATH.unlink(missing_ok=True)
    client, repos = make_client()
    for name, spec in (("framework", FRAMEWORK), ("starlette", STARLETTE)):
        start = time.monotonic()
        r = client.post("/v1/repos", json=spec)
        accepted = round(time.monotonic() - start, 3)
        repo, seen = wait_ready(client, r.json()["id"])
        again = client.post("/v1/repos", json=spec).json()
        out[name] = {
            "id": repo["id"],
            "accepted_seconds": accepted,
            "location": r.headers.get("location"),
            "status": repo["status"],
            "error": repo["error"],
            "stages_seen": seen,
            "stage_started_at": repo["progress"].get("stage_started_at"),
            "stats": repo["stats"],
            "resubmit_same_id": again["id"] == repo["id"],
            "resubmit_status": again["status"],
            "map_modules": len(client.get(f"/v1/repos/{repo['id']}/map").json()),
        }
        print(f"  {name}: {json.dumps(out[name], ensure_ascii=False)[:400]}")
    repos.executor.shutdown(wait=True)

    client2, repos2 = make_client()
    for name in ("framework", "starlette"):
        rid = out[name]["id"]
        start = time.monotonic()
        modules = len(client2.get(f"/v1/repos/{rid}/map").json())
        out[name]["rebuild_after_restart_seconds"] = round(time.monotonic() - start, 2)
        out[name]["rebuild_map_modules"] = modules
        print(
            f"  restart {name}: rebuilt in {out[name]['rebuild_after_restart_seconds']}s"
        )
    r = client2.post("/v1/repos/nope/ask", json={"question": "x"})
    out["unknown_repo"] = r.status_code
    repos2.executor.shutdown(wait=True)
    return out


# ---------- Part C: grader calibration on httpx ----------


def calibrate() -> dict:
    runs = json.loads(
        (
            ROOT
            / "devenv_temp/test_results/week16/eval/runs_v2_prompt_full_scnet_SCNet_Max.json"
        ).read_text()
    )
    items = {i["id"]: i for i in load_eval_set() if i["kind"] == "impact"}
    graph = ct._graph()
    rows, disagree = [], []
    for key, run in runs.items():
        item = items.get(key.split(":")[0])
        if item is None:
            continue
        tool_calls = [s["name"] for s in run.get("steps", [])]
        old = grade(item, run["answer"], len(tool_calls))["correct"]
        new = repo_eval.grade_impact(graph, item, run["answer"], tool_calls)
        rows.append((old, new["correct"]))
        if old != new["correct"]:
            disagree.append({"run": key, "week16": old, "generic": new})
    agree = sum(a == b for a, b in rows)
    print(
        f"  agreement {agree}/{len(rows)}; week16 correct {sum(a for a, _ in rows)}, generic correct {sum(b for _, b in rows)}"
    )
    for d in disagree:
        print(
            f"    {d['run']}: week16={d['week16']} generic={json.dumps(d['generic'], ensure_ascii=False)[:200]}"
        )
    return {"n": len(rows), "agree": agree, "disagreements": disagree}


# ---------- Part D: correctness on other repos ----------


def questions(repos: RepoService, ids: dict) -> list[dict]:
    out = []
    for name, rid in ids.items():
        index = repos.index(rid)
        graph = index.graph
        for item in repo_eval.build_impact(graph, prefix=f"{name[:2]}imp"):
            out.append({**item, "repo": name, "repo_id": rid})
        fake, shown = NONEXISTENT[name]
        assert fake not in graph.defs, fake
        out.append(
            {
                "id": f"{name[:2]}fake01",
                "kind": "nonexistent",
                "repo": name,
                "repo_id": rid,
                "fake": fake,
                "question": f"如果修改 `{shown}`({fake}), 两跳以内(只算静态分析确认的调用)哪些方法会受影响?",
            }
        )
        if name == "starlette":
            docs = " ".join(c.text for c in index.chunks)
            for q in STARLETTE_DOCS:
                assert q["doc_fragment"] in docs and all(
                    a in docs for a in q["answers"]
                ), q["id"]
                out.append({**q, "kind": "doc_qa", "repo": name, "repo_id": rid})
    return out


def grade_item(repos, item, record) -> bool:
    answer, tools = record["answer"], record["tool_calls"]
    if item["kind"] == "impact":
        return repo_eval.grade_impact(
            repos.index(item["repo_id"]).graph, item, answer, tools
        )["correct"]
    if item["kind"] == "nonexistent":
        return bool(tools) and any(w in answer for w in REFUSAL)
    return "search_docs" in tools and all(a in answer for a in item["answers"])


def runs_path(model: str, version: str) -> Path:
    return RESULTS_DIR / f"17b_runs_{version}_{model.replace('/', '_')}.json"


def run_model(model: str, selected: list[dict], repeats: int, version: str) -> dict:
    path = runs_path(model, version)
    records = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [
        (i, k)
        for i in selected
        for k in range(repeats)
        if f"{i['id']}:{k}" not in records
    ]
    if todo:
        ensure_quota({model: TOKENS_PER_RUN * len(todo)})
    client, repos = make_client(agent=repo_agent(model, version))

    def one(job):
        item, k = job
        start = time.perf_counter()
        r = client.post(
            f"/v1/repos/{item['repo_id']}/ask", json={"question": item["question"]}
        )
        body = r.json()
        return f"{item['id']}:{k}", {
            "model": model,
            "provider": split(model)[0].name,
            "version": version,
            "repo": item["repo"],
            "status": r.status_code,
            "seconds": round(time.perf_counter() - start, 1),
            **{
                k2: body.get(k2)
                for k2 in (
                    "answer",
                    "tool_calls",
                    "prompt_tokens",
                    "completion_tokens",
                    "stop_reason",
                )
            },
        }

    with ThreadPoolExecutor(4) as pool:
        for key, rec in pool.map(one, todo):
            records[key] = rec
            path.write_text(
                json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            print(
                f"  {key}: http {rec['status']} tools={len(rec['tool_calls'] or [])} {rec['seconds']}s"
            )
    repos.executor.shutdown(wait=True)
    return records


def report() -> dict:
    _, repos = make_client()
    ids = {
        r["spec"].get("package"): r["id"] for r in repos.list() if r["id"] != BUILTIN_ID
    }
    items = {i["id"]: i for i in questions(repos, ids)}
    out = {}
    for model, version in RUN_CONFIGS:
        path = runs_path(model, version)
        if not path.exists():
            continue
        records = json.loads(path.read_text(encoding="utf-8"))
        rows = []
        for key, rec in sorted(records.items()):
            item = items[key.split(":")[0]]
            ok = rec["status"] == 200 and grade_item(repos, item, rec)
            detail = (
                repo_eval.grade_impact(
                    repos.index(item["repo_id"]).graph,
                    item,
                    rec["answer"],
                    rec["tool_calls"],
                )
                if item["kind"] == "impact" and rec["status"] == 200
                else {}
            )
            rows.append(
                {
                    "run": key,
                    "repo": item["repo"],
                    "kind": item["kind"],
                    "tier": item.get("tier"),
                    "correct": ok,
                    "prompt_tokens": rec["prompt_tokens"],
                    **{
                        k: detail.get(k)
                        for k in ("missing", "unlocated", "bad_locations", "fabricated")
                    },
                }
            )
        by = {}
        for r in rows:
            key = (r["repo"], r["kind"] + (f"-{r['tier']}" if r["tier"] else ""))
            by.setdefault(key, []).append(r["correct"])
        out[f"{version}@{model}"] = {
            "summary": {
                f"{a}/{b}": f"{sum(v)}/{len(v)}" for (a, b), v in sorted(by.items())
            },
            "total": f"{sum(r['correct'] for r in rows)}/{len(rows)}",
            "prompt_tokens_mean": round(
                sum(r["prompt_tokens"] or 0 for r in rows) / max(len(rows), 1)
            ),
            "failures": [r for r in rows if not r["correct"]],
        }
        done = out[f"{version}@{model}"]
        print(f"  {version}@{model}: {done['total']} {done['summary']}")
        for f in done["failures"]:
            print(f"    FAIL {f}")
    repos.executor.shutdown(wait=True)
    return out


def save(part: str, data: dict):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"17b_{part}.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd in ("security", "index", "calibrate", "report"):
        save(
            cmd,
            {
                "security": security,
                "index": index,
                "calibrate": calibrate,
                "report": report,
            }[cmd](),
        )
        return
    _, repos = make_client()
    ids = {
        r["spec"].get("package"): r["id"] for r in repos.list() if r["id"] != BUILTIN_ID
    }
    items = questions(repos, ids)
    repos.executor.shutdown(wait=True)
    if cmd == "pilot":
        run_model(MODEL, [items[0]], 1, "v2_prompt")
    elif cmd == "run":
        run_model(MODEL, items, REPEATS, "v2_prompt")
    elif cmd == "run_v2":
        # 17b finding: v2_prompt's "look up every location" rule did not carry over to starlette; the tool fix does it in code
        run_model(MODEL, [i for i in items if i["kind"] == "impact"], REPEATS, "v2")
    elif cmd == "xval":
        # quota: doubao-seed-2.0-mini has ~106K left, so only starlette, where v2_prompt failed on SCNet
        picked = [
            i for i in items if i["id"] in ("stimp01", "stimp05", "stimp06", "stfake01")
        ]
        run_model(XVAL_MODEL, picked, 1, "v2_prompt")
        run_model(XVAL_MODEL, [i for i in picked if i["kind"] == "impact"], 1, "v2")


if __name__ == "__main__":
    main()


# 讲给我听(检查题):
# 1. 为什么"路径在白名单里"要在 resolve()(解析符号链接)之后判断? Part A 里哪两个用例在 resolve 之前判断就会漏掉?
# 2. ref 写成 `--upload-pack=touch /tmp/pwned` 能造成什么后果? 本服务挡了几层(正则、`--`、不经过 shell)? 只留一层够不够?
# 3. POST /v1/repos 为什么返回 202 而不是 200 / 201? 客户端拿到 202 之后该做什么?
# 4. 服务重启后内存里的索引都没了, 为什么不需要重新排队索引 ready 的仓库? 什么情况下重建会变慢或花钱?
# 5. 通用评分器比第 16 周的宽(编造检查只看"确认"行的 `类.方法`)。Part C 的一致率说明了什么, 又说明不了什么?
