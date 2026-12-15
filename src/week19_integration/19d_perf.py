"""
19d 性能与成本基线: 实验脚本(任务说明见 19d_perf.md)

    cd src && python week19_integration/19d_perf.py real <label>   # 经 compose 里正在跑的服务(真实模型), label 写进文件名
    cd src && python week19_integration/19d_perf.py load           # 假模型, 本机起真进程, 多个用户同时提交

real: 从评估集 dev 里取 20 道题(影响分析 8、文档问答 8、动态调用 2、不存在的符号 2), 一道一道经 BFF 提交、收 SSE,
      记: 提交到 202 / 第一个事件 / 第一个 token / 结束的时间, 模型调用次数、每次调用的耗时、工具耗时、token;
      用第 16 周的评分器判对错, 按百炼官网价格(高峰时段, 不算缓存命中)折算成本。
load: N 个用户(各自登录, 各自的会话)同时开始, 每人连续提交 3 个任务; N = 1 / 4 / 8 / 16。
      看每个任务从提交到结束的时间、排队时间、被拒绝(429 / 503)的次数。
"""

import importlib
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "apps" / "codebase-intel"
RESULTS = ROOT / "devenv_temp" / "test_results" / "week19"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src" / "week18_frontend"))
sys.path.insert(0, str(APP))
compose = importlib.import_module("19c_compose")

# yuan per million tokens, Bailian's list price for deepseek-v4.1-flash-1214 at peak hours (bl model list, 2026-12-15)
PRICE = {"input": 2.0, "output": 8.0}
PICK = {"impact": 8, "doc_qa": 8, "dynamic": 2, "nonexistent": 2}


def pick_questions() -> list[dict]:
    from evals.run import load_eval_set

    dev = load_eval_set("dev")
    out = []
    for kind, n in PICK.items():
        out += [q for q in dev if q["kind"] == kind][:n]
    return out


def timed_task(session, question: str) -> dict:
    t0 = time.time()
    r = session.http.post("/api/v1/repos/httpx/tasks", json={"question": question})
    r.raise_for_status()
    task = r.json()["id"]
    accepted = time.time()
    received = []
    with session.http.stream(
        "GET",
        f"/api/v1/tasks/{task}/events",
        timeout=httpx.Timeout(900, connect=10),
    ) as resp:
        current = {}
        for line in resp.iter_lines():
            if line == "":
                if current.get("event"):
                    current["t"] = time.time()
                    received.append(current)
                    if current["event"] == "end":
                        break
                current = {}
            elif not line.startswith(":"):
                name, _, value = line.partition(":")
                current[name] = value.removeprefix(" ")
    events = [(e["event"], json.loads(e["data"]), e["t"]) for e in received]
    first_token = next((t for k, _, t in events if k == "token"), None)
    model_ends = [d for k, d, _ in events if k == "model_end"]
    starts = [d["ts"] for k, d, _ in events if k == "model_start"]
    ends = [d["ts"] for d in model_ends]
    model_seconds = sum(b - a for a, b in zip(starts, ends, strict=False))
    result = next((d for k, d, _ in events if k == "result"), {})
    end = events[-1][2]
    return {
        "task": task,
        "accepted_ms": round((accepted - t0) * 1000),
        "first_event_ms": round((events[0][2] - t0) * 1000),
        "first_token_s": round(first_token - t0, 2) if first_token else None,
        "total_s": round(end - t0, 2),
        # agent turns; the docs reranker's calls run inside the search_docs tool (node "tools") and are billed too
        "model_calls": sum(d.get("node") != "tools" for d in model_ends),
        "rerank_calls": sum(d.get("node") == "tools" for d in model_ends),
        "model_s": round(model_seconds, 2),
        "input_tokens": sum(d.get("input_tokens", 0) for d in model_ends),
        "output_tokens": sum(d.get("output_tokens", 0) for d in model_ends),
        "events": len(events),
        "answer": result.get("answer", ""),
        "tool_calls": sum(len(d.get("tool_calls", [])) for d in model_ends),
        "status": next(d["status"] for k, d, _ in events if k == "end"),
    }


def pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, round(p / 100 * (len(values) - 1)))]


def real(label: str) -> None:
    from evals.graders import grade

    path = RESULTS / f"19d_real_{label}.json"
    runs = json.loads(path.read_text()) if path.exists() else {}
    session = compose.Session()
    for q in pick_questions():
        if q["id"] in runs:
            continue
        r = timed_task(session, q["question"])
        g = grade(q, r["answer"], r["tool_calls"])
        runs[q["id"]] = r | {"kind": q["kind"], "correct": bool(g.get("correct"))}
        print(
            q["id"],
            q["kind"],
            {
                k: r[k]
                for k in (
                    "first_token_s",
                    "total_s",
                    "model_calls",
                    "input_tokens",
                    "output_tokens",
                )
            },
            runs[q["id"]]["correct"],
            flush=True,
        )
        path.write_text(json.dumps(runs, ensure_ascii=False, indent=1))
    report(runs)


def report(runs: dict) -> None:
    rows = list(runs.values())
    by_kind = {}
    for r in rows:
        by_kind.setdefault(r["kind"], []).append(r)
    by_kind["all"] = rows
    print(
        f"{'kind':12} {'n':>3} {'ok':>3} {'1st ev ms p50':>13} {'1st tok s p50/p95':>18} {'total s p50/p95':>16} "
        f"{'calls':>5} {'in tok':>7} {'out tok':>7} {'model %':>7} {'yuan/task':>9}"
    )
    for kind, rs in by_kind.items():
        cost = [
            (r["input_tokens"] * PRICE["input"] + r["output_tokens"] * PRICE["output"])
            / 1e6
            for r in rs
        ]
        tok = [r["first_token_s"] for r in rs if r["first_token_s"] is not None]
        print(
            f"{kind:12} {len(rs):>3} {sum(r['correct'] for r in rs):>3} "
            f"{statistics.median(r['first_event_ms'] for r in rs):>13.0f} "
            f"{statistics.median(tok):>8.1f}/{pct(tok, 95):<8.1f} "
            f"{statistics.median(r['total_s'] for r in rs):>7.1f}/{pct([r['total_s'] for r in rs], 95):<7.1f} "
            f"{statistics.mean(r['model_calls'] for r in rs):>5.1f} "
            f"{statistics.mean(r['input_tokens'] for r in rs):>7.0f} {statistics.mean(r['output_tokens'] for r in rs):>7.0f} "
            f"{100 * sum(r['model_s'] for r in rs) / sum(r['total_s'] for r in rs):>6.0f}% "
            f"{statistics.mean(cost):>9.4f}"
        )


# ---------- load: scripted model, real processes ----------


def load(workers: int = 4, counts=(1, 4, 8, 16)) -> None:
    from stack import APP as STACK_APP
    from stack import Stack

    out = {}
    with Stack(
        "19d", FAKE_MODEL_DELAY=0.5, FAKE_TOKEN_DELAY=0.01, SERVICE_WORKERS=workers
    ) as s:
        users = [f"u{i}" for i in range(16)]
        for u in users:
            subprocess.run(
                [sys.executable, "-m", "codebase_intel.main", "add-user", u],
                cwd=STACK_APP,
                env=s._env(),
                input="load-test password\n",
                capture_output=True,
                text=True,
                check=True,
            )
        sessions = {}
        for u in users:
            c = httpx.Client(base_url=s.web, headers={"origin": s.web}, timeout=120)
            c.post(
                "/api/auth/login",
                json={"username": u, "password": "load-test password"},
            ).raise_for_status()
            sessions[u] = c
        for n in counts:
            results, lock = [], threading.Lock()

            def user(name, results=results, lock=lock):
                for _ in range(3):
                    t0 = time.time()
                    r = sessions[name].post(
                        "/api/v1/repos/httpx/tasks",
                        json={"question": "改了 Client.send 会影响什么?"},
                    )
                    if r.status_code != 202:
                        with lock:
                            results.append({"status": r.status_code})
                        continue
                    task = r.json()["id"]
                    with sessions[name].stream(
                        "GET", f"/api/v1/tasks/{task}/events"
                    ) as resp:
                        first_running = None
                        for line in resp.iter_lines():
                            if (
                                line.startswith("data:")
                                and '"to": "running"' in line
                                and first_running is None
                            ):
                                first_running = time.time()
                            if line.startswith("event: end"):
                                break
                    with lock:
                        results.append(
                            {
                                "status": 202,
                                "total": time.time() - t0,
                                "queued": (first_running or t0) - t0,
                            }
                        )

            threads = [threading.Thread(target=user, args=(u,)) for u in users[:n]]
            start = time.time()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            wall = time.time() - start
            ok = [r for r in results if r["status"] == 202]
            out[n] = {
                "tasks": len(ok),
                "rejected": {
                    str(c): sum(r["status"] == c for r in results)
                    for c in {r["status"] for r in results}
                    if c != 202
                },
                "total_p50": round(statistics.median(r["total"] for r in ok), 2),
                "total_p95": round(pct([r["total"] for r in ok], 95), 2),
                "queued_p50": round(statistics.median(r["queued"] for r in ok), 2),
                "queued_p95": round(pct([r["queued"] for r in ok], 95), 2),
                "tasks_per_min": round(len(ok) / wall * 60, 1),
            }
            print(n, out[n], flush=True)
        for c in sessions.values():
            c.close()
    (RESULTS / f"19d_load_w{workers}.json").write_text(json.dumps(out, indent=1))


# ---------- page: how heavy is a finished task's page ----------


def page() -> None:
    """Opens the finished tasks with the most events (the compose service, real-model history) in a real browser:
    time until the timeline is complete, React long tasks, DOM size. Decides whether the timeline needs virtualizing."""
    session = compose.Session()
    tasks = session.http.get("/api/v1/tasks?limit=50").json()
    sized = sorted(
        (
            (len(session.events(t["id"])), t["id"])
            for t in tasks
            if t["status"] == "succeeded"
        ),
        reverse=True,
    )[:3]
    script = f"""
import {{ chromium }} from "@playwright/test";
const b = await chromium.launch({{ executablePath: {json.dumps(str(compose.CHROME))} }});
const ctx = await b.newContext();
await ctx.addCookies([{{ name: "ci_session", value: {json.dumps(session.cookie_value)}, url: "{compose.WEB}" }}]);
const out = [];
for (const id of {json.dumps([t for _, t in sized])}) {{
  const page = await ctx.newPage();
  await page.addInitScript(() => {{
    window.__long = [];
    new PerformanceObserver((l) => l.getEntries().forEach((e) => window.__long.push(e.duration))).observe({{ type: "longtask", buffered: true }});
  }});
  const t0 = Date.now();
  await page.goto("{compose.WEB}/tasks/" + id);
  await page.locator('.task[data-ended="true"]').waitFor({{ timeout: 30000 }});
  const ms = Date.now() - t0;
  const m = await page.evaluate(() => ({{ long: window.__long, nodes: document.querySelectorAll("*").length,
    items: document.querySelectorAll(".timeline li").length }}));
  out.push({{ id, ms, longTasks: m.long.length, longMs: Math.round(m.long.reduce((a, x) => a + x, 0)), nodes: m.nodes, items: m.items }});
  await page.close();
}}
console.log(JSON.stringify(out));
await b.close();
"""
    path = ROOT / "apps" / "web" / "e2e" / "measure" / ".page-check.mjs"
    path.write_text(script)
    try:
        r = subprocess.run(
            ["node", str(path)],
            cwd=ROOT / "apps" / "web",
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    finally:
        path.unlink()
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    out = [
        row | {"events": n}
        for row, (n, _) in zip(
            json.loads(r.stdout.strip().splitlines()[-1]), sized, strict=True
        )
    ]
    for row in out:
        print(row)
    (RESULTS / "19d_page.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "real":
        real(sys.argv[2])
    elif sys.argv[1] == "report":
        report(json.loads((RESULTS / f"19d_real_{sys.argv[2]}.json").read_text()))
    elif sys.argv[1] == "page":
        page()
    else:
        # load [workers]: SERVICE_WORKERS (the default 4, or more to see whether the queue goes away)
        workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
        load(workers, (1, 4, 8, 16) if workers == 4 else (16,))
