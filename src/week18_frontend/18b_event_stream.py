"""
18b 事件流渲染: 实验脚本(任务说明见 18b_event_stream.md), 不调用模型

    cd src && python week18_frontend/18b_event_stream.py [render|reconnect|limit|all]

真实的浏览器(Playwright + 本机缓存的 Chromium)打开生产构建的前端, 后端是假模型服务, 都是真进程。
    render     按帧合并 vs 每个事件一次更新: React 渲染次数、长任务(long task)、总耗时, 每种 3 次
    reconnect  任务进行中后端被 kill -9 再重启: fetch 流(手写重连) / EventSource 经 BFF / EventSource 直连后端(stream token);
               最后界面和服务端日志是否一致(不丢不重); 直连时 token 过期之后再断一次会怎样
    limit      HTTP/1.1 下同一个源最多约 6 个连接: 开 N 个任务页(每个占一个 SSE 连接)后再开一个页面要等多久
"""

import json
import statistics
import sys
import time

from stack import RESULTS, Stack, browser, browser_result, browser_start, build_web


def render() -> dict:
    out = {}
    with Stack(
        "18b", FAKE_MODEL_DELAY=0.2, FAKE_TOKEN_DELAY=0.001, FAKE_WORDS=1500
    ) as s:
        for mode in ("frame", "each"):
            runs = []
            for _ in range(3):
                task = s.submit()
                runs.append(
                    browser(
                        "stream",
                        {
                            "url": f"{s.web}/tasks/{task}?render={mode}",
                            "timeout": 120000,
                        },
                    )
                    | {"events": len(s.stored_events(task))}
                )
            out[mode] = {
                "events": runs[0]["events"],
                "renders": [r["renders"] for r in runs],
                "long_tasks": [r["longTasks"] for r in runs],
                "long_task_ms": [r["longTaskMs"] for r in runs],
                "seconds_median": statistics.median(r["seconds"] for r in runs),
                "answer_chars": len(runs[0]["answer"]),
            }
    print(json.dumps(out, indent=1))
    return out


def one_reconnect(s: Stack, transport: str, kill_after: float, down_for: float) -> dict:
    task = s.submit()
    page = browser_start(
        "stream",
        {"url": f"{s.web}/tasks/{task}?transport={transport}", "timeout": 180000},
    )
    time.sleep(kill_after)
    s.kill_backend()
    time.sleep(down_for)
    s.start_backend()
    got = browser_result(page, timeout=300)
    stored = s.stored_events(task)
    result = next((e for e in reversed(stored) if e["type"] == "result"), {})
    return {
        "transport": transport,
        "finished": not got["timedOut"],
        "connection_shown": got["connection"],
        "status": got["status"],
        "reconnects": got["reconnects"],
        "last_event_ui": got["lastEvent"],
        "last_event_server": stored[-1]["id"],
        "answer_matches": got["answer"] == result.get("answer"),
        "timeline_items": len(got["timeline"]),
    }


def reconnect() -> dict:
    rows = []
    with Stack("18b", FAKE_MODEL_DELAY=1.0, FAKE_TOKEN_DELAY=0.02) as s:
        for transport in ("fetch", "eventsource", "direct"):
            rows.append(one_reconnect(s, transport, kill_after=2.5, down_for=1.0))
    # direct again with a fixed signing secret: tokens issued before the restart still verify afterwards
    with Stack(
        "18b",
        FAKE_MODEL_DELAY=1.0,
        FAKE_TOKEN_DELAY=0.02,
        SERVICE_STREAM_SECRET="x" * 32,
    ) as s:
        rows.append(
            one_reconnect(s, "direct", kill_after=2.5, down_for=1.0)
            | {"case": "fixed_secret"}
        )
    # the stream token lives 60 s: a disconnect after that leaves the browser with an expired token
    with Stack(
        "18b-slow",
        FAKE_MODEL_DELAY=35.0,
        FAKE_TOKEN_DELAY=0.0,
        SERVICE_STREAM_SECRET="x" * 32,
    ) as s:
        rows.append(
            one_reconnect(s, "direct", kill_after=62, down_for=1.0)
            | {"case": "after_token_expiry"}
        )
        rows.append(
            one_reconnect(s, "fetch", kill_after=62, down_for=1.0)
            | {"case": "after_token_expiry"}
        )
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    return {"rows": rows}


def limit() -> dict:
    rows = []
    # auth off: the per-user limit of 2 running tasks would refuse the extra streams before the browser does
    with Stack(
        "18b",
        auth=False,
        FAKE_MODEL_DELAY=60.0,
        FAKE_TOKEN_DELAY=0.0,
        SERVICE_WORKERS=16,
        SERVICE_MAX_QUEUE=32,
    ) as s:
        for n in (4, 5, 6, 7):
            tasks = [s.submit() for _ in range(n)]
            rows.append(
                browser(
                    "limit",
                    {"web": s.web, "tasks": tasks, "probeTimeout": 15000},
                    timeout=300,
                )
            )
            for t in tasks:
                import httpx

                httpx.post(f"{s.web}/api/v1/tasks/{t}/cancel")
            print(json.dumps(rows[-1]))
    return {"rows": rows}


PARTS = {"render": render, "reconnect": reconnect, "limit": limit}


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    build_web()
    names = list(PARTS) if part == "all" else [part]
    results = {}
    for name in names:
        print(f"== {name}", flush=True)
        results[name] = PARTS[name]()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"18b_{part}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1)
    )


if __name__ == "__main__":
    main()
