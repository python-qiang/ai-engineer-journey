"""
18c 交互控制: 实验脚本(任务说明见 18c_interaction.md), 不调用模型

    cd src && python week18_frontend/18c_interaction.py

真浏览器 + 生产构建 + 假模型后端(每次模型调用 1 秒, 一个任务 3 次调用)。
    close     任务进行中关掉页面: 后端的任务还在跑吗, 模型调用做完了几次
    stop      点"停止": 多久停下, 少做了几次模型调用; 连点两下会怎样
    versions  重新生成 / 编辑后重发: 新任务带 parent_id, 两边页面都能看到版本链接
    draft     草稿存在浏览器里, 任务历史来自服务端(换一个没有本地存储的浏览器也能看到)
"""

import json
import time

from stack import RESULTS, Stack, browser, build_web


def counts(s: Stack, task: str) -> dict:
    events = s.stored_events(task)
    return {
        "final_status": next(
            e["status"] for e in reversed(events) if e["type"] == "end"
        ),
        "model_calls": sum(1 for e in events if e["type"] == "model_start"),
        "cancel_requested": sum(1 for e in events if e["type"] == "cancel_requested"),
    }


def wait_end(s: Stack, task: str, timeout=60):
    deadline = time.monotonic() + timeout
    while not any(e["type"] == "end" for e in s.stored_events(task)):
        assert time.monotonic() < deadline
        time.sleep(0.2)


def main():
    build_web()
    out = {}
    with Stack("18c", FAKE_MODEL_DELAY=1.0, FAKE_TOKEN_DELAY=0.01) as s:
        base = {"web": s.web}
        task = s.submit()
        closed = browser(
            "controls", {**base, "task": task, "scenario": "close", "after": 1200}
        )
        wait_end(s, task)
        out["close"] = closed | counts(s, task)

        task = s.submit()
        out["stop"] = browser(
            "controls", {**base, "task": task, "scenario": "stop", "after": 1200}
        ) | counts(s, task)
        task = s.submit()
        out["stop_double_click"] = browser(
            "controls",
            {**base, "task": task, "scenario": "stop", "after": 1200, "double": True},
        ) | counts(s, task)

        task = s.submit()
        v = browser("controls", {**base, "task": task, "scenario": "versions"})
        tasks = {
            t["id"]: t for t in __import__("httpx").get(f"{s.web}/api/v1/tasks").json()
        }
        out["versions"] = v | {
            "regenerated_parent_ok": tasks[v["regenerated"]]["parent_id"] == task,
            "edited_parent_ok": tasks[v["edited"]]["parent_id"] == v["regenerated"],
        }
        out["draft"] = browser("controls", {**base, "scenario": "draft"})
    for k, v in out.items():
        print(k, json.dumps(v, ensure_ascii=False))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "18c.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
