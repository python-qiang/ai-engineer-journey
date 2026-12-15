"""
18e 北极星报告视图: 实验脚本(任务说明见 18e_report_view.md), 不调用模型

    cd src && python week18_frontend/18e_report_view.py

真浏览器 + 生产构建 + 假模型后端。
    report     证据表渲染成报告组件: 可信程度、服务端核对位置的结果、"标为确认但核对不上"的行
    approval   审批卡: 批准 / 改参数后批准 / 拒绝 / 连点两次批准 / 同一个任务开两个页面; 数评论表里实际发了几条
"""

import json
import sqlite3

from stack import RESULTS, ROOT, Stack, browser, build_web

COMMENT_QUESTION = "分析 Client.send 的影响, 然后发一条评论"
REPORT = """`Client.send` 的改动会影响 `Client.request`。

| 结论 | 证据 | 可信程度 |
|---|---|---|
| `Client.send` 的定义 | httpx/_client.py:879 | 确认 |
| `Client.request` 调用 `send` | httpx/_client.py:880 | 确认 |
| `Client.stream` 受影响 | httpx/_client.py:99999 | 确认 |
| `AsyncClient.send` 可能受影响 | httpx/_client.py:1603 | 推测 |
| 超时默认 5 秒 | docs/advanced/timeouts.md | 确认 |
| 钩子里的调用 | 动态调用, 无法静态确定 | 需要验证 |
"""


def comments(s: Stack, task: str) -> list[str]:
    conn = sqlite3.connect(s.data / "comments.sqlite")
    rows = [
        r[0]
        for r in conn.execute("SELECT comment FROM comments WHERE task_id = ?", (task,))
    ]
    conn.close()
    return rows


def main():
    build_web()
    out = {}
    answer = ROOT / "devenv_temp" / "test_results" / "week18" / "18e_report.md"
    answer.parent.mkdir(parents=True, exist_ok=True)
    answer.write_text(REPORT, encoding="utf-8")
    with Stack(
        "18e", FAKE_MODEL_DELAY=0.1, FAKE_TOKEN_DELAY=0.0, FAKE_ANSWER_FILE=answer
    ) as s:
        out["report"] = browser(
            "report", {"web": s.web, "task": s.submit(), "scenario": "report"}
        )
    with Stack("18e", FAKE_MODEL_DELAY=0.3, FAKE_TOKEN_DELAY=0.0) as s:
        for scenario in ("approve", "edit", "reject", "double", "two_tabs"):
            task = s.submit(COMMENT_QUESTION)
            print("running", scenario, flush=True)
            out[scenario] = browser(
                "report", {"web": s.web, "task": task, "scenario": scenario}
            ) | {
                "comments": comments(s, task),
                "decision_events": sum(
                    1 for e in s.stored_events(task) if e["type"] == "decision"
                ),
            }
    with Stack("18e", FAKE_MODEL_DELAY=0.1, FAKE_TOKEN_DELAY=0.0) as s:
        out["ask_double"] = browser("report", {"web": s.web, "scenario": "ask_double"})
        out["regenerate_double"] = browser(
            "report",
            {"web": s.web, "task": s.submit(), "scenario": "regenerate_double"},
        )
        out["tasks_created"] = len(
            __import__("httpx").get(f"{s.web}/api/v1/tasks").json()
        )
    for k, v in out.items():
        print(k, json.dumps(v, ensure_ascii=False))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "18e.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
