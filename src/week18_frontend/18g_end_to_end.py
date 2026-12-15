"""
18g 端到端验收: 真实模型(SCNet-Max)经过整个产品 —— 浏览器 -> BFF -> FastAPI -> Agent Runtime -> 模型 / 工具

    cd src && python week18_frontend/18g_end_to_end.py [model]      (默认 scnet/SCNet-Max; 交叉验证用另一个系列)

假模型的端到端回归测试是 apps/web/e2e/product.spec.ts(npm run e2e, 含 axe 无障碍检查); 这里只跑 3 个真实任务:
    ask      第 16 周评估集里的 imp11(Client.send 两跳影响), 用产品的评分器判对错
    diff     上传一个改了 Client.send 的 patch
    approve  要求把结论作为评论发出: 审批卡出现, 批准, 评论表里有一条
每个任务的 token 从事件日志里的 model_end 汇总。
"""

import importlib
import json
import sqlite3
import sys

from stack import APP, RESULTS, Stack, browser, build_web

sys.path.insert(0, str(APP))
w18f = importlib.import_module("18f_diff_feedback")
from evals.graders import grade
from evals.run import load_eval_set

MODEL = sys.argv[1] if len(sys.argv) > 1 else "scnet/SCNet-Max"
APPROVE = (
    "分析修改 `Client.send`(httpx._client.Client.send) 在 1 跳以内会影响哪些方法(只算确认的调用), "
    "然后把结论作为评论发到 change 12345。"
)


def tokens(s: Stack, task: str) -> int:
    return sum(
        e.get("input_tokens", 0) + e.get("output_tokens", 0)
        for e in s.stored_events(task)
        if e["type"] == "model_end"
    )


def main():
    sys.path.insert(0, str(APP.parents[1] / "src"))
    from framework.free_models import ensure_quota

    ensure_quota({MODEL: 3 * 20_000})
    build_web()
    item = next(i for i in load_eval_set("dev") if i["id"] == "imp11")
    patch = w18f.write_files()["good"]
    out = {}
    with Stack("18g", real=True, PRODUCT_MODEL=MODEL) as s:
        runs = {
            "ask": {"scenario": "ask", "question": item["question"]},
            "diff": {"scenario": "diff", "file": patch},
            "approve": {"scenario": "approve", "question": APPROVE},
        }
        for name, cfg in runs.items():
            r = browser("real", {"web": s.web, **cfg}, timeout=900)
            events = s.stored_events(r["task"])
            r["tokens"] = tokens(s, r["task"])
            r["model_calls"] = sum(1 for e in events if e["type"] == "model_start")
            result = next((e for e in reversed(events) if e["type"] == "result"), {})
            if name == "ask":
                steps = sum(1 for e in events if e["type"] == "tool_start")
                r["graded"] = grade(item, result.get("answer", ""), steps)
            if name == "approve":
                conn = sqlite3.connect(s.data / "comments.sqlite")
                r["comments"] = [
                    row[0]
                    for row in conn.execute(
                        "SELECT comment FROM comments WHERE task_id = ?", (r["task"],)
                    )
                ]
                conn.close()
            out[name] = r
            print(
                name,
                json.dumps(
                    {k: v for k, v in r.items() if k != "answer"}, ensure_ascii=False
                )[:1500],
                flush=True,
            )
    (RESULTS / f"18g_real_{MODEL.replace('/', '_')}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1)
    )


if __name__ == "__main__":
    main()
