"""
第3周 - 第5节 - 任务1: 输出校验与重试机制

基于 03a、04a 扩展: 03a / 04a 里有两类"格式对了、校验没过"的情况 ——
弱模型 qwen2.5:1.5b 在 JSON Mode 下关键词超限(J2), deepseek 在 json_schema 下 reason 超长(S1)。
这里给它们加上"校验 -> 把错误反馈给模型 -> 重试 -> 兜底"的防御链, 看能救回多少、花多少钱。

=== 本任务完成后你需要掌握的 ===

1. 防御链的四个环节(framework/structured.py 的 extract_with_retry):
   - 校验: Pydantic model_validate_json, 失败拿到 e.errors()
   - 反馈重试: 把模型上一次的输出作为 assistant 消息、把错误列表(字段 + 说明)作为 user 消息追加进对话, 再调一次
   - 上限: max_attempts(本任务 3 次), 防止无限循环烧钱
   - 兜底(fallback): 超过上限后返回什么。默认返回 None 并记日志, 让调用方知道"这条需要人工看";
     返回一个编造的默认值(如 sentiment=中性)会把失败伪装成正常数据, 混进统计里
2. 对照组: 重试有效, 是因为"错误信息"起了作用, 还是只是"再抽一次签"(重采样)?
   - feedback=False: 失败后原样重发同一个请求。和 feedback=True 比, 才知道反馈本身值多少
3. 指标:
   - first-pass rate(一次通过率): 第一次就通过校验的比例, 衡量"模型 + prompt + 约束"本身的质量
   - final pass rate(最终通过率)、平均调用次数、兜底条数
   - 额外 token: 每次重试都要把整段对话重发一遍, 成本按调用次数增长
4. 失败日志: 最终失败的样本连同每次的输出和错误写进 JSONL, 是下一轮改 prompt / 改 schema 的依据

=== 本任务不需要关心的 ===

- 第 15 周 Harness 的 self-correction 循环(执行 -> 报错 -> 修正): 思路相同, 对象从"JSON"变成"代码 / 工具调用"
- 指数退避(exponential backoff)这类针对 429 / 5xx 的网络重试 -> 第 1 周 01a 已经讲过, 和"校验失败重试"是两回事
- Instructor 等现成库 -> 第 9 周对照; 它的核心就是本文件这套逻辑

=== 练习 ===

1. 读 framework/structured.py 的 extract_with_retry 和 feedback_message
2. 两种失败场景 × 两种重试方式, 每个 18 条评论, 最多 3 次:
   - A: qwen2.5:1.5b + 04c C2 prompt + JSON Mode
   - B: deepseek-v4.1-flash + 04a S1 极简 prompt + json_schema(ReviewAnalysis)
   - 每个场景分别跑 feedback=True 和 feedback=False
3. 统计 first-pass / final pass / 平均次数 / 兜底 / 正确率 / token, 最终失败的写进 05a_failures.jsonl
4. 写结论: 反馈比重采样多救回多少? 重试会不会改变情感判断(格式修好了, 答案变了吗)? 你会在生产里设几次上限?

   运行: python 05a_validate_retry.py
   结果追加到 devenv_temp/test_results/week03/05a_validate_retry.md

=== 提示 ===

- 百炼的 JSON Mode 要求 messages 含 "json", feedback_message 里有 "JSON" 字样, 重试时不会触发 400
- 正确率只在最终通过的样本上算; 兜底的样本记为无效, 不算答错
- 每次重试都重发完整对话, 所以 prompt tokens 会累加, 看总量而不是平均值
"""

# ============================================================
# 你的代码写在下面
# ============================================================

import json
from pathlib import Path

import httpx
from review_eval import DATASET, task04c
from review_models import ReviewAnalysis

from framework.consts import LOCAL_WEAK_MODEL, ollama_base_url
from framework.structured import extract_with_retry, json_schema_format

MAX_ATTEMPTS = 3
RESULTS_DIR = (
    Path(__file__).resolve().parents[2] / "devenv_temp" / "test_results" / "week03"
)


def build_s1(review):
    return [{"role": "user", "content": f"分析这条商品评论的情感。\n评论：{review}"}]


SCENARIOS = {
    "A: qwen2.5:1.5b + C2 + JSON Mode": {
        "model": LOCAL_WEAK_MODEL,
        "url": ollama_base_url,
        "build": task04c.build_c2,
        "response_format": {"type": "json_object"},
    },
    "B: deepseek-v4.1-flash + S1 + json_schema": {
        "model": "deepseek-v4.1-flash",
        "build": build_s1,
        "response_format": json_schema_format(ReviewAnalysis),
    },
}


def run_scenario(spec, feedback):
    rows = []
    for item in DATASET:
        kwargs = {k: spec[k] for k in ("model", "response_format") if k in spec}
        if "url" in spec:
            kwargs["url"] = spec["url"]
        try:
            result = extract_with_retry(
                spec["build"](item["review"]),
                ReviewAnalysis,
                max_attempts=MAX_ATTEMPTS,
                feedback=feedback,
                **kwargs,
            )
        except (RuntimeError, httpx.HTTPError) as e:
            rows.append(
                {
                    "item": item,
                    "error": f"{type(e).__name__}: {str(e)[:120]}",
                    "attempts": [],
                }
            )
            continue
        first_label = _label(result.attempts[0].raw)
        rows.append(
            {
                "item": item,
                "error": None,
                "passed": result.passed,
                "first_pass": not result.attempts[0].errors,
                "n_attempts": len(result.attempts),
                "correct": None
                if not result.passed
                else result.value.sentiment.value == item["gt"],
                "label_changed": result.passed
                and first_label is not None
                and first_label != result.value.sentiment.value,
                "prompt_tokens": sum(
                    (a.usage or {}).get("prompt_tokens", 0) for a in result.attempts
                ),
                "completion_tokens": sum(
                    (a.usage or {}).get("completion_tokens", 0) for a in result.attempts
                ),
                "attempts": [
                    {"raw": a.raw, "errors": a.errors} for a in result.attempts
                ],
            }
        )
    return rows


def _label(raw):
    _, _, obj = task04c.parse_output(raw or "")
    return task04c.extract_label(obj) if obj else None


def summarize(rows):
    ok = [r for r in rows if not r["error"]]
    return {
        "n": len(rows),
        "api_error": len(rows) - len(ok),
        "first_pass": sum(r["first_pass"] for r in ok),
        "final_pass": sum(r["passed"] for r in ok),
        "fallback": sum(not r["passed"] for r in ok),
        "avg_attempts": sum(r["n_attempts"] for r in ok) / len(ok) if ok else 0,
        "correct": sum(r["correct"] is True for r in ok),
        "label_changed": sum(r["label_changed"] for r in ok),
        "prompt_tokens": sum(r["prompt_tokens"] for r in ok),
        "completion_tokens": sum(r["completion_tokens"] for r in ok),
    }


def main():
    results = {}
    for name, spec in SCENARIOS.items():
        for feedback in (True, False):
            results[f"{name} | {'feedback' if feedback else 'resample'}"] = (
                run_scenario(spec, feedback)
            )

    print(
        "| Scenario | first pass | final pass | fallback | avg calls | correct | label changed by retry | "
        "prompt tok | completion tok | api error |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, rows in results.items():
        s = summarize(rows)
        n = s["n"]
        print(
            f"| {name} | {s['first_pass']}/{n} | {s['final_pass']}/{n} | {s['fallback']} | {s['avg_attempts']:.2f} | "
            f"{s['correct']}/{n} | {s['label_changed']} | {s['prompt_tokens']} | {s['completion_tokens']} | "
            f"{s['api_error']} |"
        )

    print("\n### Errors seen on first attempts")
    for name, rows in results.items():
        kinds = {}
        for r in rows:
            for e in r["attempts"][0]["errors"] if r["attempts"] else []:
                key = f"{'.'.join(map(str, e['loc'])) or '<root>'}:{e['type']}"
                kinds[key] = kinds.get(key, 0) + 1
        print(f"- {name}: {kinds}")

    failures_path = RESULTS_DIR / "05a_failures.jsonl"
    with open(failures_path, "a", encoding="utf-8") as f:
        for name, rows in results.items():
            for r in rows:
                if r["error"] or not r["passed"]:
                    f.write(
                        json.dumps({"scenario": name, **r}, ensure_ascii=False) + "\n"
                    )
    print(f"\nfinal failures appended to {failures_path.name}")


if __name__ == "__main__":
    import contextlib
    from datetime import datetime, timezone

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "05a_validate_retry.md"
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n{'#' * 70}")
        print(f"# RUN: {datetime.now(timezone.utc).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        print(f"{'#' * 70}")
        main()
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §5.3) ===

1. 为什么兜底返回 None 而不是一个默认的 ReviewAnalysis(sentiment=中性 ...)? 默认值在什么场景下是可以接受的?
2. feedback=False 这个对照组回答了什么问题? 如果两者的最终通过率一样, 说明什么?
3. 重试修好了格式, 但情感标签变了(label changed)。这是好事还是坏事? 你怎么判断?
4. 每多重试一次, 成本为什么不是"多一次调用"那么简单?
5. 本实验里一次通过率最低的场景, 应该优先加重试, 还是优先改 prompt / schema? 为什么?
"""
