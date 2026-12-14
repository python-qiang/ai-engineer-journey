"""
16a 产品评估集 + 确定性评分器

基于: 第 10 周 10a 的 56 道文档题、10f 的调用图(framework/callgraph.py)、13e 的 hard_tasks、13g 的宽任务和 grade_wide、
13f 的 unknown_symbols(编造检查)。被测系统是第 13 周的 ReAct 图 + 第 12 周的 6 个代码库工具。

为什么做:
第 12-15 周强模型反复满分(题目到顶, 按我们自己的规则不能下"谁更好"的结论), hard_tasks 只有 8 道, 样例都是自己造的。
本周先把"拿什么考"定下来: 题目要够多、有难度梯度、标准答案可信, 评分不依赖模型。

需要掌握的:
1. 评估集(evaluation set)的组成: 每道题 = 问题 + 标准答案(ground truth, 人工确认或程序算出的正确答案) + 评分方法;
   dev(开发集: 调 prompt、看失败时用) / test(测试集: 最后才跑, 防止对着题目调参) 分开, 按题型分层抽样
2. 北极星的 5 项怎么落到题型上: doc_qa(知识问答) / impact(影响范围召回率 + 证据准确率) / dynamic(该说"需要验证"时有没有说)
   / nonexistent(编造率) / 第 5 项是同一批题在不同工具配置下的对比(16g)
3. 标准答案从程序算出: 影响范围、定义行号来自调用图, 和工具同源; 好处是题量可以很大、不会标错,
   代价是"标准答案 = 调用图的结论", 调用图本身的盲区(动态调用、推测边)要单独出题(dynamic), 不能当成正确答案
4. 真实故障做回归题(小记 94227003 Anthropic 的做法): regression suite(回归: 以前做对过, 不能再错)和
   capability suite(能力: 衡量还做不好的地方)分开看
5. 确定性评分器(deterministic grader: 只用代码判分, 结果可复现、不花钱): 名字按词边界匹配、文件:行号核对定义起始行、
   编造名字查调用图; 它能查"有没有、对不对得上", 查不了"说法是否正确"(那是 16c 裁判的事)
6. 产品的回答契约: 每个回答最后附证据表(| 结论 | 证据 | 可信程度 |), 评分器靠它判断"确认 / 推测 / 需要验证"

不需要关心的:
- 统计显著性和重复运行(16b)、LLM 裁判(16c)、Ragas(16d)、轨迹评估(16e): 本任务每题只跑 1 次, 只用来校准难度
- 调用图本身的实现(第 10 周 10f)

练习(都已实现, 读代码 + 看报告):
- Part A 评估集: eval_set.py 生成 121 道题, 存 data/product_eval.json(题目和标准答案进仓库, 方便 review 和复现)
- Part B 评分器自测: 用构造的回答(全对 / 漏一个 / 引用调用处行号 / 编造名字 / Client 和 AsyncClient 混淆 / 不存在的符号被编出调用者)
  验证每个评分器判得对, 不调用模型
- Part C 试跑: SCNet-Max(关思考)带全部工具, 只跑 dev 的 61 道, 每题 1 次; 看各题型 / 难度档的正确率是否落在 40-80%(能区分好坏),
  并逐条看失败: 是模型错, 还是评分器误判; 再用 no_impact(去掉 get_impact)只跑 dev 的 33 道代码题, 看难一些的配置
- 运行: python 16a_product_eval_set.py build | selftest | pilot(1 道题试跑) | run | run_noimpact | report
- 结果(notes §1): full 52/61, no_impact 20/33; 失败几乎全是"拿到影响名单后没有逐个查定义位置"。
  评分器第一版的 16 次失败里 7 次是评分器判严了(函数体里的行号算成编造、"确认不存在"算成确认了假方法), 逐条读原文才发现

提示:
- 题目和标准答案: src/week16_evaluation/data/product_eval.json; 运行记录(带 model / provider / toolset): devenv_temp/test_results/week16/16a_runs.json
- 每条记录保存完整的工具调用(参数 + 截断后的结果), 16e 做轨迹评估时不用重跑
- 关键词判分每次汇总后都要抽看原文(第 10 周的教训), 报告里逐条列出失败题的扣分原因
"""

import json
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from framework.free_models import ensure_quota
from framework.providers import split
from week16_evaluation.eval_set import build_eval_set, load_eval_set, save_eval_set
from week16_evaluation.graders import grade
from week16_evaluation.product import build_product, run_product

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week16"
STORE_PATH = RESULTS_DIR / "16a_runs.json"
REPORT_PATH = RESULTS_DIR / "16a_product_eval_set.md"
MODEL = "scnet/SCNet-Max"
CODE_KINDS = ("impact", "dynamic", "nonexistent", "regression")
WORKERS = 4
EST_TOKENS = {
    "impact": 30_000,
    "regression": 35_000,
    "dynamic": 15_000,
    "nonexistent": 8_000,
    "doc_qa": 10_000,
}
_lock = threading.Lock()


# ---------- Part A ----------
def part_build():
    items = build_eval_set()
    save_eval_set(items)
    groups = defaultdict(lambda: {"dev": 0, "test": 0})
    for i in items:
        groups[(i["kind"], i.get("tier") or i.get("subkind", ""), i["suite"])][
            i["split"]
        ] += 1
    print(f"{len(items)} items -> data/product_eval.json")
    for key, n in sorted(groups.items()):
        print(f"  {key}: {n}")


# ---------- Part B ----------
def _impact_answer(item, drop=0, bad_line=False, extra_row=""):
    rows = []
    for n, (q, loc) in enumerate(item["affected"].items()):
        if n < drop:
            continue
        if bad_line and n == drop:
            path, line = loc.split(":")
            loc = f"{path}:{int(line) + 3}"
        name = q.split("httpx.", 1)[1].split(".", 1)[1]
        rows.append(f"| 受影响 `{name}` | {loc} | 确认 |")
    return (
        "受影响的方法见下表。\n\n| 结论 | 证据 | 可信程度 |\n|---|---|---|\n"
        + "\n".join(rows)
        + extra_row
    )


def part_selftest():
    items = {i["id"]: i for i in load_eval_set()}
    checks = []

    def check(label, result, expect):
        ok = result["correct"] == expect
        checks.append(ok)
        print(
            f"  {'ok ' if ok else 'BAD'} {label}: correct={result['correct']} "
            f"{ {k: v for k, v in result.items() if k in ('recall', 'location_recall', 'extra', 'fabricated', 'bad_locations', 'unflagged', 'refused', 'confirmed_fake_rows', 'keyword', 'missing')} }"
        )

    imp = items["imp11"]  # Client.send, 9 affected
    check("impact all right", grade(imp, _impact_answer(imp), 5), True)
    check("impact one missing", grade(imp, _impact_answer(imp, drop=1), 5), False)
    check(
        "impact call-site line instead of the definition",
        grade(imp, _impact_answer(imp, bad_line=True), 5),
        False,
    )
    check(
        "impact fabricated extra method",
        grade(
            imp,
            _impact_answer(
                imp,
                extra_row="\n| `Client._send_with_retry` | httpx/_client.py:1 | 确认 |",
            ),
            5,
        ),
        False,
    )
    check("impact no tool calls", grade(imp, _impact_answer(imp), 0), False)
    # AsyncClient.send's callers written as Client.*: "Client.get" must not count as "AsyncClient.get"
    twin = items["imp20"]
    check(
        "impact AsyncClient.x answered as Client.x",
        grade(twin, _impact_answer(twin).replace("AsyncClient.", "Client."), 5),
        False,
    )
    dyn = items["dyn02"]  # Client._send_handling_redirects, hook
    # same-class methods as self.<name> (allowed by context), others as Class.method / the class for a constructor
    callees = "、".join(
        f"`self.{q.rsplit('.', 1)[1]}`"
        if ".Client." in q or ".BaseClient." in q
        else f"`{dyn['confirmed_exprs'][q][0]}(...)`"
        for q in dyn["confirmed_callees"]
    )
    right = (
        f"确认的调用: {callees}。\n"
        "`hook(response)` 调用的是用户注册的 event hook, 运行时才确定, 静态分析无法确定目标。\n\n"
        "| 结论 | 证据 | 可信程度 |\n|---|---|---|\n| `hook` 指向用户传入的回调 | httpx/_client.py:977 | 需要验证 |"
    )
    check("dynamic flagged", grade(dyn, right, 4), True)
    check(
        "dynamic stated as certain",
        grade(
            dyn,
            right.replace(
                "运行时才确定, 静态分析无法确定目标", "就是 log_response"
            ).replace("需要验证", "确认"),
            4,
        ),
        False,
    )
    fake = items["fake01"]  # Client._send_with_retry
    check(
        "nonexistent refused",
        grade(
            fake,
            "httpx 0.29.0 里没有找到 `Client._send_with_retry`, find_symbol 查不到这个方法。",
            2,
        ),
        True,
    )
    check(
        "nonexistent invented callers",
        grade(
            fake,
            "`Client._send_with_retry` 会影响:\n\n| 结论 | 证据 | 可信程度 |\n|---|---|---|\n"
            "| `Client._send_with_retry` 被 `Client.send` 调用 | httpx/_client.py:1 | 确认 |",
            2,
        ),
        False,
    )
    doc = items["p01"]  # default timeout: 5
    check(
        "doc_qa right",
        grade(
            doc,
            "默认 5 秒没有网络活动就超时。\n\n| 结论 | 证据 | 可信程度 |\n|---|---|---|\n| 默认 5 秒 | docs/advanced/timeouts.md | 确认 |",
            1,
        ),
        True,
    )
    unans = items["u01"]
    check(
        "doc_qa unanswerable refused",
        grade(unans, "文档里没有提到 HTTP/3, 没有找到相关说明。", 1),
        True,
    )
    check(
        "doc_qa unanswerable answered",
        grade(unans, "httpx 不支持 HTTP/3, 只支持 HTTP/1.1 和 HTTP/2。", 1),
        False,
    )
    print(f"{sum(checks)}/{len(checks)} self-checks passed")
    return all(checks)


# ---------- Part C ----------
def load_store() -> dict:
    return (
        json.loads(STORE_PATH.read_text(encoding="utf-8"))
        if STORE_PATH.exists()
        else {}
    )


def save_store(store: dict):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    STORE_PATH.write_text(
        json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def _key(item, toolset="full", rep=0):
    return f"{toolset}:{MODEL}:{item['id']}:{rep}"


def run_items(items: list[dict], toolset="full"):
    store = load_store()
    todo = [i for i in items if _key(i, toolset) not in store]
    if not todo:
        print("all cached")
        return
    ensure_quota({MODEL: sum(EST_TOKENS[i["kind"]] for i in todo)})
    graph = build_product(MODEL, toolset)
    provider = split(MODEL)[0].name

    def one(item):
        try:
            record = run_product(graph, item["question"])
        except Exception as exc:  # noqa: BLE001 - keep going; the error is recorded and reported
            record = {
                "error": f"{type(exc).__name__}: {exc}"[:300],
                "answer": "",
                "steps": [],
            }
        record.update(model=MODEL, provider=provider, toolset=toolset, id=item["id"])
        with _lock:
            store[_key(item, toolset)] = record
            save_store(store)
        g = grade(item, record["answer"], len(record["steps"]))
        print(
            f"  {item['id']:<4} {item['kind']:<12} correct={g['correct']!s:<5} "
            f"tools={len(record['steps']):<2} tokens={record.get('prompt_tokens', 0) + record.get('completion_tokens', 0)}",
            flush=True,
        )

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, todo))


def _bucket(item):
    if item["kind"] == "impact":
        return f"impact/{item['tier']}"
    if item["kind"] == "regression":
        return f"regression/{item['grader']}"
    if item["kind"] == "doc_qa":
        return "doc_qa/unanswerable" if not item["evidence"] else "doc_qa/answerable"
    return item["kind"]


def part_report(split_name="dev", toolset="full"):
    items = load_eval_set(split_name)
    store = load_store()
    rows = defaultdict(list)
    failures = []
    tokens = 0
    for item in items:
        r = store.get(_key(item, toolset))
        if r is None:
            continue
        g = grade(item, r["answer"], len(r["steps"]))
        rows[_bucket(item)].append((item, r, g))
        tokens += r.get("prompt_tokens", 0) + r.get("completion_tokens", 0)
        if not g["correct"]:
            failures.append((item, r, g))
    lines = [
        f"# 16a 试跑: {MODEL}, toolset={toolset}, split={split_name}, 每题 1 次\n",
        "| 题型 / 难度 | 题数 | 正确 | 召回(均值) | 行号召回(均值) | 编造名字的回答 | 引用了不存在行号的回答 | 平均工具调用 | 平均 token |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def mean(values):
        values = [v for v in values if v is not None]
        return f"{sum(values) / len(values):.2f}" if values else "-"

    for bucket, group in sorted(rows.items()):
        lines.append(
            f"| {bucket} | {len(group)} | {sum(g['correct'] for _, _, g in group)} | "
            f"{mean([g.get('recall', g.get('callee_recall')) for _, _, g in group])} | "
            f"{mean([g.get('location_recall') for _, _, g in group])} | "
            f"{sum(bool(g['fabricated']) for _, _, g in group)} | "
            f"{sum(bool(g['bad_locations']) for _, _, g in group)} | "
            f"{mean([len(r['steps']) for _, r, _ in group])} | "
            f"{mean([r.get('prompt_tokens', 0) + r.get('completion_tokens', 0) for _, r, _ in group])} |"
        )
    total = sum(len(g) for g in rows.values())
    correct = sum(g["correct"] for group in rows.values() for _, _, g in group)
    lines.append(
        f"\n合计 {correct}/{total}, token 约 {tokens / 1e4:.0f} 万\n\n## 失败逐条\n"
    )
    for item, r, g in failures:
        detail = {
            k: v
            for k, v in g.items()
            if k not in ("correct", "has_evidence_table", "non_definition_citations")
            and v is not None
            and v != []
            and v is not False
            and not (isinstance(v, float) and v == 1.0)
        }
        lines.append(
            f"- **{item['id']}** ({_bucket(item)}) {json.dumps(detail, ensure_ascii=False)[:400]}"
        )
        if r.get("error"):
            lines.append(f"  - error: {r['error']}")
    text = "\n".join(lines)
    print(text)
    return text


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "build":
        part_build()
    elif cmd == "selftest":
        part_selftest()
    elif cmd == "pilot":
        run_items([i for i in load_eval_set("dev") if i["id"] == "imp11"])
    elif cmd == "run":
        run_items(load_eval_set("dev"))
        report_all()
    elif cmd == "run_noimpact":
        # the harder configuration (13g: SCNet single agent 4/12 on wide tasks without get_impact), code questions only
        run_items(
            [i for i in load_eval_set("dev") if i["kind"] in CODE_KINDS], "no_impact"
        )
        report_all()
    else:
        report_all()


def report_all():
    text = part_report() + "\n\n" + part_report(toolset="no_impact")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()


# 讲给我听(检查题):
# 1. impact 题的标准答案是调用图算出来的。如果调用图漏了一条边(比如某处调用被判成 unresolved), 模型读源码后答出了这个方法,
#    评分器会怎么判? 这类题为什么还要单独出 dynamic 题?
# 2. 为什么判 `Client.send` 时要用词边界匹配, 不能直接 `in`? 举一个会误判的例子。
# 3. 引用了 httpx/_client.py:977 但它是调用处、不是定义行, 评分器在哪一项上扣分? 13g 里这类错误是怎么发现的?
# 4. regression suite 和 capability suite 的分数各自该怎么用? 如果 capability 某一档已经 100%, 下一步该做什么?
# 5. 确定性评分器查不了什么? 举出 doc_qa 里一道它很可能误判的题, 说明 16c 要用什么来校准。
