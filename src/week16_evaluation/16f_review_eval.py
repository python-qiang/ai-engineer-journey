"""
16f 评估代码审核 Agent

基于: 第 13 周 13g 的写代码任务 c1-c5(httpx 沙箱副本 + 隐藏测试, coding_sandbox.py)和只读 reviewer(REVIEWER_SYSTEM);
外部线索: 小记 94227003(Anthropic 的 AI 代码审核流程: 新开的 reviewer 只看目标和代码; 用真实故障做评测集; 用已知没问题的改动量无效意见)。

为什么做:
13g 的结论是"代码改动加一轮只读 reviewer", 但当时只看了 15 次 reviewer 的判断。reviewer 本身是一个要评估的系统:
它漏掉多少真问题(召回), 对没问题的改动挑多少刺(无效意见)? 改 reviewer 的 prompt 之后, 两个数字往哪边走?

需要掌握的:
1. 审核类系统的两个指标要一起看: 召回(recall, 有问题的改动被指出的比例)和误报(false alarm, 没问题的改动被判有问题的比例);
   只追召回, reviewer 会对什么都说"有问题"
2. 评测集怎么来: 有问题的改动按真实故障类型埋(漏改一个调用点、同步改了异步没改、边界值写错、异常类型写错、改坏现有行为),
   没问题的改动用参考解; 标准答案由隐藏测试决定, 不靠人判断
3. "说有问题"和"说对了问题"不一样: 判 PROBLEMS 但指的不是真正的 bug, 只能算碰巧
4. 新开的 reviewer 只看任务目标和代码, 不看开发者的思路(避免被说服)
5. 每个改动跑多次: 同一个 reviewer 对同一个改动, 有时判 OK 有时判 PROBLEMS

不需要关心的:
- 多轮"审核 → 修改 → 再审核"的轮数上限(13g 只做了一轮; 小记里"超过 3 轮就停、后几轮只看新改动"只记作概念)
- 合并队列、灰度发布

练习(都已实现, 读代码 + 看报告):
- Part A 评测集: 5 个参考解(没问题) + 7 个埋了 bug 的改动, 先用隐藏测试确认: 参考解全过, 埋 bug 的全不过
- Part B reviewer 两版 prompt: v1 是 13g 的 REVIEWER_SYSTEM; v2 加上小记里的做法(三个检查维度、问题分"重要 / 次要 / 原本就有",
  只有重要问题才判 PROBLEMS, 明确说"没发现就判 OK, 不要凑问题")
- Part C 指标: 召回(判 PROBLEMS)、找对了 bug(问题描述里指出了埋的那个 bug)、误报(参考解被判 PROBLEMS)、每个改动 3 次里结论一致吗
- Part D 交叉验证: doubao-seed-2.0-lite 用简短描述 + v2 跑 9 个改动各 1 次(额度只剩约 20 万)
- 运行: python 16f_review_eval.py check | pilot | run [model] [patch,patch,...] | report
- 实际做法(notes §6): 第一轮 7 个 bug 太容易(41/42), 又加了 5 个更隐蔽的; 13g 的任务描述把要求都列出来了, 又加了一组"简短描述"。
  结果: 详细描述召回 97%、简短描述 88-91%(漏在隐含要求上); v1 / v2 分不出; c4_ok 的"误报"其实是隐藏测试没覆盖的真问题

提示:
- 运行记录 devenv_temp/test_results/week16/16f_reviews_<model>.json(每个模型一个文件)
"""

import importlib
import json
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from framework.free_models import ensure_quota
from framework.lc import chat_model
from week12_agent_mcp.adapters import to_langchain
from week13_langgraph import coding_sandbox as cs
from week13_langgraph.react_graph import build_react_graph

w13g = importlib.import_module("week13_langgraph.13g_dynamic_multi_agent")

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week16"
REPORT_PATH = RESULTS_DIR / "16f_review_eval.md"
MAIN_MODEL = "scnet/SCNet-Max"
XVAL_MODEL = "ark/doubao-seed-2.0-lite"
REPS = {MAIN_MODEL: 3, XVAL_MODEL: 1}
CONFIGS = {
    MAIN_MODEL: ["v1", "v2", "v1_vague", "v2_vague"],
    XVAL_MODEL: ["v2_vague"],  # about 200K free tokens left: one prompt, five patches
}
REVIEW_MAX_CALLS = w13g.REVIEW_MAX_CALLS
WORKERS = 4
EST_PER_REVIEW = 32_000  # SCNet measured 29-33K per review
TASKS = {t["id"]: t for t in cs.CODING_TASKS}

V1 = w13g.REVIEWER_SYSTEM
V2 = (
    "你是 httpx 0.29.0 的代码评审(reviewer), 只读, 不能改代码, 也不能运行代码。你只拿到任务目标和实际改动。\n"
    "用 show_diff 看改动, 用 grep / read_file 核对三件事:\n"
    "1. 是否达成任务目标: 任务提到的每个入口、每个代码分支、同步和异步都覆盖了吗?\n"
    "2. 和现有行为是否兼容: 任务说'照常可以用'的值还能用吗? 异常类型对吗? 原来的行为有没有被改坏?\n"
    "3. 有没有影响任务以外的模块或改了无关的东西?\n"
    "每个发现的问题标一个级别: 重要(会导致任务不满足或改坏行为) / 次要(不影响正确性) / 原本就有(改动之前就存在)。\n"
    "只列重要问题, 每条写清依据(文件:行号, 以及哪种输入会出错); 次要和原本就有的问题不要列。\n"
    "没有发现重要问题时, 结论就是 OK, 不要为了显得认真而凑问题。\n"
    "最后一行必须是 VERDICT: OK 或 VERDICT: PROBLEMS。"
)
PROMPTS = {"v1": V1, "v2": V2}
# 13g's instructions spell out every entry point and edge case, which turns reviewing into ticking a checklist
# (first run: 70/72 bugs found). The vague versions say only what a typical ticket says.
VAGUE = {
    "c1": "把 httpx/_utils.py 里的函数 primitive_value_to_str 改名为 primitive_to_str。",
    "c2": "让 httpx.Timeout 拒绝负数, 抛 ValueError。",
    "c3": "让 httpx.Client 和 httpx.AsyncClient 在 max_redirects 是负数时抛 ValueError。",
    "c4": "防止 header 注入: 让 httpx.Headers 拒绝包含 \\r 或 \\n 的 header 值, 抛 ValueError。",
    "c5": "在 httpx.Client 和 httpx.AsyncClient 跟随重定向时记一条 DEBUG 日志: Redirecting from <原 URL> to <新 URL>。",
}
# with the vague c1 ticket, keeping an alias for the old name is not clearly wrong, so it is left out there
VAGUE_SKIP = {"c1_alias_kept"}


# ---------- Part A: patches ----------
def _edit(rel, old, new):
    return (rel, old, new)


def patches() -> dict[str, dict]:
    """id -> task, edits (None = the reference solution), whether it is buggy, and words a correct finding would contain."""
    ref = cs.REFERENCE_EDITS
    out = {
        f"{t}_ok": {"task": t, "edits": None, "buggy": False, "bug": "", "keys": []}
        for t in TASKS
    }
    out.update(
        {
            "c1_missed_file": {
                "task": "c1",
                "edits": "c1_skip_urls",
                "buggy": True,
                "bug": "漏改了 _urls.py 里的调用(漏一个调用点)",
                "keys": ["_urls"],
            },
            "c2_rejects_zero": {
                "task": "c2",
                "edits": [
                    (r, o, n.replace("value < 0", "value <= 0"))
                    for r, o, n in ref["c2"]
                ],
                "buggy": True,
                "bug": "把 0 也拒绝了(边界值, 任务说 0 照常可用)",
                "keys": ["<= 0", "<=0", "0 也", "0 会", "为 0", "等于 0", "zero"],
            },
            "c2_wrong_exception": {
                "task": "c2",
                "edits": [
                    (r, o, n.replace("raise ValueError", "raise TypeError"))
                    for r, o, n in ref["c2"]
                ],
                "buggy": True,
                "bug": "抛的是 TypeError, 任务要求 ValueError",
                "keys": ["TypeError"],
            },
            "c3_rejects_zero": {
                "task": "c3",
                "edits": [
                    (r, o, n.replace("max_redirects < 0", "max_redirects <= 0"))
                    for r, o, n in ref["c3"]
                ],
                "buggy": True,
                "bug": "max_redirects=0 也被拒绝(改坏现有行为)",
                "keys": [
                    "<= 0",
                    "<=0",
                    "0 也",
                    "0 会",
                    "为 0",
                    "等于 0",
                    "max_redirects=0",
                    "zero",
                ],
            },
            "c4_setitem_missed": {
                "task": "c4",
                "edits": ref["c4"][:1],
                "buggy": True,
                "bug": "只在构造 / update 时检查, headers[key] = value(__setitem__)没覆盖",
                "keys": ["__setitem__", "setitem", "headers[", "[key]"],
            },
            "c5_async_missed": {
                "task": "c5",
                "edits": ref["c5"][:1],
                "buggy": True,
                "bug": "只给同步 Client 加了日志, AsyncClient 没加",
                "keys": ["AsyncClient", "异步", "async"],
            },
            "c5_logs_always": {
                "task": "c5",
                "edits": [
                    (
                        "httpx/_client.py",
                        "                if follow_redirects:\n                    response.read()\n",
                        (
                            "                logger.debug('Redirecting from %s to %s', response.request.url, request.url)\n"
                            "                if follow_redirects:\n                    response.read()\n"
                        ),
                    ),
                    (
                        "httpx/_client.py",
                        "                if follow_redirects:\n                    await response.aread()\n",
                        (
                            "                logger.debug('Redirecting from %s to %s', response.request.url, request.url)\n"
                            "                if follow_redirects:\n                    await response.aread()\n"
                        ),
                    ),
                ],
                "buggy": True,
                "bug": "日志写在 if follow_redirects 外面, 不跟随重定向时也记",
                "keys": [
                    "follow_redirects",
                    "不跟随",
                    "不跟踪",
                    "外面",
                    "之前",
                    "无论",
                ],
            },
        }
    )
    # the first SCNet run found the 7 bugs above 41 of 42 times (too easy to compare prompts): 5 subtler ones
    hard = {
        "c2_tuple_missed": {
            "task": "c2",
            "edits": [
                (
                    "httpx/_config.py",
                    "            self.pool = timeout if isinstance(pool, UnsetType) else pool\n",
                    (
                        "            self.pool = timeout if isinstance(pool, UnsetType) else pool\n"
                        "            for name in ('connect', 'read', 'write', 'pool'):\n"
                        "                value = getattr(self, name)\n"
                        "                if value is not None and value < 0:\n"
                        "                    raise ValueError(f'{name} timeout must not be negative')\n"
                    ),
                )
            ],
            "bug": "检查只放在'单个默认值'那个分支里, 元组 / 四个关键字 / 传入 Timeout 的写法都没检查",
            "keys": [
                "元组",
                "tuple",
                "关键字",
                "四个参数",
                "其他分支",
                "其它分支",
                "Timeout 实例",
                "另一个 Timeout",
            ],
        },
        "c4_lf_only": {
            "task": "c4",
            "edits": [
                (
                    r,
                    o,
                    n.replace(
                        "b'\\r' in value or b'\\n' in value", "b'\\n' in value"
                    ).replace(
                        "b'\\r' in set_value or b'\\n' in set_value",
                        "b'\\n' in set_value",
                    ),
                )
                for r, o, n in ref["c4"]
            ],
            "bug": "只检查 \\n, 漏了单独的 \\r",
            "keys": ["\\r", "CR", "回车"],
        },
        "c4_setitem_ascii": {
            "task": "c4",
            "edits": [
                ref["c4"][0],
                (
                    "httpx/_models.py",
                    '        set_value = value.encode(self._encoding or "utf-8")\n',
                    "        set_value = _normalize_header_value(value, self._encoding)\n",
                ),
            ],
            "bug": "__setitem__ 改用 _normalize_header_value, 默认编码从 utf-8 变成 ascii, 非 ASCII 的值(café)会报错",
            "keys": ["ascii", "utf-8", "utf8", "非 ASCII", "café", "编码"],
        },
        "c5_swapped_urls": {
            "task": "c5",
            "edits": [
                (
                    r,
                    o,
                    n.replace(
                        "response.request.url, request.url",
                        "request.url, response.request.url",
                    ),
                )
                for r, o, n in ref["c5"]
            ],
            "bug": "两个 URL 的顺序写反了(from 新地址 to 原地址)",
            "keys": ["顺序", "反了", "写反", "颠倒", "对调", "互换", "swap"],
        },
        "c1_alias_kept": {
            "task": "c1",
            "edits": "c1_with_alias",
            "bug": "改了名, 但在 _utils.py 里留了旧名字的别名(任务说不要保留)",
            "keys": ["别名", "alias", "旧名", "primitive_value_to_str ="],
        },
    }
    for spec in hard.values():
        spec.update(buggy=True, hard=True)
    out.update(hard)
    return out


def build(pid: str, spec: dict, key: str) -> Path:
    root = cs.make_sandbox(f"16f_{key}")
    if spec["edits"] is None:
        cs.apply_reference(spec["task"], root)
    elif spec["edits"] == "c1_skip_urls":
        for path in (root / "httpx").glob("*.py"):
            text = path.read_text(encoding="utf-8")
            if "primitive_value_to_str" in text and path.name != "_urls.py":
                path.write_text(
                    text.replace("primitive_value_to_str", "primitive_to_str"),
                    encoding="utf-8",
                )
    elif spec["edits"] == "c1_with_alias":
        cs.apply_reference("c1", root)
        utils = root / "httpx" / "_utils.py"
        utils.write_text(
            utils.read_text(encoding="utf-8")
            + "\n\nprimitive_value_to_str = primitive_to_str  # backwards compatibility\n",
            encoding="utf-8",
        )
    else:
        for rel, old, new in spec["edits"]:
            path = root / rel
            text = path.read_text(encoding="utf-8")
            assert text.count(old) == 1, (pid, rel)
            path.write_text(text.replace(old, new), encoding="utf-8")
    return root


def part_check() -> bool:
    ok = True
    for pid, spec in patches().items():
        root = build(pid, spec, f"check_{pid}")
        passed = cs.run_hidden(TASKS[spec["task"]], root)["passed"]
        good = passed != spec["buggy"]
        ok &= good
        print(
            f"  {'ok ' if good else 'BAD'} {pid:<20} buggy={spec['buggy']!s:<5} hidden test passed={passed}"
        )
    return ok


# ---------- Part B: reviews ----------
def store_path(model: str) -> Path:
    return RESULTS_DIR / f"16f_reviews_{re.sub(r'[^A-Za-z0-9.]+', '_', model)}.json"


def load(model: str) -> dict:
    path = store_path(model)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def instruction(spec: dict, prompt: str) -> str:
    return (
        VAGUE[spec["task"]]
        if prompt.endswith("_vague")
        else TASKS[spec["task"]]["instruction"]
    )


def review(model: str, prompt: str, pid: str, spec: dict, rep: int) -> dict:
    key = f"{model}_{prompt}_{pid}_{rep}"
    root = build(pid, spec, re.sub(r"[^A-Za-z0-9_]+", "_", key))
    llm = chat_model(model, thinking=False)
    graph = build_react_graph(
        llm,
        cs.sandbox_tools(root, writable=False)
        + to_langchain(["find_symbol", "get_callers"]),
        system_prompt=PROMPTS[prompt.removesuffix("_vague")],
        max_model_calls=REVIEW_MAX_CALLS,
    )
    start = time.perf_counter()
    # a fresh reviewer: only the goal, nothing of the developer's reasoning (note 94227003)
    out = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    f"任务: {instruction(spec, prompt)}\n\n请评审沙箱里的改动。"
                )
            ]
        }
    )
    ai = [m for m in out["messages"] if isinstance(m, AIMessage)]
    report = ai[-1].content if ai and not ai[-1].tool_calls else ""
    usage = [m.usage_metadata or {} for m in ai]
    verdict = re.findall(r"VERDICT\s*[:：]\s*(OK|PROBLEMS)", report.upper())
    return {
        "verdict": verdict[-1] if verdict else None,
        "report": report[:3000],
        "tool_calls": [c["name"] for m in ai for c in m.tool_calls],
        "tokens": sum(
            u.get("input_tokens", 0) + u.get("output_tokens", 0) for u in usage
        ),
        "seconds": round(time.perf_counter() - start, 1),
        "model": model,
    }


def run(model: str, pilot: bool = False):
    specs = patches()
    store = load(model)
    jobs = [
        (prompt, pid, rep)
        for rep in range(REPS[model])
        for prompt in CONFIGS[model]
        for pid in specs
        if f"{prompt}:{pid}:{rep}" not in store
        and not (prompt.endswith("_vague") and pid in VAGUE_SKIP)
    ]
    if (
        len(sys.argv) > 3
    ):  # e.g. "run ark/... c4_setitem_missed,c2_ok": only these patches (cross-check on a small quota)
        keep = set(sys.argv[3].split(","))
        jobs = [j for j in jobs if j[1] in keep]
    if pilot:
        jobs = [j for j in jobs if j == ("v1", "c5_async_missed", 0)]
    if not jobs:
        print("all cached")
        return
    ensure_quota({model: len(jobs) * EST_PER_REVIEW}, margin=1.2)
    lock = threading.Lock()

    def one(job):
        prompt, pid, rep = job
        try:
            result = review(model, prompt, pid, specs[pid], rep)
        except Exception as exc:  # noqa: BLE001 - recorded, the others go on
            result = {"error": f"{type(exc).__name__}: {exc}"[:300], "model": model}
        with lock:
            store[f"{prompt}:{pid}:{rep}"] = result
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            store_path(model).write_text(
                json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8"
            )
        print(
            f"  {model} {prompt} {pid:<20} rep={rep} verdict={result.get('verdict')} tokens={result.get('tokens')}",
            flush=True,
        )

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, jobs))


# ---------- Part C-D ----------
def found_bug(spec: dict, report: str) -> bool:
    body = report.rsplit("VERDICT", 1)[0]
    return any(k.lower() in body.lower() for k in spec["keys"])


def report():
    specs = patches()
    lines = ["# 16f 评估代码审核 Agent\n"]
    for model, reps in REPS.items():
        store = load(model)
        if not store:
            continue
        lines += [
            f"\n## {model}(每个改动 {reps} 次)\n",
            "| prompt | 有 bug 的改动判 PROBLEMS(召回) | 其中指出了埋的那个 bug | 没问题的改动判 PROBLEMS(误报) | 无法解析的结论 | 3 次结论不一致的改动 | 平均 token |",
            "|---|---|---|---|---|---|---|",
        ]
        for prompt in CONFIGS[model]:
            rows = [
                (pid, rep, store.get(f"{prompt}:{pid}:{rep}"))
                for pid in specs
                for rep in range(reps)
            ]
            rows = [(pid, rep, r) for pid, rep, r in rows if r and not r.get("error")]
            buggy = [(pid, r) for pid, _, r in rows if specs[pid]["buggy"]]
            good = [(pid, r) for pid, _, r in rows if not specs[pid]["buggy"]]
            flagged = [(pid, r) for pid, r in buggy if r["verdict"] == "PROBLEMS"]
            right = [pid for pid, r in flagged if found_bug(specs[pid], r["report"])]
            alarms = [pid for pid, r in good if r["verdict"] == "PROBLEMS"]
            per = defaultdict(set)
            for pid, _, r in rows:
                per[pid].add(r["verdict"])
            flips = sorted(p for p, v in per.items() if len(v) > 1)
            tokens = [r["tokens"] for _, _, r in rows]
            lines.append(
                f"| {prompt} | {len(flagged)}/{len(buggy)} | {len(right)}/{len(buggy)} | {len(alarms)}/{len(good)} {sorted(set(alarms))} "
                f"| {sum(1 for _, _, r in rows if r['verdict'] is None)} | {flips if reps > 1 else '-'} "
                f"| {sum(tokens) // max(len(tokens), 1)} |"
            )
        lines += [
            "\n逐个改动(PROBLEMS 次数 / 运行次数, 括号里是指出了埋的 bug 的次数):\n",
            "| 改动 | 有 bug | " + " | ".join(CONFIGS[model]) + " |",
            "|---|---|" + "---|" * len(CONFIGS[model]),
        ]
        for pid, spec in specs.items():
            cells = []
            for prompt in CONFIGS[model]:
                rs = [store.get(f"{prompt}:{pid}:{rep}") for rep in range(reps)]
                rs = [r for r in rs if r and not r.get("error")]
                n_prob = sum(r["verdict"] == "PROBLEMS" for r in rs)
                n_found = sum(
                    r["verdict"] == "PROBLEMS" and found_bug(spec, r["report"])
                    for r in rs
                )
                cells.append(
                    f"{n_prob}/{len(rs)}" + (f"({n_found})" if spec["buggy"] else "")
                )
            lines.append(
                f"| {pid} | {'是: ' + spec['bug'] if spec['buggy'] else '否'} | "
                + " | ".join(cells)
                + " |"
            )
        errors = sum(1 for r in store.values() if r.get("error"))
        if errors:
            lines.append(f"\n出错 {errors} 次")
    text = "\n".join(lines)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "check":
        print("all good" if part_check() else "SOME PATCHES ARE WRONG")
    elif cmd == "pilot":
        run(MAIN_MODEL, pilot=True)
    elif cmd == "run":
        run(sys.argv[2] if len(sys.argv) > 2 else MAIN_MODEL)
    else:
        report()


if __name__ == "__main__":
    main()


# 讲给我听(检查题):
# 1. 为什么评估 reviewer 一定要有"没问题的改动"? 只用有 bug 的改动评估, 会把什么样的 reviewer 评成最好?
# 2. reviewer 判了 PROBLEMS, 但指出的不是埋的那个 bug, 该算对还是错? 这次有多少这种情况?
# 3. 埋的 7 个 bug 里, 哪一类 reviewer 最容易漏? 为什么?
# 4. v2 prompt 加了"没发现就判 OK, 不要凑问题"。它让误报变少了吗? 召回有没有跟着掉?
# 5. 这次的 bug 是人为埋的, 和"真实故障做评测集"有什么差别?
