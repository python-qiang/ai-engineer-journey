"""
第10周 - 任务 f: 代码关系检索 —— 调用图(call graph)回答"改这里会影响哪里"(北极星)

基于第 6 周 06d(用 ast 按函数切代码)扩展: 这次不只切, 还要把函数之间的调用关系找出来。
调用图代码在 framework/callgraph.py; 语料是 httpx 0.29.0 的 httpx/ 源码(和 10a-10e 的文档同一个版本)。

=== 本任务完成后你需要掌握的 ===

1. 两层代码检索的区别:
   - 代码内容检索(第 6 周): "哪段代码在讲超时" —— 语义相似, 向量检索就够
   - 代码关系检索(本任务): "谁调用了 Client.send / 改了它会影响谁" —— 调用者的代码不一定"长得像"被调用者, 要沿调用关系找
2. 用 ast 建调用图的基本做法: 收集所有函数 / 类 / 方法的定义, 记下每个模块的 import, 再看每个函数体里的每个 Call 节点能解析到哪个定义
3. 静态分析能确认什么、不能确认什么(每条边都要标可信程度, 北极星产品的"证据和可信程度"):
   - confirmed(能确认): 直接调用模块函数 / 导入的函数, self.方法() 沿继承找到, 类名(...) 构造
   - inferred(只能推测): obj.method() 不知道 obj 是什么类型, 只能按参数类型注解或方法名在项目里找候选 —— 可能猜错
   - unresolved(无法解析): 调用一个变量或参数(回调、event hook)、getattr、运行时才设置的属性
4. 多态(polymorphism)让"推测"不可避免: transport.handle_request(...) 可能是 4 个 transport 类里的任意一个
5. 组合用法: 先用语义检索找到"修改入口", 再沿调用图扩展影响范围(第 10 周复审块的设计); 调用图补充、不替代语义检索

=== 本任务不需要关心的 ===

- 类型推断工具(mypy / pyright 的类型信息)、LSP 的 find references、tree-sitter 多语言解析: 原理相同, 精度更高, 第 19 周产品集成时再看
- 跨仓库 / 第三方库内部的调用
- 动态语言特性的完整处理(装饰器改写函数、元类、monkey patch)

=== 练习 ===

Part A 建图: 定义数、边数, 三类标注各多少、各是什么原因; 列出全部 unresolved 边
Part B 调用者: 6 个目标函数的 confirmed / inferred 调用者; 对 inferred 人工核对(MANUAL_CHECK), 算推测边的准确率;
       看一个"方法名太常见"的反例(Headers.get 和 dict.get 同名)
Part C 被调用者和影响范围: Client.send 调用了谁(带标注); URL.copy_with 两跳以内的影响范围, 只用 confirmed vs 加上 inferred
Part D 语义检索 vs 调用图: 把 424 个函数 / 方法各当一个 chunk 做 embedding, 用"谁调用了 X / 改 X 会影响哪里"去检索,
       看 top-10 里有没有目标本身、召回了多少真实调用者; 再看"语义找入口 + 图扩展"的组合

运行: python 10f_call_graph.py
结果追加到 devenv_temp/test_results/week10/10f_call_graph.md

=== 实际完成情况(2026-12-10) ===

- httpx/ 源码: 424 个函数 / 方法、85 个类、687 条指向项目代码的调用边: confirmed 375、inferred 285、unresolved 27
- inferred 的准确率人工核对 9/15: 错的都是同名方法(生成器的 flow.send、文件对象的 .read、ParseResult.copy_with);
  Headers.get 和 dict.get 同名, 15 个推测调用者里大半是 dict.get
- unresolved 的典型: event hook(hook(request))、DigestAuth 的 hash 函数变量、Headers 继承自标准库 MutableMapping 的 self.pop
- 改 URL.copy_with 的影响范围: 只用 confirmed 是 4 个函数, 加上 inferred 两跳是 18 个 —— 只看 confirmed 会漏掉 Client 的 URL 合并和重定向
- 语义检索: 12 次查询里 8 次把目标本身排第 1, 但 52 个真实调用者只召回 18 个; 入口找对后调用图把这 8 次的调用者全部找到
  (真实调用者是"confirmed + 人工核对过的 inferred", 由图本身构造, 所以这个 100% 不是独立验证; grep 交叉检查没有发现图漏掉的调用)
- 详见 docs/notes.md §6

=== 提示 ===

- 源码 clone 在 devenv_temp/references/repos/httpx-0.29.0/(10a 的 corpus.ensure_repo), 不入库
- MANUAL_CHECK 是教练逐行看源码判的(看 Part B 打印出来的调用行), 你可以抽查几条
- Part D 第一次运行要给 424 段代码做 embedding(约 10 万 token), 之后走缓存
"""

import collections
import contextlib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from corpus import ensure_repo

from framework.callgraph import CONFIRMED, INFERRED, UNRESOLVED, CallGraph
from framework.embeddings import embed_many
from framework.free_models import ensure_quota

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week10"
EMBED_MODEL = "qwen3-vl-embedding"
MAX_CHARS = 4000
TARGETS = [
    "httpx._client.Client.send",
    "httpx._client.BaseClient._merge_url",
    "httpx._urls.URL.copy_with",
    "httpx._api.request",
    "httpx._config.create_ssl_context",
    "httpx._models.Response.read",
]
# Coach's line-by-line check of every inferred caller printed in Part B: True = really calls the target.
MANUAL_CHECK = {
    "httpx._client.Client.send": {
        "httpx._auth.Auth.sync_auth_flow": False,  # flow.send(response): generator.send
        "httpx._auth.Auth.async_auth_flow": False,  # same, generator protocol
        "httpx._client.Client._send_handling_auth": False,  # auth_flow.send(response)
    },
    "httpx._urls.URL.copy_with": {
        "httpx._client.BaseClient._enforce_trailing_slash": True,  # url: URL
        "httpx._client.BaseClient._merge_url": True,  # self.base_url is a URL
        "httpx._client.BaseClient._redirect_url": True,  # url = URL(...)
        "httpx._config.Proxy.__init__": True,  # url = URL(url)
        "httpx._urls.URL.__init__": False,  # url._uri_reference.copy_with: ParseResult.copy_with
    },
    "httpx._models.Response.read": {
        "httpx._auth.Auth.sync_auth_flow": True,
        "httpx._client.Client._send_handling_auth": True,
        "httpx._client.Client._send_handling_redirects": True,
        "httpx._client.Client.send": True,
        "httpx._main.main": True,
        "httpx._content.IteratorByteStream.__iter__": False,  # self._stream.read: a file-like object
        "httpx._multipart.FileField.render_data": False,  # self.file.read: a file object
    },
}
QUERIES = {
    "en": "Which functions call {name}? What code is affected if I change {name}?",
    "zh": "哪些函数调用了 {name}? 如果修改 {name}, 会影响哪些代码?",
}


def short(qualname):
    return qualname.removeprefix("httpx.")


def true_callers(g, target):
    confirmed = set(g.callers(target, (CONFIRMED,)))
    checked = {c for c, ok in MANUAL_CHECK.get(target, {}).items() if ok}
    return confirmed | checked


def part_a(g):
    print("\n## Part A: the graph\n")
    print(
        f"- {len(g.defs)} functions / methods, {len(g.classes)} classes, {len(g.edges)} call edges into project code\n"
    )
    print("| label | edges | reason | edges |")
    print("|---|---|---|---|")
    labels = collections.Counter(e.label for e in g.edges)
    for label in (CONFIRMED, INFERRED, UNRESOLVED):
        reasons = collections.Counter(e.reason for e in g.edges if e.label == label)
        for n, (reason, count) in enumerate(reasons.most_common()):
            first = f"{label} | {labels[label]}" if n == 0 else " | "
            print(f"| {first} | {reason} | {count} |")
    print("\n### all unresolved edges\n")
    print("| caller | called expression | reason |")
    print("|---|---|---|")
    for e in g.edges:
        if e.label == UNRESOLVED:
            print(f"| {short(e.caller)} | `{e.expr}` | {e.reason} |")


def part_b(g):
    print("\n## Part B: callers of 6 targets\n")
    print("| target | confirmed callers | inferred callers (candidates per edge) |")
    print("|---|---|---|")
    for t in TARGETS:
        conf = sorted(short(c) for c in g.callers(t, (CONFIRMED,)))
        inf = g.callers(t, (INFERRED,))
        cells = [
            f"{short(c)} ({max(len(e.callees) for e in es)})"
            for c, es in sorted(inf.items())
        ]
        print(f"| {short(t)} | {', '.join(conf) or '-'} | {', '.join(cells) or '-'} |")
    print("\n### inferred callers checked by hand\n")
    total = right = 0
    for t, checks in MANUAL_CHECK.items():
        inf = set(g.callers(t, (INFERRED,)))
        assert inf == set(checks), (
            f"{t}: graph {sorted(inf)} vs checked {sorted(checks)}"
        )
        ok = sum(checks.values())
        total, right = total + len(checks), right + ok
        print(f"- {short(t)}: {ok}/{len(checks)} inferred callers are real")
        for caller in sorted(checks):
            d = g.defs[caller]
            for e in g.callers(t, (INFERRED,))[caller]:
                line = d.source.splitlines()[e.lineno - d.lineno].strip()
                print(
                    f"  - {'✓' if checks[caller] else '✗'} {short(caller)}: `{line[:100]}`"
                )
    print(f"\n- inferred precision on these 3 targets: {right}/{total}")
    target = "httpx._models.Headers.get"
    inf = g.callers(target, (INFERRED,))
    print(
        f"\n- counter-example {short(target)}: {len(inf)} inferred callers, because every `x.get(...)` matches "
        f"{len(next(iter(inf.values()))[0].callees)} project methods named `get` (dict.get looks the same)"
    )


def part_c(g):
    print("\n## Part C: callees and impact\n")
    t = "httpx._client.Client.send"
    print(f"### what {short(t)} calls\n")
    print("| label | called expression | resolved to | reason |")
    print("|---|---|---|---|")
    for e in g.callees(t):
        print(
            f"| {e.label} | `{e.expr}` | {', '.join(short(c) for c in e.callees) or '-'} | {e.reason} |"
        )
    t = "httpx._urls.URL.copy_with"
    print(f"\n### impact of changing {short(t)} (callers within 2 hops)\n")
    for labels in ((CONFIRMED,), (CONFIRMED, INFERRED)):
        found = g.impact(t, depth=2, labels=labels)
        hops = collections.Counter(found.values())
        print(
            f"- using {' + '.join(labels)}: {len(found)} functions (hop 1: {hops[1]}, hop 2: {hops[2]})"
        )
        print(f"  - {', '.join(sorted(short(c) for c in found))}")


def part_d(g):
    print(
        f"\n## Part D: semantic retrieval vs the graph ({EMBED_MODEL}, one chunk per function / method)\n"
    )
    names = list(g.defs)
    texts = [
        f"[{g.defs[q].path} | {short(q)}]\n{g.defs[q].source[:MAX_CHARS]}"
        for q in names
    ]
    matrix = np.array(embed_many(texts, model=EMBED_MODEL))
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    queries = [
        (t, lang, QUERIES[lang].format(name=short(t).split(".", 1)[1]))
        for t in TARGETS
        for lang in QUERIES
    ]
    vectors = np.array(embed_many([q for _, _, q in queries], model=EMBED_MODEL))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    print(
        "| target | lang | rank of target itself | true callers | callers in top-10 | graph from top-1 entry |"
    )
    print("|---|---|---|---|---|---|")
    totals = collections.Counter()
    for (t, lang, _), v in zip(queries, vectors):
        order = [names[i] for i in np.argsort(-(matrix @ v))]
        rank = order.index(t) + 1
        truth = true_callers(g, t)
        top10 = set(order[:10])
        entry = order[0]
        from_graph = set(g.callers(entry, (CONFIRMED,))) | {
            c for c, ok in MANUAL_CHECK.get(entry, {}).items() if ok
        }
        graph_hit = len(truth & from_graph) if entry == t else 0
        totals["truth"] += len(truth)
        totals["semantic"] += len(truth & top10)
        totals["graph"] += graph_hit
        totals["entry"] += entry == t
        print(
            f"| {short(t)} | {lang} | {rank} | {len(truth)} | {len(truth & top10)} | "
            f"{'top-1 = target, ' + str(graph_hit) if entry == t else 'top-1 = ' + short(entry)} |"
        )
    print(
        f"\n- over {len(queries)} queries: true callers {totals['truth']}, semantic top-10 found {totals['semantic']}; "
        f"target ranked first {totals['entry']}/{len(queries)} times, and then the graph found {totals['graph']}"
    )


if __name__ == "__main__":
    repo = ensure_repo()
    g = CallGraph(repo / "httpx")
    chars = sum(min(len(d.source), MAX_CHARS) for d in g.defs.values())
    ensure_quota({EMBED_MODEL: chars // 3}, margin=1.3)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "10f_call_graph.md"
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n# RUN: {datetime.now(UTC).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        part_a(g)
        part_b(g)
        part_c(g)
        part_d(g)
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md) ===

1. 为什么"谁调用了 Client.send"用向量检索很难找全? 调用图为什么能找到?
2. self.send(...) 和 flow.send(...) 都叫 send, 为什么前者能确认、后者只能推测? 推测错的例子是什么?
3. event hook(hook(request))为什么标成 unresolved? 改 Client.send 时, 这类调用意味着什么风险?
4. 影响范围只用 confirmed 和加上 inferred, 各有什么问题? 产品里应该怎么展示?
5. "语义找入口 + 图扩展"里, 两步各自负责什么? 入口找错了会怎样?
"""
