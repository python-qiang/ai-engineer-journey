"""
第5周 - 第1节 - 任务4: Embedding 语义检索的局限性

> 基于 05b/05c 的检索代码扩展。Month 1 交付期的临时分工: 本文件代码由教练写好,
> 你的任务是读懂、跑通、回答文末检查题(参考答案在 docs/notes.md §10)。

=== 本任务完成后你需要掌握的 ===

1. 语义检索(dense retrieval, 稠密向量检索)擅长"意思相近", 字面精确匹配是它的潜在弱点:
   - 错误码、版本号、产品代号、条款编号这类 exact match(精确匹配)需求, 业界常说向量检索排不准
   - **本次实验没有复现这个弱点**(8 篇小语料, 两个模型都排对了, 见 notes §10), 但短查询的领先幅度明显变小;
     语料变大、相似编号变多时是否会出错, 留到第10周 Hybrid Search(混合检索) 用更大语料验证
   - 关键词检索(keyword search, 如 BM25)在这类场景是常用的补充
2. Embedding 对否定(negation)不敏感: "喜欢" 和 "不喜欢" 的向量往往很接近
3. 长文本稀释(dilution): 一段文本只有一个向量, 关键句埋在大段无关内容里, 向量会被"冲淡";
   超过模型输入上限时, 本地模型可能静默截断(05a 已观察到), 尾部的关键信息直接丢失
4. 没见过的领域术语 / 内部代号: 模型不知道它的含义, 只能按字面猜
5. 结论: 这些局限决定了第6周的 chunk 不能太长, 也是第10周 Hybrid Search 的动机

=== 本任务不需要关心的 ===

- BM25 的具体公式和实现 -> 第10周(本文件只用一个最简单的"字面重合"打分做对照)
- Rerank / Query Rewrite -> 第10周

=== 练习 ===

运行: python 05d_embedding_limits.py [e1 e2 e3 e4], 不带参数则全跑
- e1: 错误码 / 版本号检索: 语义检索 vs 字面重合打分, 看谁能把精确匹配的文档排第 1(云端 + 本地 nomic)
- e2: 否定词: "喜欢 X" 和 "不喜欢 X" 的相似度, 对比同义改写的相似度(云端 + 本地 nomic)
- e3: 长文本稀释与截断: 关键句放在开头 / 结尾, 前后填充越来越多无关内容, 观察相似度变化(云端 vs 本地 nomic)
- e4: 内部代号: 文档里出现虚构的项目代号, 只用代号提问能不能找到(云端 + 本地 nomic)
- 把观察记入 notes.md, 并总结"什么时候该用关键词检索"

=== 提示 ===

- 默认模型: 云端 flash(便宜, 有缓存); e3 额外用本地 nomic 演示 512 token 截断
- 字面重合打分(char_overlap_score)只是对照组, 不是真正的 BM25
"""

# ============================================================
# 代码
# ============================================================

import sys

import numpy as np

from framework.consts import (
    DEFAULT_EMBEDDING_MODEL,
    beijing_openai_embedding_http_api_url,
    ollama_embedding_url,
)
from framework.embeddings import embed_many

CLOUD = (DEFAULT_EMBEDDING_MODEL, beijing_openai_embedding_http_api_url)
NOMIC = ("nomic-embed-text-v2-moe", ollama_embedding_url)


def cosine_matrix(queries: list[str], docs: list[str], model_url=CLOUD) -> np.ndarray:
    model, url = model_url
    q = np.array(embed_many(queries, model=model, url=url))
    d = np.array(embed_many(docs, model=model, url=url))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return q @ d.T


def char_overlap_score(query: str, doc: str) -> float:
    """Naive keyword baseline: share of query 'tokens' (ASCII words + CJK chars) that appear in the doc."""
    import re

    tokens = re.findall(r"[A-Za-z0-9_.]+|[\u4e00-\u9fff]", query)
    if not tokens:
        return 0.0
    return sum(1 for t in tokens if t in doc) / len(tokens)


ERROR_DOCS = [
    "ERR_CONNECTION_REFUSED: 目标端口没有服务在监听, 检查服务是否启动、端口是否正确。",
    "ERR_CONNECTION_RESET: 连接建立后被对方重置, 常见于代理、防火墙或服务端崩溃。",
    "ERR_CONNECTION_TIMED_OUT: 连接超时, 对方没有响应, 检查网络连通性和防火墙。",
    "ERR_NAME_NOT_RESOLVED: 域名无法解析, 检查 DNS 配置或域名是否拼写正确。",
    "HTTP 502 Bad Gateway: 网关从上游服务收到了无效响应, 通常是上游服务挂了。",
    "HTTP 504 Gateway Timeout: 网关等待上游服务超时, 通常是上游处理太慢。",
    "Python 3.12 移除了 distutils 模块, 依赖它的旧包需要改用 setuptools。",
    "Python 3.11 引入了 tomllib 标准库, 可以直接读取 TOML 配置文件。",
]
ERROR_QUERIES = [
    ("ERR_CONNECTION_RESET", 1),
    ("ERR_NAME_NOT_RESOLVED", 3),
    ("504", 5),
    ("502 错误怎么办", 4),
    ("3.12 有什么不兼容的改动", 6),
]


def e1():
    for model_url in [CLOUD, NOMIC]:
        _e1(model_url)


def _e1(model_url):
    print(
        f"\n=== e1: exact codes / versions: semantic vs naive keyword overlap ({model_url[0]}) ==="
    )
    sims = cosine_matrix([q for q, _ in ERROR_QUERIES], ERROR_DOCS, model_url)
    print(
        f"{'query':<28}{'semantic top1':>16}{'keyword top1':>15}  (expected doc index)"
    )
    for (query, expected), row in zip(ERROR_QUERIES, sims):
        sem_rank = list(np.argsort(-row))
        kw_scores = [char_overlap_score(query, d) for d in ERROR_DOCS]
        kw_top = int(np.argmax(kw_scores))
        sem_mark = (
            "ok"
            if sem_rank[0] == expected
            else f"miss(rank {sem_rank.index(expected) + 1})"
        )
        kw_mark = "ok" if kw_top == expected else "miss"
        print(f"{query:<28}{sem_mark:>16}{kw_mark:>15}  ({expected})")
        print(
            f"    semantic top3 scores: {[f'{i}:{row[i]:.3f}' for i in sem_rank[:3]]}"
        )


NEGATION_PAIRS = [
    ("我喜欢用 Python 写代码", "我不喜欢用 Python 写代码", "我很爱用 Python 编程"),
    (
        "这个接口需要登录才能访问",
        "这个接口不需要登录就能访问",
        "访问该接口前必须先登录",
    ),
    ("员工可以在家办公", "员工不可以在家办公", "公司允许员工远程办公"),
    ("报销需要提供发票", "报销不需要提供发票", "报销时必须附上发票"),
]


def e2():
    print("\n=== e2: negation vs paraphrase ===")
    print(f"{'base sentence':<22}{'model':>8}{'vs negated':>12}{'vs paraphrase':>15}")
    for base, negated, paraphrase in NEGATION_PAIRS:
        for label, model_url in [("cloud", CLOUD), ("nomic", NOMIC)]:
            sims = cosine_matrix([base], [negated, paraphrase], model_url)[0]
            flag = "  <-- negated scores HIGHER" if sims[0] > sims[1] else ""
            print(f"{base:<22}{label:>8}{sims[0]:>12.3f}{sims[1]:>15.3f}{flag}")


KEY_SENTENCE = "年假申请需要至少提前三个工作日在 OA 系统中提交。"
KEY_QUERY = "请年假要提前几天申请"
FILLER = (
    "公司食堂每天中午十一点半开放, 提供三种套餐和一份汤。"
    "园区停车场在地下二层, 访客需要在前台登记车牌。"
    "办公楼的空调在工作日早上八点开启, 晚上七点关闭。"
    "打印机位于每层茶水间旁边, 彩色打印需要部门审批。"
)


def e3():
    print("\n=== e3: dilution and truncation of a key sentence ===")
    print(f"{'filler chars':>12}{'position':>10}{'cloud':>9}{'nomic':>9}")
    for repeats in [0, 2, 8, 20, 40]:
        filler = FILLER * repeats
        for position in ["start", "end"]:
            if repeats == 0 and position == "end":
                continue
            doc = (
                KEY_SENTENCE + filler if position == "start" else filler + KEY_SENTENCE
            )
            cloud = cosine_matrix([KEY_QUERY], [doc], CLOUD)[0, 0]
            nomic = cosine_matrix([KEY_QUERY], [doc], NOMIC)[0, 0]
            print(f"{len(filler):>12}{position:>10}{cloud:>9.3f}{nomic:>9.3f}")
    baseline = cosine_matrix([KEY_QUERY], [FILLER * 8], CLOUD)[0, 0]
    print(
        f"(reference: query vs pure filler without the key sentence, cloud = {baseline:.3f})"
    )


CODENAME_DOCS = [
    "青鸾项目是公司新的报销系统, 2025 年上线后取代旧的纸质流程。",
    "玄武项目负责数据中心迁移, 计划分三期把服务迁到新机房。",
    "朱雀项目是移动端考勤应用, 支持定位打卡和请假审批。",
    "新的报销系统支持手机拍照上传发票, 自动识别金额。",
    "数据中心迁移期间, 部分内部系统会在周末停机维护。",
]
CODENAME_QUERIES = [("青鸾怎么用", 0), ("玄武什么时候完成", 1), ("朱雀能请假吗", 2)]


def e4():
    for model_url in [CLOUD, NOMIC]:
        _e4(model_url)


def _e4(model_url):
    print(
        f"\n=== e4: internal code names the model has never seen ({model_url[0]}) ==="
    )
    sims = cosine_matrix([q for q, _ in CODENAME_QUERIES], CODENAME_DOCS, model_url)
    for (query, expected), row in zip(CODENAME_QUERIES, sims):
        ranked = list(np.argsort(-row))
        kw_top = int(np.argmax([char_overlap_score(query, d) for d in CODENAME_DOCS]))
        print(
            f"{query:<14} semantic rank of expected = {ranked.index(expected) + 1}"
            f" (top1 score {row[ranked[0]]:.3f}, expected {row[expected]:.3f});"
            f" keyword top1 {'ok' if kw_top == expected else 'miss'}"
        )


if __name__ == "__main__":
    for name in sys.argv[1:] or ["e1", "e2", "e3", "e4"]:
        globals()[name]()


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §10) ===

1. e1 里哪些查询语义检索排不准? 为什么 "504" 这种短查询特别难? 字面打分为什么在这里反而好用, 它又会在什么场景翻车?
2. e2 里否定句和原句的相似度为什么这么高? 这对 HR 问答(如"不需要发票"vs"需要发票")意味着什么风险? 检索之后靠谁来纠正?
3. e3 里关键句放在开头和结尾, 云端和本地 nomic 的表现为什么不同? 这对第6周的 chunk 大小有什么要求?
4. e4 说明了什么? 如果团队文档里有大量内部缩写和代号, 你会怎么设计检索?
5. 总结: 什么情况下应该用关键词检索而不是(或者同时使用)语义检索?
"""
