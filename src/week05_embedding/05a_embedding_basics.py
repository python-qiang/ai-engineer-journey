"""
第5周 - 第1节 - 任务1: Embedding(向量嵌入) 基础调用 —— 云端 + 本地

=== 本任务完成后你需要掌握的 ===

1. Embedding 是什么:
   - 把一段文本变成一个浮点数数组(向量), 语义相近的文本, 向量也"靠近"
   - 和聊天接口的区别: 输入文本, 输出的不是文字, 而是一串数字
   - 这是 RAG 的第一块地基: 后面所有"语义检索"都建立在它上面

2. Embedding API 的调用方式(和 chat 对比着理解):
   - 请求: 一个模型名 + 一条或多条文本(input 可以是单个字符串, 也可以是数组)
   - 响应: 每条文本对应一个向量, 还有 usage(token 用量)
   - 云端(百炼)和本地(Ollama)的接口形状很像, 但 URL、模型名、鉴权不同

3. 向量的几个关键属性:
   - 维度(dimension): 向量有多少个数字, 不同模型不一样(常见几百到几千)
   - 输入长度上限: 超过会报错或被截断, 行为因模型而异, 要实测
   - 批量(batch) vs 单条: 批量通常更快更省, 但单次条数有上限

4. 云端 vs 本地的取舍(用数据说话, 不凭感觉):
   - 维度、单次延迟、批量延迟、是否要联网、是否收费

=== 本任务不需要关心的 ===

- 余弦相似度(cosine similarity) -> 05b
- 哪个模型更适合我们的语料(选型实验) -> 05c
- 文档解析 / 切分 -> 第6周
- 向量数据库 -> 第7周
- query 和 document 的指令前缀 -> 05c 选型时一起看

=== 练习 ===

0. 先查证, 再动手(别凭教练或记忆里的模型名) —— 已完成:
   - 百炼文档查到: 模型名、维度、批量条数上限、单条上限、价格(见 notes §2.1)
   - 本地拉了两个: nomic-embed-text-v2-moe、embeddinggemma-2:270m(见 notes §2)
   - 遇到 `ollama pull` 超时(IPv6 不通)的排障记录在 notes §4

1. 配置(参考 framework/consts.py 里 DEFAULT_MODEL 的写法):
   - 云端 embedding 的 URL 由 API_HOST 拼出来, 不要硬编码域名
   - 云端和本地的 embedding 模型名都走环境变量, 同时更新 .env.dev.example

2. 写一个可复用的 embed 函数, 放在 framework/embeddings.py(后面几周都要用):
   - 实际签名: embed(texts, model, url, dimensions=None) -> (vectors, usage)
     (比原计划多返回 usage、多一个可选的 dimensions; 本地和云端共用 OpenAI 兼容接口)
   - 云端要带 Authorization, 本地不需要(参考 framework/chat.py 里怎么判断)
   - 出错时抛出能看懂的异常(状态码 + 错误码 + 错误信息)
   - 不要在函数里打印; 日志用 logging
   - 返回前按 data[i].index 排序, 不假设响应顺序和输入顺序一致

3. 在本文件里跑下面 4 个实验, 每个都把结果打印出来:
   - 实验1: "我喜欢吃苹果" 和 "我爱吃水果" 分别转成向量, 打印维度和前 10 个数字
   - 实验2: "我喜欢吃苹果" 和 "苹果公司股价上涨" 也转成向量(05b 会用来比较)
   - 实验3: 单次延迟, 三个模型(云端 + 两个本地)对比: 维度、冷启动(cold start,
            模型刚加载时的第一次调用)、热调用的中位数(median)/最小/最大
   - 实验4: (a) 10 条文本逐条发 vs 一次批量发, 比较总耗时(各跑几轮取中位数);
            (b) 云端传超过文档上限的条数, 看是否报错;
            (c) 传明显超长的文本, 记录 API 到底报错还是截断, 以及错误信息

4. 把观察到的事实记进 src/week05_embedding/docs/notes.md(已记在 §6、§7):
   - 两个模型的维度、延迟、批量上限、超长文本的行为
   - 注明哪些是官方文档写的, 哪些是自己实测的
   - 实际发现比计划多: 云端每条输入固定多计 16 token、向量已归一化(L2 normalize)、
     本地超长输入静默截断而云端报错、批量收益取决于瓶颈在网络还是 CPU

=== 提示 ===

- 云端接口大概率是 OpenAI 兼容格式: 先打印一次完整的原始响应, 看清结构再取值,
  不要凭印象写 data[0].embedding
- 本地 Ollama 的 embedding 接口路径、请求字段名, 以官方文档和实际返回为准
- 延迟用 time.perf_counter()(不是 time.time(), 也不是 process_time: 后者不含等待网络的时间)
- 单次测量有波动(04a 学过), 多测几次, 本地模型的第一次调用要单独记为冷启动
- 向量是一长串浮点数, 打印时只看前 10 个即可, 别把整条刷屏
- 目前还不需要 numpy, 05b 算余弦相似度时再装(用 pipenv install, 指定版本号)
- 示例句子用中文; 不要用真实的 HR 文档(见 docs/cross_week_deferrals.md 的 D3)
"""

# ============================================================
# 你的代码写在下面
# ============================================================
import statistics
import subprocess
import time

from framework.consts import (
    DEFAULT_EMBEDDING_MODEL,
    LOCAL_EMBEDDING_MODEL,
    beijing_openai_embedding_http_api_url,
    ollama_embedding_url,
)
from framework.embeddings import embed

CLOUD = (DEFAULT_EMBEDDING_MODEL, beijing_openai_embedding_http_api_url)
LOCAL_GEMMA = (LOCAL_EMBEDDING_MODEL, ollama_embedding_url)
LOCAL_NOMIC = ("nomic-embed-text-v2-moe", ollama_embedding_url)
ALL_MODELS = [CLOUD, LOCAL_GEMMA, LOCAL_NOMIC]


def timed_embed(texts, model, url):
    """Return (vectors, usage, elapsed_ms)."""
    start = time.perf_counter()
    vectors, usage = embed(texts, model=model, url=url)
    return vectors, usage, (time.perf_counter() - start) * 1000


def show_vectors(title, texts, model, url):
    print(f"\n=== {title} ({model}) ===")
    for text in texts:
        vectors, usage = embed(text, model=model, url=url)
        print(
            f"{text}: dims={len(vectors[0])}, total_tokens={usage.get('total_tokens')}"
        )
        print(f"  first 10: {[round(x, 4) for x in vectors[0][:10]]}")


def experiment_1():
    show_vectors("Experiment 1", ["我喜欢吃苹果", "我爱吃水果"], *CLOUD)


def experiment_2():
    show_vectors("Experiment 2", ["我喜欢吃苹果", "苹果公司股价上涨"], *CLOUD)


def experiment_3(runs=5):
    """Single-call latency: cold start (local models unloaded first) + median of warm calls."""
    print("\n=== Experiment 3: single-call latency ===")
    print(
        f"{'model':<32}{'dims':>6}{'cold ms':>10}{'median ms':>11}{'min':>8}{'max':>8}"
    )
    text = "我喜欢吃苹果"
    for model, url in ALL_MODELS:
        if url == ollama_embedding_url:
            subprocess.run(["ollama", "stop", model], check=False, capture_output=True)
        vectors, _, cold = timed_embed(text, model, url)
        warm = [timed_embed(text, model, url)[2] for _ in range(runs)]
        print(
            f"{model:<32}{len(vectors[0]):>6}{cold:>10.1f}"
            f"{statistics.median(warm):>11.1f}{min(warm):>8.1f}{max(warm):>8.1f}"
        )


def experiment_4(rounds=3):
    """Batch vs one-by-one for 10 texts, plus batch-size and input-length limits."""
    print(
        "\n=== Experiment 4a: 10 texts, one-by-one vs one batch (median of rounds) ==="
    )
    texts = [f"第{i}条测试文本: 我喜欢吃苹果" for i in range(10)]
    for model, url in [CLOUD, LOCAL_GEMMA]:
        embed(texts[0], model=model, url=url)  # warm-up
        single = [
            sum(timed_embed(t, model, url)[2] for t in texts) for _ in range(rounds)
        ]
        batch = [timed_embed(texts, model, url)[2] for _ in range(rounds)]
        print(
            f"{model:<32} one-by-one={statistics.median(single):>8.1f} ms"
            f"  batch={statistics.median(batch):>8.1f} ms"
        )

    print("\n=== Experiment 4b: batch size limit (cloud, 21 texts) ===")
    try:
        vectors, _ = embed(
            [f"文本{i}" for i in range(21)], model=CLOUD[0], url=CLOUD[1]
        )
        print(f"no error, got {len(vectors)} vectors")
    except RuntimeError as e:
        print(f"error: {e}")

    print("\n=== Experiment 4c: overlong input ===")
    cases = [
        (LOCAL_NOMIC, "我喜欢吃苹果。" * 500),  # far beyond the 512-token limit
        (CLOUD, "我喜欢吃苹果。" * 60000),  # beyond the 128K-token limit
    ]
    for (model, url), text in cases:
        try:
            vectors, usage = embed(text, model=model, url=url)
            print(
                f"{model}: {len(text)} chars -> no error, total_tokens={usage.get('total_tokens')}"
            )
        except RuntimeError as e:
            print(f"{model}: {len(text)} chars -> error: {e}")


if __name__ == "__main__":
    experiment_1()
    experiment_2()
    experiment_3()
    experiment_4()
