"""
第9周 - 第1节 - 任务1: LangChain 核心抽象与 LCEL

前 8 周全部手写: stream_chat 发请求、自己拼 messages、自己解析输出。本周引入 LangChain(1.5.3), 先看清它最底层的东西:
Runnable 协议和 LCEL(LangChain Expression Language, 用 | 把组件串成链的写法)。

=== 本任务完成后你需要掌握的 ===

1. 包的划分(1.x): langchain-core(Runnable、prompt、parser、message 等核心抽象)/ langchain-openai、langchain-ollama
   (各家模型的适配)/ langchain(只剩 create_agent 和 middleware, 第 12 周用)/ langchain-classic(1.0 之前的旧 chains、memory)
   - 网上大量教程还是 0.x 写法(from langchain.chains import ...), 在 1.x 里直接 import 报错
2. Runnable 协议: prompt、model、parser 都实现同一组方法 invoke / stream / batch(以及 async 版本)
   - 所以它们能用 | 串起来: a | b 生成 RunnableSequence, 调用时把 a 的输出喂给 b
   - dict 会自动变成 RunnableParallel(并行跑多个分支), 普通函数会自动变成 RunnableLambda
3. LCEL 和手写代码的对应: ChatPromptTemplate ≈ 第 2 周 05a 的 render_messages; ChatOpenAI ≈ stream_chat;
   StrOutputParser ≈ 取 content; with_fallbacks ≈ stream_chat(model="auto") 的换模型逻辑
4. 同一条链换模型只改一个对象: 云端 ChatOpenAI(base_url 指向百炼)和本地 ChatOllama 可以互换
5. 框架有开销, 但和网络延迟比通常可以忽略: 用假模型(FakeListChatModel, 不发请求)测出 LCEL 本身每次调用多花多少时间

=== 本任务不需要关心的 ===

- Agent、工具调用(create_agent) -> 第 12 周
- 结构化输出、对话历史 -> 02a、04a
- LangSmith(LangChain 官方的追踪平台) -> 第 14 周; 本周只用本地 callbacks
- async 版本(ainvoke / astream): 和同步版一一对应, 本周不单独练

=== 练习 ===

Part A 同一个问题, 三种写法: stream_chat 手写 / LCEL 链 / 换成本地 Ollama 的同一条链, 对比回答、token、耗时、代码行数
Part B Runnable 协议: 对同一条链分别 invoke / stream / batch, 打印 stream 的分片数和 batch 是否并发(看总耗时);
       打印 RunnableSequence 的各个 step; 用 dict 和普通函数组成一条带并行分支的链
Part C with_fallbacks: 第一个模型写成不存在的名字, 看是否自动换到下一个、异常类型是什么
Part D 框架开销: FakeListChatModel 跑 200 次 invoke, 和直接调用 Python 函数比, 每次多花多少毫秒

   运行: python 01a_lcel_basics.py
   结果追加到 devenv_temp/test_results/week09/01a_lcel_basics.md

=== 提示 ===

- framework/lc.py 的 chat_model() 统一建模型: 名字里带 ":" 的走 Ollama, "auto" 用免费模型 + with_fallbacks
- ChatOpenAI 要带 extra_body={"enable_thinking": False}, 否则部分百炼模型默认开 thinking(第 2 周 04b)
- 读源码: .venv/lib/python3.13/site-packages/langchain_core/runnables/base.py 里搜 "def __or__" 和 "class RunnableSequence"
"""

# ============================================================
# 你的代码写在下面
# ============================================================

import inspect
import time
from pathlib import Path

from langchain_core.language_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from framework.chat import stream_chat
from framework.consts import LOCAL_WEAK_MODEL, ollama_base_url
from framework.lc import chat_model

RESULTS_DIR = (
    Path(__file__).resolve().parents[2] / "devenv_temp" / "test_results" / "week09"
)
MODEL = "qwen4-35b-a3b"
SYSTEM = "你是一名简洁的技术助手, 用不超过两句话回答。"
QUESTION = "HTTP 的 GET 和 POST 有什么区别?"

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("user", "{question}")])


def handwritten(question, model=MODEL, url=None):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    kwargs = {"url": url} if url else {}
    content, usage, _ = stream_chat(messages, model, print_content=False, **kwargs)
    return content, usage


def lcel_chain(model=MODEL):
    return PROMPT | chat_model(model) | StrOutputParser()


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def part_a():
    print("\n## Part A: hand-written vs LCEL vs LCEL on Ollama\n")
    (content, usage), sec = timed(lambda: handwritten(QUESTION))
    print(
        f"- stream_chat ({sec:.2f}s, prompt {usage['prompt_tokens']} / out {usage['completion_tokens']}): {content!r}"
    )

    model = chat_model(MODEL)
    message, sec = timed(lambda: (PROMPT | model).invoke({"question": QUESTION}))
    u = message.usage_metadata
    print(
        f"- LCEL cloud  ({sec:.2f}s, prompt {u['input_tokens']} / out {u['output_tokens']}): {message.content!r}"
    )

    message, sec = timed(
        lambda: (PROMPT | chat_model(LOCAL_WEAK_MODEL)).invoke({"question": QUESTION})
    )
    u = message.usage_metadata or {}
    print(
        f"- LCEL Ollama ({sec:.2f}s, prompt {u.get('input_tokens')} / out {u.get('output_tokens')}): {message.content!r}"
    )
    (content, usage), sec = timed(
        lambda: handwritten(QUESTION, LOCAL_WEAK_MODEL, ollama_base_url)
    )
    print(
        f"- stream_chat Ollama ({sec:.2f}s, prompt {usage['prompt_tokens']}): {content!r}"
    )

    print(
        f"\nlines: handwritten() body {len(inspect.getsource(handwritten).splitlines()) - 1}, "
        f"lcel_chain() body {len(inspect.getsource(lcel_chain).splitlines()) - 1}"
    )
    print(
        "note: stream_chat itself is ~150 lines in framework/chat.py; ChatOpenAI hides the same work"
    )


def part_b():
    print("\n## Part B: the Runnable protocol\n")
    chain = lcel_chain()
    print(
        f"type(PROMPT | model | parser) = {type(chain).__name__}, steps = {[type(s).__name__ for s in chain.steps]}"
    )
    print(
        f"PROMPT.invoke(...) returns {type(PROMPT.invoke({'question': 'x'})).__name__}: "
        f"{PROMPT.invoke({'question': 'x'}).to_messages()}"
    )

    _, sec = timed(lambda: chain.invoke({"question": QUESTION}))
    print(f"- invoke: {sec:.2f}s")
    start = time.perf_counter()
    first, pieces = None, []
    for piece in chain.stream({"question": QUESTION}):
        first = first or time.perf_counter() - start
        pieces.append(piece)
    print(
        f"- stream: {len(pieces)} chunks, first chunk after {first:.2f}s, total {time.perf_counter() - start:.2f}s, "
        f"joined == a full answer: {bool(''.join(pieces))}"
    )
    questions = [
        {"question": q}
        for q in ("什么是 DNS?", "什么是 TCP?", "什么是 UDP?", "什么是 CDN?")
    ]
    answers, sec = timed(lambda: chain.batch(questions))
    print(
        f"- batch of {len(questions)}: {sec:.2f}s total (one invoke ~{len(questions)}x would be serial), "
        f"{[len(a) for a in answers]} chars"
    )
    answers, sec = timed(lambda: chain.batch(questions, config={"max_concurrency": 1}))
    print(f"- batch with max_concurrency=1: {sec:.2f}s total")

    count_chars = RunnableLambda(lambda text: len(text))
    branchy = (
        PROMPT
        | chat_model(MODEL)
        | StrOutputParser()
        | {
            "answer": RunnablePassthrough(),
            "chars": count_chars,
            "upper": lambda t: t[:20].upper(),
        }
    )
    print(f"\ndict + function in a chain -> last step is {type(branchy.last).__name__}")
    print(f"result: {branchy.invoke({'question': 'what is JSON? answer in English'})}")


def part_c():
    print("\n## Part C: with_fallbacks\n")
    broken = chat_model("no-such-model-xyz")
    try:
        (PROMPT | broken).invoke({"question": QUESTION})
    except Exception as e:  # noqa: BLE001 - we want to see the exception type
        print(
            f"- broken model alone raises {type(e).__module__}.{type(e).__name__}: {str(e)[:100]}"
        )
    chain = PROMPT | broken.with_fallbacks([chat_model(MODEL)]) | StrOutputParser()
    answer, sec = timed(lambda: chain.invoke({"question": QUESTION}))
    print(f"- with_fallbacks([{MODEL}]) answers in {sec:.2f}s: {answer[:60]!r}")
    print(
        f"- chat_model('auto') is {type(chat_model('auto')).__name__} over {1 + len(chat_model('auto').fallbacks)} models"
    )


def part_d():
    print("\n## Part D: framework overhead with a fake model (no network)\n")
    n = 200
    fake_chain = PROMPT | FakeListChatModel(responses=["ok"]) | StrOutputParser()
    fake_chain.invoke({"question": "warm up"})
    _, lcel_sec = timed(
        lambda: [fake_chain.invoke({"question": QUESTION}) for _ in range(n)]
    )

    def plain(question):
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
        ]
        return "ok" if messages else ""

    _, plain_sec = timed(lambda: [plain(QUESTION) for _ in range(n)])
    print(
        f"- LCEL fake chain: {lcel_sec / n * 1000:.2f} ms per invoke; plain function: {plain_sec / n * 1000:.4f} ms"
    )
    print("- compare with the ~1-3 s of a real model call in Part A")


if __name__ == "__main__":
    import contextlib
    from datetime import datetime, timezone

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "01a_lcel_basics.md"
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n{'#' * 70}")
        print(f"# RUN: {datetime.now(timezone.utc).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        print(f"{'#' * 70}")
        part_a()
        part_b()
        part_c()
        part_d()
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §1.4) ===

1. prompt | model | parser 这一行执行时, 发生了什么? | 本身有没有调用模型?
2. 为什么 prompt、model、parser 这三种完全不同的东西能用同一个 | 串起来?
3. 网上教程写 from langchain.chains import create_retrieval_chain, 你在本项目里跑会怎样? 为什么?
4. batch 默认是串行还是并发? 什么时候应该设置 max_concurrency?
5. with_fallbacks 和第 4 周 dispatcher 的"按失败类型处理"相比, 少了什么? 什么错误不应该触发 fallback?
"""
