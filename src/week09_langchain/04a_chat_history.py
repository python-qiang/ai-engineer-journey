"""
第9周 - 第4节 - 任务1: 对话历史在 LangChain 1.x 里怎么做

原大纲这一节学 ConversationBufferMemory / SummaryMemory / WindowMemory, 开课核实时发现它们在 1.x 已移到 langchain-classic,
RunnableWithMessageHistory 也已弃用(见 notes §0)。所以本任务改成: 用 1.x 还推荐的零件重做第 2 周 §3 的上下文管理,
并读 LangChain 自己的摘要压缩实现(SummarizationMiddleware), 和第 2 周手写的 Session 对比设计。

=== 本任务完成后你需要掌握的 ===

1. LCEL 里"记忆"就是一个变量: ChatPromptTemplate 里放 MessagesPlaceholder("history"), messages 列表由你自己维护
   - 和第 2 周一样: 模型无状态, 每轮把历史全发过去
2. trim_messages = 第 2 周的滑动窗口:
   - token_counter=len 时按"消息条数"截, 传计数函数时按 token 截; strategy="last" 留最新的; start_on="human" 保证不从 AI 回复开头
   - 没有 pinned(固定保留)概念: 要长期记住的事实得自己放进 system prompt(第 2 周 03c 的动态 system prompt)
3. token 计数要选对: LangChain 自带的 count_tokens_approximately 按"4 个字符 1 个 token"估算, 对中文严重偏低;
   第 1 周的 tokenizer(framework/tokens.py)才接近 API 的真实计数
4. 持久化: messages_to_dict / messages_from_dict 存成 JSON(= 第 2 周 Session.save / load)
5. 正式的会话记忆方案在 LangGraph: checkpointer(按 thread_id 存状态)、SummarizationMiddleware(Agent 的摘要压缩) -> 第 12、13 周

=== 本任务不需要关心的 ===

- LangGraph checkpointer 的用法 -> 第 13 周
- create_agent 和 middleware 的完整机制 -> 第 12 周; 本任务只读 SummarizationMiddleware 的源码做设计对比
- 向量记忆(把旧对话做 embedding 检索) -> 第 2 周已列为"进阶预告", 本周不做

=== 练习 ===

Part A 同一段 8 轮的脚本对话(第 1 轮说出 3 个事实: 名字、预算、过敏), 第 8 轮问"我叫什么、预算多少、有什么忌口", 4 种历史策略:
- full: 全部历史
- last 2 rounds: trim_messages(token_counter=len, max_tokens=4), 和第 2 周 _KEEP_RECENT=2 一样
- token budget: trim_messages 按 token 截到 200(用第 1 周的 tokenizer 计数)
- last 2 rounds + facts in system: 截断, 但把第 1 轮的事实手动放进 system prompt(代替 pinned)
记录: 第 8 轮答对几个事实 / 第 8 轮 prompt tokens / 8 轮 prompt tokens 合计
Part B token 计数对比: 同一份历史, count_tokens_approximately / framework.tokens / API 返回的 usage 各是多少
Part C 持久化往返: messages_to_dict -> JSON 文件 -> messages_from_dict, 接着聊一轮, 确认能续上
Part D RunnableWithMessageHistory: 跑两轮, 打印它发出的弃用警告
Part E 打印 SummarizationMiddleware 的默认参数和摘要 prompt 的结构, 对照第 2 周 Session 的设计(结论写在 notes)

   运行: python 04a_chat_history.py
   结果追加到 devenv_temp/test_results/week09/04a_chat_history.md

=== 提示 ===

- 脚本对话中间几轮是无关闲聊, 用来把第 1 轮挤出窗口
- 每种策略都从头独立跑 8 轮, 回答会写回自己的 history(模型的回答也是上下文的一部分)
"""

# ============================================================
# 你的代码写在下面
# ============================================================

import json
import re
import sys
import warnings
from pathlib import Path

from langchain.agents.middleware import summarization
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    messages_from_dict,
    messages_to_dict,
    trim_messages,
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

from framework.lc import chat_model
from framework.tokens import count_message_tokens

RESULTS_DIR = (
    Path(__file__).resolve().parents[2] / "devenv_temp" / "test_results" / "week09"
)
MODEL = "qwen4-35b-a3b"
SYSTEM = "你是一个友好的生活助手, 回答简洁, 不超过三句话。"
FACTS = "我叫小明, 这次旅行预算 3000 元, 我对花生过敏。"
SCRIPT = [
    FACTS + " 帮我想想周末去哪玩。",
    "杭州和苏州哪个更适合两天游?",
    "顺便问一下, 高铁上能带充电宝吗?",
    "推荐一本适合在路上看的书。",
    "西湖边有什么值得吃的?",
    "下雨天在杭州可以去哪?",
    "回程想带点特产, 有什么推荐?",
    "帮我总结一下: 我叫什么? 预算多少? 有什么忌口?",
]
CHECKS = {"name": r"小明", "budget": r"3000|三千", "allergy": r"花生"}

PROMPT = ChatPromptTemplate.from_messages(
    [("system", "{system}"), MessagesPlaceholder("history"), ("user", "{input}")]
)


def to_dicts(messages):
    roles = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": roles[m.type], "content": m.content} for m in messages]


def real_tokens(messages):
    return count_message_tokens(to_dicts(messages), MODEL)


def strategy_full(history):
    return SYSTEM, history


def strategy_last_rounds(history):
    return SYSTEM, trim_messages(
        history, max_tokens=4, token_counter=len, strategy="last", start_on="human"
    )


def strategy_token_budget(history):
    return SYSTEM, trim_messages(
        history,
        max_tokens=200,
        token_counter=real_tokens,
        strategy="last",
        start_on="human",
    )


def strategy_facts_in_system(history):
    _, kept = strategy_last_rounds(history)
    return SYSTEM + "\n用户的长期信息(必须记住): " + FACTS, kept


STRATEGIES = {
    "full": strategy_full,
    "last 2 rounds": strategy_last_rounds,
    "token budget 200": strategy_token_budget,
    "last 2 rounds + facts in system": strategy_facts_in_system,
}


def run_script(strategy, model):
    history, prompt_tokens, sent_sizes = [], [], []
    for turn in SCRIPT:
        system, kept = strategy(history)
        reply = (PROMPT | model).invoke(
            {"system": system, "history": kept, "input": turn}
        )
        prompt_tokens.append((reply.usage_metadata or {}).get("input_tokens", 0))
        sent_sizes.append(len(kept))
        history += [HumanMessage(turn), AIMessage(reply.content)]
    return history, prompt_tokens, sent_sizes


def part_a(model):
    print(f"\n## Part A: 8 scripted turns, 4 history strategies ({MODEL})\n")
    print(
        "| strategy | facts recalled at turn 8 | history msgs sent per turn | turn-8 prompt tokens | 8-turn prompt total |"
    )
    print("|---|---|---|---|---|")
    answers = {}
    for name, strategy in STRATEGIES.items():
        history, tokens, sizes = run_script(strategy, model)
        final = history[-1].content
        recalled = [k for k, pattern in CHECKS.items() if re.search(pattern, final)]
        answers[name] = final
        print(
            f"| {name} | {len(recalled)}/3 {recalled} | {sizes} | {tokens[-1]} | {sum(tokens)} |"
        )
        print(".", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    print("\nturn-8 answers:")
    for name, final in answers.items():
        print(f"- {name}: {final[:120]!r}")
    return answers


def part_b(model):
    print("\n## Part B: three ways to count the same prompt\n")
    history, _, _ = run_script(strategy_full, model)
    messages = [SystemMessage(SYSTEM), *history[:-1]]
    reply = model.invoke(messages)
    api = (reply.usage_metadata or {}).get("input_tokens")
    approx = count_tokens_approximately(messages)
    ours = real_tokens(messages)
    chars = sum(len(m.content) for m in messages)
    print(f"- {len(messages)} messages, {chars} characters")
    print(f"- count_tokens_approximately: {approx}  ({approx / api:.0%} of API)")
    print(f"- framework.tokens (week 1 tokenizer): {ours}  ({ours / api:.0%} of API)")
    print(f"- API usage input_tokens: {api}")
    cut = trim_messages(
        history,
        max_tokens=200,
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",
    )
    print(
        f"- trim to 200 with the approximate counter keeps {len(cut)} messages = {real_tokens(cut)} real tokens"
    )


def part_c(model, path):
    print("\n## Part C: persist and resume\n")
    history = []
    for turn in SCRIPT[:2]:
        reply = (PROMPT | model).invoke(
            {"system": SYSTEM, "history": history, "input": turn}
        )
        history += [HumanMessage(turn), AIMessage(reply.content)]
    path.write_text(
        json.dumps(messages_to_dict(history), ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    loaded = messages_from_dict(json.loads(path.read_text(encoding="utf-8")))
    same = [(m.type, m.content) for m in loaded] == [
        (m.type, m.content) for m in history
    ]
    print(f"- saved {len(history)} messages to {path.name}, reloaded identical: {same}")
    print(
        f"- one stored message: {json.dumps(messages_to_dict(history[:1]), ensure_ascii=False)[:160]}"
    )
    reply = (PROMPT | model).invoke(
        {"system": SYSTEM, "history": loaded, "input": "我刚才说我叫什么?"}
    )
    print(f"- resumed answer: {reply.content!r}")
    path.unlink()


def part_d(model):
    print("\n## Part D: RunnableWithMessageHistory (deprecated)\n")
    store = {}
    chain = (
        ChatPromptTemplate.from_messages(
            [("system", SYSTEM), MessagesPlaceholder("history"), ("user", "{input}")]
        )
        | model
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with_history = RunnableWithMessageHistory(
            chain,
            lambda session_id: store.setdefault(
                session_id, InMemoryChatMessageHistory()
            ),
            input_messages_key="input",
            history_messages_key="history",
        )
    for w in caught:
        print(f"- warning {w.category.__name__}: {str(w.message)[:160]}")
    config = {"configurable": {"session_id": "demo"}}
    with_history.invoke({"input": FACTS}, config=config)
    reply = with_history.invoke({"input": "我对什么过敏?"}, config=config)
    print(
        f"- second turn answer: {reply.content!r}; stored messages: {len(store['demo'].messages)}"
    )


def part_e():
    print(
        "\n## Part E: SummarizationMiddleware defaults (read from the installed source)\n"
    )
    print(f"- default keep: messages={summarization._DEFAULT_MESSAGES_TO_KEEP}")
    sections = re.findall(
        r"^## (.+)$", summarization.DEFAULT_SUMMARY_PROMPT, re.MULTILINE
    )
    print(f"- summary prompt sections: {sections}")
    print(
        f"- summary is inserted as: {summarization.SummarizationMiddleware._build_new_messages('S')[0]!r}"
    )


if __name__ == "__main__":
    import contextlib
    from datetime import datetime, timezone

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "04a_chat_history.md"
    model = chat_model(MODEL)
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n{'#' * 70}")
        print(f"# RUN: {datetime.now(timezone.utc).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        print(f"{'#' * 70}")
        part_a(model)
        part_b(model)
        part_c(model, RESULTS_DIR / "04a_history.json")
        part_d(model)
        part_e()
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §4.4) ===

1. LCEL 链本身记得上一轮说了什么吗? "记忆"到底存在哪里?
2. trim_messages(token_counter=len, max_tokens=4) 截出来的是什么? 为什么要加 start_on="human"?
3. 第 2 周的 pinned 消息在 trim_messages 里没有对应参数, 本任务用什么代替? 这种做法有什么代价?
4. 用 count_tokens_approximately 做中文对话的 token 预算, 会出什么问题?
5. SummarizationMiddleware 把旧消息删掉、换成一条摘要; 第 2 周的 Session 用水位线、messages 永不删除。各有什么好处?
"""
