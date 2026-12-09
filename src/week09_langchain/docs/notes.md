# 第 9 周笔记：LangChain 核心抽象与 LCEL

> 版本：langchain 1.5.3 / langchain-core 1.9.2 / langchain-openai 1.8.8 / langchain-ollama 1.2.0 / langchain-chroma 1.2.0 / langgraph 1.3.0（2026-12-09 用 pipenv 固定）。
> 原始输出在 `devenv_temp/test_results/week09/`（不入库）。结论只对这些版本、这几个模型成立。

## 0. 开课核实：旧教程里的东西去哪了

| 旧写法（0.x 教程） | 1.x 现状（对照装好的代码核实） |
|---|---|
| `from langchain.chains import create_retrieval_chain` | `langchain.chains` 不存在，import 报错；挪到 `langchain-classic` |
| `ConversationBufferMemory` / `ConversationSummaryMemory` / `ConversationBufferWindowMemory` | `langchain.memory` 不存在；挪到 `langchain-classic` |
| `RunnableWithMessageHistory`（langchain-core） | 还在，但调用时发弃用警告：since 1.3.3，2.0 移除，"Use LangGraph's built-in persistence instead" |
| `create_react_agent` | `langchain.agents.create_agent` + middleware（第 12 周） |
| `langchain` 包 | 只剩 `agents` / `chat_models` / `tools` 三个子模块 |

还在且是核心的：`langchain-core` 的 Runnable 协议、LCEL、`ChatPromptTemplate` / `MessagesPlaceholder`、output parser、`BaseRetriever`、`trim_messages`、各家模型适配包。

教训：框架一年内就会把"一行搞定 RAG"的高层 API 挪走。底层抽象（Runnable）稳定，高层便利函数不稳定——这也是前 8 周先手写的意义：知道它们封装了什么，换 API 时不慌。

## 1. 01a LCEL 基础

### 1.1 结果（qwen4-35b-a3b，各跑 1 次，耗时只作量级参考）

| 写法 | 耗时 | prompt / 输出 token |
|---|---|---|
| `stream_chat` 手写 | 2.51 s | 51 / 45 |
| LCEL（ChatOpenAI → 百炼） | 3.69 s | 51 / 49 |
| LCEL（ChatOllama → qwen2.5:1.5b） | 0.68 s | 35 / 16 |
| `stream_chat` → 同一个 Ollama 模型 | 0.61 s | 35 / — |

- 同一个 prompt，手写和 LCEL 的 prompt tokens 完全一样（51），说明 ChatOpenAI 发出去的 messages 和手写的一致；回答不同是采样随机性
- 3.69 s vs 2.51 s 是单次网络波动，Part B 里同一条链 invoke 只用了 1.07 s；框架本身的开销见 Part D
- 换成本地模型只换了 `chat_model(...)` 那一个对象，prompt 和 parser 不动

Runnable 协议：

- `prompt | model | parser` 的类型是 `RunnableSequence`，`steps = [ChatPromptTemplate, ChatOpenAI, StrOutputParser]`。`|` 只是**构造**这个对象（`Runnable.__or__` → `RunnableSequence`），不调用模型；`invoke` 时才按顺序执行
- `PROMPT.invoke(...)` 返回 `ChatPromptValue`（里面是 SystemMessage / HumanMessage），model 接受它，返回 `AIMessage`，parser 取出字符串——每一步的输出类型就是下一步的输入类型
- `| {"answer": ..., "chars": ..., "upper": lambda ...}`：dict 自动变成 `RunnableParallel`，函数自动变成 `RunnableLambda`（源码 `coerce_to_runnable`：Runnable 原样、callable → RunnableLambda、dict → RunnableParallel，其他报错）
- stream：27 个分片，首个分片 0.55 s，全部 1.06 s
- batch 4 个问题：默认 4.13 s，`max_concurrency=1` 6.18 s。**batch 默认是并发的**（源码注释："Default implementation runs invoke in parallel using a thread pool executor"）

with_fallbacks：不存在的模型抛 `OpenAIModelNotFoundError`（404），包上 `.with_fallbacks([qwen4-35b-a3b])` 后自动用下一个回答。`chat_model("auto")` 就是 7 个免费模型串成的 `RunnableWithFallbacks`。注意 `exceptions_to_handle` 默认是 `(Exception,)`：**任何异常**都会换下一个模型，包括你代码里的 bug 和 400 参数错误。

框架开销：假模型（FakeListChatModel，不发请求）跑 200 次，LCEL 链每次 0.71 ms，同样逻辑的普通函数 0.0003 ms。比真实调用（1-3 s）小三个数量级，可以忽略。

### 1.2 和手写代码的对应

| LangChain | 本项目手写 |
|---|---|
| `ChatPromptTemplate.from_messages([...])` | 第 2 周 05a `render_messages`（Jinja2 模板 → messages） |
| `ChatOpenAI` / `ChatOllama` | `framework/chat.py` 的 `stream_chat`（约 150 行：构造请求、解析 SSE、usage） |
| `StrOutputParser` | 取 `content` |
| `.batch()` | 第 2 周 04e runner 的串行循环（LCEL 默认并发） |
| `.with_fallbacks()` | `stream_chat(model="auto")` 遇 403/400 换模型 |
| `RunnableSequence` | 自己写的函数调用顺序 |

### 1.4 检查题参考答案

1. `|` 只调用 `__or__`，构造出一个 `RunnableSequence` 对象，什么请求都没发。`chain.invoke(input)` 时才依次执行：prompt 用 input 填模板得到 `ChatPromptValue` → model 发请求得到 `AIMessage` → parser 取出字符串。
2. 它们都实现了 Runnable 协议（`invoke` / `stream` / `batch`），并且前一个的输出类型正好是后一个能接受的输入类型。`|` 只依赖这个公共接口，不关心具体是什么组件。
3. `ModuleNotFoundError: No module named 'langchain.chains'`。LangChain 1.0 把旧的 chains、memory 挪到了 `langchain-classic`。要么装 classic 包（学的是兼容层），要么用 LCEL 自己拼（本周 03a 的做法）。
4. 默认并发（线程池），实测 4 个问题 4.13 s，限并发为 1 时 6.18 s。调用有限流（429）、免费额度有并发限制、或者下游扛不住时，要设 `max_concurrency`。
5. `with_fallbacks` 默认对**所有**异常都换下一个模型，不区分错误类型，也没有退避。第 4 周 dispatcher 区分了参数错误（该改参数）、业务错误（不该重试）、临时错误（退避重试）。不应该触发 fallback 的：请求本身写错了（400 参数错误，换模型也是错）、代码 bug、超出上下文长度（换个更小窗口的模型更糟）。可以用 `exceptions_to_handle` 限定异常类型。
