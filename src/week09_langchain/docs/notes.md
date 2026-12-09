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

## 2. 02a Prompt Templates 与结构化输出

### 2.1 Part A：模板迁移

第 2 周 05b 的 `classification/intent.v2.j2` 用 ChatPromptTemplate 写了两版，在 3 条消息 × 有无 examples × 有无 context（共 12 种）上和 `render_messages` 逐字对比：

| 写法 | 一致 | 输入变量 |
|---|---|---|
| f-string + `MessagesPlaceholder("examples", optional=True)` | 12/12 | `definitions`、`context_block`、`text` |
| `template_format="jinja2"` + `MessagesPlaceholder` | 12/12 | `label_definitions`、`context`、`text` |

- f-string 版没有循环和条件，所以 `definitions`（标签列表）和 `context_block`（有 context 才有的 `<context>` 块）要在 Python 里先拼好——模板逻辑挪进了调用方代码
- jinja2 版保留了循环和 if，输入变量和原模板一样
- 缺变量：两种格式都抛 `KeyError`，并列出缺了哪些（相当于第 2 周 05a 开的 StrictUndefined）
- SSTI：jinja2 格式用 `SandboxedEnvironment`，把 05a 那个 `''.__class__.__mro__...` payload 当模板时抛 `SecurityError`；当作变量值传进去时原样输出。比 05a 的普通 Environment 安全，但"不要让用户输入成为模板本身"的原则不变

### 2.2 Part B：结构化输出 4 种写法

04c 的 18 条评论，都用第 3 周 04a 的 S1 极简 prompt（"分析这条商品评论的情感"），schema 都是 `ReviewAnalysis`（reason ≤ 30 字、keywords 1-3 个）。每格跑 1 次：

| 模型 | H 手写 json_schema | JS `with_structured_output` json_schema | FC function_calling | P PydanticOutputParser |
|---|---|---|---|---|
| deepseek-v4.1-flash | 0 / 0（31 tok） | 1 / 1（30） | **18 / 18**（427） | **18 / 18**（363） |
| qwen4-35b-a3b | 18 / 17（300） | 18 / 18（314） | 18 / 17（332） | 18 / 17（386） |
| qwen2.5:1.5b（本地） | 18 / 18（58） | 18 / 18（58） | **0 / 0**（260） | 10 / 9（372） |

格子是 parsed / correct（满分 18），括号里是平均 prompt tokens。

### 2.3 发现

- **deepseek 的长度问题有了更直接的证据**：第 3 周推测"deepseek 在 json_schema 下看不到字段 description，所以不管 30 字限制"。这次同一个模型、同一个 schema：json_schema 两种写法 prompt 只有 30 token 左右、通过 0-1 条；function_calling（schema 作为工具说明进了 prompt，427 token）和 PydanticOutputParser（格式说明写进 prompt，363 token）都是 18/18。**模型能读到约束时就遵守了**。机制仍是推测（没有官方文档），但结论可以用：在 deepseek 上，长度、个数这类约束要让模型"看得见"
- **同一个 method 在不同模型上表现相反**：function_calling 在 deepseek 上最好，在本地 1.5B 上 0/18——1.5B 根本不发 tool call，直接用文字回答（和第 4 周 01a"Ollama 不执行 tool_choice"一致）。json_schema 在 1.5B 上 18/18，在 deepseek 上 1/18。没有哪个 method 对所有模型都最好，换模型要重测
- **ChatOpenAI 的默认 method 是 function_calling**（源码 `method: ... = "function_calling"`），ChatOllama 的默认是 json_schema。不写 method 时，同一行代码在两种模型上走的是两条不同的路
- **`include_raw=True` 不一定能接住错误**：json_schema + Pydantic 类时，ChatOpenAI 调用的是 openai SDK 的 `.parse()`，校验发生在模型调用内部（调用栈：`_generate` → `openai/lib/_parsing` → `model_validate_json`），`ValidationError` 直接抛出来，不会进 `parsing_error`。deepseek 的 17 条失败就是这样被外层 try 接住的。生产里要么自己 try，要么传 dict schema / 用 function_calling
- **PydanticOutputParser 在 1.5B 上 10/18**：它会剥掉 ```json 围栏，失败的都是校验不过（例如 keywords 给了 4 个"物流、包装、音质、会回购"）。没有 API 约束时，可靠性完全取决于模型听不听格式说明，代价是每次多约 330 token 的说明
- qwen4-35b 四种写法都稳定（17-18），说明"选哪种写法"主要对弱一点或有怪癖的模型才重要

### 2.4 检查题参考答案

1. 挪到了调用方的 Python 代码里：标签列表先 `"\n".join(...)` 拼好，`<context>` 块按有没有 context 决定是空串还是一段文字，few-shot 变成一串 HumanMessage / AIMessage 放进 `MessagesPlaceholder`。要保留模板里的逻辑，就用 `template_format="jinja2"`。
2. 模型回答一样不代表 prompt 一样（模型对小改动可能不敏感，也可能某次碰巧一样）；prompt 不一样，后续的实验数据就不能和以前比，缓存前缀也可能失效（第 2 周 04d）。逐字对比是确定性的，不花钱、不受随机性影响。
3. json_schema：请求里带 `response_format={"type": "json_schema", ...}`，由服务端约束解码；function_calling：把 schema 包成一个工具放进 `tools`，让模型"调用"它，参数就是结果。两者给模型看的内容不同（实测 deepseek 一个 30 token、一个 427 token），模型的支持程度也不同，所以结果可能完全不同。
4. 取决于模型听不听 prompt 里的格式说明，以及解析器能不能容忍小毛病（围栏、前后多余文字）。选它的场景：模型或网关不支持 json_schema / tools；需要在同一个回答里混合自然语言和结构化数据；想让模型明确看到所有约束（像 deepseek 这种 json_schema 下看不到 description 的情况）。
5. 不能直接解决：`with_structured_output(method="json_schema")` 发的是和第 3 周一样的请求，实测 1/18。换成 function_calling 或 PydanticOutputParser（让约束进 prompt）在 deepseek 上可以；或者保留 json_schema、用第 3 周的反馈重试。封装库改变的是写法，不改变模型行为。
