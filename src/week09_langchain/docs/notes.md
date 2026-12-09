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
- **事后核对文档（2026-12-09）**：百炼文档里 qwen4-35b-a3b 不在 JSON Schema 模式的支持列表中，对它设置 json_schema"表现与 json_object 一致"。所以上表 qwen4-35b 的 H / JS 两列并没有约束解码，是模型自己照着做到的。详见 week03 notes §0.1

### 2.4 检查题参考答案

1. 挪到了调用方的 Python 代码里：标签列表先 `"\n".join(...)` 拼好，`<context>` 块按有没有 context 决定是空串还是一段文字，few-shot 变成一串 HumanMessage / AIMessage 放进 `MessagesPlaceholder`。要保留模板里的逻辑，就用 `template_format="jinja2"`。
2. 模型回答一样不代表 prompt 一样（模型对小改动可能不敏感，也可能某次碰巧一样）；prompt 不一样，后续的实验数据就不能和以前比，缓存前缀也可能失效（第 2 周 04d）。逐字对比是确定性的，不花钱、不受随机性影响。
3. json_schema：请求里带 `response_format={"type": "json_schema", ...}`，由服务端约束解码；function_calling：把 schema 包成一个工具放进 `tools`，让模型"调用"它，参数就是结果。两者给模型看的内容不同（实测 deepseek 一个 30 token、一个 427 token），模型的支持程度也不同，所以结果可能完全不同。
4. 取决于模型听不听 prompt 里的格式说明，以及解析器能不能容忍小毛病（围栏、前后多余文字）。选它的场景：模型或网关不支持 json_schema / tools；需要在同一个回答里混合自然语言和结构化数据；想让模型明确看到所有约束（像 deepseek 这种 json_schema 下看不到 description 的情况）。
5. 不能直接解决：`with_structured_output(method="json_schema")` 发的是和第 3 周一样的请求，实测 1/18。换成 function_calling 或 PydanticOutputParser（让约束进 prompt）在 deepseek 上可以；或者保留 json_schema、用第 3 周的反馈重试。封装库改变的是写法，不改变模型行为。

## 3. 03a 用 LCEL 重写第 8 周的 RAG

### 3.1 实现

- `StoreRetriever(BaseRetriever)`：包装第 7 周的 `ChromaVectorStore`，保留 rag_query 的"多取 2k 条再去重取 k 条"；相似度放进 `Document.metadata["score"]`
- 链：`RunnablePassthrough.assign(docs=retriever).assign(message=RunnableBranch(没文档 → None, 生成)).assign(answer=...)`，输入 `{"question"}`，输出里同时有 docs（来源）、message（usage）、answer
- 拼资料复用 `framework/rag.py` 的 `build_context`（Document 转回 SearchResult），prompt 复用 `PROMPTS["strict"]`

### 3.2 结果（embedding qwen3-vl-embedding，23 个 chunk，生成 qwen4-35b-a3b，k=5，单次运行）

| 指标 | 结果 |
|---|---|
| 检索到的 chunk id 和顺序完全相同 | 36/36 |
| prompt tokens 完全相同 | 36/36 |
| answer_correct：手写 / LCEL | 35/36 / 34/36 |

两处差异都不是链的问题：
- q01 手写版答"三个工作日"、LCEL 版答"3 个工作日"，判分器按"三个工作日"字面匹配，判错了后者——第 8 周的关键词判分对数字写法敏感
- q08（多跳：8000 元找谁审批 → 研发部总监是谁）两版都只答到"部门总监"，说不出名字。第 8 周用 qwen3.7-text-embedding-flash 在 k=5 时能答对；换成 qwen3-vl-embedding 后第二跳的文档没被召回（推测，本周没重查检索排名）

langchain_chroma.Chroma 打开同一个 collection：
- 不去重时 top-5 和 ChromaVectorStore 10/10 一致
- `similarity_search_with_score` 返回的是**距离**（0.166、0.235，越小越近），`similarity_search_with_relevance_scores` 才是相似度（0.834，和我们的 score 一样）。同一个类两个方法分数方向相反，设阈值前先确认是哪个
- `as_retriever(search_kwargs={"filter": {"year": 2024}})` 能用 metadata 过滤
- 换成本地 embeddinggemma（768 维）去查 2560 维的 collection：Chroma 报维度不匹配。但这只是**维度**检查；两个维度相同的不同模型混用不会报错，只会返回没有意义的结果（第 5 周 05c e5）。ChromaVectorStore 把模型名写进 collection metadata 并在打开时比对，langchain_chroma 不知道这条约束

callbacks（`config={"callbacks": [handler]}`）：不改链就能拿到检索结果、prompt 长度、usage。这是第 14 周可观测性的雏形。

代码量：手写 `rag_query + build_context` 29 行（另有 stream_chat），LCEL 版 `StoreRetriever + to_results + build_lcel_rag` 25 行（还复用了 build_context）。**行数没省多少**——原大纲"应该只需要 20 行"的前提是用 `create_retrieval_chain` 和 LangChain 自带的向量库类，而那样会丢掉去重、模型检查和第 8 周调好的 prompt 格式。

### 3.4 检查题参考答案

1. 它是 RunnableParallel：同一个输入（问题字符串）同时送进两个分支，一个检索并格式化成资料，一个原样传过去，合成 `{"context", "question"}` 交给 prompt。去掉 question，prompt 模板缺变量，抛 KeyError。
2. `prompt | model | parser` 每一步只把自己的输出交给下一步，检索结果在 prompt 那一步就被消耗掉了，最后只剩字符串。本任务用 `RunnablePassthrough.assign` 往 dict 里逐个加字段（docs → message → answer），原来的字段一直保留到输出。
3. embedding 模型和维度一致性检查（只剩 Chroma 自带的维度检查，同维度不同模型不会报错）；collection 名里带模型名、换模型自动建新索引；按文件哈希的增量同步；去重。这些都是项目自己的约束，通用的类不会知道。
4. 不一样。`similarity_search_with_score` 返回 cosine 距离（越小越相似），ChromaVectorStore 的 score 是 1 - 距离（越大越相似）。`similarity_search_with_relevance_scores` 和我们的一样。设阈值时如果拿错了方法，"大于 0.7"会变成过滤掉最相关的结果。
5. RunnableLambda(print) 要改链的结构，而且只能看到链传给它的那个值；callbacks 不改链，挂在调用时的 config 上，能收到每个组件（retriever、模型、parser）的开始 / 结束事件和元数据（usage、耗时），换一个 handler 就能把日志换成发到追踪系统。可观测性要求"不改业务代码就能开关"，所以用 callbacks。

## 4. 04a 对话历史在 1.x 怎么做

### 4.1 结果（qwen4-35b-a3b，8 轮脚本对话，第 1 轮给出名字 / 预算 / 过敏，第 8 轮问回来；单次运行）

| 策略 | 第 8 轮记住几个事实 | 每轮发送的历史条数 | 第 8 轮 prompt tokens | 8 轮合计 |
|---|---|---|---|---|
| full | 3/3 | 0, 2, 4 … 14 | 1029 | 4430 |
| 最近 2 轮（`trim_messages(token_counter=len, max_tokens=4)`） | 0/3 | 0, 2, 4, 4 … 4 | 363 | 2156 |
| token 预算 200（第 1 周 tokenizer 计数） | 0/3 | 0, 2, 2, 2, 2, **0**, 2, 2 | 190 | 1242 |
| 最近 2 轮 + 事实放进 system | 3/3 | 同"最近 2 轮" | 380 | 2395 |

同一份 16 条消息（1228 个字符）的 token 数：

| 计数方式 | 结果 | 占 API 实际值 |
|---|---|---|
| `count_tokens_approximately`（LangChain 默认，4 字符 ≈ 1 token） | 386 | 42% |
| `framework.tokens`（第 1 周的 qwen tokenizer） | 897 | 97% |
| API `usage.input_tokens` | 922 | — |

用估算计数截到"200 token"，实际保留了 431 个真实 token，超出一倍多。

其他：
- `messages_to_dict` → JSON → `messages_from_dict` 往返完全一致，续聊能答出"小明"
- `RunnableWithMessageHistory` 能用，但发出 `LangChainDeprecationWarning: ... Use LangGraph's built-in persistence instead`；连它配套的 `InMemoryChatMessageHistory` 也标着"deprecated in LangChain 1.6.4"
- `SummarizationMiddleware` 默认保留最近 20 条，摘要 prompt 分 SESSION INTENT / SUMMARY / ARTIFACTS / NEXT STEPS 四节，摘要以一条 HumanMessage（"Here is a summary of the conversation to date"）插回去，旧消息用 `RemoveMessage(REMOVE_ALL_MESSAGES)` 从 Agent 状态里删掉

### 4.2 发现

- **截断后模型不会说"我忘了"，而是说"你没说过"**：最近 2 轮和 token 预算两种策略，第 8 轮都回答"您在本次对话中并未提供过这些信息"。对用户来说这是一个错误的断言。第 2 周的滑动窗口专门加了一条"[N rounds of history omitted]"提示，就是为了让模型知道前面有被省略的内容；`trim_messages` 不会加这句
- **按 token 截可能整轮都放不下**：第 6 轮时最近一轮（上一个问题 + 一段较长的回答）就超过了 200 token，`start_on="human"` 又不允许从 AI 回复开头，结果这一轮一条历史都没发
- **"事实放进 system"代替 pinned 有效**：只多了 17 个 token（363 → 380），3 个事实全部记住。代价是要有人（或模型，第 2 周的 `_extract_memory`）决定哪些算"长期事实"
- **LangChain 默认的 token 估算对中文偏低一半以上**（42%），用它做预算会严重超支；中文场景要换成真实 tokenizer 或模型自带的计数
- 设计对照（读 SummarizationMiddleware 源码）：

| | 第 2 周 Session（summary 策略） | SummarizationMiddleware |
|---|---|---|
| 触发 | 攒够 threshold 轮或超过 token 预算 | `trigger`：消息条数 / token 数 / 上下文窗口比例 |
| 保留最近 | `_KEEP_RECENT = 2` 轮 | `keep` 默认 20 条消息 |
| 摘要结构 | 用户信息 / 关键事实 / 已完成 / 待完成 / 当前状态 | SESSION INTENT / SUMMARY / ARTIFACTS / NEXT STEPS |
| 摘要放哪 | system 消息（带 Checkpoint 前缀） | 一条 HumanMessage |
| 原始消息 | 永不删除，水位线标记处理到哪 | 从 Agent 状态里删掉，替换成摘要 |
| 工具消息 | 第 2 周还没有工具 | 切分点避开 AI(tool_calls) / ToolMessage 对（第 4 周的协议问题） |

两者思路基本一样（触发阈值 + 保留最近 + 结构化摘要），说明第 2 周参考 Codex / Kiro 得出的设计和框架的选择一致。差别在"原始消息删不删"：删掉省状态体积，但事后无法审计、无法换一种策略重算；不删要多存一份数据。第 13 周用 LangGraph 时再看 checkpointer 能不能两者兼得。

### 4.4 检查题参考答案

1. 不记得。链是无状态的，每次 `invoke` 都是独立的请求；"记忆"就是你自己维护的 messages 列表，每轮通过 `MessagesPlaceholder("history")` 塞进 prompt。存在你的变量、文件或数据库里（以后是 LangGraph 的 checkpointer）。
2. `token_counter=len` 时每条消息算 1，`max_tokens=4` 就是保留最后 4 条消息 = 最近 2 轮（问 + 答）。`start_on="human"` 保证截出来的第一条是用户消息，不会以一条孤立的 AI 回复开头（模型看到没有问题的回答会困惑；有工具调用时还会破坏 tool_calls / tool 的配对）。
3. 手动把要长期记住的事实写进 system prompt。代价：要决定哪些是"长期事实"（人工或再调一次模型提取）；system prompt 每轮都带，事实越多每轮越贵；事实过时了要有办法更新或删除（第 2 周 `/forget`）。
4. 它按 4 个字符 1 个 token 估算，中文大约 1-1.5 个字符就是 1 个 token，实测只估出真实值的 42%。用它截到"200 token"实际发了 431 个，预算严重超支，长对话里可能超出上下文窗口或成本失控。
5. 删掉（middleware）：状态小，后续每轮的存储和序列化都便宜，"模型看到的"和"存下来的"一致，不容易混。不删（Session 水位线）：原始对话可以审计、调试、换一种压缩策略重算摘要，也能做 `/pins` 这种回看；代价是存储更大，要区分"完整记录"和"本轮发送的视图"。

## 5. 05a 框架的边界

### 5.1 同一个 bug，手写 vs LCEL

| bug | 版本 | 异常 | traceback 帧数 | 其中 src/ 的帧 | 报错信息点名了问题 |
|---|---|---|---|---|---|
| B1 模板变量名写错 | 手写 | KeyError `'query'` | 2 | 2 | 是 |
| | LCEL | KeyError："missing variables {'query'}. Expected: [...] Received: [...]" | 8 | 2 | 是，而且列出了期望和实际 |
| B2 拼资料时缺 metadata 字段 | 手写 | KeyError `'page'` | 4 | 4 | 是 |
| | LCEL | KeyError `'page'` | 16 | 4 | 是 |
| B3 期望 JSON，模型回了文字 | 手写 | JSONDecodeError "Expecting value: line 1 column 1" | 5 | 2 | 否 |
| | LCEL | OutputParserException "Invalid json output: 出差住宿标准因…" | 8 | 2 | 否，但附上了模型原文 |

- LCEL 的调用栈是手写的 2-4 倍，多出来的都是框架帧（invoke → 线程池 → callback → coerce）。**属于本项目的帧数一样**，最深的那一帧都直接指到出错的行，所以只要从下往上找第一个 `src/` 帧，定位并不难
- 报错信息上 LCEL 反而更友好：B1 列出了期望和实际收到的变量，B3 把模型原文放进了异常。手写版要自己写这些
- 真正难调的是 bug 不报错的情况（第 4 周"百炼不校验工具协议"那一类），框架和手写都帮不上，只能靠可观测性

### 5.2 astream_events

03a 的 RAG 链跑一次产生 370 个事件：chain 开始 / 结束各 14 个（每个 `assign`、`RunnableLambda`、`RunnableBranch` 都算一个 chain）、chain_stream 281 个、chat_model_stream 53 个、retriever / prompt / parser 各一对。从事件时间算出：检索 0.08 s，模型 3.40 s。不改链就能得到每一步的耗时，这是框架相对手写最实在的收益之一；第 14 周会把这些事件接到追踪系统。

### 5.3 Workflow vs Agent（第 4 周的办公工具，qwen4-35b-a3b，每题 2 次）

| 问题 | 方式 | 完成 | 模型调用 | 平均 token |
|---|---|---|---|---|
| 小明的蓝牙耳机到哪了（符合写死的流程） | Workflow | 2/2 | 2 | 414 |
| | Agent | 2/2 | 3 | 3687 |
| 小明有几个订单、分别什么状态（要列表） | Workflow | 0/2 | 2 | 542 |
| | Agent | 2/2 | 2 | 1898 |
| 退款多久到账 + Bob 退款了没（要查知识库） | Workflow | 0/2 | 2 | 612 |
| | Agent | 2/2 | 2 | 2058 |

Workflow = LCEL 写死的"抽关键词 → search_orders → 取第一个订单查详情 → 回答"；Agent = 第 4 周的 `run_agent`。

- **流程符合时，Workflow 便宜得多**：414 vs 3687 token，约 1/9。Agent 每一轮都要带上 4 个工具的说明和全部历史
- **Workflow 第一题是"碰巧"对的**：关键词"蓝牙耳机"搜出 2 个订单（小明的和 Bob 的），流程取第一个，正好是小明的。换个数据顺序就会答成 Bob 的物流，而且不会报错。写死的流程不仅处理不了没想到的问题，在想到的问题上也可能悄悄出错
- **流程不符时，Workflow 直接失败**：问"有几个订单"，它只查第一个，回答"我只能看到小明的一个订单"；问退款时效，流程里没有知识库这一步，只回答了 Bob 的订单
- 这对应小记《Agent 技术演进》里的说法：Workflow 可预测，但上限是设计者想到的路径；Agent 灵活，但更贵、更难预测。LangGraph（第 13 周）的思路是由人画流程图，在需要判断的节点让模型决定

### 5.4 LangChain 使用决策表（基于本周实测，只对 1.5.x）

| 场景 | 建议 | 理由 |
|---|---|---|
| 调用模型、切换云端 / 本地模型 | 用（`ChatOpenAI` / `ChatOllama`） | 01a：接口统一、带 usage、开销 < 1 ms |
| prompt 模板 | 用 `ChatPromptTemplate`，复杂逻辑用 jinja2 格式 | 02a：逐字一致；jinja2 有沙箱 |
| 结构化输出 | 用 `with_structured_output`，但**每个模型单独测 method**，必要时自己 try | 02a：同一 method 在不同模型上 0/18 到 18/18；`include_raw` 接不住 json_schema 的校验错误 |
| 线性的 RAG / 处理流水线 | 用 LCEL + 自定义 Retriever 包装自己的检索 | 03a：行为和手写完全一致，自带 batch 并发、callbacks、astream_events |
| 项目特有的约束（embedding 模型检查、去重、增量同步） | 手写，包成 LangChain 接口 | 03a：langchain_chroma 不知道这些约束 |
| 0.x 的一行式高层 API（`create_retrieval_chain`、各种 Memory） | 不用 | 1.0 已挪进 langchain-classic；它们只是几行 LCEL |
| 对话记忆 | 现在自己维护 messages + `trim_messages`；Agent 场景等第 13 周用 LangGraph checkpointer | 04a：`RunnableWithMessageHistory` 已弃用；默认 token 估算对中文偏低一半 |
| 需要模型动态决定步骤的任务 | Agent（第 4 周手写 / 第 12 周 `create_agent`） | 05a：Workflow 处理不了没设计的路径 |
| 步骤固定、量大、要省钱 | Workflow（LCEL） | 05a：同一任务 token 约 1/9 |
| 错误重试、fallback | 用框架的 `with_fallbacks` 时限定 `exceptions_to_handle` | 01a：默认任何异常都换模型 |

替代方案（只列出，不动手）：LlamaIndex（偏 RAG：索引、检索、查询引擎），Haystack（偏生产级 pipeline），以及完全手写。

### 5.5 检查题参考答案

1. 信息本身 LCEL 更好懂（B1 列出了期望和实际的变量），但调用栈深 2-4 倍。深是因为每个组件都包在 `Runnable.invoke` 里，中间还有 config 传递、callback 管理、线程池（batch / RunnableParallel），这些帧都在栈里。定位方法：从栈底往上找第一个自己代码的帧。
2. 能看到链里每个组件（chain、retriever、prompt、chat_model、parser）的开始、结束和流式分片事件，带名称、输入输出和时间。生产环境用事件 / callbacks：不用改业务代码，能统一发到追踪系统，开关方便；print 要改代码，格式不统一，也不会进监控。
3. 写死的流程只查第一个订单，"有几个"需要列表而不是详情。要支持它，就得加一个"判断问的是单个还是列表"的分支——而判断本身又要靠模型或规则。改完之后还会有下一个没想到的问法（比如同时问订单和政策），这就是 Workflow 的上限。
4. 可预测（每次走同样的步骤，容易测试和审计）、便宜（本周实测 token 约 1/9）、延迟稳定、出错范围可控（不会突然去调一个有副作用的工具）。大部分企业场景的问题类型是有限的，用 Workflow 覆盖主路径、少量开放问题交给 Agent 或人工，是常见做法。
5. 参考答案（没有唯一答案）：模型调用、prompt 模板、结构化输出、线性的检索流水线用 LangChain（接口统一、可观测性好）；代码切分（第 6 周 AST）、调用图分析（第 10 周）、证据和置信度标注、embedding 一致性检查这些项目核心逻辑手写，包成 Retriever / Runnable 接入；"分析影响范围"这种步骤不固定的任务用 Agent / LangGraph，权限和审批（第 13、15 周）自己控制。理由：核心逻辑是作品集的价值所在，要看得懂、能替换；通用的样板代码交给框架。

## 6. 05b DSPy 思想入门

### 6.1 设置

DSPy 3.5.0，`dspy.LM(engine="lm15")` 直连百炼（自带的 lm15 引擎，不需要 litellm）。开课探测：不能传 `extra_body`；不传 thinking 参数时 qwen4-35b-a3b 默认产生约 48 个 reasoning token，`reasoning_effort="none"` 能关掉（0 个）。

数据全来自第 2 周：训练池 18 条（04a 的 EXAMPLES_GOOD 6 + TARGETED 9 + RANDOM 3）；评估 dev 12（04a 测试题）+ 简单 holdout 8 + 边界题 holdout 8（05b）。每个版本跑 2 轮，cache 关闭。

### 6.2 结果（每格是 2 轮的正确数）

| 模型 | 版本 | dev (12) | holdout 简单 (8) | holdout 边界 (8) | 平均合计 (28) |
|---|---|---|---|---|---|
| qwen4-35b-a3b | H 手写 intent.v2 + 6 条手挑示例 | 12/12 | 8/8 | 8/8 | 28 |
| | D0 `Predict` 零样本 | 12/12 | 8/8 | 8/8 | 28 |
| | D1 `LabeledFewShot(k=6)` | 11/11 | 8/8 | 8/8 | 27 |
| | D2 `BootstrapFewShot` | 11/11 | 8/8 | 8/8 | 27 |
| qwen2.5:1.5b | H | 7/8 | 7/8 | 7/6 | 21.5 |
| | D0 | 7/7 | 8/6 | 3/4 | 17.5 |
| | D1 | 4/4 | 5/5 | 4/4 | 13 |
| | D2 | 9/9 | 7/7 | 5/5 | 21 |

D2 在两个模型上选中的都是训练池**前 4 条**（破损退货 / 手机补货 / 已签收没收到 / 半个月没发货要投诉），全部是 bootstrapped（模型自己答对的轨迹），没有再补 labeled 示例。

### 6.3 发现

- **强模型上测不出差别**：qwen4-35b 四个版本都是 27-28/28，题目对它太简单（和第 2 周 05b"第一份 holdout 太简单"同一个问题）。下面的结论只来自 1.5B
- **DSPy 零样本 ≈ 手写 v2 不带示例**：D0 的 prompt（打印在结果文件里）就是把 Signature 的字段名、类型、描述、docstring 拼成 system，再要求按 `<label>` 标签输出，并对 Literal 枚举加了一句"必须完全等于以下之一"。内容和手写的 v2 差不多，只是格式由框架决定
- **随机示例比不放示例更差**：D1 从训练池随机取 6 条，1.5B 从 17.5 掉到 13。这正是第 2 周 04a 的结论"few-shot 是双刃剑、选不好更差"，换了框架也一样
- **Bootstrap 追平了人工挑选，但提升集中在 dev**：D2 合计 21，和手写 H 的 21.5 基本持平；dev 上 D2 更高（9 vs 7.5），边界题 holdout 上更低（5 vs 6.5）
- **BootstrapFewShot 的"挑"其实很朴素**：按训练集顺序跑，前 4 条都答对就停了（日志："Bootstrapped 4 full traces after 4 examples"）。所以选中哪些示例取决于训练集的排列顺序，而不是哪些示例最有用。真正搜索示例组合、改写说明文字的是 BootstrapFewShotWithRandomSearch、MIPROv2、GEPA，留到第 16 周
- 和第 2 周 05b 对照：手写 v2 的改进来自人读失败案例；DSPy 把"读失败案例"换成"Metric + 训练集"。好处是可重复、换模型可以重新编译；前提是要有足够的标注数据和一个可靠的 Metric

### 6.4 检查题参考答案

1. Signature：声明输入输出字段和任务说明（≈ intent.v2 模板里的说明、标签定义和输出要求）；Module：根据 Signature 生成 prompt、调用模型、解析输出（≈ render_messages + stream_chat + parse_label）；Metric：判断一次输出对不对的函数（≈ 04e runner 的 evaluator）；Optimizer：用训练集和 Metric 自动改进 Module，例如挑示例（≈ 人工从示例池里挑 EXAMPLES_GOOD）。
2. 手写版的措辞、格式、示例都是人定的；DSPy 的 prompt 由框架根据 Signature 的字段名、类型、描述自动拼出来（用 `<label>` 这类标签约束输出格式），示例由优化器从训练集里选。你改的是"程序"（Signature、Metric、训练数据），prompt 是这些东西"编译"的结果，换模型时可以重新编译。
3. 先让模型在训练集上跑，Metric 判对了的运行（输入 + 输出）留下来当示例，攒够 `max_bootstrapped_demos` 条就停。风险：只看"答对"，不看示例是否有代表性；按顺序取，选中的是前几条（本次就是前 4 条）；训练集小时容易挑到简单题。人工挑的风险：主观、不可重复，挑完不验证就可能更差（04a）。
4. 优化器会用到的数据，模型的表现会被"调"到这批数据上；只有没参与优化的数据才能说明泛化能力。如果把留出集也给优化器，留出集分数会变高，但那只说明它记住了这些题，上线后遇到新问题的表现不会同样提高（第 2 周 05b 和第 4 周 05a 的 dev / holdout 就是这个道理）。
5. 模型回答"这是退换货，不是投诉"也会被判对，优化器会把这种含糊的输出当成好示例，越优化越偏离"只输出一个标签"；多个标签都出现时也会判对。Metric 写错，优化器就会朝错的方向优化，而且分数看起来还在上升（第 2 周 04a 的 parse_label 正是为了避免这一点：只有恰好出现一个合法标签才取它）。

## 7. 第 9 周总结

- **装好的代码才是准的**：LangChain 1.0 挪走了 chains、memory，`RunnableWithMessageHistory`、`InMemoryChatMessageHistory` 都已弃用。网上 0.x 教程的写法在 1.x 里直接报错，先对照源码核实再写
- **稳定的是底层抽象**：Runnable 协议、LCEL、prompt、parser、模型适配、Retriever 接口；本周的手写代码都能包成这些接口接入（StoreRetriever、FrameworkEmbeddings），行为完全一致（03a 36/36）
- **框架改变写法，不改变模型行为**：deepseek 在 json_schema 下不守长度限制，换成 `with_structured_output` 也一样；对中文的 token 估算偏低一半；with_fallbacks 默认对所有异常都换模型。每个默认值都要验证
- **框架最实在的收益**：batch 并发、callbacks / astream_events（不改代码拿到每一步的耗时）、统一的模型接口
- **Workflow 和 Agent 各有位置**：流程固定时 LCEL 便宜约 9 倍；流程外的问题只有 Agent 能处理（05a）
- **DSPy**：把"手写 prompt + 手挑示例"换成"Signature + Metric + 优化器"，前提是有标注数据和可靠的 Metric；这次的 Bootstrap 追平了人工挑选，但提升主要在 dev 上
