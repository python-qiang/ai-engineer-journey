# 第 13 周笔记：LangGraph 状态机编排

> 运行结果和原始记录在 `devenv_temp/test_results/week13/`（不入库）。开课复审和任务拆分见大纲第 13 周的"开课复审"块。

## 0. 本周的代码结构和准备

- 工具和题目沿用第 12 周：`week12_agent_mcp/codebase_tools.py`（httpx 0.29.0 的 6 个代码库工具）、12a 的 12 道题和判分函数
- `react_graph.py`：第 4 周 run_agent 的循环用 StateGraph 手写一遍（13a），后面的任务在它上面加节点
- `00_docs_reranker.py`：准备工作，不是正式任务（见 0.1）

### 0.1 search_docs 的 rerank 换成 LLM listwise

qwen3-vl-rerank 的免费额度只剩约 6.6 万（每次新查询约 2.2K token），撑不过本周的 agent 实验。第 10 周 10c 测过 LLM listwise rerank（大模型一次看全部候选、输出排好的编号），这次按 search_docs 的实际配置（dense top-10 → 重排）在 10a 的评测集上比了两个方舟小模型（关思考）：

| | dev hit@1 | dev hit@3 | dev hit@5 | dev MRR | test hit@1 | test hit@3 | test hit@5 | test MRR |
|---|---|---|---|---|---|---|---|---|
| dense top-10，不重排 | 0.54 | 0.75 | 0.79 | 0.65 | 0.50 | 0.71 | 0.79 | 0.63 |
| qwen3-vl-rerank（用缓存，没花额度） | 0.58 | 0.79 | 0.88 | 0.70 | 0.67 | 0.83 | 0.92 | 0.75 |
| 方舟 doubao-seed-2.1-lite listwise | 0.67 | 0.88 | 0.88 | 0.77 | 0.67 | 0.92 | 0.92 | 0.76 |
| 方舟 deepseek-v4-flash listwise | 0.62 | 0.88 | 0.88 | 0.74 | 0.62 | 0.88 | 0.92 | 0.74 |
| SCNet-Max listwise（13f 补测） | 0.67 | 0.88 | 0.88 | 0.76 | 0.62 | 0.88 | 0.92 | 0.75 |

- 只重排前 10 个候选，hit@5 的上限就是 hit@10（dev 0.88、test 0.92）：三种重排都到了上限，差别只在前 3 名的顺序
- doubao-seed-2.1-lite 在 dev 和 test 上都不比专用 reranker 差；每次约 1.7K 输入 + 35 输出 token、2.2 s。56 次排序里只有 deepseek-v4-flash 漏过 1 次编号（10c 的 qwen4-max 是 24 次里 5 次）
- 本周 search_docs 都用 doubao-seed-2.1-lite（`codebase_tools.DOCS_RERANKER`，由 `react_graph.DOCS_RERANKER` 设定）。工具结果和第 12 周不完全一样，所以第 12 周的数字只作参照，本周内部的对比不受影响
- 13f 跑到一半 doubao-seed-2.1-lite 的免费额度用完、被方舟暂停。补测了 SCNet-Max（上表最后一行，每次约 1.5K token、3 s），和 doubao 相当；之后 `DOCS_RERANKER = [doubao, SCNet-Max]`：缓存里已有的排序照用 doubao 的，新查询用 SCNet-Max

讲给我听（00）参考答案：
1. 重排只改变前 10 个候选的顺序，不会引入新文档；正确证据不在前 10 里，怎么排都进不了前 5
2. 第 12 周的结论不受影响（那些数字是用 qwen3-vl-rerank 跑的）；第 13 周所有实验用同一个 reranker，彼此可以比较，和第 12 周比时要注明工具变了
3. 第一阶段的顺序本身有信息量（dense 分数高的更可能相关）；把漏掉的放到最后等于假设它们最不相关，没有依据

## 1. 13a：从 while 循环到状态图

### 1.1 手写的图

`react_graph.py` 把第 4 周 `run_agent` 的循环画成图：

```mermaid
graph TD;
	__start__ --> model;
	model -.-> __end__;
	model -.-> tools;
	tools -.-> __end__;
	tools -.-> finalize;
	tools -.-> model;
	finalize --> __end__;
```

| run_agent（第 4 周） | 手写的图 |
|---|---|
| `history` 局部变量 | State 的 `messages` 字段（reducer 是 `add_messages`） |
| `for iteration in range(...)` | `model_calls` 字段 + `tools` 之后的条件边 |
| `if not calls: return` | `model` 之后的条件边，没有 tool_calls 就到 END |
| `registry.dispatch(calls)` | `tools` 节点（按第 4 周的错误分类转成 ToolMessage） |
| 到上限后 `finalize=True` | `finalize` 节点 |

create_agent 生成的图只有 `model` 和 `tools` 两个节点；手写图多一个 `finalize`。用 ScriptedModel 回放同一串 tool call，两张图产生的消息序列完全一样（A1）。错误处理（A2）：不存在的工具、参数校验失败、BusinessError 都变成 `status=error` 的 ToolMessage 交给模型；其他异常让整次运行失败，和 create_agent 的默认行为一致（第 12 周 12a Part B）。

### 1.2 reducer

- 不加 reducer 的 `messages: list`：两个节点先后返回 `{"messages": [...]}`，最后只剩后一个节点写的内容，用户问题也丢了
- 两个并行节点写同一个没有 reducer 的字段：`InvalidUpdateError: Can receive only one value per step`。加上 `Annotated[list, operator.add]` 后两个结果合并
- LangGraph 不替你决定"后写的覆盖先写的"，因为并行节点谁先完成是不确定的，静默覆盖会让结果随机丢失

### 1.3 stream_mode

同一次运行（一次工具调用 + 一句 6 个词的回答）：

| 模式 | 事件数 | 内容 |
|---|---|---|
| values | 4 | 每一步之后的完整 State（消息数 1、2、3、4） |
| updates | 3 | 每个节点返回的增量：model、tools、model |
| messages | 13 | 模型输出的 token（逐词）+ 工具结果；每个事件带 `langgraph_node` |
| custom | 2 | 工具里 `get_stream_writer()` 发出的进度 `{"progress": 50}`、`{"progress": 100}` |

- updates 适合写日志、看每个节点做了什么；messages 适合给用户界面做打字机效果（第 1 周的 SSE）；custom 用来报告长时间工具的进度
- **坑**：工具在普通 `ThreadPoolExecutor` 里并行执行时，子线程拿不到 LangGraph 的上下文（contextvars），`get_stream_writer()` 直接报错，回调和追踪也会丢（第 14 周的可观测性会受影响）。`react_graph` 改用 `langchain_core.runnables.config.ContextThreadPoolExecutor`，它把上下文复制到子线程
- `GenericFakeChatModel` 流式输出时会丢掉 tool_calls，测 messages 模式要自己补 `_stream`

### 1.4 本周主力模型

方舟 kimi 只剩约 5 万 token，用 12a 的 12 道题给候选模型跑手写图，每个模型关思考和开思考（`reasoning_effort=low`）各一遍，t06、t11 各多跑 3 次：

| 配置 | 正确 | t06 不调用工具（4 次） | t11 正确（4 次） | 模型调用 | 工具调用 | prompt token | 输出 token | 推理 token | 秒 |
|---|---|---|---|---|---|---|---|---|---|
| 方舟 deepseek-v4-pro，关 | 12/12 | 0/4 | 4/4 | 32 | 26 | 53130 | 3803 | 0 | 154 |
| 方舟 deepseek-v4-pro，low | 12/12 | 0/4 | 4/4 | 35 | 30 | 61648 | 4752 | 904 | 162 |
| 方舟 deepseek-v4.1-flash，关 | 12/12 | 0/4 | 4/4 | 30 | 34 | 53661 | 5184 | 0 | 109 |
| 方舟 deepseek-v4.1-flash，low | 12/12 | 0/4 | 4/4 | 40 | 41 | 83362 | 6354 | 866 | 140 |
| 方舟 glm-5.4，关 | 12/12 | 0/4 | 4/4 | 31 | 24 | 45585 | 2948 | 31 | 139 |
| 方舟 glm-5.4，low | 12/12 | 0/4 | 4/4 | 31 | 24 | 45499 | 3137 | 116 | 118 |
| 方舟 doubao-seed-2.1-pro，关 | 12/12 | 0/4 | 4/4 | 36 | 28 | 71291 | 3779 | 0 | 176 |
| 方舟 doubao-seed-2.1-pro，low | 12/12 | 0/4 | 4/4 | 37 | 31 | 71680 | 4892 | 1013 | 205 |
| SCNet-Max，关 | 12/12 | 0/4 | 4/4 | 34 | 40 | 70234 | 5543 | 66 | 148 |
| SCNet-Max，开 | 12/12 | 0/4 | 4/4 | 42 | 47 | 98897 | 7964 | 1859 | 213 |
| 参照：12a create_agent / 方舟 kimi，low | 12/12 | - | - | 34 | 27 | 52075 | 4023 | 0 | 194 |

- **这批题已经到顶**：10 个配置都是 12/12，没有一个模型关思考时跳过工具（第 12 周 kimi 关思考时 t06 有 3-4/4 次跳过）。所以它只能说明"这些模型都能用"，选不出谁更好；更难的题留给 13e / 13f
- 开思考（low）在这批题上没有带来正确率提升，token 多 0-55%。方舟 glm-5.4 的 low 和关几乎一样（12 题只有 116 个推理 token），看起来 low 档在这个模型上基本不思考
- 选择：**量大的实验用 SCNet-Max（关思考）**，额度约 5960 万（每天签到会加），12a 这批题的 token 比 glm 多约 50%；**结论用方舟 glm-5.4（关思考）交叉验证**，它在这批题上 token 最少（45.6K）。SCNet 没有自动停止，每次实验前 `ensure_quota` 都查余额（要 `SCNET_TOKEN` 这个浏览器 Cookie 有效）
- 方舟的扣量比 usage 合计多：deepseek-v4.1-flash 的余额少了约 34 万，usage 合计约 21 万（余额接口有小时级延迟，第 12 周 §9 已记）。doubao-seed-2.1-lite 因为当 reranker 用掉约 24 万，剩约 26 万（约 150 次新查询），不够时换 deepseek-v4-flash（0.1 节里效果接近，剩约 41 万）

### 1.5 判分的漏洞

第一次汇总时 deepseek-v4-pro、SCNet-Max 都是 11/12，t11 有 0/4、2/4。逐条看回答，全是对的（"httpx 没有内置熔断器"），只是说法不在 12a 的拒答短语表里（表里只有"不存在""没有找到"这类）。补上"没有内置""未内置""不提供""没有。"等之后全部判对。同一个表重判第 12 周的记录，12a 的 run_agent t11 从 1/4 变成 2/4、方舟 kimi 开思考从 3/4 变成 4/4，week12 notes §1.2 已改。

关键词判分会两头出错：第 12 周发现它会把凭记忆答的判对（所以加了"必须调用过工具"），这次是把说法不同的正确答案判错。每次汇总后都要抽看判错的回答。第 16 周的评估会用 LLM 当裁判（LLM-as-Judge），但裁判本身也要校验（第 8 周 RAG Triad 的教训）。

### 1.6 讲给我听（13a）参考答案

1. `messages` 字段带 reducer `add_messages`：节点返回的列表会追加到原列表（id 相同则替换）。`model_calls` 没有 reducer，节点返回的值直接覆盖旧值，所以要自己 `+1`
2. for 循环 → `tools` 之后的条件边（`model_calls < max` 回到 `model`）；`if not calls: return` → `model` 之后的条件边到 END；finalize → 到上限时走 `finalize` 节点再到 END
3. 并行节点的完成顺序不确定，"后写的覆盖先写的"等于随机丢掉一个结果；报错逼你显式声明怎么合并
4. updates 给开发者看（日志、调试每个节点的输出）；messages 给用户界面（逐 token 显示）；custom 让节点或工具在执行中途主动报告进度，不用等它返回
5. 先看正确率，但正确率到顶时要看：跳过工具的比例（是否编造）、token 和延迟、剩余额度、平台是否会自动停止、在更难的题上是否还能保持。只看正确率会在题目太简单时得出"都一样"的假结论

## 2. 13b：分支与并行

### 2.1 路由的两种写法（不花 token）

| 写法 | 能跑 | 画出来的边 |
|---|---|---|
| 条件边，路由函数是 lambda | 是 | 只有 `classify → END` |
| 条件边 + `path_map=["docs", "code"]` | 是 | `classify → docs / code` |
| 节点返回 `Command`，返回类型写 `Command[Literal["docs", "code"]]` | 是 | `classify → docs / code` |
| 节点返回 `Command`，不写返回类型 | 是 | 只有 `classify → END` |

运行都没问题，差别在 LangGraph 能不能提前知道"这个节点可能去哪"。看不出来时画图是错的，13c 的静态断点、第 14 周的追踪界面也只能按画出来的图显示。选择上：路由只看状态时用条件边（节点和路由分开，好测试）；节点做完事情顺便决定去向时用 Command（13b 的分类节点、升级逻辑）。

### 2.2 Send 和节点级策略（不花 token）

- **Send**：规划节点产生 3 个子查询，路由函数返回 3 个 `Send("lookup", {"query": ...})`，3 路并行 1.0 s，串行 3.0 s。每一路只收到 `{"query"}`，不是整个 State；结果写进带 `operator.add` 的字段合并
- **RetryPolicy**：
  - 临时故障（TransientError）两次后第三次成功，`max_attempts=3` 刚好够
  - **默认的 `retry_on` 会重试 BusinessError**（节点跑了 3 次）。默认规则只对 ValueError、TypeError、RuntimeError、OSError 等内置异常不重试，其他异常（包括自定义的业务异常、openai SDK 的 4xx 异常）都重试。改成 `retry_on=TransientError` 后只跑 1 次。和第 4 周 ToolRegistry 的分类一致：业务失败不重试
  - 重试的单位是整个节点。一个节点里"先调模型、再调工具"，工具失败时模型也会被重新调用，所以贵的步骤和可能失败的步骤要放在不同节点
- **重试用完之后**：在节点里捕获异常、写进 State 的 `error` 字段，用条件边转到降级节点，返回"降级回答"，不让异常终止整张图
- **TimeoutPolicy**：async 节点里 `asyncio.sleep(3)`，`run_timeout=1` 时 1.0 s 抛 `NodeTimeoutError`；挂在同步节点上，`compile()` 直接报错"Node timeouts are only supported for async nodes"（源码 docstring 说同步代码不能安全地在进程内取消）。要超时控制的节点（调外部 API）写成 async
- **CachePolicy**：同样的输入第二次直接返回缓存，节点只跑一次；输入变了才重新计算。要 `compile(cache=InMemoryCache())`

### 2.3 Router 工作流 vs Agent

第 9 周 05a 的结论是"写死的流程在流程内省 token，流程外 0/2"。这次用状态图把两者接起来：

```
classify(结构化输出: kind / symbol / search_query)
  ├─ callers / impact → code_lookup(find_symbol → get_callers 或 get_impact) → answer
  ├─ docs             → docs_lookup(search_docs)                               → answer
  ├─ general          → answer(不查工具)
  └─ other            → agent(13a 的 ReAct 图)
```

固定流程里的工具由代码直接调用，模型只负责分类和最后组织答案。12 道题，两个模型都关思考，Agent 的数字来自 13a：

| 模型 | 设计 | 正确 | 分类符合预期 | 升级到 Agent | 模型调用 | 工具调用 | prompt token | 输出 token | 秒 |
|---|---|---|---|---|---|---|---|---|---|
| SCNet-Max | Router | 11/12 | 11/12 | - | 26 | 18 | 22638 | 3677 | 118 |
| SCNet-Max | Router + 升级 | 12/12 | 12/12 | 2 | 33 | 25 | 39231 | 3897 | 138 |
| SCNet-Max | Agent | 12/12 | - | - | 34 | 40 | 70234 | 5543 | 148 |
| 方舟 glm-5.4 | Router | 11/12 | 11/12 | - | 28 | 21 | 25081 | 2231 | 98 |
| 方舟 glm-5.4 | Router + 升级 | 12/12 | 12/12 | 1 | 31 | 22 | 29070 | 2298 | 115 |
| 方舟 glm-5.4 | Agent | 12/12 | - | - | 31 | 24 | 45585 | 2948 | 139 |

- **Router 省 token**：prompt token 是 Agent 的 32%（SCNet）、55%（glm），延迟少 20-30%。省在两处：固定流程不需要模型决定调哪个工具（不用来回多轮），回答时只带这一题的查询结果
- **错误都出在分类**：SCNet 把 t07（文档 + 源码）分成 docs，glm 把 t03（读源码里的动态调用）分成 impact。固定流程拿不到需要的信息，两次回答都如实说"工具结果里没有，无法确定"，没有编造
- **Router + 升级**：回答节点在"结果不够回答问题"时只输出 `INSUFFICIENT`，用 `Command(goto="agent")` 交给 Agent。这一轮两个模型都 12/12，但这一轮分类恰好都对了（同一道题两次分类结果不同），所以 12/12 不能算升级的功劳，单独看 2.4 的强制分错实验
- **升级的代价**：升级的 3 次里，2 次（SCNet 的 t10、t11）和 1 次（glm 的 t11）都是资料里本来就没有答案的题。模型把"资料里没有答案"也当成"结果不够"，交给 Agent 后 Agent 查了一遍还是"没有"，多花了 token。区分"信息不够"和"答案就是没有"要写进规则，第 15 周的 verification 再细化

### 2.4 分类错了之后

**强制分错**（把 t03 固定分到 impact、t07 固定分到 docs）：

| 模型 | 题 | 不升级 | 升级 | 升级后的 prompt token |
|---|---|---|---|---|
| SCNet-Max | t03 | 错（"无法确认"） | 对 | 5103 |
| SCNet-Max | t07 | 错（只答了文档部分） | 对 | 16883 |
| glm-5.4 | t03 | 错 | 对 | 2855 |
| glm-5.4 | t07 | 错 | 对 | 8863 |

4 次全被救回，固定流程失败时的"如实说不知道"是升级能工作的前提：如果回答节点编一个答案，升级就不会触发。

**分类稳定性**（12 题，每题 5 次）：

| 模型 | 温度 | 出现不同分类的题 | 分类符合预期 |
|---|---|---|---|
| SCNet-Max | 默认 | 1/12（t07：4 次 other、1 次 docs） | 59/60 |
| SCNet-Max | 0 | 0/12 | 60/60 |
| glm-5.4 | 默认 | 0/12 | 60/60 |
| glm-5.4 | 0 | 0/12 | 60/60 |

分错是低频事件（这几组里 SCNet 的 t07 合计 7 次分错 2 次，glm 的 t03 合计 7 次分错 1 次），样本小，只能说明"会发生、而且集中在边界题上"。分类器用 temperature=0 更稳；就算分类稳定，也要有升级这条退路。

### 2.5 讲给我听（13b）参考答案

1. 路由只依赖状态、想单独测试路由逻辑时用条件边；节点做完工作顺便决定下一步（还要更新状态）时用 Command。Command 不写 `Command[Literal[...]]`（条件边不写 path_map）图照样能跑，但 LangGraph 不知道它能去哪，画出来的图是错的
2. Send 的设计就是"一路一个子任务"，每一路只需要自己的输入，传整个 State 既浪费也会让分支互相依赖。多路同时写回同一个字段，没有 reducer 就是 13a 里那个 `InvalidUpdateError`
3. 默认 `retry_on` 只排除了一批 Python 内置异常，自定义异常默认被当成可重试。业务失败重试多少次结果都一样，还可能放大副作用。"先调模型再调工具"的节点重试时会把模型调用也重做一遍，花钱而且结果可能不同，所以要拆成两个节点
4. 省在不用让模型逐步决定调哪个工具、每轮也不用带着越来越长的历史。分类表覆盖不到的题（要同时查两种资料、要读源码细节）必须交给 Agent。分类错了，固定流程拿不到需要的信息：好的情况是如实说"无法确定"，可以用升级救回来；坏的情况是编一个答案，升级也救不了
5. 放在执行有副作用的步骤之前（第 12 周 12d 的写文件、发报告），只读的查询不用确认。分类之后、固定流程之前也可以加，但那是在确认"路由对不对"，频率高、收益小。实现上用 13c 的 `interrupt()`

## 3. 13c：Checkpoint 与人工介入

装了 `langgraph-checkpoint-sqlite==3.1.3`。`react_graph.build_react_graph(approve_tools=...)` 在 model 和 tools 之间加一个 `review` 节点：一轮里有需要审批的工具调用时 `interrupt()`，调用方用 `Command(resume=[决定, ...])` 继续。

### 3.1 审批（ScriptedModel，不花 token）

| 情况 | 结果 |
|---|---|
| approve | 照原参数执行 |
| edit（人把标题改成带日期） | 按新参数执行；AIMessage 里的 tool_calls 也换成新参数（同 id 替换），历史记录和实际执行一致 |
| reject（"标题加上日期"） | 不执行，补一条 `rejected_by_reviewer` 的 ToolMessage；模型改了标题再调用，第二次中断后批准 |
| 一轮里 `lookup` + `save_report` | 只审 `save_report`；拒绝后 `lookup` 照常执行 |
| `interrupt()` 之前有一行"副作用" | 执行了 2 次（暂停前一次、恢复时节点从头再跑一次），之后的代码 1 次 |
| 没有 checkpointer | `interrupt` 不报错，结果里也有 `__interrupt__`；但 `Command(resume=...)` 直接 `RuntimeError: Cannot use Command(resume=...) without checkpointer` |

- 第 4 条说明"为什么审批放在单独的节点"：审批节点里只做"问人"，工具在下一个节点执行，恢复时重跑审批节点不会重复执行工具
- 第 5 条是最容易踩的坑：如果 `interrupt()` 前面是"发一封审批通知"，每次恢复都会再发一封。副作用要放在 `interrupt()` 之后，或单独一个节点
- 第 6 条：没有 checkpointer 时暂停看起来正常，到恢复时才失败。上线前要测完整的"暂停 → 恢复"，不能只看到 `__interrupt__` 就以为好了

和第 12 周 12d 的 `HumanInTheLoopMiddleware` 对照：它的中断内容多了 `description` 和 `review_configs.allowed_decisions`（approve / edit / reject / respond），恢复格式是 `{"decisions": [...]}`，拒绝时工具结果写"User rejected the tool call for `save_report` with reason: ..."；图上多了一个 `HumanInTheLoopMiddleware.after_model` 节点，和自己写的 `review` 位置相同。

### 3.2 跨进程恢复和状态历史（不花 token）

- **跨进程**：子进程 1 跑到中断就退出；子进程 2 用同一个 SQLite 文件和 `thread_id`，`get_state` 显示 `next=['review']`、2 条消息，批准后跑完。**子进程 2 只调用了 1 次模型**（写最终回答），第一次的 tool call 来自检查点，没有重做。检查点文件里 6 条
- **检查点在什么时候存**：一次"模型 → 工具 → 模型"的运行有 6 个检查点（输入、每个节点之后各一个），每个都带 `next`（下一步要跑的节点）
- **时间回溯**：回到 step 1（模型刚提出 `lookup(name='send')`，`next=['review']`），`update_state(..., as_node="model")` 改成 `lookup(name='request')`，从那个 config 继续，得到"request was found"。线程的最新状态变成分叉后的结果，检查点从 6 条变成 10 条；原来那条分支用旧检查点的 config 仍能读到"send was found"。用法：调试时"回到出错的前一步，改一下输入再跑"，不用从头重跑、不用重复花前面几步的钱

### 3.3 真实模型：变更影响报告 + 审批 + SQLite

任务：修改 `BaseClient._merge_url` 两跳以内影响哪些方法，写成报告用 `save_report` 保存。每次中断后关掉连接、丢掉图对象，从 SQLite 文件重新打开再恢复（模拟"审批人第二天才处理"）。两种审批：先拒绝（"标题里加上日期"）再批准；审批人直接改标题。

| 模型 | 审批 | 保存的标题带日期 | 报告里的影响范围 | 工具调用 | 模型调用 | prompt token | 输出 token |
|---|---|---|---|---|---|---|---|
| SCNet-Max | 拒绝 → 批准 | 是 | 3/3 | 6 | 5 | 12959 | 1612 |
| SCNet-Max | edit | 是 | 3/3 | 5 | 4 | 8977 | 1003 |
| 方舟 glm-5.4 | 拒绝 → 批准 | 是 | 3/3 | 4 | 5 | 7625 | 786 |
| 方舟 glm-5.4 | edit | 是 | 3/3 | 3 | 4 | 5711 | 660 |

- 4 个场景都保存了带日期的报告，确认影响范围（`build_request` → `Client` / `AsyncClient` 的 `request`、`stream`）都在报告里。被拒绝后两个模型都只改了标题、立刻重试，没有重做分析
- edit 比拒绝少一次模型调用（token 少 24-32%）：审批人能直接改的就改，拒绝要让模型再生成一遍完整的报告参数
- **意外收获**：SCNet 第一次运行在模型节点遇到 `Connection error`，整个进程退出。重跑时 `run_scenario` 发现 SQLite 里有没跑完的线程（`next=['model']`），用 `invoke(None)` 接着跑完，之前的工具调用没有重做。这就是 checkpoint 在生产里最常见的用途：长任务中途失败后从断点继续。13b 的 `RetryPolicy` 处理"马上重试就能好"的故障，checkpoint 处理"进程已经挂了"的故障，两者互补
- `save_report` 用标题做文件名时去掉了中文（`BaseClient-_merge_url-2026-12-10.md`），4 次运行的报告实际都写进了同一个文件、互相覆盖了（判分是在每次运行结束时立刻读的文件，不受影响）。真实产品里文件名要带唯一编号，覆盖已有文件本身也该算高风险操作

### 3.4 讲给我听（13c）参考答案

1. 暂停意味着"这次 invoke 已经返回"，状态必须存在某处，下一次 invoke 才能找回来；checkpointer 负责存，thread_id 指定是哪一次对话。恢复时从最后一个检查点的 `next` 接着跑，被中断的那个节点**从头重新执行**，`interrupt()` 这次返回 resume 的值
2. 2 次。会发出两封通知邮件（每恢复一次多一封）。把通知放在 `interrupt()` 之后、或者放到审批节点之前的一个单独节点里（那个节点已经完成、有检查点，恢复时不会重跑）
3. OpenAI 协议要求 assistant 的每个 tool_call 后面都有对应 `tool_call_id` 的 tool 消息。不补的话，有的平台返回 400，有的平台（第 4 周发现百炼不校验）照样返回，但模型不知道那个调用怎么样了，可能再调一次或者以为成功了。补一条"被拒绝 + 理由"，模型才能按理由修改
4. 1 次（写最终回答）。检查点存了整个 State（消息历史，包括模型提出的 tool call）和下一步要跑的节点；没存的是进程里的对象（模型客户端、工具、数据库连接、`saved_reports` 这种全局变量），这些要在新进程里重新创建
5. 还在，从旧检查点的 config 仍能读到。线程的"最新状态"指向分叉，原分支没有被覆盖。场景：调试（回到出错前一步改输入重跑）；人工纠错（审批时发现两步前的参数就错了，回到那一步改）；A/B 对比（同一个中间状态，试两种后续做法）

## 4. 13d：状态、记忆与上下文

### 4.1 三种"记忆"在 LangGraph 里的位置（不花 token）

| | 存在哪 | 范围 | 本任务里的用法 |
|---|---|---|---|
| State + checkpointer | 检查点 | 一个 thread（一次对话） | 每轮只传新的用户消息，历史由检查点带着 |
| Store | `InMemoryStore`（生产用 Postgres 等） | 跨 thread，按 namespace 分 | 两个 thread 读到同一份用户偏好，但各自的 messages 互不影响；archive 策略把旧轮次原文存在 `("archive", thread_id)` 下 |
| 上下文窗口 | 每次调用时现拼 | 一次模型调用 | `compact` 节点决定 State 里留什么，`model` 节点再加上 system prompt 和摘要 |

- 删消息用 `RemoveMessage(id=...)`，由 `add_messages` 执行；`RemoveMessage(id=REMOVE_ALL_MESSAGES)` 清空
- 只在用户消息处切：切掉的部分从一条 HumanMessage 开始，留下的 assistant tool_calls 都有对应的 tool 结果（第 4 周的协议）

### 4.2 长对话：四种策略

一段 10 轮对话：第 1 轮用户说了自己项目的约束（服务叫 Orion、总超时不超过 3 秒、连接失败最多重试 2 次），1-6 轮查 httpx，7-10 轮只问前面出现过的内容：

- R1：按用户一开始说的要求写创建 Client 的代码（要有 3、`retries=2`、`HTTPTransport`）
- R2：第 1 轮查到的 `Client.send` 行号（879）
- R3：第 4 轮查到的受影响方法名单（`Timeout.__init__` 两跳内的 4 个同步 Client 方法）
- R4：服务名和超时要求

策略：`full` 不压缩；`window` 只留最近 2 轮；`summary` 把更早的轮次用第 2 周 03b 的结构化摘要模板（`chat/summary_compaction.v1`）合并，摘要放进 system prompt；`archive` 把更早的轮次原文存进 Store，从 State 删掉，模型用 `recall` 工具（BM25）查。历史超过 1500 token 就压缩（第一次试跑用 6000，回忆题之前一次都没触发）。SCNet-Max 每种跑 3 次，方舟 deepseek-v4-flash 跑 1 次（deepseek-v4-pro 额度不够了），都关思考。

| 模型 | 策略 | R1 约束写代码 | R2 行号 | R3 名单 | R4 项目和超时 | 全部轮次 prompt token（每次会话平均） | 压缩花的 token |
|---|---|---|---|---|---|---|---|
| SCNet-Max | full | 3/3 | 3/3 | 3/3 | 3/3 | 73854 | 0 |
| SCNet-Max | window | 0/3 | 3/3（都是重新查的） | 0/3 | 0/3 | 41595 | 0 |
| SCNet-Max | summary | 3/3 | 3/3 | 2/3 | 3/3 | 65112 | 14008 |
| SCNet-Max | archive | 3/3 | 3/3 | 3/3 | 3/3 | 74744 | 0 |
| deepseek-v4-flash | full | 1/1 | 1/1 | 1/1 | 1/1 | 64144 | 0 |
| deepseek-v4-flash | window | 0/1 | 1/1（重新查的） | 0/1 | 0/1 | 50823 | 0 |
| deepseek-v4-flash | summary | 1/1 | 1/1 | 0/1 | 1/1 | 67129 | 11695 |
| deepseek-v4-flash | archive | 1/1 | 1/1 | 1/1 | 1/1 | 62663 | 0 |

- **window**：用户自己说的事一旦被切掉就彻底没了，模型回答"对话里没有出现过这些信息"（R4），R1 写出来的代码里超时是占位符。工具查过的结果可以重新查（R2 每次都是重新调用 `find_symbol` 答对的），但用户的话没法重查
- **summary**：用户约束（R1、R4）全部保住，摘要的"用户信息"一节正好管这个。**丢的是精确名单**：R3 在 4 次里错了 2 次，摘要只写了"受影响 4 个方法"，没写名字。SCNet 有一次先凭摘要列了名字，下一轮自己说"凭摘要列的方法名是错的"再重新查；deepseek 那次重新查了，但查成了 `Client.send` 的影响范围。和第 2 周 03b 模板里"保留精确信息"的规则对不上：模型按 600 字的上限压缩时，名单是最先被压掉的。另外压缩本身每次会话花 1.1-1.9 万 token
- **archive**：4 题全对，需要旧内容时模型调用 `recall`（16 道回忆题里 10 次），R2 这种还在最近两轮摘要里的才直接答。这批数据支持小记 891264 的说法："摘要压缩丢精确细节，硬切窗口 + 外部记忆能保住"。代价是：回忆要多一次工具调用，`recall` 一次返回两轮原文（最多 8000 字符），State 的峰值反而比 full 高（SCNet 1.07 万 vs 0.70 万 token）
- **token 差别不能下结论**：这段对话很短，完整历史只有约 7K token，而每次调用的固定开销（system prompt + 7 个工具的 schema）约 2.5K。full 和 archive 的 token 几乎一样，summary 加上压缩成本也差不多。压缩省钱要在历史远大于固定开销时才体现，这次没测
- 样本：SCNet 每种 3 次、deepseek 1 次，R3 的"4 次错 2 次"只能说明摘要会丢名单，比例不可靠

结论只适用于这个规模：要记住用户约束时，window 不能用；要记住精确结果（名单、行号、数字）时，摘要不可靠，用"原文归档 + 检索"更稳。第 15 周的 Agent Runtime 默认用 archive，摘要只作为放进 prompt 的"导航"（告诉模型归档里有什么），不当成事实来源。

### 4.3 讲给我听（13d）参考答案

1. State（经 checkpointer 保存）是一个 thread 的全部工作数据，包括完整消息历史；Store 是跨 thread 的长期记忆（用户偏好、归档），按 namespace 存取；上下文窗口是某一次模型调用实际收到的消息，由压缩节点和 model 节点决定，可能只是 State 的一部分加上摘要。跨 thread 的只有 Store
2. assistant 的 tool_calls 和对应的 tool 消息必须成对出现；切在中间，留下的 tool 消息找不到对应的调用（或调用没有结果），有的平台直接 400，有的不报错但模型会误解（第 4 周、第 12 周 §9）。从用户消息处切，一轮里的调用和结果总是一起留下或一起删掉
3. 摘要丢精确细节（这次是名单），而且每次压缩都要额外调一次模型；硬切 + 归档不丢原文，但回忆时要多一次工具调用、检索结果会占上下文，并且依赖模型"想起来去查"、依赖检索查得准
4. 不算"记住了"，只能说"答对了"。重新查说明信息已经不在上下文里（window 的 R2），而且多花钱；更麻烦的是用户说过的话没法重新查。单独统计是为了把"记忆是否保住"和"最终答案对不对"分开看，否则 window 的 R2 3/3 会让人以为它没丢东西
5. archive。依据：R3（精确名单）summary 4 次错 2 次、archive 4 次全对；R1/R4（用户约束）window 全错。token 在这个规模上没有区别，所以不用它做依据

## 5. 13e：子图与 Plan-and-Execute

### 5.1 更难的题：`hard_tasks.py`

12a 的 12 道题在 13a 的所有配置上都到顶了。13e / 13f 改用 8 道多步变更影响题，标准答案从调用图实时算出：

| id | 类型 | 要做什么 |
|---|---|---|
| h01 | 三跳影响 | `_redirect_url` 三跳以内，同步 + 异步 |
| h02 | 两处改动合并 | `_merge_headers` 和 `_build_redirect_request` 的影响去重合并 |
| h03 | 调用链 | `Client.get` → … → `_send_single_request` 按顺序列出（判分检查顺序） |
| h04 | 确认 vs 推测 | `_send_handling_auth` 只算确认的、加上推测的又多出哪些 |
| h05 | 代码 + 文档 | `create_ssl_context` 的影响 + 文档里 `verify` 能传什么 |
| h06 | 动态调用 | `_send_single_request` 里哪些调用是推测的、为什么 |
| h07 | 推测边里的误报 | `URL.join` 的推测调用者里哪个是真的（其余是 `str.join` / `bytes.join`） |
| h08 | 代码 + 文档 | `HTTPTransport.__init__` 的影响 + 文档里怎么开重试 |

### 5.2 子图（不花 token）

- **子图直接当节点**（`add_node("agent", react_graph)`）：父子 State 都有 `messages`，子图的 4 条消息直接并进父图；子图自己才有的 `model_calls` 字段不会出现在父图的结果里
- **在节点里调用子图**：父图是 `{question, result}`，节点函数把问题包成 HumanMessage 交给子图、再把最后一条回答取出来。Plan-and-Execute 的执行器就是这样接的
- **子图里的 `interrupt()`**：子图编译时不带 checkpointer，父图带；暂停冒泡到父图，用父图的 thread_id 恢复
- **stream**：默认只看到父图的 `agent` 一个事件；`subgraphs=True` 才能看到子图内部的 `model → tools → model`，每个事件带命名空间 `agent:<task id>`。第 14 周做追踪时要开这个

### 5.3 ReAct vs Plan-and-Execute

P&E 的结构：`plan`（结构化输出 2-6 步，只给工具名和用途、不绑定工具）→ `execute`（13a 的 ReAct 图当子图，每步最多 5 次模型调用，输入是"总任务 + 之前步骤的结果 + 当前步骤"）→ `replan`（够了就汇总，不够就给剩下的步骤，最多 6 步）→ `synthesize`。token 用回调统计，包含子图里的调用。

| 模型 | 设计 | 正确 | 模型调用 | 工具调用 | prompt token | 输出 token | 秒 | 平均步数 / 重新规划 |
|---|---|---|---|---|---|---|---|---|
| SCNet-Max（2 次） | ReAct | 16/16 | 59 | 60 | 105892 | 10203 | 258 | - |
| SCNet-Max（2 次） | P&E | 16/16 | 184 | 83 | 294619 | 41618 | 800 | 3.0 / 2.9 |
| 百炼 deepseek-v4.1-flash-1017 | ReAct | 8/8 | 30 | 40 | 61140 | 6048 | 98 | - |
| 百炼 deepseek-v4.1-flash-1017 | P&E | 8/8 | 99 | 41 | 168262 | 22754 | 283 | 3.4 / 3.2 |

- 又是全对。逐条看了回答（h04 列出了多出的 `Auth.sync_auth_flow` / `async_auth_flow`，h07 把 26 条推测边逐个归为 `str.join` / `bytes.join` 误报，h03 按顺序给出 6 个方法和行号），内容确实正确，不是判分太松。原因是工具强：`get_impact` 一次算完多跳，`get_callers` 自带 confirmed / inferred 标注，模型只要选对工具
- P&E 的 prompt token 是 ReAct 的 2.8 倍，耗时约 3 倍。多出来的是规划、每步之后的重新规划、汇总，以及每一步执行器都要带着之前步骤的结果。ReAct 中位数每题 4 次模型调用，P&E 11 次
- 判分只看关键词，数量写错不扣分：SCNet 有一次写"第 1 跳 4 个"但只列了 3 个

### 5.4 工具变弱时：去掉 `get_impact`

没有 `get_impact`，模型要用 `get_callers` 一跳一跳往上找。5 道影响范围题，SCNet-Max 各跑 2 次：

| 设计 | 正确 | 模型调用 | 工具调用 | prompt token | 秒 |
|---|---|---|---|---|---|
| ReAct，有 get_impact | 10/10 | 32 | 28 | 52268 | 150 |
| P&E，有 get_impact | 10/10 | 113 | 46 | 164417 | 470 |
| ReAct，没有 get_impact | 10/10 | 33 | 31 | 54454 | 184 |
| P&E，没有 get_impact | 8/10 | 161 | 86 | 312210 | 741 |

- **ReAct 几乎不受影响**：它在一轮里把多个 `get_callers` 并行发出，token 只多 4%
- **P&E 错了 2 次，都是计划本身错了**：
  - h04：计划写成"用 get_callees 展开被调用者"，方向反了（影响范围要往上找调用者）。执行器照着做，结论把 `_send_handling_redirects` 这些被调用的函数当成了"受影响"
  - h02：计划只有"查两个函数的直接调用方"这一跳，第二跳只补全了一边。答案漏了 `_send_handling_auth`
  - 两次 replanner 都判断"信息已经够了"，没有补救。执行器每步只看到自己那一步，看不出整个计划的方向错了
- 和"规划能帮助多步任务"的直觉相反：在这批题上，规划多了一个出错的环节（拆错步骤），而 ReAct 每一步都看着完整的工具结果决定下一步，反而更稳

### 5.5 结论（只适用于这批题和这两个模型）

- 北极星的影响分析用 **ReAct + 强工具**：正确率不比 P&E 差，token 是 P&E 的 1/3 到 1/6
- 让"多跳"变简单的是工具（`get_impact`），不是规划。与其加规划层，不如把常用的多步分析做成一个工具
- P&E 可能有用的场景这次没测到：步骤之间相互独立、可以并行（LLMCompiler），或者计划需要人先审批（13c 的 interrupt 放在 plan 之后）

### 5.6 讲给我听（13e）参考答案

1. 父子 State 有同名字段、子图的输入输出就是这些字段时，直接当节点；结构不同、要转换（比如只把问题传进去、只取最后的回答）时在节点里调用。父图的 State 结构里没有 `model_calls`，LangGraph 只把父图声明过的字段写回来
2. 多了一次规划、每步之后一次重新规划、最后一次汇总（这批题平均 3 步，约多 7 次）。可能省的地方是每一步的执行器只带当前步骤和前面的结果摘要，上下文比 ReAct 越来越长的历史短；但这批题 ReAct 的历史本来就不长，没省下来
3. 规划器只负责拆步骤，绑定工具会让它直接开始调用、变成另一个 ReAct。计划漏步骤时由 replanner 补，但 5.4 的两次错误 replanner 都没发现，因为它看到的步骤结果本身都"成功了"，看不出方向错
4. 类似 13d 的摘要压缩：后面的步骤只看到前面步骤的文字结论，看不到原始工具结果。h02 漏第二跳就有这个原因，执行器只看到"第一跳的结论"，不知道还要继续往上
5. ReAct。依据：5.3 两种设计都全对，P&E 的 token 是 2.8 倍；5.4 工具变弱时 ReAct 仍 10/10，P&E 8/10、token 5.7 倍

## 6. 13f：Multi-Agent A/B/C

### 6.1 三种方案

- **A Single Agent**：13e 的 ReAct（同题、同模型、同工具、同 system prompt，直接用 13e 的记录）
- **B Orchestrator + Research Agent**：协调者只有一个 `research(instruction)` 工具，工具里跑一个完整的 ReAct 研究员（有全部代码库工具）。协调者看不到研究员调了哪些工具，只看到研究员的文字报告
- **C = B + Verifier Agent**：协调者写出草稿后，校验员（有全部代码库工具）逐条核对，最后一行写 `VERDICT: OK / PROBLEMS`；有问题就把意见交回协调者改一次，最多改一次

按小记 94179460 的分类，B、C 都是 Supervisor（Orchestrator-Worker），C 多了一个 Generator-Verifier；13b 的 Router 工作流是 Router。

新增一个**证据检查**：回答里反引号中的 httpx 符号（`httpx.` 开头、`Client.xxx` 这种"类.方法"、`_private` 名字）在调用图里存不存在。第一版把 `time.perf_counter`、模块名、文件名、`self._mounts` 这类属性、`ClientState.CLOSED` 这类枚举值都算成了"不存在"，改了三次规则才可信；它只能查出"编出不存在的名字"，查不出"名字存在但关系说错了"。

### 6.2 结果

hard_tasks 8 道题（SCNet-Max 每种跑 2 次）；去掉 `get_impact` 的 5 道影响题（SCNet-Max 每种跑 2 次）；百炼 deepseek-v4.1-flash-1017 只跑了 h02、h04（C 每题约 12 万 token，额度只够这两道）：

| 模型 / 工具 | 方案 | 正确 | 回答里有不存在的符号 | 校验员退回（其中初稿已对） | 模型调用 | prompt token | 平均秒 |
|---|---|---|---|---|---|---|---|
| SCNet，全部工具 | A | 16/16 | 0/16 | - | 59 | 105892 | 16 |
| SCNet，全部工具 | B | 15/16 | 2/16 | - | 218 | 617353 | 54 |
| SCNet，全部工具 | C | 16/16 | 0/16 | 12（10） | 537 | 1825269 | 194 |
| SCNet，无 get_impact | A | 10/10 | 0/10 | - | 33 | 54454 | 18 |
| SCNet，无 get_impact | B | 9/10 | 0/10 | - | 143 | 357182 | 50 |
| SCNet，无 get_impact | C | 10/10 | 1/10 | 7（5） | 391 | 1350501 | 150 |
| deepseek，h02 + h04 | A | 2/2 | 0/2 | - | 7 | 10877 | 9 |
| deepseek，h02 + h04 | B | 2/2 | 0/2 | - | 21 | 54869 | 23 |
| deepseek，h02 + h04 | C | 2/2 | 0/2 | 2（2） | 68 | 184004 | 120 |

- **A 最准、最省**。B 的 prompt token 是 A 的 5.8 倍（无 get_impact 时 6.6 倍），C 是 17 倍（25 倍）；延迟 B 约 3 倍，C 约 8-12 倍
- **B 的错误来自"转述"**：B 错了 2 次（h04 两次都漏了推测多出来的 `async_auth_flow`），还有 2 次写出了 httpx 里不存在的名字（`Client._build_request`、`URL.__truediv__`，源码里都 grep 不到）。研究员的工具结果是对的，协调者只看到研究员的文字报告，再转述一遍时把名字写错、把一部分结果丢了。这就是 Cognition "Don't Build Multi-Agents" 说的上下文交接损失（文章是教练所知，未在本机核实原文；这里有自己的数据）
- **C 的校验员能抓错，但大多数退回是"多余的"**：退回 19 次（两种工具合计），其中 4 次初稿确实错了，全部改对；15 次初稿按关键词判分已经对了。抽看 3 条"初稿已对"的退回：1 条是真错误（草稿把 `_build_redirect_request` 的位置写成 `:481`，实际定义在 475 行，481 是它内部调用 `_redirect_url` 的那一行），关键词判分看不出来；2 条是表述和范围的意见（"没有验证子类是否重写""叙述里虚构了研究员 A / B"）。所以退回里有真价值，但为此每题多花约 10 万 token
- C 在无 get_impact 时也出现了 1 次不存在的符号（`_redirect_url_async`）：校验员没有覆盖到这个名字
- 13e 的 24 + 10 条记录（ReAct 和 P&E）里没有一条出现不存在的符号
- 环境问题：并发的研究员让 SCNet 返回 429"Request Rate Reaches Maximum Limit"，`react_graph` 的重试改成了"连接错误和请求频率限流才重试"（`framework.lc.is_transient_model_error`）。另外，方舟免费额度用完时也返回 429（消息里有 usage limit / paused），这种重试没用，规则里按消息文字排除；**SCNet 免费额度用完后会怎样没有验证过**（它不自动停止，文档说超出部分从现金余额扣，余额是 0 时返回什么不知道），排除规则不是针对它写的；方舟 doubao-seed-2.1-lite 的免费额度用完、模型被安心体验模式暂停，`search_docs` 改成"有缓存的排序用 doubao，新查询用 SCNet-Max"（0.1 节里补测了 SCNet-Max：dev MRR 0.76、test 0.75，和 doubao 相当）

### 6.3 产品架构结论

**北极星产品采用 Single Agent（ReAct）+ 强工具**，不用多 Agent。依据（只针对这批变更影响题和这两个模型）：

1. 正确率：A 在两种工具配置下都是全对，B 有错，C 和 A 打平
2. 证据：A 没有一次编出不存在的符号；B 有 2 次，原因是多一层转述
3. 成本：B 约 6 倍、C 约 17-25 倍 token，C 的延迟约 10 倍
4. 校验的价值可以用更便宜的方式拿到：C 抓到的真错误是"名字不存在""行号对不上"这类，可以用确定性检查（符号在调用图里是否存在、引用的行号是否落在 `find_symbol` 返回的范围内）在回答之后自动跑一遍，几乎不花 token。第 15 周的 verification 按这个思路做

多 Agent 可能值得的场景这次没有覆盖：子任务彼此独立、可以并行且每个都很长（多 Agent 主要省的是时间，不是 token）；需要不同权限或不同模型的角色隔离（比如只读的研究员和有写权限的执行者，第 15 周的权限设计）。小记 307264 说多 Agent 并行带来等待和上下文切换成本，这次 B、C 的延迟数据和它一致。

### 6.4 讲给我听（13f）参考答案

1. 看不到，只看到研究员最后的文字报告。证据引用要依赖研究员在报告里写清楚函数名、行号和出处；报告里漏了或写错了，协调者没法核对，只能照着转述。B 的 2 次不存在的符号就是这样来的
2. 相同点：都是"先做一版，检查，不行再来"。13b 的升级由回答节点自己判断"信息不够"，转给 Agent 从头做；第 4 周的校验重试是确定性的 Pydantic 校验，把错误信息反馈给模型。C 的校验员是另一个带工具的 Agent，能查事实，但判断本身也是模型做的，会有误报（15 次退回里大部分初稿已经对了）
3. 校验员也会错，而且会一直挑出新的问题（风格、范围），不设上限可能无限循环、成本无上限；改了一次之后再退回，收益通常已经很小。校验员错了时会让协调者把对的改成错的（这次没出现，4 次有错都改对了，但样本小）
4. 查不出"名字存在但关系说错了"（比如把被调用者当成调用者，13e 的 P&E 就犯过）、跳数错、confirmed / inferred 标错、数量写错。要补充：和工具结果逐项比对的结构化检查（受影响名单和 `get_impact` 结果做集合比较）、行号范围检查，以及人工抽查
5. Single Agent + 强工具 + 确定性校验。数字：A 16/16、10/10，不存在的符号 0 次；B 15/16、9/10，2 次不存在的符号，token 约 6 倍；C 正确率和 A 打平，token 17-25 倍、延迟约 10 倍

## 7. 第 13 周总结

| 任务 | 结论 |
|---|---|
| 00 | qwen3-vl-rerank 额度不够，search_docs 改用 LLM listwise 重排（doubao-seed-2.1-lite，后来加 SCNet-Max），在 10a 评测集上不比专用 reranker 差 |
| 13a | 手写 ReAct 图和 create_agent 消息序列一致；reducer 决定并行写入怎么合并；普通线程池会丢 LangGraph 上下文。12a 的题在 10 个模型配置上都到顶；修了 12a 拒答判分的漏洞 |
| 13b | 路由函数不写 path_map / Command 不写返回类型时图画不对；默认 RetryPolicy 会重试业务异常；Router 工作流省 32-55% token，错误都来自分类，加"升级到 Agent"能救回 |
| 13c | `interrupt()` 审批；恢复时节点从头执行；没有 checkpointer 能暂停但不能恢复；SQLite 跨进程恢复不重做模型调用；时间回溯分叉 |
| 13d | 长对话记忆：滑动窗口丢用户约束，摘要丢精确名单，"原文归档 + 检索"全对；这个规模下 token 差别不大 |
| 13e | 更难的 8 道题（`hard_tasks.py`）；ReAct 和 Plan-and-Execute 都全对，P&E token 2.8 倍；工具变弱时 P&E 因为计划错降到 8/10 |
| 13f | Single Agent 最准最省；Orchestrator 转述会写错名字；Verifier 能抓错但大多数退回是多余的、token 17-25 倍。产品用 Single Agent + 强工具 + 确定性校验 |

通用的概念整理在语雀理论区（链接见 00 知识库导航）："LangGraph 状态图比 while 循环多了什么"、"要不要用 Plan-and-Execute 或多 Agent"、"长对话的上下文怎么管"。本笔记只放本项目的实验数据。

贯穿本周的几条：

- **工具决定上限**：多跳分析做成 `get_impact` 一个工具后，各种编排方式都能答对；编排层（规划、多 Agent）加的是成本和新的出错环节
- **关键词判分会两头出错**：漏判正确的拒答（13a）、看不出数量和行号写错（13e、13f）。每次汇总都要抽看回答；第 16 周要加结构化比对和 LLM-as-Judge
- **免费额度的平台差异影响实验设计**：SCNet 无自动停止、额度大（13f 结束时两笔共约 5115 万，分别 12-17、12-18 到期），偶尔断连、并发时请求频率限流（429）；方舟用完即暂停（也是 429，消息不同）。重试只针对暂时性错误；各平台"额度用完"返回什么要实测，这次只见过方舟的
