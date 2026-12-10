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

- 只重排前 10 个候选，hit@5 的上限就是 hit@10（dev 0.88、test 0.92）：三种重排都到了上限，差别只在前 3 名的顺序
- doubao-seed-2.1-lite 在 dev 和 test 上都不比专用 reranker 差；每次约 1.7K 输入 + 35 输出 token、2.2 s。56 次排序里只有 deepseek-v4-flash 漏过 1 次编号（10c 的 qwen4-max 是 24 次里 5 次）
- 本周 search_docs 都用 doubao-seed-2.1-lite（`codebase_tools.DOCS_RERANKER`，由 `react_graph.DOCS_RERANKER` 设定）。工具结果和第 12 周不完全一样，所以第 12 周的数字只作参照，本周内部的对比不受影响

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
