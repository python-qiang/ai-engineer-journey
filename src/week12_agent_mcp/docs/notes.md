# 第 12 周笔记：Agent 基础与 MCP 协议

> 运行结果和原始记录在 `devenv_temp/test_results/week12/`（不入库）。开课复审和任务拆分见大纲第 12 周的"开课复审"块。

## 0. 本周的代码结构

- `codebase_tools.py`：业务层。对 httpx 0.29.0（第 10 周的语料）的 6 个代码库工具：`search_docs`（dense top-10 → rerank）、`find_symbol`、`read_source`、`get_callers`、`get_callees`、`get_impact`（第 10 周 10f 的调用图）。只有普通函数和 Pydantic 参数模型
- `adapters.py`：把业务函数包装成第 4 周的 `ToolRegistry` 和 LangChain 工具；`ScriptedModel` 回放固定的 tool call，测试 agent 流程不花 token
- `mini_server.py`：12b 用的最小 MCP Server

这样分层来自外部材料里的 One Action Multiple Surface（同一个业务操作只定义一次，UI、Agent、MCP 都调用它）。12c 写 MCP Server 时只需要再写一层包装。

## 1. 12a：create_agent 和第 4 周的 run_agent

### 1.1 同题对比

12 道题，同一个模型（kimi-k3.1-pro，关思考）、同一组工具、同一个 system prompt、同一个上限（8 次模型调用）。答案按关键词判分，标准答案从调用图实时算出来；除了"不需要工具"那道题，**一次工具都没调用的回答直接判错**（原因见 1.2）。

| 配置 | 正确 | 模型调用 | 工具调用 | prompt token | 输出 token | 秒 |
|---|---|---|---|---|---|---|
| 第 4 周 run_agent / kimi | 10/12 | 30 | 21 | 39237 | 3540 | 150 |
| create_agent / kimi | 12/12 | 31 | 23 | 40148 | 3688 | 124 |
| create_agent / glm-5.4（只能开思考） | 12/12 | 44 | 50 | 82026 | 9021 | 296 |

- 两种循环的 token 和调用次数几乎一样。发给模型的工具 schema 只差一个 `additionalProperties: false`。create_agent 没有让 ReAct 变聪明，它只是把循环写成了图
- glm-5.4 也全对，但工具调用多一倍多、token 多一倍：它会用 `read_source` 去核对文档里的默认值（t05 引用了 `keepalive_expiry: float | None = 5.0` 这行源码），比较谨慎，也更贵
- 12 道题都没有到步数上限

### 1.2 不调用工具就回答（under-calling）

run_agent 在 t06（"连不上时怎么自动重试"）没调用任何工具，凭记忆回答"httpx 本身没有内置的重试功能"，还给了一段手写的重试代码。这个说法是错的，正确答案是 `HTTPTransport(retries=N)`。但回答里出现了 `retries` 这个参数名，**只看关键词会判它对**。所以判分加了一条：必须调用过工具。

为了确认这是循环写法的问题还是采样的随机性，t06 和 t11 两种实现各多跑 3 次：

| 实现 | 题 | 没调用工具的次数 | 正确 |
|---|---|---|---|
| run_agent | t06 | 4/4 | 0/4 |
| run_agent | t11 | 2/4 | 1/4 |
| create_agent | t06 | 3/4 | 1/4 |
| create_agent | t11 | 0/4 | 4/4 |

- t06 两种实现都是 3-4 次不调用工具。模型觉得这是"常识题"，system prompt 里"涉及 httpx 的事实必须先用工具查"拦不住它。这是模型的行为，不是循环写法的问题
- t11 的差异（2/4 vs 0/4）样本太少，两边请求的内容又几乎一样，不能说是实现造成的
- 对策：第 4 周 01a 测过 `tool_choice="required"`，但它会逼不需要工具的题也编参数（t09）。更合适的是在最终回答前检查一下：问题涉及 httpx 却一次工具都没调用，就要求模型先查。这属于第 15 周的 verification（自我检查），这里只记下现象

### 1.3 错误处理（ScriptedModel，不花 token）

| 场景 | 结果 |
|---|---|
| B1 参数不合法（`top_k=9`，上限 5） | ToolNode 默认把校验错误作为 `status=error` 的 ToolMessage 返回给模型："top_k: Input should be less than or equal to 5. Please fix the error and try again." |
| B2 工具抛 BusinessError，不加中间件 | **整个 agent 运行抛异常停止**。ToolNode 的默认处理只接住参数校验错误，其余异常一律重新抛出 |
| B3 加 `ToolErrorMiddleware(on_error=...)` | BusinessError 变成 `status=error` 的 ToolMessage，内容和第 4 周 ToolRegistry 的格式一样；其他异常仍然抛出 |
| B4 工具抛 `ToolException` + `handle_tool_error=True` | 也变成错误消息。这是工具自己的开关，B3 是统一在 agent 层处理 |
| B5 `ModelCallLimitMiddleware(run_limit=2)` | 2 次模型调用后结束，最后一条 AI 消息是固定文字 "Model call limits exceeded: run limit (2/2)"，不是模型写的总结。对应第 4 周 run_agent 的 `finalize=False` |

LangChain 默认"不认识的异常就停下"，第 4 周的 ToolRegistry 则把所有异常都转成 `internal_error` 告诉模型。前者不会把内部错误信息泄露给模型和用户，但要自己决定哪些异常可以告诉模型（ToolErrorMiddleware 的文档也建议只返回异常类型，不要返回原始异常信息）。

### 1.4 同步和异步工具

一次模型回复里有 3 个 tool call，每个工具耗时 1 秒：

| 工具 | invoke | ainvoke |
|---|---|---|
| 同步 `def` | 1.01 s | 1.01 s |
| 异步 `async def` | 报错：StructuredTool does not support sync invocation | 1.02 s |

同步工具也是并行执行的（ToolNode 用线程池），所以"写成 async 才能并行"不对。async 工具的好处在于 I/O 多、并发高的服务（第 17 周 FastAPI）里不占线程；代价是只能用 `ainvoke` / `astream` 跑。

### 1.5 create_agent 生成的图

节点：`model`、`tools`，以及每个带钩子的中间件各自的节点（如 `ModelCallLimitMiddleware.before_model` / `.after_model`）。边：before_model → model → after_model → tools → before_model；before_model 和 after_model 都有一条到 `__end__` 的条件边。第 4 周 `run_agent` 的 for 循环、`if not calls: return`、`max_iterations` 检查，在这里分别对应环、条件边和中间件节点。第 13 周直接写 LangGraph 时，画的就是这种图。

### 1.6 小结

- 想看清 agent 在做什么，用第 4 周的手写循环；要复用现成能力（限次、重试、人工审批、上下文压缩）时用 create_agent + middleware。这两种写法循环本身一样
- 判 agent 的答案不能只看最终文本，还要看它有没有用工具拿证据（trajectory，执行轨迹）。第 16 周的 agent 评估会系统地做这件事
- 三大思考范式里本周只做了 ReAct。Plan-and-Execute 第 13 周用 LangGraph 做（`cross_week_deferrals.md` 已登记）

### 1.7 "讲给我听"参考答案

1. 相同的部分是 ReAct 循环本身：调用模型 → 有 tool_calls 就执行、把结果追加进消息 → 再调用模型，没有 tool_calls 就结束。框架额外提供的是：用状态图表达循环（可以流式看每一步，第 13 周还能持久化和中断）、中间件（限次、错误转换、重试、人工审批等现成组件）、统一的模型和工具接口
2. 整个 agent 运行抛异常停止（B2）。默认不把未知异常交给模型，可以避免内部信息泄露，也避免模型拿着错误信息乱试。合理的做法是自己分类：业务错误用 ToolErrorMiddleware 或 ToolException 转成错误消息，其他异常让它停下并记日志
3. 同步工具也是并行执行的（线程池），总耗时约等于最慢的那个。async 的价值在高并发服务里省线程，而不是"才能并行"
4. 靠工具结果本身：工具返回空列表或 BusinessError（附最接近的候选名），模型就有了"没有"的证据。只靠 prompt 不够，1.2 里模型会跳过工具直接凭记忆回答；要在流程里检查"有没有调用过工具"，或者在评估里把没有证据的回答判错
5. 业务逻辑只写一次，三种入口（ToolRegistry / LangChain / MCP）只是不同的包装，改一处三处同时生效。12c 只需写 MCP 那层包装（名字、描述、参数到业务函数的映射），检索和调用图的代码不用再碰
