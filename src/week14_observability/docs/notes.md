# 第 14 周笔记：可观测性（Observability）

> 运行结果和 trace 原始记录在 `devenv_temp/test_results/week14/`（不入库）。开课复审和任务拆分见大纲第 14 周的"开课复审"块。

## 0. 本周的代码结构

- `framework/tracing.py`：手写 tracer（`SpanTracer`），LangChain callbacks → span 树 → JSONL（14a）
- 被观测的对象沿用第 13 周：`react_graph.py`（ReAct）、13e 的 Plan-and-Execute、13f 的多 Agent，题目是 `hard_tasks.py`

## 1. 14a：手写 tracer

### 1.1 一条 trace 里有什么

trace（追踪：一次完整请求的记录）是一棵 span（其中一步）树。LangChain / LangGraph 里每个 runnable 运行时都会触发 start / end / error 回调，带着自己的 `run_id` 和父级的 `parent_run_id`，把它们记下来就是 trace。每个 span 记：id、parent、类型（chain / llm / tool）、名字、开始和结束时间、输入、输出（都截断到 2000 字符）、错误；模型调用的 span 再记模型名和 token。

ScriptedModel 跑一次 13a 的 ReAct 图（一轮里两个并行工具调用）：

```text
chain:LangGraph 0.29s
  chain:model 0.00s
    llm:chat_model 0.00s tok=0+0
    chain:after_model 0.00s
  chain:tools 0.28s
    tool:find_symbol 0.27s
    tool:get_callers 0.25s
    chain:after_tools 0.00s
  chain:model 0.00s
    llm:chat_model 0.00s tok=0+0
    chain:after_model 0.00s
```

11 个 span：整张图、每个节点、每个路由函数（`after_model` / `after_tools`）都是 chain。两个工具的时间重叠（并行），所以子 span 的时间加起来（0.52 s）比 tools 节点（0.28 s）长。

### 1.2 上下文丢了，span 就丢了

同样两个工具放进普通 `ThreadPoolExecutor` 执行：trace 里只剩 `LangGraph` 和 `tools` 两个 span，**工具 span 一个都没记下来**（不是变成孤立的根，是彻底没有）。原因和 13a 拿不到 stream writer 一样：子线程里没有 LangChain 的上下文（contextvars），工具不知道该把回调交给谁。在追踪界面上的表现是"tools 节点花了时间，但看不到里面做了什么"。`react_graph` 用的 `ContextThreadPoolExecutor` 会把上下文复制到子线程。

### 1.3 真实运行（SCNet-Max，关思考）

同一个任务各跑了两次（报告里两次都有），下面是第二次：

| 运行 | span 数 | 深度 | 模型调用 | input token | 总耗时 | 模型调用耗时合计 | 工具耗时合计 |
|---|---|---|---|---|---|---|---|
| ReAct，h04 | 17 | 3 | 3 | 4410 | 7.4 s | 7.4 s | < 0.1 s |
| Plan-and-Execute，h04 | 53 | 5 | 11 | 15935 | 40.6 s | 40.5 s | < 0.1 s |
| 13f 方案 B，h03 | 51 | 8 | 7 | 20267 | 33.6 s | 33.5 s | 26.1 s（含研究员） |

- **时间几乎全花在模型调用上**：代码库工具有缓存（调用图建一次），每次调用不到 10 ms。想让这个 Agent 变快，要减少模型调用的次数和每次的输入长度，而不是优化工具
- **方案 B 的深度是 8**：`LangGraph → orchestrate → LangGraph → tools → research（工具）→ LangGraph → model → llm`。研究员是工具里的一张图，只要上下文传下去，它的模型调用就挂在 `research` 工具 span 下面
- **按节点汇总要看祖先路径**：回调 metadata 里的 `langgraph_node` 只是最内层的节点名，P&E 执行器和方案 B 研究员的模型调用都显示成 `model`。按祖先路径汇总才分得开：

| 运行 | 路径 | 模型调用 | input token |
|---|---|---|---|
| P&E | execute > model | 6 | 10390 |
| P&E | replan > RunnableSequence | 3 | 3640 |
| P&E | synthesize | 1 | 1336 |
| P&E | plan > RunnableSequence | 1 | 569 |
| 方案 B | orchestrate > tools > research | 5 | 17810 |
| 方案 B | orchestrate > model | 2 | 2457 |

  方案 B 88% 的 input token 在研究员里；P&E 的执行步骤占 65%，规划 + 重新规划 + 汇总占 35%（第 13 周只知道总数，trace 才看得出分布）
- **嵌套 span 的时间不能直接相加**：`research` 工具的 26.1 s 包含研究员的模型调用；两次研究并行时，时间加起来也会超过总耗时。汇总时间要用"自身时间"（减去子 span）或只看某一层
- **同一个任务两次运行差别不小**：P&E 第一次 8 次模型调用、第二次 11 次。trace 只说明"这一次发生了什么"，不能代替多次运行的统计（14d）
- tracer 记下的模型调用次数和 token 与 13e 的 `CallStats` 回调计数完全一致（3 / 3、11 / 11、7 / 7）

### 1.4 讲给我听（14a）参考答案

1. id、parent、类型、名字、开始结束时间、输入、输出、错误；模型调用再加模型名和 token。parent 最关键：没有它，span 只是一堆带时间戳的日志，还原不出"这次模型调用属于哪个节点、哪个子 Agent"，也就没法按节点或子 Agent 汇总
2. 彻底没记下来：子线程里没有上下文，工具的回调找不到父级，tracer 根本收不到。界面上会看到 tools 节点花了时间、里面是空的，工具的参数、返回值、错误都看不到
3. ReAct 是两层（图 → 节点 → 调用）、P&E 多了规划、执行、重新规划、汇总的节点和执行器子图，方案 B 多了一层"工具里的 Agent"。span 数和深度大致对应模型调用的层数和次数，也就是第 13 周 token 多出来的地方
4. 模型调用（几乎 100%）。所以要变快，就少调模型（像 13b 的 Router 那样把固定步骤交给代码）、缩短输入（上下文管理）、并行无依赖的调用，而不是优化工具代码
5. trace 里有完整的 prompt、用户输入和工具结果，可能包含个人信息、密钥、内部代码。上线前要做脱敏或只记摘要、控制谁能看、设置保留期限；数据发到第三方追踪服务前要确认合规。本项目选本机运行的 Phoenix（14b）也是这个原因

## 2. 14b：OpenTelemetry + Phoenix

### 2.1 安装和部署

- **Phoenix 和主环境装不到一起**：`arize-phoenix==22.3.0` 依赖 pydantic-ai、fastmcp 等，和主环境锁定的 `mcp==1.30.0` 冲突，pipenv 解析失败。改成 Phoenix 服务端单独一个 pipenv 环境（`tools/phoenix/`），主环境只装 `opentelemetry-sdk==1.46.1`、`opentelemetry-exporter-otlp-proto-http==1.46.1`、`openinference-instrumentation-langchain==0.1.93`。这正好是生产里的做法：应用只负责导出，收集和界面是单独的服务
- **端口冲突**：这台机器上 `127.0.0.1:4317`（OTLP gRPC 默认端口）已经被别的进程占着（不是本项目的），Phoenix 启动失败。把 Phoenix 的 gRPC 改到 14317，导出器显式发到 `http://127.0.0.1:6006/v1/traces`，不会把 span 发给那个进程
- **安全**：Phoenix 默认开着匿名使用统计，用 `PHOENIX_TELEMETRY_ENABLED=false` 关掉；只监听 127.0.0.1、没有认证，挡得住外部网络，但同一台机器上的其他用户也能访问。这里的 trace 只有 httpx 公开代码和自己写的 prompt；换成内部数据前要开认证（`PHOENIX_ENABLE_AUTH`）并做脱敏
- LangSmith 是云服务，要把 prompt 和工具结果上传到第三方，没有接；只改环境变量（`LANGSMITH_TRACING=true` + API key）就能接，需要时先征得同意

### 2.2 自动埋点 vs 手写 tracer

同一次运行同时挂 14a 的 `SpanTracer` 和 OpenTelemetry：

| 运行 | 手写 tracer span 数 | OTel span 数 | 模型调用（手写 / OTel） | input token（手写 / OTel） |
|---|---|---|---|---|
| ScriptedModel ReAct | 11 | 11 | 2 / 2 | - |
| 真实 ReAct，h04 | 12 | 12 | 2 / 2 | 2939 / 2939 |
| 真实方案 B，h03 | 53 | 53 | 7 / 7 | 21703 / **9923** |

- span 一一对应：OpenInference 的 `LangChainInstrumentor` 和手写 tracer 都挂在 LangChain 的回调上，是同一个机制
- OpenInference 多记了完整的输入输出消息（`llm.input_messages.*`、`llm.output_messages.*.tool_calls.*`）和调用参数，每个 span 一个 `openinference.span.kind`（CHAIN / LLM / TOOL），所有 span 共用一个 trace_id
- **token 对不上**：方案 B 的那次运行，OTel 的 token 合计只有手写 tracer 的 46%。复查一次：6 个模型调用 span 里有 1 个没有 `llm.token_count.*` 属性（就是输入最长、6609 token 的那次），手写 tracer 从 `message.usage_metadata` 都读到了。OpenInference 的解析函数用 `stop_on_exception` 包着：埋点出错时不影响业务，但数据静默缺失。具体是哪一步解析失败没有查明。**用追踪工具统计成本前，要拿另一个来源（回调计数、平台账单）对一下**

### 2.3 两套属性约定和手动埋点

| | OpenInference（Phoenix / Arize） | OTel GenAI（官方，仍是 Development 状态） |
|---|---|---|
| span 类型 | `openinference.span.kind = LLM / TOOL / CHAIN` | `gen_ai.operation.name = chat / execute_tool / invoke_agent` |
| 模型 | `llm.model_name` | `gen_ai.request.model` / `gen_ai.response.model` |
| token | `llm.token_count.prompt / completion` | `gen_ai.usage.input_tokens / output_tokens` |
| 工具 | span 名 + `tool.name` | `gen_ai.tool.name`、`gen_ai.tool.call.arguments` |

字段不同、含义基本一致。Phoenix 认 OpenInference；自己手动埋点时用 OTel GenAI 的名字，因为它是跨厂商的标准，换后端时不用改代码（多数后端都在跟进 `gen_ai.*`）。

**手动埋点**：codebase_tools 的业务函数不走 LangChain，没有自动 span。给它们包一层 `tracer().start_as_current_span("execute_tool find_symbol")`，带上 `gen_ai.operation.name` 和 `gen_ai.tool.name`：

| span | 父 span |
|---|---|
| warm up | （无，单独一条 trace） |
| build call graph（111 ms） | warm up |
| execute_tool find_symbol | find_symbol（自动埋点的 tool span） |
| execute_tool get_callers | get_callers |

手动 span 在自动 span 里面开，就自动成为它的子 span：OTel 用 contextvars 记录"当前 span"，和 14a 的 `parent_run_id`、13a 的 stream writer 是同一类上下文传递。在不复制上下文的线程里开 span，就会挂不上（变成新的 trace）。

### 2.4 讲给我听（14b）参考答案

1. TracerProvider 产生 span、带上 Resource（哪个服务 / 项目）；SpanProcessor 决定 span 结束后怎么处理（Simple 立即交给导出器，Batch 攒一批在后台线程发送）；Exporter 决定发到哪（OTLP HTTP、内存、控制台）。Batch 是异步的，程序读结果或退出前不 `force_flush`，最后一批可能还没发出去
2. 是同一个机制（LangChain 回调），所以 span 一一对应。手写 tracer 少记了完整的消息内容和调用参数（只截了 2000 字符）；OpenInference 在这次运行里少记了 1 个 span 的 token。两者都看不到不走 LangChain 的代码，要手动埋点
3. 手动埋点用 OTel GenAI 的名字：它是厂商中立的标准，换后端不用改代码。用 Phoenix 看时，可以同时写一份 OpenInference 的属性，或者等 Phoenix 支持 `gen_ai.*`
4. OTel 用 contextvars 保存"当前 span"，`start_as_current_span` 开新 span 时把当前 span 当作父级；工具在 ContextThreadPoolExecutor 里执行，上下文被复制过去了。在普通线程、新进程、或没有带上 trace 上下文的远程调用（比如没有传 `traceparent` 头的 HTTP 请求）里开 span，就挂不上
5. 不够。127.0.0.1 只挡外部网络，同一台机器上的其他用户也能访问，而且没有认证。换成内部数据时：开认证、限制谁能看；trace 里的 prompt 和工具结果要脱敏或只记摘要；设置保留期限；关掉遥测；用第三方服务前确认合规

## 3. 14c：用 trace 定位问题

### 3.1 重试在 trace 里的样子（不花 token）

ScriptedModel 第一次调用抛 429"Request Rate Reaches Maximum Limit"，`RetryPolicy` 重跑 model 节点：

```text
chain:LangGraph 0.03s
  chain:model 0.00s ERROR ModelRateLimitError: Error code: 429 - Request Rate Reaches Maximum Limit
    llm:chat_model 0.00s tok=0+0 ERROR ModelRateLimitError: ...
  chain:model 0.00s
    llm:chat_model 0.00s tok=0+0
    chain:after_model 0.00s
```

最终 State 里 `model_calls` 是 1，回答正常，只看结果看不出发生过重试。trace 里失败的那次留下了带 error 的 span。线上要统计这类 span：重试多了说明限流或服务不稳，延迟也会因为退避而变长（14d）。

### 3.2 自动归因

答案缺了一个期望的事实，就在 trace 里按顺序查：

1. 有没有任何工具结果包含它？没有 → **没查到**（检索、工具调用、计划的问题）
2. 有嵌套 Agent 时，子 Agent 的报告里有、上一层的回答里没有 → **转述丢了**
3. 工具结果里有，模型中途的输出里提到过、最终回答里没有 → **中途提到、最后丢了**
4. 工具结果里有，模型输出里从没出现过 → **查到没用上**

编出来的名字（13f 的证据检查）就找它**第一次出现的 span**：第一次出现在工具结果里，说明是工具或数据的问题；第一次出现在模型输出里，就是那次模型调用编的。

tracer 用 `SpanTracer(max_chars=50_000)`，默认截断 2000 字符时，关键词可能落在被截掉的部分，会被误判成"没查到"。

### 3.3 结果

收集了 20 次运行（都挂 tracer，工具结果完整保存）：

| 运行 | 正确 |
|---|---|
| SCNet-Max，13f 方案 B，h03 / h07 各 3 次 | 6/6 |
| SCNet-Max，13e P&E（无 get_impact），h02 / h04 各 3 次 | 4/6（h04 错 2 次） |
| 本地 qwen3:4b-instruct，ReAct，8 题各 1 次 | 5/8 |

| 失败 | 漏掉的关键词 → 归因 | 不存在的符号 → 第一次出现 |
|---|---|---|
| P&E h04 第 1 次 | `async_auth_flow` → 中途提到、最后丢了 | - |
| P&E h04 第 2 次 | `async_auth_flow` → 没查到 | - |
| qwen3:4b h01 | `_send_handling_auth` → 没查到 | - |
| qwen3:4b h05 | 4 个方法名 → 都没查到 | `Client.create_ssl_context` → 模型输出 |
| qwen3:4b h08 | 2 个方法名 → 都没查到 | `httpx._transports.http.HTTPTransport` → 模型输出 |

- 9 个漏掉的关键词里 8 个是"没查到"：失败主要出在"该调用的工具没调用、该查的方向没查"，不是"查到了没用上"
- **P&E 的两次失败都能在 trace 里看到原因**：计划的第二步是"用 get_callees 列出 `_send_handling_auth` 内部直接调用的函数"，影响范围要往上找调用者，方向反了；两次运行的工具序列里 `get_callees` 分别是 3 次和 5 次，`get_callers` 只有 1 次和 0 次。和第 13 周 13e 的结论一致，这次是从 trace 里直接读出来的
- qwen3:4b 编出的两个名字，第一次出现都在模型输出里，没有任何工具结果包含它们：是模型编的，不是工具给错了
- 方案 B 这次 6 次都对、也没有写错名字。第 13 周 16 次里有 2 次写错，是低频问题；要定位低频问题，trace 必须一直开着（或者按比例采样时保证失败的请求被保留），等复现再开就晚了
- **tracer 的漏洞**：原来模型调用的 span 只记 tool_calls 的名字。P&E 的计划是用 `with_structured_output(method="function_calling")` 生成的，在 trace 里就是一次名叫 `Plan` 的工具调用，内容（步骤）只在参数里，于是看不到。这次是从 execute 节点的输入里把步骤读出来的；`SpanTracer` 已改成同时记录参数

### 3.4 讲给我听（14c）参考答案

1. 先查所有工具 span 的输出里有没有这个事实：没有就是没查到（再看工具序列，是没调用该调的工具，还是参数、方向错了）；有的话，再看模型 span 的输出里有没有出现过：从没出现是查到没用上，中途出现过、最终回答里没有就是最后丢了
2. 嵌套 Agent 多了一层"文字转述"：子 Agent 读了工具结果写成报告，上一层只读报告。事实可能在工具结果和子 Agent 报告里都有，却在上一层丢了，这要单独算一类，否则会误判成"查到没用上"。单 Agent 没有这一层，不会有这一类
3. 能说明：在这次运行里，这个名字最早是由那次模型调用写出来的，之前没有任何工具返回过它，所以是模型编的，不是数据或工具给错了。不能说明：模型为什么编（也许是把两个真名字拼在一起、凭训练记忆），也不能说明换一次运行还会不会编
4. 重试成功后，节点返回的结果和没出错时一样，State 里只留下成功的那一次；失败只在 trace 的 error span 里。线上要关心：重试多说明服务不稳或在被限流，会拉长延迟、浪费额度，严重时会变成真正的失败
5. 不需要标准答案的检查：引用的符号或文件是否存在（13f 的证据检查）、回答里声称调用过的工具是否真的出现在 trace 里（14e）、工具是否报错、是否到了步数上限、有没有重试、token 和延迟是否异常、是否一次工具都没调用就回答了事实性问题（12a 的规则）

## 4. 14d：成本与延迟监控

### 4.1 从 trace 算指标

新跑了 32 次 ReAct（hard_tasks 8 题，SCNet-Max 每题 3 次、百炼 deepseek-v4.1-flash-1017 每题 1 次），加上 14a / 14c 的 trace 一起算。表里每格是 P50 / P95 / 最大值：

| 组 | 运行数 | 每次运行 input token | 模型调用次数 | 每次运行秒数 | 单次模型调用秒数（P50 / P95 / P99） |
|---|---|---|---|---|---|
| ReAct / SCNet-Max | 24 | 5218 / 14316 / 15619 | 3 / 7 / 7 | 11.5 / 20.4 / 24.9 | 2.9 / 6.3 / 8.1 |
| ReAct / 百炼 deepseek | 8 | 5506 / 12450 / 15173 | 3 / 6 / 7 | 8.9 / 16.0 / 16.3 | 2.4 / 5.9 / 6.6 |
| P&E 无 get_impact / SCNet（14c） | 6 | 16800 / 41577 / 46486 | 12 / 19 / 20 | 39.2 / 88.9 / 99.5 | 3.3 / 6.4 / 9.0 |
| 方案 B / SCNet（14c） | 6 | 30374 / 54584 / 55184 | 11 / 16 / 16 | 40.4 / 52.0 / 54.8 | 3.1 / 8.6 / 10.7 |
| ReAct / 本地 qwen3:4b（14c） | 8 | 4442 / 14051 / 18897 | 3 / 8 / 10 | 55.7 / 73.5 / 74.7 | 5.1 / 45.2 / 54.5 |

- **P95 是 P50 的 2-3 倍**：同一个 Agent，最慢的那 5% 的运行 token 和耗时是一般情况的两三倍。平均值（SCNet ReAct 12.4 s）比 P50（11.5 s）高，被少数长运行拉了上去
- **同一道题跑 3 次差别不小**：h03（调用链）是 8536、15113、15619 token，差 1.8 倍；h01、h04 也有一次多出约 50%。成本要按分布估，不能按一次运行估
- **工具里也有慢的**：新查询的 `search_docs` 要调用一次重排模型（00 节的 LLM listwise），耗时 3.6-7.3 s；这 6 次重排调用在 trace 里是挂在工具 span 下面的模型 span，占全部 input token 的 3.9%。14a 说"工具几乎不花时间"，是因为那次的查询都命中了缓存
- 本地 qwen3:4b 单次调用 P95 45 s：CPU 推理，上下文一长就慢
- **一个 bug**：第一次汇总时所有 trace 的 model 字段都是 None。`tracer.save` 写的是 `{**运行属性, **span 字段}`，而 span 自己有个 `model` 字段（chain / tool span 上是 None），把运行属性里的 model 覆盖了。改成运行属性优先、span 自己的另存为 `span_model`；14a / 14c 的旧 trace 按其他属性分组

### 4.2 告警

| 规则 | ReAct（32 次） | P&E（6 次） | 方案 B（6 次） | qwen3:4b（8 次） |
|---|---|---|---|---|
| 单次模型调用 > 5000 input token（大纲原题） | 0 | 0 | 4 | 0 |
| 一次运行累计 > 1.5 × 基线 P95（21475 token） | 0 | 2 | 4 | 0 |
| 有错误 span | 0 | 0 | 2 | 2 |
| 一次工具都没调用 | 0 | 0 | 0 | 0 |
| 答错 / 被任一规则抓到 | 0 / 0 | 2 / 1 | 0 / 0 | 3 / 2 |

- "单次调用 > 5000 token"在 ReAct 上这次 0 次、上一次收集时 3 次（都是 h03 的第 7 次调用，5081-5261 token）。阈值落在正常分布的尾巴上，告警会忽响忽不响；按基线分布定（比如单次调用的 P99），或者只用来发现"上下文越滚越长"的趋势
- 方案 B 的 4 次是正常的：多 Agent 的协调者每次都带着研究员的长报告。**告警阈值要按设计分开定**，用 ReAct 的基线去量多 Agent，会一直响
- **成本 / 延迟告警不是质量检查**：答错的 5 次里只有 3 次被任一规则抓到，而且抓到也是巧合（运行长、有工具报错）。答得对不对要靠 14e 的在线评估
- 错误 span 都不是故障：方案 B 一次是对类调用 `read_source`（工具只能读方法，返回业务错误），一次是 429 限流后重试成功；qwen3:4b 两次是把编出来的名字（14c 里那两个）传给 `get_impact`，工具返回"不存在，最接近的是 `httpx._config.create_ssl_context`"，模型最后的回答里还是用了编的名字。后一种值得报警：工具已经明确说了"这个名字不存在"，回答还在用它（14e 的检查）

### 4.3 缓存

**embedding 缓存从 JSON 换成 SQLite**（第 10 周留下的欠账，`framework/caching.py` 的 `VectorCache`）：

| | 条数 | 文件 | 打开 | 查一条 | 加一条 |
|---|---|---|---|---|---|
| JSON（第 5-13 周） | 2422 | 139 MB | 2.87 s（整个文件解析） | 0.001 ms | 5415 ms（整个文件重写） |
| SQLite（14d） | 2422 | 53 MB | < 1 ms | 0.14 ms | 45 ms |

第一次打开时把旧 JSON 导入一次（qwen3-vl-embedding 用了 3.2 s），导入后逐个模型比对，向量完全一致，00 节的检索结果也一模一样。JSON 的问题在于每次新查询都要把 139 MB 重写一遍：第 10 周数据少时看不出来，第 13 周 search_docs 被频繁调用后，每个新查询多花 5 秒多。用 SQLite 存成 double 二进制，文件也小了 60%。

**LLM 精确缓存**（`SqliteLLMCache`，同样的 messages + 同样的模型参数直接返回上次的结果）：

| 运行 | 命中 / 未命中 | input token（记录的 / 实际发出的） | 工具执行次数 | 秒 |
|---|---|---|---|---|
| 第一次 | 0 / 2 | 2920 / 2920 | 3 | 7.0 |
| 同样的请求再来一次 | 1 / 1 | 2920 / 1711 | 3 | 4.0 |
| system prompt 多一个字 | 0 / 2 | 2923 / 2923 | 3 | 6.7 |

- **第二次只命中了第一次模型调用**，第二次调用没命中，最终回答和第一次不一样。原因在 langchain_core 的缓存实现里：命中时给返回的消息加上 `usage_metadata.total_cost = 0`，这条消息进了对话历史，于是下一次调用的 messages 序列化后和第一次运行不同，缓存 key 变了。所以精确缓存对多步 Agent 基本只能省第一步；整题缓存要在 Agent 外面做（按"问题 + 工具和数据的版本"做 key）
- **命中的调用仍然带着原来的 token 数**：只看 `usage_metadata` 的 input_tokens 会把没花的钱算进去（这次多算了 1209 个）。tracer 改成用 `total_cost == 0` 标记命中
- 改一个字就不命中：key 是完整的 prompt 序列化结果
- 工具照样执行（3 次）：缓存的是模型的回复，不是工具结果。工具背后的数据变了，缓存的回复不会知道，答案会过期

### 4.4 讲给我听（14d）参考答案

1. 用户感受到的是最慢的那些请求，平均值会被少数极慢的请求拉高、也会掩盖它们。SCNet ReAct 每次运行平均 12.4 s、P50 11.5 s、P95 20.4 s：P95 比 P50 慢一倍，看平均值会以为大家都在 12 秒左右
2. ReAct 上两次收集分别响了 3 次和 0 次，方案 B 响了 4 次。都不是真问题：ReAct 那几次是 h03 第 7 次调用的正常增长，方案 B 是设计本身就长。阈值要按每种设计的基线分布定（比如单次调用 P99、每次运行 P95 的 1.5 倍），并且先跑出基线再定
3. 5 次答错只抓到 3 次，而且是巧合。答错的运行可能 token 和延迟都很正常（比如 P&E 规划错方向，照样很快地查了一堆错的东西）。质量要靠评估（14e、第 16 周），成本告警只能发现"花得异常"
4. 只有完全相同的请求才命中。Agent 的第二次调用起，历史里有模型自己的回复、工具结果、调用 id，而命中时 LangChain 又改了返回消息的 usage，所以后面几乎都不命中。命中的风险：工具背后的数据变了，缓存的回答过期；同样的问题永远得到同一个回答（模型的随机性被固定，包括固定住一次错误回答）；命中的调用仍带着 token 数，成本统计会算错
5. 省下的是每次新查询的整文件重写（5.4 s → 45 ms）和每个进程启动时的整文件解析（2.9 s → 几乎 0），文件也小了 60%。第 10 周时缓存小、新查询少，问题不明显；第 13 周 Agent 频繁调用 search_docs 后才变成每次多 5 秒。是 14d 按 span 看工具耗时、对照文件大小才定位到的

## 5. 14e：trace 上的在线评估

### 5.1 五个不需要标准答案的检查（`trace_checks.py`）

| 检查 | 查什么 |
|---|---|
| symbols_exist | 回答里反引号中的 httpx 符号在调用图里存在（13f 的证据检查） |
| rejected_names | 工具明确返回过"unknown qualname X"，回答还在用 X |
| line_numbers | 回答引用的行号（`file.py:123`、"第 123 行"）在某个工具结果里出现过 |
| claimed_tools | 回答里提到的工具名，trace 里真的调用过 |
| used_tools | 至少调用过一次工具 |

它们查的是"回答和 trace 里的证据对不对得上"，不判断答案对不对。

### 5.2 先评估检查本身

14c（20 次，完整回答）和 14d（32 次）共 52 次历史运行，按 hard_tasks 判分有 5 次答错：

| 检查 | 报警 | 其中答错 | 其中答对（误报） | 抓到的答错 |
|---|---|---|---|---|
| symbols_exist | 2 | 2 | 0 | 2/5 |
| rejected_names | 2 | 2 | 0 | 2/5 |
| line_numbers | 0 | 0 | 0 | 0/5 |
| claimed_tools | 1 | 0 | 1 | 0/5 |
| used_tools | 0 | 0 | 0 | 0/5 |
| 任一检查 | 3 | 2 | 1 | 2/5 |

- 两次真报警是同一类问题：qwen3:4b 编了名字（`Client.create_ssl_context`、`httpx._transports.http.HTTPTransport`），工具已经回答"不存在，最接近的是……"，最终回答还是用了编的名字。这是 Agent "说一套做一套"的典型样子：trace 里有工具的纠正，回答没有采纳
- 误报 1 次：回答最后写"可以再对 `_redirect_url` 做 `get_impact` 看上游"，是建议，不是声称用过。按工具名匹配分不清"用了"和"建议用"
- **precision 2/3、recall 2/5**：报警时多半真有问题，但大部分答错抓不到。5 次答错里 4 次的归因是"没查到"（14c），证据类检查只能查"写出来的东西对不对得上"，查不出"漏写了什么"
- 第一版 `rejected_names` 在线上把 `httpx.HTTPTransport` 当成问题：工具拒绝它是因为不是完整限定名，但它是合法的公开名字。改成"符号检查也解析不了才报"。检查规则也需要用真实数据调，和 13f 的证据检查改了三次一样

### 5.3 在线：结果挂回 trace

新跑 16 次（SCNet-Max ReAct 8 题全对；本地 qwen3:4b-instruct ReAct 8 题错 2 题），每次运行结束马上跑 5 个检查，作为 trace annotation（`POST /v1/trace_annotations`，`annotator_kind=CODE`，label pass / fail）发到本机 Phoenix，再读回来：80 条（16 × 5）都在，可以在 Phoenix 界面上按检查结果筛 trace。

- Phoenix 的查询接口默认只返回 10 条（`limit` 默认 10），第一次只读回了 10 条
- 刚写入马上读，读到过一次旧值（重新发送修正后的检查结果后，第一次读回还有 1 条 fail，过一会儿再读就对了）：写入是异步的
- 这次 qwen3:4b 的 2 次答错都是"没查到"（h05、h08 漏了 `_init_transport` 等），没有编名字，5 个检查一个都没报。和 5.2 的结论一致

### 5.4 回归用例

答错或有检查报警的运行写进 `data/regression_cases.json`（8 条，来自 5 道题）：问题、期望关键词、当时是否答对、当时的归因（14c）、当时没通过的检查、来源（哪次运行）。用 SCNet-Max ReAct 重跑一遍，5 道题全对、检查全过。

这不说明问题修好了：原来的失败来自 qwen3:4b 和 P&E，换成另一个模型和设计当然能过。回归用例要用"出问题时的配置"（同一个模型、同一个设计、同一版 prompt）重跑，修改之后对比才有意义；同时记下当时的归因，才知道这次要验证的是"查到了"还是"没编名字"。第 16 周把它接进评估流程。

### 5.5 讲给我听（14e）参考答案

1. 离线评估在固定题目上对照标准答案，能算正确率；线上每个请求都是新问题，没有标准答案，只能查内部一致性：回答里的东西在 trace 的证据里有没有依据、回答有没有无视工具的纠正、该做的步骤做没做。它能发现一部分错误，但不能证明答对了
2. symbols_exist 抓编出来的名字，抓不到"名字对、关系错"；rejected_names 抓"工具已纠正、回答没采纳"；line_numbers 抓编出来的行号，抓不到"行号存在但指错了函数"；claimed_tools 抓声称用过实际没用的工具，误报"建议用某工具"；used_tools 抓"凭记忆答"。误报最多的是 claimed_tools（按工具名匹配分不清用过和建议用），第一版的 rejected_names 也误报过合法的公开名字
3. precision 说明"报警时有多大把握真有问题"，recall 说明"问题有多少被抓到"。precision 高、recall 低的检查适合直接用来拦截或要求重试（报警基本可信），但不能当成"没报警就是对的"，还要配合别的评估（抽检、LLM-as-Judge、用户反馈）
4. 挂在 trace 上，看到报警就能直接看这次运行的完整过程（哪个工具返回了什么、模型在哪一步写错），不用拿表里的 id 再去找；也能在同一个界面按检查结果、模型、延迟一起筛选。另存一张表，检查结果和证据就分开了
5. 重跑时要知道"这条用例当初要防的是什么"，才能判断这次是真修好了，还是碰巧没触发（比如当初是没查到，这次查到了；当初是编名字，这次没编）。重跑全对不能说明修好了：这次换了模型和设计；即使配置相同，模型也有随机性，低频问题要跑多次

## 6. 第 14 周总结

| 任务 | 结论 |
|---|---|
| 14a | trace = span 树，靠 parent 还原调用关系；工具在普通线程池里执行时 span 彻底丢失；真实运行时间几乎全在模型调用上；回调里的节点名只是最内层的，嵌套 Agent 要按祖先路径汇总 |
| 14b | Phoenix 服务端单独一个环境、本机运行；自动埋点和手写 tracer 同一个机制、span 一一对应；OpenInference 有一次静默丢了 token；手动埋点用 OTel GenAI 的属性名 |
| 14c | 自动归因：9 个漏掉的事实里 8 个是"没查到"；P&E 计划方向错、模型编名字都能从 trace 直接读出；重试只留在 error span 里 |
| 14d | P95 是 P50 的 2-3 倍、同一题 token 最多差 1.8 倍；固定阈值告警要按设计分开定，成本告警抓不到答错；embedding 缓存换 SQLite（加一条 5.4 s → 45 ms）；LLM 精确缓存在 Agent 里只命中第一次调用 |
| 14e | 五个无需标准答案的检查：precision 2/3、recall 2/5，能抓"编名字、无视工具纠正"，抓不到"漏了"；结果挂回 Phoenix 的 trace；失败运行变成回归用例 |
| 14f（补做） | LangSmith 只改环境变量就接入，记录和手写 tracer 完全一致；Dataset + Experiment + Prompt 版本跑通，v1 / v2 在 SCNet 上都满分、在 qwen3:4b 上只差 1 次，不能下结论；读回 trace 迁到了 SmithDB 的新查询接口 |

通用的概念整理在语雀理论区"09 可观测性、评估与 Harness"："Agent 的可观测性怎么做"、"线上没有标准答案怎么评估 Agent、指标和告警怎么定"。本笔记只放本项目的实验数据。

贯穿本周的几条：

- **上下文传递是追踪的命脉**：13a 的 stream writer、14a 的 span 丢失、14b 的手动 span 挂不上，都是同一件事——子线程或子调用拿不到父级的上下文
- **观测数据本身也会错**：OpenInference 丢 token、tracer 的 model 字段被覆盖、缓存命中仍带 token、Phoenix 刚写入读到旧值。用两个独立来源对一下（回调计数、平台账单）再下结论
- **trace 回答"这次发生了什么"，质量要靠评估**：成本、延迟、错误率告警和在线检查都抓不全答错，第 16 周的离线评估是另一半
- **大部分失败是"没查到"**：14c 的归因、14e 的检查都指向同一处，改进方向在工具调用和检索（第 15 周的 verification 可以从"回答前检查该查的查了没有"做起）

## 7. 14f（补做，第 15 周 15a 之后）：LangSmith

第 14 周开课复审时，我把大纲原来的 LangSmith 换成了本机 Phoenix：LangSmith 要上传 trace，当时没征求同意。用户注册了 LangSmith（美国区，agent 地址 `ai-engineer-journey` / `local`）后补上。

### 7.1 接入

- **只改环境变量**：LangChain / LangGraph 打开 `LANGSMITH_TRACING` 就自动上报，和 14a 的手写 tracer、14b 的 OpenInference 一样挂在 LangChain 回调上，不用改代码
- **去处两种写法不能同时用**：旧的 `LANGSMITH_PROJECT`，新的 agent 地址 `LANGSMITH_AGENT_ID` + `LANGSMITH_AGENT_ENVIRONMENT`（local / development / staging / production 各对应一个项目，local 的项目叫 `ai-engineer-journey-local`）。两者同时设置时 SDK 直接报 `EnvAddressError`（源码 `langsmith/address.py`），所以 `.env.dev` 里去掉了 `LANGSMITH_PROJECT`
- **只在自己的进程里打开**：`.env.dev` 被这个仓库的所有 session 共用，里面的 `LANGSMITH_TRACING` 一直是 false；14f 脚本开头在本进程里设成 true。不然另一个 session 的第 15 周运行也会被上传
- **一个调用只埋一次点**：同时开 LangSmith 和 OpenInference（14b）会把同一次调用记两遍。要同时发到两个后端，官方建议用 SDK 的 replicas
- **langsmith-skills 没装**：用户注册时平台让安装 `langchain-ai/langsmith-skills`，读了之后发现仓库已废弃（README 写明迁到 `langchain-skills`，里面的 skill 只剩一句"去用新的"）。读了替代的 `langchain-agent-tracing`，内容是接入的注意事项（去处、区域、线程 id、采样、脱敏、跨服务传递），上面几条就来自它；本项目的接入只需要环境变量，不需要装 skill

### 7.2 LangSmith 和手写 tracer 对照

同一次运行同时挂手写 tracer 和 LangSmith，再从 LangSmith 读回来：

| 运行 | 模型调用（手写 / LangSmith） | input token（手写 / LangSmith） | span / run 数 |
|---|---|---|---|
| ScriptedModel ReAct | 2 / 2 | - | 11 / 11 |
| SCNet ReAct，h04 | 3 / 3 | 4639 / 4639 | 18 / 18 |
| SCNet 13f 方案 B，h03 | 7 / 7 | 20558 / 20558 | 52 / 52 |

三种运行的 run 类型（chain / llm / tool）逐类相同，嵌套在研究员工具里的模型调用也在同一个 trace 里。第一次跑（方案 B 那次有 17 次模型调用、120 个 run）也完全一致。和 14b 的 OpenInference 不同，LangSmith 这次没有丢 token。

### 7.3 Dataset、Experiment 和 Prompt 版本

- **Dataset**：hard_tasks 8 道题建成数据集 `httpx-hard-tasks`（输入是问题，参考输出是期望关键词，metadata 里有题号和类型）
- **Prompt 版本**：system prompt 推到 Prompt Hub（`httpx-codebase-assistant`）。v1 是第 12 周的原版；v2 针对 14c / 14e 看到的失败加了两条（方法名必须来自本轮工具结果、不再用工具说"不存在"的名字；有多个小问要逐个回答）。每次 push 产生一个 commit，实验按 commit 拉取（`pull_prompt("名字:commit")`），并把 commit 记进实验的 metadata，效果变差时按 commit 回滚
- **Experiment**：`client.evaluate(target, data, evaluators, num_repetitions=2)`，评估器是关键词判分 + 14e 的 5 个检查。对应第 2 周 04e 自己写的 `run_experiment`；托管版多了：结果和 trace 关联（点一条就看到那次运行）、实验之间并排对比的界面、metadata 里自动记了 git commit 和工作区是否有未提交改动

| 模型 | 版本 | 运行数 | 答对 | symbols_exist | rejected_names | claimed_tools | 其余检查 |
|---|---|---|---|---|---|---|---|
| SCNet-Max | v1 | 16 | 16/16 | 16/16 | 16/16 | 15/16 | 全过 |
| SCNet-Max | v2 | 16 | 16/16 | 15/16 | 16/16 | 16/16 | 全过 |
| 本地 qwen3:4b-instruct | v1 | 16 | 12/16 | 15/16 | 15/16 | 16/16 | 全过 |
| 本地 qwen3:4b-instruct | v2 | 16 | 11/16 | 14/16 | 14/16 | 16/16 | 全过 |

- SCNet 上两个版本都满分，题目又到顶了，于是换本地 qwen3:4b 再比。v1 12/16、v2 11/16：差 1 次，h05、h08 两个版本都是 0/2（14c 里这两题就是"没查到"），只有 h02 在 v2 里错了 1 次。**这个差别不能下结论**：每版每题只有 2 次，噪声比差别大；v2 加的两条规则针对的是"编名字"和"漏答小问"，没有改善"没查到"
- 看了 SCNet 那 2 次检查报警的原文：v1 那次又是"建议再用 `get_impact` 查"被当成声称用过（14e 见过同样的误报）；v2 那次把 `_auth_flow` 当成一类方法的统称写，符号检查把它当成不存在的名字。但那个回答另有一个错误：把 `_send_handling_auth` 也列为"推测多出的方法"，而它是被修改的方法本身。关键词判分只检查该有的有没有，查不出多写的错误项
- 本地模型那两个实验的 metadata 里 `model` 记成了 `scnet/SCNet-Max`（脚本当时的 bug，已修，实验名也没有 `-local` 后缀）；实际用的是 qwen3:4b，从 trace 和每次 50 秒左右的耗时都能看出来。LangSmith 上的记录没有改
- **注意上传了什么**：除了 prompt 和工具结果，`evaluate()` 还自动把 git 信息（仓库地址、分支、commit、作者邮箱）写进了实验 metadata。用公司仓库时要知道这一点

### 7.4 迁移到 SmithDB 的新查询接口

LangSmith 平台报告这个工作区调用了将要停用的 `POST /runs/query`（2027-02-15 在 LangSmith 云上停用），来源是 14f 第一版里读回 trace 用的 `client.list_runs()`。按迁移指南改成了 `client.runs.query()`：

- 新接口是异步的，返回分页器，用 `async for` 遍历；同步脚本里把所有读回放进一个 `async def`，只调用一次 `asyncio.run()`（指南说多次调用、尤其多线程共用一个 Client 时可能出错）。所以 Part A 改成先把三次运行都跑完，最后一次性读回
- 不接受项目名，要传项目 UUID（`read_project` 查一次）
- 只返回 `selects` 里列出的字段（字段名大写，必须包含 `"ID"`）
- **不传 `min_start_time` 默认只查最近一天**（旧接口查全部历史），改成显式传运行开始前 5 分钟
- token 字段只算这个 run 自己，不再把子 run 加进来。这里本来就只把 llm 类型的 run 相加，结果不受影响（迁移后再跑一次，数字和手写 tracer 一致）
- `client.evaluate()` 不用改：`langsmith` 0.15.0 起它内部已经走新接口，当前版本 0.16.12 也是最新版，不需要升级
- 迁移后在仓库里重新搜索 `list_runs` / `runs/query` / `listRuns`，只剩注释里的说明

### 7.5 讲给我听（14f）参考答案

1. 三者都挂在 LangChain 的回调上：每个 runnable 开始、结束、出错时触发的回调带着 run_id 和 parent_run_id。记录的结构因此一样，区别在存在哪、带了多少细节（完整消息、截断、token 解析方式）
2. 两者同时出现时，SDK 不知道该发到项目还是 agent 环境，直接报错，不帮你猜。`.env.dev` 被所有 session 共用，TRACING 设成 true 会把另一个 session 的运行也上传，所以只在 14f 的进程里打开
3. Dataset = 第 2 周的题目列表（输入 + 参考输出）；target = prompt_builder 加模型调用；evaluators = evaluator；Experiment = 一次 run_experiment 的结果。托管版多了：每条结果关联到它的 trace、多次重复和多个实验的并排对比界面、自动记录 git 版本和 metadata、结果长期保存可以回看
4. 实验结果只有和"用的是哪个 prompt 版本"对上才有意义；记下 commit，就能知道哪个版本对应哪组分数。v2 变差时，线上代码按 v1 的 commit 拉取（或者把 v1 再推一次成为最新版），不用去 git 历史里找当时的字符串
5. 不能。SCNet 上两个版本都满分；qwen3:4b 上只差 1 次，每版每题只跑 2 次，噪声比差别大。要下结论需要：更多重复次数（或者更多题）、v2 的规则针对的失败类型在题目里要足够多（这次失败多半是"没查到"，v2 不针对它）、看差别是否在多次重复里稳定

### 7.6 第 14 周验收补记

大纲第 14 周的"LangSmith/LangFuse 接入完成，能看到完整 Trace"原来打勾时写的是"改为 Phoenix"，现在 LangSmith 也接入了，大纲按实际情况改写。§6 的本周总结补一行 14f。
