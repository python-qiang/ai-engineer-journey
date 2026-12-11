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
