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
