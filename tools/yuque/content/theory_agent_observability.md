# 问: Agent 的可观测性怎么做? trace、span、OpenTelemetry 是什么, LangSmith / Langfuse / Phoenix 怎么选?

## 一句话

Agent 是非确定、多步骤、嵌套调用的程序, 日志一行一行打印看不出"这次模型调用属于哪一步、哪个子 Agent"。
trace(追踪: 一次完整请求的记录)把每一步记成一个 span(带父子关系的一步), 能还原调用树、按步骤汇总耗时和 token, 也能事后定位错在哪一层。

## trace 和 span

每个 span 至少记: id、parent、类型(chain / llm / tool / retriever)、名字、开始结束时间、输入、输出、错误; 模型调用再记模型名和 token。
parent 最关键: 没有它就只是一堆带时间戳的日志。

在 LangChain / LangGraph 里, 每个 runnable(整张图、每个节点、每次模型调用、每个工具)运行时都会触发 start / end / error 回调,
带着自己的 run_id 和父级的 parent_run_id, 把它们记下来就是 trace。各家追踪工具的自动埋点用的就是这套回调。

## OpenTelemetry(OTel)

厂商中立的可观测性标准。几个角色:

| 角色 | 作用 |
|---|---|
| TracerProvider | 产生 span, 带上 Resource(哪个服务 / 项目) |
| SpanProcessor | span 结束后怎么处理: Simple 立即导出, Batch 攒一批在后台发(读结果、退出前要 force_flush) |
| Exporter | 发到哪: OTLP HTTP / gRPC、内存、控制台 |
| Collector(可选) | 应用和后端之间的中转: 采样、脱敏、转发 |

属性名有两套: OTel 官方的 GenAI 语义约定(`gen_ai.request.model`、`gen_ai.usage.input_tokens`, 仍是 Development 状态)和
OpenInference(Phoenix / Arize 用: `llm.model_name`、`llm.token_count.prompt`)。手动埋点建议用 `gen_ai.*`, 换后端不用改代码。

## 工具怎么选

| 工具 | 形态 | 适合 |
|---|---|---|
| LangSmith | 云服务(也有企业私有部署) | 和 LangChain / LangGraph 集成最深; 数据要上传到第三方 |
| Langfuse | 开源, 可私有部署(需要 Postgres、ClickHouse、Redis 等多个服务) | 要数据留在自己机房的生产环境 |
| Phoenix | 开源, `pip` 安装, 本机就能跑 | 学习、本地调试、数据不能出本机时 |

三者都能收 OTel 数据, 先学标准再选工具。选型先看数据能不能出去: trace 里有完整的 prompt、用户输入和工具结果。

## 常见的坑

- **上下文没传下去, span 就丢了**: 工具在普通线程池里执行, 子线程没有父级上下文, 工具 span 一个都记不下来; 跨进程、跨服务要传 trace 上下文(HTTP 的 traceparent 头)
- **嵌套 Agent 要按祖先路径汇总**: 回调里的节点名只是最内层的, 子 Agent 的模型调用会和主 Agent 的混在一起
- **嵌套和并行的 span 时间不能直接相加**: 父 span 包含子 span; 并行的子 span 加起来会超过总耗时
- **观测数据本身也会错**: 自动埋点可能静默丢字段(解析出错时为了不影响业务直接跳过), 缓存命中的调用仍带着原来的 token 数; 用两个独立来源对一下再下结论
- **结构化输出的内容在参数里**: 用 function calling 做结构化输出时, 内容是一次"工具调用"的参数, tracer 只记调用名就看不到
- **安全**: trace 要脱敏或只记摘要、控制谁能看、设保留期限; 只监听 127.0.0.1 挡不住同一台机器上的其他用户; 关掉工具自带的遥测

## 用 trace 定位问题

答案缺了一个事实时, 按顺序查: 有没有任何工具结果包含它(没有 = 没查到) → 嵌套 Agent 里子 Agent 的报告有没有(有 = 转述丢了) →
模型输出里出现过没有(从没出现 = 查到没用上; 中途出现 = 最后丢了)。编出来的名字找它第一次出现的 span: 在模型输出里第一次出现, 就是模型编的。
重试成功后最终结果和没出错时一样, 只有 trace 的 error span 记下了它。
