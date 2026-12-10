# 问: MCP 和 Function Calling 是什么关系? 协议里有什么、部署时要注意什么?

## 一句话

Function Calling 是模型的能力: 模型看到工具定义, 决定调用哪个、填什么参数。
MCP(Model Context Protocol, 模型上下文协议)是连接工具的协议: 规定工具怎么被发现、怎么被调用, 让任何支持 MCP 的客户端都能用同一个工具服务。
MCP server 的工具最终还是转成 function calling 的定义交给模型, 两者是上下两层, 不是二选一。

## 分层

| 层 | 管什么 | 例子 |
|---|---|---|
| Tool | 一个动作 | `get_callers(qualname)` |
| MCP | 用标准协议把工具 / 资源 / 提示词模板暴露出去 | 代码库 MCP server, 官方 git server |
| Skill | 某类任务怎么做: 步骤 + 输出格式 | "变更影响分析报告" |
| Workflow | 写死的流程 | 每次提交: diff -> 影响分析 -> 发评论 |
| Agent | 运行时决定下一步做什么 | create_agent 的 ReAct 循环 |

## 协议里有什么

- 消息就是 JSON-RPC 2.0: request(有 id, 必须回复)、response、notification(没有 id, 不回复)
- 生命周期: `initialize`(双方报协议版本和能力) -> `notifications/initialized` -> 正常调用 -> 关闭。版本不支持时, 服务端回它自己支持的版本, 客户端决定继续还是断开
- Server 的三种能力, 区别在于"谁决定用":
  - Tools: 模型决定调用(`tools/list`、`tools/call`)
  - Resources: 应用决定读取, 用 URI 标识, 可以用 URI 模板(`source://{qualname}`)
  - Prompts: 用户选择使用的提示词模板
- Client 端也有能力: sampling(server 借用客户端的模型)、elicitation(server 向用户追问)、roots(告诉 server 能访问哪些目录)
- 两种错误:
  - 协议错误: JSON-RPC 的 error(方法不存在、请求格式不对)
  - 工具执行错误: 正常的 result 里带 `isError: true`。这样模型能读到错误原因并自己改参数重试

## Transport 与会话

| | stdio | Streamable HTTP |
|---|---|---|
| 形态 | 客户端把 server 当子进程启动, 一行一条 JSON | 一个 HTTP 端点(POST), 回复是 JSON 或 SSE 流 |
| 适合 | 本机、一个用户、跟着客户端启停 | 多人共用、部署在服务器上 |
| 要注意 | server 绝不能往 stdout 打印(stdout 是协议通道), 日志写 stderr | 要认证(OAuth 2.1 或公司 SSO)、权限、限流 |

旧的 HTTP+SSE transport 在 2025-03-26 版规范里被 Streamable HTTP 取代。

Streamable HTTP 有两种模式:
- stateful: initialize 返回 `Mcp-Session-Id`, 之后每个请求都带上。会话在 server 进程的内存里, 请求被负载均衡到另一个实例或实例重启, 就是 404。办法: 粘滞路由、会话外置(Redis 等)
- stateless: 没有会话, 每个请求独立, 可以随意扩容; 代价是失去依赖会话的能力(server 主动推送、sampling、elicitation)

客户端一侧也有会话开销: 每次工具调用都新建会话(stdio 就是新起一个进程)会很慢, 长时间运行的 agent 要复用会话。

## MCP 的价值在哪

不是省 token(同样 6 个工具, 三种包装发给模型的定义大小差不多), 而是解耦和复用:
工具写一次, Kiro / Claude / Cursor / 自己的 agent 都能用; 工具可以由别的团队独立开发和部署; 还能直接用别人写好的 server。
小项目、只有一个应用用这些工具时, 直接写 function calling 更简单。

## 写 server 时容易漏的

- 每个参数都要有 description 和约束(取值范围、枚举), 否则模型只能猜
- 返回值要有类型, 客户端才拿得到结构化结果(structuredContent)
- tool annotations(readOnlyHint / destructiveHint 等)只是 server 自己填的提示。规范原话: 客户端不能根据不可信 server 的注解做决定
- 业务逻辑写成普通函数, MCP 只是其中一个"入口"(One Action Multiple Surface: 同一个业务操作, UI / agent / MCP 都调同一个函数)

## 本项目实测(MCP Python SDK 1.30.0, 协议 2025-11-25)

- SDK 和规范有两处不一致: 工具不存在时返回 `isError: true`(规范说是协议错误); 方法不存在返回 -32602(JSON-RPC 标准是 -32601)。写客户端两种错误都要处理
- stateful 会话: server 重启后旧 id 返回 404 Session not found; stateless 模式不 initialize 也能直接调用
- 会话复用: 5 次工具调用 0.16 s; 每次新建会话 7.88 s(每次都要起进程、加载调用图)
- 同一组业务函数走 MCP 和直接调用, 答案一样, 协议本身每次只多约 30 ms

只代表这个 SDK 版本和这组工具。数据见 GitHub 仓库 `src/week12_agent_mcp/docs/notes.md` §2-4。
