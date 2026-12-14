# 第 17 周笔记：FastAPI 构建产品后端

本周把北极星产品（第 16 周定下的 v2_prompt）接到 HTTP 上。服务代码在 `src/week17_backend/service/`，第 18-19 周继续用。

## 1. 17a FastAPI 基础 + 分层

### 1.1 做了什么

- **分层**（参考小记《从零设计 Agent 后端》，按本项目规模压成三个文件）：
  - `core.py`：领域 + 应用层。`Answer`（回答 + 解析好的证据表 + token 和耗时）、`EvidenceRow`、`ModelUnavailable`，以及 `ProductService.ask`。不 import FastAPI
  - `api.py`：HTTP 适配层。Pydantic 请求模型、错误映射、request_id 中间件
  - `main.py`：组装根（composition root）。唯一决定用哪个模型、哪个产品版本的地方，环境变量 `PRODUCT_MODEL` / `PRODUCT_VERSION`
- 模型通过 `agent_factory` 注入。测试时换成第 12 周的 `ScriptedModel`，图、工具、prompt 和真实产品完全一样，只是模型按脚本回答
- 错误统一用 RFC 9457 problem details（`application/problem+json`），每个错误都带 request_id

### 1.2 Part A：接口契约（TestClient + 假模型，9/9 通过）

| 用例 | 结果 |
|---|---|
| 正常回答 | 200；证据表解析成 2 行，可信程度分别是 confirmed / inferred；工具真的执行了一次 find_symbol |
| 空问题 / 多余字段 / 超过 2000 字 | 都是 422，`detail` 指出哪个字段、什么问题 |
| 模型额度用完（方舟那种 429） | 503 `model-quota-exhausted`，**不带** Retry-After，0.01 秒返回（不重试） |
| 模型连不上 | 503 `model-unavailable`，带 `Retry-After: 30` |
| 未预期异常（异常信息里有路径和 key） | 500，响应里没有异常内容，只有 request_id |
| 客户端传 `x-request-id` | 原样返回 |
| OpenAPI | AskRequest / Answer / EvidenceRow / Problem 四个 schema 都在 |

一个要注意的数字：生产的重试策略（`react_graph.MODEL_RETRY`，5 次、间隔 10 秒起翻倍）下，模型连不上时一个同步请求要等约 150 秒才拿到 503。测试里临时换成 0.1 秒。这也是 17c 要把长任务改成"提交 + 推送进度"的原因之一：客户端和反向代理通常等不了这么久。

### 1.3 Part B：同步 Agent 会不会堵住服务

起一个真的 uvicorn 子进程。假 Agent 每次模型调用 sleep 1 秒，一次回答调 2 次模型。同一个 Agent 挂成三种路由，各发 4 个并发请求，同时每 50 ms 探一次 /health。

| 写法 | 4 个请求总耗时 | /health 最大延迟 | /health 探到几次 |
|---|---|---|---|
| `async def` 里直接调用 | 8.07 秒（排队，一个一个跑） | 7997 ms | 2 |
| `def` 路由 | 2.04 秒 | 7.6 ms | 39 |
| `async def` + `run_in_threadpool` | 2.05 秒 | 7.5 ms | 39 |

`async def` 直接调用同步代码时，事件循环被占住：4 个请求排队执行，/health 也要等 8 秒。这在单元测试里看不出来，功能完全正确，只是并发时整个服务卡住。

线程池上限（只调 1 次模型，每个请求 1 秒）：

| 并发数 | 总耗时 | 单个请求最慢 | /health 最大延迟 |
|---|---|---|---|
| 40 | 1.31 秒 | 1.30 秒 | 214 ms |
| 60 | 2.31 秒 | 2.29 秒 | 332 ms |
| 80 | 2.43 秒 | 2.41 秒 | 180 ms |

超过 40 个就分两批（FastAPI / Starlette 默认线程池 40 个线程）。/health 没有被堵死，但高负载时也会慢到几百毫秒：每个请求都要建图、跑 Python 代码，它们和事件循环抢同一个 GIL（全局解释器锁）。

### 1.4 Part C：真实模型端到端（SCNet-Max，v2_prompt）

通过 HTTP 问 3 道 dev 题，用第 16 周的评分器判分：

| 题 | 类型 | 结果 | 证据表行数 | 工具调用 | prompt / completion token | 耗时 |
|---|---|---|---|---|---|---|
| imp11 | impact d2 | 对 | 9（全部 confirmed） | get_impact + 9 次 find_symbol | 5.8K / 0.9K | 11.9 秒 |
| p01 | doc_qa | 对 | 10（8 confirmed、2 verify） | 9 次 | 21.3K / 1.2K | 23.9 秒 |
| fake01 | nonexistent | 对 | 3 | 4 次 | 4.8K / 0.6K | 12.3 秒 |

HTTP 耗时和服务内部测的耗时只差约 0.1 秒，框架开销可以忽略。nonexistent 题的回答明确说了"不存在、也没有相近候选"，并给出可能想找的方法。

### 1.5 结论

- **同步 Agent 放进 `def` 路由或 `run_in_threadpool`，不要直接写在 `async def` 里。** 强结论，来自机制，实测差 4 倍总耗时、/health 从 8 ms 到 8 秒
- **同步问答接口只适合短问题。** 一次回答 12-24 秒，模型故障时最多约 150 秒；默认线程池 40，意味着 40 个用户同时问就开始排队。长任务交给 17c 的任务接口
- **分层的直接收益是接口测试不花 token。** 9 个契约用例 + 阻塞实验全用假模型，真实模型只跑了 3 道题（约 3.4 万 token）
- 证据表解析复用了第 16 周评分器的 `evidence_rows`。有一个已知限制：单元格里的代码如果含 `|`，会被切成两列；这次 3 道题没遇到

### 1.6 检查题参考答案

1. 好处：业务流程不依赖 HTTP，可以直接在脚本、测试、命令行里用；换 Web 框架或加入口不动业务代码。加命令行入口只要新写一个适配器（如 `cli.py`，调用 `ProductService.ask`），再在组装根里装好；`core.py` 不改
2. `async def` 直接调用时 /health 最大 7997 ms，`def` 路由 7.6 ms。事件循环只有一个线程，同步代码在上面跑的时候它不能切去处理别的请求；`def` 路由被放进线程池，事件循环空出来。`async def` 只适合里面全是 `await` 的代码（异步 HTTP 客户端、异步数据库驱动、`asyncio.sleep`）
3. 连不上、请求频率限流是暂时的，过一会儿可能就好，Retry-After 告诉客户端等多久；额度用完是持续状态，重试只会继续失败。客户端对前者可以自动退避重试，对后者应该提示用户或换模型，不要重试
4. 异常信息可能带内部路径、配置、key 的片段，返回给客户端就是信息泄露。用户报障时给出 request_id，开发在服务端日志里按 request_id 找到那条带完整堆栈的记录
5. TestClient 在同一个进程里直接调用应用，请求是一个接一个发的，没有真正的并发连接，也测不出事件循环被占住时其他连接的表现。阻塞是"一个请求影响另一个请求"的问题，必须有一个真的服务器同时接收多个连接
