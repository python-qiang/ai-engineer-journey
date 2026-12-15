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

## 2. 17b 仓库导入与索引

### 2.1 做了什么

- `service/repos.py`：来源校验、`RepoStore`（SQLite 里每个仓库一行：状态、阶段进度、统计、错误）、`RepoService`（提交、后台索引、重启后按需重建、对某个仓库提问）
- 新路由：`POST /v1/repos`（202 + Location）、`GET /v1/repos`、`GET /v1/repos/{id}`、`GET /v1/repos/{id}/map`（仓库地图）、`POST /v1/repos/{id}/ask`
- 工具改成能换仓库：`codebase_tools` 的 5 个代码工具加了 `graph` 参数，`code_tools_for(graph, name)` 返回绑定到另一个仓库的同一套工具；有文档的仓库再加一个只做 dense 检索的 `search_docs`
- httpx 作为内置仓库（id `httpx`）原样走第 16 周的产品。parity 测试：system prompt、工具名和描述都和第 16 周逐字相同（3/3）
- 仓库地图（小记《Wiki vs RAG》的"导航层"）：每个模块的公开函数和类，确定性生成，不调模型，给第 18 周的前端用

### 2.2 Part A：攻击测试表（19/19 符合预期）

| 类别 | 用例 | 结果 |
|---|---|---|
| 本机目录 | 白名单内的 `src` + `framework` | 202，索引完成 |
| | `repos/../../..`（解析后是项目根目录）、`/etc`、`.env.dev`（文件不是目录） | 422 |
| | 白名单里一个指向 `/etc` 的符号链接 | 422（resolve 之后在白名单外） |
| | 包目录是指向外面的链接；包里一个 `.py` 是指向外面文件的链接 | 422 |
| | 包名 `../framework` | 422 |
| git | http、ssh、带账号密码、gitlab、`file://`、URL 里带 `../` | 422 |
| | ref 是 `--upload-pack=touch /tmp/pwned`、`1.10.0 && id`、`a..b` | 422；`/tmp/pwned` 不存在 |
| | 多余字段 `privileged` | 422 |
| | 不存在的 tag `v999.0.0` | 202 → failed，`git clone failed: fatal: Remote branch v999.0.0 not found` |

被拒的用例都没有在 repos/ 下留下目录。

修了一处信息泄露：第一版把 git 的完整 stderr 作为错误返回，里面有服务端的绝对克隆路径。改成只返回 git 的 `fatal:` / `error:` 那一行。

两个用例说明为什么要在 `resolve()` 之后判断：符号链接根目录（字面路径在白名单里）和包里的 `.py` 文件链接（目录本身在白名单里）。只看字面路径，这两个都会放行，后者会让服务读到白名单外的文件并通过 read_source 返回给模型和用户。

### 2.3 Part B：建索引

| 仓库 | 提交返回 | 各阶段（从开始算的秒数） | 统计 | 重启后重建 |
|---|---|---|---|---|
| framework（本项目，本机） | 0.04 秒 | parsing 0.02 → ready 0.22 | 38 模块、175 函数、122 方法、42 类；调用边 confirmed 291 / inferred 225 / unresolved 53；无文档 | 0.12 秒 |
| starlette 1.10.0（GitHub） | 0.02 秒 | cloning 0 → parsing 0.8 → embedding 1.2-193 → ready 200 | 36 模块、31 函数、450 方法、114 类；调用边 373 / 354 / 186；563 个文档块 | 0.33 秒 |

- 克隆 7.1 MB、不到 1 秒；时间几乎全花在文档向量化上（563 块、约 3 分钟，按 50 块一批报进度）
- 重复提交返回同一个 id 和 ready 状态，不重新索引
- 重启后重建只要零点几秒：调用图是纯 AST 解析，文档向量全部命中 embedding 缓存，没有新的 API 调用

### 2.4 Part C：评分器校准

通用评分器（`repo_eval.grade_impact`）在第 16 周 SCNet v2_prompt 的 99 条 httpx impact 回答上，和第 16 周的评分器一致 98/99。唯一的分歧是 imp14:1：回答里有一句"`_build_request` 系列方法本次并未被列为受影响"，第 16 周的评分器把 `_build_request`（httpx 里没有这个名字）判成编造；通用评分器只看证据表里标"确认"的行，判对。这句是否定的说法，不是断言，更接近通用评分器的判法；第 16 周的数字不改，只在这里记录。

能说明的：在 httpx 上，通用评分器和第 16 周的评分器给出几乎相同的结论。说明不了的：换到 starlette 之后有没有新的误判（第 16 周修的 12 处判错大多和 httpx 的具体写法有关）。所以 Part D 的失败逐条读了原文。

### 2.5 Part D：换仓库之后的正确性

两个仓库各 8 道影响分析题（调用图算出标准答案，1 跳 4 道、2 跳 4 道）+ 1 道不存在的符号，starlette 再加 2 道文档题，SCNet-Max 每题 2 次：

| 配置 | framework impact | starlette impact d1 | starlette impact d2 | nonexistent | starlette 文档 |
|---|---|---|---|---|---|
| v2_prompt（第 16 周上线版本） | 14/16 | 7/8 | **2/8** | 4/4 | 4/4 |
| v2（prompt + get_impact 直接返回定义位置） | 16/16 | 8/8 | 8/8 | — | — |

v2_prompt 的 9 次失败逐条看过，都不是评分器误判，是同一个问题：模型调完 get_impact 就停了，没有逐个查受影响方法的定义行号。有几次更糟：证据列填的是被修改函数自己的行号，可信程度还标"确认"，然后在末尾写"如需准确行号可以再查"。这正是 16g 给 v2_prompt 加那条规则要防的事；规则在 httpx 上把 dev 拉到 98%，到了 starlette 的 2 跳题上没有起作用。

同样这 32 题，v2 全对，9 对不一致的结果全部偏向 v2（符号检验 p ≈ 0.004）。v2 还更便宜：平均 prompt token 4.6K → 3.3K（-28%），工具调用 4.5 → 2.0 次，耗时 10.4 → 7.1 秒。

交叉验证（方舟 doubao-seed-2.0-mini，额度只够 starlette 的 4 道题）：v2_prompt 2/4，两道 d2 题以同样的方式失败；v2 3/3。

**产品默认版本从 v2_prompt 改成 v2**（`main.py` 的 `PRODUCT_VERSION` 默认值）。第 16 周在 httpx 上 v2_prompt 和 v2 分不开、按点估计选了 v2_prompt；这次换仓库后它们分开了。第 16 周的 CI 门槛（`test_eval_gate.py`）只读 v2_prompt 的缓存，不动。

### 2.6 结论

- **来源校验要在解析符号链接之后做，git 参数要防注入**。强结论，来自机制，攻击表 19/19
- **长任务用 202 + 轮询**：提交 0.02-0.04 秒返回，索引在后台跑（starlette 约 200 秒，主要是文档向量化）；状态在 SQLite 里，重启后零点几秒重建
- **靠 prompt 修的问题，换数据后可能复发；在工具里修的不会**。中等偏强：两个模型、两个新仓库方向一致，SCNet 上 p ≈ 0.004；但每个仓库只有 8 道 impact 题
- **评分器换仓库前先校准**：通用评分器在 httpx 历史回答上和第 16 周一致 98/99，失败逐条看过
- 已知限制：framework 是本项目的活代码，以后改了 `src/framework`，这批题的标准答案（行号）会变，旧记录要重新判分；starlette 是固定 tag，不受影响

### 2.7 检查题参考答案

1. 白名单判断看的是路径字符串，符号链接让字面路径和真实位置不一样。`root_symlink_to_etc`（字面路径在白名单内，实际是 /etc）和 `py_file_symlink_outside`（目录在白名单内，里面的 leak.py 指向外面）在 resolve 之前判断都会放行
2. 如果 git 把它当成 `--upload-pack` 选项，克隆时就会执行任意命令（这里是 touch /tmp/pwned）。在本服务的命令里 ref 是 `--branch` 的值，git 可能把它当成分支名而不是选项，这一点**没有实测**，所以不依赖它。挡了三层：ref 正则（不能以 - 开头、不能有空格）、URL 前面的 `--`（之后的参数不会被当成选项）、`subprocess.run` 传列表不经过 shell（`&&` 不会被解释）。只留一层不够：`--` 只保护它后面的 URL，管不到前面的 ref，所以 ref 主要靠正则；多层防护是为了某一层写漏时还有下一层
3. 202 表示"请求已接受，但处理还没完成"；200 表示已经处理完，201 表示资源已经创建好。客户端拿到 202 后读 Location 头，轮询 `GET /v1/repos/{id}`，直到 status 是 ready 或 failed（第 18 周的前端用它画进度条）
4. 状态（ready、统计）存在 SQLite 里，重启后不会丢；内存里的索引只是缓存，第一次用到时重建。调用图是 AST 解析，几秒以内；文档向量走 embedding 缓存。会变慢或花钱的情况：embedding 缓存被删、换了 embedding 模型（缓存按模型分文件）、或者仓库很大
5. 说明在 httpx 上两个评分器的判断几乎一样，通用评分器没有明显判严或判宽。说明不了：在 starlette 这类新仓库上会不会有 httpx 上没出现过的写法导致误判，所以 Part D 的失败仍要逐条读原文

## 3. 17c 长任务 + SSE

### 3.1 做了什么

- `service/tasks.py` 的 `TaskService`：`POST /v1/repos/{id}/tasks` 立刻返回 202；任务在线程池里由第 15 周的 `AgentRuntime` 执行；`GET /v1/tasks/{id}/events` 是 SSE，从事件日志里读"某个 id 之后"的事件并推送；`POST /v1/tasks/{id}/cancel` 是协作式取消
- 第 15 周的 `framework/harness.py` 加了三处（都是新增参数或字段，第 15 周的行为不变，15a offline 重跑结果相同）：
  - `TaskStore.events_after(task_id, after_id)`：带 id 读事件，SSE 用 id 当 Last-Event-ID
  - `AgentRuntime.run(..., stream_tokens=True)`：同时用 `stream_mode=["updates", "messages"]`，把模型输出的每个片段记成 token 事件；tool_start 事件带参数，step 事件带工具结果的前 200 字
  - `TaskStore(path, wal=True)`：见 3.5
- 对客户端只推送公开事件。运行时内部的 error 事件（异常的 repr）不推，改推分类后的 failure（`error_type` 和 17a 的 problem type 一致）。每个任务的最后一个事件永远是 end，SSE 读到它才结束

### 3.2 Part A：事件流长什么样（假模型：3 次模型调用各 0.5 秒，回答约 280 个片段、每个 20 ms）

一个任务 301 个事件：status 3、model_start / model_end 各 3、step 5、tool_start 2、token 283、result 1、end 1。

| 事件 | 到达时间（从提交算） |
|---|---|
| 第一个事件 | 0.2 秒 |
| 第一个工具调用 | 0.8 秒 |
| 第一个 token | 2.0 秒 |
| 结果 / end | 7.8 秒 |

事件 id 严格递增；token 拼起来和 result 里的回答逐字相同；result 里的证据表已解析成结构。curl -N 抓到的原始线格式：

```
: stream start
retry: 2000

event: status
data: {"ts": 1797299874.43, "to": "pending"}
id: 304

event: model_end
data: {"ts": 1797299874.99, "node": "model", "tool_calls": ["find_symbol"], "input_tokens": 0, "output_tokens": 0}
id: 307
```

### 3.3 Part B：断线重连

读到第 30 个事件（id 32）时断开，等 2 秒（任务状态仍是 running，继续在跑），带 `Last-Event-ID: 32` 重连，从 id 33 开始收到剩下的 271 个事件。和从头重放的完整日志对比：**重复 0、缺失 0、多出 0**。任务结束后再从头重放，301 个事件都还在；用 `?after=` 参数也能从任意位置开始读。

### 3.4 Part C：出错和取消

| 情况 | 客户端收到的 |
|---|---|
| 第 2 次模型调用时额度用完 | status failed → failure `{"error_type": "model-quota-exhausted", ...}` → end `{"status": "failed"}`；没有推送原始 error 事件，异常原文（"usage limit ..."）没有出现在流里 |
| 未知任务 id | 404 `application/problem+json`，`task-not-found`（在开始推流之前就返回） |
| 中途取消（模型调用 1.5 秒，第 2 秒取消） | cancel 接口立刻返回 cancelling；1.15 秒后收到 status cancelled（等正在进行的模型调用结束）；进度报告里有 1 个计划了但没执行的工具调用；任务结束后再取消，状态不变 |

**取消这里发现了第 15 周运行时的一个 bug**：第一次跑，取消后的最终状态是 succeeded，而不是 cancelled。原因是加了 `"messages"` 流模式之后，一步的 updates 事件会在这一步的 checkpoint 提交**之前**送出来；在这里 break，`get_state().next` 是空的（看起来像已经结束），实际上还有没回答的 tool call。只用 `"updates"` 时没有这个问题（同一个测试 cancelled、next 是 tools）。修法：next 为空但最后一条 AI 消息还有没回答的 tool call 时，按"没做完"处理。断点恢复会不会受影响，17f 测重启续跑时再验证。

### 3.5 Part D：延迟和开销

| | 默认日志模式 | WAL + synchronous=NORMAL |
|---|---|---|
| 单次写入事件 | 8.6 ms | 0.11 ms |
| 1 个任务总耗时（理想值 7.2 秒） | 7.73 秒 | 7.52 秒 |
| 10 个任务同时跑的总耗时 | **26.5 秒** | **8.0 秒** |
| 送达延迟 p50 / p95 / max（1 个流） | 57 / 101 / 113 ms | 52 / 97 / 103 ms |
| 送达延迟 p50 / p95 / max（10 个流） | 40 / 86 / 956 ms | 54 / 101 / 623 ms |

- SQLite 默认每次提交都要等数据真正写到磁盘（约 8.6 ms）。每个 token 一次提交，一个任务几百次；所有写入又共用 TaskStore 的一把锁，10 个任务同时跑就排队，总耗时变成 3.3 倍
- WAL 模式下写入快 80 倍，10 个任务的总耗时接近理想值。代价是 synchronous=NORMAL：进程被杀不会丢数据（第 15 周 kill -9 的场景照样安全），但操作系统崩溃或断电可能丢掉最后几次提交。服务（`main.py`）用 WAL；第 15 周的实验保持默认
- 送达延迟 p50 约 50 ms、p95 约 100 ms，正好是轮询间隔 0.1 秒决定的（平均等半个间隔）。10 个流时偶尔有几百毫秒的尖峰。要降到几毫秒：单进程可以在写事件时通知等待的 SSE 协程（asyncio.Event）；多进程或多实例时写入和读取不在同一个进程，需要 Redis pub/sub、PostgreSQL LISTEN/NOTIFY 这类跨进程通知（本周不做）

### 3.6 Part E：真实模型（SCNet-Max，v2，starlette）

| 题 | 第一个事件 | 第一个 token | 第一个工具 | 结果 | 工具 | token（prompt / completion） | 证据表 |
|---|---|---|---|---|---|---|---|
| 2 跳影响分析（compile_path） | 0.05 秒 | 2.2 秒 | 2.6 秒 | 7.0 秒 | find_symbol、get_impact | 3.4K / 0.6K | 9 行 |
| 文档题（GZipMiddleware 默认值） | 0.05 秒 | 5.6 秒 | 5.8 秒 | 16.3 秒 | find_symbol、search_docs、read_source | 6.0K / 0.6K | 6 行，答对 500 |

SCNet 在调工具之前会先写一两句说明，所以第一个 token 比第一个工具早。和 17a 的同步接口比：同步接口要等 12-24 秒才拿到第一个字节；任务接口 0.05 秒就有状态，2-6 秒能看到 Agent 在做什么。总耗时差不多，差别在等待时看不看得到进度、断线后能不能接着看。

### 3.7 结论

- **执行和连接分开，事件日志当唯一的真相来源**：断线重连 0 丢 0 重，任务结束后还能完整重放。强结论，来自机制
- **流式推送时，每个事件一次同步提交太贵**：WAL 把写入从 8.6 ms 降到 0.1 ms，10 个并发任务从 26.5 秒降到 8.0 秒。强结论（实测，差距很大）
- **加 token 流式之后，"在 updates 事件处 break"拿到的状态可能还没提交**：第 15 周的取消判断因此出错，已修。中等：现象稳定复现，原因是根据现象推断的，没有读 LangGraph 源码确认
- **只推分类后的错误，end 事件收尾**：前端只需要处理一种结束信号和三种错误类型
- 轮询间隔决定送达延迟（p50 ≈ 半个间隔）。产品现在 0.1 秒够用，要更低延迟再换通知机制

### 3.8 检查题参考答案

1. Agent 和那个 HTTP 请求绑在一起：浏览器一刷新，连接断开，服务端的生成器被关闭，Agent 跑到一半就停了（或者变成没人看的孤儿），已经花的 token 白花；刷新后的新连接看不到之前的进度，只能重新提交
2. Last-Event-ID 是客户端收到的最后一个事件的 id（浏览器的 EventSource 会自动记住并在重连时放进请求头）。这个事件客户端已经收到了，所以从"大于"它的开始发；用"大于等于"会把它重复发一次
3. 任务状态变成 succeeded 是运行时写的，result 事件是 TaskService 在运行时返回之后才写的，两者之间有先后。只看状态就关连接，可能刚好错过 result。end 事件保证是最后一个，读到它说明之前的都已经送到
4. 推送的是 failure 事件（`error_type: model-quota-exhausted`、一句说明）和 end。异常原文可能带模型平台的报错细节、内部路径或参数，前端也没法根据一段英文原文决定怎么处理；分类后的类型可以直接对应到界面上的提示和"能不能重试"
5. 主要由轮询间隔决定（每 0.1 秒查一次，平均等 50 ms），并发高时还有锁和 SQLite 的排队。单进程：写事件时 set 一个 asyncio.Event（注意写入在线程里，要用 `loop.call_soon_threadsafe`），SSE 协程等它而不是 sleep；多进程 / 多实例：写入方发布到 Redis pub/sub 或 PostgreSQL NOTIFY，每个 SSE 连接订阅自己任务的频道，日志仍然用来做断线重放

## 4. 17d WebSocket 与人工审批

### 4.1 做了什么

- `service/actions.py`：有副作用的工具 `post_review_comment`（假的，只写 SQLite 的 comments 表），幂等键 = 任务 id + 参数。只在长任务里提供，调用前必须人工批准（第 13 周 13c 的 review 节点 + `interrupt()`）
- 第 15 周的 `AgentRuntime` 加了 `awaiting_input` 状态：图调用 `interrupt()` 时进入，推送 interrupt 事件（带要批准的调用和参数）；`run(resume=决定)` 用 `Command(resume=...)` 继续。顺带修了一个 bug：interrupt 在 updates 流里是 `{"__interrupt__": (Interrupt(...),)}`，不是状态字典，原来的循环会在这里报 AttributeError
- 两套命令通道，结果写进同一个事件日志：
  - REST：`POST /v1/tasks/{id}/decision`、`POST /v1/tasks/{id}/cancel`，进度从 SSE 看
  - WebSocket：`/v1/tasks/{id}/ws?after=`，服务端推和 SSE 相同的事件帧；客户端发 `cancel` / `decision` / `pong`，服务端回 `ack` 或 `command_error`；空闲 15 秒发一个 ping 帧
- `TaskService.decide()` 在一把锁里"检查状态 + 认领"，同一个任务只能被恢复一次；等审批时取消，由 cancel() 补写 end 事件（这时没有 worker 在跑，没人会写）

### 4.2 Part A / B：审批三种决定（假模型）

| 决定 | WebSocket | SSE + REST | 评论表 |
|---|---|---|---|
| approve | interrupt → awaiting_input → ack → running → post_review_comment → succeeded | 相同（没有 ack，POST 返回 202） | 1 条 |
| edit | 相同 | 相同 | 1 条，正文是改过的（"[已人工修改] ..."） |
| reject | 工具没有执行，模型收到"rejected_by_reviewer" | 相同 | 0 条 |
| 连发两次 approve | 第二次回 command_error "being resumed" | 第二次 409 task-conflict | 1 条，模型调用 3 次（没有被恢复两次） |

两种通道的行为完全一致：命令只是改了任务状态，执行和推送都走同一个事件日志。

### 4.3 Part C-F

- **等审批时断线**：收到 interrupt 后断开 WebSocket，3 秒后任务仍是 awaiting_input；带 `?after=` 重连，从下一个事件接着收，发 approve 后正常完成，1 条评论。完全不开事件流、只调 REST 的 decision 接口，也能完成
- **取消延迟**（模型调用 1.5 秒，提交后第 2 秒取消，各 3 次）：WebSocket 1.12 秒，REST 1.05 秒。两者一样，都是在等正在进行的模型调用结束（协作式取消，第 15 周的结论）。第一版测出 WebSocket 0.1 秒，是测试写错了：客户端只在收到一帧时才发取消，正好落在步与步之间；改成定时发送后才公平
- **心跳**：等审批时连接不动，服务端在第 15、30、45 秒各发一个 ping 帧；等审批时取消，任务变成 cancelled，end 正常送到，没有评论
- **并发**：20 个 WebSocket 客户端各管一个任务，收到 interrupt 就批准：20/20 成功，每个任务正好 1 条评论，总耗时 2.9 秒

### 4.4 Part G：真实模型（SCNet-Max，starlette，各 1 次）

| 场景 | 过程 | 评论 | token（prompt / completion） |
|---|---|---|---|
| 要求发评论 → 批准 | find_symbol、get_impact、read_source → 提出 post_review_comment（正文是带证据表的完整分析）→ 批准 → 发出 | 1 条 | 9.9K / 1.4K |
| 要求发评论 → 拒绝 | 提出 post_review_comment → 拒绝 → 回答末尾证据表写"评论未能发出：change 12345 已合入"（如实说明） | 0 条 | 6.0K / 1.2K |
| 不要求发评论 | 只做分析，没有提出发评论 | 0 条 | 3.4K / 0.6K |

每种只跑了 1 次，只能说明流程走得通、这次模型的表现是对的。

### 4.5 Part H：两种方案对比

| | SSE + REST | WebSocket |
|---|---|---|
| 代码（api.py 里非空行） | SSE 31 行 + cancel / decision 23 行 | 77 行（sender / receiver 两个协程、发送锁、命令校验、收尾） |
| 连接 | 一条长连接（只读）+ 每个命令一次普通请求 | 一条双向连接 |
| 断线重连 | 浏览器 EventSource 自动重连并带 Last-Event-ID | 要自己写：重连、记住最后的 id、放进 `?after=` |
| 鉴权、日志、限流、代理 | 都是普通 HTTP，现成的中间件和网关配置都能用 | 握手之后就不经过 HTTP 中间件了；浏览器的 WebSocket 不能自定义请求头，key 要换种方式传（17e） |
| 命令的结果 | HTTP 状态码（202 / 404 / 409） | 自己定义 ack / command_error 帧 |
| 取消延迟 | 1.05 秒 | 1.12 秒（都在等模型调用） |

**产品用 SSE + REST。** 这个产品的通信是"大量单向推送 + 偶尔一个命令"（取消、批准），WebSocket 的双向能力用不上，却要多写一倍多的代码，还要自己处理重连和鉴权。WebSocket 端点保留，作为对照，第 18 周前端不用它。如果以后加入需要频繁双向交互的功能（多人协同看同一个分析、语音对话），再考虑换。

### 4.6 结论

- **命令通道和执行解耦后，WebSocket 和 SSE + REST 行为完全一致**：同一个事件日志、同一套状态机，换通道不影响结果。强结论，来自机制
- **"检查状态再执行"要在锁里一步完成**：否则双击批准会把任务恢复两次（幂等键只能挡住重复的评论，挡不住重复的模型调用和工具执行）。强结论，来自机制
- **等审批时断线不需要特殊处理**：awaiting_input 存在 SQLite 里，审批可以在任何连接、任何时间到达
- **取消延迟由正在进行的模型调用决定，和通道无关**
- 真实模型"拒绝后如实说明、没要求就不发评论"：各只有 1 次，弱

### 4.7 检查题参考答案

1. 推事件和收命令要同时进行。只写一个循环：如果先 `await receive`，没有命令时就一直卡在这里，事件推不出去；如果先推事件，推的时候收不到命令（取消要等事件推完一批）。两个协程各管一个方向，任何一个结束（任务结束或客户端断开）就取消另一个
2. 两次 decide 都看到 awaiting_input，都提交恢复：任务被恢复两次，模型调用和工具执行都做两遍，两次运行还会同时写同一个 checkpoint。幂等键（任务 id + 参数）能保证同样的评论只写一条，挡不住重复的模型调用（花两份钱）、重复的只读工具调用，也挡不住两次运行的结果互相覆盖
3. 任务停在 awaiting_input，状态和要批准的内容都在 SQLite 里，没有任何东西依赖那条连接。之后从任何连接（WebSocket 重连、REST、另一台设备）发决定都可以继续
4. 协议层的 ping / pong 只有服务端能主动发，浏览器的 JavaScript API 既不能发也看不到；而且有些代理只看"有没有数据帧"，协议层 ping 不一定算活动。应用层 ping 帧让前端也能知道连接还活着（多久没收到就重连），也让代理看到有数据经过
5. SSE + REST。理由：通信模式是大量单向推送 + 偶尔一个命令，用不上双向；SSE 是普通 HTTP，浏览器自动重连、鉴权和代理配置都现成，代码量少一半多。如果加入需要频繁双向、低延迟交互的功能（多人实时协同、语音），才改用 WebSocket

## 5. 17e 工程化：鉴权、越权、限流、CORS、日志

### 5.1 做了什么

- `service/security.py`：
  - `KeyStore`：key 形如 `cik_<key_id>_<secret>`，库里只存 secret 的 SHA-256，校验用 `hmac.compare_digest`，可以吊销
  - `RateLimiter`：每个 key 一个令牌桶（默认每分钟 60 个、最多攒 20 个）
  - `UsageStore`：每个用户每天花了多少模型 token；`TaskService` 每次运行结束后按 model_end 事件记账，同步问答按 Answer 里的 token 记账
  - `StreamTokens`：给浏览器的 EventSource / WebSocket 用的短期 token（只对一个任务有效、60 秒过期、HMAC 签名、服务端不存）
  - `Security.check_spend`：开始花模型额度之前检查当天 token 上限和同时运行的任务数
- `api.py`：
  - 鉴权依赖 `current_user`（`Authorization: Bearer` 或 `X-API-Key`）
  - 归属检查 `owned()`：别人的任务一律 404
  - 普通用户不能导入本机目录（403）
  - `max_body_size=64 KB`；CORS 白名单
  - 访问日志每个请求一行 JSON：request_id、路由模板、状态码、耗时、key_id、trace_id；trace 里加了 `request.id` 属性
- `main.py`：默认开启鉴权，`python -m week17_backend.service.main issue-key <用户> [admin]` 签发 key。17a-17d 的实验加了 `SERVICE_AUTH=off`，保证还能重跑

### 5.2 Part A：攻击测试表（23/23 符合预期）

| 类别 | 用例 | 结果 |
|---|---|---|
| 认证 | 没带 key / 格式错 / secret 错 / 已吊销 | 401（WWW-Authenticate: Bearer），各自的说明不同 |
| | 用 `X-API-Key` 头 | 200 |
| 越权（BOLA） | 用户 B 读、订阅事件、取消、批准、换 stream token：用户 A 的任务 | 全部 404 `task-not-found`，和"根本不存在的 id"返回完全一样 |
| | 用户 B 连用户 A 任务的 WebSocket；不带凭证连 WebSocket | 关闭码 4404 / 4401 |
| 授权 | 普通用户导入本机目录 / admin 导入 | 403 / 202 |
| 输入 | 1 MB 的请求体 | 413（FastAPI 0.168 自带的 `max_body_size`；这个响应不是 problem+json 格式） |
| stream token | 正常 / 伪造签名 / 用在别的任务上 / 过期（TTL 1 秒，等 2 秒） | 200 / 401 / 401 / 401 |
| 存储 | keys.sqlite 里能不能找到 secret 明文 / key_id | 找不到 / 找得到 |

### 5.3 Part B：限流

| 场景 | 结果 |
|---|---|
| 同一个 key 连发 30 个请求（桶 20） | 前 20 个 200，第 21 个起 429 `rate-limited`，Retry-After 1；另一个用户不受影响；等 2 秒后又能发 2 个 |
| 当天 token 用到上限后提交任务 | 429 `token-quota-exhausted`，Retry-After 是到 UTC 零点的秒数；另一个用户照常 202 |
| 已有 2 个任务在跑时提交第 3 个 | 429 `too-many-running-tasks`；两个任务都停下等审批后，第 3 个能提交（等审批不占 worker，不算"在跑"） |

真实模型记账（SCNet-Max，httpx）：一次 1 跳影响分析任务，2 次模型调用，事件里的 token 合计 3,764，记账 3,764，一致。再做一次同步问答"httpx 的默认超时是多少秒"，花了 22,633 token，记账后累计 26,397。

两次请求的 token 差 6 倍，说明只按请求数限流不够：同样一个请求，便宜的几千 token，贵的几万 token。所以本服务三层一起用：请求频率挡刷接口，每日 token 上限挡花钱，同时运行的任务数既挡并发烧钱，也让每日上限的超额有界（token 是事后记账的，同时在跑的任务越多，超出上限的部分越多）。

### 5.4 Part C：CORS

| 来源 | 预检（OPTIONS） | 普通 GET |
|---|---|---|
| http://localhost:3000（白名单） | 200，`Access-Control-Allow-Origin: http://localhost:3000`，允许 Authorization 等头 | 200，带 Allow-Origin，暴露 X-Request-ID / Location / Retry-After |
| https://evil.example | 400，没有 Allow-Origin | **200**，但没有 Allow-Origin |

不在白名单里的源发普通请求，服务端照样处理并返回 200，只是不带 Allow-Origin，浏览器不把响应交给那个网站的脚本。也就是说，CORS 挡不住请求本身，挡请求的是 API Key。用 Bearer token 而不是 cookie，所以不需要 `allow_credentials`；别的网站的脚本没有用户的 key，带不上凭证。

### 5.5 Part D：日志和 trace

- 访问日志示例：`{"request_id": "...", "method": "GET", "route": "/v1/tasks/{task_id}", "status": 404, "ms": 2.6, "key_id": "ea9f6b8b6788", "trace_id": "c6cb..."}`。用的是路由模板，任务 id 不进日志；记的是 key_id，不记 secret；401 的请求 key_id 为 null
- FastAPI 0.168 自带的埋点产生的 span：每个请求一个 `GET /v1/tasks/{task_id}`，下面有 `fastapi.dependencies` / `fastapi.endpoint` / `fastapi.serialization`。属性里有 http.route、状态码、url.path 等，没有 Authorization 头，也没有 key
- 4 条日志的 trace_id 都能在 span 里找到；span 上也有 `request.id`，从日志找 trace 或者反过来都行
- 注意：span 的 `url.path` 是原始路径，带任务 id。任务 id 不是秘密，所以这里没处理；如果路径里有敏感内容，要在导出前过滤这个属性

### 5.6 结论

- **每个按 id 取对象的接口都要做归属检查，别人的对象返回 404**：本服务有 6 处（读、事件流、取消、批准、换 stream token、WebSocket），全部测到。强结论，来自机制；归属检查集中在一个依赖里，新接口用它就不会漏
- **AI 服务按请求数限流不够**：两个请求的 token 差 6 倍；每日 token 上限 + 同时运行数才挡得住花钱。中等偏强：机制很清楚，但用户真实的分布没有测过
- **CORS 不是鉴权**：不在白名单里的源照样拿到 200，只是浏览器不给它读。强结论（实测）
- **浏览器流式接口用短期、绑定任务的 stream token**：key 不进 URL，就不会出现在代理日志、浏览器历史和 Referer 里
- 本服务的限流和用量存在本进程内存和本机 SQLite，只适合单实例

### 5.7 检查题参考答案

1. 数据库泄露时，攻击者拿到的只是哈希，用不了。key 是服务端生成的 32 字节随机数，可能的取值是 2^256 个，哪怕哈希算得很快也不可能穷举，所以 SHA-256 就够。用户密码是人选的，可能的取值少（常用词、生日），快哈希每秒能试几十亿次，必须用 bcrypt / argon2 这类故意很慢、还带盐的哈希
2. 403 等于告诉攻击者"这个 id 存在，只是你没权限"，他就能枚举出哪些 id 是真的。404 和"不存在"一样，什么也不泄露。本服务有 6 处：读任务、事件流、取消、批准、换 stream token、WebSocket。漏掉任何一个，比如取消，攻击者就能取消别人的任务；漏掉事件流，就能读到别人的分析结果和代码片段
3. 一个请求的成本差几十倍（本次实测一个 3.8K、一个 22.6K token），请求数限流只能挡"发得太快"，挡不住"每次都发贵的"。三种 429：rate-limited 防刷接口、压垮服务；token-quota-exhausted 防一个用户把当天的模型额度花光；too-many-running-tasks 防同时开很多任务把 worker 占满、并且限制事后记账时超出上限的量
4. 能。CORS 是浏览器执行的规则：服务端在响应头里声明"哪些网站的脚本可以读我的响应"，浏览器照办；curl 和服务端脚本根本不看这个头。它保护的是用户：防止用户在浏览器里打开一个恶意网站时，那个网站的脚本借用户的身份（cookie）调用接口并读到结果
5. URL 里的 key 会出现在反向代理和服务器的访问日志、浏览器历史、Referer 头里，泄露的地方太多，而且一旦泄露，长期有效、什么都能做。stream token 只对一个任务有效、60 秒过期，泄露的影响很小；签名校验不用查库

## 6. 17f 服务化收尾：恢复、关闭、排队、压测、Docker

### 6.1 做了什么

- `TaskService`：
  - `recover()`：启动时把上一个进程留下的 running 任务记成 interrupted，把它们和 pending 的任务重新排进 worker，运行时从 checkpoint 接着跑
  - `shutdown(grace)`：设停止标志；运行中的任务在下一步之前停下，记为 interrupted；排队的保持 pending
  - `check_capacity()`：worker 数 + 排队上限，超了 503 `overloaded`
  - `readiness()`：给 /ready 用
- `AgentRuntime.run(should_stop=...)`：和取消标志一起检查，停下时状态是 interrupted（可以恢复），不是 cancelled
- `api.py`：
  - lifespan：启动时 recover，关闭时 shutdown
  - `/ready`（就绪）和 `/health`（存活）分开
  - 把 uvicorn 的 SIGTERM / SIGINT 处理链起来：一收到信号就设停止标志，SSE / WebSocket 主动断开，让客户端重连到新实例（见 6.3）
- `main.py`：
  - `SERVICE_WORKERS` / `SERVICE_MAX_QUEUE` / `SERVICE_SHUTDOWN_GRACE` 三个配置
  - JSON 访问日志输出到 stdout（17e 只建了 logger，没有 handler，在 uvicorn 下一行都不输出，打成镜像后才发现）
- 部署文件：
  - `deploy/Dockerfile`
  - `.dockerignore`：白名单，只放进 `deploy/requirements.txt` 和 `src/`
  - `deploy/requirements.txt`：由 `deploy_requirements.py` 生成。它 import 服务、走一遍会触发延迟 import 的路径，再按包的元数据补全依赖，得到 100 个固定版本的包；Pipfile.lock 有 182 个，chromadb、faster-whisper、dspy、ragas 等不进镜像

### 6.2 Part A：kill -9 后重启

假模型的流程是 find_symbol → get_impact → 发评论（这里不需要审批，带幂等键）→ 回答，每次模型调用 1 秒。分别在第 0.5 / 1.5 / 2.5 / 3.5 / 4.5 秒用 SIGKILL 杀掉服务进程，然后用同一个数据目录重启；SSE 客户端带 Last-Event-ID 连到新进程，一直读到结束。

| 杀的时间 | 最终状态 | 评论 | 每个工具执行次数 | 模型调用 开始 / 完成 | 客户端丢 / 重复 |
|---|---|---|---|---|---|
| 不杀 | succeeded | 1 | 各 1 | 4 / 4 | 0 / 0 |
| 0.5 / 1.5 / 2.5 / 3.5 / 4.5 秒 | 全部 succeeded | 全部 1 | 全部各 1 | 全部 5 / 4 | 全部 0 / 0 |

- 每次都是在模型调用进行中被杀，这次调用白做了，重启后重做一次（所以开始 5 次、完成 4 次）。和第 15 周 15a 的结论一样："杀在工具执行之后、checkpoint 写入之前"那种情况，15a 用注入的方式测过（需要幂等键），这里按时间点杀没有碰上
- 重启约 2.6 秒（主要是 import 和建调用图）
- 17c 留的问题（token 流式下断点恢复是否正确）这里验证了：5 个时间点都恢复成功，回答和不杀时逐字相同

### 6.3 Part B：优雅关闭（模型调用 3 秒，第 1 秒发 SIGTERM，uvicorn `--timeout-graceful-shutdown 5`）

| | 进程退出用时 | 关闭后任务状态 | 重启后 | 模型调用总数 |
|---|---|---|---|---|
| 没有 SSE 客户端 | 2.1 秒 | interrupted | succeeded，1 条评论 | 4（没有白做的调用） |
| 有 SSE 客户端（第一版） | **8.1 秒** | interrupted | succeeded | 4 |
| 有 SSE 客户端（改了信号处理之后） | **2.1 秒** | interrupted | succeeded，客户端连接被正常关闭 | 4 |

- 第一版有 SSE 客户端时慢了 6 秒：uvicorn 收到 SIGTERM 后，先等所有连接结束，再执行 lifespan 的关闭逻辑。SSE 连接要等任务结束才断，于是 uvicorn 等满 5 秒超时才往下走；之后才设停止标志，又要等当时正在进行的那次模型调用结束
- 修法：在 lifespan 启动时把 uvicorn 的 SIGTERM 处理函数包一层，一收到信号就设停止标志。SSE / WebSocket 看到标志就主动断开（浏览器的 EventSource 过 `retry` 毫秒自动重连，带 Last-Event-ID），任务在当前模型调用结束后停下
- 关闭时没有白做的模型调用：停在步与步之间，已经完成的调用都存进了 checkpoint。这是"关闭"和"被杀"的区别

### 6.4 Part C：排队上限（2 个 worker + 最多排 2 个，模型调用 2 秒）

连续提交 6 个任务：前 4 个 202，后 2 个 503 `overloaded`，Retry-After 10 秒。满载时 /ready 返回 503（`running 2, queued 2`），/health 仍然 200；排空后 /ready 恢复 200。

### 6.5 Part D：压测（假模型：4 次模型调用各 1 秒 + 约 120 个 token 片段各 20 ms，32 个 worker）

单个任务的理想耗时约 6.5 秒。

| 同时提交 | 总耗时 | 吞吐（任务/分钟） | 端到端 p50 / p95 | 排队时间 p50 / p95 | 事件送达 p95 / max | /health p95 / max |
|---|---|---|---|---|---|---|
| 10 | 7.9 秒 | 76 | 7.8 / 7.9 秒 | 0.2 / 0.3 秒 | 100 / 326 ms | 10 / 114 ms |
| 50 | 18.2 秒 | 165 | 11.3 / 17.8 秒 | 1.4 / 9.5 秒 | 100 / 1297 ms | 10 / 124 ms |
| 100 | 37.6 秒 | 160 | 22.4 / 30.2 秒 | 11.3 / 19.6 秒 | 90 / 2876 ms | 10 / 356 ms |

- 50 个以后吞吐停在每分钟约 160 个任务，低于"32 个 worker 每 6.5 秒各完成一个"的理论值（约 295）。一个进程里，32 个 Agent 线程、上百个 SSE 轮询、所有事件写入都在抢同一个 GIL 和 TaskStore 的一把锁，单个任务也变慢了。没有进一步剖析是哪一项
- 事件送达 p95 一直在 100 ms 左右（轮询间隔），但最大值随负载涨到近 3 秒；/health 的 p95 没变，最大值到 356 ms，事件循环没有被堵死
- 对这个产品来说，每分钟 160 个任务远高于模型额度能支撑的量：一个真实任务约 4-20K token，每分钟 160 个就是每分钟几百万 token。瓶颈先在模型那边，服务这一层暂时够用。要扩展时的顺序：多个 uvicorn 进程（状态换到 PostgreSQL、通知换到 Redis）→ 多实例

### 6.6 Part E：Docker

| 检查项 | 结果 |
|---|---|
| 镜像 | python:3.13-slim + git + 100 个包，755 MB（未压缩） |
| 运行用户 | uid 10001（app），不是 root |
| 镜像里有没有 `.env*` | 没有；/app 下只有 src、devenv_temp、.cache（后两个是挂载点） |
| 只读根文件系统 | `touch /app/src/x` → Read-only file system |
| 启动到 /health 可用 | 3.3 秒；HEALTHCHECK 状态 healthy |
| 容器里 kill -9 后 `docker start` | **第一版任务一直不恢复**；修好后 6.8 秒完成，succeeded，1 条评论，事件里有 recovered |
| 真实模型冒烟（SCNet-Max，默认开鉴权） | 不带 key 401；`docker exec ... issue-key` 签发 key，用 stream token 订阅事件流，15.2 秒完成，证据表 6 行，5.1K / 0.6K token |
| `docker stop`（空闲） | 0.4 秒 |
| 访问日志 | `docker logs` 里每个请求一行 JSON；容器里没有配置 OTel 导出器，trace_id 为 null |

**容器里发现第 15 周恢复逻辑的一个 bug**：`recover_orphans()` 用"这个进程号的进程还在不在"判断任务的主人是否已经死了。在容器里，每次启动 uvicorn 的进程号都一样（重启前后都是 7），新进程自己就是 7，于是旧任务被判成"主人还活着"，永远不恢复。本机测试发现不了，因为每次重启的进程号都不同。修法：`recover_orphans(alive=...)` 可以传入判断函数；单实例服务在启动时传 `lambda pid: False`（刚启动，不可能有任务在跑）。多个实例共用一个存储时，要换成实例 id + 租约（lease：实例定期续期，过期就算死了），本周不做。

### 6.7 结论

- **启动恢复 + 幂等键 + 事件日志，服务被杀也不丢任务、不重复副作用、客户端不丢事件**：5 个时间点 5/5，本机和容器都成立。强结论
- **优雅关闭要尽早设停止标志，并主动关掉流式连接**：否则 SSE 连接会把关闭拖到超时（2.1 秒 → 8.1 秒）。强结论，原因来自 uvicorn 的关闭顺序
- **用进程号判断"进程是否还活着"，到了容器里就失效**：进程号会重复。强结论（实测，原因清楚）
- **有界队列 + /ready 和 /health 分开**：满了就 503，编排系统不会因为忙而重启实例
- **单进程服务每分钟约 160 个任务就饱和**（假模型），远高于模型额度能撑的量，暂时不用扩展。中等：只测了一种假模型的节奏，没有剖析瓶颈
- 镜像只装实际 import 到的包，密钥运行时传入；这次部署实验又找出两个只在部署环境才出现的问题（日志没有 handler、进程号重复）

### 6.8 检查题参考答案

1. lifespan 启动时调用 `TaskService.recover()`：把 running 的任务记成 interrupted，再和 pending 的一起交给 worker；`AgentRuntime.run` 发现 checkpoint 里已有状态，就从那里继续，不重新开始。评论不会发两次，是因为发评论的工具带幂等键（任务 id + 参数），重做时数据库里已有同一个键，只返回 duplicate。find_symbol 是只读的，执行两次结果一样、没有副作用，最多浪费一点时间
2. uvicorn 收到 SIGTERM 后，先等所有已打开的连接结束，再执行 lifespan 的关闭逻辑。SSE 连接要等任务结束才会断开，所以 uvicorn 一直等到 `--timeout-graceful-shutdown` 超时。`--timeout-graceful-shutdown` 管"最多等连接多久"；`shutdown_grace` 管 lifespan 关闭时"最多等运行中的任务多久停下"。现在信号一到就设停止标志，流式连接立刻断开，两个超时一般都等不满
3. 用 /health 决定要不要重启（liveness），用 /ready 决定要不要分流量过来（readiness）。如果队列满时 /health 返回 503，编排系统会以为进程坏了而重启它，正在跑的任务被打断（虽然能恢复，但模型调用白做），而且重启后来的流量更多，很容易反复重启
4. 无限排队时，排在后面的请求要等很久，客户端多半已经超时或放弃了，服务还在替它们排队、最后照样花模型额度。内存和数据库里的待办也会无限增长。有上限时，超出的请求立刻得到 503 + Retry-After，客户端可以稍后重试或换个实例，服务自己的延迟也有上界
5. `.dockerignore` 是白名单，只放进 requirements 和 src，`.env.dev` 根本进不了构建上下文。密钥在 `docker run` 时用 `--env-file` 传进容器的环境变量，镜像里没有。如果用 `COPY . .` 把整个仓库拷进去：`.env.dev` 里的所有 key 会留在镜像层里（推到镜像仓库就是公开泄露，删掉后的层里仍然有）；`.git`、`devenv_temp`（运行记录、标注、克隆的仓库）、`.venv`、`.cache` 也会进去，镜像变大，还多了更多泄露内容

## 7. 17g 同一个后端再暴露 MCP

### 7.1 做了什么

- `service/mcp_surface.py`：FastMCP 服务挂在 `/mcp/`，无状态的 Streamable HTTP，返回 JSON
  - 工具：`list_repos`、`repo_map`，加上产品 Agent 用的那 6 个代码库工具，每个多一个 `repo_id` 参数，全部标为只读（readOnlyHint）
  - 工具函数和产品 Agent、REST 用的是同一份 `repos.tools_for`（v2：get_impact 直接返回定义位置）
  - 鉴权：`/mcp` 前面加了一个 ASGI 中间件，校验和 REST 相同的 API Key（Bearer）
- `security.py` 加了 `mcp_limiter`。见 7.3：MCP 客户端的 HTTP 请求比 REST 多很多，共用 REST 的令牌桶时外部 Agent 跑到一半就被限流

### 7.2 Part A / B：协议、鉴权、一致性

- initialize：服务名 codebase-intel，协议版本 2025-06-18；8 个工具都带 readOnlyHint；find_symbol 的 inputSchema 里有 `repo_id`（必填）和原来的 `name`
- 正常调用：list_repos、find_symbol、get_impact（带定义位置）、read_source 都对
- 错误：
  - 未知 repo_id → isError，"unknown repo id 'nope'; list the repos to see the ids"
  - 不存在的符号 → isError，附最接近的候选（`Starlette.add_middleware`）
  - 漏了 repo_id → 参数校验错误
- 不带 key / key 错误 → HTTP 401 + `WWW-Authenticate: Bearer`；`/mcp`（没有结尾的斜杠）→ 307 跳到 `/mcp/`，客户端配置里要写带斜杠的地址
- 一致性：5 个调用（find_symbol、get_impact 2 跳、get_callers、get_callees、read_source），MCP 返回的和产品 Agent 用的工具函数直接返回的**完全一样**（5/5）
- 一个格式细节：返回列表的工具，FastMCP 把每个元素放进一个单独的 content block（find_symbol 返回 12 个 block）。因为返回类型标的是 Any，没有 structuredContent。对 LLM 没有影响，它看到的是拼起来的文本；程序要读完所有 block

### 7.3 Part C：外部 Agent 通过 MCP 用这些工具

用一个通用 system prompt（"先 list_repos 找仓库 id，再用工具查证"，没有产品的证据表规则）的 ReAct Agent（SCNet-Max），回答 17b 的 8 道 starlette 影响分析题，每题 1 次：

| | 外部 Agent（通用 prompt + MCP 工具） | 产品 v2（17b，产品 prompt + 进程内工具） |
|---|---|---|
| 正确 | **8/8** | 16/16（8 题 × 2 次） |
| 平均工具调用 | 3.9 次（每题都先调一次 list_repos，常用 find_symbol 查一遍） | 2.1 次 |
| 平均 prompt token | 7.4K | 3.5K |

- 外部 Agent 没有产品 prompt 里"每个方法写定义行号"的规则，也全对：定义位置是 get_impact 直接返回的，模型照着写就行。17b"在工具里修的不会复发"在这里又成立了一次
- 代价是 token 多了一倍：工具描述更长（多了 repo_id 的说明）、多调一次 list_repos、list_repos 返回每个仓库的统计。外部 Agent 的 prompt 由用户的工具（Claude Code / Kiro）决定，本服务控制不了，能控制的是工具返回得精简
- 第一次跑时被自己的限流挡住：MCP 客户端每个会话先发 initialize 和 initialized 通知，再发 tools/list 和 tools/call。实测一个会话调 1 个工具要 4 个 HTTP 请求，调 5 个要 8 个。一道题 4 次工具调用就是十几个请求，几道题就超过了 REST 的桶（最多 20 个）。改成 MCP 单独一个桶（每分钟 600、最多攒 100）。更好的做法是按 tools/call 计数而不是按 HTTP 请求计数，要在中间件里解析请求体，这次没做
- 另一个坑：langchain-mcp-adapters 加载的工具只能异步调用，第 13 周的图在线程里同步执行工具，直接用会报错。17g 把每次工具调用包成"开一个短会话、调一次、关掉"的同步函数（服务是无状态的，代价是每次多一个往返）

### 7.4 Part D：给现成 Agent 的配置

Claude Code / Kiro 这类客户端的 MCP 配置大致如下（字段名以各工具文档为准；本机 Kiro CLI 的 `mcp add` 因公司 registry 解析失败没有实测，第 12 周记过这个限制）：

```json
{
  "mcpServers": {
    "codebase-intel": {
      "type": "http",
      "url": "http://127.0.0.1:8017/mcp/",
      "headers": {"Authorization": "Bearer ${CODEBASE_INTEL_KEY}"}
    }
  }
}
```

curl 发一次 initialize：返回 200、`content-type: application/json`（json_response=True，不是 SSE），响应头里也有 x-request-id（经过了同一个访问日志中间件）。

### 7.5 结论

- **一份业务函数、三个入口**：产品 Agent、REST、MCP 的结果逐字相同，修一个 bug 只改一处。强结论，来自机制
- **MCP 只暴露确定性工具**：外部 Agent 用自己的模型推理，本服务除了 search_docs 的重排以外不花模型额度；质量靠工具本身（定义位置直接返回），通用 prompt 下 8/8。中等：只有 8 道题、1 个模型、各跑 1 次
- **限流要按协议的流量形状来定**：同样一次"查一下"，MCP 比 REST 多 3 个 HTTP 请求
- 未做：OAuth 2.1（团队内部先用 API Key）、按 tools/call 计数的限流、真的接进 Kiro / Claude Code

### 7.6 检查题参考答案

1. 都调 `repos.tools_for(index, version)` 返回的同一个 LangChain 工具：产品 Agent 由图的 tools 节点直接 `invoke`；REST 的 `/v1/repos/{id}/ask` 和任务接口是先进 Agent 再到这个工具；MCP 是 FastMCP 的工具函数按 repo_id 找到 index，再 `invoke` 同一个工具。业务逻辑只在 `codebase_tools` 和 `repos.py` 里，改一个 bug 改一处
2. 暴露"让我们的 Agent 回答"，就成了 Agent 调 Agent：对方的模型和我们的模型各推理一遍，两份 token；对方只能看到最终回答，看不到中间的工具证据，没法核对，也没法换一种问法继续查；本服务还要替所有外部调用付模型费用。只给工具，推理留在对方，证据对方都看得到
3. 省了：不需要保存会话状态，任何一个实例都能处理任何请求，负载均衡不需要粘性会话，实例重启不会丢会话。丢了：服务端不能主动推消息（通知、进度）、不能做需要多轮交互的功能（服务端反问用户的 elicitation 一类），每个请求要自带全部上下文
4. 外部 Agent 8/8，产品 v2 在同样 8 道题上 16/16，准确率没差别，token 多一倍。说明影响分析题的质量主要在工具里（get_impact 直接返回定义位置），不在产品 prompt 里；prompt 里那条规则在 starlette 上本来也不起作用（17b 的 v2_prompt 2 跳题只对 2/8）
5. API Key 要人工签发和分发，权限是"有 key 就全都能用"，离职或泄露要逐个吊销，也不知道是谁在用（只知道是哪个 key）。OAuth 2.1 让用户用公司账号登录（单点登录），授权服务器发短期 token，带权限范围（scope），可以集中撤销；MCP 服务器只负责验 token，不管登录。给其他团队用时应该换成 OAuth

## 8. 第 17 周总结

| 任务 | 一句话结论 |
|---|---|
| 17a FastAPI 基础 + 分层 | 同步 Agent 写在 `async def` 里会堵住整个服务（/health 8 秒）；分层后接口测试不花 token |
| 17b 仓库导入与索引 | 来源校验要在解析符号链接之后做（攻击表 19/19）；换到 starlette 后 v2_prompt 的 2 跳题 2/8、v2 8/8，**产品默认版本改成 v2** |
| 17c 长任务 + SSE | 执行和连接分开，事件日志是唯一的真相来源，断线重连 0 丢 0 重；每个 token 一次同步提交太贵，WAL 让 10 个并发任务从 26.5 秒降到 8.0 秒 |
| 17d WebSocket 与审批 | 两种通道行为一致；"检查 + 认领"要在一把锁里；**产品用 SSE + REST** |
| 17e 鉴权与限流 | 每个按 id 取对象的接口都要查归属（6 处，别人的返回 404）；只按请求数限流挡不住花钱，要加每日 token 和同时运行数 |
| 17f 恢复、关闭、压测、Docker | kill -9 恢复 5/5；SSE 连接会拖住关闭（8.1 → 2.1 秒）；容器里进程号重复让孤儿检测失效（已修）；单进程每分钟约 160 个任务饱和 |
| 17g MCP 接口 | 一份函数三个入口，结果逐字相同；通用 prompt 的外部 Agent 也 8/8，质量在工具里 |

**贯穿本周的几条：**

- **改在工具（代码）里的东西会跟着走，改在 prompt 里的不一定**：17b 换仓库后 prompt 规则失效、工具修复照样有效；17g 外部 Agent 没有产品 prompt，靠工具照样全对。和第 13 周"把难的部分做进工具和确定性检查"是一个结论
- **只在部署形态下才暴露的问题**：同步代码堵事件循环（要起真服务器才测得到）、SQLite 每次提交的磁盘等待（要并发才明显）、加了 token 流式后运行时的状态判断出错、SSE 拖住关闭、logger 没有 handler、容器里进程号重复。这一周修的 bug 大多是第 15 周的 Harness 在单进程脚本里测不出来的
- **事件日志贯穿始终**：SSE 推送、断线重连、WebSocket、审批、取消、用量记账、kill 后恢复，全都建立在第 15 周的事件日志和状态机上，没有为某个接口另造一套状态
- **大部分实验用假模型**：接口、并发、恢复、安全测试都用按脚本回答的模型（不花 token、结果可复现），真实模型只用来确认端到端走得通。本周 SCNet 约 50 万 token，doubao-seed-2.0-mini 约 4.6 万

**本周的局限：** 真实模型的端到端只是冒烟，每个场景 1-3 次；压测只有一种假模型节奏，没有剖析瓶颈；多实例（状态、限流、通知都要换到共享存储）、OAuth、HTTPS 都没做，留到第 19 周部署时再定。

**理论文档：** 语雀「10 全栈交付与部署」下的《问: 把 Agent 做成服务, 和普通 Web 后端有什么不一样?》。
